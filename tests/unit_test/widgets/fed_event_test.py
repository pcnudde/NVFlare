# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import threading
from unittest.mock import MagicMock, patch

import pytest

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import EventScope, FedEventHeader, FLContextKey, ReservedKey, ReturnCode
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.apis.signal import Signal
from nvflare.widgets import fed_event
from nvflare.widgets.fed_event import FedEventRunner
from tests.timing_utils import WAIT_TIMEOUT, ManualClock, ThreadGroup, join_thread, wait_for

INCOMING_EVENT_TYPE = "fed.test"


class _PostingEngine:
    """Records the event IDs the poster fires and can hold the poster inside a post."""

    def __init__(self, abort_signal):
        self.abort_signal = abort_signal
        self.posted = []
        self.posting = threading.Event()
        self.release = threading.Event()
        self.release.set()

    def register_aux_message_handler(self, topic, message_handle_func):
        pass

    def new_context(self):
        fl_ctx = FLContext()
        fl_ctx.set_prop(ReservedKey.ENGINE, self, private=True, sticky=False)
        if self.abort_signal is not None:
            fl_ctx.set_prop(ReservedKey.RUN_ABORT_SIGNAL, self.abort_signal, private=True, sticky=False)
        return fl_ctx

    def fire_event(self, event_type, fl_ctx):
        if event_type != INCOMING_EVENT_TYPE:
            return
        self.posted.append(fl_ctx.get_prop(FLContextKey.EVENT_DATA).get_header(FedEventHeader.EVENT_ID))
        self.posting.set()
        self.release.wait()


@pytest.fixture
def start_run():
    """Starts fed event runners whose poster threads are released and joined when the test ends."""
    started = []

    def _start_run(abort_signal, start_event=EventType.START_RUN):
        engine = _PostingEngine(abort_signal)
        runner = FedEventRunner(grace_period=0.0)
        started.append((engine, runner))
        runner.handle_event(start_event, engine.new_context())
        return engine, runner

    yield _start_run

    for engine, runner in started:
        engine.release.set()
        runner.asked_to_stop = True
        if isinstance(runner.poster, threading.Thread):
            join_thread(runner.poster)


def _receive(runner, event_id):
    return runner._receive("fed.event", _make_incoming_event(1.0, event_id), FLContext()).get_return_code()


def _queued_event_ids(runner):
    return [event.get_header(FedEventHeader.EVENT_ID) for event in runner.in_events]


def _ready_to_end_run(runner):
    fl_ctx = FLContext()
    runner.handle_event(EventType.CHECK_END_RUN_READINESS, fl_ctx)
    return not fl_ctx.get_prop(FLContextKey.NOT_READY_TO_END_RUN, False)


def _make_incoming_event(timestamp, event_id=None, peer_name="site-1"):
    event = Shareable()
    event.set_peer_props({ReservedKey.IDENTITY_NAME: peer_name})
    event.set_header(FedEventHeader.TIMESTAMP, timestamp)
    event.set_header(FedEventHeader.EVENT_TYPE, INCOMING_EVENT_TYPE)
    if event_id is not None:
        event.set_header(FedEventHeader.EVENT_ID, event_id)
    return event


def _make_outgoing_context(event):
    fl_ctx = FLContext()
    fl_ctx.set_prop(ReservedKey.IDENTITY_NAME, "site-1", private=True, sticky=False)
    fl_ctx.set_prop(FLContextKey.EVENT_SCOPE, EventScope.FEDERATION, private=True, sticky=False)
    fl_ctx.set_prop(FLContextKey.EVENT_DATA, event, private=True, sticky=False)
    return fl_ctx


def _make_receiver():
    receiver = FedEventRunner()
    receiver.poster = MagicMock()  # prevent _receive from starting the posting thread
    return receiver


class TestFedEventRunner:
    def test_outgoing_events_have_unique_event_ids(self):
        runner = FedEventRunner()
        first_event = Shareable()
        second_event = Shareable()

        with patch.object(runner, "fire_and_forget_request"):
            runner.handle_event("fed.test", _make_outgoing_context(first_event))
            runner.handle_event("fed.test", _make_outgoing_context(second_event))

        first_event_id = first_event.get_header(FedEventHeader.EVENT_ID)
        second_event_id = second_event.get_header(FedEventHeader.EVENT_ID)
        assert first_event_id
        assert second_event_id
        assert first_event_id != second_event_id

    def test_distinct_events_with_equal_timestamps_are_queued(self):
        receiver = _make_receiver()

        first_reply = receiver._receive("fed.event", _make_incoming_event(1.0, "event-1"), FLContext())
        second_reply = receiver._receive("fed.event", _make_incoming_event(1.0, "event-2"), FLContext())

        assert first_reply.get_return_code() == ReturnCode.OK
        assert second_reply.get_return_code() == ReturnCode.OK
        assert len(receiver.in_events) == 2

    def test_rapid_metrics_from_five_sites_are_all_queued(self):
        receiver = _make_receiver()

        for site_num in range(5):
            for metric_num in range(8):
                event_id = f"site-{site_num}-metric-{metric_num}"
                event = _make_incoming_event(1.0, event_id, f"site-{site_num}")
                receiver._receive("fed.event", event, FLContext())

        assert len(receiver.in_events) == 40

    def test_distinct_out_of_order_events_are_queued(self):
        receiver = _make_receiver()

        receiver._receive("fed.event", _make_incoming_event(2.0, "event-2"), FLContext())
        receiver._receive("fed.event", _make_incoming_event(1.0, "event-1"), FLContext())

        assert len(receiver.in_events) == 2

    def test_duplicate_event_id_from_same_peer_is_not_queued_twice(self):
        receiver = _make_receiver()

        receiver._receive("fed.event", _make_incoming_event(1.0, "event-1"), FLContext())
        duplicate_reply = receiver._receive("fed.event", _make_incoming_event(2.0, "event-1"), FLContext())

        assert duplicate_reply.get_return_code() == ReturnCode.OK
        assert len(receiver.in_events) == 1

    def test_same_event_id_from_different_peers_is_queued(self):
        receiver = _make_receiver()

        receiver._receive("fed.event", _make_incoming_event(1.0, "event-1", "site-1"), FLContext())
        receiver._receive("fed.event", _make_incoming_event(1.0, "event-1", "site-2"), FLContext())

        assert len(receiver.in_events) == 2

    def test_invalid_event_ids_are_rejected(self):
        receiver = _make_receiver()

        with patch.object(receiver, "log_error") as log_error:
            for invalid_event_id in ("", 123):
                reply = receiver._receive("fed.event", _make_incoming_event(1.0, invalid_event_id), FLContext())

        assert log_error.call_count == 2
        assert reply.get_return_code() == ReturnCode.BAD_REQUEST_DATA
        assert receiver.in_events == []

    def test_event_id_cache_evicts_oldest_entry(self):
        receiver = _make_receiver()

        with patch("nvflare.widgets.fed_event.MAX_EVENT_ID_CACHE_SIZE", 2):
            for event_id in ("event-1", "event-2", "event-3"):
                receiver._receive("fed.event", _make_incoming_event(1.0, event_id), FLContext())

        assert list(receiver.received_event_ids["site-1"]) == ["event-2", "event-3"]

    def test_legacy_events_without_event_ids_are_not_timestamp_filtered(self):
        receiver = _make_receiver()

        receiver._receive("fed.event", _make_incoming_event(1.0), FLContext())
        receiver._receive("fed.event", _make_incoming_event(1.0), FLContext())

        assert len(receiver.in_events) == 2


def test_events_after_abort_are_rejected_and_do_not_delay_readiness(start_run):
    abort_signal = Signal()
    engine, runner = start_run(abort_signal)
    engine.release.clear()

    assert _receive(runner, "posting") == ReturnCode.OK
    assert engine.posting.wait(WAIT_TIMEOUT), "the poster did not start posting the first event"
    assert _receive(runner, "queued") == ReturnCode.OK
    assert not _ready_to_end_run(runner), "a queued event must hold a run that is not aborted"

    abort_signal.trigger(True)

    assert _receive(runner, "late") == ReturnCode.SERVICE_UNAVAILABLE
    assert _queued_event_ids(runner) == ["queued"]
    assert _ready_to_end_run(runner), "an aborted run must not wait for events that will never be posted"

    engine.release.set()
    join_thread(runner.poster)

    assert runner.in_events == []
    assert engine.posted == ["posting"]
    assert _receive(runner, "after-poster-exit") == ReturnCode.SERVICE_UNAVAILABLE
    assert runner.in_events == []


def test_event_after_abort_does_not_start_a_poster(start_run):
    abort_signal = Signal()
    _, runner = start_run(abort_signal)
    abort_signal.trigger(True)

    assert _receive(runner, "late") == ReturnCode.SERVICE_UNAVAILABLE
    assert runner.poster is None
    assert runner.in_events == []
    assert _ready_to_end_run(runner)


@pytest.mark.parametrize("posted_before_end_run", [False, True])
def test_events_after_end_run_are_rejected(start_run, posted_before_end_run):
    engine, runner = start_run(Signal())
    if posted_before_end_run:
        assert _receive(runner, "in-run") == ReturnCode.OK
        wait_for(lambda: engine.posted == ["in-run"], message="the in-run event was not posted")
    poster = runner.poster

    runner.handle_event(EventType.END_RUN, engine.new_context())

    assert _receive(runner, "late") == ReturnCode.SERVICE_UNAVAILABLE
    assert runner.poster is poster, "no poster may be started once END_RUN has joined the previous one"
    assert runner.in_events == []


def test_event_during_end_run_grace_is_still_posted(start_run):
    engine, runner = start_run(Signal())
    engine.release.clear()
    assert _receive(runner, "posting") == ReturnCode.OK
    assert engine.posting.wait(WAIT_TIMEOUT), "the poster did not start posting the first event"

    with ThreadGroup(engine.release) as threads:
        threads.start(runner.handle_event, EventType.END_RUN, engine.new_context())
        wait_for(lambda: runner.asked_to_stop, message="END_RUN did not ask the poster to stop")

        assert _receive(runner, "during-grace") == ReturnCode.OK

    assert engine.posted == ["posting", "during-grace"]
    assert runner.in_events == []


def test_receive_without_run_abort_signal(monkeypatch, start_run):
    clock = ManualClock()
    monkeypatch.setattr(fed_event, "time", clock)
    engine, runner = start_run(abort_signal=None, start_event=EventType.SYSTEM_BOOTSTRAP)
    assert runner.abort_signal is None

    assert _receive(runner, "event-1") == ReturnCode.OK
    wait_for(lambda: engine.posted == ["event-1"], message="the event was not posted")

    assert not _ready_to_end_run(runner), "the queue-empty period still applies without an abort signal"
    clock.advance(runner.queue_empty_period)
    assert _ready_to_end_run(runner)
