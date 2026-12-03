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

"""A peer may send DATA as soon as it has READY, while this side still attaches the endpoint."""

import logging
import threading
from unittest.mock import MagicMock

import pytest

from nvflare.fuel.f3.connection import Connection, ConnState
from nvflare.fuel.f3.drivers.connector_info import ConnectorInfo, Mode
from nvflare.fuel.f3.endpoint import Endpoint
from nvflare.fuel.f3.message import MessageReceiver
from nvflare.fuel.f3.sfm import conn_manager, sfm_conn
from nvflare.fuel.f3.sfm.conn_manager import ConnManager
from nvflare.fuel.f3.sfm.constants import FLARE_PROTOCOL_VERSION, HandshakeKeys, Types
from nvflare.fuel.f3.sfm.prefix import Prefix
from nvflare.fuel.f3.sfm.sfm_conn import SfmConnection
from tests.timing_utils import WAIT_TIMEOUT, ThreadGroup, join_thread, wait_for

APP_ID = 7
LOCAL = "server"
PEER = "site-1"
# A waiting frame must be released by the handshake or the close, never by the bound, within the test's own guards.
BOUND_BEYOND_TEST_GUARDS = 6 * WAIT_TIMEOUT
WAITING_FRAMES_PER_CONNECTION = 2


class FakeConnection(Connection):
    def __init__(self):
        super().__init__(ConnectorInfo("test", None, {}, Mode.PASSIVE, 0, 0, False, threading.Event()))
        self.frames = []
        self.closed = False

    def get_conn_properties(self) -> dict:
        return {}

    def close(self):
        self.closed = True

    def send_frame(self, frame):
        self.frames.append(frame)

    def sent_types(self):
        return [Prefix.from_bytes(frame).type for frame in self.frames]


class ObservedEvent(threading.Event):
    """Records the waits of frame workers. ``expire`` ends the waits as if their bound had passed."""

    def __init__(self, expired=False):
        super().__init__()
        self.waiting = threading.Event()
        self.timeouts = []
        self._wait_over = threading.Event()
        if expired:
            self.expire()

    def set(self):
        super().set()
        self._wait_over.set()

    def expire(self):
        self._wait_over.set()

    def wait(self, timeout=None):
        self.timeouts.append(timeout)
        self.waiting.set()
        self._wait_over.wait(timeout)
        return self.is_set()


def _frame(sender_name, send):
    sender = SfmConnection(FakeConnection(), Endpoint(sender_name))
    send(sender)
    return sender.conn.frames[-1]


def _handshake_frame(frame_type=Types.HELLO, sender_name=PEER):
    return _frame(sender_name, lambda sender: sender.send_handshake(frame_type))


def _data_frame(payload=b"first request"):
    return _frame(PEER, lambda sender: sender.send_data(APP_ID, 1, {}, payload))


def _incoming(manager, expired=False) -> SfmConnection:
    conn = FakeConnection()
    manager.handle_new_connection(conn)
    sfm_conn = manager.sfm_conns[conn.name]
    sfm_conn.handshake_done = ObservedEvent(expired)
    return sfm_conn


def _gate_attach(manager, monkeypatch):
    attaching = threading.Event()
    attach_released = threading.Event()
    attach = manager.update_endpoint

    def gated_attach(*args):
        attaching.set()
        assert attach_released.wait(WAIT_TIMEOUT), "the test did not release the attach"
        attach(*args)

    monkeypatch.setattr(manager, "update_endpoint", gated_attach)
    return attaching, attach_released


def _process_data_before_the_attach(manager, workers, incoming, frames):
    """Returns once every DATA frame is either waiting for the handshake of ``incoming`` or was dropped."""
    senders = [workers.start(manager.process_frame_task, incoming, _data_frame()) for _ in range(frames)]
    wait_for(
        lambda: len(incoming.handshake_done.timeouts) + sum(not sender.is_alive() for sender in senders) >= frames,
        message="DATA frames before the attach neither waited nor ended",
    )


def _reject_protocol(manager, incoming):
    handshake = {HandshakeKeys.ENDPOINT_NAME: PEER, HandshakeKeys.FLARE_PROTOCOL: FLARE_PROTOCOL_VERSION + 1}
    manager.process_frame_task(incoming, _frame(PEER, lambda sender: sender.send_dict(Types.HELLO, 1, handshake)))
    assert incoming.conn.closed


def _reject_endpoint_name(manager, incoming):
    manager.process_frame_task(incoming, _handshake_frame(sender_name=LOCAL))
    assert not incoming.conn.closed


def _close_connection(manager, incoming):
    incoming.conn.state = ConnState.CLOSED
    manager.state_change(incoming.conn)
    assert incoming.conn.name not in manager.sfm_conns


@pytest.fixture
def receiver():
    return MagicMock(spec=MessageReceiver)


@pytest.fixture
def manager(receiver):
    manager = ConnManager(Endpoint(LOCAL))
    manager.register_message_receiver(APP_ID, receiver)
    yield manager
    manager.stop()


def test_data_processed_during_the_attach_is_delivered_once_the_attach_finishes(manager, receiver, monkeypatch):
    monkeypatch.setattr(conn_manager, "ENDPOINT_ATTACH_WAIT", BOUND_BEYOND_TEST_GUARDS, raising=False)
    incoming = _incoming(manager)
    attaching, attach_released = _gate_attach(manager, monkeypatch)

    with ThreadGroup(attach_released) as workers:
        workers.start(manager.process_frame_task, incoming, _handshake_frame(Types.HELLO))
        assert attaching.wait(WAIT_TIMEOUT), "the handshake did not reach the attach"
        assert incoming.conn.sent_types() == [Types.READY]
        assert incoming.sfm_endpoint is None

        data_worker = workers.start(manager.process_frame_task, incoming, _data_frame(b"first request"))
        wait_for(
            lambda: incoming.handshake_done.waiting.is_set() or not data_worker.is_alive(),
            message="the DATA frame neither waited for the attach nor ended",
        )
        receiver.process_message.assert_not_called()
        attach_released.set()

    receiver.process_message.assert_called_once()
    endpoint, connection, app_id, message = receiver.process_message.call_args.args
    assert (endpoint.name, connection, app_id, bytes(message.payload)) == (
        PEER,
        incoming.conn,
        APP_ID,
        b"first request",
    )
    assert endpoint is manager.find_endpoint(PEER)
    assert not incoming.conn.closed


def test_data_on_a_connection_whose_handshake_never_completes_is_dropped_after_the_bound(manager, receiver, caplog):
    incoming = _incoming(manager, expired=True)

    with caplog.at_level(logging.WARNING, logger=conn_manager.__name__):
        manager.process_frame_task(incoming, _data_frame())

    assert incoming.handshake_done.timeouts == [conn_manager.ENDPOINT_ATTACH_WAIT]
    assert 0 < conn_manager.ENDPOINT_ATTACH_WAIT <= 10
    receiver.process_message.assert_not_called()
    assert not incoming.conn.closed
    assert [(record.levelno, incoming.get_name() in record.message) for record in caplog.records] == [
        (logging.WARNING, True)
    ]


@pytest.mark.parametrize(
    "settle_without_endpoint",
    [_reject_protocol, _reject_endpoint_name, _close_connection],
    ids=["incompatible_protocol", "rejected_endpoint_name", "connection_closed"],
)
def test_waiting_data_is_released_without_delivery_when_no_endpoint_gets_attached(
    manager, receiver, monkeypatch, settle_without_endpoint
):
    monkeypatch.setattr(conn_manager, "ENDPOINT_ATTACH_WAIT", BOUND_BEYOND_TEST_GUARDS)
    incoming = _incoming(manager)

    with ThreadGroup(incoming.handshake_done) as workers:
        data_worker = workers.start(manager.process_frame_task, incoming, _data_frame())
        assert incoming.handshake_done.waiting.wait(WAIT_TIMEOUT), "the DATA frame did not wait for the handshake"

        settle_without_endpoint(manager, incoming)

        join_thread(data_worker)
        assert incoming.sfm_endpoint is None
        receiver.process_message.assert_not_called()

        manager.process_frame_task(incoming, _data_frame())
        assert len(incoming.handshake_done.timeouts) == 1, "a frame waited for a handshake that was already settled"
        receiver.process_message.assert_not_called()


def test_data_after_the_attach_is_delivered_without_waiting(manager, receiver):
    incoming = _incoming(manager)

    manager.process_frame_task(incoming, _handshake_frame(Types.HELLO))
    manager.process_frame_task(incoming, _data_frame())

    receiver.process_message.assert_called_once()
    assert incoming.handshake_done.timeouts == []


def test_waiting_frames_are_limited_and_do_not_hold_up_other_connections(manager, receiver, monkeypatch):
    monkeypatch.setattr(conn_manager, "ENDPOINT_ATTACH_WAIT", BOUND_BEYOND_TEST_GUARDS)
    monkeypatch.setattr(manager, "endpoint_attach_waiters", threading.BoundedSemaphore(1))
    silent = _incoming(manager)
    other = _incoming(manager, expired=True)

    with ThreadGroup(silent.handshake_done) as workers:
        workers.start(manager.process_frame_task, silent, _data_frame())
        assert silent.handshake_done.waiting.wait(WAIT_TIMEOUT), "the DATA frame did not wait for the handshake"

        manager.process_frame_task(other, _data_frame())
        assert other.handshake_done.timeouts == [], "a frame beyond the limit waited"
        receiver.process_message.assert_not_called()

        manager.process_frame_task(other, _handshake_frame(Types.HELLO))
        manager.process_frame_task(other, _data_frame())
        receiver.process_message.assert_called_once()
        assert receiver.process_message.call_args.args[1] is other.conn

    late = _incoming(manager, expired=True)
    manager.process_frame_task(late, _data_frame())
    assert late.handshake_done.timeouts == [BOUND_BEYOND_TEST_GUARDS], "the waiter slot was not returned"


def test_one_connection_without_handshake_holds_two_waiting_frames(manager, receiver, monkeypatch):
    monkeypatch.setattr(conn_manager, "ENDPOINT_ATTACH_WAIT", BOUND_BEYOND_TEST_GUARDS)
    silent = _incoming(manager)

    with ThreadGroup(silent.handshake_done) as workers:
        _process_data_before_the_attach(manager, workers, silent, conn_manager.MAX_ENDPOINT_ATTACH_WAITERS)

        assert len(silent.handshake_done.timeouts) == WAITING_FRAMES_PER_CONNECTION
        receiver.process_message.assert_not_called()
        assert not silent.conn.closed


def test_every_data_frame_processed_during_the_attach_is_delivered(manager, receiver, monkeypatch):
    monkeypatch.setattr(conn_manager, "ENDPOINT_ATTACH_WAIT", BOUND_BEYOND_TEST_GUARDS)
    incoming = _incoming(manager)
    attaching, attach_released = _gate_attach(manager, monkeypatch)
    frames = WAITING_FRAMES_PER_CONNECTION + 2

    with ThreadGroup(attach_released) as workers:
        workers.start(manager.process_frame_task, incoming, _handshake_frame(Types.HELLO))
        assert attaching.wait(WAIT_TIMEOUT), "the handshake did not reach the attach"

        _process_data_before_the_attach(manager, workers, incoming, frames)
        receiver.process_message.assert_not_called()
        attach_released.set()

    assert receiver.process_message.call_count == frames


def test_a_connection_whose_wait_ran_out_holds_no_waiting_frame(manager, receiver, monkeypatch):
    monkeypatch.setattr(conn_manager, "ENDPOINT_ATTACH_WAIT", BOUND_BEYOND_TEST_GUARDS)
    silent = _incoming(manager)
    waits = silent.handshake_done.timeouts

    with ThreadGroup(silent.handshake_done) as workers:
        waiting = [
            workers.start(manager.process_frame_task, silent, _data_frame())
            for _ in range(WAITING_FRAMES_PER_CONNECTION)
        ]
        wait_for(lambda: len(waits) == len(waiting), message="the DATA frames did not wait for the handshake")

        silent.handshake_done.expire()
        for worker in waiting:
            join_thread(worker)

        manager.process_frame_task(silent, _data_frame())
        assert len(waits) == len(waiting), "a frame waited on a connection whose wait had run out"
        receiver.process_message.assert_not_called()
        assert not silent.conn.closed

        manager.process_frame_task(silent, _handshake_frame(Types.HELLO))
        manager.process_frame_task(silent, _data_frame(b"after the late handshake"))
        receiver.process_message.assert_called_once()
        assert bytes(receiver.process_message.call_args.args[3].payload) == b"after the late handshake"


def test_data_racing_its_attach_is_delivered_while_a_connection_without_handshake_waits(manager, receiver, monkeypatch):
    monkeypatch.setattr(conn_manager, "ENDPOINT_ATTACH_WAIT", BOUND_BEYOND_TEST_GUARDS)
    silent = _incoming(manager)
    incoming = _incoming(manager)
    attaching, attach_released = _gate_attach(manager, monkeypatch)

    with ThreadGroup(attach_released, silent.handshake_done) as workers:
        _process_data_before_the_attach(manager, workers, silent, conn_manager.MAX_ENDPOINT_ATTACH_WAITERS)
        assert silent.handshake_done.waiting.is_set()

        workers.start(manager.process_frame_task, incoming, _handshake_frame(Types.HELLO))
        assert attaching.wait(WAIT_TIMEOUT), "the handshake did not reach the attach"
        data_worker = workers.start(manager.process_frame_task, incoming, _data_frame(b"first request"))
        wait_for(
            lambda: incoming.handshake_done.waiting.is_set() or not data_worker.is_alive(),
            message="the DATA frame neither waited for the attach nor ended",
        )
        attach_released.set()
        join_thread(data_worker)

        receiver.process_message.assert_called_once()
        endpoint, connection, _, message = receiver.process_message.call_args.args
        assert (endpoint.name, connection, bytes(message.payload)) == (PEER, incoming.conn, b"first request")


def test_the_waiter_limits_leave_frame_workers_for_handshakes_and_waiters_for_other_connections():
    assert 0 < conn_manager.MAX_ENDPOINT_ATTACH_WAITERS < conn_manager.FRAME_THREAD_POOL_SIZE
    assert 0 < sfm_conn.MAX_HANDSHAKE_WAITERS < conn_manager.MAX_ENDPOINT_ATTACH_WAITERS
    assert sfm_conn.MAX_HANDSHAKE_WAITERS == WAITING_FRAMES_PER_CONNECTION
