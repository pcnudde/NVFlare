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

"""How a server job process supervises its run: what ends the run, and what bounds its end sequence."""

import threading
from contextlib import contextmanager
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import Mock

import pytest

from nvflare.apis.client import Client
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_component import FLComponent
from nvflare.apis.fl_constant import FLContextKey, MachineStatus, ReservedTopic, ServerCommandNames
from nvflare.apis.fl_context import FLContextManager
from nvflare.apis.utils.event import fire_event_to_components
from nvflare.apis.utils.reliable_message import ReliableMessage
from nvflare.fuel.f3.cellnet.defs import ReturnCode
from nvflare.fuel.f3.cellnet.utils import make_reply
from nvflare.fuel.f3.streaming.download_service import DownloadService
from nvflare.private.defs import JobProcessReplyKey
from nvflare.private.fed.server import fed_server, server_runner
from nvflare.private.fed.server.fed_server import FederatedServer
from nvflare.private.fed.server.parent_link import ParentLink
from nvflare.private.fed.server.server_app_runner import ServerAppRunner
from nvflare.private.fed.server.server_engine import ServerEngine
from nvflare.private.fed.server.server_engine_internal_spec import EngineInfo
from nvflare.private.fed.server.server_json_config import WorkFlow
from nvflare.private.fed.server.server_runner import ServerRunnerConfig
from nvflare.private.fed.utils.end_cause import EndOutcome, EndReason
from tests.timing_utils import WAIT_TIMEOUT, CheckedThread, ManualClock, ThreadGroup, isolate_time, wait_for

JOB_ID = "job-1"
# A probe period that never elapses in a test: whatever ends the run must wake the supervision by itself.
NO_PROBE_TICK = 3600.0
FAST_PROBES = 0.01
STOPPED_BY_ADMIN = (EndOutcome.ABORTED, EndReason.STOP_REQUESTED, "aborted by admin")


class _DaemonThreads(ThreadGroup):
    """A thread group whose threads, and the threads that they start, are daemons.

    A thread that a regression leaves blocked fails its test and does not keep the test process alive.
    """

    def start(self, target, *args):
        thread = CheckedThread(target=target, args=args, daemon=True)
        thread.start()
        self.threads.append(thread)
        return thread


class _Events(FLComponent):
    """Records the events of the run and reacts once to the events a test names."""

    def __init__(self):
        super().__init__()
        self.seen = []
        self.reactions = {}

    def handle_event(self, event_type, fl_ctx):
        self.seen.append(event_type)
        reaction = self.reactions.pop(event_type, None)
        if reaction:
            reaction()


class _Asked(NamedTuple):
    topic: str
    cause_was_set: bool


class _Parent:
    """The parent's end of the job cell: notes each request and answers it with the payload the test scripted."""

    def __init__(self, end_cause):
        self._end_cause = end_cause
        self.asked = []
        self.reports = []
        self.answer = lambda cause_was_set: None

    def send_request(self, target, channel, topic, request, timeout, optional):
        asked = _Asked(topic, self._end_cause.is_set())
        self.asked.append(asked)
        if topic == ServerCommandNames.UPDATE_RUN_STATUS:
            self.reports.append(request.payload)
        return make_reply(ReturnCode.OK, "", self.answer(asked.cause_was_set))

    def asked_before_the_cause(self):
        return [asked for asked in self.asked if not asked.cause_was_set]

    def asked_after_the_cause(self):
        return [asked for asked in self.asked if asked.cause_was_set]


class _ServerJob:
    """A server job process without its cell: the real server and runner, on an engine that notes what they ask.

    With a ``clock``, the time that bounds the end sequence moves only when the test advances that clock.
    """

    def __init__(self, monkeypatch, probe_period, clock=None):
        self.clock = clock
        self.events = _Events()
        self.controller = Mock(name="controller")
        self.workflow_entered = threading.Event()
        self.release_workflow = threading.Event()
        self.release_end_sequence = threading.Event()
        self.run_thread_awaited = run_thread_awaited = threading.Event()
        self.run_threads = run_threads = []
        self.waits_for_run_thread = waits_for_run_thread = []

        class NotedThread(threading.Thread):
            def start(self):
                run_threads.append(self)
                super().start()

            def join(self, timeout=None):
                waits_for_run_thread.append(timeout)
                run_thread_awaited.set()
                if clock is not None and timeout is not None:
                    # The timeout is time on the clock of the test: the real wait only lets the other threads run.
                    timeout = min(timeout, FAST_PROBES)
                super().join(timeout)

        clients = [Client("site-1", "token-1"), Client("site-2", "token-2")]
        self.engine = Mock(spec=ServerEngine)
        self.engine.engine_info = EngineInfo()
        self.engine.job_roster = None
        self.engine.new_context.side_effect = FLContextManager(
            engine=self.engine, identity_name="server", job_id=JOB_ID, private_stickers={FLContextKey.JOB_META: {}}
        ).new_context
        self.engine.get_participating_clients.return_value = {client.token: client for client in clients}
        self.engine.fire_event.side_effect = lambda event_type, fl_ctx: fire_event_to_components(
            event_type, [self.events, self.server.server_runner], fl_ctx
        )

        monkeypatch.setattr(fed_server, "ServerEngine", Mock(return_value=self.engine))
        monkeypatch.setattr(fed_server, "Workspace", Mock())
        monkeypatch.setattr(fed_server, "threading", SimpleNamespace(**{**vars(threading), "Thread": NotedThread}))
        if clock is not None:
            monkeypatch.setattr(fed_server, "time", clock)
        self.server = FederatedServer(project_name="project", args=Mock(), check_engine_frequency=probe_period)
        self.server.create_run_manager = Mock()
        self.server.runner_config = ServerRunnerConfig(
            heartbeat_timeout=600,
            task_request_interval=0.1,
            workflows=[WorkFlow("wf-0", self.controller)],
            task_data_filters={},
            task_result_filters={},
            handlers=[],
            components={},
        )

    def connect_parent(self):
        parent = _Parent(self.server.end_cause)
        self.server.parent_link = ParentLink(parent, JOB_ID, self.server.end_cause, self.server.stop_run)
        return parent

    def hold_workflow(self):
        """Makes the workflow keep the run thread until the test is over, whatever the abort signal says."""

        def control_flow(abort_signal, fl_ctx):
            self.workflow_entered.set()
            self.release_workflow.wait()

        self.controller.control_flow.side_effect = control_flow

    def hold_end_sequence_until_awaited(self):
        """Makes the end sequence last until the supervision waits for the run thread."""
        self.engine.send_aux_request.side_effect = lambda **request: self.run_thread_awaited.wait()

    def hold_end_sequence(self):
        """Makes the end sequence last until the test releases it."""
        self.engine.send_aux_request.side_effect = lambda **request: self.release_end_sequence.wait()

    @contextmanager
    def supervised(self):
        """Runs ``start_run`` on a thread, as the main thread of the process does.

        At the end the run is stopped, also when the stop of the server does not reach it, and a run thread that
        was left behind is released and joined.
        """
        try:
            with _DaemonThreads(self.release_workflow, self.release_end_sequence, self.run_thread_awaited) as threads:
                try:
                    yield threads.start(self.server.start_run, JOB_ID, "run-root", Mock(), Mock())
                finally:
                    self._stop_the_run()
        finally:
            for run_thread in self.run_threads:
                threading.Thread.join(run_thread, WAIT_TIMEOUT)
                assert not run_thread.is_alive(), "the run thread did not end"

    def _stop_the_run(self):
        """Stops the run as the server does and, in case that does not reach the run, by its abort signal."""
        try:
            self.server.stop_run(EndOutcome.ABORTED, EndReason.STOP_REQUESTED, "the test is over")
        finally:
            runner = self.server.server_runner
            if runner is not None:
                runner.abort_signal.trigger(True)

    def end_sequence_has_the_orphan_grace(self):
        return pytest.approx(FederatedServer.ORPHAN_END_GRACE) in self.waits_for_run_thread

    def run_thread_is_alive(self):
        (run_thread,) = self.run_threads
        return run_thread.is_alive()

    def run_to_end(self):
        with self.supervised() as main:
            _wait_for_return(main)

    def cause(self):
        cause = self.server.end_cause
        return cause.outcome, cause.reason, cause.detail

    def aux_topics(self):
        return [call.kwargs["topic"] for call in self.engine.send_aux_request.call_args_list]

    def run_status(self):
        return self.engine.engine_info.status


def _wait_for_return(main):
    main.join(WAIT_TIMEOUT)
    assert not main.is_alive(), "start_run did not return"
    main.raise_if_failed()


@pytest.fixture(autouse=True)
def process_wide_services(monkeypatch):
    """ReliableMessage and DownloadService keep process-wide state: the runner gets stand-ins for both."""
    monkeypatch.setattr(server_runner, "ReliableMessage", Mock(spec=ReliableMessage))
    monkeypatch.setattr(server_runner, "DownloadService", Mock(spec=DownloadService))


@pytest.fixture
def server_job(monkeypatch):
    return _ServerJob(monkeypatch, probe_period=NO_PROBE_TICK)


@pytest.fixture
def probing_server_job(monkeypatch):
    return _ServerJob(monkeypatch, probe_period=FAST_PROBES, clock=ManualClock())


def _exit_the_interpreter(*_):
    raise SystemExit(3)


@pytest.mark.parametrize("raised_by", ["workflow", "end_run_handler"])
def test_run_loop_ends_when_run_raises_system_exit(raised_by, server_job):
    if raised_by == "workflow":
        server_job.controller.control_flow.side_effect = _exit_the_interpreter
    else:
        server_job.events.reactions[EventType.END_RUN] = _exit_the_interpreter

    server_job.run_to_end()

    cause = server_job.server.end_cause
    if raised_by == "workflow":
        assert (cause.outcome, cause.reason) == (EndOutcome.EXECUTION_EXCEPTION, EndReason.RUNNER_FAILED)
        assert "SystemExit" in cause.detail
        server_job.controller.communicator.finalize_run.assert_called_once()
    else:
        assert (cause.outcome, cause.reason) == (EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE)
        assert cause.late_error.startswith(f"{EndReason.RUNNER_FAILED}: ") and "SystemExit" in cause.late_error
    assert cause.failed
    assert server_job.events.seen[-1] == EventType.END_RUN
    assert server_job.aux_topics() == [ReservedTopic.END_RUN]
    assert server_job.run_status() == MachineStatus.STOPPED


def test_stop_before_runner_is_published_skips_the_run(server_job):
    assert server_job.server.server_runner is None
    assert server_job.server.stop_run(*STOPPED_BY_ADMIN)

    server_job.run_to_end()

    assert server_job.events.seen == []
    assert server_job.controller.mock_calls == []
    assert server_job.aux_topics() == [ReservedTopic.END_RUN]
    assert server_job.cause() == STOPPED_BY_ADMIN
    assert server_job.server.server_runner.abort_signal.triggered
    assert server_job.run_status() == MachineStatus.STOPPED


def test_stop_without_a_detail_is_recorded(server_job):
    assert server_job.server.stop_run(EndOutcome.ABORTED, EndReason.STOP_REQUESTED, None)

    assert server_job.cause() == (EndOutcome.ABORTED, EndReason.STOP_REQUESTED, "")


def test_stop_during_the_run_ends_it_without_a_probe_tick(server_job):
    def wait_for_the_abort_signal(abort_signal, fl_ctx):
        server_job.workflow_entered.set()
        abort_signal.wait()

    server_job.controller.control_flow.side_effect = wait_for_the_abort_signal

    with server_job.supervised() as main:
        assert server_job.workflow_entered.wait(WAIT_TIMEOUT), "the workflow did not start"
        assert server_job.run_status() == MachineStatus.STARTED

        assert server_job.server.stop_run(*STOPPED_BY_ADMIN)

        _wait_for_return(main)

    assert server_job.cause() == STOPPED_BY_ADMIN
    assert server_job.events.seen[-1] == EventType.END_RUN
    assert server_job.aux_topics() == [ReservedTopic.END_RUN]
    assert server_job.run_status() == MachineStatus.STOPPED


def test_parent_loss_during_boot_is_kept(server_job, monkeypatch):
    monkeypatch.setattr(isolate_time(monkeypatch, fed_server), "monotonic", lambda: 1000.0)
    parent = server_job.connect_parent()
    server_job.hold_end_sequence_until_awaited()
    ServerAppRunner(server_job.server).stop()

    server_job.run_to_end()

    assert server_job.events.seen == []
    assert server_job.controller.mock_calls == []
    assert server_job.aux_topics() == [ReservedTopic.END_RUN]
    assert server_job.cause() == (EndOutcome.ABORTED, EndReason.PARENT_LOST, "parent process is gone")
    assert parent.asked == []
    assert server_job.waits_for_run_thread == [FederatedServer.ORPHAN_END_GRACE]


def test_parent_loss_after_stop_request_bounds_the_end_sequence(probing_server_job):
    job = probing_server_job
    parent = job.connect_parent()
    job.hold_workflow()

    with job.supervised() as main:
        assert job.workflow_entered.wait(WAIT_TIMEOUT), "the workflow did not start"
        wait_for(parent.asked_before_the_cause, message="the parent was not asked while the run went on")
        job.server.stop_run(*STOPPED_BY_ADMIN)
        assert job.run_thread_awaited.wait(WAIT_TIMEOUT), "the end sequence was not awaited"

        job.clock.advance(FederatedServer.ORPHAN_END_GRACE + 1)
        asked = len(parent.asked)
        # Two more: the first may have been on its way when the clock moved.
        wait_for(
            lambda: not main.is_alive() or len(parent.asked) >= asked + 2,
            message="the parent was no longer asked during the end sequence",
        )
        assert main.is_alive(), "the end sequence was cut short although the parent owns the job"

        job.server.parent_link.parent_lost()
        wait_for(job.end_sequence_has_the_orphan_grace, message="the end sequence did not get the orphan grace")
        job.clock.advance(FederatedServer.ORPHAN_END_GRACE)

        _wait_for_return(main)
        assert job.run_thread_is_alive(), "the held workflow ended: nothing was left for the grace to bound"

    assert job.cause() == STOPPED_BY_ADMIN


def test_not_tracked_reply_during_end_arms_the_grace(probing_server_job):
    job = probing_server_job
    parent = job.connect_parent()
    not_tracked = {JobProcessReplyKey.STOP: EndReason.NOT_TRACKED, JobProcessReplyKey.DETAIL: "no such job"}
    parent.answer = lambda cause_was_set: not_tracked if cause_was_set else None
    job.hold_workflow()

    with job.supervised() as main:
        assert job.workflow_entered.wait(WAIT_TIMEOUT), "the workflow did not start"
        job.server.stop_run(*STOPPED_BY_ADMIN)
        wait_for(job.end_sequence_has_the_orphan_grace, message="the end sequence did not get the orphan grace")
        job.clock.advance(FederatedServer.ORPHAN_END_GRACE)

        _wait_for_return(main)
        assert job.run_thread_is_alive(), "the held workflow ended: nothing was left for the grace to bound"

    assert job.server.parent_link.owner_gone.is_set()
    assert parent.asked_after_the_cause() == [(ServerCommandNames.HEARTBEAT, True)]
    assert job.cause() == STOPPED_BY_ADMIN


def test_report_is_sent_when_cause_is_set_not_on_a_tick(server_job):
    parent = server_job.connect_parent()
    server_job.hold_end_sequence()

    with server_job.supervised() as main:
        wait_for(lambda: parent.reports, message="the parent was not told the outcome when the workflows returned")
        assert server_job.run_thread_is_alive(), "the end sequence was over before the report: nothing was held"
        assert main.is_alive()
        assert parent.asked_before_the_cause() == [], "the probe period must not have elapsed"

        server_job.release_end_sequence.set()
        _wait_for_return(main)

    (report,) = parent.reports
    assert (report["outcome"], report["reason"]) == (EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE)
    assert parent.asked_after_the_cause() == [(ServerCommandNames.UPDATE_RUN_STATUS, True)]
    assert server_job.aux_topics() == [ReservedTopic.END_RUN]
