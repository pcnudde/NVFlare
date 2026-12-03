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

import inspect
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from nvflare.apis.event_type import EventType
from nvflare.apis.filter import Filter
from nvflare.apis.fl_component import FLComponent
from nvflare.apis.fl_constant import (
    AdminCommandNames,
    ConfigVarName,
    FilterKey,
    FLContextKey,
    ReservedKey,
    ReservedTopic,
    ReturnCode,
    ServerCommandKey,
    ServerCommandNames,
    TaskResultReceipt,
)
from nvflare.apis.fl_context import FLContext
from nvflare.apis.fl_exception import UnsafeJobError
from nvflare.apis.shareable import ReservedHeaderKey, Shareable, make_reply
from nvflare.apis.signal import Signal
from nvflare.apis.task_launcher_spec import TaskExecutionInterrupted
from nvflare.apis.utils.event import fire_event_to_components
from nvflare.apis.utils.reliable_message import ReliableMessage
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey
from nvflare.fuel.f3.cellnet.defs import ReturnCode as CellReturnCode
from nvflare.fuel.f3.message import Message as CellMessage
from nvflare.fuel.utils import fobs
from nvflare.private.admin_defs import Message as AdminMessage
from nvflare.private.defs import (
    ClientEndReason,
    JobOutcomeMsgKey,
    RequestHeader,
    SpecialTaskName,
    TaskConstant,
    TrainingTopic,
)
from nvflare.private.fed.client.admin_commands import AbortCommand
from nvflare.private.fed.client.client_app_runner import ClientAppRunner
from nvflare.private.fed.client.client_engine_executor_spec import TaskAssignment
from nvflare.private.fed.client.client_engine_internal_spec import ClientEngineInternalSpec
from nvflare.private.fed.client.client_executor import JobExecutor
from nvflare.private.fed.client.client_runner import (
    _TASK_CHECK_RESULT_OK,
    _TASK_CHECK_RESULT_TASK_GONE,
    _TASK_CHECK_RESULT_TRY_AGAIN,
    ClientRunner,
    ClientRunnerConfig,
    TaskRouter,
)
from nvflare.private.fed.client.client_status import ClientStatus
from nvflare.private.fed.client.training_cmds import AbortAppProcessor, NotifyJobStatusProcessor
from nvflare.private.fed.utils.end_cause import EndOutcome, ProcessEndCause
from nvflare.private.json_configer import ConfigError
from nvflare.widgets.info_collector import GroupInfoCollector, InfoCollector
from tests.client_executor_test_utils import (
    ControlledRuntime,
    outcome_messages,
    owned_monitors,
    register_run,
    server_reply,
)
from tests.timing_utils import WAIT_TIMEOUT, ManualClock, ThreadGroup, isolate_time, join_thread, wait_for
from tests.worker_process_utils import fed_client_with_parent, notifications, notified_statuses, status_reply

# A runner that sleeps through a wait ends a whole interval after the stop; one that is interrupted
# ends at once. Half an interval tells the two apart on a loaded machine.
_WAIT_INTERVAL = 2.0
_STOP_BOUND = _WAIT_INTERVAL / 2

_SYNC_RETRY_INTERVAL = 0.5
_SYNC_TIMEOUTS = {ConfigVarName.RUNNER_SYNC_TIMEOUT: 2.0, ConfigVarName.MAX_RUNNER_SYNC_TIMEOUT: 60.0}


class _ScriptedStop(Signal):
    """A run abort signal whose waits return at once, as if their timeout had passed.

    The stop arrives during the wait numbered ``stop_during_wait``; None means it never arrives.
    """

    def __init__(self, stop_during_wait=None):
        super().__init__()
        self.waits = []
        self._stop_during_wait = stop_during_wait

    def wait(self, timeout=None):
        self.waits.append(timeout)
        if len(self.waits) == self._stop_during_wait:
            self.trigger(True)
        return self.triggered


class _StopRunner:
    """Lets ThreadGroup end a runner call that is still waiting when a test fails."""

    def __init__(self, runner):
        self._runner = runner

    def set(self):
        self._runner.run_abort_signal.trigger(True)


class _TimedCall:
    """Runs a runner call on an owned thread and records what it returned and when."""

    def __init__(self, group, target, *args):
        self.result = None
        self.ended_at = None
        self._thread = group.start(self._call, target, *args)

    def _call(self, target, *args):
        self.result = target(*args)
        self.ended_at = time.monotonic()

    def join(self):
        join_thread(self._thread)


def _runner():
    runner = ClientRunner.__new__(ClientRunner)
    runner.task_router = TaskRouter()
    runner.task_data_filters = {}
    runner.task_result_filters = {}
    runner.default_task_fetch_interval = 0.5
    runner.parent_target = "server"
    runner.job_id = "job-1"
    runner.engine = MagicMock()
    runner.run_abort_signal = Signal()
    runner.end_cause = ProcessEndCause()
    runner._run_abort_requested = False
    runner._end_run_state = threading.local()
    runner.task_lock = threading.Lock()
    runner.running_tasks = {}
    runner.task_check_timeout = 5.0
    runner.task_check_interval = 0.0
    runner.get_task_timeout = 5.0
    runner.submit_task_result_timeout = 5.0
    runner.log_debug = MagicMock()
    runner.log_info = MagicMock()
    runner.log_error = MagicMock()
    runner.log_exception = MagicMock()
    runner.fire_event = MagicMock()
    return runner


def _cause(runner):
    return runner.end_cause.outcome, runner.end_cause.reason


def _started_runner(events=None):
    """A runner whose run starts at once; ``events`` gets "end sequence" when its end-run events are fired."""
    runner = _runner()
    runner.init_run = MagicMock(return_value=True)
    runner._send_job_heartbeat = MagicMock()
    runner.end_run_events_sequence = MagicMock()
    if events is not None:
        runner.end_run_events_sequence.side_effect = lambda: events.append("end sequence")
    return runner


def _run(runner, **callbacks):
    with (
        patch("nvflare.private.fed.client.client_runner.add_job_audit_event", return_value="audit-id"),
        patch("nvflare.private.fed.client.client_runner.ReliableMessage.shutdown"),
        patch("nvflare.private.fed.client.client_runner.DownloadService.shutdown"),
    ):
        return runner.run("/app", SimpleNamespace(), **callbacks)


def test_loop_exception_reports_runner_failed():
    events = []
    runner = _started_runner(events)
    runner._try_run = MagicMock(side_effect=OSError("connection to the parent is closed"))

    _run(runner, on_end=lambda: events.append(("end reported", _cause(runner))))

    # The failure is the recorded cause when the end is reported, and that comes before any END_RUN handler.
    assert events == [
        ("end reported", (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.RUNNER_FAILED)),
        "end sequence",
    ]
    assert "connection to the parent is closed" in runner.end_cause.detail
    assert runner.run_abort_signal.triggered
    assert runner._run_abort_requested is False


def test_system_exit_in_task_loop_is_reported_and_returns():
    runner = _started_runner()
    runner.engine.new_context.side_effect = _context_of_job_task
    runner.engine.get_task_assignment.return_value = _task()
    executor = MagicMock()
    executor.execute.side_effect = SystemExit(1)
    runner.task_router.add_executor(["train"], executor)
    app = ClientAppRunner(end_cause=runner.end_cause)
    app.create_client_runner = MagicMock(return_value=runner)
    app.start_command_agent = MagicMock()
    app.sync_up_parents_process = MagicMock()
    client = fed_client_with_parent()

    with (
        patch("nvflare.private.fed.client.client_runner.add_job_audit_event", return_value="audit-id"),
        patch("nvflare.private.fed.client.client_runner.ReliableMessage.shutdown"),
        patch("nvflare.private.fed.client.client_runner.DownloadService.shutdown"),
    ):
        # The exit request of task code does not leave the run: the process ends in its normal way.
        app.start_run(
            "/app",
            SimpleNamespace(job_id="job-1", sp_target="server", sp_scheme="grpc"),
            "config",
            client,
            True,
            [],
        )

    assert _cause(runner) == (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.RUNNER_FAILED)
    assert "SystemExit" in runner.end_cause.detail
    assert runner.run_abort_signal.triggered
    executor.execute.assert_called_once()
    runner.end_run_events_sequence.assert_called_once()
    assert notified_statuses(client) == [ClientStatus.STARTED, ClientStatus.READY, ClientStatus.STOPPED]
    report = notifications(client)[-1].body
    assert (report["outcome"], report["reason"]) == (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.RUNNER_FAILED)


def _app_of_launch(end_cause, launch_id):
    """The app runner of the client job process of one launch; the launch id is given where it is taken."""
    takes_launch_id = "launch_id" in inspect.signature(ClientAppRunner.__init__).parameters
    return ClientAppRunner(end_cause=end_cause, **({"launch_id": launch_id} if takes_launch_id else {}))


def test_report_precedes_end_run_handlers(tmp_path, monkeypatch):
    """The client parent and the server know how the run ended while an END_RUN handler still runs."""
    in_end_sequence, leave_end_sequence = threading.Event(), threading.Event()

    def end_sequence():
        in_end_sequence.set()
        leave_end_sequence.wait()  # Handlers of the end of the run are component code: they can take long.

    runner = _started_runner()
    runner._try_run = MagicMock(side_effect=OSError("connection to the server is closed"))
    runner.end_run_events_sequence.side_effect = end_sequence

    with owned_monitors(monkeypatch):
        parent = MagicMock(client_name="site-1")
        parent.send_request_before_shutdown.return_value = server_reply()
        executor = JobExecutor(client=parent, startup="startup")
        runtime = ControlledRuntime()
        run = register_run(executor, "job-1", runtime, launch_id="launch-1", workspace=str(tmp_path))
        run.start_monitor()
        engine = MagicMock(spec=ClientEngineInternalSpec)
        engine.notify_job_status.side_effect = executor.notify_job_status

        def parent_answers(**request):
            reply = CellMessage(payload=NotifyJobStatusProcessor().process(request["request"].payload, engine))
            reply.set_header(MessageHeaderKey.RETURN_CODE, CellReturnCode.OK)
            return reply

        app = _app_of_launch(runner.end_cause, "launch-1")
        app.create_client_runner = MagicMock(return_value=runner)
        app.start_command_agent = MagicMock()
        app.sync_up_parents_process = MagicMock()
        job_args = SimpleNamespace(job_id="job-1", sp_target="server", sp_scheme="grpc")

        def client_job():
            with (
                patch("nvflare.private.fed.client.client_runner.ReliableMessage.shutdown"),
                patch("nvflare.private.fed.client.client_runner.DownloadService.shutdown"),
            ):
                app.start_run("/app", job_args, "config", fed_client_with_parent(parent_answers), True, [])

        with ThreadGroup(leave_end_sequence, runtime.exited) as threads:
            job = threads.start(client_job)
            assert in_end_sequence.wait(WAIT_TIMEOUT)

            assert run.checked_in
            assert run.report is not None, "the client parent has no report while an END_RUN handler runs"
            outcome, reason, detail = run.report
            assert (outcome, reason) == (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.RUNNER_FAILED)
            assert "connection to the server is closed" in detail
            wait_for(lambda: run.early_outcome_sent)
            (told,) = outcome_messages(parent)
            assert (told[JobOutcomeMsgKey.OUTCOME], told[JobOutcomeMsgKey.REASON]) == (outcome, reason)
            assert told[JobOutcomeMsgKey.FINAL] is False
            assert job.is_alive()

            leave_end_sequence.set()
            join_thread(job)
            runtime.exit(0)
            join_thread(run.monitor)
        assert [message[JobOutcomeMsgKey.FINAL] for message in outcome_messages(parent)] == [False, True]


def test_failing_end_callback_does_not_skip_the_end_sequence():
    runner = _started_runner()
    runner._try_run = lambda: runner.abort("stop")

    _run(runner, on_end=MagicMock(side_effect=RuntimeError("parent unreachable")))

    runner.end_run_events_sequence.assert_called_once()
    runner.log_exception.assert_called_once()


def test_run_that_already_has_an_end_cause_is_not_started():
    events = []
    runner = _started_runner(events)
    runner._try_run = MagicMock()
    runner.end_cause.set(EndOutcome.ABORTED, ClientEndReason.PARENT_LOST, "client parent process is gone")
    ready, ended = MagicMock(), MagicMock()

    with patch("nvflare.private.fed.client.client_runner.DownloadService.shutdown") as download_shutdown:
        runner.run("/app", SimpleNamespace(), on_ready=ready, on_end=ended)

    runner.init_run.assert_not_called()
    runner._try_run.assert_not_called()
    ready.assert_not_called()
    ended.assert_not_called()
    assert events == []
    runner.engine.shutdown_streamer.assert_called_once()
    download_shutdown.assert_called_once()


def _end_by_server_request(runner):
    runner._handle_end_run(ReservedTopic.END_RUN, Shareable(), FLContext())


def _end_by_end_run_task(runner):
    runner.engine.get_task_assignment.return_value = _task(SpecialTaskName.END_RUN)
    runner.fetch_and_run_one_task(FLContext())


def _end_by_stop(runner):
    runner.abort("job aborted by the client parent")


def _end_by_panic(runner):
    fl_ctx = FLContext()
    fl_ctx.set_prop(FLContextKey.EVENT_DATA, "training monitor failed", private=True, sticky=False)
    runner.handle_event(EventType.FATAL_SYSTEM_ERROR, fl_ctx)


def _end_by_component_signal(runner):
    runner.run_abort_signal.trigger(True)


@pytest.mark.parametrize(
    "end, expected_cause, expected_detail, abort_requested",
    [
        (_end_by_server_request, (EndOutcome.COMPLETED, ClientEndReason.RUN_ENDED), "", False),
        (_end_by_end_run_task, (EndOutcome.COMPLETED, ClientEndReason.RUN_ENDED), "", False),
        (
            _end_by_stop,
            (EndOutcome.ABORTED, ClientEndReason.STOP_REQUESTED),
            "job aborted by the client parent",
            True,
        ),
        (
            _end_by_panic,
            (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.FATAL_SYSTEM_ERROR),
            "training monitor failed",
            True,
        ),
        (
            _end_by_component_signal,
            (EndOutcome.ABORTED, ClientEndReason.STOP_REQUESTED),
            "run abort signal triggered by a component",
            False,
        ),
    ],
    ids=["server_request", "end_run_task", "stop", "panic", "component_signal"],
)
def test_each_way_to_end_the_run_records_its_cause(end, expected_cause, expected_detail, abort_requested):
    runner = _started_runner()
    runner._try_run = lambda: end(runner)
    causes_at_end = []

    _run(runner, on_end=lambda: causes_at_end.append(_cause(runner)))

    assert causes_at_end == [expected_cause]
    assert runner.end_cause.detail == expected_detail
    assert runner.run_abort_signal.triggered
    assert runner._run_abort_requested is abort_requested
    runner.end_run_events_sequence.assert_called_once()


def test_system_panic_in_cj_component_sets_failure_end_cause():
    events = []
    runner = _started_runner(events)
    component = FLComponent()
    engine = MagicMock()
    engine.fire_event.side_effect = lambda event_type, ctx: fire_event_to_components(event_type, [runner], ctx)
    fl_ctx = FLContext()
    fl_ctx.set_prop(ReservedKey.ENGINE, engine, private=True, sticky=False)
    runner._try_run = lambda: component.system_panic("no usable GPU on this site", fl_ctx)

    _run(runner, on_end=lambda: events.append(runner.end_cause.to_dict()))

    # What the client parent is told when the run ends, before any END_RUN handler: a failure, not a clean end.
    report = events[0]
    assert (report["outcome"], report["reason"]) == (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.FATAL_SYSTEM_ERROR)
    assert report["detail"] == "no usable GPU on this site"
    assert events[1:] == ["end sequence"]


def test_abort_reason_header_reaches_the_cj():
    """Why the server stops a job travels with the stop: to the client parent, the client job and its end cause."""
    client = MagicMock()
    client.cell.get_fqcn.return_value = "site-1"
    executor = JobExecutor(client=client, startup="startup")
    register_run(executor, "job-1", MagicMock(), status=ClientStatus.STARTED)
    engine = MagicMock(spec=ClientEngineInternalSpec)
    engine.stop_job.side_effect = executor.stop_job
    request = AdminMessage(topic=TrainingTopic.ABORT, body="")
    request.set_header(RequestHeader.JOB_ID, "job-1")
    request.set_header(RequestHeader.REASON, "aborted by admin@example.org")

    AbortAppProcessor().process(request, engine)

    told = client.cell.fire_and_forget.call_args.kwargs
    assert (told["targets"], told["topic"]) == ("site-1.job-1", AdminCommandNames.ABORT)
    runner = _runner()
    fl_ctx = FLContext()
    fl_ctx.set_prop(FLContextKey.RUNNER, runner, private=True, sticky=False)
    AbortCommand().process(told["message"].payload, fl_ctx)

    assert _cause(runner) == (EndOutcome.ABORTED, ClientEndReason.STOP_REQUESTED)
    assert runner.end_cause.detail == "aborted by admin@example.org"


def test_first_end_cause_is_kept():
    runner = _runner()

    _end_by_panic(runner)
    _end_by_stop(runner)
    _end_by_server_request(runner)

    assert _cause(runner) == (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.FATAL_SYSTEM_ERROR)
    assert runner.end_cause.detail == "training monitor failed"


def test_end_run_before_abort_keeps_run_abort_requested():
    runner = _runner()
    fl_ctx = FLContext()
    runner.engine.new_context.return_value.__enter__.return_value = fl_ctx
    runner.check_end_run_readiness = MagicMock()

    # A job that is aborted reaches the client job twice: as the end-run request of the server job and as the
    # stop of the client parent, in either order.
    _end_by_server_request(runner)
    _end_by_stop(runner)
    runner.end_run_events_sequence()

    assert _cause(runner) == (EndOutcome.COMPLETED, ClientEndReason.RUN_ENDED)
    abort_calls = [call for call in runner.fire_event.call_args_list if call.args[0] == EventType.ABORT_TASK]
    assert len(abort_calls) == 1
    assert abort_calls[0].args[1].get_prop(FLContextKey.RUN_ABORT_REQUESTED) is True


@pytest.mark.parametrize("initialization", ["ready", "exception", "aborted", "notification-failed"])
def test_runner_notifies_readiness_only_after_successful_initialization(initialization):
    runner = _runner()
    ready = MagicMock()
    if initialization == "notification-failed":
        ready.side_effect = RuntimeError("notification failed")
    runner.end_run_events_sequence = MagicMock()

    def initialize(*_):
        ready.assert_not_called()
        if initialization == "exception":
            raise RuntimeError("initialization failed")
        if initialization == "aborted":
            runner.run_abort_signal.trigger(True)
        return True

    runner.init_run = initialize
    runner._try_run = MagicMock()
    with (
        patch("nvflare.private.fed.client.client_runner.ReliableMessage.shutdown") as reliable_shutdown,
        patch("nvflare.private.fed.client.client_runner.DownloadService.shutdown") as download_shutdown,
    ):
        if initialization == "exception":
            with pytest.raises(RuntimeError, match="initialization failed"):
                runner.run("/app", SimpleNamespace(), on_ready=ready)
        else:
            runner.run("/app", SimpleNamespace(), on_ready=ready)
    assert ready.call_count == (1 if initialization in ("ready", "notification-failed") else 0)
    if initialization != "exception":
        runner.end_run_events_sequence.assert_called_once()
        reliable_shutdown.assert_called_once()
        runner.engine.shutdown_streamer.assert_called_once()
        download_shutdown.assert_called_once()
    if initialization == "notification-failed":
        runner._try_run.assert_called_once()
        runner.log_exception.assert_called_once()


def test_cj_status_notifications_preserve_startup_abort_and_retry_without_crashing(monkeypatch):
    app = ClientAppRunner()
    runner = MagicMock()
    runner.run_abort_signal = _ScriptedStop()
    app.create_client_runner = MagicMock(return_value=runner)
    app.start_command_agent = MagicMock()
    clock = isolate_time(monkeypatch, "nvflare.private.fed.client.client_app_runner")
    now = [0]
    clock.monotonic = lambda: now[0]
    statuses = []

    def send(**kwargs):
        status = kwargs["request"].payload.get_header(RequestHeader.JOB_STATUS)
        statuses.append(status)
        now[0] += 6
        # Lose every READY acknowledgement and the first STOPPED delivery.
        if status == ClientStatus.READY or (status == ClientStatus.STOPPED and statuses.count(status) == 1):
            return status_reply(return_code=CellReturnCode.TIMEOUT)
        return status_reply()

    def run(*_, on_ready, on_end):
        assert statuses == [ClientStatus.STARTED]
        assert client.status == ClientStatus.STARTED  # Commands available during initialization.
        on_ready()
        app.end_cause.set(EndOutcome.COMPLETED, ClientEndReason.RUN_ENDED)
        on_end()

    client = fed_client_with_parent(send)
    runner.run.side_effect = run
    app.start_run(
        "/app", SimpleNamespace(job_id="job-1", sp_target="server", sp_scheme="grpc"), "config", client, True, []
    )
    # A status that the parent does not acknowledge within the retry time is given up; the run goes on. The
    # report of the end is tried once when the run ends, so that the end of the run does not wait for it.
    assert statuses == [ClientStatus.STARTED] + [ClientStatus.READY] * 3 + [ClientStatus.STOPPED]
    assert client.status == ClientStatus.STOPPED
    runner.abort.assert_not_called()

    app.report_end()  # The job process repeats the report before it exits.

    assert statuses == [ClientStatus.STARTED] + [ClientStatus.READY] * 3 + [ClientStatus.STOPPED] * 2
    app.report_end()
    assert statuses.count(ClientStatus.STOPPED) == 2  # An acknowledged report is not sent again.
    client.stop_cell.assert_not_called()  # The job cell lives until the process cleanup stops it.


@pytest.mark.parametrize(
    "return_code,payload,finished",
    [
        (CellReturnCode.OK, {ServerCommandKey.JOB_ID: "job-1", ServerCommandKey.CLIENTS: None}, True),
        (CellReturnCode.OK, {ServerCommandKey.JOB_ID: "job-1", ServerCommandKey.CLIENTS: {"site": "client"}}, False),
        (CellReturnCode.OK, {ServerCommandKey.JOB_ID: "job-1", ServerCommandKey.CLIENTS: {}}, False),
        (CellReturnCode.OK, {ServerCommandKey.JOB_ID: "other-job", ServerCommandKey.CLIENTS: None}, False),
        (CellReturnCode.OK, {ServerCommandKey.JOB_ID: "job-1"}, False),
        (CellReturnCode.OK, None, False),
        (CellReturnCode.TIMEOUT, {ServerCommandKey.JOB_ID: "job-1", ServerCommandKey.CLIENTS: None}, False),
        (CellReturnCode.UNAUTHENTICATED, {ServerCommandKey.JOB_ID: "job-1", ServerCommandKey.CLIENTS: None}, False),
    ],
)
def test_sync_failure_requires_parent_confirmation_before_finishing(monkeypatch, return_code, payload, finished):
    runner = _runner()
    ready = MagicMock()
    runner._try_run = MagicMock()
    runner.end_run_events_sequence = MagicMock()
    # A replacement whose server job has ended never enables ReliableMessage.
    monkeypatch.setattr(ReliableMessage, "_executor", None)
    monkeypatch.setattr(ReliableMessage, "_shutdown_asked", False)
    runner.get_positive_float_var = MagicMock(return_value=1)
    runner.engine.send_aux_request.return_value = {}
    cell = runner.engine.get_cell.return_value
    cell.send_request.return_value = CellMessage({MessageHeaderKey.RETURN_CODE: return_code}, payload)
    clock = isolate_time(monkeypatch, "nvflare.private.fed.client.client_runner")
    ticks = iter([0, 2])
    clock.monotonic = lambda: next(ticks)
    with (
        patch("nvflare.private.fed.client.client_runner.DownloadService.initialize"),
        patch("nvflare.private.fed.client.client_runner.DownloadService.shutdown") as download_shutdown,
    ):
        if finished:
            runner.run("/app", SimpleNamespace(), on_ready=ready)
            runner.engine.shutdown_streamer.assert_called_once()
            download_shutdown.assert_called_once()
        else:
            with pytest.raises(RuntimeError, match="cannot sync"):
                runner.init_run("/app", SimpleNamespace())
    assert runner.run_abort_signal.triggered is finished
    assert _cause(runner) == ((EndOutcome.COMPLETED, ClientEndReason.RUN_ENDED) if finished else (None, None))
    assert cell.send_request.call_args.kwargs["topic"] == ServerCommandNames.GET_CLIENTS
    ready.assert_not_called()
    runner._try_run.assert_not_called()
    runner.end_run_events_sequence.assert_not_called()
    runner.fire_event.assert_not_called()


def _runner_about_to_sync(monkeypatch, stop=None):
    runner = _runner()
    if stop is not None:
        runner.run_abort_signal = stop
    runner.engine.new_context.return_value.__enter__.return_value = FLContext()
    monkeypatch.setattr(runner, "get_positive_float_var", lambda var_name, default: _SYNC_TIMEOUTS[var_name])
    monkeypatch.setattr("nvflare.private.fed.client.client_runner.DownloadService.initialize", MagicMock())
    return runner


def _sync_clock(monkeypatch):
    clock = ManualClock(now=0.0)
    monkeypatch.setattr("nvflare.private.fed.client.client_runner.time", clock)
    return clock


def test_sync_has_no_leading_delay(monkeypatch):
    stop = _ScriptedStop()
    runner = _runner_about_to_sync(monkeypatch, stop)
    monkeypatch.setattr("nvflare.private.fed.client.client_runner.ReliableMessage.enable", MagicMock())
    clock = isolate_time(monkeypatch, "nvflare.private.fed.client.client_runner")
    sleeps = []
    clock.sleep = sleeps.append
    delays_before_request = []
    replies = iter([{}, {"server": make_reply(ReturnCode.OK)}])

    def sync(**_kwargs):
        delays_before_request.append(sleeps + stop.waits)
        return next(replies)

    runner.engine.send_aux_request.side_effect = sync

    runner.init_run("/app", SimpleNamespace())

    # The first try is sent at once; only a failed try is followed by a wait, made on the stop signal.
    assert delays_before_request == [[], [_SYNC_RETRY_INTERVAL]]
    assert sleeps == []
    assert runner.fire_event.call_args_list[-1].args[0] == EventType.START_RUN


@pytest.mark.parametrize("stop_arrives", ["during_request", "during_last_request", "between_tries"])
def test_stop_during_sync_ends_without_run_events(monkeypatch, stop_arrives):
    stop = _ScriptedStop(stop_during_wait=1 if stop_arrives == "between_tries" else None)
    runner = _runner_about_to_sync(monkeypatch, stop)
    clock = _sync_clock(monkeypatch)
    runner._try_run = MagicMock()
    runner.end_run_events_sequence = MagicMock()
    ready = MagicMock()
    abort_signals_of_requests = []

    def sync(**kwargs):
        assert not abort_signals_of_requests, "sync went on with another request instead of ending on the stop"
        abort_signals_of_requests.append(kwargs["fl_ctx"].get_run_abort_signal())
        if stop_arrives == "during_last_request":
            clock.advance(_SYNC_TIMEOUTS[ConfigVarName.MAX_RUNNER_SYNC_TIMEOUT] + 1)
        if stop_arrives != "between_tries":
            stop.trigger(True)
        return {}

    runner.engine.send_aux_request.side_effect = sync

    with (
        patch("nvflare.private.fed.client.client_runner.ReliableMessage.enable") as reliable_enable,
        patch("nvflare.private.fed.client.client_runner.DownloadService.shutdown") as download_shutdown,
    ):
        runner.run("/app", SimpleNamespace(), on_ready=ready)

    # The request carries the stop signal, so the transport can give it up when the stop arrives.
    assert abort_signals_of_requests == [stop]
    runner.fire_event.assert_not_called()
    reliable_enable.assert_not_called()
    ready.assert_not_called()
    runner._try_run.assert_not_called()
    runner.end_run_events_sequence.assert_not_called()
    # A stopped runner does not ask the server whether the job has ended.
    runner.engine.get_cell.return_value.send_request.assert_not_called()
    runner.engine.shutdown_streamer.assert_called_once()
    download_shutdown.assert_called_once()


def test_ok_reply_at_deadline_is_accepted(monkeypatch):
    runner = _runner_about_to_sync(monkeypatch)
    monkeypatch.setattr("nvflare.private.fed.client.client_runner.ReliableMessage.enable", MagicMock())
    clock = _sync_clock(monkeypatch)

    def sync(**_kwargs):
        # The whole sync budget passes while the request is in flight.
        clock.advance(_SYNC_TIMEOUTS[ConfigVarName.MAX_RUNNER_SYNC_TIMEOUT] + 1)
        return {"server": make_reply(ReturnCode.OK)}

    runner.engine.send_aux_request.side_effect = sync

    assert runner.init_run("/app", SimpleNamespace()) is True

    assert runner.engine.send_aux_request.call_count == 1
    runner.engine.get_cell.return_value.send_request.assert_not_called()
    assert runner.fire_event.call_args_list[-1].args[0] == EventType.START_RUN


def test_init_run_needs_no_cj_client_attributes(monkeypatch):
    runner = _runner_about_to_sync(monkeypatch)
    monkeypatch.setattr("nvflare.private.fed.client.client_runner.ReliableMessage.enable", MagicMock())
    # The simulator starts runs on its own client object and cell: neither has what a client job process sets up,
    # so reading any attribute of them fails.
    runner.engine.client = object()
    runner.engine.get_cell.return_value = object()
    runner.engine.send_aux_request.return_value = {"server": make_reply(ReturnCode.OK)}

    assert runner.init_run("/app", SimpleNamespace()) is True

    assert runner.fire_event.call_args_list[-1].args[0] == EventType.START_RUN
    assert not runner.end_cause.is_set()


def test_stop_during_sync_by_a_component_is_recorded_as_a_stop(monkeypatch):
    runner = _runner_about_to_sync(monkeypatch)
    runner.end_run_events_sequence = MagicMock()

    def sync(**_kwargs):
        runner.run_abort_signal.trigger(True)
        return {}

    runner.engine.send_aux_request.side_effect = sync

    with patch("nvflare.private.fed.client.client_runner.DownloadService.shutdown"):
        runner.run("/app", SimpleNamespace(), on_end=MagicMock())

    assert _cause(runner) == (EndOutcome.ABORTED, ClientEndReason.STOP_REQUESTED)
    runner.end_run_events_sequence.assert_not_called()


def test_stop_interrupts_fetch_wait():
    runner = _runner()
    runner._send_job_heartbeat = MagicMock()
    fetched = threading.Event()

    def try_again(*_args, **_kwargs):
        fetched.set()
        data = Shareable()
        data.set_header(TaskConstant.WAIT_TIME, _WAIT_INTERVAL)
        return _task(SpecialTaskName.TRY_AGAIN, task_id="", data=data)

    runner.engine.get_task_assignment.side_effect = try_again

    with ThreadGroup(_StopRunner(runner)) as group:
        task_loop = _TimedCall(group, runner._try_run)
        assert fetched.wait(WAIT_TIMEOUT), "runner did not fetch a task"

        stopped_at = time.monotonic()
        runner.run_abort_signal.trigger(True)
        task_loop.join()

        assert task_loop.ended_at - stopped_at < _STOP_BOUND
        assert runner.engine.get_task_assignment.call_count == 1


def test_job_heartbeat_is_sent_at_start_and_once_per_interval_until_stop():
    runner = _runner()
    runner.job_heartbeat_interval = 10.0
    stop = _ScriptedStop(stop_during_wait=3)
    runner.run_abort_signal = stop

    with ThreadGroup(_StopRunner(runner)) as group:
        join_thread(group.start(runner._send_job_heartbeat))

    assert stop.waits == [runner.job_heartbeat_interval] * 3
    topics = [call.kwargs["topic"] for call in runner.engine.send_aux_request.call_args_list]
    assert topics == [ReservedTopic.JOB_HEART_BEAT] * 3


def _task(name="train", task_id="task-1", data=None):
    return TaskAssignment(name=name, task_id=task_id, data=data or Shareable())


@pytest.mark.parametrize("failure", ["worker-lost", "application-error", "abort"])
def test_worker_loss_exits_cj_without_reporting_a_failed_task_and_reports_the_interruption(failure):
    runner = _runner()
    context, peer = FLContext(), FLContext()
    peer.set_prop(ReservedKey.RUN_NUM, "job-1", private=False, sticky=False)
    context.set_peer_context(peer)
    runner.engine.get_task_assignment.return_value = _task()
    runner.init_run = MagicMock()
    runner.end_run_events_sequence = MagicMock()
    runner._send_task_result = MagicMock(return_value=True)
    runner._try_run = lambda: runner.fetch_and_run_one_task(context)

    def execute(_name, _data, _ctx, abort_signal):
        if failure == "application-error":
            raise ValueError("bad input")
        if failure == "abort":
            abort_signal.trigger(True)
        raise TaskExecutionInterrupted("worker timed out")

    executor = MagicMock(execute=MagicMock(side_effect=execute))
    runner.task_router.add_executor(["train"], executor)
    app = ClientAppRunner(end_cause=runner.end_cause)
    app.create_client_runner = MagicMock(return_value=runner)
    app.start_command_agent = MagicMock()
    app.sync_up_parents_process = MagicMock()
    client = fed_client_with_parent()
    with (
        patch("nvflare.private.fed.client.client_runner.add_job_audit_event"),
        patch("nvflare.private.fed.client.client_runner.ReliableMessage.shutdown"),
        patch("nvflare.private.fed.client.client_runner.DownloadService.shutdown"),
    ):
        args = (
            "/app",
            SimpleNamespace(job_id="job-1", sp_target="server", sp_scheme="grpc"),
            "config",
            client,
            True,
            [],
        )
        if failure == "worker-lost":
            with pytest.raises(TaskExecutionInterrupted, match="worker timed out"):
                app.start_run(*args)
            runner._send_task_result.assert_not_called()
        else:
            app.start_run(*args)
            expected = ReturnCode.TASK_ABORTED if failure == "abort" else ReturnCode.EXECUTION_EXCEPTION
            assert runner._send_task_result.call_args.args[0].get_return_code() == expected
    assert notified_statuses(client) == [ClientStatus.STARTED, ClientStatus.READY, ClientStatus.STOPPED]
    report = notifications(client)[-1].body
    if failure == "worker-lost":
        # The parent learns that the execution of a task was lost: a replacement can continue the job.
        assert _cause(runner) == (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.TASK_INTERRUPTED)
        assert (report["outcome"], report["reason"]) == _cause(runner)
        assert "worker timed out" in report["detail"]
    runner.end_run_events_sequence.assert_called_once()
    runner.engine.shutdown_streamer.assert_called_once()


def test_task_router_prefers_exact_match_then_patterns():
    exact = MagicMock()
    wildcard = MagicMock()
    router = TaskRouter()
    router.add_executor(["train*"], wildcard)
    router.add_executor(["train-model"], exact)

    assert router.route("train-model") is exact
    assert router.route("train-evaluate") is wildcard
    assert router.route("validate") is None
    with pytest.raises(ConfigError, match="multiple executors"):
        router.add_executor(["train-model"], MagicMock())


def test_client_runner_config_initializes_and_validates_components():
    config = ClientRunnerConfig(TaskRouter(), {}, {}, handlers=None, components=None)
    component = FLComponent()

    config.add_component("component", component)

    assert config.components == {"component": component}
    assert config.handlers == [component]
    with pytest.raises(TypeError, match="component id must be str"):
        config.add_component(1, object())
    with pytest.raises(ValueError, match="duplicate component id"):
        config.add_component("component", object())


def test_client_runner_init_registers_aux_and_event_handlers(monkeypatch):
    engine = MagicMock()
    config = ClientRunnerConfig(TaskRouter(), {}, {})
    monkeypatch.setattr(ClientRunner, "get_positive_float_var", lambda _self, _name, default: default)
    monkeypatch.setattr(ClientRunner, "register_event_handler", MagicMock())

    runner = ClientRunner({}, config, "job-1", engine)

    assert runner.parent_target == "server"
    topics = {call.kwargs["topic"] for call in engine.register_aux_message_handler.call_args_list}
    assert topics == {ReservedTopic.END_RUN, ReservedTopic.DO_TASK}
    event_types = {call.args[0] for call in ClientRunner.register_event_handler.call_args_list}
    assert {EventType.TASK_ASSIGNMENT_SENT, EventType.TASK_RESULT_RECEIVED}.issubset(event_types)


def test_init_run_registers_download_source_failure_receiver_before_start(monkeypatch):
    runner = _runner()
    cell = MagicMock()
    runner.engine.get_cell.return_value = cell
    runner.engine.send_aux_request.return_value = {"server": make_reply(ReturnCode.OK)}
    runner.engine.new_context.return_value.__enter__.return_value = FLContext()
    monkeypatch.setattr(runner, "get_positive_float_var", lambda var_name, default: default)
    monkeypatch.setattr("nvflare.private.fed.client.client_runner.ReliableMessage.enable", MagicMock())
    initialize = MagicMock()
    monkeypatch.setattr("nvflare.private.fed.client.client_runner.DownloadService.initialize", initialize)

    runner.init_run("/app", SimpleNamespace())

    initialize.assert_called_once_with(cell)
    assert runner.fire_event.call_args_list[-1].args[0] == EventType.START_RUN


def test_process_task_preserves_cookie_and_assignment_headers():
    runner = _runner()
    task = _task()
    task.data.set_cookie_jar({"cookie": "value"})
    runner._do_process_task = MagicMock(return_value=Shareable())

    reply = runner._process_task(task, FLContext())

    assert reply.get_cookie_jar() == {"cookie": "value"}
    assert reply.get_header(ReservedHeaderKey.TASK_NAME) == "train"
    assert reply.get_header(ReservedHeaderKey.TASK_ID) == "task-1"


def test_task_assignment_and_result_preserve_authority_issued_attempt():
    runner = _runner()
    data = Shareable()
    data.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, "server-attempt")
    task = _task(data=data)
    runner._do_process_task = MagicMock(return_value=Shareable())
    reply = runner._process_task(task, FLContext())
    assert task.attempt_id == "server-attempt"
    assert reply.get_task_attempt_id() == "server-attempt"
    assert reply.get_header(ReservedHeaderKey.TASK_ATTEMPT_REQUIRED) is True


def test_task_assignment_rejects_missing_required_authority_attempt():
    data = Shareable()
    data.set_header(ReservedHeaderKey.TASK_ATTEMPT_REQUIRED, True)
    with pytest.raises(ValueError, match="requires a task attempt ID"):
        _task(data=data)


def test_process_task_preserves_assignment_cookies_when_data_filter_replaces_shareable():
    runner = _runner()
    data = Shareable()
    data.set_cookie_jar(
        {ReservedHeaderKey.TASK_ID: "task-1", ReservedHeaderKey.TASK_ATTEMPT_ID: "server-attempt", "cookie": "value"}
    )
    task = _task(data=data)

    def replace_data(_task, _fl_ctx):
        _task.data = Shareable({"filtered": True})
        return Shareable()

    runner._do_process_task = MagicMock(side_effect=replace_data)
    reply = runner._process_task(task, FLContext())
    assert reply.get_cookie(ReservedHeaderKey.TASK_ID) == "task-1"
    assert reply.get_cookie("cookie") == "value"
    assert reply.get_task_attempt_id() == "server-attempt"


def test_do_process_task_short_circuits_unsafe_job():
    runner = _runner()
    fl_ctx = FLContext()
    fl_ctx.set_job_is_unsafe()

    reply = runner._do_process_task(_task(), fl_ctx)

    assert reply.get_return_code() == ReturnCode.UNSAFE_JOB


@pytest.mark.parametrize("result", [RuntimeError("failed"), object()])
def test_do_process_task_converts_executor_failures_to_shareable(result):
    runner = _runner()
    if isinstance(result, Exception):
        runner._do_task = MagicMock(side_effect=result)
    else:
        runner._do_task = MagicMock(return_value=result)

    reply = runner._do_process_task(_task(), FLContext())

    assert reply.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
    assert runner.running_tasks == {}


@pytest.mark.parametrize(
    "task_data, peer_ctx, peer_job_id, expected",
    [
        (object(), None, None, ReturnCode.BAD_TASK_DATA),
        (Shareable(), None, None, ReturnCode.MISSING_PEER_CONTEXT),
        (Shareable(), object(), None, ReturnCode.BAD_PEER_CONTEXT),
        (Shareable(), FLContext(), "other-job", ReturnCode.RUN_MISMATCH),
        (Shareable(), FLContext(), "job-1", ReturnCode.TASK_UNKNOWN),
    ],
)
def test_do_task_validates_assignment_context(task_data, peer_ctx, peer_job_id, expected):
    runner = _runner()
    fl_ctx = FLContext()
    if peer_ctx is not None:
        if isinstance(peer_ctx, FLContext):
            peer_ctx.set_prop(ReservedKey.RUN_NUM, peer_job_id, private=False, sticky=False)
        fl_ctx.set_peer_context(peer_ctx)

    with patch("nvflare.private.fed.client.client_runner.add_job_audit_event", return_value="audit-id"):
        reply = runner._do_task(_task(data=task_data), fl_ctx, Signal())

        assert reply.get_return_code() == expected


@pytest.mark.parametrize("filter_direction", [FilterKey.IN, FilterKey.OUT])
def test_do_task_reports_abort_during_filter_materialization(filter_direction):
    runner = _runner()
    executor = MagicMock()
    executor.execute.return_value = Shareable()
    runner.task_router.add_executor(["train"], executor)
    peer_ctx = FLContext()
    peer_ctx.set_prop(ReservedKey.RUN_NUM, "job-1", private=False, sticky=False)
    fl_ctx = FLContext()
    fl_ctx.set_peer_context(peer_ctx)
    abort_signal = Signal()

    def apply_or_abort(_filter_name, filter_data, _fl_ctx, _filters, _task_name, direction, **_kwargs):
        if direction == filter_direction:
            abort_signal.trigger(True)
            raise RuntimeError("download aborted")
        return filter_data

    with (
        patch("nvflare.private.fed.client.client_runner.add_job_audit_event", return_value="audit-id"),
        patch("nvflare.private.fed.client.client_runner.apply_filters", side_effect=apply_or_abort),
    ):
        reply = runner._do_task(_task(), fl_ctx, abort_signal)

    assert reply.get_return_code() == ReturnCode.TASK_ABORTED
    runner.log_exception.assert_not_called()


@pytest.mark.parametrize(
    "filter_failure, expected",
    [
        ("exception", ReturnCode.TASK_RESULT_FILTER_ERROR),
        ("invalid_result", ReturnCode.TASK_RESULT_FILTER_ERROR),
        ("abort", ReturnCode.TASK_ABORTED),
        ("unsafe", ReturnCode.UNSAFE_JOB),
    ],
)
def test_process_task_binds_final_failure_reply_after_successful_executor_result(filter_failure, expected):
    runner = _runner()
    success = Shareable({"successful_execution": True})
    executor = MagicMock()
    executor.execute.return_value = success
    runner.task_router.add_executor(["train"], executor)
    peer_ctx = FLContext()
    peer_ctx.set_prop(ReservedKey.RUN_NUM, "job-1", private=False, sticky=False)
    fl_ctx = FLContext()
    fl_ctx.set_peer_context(peer_ctx)

    def fail_result_filter(_filter_name, data, _fl_ctx, _filters, _task_name, direction, **kwargs):
        if direction == FilterKey.IN:
            return data
        # Reproduce the stale-OK context specifically, rather than mocking the
        # entire task processor: these paths return before AFTER_RESULT_FILTER.
        assert data is success
        assert fl_ctx.get_prop(FLContextKey.TASK_RESULT) is success
        if filter_failure == "invalid_result":
            return object()
        if filter_failure == "abort":
            kwargs["abort_signal"].trigger(True)
        elif filter_failure == "unsafe":
            raise UnsafeJobError("unsafe result filter")
        raise RuntimeError("result filter failed")

    with (
        patch("nvflare.private.fed.client.client_runner.add_job_audit_event", return_value="audit-id"),
        patch("nvflare.private.fed.client.client_runner.apply_filters", side_effect=fail_result_filter),
    ):
        reply = runner._process_task(_task(), fl_ctx)

    assert reply.get_return_code() == expected
    assert reply is not success
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT) is reply
    assert runner.running_tasks == {}


@pytest.mark.parametrize(
    "assignment, expected",
    [
        (None, (0.5, False)),
        (_task(SpecialTaskName.END_RUN), (0.5, False)),
        (_task(SpecialTaskName.TRY_AGAIN), (0.5, False)),
    ],
)
def test_fetch_and_run_handles_no_work_and_control_tasks(assignment, expected):
    runner = _runner()
    runner.engine.get_task_assignment.return_value = assignment

    assert runner.fetch_and_run_one_task(FLContext()) == expected


@pytest.mark.parametrize("task_name", [SpecialTaskName.TRY_AGAIN, "train"])
@pytest.mark.parametrize("wait_time", [None, 0, -1.0, "soon", float("inf"), float("nan")])
def test_unusable_wait_time_from_the_parent_falls_back_to_the_default_fetch_interval(task_name, wait_time):
    runner = _runner()
    data = Shareable()
    data.set_header(TaskConstant.WAIT_TIME, wait_time)
    runner.engine.get_task_assignment.return_value = _task(task_name, data=data)
    runner._process_task = MagicMock(return_value=Shareable())
    runner._send_task_result = MagicMock(return_value=True)

    task_fetch_interval, _ = runner.fetch_and_run_one_task(FLContext())

    # The task loop waits this long on the stop signal: it has to be a wait that ends.
    assert task_fetch_interval == runner.default_task_fetch_interval


@pytest.mark.parametrize("send_success", [True, False])
def test_fetch_and_run_processes_task_and_exposes_publication_outcome(send_success):
    runner = _runner()
    task = _task()
    task.data.set_header(TaskConstant.WAIT_TIME, 2.0)
    runner.engine.get_task_assignment.return_value = task
    runner._process_task = MagicMock(return_value=Shareable())
    runner._send_task_result = MagicMock(return_value=send_success)
    observed = []
    runner.fire_event = lambda event_type, fl_ctx: observed.append(
        (event_type, fl_ctx.get_prop(FLContextKey.TASK_RESULT_SEND_SUCCESS))
    )
    fl_ctx = FLContext()

    assert runner.fetch_and_run_one_task(fl_ctx) == (2.0, True)
    runner._send_task_result.assert_called_once()
    assert observed[-1] == (EventType.AFTER_SEND_TASK_RESULT, send_success)


class _RejectsJobAsUnsafe(Filter):
    def process(self, shareable, fl_ctx):
        raise UnsafeJobError("site policy rejects this job")


_REJECTING_STAGES = ["data_filter", "executor", "result_filter"]


def _reject_job_as_unsafe(runner, rejected_by):
    """Makes the site of ``runner`` reject the job at the given stage of a "train" task; returns the executor."""
    executor = MagicMock()
    executor.execute.return_value = make_reply(ReturnCode.OK)
    if rejected_by == "data_filter":
        runner.task_data_filters = {f"train{FilterKey.DELIMITER}{FilterKey.IN}": [_RejectsJobAsUnsafe()]}
    elif rejected_by == "executor":
        executor.execute.side_effect = UnsafeJobError("executor rejects this job")
    else:
        runner.task_result_filters = {f"train{FilterKey.DELIMITER}{FilterKey.OUT}": [_RejectsJobAsUnsafe()]}
    runner.task_router.add_executor(["train"], executor)
    return executor


def _context_of_job_task():
    """The context of a task whose sender runs the same job: the server job, a parent or a peer client job."""
    peer_ctx = FLContext()
    peer_ctx.set_prop(ReservedKey.RUN_NUM, "job-1", private=False, sticky=False)
    fl_ctx = FLContext()
    fl_ctx.set_peer_context(peer_ctx)
    return fl_ctx


def _peer_task_request():
    """A task that another client job of the same job sends directly, the way a client-side controller does."""
    request = Shareable()
    request.set_header(ReservedHeaderKey.TASK_NAME, "train")
    request.set_header(ReservedHeaderKey.TASK_ID, "peer-task")
    return request


def _run_until_the_server_ends_it(runner, *fetched):
    """Runs the task loop: it fetches ``fetched``, one by fetch, and then the END_RUN of the server job.

    A function in ``fetched`` is a fetch that gets no task; it is called during that fetch.
    Returns the end cause that the run reported when it ended.
    """
    fetches = iter(fetched)

    def fetch(*_args):
        fetched_now = next(fetches, _task(SpecialTaskName.END_RUN))
        return fetched_now() if callable(fetched_now) else fetched_now

    runner.engine.get_task_assignment.side_effect = fetch
    runner.run_abort_signal = _ScriptedStop()
    causes_at_end = []
    with patch("nvflare.private.fed.client.client_runner.delete_msg_root"):
        _run(runner, on_end=lambda: causes_at_end.append(_cause(runner)))
    assert len(causes_at_end) == 1
    return causes_at_end[0]


@pytest.mark.parametrize("rejected_by", _REJECTING_STAGES)
def test_unsafe_rejection_of_peer_task_ends_the_run(rejected_by):
    runner = _started_runner()
    executor = _reject_job_as_unsafe(runner, rejected_by)
    replies = []

    def peer_task_arrives_while_the_server_has_no_task():
        fl_ctx = _context_of_job_task()
        replies.append(runner._handle_do_task(ReservedTopic.DO_TASK, _peer_task_request(), fl_ctx))

    cause_at_end = _run_until_the_server_ends_it(runner, peer_task_arrives_while_the_server_has_no_task)

    assert [reply.get_return_code() for reply in replies] == [ReturnCode.UNSAFE_JOB]
    assert replies[0].get_header(ReservedHeaderKey.TASK_ID) == "peer-task"
    assert executor.execute.call_count == (0 if rejected_by == "data_filter" else 1)
    # The answer went to the peer: the server job cannot end the run for it, so the site ends its own run.
    assert runner.engine.get_task_assignment.call_count == 1
    runner.engine.send_task_result.assert_not_called()
    assert cause_at_end == (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.UNSAFE_JOB)
    assert "rejects this job" in runner.end_cause.detail
    assert runner._run_abort_requested is True


def test_peer_task_refused_for_a_job_already_rejected_ends_the_run():
    runner = _runner()
    executor = MagicMock()
    runner.task_router.add_executor(["train"], executor)
    fl_ctx = _context_of_job_task()
    fl_ctx.set_job_is_unsafe()

    with patch("nvflare.private.fed.client.client_runner.add_job_audit_event", return_value="audit-id"):
        reply = runner._handle_do_task(ReservedTopic.DO_TASK, _peer_task_request(), fl_ctx)

    assert reply.get_return_code() == ReturnCode.UNSAFE_JOB
    executor.execute.assert_not_called()
    assert runner.run_abort_signal.triggered
    assert _cause(runner) == (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.UNSAFE_JOB)


def test_peer_task_of_a_job_that_the_site_accepts_does_not_end_the_run():
    runner = _runner()
    executor = MagicMock()
    executor.execute.return_value = make_reply(ReturnCode.OK)
    runner.task_router.add_executor(["train"], executor)

    with patch("nvflare.private.fed.client.client_runner.add_job_audit_event", return_value="audit-id"):
        reply = runner._handle_do_task(ReservedTopic.DO_TASK, _peer_task_request(), _context_of_job_task())

    assert reply.get_return_code() == ReturnCode.OK
    assert not runner.run_abort_signal.triggered
    assert not runner.end_cause.is_set()


@pytest.mark.parametrize("rejected_by", _REJECTING_STAGES)
def test_unsafe_rejection_of_task_from_parent_client_job_ends_the_run(rejected_by):
    runner = _started_runner()
    runner.parent_target = "site-1"
    executor = _reject_job_as_unsafe(runner, rejected_by)
    runner.engine.new_context.side_effect = _context_of_job_task
    runner.engine.send_aux_request.return_value = {"site-1": make_reply(ReturnCode.OK)}
    submitted = []

    def submit(result, _fl_ctx, **_kwargs):
        submitted.append((result.get_return_code(), result.get_header(ReservedHeaderKey.TASK_ID)))
        return True

    runner.engine.send_task_result.side_effect = submit

    cause_at_end = _run_until_the_server_ends_it(runner, _task())

    # The parent client job gets the answer first: a run that is stopped before that drops the result.
    assert submitted == [(ReturnCode.UNSAFE_JOB, "task-1")]
    assert executor.execute.call_count == (0 if rejected_by == "data_filter" else 1)
    # The parent client job does not end the job for it, so the site ends its own run.
    assert runner.engine.get_task_assignment.call_count == 1
    assert cause_at_end == (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.UNSAFE_JOB)
    assert "rejects this job" in runner.end_cause.detail
    assert runner._run_abort_requested is True


@pytest.mark.parametrize("rejected_by", _REJECTING_STAGES)
def test_unsafe_job_from_data_filter_is_submitted(rejected_by):
    runner = _runner()
    executor = _reject_job_as_unsafe(runner, rejected_by)
    fl_ctx = _context_of_job_task()
    runner.engine.get_task_assignment.return_value = _task()
    runner.engine.send_aux_request.return_value = {"server": make_reply(ReturnCode.OK)}
    submitted = []

    def submit(result, _fl_ctx, **_kwargs):
        submitted.append((result.get_return_code(), result.get_header(ReservedHeaderKey.TASK_ID)))
        return True

    runner.engine.send_task_result.side_effect = submit

    with (
        patch("nvflare.private.fed.client.client_runner.add_job_audit_event", return_value="audit-id"),
        patch("nvflare.private.fed.client.client_runner.delete_msg_root"),
    ):
        _, processed = runner.fetch_and_run_one_task(fl_ctx)

    assert processed
    assert submitted == [(ReturnCode.UNSAFE_JOB, "task-1")]
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_SEND_SUCCESS) is True
    assert executor.execute.call_count == (0 if rejected_by == "data_filter" else 1)
    assert fl_ctx.is_job_unsafe()
    # The server ends the run of a job that a site rejected; until then the client keeps its run going.
    assert not runner.run_abort_signal.triggered
    assert runner._run_abort_requested is False
    # However the run ends afterwards, it ended because this site rejected the job.
    assert _cause(runner) == (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.UNSAFE_JOB)
    assert "rejects this job" in runner.end_cause.detail
    runner._handle_end_run(ReservedTopic.END_RUN, Shareable(), FLContext())
    assert _cause(runner) == (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.UNSAFE_JOB)


def _issued_task(task_id):
    """A task that carries its identity in headers and cookies, the way the server issues it."""
    attempt_id = f"attempt-of-{task_id}"
    data = Shareable()
    data.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, attempt_id)
    data.set_header(ReservedHeaderKey.TASK_ATTEMPT_REQUIRED, True)
    data.set_cookie_jar(
        {
            ReservedHeaderKey.TASK_ID: task_id,
            ReservedHeaderKey.TASK_ATTEMPT_ID: attempt_id,
            ReservedHeaderKey.TASK_ATTEMPT_REQUIRED: True,
            ReservedHeaderKey.WORKFLOW: "workflow-1",
        }
    )
    return _task(task_id=task_id, data=data)


class _SerializingParent:
    """Receives task results over a transport that serializes them first, as the cell does."""

    def __init__(self):
        self.received = []

    def receive(self, result, fl_ctx, **_kwargs):
        self.received.append(fobs.loads(fobs.dumps(result)))
        fl_ctx.set_prop(FLContextKey.TASK_RESULT_RECEIPT, TaskResultReceipt.RECEIVED, private=True, sticky=False)
        return True


def _runner_executing(*results):
    runner = _runner()
    runner._check_task_once = MagicMock(return_value=_TASK_CHECK_RESULT_OK)
    executor = MagicMock()
    executor.execute.side_effect = results
    runner.task_router.add_executor(["train"], executor)
    return runner


def test_unpublishable_result_becomes_execution_exception_result():
    runner = _runner_executing(Shareable({"weights": threading.Lock()}), make_reply(ReturnCode.OK))
    runner.run_abort_signal = _ScriptedStop()
    runner._send_job_heartbeat = MagicMock()
    runner.engine.new_context.side_effect = _context_of_job_task
    unpublishable_task = _issued_task("task-1")
    runner.engine.get_task_assignment.side_effect = [
        unpublishable_task,
        _issued_task("task-2"),
        _task(SpecialTaskName.END_RUN),
    ]
    issued_cookies = dict(unpublishable_task.data.get_cookie_jar())
    parent = _SerializingParent()
    runner.engine.send_task_result.side_effect = parent.receive
    outcomes_seen_by_components = []

    def observe(event_type, fl_ctx):
        if event_type == EventType.AFTER_SEND_TASK_RESULT:
            outcomes_seen_by_components.append(
                (
                    fl_ctx.get_prop(FLContextKey.TASK_RESULT).get_return_code(),
                    fl_ctx.get_prop(FLContextKey.TASK_RESULT_SEND_SUCCESS),
                )
            )

    runner.fire_event = observe

    with (
        patch("nvflare.private.fed.client.client_runner.add_job_audit_event", return_value="audit-id"),
        patch("nvflare.private.fed.client.client_runner.delete_msg_root"),
    ):
        runner._try_run()

    assert [(r.get_return_code(), r.get_header(ReservedHeaderKey.TASK_ID)) for r in parent.received] == [
        (ReturnCode.EXECUTION_EXCEPTION, "task-1"),
        (ReturnCode.OK, "task-2"),
    ]
    failure = parent.received[0]
    assert "weights" not in failure
    assert failure.get_header(ReservedHeaderKey.TASK_NAME) == "train"
    assert failure.get_header(ReservedHeaderKey.TASK_ATTEMPT_ID) == "attempt-of-task-1"
    assert failure.get_header(ReservedHeaderKey.TASK_ATTEMPT_REQUIRED) is True
    assert failure.get_cookie_jar() == issued_cookies
    assert failure.get_task_attempt_id() == "attempt-of-task-1"
    assert outcomes_seen_by_components == [(ReturnCode.EXECUTION_EXCEPTION, True), (ReturnCode.OK, True)]
    runner.log_exception.assert_called_once()
    assert runner.engine.get_task_assignment.call_count == 3
    assert runner.run_abort_signal.triggered


def test_unpublishable_failure_result_is_raised_to_the_task_loop():
    runner = _runner_executing(make_reply(ReturnCode.OK))
    runner.engine.get_task_assignment.return_value = _issued_task("task-1")
    runner.engine.send_task_result.side_effect = OSError("connection to the parent is closed")

    with (
        patch("nvflare.private.fed.client.client_runner.add_job_audit_event", return_value="audit-id"),
        patch("nvflare.private.fed.client.client_runner.delete_msg_root"),
        pytest.raises(OSError, match="connection to the parent is closed"),
    ):
        runner.fetch_and_run_one_task(_context_of_job_task())

    attempted = [call.args[0].get_return_code() for call in runner.engine.send_task_result.call_args_list]
    assert attempted == [ReturnCode.OK, ReturnCode.EXECUTION_EXCEPTION]


@pytest.mark.parametrize(
    "response, expected",
    [
        ({"server": make_reply(ReturnCode.OK)}, _TASK_CHECK_RESULT_OK),
        ({"server": make_reply(ReturnCode.COMMUNICATION_ERROR)}, _TASK_CHECK_RESULT_TRY_AGAIN),
        ({"server": make_reply(ReturnCode.SERVER_NOT_READY)}, _TASK_CHECK_RESULT_TRY_AGAIN),
        ({"server": make_reply(ReturnCode.TASK_UNKNOWN)}, _TASK_CHECK_RESULT_TASK_GONE),
        ({"server": make_reply(ReturnCode.EXECUTION_EXCEPTION)}, _TASK_CHECK_RESULT_OK),
        ({"server": object()}, _TASK_CHECK_RESULT_TRY_AGAIN),
        (None, _TASK_CHECK_RESULT_TRY_AGAIN),
    ],
)
def test_check_task_once_classifies_server_replies(response, expected):
    runner = _runner()
    runner.engine.send_aux_request.return_value = response

    assert runner._check_task_once("task-1", FLContext()) == expected


@pytest.mark.parametrize(
    "reply_case",
    [
        "received",
        "closed",
        "open",
        "missing_receipt",
        "wrong_task",
        "wrong_attempt",
        "wrong_workflow",
        "malformed_headers",
    ],
)
def test_fenced_readiness_requires_assignment_bound_receipt(reply_case):
    runner = _runner()
    ctx = FLContext()
    ctx.set_prop(FLContextKey.TASK_ATTEMPT_ID, "attempt", private=True, sticky=False)
    ctx.set_prop(FLContextKey.TASK_NAME, "train", private=True, sticky=False)
    ctx.set_prop(FLContextKey.WORKFLOW, "workflow", private=True, sticky=False)
    reply = make_reply(ReturnCode.TASK_UNKNOWN if reply_case == "closed" else ReturnCode.OK)
    for key, value, field in (
        (ReservedHeaderKey.TASK_ID, "task", "wrong_task"),
        (ReservedHeaderKey.TASK_ATTEMPT_ID, "attempt", "wrong_attempt"),
        (ReservedHeaderKey.WORKFLOW, "workflow", "wrong_workflow"),
    ):
        reply.set_header(key, "other" if reply_case == field else value)
    receipt = (
        TaskResultReceipt.TASK_CLOSED
        if reply_case == "closed"
        else TaskResultReceipt.RETRY if reply_case == "open" else TaskResultReceipt.RECEIVED
    )
    if reply_case != "missing_receipt":
        reply.set_header(ReservedHeaderKey.TASK_RESULT_RECEIPT, receipt)
    if reply_case == "malformed_headers":
        reply[ReservedHeaderKey.HEADERS] = "malformed"
    runner.engine.send_aux_request.return_value = {"server": reply}
    expected = (
        _TASK_CHECK_RESULT_OK
        if reply_case in ("received", "open")
        else _TASK_CHECK_RESULT_TASK_GONE if reply_case == "closed" else _TASK_CHECK_RESULT_TRY_AGAIN
    )
    assert runner._check_task_once("task", ctx) == expected


def test_explicit_retry_keeps_same_saved_result_until_received(tmp_path):
    runner = _runner()
    runner._check_task_once = MagicMock(return_value=_TASK_CHECK_RESULT_OK)
    ctx = FLContext()
    saved = tmp_path / "result"
    saved.write_bytes(b"finished task output")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"matching committed state")
    committed_at = checkpoint.stat().st_mtime_ns
    result = Shareable({"result_file": str(saved)})
    result.add_cookie(ReservedHeaderKey.TASK_ATTEMPT_ID, "attempt")
    observed = []

    def send(current, fl_ctx, **kwargs):
        observed.append(current)
        assert saved.read_bytes() == b"finished task output"
        assert checkpoint.read_bytes() == b"matching committed state"
        assert checkpoint.stat().st_mtime_ns == committed_at
        receipt = TaskResultReceipt.RETRY if len(observed) == 1 else TaskResultReceipt.RECEIVED
        fl_ctx.set_prop(FLContextKey.TASK_RESULT_RECEIPT, receipt, private=True, sticky=False)
        return True

    runner.engine.send_task_result.side_effect = send
    assert runner._send_task_result(result, "task", ctx)
    assert observed == [result, result]
    assert all(current is result for current in observed)
    assert ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED


def test_try_send_result_once_sends_after_task_check(monkeypatch):
    runner = _runner()
    runner._check_task_once = MagicMock(return_value=_TASK_CHECK_RESULT_OK)
    runner.engine.send_task_result.return_value = True
    result = Shareable()
    monkeypatch.setattr("nvflare.private.fed.client.client_runner.delete_msg_root", MagicMock())

    assert runner._try_send_result_once(result, "task-1", FLContext()) == _TASK_CHECK_RESULT_OK
    assert result.get_header(ReservedHeaderKey.MSG_ROOT_ID)


def test_send_task_result_retries_after_transport_failure(monkeypatch):
    runner = _runner()
    runner.task_check_interval = 5.0
    runner.run_abort_signal = stop = _ScriptedStop()
    call_order = []
    send_results = iter([False, True])

    def check_task(*_args, **_kwargs):
        call_order.append("check")
        return _TASK_CHECK_RESULT_OK

    def send_result(*_args, **_kwargs):
        call_order.append("send")
        return next(send_results)

    runner._check_task_once = MagicMock(side_effect=check_task)
    # Cell._send_one_request maps a failed StreamFuture to a timeout reply,
    # which send_task_result reports as False.
    runner.engine.send_task_result.side_effect = send_result
    monkeypatch.setattr("nvflare.private.fed.client.client_runner.delete_msg_root", MagicMock())
    result = Shareable()

    assert runner._send_task_result(result, "task-1", FLContext()) is True

    assert stop.waits == [runner.task_check_interval]
    assert runner._check_task_once.call_count == 2
    assert runner.engine.send_task_result.call_count == 2
    assert call_order == ["check", "send", "check", "send"]
    assert all(call.args[0] is result for call in runner.engine.send_task_result.call_args_list)
    runner.log_error.assert_called_once()


@pytest.mark.parametrize("failed_step", ["task_check", "submission"])
def test_stop_interrupts_result_retry_wait(failed_step):
    runner = _runner()
    runner.task_check_interval = _WAIT_INTERVAL
    attempted = threading.Event()

    def check_task(*_args):
        if failed_step == "task_check":
            attempted.set()
            return _TASK_CHECK_RESULT_TRY_AGAIN
        return _TASK_CHECK_RESULT_OK

    def send_result(*_args, **_kwargs):
        attempted.set()
        return False

    runner._check_task_once = MagicMock(side_effect=check_task)
    runner.engine.send_task_result.side_effect = send_result

    with ThreadGroup(_StopRunner(runner)) as group:
        publication = _TimedCall(group, runner._send_task_result, Shareable(), "task-1", FLContext())
        assert attempted.wait(WAIT_TIMEOUT), "runner did not try to publish the result"

        stopped_at = time.monotonic()
        runner.run_abort_signal.trigger(True)
        publication.join()

        assert publication.result is False
        assert publication.ended_at - stopped_at < _STOP_BOUND
        assert runner._check_task_once.call_count == 1
        assert runner.engine.send_task_result.call_count == (1 if failed_step == "submission" else 0)


@pytest.mark.parametrize("reason", ["task_gone", "abort"])
@pytest.mark.parametrize("submitted", [False, True])
def test_send_task_result_distinguishes_no_submit_from_lost_ack(reason, submitted):
    runner = _runner()
    fl_ctx = FLContext()
    # Facts from an earlier result must not leak into a new publication.
    fl_ctx.set_prop(FLContextKey.TASK_RESULT_SUBMISSION_ATTEMPTED, True, private=True, sticky=False)
    fl_ctx.set_prop(FLContextKey.TASK_RESULT_RECEIPT, True, private=True, sticky=False)
    checks = [_TASK_CHECK_RESULT_OK, _TASK_CHECK_RESULT_TASK_GONE] if submitted else [_TASK_CHECK_RESULT_TASK_GONE]
    runner._check_task_once = MagicMock(side_effect=checks)

    def lose_ack(*_args, **_kwargs):
        assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_SUBMISSION_ATTEMPTED) is True
        if reason == "abort":
            runner.run_abort_signal.trigger(True)
        return False

    runner.engine.send_task_result.side_effect = lose_ack
    if reason == "abort" and not submitted:
        runner.run_abort_signal.trigger(True)

    assert runner._send_task_result(Shareable(), "task-1", fl_ctx) is False
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_SUBMISSION_ATTEMPTED) is submitted
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) is None
    assert runner.engine.send_task_result.call_count == int(submitted)


def test_abort_during_successful_readiness_check_does_not_handoff_result():
    runner = _runner()
    fl_ctx = FLContext()

    def ready_then_abort(*_args):
        runner.run_abort_signal.trigger(True)
        return _TASK_CHECK_RESULT_OK

    runner._check_task_once = MagicMock(side_effect=ready_then_abort)
    assert runner._send_task_result(Shareable(), "task-1", fl_ctx) is False
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_SUBMISSION_ATTEMPTED) is False
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) is None
    runner.engine.send_task_result.assert_not_called()
    runner._check_task_once.assert_called_once()


def test_task_check_and_control_handlers():
    runner = _runner()
    fl_ctx = FLContext()

    assert runner._handle_sync_runner("topic", Shareable(), fl_ctx).get_return_code() == ReturnCode.OK
    assert runner._handle_job_heartbeat("topic", Shareable(), fl_ctx).get_return_code() == ReturnCode.OK
    assert runner._handle_task_check("topic", Shareable(), fl_ctx).get_return_code() == ReturnCode.BAD_REQUEST_DATA

    request = Shareable()
    request.set_header(ReservedHeaderKey.TASK_ID, "task-1")
    assert runner._handle_task_check("topic", request, fl_ctx).get_return_code() == ReturnCode.TASK_UNKNOWN
    runner.running_tasks["task-1"] = _task()
    assert runner._handle_task_check("topic", request, fl_ctx).get_return_code() == ReturnCode.OK

    assert runner._handle_end_run("topic", Shareable(), fl_ctx).get_return_code() == ReturnCode.OK
    assert runner.run_abort_signal.triggered


def test_explicit_abort_fires_abort_task_without_a_running_task():
    runner = _runner()
    fl_ctx = FLContext()
    runner.engine.new_context.return_value.__enter__.return_value = fl_ctx
    runner.check_end_run_readiness = MagicMock()

    runner.abort("abort job")
    runner.end_run_events_sequence()

    abort_calls = [call for call in runner.fire_event.call_args_list if call.args[0] == EventType.ABORT_TASK]
    assert len(abort_calls) == 1
    assert abort_calls[0].args[1].get_prop(FLContextKey.RUN_ABORT_REQUESTED) is True


def test_handle_event_reports_running_tasks_and_aborts_on_fatal_error():
    runner = _runner()
    runner.running_tasks = {"task-1": _task("train"), "task-2": _task("validate", "task-2")}
    collector = GroupInfoCollector()
    fl_ctx = FLContext()
    fl_ctx.set_prop(InfoCollector.CTX_KEY_STATS_COLLECTOR, collector, private=True, sticky=False)

    runner.handle_event(InfoCollector.EVENT_TYPE_GET_STATS, fl_ctx)

    assert collector.info["ClientRunner"] == {
        "job_id": "job-1",
        "current_tasks": ["train", "validate"],
    }

    fl_ctx.set_prop(FLContextKey.EVENT_DATA, "fatal", private=True, sticky=False)
    runner.handle_event(EventType.FATAL_SYSTEM_ERROR, fl_ctx)
    assert runner.run_abort_signal.triggered


def test_fatal_error_still_aborts_if_shutdown_bookkeeping_fails():
    class FailingBookkeeping:
        def __setattr__(self, name, value):
            raise RuntimeError("shutdown bookkeeping failed")

    runner = _runner()
    runner._end_run_state = FailingBookkeeping()
    fl_ctx = FLContext()

    fire_event_to_components(EventType.FATAL_SYSTEM_ERROR, [runner], fl_ctx)

    assert runner.run_abort_signal.triggered
    assert runner._run_abort_requested
    assert fl_ctx.get_prop(FLContextKey.FATAL_SYSTEM_ERROR) is True


@pytest.fixture(autouse=True)
def _isolate_module_clocks(monkeypatch):
    isolate_time(
        monkeypatch,
        "nvflare.private.fed.client.client_runner",
    )


@pytest.mark.parametrize("filter_kind", ["none", "data", "result", "site-data"])
def test_task_resolver_precedes_events_and_release_follows_result_filters(tmp_path, filter_kind):
    import torch
    from safetensors.torch import save_file

    from nvflare.app_common.widgets.job_stats_reporter import _estimate_payload_mb
    from nvflare.app_opt.pt.lazy_tensor_dict import safetensors_refs
    from nvflare.fuel.utils.fobs.decomposers.via_downloader import LazyDownloadRef

    runner = _runner()
    context, peer = FLContext(), FLContext()
    peer.set_prop(ReservedKey.RUN_NUM, "job-1", private=False, sticky=False)
    context.set_peer_context(peer)
    file = tmp_path / "received.safetensors"
    save_file({"w": torch.ones(4)}, str(file))
    ref = safetensors_refs(str(file))["w"]
    expected_eager = filter_kind in ("data", "site-data")
    release = MagicMock()
    executor = MagicMock()

    def resolve(data, fl_ctx, *, abort_signal):
        assert not expected_eager
        data["w"] = ref
        return data, release

    def resolve_eager(data, cell, abort_signal):
        assert expected_eager
        data["w"] = torch.ones(4)
        return data

    context.set_prop(ReservedKey.ENGINE, SimpleNamespace(get_cell=lambda: None))

    executor.resolve_task_data.side_effect = resolve
    executor.execute.return_value = Shareable({"w": torch.ones(4)})
    runner.task_router.add_executor(["train"], executor)
    input_filter = MagicMock()
    input_filter.process.side_effect = lambda data, ctx: data
    result_filter = MagicMock()

    def filter_result(data, ctx):
        assert isinstance(data["w"], torch.Tensor)
        release.assert_not_called()
        data["w"].add_(2)
        return data

    result_filter.process.side_effect = filter_result
    if filter_kind == "data":
        runner.task_data_filters["tra*" + FilterKey.DELIMITER + FilterKey.IN] = [input_filter]
    elif filter_kind == "site-data":
        context.set_prop(
            FLContextKey.SCOPE_OBJECT,
            SimpleNamespace(task_data_filters={FilterKey.IN: [input_filter]}, task_result_filters={}),
        )
    elif filter_kind == "result":
        runner.task_result_filters["train" + FilterKey.DELIMITER + FilterKey.OUT] = [result_filter]
    events = []

    def event(event_type, ctx):
        if event_type in (
            EventType.BEFORE_TASK_DATA_FILTER,
            EventType.AFTER_TASK_DATA_FILTER,
            EventType.BEFORE_TASK_EXECUTION,
        ):
            data = ctx.get_prop(FLContextKey.TASK_DATA)
            assert isinstance(data["w"], torch.Tensor) if expected_eager else data["w"] is ref
            assert _estimate_payload_mb(data) > 0
            release.assert_not_called()
            events.append(event_type)

    runner.fire_event.side_effect = event
    task = _task(data=Shareable({"w": LazyDownloadRef("server", "tx", "T0")}))
    with (
        patch("nvflare.private.fed.client.client_runner.add_job_audit_event"),
        patch("nvflare.private.fed.client.client_runner.materialize_lazy_download_refs", side_effect=resolve_eager),
    ):
        result = runner._do_task(task, context, Signal())
    assert len(events) == 3
    if expected_eager:
        release.assert_not_called()
        executor.resolve_task_data.assert_not_called()
    else:
        release.assert_called_once_with()
    assert torch.equal(result["w"], torch.full((4,), 3.0 if filter_kind == "result" else 1.0))


@pytest.mark.parametrize("failure", ["abort", "invalid"])
@pytest.mark.parametrize("data_filter", [False, True])
def test_task_resolution_maps_failure_before_executor(failure, data_filter):
    from nvflare.fuel.utils.fobs.decomposers.via_downloader import LazyDownloadRef

    runner = _runner()
    context, peer = FLContext(), FLContext()
    peer.set_prop(ReservedKey.RUN_NUM, "job-1", private=False, sticky=False)
    context.set_peer_context(peer)
    context.set_prop(ReservedKey.ENGINE, SimpleNamespace(get_cell=lambda: None))
    executor = MagicMock()
    runner.task_router.add_executor(["train"], executor)
    if data_filter:
        runner.task_data_filters["train" + FilterKey.DELIMITER + FilterKey.IN] = [MagicMock()]

    def resolve(data, ctx, abort_signal):
        if failure == "abort":
            abort_signal.trigger(True)
        raise RuntimeError("resolution failed")

    executor.resolve_task_data.side_effect = resolve
    task = _task(data=Shareable({"w": LazyDownloadRef("server", "tx", "T0")}))
    with (
        patch("nvflare.private.fed.client.client_runner.add_job_audit_event"),
        patch("nvflare.private.fed.client.client_runner.materialize_lazy_download_refs", side_effect=resolve),
    ):
        result = runner._do_task(task, context, Signal())
    expected = {"abort": ReturnCode.TASK_ABORTED, "invalid": ReturnCode.BAD_TASK_DATA}
    assert result.get_return_code() == expected[failure]
    executor.execute.assert_not_called()
    runner.fire_event.assert_not_called()


@pytest.mark.parametrize("phase", ["event", "filter", "executor"])
def test_task_resolver_releases_input_on_later_failure(phase):
    from nvflare.fuel.utils.fobs.decomposers.via_downloader import LazyDownloadRef

    runner = _runner()
    context, peer = FLContext(), FLContext()
    peer.set_prop(ReservedKey.RUN_NUM, "job-1", private=False, sticky=False)
    context.set_peer_context(peer)
    release, executor = MagicMock(), MagicMock()
    executor.resolve_task_data.return_value = (Shareable({"w": 1}), release)
    executor.execute.return_value = Shareable()
    runner.task_router.add_executor(["train"], executor)
    if phase == "event":
        runner.fire_event.side_effect = RuntimeError("hook failed")
    elif phase == "filter":
        filter_object = MagicMock()
        filter_object.process.side_effect = RuntimeError("filter failed")
        runner.task_result_filters["train" + FilterKey.DELIMITER + FilterKey.OUT] = [filter_object]
    else:
        executor.execute.side_effect = RuntimeError("executor failed")
    task = _task(data=Shareable({"w": LazyDownloadRef("server", "tx", "T0")}))
    with patch("nvflare.private.fed.client.client_runner.add_job_audit_event"):
        if phase == "event":
            with pytest.raises(RuntimeError, match="hook failed"):
                runner._do_task(task, context, Signal())
        else:
            assert runner._do_task(task, context, Signal()).get_return_code() != ReturnCode.OK
    release.assert_called_once_with()
