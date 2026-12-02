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

"""Client job boot and what the client job tells its client parent: the job cell, the job config, the task
accounting selected from it, the status notifications and the terminal report of the run."""

import functools
import logging
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import nvflare
from nvflare.apis.fl_constant import ConfigVarName, SystemConfigs
from nvflare.apis.signal import Signal
from nvflare.fuel.common.excepts import ConfigError
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.fuel.f3.cellnet.defs import ReturnCode
from nvflare.fuel.utils.config_service import ConfigService
from nvflare.private.defs import CellChannel, CellMessageHeaderKeys, ClientEndReason, JobStatusAck, RequestHeader
from nvflare.private.fed.app.client import worker_process
from nvflare.private.fed.client import client_app_runner
from nvflare.private.fed.client.client_status import ClientStatus
from nvflare.private.fed.utils.end_cause import EndOutcome, ProcessEndCause
from tests.timing_utils import WAIT_TIMEOUT, ThreadGroup, isolate_time, join_thread, wait_for
from tests.worker_process_utils import (
    PARENT_FQCN,
    fed_client_with_parent,
    notifications,
    notified_statuses,
    status_reply,
)

_JOB_ARGS = SimpleNamespace(job_id="job-1", sp_target="server:8002", sp_scheme="grpc")

# How long a thread is watched to tell that it waits; one that goes on does so much sooner.
_STILL_WAITING = 0.2


def _boot(events, answer=None, **app_args):
    """A ClientAppRunner and a fed client whose boot steps record their order.

    Args:
        answer: how the client parent answers a request; it accepts every status notification by default.
    """
    client = fed_client_with_parent(answer)
    client.connect_to_server.side_effect = lambda *target: events.append(("cell", target))
    client.set_client_runner.side_effect = lambda _runner: events.append("runner bound to cell")
    app = client_app_runner.ClientAppRunner(**app_args)
    app.start_command_agent = lambda *_args: events.append("command agent")
    app.sync_up_parents_process = lambda _client: events.append("sync")
    return app, client


@pytest.fixture(autouse=True)
def no_retry_delay(monkeypatch):
    monkeypatch.setattr(client_app_runner, "_NOTIFY_RETRY_INTERVAL", 0.0)


def _runner(run=None):
    """A client runner double; ``run(on_ready, on_end)`` is what its run does."""
    runner = MagicMock()
    runner.run_abort_signal = Signal()
    if run is not None:
        runner.run.side_effect = lambda *_args, on_ready, on_end: run(on_ready, on_end)
    return runner


def _start(app, client, runner):
    app.create_client_runner = lambda *_args: runner
    app.start_run("/app", _JOB_ARGS, "config", client, True, [])


def _connect_parent(client, fqcn=PARENT_FQCN):
    """Tell the job cell's owner that the connection to a cell was established, as the cell does."""
    connected = client.cell.core_cell.set_cell_connected_cb.call_args.args[0]
    connected(SimpleNamespace(get_fqcn=lambda: fqcn))


def _status(request):
    return request["request"].payload.get_header(RequestHeader.JOB_STATUS)


def test_job_cell_is_created_before_the_job_config_is_built():
    events = []
    app, client = _boot(events)
    runner = MagicMock()

    def build_job_config(*_args):
        events.append("job config")
        return runner

    app.create_client_runner = build_job_config

    app.start_run("/app", _JOB_ARGS, "config", client, True, [])

    assert events == [
        ("cell", ("project", "server:8002", "grpc")),
        "job config",
        "runner bound to cell",
        "command agent",
        "sync",
    ]
    client.set_client_runner.assert_called_once_with(runner)
    runner.run.assert_called_once()


def test_job_config_failure_happens_with_a_job_cell():
    events = []
    app, client = _boot(events)

    def build_job_config(*_args):
        events.append("job config")
        raise ConfigError("bad job config")

    app.create_client_runner = build_job_config

    with pytest.raises(ConfigError, match="bad job config"):
        app.start_run("/app", _JOB_ARGS, "config", client, True, [])

    assert events == [("cell", ("project", "server:8002", "grpc")), "job config"]
    client.stop_cell.assert_not_called()
    assert notifications(client) == []

    # The job process reports the failure of its boot before it exits; no status preceded it.
    app.end_cause.set(EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.CONFIG_ERROR, "bad job config")
    app.report_end()

    (report,) = notifications(client)
    assert report.get_header(RequestHeader.JOB_STATUS) == ClientStatus.STOPPED
    assert (report.body["outcome"], report.body["reason"], report.body["detail"]) == (
        EndOutcome.EXECUTION_EXCEPTION,
        ClientEndReason.CONFIG_ERROR,
        "bad job config",
    )


def test_client_runner_records_into_the_end_cause_of_the_job_process(tmp_path, monkeypatch):
    runner_class = MagicMock()
    monkeypatch.setattr(client_app_runner, "Workspace", MagicMock())
    monkeypatch.setattr(client_app_runner, "ClientJsonConfigurator", lambda **_kwargs: MagicMock(config_data={}))
    monkeypatch.setattr(client_app_runner, "get_job_meta_from_workspace", lambda *_args: {})
    monkeypatch.setattr(client_app_runner, "validate_cj_execution_lifetime", lambda *_args: None)
    monkeypatch.setattr(client_app_runner, "create_privacy_manager", MagicMock())
    monkeypatch.setattr(client_app_runner.PrivacyService, "initialize", MagicMock())
    monkeypatch.setattr(client_app_runner, "ClientRunner", runner_class)
    cause = ProcessEndCause()
    app = client_app_runner.ClientAppRunner(end_cause=cause)
    app.create_run_manager = MagicMock()
    args = SimpleNamespace(
        workspace=str(tmp_path), client_name="site", job_id="job", client_config="config.json", set=[]
    )

    runner = app.create_client_runner(str(tmp_path), args, "config", MagicMock(), False)

    assert runner is runner_class.return_value
    assert runner_class.call_args.kwargs["end_cause"] is cause
    assert app.end_cause is cause


@pytest.mark.parametrize("runner_exists", [True, False])
def test_parent_loss_is_the_end_cause_and_stops_the_run(runner_exists):
    app = client_app_runner.ClientAppRunner()
    if runner_exists:
        app.client_runner = MagicMock()

    app.parent_lost()

    # Without a runner there is no run to stop yet: the recorded cause keeps the run from starting.
    assert (app.end_cause.outcome, app.end_cause.reason) == (EndOutcome.ABORTED, ClientEndReason.PARENT_LOST)
    if runner_exists:
        app.client_runner.abort.assert_called_once_with()


def test_end_of_the_run_is_logged_with_its_cause(caplog):
    events = []
    app, client = _boot(events)
    runner = MagicMock()

    def run(*_args, on_end, **_kwargs):
        app.end_cause.set(EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.RUNNER_FAILED, "task loop failed")
        on_end()

    runner.run.side_effect = run
    app.create_client_runner = lambda *_args: runner

    with caplog.at_level(logging.INFO):
        app.start_run("/app", _JOB_ARGS, "config", client, True, [])

    assert "outcome=execution_exception, reason=runner_failed, detail=task loop failed" in caplog.text


@pytest.mark.parametrize("lifetime", ["job", "task"])
def test_resource_policy_is_selected_after_admission_before_component_construction(tmp_path, monkeypatch, lifetime):
    events = []
    config = MagicMock(config_data={"execution_lifetime": lifetime})
    config.configure.side_effect = RuntimeError("stop before constructing components")
    monkeypatch.setattr(client_app_runner, "Workspace", MagicMock())
    monkeypatch.setattr(client_app_runner, "ClientJsonConfigurator", lambda **_kwargs: config)
    monkeypatch.setattr(client_app_runner, "get_job_meta_from_workspace", lambda *_args: {})
    monkeypatch.setattr(client_app_runner, "validate_cj_execution_lifetime", lambda *_args: events.append("admission"))
    monkeypatch.setattr(client_app_runner, "configure_task_collection", lambda: events.append("task statistics"))
    args = SimpleNamespace(
        workspace=str(tmp_path), client_name="site", job_id="job", client_config="config.json", set=[]
    )
    with pytest.raises(RuntimeError, match="stop before constructing"):
        client_app_runner.ClientAppRunner().create_client_runner(str(tmp_path), args, "config", MagicMock(), False)
    assert events == (["admission", "task statistics"] if lifetime == "task" else ["admission"])
    config.configure.assert_called_once_with()


def test_status_notification_names_the_job_the_launch_and_the_version():
    app, client = _boot([], launch_id="0042")

    _start(app, client, _runner(lambda on_ready, _on_end: on_ready()))

    assert notified_statuses(client) == [ClientStatus.STARTED, ClientStatus.READY]
    for call, message in zip(client.cell.send_request.call_args_list, notifications(client)):
        assert (call.kwargs["target"], call.kwargs["channel"]) == (PARENT_FQCN, CellChannel.CLIENT_MAIN)
        assert call.kwargs["optional"] is True
        assert message.get_header(RequestHeader.JOB_ID) == "job-1"
        assert message.get_header(RequestHeader.CJ_LAUNCH_ID) == "0042"
        assert message.get_header(CellMessageHeaderKeys.NVFLARE_VERSION) == nvflare.__version__
        assert message.body == {}


def test_notification_timeouts_come_from_the_job_config(monkeypatch):
    """The job config exists once the client runner is built: what it sets for the notifications is used."""
    for name, value in (("_sections", {}), ("_cmd_args", None), ("_var_dict", None), ("_var_values", {})):
        monkeypatch.setattr(ConfigService, name, value)
    clock = isolate_time(monkeypatch, client_app_runner)
    now = [0.0]
    clock.monotonic = lambda: now[0]

    def answer(**request):
        now[0] += 20.0
        if _status(request) == ClientStatus.STOPPED:
            return status_reply(return_code=ReturnCode.TIMEOUT)
        return status_reply()

    app, client = _boot([], answer)
    runner = _runner()

    def load_job_config(*_args):
        ConfigService.add_section(
            SystemConfigs.APPLICATION_CONF,
            {ConfigVarName.NOTIFY_CP_MSG_TIMEOUT: 20, ConfigVarName.NOTIFY_CP_RETRY_TIMEOUT: 60},
        )
        return runner

    app.create_client_runner = load_job_config
    app.start_run("/app", _JOB_ARGS, "config", client, True, [])
    app.end_cause.set(EndOutcome.COMPLETED, ClientEndReason.RUN_ENDED)
    app.report_end()

    # Tries of the report that end 20, 40 and 60 seconds into 60 seconds.
    assert notified_statuses(client) == [ClientStatus.STARTED] + [ClientStatus.STOPPED] * 3
    assert [call.kwargs["timeout"] for call in client.cell.send_request.call_args_list] == [20.0] * 4


def test_first_notification_waits_for_parent_connection():
    connected = threading.Event()
    looked_for_parent = threading.Event()
    sent_while_connected = []

    def answer(**_request):
        sent_while_connected.append(connected.is_set())
        return status_reply()

    def is_connected(fqcn):
        assert fqcn == PARENT_FQCN
        looked_for_parent.set()
        return connected.is_set()

    app, client = _boot([], answer)
    client.cell.core_cell.is_cell_connected.side_effect = is_connected
    runner = _runner()

    with ThreadGroup(connected) as threads:
        job = threads.start(_start, app, client, runner)
        assert looked_for_parent.wait(WAIT_TIMEOUT)

        _connect_parent(client, "server")  # Another cell: not what the notification waits for.
        job.join(timeout=_STILL_WAITING)
        assert job.is_alive()
        assert sent_while_connected == []  # Nothing is sent into a connection that does not exist yet.

        connected.set()
        _connect_parent(client)
        join_thread(job)

    # One request, acknowledged at the first try: no failed try and no retry delay.
    assert sent_while_connected == [True]
    assert notified_statuses(client) == [ClientStatus.STARTED]
    runner.run.assert_called_once()


def test_error_reply_is_not_an_ack():
    replies = {
        ClientStatus.STARTED: status_reply(error="request must originate from server"),
        ClientStatus.READY: status_reply(),
        ClientStatus.STOPPED: status_reply(error="exception_occurred: KeyError"),
    }
    app, client = _boot([], lambda **request: replies[_status(request)])

    def run(on_ready, on_end):
        on_ready()
        app.end_cause.set(EndOutcome.COMPLETED, ClientEndReason.RUN_ENDED)
        on_end()

    runner = _runner(run)
    _start(app, client, runner)

    # The parent processed each notification, so asking again cannot help; the run is not ended by it.
    assert notified_statuses(client) == [ClientStatus.STARTED, ClientStatus.READY, ClientStatus.STOPPED]
    runner.abort.assert_not_called()

    replies[ClientStatus.STOPPED] = status_reply()
    app.report_end()  # An error reply did not acknowledge the report: it is sent again before the exit.

    assert notified_statuses(client)[3:] == [ClientStatus.STOPPED]
    app.report_end()
    assert len(notifications(client)) == 4


@pytest.mark.parametrize(
    "reply",
    [status_reply(ack="notify status: 3"), status_reply(ack=None), status_reply(ack="")],
    ids=["text", "none", "empty"],
)
def test_reply_without_a_known_answer_is_not_an_ack(reply):
    app, client = _boot([], lambda **_request: reply)
    app.end_cause.set(EndOutcome.COMPLETED, ClientEndReason.RUN_ENDED)
    app._bind_parent(client.cell, "job-1")

    app.report_end()
    app.report_end()

    assert notified_statuses(client) == [ClientStatus.STOPPED] * 2


def test_report_retried_until_acked(monkeypatch):
    clock = isolate_time(monkeypatch, client_app_runner)
    now = [0.0]
    clock.monotonic = lambda: now[0]
    replies = []

    def answer(**request):
        now[0] += 4.0
        return replies.pop(0) if replies else status_reply(return_code=ReturnCode.TIMEOUT)

    app, client = _boot([], answer)
    app.end_cause.set(EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.RUNNER_FAILED, "task loop failed")
    app._bind_parent(client.cell, "job-1")

    app.report_end(retry=False)  # When the task loop is left: one try, so that the end sequence is not held up.
    assert len(notifications(client)) == 1

    # Before the exit: until the retry time is over.
    app.report_end()
    assert len(notifications(client)) == 1 + 4  # Tries that end 4, 8, 12 and 16 seconds into 15 seconds.

    replies[:] = [
        status_reply(return_code=ReturnCode.TARGET_UNREACHABLE),
        status_reply(return_code=ReturnCode.TIMEOUT),
        status_reply(),
    ]
    app.report_end()
    assert len(notifications(client)) == 5 + 3

    app.report_end()  # Acknowledged: nothing more to say.
    assert len(notifications(client)) == 8
    assert all(message.body == app.end_cause.to_dict() for message in notifications(client))


@pytest.mark.parametrize(
    "ack, cause",
    [
        (JobStatusAck.NOT_TRACKED, (EndOutcome.ABORTED, ClientEndReason.NOT_TRACKED)),
        (JobStatusAck.REJECTED, (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.CONFIG_ERROR)),
    ],
)
def test_not_tracked_is_final(ack, cause):
    """A parent that does not own this job process, or rejects it, ends the run; nothing is sent again."""
    app, client = _boot([], lambda **_request: status_reply(ack=ack, detail="why the parent refused"))
    runner = _runner()

    _start(app, client, runner)

    assert notified_statuses(client) == [ClientStatus.STARTED]
    assert (app.end_cause.outcome, app.end_cause.reason) == cause
    assert app.end_cause.detail == "why the parent refused"
    runner.abort.assert_called_once_with()  # The run is stopped, so that it does not start.
    app.report_end()
    assert notified_statuses(client) == [ClientStatus.STARTED]  # The parent takes no report from this process.


def test_not_tracked_answer_to_the_report_is_not_repeated():
    app, client = _boot([], lambda **_request: status_reply(ack=JobStatusAck.NOT_TRACKED))
    app.end_cause.set(EndOutcome.COMPLETED, ClientEndReason.RUN_ENDED)
    app._bind_parent(client.cell, "job-1")

    app.report_end()
    app.report_end()

    assert notified_statuses(client) == [ClientStatus.STOPPED]
    assert (app.end_cause.outcome, app.end_cause.reason) == (EndOutcome.COMPLETED, ClientEndReason.RUN_ENDED)


def test_cj_reannounces_after_cp_reconnect():
    """A parent that comes back may be a new process: the client job tells it again what it last announced."""
    answering, answer_now = threading.Event(), threading.Event()
    hold = []

    def answer(**request):
        if hold:
            answering.set()
            answer_now.wait()
        return status_reply()

    app, client = _boot([], answer)
    runner = _runner()
    in_run = []
    runner.run.side_effect = lambda *_args, on_ready, on_end: in_run.append(on_ready)

    _start(app, client, runner)
    _connect_parent(client, "server")
    assert notified_statuses(client) == [ClientStatus.STARTED]

    with ThreadGroup(answer_now) as threads:
        hold.append(True)
        # Returns while the parent has not answered: the cell must not wait for the parent's answer.
        join_thread(threads.start(_connect_parent, client))
        assert answering.wait(WAIT_TIMEOUT)
        answer_now.set()
        wait_for(lambda: len(notifications(client)) == 2)
        hold.clear()

        in_run[0]()  # The run is ready.
        _connect_parent(client)
        wait_for(lambda: len(notifications(client)) == 4)

    assert notified_statuses(client) == [
        ClientStatus.STARTED,
        ClientStatus.STARTED,
        ClientStatus.READY,
        ClientStatus.READY,
    ]
    assert not app.end_cause.is_set()
    runner.abort.assert_not_called()

    app.end_cause.set(EndOutcome.COMPLETED, ClientEndReason.RUN_ENDED)
    _connect_parent(client)  # A run that has ended has nothing to announce: its report follows.
    assert len(notifications(client)) == 4


def test_not_tracked_reannounce_ends_cj():
    answers = [status_reply(), status_reply(ack=JobStatusAck.NOT_TRACKED, detail="no run registered for this job")]
    app, client = _boot([], lambda **_request: answers.pop(0))
    runner = _runner()
    _start(app, client, runner)

    _connect_parent(client)
    wait_for(lambda: runner.abort.call_count == 1)

    assert (app.end_cause.outcome, app.end_cause.reason) == (EndOutcome.ABORTED, ClientEndReason.NOT_TRACKED)
    assert app.end_cause.detail == "no run registered for this job"
    app.report_end()
    assert notified_statuses(client) == [ClientStatus.STARTED, ClientStatus.STARTED]  # No report to that parent.


class _Timers:
    """Stands in for threading.Timer: records the timers that are created and started, and fires none."""

    def __init__(self):
        self.created = []

    def __call__(self, interval, function, args=()):
        timer = MagicMock(interval=interval, function=function, args=args)
        self.created.append(timer)
        return timer


def _isolated_timers(monkeypatch):
    """Give the app runner module its own timer class, so that no other thread of the test process gets it."""
    timers = _Timers()
    monkeypatch.setattr(client_app_runner, "threading", SimpleNamespace(**{**vars(threading), "Timer": timers}))
    return timers


def _worker_app(**kwargs):
    """A ClientAppRunner that ends its process as the client job process does."""
    return _boot(
        [],
        orphan_end_grace=worker_process.ORPHAN_END_GRACE,
        orphan_exit=functools.partial(worker_process._orphan_exit, "job-1"),
        **kwargs,
    )


@pytest.mark.parametrize("orphaned_by", ["parent_lost", "not_tracked"])
def test_orphaned_cj_arms_the_exit_deadline(monkeypatch, orphaned_by):
    """Nobody can stop a client job whose parent is gone or does not track it: the end of its run is bounded."""
    timers = _isolated_timers(monkeypatch)
    not_tracked = status_reply(ack=JobStatusAck.NOT_TRACKED)
    app, client = _worker_app(answer=(lambda **_request: not_tracked) if orphaned_by == "not_tracked" else None)
    runner = _runner()

    if orphaned_by == "parent_lost":
        _start(app, client, runner)
        app.parent_lost()
    else:
        _start(app, client, runner)

    (timer,) = timers.created
    assert timer.interval == worker_process.ORPHAN_END_GRACE == 10.0
    assert timer.daemon is True
    timer.start.assert_called_once_with()
    runner.abort.assert_called_once_with()
    with (
        patch.object(worker_process.os, "_exit") as exit_process,
        patch.object(worker_process.logging, "shutdown") as flush_logs,
    ):
        timer.function(*timer.args)
    flush_logs.assert_called_once_with()
    exit_process.assert_called_once_with(ProcessExitCode.EXCEPTION)


def test_orphan_exit_is_armed_once_and_not_for_other_causes(monkeypatch):
    timers = _isolated_timers(monkeypatch)
    answers = {ClientStatus.STARTED: status_reply(), ClientStatus.READY: status_reply()}
    app, client = _worker_app(answer=lambda **request: answers[_status(request)])

    def run(on_ready, on_end):
        on_ready()
        app.stop()  # A stop that the parent requested.
        app.end_cause.set(EndOutcome.ABORTED, ClientEndReason.STOP_REQUESTED, "aborted by server")
        on_end()

    # A run that the parent stops, a failure, a run that the server ends, a rejection: the parent is there
    # and stops the client job when it has to.
    answers[ClientStatus.STOPPED] = status_reply()
    _start(app, client, _runner(run))
    for cause in (
        (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.RUNNER_FAILED),
        (EndOutcome.COMPLETED, ClientEndReason.RUN_ENDED),
    ):
        other, other_client = _worker_app()
        other.end_cause.set(*cause)
        other._bind_parent(other_client.cell, "job-1")
        other.report_end()
    rejected, rejected_client = _worker_app(answer=lambda **_request: status_reply(ack=JobStatusAck.REJECTED))
    _start(rejected, rejected_client, _runner())
    assert timers.created == []

    # The parent stops tracking the client job while its run ends, and is then lost as well.
    answers[ClientStatus.STOPPED] = status_reply(ack=JobStatusAck.NOT_TRACKED)
    late, late_client = _worker_app(answer=lambda **request: answers[_status(request)])
    late.end_cause.set(EndOutcome.COMPLETED, ClientEndReason.RUN_ENDED)
    late._bind_parent(late_client.cell, "job-1")
    late.report_end()
    assert len(timers.created) == 1
    late.parent_lost()
    late.parent_lost()

    assert len(timers.created) == 1
    # A client job that already completed keeps its cause; only the end of its run is bounded.
    assert (late.end_cause.outcome, late.end_cause.reason) == (EndOutcome.COMPLETED, ClientEndReason.RUN_ENDED)


def test_runner_without_an_orphan_exit_does_not_end_its_process(monkeypatch):
    timers = _isolated_timers(monkeypatch)
    app, _client = _boot([])

    app.parent_lost()

    assert timers.created == []
    assert (app.end_cause.outcome, app.end_cause.reason) == (EndOutcome.ABORTED, ClientEndReason.PARENT_LOST)
