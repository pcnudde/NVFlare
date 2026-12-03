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

"""The main function of a server job process: its boot, what it tells its parent at the end, and its exit code."""

import runpy
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nvflare.apis.fl_constant import ServerCommandKey, ServerCommandNames
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.fuel.f3.cellnet.defs import ReturnCode
from nvflare.fuel.f3.cellnet.utils import make_reply
from nvflare.fuel.f3.drivers.aio_context import AioContext
from nvflare.fuel.f3.mpm import MainProcessMonitor as mpm
from nvflare.private.defs import CellMessageHeaderKeys, JobProcessReplyKey
from nvflare.private.fed.app.server import runner_process
from nvflare.private.fed.app.utils import monitor_parent_process
from nvflare.private.fed.server import server_app_runner
from nvflare.private.fed.server.server_engine import ServerEngine
from nvflare.private.fed.utils.end_cause import EndOutcome, EndReason, ProcessEndCause

JOB_ID = "job-1"
PARTICIPANTS = {
    ServerCommandKey.JOB_ID: JOB_ID,
    ServerCommandKey.CLIENTS: [{"name": "site-1"}],
    ServerCommandKey.ROSTER: {
        "version": 0,
        "min_sites": 1,
        "required_sites": [],
        "sites": {"site-1": {"state": "ok", "reason": "", "detail": ""}},
    },
    ServerCommandKey.CLIENT_TOKENS: {"site-1": "token-1"},
}
HELLO = ServerCommandNames.GET_CLIENTS
REPORT = ServerCommandNames.UPDATE_RUN_STATUS
RUNTIME_SHUTDOWN = "runtime_shutdown"
PROCESS_CLEANUP = "process_cleanup"
COMPLETED = (EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE, "")
PANIC = (EndOutcome.EXECUTION_EXCEPTION, EndReason.FATAL_SYSTEM_ERROR, "fatal system error reported by site-1")


class _JobProcess:
    """A server job process whose parent, configuration, run and runtime are stand-ins.

    The main function, the server app runner and the link to the parent are real.
    """

    def __init__(self, tmp_path, monkeypatch):
        self.args = SimpleNamespace(
            set=[],
            workspace=str(tmp_path),
            job_id=JOB_ID,
            token_signature="signature",
            ssid="session",
            app_root=str(tmp_path),
            root_url="root",
            parent_url="parent",
        )
        # What the process does that others can see, in order: its requests to the parent and its runtime shutdown.
        self.steps = []
        self.reply = make_reply(ReturnCode.OK, "", None)
        self.parent = MagicMock(name="job_cell")
        self.parent.core_cell.is_cell_connected.return_value = True
        self.parent.send_request.side_effect = self._answer
        self.end_cause = ProcessEndCause()
        self.server = MagicMock(name="server")
        self.server.end_cause = self.end_cause
        self.server.server_runner = None
        self.server.stop_run.side_effect = lambda outcome, reason, detail="": self.end_cause.set(
            outcome, reason, detail or ""
        )
        self.server.engine = MagicMock(spec=ServerEngine)
        self.server.create_job_cell.return_value = self.parent
        self.job_config = MagicMock(name="job_config")

        self.starter_config = MagicMock(name="starter_config")
        self.starter_config.deployer.create_fl_server.return_value = ({}, self.server)
        monkeypatch.setattr(runner_process, "parse_vars", lambda _: {"secure_train": False})
        monkeypatch.setattr(runner_process, "FLServerStarterConfiger", lambda **_: self.starter_config)
        monkeypatch.setattr(runner_process.os, "chdir", lambda _: None)
        local_threading = SimpleNamespace(**vars(runner_process.threading))
        self.monitor_thread = local_threading.Thread = MagicMock(name="parent_monitor")
        monkeypatch.setattr(runner_process, "threading", local_threading)
        for name in (
            "Workspace",
            "JobResourceCollector",
            "download_workspace",
            "refresh_custom_dir_import_path",
            "set_stats_pool_config_for_job",
            "fobs_initialize",
            "security_init_for_job",
            "configure_logging",
            "get_script_logger",
            "register_ext_decomposers",
            "set_add_auth_headers_filters",
        ):
            monkeypatch.setattr(runner_process, name, MagicMock(name=name))
        monkeypatch.setattr(
            runner_process,
            "shutdown_job_process_runtime",
            MagicMock(side_effect=lambda **_: self.steps.append(RUNTIME_SHUTDOWN)),
        )
        monkeypatch.setattr(server_app_runner, "ServerJsonConfigurator", self.job_config)
        monkeypatch.setattr(server_app_runner, "_set_up_run_config", MagicMock(name="run_config"))

    def _answer(self, **request):
        self.steps.append(request["topic"])
        return self.reply

    def parent_answers(self, payload, return_code=ReturnCode.OK):
        self.reply = make_reply(return_code, "", payload)

    def run_ends_with(self, *causes):
        """Makes the run publish its runner and end with the given causes, recorded in that order."""

        def run(*_):
            self.server.server_runner = MagicMock(name="server_runner")
            for cause in causes:
                self.end_cause.set(*cause)

        self.server.start_run.side_effect = run

    def run(self):
        return runner_process.main(self.args)

    def requests_to_parent(self):
        return [call.kwargs["topic"] for call in self.parent.send_request.call_args_list]

    def reports(self):
        """Returns the job and the payload of each terminal report that was sent to the parent."""
        requests = [call.kwargs for call in self.parent.send_request.call_args_list]
        return [
            (request["request"].get_header(CellMessageHeaderKeys.JOB_ID), request["request"].payload)
            for request in requests
            if request["topic"] == REPORT
        ]

    def cause(self):
        return self.end_cause.outcome, self.end_cause.reason, self.end_cause.detail


@pytest.fixture
def process(tmp_path, monkeypatch):
    return _JobProcess(tmp_path, monkeypatch)


def test_hello_participants_are_set_before_start_run(process):
    process.parent_answers(PARTICIPANTS)
    steps = []
    process.server.engine.set_job_participants.side_effect = lambda reply: steps.append(("participants", reply))
    process.server.start_run.side_effect = lambda job_id, *_: steps.append(("run", job_id))

    process.run()

    assert steps == [("participants", PARTICIPANTS), ("run", JOB_ID)]
    assert process.requests_to_parent() == [HELLO]
    assert not process.end_cause.is_set()


def test_hello_stop_skips_start_run(process):
    process.parent_answers(
        {JobProcessReplyKey.STOP: EndReason.STOP_REQUESTED, JobProcessReplyKey.DETAIL: "aborted while starting"}
    )

    exit_code = process.run()

    process.server.start_run.assert_not_called()
    process.server.engine.set_job_participants.assert_not_called()
    assert process.cause() == (EndOutcome.ABORTED, EndReason.STOP_REQUESTED, "aborted while starting")
    assert process.requests_to_parent() == [HELLO], "a stop by the parent must not be reported back to it"
    process.server.stop_training.assert_called_once_with()
    assert exit_code == 0


def test_hello_answer_without_participants_is_a_reported_boot_failure(process):
    process.parent_answers({ServerCommandKey.JOB_ID: JOB_ID, ServerCommandKey.CLIENTS: None})

    with pytest.raises(RuntimeError, match="without participants"):
        process.run()

    process.server.start_run.assert_not_called()
    outcome, reason, detail = process.cause()
    assert (outcome, reason) == (EndOutcome.EXECUTION_EXCEPTION, EndReason.BOOT_FAILED)
    ((_, report),) = process.reports()
    assert (report["outcome"], report["reason"], report["detail"]) == (outcome, reason, detail)
    assert process.steps == [HELLO, REPORT, RUNTIME_SHUTDOWN]


def test_fatal_run_exits_nonzero(process):
    process.parent_answers(PARTICIPANTS)
    process.run_ends_with(PANIC)

    exit_code = process.run()

    assert exit_code == ProcessExitCode.EXCEPTION, "a failed run must be visible in the exit code of the process"
    outcome, reason, detail = PANIC
    assert process.reports() == [
        (
            JOB_ID,
            {
                "outcome": outcome,
                "reason": reason,
                "detail": detail,
                "time": process.end_cause.time,
            },
        )
    ]


def test_completed_run_is_reported_and_exits_zero(process):
    process.parent_answers(PARTICIPANTS)
    process.run_ends_with(COMPLETED)

    assert process.run() == 0

    ((job_id, report),) = process.reports()
    assert job_id == JOB_ID
    assert report == {
        "outcome": EndOutcome.COMPLETED,
        "reason": EndReason.WORKFLOWS_DONE,
        "detail": "",
        "time": process.end_cause.time,
    }


def test_late_error_exits_nonzero(process):
    process.parent_answers(PARTICIPANTS)
    process.run_ends_with(COMPLETED, PANIC)

    exit_code = process.run()

    assert exit_code == ProcessExitCode.EXCEPTION, "an error after the run completed must leave a trace"
    assert process.cause() == COMPLETED
    ((_, report),) = process.reports()
    assert (report["outcome"], report["reason"]) == (EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE)


def test_report_sent_before_runtime_shutdown(process):
    process.parent_answers(PARTICIPANTS)
    process.run_ends_with(COMPLETED)

    process.run()

    assert process.steps == [HELLO, REPORT, RUNTIME_SHUTDOWN], "the report needs the cell that the shutdown stops"


@pytest.mark.parametrize(
    "failed_in, reason, steps",
    [
        ("job_config", EndReason.BOOT_FAILED, [REPORT, RUNTIME_SHUTDOWN]),
        ("participants", EndReason.BOOT_FAILED, [HELLO, REPORT, RUNTIME_SHUTDOWN]),
        ("run", EndReason.RUNNER_FAILED, [HELLO, REPORT, RUNTIME_SHUTDOWN]),
    ],
)
def test_failure_on_the_main_thread_is_recorded_reported_and_raised(failed_in, reason, steps, process):
    process.parent_answers(PARTICIPANTS)
    error = RuntimeError("the main thread failed here")
    if failed_in == "job_config":
        process.job_config.side_effect = error
    elif failed_in == "participants":
        process.server.engine.set_job_participants.side_effect = error
    else:

        def fail_with_a_runner(*_):
            process.server.server_runner = MagicMock(name="server_runner")
            raise error

        process.server.start_run.side_effect = fail_with_a_runner

    with pytest.raises(RuntimeError) as raised:
        process.run()

    assert raised.value is error
    outcome, cause_reason, detail = process.cause()
    assert (outcome, cause_reason) == (EndOutcome.EXECUTION_EXCEPTION, reason)
    assert "the main thread failed here" in detail
    ((job_id, report),) = process.reports()
    assert job_id == JOB_ID, "the job of the report is the job of the process arguments"
    assert (report["outcome"], report["reason"], report["detail"]) == (outcome, reason, detail)
    assert process.steps == steps
    process.server.stop_training.assert_called_once_with()


def test_parent_monitor_is_a_daemon_thread_that_is_stopped_and_joined_at_the_end(process):
    process.parent_answers(PARTICIPANTS)
    process.run_ends_with(COMPLETED)
    monitor = process.monitor_thread.return_value
    stopped_at_join = []

    def join(timeout):
        stop_event = process.monitor_thread.call_args.kwargs["args"][2]
        stopped_at_join.append((stop_event.is_set(), timeout))

    monitor.join.side_effect = join

    process.run()

    thread_args = process.monitor_thread.call_args.kwargs
    assert thread_args["target"] is monitor_parent_process
    assert thread_args["daemon"] is True, "a monitor that hangs must not keep the process alive"
    monitor.start.assert_called_once_with()
    assert stopped_at_join == [(True, runner_process.PARENT_MONITOR_JOIN_TIMEOUT)]


# fmt: off
_SERVER_JOB_ARGV = [
    "runner_process.py", "--workspace", "/ws", "--fed_server", "fed_server.json", "--app_root", "/ws/job-1/app",
    "--job_id", JOB_ID, "--token_signature", "signature", "--root_url", "grpc://server:8002", "--ssid", "ssid",
    "--parent_url", "tcp://server:8004",
]
# fmt: on


def test_server_job_entry_point_leaves_the_process_without_a_shutdown_sleep(monkeypatch):
    runs = []

    def run(**run_args):
        runs.append(run_args)
        return 7

    monkeypatch.setattr(mpm, "run", staticmethod(run))
    monkeypatch.setattr(sys, "argv", _SERVER_JOB_ARGV)

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(runner_process.__file__, run_name="__main__")

    assert exit_info.value.code == 7
    (run_args,) = runs
    # The main function stops the communication of the process itself: the process cleanup has nothing to wait for.
    # Threads that the run left behind get a bounded time to end instead.
    assert run_args.pop("shutdown_grace_time") == 0
    assert run_args.pop("thread_grace_time") == runner_process.THREAD_GRACE_TIME
    assert runner_process.THREAD_GRACE_TIME > 0
    assert run_args.pop("main_func").__name__ == "main"
    # The monitor calls the main function with every argument that is not its own.
    assert list(run_args) == ["args"]
    assert run_args["args"].job_id == JOB_ID


@pytest.fixture
def process_monitor(monkeypatch):
    """The monitor that runs the main function of a process, apart from what other tests left in this process."""
    monkeypatch.setattr(mpm, "_cleanup_cbs", [])
    monkeypatch.setattr(mpm, "_stopping", False)
    monkeypatch.setattr(mpm, "_logger", MagicMock(name="monitor_logger"))
    # A thread of another test that is still alive would make the monitor force this process to exit.
    monkeypatch.setattr(mpm, "_join_threads", lambda _: [])
    monkeypatch.setattr(AioContext, "close_global_context", MagicMock(name="close_global_context"))
    return mpm


def _run_under_monitor(process, process_monitor):
    """Runs the main function as the process does; returns the exit code of the process."""

    def process_cleanup():
        process.steps.append(PROCESS_CLEANUP)

    process_monitor.add_cleanup_cb(process_cleanup)

    try:
        return process_monitor.run(main_func=runner_process.main, shutdown_grace_time=0, args=process.args)
    except BaseException as error:
        pytest.fail(f"{type(error).__name__} left the process monitor: the process would exit with its code")


EXIT_REQUESTS = pytest.mark.parametrize(
    "stop", [SystemExit(0), KeyboardInterrupt()], ids=lambda stop: type(stop).__name__
)


@EXIT_REQUESTS
@pytest.mark.parametrize("stopped_in", ["job_decomposers", "starter_config", "site_decomposers"])
def test_main_thread_stopped_before_the_server_exists_ends_the_process_as_failed(
    stopped_in, stop, process, process_monitor
):
    if stopped_in == "job_decomposers":
        runner_process.fobs_initialize.side_effect = stop
    elif stopped_in == "starter_config":
        process.starter_config.configure.side_effect = stop
    else:
        runner_process.register_ext_decomposers.side_effect = stop

    exit_code = _run_under_monitor(process, process_monitor)

    assert exit_code == ProcessExitCode.EXCEPTION, "exit code 0 would tell the parent nothing of the failure"
    process.starter_config.deployer.create_fl_server.assert_not_called()
    assert process.steps == [PROCESS_CLEANUP], "the process must end through its shutdown"
    assert process_monitor.is_stopping()


def test_exit_of_the_startup_content_check_keeps_its_exit_code(process):
    runner_process.security_init_for_job.side_effect = SystemExit(1)

    with pytest.raises(SystemExit) as exit_request:
        process.run()

    assert exit_request.value.code == 1
    process.starter_config.configure.assert_not_called()


@EXIT_REQUESTS
def test_main_thread_stopped_without_an_error_ends_the_process_as_failed(stop, process, process_monitor):
    process.job_config.return_value.configure.side_effect = stop

    exit_code = _run_under_monitor(process, process_monitor)

    assert exit_code == ProcessExitCode.EXCEPTION, "the exit code must agree with the recorded failure"
    outcome, reason, detail = process.cause()
    assert (outcome, reason) == (EndOutcome.EXECUTION_EXCEPTION, EndReason.BOOT_FAILED)
    assert type(stop).__name__ in detail
    ((job_id, report),) = process.reports()
    assert (job_id, report["outcome"], report["reason"], report["detail"]) == (JOB_ID, outcome, reason, detail)
    assert process.steps == [REPORT, RUNTIME_SHUTDOWN, PROCESS_CLEANUP], "the process must end through its shutdown"
    assert process_monitor.is_stopping()


def test_failure_after_a_stop_by_the_parent_is_not_reported(process):
    process.parent_answers(PARTICIPANTS)
    stopped = (EndOutcome.ABORTED, EndReason.STOP_REQUESTED, "aborted by admin")

    def fail_after_the_stop(*_):
        process.server.stop_run(*stopped)
        raise RuntimeError("the end sequence failed")

    process.server.start_run.side_effect = fail_after_the_stop

    with pytest.raises(RuntimeError, match="the end sequence failed"):
        process.run()

    assert process.cause() == stopped
    assert process.steps == [HELLO, RUNTIME_SHUTDOWN]
