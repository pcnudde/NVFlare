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

import runpy
import sys
import threading
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from nvflare.apis.fl_constant import WorkspaceConstants
from nvflare.fuel.common.excepts import ComponentNotAuthorized, ConfigError
from nvflare.fuel.f3.mpm import MainProcessMonitor
from nvflare.private.defs import ClientEndReason, RequestHeader
from nvflare.private.fed.app.client import worker_process
from nvflare.private.fed.app.utils import monitor_parent_process
from nvflare.private.fed.client import client_app_runner
from nvflare.private.fed.client.client_app_runner import ClientAppRunner
from nvflare.private.fed.client.client_status import ClientStatus
from nvflare.private.fed.utils.end_cause import EndOutcome, ProcessEndCause
from tests.timing_utils import WAIT_TIMEOUT
from tests.worker_process_utils import _worker_runtime, notifications, notified_statuses, status_reply


@pytest.fixture(autouse=True)
def isolated_cleanup_registration(monkeypatch):
    monkeypatch.setattr(MainProcessMonitor, "_cleanup_cbs", [])


@pytest.mark.parametrize("execution_fails", [False, True])
@pytest.mark.parametrize("cleanup_stage", ["shutdown_job_process_runtime", "create_stats_pool_files_for_job"])
def test_worker_preserves_execution_exception_when_cleanup_fails(tmp_path, execution_fails, cleanup_stage):
    runner = MagicMock()
    execution_error = RuntimeError("runner failed")
    cleanup_error = RuntimeError("publication failed")
    if execution_fails:
        runner.run.side_effect = execution_error

    with (
        _worker_runtime(tmp_path, runner) as (args, client),
        patch.object(worker_process, cleanup_stage, side_effect=cleanup_error),
        # Real pool shutdown is exercised in the integration subprocess tests; do not
        # stop the shared pytest process's executors when testing archival errors.
        patch("nvflare.private.fed.app.job_process_cleanup.shutdown_f3_streaming"),
        patch("nvflare.private.fed.app.job_process_cleanup.security_close"),
    ):
        with pytest.raises(RuntimeError) as exc_info:
            worker_process.main(args)
        if execution_fails:
            client.terminate.assert_not_called()
            MainProcessMonitor._do_cleanup(threading.Event())

    assert exc_info.value is (execution_error if execution_fails else cleanup_error)
    client.terminate.assert_called_once()


def test_normal_worker_cleanup_stays_on_the_main_thread(tmp_path):
    cleanup_threads = []
    with (
        _worker_runtime(tmp_path, MagicMock()) as (args, _client),
        patch.object(
            worker_process,
            "shutdown_job_process_runtime",
            side_effect=lambda **_kwargs: cleanup_threads.append(threading.current_thread()),
        ),
    ):
        worker_process.main(args)

    assert cleanup_threads == [threading.current_thread()]


def test_cj_boot_keeps_supervisor_markers(tmp_path):
    marker_names = [WorkspaceConstants.SHUTDOWN_FILE, WorkspaceConstants.RESTART_FILE]
    for name in marker_names:
        (tmp_path / name).touch()
    runner = MagicMock()

    with (
        _worker_runtime(tmp_path, runner) as (args, _client),
        patch.object(worker_process, "shutdown_job_process_runtime"),
    ):
        worker_process.main(args)

    runner.run.assert_called_once()
    assert [name for name in marker_names if (tmp_path / name).exists()] == marker_names


@contextmanager
def _worker_with_end_cause(tmp_path, runner):
    """The worker runtime, plus the end cause that the worker main function creates for the process."""
    cause = ProcessEndCause()
    with (
        _worker_runtime(tmp_path, runner) as (args, _client),
        patch.object(worker_process, "ProcessEndCause", return_value=cause),
        patch.object(worker_process, "shutdown_job_process_runtime"),
    ):
        yield args, cause


def _report(client):
    """The terminal report the worker sent to its client parent: (status, outcome, reason, detail)."""
    message = notifications(client)[-1]
    body = message.body
    return message.get_header(RequestHeader.JOB_STATUS), body["outcome"], body["reason"], body["detail"]


@pytest.mark.parametrize(
    "error, reason",
    [
        (ConfigError("bad job config"), ClientEndReason.CONFIG_ERROR),
        (ComponentNotAuthorized("component not authorized"), ClientEndReason.UNSAFE_JOB),
    ],
    ids=["config_error", "unsafe_job"],
)
def test_job_config_failure_is_reported_to_the_parent_before_the_worker_ends(tmp_path, error, reason):
    """A job config that cannot be used is told to the client parent: it does not have to guess from an exit code."""
    steps = []

    with (
        _worker_runtime(tmp_path, MagicMock()) as (args, client),
        patch.object(ClientAppRunner, "create_client_runner", side_effect=error),
        patch.object(
            worker_process, "upload_results_on_shutdown", side_effect=lambda *a, **kw: steps.append("archive")
        ),
        patch.object(worker_process, "shutdown_job_process_runtime"),
    ):
        client.cell.send_request.side_effect = lambda **_request: steps.append("report") or status_reply()
        with pytest.raises(type(error)):
            worker_process.main(args)
        MainProcessMonitor._do_cleanup(threading.Event())

    # No status preceded the failure: the report is the first and only thing the parent hears.
    assert notified_statuses(client) == [ClientStatus.STOPPED]
    assert _report(client) == (
        ClientStatus.STOPPED,
        EndOutcome.EXECUTION_EXCEPTION,
        reason,
        f"{type(error).__name__}: {error}",
    )
    assert steps == ["report", "archive"]


def test_end_of_the_run_is_reported_before_the_results_are_archived(tmp_path):
    steps = []
    runner = MagicMock()

    def run(*_args, on_ready, on_end):
        on_ready()
        cause.set(EndOutcome.COMPLETED, ClientEndReason.RUN_ENDED)
        steps.append("run ended")

    runner.run.side_effect = run
    cause = ProcessEndCause()

    def cleanup(before_streaming_shutdown=None, **_kwargs):
        before_streaming_shutdown()

    with (
        _worker_runtime(tmp_path, runner) as (args, client),
        patch.object(worker_process, "ProcessEndCause", return_value=cause),
        patch.object(
            worker_process, "upload_results_on_shutdown", side_effect=lambda *a, **kw: steps.append("archive")
        ),
        patch.object(worker_process, "shutdown_job_process_runtime", side_effect=cleanup),
    ):
        client.cell.send_request.side_effect = lambda **_request: steps.append("notified") or status_reply()
        assert worker_process.main(args) is None

    # The run did not report its end itself: the worker does, before anything that can take long or fail.
    assert steps == ["notified", "notified", "run ended", "notified", "archive"]
    assert notified_statuses(client) == [ClientStatus.STARTED, ClientStatus.READY, ClientStatus.STOPPED]
    assert _report(client) == (ClientStatus.STOPPED, EndOutcome.COMPLETED, ClientEndReason.RUN_ENDED, "")


def test_worker_notifies_its_parent_with_the_launch_id_it_was_started_with(tmp_path):
    with (
        _worker_runtime(tmp_path, MagicMock()) as (args, client),
        patch.object(worker_process, "shutdown_job_process_runtime"),
    ):
        args.set = ["uid=site-1", f"{RequestHeader.CJ_LAUNCH_ID}=0042"]
        worker_process.main(args)

    # The id is taken as text: read as a number it would not be the id that the parent gave.
    assert [message.get_header(RequestHeader.CJ_LAUNCH_ID) for message in notifications(client)] == ["0042", "0042"]


def test_failure_to_report_the_end_does_not_keep_the_worker_from_its_cleanup(tmp_path):
    with (
        _worker_runtime(tmp_path, MagicMock()) as (args, client),
        patch.object(ClientAppRunner, "report_end", side_effect=RuntimeError("job cell is closed")),
        patch.object(worker_process, "shutdown_job_process_runtime") as cleanup,
    ):
        assert worker_process.main(args) is None

    cleanup.assert_called_once()
    client.terminate.assert_called_once()


def _fail_job_config(error):
    return patch.object(ClientAppRunner, "create_client_runner", side_effect=error)


def _fail_started_run(error):
    def run(*_args, on_ready, **_kwargs):
        on_ready()
        raise error

    return patch.object(ClientAppRunner, "create_client_runner", return_value=MagicMock(run=run))


@pytest.mark.parametrize(
    "failure, error, expected_reason",
    [
        (_fail_job_config, ConfigError("bad job config"), ClientEndReason.CONFIG_ERROR),
        (_fail_job_config, ComponentNotAuthorized("component not authorized"), ClientEndReason.UNSAFE_JOB),
        (_fail_job_config, RuntimeError("cannot sync"), ClientEndReason.BOOT_FAILED),
        (_fail_started_run, RuntimeError("end sequence failed"), ClientEndReason.RUNNER_FAILED),
    ],
    ids=["config_error", "unsafe_job", "boot_failed", "runner_failed"],
)
def test_failure_of_the_worker_is_recorded_by_kind(tmp_path, failure, error, expected_reason):
    with _worker_with_end_cause(tmp_path, MagicMock()) as (args, cause), failure(error):
        with pytest.raises(type(error)) as exc_info:
            worker_process.main(args)
        MainProcessMonitor._do_cleanup(threading.Event())

    assert exc_info.value is error
    assert (cause.outcome, cause.reason) == (EndOutcome.EXECUTION_EXCEPTION, expected_reason)
    assert str(error) in cause.detail


def test_cause_recorded_by_the_run_is_kept_when_the_worker_fails_afterwards(tmp_path):
    def run(*_args, **_kwargs):
        cause.set(EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.TASK_INTERRUPTED, "worker timed out")
        raise RuntimeError("worker timed out")

    with _worker_with_end_cause(tmp_path, MagicMock(run=run)) as (args, cause):
        with pytest.raises(RuntimeError, match="worker timed out"):
            worker_process.main(args)
        MainProcessMonitor._do_cleanup(threading.Event())

    assert (cause.outcome, cause.reason) == (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.TASK_INTERRUPTED)


def test_exit_request_outside_the_task_loop_ends_the_worker_as_a_failure(tmp_path):
    runner = MagicMock()
    runner.run.side_effect = SystemExit(3)

    with _worker_with_end_cause(tmp_path, runner) as (args, cause):
        # An exit request would leave the process past its exit path; an error takes that path.
        with pytest.raises(RuntimeError, match="client job stopped by SystemExit") as exc_info:
            worker_process.main(args)
        MainProcessMonitor._do_cleanup(threading.Event())

    assert isinstance(exc_info.value.__cause__, SystemExit)
    assert (cause.outcome, cause.reason) == (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.BOOT_FAILED)


def test_worker_that_ends_without_a_cause_is_recorded_as_a_failure(tmp_path):
    with _worker_with_end_cause(tmp_path, MagicMock()) as (args, cause):
        assert worker_process.main(args) is None

    assert (cause.outcome, cause.reason) == (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.RUNNER_FAILED)


def test_worker_whose_run_completed_records_no_failure(tmp_path):
    def run(*_args, **_kwargs):
        cause.set(EndOutcome.COMPLETED, ClientEndReason.RUN_ENDED)

    with _worker_with_end_cause(tmp_path, MagicMock(run=run)) as (args, cause):
        assert worker_process.main(args) is None

    assert (cause.outcome, cause.reason) == (EndOutcome.COMPLETED, ClientEndReason.RUN_ENDED)
    assert cause.late_error == ""
    assert not cause.failed


def test_normal_teardown_does_not_abort_runner(tmp_path):
    runner = MagicMock()
    monitor_threads = []

    def monitor(parent_watch, parent_pid, stop_event):
        monitor_threads.append(threading.current_thread())
        monitor_parent_process(parent_watch, parent_pid, stop_event)

    with (
        _worker_with_end_cause(tmp_path, runner) as (args, cause),
        patch.object(worker_process, "monitor_parent_process", monitor),
    ):
        worker_process.main(args)

    # The monitor of the parent process, which is alive, ended with the worker and stopped nothing.
    assert [thread.is_alive() for thread in monitor_threads] == [False]
    runner.abort.assert_not_called()
    assert cause.reason != ClientEndReason.PARENT_LOST


def test_parent_loss_is_recorded_and_stops_the_runner(tmp_path, monkeypatch):
    runner = MagicMock()
    running, parent_lost = threading.Event(), threading.Event()
    timers = []
    # The app runner module gets its own timer class: no other thread of the test process must get it.
    app_runner_threading = SimpleNamespace(
        **{**vars(threading), "Timer": lambda *args, **kwargs: timers.append((args, kwargs)) or MagicMock()}
    )
    monkeypatch.setattr(client_app_runner, "threading", app_runner_threading)

    def monitor(parent_watch, _parent_pid, _stop_event):
        if running.wait(WAIT_TIMEOUT):
            parent_watch.stop()
        parent_lost.set()

    def run(*_args, **_kwargs):
        running.set()
        assert parent_lost.wait(WAIT_TIMEOUT), "the parent monitor did not report the loss of the parent"

    runner.run.side_effect = run
    cause = ProcessEndCause()

    with (
        _worker_runtime(tmp_path, runner) as (args, client),
        patch.object(worker_process, "ProcessEndCause", return_value=cause),
        patch.object(worker_process, "shutdown_job_process_runtime"),
        patch.object(worker_process, "monitor_parent_process", monitor),
    ):
        worker_process.main(args)
        orphan_exit = worker_process._orphan_exit

    assert (cause.outcome, cause.reason) == (EndOutcome.ABORTED, ClientEndReason.PARENT_LOST)
    runner.abort.assert_called_once_with()
    # There is no parent to report to; the worker bounds the end of its run instead.
    assert ClientStatus.STOPPED not in notified_statuses(client)
    ((grace, exit_worker), exit_args) = (timers[0][0], timers[0][1])
    assert len(timers) == 1
    assert grace == worker_process.ORPHAN_END_GRACE
    exit_worker(*exit_args["args"])
    orphan_exit.assert_called_once_with("job-1", "client parent process is gone")


def test_failed_worker_still_archives_after_command_close_failure(tmp_path, caplog):
    calls = []
    runner = MagicMock()
    runner.run.side_effect = RuntimeError("original runner failure")
    runner.abort.side_effect = lambda: calls.append("abort")

    def fail_close():
        calls.append("close")
        raise RuntimeError("command gate failed")

    with (
        _worker_runtime(tmp_path, runner) as (args, client),
        patch.object(ClientAppRunner, "close", side_effect=fail_close),
        patch.object(
            worker_process, "upload_results_on_shutdown", side_effect=lambda *a, **kw: calls.append("archive")
        ),
        patch.object(worker_process, "shutdown_job_process_runtime", side_effect=lambda **kw: calls.append("runtime")),
    ):
        with pytest.raises(RuntimeError, match="original runner failure"):
            worker_process.main(args)
        assert calls == ["close", "abort", "archive"]
        MainProcessMonitor._do_cleanup(threading.Event())

    assert calls == ["close", "abort", "archive", "runtime"]
    assert "command gate failed" in caplog.text
    client.terminate.assert_called_once()


# fmt: off
_WORKER_ARGV = [
    "worker_process.py", "--workspace", "/ws", "--startup", "/ws/startup", "--job_id", "job-1",
    "--client_name", "site-1", "--sp_target", "server:8002", "--sp_scheme", "grpc",
    "--parent_url", "stcp://site-1:8004", "--fed_client", "fed_client.json",
    "--token", "token", "--token_signature", "signature", "--ssid", "ssid",
]
# fmt: on


def test_worker_entry_point_leaves_the_process_without_a_shutdown_sleep(monkeypatch):
    runs = []

    def run(**run_args):
        runs.append(run_args)
        return 7

    monkeypatch.setattr(MainProcessMonitor, "run", staticmethod(run))
    monkeypatch.setattr(sys, "argv", _WORKER_ARGV)

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(worker_process.__file__, run_name="__main__")

    assert exit_info.value.code == 7
    (run_args,) = runs
    assert run_args["args"].job_id == "job-1"
    # The run has ended and its results are published when the worker main function returns: the process cleanup
    # has nothing to wait for. Threads that the run left behind get a bounded time to end instead.
    assert run_args.get("shutdown_grace_time") == 0
    assert run_args.get("thread_grace_time") == worker_process.THREAD_GRACE_TIME
    assert worker_process.THREAD_GRACE_TIME > 0
