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
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest

from nvflare.apis.fl_constant import WorkspaceConstants
from nvflare.fuel.common.excepts import ComponentNotAuthorized, ConfigError
from nvflare.fuel.f3.mpm import MainProcessMonitor
from nvflare.private.defs import ClientEndReason
from nvflare.private.fed.app.client import worker_process
from nvflare.private.fed.app.utils import monitor_parent_process
from nvflare.private.fed.client.client_app_runner import ClientAppRunner
from nvflare.private.fed.utils.end_cause import EndOutcome, ProcessEndCause
from tests.timing_utils import WAIT_TIMEOUT
from tests.worker_process_utils import _worker_runtime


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


def test_parent_loss_is_recorded_and_stops_the_runner(tmp_path):
    runner = MagicMock()
    running, parent_lost = threading.Event(), threading.Event()

    def monitor(parent_watch, _parent_pid, _stop_event):
        if running.wait(WAIT_TIMEOUT):
            parent_watch.stop()
        parent_lost.set()

    def run(*_args, **_kwargs):
        running.set()
        assert parent_lost.wait(WAIT_TIMEOUT), "the parent monitor did not report the loss of the parent"

    runner.run.side_effect = run

    with (
        _worker_with_end_cause(tmp_path, runner) as (args, cause),
        patch.object(worker_process, "monitor_parent_process", monitor),
    ):
        worker_process.main(args)

    assert (cause.outcome, cause.reason) == (EndOutcome.ABORTED, ClientEndReason.PARENT_LOST)
    runner.abort.assert_called_once_with()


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
