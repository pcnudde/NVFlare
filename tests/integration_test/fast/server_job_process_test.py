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

"""One real server job process against a stand-in for its parent: what it reports, how it exits, and how soon."""

import time

import psutil
import pytest

import nvflare
from nvflare.apis.fl_constant import ServerCommandNames
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.fuel.f3.cellnet.defs import ReturnCode
from nvflare.private.fed.server.fed_server import FederatedServer
from nvflare.private.fed.utils.end_cause import EndOutcome, EndReason
from tests.process_test_utils import OwnedProcesses, process_running
from tests.server_job_process_test_utils import (
    ABORT_REASON,
    BUILD_ERROR_TEXT,
    JOB_FQCN,
    JOB_ID,
    JOB_PROCESS_WATCHDOG,
    PANIC_TEXT,
    ScriptedController,
    build_server_workspace,
    controller_started,
    job_process_output,
    parent_events,
    process_output,
    start_parent,
    wait_for_end_run_blocked,
    wait_for_parent_event,
    wait_or_explain,
)

pytestmark = pytest.mark.timeout(2 * JOB_PROCESS_WATCHDOG)

HELLO = ServerCommandNames.GET_CLIENTS
REPORT = ServerCommandNames.UPDATE_RUN_STATUS

# Far above what cleanup and interpreter exit take; a fixed wait after the cell stop exceeds it.
EXIT_LATENCY_BOUND = 3.0
# The last line that the process monitor logs once its shutdown is complete.
PROCESS_SHUTDOWN_COMPLETE = "MPM: Good Bye!"


@pytest.fixture
def processes():
    with OwnedProcesses() as owner:
        yield owner


def _run_to_exit(processes, workspace, **scenario):
    """Runs the job process with its parent stand-in until the job process has exited.

    Returns: the exit event that the parent wrote
    """
    parent = start_parent(processes, workspace, **scenario)
    exit_event = wait_for_parent_event(parent, workspace, "exit")
    assert not parent_events(workspace, "watchdog"), process_output(workspace)
    # Every thread of the job process ended by itself: the process was not forced to exit.
    assert "still running thread" not in job_process_output(workspace), process_output(workspace)
    return exit_event


def _reports(workspace):
    return [(event["job_id"], event["origin"], event["payload"]) for event in parent_events(workspace, REPORT)]


def _assert_one_report(workspace, outcome, reason, detail=""):
    reports = _reports(workspace)
    assert len(reports) == 1, process_output(workspace)
    job_id, origin, payload = reports[0]
    assert (job_id, origin) == (JOB_ID, JOB_FQCN)
    assert {key: payload[key] for key in ("outcome", "reason")} == {"outcome": outcome, "reason": reason}
    assert detail in payload["detail"]


def test_completed_run_is_reported_and_the_process_exits_at_once(tmp_path, processes):
    workspace = build_server_workspace(tmp_path, ScriptedController.RETURN)

    exit_event = _run_to_exit(processes, workspace)

    hello = parent_events(workspace, HELLO)[0]
    assert (hello["job_id"], hello["origin"], hello["nvflare_version"]) == (JOB_ID, JOB_FQCN, nvflare.__version__)
    _assert_one_report(workspace, EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE)
    assert exit_event["code"] == 0, process_output(workspace)
    # Nothing is pending once the job process has stopped its cell: it must not linger for a fixed time.
    assert exit_event["seconds_after_cell_stop"] is not None, process_output(workspace)
    assert exit_event["seconds_after_cell_stop"] < EXIT_LATENCY_BOUND, process_output(workspace)


def test_stop_in_the_hello_answer_means_no_run_and_no_report(tmp_path, processes):
    workspace = build_server_workspace(tmp_path, ScriptedController.RETURN)

    exit_event = _run_to_exit(processes, workspace, hello="stop")

    assert parent_events(workspace, HELLO), process_output(workspace)
    assert not controller_started(workspace)
    assert _reports(workspace) == []
    assert exit_event["code"] == 0, process_output(workspace)


def test_abort_during_the_run_ends_the_process_without_a_report(tmp_path, processes):
    workspace = build_server_workspace(tmp_path, ScriptedController.WAIT_FOR_ABORT)

    exit_event = _run_to_exit(processes, workspace, abort_run=True)

    assert controller_started(workspace)
    abort_reply = parent_events(workspace, "abort_reply")[0]
    assert abort_reply["return_code"] == ReturnCode.OK
    assert abort_reply["payload"] == {"outcome": EndOutcome.ABORTED, "reason": EndReason.STOP_REQUESTED}
    assert _reports(workspace) == []
    assert exit_event["code"] == 0, process_output(workspace)
    assert ABORT_REASON in job_process_output(workspace)


def test_panic_is_reported_and_the_process_exits_nonzero(tmp_path, processes):
    workspace = build_server_workspace(tmp_path, ScriptedController.PANIC)

    exit_event = _run_to_exit(processes, workspace)

    _assert_one_report(workspace, EndOutcome.EXECUTION_EXCEPTION, EndReason.FATAL_SYSTEM_ERROR, PANIC_TEXT)
    assert exit_event["code"] == ProcessExitCode.EXCEPTION, process_output(workspace)


def test_workflow_that_exits_the_interpreter_when_built_ends_the_process_nonzero(tmp_path, processes):
    workspace = build_server_workspace(tmp_path, ScriptedController.EXIT_WHEN_BUILT)

    exit_event = _run_to_exit(processes, workspace)

    assert exit_event["code"] == ProcessExitCode.EXCEPTION, process_output(workspace)
    assert not controller_started(workspace)
    assert parent_events(workspace, HELLO) == [], "the job is configured before the parent is asked for its sites"
    # The process went through its shutdown instead of leaving with the exit request of the workflow.
    assert PROCESS_SHUTDOWN_COMPLETE in job_process_output(workspace), process_output(workspace)


def test_job_that_cannot_be_configured_is_reported_as_a_boot_failure(tmp_path, processes):
    workspace = build_server_workspace(tmp_path, ScriptedController.FAIL_WHEN_BUILT)

    exit_event = _run_to_exit(processes, workspace)

    # The failure comes right after the job process made its cell: the report is its first request to the parent.
    assert parent_events(workspace, HELLO) == [], "the job is configured before the parent is asked for its sites"
    _assert_one_report(workspace, EndOutcome.EXECUTION_EXCEPTION, EndReason.BOOT_FAILED, BUILD_ERROR_TEXT)
    assert not controller_started(workspace)
    assert exit_event["code"] == ProcessExitCode.CONFIG_ERROR, process_output(workspace)


def test_parent_killed_during_a_blocked_end_sequence_bounds_the_process(tmp_path, processes):
    workspace = build_server_workspace(tmp_path, ScriptedController.RETURN, block_end_run=True)
    parent = start_parent(processes, workspace)
    job_process = psutil.Process(wait_for_parent_event(parent, workspace, "launched")["pid"])
    wait_for_parent_event(parent, workspace, REPORT)
    wait_for_end_run_blocked(workspace)
    assert process_running(job_process), process_output(workspace)

    parent.kill()
    parent.wait()
    killed_at = time.monotonic()

    wait_or_explain(
        workspace,
        lambda: not process_running(job_process),
        "the job process outlived its parent",
        JOB_PROCESS_WATCHDOG,
    )
    # The end sequence got its grace period. Then the run thread was left behind, and the process was forced
    # to exit because that thread never ends.
    assert time.monotonic() - killed_at >= FederatedServer.ORPHAN_END_GRACE, process_output(workspace)
    _assert_one_report(workspace, EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE)
    output = job_process_output(workspace)
    assert "leaving the run thread behind" in output
    assert "still running thread run_engine" in output
