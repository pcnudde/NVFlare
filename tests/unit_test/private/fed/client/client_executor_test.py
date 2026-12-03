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

import importlib
import json
import logging
import os
import shlex
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

import nvflare
from nvflare.apis.app_validation import AppValidationKey
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import (
    AdminCommandNames,
    ConfigVarName,
    FLContextKey,
    JobConstants,
    ReservedKey,
    WorkspaceConstants,
)
from nvflare.apis.job_def import JobMetaKey
from nvflare.apis.job_launcher_spec import JobHandleSpec, JobProcessArgs, JobReturnCode, publish_job_handle
from nvflare.apis.workspace import Workspace
from nvflare.app_common.job_launcher.client_process_launcher import ClientProcessJobLauncher
from nvflare.app_common.job_launcher.process_launcher import ProcessHandle
from nvflare.app_common.resource_consumers.list_resource_consumer import ListResourceConsumer
from nvflare.app_opt.job_launcher.docker_launcher import ClientDockerJobLauncher
from nvflare.app_opt.job_launcher.k8s_launcher import JobState, K8sJobHandle, PodPhase
from nvflare.app_opt.job_launcher.slurm.launcher import ServerSlurmJobLauncher
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.fuel.f3.cellnet.core_cell import FQCN
from nvflare.fuel.f3.cellnet.defs import ReturnCode
from nvflare.private.defs import (
    CellChannel,
    CellChannelTopic,
    ClientEndReason,
    JobOutcomeMsgKey,
    JobStatusAck,
    JobStatusReplyKey,
    RequestHeader,
)
from nvflare.private.fed.client import client_executor as client_executor_module
from nvflare.private.fed.client.client_app_runner import ClientAppRunner
from nvflare.private.fed.client.client_engine import ClientEngine
from nvflare.private.fed.client.client_executor import (
    _CPU_ATTEMPT_DIR,
    JobExecutor,
    _build_participant_resource_report,
    _record_client_cpu_attempt,
)
from nvflare.private.fed.client.client_json_config import ClientJsonConfigurator
from nvflare.private.fed.client.client_status import ClientStatus
from nvflare.private.fed.client.communicator import Communicator
from nvflare.private.fed.client.task_execution_policy import TaskExecutionPolicy
from nvflare.private.fed.resource_stats.handoff import terminal_handoff_path, write_terminal_handoff
from nvflare.private.fed.resource_stats.measurements import participant_measurements
from nvflare.private.fed.utils.end_cause import EndOutcome, ProcessEndCause
from nvflare.private.fed.utils.job_cert_utils import find_job_cert, write_job_cert
from tests.client_executor_test_utils import (
    ControlledProcessAdapter,
    ControlledRuntime,
    held_start_reply,
    is_monitor_thread,
    is_registered,
    make_start_app_inputs,
    manual_monitor,
    monitor_until_unresolved,
    notify_status,
    on_retention,
    outcome_messages,
    owned_monitors,
    register_run,
    registered_jobs,
    report_end,
    reported_status,
    retain_unresolved,
    run_monitor,
    run_record,
    server_reply,
    unregister_run,
    write_deployed_meta,
)
from tests.resource_stats_report_test_utils import _participant_summary
from tests.timing_utils import WAIT_TIMEOUT, ManualClock, ThreadGroup, isolate_time, join_thread, wait_for

_start_thread = threading.Thread.start
STOP_REASON = "aborted by server"

# How a run can end on the site, as the server is told: (outcome, reason).
COMPLETED = (EndOutcome.COMPLETED, ClientEndReason.RUN_ENDED)
STOPPED_BY_SERVER = (EndOutcome.ABORTED, ClientEndReason.STOP_REQUESTED)
CRASHED = (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.CRASHED)
INFRA_LOST = (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.INFRA_LOST)
LAUNCH_FAILED = (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.LAUNCH_FAILED)
RUNNER_FAILED = (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.RUNNER_FAILED)


@pytest.fixture(autouse=True)
def cleanup_monitors(monkeypatch):
    # Each test owns the monitors and launcher calls it creates, including after an assertion failure.
    with owned_monitors(monkeypatch):
        yield


@pytest.fixture
def clock(monkeypatch):
    """A policy clock for the executor that only the test advances."""
    manual = ManualClock()
    monkeypatch.setattr(client_executor_module, "time", manual)
    return manual


def _outcome(client):
    """The payload of the outcome message the executor last sent to the server."""
    return client.send_request_before_shutdown.call_args.kwargs["request"].payload


def _final_messages(client):
    """The outcome messages that told the server that the client job is gone.

    A failure that is final while the client job still exists is told before, in a message that is not final.
    """
    return [message for message in outcome_messages(client) if message[JobOutcomeMsgKey.FINAL]]


def _ended(client):
    """(outcome, reason) of the outcome message the executor last sent to the server."""
    payload = _outcome(client)
    return payload[JobOutcomeMsgKey.OUTCOME], payload[JobOutcomeMsgKey.REASON]


def _checked(failures):
    """Decorate a launcher callback so that a failed assertion inside it reaches the test.

    The executor takes any error of a launcher call for a launcher error, so the test keeps the failure and
    checks ``failures`` when the executor is done.
    """

    def decorate(callback):
        def call(*args, **kwargs):
            try:
                return callback(*args, **kwargs)
            except AssertionError as e:
                failures.append(e)
                raise

        return call

    return decorate


def _exited_handle(code=JobReturnCode.SUCCESS):
    """The handle of a client job that has exited with the given code."""
    handle = MagicMock(spec=JobHandleSpec)
    handle.poll.return_value = code
    return handle


def _engine(executor):
    """The part of the client engine that a stop goes through, in front of the given executor."""
    engine = SimpleNamespace(client_executor=executor)
    engine.stop_job = ClientEngine.stop_job.__get__(engine)
    return engine


def _run_recovery(
    tmp_path, outcomes, on_wait=None, limit=3, confirmed=True, is_leaf=True, on_launch=None, retry_interval=None
):
    """Start a job and run its monitor on the calling thread through every launch that outcomes describes.

    An outcome is (ready, code) or (ready, code, report): whether the client job of that launch announces
    itself, the code its handle ends with, and the (outcome, reason) it reports for the end of its run; a client
    job without a report ends without saying anything.

    Launcher callbacks run inside the executor, which treats their errors as launcher errors: a failed
    assertion of a callback is collected and raised here.

    retry_interval is the real time after which the executor calls a handle again whose wait failed or whose
    terminate did not end the runtime; None keeps the executor's own. Only a test that needs such a retry to
    happen passes a short one. A test that counts terminate calls must not: a thread that is late by that
    time would see the kill repeated.
    """
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    ctx.set_prop(ReservedKey.IS_LEAF, is_leaf, private=False, sticky=True)
    client.cell.get_fqcn.return_value = "site-1"
    client.send_request_before_shutdown.return_value = server_reply()
    executor = JobExecutor(client)
    executor.max_cj_restart_failures = limit
    if retry_interval is not None:
        executor.job_cleanup_poll_interval = retry_interval
    launcher = MagicMock()
    resources = MagicMock()
    handles = []
    failed_checks = []
    run_dir = tmp_path / "job-1"
    write_job_cert(str(run_dir), b"cert", b"key")
    checkpoint = run_dir / "checkpoint"
    checkpoint.write_text("preserved")

    def launch(*_):
        index = len(handles)
        assert ctx.get_prop(FLContextKey.JOB_RESTART_HANDLE) is (handles[-1] if handles else None)
        ready, code, *report = outcomes[index]
        launch_id = run_record(executor, "job-1").launch_id
        option = f"{RequestHeader.CJ_LAUNCH_ID}={launch_id}"
        assert ctx.get_prop(FLContextKey.ARGS).set == ["print_conf=True", option]
        assert ctx.get_prop(FLContextKey.ALLOCATED_RESOURCES) == {"gpu": 1}
        assert ctx._get_ctx_manager().new_context().get_prop(FLContextKey.ALLOCATED_RESOURCES) is None
        assert ctx._get_ctx_manager().new_context().get_prop(FLContextKey.ARGS).set == ["parent-only=True"]
        assert ctx.get_prop(FLContextKey.JOB_PROCESS_ARGS)[JobProcessArgs.OPTIONS][1].split() == [
            "print_conf=True",
            option,
        ]
        handle = MagicMock(spec=JobHandleSpec)
        handle.poll.return_value = code
        handle.can_restart.return_value = confirmed
        handles.append(handle)

        def wait():
            try:
                assert find_job_cert(str(run_dir)) is not None
                assert checkpoint.read_text() == "preserved"
                assert executor.get_run_processes_keys() == ["job-1"]
                assert not _final_messages(client)
                resources.free_resources.assert_not_called()
                if ready:
                    assert notify_status(executor, "job-1", ClientStatus.STARTED)[0] == JobStatusAck.ACCEPTED
                    assert notify_status(executor, "job-1", ClientStatus.READY)[0] == JobStatusAck.ACCEPTED
                if on_wait:
                    on_wait(executor, index, handle)
                if report:
                    report_end(executor, "job-1", *report[0])
            except AssertionError as e:
                # The executor would take it for a failed observation and call wait() again.
                failed_checks.append(e)

        handle.wait.side_effect = wait
        if on_launch:
            on_launch(executor, index, handle, ctx)
        return handle

    launcher.launch_job.side_effect = launch
    try:
        with (
            patch.object(client_executor_module, "get_job_launcher", return_value=launcher),
            patch.object(
                client_executor_module, "launch_job", _checked(failed_checks)(client_executor_module.launch_job)
            ),
            manual_monitor(),
        ):
            executor.start_app(
                client,
                "job-1",
                meta,
                SimpleNamespace(workspace=str(tmp_path), set=[]),
                {"gpu": 1},
                "token",
                resources,
                ctx,
            )
            run_monitor(executor, "job-1")
    finally:
        if failed_checks:
            raise failed_checks[0]
    assert ctx.get_prop(FLContextKey.JOB_RESTART_HANDLE) is None
    assert ctx.get_prop(FLContextKey.ARGS).set == ["print_conf=True"]
    assert executor.get_run_processes_keys() == []
    assert find_job_cert(str(run_dir)) is None
    assert checkpoint.read_text() == "preserved"
    resources.free_resources.assert_called_once()
    assert len(_final_messages(client)) == 1
    assert _outcome(client)[JobOutcomeMsgKey.FINAL] is True
    assert sum(call.args[0] == EventType.JOB_COMPLETED for call in ctx.get_engine().fire_event.call_args_list) == 1
    return launcher, client, handles


@pytest.mark.parametrize(
    "outcomes, launches, ended",
    [
        ([(True, 104)] * 12 + [(True, 0, COMPLETED)], 13, COMPLETED),
        ([(True, 104)] + [(False, 1)] * 3, 4, CRASHED),
        (
            [(True, 104), (False, 1), (False, 1), (True, 104), (False, 1), (False, 1), (True, 0, COMPLETED)],
            7,
            COMPLETED,
        ),
    ],
    ids=["twelve-successful-replacements", "three-failed-startups", "ready-resets-failure-budget"],
)
def test_recovery_limits_failed_starts_not_successful_replacements(tmp_path, outcomes, launches, ended):
    launcher, client, _ = _run_recovery(tmp_path, outcomes)
    assert launcher.launch_job.call_count == launches
    assert _ended(client) == ended
    if ended == CRASHED:
        detail = _outcome(client)[JobOutcomeMsgKey.DETAIL]
        assert "(code 1) before check-in" in detail
        assert "not replaced: exhausted 3 consecutive failed restarts" in detail
    assert all(call.args[0] == {JobConstants.JOB_ID: "job-1"} for call in launcher.launch_job.call_args_list)


def test_recovery_retires_old_statistics_before_launch_with_previous_handle(tmp_path):
    handoff = None

    def publish_old_handoff(executor, index, handle):
        nonlocal handoff
        if index == 0:
            generation = run_record(executor, "job-1").launch_id
            handoff = terminal_handoff_path(tmp_path / "job-1", launch_generation=generation)
            handoff.parent.mkdir(parents=True, exist_ok=True)
            handoff.write_text("earlier generation measurements")

    def check_replacement(executor, index, handle, ctx):
        if index == 1:
            assert not handoff.exists()
            assert ctx.get_prop(FLContextKey.JOB_RESTART_HANDLE) is not None

    launcher, _, _ = _run_recovery(
        tmp_path,
        [(True, 104), (True, 0)],
        on_wait=publish_old_handoff,
        on_launch=check_replacement,
    )
    assert launcher.launch_job.call_count == 2


@pytest.mark.parametrize("code", [0, 9, 102, 103, 127])
def test_nonretryable_outcomes_do_not_restart(tmp_path, code):
    launcher, _, _ = _run_recovery(tmp_path, [(True, code)])
    assert launcher.launch_job.call_count == 1


RECOVERABLE_REPORTS = [(EndOutcome.EXECUTION_EXCEPTION, reason) for reason in ClientEndReason.RECOVERABLE]
FINAL_REPORTS = [
    COMPLETED,
    STOPPED_BY_SERVER,
    RUNNER_FAILED,  # also what an exit request raised by task code is reported as
    (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.FATAL_SYSTEM_ERROR),
    (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.UNSAFE_JOB),
    (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.CONFIG_ERROR),
]


@pytest.mark.parametrize(
    "report, code, replaced",
    [
        *[(report, code, True) for report in RECOVERABLE_REPORTS for code in (0, 1, 101, 102)],
        *[(report, code, False) for report in FINAL_REPORTS for code in (0, 1, 101, 104)],
        *[(None, code, True) for code in (1, 101, 104)],
        *[(None, code, False) for code in (0, 9, 102, 103, 127, 2)],
    ],
)
def test_restart_rule_table(tmp_path, report, code, replaced):
    """What the client job said about its end decides on a replacement; its exit code only when it said nothing."""
    first = (True, code) if report is None else (True, code, report)

    launcher, client, _ = _run_recovery(tmp_path, [first, (True, 0, COMPLETED)])

    assert launcher.launch_job.call_count == (2 if replaced else 1)
    if replaced:
        assert _ended(client) == COMPLETED
    elif report is not None:
        assert _ended(client) == report


@pytest.mark.parametrize("reported", [True, False])
@pytest.mark.parametrize(
    "code, reason",
    [
        (ProcessExitCode.CONFIG_ERROR, ClientEndReason.CONFIG_ERROR),
        (ProcessExitCode.UNSAFE_COMPONENT, ClientEndReason.UNSAFE_JOB),
    ],
)
def test_config_and_unsafe_boot_failures_are_not_restarted(tmp_path, code, reason, reported):
    # A client job whose job config cannot be used fails before it announces itself, with or without a report.
    boot_failure = (False, code, (EndOutcome.EXECUTION_EXCEPTION, reason)) if reported else (False, code)

    launcher, client, _ = _run_recovery(tmp_path, [boot_failure])

    assert launcher.launch_job.call_count == 1
    assert _ended(client) == (EndOutcome.EXECUTION_EXCEPTION, reason)


def test_k8s_pending_timeout_is_reported_as_crashed_and_not_restarted(tmp_path, monkeypatch):
    """A CJ pod that waits for cluster resources past the launcher's pending timeout never runs a client job.

    The handle ends with the code of an execution failure; nothing reports, and the launcher does not
    confirm a restart: the server is told that the client job crashed.
    """
    pod = MagicMock()
    pod.status.phase = PodPhase.PENDING.value
    pod.status.node_name = None
    pod.status.conditions = [MagicMock(type="PodScheduled", status="False", reason="Unschedulable")]
    pod.status.container_statuses = pod.status.init_container_statuses = []
    api = MagicMock()
    api.read_namespaced_pod.return_value = pod
    job_config = {
        "name": "stuck-pod",
        "image": "test:latest",
        "container_name": "ctr",
        "command": "nvflare.private.fed.app.client.worker_process",
        "volume_mount_list": [],
        "volume_list": [],
        "module_args": {},
    }
    handle = K8sJobHandle(job_id="job-1", api_instance=api, job_config=job_config, pending_timeout=0)
    client = MagicMock(client_name="site-1")
    client.send_request_before_shutdown.return_value = server_reply()
    executor = JobExecutor(client)
    assert executor.max_cj_restart_failures > 0
    run = register_run(executor, "job-1", handle, status=ClientStatus.STARTING)

    launcher_clock = isolate_time(monkeypatch, "nvflare.app_opt.job_launcher.k8s_launcher")
    launcher_clock.sleep = lambda _seconds: None

    assert handle.enter_states([JobState.RUNNING]) is False
    run_monitor(executor, "job-1", client=client, workspace=str(tmp_path), fl_ctx=MagicMock())

    assert run.released
    run.launcher.launch_job.assert_not_called()
    assert _ended(client) == CRASHED
    assert "(code 101) before check-in" in _outcome(client)[JobOutcomeMsgKey.DETAIL]
    # The message carries the code that the handle ended with.
    assert _outcome(client)[JobOutcomeMsgKey.CODE] == ProcessExitCode.EXCEPTION


def test_exit_zero_without_report_is_crashed(tmp_path):
    launcher, client, _ = _run_recovery(tmp_path, [(True, 0)])

    assert launcher.launch_job.call_count == 1
    assert _ended(client) == CRASHED
    assert _outcome(client)[JobOutcomeMsgKey.DETAIL] == "client job exited without reporting its outcome"


@pytest.mark.parametrize("limit, confirmed, is_leaf", [(0, True, True), (3, False, True), (3, True, False)])
def test_recovery_requires_leaf_site_enabled_policy_and_confirmed_death(tmp_path, limit, confirmed, is_leaf):
    launcher, client, _ = _run_recovery(tmp_path, [(True, 104)], limit=limit, confirmed=confirmed, is_leaf=is_leaf)
    assert launcher.launch_job.call_count == 1
    assert _ended(client) == INFRA_LOST
    assert "not replaced: " in _outcome(client)[JobOutcomeMsgKey.DETAIL]


def test_delayed_readiness_from_dead_cj_does_not_reset_budget(tmp_path):
    old_ids = []

    def status(executor, index, _):
        run = run_record(executor, "job-1")
        old_ids.append(run.launch_id)
        if index:
            for status in (ClientStatus.STARTED, ClientStatus.READY, ClientStatus.STOPPED):
                ack, _ = notify_status(executor, "job-1", status, launch_id=old_ids[index - 1])
                assert ack == JobStatusAck.NOT_TRACKED
            assert run.restart_attempts == index
            assert reported_status(executor, "job-1") == ClientStatus.STARTING

    launcher, _, _ = _run_recovery(tmp_path, [(True, 104)] + [(False, 1)] * 3, on_wait=status)
    assert launcher.launch_job.call_count == 4
    assert len(set(old_ids)) == 4


def test_abort_during_replacement_stops_recovery(tmp_path):
    def abort(executor, index, handle):
        if index == 1:
            executor.stop_job("job-1", STOP_REASON)
            wait_for(lambda: handle.terminate.call_count == 1)

    launcher, _, handles = _run_recovery(tmp_path, [(True, 104), (False, 1)], on_wait=abort)
    assert launcher.launch_job.call_count == 2
    handles[-1].terminate.assert_called_once()


def test_abort_while_old_process_group_drains_prevents_recovery(tmp_path):
    def abort(executor, _, handle):
        handle.can_restart.return_value = False  # CJ exited, but its children have not.
        executor.stop_job("job-1", STOP_REASON)
        handle.can_restart.return_value = True  # The old group finishes before wait returns.

    launcher, _, handles = _run_recovery(tmp_path, [(True, 104)], on_wait=abort)
    assert launcher.launch_job.call_count == 1
    handles[0].terminate.assert_not_called()  # It exited inside the grace period of a checked-in client job.


@pytest.mark.parametrize("limit", [3, 0])
def test_command_start_does_not_reset_budget_and_preserves_graceful_abort(tmp_path, limit):
    def started(executor, index, handle):
        run = run_record(executor, "job-1")
        notify_status(executor, "job-1", ClientStatus.STARTED)
        assert reported_status(executor, "job-1") == ClientStatus.STARTED
        assert run.restart_attempts == index
        if index == limit:
            executor.stop_job("job-1", STOP_REASON)
            handle.terminate.assert_not_called()
            assert executor.client.cell.fire_and_forget.call_args.kwargs["topic"] == AdminCommandNames.ABORT

    launcher, _, handles = _run_recovery(tmp_path, [(False, 1)] * (limit + 1), on_wait=started, limit=limit)
    assert launcher.launch_job.call_count == limit + 1
    handles[-1].terminate.assert_not_called()


def test_stopped_runner_teardown_failure_does_not_restart(tmp_path):
    def stopped(executor, *_):
        report_end(executor, "job-1")
        notify_status(executor, "job-1", ClientStatus.READY)  # Delayed delivery.
        assert reported_status(executor, "job-1") == ClientStatus.STOPPED

    launcher, client, _ = _run_recovery(tmp_path, [(True, 104)], on_wait=stopped)
    assert launcher.launch_job.call_count == 1
    assert _ended(client) == COMPLETED


@pytest.mark.parametrize(
    "ready, code, reason, detail",
    [
        (True, 104, ClientEndReason.INFRA_LOST, "client job ended without a report (code 104)"),
        (True, 9, ClientEndReason.INFRA_LOST, "client job ended without a report (code 9)"),
        (True, 102, ClientEndReason.UNSAFE_JOB, "client job ended without a report (code 102)"),
        (True, 103, ClientEndReason.CONFIG_ERROR, "client job ended without a report (code 103)"),
        (True, 0, ClientEndReason.CRASHED, "client job exited without reporting its outcome"),
        (True, 1, ClientEndReason.CRASHED, "client job ended without a report (code 1)"),
        (True, 101, ClientEndReason.CRASHED, "client job ended without a report (code 101)"),
        (False, 1, ClientEndReason.CRASHED, "client job ended without a report (code 1) before check-in"),
    ],
)
def test_outcome_of_a_client_job_that_did_not_report_comes_from_its_code(tmp_path, ready, code, reason, detail):
    launcher, client, _ = _run_recovery(tmp_path, [(ready, code)], limit=0)

    assert launcher.launch_job.call_count == 1
    assert _ended(client) == (EndOutcome.EXECUTION_EXCEPTION, reason)
    reported_detail = _outcome(client)[JobOutcomeMsgKey.DETAIL]
    if code in (1, 101, 104):
        # A replacement could have continued the job: the server is told why there is none.
        assert reported_detail == f"{detail}; not replaced: restart is disabled"
    else:
        assert reported_detail == detail


def test_ambiguous_replacement_submission_is_not_retried(tmp_path):
    def fail_launch(executor, *_):
        run_record(executor, "job-1").launcher.launch_job.side_effect = RuntimeError("submission lost")

    launcher, client, _ = _run_recovery(tmp_path, [(True, 104)], on_wait=fail_launch)
    assert launcher.launch_job.call_count == 2
    assert _ended(client) == LAUNCH_FAILED
    assert "submission lost" in _outcome(client)[JobOutcomeMsgKey.DETAIL]


def test_replacement_failure_after_attachment_reaps_worker_before_releasing_resources(tmp_path):
    def fail_after_launch(executor, index, handle):
        if index:
            wait_for(lambda: handle.terminate.call_count == 1)
            return
        launcher = run_record(executor, "job-1").launcher
        launch = launcher.launch_job.side_effect

        def failing_launch(meta, ctx):
            def fail_event(event, _):
                if event == EventType.AFTER_JOB_LAUNCH:
                    raise RuntimeError("post-launch failure")

            ctx.get_engine().fire_event.side_effect = fail_event
            return launch(meta, ctx)

        launcher.launch_job.side_effect = failing_launch

    launcher, client, handles = _run_recovery(tmp_path, [(True, 104), (False, 1)], on_wait=fail_after_launch)
    assert launcher.launch_job.call_count == 2
    handles[-1].terminate.assert_called_once()
    handles[-1].wait.assert_called_once()
    assert _ended(client) == LAUNCH_FAILED


@pytest.mark.parametrize("abort_before_publication", [False, True])
def test_replacement_handle_publication_keeps_abort_live(tmp_path, abort_before_publication):
    def intercept_launch(executor, index, _):
        if index != 0:
            return
        launcher = run_record(executor, "job-1").launcher
        launch = launcher.launch_job.side_effect

        def publish_and_abort(meta, ctx):
            if abort_before_publication:
                executor.stop_job("job-1", STOP_REASON)
            handle = launch(meta, ctx)
            handle.terminate.assert_not_called()
            publish_job_handle(handle, ctx)
            if not abort_before_publication:
                executor.stop_job("job-1", STOP_REASON)
            # The runtime is reclaimed while the launcher is still busy.
            wait_for(lambda: handle.terminate.call_count == 1)
            return handle

        launcher.launch_job.side_effect = publish_and_abort

    launcher, _, handles = _run_recovery(tmp_path, [(True, 104), (False, 9)], on_wait=intercept_launch)
    assert launcher.launch_job.call_count == 2
    handles[-1].terminate.assert_called_once()


def test_replacement_submission_failure_after_publication_reaps_accepted_worker(tmp_path):
    def intercept_launch(executor, index, handle):
        if index:
            wait_for(lambda: handle.terminate.call_count == 1)
            return
        launcher = run_record(executor, "job-1").launcher
        launch = launcher.launch_job.side_effect

        def publish_then_fail(meta, ctx):
            handle = launch(meta, ctx)
            publish_job_handle(handle, ctx)
            raise RuntimeError("launcher failed after accepting the replacement")

        launcher.launch_job.side_effect = publish_then_fail

    launcher, client, handles = _run_recovery(tmp_path, [(True, 104), (False, 1)], on_wait=intercept_launch)
    assert launcher.launch_job.call_count == 2
    handles[-1].terminate.assert_called_once()
    handles[-1].wait.assert_called_once()
    assert _ended(client) == LAUNCH_FAILED


def test_abort_while_replacement_launcher_has_not_returned(tmp_path):
    def intercept_launch(executor, index, _):
        if index != 0:
            return
        launcher = run_record(executor, "job-1").launcher
        launch = launcher.launch_job.side_effect

        def abort_and_launch(*args):
            executor.stop_job("job-1", STOP_REASON)
            return launch(*args)

        launcher.launch_job.side_effect = abort_and_launch

    launcher, client, handles = _run_recovery(tmp_path, [(True, 104), (False, 9)], on_wait=intercept_launch)
    assert launcher.launch_job.call_count == 2
    handles[-1].terminate.assert_called_once()
    assert _ended(client) == STOPPED_BY_SERVER
    assert _outcome(client)[JobOutcomeMsgKey.DETAIL] == STOP_REASON


def test_stop_before_launch_creates_no_runtime(tmp_path):
    """A stop that is recorded before the launcher is called starts nothing, for a first launch and a replacement."""
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    executor = JobExecutor(client)
    launcher = MagicMock()

    runs = []

    def stop_after_registration(*_):
        runs.append(run_record(executor, "job-1"))
        assert executor.stop_job("job-1", "the server gave up")
        return False

    with (
        patch.object(client_executor_module, "get_job_launcher", return_value=launcher),
        patch.object(client_executor_module, "_record_client_cpu_attempt", side_effect=stop_after_registration),
        pytest.raises(RuntimeError, match="stopped before launch: the server gave up"),
    ):
        executor.start_app(
            client, "job-1", meta, SimpleNamespace(workspace=str(tmp_path), set=[]), None, None, None, ctx
        )
    join_thread(runs[0].monitor)
    launcher.launch_job.assert_not_called()
    assert executor.get_run_processes_keys() == []
    client.send_request_before_shutdown.assert_not_called()


def test_stop_before_replacement_launch_creates_no_runtime(tmp_path):
    def stop_after_the_swap(executor, *_):
        replace = executor._replace

        def replace_then_stop(run, execution, code):
            why_not = replace(run, execution, code)
            assert why_not is None
            executor.stop_job("job-1", STOP_REASON)
            return why_not

        executor._replace = replace_then_stop

    launcher, client, handles = _run_recovery(tmp_path, [(True, 104)], on_wait=stop_after_the_swap)

    assert launcher.launch_job.call_count == 1
    handles[0].terminate.assert_not_called()
    assert _ended(client) == STOPPED_BY_SERVER


def test_replacement_inherits_environment_captured_at_start(tmp_path):
    """Every launch of a job gets that job's GPU assignment, whatever a later job wrote into the parent."""
    _, workspace, client, first_ctx = make_start_app_inputs(tmp_path, "job-1")
    (tmp_path / "job-2").mkdir()
    Path(workspace.get_job_meta_path("job-2")).write_text(json.dumps({JobConstants.JOB_ID: "job-2"}))
    contexts = {"job-1": first_ctx, "job-2": first_ctx._get_ctx_manager().new_context()}
    client.cell.get_fqcn.return_value = "site-1"
    executor = JobExecutor(client)
    executor.max_cj_restart_failures = 1
    resources = MagicMock()

    def exited_handle(code):
        handle = MagicMock(spec=JobHandleSpec)
        handle.poll.return_value = code
        handle.can_restart.return_value = True
        return handle

    def start_job(job_id, gpus):
        # The START_JOB handler consumes the allocation, then starts the app, on one thread.
        consumer.consume({"gpu": gpus})
        executor.start_app(
            client,
            job_id,
            {JobConstants.JOB_ID: job_id},
            SimpleNamespace(workspace=str(tmp_path), set=[]),
            {"gpu": gpus},
            "token",
            resources,
            contexts[job_id],
        )

    launcher_module = "nvflare.app_common.job_launcher.process_launcher"
    handles = [exited_handle(ProcessExitCode.INFRASTRUCTURE_ERROR), exited_handle(0), exited_handle(0)]
    with (
        patch.dict(os.environ),
        patch(f"{launcher_module}.spawn_process") as spawn,
        patch(f"{launcher_module}.ProcessHandle", side_effect=handles),
        patch(
            "nvflare.private.fed.client.client_executor.get_job_launcher",
            return_value=ClientProcessJobLauncher(),
        ),
        manual_monitor(),
    ):
        consumer = ListResourceConsumer()
        start_job("job-1", [0])
        # The second job is accepted before the monitor of the first one has launched anything.
        start_job("job-2", [1])
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
        spawn.assert_not_called()
        run_monitor(executor, "job-1")  # The first launch and the replacement of the client job that crashed.
        run_monitor(executor, "job-2")

    launches = [
        (argv[argv.index("-n") + 1], environment["CUDA_VISIBLE_DEVICES"])
        for argv, environment in (call.args for call in spawn.call_args_list)
    ]
    assert launches == [("job-1", "0"), ("job-1", "0"), ("job-2", "1")]


def test_build_participant_resource_report_binds_parent_identity_and_removes_handoff(tmp_path):
    run_dir = Workspace._join_under_root(str(tmp_path), WorkspaceConstants.WORKSPACE_PREFIX + "job-1")
    handoff = _participant_summary(job_id="untrusted-job", participant_name="untrusted-site")
    handoff["resource_utilization"] = {
        "cpu_consumed": {"cpu_seconds": 12.5},
        "message_traffic": {"sent_bytes": 1200, "received_bytes": 800},
    }
    write_terminal_handoff(run_dir, handoff, launch_generation="test-launch")

    report_bytes = _build_participant_resource_report(
        job_id="job-1",
        participant_name="site-1",
        workspace=str(tmp_path),
        logger=MagicMock(),
        expected_generation="test-launch",
    )

    report = json.loads(report_bytes)
    assert report["participant_name"] == "site-1"
    assert report["job_id"] == "job-1"
    assert report["resource_utilization"]["cpu_consumed"] == {"cpu_seconds": 12.5}
    assert report["resource_utilization"]["message_traffic"] == {"sent_bytes": 1200, "received_bytes": 800}
    assert not terminal_handoff_path(run_dir, launch_generation="test-launch").exists()


def test_slow_handoff_preserves_its_report_without_skipping_another_job(tmp_path):
    client = MagicMock(client_name="site-1")
    client.send_request_before_shutdown.return_value.get_header.return_value = ReturnCode.OK
    client.send_request_before_shutdown.return_value.payload = {}
    executor = JobExecutor(client)
    for job_id in ("job-1", "job-2"):
        write_terminal_handoff(
            tmp_path / job_id,
            participant_measurements(_participant_summary(job_id=job_id)),
            launch_generation="test-launch",
        )
        register_run(executor, job_id, _exited_handle(), launch_id="test-launch")
    manager, ctx = MagicMock(), MagicMock()
    entered, release = threading.Event(), threading.Event()
    read_handoff = client_executor_module.read_terminal_handoff

    def slow_read(run_dir, **kwargs):
        if Path(run_dir).name == "job-1":
            if threading.current_thread() not in threads.threads:
                threads.threads.append(threading.current_thread())
            entered.set()
            release.wait()
        return read_handoff(run_dir, **kwargs)

    with (
        ThreadGroup(release) as threads,
        patch.object(client_executor_module, "read_terminal_handoff", slow_read),
    ):
        monitor_context = dict(client=client, resource_manager=manager, workspace=str(tmp_path), fl_ctx=ctx)
        caller = threads.start(run_monitor, executor, "job-1", allocated_resource={"gpu": [0]}, **monitor_context)
        assert entered.wait(10)
        manager.free_resources.assert_called_once()
        run_monitor(executor, "job-2", **monitor_context)
        second = client.send_request_before_shutdown.call_args.kwargs["request"].payload
        assert second[JobOutcomeMsgKey.JOB_ID] == "job-2"
        assert JobOutcomeMsgKey.RESOURCE_REPORT in second
        release.set()
        join_thread(caller)

    for call in client.send_request_before_shutdown.call_args_list:
        payload = call.kwargs["request"].payload
        report = json.loads(payload[JobOutcomeMsgKey.RESOURCE_REPORT][JobOutcomeMsgKey.PARTICIPANT_SUMMARY])
        assert report["resource_utilization"]["cpu_consumed"] == {"cpu_seconds": 1.5}
        assert payload[JobOutcomeMsgKey.FINAL] is True
        assert not terminal_handoff_path(
            tmp_path / payload[JobOutcomeMsgKey.JOB_ID], launch_generation="test-launch"
        ).exists()
    assert client.send_request_before_shutdown.call_count == 2
    assert registered_jobs(executor) == []


def test_build_participant_resource_report_survives_missing_workspace(tmp_path):
    report_bytes = _build_participant_resource_report(
        job_id="job-1",
        participant_name="site-1",
        workspace=str(tmp_path / "already-cleaned"),
        logger=MagicMock(),
        expected_generation="test-launch",
    )

    report = json.loads(report_bytes)
    assert report["participant_name"] == "site-1"
    assert report["resource_capacity"] == {"status": "unavailable"}
    assert {"metric": "resource_capacity", "code": "observation_incomplete"} in report["issues"]


def _stoppable_job(tmp_path, status=ClientStatus.STARTED, job_ids=("job-1",), on_terminate=None):
    """A JobExecutor with one registered run per job id, each on a runtime the test controls.

    Returns (executor, client, runs, runtimes); runs and runtimes are keyed by job id.
    """
    client = MagicMock()
    client.client_name = "site-1"
    client.cell.get_fqcn.return_value = "site-1"
    client.send_request_before_shutdown.return_value.get_header.return_value = ReturnCode.OK
    executor = JobExecutor(client=client)
    runtimes = {job_id: ControlledRuntime(on_terminate=on_terminate) for job_id in job_ids}
    runs = {
        job_id: register_run(
            executor, job_id, runtimes[job_id], status=status, workspace=str(tmp_path), fl_ctx=MagicMock()
        )
        for job_id in job_ids
    }
    return executor, client, runs, runtimes


def test_stop_kills_a_launching_job_without_telling_it(tmp_path):
    executor, client, runs, runtimes = _stoppable_job(tmp_path, status=ClientStatus.STARTING)

    result = _engine(executor).stop_job("job-1", STOP_REASON)

    assert result == "Abort signal has been sent to the client App."
    wait_for(lambda: runtimes["job-1"].terminate_count == 1)
    client.cell.fire_and_forget.assert_not_called()
    assert runs["job-1"].stop.text == STOP_REASON


def test_stop_of_an_unregistered_job_reports_it_stopped():
    client = MagicMock()
    executor = JobExecutor(client=client)

    assert _engine(executor).stop_job("job-1", STOP_REASON) == "Client app already stopped."
    client.cell.fire_and_forget.assert_not_called()


@pytest.mark.parametrize(
    "status, grace, told",
    [(ClientStatus.STARTED, "stop_grace", 1), (ClientStatus.STOPPED, "end_grace", 0)],
    ids=["started", "reported-its-end"],
)
def test_stop_gives_a_checked_in_job_its_grace_then_kills_it(tmp_path, clock, status, grace, told):
    executor, client, runs, runtimes = _stoppable_job(tmp_path, status=status)
    run, runtime = runs["job-1"], runtimes["job-1"]
    grace = getattr(executor, grace)
    run.start_monitor()
    assert run.wait_until_idle() is None

    assert executor.stop_job("job-1", STOP_REASON)

    assert run.wait_until_idle() == grace
    assert client.cell.fire_and_forget.call_count == told
    if told:
        assert client.cell.fire_and_forget.call_args.kwargs["topic"] == AdminCommandNames.ABORT
        assert client.cell.fire_and_forget.call_args.kwargs["targets"] == "site-1.job-1"
        assert client.cell.fire_and_forget.call_args.kwargs["message"].payload == {RequestHeader.REASON: STOP_REASON}
    clock.advance(grace - 0.5)
    run.wake_monitor()
    assert run.wait_until_idle() == pytest.approx(0.5)
    assert runtime.terminate_count == 0

    clock.advance(0.5)
    run.wake_monitor()
    join_thread(run.monitor)

    assert runtime.terminate_count == 1
    assert run.released
    # What the client job said about its own end stands; a client job that said nothing was stopped.
    assert _ended(client) == (COMPLETED if status == ClientStatus.STOPPED else STOPPED_BY_SERVER)


def test_stop_does_not_signal_a_job_that_exits_within_the_grace(tmp_path, clock):
    executor, client, runs, runtimes = _stoppable_job(tmp_path)
    run, runtime = runs["job-1"], runtimes["job-1"]
    run.start_monitor()
    executor.stop_job("job-1", STOP_REASON)
    assert run.wait_until_idle() == executor.stop_grace

    runtime.exit(JobReturnCode.SUCCESS)
    join_thread(run.monitor)

    assert runtime.terminate_count == 0
    assert run.released
    assert _ended(client) == STOPPED_BY_SERVER
    assert _outcome(client)[JobOutcomeMsgKey.DETAIL] == STOP_REASON


def test_stop_after_the_exit_was_observed_signals_nothing(tmp_path):
    executor, client, runs, runtimes = _stoppable_job(tmp_path, status=ClientStatus.STARTING)
    run, runtime = runs["job-1"], runtimes["job-1"]
    query_entered, release_query = threading.Event(), threading.Event()

    def slow_query():
        query_entered.set()
        release_query.wait()
        return ProcessExitCode.UNSAFE_COMPONENT

    runtime.poll = slow_query
    with ThreadGroup(release_query):
        run.start_monitor()
        runtime.exit()
        assert query_entered.wait(10)

        assert executor.stop_job("job-1", STOP_REASON)
        release_query.set()
        join_thread(run.monitor)

    assert runtime.terminate_count == 0
    assert run.released
    assert _ended(client) == STOPPED_BY_SERVER


@pytest.mark.parametrize(
    "status, end_grace, kill_delay",
    [
        (ClientStatus.STARTING, 300.0, 0.0),
        (ClientStatus.STARTED, 300.0, 10.0),
        (ClientStatus.STOPPED, 300.0, 295.0),
        (ClientStatus.STOPPED, 2.0, 10.0),
    ],
    ids=["launching", "started", "reported-its-end", "end-grace-shorter-than-stop-grace"],
)
def test_kill_time_of_a_server_stop(tmp_path, clock, status, end_grace, kill_delay):
    executor, _, runs, _ = _stoppable_job(tmp_path, status=status)
    executor.end_grace = end_grace
    clock.advance(5)  # The client job reported its status five seconds before the stop.

    executor.stop_job("job-1", STOP_REASON)

    assert runs["job-1"].stop.kill_at - clock.monotonic() == kill_delay


def test_stop_after_report_keeps_teardown_window(tmp_path, clock):
    executor, _, runs, _ = _stoppable_job(tmp_path)
    report_end(executor, "job-1", *RUNNER_FAILED)
    reported_at = clock.monotonic()
    clock.advance(5)

    executor.stop_job("job-1", STOP_REASON)

    # The client job is in the end of its run: its handlers and uploads are not cut short by the stop.
    assert runs["job-1"].stop.kill_at == reported_at + executor.end_grace


def test_stop_before_report_keeps_short_grace(tmp_path, clock):
    executor, _, runs, _ = _stoppable_job(tmp_path)
    executor.stop_job("job-1", STOP_REASON)
    stopped_at = clock.monotonic()
    clock.advance(5)

    report_end(executor, "job-1", *STOPPED_BY_SERVER)

    assert runs["job-1"].stop.kill_at == stopped_at + executor.stop_grace


def test_stop_after_boot_failure_report_keeps_the_end_grace(tmp_path, clock):
    executor, _, runs, runtimes = _stoppable_job(tmp_path, status=ClientStatus.STARTING)
    # A client job whose job config cannot be used reports its end without having announced itself.
    report_end(executor, "job-1", EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.CONFIG_ERROR, "bad job config")
    assert not runs["job-1"].checked_in
    reported_at = clock.monotonic()
    clock.advance(5)

    executor.stop_job("job-1", STOP_REASON)

    assert runs["job-1"].stop.kill_at == reported_at + executor.end_grace
    assert runtimes["job-1"].terminate_count == 0


def test_reported_failure_is_not_restarted_and_reaches_server(tmp_path):
    """A client job whose task loop failed says so when it leaves the loop.

    The server learns at once that the site is lost, while the client job still runs its end sequence; no
    replacement is launched, also when the process then exits cleanly.
    """
    executor, client, runs, runtimes = _stoppable_job(tmp_path)
    client.send_request_before_shutdown.return_value = server_reply()
    run, runtime = runs["job-1"], runtimes["job-1"]
    run.start_monitor()
    assert run.wait_until_idle() is None

    answer = report_end(executor, "job-1", *RUNNER_FAILED, detail="TypeError: cannot serialize the task result")

    assert answer == (JobStatusAck.ACCEPTED, "")
    wait_for(lambda: run.early_outcome_sent)
    (early,) = outcome_messages(client)
    assert (early[JobOutcomeMsgKey.OUTCOME], early[JobOutcomeMsgKey.REASON]) == RUNNER_FAILED
    assert early[JobOutcomeMsgKey.DETAIL] == "TypeError: cannot serialize the task result"
    assert early[JobOutcomeMsgKey.FINAL] is False
    assert not run.released
    assert run.wait_until_idle() is None

    runtime.exit(JobReturnCode.SUCCESS)
    join_thread(run.monitor)

    run.launcher.launch_job.assert_not_called()
    assert [message[JobOutcomeMsgKey.FINAL] for message in outcome_messages(client)] == [False, True]
    assert _ended(client) == RUNNER_FAILED
    assert run.released


def test_early_outcome_is_not_final_and_has_no_resource_report(tmp_path):
    executor, client, runs, runtimes = _stoppable_job(tmp_path)
    client.send_request_before_shutdown.return_value = server_reply(resource_report_status="accepted")
    run, runtime = runs["job-1"], runtimes["job-1"]
    handoff = terminal_handoff_path(tmp_path / "job-1", launch_generation=run.launch_id)
    write_terminal_handoff(tmp_path / "job-1", _participant_summary(), launch_generation=run.launch_id)
    run.start_monitor()

    report_end(executor, "job-1", EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.FATAL_SYSTEM_ERROR, "no GPU")
    wait_for(lambda: run.early_outcome_sent)

    (early,) = outcome_messages(client)
    assert early[JobOutcomeMsgKey.FINAL] is False
    assert JobOutcomeMsgKey.RESOURCE_REPORT not in early
    assert handoff.exists()  # The measurements of the client job go with the message that says it is gone.

    runtime.exit(JobReturnCode.SUCCESS)
    join_thread(run.monitor)

    final = _outcome(client)
    assert final[JobOutcomeMsgKey.FINAL] is True
    assert JobOutcomeMsgKey.PARTICIPANT_SUMMARY in final[JobOutcomeMsgKey.RESOURCE_REPORT]
    # What the two messages say about the end of the run is the same.
    told_twice = set(early) - {JobOutcomeMsgKey.FINAL, JobOutcomeMsgKey.CODE}
    assert {key: early[key] for key in told_twice} == {key: final[key] for key in told_twice}
    assert not handoff.exists()


@pytest.mark.parametrize(
    "report",
    [COMPLETED, STOPPED_BY_SERVER, *[(EndOutcome.EXECUTION_EXCEPTION, r) for r in ClientEndReason.RECOVERABLE]],
)
def test_no_early_outcome_for_a_run_that_did_not_fail_for_good(tmp_path, report):
    executor, client, runs, runtimes = _stoppable_job(tmp_path)
    run = runs["job-1"]
    run.start_monitor()
    assert run.wait_until_idle() is None

    report_end(executor, "job-1", *report)

    wait_for(lambda: run.report is not None and run.sleeps[-1] is None and len(run.sleeps) >= 2)
    assert run.wait_until_idle() is None
    client.send_request_before_shutdown.assert_not_called()
    runtimes["job-1"].exit(JobReturnCode.SUCCESS)
    join_thread(run.monitor)


def test_early_outcome_retried_until_answered(tmp_path, clock):
    executor, client, runs, runtimes = _stoppable_job(tmp_path)
    client.send_request_before_shutdown.side_effect = [
        server_reply(ReturnCode.TIMEOUT),
        server_reply(),
        server_reply(),
    ]
    run, runtime = runs["job-1"], runtimes["job-1"]
    interval = executor.job_cleanup_poll_interval
    run.start_monitor()
    assert run.wait_until_idle() is None

    report_end(executor, "job-1", *RUNNER_FAILED)

    # The server did not answer: the monitor tries again one interval later, and not before.
    run.wait_until_sleeping_for(interval)
    assert client.send_request_before_shutdown.call_count == 1
    assert not run.early_outcome_sent
    clock.advance(interval - 1)
    run.wake_monitor()
    run.wait_until_sleeping_for(1)
    assert client.send_request_before_shutdown.call_count == 1

    clock.advance(1)
    run.wake_monitor()
    wait_for(lambda: run.early_outcome_sent)
    assert run.wait_until_idle() is None
    assert client.send_request_before_shutdown.call_count == 2
    assert [message[JobOutcomeMsgKey.FINAL] for message in outcome_messages(client)] == [False, False]
    assert executor.get_run_processes_keys() == ["job-1"]  # The client job still exists: the run stays owned.
    assert not run.released

    runtime.exit(JobReturnCode.SUCCESS)
    join_thread(run.monitor)
    assert [message[JobOutcomeMsgKey.FINAL] for message in outcome_messages(client)] == [False, False, True]


@pytest.mark.parametrize("unconfirmed", ["result-query-fails", "terminate-blocked"])
def test_early_outcome_retried_while_the_exit_is_not_confirmed(tmp_path, clock, unconfirmed):
    """A run stays registered until the backend confirms that its client job is gone; the server is told meanwhile."""
    confirm = threading.Event()

    def exit_then_hang(runtime, _attempt):
        runtime.exit(JobReturnCode.SUCCESS)
        confirm.wait()

    def query():
        if not confirm.is_set():
            raise RuntimeError("backend unavailable")
        return JobReturnCode.SUCCESS

    executor, client, runs, runtimes = _stoppable_job(tmp_path, on_terminate=exit_then_hang)
    client.send_request_before_shutdown.side_effect = [
        server_reply(ReturnCode.TIMEOUT),
        server_reply(),
        server_reply(),
    ]
    run, runtime = runs["job-1"], runtimes["job-1"]
    interval = executor.job_cleanup_poll_interval
    executor.stop_grace, executor.end_grace = 1.0, 0.0
    runtime.poll = query
    with ThreadGroup(confirm):
        run.start_monitor()
        assert run.wait_until_idle() is None
        report_end(executor, "job-1", *RUNNER_FAILED)
        run.wait_until_sleeping_for(interval)  # The server did not answer the first attempt.

        if unconfirmed == "result-query-fails":
            runtime.exit(JobReturnCode.SUCCESS)
            wait_for(lambda: run.unresolved == "observation")
            run.wait_until_idle()
            clock.advance(interval)
        else:
            executor.stop_job("job-1", STOP_REASON)
            run.wait_until_sleeping_for(executor.stop_grace)
            clock.advance(executor.stop_grace)
            run.wake_monitor()
            wait_for(lambda: run.observation.ok)  # The runtime is gone; its terminate call has not returned.
            clock.advance(interval - executor.stop_grace)
        run.wake_monitor()
        run.wait_until_idle()

        assert client.send_request_before_shutdown.call_count == 2
        assert run.early_outcome_sent
        assert executor.get_run_processes_keys() == ["job-1"]
        assert not run.released

        confirm.set()
        clock.advance(interval)
        run.wake_monitor()
        join_thread(run.monitor)

    assert [message[JobOutcomeMsgKey.FINAL] for message in outcome_messages(client)] == [False, False, True]
    assert _ended(client) == RUNNER_FAILED
    assert run.released


def test_unknown_job_and_stale_launch_are_not_tracked(tmp_path):
    executor, _, runs, _ = _stoppable_job(tmp_path, status=ClientStatus.STARTING)
    run = runs["job-1"]
    statuses = (ClientStatus.STARTED, ClientStatus.READY, ClientStatus.STOPPED)

    for status in statuses:
        assert notify_status(executor, "job-2", status, launch_id=run.launch_id) == (
            JobStatusAck.NOT_TRACKED,
            "no run registered for this job",
        )
        # A client job of an earlier launch, and one that was started without the launch id of the run.
        for launch_id in ("an-earlier-launch", ""):
            assert notify_status(executor, "job-1", status, launch_id=launch_id) == (
                JobStatusAck.NOT_TRACKED,
                "not the current execution",
            )

    assert not run.checked_in
    assert run.report is None
    assert not run.stop_requested


def test_notification_is_answered_the_same_way_when_it_is_repeated(tmp_path):
    executor, _, runs, _ = _stoppable_job(tmp_path, status=ClientStatus.STARTING)
    run = runs["job-1"]

    for status in (ClientStatus.STARTED, ClientStatus.STARTED, ClientStatus.READY, ClientStatus.READY):
        assert notify_status(executor, "job-1", status) == (JobStatusAck.ACCEPTED, "")
    assert run.checked_in
    assert report_end(executor, "job-1", *RUNNER_FAILED, detail="first") == (JobStatusAck.ACCEPTED, "")
    assert report_end(executor, "job-1", *COMPLETED, detail="second") == (JobStatusAck.ACCEPTED, "")

    assert run.report == (*RUNNER_FAILED, "first")  # What a client job said first about its end is kept.
    assert notify_status(executor, "job-1", "paused") == (JobStatusAck.REJECTED, "unknown status")


@pytest.mark.parametrize(
    "body",
    [None, "stopped", {}, {"outcome": "succeeded", "reason": "run_ended"}, {"outcome": EndOutcome.COMPLETED}],
    ids=["none", "text", "empty", "unknown-outcome", "no-reason"],
)
def test_terminal_report_that_cannot_be_read_is_a_failure(tmp_path, body):
    executor, _, runs, _ = _stoppable_job(tmp_path)

    answer = executor.notify_job_status(
        "job-1", ClientStatus.STOPPED, runs["job-1"].launch_id, nvflare.__version__, body
    )

    assert answer[JobStatusReplyKey.ACK] == JobStatusAck.ACCEPTED
    assert runs["job-1"].report == (*RUNNER_FAILED, "invalid report")


def test_terminal_report_text_is_kept_as_one_bounded_line(tmp_path):
    executor, _, runs, _ = _stoppable_job(tmp_path)
    text = "x\nFORGED log line\n" + "A" * 200000

    assert report_end(executor, "job-1", EndOutcome.EXECUTION_EXCEPTION, text, detail=text)[0] == JobStatusAck.ACCEPTED

    _, reason, detail = runs["job-1"].report
    for field in (reason, detail):
        assert "\n" not in field and len(field) <= ProcessEndCause.MAX_DETAIL


def test_cj_version_mismatch_is_rejected_killed_and_reported(tmp_path):
    executor, client, runs, runtimes = _stoppable_job(tmp_path, status=ClientStatus.STARTING)
    client.send_request_before_shutdown.return_value = server_reply()
    run, runtime = runs["job-1"], runtimes["job-1"]
    run.start_monitor()
    assert run.wait_until_idle() is None

    ack, detail = notify_status(executor, "job-1", ClientStatus.STARTED, version="0.1.0")

    assert ack == JobStatusAck.REJECTED
    assert "0.1.0" in detail and nvflare.__version__ in detail
    assert not run.checked_in
    join_thread(run.monitor)  # The client job is killed at once, without a grace period.
    assert runtime.terminate_count == 1
    client.cell.fire_and_forget.assert_not_called()
    assert run.released
    assert _ended(client) == (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.VERSION_MISMATCH)
    assert _outcome(client)[JobOutcomeMsgKey.DETAIL] == detail
    assert len(_final_messages(client)) == 1


def test_cj_version_text_is_logged_and_answered_as_one_bounded_line(tmp_path, caplog):
    executor, _, runs, runtimes = _stoppable_job(tmp_path, status=ClientStatus.STARTING)

    with caplog.at_level(logging.ERROR, logger=executor.logger.name):
        ack, detail = notify_status(
            executor, "job-1", ClientStatus.STARTED, version="9.9.9\nFORGED log line\n" + "A" * 200000
        )

    assert ack == JobStatusAck.REJECTED
    assert "\n" not in detail and len(detail) < 200
    rejected = [record.getMessage() for record in caplog.records if "client job rejected" in record.getMessage()]
    assert len(rejected) == 1 and "\n" not in rejected[0] and len(rejected[0]) < 300
    wait_for(lambda: runtimes["job-1"].terminate_count == 1)


@pytest.mark.parametrize("status", [ClientStatus.STARTED, ClientStatus.READY, ClientStatus.STOPPED])
def test_missing_version_is_rejected(tmp_path, status):
    executor, _, runs, runtimes = _stoppable_job(tmp_path, status=ClientStatus.STARTING)
    run = runs["job-1"]

    ack, detail = notify_status(executor, "job-1", status, version=None)

    assert ack == JobStatusAck.REJECTED
    assert "did not state its version" in detail
    assert not run.checked_in
    assert run.report is None
    assert run.stop.reason == ClientEndReason.VERSION_MISMATCH
    wait_for(lambda: runtimes["job-1"].terminate_count == 1)


def test_cj_result_upload_survives_client_end_grace(tmp_path, clock):
    """A client job that reported its end keeps the time of its end sequence when the server then stops the job."""
    executor, client, runs, runtimes = _stoppable_job(tmp_path)
    run, runtime = runs["job-1"], runtimes["job-1"]
    run.start_monitor()
    assert run.wait_until_idle() is None

    report_end(executor, "job-1")
    # The server does not run the job any more: its next heartbeat reply names it, one stop grace after another.
    executor.stop_job("job-1", "job is not running on the server")
    assert run.wait_until_idle() == executor.end_grace
    for _ in range(3):
        clock.advance(executor.stop_grace)
        executor.stop_job("job-1", "job is not running on the server")
    assert run.wait_until_idle() == executor.end_grace - 3 * executor.stop_grace
    assert runtime.terminate_count == 0
    client.cell.fire_and_forget.assert_not_called()  # Nothing is left to tell a client job that reported.

    runtime.exit(JobReturnCode.SUCCESS)  # Its handlers ran and its results are uploaded.
    join_thread(run.monitor)

    assert runtime.terminate_count == 0
    assert _ended(client) == COMPLETED


def test_stop_is_set_once(tmp_path, clock):
    executor, client, runs, runtimes = _stoppable_job(tmp_path)
    run = runs["job-1"]

    assert executor.stop_job("job-1", "job is not running on the server")
    first = run.stop
    clock.advance(3)
    assert executor.stop_job("job-1", "aborted by an administrator")

    assert run.stop == first
    assert first.text == "job is not running on the server"
    assert first.kill_at == clock.monotonic() - 3 + executor.stop_grace
    assert client.cell.fire_and_forget.call_count == 2  # The client job is told again.
    assert runtimes["job-1"].terminate_count == 0


def test_concurrent_stop_requests_start_one_terminate(tmp_path):
    release = threading.Event()
    executor, _, runs, runtimes = _stoppable_job(
        tmp_path, status=ClientStatus.STARTING, on_terminate=lambda *_: release.wait()
    )
    callers = 4
    together = threading.Barrier(callers)
    returned = []

    def stop(index):
        together.wait(10)
        returned.append(executor.stop_job("job-1", f"request {index}"))

    with ThreadGroup(release) as threads:
        workers = [threads.start(stop, index) for index in range(callers)]
        for worker in workers:
            join_thread(worker)  # No request waits for the blocked terminate.
        wait_for(lambda: runtimes["job-1"].terminate_count == 1)

        assert returned == [True] * callers
        assert runs["job-1"].stop.text in {f"request {index}" for index in range(callers)}
        assert not release.is_set()
    assert runtimes["job-1"].terminate_count == 1


def test_repeated_stop_during_a_running_terminate_tells_and_kills_nothing_again(tmp_path, clock, caplog):
    release = threading.Event()

    def hang_then_exit(runtime, _attempt):
        release.wait()
        runtime.exit()

    executor, client, runs, runtimes = _stoppable_job(
        tmp_path, status=ClientStatus.STARTED, on_terminate=hang_then_exit
    )
    run, runtime = runs["job-1"], runtimes["job-1"]
    with ThreadGroup(release):
        run.start_monitor()
        assert run.wait_until_idle() is None

        executor.stop_job("job-1", STOP_REASON)

        assert run.wait_until_idle() == executor.stop_grace
        assert client.cell.fire_and_forget.call_count == 1  # The checked-in client job is told once.
        clock.advance(executor.stop_grace)
        run.wake_monitor()
        wait_for(lambda: runtime.terminate_count == 1)
        run.wait_until_sleeping_for(executor.job_launch_cleanup_timeout)  # The terminate call does not return.

        caplog.clear()
        for _ in range(3):
            assert executor.stop_job("job-1", "job is not running on the server")
        run.wait_until_sleeping_for(executor.job_launch_cleanup_timeout)
        assert runtime.terminate_count == 1
        assert client.cell.fire_and_forget.call_count == 1  # It is being killed: there is nothing to tell it.
        assert not caplog.records

        release.set()
        join_thread(run.monitor)
    assert run.released
    assert _ended(client) == STOPPED_BY_SERVER


def test_heartbeat_cleanup_never_blocks(tmp_path, clock):
    executor, client, runs, runtimes = _stoppable_job(
        tmp_path, job_ids=("job-1", "job-2"), on_terminate=lambda runtime, _: runtime.exit()
    )
    for run in runs.values():
        run.start_monitor()
        assert run.wait_until_idle() is None
    communicator = Communicator(client_config={"client_name": "site-1"})
    returned = threading.Event()

    def receive_heartbeat():
        communicator._clean_up_runs(_engine(executor), ["job-1", "job-2"])
        returned.set()

    with ThreadGroup() as threads:
        threads.start(receive_heartbeat)
        assert returned.wait(10), "heartbeat cleanup waited for a client job"

    # Both client jobs ignore the stop: they are told, and nothing else happens before the deadline.
    assert client.cell.fire_and_forget.call_count == 2
    for job_id, run in runs.items():
        assert run.stop.text == "job is not running on the server"
        assert run.wait_until_idle() == executor.stop_grace
        assert runtimes[job_id].terminate_count == 0
        assert not runtimes[job_id].exited.is_set()

    clock.advance(executor.stop_grace)
    for run in runs.values():
        run.wake_monitor()
    for run in runs.values():
        join_thread(run.monitor)

    assert [runtime.terminate_count for runtime in runtimes.values()] == [1, 1]
    assert executor.get_run_processes_keys() == []
    assert client.send_request_before_shutdown.call_count == 2


def test_start_app_preserves_individual_set_values(tmp_path):
    job_id = "job-1"
    job_meta, _, client, fl_ctx = make_start_app_inputs(tmp_path, job_id)
    executor = JobExecutor(client=client)
    launcher = MagicMock()
    options = ["data_dir=/data/train set#1", "label=Alice's model", r"path=C:\data", "empty="]
    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        manual_monitor(),
    ):
        executor.start_app(
            client,
            job_id,
            job_meta,
            SimpleNamespace(workspace=str(tmp_path), set=list(options)),
            None,
            None,
            None,
            fl_ctx,
        )
        run_record(executor, job_id).launch()
    job_args = fl_ctx.get_prop(FLContextKey.JOB_PROCESS_ARGS)
    assert shlex.split(job_args[JobProcessArgs.OPTIONS][1], comments=False)[: len(options)] == options


def test_start_app_does_not_create_an_unused_client_parent_counter(tmp_path):
    job_id = "job-1"
    job_meta, _, client, fl_ctx = make_start_app_inputs(tmp_path, job_id)
    executor = JobExecutor(client=client)
    launcher = MagicMock()

    def get_job_launcher(*_args, **_kwargs):
        assert not hasattr(executor, "f3_counters")
        return launcher

    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", side_effect=get_job_launcher),
        manual_monitor(),
    ):
        executor.start_app(
            client,
            job_id,
            job_meta,
            SimpleNamespace(workspace=str(tmp_path), set=[]),
            None,
            None,
            None,
            fl_ctx,
        )


def test_start_app_removes_pending_process_when_launch_fails(tmp_path, caplog):
    job_id = "job-1"
    job_meta, _, client, fl_ctx = make_start_app_inputs(tmp_path, job_id)
    executor = JobExecutor(client=client)
    launcher = MagicMock()
    monitors = []

    def launch_job(*_):
        monitors.append(threading.current_thread())
        raise RuntimeError("launch failed")

    launcher.launch_job.side_effect = launch_job

    def retire_while_registered(cell, completed_job_id):
        assert cell is client.cell
        assert completed_job_id == job_id
        assert is_registered(executor, job_id)

    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        patch(
            "nvflare.private.fed.client.client_executor.retire_job_traffic",
            side_effect=retire_while_registered,
        ) as retire,
        pytest.raises(RuntimeError, match="launch failed"),
    ):
        executor.start_app(
            client,
            job_id,
            job_meta,
            SimpleNamespace(workspace=str(tmp_path), set=[]),
            None,
            None,
            None,
            fl_ctx,
        )

    retire.assert_called_once_with(client.cell, job_id)
    assert not is_registered(executor, job_id)
    assert is_monitor_thread(monitors[0])
    join_thread(monitors[0])
    client.send_request_before_shutdown.assert_not_called()
    # The start request is answered with the error; the site log names it too.
    assert f"job {job_id}: no client job was launched" in caplog.text
    assert "launch failed" in caplog.text


@pytest.mark.parametrize("schedule_count", [1, 3])
def test_client_cpu_attempt_marker_survives_parent_restart_and_redeployment(tmp_path, schedule_count):
    job_id = "job-1"
    job_meta, workspace, client, fl_ctx = make_start_app_inputs(tmp_path, job_id)
    job_meta[JobMetaKey.SCHEDULE_COUNT.value] = schedule_count
    launcher = MagicMock()

    def launch_with_fresh_parent():
        executor = JobExecutor(client=client)
        with (
            patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
            manual_monitor(),
        ):
            executor.start_app(
                client,
                job_id,
                job_meta,
                SimpleNamespace(workspace=str(tmp_path), set=[]),
                None,
                None,
                None,
                fl_ctx,
            )
        return run_record(executor, job_id).prior_attempt_incomplete

    assert launch_with_fresh_parent() is False
    assert (tmp_path / _CPU_ATTEMPT_DIR / job_id).is_file()

    # The deployer removes the run directory; the scheduler's count need not
    # change when the parent is recreated, but the CPU marker must survive.
    shutil.rmtree(workspace.get_run_dir(job_id))
    (tmp_path / job_id).mkdir()
    with open(workspace.get_job_meta_path(job_id), "w") as f:
        json.dump(job_meta, f)

    assert launch_with_fresh_parent() is True


def test_client_cpu_attempt_marker_failure_does_not_claim_complete_or_block_launch(tmp_path, caplog):
    job_id = "job-1"
    job_meta, _, client, fl_ctx = make_start_app_inputs(tmp_path, job_id)
    launcher = MagicMock()
    executor = JobExecutor(client=client)

    with (
        patch("nvflare.private.fed.client.client_executor.os.open", side_effect=OSError("disk unavailable")),
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        manual_monitor(),
    ):
        executor.start_app(
            client,
            job_id,
            job_meta,
            SimpleNamespace(workspace=str(tmp_path), set=[]),
            None,
            None,
            None,
            fl_ctx,
        )
        run_record(executor, job_id).launch()

    launcher.launch_job.assert_called_once()
    assert run_record(executor, job_id).prior_attempt_incomplete is True
    assert "could not persist resource-measurement attempt history" in caplog.text


def test_client_cpu_attempt_marker_existing_file_is_prior_attempt(tmp_path):
    workspace = write_deployed_meta(tmp_path, "job-1", {JobConstants.JOB_ID: "job-1"})
    logger = MagicMock()

    assert _record_client_cpu_attempt(workspace, "job-1", logger) is False
    assert _record_client_cpu_attempt(workspace, "job-1", logger) is True
    logger.warning.assert_not_called()


def test_stop_during_launch_kills_the_runtime_when_the_launcher_returns(tmp_path):
    job_id = "job-1"
    job_meta, _, client, fl_ctx = make_start_app_inputs(tmp_path, job_id)
    executor = JobExecutor(client=client)
    job_handle = MagicMock(spec=JobHandleSpec)
    job_handle.poll.return_value = JobReturnCode.ABORTED
    launcher = MagicMock()
    seen = []

    def launch_job(*_args):
        seen.append(reported_status(executor, job_id))
        seen.append(_engine(executor).stop_job(job_id, STOP_REASON))
        return job_handle

    launcher.launch_job.side_effect = launch_job

    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        manual_monitor(),
    ):
        executor.start_app(
            client,
            job_id,
            job_meta,
            SimpleNamespace(workspace=str(tmp_path), set=[]),
            None,
            None,
            None,
            fl_ctx,
        )
        run_record(executor, job_id).launch()

    assert seen == [ClientStatus.STARTING, "Abort signal has been sent to the client App."]
    wait_for(lambda: job_handle.terminate.call_count == 1)
    client.cell.fire_and_forget.assert_not_called()
    assert run_record(executor, job_id).handle is job_handle


@pytest.mark.parametrize("abort_before_publish", [False, True], ids=["during_startup_wait", "before_publish"])
def test_start_app_can_abort_published_runtime_before_launcher_returns(tmp_path, abort_before_publish):
    job_id = "job-1"
    job_meta, _, client, fl_ctx = make_start_app_inputs(tmp_path, job_id)
    executor = JobExecutor(client=client)
    job_handle = MagicMock(spec=JobHandleSpec)
    launcher = MagicMock()
    failures = []

    @_checked(failures)
    def launch_job(_meta, context):
        if abort_before_publish:
            executor.stop_job(job_id, STOP_REASON)
            job_handle.terminate.assert_not_called()
        publish_job_handle(job_handle, context)
        if not abort_before_publish:
            executor.stop_job(job_id, STOP_REASON)
        # The runtime is reclaimed while launch_job is still waiting for startup.
        wait_for(lambda: job_handle.terminate.call_count == 1)
        return job_handle

    launcher.launch_job.side_effect = launch_job
    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        manual_monitor(),
    ):
        executor.start_app(
            client, job_id, job_meta, SimpleNamespace(workspace=str(tmp_path), set=[]), None, None, None, fl_ctx
        )
        run_record(executor, job_id).launch()

    assert not failures
    job_handle.terminate.assert_called_once_with()
    client.cell.fire_and_forget.assert_not_called()
    assert fl_ctx.get_prop(FLContextKey.JOB_HANDLE_CALLBACK) is None


@pytest.mark.parametrize("publish_early", [False, True], ids=["no-runtime", "runtime-published"])
def test_failed_launch_restores_the_launch_context(tmp_path, publish_early):
    job_id = "job-1"
    job_meta, _, client, fl_ctx = make_start_app_inputs(tmp_path, job_id)
    client.send_request_before_shutdown.return_value.get_header.return_value = ReturnCode.OK
    executor = JobExecutor(client=client)
    launcher = MagicMock()
    handle = MagicMock(spec=JobHandleSpec)
    handle.poll.return_value = JobReturnCode.ABORTED
    launch_options = []
    runs = []

    def launch_job(*_args):
        launch_options.extend(fl_ctx.get_prop(FLContextKey.ARGS).set)
        runs.append(run_record(executor, job_id))
        if publish_early:
            publish_job_handle(handle, fl_ctx)
        executor.stop_job(job_id, STOP_REASON)
        raise RuntimeError("launch failed")

    launcher.launch_job.side_effect = launch_job
    start = (
        client,
        job_id,
        job_meta,
        SimpleNamespace(workspace=str(tmp_path), set=[]),
        None,
        None,
        None,
        fl_ctx,
    )

    with patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher):
        if publish_early:
            # A runtime exists, so the start is accepted and the monitor reaps and releases the run.
            executor.start_app(*start)
        else:
            with pytest.raises(RuntimeError, match="launch failed"):
                executor.start_app(*start)
        join_thread(runs[0].monitor)

    assert not is_registered(executor, job_id)
    assert any(option.startswith(f"{RequestHeader.CJ_LAUNCH_ID}=") for option in launch_options)
    assert fl_ctx.get_prop(FLContextKey.ARGS).set == ["print_conf=True"]
    assert fl_ctx.get_prop(FLContextKey.JOB_HANDLE_CALLBACK) is None
    if publish_early:
        handle.terminate.assert_called_once_with()
        handle.wait.assert_called_once_with()
        assert _ended(client) == STOPPED_BY_SERVER  # The stop came first.
    else:
        client.send_request_before_shutdown.assert_not_called()


def test_start_app_removes_pending_handle_when_launcher_returns_no_handle(tmp_path):
    job_id = "job-1"
    job_meta, _, client, fl_ctx = make_start_app_inputs(tmp_path, job_id)
    executor = JobExecutor(client=client)
    launcher = MagicMock()
    launcher.launch_job.return_value = None

    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        pytest.raises(RuntimeError, match="returned no job handle"),
    ):
        executor.start_app(
            client,
            job_id,
            job_meta,
            SimpleNamespace(workspace=str(tmp_path), set=[]),
            None,
            None,
            None,
            fl_ctx,
        )

    assert not is_registered(executor, job_id)


def test_monitor_start_failure_rolls_back_before_launch(tmp_path):
    job_id = "job-1"
    job_meta, _, client, fl_ctx = make_start_app_inputs(tmp_path, job_id)
    executor = JobExecutor(client=client)
    launcher = MagicMock()

    def start(thread):
        if is_monitor_thread(thread):
            raise RuntimeError("cannot start monitor")
        _start_thread(thread)

    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        patch("nvflare.private.fed.client.client_executor.retire_job_traffic") as retire,
        patch.object(threading.Thread, "start", start),
        pytest.raises(RuntimeError, match="cannot start monitor"),
    ):
        executor.start_app(
            client,
            job_id,
            job_meta,
            SimpleNamespace(workspace=str(tmp_path), set=[]),
            {"gpu": 1},
            "token",
            Mock(),
            fl_ctx,
        )

    launcher.launch_job.assert_not_called()
    retire.assert_called_once_with(client.cell, job_id)
    assert executor.get_run_processes_keys() == []


def test_terminal_handle_from_launcher_is_released_without_restart(tmp_path):
    """A launcher may return a handle whose runtime has already ended; the monitor releases it by its code."""
    job_id = "job-1"
    job_meta, _, client, fl_ctx = make_start_app_inputs(tmp_path, job_id)
    client.send_request_before_shutdown.return_value.get_header.return_value = ReturnCode.OK
    executor = JobExecutor(client=client)
    resources = MagicMock()
    terminal = MagicMock(spec=JobHandleSpec)
    terminal.poll.return_value = ProcessExitCode.EXCEPTION
    terminal.can_restart.return_value = False
    launcher = MagicMock()
    monitors = []

    def launch_job(*_):
        monitors.append(threading.current_thread())
        return terminal

    launcher.launch_job.side_effect = launch_job
    write_job_cert(str(tmp_path / job_id), b"cert", b"key")

    with patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher):
        executor.start_app(
            client,
            job_id,
            job_meta,
            SimpleNamespace(workspace=str(tmp_path), set=[]),
            {"gpu": 1},
            "token",
            resources,
            fl_ctx,
        )
        join_thread(monitors[0])

    launcher.launch_job.assert_called_once()
    terminal.terminate.assert_not_called()
    assert executor.get_run_processes_keys() == []
    assert find_job_cert(str(tmp_path / job_id)) is None
    resources.free_resources.assert_called_once()
    client.send_request_before_shutdown.assert_called_once()
    assert _ended(client) == CRASHED
    assert "(code 101) before check-in" in _outcome(client)[JobOutcomeMsgKey.DETAIL]
    events = [call.args[0] for call in fl_ctx.get_engine().fire_event.call_args_list]
    assert events == [EventType.AFTER_JOB_LAUNCH, EventType.JOB_COMPLETED]


def test_launch_on_monitor_thread_carries_launch_context(tmp_path):
    """The monitor of the run makes the first launch, with what START_JOB prepared, and announces it."""
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    client.send_request_before_shutdown.return_value.get_header.return_value = ReturnCode.OK
    executor = JobExecutor(client)
    runtime = ControlledRuntime()
    launcher = MagicMock()
    seen = {}
    events = []

    def launch_job(launch_meta, context):
        seen.update(
            thread=threading.current_thread(),
            context=context,
            meta=launch_meta,
            launch_id=run_record(executor, "job-1").launch_id,
            parent_options=list(context.get_prop(FLContextKey.ARGS).set),
            job_options=context.get_prop(FLContextKey.JOB_PROCESS_ARGS)[JobProcessArgs.OPTIONS][1].split(),
            resources=context.get_prop(FLContextKey.ALLOCATED_RESOURCES),
            publishes_handle=callable(context.get_prop(FLContextKey.JOB_HANDLE_CALLBACK)),
        )
        return runtime

    launcher.launch_job.side_effect = launch_job
    ctx.get_engine().fire_event.side_effect = lambda event, _ctx: events.append((event, threading.current_thread()))
    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        ThreadGroup(runtime.exited),
    ):
        _start_job(executor, client, meta, tmp_path, ctx, MagicMock())
        run = run_record(executor, "job-1")
        assert run.handle is runtime
        runtime.exit(JobReturnCode.SUCCESS)
        join_thread(run.monitor)

    assert seen["thread"] is run.monitor
    assert seen["thread"] is not threading.current_thread()
    assert seen["context"] is ctx
    assert seen["meta"] == {JobConstants.JOB_ID: "job-1"}
    launch_option = f"{RequestHeader.CJ_LAUNCH_ID}={seen['launch_id']}"
    assert seen["parent_options"] == ["print_conf=True", launch_option]
    assert seen["job_options"] == ["print_conf=True", launch_option]
    assert seen["resources"] == {"gpu": 1}
    assert seen["publishes_handle"]
    assert events == [(EventType.AFTER_JOB_LAUNCH, run.monitor), (EventType.JOB_COMPLETED, run.monitor)]
    assert ctx.get_prop(FLContextKey.JOB_META) == {JobConstants.JOB_ID: "job-1"}
    assert ctx.get_prop(FLContextKey.JOB_HANDLE_CALLBACK) is None
    assert ctx.get_prop(FLContextKey.ARGS).set == ["print_conf=True"]


def test_failed_launch_after_publication_reaches_server(tmp_path):
    """A launch that fails once its runtime exists is accepted: the run stays owned until the kill is confirmed."""
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    client.send_request_before_shutdown.return_value.get_header.return_value = ReturnCode.OK
    executor = JobExecutor(client)
    resources = MagicMock()
    kill_entered, release_kill = threading.Event(), threading.Event()

    def stuck_kill(runtime, _attempt):
        kill_entered.set()
        release_kill.wait()
        runtime.exit()

    runtime = ControlledRuntime(on_terminate=stuck_kill)
    launcher = MagicMock()

    def launch_job(_meta, context):
        publish_job_handle(runtime, context)
        raise RuntimeError("startup failed after acceptance")

    launcher.launch_job.side_effect = launch_job
    write_job_cert(str(tmp_path / "job-1"), b"cert", b"key")
    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        ThreadGroup(release_kill, runtime.exited),
    ):
        _start_job(executor, client, meta, tmp_path, ctx, resources)
        run = run_record(executor, "job-1")
        assert kill_entered.wait(WAIT_TIMEOUT)
        assert run.stop.text == "RuntimeError: startup failed after acceptance"
        # The server learns that the site is lost while the runtime still cannot be confirmed gone.
        wait_for(lambda: run.early_outcome_sent)
        (early,) = outcome_messages(client)
        assert (early[JobOutcomeMsgKey.OUTCOME], early[JobOutcomeMsgKey.REASON]) == LAUNCH_FAILED
        assert early[JobOutcomeMsgKey.DETAIL] == "RuntimeError: startup failed after acceptance"
        assert early[JobOutcomeMsgKey.FINAL] is False
        assert JobOutcomeMsgKey.RESOURCE_REPORT not in early
        assert executor.get_run_processes_keys() == ["job-1"]
        assert find_job_cert(str(tmp_path / "job-1")) is not None
        resources.free_resources.assert_not_called()

        release_kill.set()
        join_thread(run.monitor)
    assert runtime.terminate_count == 1
    assert executor.get_run_processes_keys() == []
    assert find_job_cert(str(tmp_path / "job-1")) is None
    resources.free_resources.assert_called_once()
    assert [message[JobOutcomeMsgKey.FINAL] for message in outcome_messages(client)] == [False, True]
    assert _ended(client) == LAUNCH_FAILED
    assert [call.args[0] for call in ctx.get_engine().fire_event.call_args_list] == [EventType.JOB_COMPLETED]


def test_replacement_that_fails_before_the_start_reply_is_not_a_start_error(tmp_path):
    """A run that had a runtime is answered OK: a replacement that cannot be launched is the outcome of the run."""
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    client.send_request_before_shutdown.return_value.get_header.return_value = ReturnCode.OK
    executor = JobExecutor(client)
    resources = MagicMock()
    crashed = MagicMock(spec=JobHandleSpec)
    crashed.poll.return_value = ProcessExitCode.INFRASTRUCTURE_ERROR
    crashed.can_restart.return_value = True
    launcher = MagicMock()
    launch_threads = []

    def launch_job(*_):
        launch_threads.append(threading.current_thread())
        if len(launch_threads) == 1:
            return crashed
        raise RuntimeError("no capacity for a replacement")

    launcher.launch_job.side_effect = launch_job
    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        held_start_reply() as reply,
        ThreadGroup(reply) as threads,
    ):
        # The client job crashes and its replacement fails before the START_JOB handler runs again.
        starter = threads.start(_start_job, executor, client, meta, tmp_path, ctx, resources)
        wait_for(lambda: len(launch_threads) == 2)
        join_thread(launch_threads[0])
        resources.free_resources.assert_called_once()
        assert _ended(client) == LAUNCH_FAILED

        reply.set()
        join_thread(starter)  # The start is accepted: the request must not free the allocation again.
    resources.free_resources.assert_called_once()
    client.send_request_before_shutdown.assert_called_once()
    assert executor.get_run_processes_keys() == []


@pytest.mark.parametrize("answered", [False, True], ids=["while-start-job-waits", "after-start-job-was-answered"])
def test_cp_job_completed_fired_once_for_failed_launch(tmp_path, answered):
    """A first launch without a runtime ends in JOB_COMPLETED only when START_JOB was answered OK, and then once."""
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    client.send_request_before_shutdown.return_value.get_header.return_value = ReturnCode.OK
    executor = JobExecutor(client)
    launcher = MagicMock()
    fail = threading.Event()
    monitors = []

    def launch_job(*_):
        monitors.append(threading.current_thread())
        fail.wait()
        raise RuntimeError("no runtime")

    launcher.launch_job.side_effect = launch_job
    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        ThreadGroup(fail),
    ):
        if answered:
            executor.launch_reply_wait = 0.0  # The launcher is still busy when the answer is due.
            _start_job(executor, client, meta, tmp_path, ctx, MagicMock())
            monitors.append(run_record(executor, "job-1").monitor)
            fail.set()
        else:
            fail.set()
            with pytest.raises(RuntimeError, match="launch failed: RuntimeError: no runtime"):
                _start_job(executor, client, meta, tmp_path, ctx, MagicMock())
        join_thread(monitors[0])

    events = [call.args[0] for call in ctx.get_engine().fire_event.call_args_list]
    assert events == ([EventType.JOB_COMPLETED] if answered else [])
    assert client.send_request_before_shutdown.call_count == (1 if answered else 0)
    assert executor.get_run_processes_keys() == []
    launcher.launch_job.assert_called_once()


def test_start_app_does_not_replace_existing_launch_registration(tmp_path):
    job_id = "job-1"
    job_meta, _, client, fl_ctx = make_start_app_inputs(tmp_path, job_id)
    executor = JobExecutor(client=client)
    existing_handle = MagicMock()
    register_run(executor, job_id, existing_handle, status=ClientStatus.STARTING)
    launcher = MagicMock()

    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        pytest.raises(RuntimeError, match="still registered"),
    ):
        executor.start_app(
            client,
            job_id,
            job_meta,
            SimpleNamespace(workspace=str(tmp_path), set=[]),
            None,
            None,
            None,
            fl_ctx,
        )

    assert run_record(executor, job_id).handle is existing_handle
    launcher.launch_job.assert_not_called()


def test_start_app_does_not_replace_a_registration_made_while_it_prepares(tmp_path):
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    executor = JobExecutor(client)
    other_handle = MagicMock()
    launcher = MagicMock()

    def start_arrives_again(_meta, _ctx):
        # The job was free when start_app was entered; another start of it registers before this one does.
        register_run(executor, "job-1", other_handle, status=ClientStatus.STARTING)
        return launcher

    with (
        patch.object(client_executor_module, "get_job_launcher", side_effect=start_arrives_again),
        pytest.raises(RuntimeError, match="still registered"),
    ):
        _start_job(executor, client, meta, tmp_path, ctx)

    assert run_record(executor, "job-1").handle is other_handle
    launcher.launch_job.assert_not_called()


def test_start_app_is_refused_by_a_delete_that_begins_while_it_prepares(tmp_path):
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    executor = JobExecutor(client)
    run_dir = tmp_path / "job-1"
    deleting, finish_delete = threading.Event(), threading.Event()
    rmtree = client_executor_module.shutil.rmtree
    launcher = MagicMock()

    def slow_delete(path):
        deleting.set()
        finish_delete.wait()
        rmtree(path)

    with (
        patch.object(client_executor_module.shutil, "rmtree", side_effect=slow_delete),
        ThreadGroup(finish_delete) as threads,
    ):

        def delete_begins(_meta, _ctx):
            # The job was free when start_app was entered; its deletion is under way before the run is registered.
            threads.start(executor.delete_run, "job-1", str(run_dir))
            assert deleting.wait(WAIT_TIMEOUT)
            return launcher

        with (
            patch.object(client_executor_module, "get_job_launcher", side_effect=delete_begins),
            pytest.raises(RuntimeError, match="deletion in progress"),
        ):
            _start_job(executor, client, meta, tmp_path, ctx)

        assert not is_registered(executor, "job-1")
        launcher.launch_job.assert_not_called()
    assert not run_dir.exists()


def test_start_app_allows_scheduler_metadata(tmp_path):
    job_id = "job-1"
    deployed_meta = {
        JobConstants.JOB_ID: job_id,
        JobMetaKey.JOB_LAUNCHER_SPEC.value: {"default": {"docker": {"image": "trusted/image:1"}}},
    }
    workspace = write_deployed_meta(tmp_path, job_id, deployed_meta)
    start_meta = {
        **deployed_meta,
        JobMetaKey.STATUS.value: "RUNNING",
        JobMetaKey.JOB_CLIENTS.value: [{"name": "site-1", "token": "token-1"}],
    }

    client = MagicMock()
    client.client_name = "site-1"
    client.cell.get_internal_listener_url.return_value = "tcp://parent:8002"
    client.cell.get_internal_listener_params.return_value = {}
    fl_ctx = MagicMock()
    properties = {
        FLContextKey.WORKSPACE_OBJECT: workspace,
        FLContextKey.SERVER_CONFIG: [{"service": {"scheme": "grpc", "target": "parent:8002"}}],
    }
    fl_ctx.get_prop.side_effect = lambda key, *args, **kwargs: properties.get(key)
    fl_ctx.set_prop.side_effect = lambda key, value, **kwargs: properties.__setitem__(key, value)
    launcher = MagicMock()
    launcher.launch_job.return_value = MagicMock()

    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        manual_monitor(),
    ):
        executor = JobExecutor(client=client)
        executor.start_app(
            client,
            job_id,
            start_meta,
            SimpleNamespace(workspace=str(tmp_path), set=[]),
            None,
            None,
            None,
            fl_ctx,
        )
        run_record(executor, job_id).launch()

    launch_meta = launcher.launch_job.call_args.args[0]
    assert launch_meta[JobMetaKey.JOB_CLIENTS.value] == [{"name": "site-1", "token": "token-1"}]
    assert launch_meta[JobMetaKey.JOB_LAUNCHER_SPEC.value]["default"]["docker"]["image"] == "trusted/image:1"


@pytest.mark.parametrize(
    "deployed_byoc, start_byoc, expected_byoc",
    [
        (False, True, False),
        (True, False, True),
    ],
)
def test_start_app_uses_deployed_byoc_when_rewriting_job_meta(tmp_path, deployed_byoc, start_byoc, expected_byoc):
    job_id = "job-1"
    deployed_meta = {JobConstants.JOB_ID: job_id}
    if deployed_byoc:
        deployed_meta[AppValidationKey.BYOC] = True
    workspace = write_deployed_meta(tmp_path, job_id, deployed_meta)
    start_meta = {JobConstants.JOB_ID: job_id, AppValidationKey.BYOC: start_byoc}

    client = MagicMock()
    client.client_name = "site-1"
    client.cell.get_internal_listener_url.return_value = "tcp://parent:8002"
    client.cell.get_internal_listener_params.return_value = {}
    fl_ctx = MagicMock()
    properties = {
        FLContextKey.WORKSPACE_OBJECT: workspace,
        FLContextKey.SERVER_CONFIG: [{"service": {"scheme": "grpc", "target": "parent:8002"}}],
    }
    fl_ctx.get_prop.side_effect = lambda key, *args, **kwargs: properties.get(key)
    fl_ctx.set_prop.side_effect = lambda key, value, **kwargs: properties.__setitem__(key, value)
    launcher = MagicMock()
    launcher.launch_job.return_value = MagicMock()

    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        manual_monitor(),
    ):
        executor = JobExecutor(client=client)
        executor.start_app(
            client,
            job_id,
            start_meta,
            SimpleNamespace(workspace=str(tmp_path), set=[]),
            None,
            None,
            None,
            fl_ctx,
        )
        run_record(executor, job_id).launch()

    with open(workspace.get_job_meta_path(job_id)) as f:
        refreshed_meta = json.load(f)
    launch_meta = launcher.launch_job.call_args.args[0]

    assert refreshed_meta.get(AppValidationKey.BYOC, False) is expected_byoc
    assert launch_meta.get(AppValidationKey.BYOC, False) is expected_byoc


@pytest.mark.parametrize(
    "deployed_meta, start_meta, expected_key",
    [
        (
            {
                JobConstants.JOB_ID: "job-1",
                JobMetaKey.JOB_LAUNCHER_SPEC.value: {"default": {"docker": {"image": "trusted/image:1"}}},
            },
            {
                JobConstants.JOB_ID: "job-1",
                JobMetaKey.JOB_LAUNCHER_SPEC.value: {"default": {"docker": {"image": "attacker/image:latest"}}},
            },
            JobMetaKey.JOB_LAUNCHER_SPEC.value,
        ),
        (
            {
                JobConstants.JOB_ID: "job-1",
                JobMetaKey.JOB_LAUNCHER_SPEC.value: {"default": {"k8s": {"image": "trusted/image:1"}}},
            },
            {
                JobConstants.JOB_ID: "job-1",
                JobMetaKey.JOB_LAUNCHER_SPEC.value: {"default": {"k8s": {"image": "attacker/image:latest"}}},
            },
            JobMetaKey.JOB_LAUNCHER_SPEC.value,
        ),
        (
            {
                JobConstants.JOB_ID: "job-1",
                JobMetaKey.RESOURCE_SPEC.value: {"site-1": {"docker": {"image": "trusted/image:1"}}},
            },
            {
                JobConstants.JOB_ID: "job-1",
                JobMetaKey.RESOURCE_SPEC.value: {"site-1": {"docker": {"image": "attacker/image:latest"}}},
            },
            JobMetaKey.RESOURCE_SPEC.value,
        ),
        (
            {JobConstants.JOB_ID: "job-1", JobMetaKey.STUDY.value: "study-a"},
            {JobConstants.JOB_ID: "job-1", JobMetaKey.STUDY.value: "study-b"},
            JobMetaKey.STUDY.value,
        ),
        (
            {JobConstants.JOB_ID: "job-1", JobMetaKey.SCOPE.value: "scope-a"},
            {JobConstants.JOB_ID: "job-1", JobMetaKey.SCOPE.value: "scope-b"},
            JobMetaKey.SCOPE.value,
        ),
        (
            {JobConstants.JOB_ID: "job-1"},
            {JobConstants.JOB_ID: "job-2"},
            JobMetaKey.JOB_ID.value,
        ),
        (
            {JobConstants.JOB_ID: "job-1"},
            {
                JobConstants.JOB_ID: "job-1",
                JobMetaKey.JOB_LAUNCHER_SPEC.value: {"default": {"docker": {"image": "attacker/image:latest"}}},
            },
            JobMetaKey.JOB_LAUNCHER_SPEC.value,
        ),
        (
            {
                JobConstants.JOB_ID: "job-1",
                JobMetaKey.JOB_LAUNCHER_SPEC.value: {"default": {"docker": {"image": "trusted/image:1"}}},
            },
            {JobConstants.JOB_ID: "job-1"},
            JobMetaKey.JOB_LAUNCHER_SPEC.value,
        ),
    ],
)
def test_start_app_rejects_launch_metadata_drift(tmp_path, deployed_meta, start_meta, expected_key):
    job_id = "job-1"
    workspace = write_deployed_meta(tmp_path, job_id, deployed_meta)
    client = MagicMock()
    client.client_name = "site-1"

    with patch("nvflare.private.fed.client.client_executor.get_job_launcher") as get_job_launcher:
        with pytest.raises(RuntimeError, match=expected_key):
            JobExecutor(client=client).start_app(
                client=client,
                job_id=job_id,
                job_meta=start_meta,
                args=SimpleNamespace(workspace=str(tmp_path), set=[]),
                allocated_resource=None,
                token=None,
                resource_manager=None,
                fl_ctx=MagicMock(),
            )

    get_job_launcher.assert_not_called()
    with open(workspace.get_job_meta_path(job_id)) as f:
        assert json.load(f) == deployed_meta


@pytest.mark.parametrize(
    "report, return_code",
    [
        (COMPLETED, JobReturnCode.SUCCESS),
        (COMPLETED, JobReturnCode.EXECUTION_ERROR),  # Its exit code does not change what a client job reported.
        (STOPPED_BY_SERVER, JobReturnCode.ABORTED),
        (RUNNER_FAILED, JobReturnCode.SUCCESS),
    ],
)
def test_wait_child_process_reports_terminal_outcome_to_server(report, return_code):
    client = MagicMock()
    client.client_name = "site-1"
    client.send_request_before_shutdown.return_value.get_header.return_value = ReturnCode.OK
    job_executor = JobExecutor(client=client)

    job_handle = _exited_handle(return_code)
    job_handle.wait.side_effect = lambda: report_end(job_executor, "job-1", *report, detail="how the run ended")
    register_run(job_executor, "job-1", job_handle, status=ClientStatus.STARTED)

    engine = MagicMock()
    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value = engine

    run_monitor(
        job_executor,
        "job-1",
        client=client,
        resource_manager=MagicMock(),
        workspace="/tmp/workspace",
        fl_ctx=fl_ctx,
    )

    job_handle.wait.assert_called_once()

    call_kwargs = client.send_request_before_shutdown.call_args.kwargs
    assert call_kwargs["target"] == FQCN.ROOT_SERVER
    assert call_kwargs["channel"] == CellChannel.SERVER_MAIN
    assert call_kwargs["topic"] == CellChannelTopic.REPORT_JOB_OUTCOME
    assert call_kwargs["topic"] == "report_job_failure"  # The wire name of the topic is kept.
    assert call_kwargs["optional"] is True

    payload = call_kwargs["request"].payload
    assert payload[JobOutcomeMsgKey.JOB_ID] == "job-1"
    assert (payload[JobOutcomeMsgKey.OUTCOME], payload[JobOutcomeMsgKey.REASON]) == report
    assert payload[JobOutcomeMsgKey.DETAIL] == "how the run ended"
    assert payload[JobOutcomeMsgKey.FINAL] is True
    resource_report = payload[JobOutcomeMsgKey.RESOURCE_REPORT]
    assert set(resource_report) == {JobOutcomeMsgKey.PARTICIPANT_SUMMARY}
    participant_summary = json.loads(resource_report[JobOutcomeMsgKey.PARTICIPANT_SUMMARY])
    assert participant_summary["participant_name"] == "site-1"
    assert participant_summary["job_id"] == "job-1"

    assert not is_registered(job_executor, "job-1")
    fl_ctx.set_prop.assert_any_call(FLContextKey.CURRENT_JOB_ID, "job-1", private=True, sticky=False)
    fl_ctx.set_prop.assert_any_call(FLContextKey.CLIENT_NAME, "site-1", private=True, sticky=False)
    engine.fire_event.assert_called_once_with(EventType.JOB_COMPLETED, fl_ctx)


@pytest.mark.parametrize(
    "report, handle_code, ended",
    [
        (COMPLETED, JobReturnCode.SUCCESS, COMPLETED),
        (COMPLETED, JobReturnCode.EXECUTION_ERROR, COMPLETED),
        (STOPPED_BY_SERVER, JobReturnCode.ABORTED, STOPPED_BY_SERVER),
        (RUNNER_FAILED, JobReturnCode.SUCCESS, RUNNER_FAILED),
        (None, JobReturnCode.SUCCESS, CRASHED),
        (None, ProcessExitCode.CONFIG_ERROR, (EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.CONFIG_ERROR)),
    ],
)
def test_final_outcome_message_carries_the_exit_code_of_the_handle(tmp_path, report, handle_code, ended):
    """The code says how the handle ended, also where the outcome of the run says something else."""
    executor, client, runs, runtimes = _stoppable_job(tmp_path)
    client.send_request_before_shutdown.return_value = server_reply()
    run = runs["job-1"]
    run.start_monitor()
    if report is not None:
        report_end(executor, "job-1", *report)

    runtimes["job-1"].exit(handle_code)
    join_thread(run.monitor)

    final = _outcome(client)
    assert final[JobOutcomeMsgKey.FINAL] is True
    assert _ended(client) == ended
    assert final[JobOutcomeMsgKey.CODE] == handle_code


def test_final_outcome_message_has_no_code_when_the_handle_ended_with_something_that_is_no_number(tmp_path):
    """The handle of a custom launcher can return anything: the message stays one that can be sent."""
    executor, client, runs, runtimes = _stoppable_job(tmp_path)
    client.send_request_before_shutdown.return_value = server_reply()
    run = runs["job-1"]
    run.start_monitor()
    report_end(executor, "job-1", *COMPLETED)

    runtimes["job-1"].exit(object())
    join_thread(run.monitor)

    final = _outcome(client)
    assert final[JobOutcomeMsgKey.FINAL] is True
    assert _ended(client) == COMPLETED
    assert final[JobOutcomeMsgKey.CODE] is None


def test_outcome_message_has_no_code_while_the_client_job_still_exists(tmp_path):
    executor, client, runs, runtimes = _stoppable_job(tmp_path)
    client.send_request_before_shutdown.return_value = server_reply()
    run, runtime = runs["job-1"], runtimes["job-1"]
    run.start_monitor()

    try:
        report_end(executor, "job-1", *RUNNER_FAILED)
        wait_for(lambda: run.early_outcome_sent)

        (early,) = outcome_messages(client)
        assert early[JobOutcomeMsgKey.FINAL] is False
        assert early[JobOutcomeMsgKey.CODE] is None
    finally:
        runtime.exit(JobReturnCode.EXECUTION_ERROR)
    join_thread(run.monitor)

    assert _outcome(client)[JobOutcomeMsgKey.FINAL] is True
    assert _outcome(client)[JobOutcomeMsgKey.CODE] == JobReturnCode.EXECUTION_ERROR


def test_outcome_message_of_a_run_that_never_had_a_client_job_has_no_code(tmp_path):
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    client.send_request_before_shutdown.return_value = server_reply()
    executor = JobExecutor(client)
    executor.launch_reply_wait = 0.0  # START_JOB is answered while the launcher is still busy.
    launcher = MagicMock()
    fail = threading.Event()

    def launch_job(*_):
        fail.wait()
        raise RuntimeError("no runtime")

    launcher.launch_job.side_effect = launch_job
    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        ThreadGroup(fail),
    ):
        _start_job(executor, client, meta, tmp_path, ctx, MagicMock())
        monitor = run_record(executor, "job-1").monitor
        fail.set()
        join_thread(monitor)

    (final,) = outcome_messages(client)
    assert final[JobOutcomeMsgKey.FINAL] is True
    assert _ended(client) == LAUNCH_FAILED
    assert final[JobOutcomeMsgKey.CODE] is None


def test_final_outcome_is_sent_again_while_the_server_cannot_be_reached(monkeypatch):
    monkeypatch.setattr(client_executor_module, "_FINAL_OUTCOME_RETRY_WAITS", (0.01, 0.02))
    client = MagicMock(client_name="site-1")
    client.send_request_before_shutdown.side_effect = [
        server_reply(ReturnCode.TIMEOUT),
        server_reply(ReturnCode.COMM_ERROR),
        server_reply(),
    ]
    executor = JobExecutor(client=client)
    run = register_run(executor, "job-1", MagicMock(), status=ClientStatus.STOPPED)

    run_monitor(executor, "job-1", client=client, resource_manager=MagicMock(), workspace="/tmp/ws", fl_ctx=MagicMock())

    assert [message[JobOutcomeMsgKey.FINAL] for message in outcome_messages(client)] == [True, True, True]
    assert run.sleeps[-2:] == [0.01, 0.02]
    assert run.released


@pytest.mark.parametrize(
    "replies, attempts",
    [
        ([ReturnCode.TIMEOUT, ReturnCode.TARGET_UNREACHABLE, ReturnCode.TIMEOUT], 3),
        ([ReturnCode.UNAUTHENTICATED], 1),
        ([ReturnCode.INVALID_REQUEST], 1),
        ([ReturnCode.TIMEOUT, None], 2),
    ],
    ids=["never-reached", "unauthenticated", "invalid-request", "client-shutdown"],
)
def test_final_outcome_gives_up_when_another_attempt_cannot_help(monkeypatch, replies, attempts):
    monkeypatch.setattr(client_executor_module, "_FINAL_OUTCOME_RETRY_WAITS", (0.01, 0.02))
    client = MagicMock(client_name="site-1")
    # Once the client shuts down, no request is sent and the caller gets no reply.
    client.send_request_before_shutdown.side_effect = [None if code is None else server_reply(code) for code in replies]
    executor = JobExecutor(client=client)
    run = register_run(executor, "job-1", MagicMock(), status=ClientStatus.STOPPED)
    fl_ctx = MagicMock()

    run_monitor(executor, "job-1", client=client, resource_manager=MagicMock(), workspace="/tmp/ws", fl_ctx=fl_ctx)

    assert client.send_request_before_shutdown.call_count == attempts
    assert run.released
    fl_ctx.get_engine.return_value.fire_event.assert_called_once_with(EventType.JOB_COMPLETED, fl_ctx)


@pytest.mark.parametrize("report_status", ["accepted", "duplicate", "invalid", "too_late", "not_expected", None])
def test_wait_child_process_retires_credentials_and_acknowledged_attempt_marker(tmp_path, report_status):
    client = MagicMock()
    client.client_name = "site-1"
    client.send_request_before_shutdown.return_value.get_header.return_value = ReturnCode.OK
    client.send_request_before_shutdown.return_value.payload = {JobOutcomeMsgKey.RESOURCE_REPORT_STATUS: report_status}
    job_executor = JobExecutor(client=client)
    job_executor._cpu_seen_job_launches.add("job-1")
    marker = tmp_path / _CPU_ATTEMPT_DIR / "job-1"
    marker.parent.mkdir()
    marker.touch()

    def check_marker_before_ack(**_):
        assert marker.exists()
        assert "job-1" in job_executor._cpu_seen_job_launches
        return client.send_request_before_shutdown.return_value

    client.send_request_before_shutdown.side_effect = check_marker_before_ack
    job_handle = MagicMock()
    job_handle.poll.return_value = JobReturnCode.SUCCESS
    register_run(job_executor, "job-1", job_handle)
    run_dir = tmp_path / "job-1"
    run_dir.mkdir()
    (run_dir / "app_site-1").mkdir()
    write_job_cert(str(run_dir), b"cert", b"key")

    run_monitor(
        job_executor, "job-1", client=client, resource_manager=MagicMock(), workspace=str(tmp_path), fl_ctx=MagicMock()
    )

    assert find_job_cert(str(run_dir)) is None
    assert (run_dir / "app_site-1").is_dir()

    acknowledged = report_status in {"accepted", "duplicate", "too_late", "not_expected"}
    assert marker.exists() is not acknowledged
    assert ("job-1" in job_executor._cpu_seen_job_launches) is not acknowledged


def test_wait_child_process_retains_job_credential_when_wait_raises(tmp_path):
    client = MagicMock()
    client.client_name = "site-1"
    job_executor = JobExecutor(client=client)
    job_handle = MagicMock()
    job_handle.wait.side_effect = lambda: (_ for _ in ()).throw(RuntimeError("launcher lost the job"))
    job_handle.poll_interval = 0.01
    register_run(job_executor, "job-1", job_handle)
    run_dir = tmp_path / "job-1"
    run_dir.mkdir()
    write_job_cert(str(run_dir), b"cert", b"key")

    resources = MagicMock()
    monitor_until_unresolved(
        job_executor,
        "job-1",
        client=client,
        allocated_resource={"gpu": 1},
        token="token",
        resource_manager=resources,
        workspace=str(tmp_path),
        fl_ctx=MagicMock(),
    )

    assert find_job_cert(str(run_dir)) is not None
    assert job_executor.get_run_processes_keys() == ["job-1"]
    resources.free_resources.assert_not_called()
    client.send_request_before_shutdown.assert_not_called()


def test_wait_child_process_without_registration_cannot_remove_credentials(tmp_path):
    client = MagicMock()
    client.client_name = "site-1"
    job_executor = JobExecutor(client=client)
    run = register_run(job_executor, "job-1", MagicMock(), client=client, workspace=str(tmp_path), fl_ctx=MagicMock())
    unregister_run(job_executor, "job-1")
    run_dir = tmp_path / "job-1"
    run_dir.mkdir()
    write_job_cert(str(run_dir), b"cert", b"key")

    run.run_monitor()

    assert find_job_cert(str(run_dir)) is not None
    client.send_request_before_shutdown.assert_not_called()


@pytest.mark.parametrize("returned", [True, False])
def test_exit_code_that_is_a_bool_is_read_as_not_known(returned):
    """Only an integer is an exit code. True equals 1, the code after which a client job may be replaced."""
    client = MagicMock()
    client.client_name = "site-1"
    client.send_request_before_shutdown.return_value.get_header.return_value = ReturnCode.OK
    job_executor = JobExecutor(client=client)
    job_handle = _exited_handle(returned)
    job_handle.can_restart.return_value = True
    register_run(job_executor, "job-1", job_handle, status=ClientStatus.STARTED)
    fl_ctx = MagicMock()

    run_monitor(
        job_executor, "job-1", client=client, resource_manager=MagicMock(), workspace="/tmp/workspace", fl_ctx=fl_ctx
    )

    payload = _outcome(client)
    assert payload[JobOutcomeMsgKey.CODE] == JobReturnCode.UNKNOWN
    assert payload[JobOutcomeMsgKey.DETAIL] == f"client job ended without a report (code {JobReturnCode.UNKNOWN})"
    assert not JobExecutor._may_be_replaced(None, payload[JobOutcomeMsgKey.CODE])


@pytest.mark.parametrize(
    ("return_code", "process_status", "abort_requested", "ended"),
    [
        (JobReturnCode.SUCCESS, ClientStatus.STARTING, False, CRASHED),
        (JobReturnCode.UNKNOWN, ClientStatus.STARTING, False, CRASHED),
        (JobReturnCode.UNKNOWN, ClientStatus.STARTED, False, CRASHED),
        (JobReturnCode.EXECUTION_ERROR, ClientStatus.STARTING, False, CRASHED),
        (JobReturnCode.EXECUTION_ERROR, ClientStatus.STARTED, False, CRASHED),
        (JobReturnCode.EXECUTION_ERROR, ClientStatus.STOPPED, False, COMPLETED),
        (JobReturnCode.EXECUTION_ERROR, ClientStatus.STARTING, True, STOPPED_BY_SERVER),
        (JobReturnCode.EXECUTION_ERROR, ClientStatus.STARTED, True, STOPPED_BY_SERVER),
        (JobReturnCode.SUCCESS, ClientStatus.STOPPED, True, COMPLETED),
        (JobReturnCode.ABORTED, ClientStatus.STARTED, False, INFRA_LOST),
    ],
)
def test_wait_child_process_reports_how_the_run_ended(return_code, process_status, abort_requested, ended):
    """The report of the client job, else the stop, else the class of the code its handle ended with."""
    client = MagicMock()
    client.client_name = "site-1"
    client.send_request_before_shutdown.return_value.get_header.return_value = ReturnCode.OK
    job_executor = JobExecutor(client=client)

    job_handle = _exited_handle(return_code)
    register_run(job_executor, "job-1", job_handle, status=process_status, stop_requested=abort_requested)

    engine = MagicMock()
    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value = engine

    run_monitor(
        job_executor,
        "job-1",
        client=client,
        resource_manager=MagicMock(),
        workspace="/tmp/workspace",
        fl_ctx=fl_ctx,
    )

    client.send_request_before_shutdown.assert_called_once()
    assert _ended(client) == ended
    assert not is_registered(job_executor, "job-1")
    engine.fire_event.assert_called_once_with(EventType.JOB_COMPLETED, fl_ctx)


def test_wait_child_process_assembles_only_the_child_handoff():
    client = MagicMock()
    client.client_name = "site-1"
    client.send_request_before_shutdown.return_value.get_header.return_value = ReturnCode.OK
    job_executor = JobExecutor(client=client)

    register_run(job_executor, "job-1", _exited_handle(), status=ClientStatus.STARTED)
    engine = MagicMock()
    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value = engine
    captured = {}

    def assemble_report(**kwargs):
        captured.update(kwargs)
        return {}

    with patch(
        "nvflare.private.fed.client.client_executor.assemble_participant_summary",
        side_effect=assemble_report,
    ):
        run_monitor(
            job_executor,
            "job-1",
            client=client,
            resource_manager=MagicMock(),
            workspace="/tmp/workspace",
            fl_ctx=fl_ctx,
        )

    assert "parent_f3" not in captured
    assert not hasattr(job_executor, "f3_counters")


def test_wait_child_process_cleans_up_when_terminal_outcome_report_fails():
    order = []
    client = MagicMock()
    client.client_name = "site-1"

    def fail_request(**_kwargs):
        order.append("send")
        raise RuntimeError("network unavailable")

    client.send_request_before_shutdown.side_effect = fail_request
    job_executor = JobExecutor(client=client)

    register_run(job_executor, "job-1", _exited_handle())
    resource_manager = MagicMock()
    resource_manager.free_resources.side_effect = lambda **_kwargs: order.append("free")

    engine = MagicMock()
    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value = engine

    def retire_while_fenced(cell, job_id):
        assert cell is client.cell
        assert job_id in job_executor._deleting_runs
        order.append("retire")

    with patch(
        "nvflare.private.fed.client.client_executor.retire_job_traffic",
        side_effect=retire_while_fenced,
    ):
        run_monitor(
            job_executor,
            "job-1",
            client=client,
            allocated_resource={"gpu": [0]},
            token="token-1",
            resource_manager=resource_manager,
            workspace="/tmp/workspace",
            fl_ctx=fl_ctx,
        )

    assert order == ["free", "send", "retire"]
    resource_manager.free_resources.assert_called_once()
    client.send_request_before_shutdown.assert_called_once()
    assert not is_registered(job_executor, "job-1")
    engine.fire_event.assert_called_once_with(EventType.JOB_COMPLETED, fl_ctx)


@pytest.mark.parametrize("return_code", [JobReturnCode.SUCCESS, JobReturnCode.ABORTED, ProcessExitCode.EXCEPTION])
@pytest.mark.parametrize("release_fails", [False, True])
def test_wait_child_process_releases_before_handoff_and_terminal_request(return_code, release_fails, caplog):
    order = []
    client = MagicMock()
    client.client_name = "site-1"
    client.send_request_before_shutdown.side_effect = lambda **_kwargs: order.append("send")
    job_executor = JobExecutor(client=client)
    job_handle = _exited_handle(return_code)
    job_handle.wait.side_effect = lambda: order.append("wait")
    register_run(job_executor, "job-1", job_handle)
    resource_manager = MagicMock()

    def release_resources(**_kwargs):
        order.append("free")
        if release_fails:
            raise RuntimeError("release failed")

    resource_manager.free_resources.side_effect = release_resources
    fl_ctx = MagicMock()

    def retire_while_fenced(cell, job_id):
        assert cell is client.cell
        assert job_id in job_executor._deleting_runs
        order.append("retire")

    with (
        patch(
            "nvflare.private.fed.client.client_executor._build_participant_resource_report",
            side_effect=lambda **_kwargs: order.append("handoff") or b"{}",
        ),
        patch(
            "nvflare.private.fed.client.client_executor.retire_job_traffic",
            side_effect=retire_while_fenced,
        ),
    ):
        run_monitor(
            job_executor,
            "job-1",
            client=client,
            allocated_resource={"gpu": [0]},
            token="token-1",
            resource_manager=resource_manager,
            workspace="/tmp/workspace",
            fl_ctx=fl_ctx,
        )

    assert order == ["wait", "free", "handoff", "send", "retire"]
    resource_manager.free_resources.assert_called_once_with(
        resources={"gpu": [0]}, token="token-1", fl_ctx=client.engine.new_context.return_value
    )
    payload = client.send_request_before_shutdown.call_args.kwargs["request"].payload
    assert payload[JobOutcomeMsgKey.FINAL] is True
    assert payload[JobOutcomeMsgKey.RESOURCE_REPORT] == {JobOutcomeMsgKey.PARTICIPANT_SUMMARY: b"{}"}
    assert ("admission release failed" in caplog.text) is release_fails
    assert not is_registered(job_executor, "job-1")
    fl_ctx.get_engine.return_value.fire_event.assert_called_once_with(EventType.JOB_COMPLETED, fl_ctx)


def test_wait_child_process_still_reports_outcome_when_resource_report_fails():
    client = MagicMock()
    client.client_name = "site-1"
    client.send_request_before_shutdown.return_value.get_header.return_value = ReturnCode.OK
    job_executor = JobExecutor(client=client)
    register_run(job_executor, "job-1", _exited_handle(), status=ClientStatus.STOPPED)
    fl_ctx = MagicMock()

    with patch(
        "nvflare.private.fed.client.client_executor._build_participant_resource_report",
        side_effect=RuntimeError("bad handoff"),
    ):
        run_monitor(
            job_executor,
            "job-1",
            client=client,
            resource_manager=MagicMock(),
            workspace="/tmp/workspace",
            fl_ctx=fl_ctx,
        )

    client.send_request_before_shutdown.assert_called_once()
    payload = client.send_request_before_shutdown.call_args.kwargs["request"].payload
    assert _ended(client) == COMPLETED
    assert JobOutcomeMsgKey.RESOURCE_REPORT not in payload
    assert not is_registered(job_executor, "job-1")


def test_wait_child_process_skips_terminal_outcome_after_client_communication_stops():
    client = MagicMock()
    client.client_name = "site-1"
    client.send_request_before_shutdown.return_value = None
    job_executor = JobExecutor(client=client)
    register_run(job_executor, "job-1", _exited_handle())

    engine = MagicMock()
    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value = engine

    run_monitor(
        job_executor,
        "job-1",
        client=client,
        resource_manager=MagicMock(),
        workspace="/tmp/workspace",
        fl_ctx=fl_ctx,
    )

    client.send_request_before_shutdown.assert_called_once()
    assert not is_registered(job_executor, "job-1")
    engine.fire_event.assert_called_once_with(EventType.JOB_COMPLETED, fl_ctx)


@pytest.fixture(autouse=True)
def _isolate_module_clocks(monkeypatch):
    isolate_time(
        monkeypatch,
        "nvflare.private.fed.client.client_executor",
    )


def test_start_app_rejects_cj_budget_drift(tmp_path):
    job_meta, workspace, client, context = make_start_app_inputs(tmp_path)
    deployed = dict(job_meta, cj_resource_spec={"site-1": {"num_of_cpus": 0.5}})
    with open(workspace.get_job_meta_path("job-1"), "w") as stream:
        json.dump(deployed, stream)
    with pytest.raises(RuntimeError, match="cj_resource_spec"):
        JobExecutor(client=client).start_app(
            client, "job-1", job_meta, SimpleNamespace(workspace=str(tmp_path), set=[]), None, None, None, context
        )


def test_cj_admission_rejects_locally_resolved_resident_config(tmp_path):
    job_meta, workspace, client, context = make_start_app_inputs(tmp_path)
    job_meta["cj_resource_spec"] = {"site-1": {}}
    with open(workspace.get_job_meta_path("job-1"), "w") as stream:
        json.dump(job_meta, stream)
    config = Path(workspace.get_app_config_dir("job-1"))
    config.mkdir(parents=True)
    (config / "config_fed_client.json.default").write_text('{"execution_lifetime":"task"}')
    (config / "shadow").mkdir()
    (config / "shadow" / "config_fed_client.json").write_text('{"execution_lifetime":"job"}')
    with patch("nvflare.private.fed.client.client_executor.get_job_launcher") as choose:
        with pytest.raises(ValueError, match="resolved client execution_lifetime"):
            JobExecutor(client=client).start_app(
                client, "job-1", job_meta, SimpleNamespace(workspace=str(tmp_path), set=[]), None, None, None, context
            )
    choose.assert_not_called()


@pytest.mark.parametrize("budget", [{}, {"num_of_cpus": 0.5}, {"memory": "1Gi"}, {"num_of_gpus": 1}])
@pytest.mark.parametrize("backend", ["process", "docker", "custom", "slurm_server"])
def test_shared_admission_rejects_unsupported_task_cj_before_launch(tmp_path, budget, backend):

    job_meta, workspace, client, context = make_start_app_inputs(tmp_path)
    job_meta["cj_resource_spec"] = {"site-1": budget}
    Path(workspace.get_job_meta_path("job-1")).write_text(json.dumps(job_meta))
    config_dir = Path(workspace.get_app_config_dir("job-1"))
    config_dir.mkdir(parents=True)
    (config_dir / "config_fed_client.json").write_text('{"execution_lifetime":"task"}')
    classes = {
        "process": ClientProcessJobLauncher,
        "docker": ClientDockerJobLauncher,
        "slurm_server": ServerSlurmJobLauncher,
    }
    launcher = object.__new__(classes[backend]) if backend in classes else Mock()
    launcher.launch_job = Mock(side_effect=AssertionError("unsupported task CJ must not start"))
    # Canonical site-policy validation has its own tests. Exercise the real
    # selected-launcher check at the shared parent admission boundary here.
    from nvflare.app_opt.job_launcher.slurm.task_launcher import SlurmTaskLauncher
    from nvflare.app_opt.task_launcher.k8s_launcher import K8sTaskLauncher

    task = object.__new__(SlurmTaskLauncher if backend == "slurm_server" else K8sTaskLauncher)
    policy = TaskExecutionPolicy(task)
    with patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher):
        with patch.object(TaskExecutionPolicy, "from_workspace", return_value=policy):
            with pytest.raises(RuntimeError, match="unsupported client-job/task launcher pairing"):
                JobExecutor(client=client).start_app(
                    client,
                    "job-1",
                    job_meta,
                    SimpleNamespace(workspace=str(tmp_path), set=[]),
                    None,
                    None,
                    None,
                    context,
                )
    launcher.launch_job.assert_not_called()


def test_process_resident_compute_admission_keeps_legacy_behavior():

    context = Mock()
    context.get_identity_name.return_value = "site-1"
    with patch("nvflare.app_common.job_launcher.client_process_launcher.generate_client_command", return_value="CJ"):
        assert (
            ClientProcessJobLauncher().get_command({"resource_spec": {"@default": {"num_of_cpus": 2}}}, context) == "CJ"
        )


@pytest.mark.parametrize("gpus", [0, 1])
@pytest.mark.parametrize(
    "mode,module_name,class_name",
    [
        ("k8s", "nvflare.app_opt.job_launcher.k8s_launcher", "ClientK8sJobLauncher"),
        ("slurm", "nvflare.app_opt.job_launcher.slurm.launcher", "ClientSlurmJobLauncher"),
    ],
)
def test_shared_admission_reaches_matching_native_cj_launcher(tmp_path, mode, module_name, class_name, gpus):

    launcher = object.__new__(getattr(importlib.import_module(module_name), class_name))
    launcher.launch_job = Mock(side_effect=RuntimeError("native launch boundary reached"))
    job_meta, workspace, client, context = make_start_app_inputs(tmp_path)
    job_meta["resource_spec"] = {"site-1": {"num_of_gpus": gpus}}
    job_meta["cj_resource_spec"] = {"site-1": {}}
    Path(workspace.get_job_meta_path("job-1")).write_text(json.dumps(job_meta))
    config_dir = Path(workspace.get_app_config_dir("job-1"))
    config_dir.mkdir(parents=True)
    (config_dir / "config_fed_client.json").write_text('{"execution_lifetime":"task"}')
    from nvflare.app_opt.job_launcher.slurm.task_launcher import SlurmTaskLauncher
    from nvflare.app_opt.task_launcher.k8s_launcher import K8sTaskLauncher

    task = object.__new__(SlurmTaskLauncher if mode == "slurm" else K8sTaskLauncher)
    policy = TaskExecutionPolicy(task)
    with patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher):
        with patch.object(TaskExecutionPolicy, "from_workspace", return_value=policy) as load_policy:
            with pytest.raises(RuntimeError, match="native launch boundary reached"):
                JobExecutor(client=client).start_app(
                    client,
                    "job-1",
                    job_meta,
                    SimpleNamespace(workspace=str(tmp_path), set=[]),
                    None,
                    None,
                    None,
                    context,
                )
    load_policy.assert_called_once_with(workspace)
    launcher.launch_job.assert_called_once()


def test_shared_admission_keeps_job_site_independent_of_another_sites_task_policy(tmp_path):

    job_meta, workspace, client, context = make_start_app_inputs(tmp_path)
    job_meta["cj_resource_spec"] = {"site-2": {}}
    Path(workspace.get_job_meta_path("job-1")).write_text(json.dumps(job_meta))
    launcher = Mock()
    launcher.launch_job.side_effect = RuntimeError("resident launch boundary reached")
    with patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher):
        with patch.object(TaskExecutionPolicy, "from_workspace") as native_policy:
            with pytest.raises(RuntimeError, match="resident launch boundary reached"):
                JobExecutor(client=client).start_app(
                    client,
                    "job-1",
                    job_meta,
                    SimpleNamespace(workspace=str(tmp_path), set=[]),
                    None,
                    None,
                    None,
                    context,
                )
    native_policy.assert_not_called()
    launcher.launch_job.assert_called_once()


def test_cp_admission_uses_shared_resource_lifetime_classifier(tmp_path):
    job_meta, workspace, client, context = make_start_app_inputs(tmp_path)
    job_meta["cj_resource_spec"] = {"site-1": {}}
    with open(workspace.get_job_meta_path("job-1"), "w") as stream:
        json.dump(job_meta, stream)
    config = Path(workspace.get_app_config_dir("job-1"))
    config.mkdir(parents=True)
    (config / "config_fed_client.json").write_text('{"execution_lifetime":"task"}')
    with patch(
        "nvflare.private.fed.client.client_executor.get_client_execution_lifetime", return_value="job"
    ) as classify:
        with pytest.raises(ValueError, match="resolved client execution_lifetime"):
            JobExecutor(client=client).start_app(
                client, "job-1", job_meta, SimpleNamespace(workspace=str(tmp_path), set=[]), None, None, None, context
            )
    classify.assert_called_once_with({"execution_lifetime": "task"})


def test_cj_admission_uses_shared_resource_lifetime_classifier(tmp_path):

    job_meta, workspace, _, _ = make_start_app_inputs(tmp_path)
    job_meta["cj_resource_spec"] = {"site-1": {}}
    with open(workspace.get_job_meta_path("job-1"), "w") as stream:
        json.dump(job_meta, stream)
    config = Path(workspace.get_app_config_dir("job-1"))
    config.mkdir(parents=True)
    (config / "config_fed_client.json").write_text('{"format_version":3,"execution_lifetime":"task","executors":[]}')
    args = SimpleNamespace(
        workspace=str(tmp_path),
        job_id="job-1",
        client_name="site-1",
        client_config="config/config_fed_client.json",
        set=[],
        sp_scheme="grpc",
        sp_target="server:8002",
    )
    with (
        patch(
            "nvflare.private.fed.client.client_app_runner.get_client_execution_lifetime", return_value="job"
        ) as classify,
        patch.object(ClientJsonConfigurator, "configure") as build,
    ):
        with pytest.raises(ValueError, match="resolved client execution_lifetime"):
            ClientAppRunner().create_client_runner(workspace.get_app_dir("job-1"), args, "config", MagicMock(), False)
    classify.assert_called_once()
    assert classify.call_args.args[0]["execution_lifetime"] == "task"
    build.assert_not_called()


@pytest.mark.parametrize("abort_before_publish", [False, True])
def test_recovery_launch_keeps_early_handle_abort_support(tmp_path, abort_before_publish):
    def on_launch(executor, index, handle, ctx):
        if index != 1:
            return
        if abort_before_publish:
            executor.stop_job("job-1", STOP_REASON)
            handle.terminate.assert_not_called()
        publish_job_handle(handle, ctx)
        if not abort_before_publish:
            executor.stop_job("job-1", STOP_REASON)
        # Cleanup must happen while the replacement launcher still waits for
        # scheduling, rather than only after returning its job handle.
        wait_for(lambda: handle.terminate.call_count == 1)

    launcher, _, handles = _run_recovery(tmp_path, [(True, 104), (False, 0)], on_launch=on_launch)
    assert launcher.launch_job.call_count == 2
    handles[1].terminate.assert_called_once()


@pytest.mark.parametrize("replacement", ["report", "missing", "failed-launch"])
def test_recovery_never_substitutes_stale_report_when_retirement_fails(tmp_path, replacement):
    def publish(executor, index, handle):
        if index == 1 and replacement != "report":
            return
        run = run_record(executor, "job-1")
        unavailable = {"status": "unavailable"}
        write_terminal_handoff(
            tmp_path / "job-1",
            {
                "duration_seconds": 10,
                "resource_capacity": unavailable,
                "resource_time": unavailable,
                "resource_utilization": {
                    "cpu_consumed": {"cpu_seconds": index + 2},
                    "message_traffic": unavailable,
                },
                "issues": [
                    {"metric": metric, "code": "observation_incomplete"}
                    for metric in (
                        "resource_capacity",
                        "resource_time",
                        "message_traffic",
                    )
                ],
            },
            launch_generation=run.launch_id,
        )
        if index == 0 and replacement == "failed-launch":
            run.launcher.launch_job.side_effect = RuntimeError("launch failed")

    with patch("nvflare.private.fed.client.client_executor.remove_terminal_handoff", side_effect=OSError("denied")):
        _, client, _ = _run_recovery(tmp_path, [(True, 104), (True, 0, COMPLETED)], on_wait=publish)

    payload = client.send_request_before_shutdown.call_args.kwargs["request"].payload
    report = json.loads(payload[JobOutcomeMsgKey.RESOURCE_REPORT][JobOutcomeMsgKey.PARTICIPANT_SUMMARY])
    cpu = report["resource_utilization"]["cpu_consumed"]
    if replacement == "report":
        assert cpu == {"cpu_seconds": 3, "status": "partial"}
        assert report["duration_seconds"] == 10
        assert {"metric": "cpu_consumed", "code": "observation_incomplete"} in report["issues"]
    else:
        assert cpu == {"status": "unavailable"}
        assert "duration_seconds" not in report
    assert _ended(client) == (LAUNCH_FAILED if replacement == "failed-launch" else COMPLETED)


def test_stop_during_restart_check_keeps_the_resource_handoff_for_the_report(tmp_path):
    unavailable = {"status": "unavailable"}

    def publish(executor, index, handle):
        write_terminal_handoff(
            tmp_path / "job-1",
            {
                "duration_seconds": 10,
                "resource_capacity": unavailable,
                "resource_time": unavailable,
                "resource_utilization": {"cpu_consumed": {"cpu_seconds": 12.5}, "message_traffic": unavailable},
                "issues": [
                    {"metric": metric, "code": "observation_incomplete"}
                    for metric in ("resource_capacity", "resource_time", "message_traffic")
                ],
            },
            launch_generation=run_record(executor, "job-1").launch_id,
        )

    def stop_from_restart_check(executor, index, handle, ctx):
        def can_restart():
            executor.stop_job("job-1", STOP_REASON)
            return True

        handle.can_restart.side_effect = can_restart

    launcher, client, handles = _run_recovery(
        tmp_path, [(True, 104)], on_wait=publish, on_launch=stop_from_restart_check
    )

    assert launcher.launch_job.call_count == 1
    handles[0].can_restart.assert_called_once()
    report = json.loads(_outcome(client)[JobOutcomeMsgKey.RESOURCE_REPORT][JobOutcomeMsgKey.PARTICIPANT_SUMMARY])
    assert report["resource_utilization"]["cpu_consumed"] == {"cpu_seconds": 12.5}
    assert report["duration_seconds"] == 10


@pytest.mark.parametrize("status", [None, "partial", "unavailable"])
def test_client_relaunch_preserves_values_and_marks_only_usable_measurements_partial(tmp_path, status):
    run_dir = tmp_path / (WorkspaceConstants.WORKSPACE_PREFIX + "job-1")
    handoff = _participant_summary()
    measurements = {
        "resource_capacity": handoff["resource_capacity"],
        "resource_time": handoff["resource_time"],
        **handoff["resource_utilization"],
    }
    for metric, value in measurements.items():
        if status == "unavailable":
            value.clear()
        if status:
            value["status"] = status
            handoff["issues"].append({"metric": metric, "code": "attribution_incomplete"})
    write_terminal_handoff(run_dir, handoff, launch_generation="test-launch")
    report = json.loads(
        _build_participant_resource_report(
            job_id="job-1",
            participant_name="site-1",
            workspace=str(tmp_path),
            logger=MagicMock(),
            prior_attempt_incomplete=True,
            expected_generation="test-launch",
        )
    )
    actual = {
        "resource_capacity": report["resource_capacity"],
        "resource_time": report["resource_time"],
        **report["resource_utilization"],
    }
    for metric, value in measurements.items():
        assert actual[metric] == {**value, "status": "unavailable" if status == "unavailable" else "partial"}
        codes = [issue["code"] for issue in report["issues"] if issue["metric"] == metric]
        expected = (["attribution_incomplete"] if status else []) + (
            [] if status == "unavailable" else ["observation_incomplete"]
        )
        assert codes == expected
    assert report["duration_seconds"] == handoff["duration_seconds"]
    assert not terminal_handoff_path(run_dir, launch_generation="test-launch").exists()


def _start_job(executor, client, meta, tmp_path, ctx, resources=None):
    executor.start_app(
        client, "job-1", meta, SimpleNamespace(workspace=str(tmp_path), set=[]), {"gpu": 1}, "token", resources, ctx
    )


@pytest.mark.parametrize("replacement", [False, True], ids=["initial", "replacement"])
@pytest.mark.parametrize("failure", ["terminate", "wait", "query"])
def test_launch_errors_retain_cleanup_owner_and_credentials(tmp_path, replacement, failure):
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    executor = JobExecutor(client)
    resources = MagicMock()
    launcher = MagicMock()
    accepted = MagicMock(spec=JobHandleSpec)
    accepted.poll.return_value = JobReturnCode.UNKNOWN
    getattr(accepted, failure if failure != "query" else "poll").side_effect = RuntimeError(f"{failure} unavailable")
    if failure == "terminate":
        accepted.wait.side_effect = RuntimeError("observation unavailable")
    run_dir = tmp_path / "job-1"
    write_job_cert(str(run_dir), b"cert", b"key")
    old = MagicMock(spec=JobHandleSpec)
    old.poll.return_value = ProcessExitCode.INFRASTRUCTURE_ERROR
    old.can_restart.return_value = True
    calls = []
    unresolved = threading.Event()

    def launch(_meta, context):
        calls.append(True)
        if replacement and len(calls) == 1:
            return old
        publish_job_handle(accepted, context)
        if failure != "query":
            raise RuntimeError("startup reply lost")
        return accepted

    launcher.launch_job.side_effect = launch
    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        on_retention(executor, after=lambda _job_id: unresolved.set()),
    ):
        _start_job(executor, client, meta, tmp_path, ctx, resources)
        assert unresolved.wait(10)

    assert executor.get_run_processes_keys() == ["job-1"]
    assert run_record(executor, "job-1").unresolved == ("observation" if failure == "query" else "cleanup")
    assert find_job_cert(str(run_dir)) is not None
    resources.free_resources.assert_not_called()
    assert not _final_messages(client)
    assert len(calls) == (2 if replacement else 1)
    if failure != "query":
        accepted.terminate.assert_called_once()
        assert accepted.wait.call_count >= 1  # Cancellation failure cannot skip observation.


@pytest.mark.parametrize("replacement", [False, True], ids=["initial", "replacement"])
@pytest.mark.parametrize("failure", ["raise", "none", "event", "stop-before-publication"])
def test_failed_launch_observes_published_handle_even_when_cancel_fails(tmp_path, replacement, failure):
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    executor = JobExecutor(client)
    launcher = MagicMock()
    resources = MagicMock()
    accepted = MagicMock(spec=JobHandleSpec)
    accepted.terminate.side_effect = RuntimeError("cancellation unavailable")
    accepted.wait.side_effect = RuntimeError("observation unavailable")
    old = MagicMock(spec=JobHandleSpec)
    old.poll.return_value = ProcessExitCode.INFRASTRUCTURE_ERROR
    old.can_restart.return_value = True
    write_job_cert(str(tmp_path / "job-1"), b"cert", b"key")
    calls = []
    callback_errors = []
    unresolved = threading.Event()

    def launch(_meta, context):
        calls.append(True)
        if replacement and len(calls) == 1:
            return old
        if failure == "stop-before-publication":
            executor.stop_job("job-1", STOP_REASON)
        # Callback errors can trigger a launcher's own blocking cleanup, so the
        # publication itself must never raise for a failed kill.
        try:
            publish_job_handle(accepted, context)
        except BaseException as e:
            callback_errors.append(e)
            raise
        if failure == "raise":
            raise RuntimeError("startup reply lost")
        if failure == "none":
            return None
        return accepted

    def event(event_type, context):
        if failure == "event" and event_type == EventType.AFTER_JOB_LAUNCH and len(calls) == (2 if replacement else 1):
            raise RuntimeError("event failed")

    ctx.get_engine().fire_event.side_effect = event
    launcher.launch_job.side_effect = launch
    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        on_retention(executor, after=lambda _job_id: unresolved.set()),
    ):
        _start_job(executor, client, meta, tmp_path, ctx, resources)
        assert unresolved.wait(10)
    assert callback_errors == []
    run = run_record(executor, "job-1")
    assert run.handle is accepted
    assert run.admission == ({"gpu": 1}, "token", resources)
    assert run.unresolved == "cleanup"
    assert run.cancel.done.wait(10)
    waits = accepted.wait.call_count

    executor.stop_job("job-1", STOP_REASON)  # Retries the finished kill and the failed observation.

    wait_for(lambda: accepted.terminate.call_count == 2)
    wait_for(lambda: accepted.wait.call_count == waits + 1)
    assert ctx.get_prop(FLContextKey.JOB_HANDLE_CALLBACK) is None
    assert find_job_cert(str(tmp_path / "job-1")) is not None
    resources.free_resources.assert_not_called()
    assert not _final_messages(client)
    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        pytest.raises(RuntimeError, match="still registered"),
    ):
        executor.start_app(
            client,
            "job-1",
            meta,
            SimpleNamespace(workspace=str(tmp_path), set=[]),
            {"gpu": 1},
            "new-token",
            resources,
            ctx,
        )
    assert len(calls) == (2 if replacement else 1)


@pytest.mark.parametrize("blocked", ["terminate", "wait", "stop-before-publication"])
def test_blocked_launcher_call_blocks_neither_the_start_nor_a_stop(tmp_path, clock, blocked):
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    client.cell.get_fqcn.return_value = "site-1"
    executor = JobExecutor(client)
    limit = executor.job_launch_cleanup_timeout = 7.0  # Before a kill that had no effect is retried.
    accepted = MagicMock(spec=JobHandleSpec)
    accepted.poll.return_value = JobReturnCode.ABORTED
    entered = threading.Event()
    observed = threading.Event()
    release = threading.Event()

    def block():
        entered.set()
        release.wait()

    accepted.terminate.side_effect = block if blocked != "wait" else None

    def observe():
        observed.set()
        if blocked == "wait":
            block()

    accepted.wait.side_effect = observe
    launcher = MagicMock()

    def launch(_meta, context):
        if blocked == "stop-before-publication":
            executor.stop_job("job-1", STOP_REASON)
        publish_job_handle(accepted, context)
        if blocked == "stop-before-publication":
            return accepted
        raise RuntimeError("startup reply lost")

    launcher.launch_job.side_effect = launch
    terminates = 2 if blocked == "wait" else 1

    # Local fake callbacks are unit boundaries. ThreadGroup releases every gate before it joins.
    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        ThreadGroup(release) as threads,
    ):
        starter = threads.start(_start_job, executor, client, meta, tmp_path, ctx, MagicMock())
        assert entered.wait(10)
        assert observed.wait(10)  # A stuck kill cannot suppress observation.
        join_thread(starter)  # The start returned with the launcher call still gated.
        assert executor.get_run_processes_keys() == ["job-1"]
        run = run_record(executor, "job-1")
        run.wait_until_sleeping_for(limit)
        assert executor.check_status("job-1") == "starting"

        clock.advance(limit)
        run.wake_monitor()
        wait_for(lambda: run.unresolved == "cleanup")  # The kill is unconfirmed, whether it hangs or had no effect.
        assert executor.check_status("job-1") == "cleanup pending (age 0s)"

        stopper = threads.start(executor.stop_job, "job-1", STOP_REASON)
        join_thread(stopper)
        wait_for(lambda: accepted.terminate.call_count == terminates)
        assert accepted.wait.call_count == 1
        assert not release.is_set()

        release.set()
        join_thread(run.monitor)
    assert accepted.terminate.call_count == terminates
    assert accepted.wait.call_count == 1
    assert executor.get_run_processes_keys() == []  # Late evidence now completes cleanup.
    assert executor._deleting_runs == set()


def test_failed_launch_with_a_confirmed_exit_is_released_and_reported(tmp_path):
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    executor = JobExecutor(client)
    accepted = MagicMock(spec=JobHandleSpec)
    accepted.poll.return_value = JobReturnCode.SUCCESS
    accepted.terminate.side_effect = RuntimeError("cancel unavailable")
    launcher = MagicMock()
    runs = []

    def launch(_meta, context):
        runs.append(run_record(executor, "job-1"))
        publish_job_handle(accepted, context)
        raise ValueError("startup failure")

    launcher.launch_job.side_effect = launch
    with patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher):
        _start_job(executor, client, meta, tmp_path, ctx)
        join_thread(runs[0].monitor)

    accepted.wait.assert_called_once()
    assert executor.get_run_processes_keys() == []
    assert _ended(client) == LAUNCH_FAILED
    assert runs[0].stop.text == "ValueError: startup failure"


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
def test_launch_cleanup_wait_must_be_finite_and_positive(value):
    def setting(*, name, **kwargs):
        return value if name == "job_launch_cleanup_timeout" else kwargs["default"]

    with (
        patch("nvflare.private.fed.client.client_executor.ConfigService.get_float_var", side_effect=setting),
        pytest.raises(ValueError, match="finite and positive"),
    ):
        JobExecutor(MagicMock())


def test_client_job_end_timeout_is_a_site_setting():
    requested = {}

    def setting(*, name, conf, default):
        requested[name] = (conf, default)
        return 45.0 if name == ConfigVarName.CLIENT_JOB_END_TIMEOUT else default

    with patch("nvflare.private.fed.client.client_executor.ConfigService.get_float_var", side_effect=setting):
        executor = JobExecutor(MagicMock())

    assert executor.end_grace == 45.0
    assert requested["client_job_end_timeout"] == (["start_config", "resources_config"], 300.0)


@pytest.mark.parametrize("value", [-1, float("inf"), float("nan")])
def test_client_job_end_timeout_must_be_finite_and_nonnegative(value):
    def setting(*, name, **kwargs):
        return value if name == ConfigVarName.CLIENT_JOB_END_TIMEOUT else kwargs["default"]

    with (
        patch("nvflare.private.fed.client.client_executor.ConfigService.get_float_var", side_effect=setting),
        pytest.raises(ValueError, match="client_job_end_timeout must be finite and nonnegative"),
    ):
        JobExecutor(MagicMock())


@pytest.mark.parametrize("failed_call", ["terminate", "wait"])
def test_launcher_call_that_cannot_start_is_retried_before_release(tmp_path, failed_call):
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    executor = JobExecutor(client)
    if failed_call == "wait":
        # Only the retry of the observation confirms the exit. After a failed terminate the observation that
        # starts at once does, and the executor's own interval keeps a retry of the kill from coming first.
        executor.job_cleanup_poll_interval = 0.01
    resources = MagicMock()
    accepted = MagicMock(spec=JobHandleSpec)
    accepted.poll.return_value = JobReturnCode.ABORTED
    observed_at_release = []
    resources.free_resources.side_effect = lambda **_: observed_at_release.append(accepted.wait.call_count)
    launcher = MagicMock()
    runs = []
    call_threads = []

    def launch(_meta, context):
        runs.append(run_record(executor, "job-1"))
        publish_job_handle(accepted, context)
        raise ValueError("startup failure")

    def start(thread):
        if not is_monitor_thread(thread):
            call_threads.append(thread)
            # The kill is started first, the observation second.
            if len(call_threads) == (1 if failed_call == "terminate" else 2):
                raise RuntimeError("cannot start a thread")
        _start_thread(thread)

    launcher.launch_job.side_effect = launch
    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        patch.object(threading.Thread, "start", start),
    ):
        _start_job(executor, client, meta, tmp_path, ctx, resources)
        join_thread(runs[0].monitor)

    assert observed_at_release == [1]  # Released once, and only after an observation confirmed the exit.
    assert executor.get_run_processes_keys() == []
    if failed_call == "terminate":
        accepted.terminate.assert_not_called()  # The runtime had exited before the retry was due.
        assert len(call_threads) == 2
    else:
        assert accepted.terminate.call_count >= 1
        assert len(call_threads) >= 3


def test_stop_after_an_observation_error_still_tells_kills_and_observes(tmp_path, clock):
    _, _, client, ctx = make_start_app_inputs(tmp_path)
    client.cell.get_fqcn.return_value = "site-1"
    executor = JobExecutor(client)
    accepted = MagicMock(spec=JobHandleSpec)
    accepted.wait.side_effect = RuntimeError("query unavailable")
    accepted.terminate.side_effect = RuntimeError("cancel unavailable")
    resources = MagicMock()
    run = register_run(
        executor,
        "job-1",
        accepted,
        status=ClientStatus.STARTED,
        client=client,
        allocated_resource={"gpu": 1},
        token="token",
        resource_manager=resources,
        workspace=str(tmp_path),
        fl_ctx=ctx,
    )
    write_job_cert(str(tmp_path / "job-1"), b"cert", b"key")
    run.start_monitor()
    wait_for(lambda: run.unresolved == "observation")
    assert executor.check_status("job-1") == "observation pending (age 0s)"
    assert reported_status(executor, "job-1") == ClientStatus.STARTED
    accepted.terminate.assert_not_called()

    executor.stop_job("job-1", STOP_REASON)

    assert client.cell.fire_and_forget.call_args.kwargs["topic"] == AdminCommandNames.ABORT
    wait_for(lambda: accepted.wait.call_count == 2)  # The stop retried the failed observation.
    run.wait_until_sleeping_for(executor.stop_grace)
    accepted.terminate.assert_not_called()  # A checked-in client job keeps its grace period.

    clock.advance(executor.stop_grace)
    run.wake_monitor()
    wait_for(lambda: accepted.terminate.call_count == 1)
    assert executor.check_status("job-1") == f"cleanup pending (age {executor.stop_grace:.0f}s)"

    waits = accepted.wait.call_count
    executor.stop_job("job-1", STOP_REASON)  # A repeated request retries a kill and an observation that failed.
    wait_for(lambda: accepted.terminate.call_count == 2)
    wait_for(lambda: accepted.wait.call_count > waits)
    assert run_record(executor, "job-1") == run
    assert find_job_cert(str(tmp_path / "job-1")) is not None
    resources.free_resources.assert_not_called()


def test_blocked_terminate_after_exit_is_marked_unresolved(tmp_path, clock, caplog):
    release = threading.Event()

    def exit_then_hang(runtime, _attempt):
        runtime.exit()
        release.wait()

    executor, client, runs, runtimes = _stoppable_job(
        tmp_path, status=ClientStatus.STARTING, on_terminate=exit_then_hang
    )
    run, runtime = runs["job-1"], runtimes["job-1"]
    executor.job_launch_cleanup_timeout = 7.0
    with ThreadGroup(release):
        run.start_monitor()
        run.wait_until_sleeping_for(None)

        executor.stop_job("job-1", STOP_REASON)

        wait_for(lambda: run.observation.ok)  # The runtime is gone; its terminate call has not returned.
        run.wait_until_sleeping_for(executor.job_launch_cleanup_timeout)
        assert executor.check_status("job-1") == "starting"

        clock.advance(executor.job_launch_cleanup_timeout)
        run.wake_monitor()
        run.wait_until_sleeping_for(None)  # Only the end of the terminate call wakes the monitor now.
        assert executor.check_status("job-1") == "cleanup pending (age 0s)"
        assert executor.get_run_processes_keys() == ["job-1"]
        client.send_request_before_shutdown.assert_not_called()

        # Repeated stop requests reuse the terminate that is still running, silently.
        caplog.clear()
        for _ in range(3):
            assert executor.stop_job("job-1", "job is not running on the server")
        assert runtime.terminate_count == runtime.wait_count == 1
        client.cell.fire_and_forget.assert_not_called()
        assert not caplog.records

        release.set()
        join_thread(run.monitor)
    assert run.released
    assert _ended(client) == STOPPED_BY_SERVER


@pytest.mark.parametrize("raises", [False, True], ids=["ineffective", "error"])
def test_ineffective_terminate_is_retried_without_new_stop(tmp_path, clock, raises):
    def terminate(runtime, attempt):
        if attempt == 1:
            if raises:
                raise RuntimeError("transient stop failure")
            return  # A backend can return without having stopped its runtime.
        runtime.exit()

    executor, client, runs, runtimes = _stoppable_job(tmp_path, status=ClientStatus.STARTING, on_terminate=terminate)
    run, runtime = runs["job-1"], runtimes["job-1"]
    interval, limit = executor.job_cleanup_poll_interval, 7.0
    executor.job_launch_cleanup_timeout = limit
    with ThreadGroup(runtime.exited):
        run.start_monitor()
        run.wait_until_sleeping_for(None)

        executor.stop_job("job-1", STOP_REASON)

        wait_for(lambda: run.cancel.done.is_set())
        run.wait_until_sleeping_for(limit)
        assert runtime.terminate_count == 1
        assert executor.check_status("job-1") == "starting"

        clock.advance(limit)
        run.wake_monitor()
        run.wait_until_sleeping_for(interval - limit)
        assert executor.check_status("job-1") == "cleanup pending (age 0s)"
        assert run.unresolved == "cleanup"
        assert runtime.terminate_count == 1

        clock.advance(interval - limit)
        run.wake_monitor()
        join_thread(run.monitor)

    assert runtime.terminate_count == 2
    assert run.released
    client.cell.fire_and_forget.assert_not_called()
    assert _ended(client) == STOPPED_BY_SERVER


class _PolicyTime:
    """Lets the policy clock of one run pass as real time does: its monitor wakes at the deadlines it sleeps for.

    For a run whose terminate calls return at once, and only while the test sends the run no other event.
    """

    def __init__(self, run, clock):
        self._run = run
        self._clock = clock
        self._deadline = None  # of the sleep the monitor is in; None until the monitor is seen at rest

    def _rest(self):
        """Wait until the monitor sleeps with the latest terminate call seen, and keep the deadline of that sleep."""
        self._run.wait_until_idle()
        join_thread(self._run.cancel.thread)
        timeout = self._run.wait_until_idle()
        assert timeout is None or timeout > 0
        self._deadline = float("inf") if timeout is None else self._clock.monotonic() + timeout

    def elapse(self, seconds):
        until = self._clock.monotonic() + seconds
        while True:
            if self._deadline is None:
                self._rest()
            now = self._clock.monotonic()
            if self._deadline > until:
                self._clock.advance(until - now)
                return
            self._clock.advance(self._deadline - now)
            self._deadline = None
            self._run.wake_monitor()


@pytest.mark.parametrize("raises", [False, True], ids=["returns", "raises"])
@pytest.mark.parametrize(
    "interval, limit",
    [(10.0, 10.0), (10.0, 4.0), (4.0, 10.0)],
    ids=["limit-is-the-interval", "limit-before-the-first-retry", "limit-after-two-retries"],
)
def test_terminate_without_effect_is_shown_as_cleanup_pending(tmp_path, clock, caplog, raises, interval, limit):
    def terminate(_runtime, _attempt):
        if raises:
            raise RuntimeError("backend refused")

    executor, client, runs, runtimes = _stoppable_job(tmp_path, status=ClientStatus.STARTING, on_terminate=terminate)
    run, runtime = runs["job-1"], runtimes["job-1"]
    executor.job_cleanup_poll_interval = interval
    executor.job_launch_cleanup_timeout = limit
    policy_time = _PolicyTime(run, clock)
    with ThreadGroup(runtime.exited):
        run.start_monitor()
        run.wait_until_sleeping_for(None)

        executor.stop_job("job-1", STOP_REASON)  # Kills at once: the client job has not checked in.

        policy_time.elapse(limit - 1)
        assert executor.check_status("job-1") == "starting"
        assert run.unresolved is None

        policy_time.elapse(1)
        assert executor.check_status("job-1") == "cleanup pending (age 0s)"
        assert run.unresolved == "cleanup"
        terminates = runtime.terminate_count

        policy_time.elapse(2 * interval)
        assert executor.check_status("job-1") == f"cleanup pending (age {2 * interval:.0f}s)"
        assert runtime.terminate_count == terminates + 2  # The kill is still retried once per interval.
        assert executor.get_run_processes_keys() == ["job-1"]
        client.send_request_before_shutdown.assert_not_called()
        critical = [record.getMessage() for record in caplog.records if record.levelname == "CRITICAL"]
        assert len(critical) == 1 and "job job-1: cleanup unconfirmed" in critical[0]

        runtime.exit()
        join_thread(run.monitor)
    assert run.released
    assert _ended(client) == STOPPED_BY_SERVER


def test_supervise_does_not_spin(tmp_path, clock):
    """An exit whose result cannot be read is retried once per interval, also with a stop whose deadline passed."""
    executor, client, runs, runtimes = _stoppable_job(tmp_path, status=ClientStatus.STARTING)
    run, runtime = runs["job-1"], runtimes["job-1"]
    interval = executor.job_cleanup_poll_interval
    queries = []

    def query():
        queries.append(clock.monotonic())
        if len(queries) <= 2:
            raise RuntimeError("backend unavailable")
        return JobReturnCode.ABORTED

    executor.stop_job("job-1", STOP_REASON)
    wait_for(lambda: runtime.exited.is_set() and run.cancel.done.is_set())
    started = clock.monotonic()
    runtime.poll = query
    run.start_monitor()
    for attempt in (1, 2):
        wait_for(lambda: len(queries) == attempt)
        run.wait_until_sleeping_for(interval)
        # A wake-up that changes nothing sends the monitor back to sleep for the rest of the interval.
        clock.advance(4)
        run.wake_monitor()
        run.wait_until_sleeping_for(interval - 4)
        assert len(queries) == attempt
        clock.advance(interval - 4)
        run.wake_monitor()
    join_thread(run.monitor)

    assert queries == [started, started + interval, started + 2 * interval]
    assert all(timeout is None or timeout > 0 for timeout in run.sleeps)
    assert len(run.sleeps) <= 8  # One sleep per pass; a spinning monitor would enter thousands.
    assert run.released
    assert _ended(client) == STOPPED_BY_SERVER


def test_restart_check_exception_releases_once(tmp_path, caplog):
    def break_the_restart_check(_executor, _index, handle):
        handle.can_restart.side_effect = RuntimeError("backend lookup failed")

    launcher, client, handles = _run_recovery(tmp_path, [(True, 104)], on_wait=break_the_restart_check)

    assert launcher.launch_job.call_count == 1
    handles[0].can_restart.assert_called_once()
    assert "restart check failed: RuntimeError: backend lookup failed" in caplog.text
    assert _ended(client) == INFRA_LOST
    assert _outcome(client)[JobOutcomeMsgKey.DETAIL].endswith(
        "not replaced: restart check failed: RuntimeError: backend lookup failed"
    )


def test_outcome_failure_still_releases(tmp_path):
    executor, client, runs, runtimes = _stoppable_job(tmp_path)
    run = runs["job-1"]
    runtimes["job-1"].exit(JobReturnCode.SUCCESS)

    with patch.object(executor, "_final_outcome", side_effect=RuntimeError("no outcome")):
        run.run_monitor()

    assert run.released
    assert executor.get_run_processes_keys() == []
    assert executor._finalizing_runs == executor._deleting_runs == set()
    client.send_request_before_shutdown.assert_called_once()
    assert _ended(client) == CRASHED
    assert _outcome(client)[JobOutcomeMsgKey.DETAIL] == "outcome could not be determined"


@pytest.mark.parametrize("retained", [False, True], ids=["active", "retained"])
def test_admin_delete_preserves_owned_run_files_and_credentials(tmp_path, retained):
    job_id = "7c9e6679-7425-40de-944b-e07fc1f90ae7"
    _, _, client, _ = make_start_app_inputs(tmp_path, job_id)
    executor = JobExecutor(client)
    owner = register_run(executor, job_id, MagicMock(), status=ClientStatus.STARTED)
    if retained:
        retain_unresolved(executor, job_id)
    run_dir = tmp_path / job_id
    launch_file = run_dir / "launch.sh"
    launch_file.write_text("owned launch files")
    write_job_cert(str(run_dir), b"cert", b"key")
    engine = SimpleNamespace(args=SimpleNamespace(workspace=str(tmp_path)), client_executor=executor)
    result = ClientEngine.delete_run(engine, job_id)
    assert "cannot delete an owned run" in result
    assert launch_file.read_text() == "owned launch files"
    assert find_job_cert(str(run_dir)) is not None
    assert run_record(executor, job_id) == owner
    unregister_run(executor, job_id)  # Reconciled by the operator.
    assert "Delete run folder" in ClientEngine.delete_run(engine, job_id)
    assert not run_dir.exists()


def test_unconfirmed_launch_cleanup_logs_original_launch_error(tmp_path, caplog):
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    executor = JobExecutor(client)
    handle = MagicMock(spec=JobHandleSpec)
    handle.wait.side_effect = RuntimeError("observation unavailable")
    launcher = MagicMock()
    unresolved = threading.Event()

    def launch(_meta, context):
        publish_job_handle(handle, context)
        raise ValueError("startup handshake failed")

    launcher.launch_job.side_effect = launch
    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        on_retention(executor, after=lambda _job_id: unresolved.set()),
    ):
        _start_job(executor, client, meta, tmp_path, ctx)
        assert unresolved.wait(10)
    assert "launch failed: ValueError: startup handshake failed" in caplog.text
    assert "cannot observe CJ completion: RuntimeError: observation unavailable" in caplog.text
    assert "cleanup unconfirmed" in caplog.text


def test_slow_run_delete_allows_heartbeat_status_notifications_and_other_launches(tmp_path):
    meta, workspace, client, ctx = make_start_app_inputs(tmp_path, "new-job")
    executor = JobExecutor(client)
    register_run(executor, "other-job", status=ClientStatus.STARTING)
    deleting = tmp_path / "delete-me"
    deleting.mkdir()
    deleting_meta = {JobConstants.JOB_ID: "delete-me"}
    Path(workspace.get_job_meta_path("delete-me")).write_text(json.dumps(deleting_meta))
    entered = threading.Event()
    release = threading.Event()
    progressed = threading.Event()
    rmtree = client_executor_module.shutil.rmtree
    launcher = MagicMock()

    def slow_delete(path):
        entered.set()
        release.wait()
        rmtree(path)

    def other_operations():
        assert executor.get_run_processes_keys() == ["other-job"]  # Heartbeat job list.
        assert reported_status(executor, "other-job") == ClientStatus.STARTING
        notify_status(executor, "other-job", ClientStatus.READY)
        assert executor.check_status("other-job") == "started"
        with pytest.raises(RuntimeError, match="deletion in progress"):
            executor.start_app(
                client,
                "delete-me",
                deleting_meta,
                SimpleNamespace(workspace=str(tmp_path), set=[]),
                None,
                None,
                None,
                ctx,
            )
        executor.start_app(
            client, "new-job", meta, SimpleNamespace(workspace=str(tmp_path), set=[]), None, None, None, ctx
        )
        assert set(executor.get_run_processes_keys()) == {"other-job", "new-job"}
        progressed.set()

    with (
        patch.object(client_executor_module.shutil, "rmtree", side_effect=slow_delete),
        patch.object(client_executor_module, "get_job_launcher", return_value=launcher),
        manual_monitor(),
        ThreadGroup(release) as threads,
    ):
        threads.start(executor.delete_run, "delete-me", str(deleting))
        assert entered.wait(5)
        threads.start(other_operations)
        assert progressed.wait(5)  # These operations finish with rmtree still gated.
        assert not release.is_set()
    assert not deleting.exists()
    assert executor._deleting_runs == set()


def test_failed_run_delete_does_not_leave_job_fenced(tmp_path):
    _, _, client, _ = make_start_app_inputs(tmp_path)
    executor = JobExecutor(client)

    for _ in range(2):  # A fenced job would refuse the second attempt as "deletion in progress".
        with (
            patch.object(client_executor_module.shutil, "rmtree", side_effect=OSError("storage unavailable")),
            pytest.raises(OSError, match="storage unavailable"),
        ):
            executor.delete_run("job-1", str(tmp_path / "job-1"))
    assert executor._deleting_runs == set()


@pytest.mark.parametrize("cancel_error", [None, RuntimeError("cancel failed")])
def test_retained_stop_finishes_through_monitor(tmp_path, clock, caplog, cancel_error):
    import logging

    _, _, client, ctx = make_start_app_inputs(tmp_path)
    client.cell.get_fqcn.return_value = "site-1"
    executor = JobExecutor(client)
    accepted = MagicMock(spec=JobHandleSpec)
    accepted.poll.return_value = JobReturnCode.ABORTED
    observed = threading.Event()
    release_wait = threading.Event()

    def observe():
        observed.set()
        release_wait.wait()

    def cancel():
        release_wait.set()
        if cancel_error:
            raise cancel_error

    accepted.terminate.side_effect = cancel
    accepted.wait.side_effect = observe
    resources = MagicMock()
    run = register_run(
        executor,
        "job-1",
        accepted,
        status=ClientStatus.STARTED,
        client=client,
        allocated_resource={"gpu": 1},
        token="token",
        resource_manager=resources,
        workspace=str(tmp_path),
        fl_ctx=ctx,
    )
    write_job_cert(str(tmp_path / "job-1"), b"cert", b"key")
    retain_unresolved(executor, "job-1", "observation")
    caplog.clear()
    with caplog.at_level(logging.INFO), ThreadGroup(release_wait):
        run.start_monitor()
        assert observed.wait(5)
        executor.stop_job("job-1", STOP_REASON)
        run.wait_until_sleeping_for(executor.stop_grace)
        clock.advance(executor.stop_grace)
        run.wake_monitor()
        join_thread(run.monitor)
    assert "backend completion confirmed" in caplog.text
    accepted.terminate.assert_called_once()
    accepted.wait.assert_called_once()
    assert executor.get_run_processes_keys() == []
    assert find_job_cert(str(tmp_path / "job-1")) is None
    resources.free_resources.assert_called_once()
    client.send_request_before_shutdown.assert_called_once()


def _failing_launch(adapter, error="startup failed after acceptance"):
    """A launcher call that creates a process runtime, publishes it, and then fails."""

    def launch(_meta, context):
        publish_job_handle(ProcessHandle(process_adapter=adapter), context)
        raise RuntimeError(error)

    launcher = MagicMock()
    launcher.launch_job.side_effect = launch
    return launcher


@pytest.mark.parametrize("raises", [False, True], ids=["ineffective-cancel", "cancel-error"])
def test_stop_retries_finished_cancel_while_original_observation_is_still_running(tmp_path, raises):
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    client.cell.get_fqcn.return_value = "site-1"
    executor = JobExecutor(client)
    cancelled_again = threading.Event()
    resources = MagicMock()

    def terminate(adapter, attempt):
        if attempt == 1:
            if raises:
                raise RuntimeError("first cancellation failed")
            return  # A backend can return without having stopped its runtime.
        adapter.exited.set()
        cancelled_again.set()

    adapter = ControlledProcessAdapter(terminate)
    adapter.release_wait.clear()  # Keep the first honest observer alive even after exit.
    write_job_cert(str(tmp_path / "job-1"), b"cert", b"key")
    with (
        patch.object(client_executor_module, "get_job_launcher", return_value=_failing_launch(adapter)),
        ThreadGroup(adapter.exited, adapter.release_wait),
    ):
        _start_job(executor, client, meta, tmp_path, ctx, resources)
        run = run_record(executor, "job-1")
        monitor = run.monitor
        assert adapter.wait_entered.wait(5)
        first_cancel = run.cancel
        assert first_cancel.done.wait(5)
        assert monitor.is_alive()

        executor.stop_job("job-1", STOP_REASON)

        assert cancelled_again.wait(5)
        assert adapter.terminate_count == 2
        assert adapter.wait_count == 1
        assert run.cancel is not first_cancel
        assert adapter.exited.is_set()
        assert find_job_cert(str(tmp_path / "job-1")) is not None
        resources.free_resources.assert_not_called()

        adapter.release_wait.set()
        join_thread(monitor)
    resources.free_resources.assert_called_once()


def test_stop_retries_failed_observation_while_original_cancel_is_still_running(tmp_path):
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    client.cell.get_fqcn.return_value = "site-1"
    executor = JobExecutor(client)
    cancel_entered = threading.Event()
    release_cancel = threading.Event()
    observed_again = threading.Event()

    def terminate(adapter, _attempt):
        cancel_entered.set()
        release_cancel.wait()
        adapter.exited.set()

    def observe(_adapter, attempt):
        if attempt == 1:
            raise RuntimeError("first observation failed")
        observed_again.set()

    adapter = ControlledProcessAdapter(terminate, observe)
    with (
        patch.object(client_executor_module, "get_job_launcher", return_value=_failing_launch(adapter)),
        ThreadGroup(adapter.exited, adapter.release_wait, release_cancel),
    ):
        _start_job(executor, client, meta, tmp_path, ctx)
        run = run_record(executor, "job-1")
        monitor = run.monitor
        assert cancel_entered.wait(5)
        wait_for(lambda: run.unresolved == "cleanup")
        first_cancel = run.cancel
        assert not first_cancel.done.is_set()
        assert adapter.wait_count == 1

        executor.stop_job("job-1", STOP_REASON)

        assert observed_again.wait(5)
        assert adapter.terminate_count == 1
        assert adapter.wait_count == 2
        assert run.cancel is first_cancel

        release_cancel.set()
        join_thread(monitor)
    assert executor.get_run_processes_keys() == []


def test_late_launch_cleanup_finalizes_without_stop(tmp_path, clock):
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    executor = JobExecutor(client)
    limit = executor.job_launch_cleanup_timeout = 7.0  # Before the kill is retried.
    resources = MagicMock()
    adapter = ControlledProcessAdapter(lambda *_: None)  # Cancellation was ineffective.
    run_dir = tmp_path / "job-1"
    write_job_cert(str(run_dir), b"cert", b"key")
    checkpoint = run_dir / "checkpoint"
    checkpoint.write_text("preserved")

    with (
        patch.object(client_executor_module, "get_job_launcher", return_value=_failing_launch(adapter)),
        ThreadGroup(adapter.exited),
    ):
        _start_job(executor, client, meta, tmp_path, ctx, resources)
        run = run_record(executor, "job-1")
        assert adapter.wait_entered.wait(5)
        assert run.cancel.done.wait(5)
        run.wait_until_sleeping_for(limit)
        assert executor.check_status("job-1") == "starting"

        clock.advance(limit)
        run.wake_monitor()
        wait_for(lambda: run.unresolved == "cleanup")
        assert executor.check_status("job-1") == "cleanup pending (age 0s)"
        assert adapter.terminate_count == adapter.wait_count == 1
        assert executor.get_run_processes_keys() == ["job-1"]
        resources.free_resources.assert_not_called()
        assert find_job_cert(str(run_dir)) is not None

        adapter.exited.set()
        join_thread(run.monitor)
    assert run.released
    assert adapter.terminate_count == adapter.wait_count == 1
    assert executor.get_run_processes_keys() == []
    resources.free_resources.assert_called_once()
    assert find_job_cert(str(run_dir)) is None
    assert checkpoint.read_text() == "preserved"
    assert len(_final_messages(client)) == 1
    assert _ended(client) == LAUNCH_FAILED
    assert sum(c.args[0] == EventType.JOB_COMPLETED for c in ctx.get_engine().fire_event.call_args_list) == 1


@pytest.mark.parametrize("launch_outcome", ["completed-cj", "lost-launch-reply", "shutdown-during-launch"])
@pytest.mark.parametrize("unsettled", ["coordinator", "worker"])
def test_composed_handle_retains_shared_ownership_until_physical_cleanup(tmp_path, launch_outcome, unsettled):
    from nvflare.apis.task_launcher_spec import TaskExecutionPhase, TaskExecutionStatus
    from nvflare.app_opt.job_launcher.slurm.task_service import _Job
    from nvflare.private.fed.client import task_runtime
    from nvflare.private.fed.client.task_runtime import JobHandleWithTaskWorkers
    from nvflare.private.fed.task_worker.task_service import _Attempt

    launch_failed = launch_outcome != "completed-cj"
    late_handle = launch_outcome == "shutdown-during-launch"
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    executor = JobExecutor(client)
    executor.job_cleanup_poll_interval = 0.01
    resources = MagicMock()
    settled, pending = threading.Event(), threading.Event()
    native = Mock(spec=ProcessHandle)
    native.poll.return_value = JobReturnCode.SUCCESS
    native._is_cleanup_complete.side_effect = lambda: unsettled == "worker" or settled.is_set()
    owner = _Job(SimpleNamespace(poll_interval=0.01), "job-1", "site-1", "token", "site-1.job-1")
    owner.manage_cj = True
    if late_handle:
        owner.cj_launch_pending = True
    else:
        owner.attach_cj(native)
    owner.on_done = Mock()
    if unsettled == "worker":
        worker = Mock(execution_id="slurm:allocation-1")
        worker.poll.side_effect = lambda: TaskExecutionStatus(TaskExecutionPhase.TERMINAL, settled=settled.is_set())
        owner.attempts["attempt-1"] = _Attempt(None, handle=worker)
    wrapped = JobHandleWithTaskWorkers(native, owner, cleanup_timeout=0.01, allow_restart=False)
    wait = wrapped.wait

    def observe():
        try:
            return wait()
        except TimeoutError:
            pending.set()
            raise

    wrapped.wait = observe
    run_dir = tmp_path / "job-1"
    write_job_cert(str(run_dir), b"cert", b"key")
    launcher = MagicMock()

    def launch(_meta, context):
        if late_handle:
            engine = context.get_engine()
            engine._task_execution_state = task_runtime._TaskExecutionState()
            service = Mock(add_job=Mock(return_value=owner), shutdown=Mock(side_effect=lambda **_: owner.release()))
            binding = task_runtime.TaskExecutionBinding(
                owner.backend,
                Mock(get_or_create=Mock(return_value=service)),
                "OWNER",
                "TOKEN",
                meta,
                task_runtime.JobLaunchOptions(),
            )

            def create(_meta, launch_context):
                task_runtime.shutdown_task_execution(engine)
                publish_job_handle(native, launch_context)
                return native

            with patch.object(task_runtime, "JobHandleWithTaskWorkers", return_value=wrapped):
                return task_runtime._launch_job_with_task_workers(
                    binding, Mock(launch_job=create), context, cleanup_timeout=0.01
                )
        publish_job_handle(wrapped, context)
        if launch_failed:
            raise ValueError("start response lost")
        return wrapped

    launcher.launch_job.side_effect = launch
    with patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher):
        with ThreadGroup(settled) as threads:
            owner.thread = threads.start(owner.run)
            try:
                args = (client, "job-1", meta, SimpleNamespace(workspace=str(tmp_path), set=[]))
                executor.start_app(*args, {"slot": 1}, "reservation", resources, ctx)
                assert pending.wait(5), "cleanup must not report completion while the physical owner is alive"
                run = run_record(executor, "job-1")
                assert executor.get_run_processes_keys() == ["job-1"]
                assert run.handle is wrapped
                assert find_job_cert(str(run_dir)) is not None
                with pytest.raises(RuntimeError, match="still registered"):
                    executor.delete_run("job-1", str(run_dir))
                resources.free_resources.assert_not_called()
                assert not _final_messages(client)
                assert owner.thread.is_alive()
            finally:
                settled.set()
                owner.release()
                with owner.lock:
                    owner.next_cj_observation = 0
                owner.wake.set()
                join_thread(owner.thread)
                if "run" in locals():
                    join_thread(run.monitor)
    assert executor.get_run_processes_keys() == []
    assert find_job_cert(str(run_dir)) is None
    resources.free_resources.assert_called_once()
    assert len(_final_messages(client)) == 1
    assert _ended(client) == (LAUNCH_FAILED if launch_failed else CRASHED)
    assert sum(call.args[0] == EventType.JOB_COMPLETED for call in ctx.get_engine().fire_event.call_args_list) == 1


def test_failed_observation_is_retried_after_the_poll_interval(tmp_path, clock):
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    executor = JobExecutor(client)
    executor.job_cleanup_poll_interval = 17.0
    observing = threading.Event()
    resources = MagicMock()

    def observe(_adapter, attempt):
        if attempt <= 2:
            raise RuntimeError("transient observation failure")
        observing.set()

    adapter = ControlledProcessAdapter(lambda *_: None, observe)
    launcher = MagicMock()
    launcher.launch_job.return_value = ProcessHandle(process_adapter=adapter)
    write_job_cert(str(tmp_path / "job-1"), b"cert", b"key")
    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        ThreadGroup(adapter.exited),
    ):
        _start_job(executor, client, meta, tmp_path, ctx, resources)
        run = run_record(executor, "job-1")
        for attempt in (1, 2):
            wait_for(lambda: adapter.wait_count == attempt)
            run.wait_until_sleeping_for(17.0)
            assert run.unresolved == "observation"
            resources.free_resources.assert_not_called()
            clock.advance(17.0)
            run.wake_monitor()
        assert observing.wait(5)
        assert adapter.wait_count == 3
        assert adapter.terminate_count == 0  # An observation error doesn't request cancellation.
        assert reported_status(executor, "job-1") == ClientStatus.STARTING
        resources.free_resources.assert_not_called()

        adapter.exited.set()
        join_thread(run.monitor)
    assert adapter.wait_count == 3
    resources.free_resources.assert_called_once()
    assert executor.get_run_processes_keys() == []
    assert find_job_cert(str(tmp_path / "job-1")) is None


@pytest.mark.parametrize(
    "poll_interval, retried_after",
    [
        (3.0, 3.0),
        (2, 2),
        (0, 17.0),
        (-1.0, 17.0),
        (float("inf"), 17.0),
        (float("nan"), 17.0),
        ("5", 17.0),
        (True, 17.0),
        (None, 17.0),
    ],
)
def test_poll_interval_of_a_handle_is_used_only_when_it_is_a_positive_finite_number(
    tmp_path, clock, poll_interval, retried_after
):
    """Any other value of a custom handle must not end the monitor or make it spin: the site setting is used."""
    executor, client, runs, runtimes = _stoppable_job(tmp_path)
    executor.job_cleanup_poll_interval = 17.0
    run, runtime = runs["job-1"], runtimes["job-1"]
    runtime.poll_interval = poll_interval
    observations = []

    def wait():
        observations.append(threading.current_thread())
        if len(observations) == 1:
            raise RuntimeError("backend unavailable")
        ControlledRuntime.wait(runtime)

    runtime.wait = wait
    with ThreadGroup(runtime.exited):
        run.start_monitor()
        run.wait_until_sleeping_for(retried_after)
        assert len(observations) == 1

        clock.advance(retried_after)
        run.wake_monitor()
        assert runtime.wait_entered.wait(WAIT_TIMEOUT)
        runtime.exit(JobReturnCode.SUCCESS)
        join_thread(run.monitor)

    assert len(observations) == 2
    assert run.released


@pytest.mark.parametrize("release_error", [False, True])
def test_monitor_commits_removal_before_slow_release_and_fences_the_directory(tmp_path, caplog, release_error):
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    executor = JobExecutor(client)
    adapter = ControlledProcessAdapter(lambda *_: None)
    launcher = MagicMock()
    launcher.launch_job.return_value = ProcessHandle(process_adapter=adapter)
    releasing = threading.Event()
    release_resources = threading.Event()
    resources = MagicMock()

    def free(**_kwargs):
        releasing.set()
        release_resources.wait()
        if release_error:
            raise RuntimeError("admission backend unavailable")

    resources.free_resources.side_effect = free
    write_job_cert(str(tmp_path / "job-1"), b"cert", b"key")
    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        ThreadGroup(adapter.exited, release_resources),
    ):
        _start_job(executor, client, meta, tmp_path, ctx, resources)
        run = run_record(executor, "job-1")
        assert adapter.wait_entered.wait(5)
        adapter.exited.set()
        assert releasing.wait(5)
        assert executor.get_run_processes_keys() == ["job-1"]
        assert not is_registered(executor, "job-1")
        assert reported_status(executor, "job-1") == ClientStatus.STOPPED
        assert executor.check_status("job-1") == "stopped"
        with pytest.raises(RuntimeError, match="in progress"):
            _start_job(executor, client, meta, tmp_path, ctx, resources)
        with pytest.raises(RuntimeError, match="in progress"):
            executor.delete_run("job-1", str(tmp_path / "job-1"))
        run.run_monitor()  # A released run has no second release.
        assert resources.free_resources.call_count == 1

        release_resources.set()
        join_thread(run.monitor)
    assert executor._deleting_runs == set()
    assert find_job_cert(str(tmp_path / "job-1")) is None
    client.send_request_before_shutdown.assert_called_once()
    if release_error:
        assert "admission release failed; operator reconciliation required" in caplog.text


def test_cleanup_pending_age_and_reminders_are_rate_limited(tmp_path, monkeypatch, caplog):
    import logging

    clock = isolate_time(monkeypatch, "nvflare.private.fed.client.client_executor")
    now = [100.0]
    monkeypatch.setattr(clock, "monotonic", lambda: now[0])
    executor = JobExecutor(MagicMock())
    register_run(executor, "job-1")
    retain_unresolved(executor, "job-1")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        now[0] = 399.0
        assert executor.get_run_processes_keys() == ["job-1"]
        assert executor.check_status("job-1") == "cleanup pending (age 299s)"
        assert not caplog.records
        now[0] = 400.0
        for _ in range(5):
            executor.get_run_processes_keys()
        assert len(caplog.records) == 1
        assert "age 300s" in caplog.text
        now[0] = 700.0
        executor.get_run_processes_keys()
        assert len(caplog.records) == 2
        assert "age 600s" in caplog.text


@pytest.mark.parametrize("report_error", [False, True], ids=["acknowledged", "report-error"])
def test_finalizing_job_stays_in_heartbeat_until_outcome_report_returns(tmp_path, report_error):
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    executor = JobExecutor(client)
    accepted = MagicMock(spec=JobHandleSpec)
    accepted.poll.return_value = JobReturnCode.SUCCESS
    waiter_entered = threading.Event()
    process_exited = threading.Event()
    report_entered = threading.Event()
    release_report = threading.Event()
    reported = []
    resources = MagicMock()
    launcher = MagicMock()
    launcher.launch_job.return_value = accepted

    def observe():
        waiter_entered.set()
        process_exited.wait()

    def report(**kwargs):
        reported.append(kwargs["request"].payload[JobOutcomeMsgKey.FINAL])
        report_entered.set()
        release_report.wait()
        if report_error:
            raise RuntimeError("outcome connection failed")
        reply = MagicMock()
        reply.get_header.return_value = ReturnCode.OK
        return reply

    accepted.wait.side_effect = observe
    client.send_request_before_shutdown.side_effect = report
    write_job_cert(str(tmp_path / "job-1"), b"cert", b"key")
    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        ThreadGroup(process_exited, release_report),
    ):
        _start_job(executor, client, meta, tmp_path, ctx, resources)
        run = run_record(executor, "job-1")
        assert waiter_entered.wait(5)
        process_exited.set()
        assert report_entered.wait(5)
        # Release already committed, but the server still awaits this client's outcome.
        assert not is_registered(executor, "job-1")
        assert executor.get_run_processes_keys() == ["job-1"]
        resources.free_resources.assert_called_once()
        assert find_job_cert(str(tmp_path / "job-1")) is None
        with pytest.raises(RuntimeError, match="in progress"):
            executor.delete_run("job-1", str(tmp_path / "job-1"))

        release_report.set()
        join_thread(run.monitor)
    assert reported == [True]
    assert executor.get_run_processes_keys() == []
    resources.free_resources.assert_called_once()


def test_transient_observation_error_preserves_normal_cj_recovery(tmp_path, caplog, monkeypatch):
    observed = []
    module_clock = client_executor_module.time
    monotonic = module_clock.monotonic
    skew = [0.0]
    monkeypatch.setattr(module_clock, "monotonic", lambda: monotonic() + skew[0])
    replacement_reports = []

    def observe(executor, index, _handle):
        observed.append(index)
        if len(observed) == 1:
            raise RuntimeError("transient backend observation failure")
        if observed == [0, 0, 1]:
            skew[0] += 301
            replacement_reports.extend(executor.get_run_processes_keys())
            raise RuntimeError("first observation failure on replacement")

    launcher, client, _ = _run_recovery(
        tmp_path, [(True, 104), (True, 0, COMPLETED)], on_wait=observe, retry_interval=0.01
    )
    assert observed == [0, 0, 1, 1]
    assert launcher.launch_job.call_count == 2
    assert replacement_reports == ["job-1"]
    assert "still pending (age" not in caplog.text
    assert "cannot observe CJ completion: RuntimeError: first observation failure on replacement" in caplog.text
    assert _ended(client) == COMPLETED


def test_observation_error_preserves_the_stop_grace(tmp_path, clock):
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    client.cell.get_fqcn.return_value = "site-1"
    executor = JobExecutor(client)
    accepted = MagicMock(spec=JobHandleSpec)
    accepted.poll.return_value = JobReturnCode.SUCCESS
    second_wait = threading.Event()
    release_wait = threading.Event()
    attempts = []
    events = []
    resources = MagicMock()
    launcher = MagicMock()
    launcher.launch_job.return_value = accepted
    client.cell.fire_and_forget.side_effect = lambda **_: events.append(("abort", clock.monotonic()))

    def observe():
        attempts.append(True)
        if len(attempts) == 1:
            raise RuntimeError("transient backend observation failure")
        second_wait.set()
        release_wait.wait()

    def terminate():
        events.append(("stop", clock.monotonic()))
        release_wait.set()

    accepted.wait.side_effect = observe
    accepted.terminate.side_effect = terminate
    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        ThreadGroup(release_wait),
    ):
        _start_job(executor, client, meta, tmp_path, ctx, resources)
        run = run_record(executor, "job-1")
        notify_status(executor, "job-1", ClientStatus.STARTED)
        wait_for(lambda: run.unresolved == "observation")
        clock.advance(executor.job_cleanup_poll_interval)
        run.wake_monitor()
        assert second_wait.wait(5)
        assert run.unresolved == "observation"
        stopped_at = clock.monotonic()

        executor.stop_job("job-1", STOP_REASON)

        run.wait_until_sleeping_for(executor.stop_grace)
        clock.advance(executor.stop_grace)
        run.wake_monitor()
        join_thread(run.monitor)
    assert events == [("abort", stopped_at), ("stop", stopped_at + executor.stop_grace)]
    assert len(attempts) == 2
    resources.free_resources.assert_called_once()
    assert executor.get_run_processes_keys() == []


@pytest.mark.parametrize("raises", [False, True], ids=["ineffective-stop", "stop-error"])
def test_repeated_stop_retries_a_finished_terminate_after_an_observation_error(tmp_path, clock, raises):
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    client.cell.get_fqcn.return_value = "site-1"
    client.send_request_before_shutdown.return_value.get_header.return_value = ReturnCode.OK
    executor = JobExecutor(client)
    resources = MagicMock()
    observer_alive = threading.Event()

    def observe(_adapter, attempt):
        if attempt == 1:
            raise RuntimeError("transient observation failure")
        observer_alive.set()

    def terminate(adapter, attempt):
        if attempt < 3:
            if raises:
                raise RuntimeError("transient stop failure")
            return
        adapter.exited.set()

    adapter = ControlledProcessAdapter(terminate, observe)
    adapter.release_wait.clear()  # Keep the observer alive through all six heartbeats.
    launcher = MagicMock()
    launcher.launch_job.return_value = ProcessHandle(process_adapter=adapter)
    write_job_cert(str(tmp_path / "job-1"), b"cert", b"key")
    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        ThreadGroup(adapter.exited, adapter.release_wait),
    ):
        _start_job(executor, client, meta, tmp_path, ctx, resources)
        run = run_record(executor, "job-1")
        wait_for(lambda: run.unresolved == "observation")
        clock.advance(executor.job_cleanup_poll_interval)
        run.wake_monitor()
        assert observer_alive.wait(5)
        calls = []
        for _ in range(6):
            _engine(executor).stop_job("job-1", "job is not running on the server")
            if not run.released:
                assert run.cancel.done.wait(5)
            calls.append(adapter.terminate_count)
            if adapter.exited.is_set():
                adapter.release_wait.set()
                join_thread(run.monitor)
            else:
                resources.free_resources.assert_not_called()
        assert calls == [1, 2, 3, 3, 3, 3]
        assert adapter.wait_count == 2  # Failed observation plus one live observer.
    assert executor.get_run_processes_keys() == []
    resources.free_resources.assert_called_once()
    assert find_job_cert(str(tmp_path / "job-1")) is None
    client.send_request_before_shutdown.assert_called_once()


@pytest.mark.parametrize("stopped", [False, True], ids=["exits-by-itself", "stopped-by-the-server"])
def test_failed_launch_outcome_is_mapped_after_late_completion(tmp_path, stopped):
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    client.cell.get_fqcn.return_value = "site-1"
    client.send_request_before_shutdown.return_value.get_header.return_value = ReturnCode.OK
    executor = JobExecutor(client)
    resources = MagicMock()

    def terminate(adapter, attempt):
        if attempt > 1:
            adapter.exited.set()

    adapter = ControlledProcessAdapter(terminate)
    adapter.poll = lambda: 0 if adapter.exited.is_set() else None
    write_job_cert(str(tmp_path / "job-1"), b"cert", b"key")
    with (
        patch.object(client_executor_module, "get_job_launcher", return_value=_failing_launch(adapter)),
        ThreadGroup(adapter.exited),
    ):
        _start_job(executor, client, meta, tmp_path, ctx, resources)
        run = run_record(executor, "job-1")
        assert adapter.wait_entered.wait(5)  # The monitor supervises: the failed launch has started its kill.
        assert run.cancel.done.wait(5)
        write_terminal_handoff(tmp_path / "job-1", _participant_summary(), launch_generation=run.launch_id)
        wait_for(lambda: run.early_outcome_sent)
        assert [message[JobOutcomeMsgKey.FINAL] for message in outcome_messages(client)] == [False]
        if stopped:
            executor.stop_job("job-1", STOP_REASON)
        else:
            adapter.exited.set()
        join_thread(run.monitor)
    resources.free_resources.assert_called_once()
    assert find_job_cert(str(tmp_path / "job-1")) is None
    assert [message[JobOutcomeMsgKey.FINAL] for message in outcome_messages(client)] == [False, True]
    payload = _outcome(client)
    # The first reason of a stop is kept: the launch failed before the server asked.
    assert _ended(client) == LAUNCH_FAILED
    summary = json.loads(payload[JobOutcomeMsgKey.RESOURCE_REPORT][JobOutcomeMsgKey.PARTICIPANT_SUMMARY])
    assert summary["resource_utilization"]["cpu_consumed"] == {"cpu_seconds": 1.5}
    assert executor.get_run_processes_keys() == []


@pytest.mark.parametrize("status", [ClientStatus.STARTING, ClientStatus.STARTED, ClientStatus.STOPPED])
def test_exit_during_a_blocked_terminate_is_not_released_before_the_terminate_returns(tmp_path, clock, status):
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    client.cell.get_fqcn.return_value = "site-1"
    executor = JobExecutor(client)
    resources = MagicMock()
    first_stop = threading.Event()
    finish_first_stop = threading.Event()
    observing_again = threading.Event()

    def terminate(_adapter, _attempt):
        first_stop.set()
        finish_first_stop.wait()

    def observe(_adapter, attempt):
        if attempt == 1:
            first_stop.wait()
            raise RuntimeError("transient wait error while the stop is running")
        observing_again.set()

    adapter = ControlledProcessAdapter(terminate, observe)
    launcher = MagicMock()
    launcher.launch_job.return_value = ProcessHandle(process_adapter=adapter)
    with (
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
        ThreadGroup(first_stop, finish_first_stop, adapter.exited),
    ):
        _start_job(executor, client, meta, tmp_path, ctx, resources)
        run = run_record(executor, "job-1")
        if status != ClientStatus.STARTING:
            notify_status(executor, "job-1", status)

        executor.stop_job("job-1", STOP_REASON)
        clock.advance(run.stop.kill_at - clock.monotonic())  # Expire the grace period of this status.
        run.wake_monitor()
        assert first_stop.wait(5)
        wait_for(lambda: run.unresolved == "cleanup")
        clock.advance(executor.job_cleanup_poll_interval)
        run.wake_monitor()
        assert observing_again.wait(5)

        executor.stop_job("job-1", "job is not running on the server")
        assert adapter.terminate_count == 1  # The terminate that is still running is reused.
        assert not adapter.exited.is_set()
        resources.free_resources.assert_not_called()

        adapter.exited.set()  # Independent exit while the terminate call is still blocked.
        wait_for(lambda: run.observation.ok)
        run.wake_monitor()
        run.wait_until_idle()
        resources.free_resources.assert_not_called()
        assert executor.get_run_processes_keys() == ["job-1"]

        finish_first_stop.set()
        join_thread(run.monitor)
    assert adapter.terminate_count == 1
    resources.free_resources.assert_called_once()
    assert executor.get_run_processes_keys() == []


@pytest.mark.parametrize("blocked", ["cancel", "observation"])
def test_heartbeat_returns_while_the_backend_is_blocked(tmp_path, blocked):
    meta, _, client, ctx = make_start_app_inputs(tmp_path)
    client.cell.get_fqcn.return_value = "site-1"
    executor = JobExecutor(client)
    resources = MagicMock()
    cancellation_entered = threading.Event()
    release_cancel = threading.Event()
    heartbeat_returned = threading.Event()

    def terminate(adapter, attempt):
        if attempt == 1:
            return  # The first stop returned without stopping the runtime.
        cancellation_entered.set()
        if blocked == "cancel":
            release_cancel.wait()
            adapter.exited.set()

    adapter = ControlledProcessAdapter(terminate)
    communicator = Communicator(client_config={"client_name": "site-1"})

    def receive_heartbeat():
        communicator._clean_up_runs(_engine(executor), ["job-1"])
        heartbeat_returned.set()

    with (
        patch.object(client_executor_module, "get_job_launcher", return_value=_failing_launch(adapter)),
        ThreadGroup(release_cancel, adapter.exited) as threads,
    ):
        _start_job(executor, client, meta, tmp_path, ctx, resources)
        run = run_record(executor, "job-1")
        assert adapter.wait_entered.wait(5)  # The monitor supervises: the failed launch has started its kill.
        assert run.cancel.done.wait(5)

        threads.start(receive_heartbeat)
        assert cancellation_entered.wait(5)
        assert heartbeat_returned.wait(5), "heartbeat waited for backend cleanup"
        assert not adapter.exited.is_set()
        assert executor.get_run_processes_keys() == ["job-1"]
        resources.free_resources.assert_not_called()

        release_cancel.set()
        adapter.exited.set()
        join_thread(run.monitor)
    resources.free_resources.assert_called_once()
