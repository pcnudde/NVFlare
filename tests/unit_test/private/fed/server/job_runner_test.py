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

import json
from contextlib import contextmanager, nullcontext
from unittest.mock import DEFAULT, MagicMock, call, patch

import pytest

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import ConfigVarName, FLContextKey, RunProcessKey, SystemConfigs
from nvflare.apis.fl_context import FLContextManager
from nvflare.apis.job_def import JobMetaKey, RunStatus
from nvflare.apis.job_launcher_spec import JobReturnCode
from nvflare.apis.utils.event import fire_event_to_components
from nvflare.app_common.job_schedulers.job_scheduler import DefaultJobScheduler
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.fuel.utils.archive_source import ArchivePlatformUnsupported
from nvflare.fuel.utils.config_service import ConfigService
from nvflare.fuel.utils.zip_utils import zip_directory_to_file
from nvflare.private.admin_defs import Message, MsgHeader, ReturnCode
from nvflare.private.fed.resource_stats.archive_reader import WorkspaceResourceStatsReader
from nvflare.private.fed.resource_stats.handoff import terminal_handoff_path, write_terminal_handoff
from nvflare.private.fed.server.job_archive import ArchiveState
from nvflare.private.fed.server.job_runner import JobRunner
from nvflare.private.fed.server.message_send import ClientReply
from tests.resource_stats_report_test_utils import _participant_summary
from tests.timing_utils import ManualClock


def _patch_job_runner_sleep(side_effect):
    """Patch the ``time`` name bound inside the job_runner module only.

    Patching ``job_runner.time.sleep`` would mutate the process-global ``time``
    module, so a leftover daemon thread from another test in the same worker
    calling ``time.sleep`` would run the side effect and trip the loop's stop
    condition early (FLARE-3034).
    """
    return patch(
        "nvflare.private.fed.server.job_runner.time",
        **{"sleep.side_effect": side_effect, "monotonic.return_value": 0.0},
    )


@contextmanager
def _patch_workspace_archive(**archive):
    """Replace the two steps of the workspace archive as the finalizer calls them; yields both stand-ins.

    The archive step reports the workspace as stored unless the test says otherwise.
    """
    archive.setdefault("return_value", ArchiveState.STORED)
    with (
        patch("nvflare.private.fed.server.job_runner.archive_workspace", **archive) as archive_workspace,
        patch("nvflare.private.fed.server.job_runner.remove_archive_sources") as remove_archive_sources,
    ):
        yield archive_workspace, remove_archive_sources


def _archive_call(engine, ctx, job_id="job-1", client_names=()):
    """The call with which the finalizer archives the workspace of a job whose meta lists the given clients."""
    return call(engine.get_component.return_value, ctx.get_workspace.return_value, job_id, set(client_names), ctx)


def _make_runner_inputs(num_clients=1):
    runner = JobRunner(workspace_root="/tmp")
    runner.resource_stats.start_job = MagicMock()
    runner.log_info = MagicMock()
    runner.log_warning = MagicMock()
    runner.fire_event = MagicMock()

    fl_ctx = MagicMock()
    engine = MagicMock()
    fl_ctx.get_engine.return_value = engine

    client_obj = MagicMock()
    client_obj.to_dict.return_value = {"name": "site-1"}
    engine.get_job_clients.return_value = {"token-1": client_obj}
    engine.start_app_on_server.return_value = ""
    engine.start_client_job.return_value = [MagicMock()]

    job = MagicMock()
    job.job_id = "job-1"
    job.meta = {JobMetaKey.JOB_NAME.value: "hello-pt"}
    job.min_sites = 0  # no minimum by default
    job.required_sites = None  # no required sites by default

    client_sites = {"site-1": MagicMock()}
    return runner, fl_ctx, engine, job, client_sites


def _make_workspace_save_inputs(run_dir, result_root, log_root, audit_root):
    runner = JobRunner(workspace_root="/tmp")
    runner.log_debug = MagicMock()
    runner.log_warning = MagicMock()

    workspace = MagicMock()
    workspace.get_job_archive_dirs.return_value = (run_dir, result_root, log_root, audit_root)

    job_manager = MagicMock()
    # no stored job, so the workspace is archived whole
    job_manager.get_job.return_value = None
    engine = MagicMock()
    engine.get_component.return_value = job_manager

    fl_ctx = MagicMock()
    fl_ctx.get_prop.return_value = "job-1"
    fl_ctx.get_workspace.return_value = workspace
    fl_ctx.get_engine.return_value = engine
    return runner, fl_ctx, job_manager


# ---------------------------------------------------------------------------
# strict flag wiring
# ---------------------------------------------------------------------------


def test_fire_job_lifecycle_event_includes_job_id():
    runner = JobRunner(workspace_root="/tmp")
    runner.fire_event_with_data = MagicMock()
    fl_ctx = MagicMock()

    runner._fire_job_lifecycle_event(EventType.JOB_STARTED, "job-1", fl_ctx)

    runner.fire_event_with_data.assert_called_once_with(
        EventType.JOB_STARTED, fl_ctx, FLContextKey.EVENT_DATA, {JobMetaKey.JOB_ID.value: "job-1"}
    )


def test_lifecycle_event_delivers_explicit_job_id_to_scheduler():
    scheduler = DefaultJobScheduler(max_jobs=5)
    runner = JobRunner(workspace_root="/tmp")

    engine = MagicMock()
    engine.fire_event.side_effect = lambda event_type, ctx: fire_event_to_components(event_type, [scheduler], ctx)
    fl_ctx = FLContextManager(engine=engine).new_context()
    fl_ctx.set_prop(FLContextKey.CURRENT_JOB_ID, "wrong-job")  # racy sticky value

    runner._fire_job_lifecycle_event(EventType.JOB_STARTED, "job-1", fl_ctx)

    assert scheduler.scheduled_jobs == ["job-1"]
    assert fl_ctx.get_prop(FLContextKey.EVENT_DATA) is None  # cleaned up after the fire

    runner._fire_job_lifecycle_event(EventType.JOB_COMPLETED, "job-1", fl_ctx)

    assert scheduler.scheduled_jobs == []


@pytest.mark.parametrize("operation", ["mark_run_aborted", "fail_run"])
def test_job_terminal_operations_do_not_change_other_contexts(operation):
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner._stop_run = MagicMock()
    engine = MagicMock()
    engine.exception_run_processes = {}
    engine.run_processes = {}
    manager = FLContextManager(engine=engine)
    contexts = []
    for job_id in ("job-A", "job-B"):
        ctx = manager.new_context()
        job = MagicMock(job_id=job_id)
        runner.running_jobs[job_id] = job
        if operation == "fail_run":
            assert runner.fail_run(job_id, ProcessExitCode.EXCEPTION, ctx) == ""
        else:
            assert runner.mark_run_aborted(job_id, ctx) == ""
        contexts.append(ctx)

    assert [ctx.get_prop(FLContextKey.CURRENT_JOB_ID) for ctx in contexts] == ["job-A", "job-B"]
    assert manager.new_context().get_prop(FLContextKey.CURRENT_JOB_ID) is None


@patch("nvflare.private.fed.server.job_runner.check_client_replies")
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=False)
def test_start_run_passes_strict_false_when_flag_disabled(mock_get_bool, mock_check_replies):
    mock_check_replies.return_value = []  # no timeouts
    runner, fl_ctx, _engine, job, client_sites = _make_runner_inputs()
    runner._fire_job_lifecycle_event = MagicMock()

    runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)

    mock_get_bool.assert_called_once()
    mock_check_replies.assert_called_once()
    assert mock_check_replies.call_args.kwargs["strict"] is False
    runner._fire_job_lifecycle_event.assert_called_once_with(EventType.JOB_STARTED, "job-1", fl_ctx)


@patch("nvflare.private.fed.server.job_runner.check_client_replies")
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_passes_strict_true_when_flag_enabled(mock_get_bool, mock_check_replies):
    mock_check_replies.return_value = []  # no timeouts
    runner, fl_ctx, _engine, job, client_sites = _make_runner_inputs()

    runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)

    mock_get_bool.assert_called_once()
    mock_check_replies.assert_called_once()
    assert mock_check_replies.call_args.kwargs["strict"] is True


# ---------------------------------------------------------------------------
# timeout exclusion in _start_run
# ---------------------------------------------------------------------------


@patch("nvflare.private.fed.server.job_runner.check_client_replies")
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_proceeds_when_timed_out_clients_within_min_sites(mock_get_bool, mock_check_replies):
    """When some clients time out but active count >= min_sites, job proceeds with a warning."""
    mock_check_replies.return_value = ["site-2"]  # site-2 timed out
    runner, fl_ctx, _engine, job, client_sites = _make_runner_inputs()
    client_sites = {"site-1": MagicMock(), "site-2": MagicMock()}
    job.min_sites = 1  # require at least 1; site-1 is still active

    runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)

    runner.log_warning.assert_called_once()
    warning_msg = runner.log_warning.call_args[0][1]
    assert "site-2" in warning_msg
    assert "timed out" in warning_msg


@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=False)
def test_start_run_non_strict_excludes_timed_out_clients_from_meta(mock_get_bool):
    """Even when strict checking is disabled, JOB_CLIENTS should include only active clients."""
    runner, fl_ctx, engine, job, _client_sites = _make_runner_inputs()

    site1 = MagicMock()
    site1.name = "site-1"
    site1.to_dict.return_value = {"name": "site-1"}

    site2 = MagicMock()
    site2.name = "site-2"
    site2.to_dict.return_value = {"name": "site-2"}

    engine.get_job_clients.return_value = {"token-1": site1, "token-2": site2}

    ok_reply = Message(topic="reply", body="ok")
    ok_reply.set_header(MsgHeader.RETURN_CODE, ReturnCode.OK)
    req1 = Message(topic="req", body="")
    req2 = Message(topic="req", body="")
    engine.start_client_job.return_value = [
        ClientReply(client_token="token-site-1", client_name="site-1", req=req1, reply=ok_reply),
        ClientReply(client_token="token-site-2", client_name="site-2", req=req2, reply=None),
    ]

    client_sites = {"site-1": MagicMock(), "site-2": MagicMock()}
    runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)

    assert job.meta[JobMetaKey.JOB_CLIENTS] == [{"name": "site-1"}]


@patch("nvflare.private.fed.server.job_runner.check_client_replies")
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_raises_when_timed_out_clients_breach_min_sites(mock_get_bool, mock_check_replies):
    """When timeouts cause active count to fall below min_sites, _start_run raises."""
    mock_check_replies.return_value = ["site-1", "site-2"]  # both timed out
    runner, fl_ctx, _engine, job, client_sites = _make_runner_inputs()
    client_sites = {"site-1": MagicMock(), "site-2": MagicMock()}
    job.min_sites = 2  # need at least 2; 0 active after timeouts

    with pytest.raises(RuntimeError, match="min_sites"):
        runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)


@patch("nvflare.private.fed.server.job_runner.check_client_replies")
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_updates_job_clients_meta_after_timeout_exclusion(mock_get_bool, mock_check_replies):
    mock_check_replies.return_value = ["site-2"]
    runner, fl_ctx, engine, job, _client_sites = _make_runner_inputs()

    site1 = MagicMock()
    site1.name = "site-1"
    site1.to_dict.return_value = {"name": "site-1"}

    site2 = MagicMock()
    site2.name = "site-2"
    site2.to_dict.return_value = {"name": "site-2"}

    engine.get_job_clients.return_value = {"token-1": site1, "token-2": site2}
    client_sites = {"site-1": MagicMock(), "site-2": MagicMock()}
    job.min_sites = 1

    runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)

    assert job.meta[JobMetaKey.JOB_CLIENTS] == [{"name": "site-1"}]


@patch("nvflare.private.fed.server.job_runner.check_client_replies")
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_keeps_job_clients_meta_when_no_timeouts(mock_get_bool, mock_check_replies):
    mock_check_replies.return_value = []
    runner, fl_ctx, engine, job, _client_sites = _make_runner_inputs()

    site1 = MagicMock()
    site1.name = "site-1"
    site1.to_dict.return_value = {"name": "site-1"}

    site2 = MagicMock()
    site2.name = "site-2"
    site2.to_dict.return_value = {"name": "site-2"}

    engine.get_job_clients.return_value = {"token-1": site1, "token-2": site2}
    client_sites = {"site-1": MagicMock(), "site-2": MagicMock()}

    runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)

    assert job.meta[JobMetaKey.JOB_CLIENTS] == [{"name": "site-1"}, {"name": "site-2"}]


@patch("nvflare.private.fed.server.job_runner.check_client_replies")
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_sets_job_clients_meta_before_start_client_job(mock_get_bool, mock_check_replies):
    mock_check_replies.return_value = []
    runner, fl_ctx, engine, job, _client_sites = _make_runner_inputs()

    site1 = MagicMock()
    site1.name = "site-1"
    site1.to_dict.return_value = {"name": "site-1"}

    site2 = MagicMock()
    site2.name = "site-2"
    site2.to_dict.return_value = {"name": "site-2"}

    engine.get_job_clients.return_value = {"token-1": site1, "token-2": site2}

    seen_job_clients_meta = {}

    def _start_client_job_side_effect(passed_job, passed_client_sites, passed_fl_ctx):
        seen_job_clients_meta["value"] = passed_job.meta.get(JobMetaKey.JOB_CLIENTS)
        return [MagicMock()]

    engine.start_client_job.side_effect = _start_client_job_side_effect

    client_sites = {"site-1": MagicMock(), "site-2": MagicMock()}
    runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)

    assert seen_job_clients_meta["value"] == [{"name": "site-1"}, {"name": "site-2"}]


@pytest.mark.parametrize(
    ("section", "file_name"),
    [(SystemConfigs.STARTUP_CONF, "fed_server.json"), (SystemConfigs.RESOURCES_CONF, "resources.json")],
)
def test_job_cert_valid_days_read_from_server_config(tmp_path, section, file_name):
    (tmp_path / file_name).write_text(json.dumps({ConfigVarName.JOB_CERT_VALID_DAYS: 7}))
    ConfigService.reset()
    ConfigService.initialize(section_files={section: file_name}, config_path=[str(tmp_path)])
    try:
        assert JobRunner(workspace_root=str(tmp_path)).job_cert_valid_days == 7
    finally:
        ConfigService.reset()


def test_job_completion_reports_unsupported_archiving_without_retrying(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    runner, ctx, job_manager = _make_workspace_save_inputs(*([str(run_dir)] * 4))
    runner.fire_event = MagicMock()
    runner.log_error = MagicMock()
    runner.log_exception = MagicMock()
    engine = ctx.get_engine.return_value
    engine.run_processes = {}
    engine.exception_run_processes = {}
    engine.new_context.side_effect = lambda: nullcontext(ctx)
    job = MagicMock(job_id="job-1", run_aborted=True)
    runner.running_jobs = {"job-1": job}
    runner.ask_to_stop = False
    with (
        _patch_workspace_archive(side_effect=ArchivePlatformUnsupported("no-follow operations unavailable")) as (
            archive,
            remove_sources,
        ),
        _patch_job_runner_sleep(lambda _: setattr(runner, "ask_to_stop", True)),
    ):
        runner._job_complete_process(engine)

    archive.assert_called_once()
    remove_sources.assert_not_called()
    runner.log_exception.assert_not_called()
    assert "Workspace sources were retained" in runner.log_error.call_args.args[1]
    job_manager.set_status.assert_called_once_with("job-1", RunStatus.FINISHED_ABORTED, ctx)
    assert run_dir.is_dir()


def test_job_complete_process_retries_cleanup_without_resaving_workspace(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    runner, completion_ctx, job_manager = _make_workspace_save_inputs(*([str(run_dir)] * 4))
    runner.fire_event = MagicMock()
    runner.log_exception = MagicMock()
    runner.ask_to_stop = False
    job_manager.save_workspace.return_value = "/store/job-1/workspace"

    engine = completion_ctx.get_engine.return_value
    engine.run_processes = {}
    engine.exception_run_processes = {}
    engine.new_context.side_effect = [nullcontext(completion_ctx), nullcontext(completion_ctx)]

    job = MagicMock()
    job.job_id = "job-1"
    job.run_aborted = True
    runner.running_jobs = {"job-1": job}

    cleanup_attempts = 0

    def _fail_cleanup_once(_path):
        nonlocal cleanup_attempts
        cleanup_attempts += 1
        if cleanup_attempts == 1:
            raise PermissionError("denied")
        run_dir.rmdir()

    sleep_count = 0

    def _stop_after_second_pass(_):
        nonlocal sleep_count
        sleep_count += 1
        if sleep_count == 2:
            runner.ask_to_stop = True

    with (
        patch("nvflare.private.fed.server.job_archive.shutil.rmtree", side_effect=_fail_cleanup_once),
        _patch_job_runner_sleep(_stop_after_second_pass),
    ):
        runner._job_complete_process(engine)

    job_manager.save_workspace.assert_called_once_with("job-1", [str(run_dir)], completion_ctx)
    job_manager.set_status.assert_called_once_with("job-1", RunStatus.FINISHED_ABORTED, completion_ctx)
    runner.log_exception.assert_called_once()
    assert cleanup_attempts == 2
    assert not run_dir.exists()


def test_job_complete_process_publishes_status_after_persistent_cleanup_failure(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    runner, completion_ctx, job_manager = _make_workspace_save_inputs(*([str(run_dir)] * 4))
    runner.fire_event = MagicMock()
    runner.log_error = MagicMock()
    runner.log_exception = MagicMock()
    runner.ask_to_stop = False
    job_manager.save_workspace.return_value = "/store/job-1/workspace"

    engine = completion_ctx.get_engine.return_value
    engine.run_processes = {}
    engine.exception_run_processes = {}
    engine.new_context.side_effect = [nullcontext(completion_ctx), nullcontext(completion_ctx)]

    job = MagicMock()
    job.job_id = "job-1"
    job.run_aborted = True
    runner.running_jobs = {"job-1": job}

    sleep_count = 0

    def _stop_after_second_pass(_):
        nonlocal sleep_count
        sleep_count += 1
        if sleep_count == 2:
            runner.ask_to_stop = True

    with (
        patch("nvflare.private.fed.server.job_archive.shutil.rmtree", side_effect=PermissionError("denied")) as rmtree,
        patch(
            "nvflare.private.fed.server.job_runner.time",
            **{"sleep.side_effect": _stop_after_second_pass, "monotonic.side_effect": [0.0, 60.0]},
        ),
    ):
        runner._job_complete_process(engine)

    job_manager.save_workspace.assert_called_once_with("job-1", [str(run_dir)], completion_ctx)
    assert rmtree.call_args_list == [call(str(run_dir)), call(str(run_dir))]
    runner.log_exception.assert_called_once()
    runner.log_error.assert_called_once_with(
        completion_ctx,
        "Workspace cleanup for finished job (job-1) kept failing for 60 seconds; publishing terminal status with "
        "archived artifacts: PermissionError: denied",
    )
    job_manager.set_status.assert_called_once_with("job-1", RunStatus.FINISHED_ABORTED, completion_ctx)
    assert runner.fire_event.call_args_list == [
        call(EventType.JOB_ABORTED, completion_ctx),
        call(EventType.JOB_COMPLETED, completion_ctx),
    ]
    assert "job-1" not in runner.running_jobs
    assert "job-1" not in runner._finished_job_states
    assert run_dir.exists()


def test_job_complete_process_saves_workspace_before_publishing_aborted_status():
    runner = JobRunner(workspace_root="/tmp")
    runner._fire_job_lifecycle_event = MagicMock()
    runner.log_debug = MagicMock()
    runner.ask_to_stop = False

    engine = MagicMock()
    engine.run_processes = {}
    engine.exception_run_processes = {}

    job_manager = MagicMock()
    engine.get_component.return_value = job_manager

    completion_ctx = MagicMock()
    engine.new_context.return_value = nullcontext(completion_ctx)

    job = MagicMock()
    job.job_id = "job-1"
    job.run_aborted = True
    runner.running_jobs = {"job-1": job}

    parent = MagicMock()
    parent.attach_mock(job_manager.set_status, "set_status")
    parent.attach_mock(runner._fire_job_lifecycle_event, "fire_job_lifecycle_event")

    def _stop_after_first_pass(_):
        runner.ask_to_stop = True

    with _patch_workspace_archive() as (archive, remove_sources), _patch_job_runner_sleep(_stop_after_first_pass):
        parent.attach_mock(archive, "archive_workspace")
        parent.attach_mock(remove_sources, "remove_archive_sources")
        runner._job_complete_process(engine)

    workspace = completion_ctx.get_workspace.return_value
    completion_ctx.set_prop.assert_called_once_with(FLContextKey.CURRENT_JOB_ID, "job-1", sticky=False)
    assert parent.mock_calls == [
        call.archive_workspace(job_manager, workspace, "job-1", set(), completion_ctx),
        call.remove_archive_sources(workspace, "job-1"),
        call.set_status("job-1", RunStatus.FINISHED_ABORTED, completion_ctx),
        call.fire_job_lifecycle_event(EventType.JOB_ABORTED, "job-1", completion_ctx),
        call.fire_job_lifecycle_event(EventType.JOB_COMPLETED, "job-1", completion_ctx),
    ]
    engine.remove_exception_process.assert_called_once_with("job-1")
    assert "job-1" not in runner.running_jobs


def test_job_complete_process_archives_with_the_running_jobs_client_names():
    runner = JobRunner(workspace_root="/tmp")
    runner.fire_event = MagicMock()
    runner.log_debug = MagicMock()
    runner.ask_to_stop = False
    engine = MagicMock()
    engine.run_processes = {}
    engine.exception_run_processes = {}
    completion_ctx = MagicMock()
    engine.new_context.return_value = nullcontext(completion_ctx)
    # the job's clients are known to the running job only; the stored job meta lacks them
    job = MagicMock(job_id="job-1", run_aborted=True)
    job.meta = {JobMetaKey.JOB_CLIENTS: [{"name": "site-1"}, {"name": "site-2"}]}
    runner.running_jobs = {"job-1": job}

    with (
        _patch_workspace_archive() as (archive, _remove_sources),
        _patch_job_runner_sleep(lambda _: setattr(runner, "ask_to_stop", True)),
    ):
        runner._job_complete_process(engine)

    assert archive.call_args_list == [_archive_call(engine, completion_ctx, client_names={"site-1", "site-2"})]


def test_get_finished_job_status_maps_aborted_launcher_return_code_to_finished_aborted():
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner.abort_client_run = MagicMock()

    engine = MagicMock()
    engine.client_manager.clients = {}
    engine.exception_run_processes = {
        "job-1": {
            RunProcessKey.PARTICIPANTS: {},
            RunProcessKey.PROCESS_RETURN_CODE: JobReturnCode.ABORTED,
        }
    }

    job = MagicMock()
    job.job_id = "job-1"
    job_manager = MagicMock()
    fl_ctx = MagicMock()

    status = runner._get_finished_job_status(engine, job, fl_ctx)

    assert status == RunStatus.FINISHED_ABORTED
    job_manager.set_status.assert_not_called()
    runner.abort_client_run.assert_called_once_with("job-1", [], fl_ctx)


@pytest.mark.parametrize(
    "failure_code, expected_status",
    [
        (ProcessExitCode.CONFIG_ERROR, RunStatus.FINISHED_EXECUTION_EXCEPTION),
        (ProcessExitCode.EXCEPTION, RunStatus.FINISHED_EXECUTION_EXCEPTION),
        (JobReturnCode.EXECUTION_ERROR, RunStatus.FINISHED_EXECUTION_EXCEPTION),
        (ProcessExitCode.INFRASTRUCTURE_ERROR, RunStatus.FINISHED_ABNORMAL),
    ],
)
def test_get_finished_job_status_maps_failure_return_code(failure_code, expected_status):
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner.abort_client_run = MagicMock()

    engine = MagicMock()
    engine.client_manager.clients = {}
    engine.exception_run_processes = {
        "job-1": {
            RunProcessKey.PARTICIPANTS: {},
            RunProcessKey.PROCESS_RETURN_CODE: failure_code,
        }
    }

    job = MagicMock()
    job.job_id = "job-1"
    job_manager = MagicMock()
    fl_ctx = MagicMock()

    status = runner._get_finished_job_status(engine, job, fl_ctx)

    assert status == expected_status
    job_manager.set_status.assert_not_called()
    runner.abort_client_run.assert_called_once_with("job-1", [], fl_ctx)


@pytest.mark.parametrize(
    "failure_code",
    [
        ProcessExitCode.CONFIG_ERROR,
        ProcessExitCode.EXCEPTION,
        ProcessExitCode.UNSAFE_COMPONENT,
        JobReturnCode.EXECUTION_ERROR,
    ],
)
def test_get_finished_job_status_exception_return_code_overrides_clean_sj_finish(failure_code):
    """fail_run sets PROCESS_RETURN_CODE=EXCEPTION before _stop_run aborts the SJ.
    The SJ's finally clause then sends UPDATE_RUN_STATUS with execution_error=False
    and PROCESS_FINISHED=True. The EXCEPTION code must still win so list_jobs shows
    FINISHED:EXECUTION_EXCEPTION rather than FINISHED:COMPLETED.
    """
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner.abort_client_run = MagicMock()

    engine = MagicMock()
    engine.client_manager.clients = {}
    engine.exception_run_processes = {
        "job-1": {
            RunProcessKey.PARTICIPANTS: {},
            RunProcessKey.PROCESS_RETURN_CODE: failure_code,
            RunProcessKey.PROCESS_FINISHED: True,
            RunProcessKey.PROCESS_EXE_ERROR: False,
        }
    }

    job = MagicMock()
    job.job_id = "job-1"
    job_manager = MagicMock()
    fl_ctx = MagicMock()

    status = runner._get_finished_job_status(engine, job, fl_ctx)

    assert status == RunStatus.FINISHED_EXECUTION_EXCEPTION
    job_manager.set_status.assert_not_called()


def test_fail_run_records_exception_process_without_setting_aborted_status():
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner._stop_run = MagicMock()

    engine = MagicMock()
    engine.lock = MagicMock()
    engine.run_processes = {"job-1": {RunProcessKey.PARTICIPANTS: {}}}
    engine.exception_run_processes = {}
    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value = engine

    job = MagicMock()
    job.job_id = "job-1"
    runner.running_jobs = {"job-1": job}

    assert runner.fail_run("job-1", ProcessExitCode.EXCEPTION, fl_ctx) == ""

    engine.lock.__enter__.assert_called_once()
    assert engine.exception_run_processes["job-1"][RunProcessKey.PROCESS_RETURN_CODE] == ProcessExitCode.EXCEPTION
    runner._stop_run.assert_called_once_with("job-1", fl_ctx)
    fl_ctx.set_prop.assert_called_once_with(FLContextKey.CURRENT_JOB_ID, "job-1", sticky=False)


def test_fail_run_preserves_existing_exception_process_entry_under_engine_lock():
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner._stop_run = MagicMock()

    live_run_process = {RunProcessKey.PARTICIPANTS: {"token-1": MagicMock()}}
    existing_exception_process = {
        RunProcessKey.PARTICIPANTS: {},
        RunProcessKey.PROCESS_RETURN_CODE: JobReturnCode.ABORTED,
    }
    engine = MagicMock()
    engine.lock = MagicMock()
    engine.run_processes = {"job-1": live_run_process}
    engine.exception_run_processes = {"job-1": existing_exception_process}
    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value = engine

    job = MagicMock()
    job.job_id = "job-1"
    runner.running_jobs = {"job-1": job}

    assert runner.fail_run("job-1", ProcessExitCode.EXCEPTION, fl_ctx) == ""

    engine.lock.__enter__.assert_called_once()
    assert engine.exception_run_processes["job-1"] is existing_exception_process
    assert existing_exception_process[RunProcessKey.PROCESS_RETURN_CODE] == ProcessExitCode.EXCEPTION
    assert live_run_process.get(RunProcessKey.PROCESS_RETURN_CODE) is None


@pytest.mark.parametrize(
    "first_code, second_code, expected_code",
    [
        (ProcessExitCode.INFRASTRUCTURE_ERROR, ProcessExitCode.EXCEPTION, ProcessExitCode.INFRASTRUCTURE_ERROR),
        (ProcessExitCode.EXCEPTION, ProcessExitCode.INFRASTRUCTURE_ERROR, ProcessExitCode.INFRASTRUCTURE_ERROR),
        (ProcessExitCode.EXCEPTION, JobReturnCode.ABORTED, ProcessExitCode.EXCEPTION),
        (JobReturnCode.ABORTED, ProcessExitCode.EXCEPTION, ProcessExitCode.EXCEPTION),
    ],
)
def test_fail_run_preserves_failure_precedence(first_code, second_code, expected_code):
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner._stop_run = MagicMock()

    run_process = {
        RunProcessKey.PARTICIPANTS: {},
        RunProcessKey.PROCESS_RETURN_CODE: first_code,
    }
    engine = MagicMock()
    engine.lock = MagicMock()
    engine.exception_run_processes = {"job-1": run_process}
    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value = engine
    runner.running_jobs = {"job-1": MagicMock()}

    assert runner.fail_run("job-1", second_code, fl_ctx) == ""

    assert run_process[RunProcessKey.PROCESS_RETURN_CODE] == expected_code


def test_client_outcome_tracking_api():
    runner = JobRunner(workspace_root="/tmp")
    runner._pending_client_outcomes = {"job-1": {"site-1", "site-2"}, "job-2": set()}

    assert runner.get_client_outcome_jobs() == {"job-1", "job-2"}
    assert runner.get_client_outcome_jobs("site-1") == {"job-1"}
    assert runner.is_client_outcome_pending("job-1", "site-1")
    runner.resolve_client_outcome("job-1", "site-1")
    assert not runner.is_client_outcome_pending("job-1", "site-1")


def test_stop_run_does_not_publish_terminal_status_before_completion():
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner.fire_event = MagicMock()
    runner._stop_run = MagicMock()

    fl_ctx = MagicMock()

    job = MagicMock()
    job.job_id = "job-1"
    job.run_aborted = False
    runner.running_jobs = {"job-1": job}

    assert runner.stop_run("job-1", fl_ctx) == ""

    runner._stop_run.assert_called_once_with("job-1", fl_ctx)
    assert job.run_aborted is True
    fl_ctx.get_engine.assert_not_called()
    runner.fire_event.assert_not_called()


def test_stop_all_runs_logs_info_for_untracked_run_process():
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner._stop_run = MagicMock()

    engine = MagicMock()
    engine.run_processes = {"job-1": {}}
    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value = engine
    runner.running_jobs = {}

    runner.stop_all_runs(fl_ctx)

    runner._stop_run.assert_called_once_with("job-1", fl_ctx)
    assert runner.log_info.call_args_list == [
        call(fl_ctx, "Job job-1 is not running. It can not be stopped."),
        call(fl_ctx, "Stop all the running jobs."),
    ]
    assert runner.ask_to_stop is True


def test_mark_run_aborted_logs_info_when_job_not_running():
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    fl_ctx = MagicMock()
    runner.running_jobs = {}

    msg = runner.mark_run_aborted("job-1", fl_ctx)

    assert msg == "Job job-1 is not running."
    runner.log_info.assert_called_once_with(fl_ctx, "Job job-1 is not running. It can not be stopped.")


def test_fail_run_ignores_job_already_finalized():
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner._stop_run = MagicMock()

    engine = MagicMock()
    engine.lock = MagicMock()
    engine.run_processes = {}
    engine.exception_run_processes = {}
    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value = engine
    runner.running_jobs = {}

    msg = runner.fail_run("job-1", ProcessExitCode.EXCEPTION, fl_ctx)

    assert msg == "Job job-1 is not running."
    runner.log_info.assert_called_once_with(fl_ctx, "Job job-1 is not running. It can not be failed.")
    runner._stop_run.assert_not_called()
    assert "job-1" not in engine.exception_run_processes


def test_fail_run_skips_outcome_wait_and_cancels_immediately():
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner._stop_run = MagicMock()
    runner._pending_client_outcomes = {"job-1": {"site-1", "site-2"}}
    runner._client_outcome_deadlines = {"job-1": 123.0}

    engine = MagicMock()
    engine.lock = MagicMock()
    engine.run_processes = {
        "job-1": {
            RunProcessKey.PARTICIPANTS: {},
        }
    }
    engine.exception_run_processes = {}
    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value = engine
    job = MagicMock(job_id="job-1")
    runner.running_jobs = {"job-1": job}

    assert runner.fail_run("job-1", ProcessExitCode.EXCEPTION, fl_ctx) == ""

    assert "job-1" not in runner._pending_client_outcomes
    assert runner._client_outcome_deadlines["job-1"] == 123.0  # A failure cannot extend an existing deadline.
    runner._stop_run.assert_called_once_with("job-1", fl_ctx)


@pytest.mark.parametrize(
    "failure, report_at, timeout, previous_deadline, finish_at",
    [
        ("server-exit", 7, 900, None, 7),
        ("server-error", None, 900, None, 20),
        ("user-abort", 0, 900, None, 0),
        ("user-abort", 8, 900, None, 8),
        ("launcher-abort", None, 3, None, 3),
        ("server-exit", None, 900, 5, 5),
        ("user-abort", None, 0, None, 0),
    ],
)
def test_failed_jobs_archive_reports_until_complete_or_deadline(
    tmp_path, failure, report_at, timeout, previous_deadline, finish_at
):
    run_dir = tmp_path / "job-1"
    archive = tmp_path / "workspace.zip"
    runner, completion_ctx, job_manager = _make_workspace_save_inputs(*([str(run_dir)] * 4))
    job_manager.save_workspace.side_effect = lambda jid, folders, ctx: zip_directory_to_file(folders[0], "", archive)
    runner.client_outcome_wait_timeout = timeout
    runner.fire_event = MagicMock()
    runner.log_info = MagicMock()
    clock = ManualClock(now=0)
    runner.abort_client_run = MagicMock(side_effect=lambda *_: clock.advance(2))
    runner._accept_server_resource_report = MagicMock()
    runner.resource_stats.start_job("job-1", ["site-1", "site-2", "never-launched"], run_dir)
    runner.resource_stats.disable_clients("job-1", ["never-launched"])

    def report(site):
        data = json.dumps(_participant_summary(participant_name=site)).encode()
        assert runner.accept_client_resource_report("job-1", site, {"participant_summary": data}) == "accepted"

    report("site-2")
    if report_at == 0:
        report("site-1")
    engine = completion_ctx.get_engine.return_value
    engine.run_processes = {}
    engine.client_manager.clients = {"token": MagicMock()}
    engine.client_manager.clients["token"].name = "site-1"
    failure_process = {RunProcessKey.PARTICIPANTS: engine.client_manager.clients}
    if failure == "server-error":
        failure_process.update({RunProcessKey.PROCESS_FINISHED: True, RunProcessKey.PROCESS_EXE_ERROR: True})
    elif failure == "launcher-abort":
        failure_process[RunProcessKey.PROCESS_RETURN_CODE] = JobReturnCode.ABORTED
    else:
        failure_process[RunProcessKey.PROCESS_RETURN_CODE] = ProcessExitCode.EXCEPTION
    engine.exception_run_processes = {} if failure == "user-abort" else {"job-1": failure_process}
    engine.new_context.return_value = nullcontext(completion_ctx)
    runner.running_jobs = {"job-1": MagicMock(job_id="job-1", run_aborted=failure == "user-abort")}
    if previous_deadline is not None:
        runner._client_outcome_deadlines["job-1"] = previous_deadline

    def poll(seconds):
        assert seconds == 1.0
        if failure != "user-abort":
            runner.abort_client_run.assert_called_once_with("job-1", ["site-1"], completion_ctx)
        if job_manager.set_status.called:
            assert clock.monotonic() == finish_at
            runner.ask_to_stop = True
            return
        assert clock.monotonic() < finish_at
        assert not archive.exists()
        runner.fire_event.assert_not_called()
        clock.advance(seconds)
        if clock.monotonic() == report_at:
            report("site-1")

    with patch(
        "nvflare.private.fed.server.job_runner.time",
        **{"sleep.side_effect": poll, "monotonic.side_effect": clock.monotonic},
    ):
        runner._job_complete_process(engine)

    expected = (
        RunStatus.FINISHED_ABORTED
        if failure in ("user-abort", "launcher-abort")
        else RunStatus.FINISHED_EXECUTION_EXCEPTION
    )
    job_manager.set_status.assert_called_once_with("job-1", expected, completion_ctx)
    job_manager.save_workspace.assert_called_once()
    summary = WorkspaceResourceStatsReader(archive).read_resource_summary()
    sites = {p["participant_name"]: p for p in summary["participants"]}
    assert sites["site-2"]["resource_utilization"] == _participant_summary()["resource_utilization"]
    assert sites["never-launched"]["status"] == "disabled"
    if report_at is None:
        assert sites["site-1"]["status"] == "missing"
    else:
        assert sites["site-1"]["resource_utilization"] == _participant_summary()["resource_utilization"]
    assert "job-1" not in runner.running_jobs
    assert "job-1" not in runner._client_outcome_deadlines


def test_job_complete_process_keeps_client_outcome_barrier_for_clean_unknown_return_code():
    runner = JobRunner(workspace_root="/tmp")
    runner.ask_to_stop = False

    engine = MagicMock()
    engine.run_processes = {}
    engine.exception_run_processes = {
        "job-1": {
            RunProcessKey.PROCESS_RETURN_CODE: JobReturnCode.UNKNOWN,
            RunProcessKey.PROCESS_FINISHED: True,
            RunProcessKey.PROCESS_EXE_ERROR: False,
        }
    }
    job_manager = MagicMock()
    engine.get_component.return_value = job_manager

    runner.running_jobs = {"job-1": MagicMock(job_id="job-1", run_aborted=False)}
    runner._pending_client_outcomes = {"job-1": {"site-1"}}

    def _stop_after_first_pass(_):
        runner.ask_to_stop = True

    with _patch_job_runner_sleep(_stop_after_first_pass):
        runner._job_complete_process(engine)

    job_manager.set_status.assert_not_called()
    assert runner._pending_client_outcomes["job-1"] == {"site-1"}


def test_aborted_launcher_without_statistics_finishes_while_another_job_waits(tmp_path):
    runner = JobRunner(workspace_root="/tmp")
    runner.fire_event = MagicMock()
    runner.log_debug = MagicMock()
    runner.log_info = MagicMock()
    runner.abort_client_run = MagicMock()
    runner.ask_to_stop = False

    engine = MagicMock()
    engine.run_processes = {}
    engine.client_manager.clients = {}
    engine.exception_run_processes = {
        "job-1": {
            RunProcessKey.PARTICIPANTS: {},
            RunProcessKey.PROCESS_RETURN_CODE: JobReturnCode.ABORTED,
        }
    }

    job_manager = MagicMock()
    engine.get_component.return_value = job_manager

    completion_ctx = MagicMock()
    engine.new_context.return_value = nullcontext(completion_ctx)

    runner.resource_stats.start_job("waiting", ["site-1"], tmp_path / "waiting")
    runner.running_jobs = {
        "waiting": MagicMock(job_id="waiting", run_aborted=True),
        "job-1": MagicMock(job_id="job-1", run_aborted=False),
    }
    runner._pending_client_outcomes = {"job-1": {"site-1"}}

    def _stop_after_first_pass(_):
        runner.ask_to_stop = True

    with _patch_workspace_archive() as (archive, _), _patch_job_runner_sleep(_stop_after_first_pass):
        runner._job_complete_process(engine)

    assert archive.call_args_list == [_archive_call(engine, completion_ctx)]
    job_manager.set_status.assert_called_once_with("job-1", RunStatus.FINISHED_ABORTED, completion_ctx)
    assert runner.fire_event.call_args_list == [
        call(EventType.JOB_ABORTED, completion_ctx),
        call(EventType.JOB_COMPLETED, completion_ctx),
    ]
    engine.remove_exception_process.assert_called_once_with("job-1")
    assert set(runner.running_jobs) == {"waiting"}


@patch("nvflare.private.fed.server.job_runner.ConfigService.get_float_var", return_value=2.0)
def test_job_complete_process_finalizes_server_outcome_after_client_outcome_grace(mock_get_float):
    runner = JobRunner(workspace_root="/tmp")
    runner.fire_event = MagicMock()
    runner.logger = MagicMock()
    runner.log_debug = MagicMock()
    runner.ask_to_stop = False

    engine = MagicMock()
    engine.run_processes = {}
    engine.exception_run_processes = {}
    job_manager = MagicMock()
    engine.get_component.return_value = job_manager
    completion_ctx = MagicMock()
    engine.new_context.return_value = nullcontext(completion_ctx)

    job = MagicMock(job_id="job-1", run_aborted=False)
    runner.running_jobs = {"job-1": job}
    runner._pending_client_outcomes = {"job-1": {"site-1"}}

    sleep_count = 0

    def _stop_after_second_pass(_):
        nonlocal sleep_count
        sleep_count += 1
        if sleep_count == 2:
            runner.ask_to_stop = True

    with (
        _patch_workspace_archive(),
        patch(
            "nvflare.private.fed.server.job_runner.time",
            **{"sleep.side_effect": _stop_after_second_pass, "monotonic.side_effect": [0.0, 2.0]},
        ),
    ):
        runner._job_complete_process(engine)

    mock_get_float.assert_called_once()
    job_manager.set_status.assert_called_once_with("job-1", RunStatus.FINISHED_COMPLETED, completion_ctx)
    assert "site-1" in runner.logger.warning.call_args[0][0]
    assert "job-1" not in runner._client_outcome_deadlines


@pytest.mark.parametrize("failure", ["assembly", "serialization"])
def test_bad_server_handoff_preserves_client_reports_at_job_completion(tmp_path, failure):
    runner = JobRunner(workspace_root=str(tmp_path))
    runner.fire_event = MagicMock()
    runner.log_debug = MagicMock()
    runner.log_exception = MagicMock()
    run_dir = tmp_path / "run_job-1"
    runner.resource_stats.start_job("job-1", ["site-1"], run_dir)
    client = _participant_summary()
    assert (
        runner.accept_client_resource_report("job-1", "site-1", {"participant_summary": json.dumps(client).encode()})
        == "accepted"
    )
    runner.bind_server_resource_generation("job-1", "server-launch")
    handoff = {**_participant_summary(participant_name="server"), "launch_generation": "server-launch"}
    path = write_terminal_handoff(run_dir, handoff, launch_generation="server-launch")
    if failure == "assembly":
        del handoff["issues"]
    else:
        handoff["resource_utilization"]["cpu_consumed"]["cpu_seconds"] = float("inf")
    path.write_text(json.dumps(handoff))

    engine = MagicMock()
    engine.run_processes = {}
    engine.exception_run_processes = {}
    completion_ctx = MagicMock()
    completion_ctx.get_workspace.return_value.get_run_dir.return_value = str(run_dir)
    engine.new_context.return_value = nullcontext(completion_ctx)
    runner.running_jobs = {"job-1": MagicMock(job_id="job-1", run_aborted=False)}

    with (
        _patch_workspace_archive() as (archive, _),
        _patch_job_runner_sleep(lambda _: setattr(runner, "ask_to_stop", True)),
    ):
        runner._job_complete_process(engine)

    summary = json.loads((run_dir / "resource_stats" / "resource_summary.json").read_text())
    entries = {entry["participant_name"]: entry for entry in summary["participants"]}
    assert entries["site-1"]["resource_utilization"] == _participant_summary()["resource_utilization"]
    assert "status" not in entries["site-1"]
    assert entries["server"]["status"] == "missing"
    assert entries["site-1"]["reported_at"] == client["reported_at"]
    assert not path.exists()
    assert archive.call_args_list == [_archive_call(engine, completion_ctx)]
    engine.get_component.return_value.set_status.assert_called_once_with(
        "job-1", RunStatus.FINISHED_COMPLETED, completion_ctx
    )
    assert "job-1" not in runner.running_jobs


def test_job_complete_process_contains_resource_stats_finalization_write_failure():
    runner = JobRunner(workspace_root="/tmp")
    runner.fire_event = MagicMock()
    runner.log_debug = MagicMock()
    runner.log_exception = MagicMock()
    runner._accept_server_resource_report = MagicMock()
    runner._fire_job_lifecycle_event = MagicMock()
    runner.ask_to_stop = False
    runner.resource_stats.has_job = MagicMock(return_value=True)
    runner.resource_stats.finalize_job = MagicMock(side_effect=OSError("disk full"))
    runner.resource_stats.discard_job_artifacts = MagicMock()

    engine = MagicMock()
    engine.run_processes = {}
    engine.exception_run_processes = {}
    parent_cell = engine.get_cell.return_value
    parent_cell.get_fqcn.return_value = "server"
    parent_cell.get_traffic_stats.return_value = {"server.job-1": {"sent": 1, "received": 2}}
    parent_cell.pop_traffic_stats.side_effect = RuntimeError("counter unavailable")
    job_manager = MagicMock()
    engine.get_component.return_value = job_manager
    completion_ctx = MagicMock()
    engine.new_context.return_value = nullcontext(completion_ctx)

    job = MagicMock(job_id="job-1", run_aborted=True)
    job.meta = {}
    runner.running_jobs = {"job-1": job}

    def _stop_after_first_pass(_):
        runner.ask_to_stop = True

    with _patch_workspace_archive() as (archive, _), _patch_job_runner_sleep(_stop_after_first_pass) as clock:
        runner._job_complete_process(engine)

    runner.resource_stats.finalize_job.assert_called_once_with("job-1")
    clock.sleep.assert_called_once_with(1.0)
    runner._accept_server_resource_report.assert_called_once_with("job-1", completion_ctx)
    runner.resource_stats.discard_job_artifacts.assert_called_once_with("job-1")
    assert archive.call_args_list == [_archive_call(engine, completion_ctx)]
    job_manager.set_status.assert_called_once_with("job-1", RunStatus.FINISHED_ABORTED, completion_ctx)
    runner._fire_job_lifecycle_event.assert_has_calls(
        [
            call(EventType.JOB_ABORTED, "job-1", completion_ctx),
            call(EventType.JOB_COMPLETED, "job-1", completion_ctx),
        ]
    )
    assert "Failed to finalize resource statistics" in runner.log_exception.call_args[0][1]
    parent_cell.pop_traffic_stats.assert_called_once_with("server.job-1")


@pytest.mark.parametrize("aborted", [False, True])
def test_job_completion_retires_parent_peers_after_final_report_archive_and_status(aborted):
    order = []
    runner = JobRunner(workspace_root="/tmp")
    runner.fire_event = MagicMock()
    runner.log_debug = MagicMock()
    runner._get_finished_job_status = MagicMock(return_value=RunStatus.FINISHED_COMPLETED)
    runner._accept_server_resource_report = MagicMock(side_effect=lambda *_args: order.append("accept"))
    runner.resource_stats = MagicMock()
    runner.resource_stats.has_missing_client_reports.return_value = False
    runner.resource_stats.finalize_job.side_effect = lambda *_args: order.append("finalize")
    participants = [{"name": "site-1", "fqcn": "relay-1.site-1"}]
    job = MagicMock(job_id="job-1", run_aborted=aborted)
    job.meta = {JobMetaKey.JOB_CLIENTS: participants}
    runner.running_jobs = {"job-1": job}
    engine = MagicMock()
    engine.run_processes = {}
    engine.exception_run_processes = {}
    job_manager = engine.get_component.return_value
    job_manager.set_status.side_effect = lambda *_args: order.append("status")
    engine.new_context.return_value = nullcontext(MagicMock())

    def retire_before_unregister(cell, job_id, sites):
        assert cell is engine.get_cell.return_value
        assert sites is participants
        assert job_id in runner.running_jobs
        order.append("retire")

    def archive(*_args):
        order.append("archive")
        return DEFAULT

    with (
        _patch_workspace_archive(side_effect=archive),
        _patch_job_runner_sleep(lambda _seconds: setattr(runner, "ask_to_stop", True)),
        patch("nvflare.private.fed.server.job_runner.retire_job_traffic", side_effect=retire_before_unregister),
    ):
        runner._job_complete_process(engine)

    assert order == ["accept", "finalize", "archive", "status", "retire"]
    assert "job-1" not in runner.running_jobs


def test_job_complete_process_keeps_processing_jobs_when_save_workspace_fails():
    runner = JobRunner(workspace_root="/tmp")
    runner.fire_event = MagicMock()
    runner.log_debug = MagicMock()
    runner.log_exception = MagicMock()
    runner.ask_to_stop = False

    engine = MagicMock()
    engine.run_processes = {}
    engine.exception_run_processes = {}

    job_manager = MagicMock()
    engine.get_component.return_value = job_manager

    first_ctx = MagicMock()
    second_ctx = MagicMock()
    engine.new_context.side_effect = [nullcontext(first_ctx), nullcontext(second_ctx)]

    first_job = MagicMock()
    first_job.job_id = "job-1"
    first_job.run_aborted = True
    second_job = MagicMock()
    second_job.job_id = "job-2"
    second_job.run_aborted = True
    runner.running_jobs = {"job-1": first_job, "job-2": second_job}

    def _stop_after_first_pass(_):
        runner.ask_to_stop = True

    with (
        _patch_workspace_archive(side_effect=[RuntimeError("storage unavailable"), DEFAULT]) as (archive, _),
        _patch_job_runner_sleep(_stop_after_first_pass),
    ):
        runner._job_complete_process(engine)

    assert archive.call_args_list == [
        _archive_call(engine, first_ctx, "job-1"),
        _archive_call(engine, second_ctx, "job-2"),
    ]
    runner.log_exception.assert_called_once()
    job_manager.set_status.assert_called_once_with("job-2", RunStatus.FINISHED_ABORTED, second_ctx)
    assert runner.fire_event.call_args_list == [
        call(EventType.JOB_ABORTED, second_ctx),
        call(EventType.JOB_COMPLETED, second_ctx),
    ]
    engine.remove_exception_process.assert_called_once_with("job-2")
    assert "job-1" in runner.running_jobs
    assert "job-2" not in runner.running_jobs


def test_job_complete_process_retries_save_without_recomputing_finished_status():
    runner = JobRunner(workspace_root="/tmp")
    runner.fire_event = MagicMock()
    runner.log_debug = MagicMock()
    runner.log_info = MagicMock()
    runner.log_exception = MagicMock()
    runner.abort_client_run = MagicMock()
    runner.ask_to_stop = False

    engine = MagicMock()
    engine.run_processes = {}
    engine.client_manager.clients = {}
    engine.exception_run_processes = {
        "job-1": {
            RunProcessKey.PARTICIPANTS: {},
            RunProcessKey.PROCESS_RETURN_CODE: JobReturnCode.ABORTED,
        }
    }

    job_manager = MagicMock()
    engine.get_component.return_value = job_manager

    first_ctx = MagicMock()
    second_ctx = MagicMock()
    engine.new_context.side_effect = [nullcontext(first_ctx), nullcontext(second_ctx)]

    job = MagicMock()
    job.job_id = "job-1"
    job.run_aborted = False
    runner.running_jobs = {"job-1": job}

    sleep_count = 0

    def _stop_after_second_pass(_):
        nonlocal sleep_count
        sleep_count += 1
        if sleep_count == 2:
            runner.ask_to_stop = True

    with (
        _patch_workspace_archive(side_effect=[RuntimeError("storage unavailable"), DEFAULT]) as (archive, _),
        _patch_job_runner_sleep(_stop_after_second_pass),
    ):
        runner._job_complete_process(engine)

    assert archive.call_args_list == [_archive_call(engine, first_ctx), _archive_call(engine, second_ctx)]
    runner.abort_client_run.assert_called_once_with("job-1", [], first_ctx)
    runner.log_exception.assert_called_once()
    job_manager.set_status.assert_called_once_with("job-1", RunStatus.FINISHED_ABORTED, second_ctx)
    assert runner.fire_event.call_args_list == [
        call(EventType.JOB_ABORTED, second_ctx),
        call(EventType.JOB_COMPLETED, second_ctx),
    ]
    engine.remove_exception_process.assert_called_once_with("job-1")
    assert "job-1" not in runner.running_jobs
    assert "job-1" not in runner._finished_job_states


def test_job_complete_process_publishes_terminal_status_after_workspace_save_grace_time():
    runner = JobRunner(workspace_root="/tmp")
    runner.fire_event = MagicMock()
    runner.log_debug = MagicMock()
    runner.log_error = MagicMock()
    runner.log_exception = MagicMock()
    runner.log_info = MagicMock()
    runner.abort_client_run = MagicMock()
    runner.ask_to_stop = False

    engine = MagicMock()
    engine.run_processes = {}
    engine.client_manager.clients = {}
    engine.exception_run_processes = {
        "job-1": {
            RunProcessKey.PARTICIPANTS: {},
            RunProcessKey.PROCESS_RETURN_CODE: ProcessExitCode.EXCEPTION,
        }
    }

    job_manager = MagicMock()
    engine.get_component.return_value = job_manager

    first_ctx = MagicMock()
    second_ctx = MagicMock()
    engine.new_context.side_effect = [nullcontext(first_ctx), nullcontext(second_ctx)]

    job = MagicMock()
    job.job_id = "job-1"
    job.run_aborted = False
    runner.running_jobs = {"job-1": job}

    sleep_count = 0

    def _stop_after_second_pass(_):
        nonlocal sleep_count
        sleep_count += 1
        if sleep_count == 2:
            runner.ask_to_stop = True

    with (
        _patch_workspace_archive(side_effect=RuntimeError("storage unavailable")) as (archive, remove_sources),
        patch(
            "nvflare.private.fed.server.job_runner.time",
            **{"sleep.side_effect": _stop_after_second_pass, "monotonic.side_effect": [0.0, 60.0]},
        ),
    ):
        runner._job_complete_process(engine)

    assert archive.call_args_list == [_archive_call(engine, first_ctx), _archive_call(engine, second_ctx)]
    remove_sources.assert_not_called()
    runner.abort_client_run.assert_called_once_with("job-1", [], first_ctx)
    runner.log_exception.assert_called_once()
    runner.log_error.assert_called_once_with(
        second_ctx,
        "Workspace archival for finished job (job-1) kept failing for 60 seconds; publishing terminal status without "
        "archived artifacts: RuntimeError: storage unavailable",
    )
    job_manager.set_status.assert_called_once_with("job-1", RunStatus.FINISHED_EXECUTION_EXCEPTION, second_ctx)
    runner.fire_event.assert_called_once_with(EventType.JOB_COMPLETED, second_ctx)
    engine.remove_exception_process.assert_called_once_with("job-1")
    assert "job-1" not in runner.running_jobs
    assert "job-1" not in runner._finished_job_states


def test_job_complete_process_retries_status_publish_without_resaving_workspace():
    runner = JobRunner(workspace_root="/tmp")
    runner.fire_event = MagicMock()
    runner.log_debug = MagicMock()
    runner.log_exception = MagicMock()
    runner.ask_to_stop = False

    engine = MagicMock()
    engine.run_processes = {}
    engine.exception_run_processes = {}

    job_manager = MagicMock()
    job_manager.set_status.side_effect = [RuntimeError("storage unavailable"), None]
    engine.get_component.return_value = job_manager

    first_ctx = MagicMock()
    second_ctx = MagicMock()
    engine.new_context.side_effect = [nullcontext(first_ctx), nullcontext(second_ctx)]

    job = MagicMock()
    job.job_id = "job-1"
    job.run_aborted = True
    runner.running_jobs = {"job-1": job}

    sleep_count = 0

    def _stop_after_second_pass(_):
        nonlocal sleep_count
        sleep_count += 1
        if sleep_count == 2:
            runner.ask_to_stop = True

    with (
        _patch_workspace_archive() as (archive, remove_sources),
        _patch_job_runner_sleep(_stop_after_second_pass),
    ):
        runner._job_complete_process(engine)

    assert archive.call_args_list == [_archive_call(engine, first_ctx)]
    remove_sources.assert_called_once_with(first_ctx.get_workspace.return_value, "job-1")
    assert job_manager.set_status.call_args_list == [
        call("job-1", RunStatus.FINISHED_ABORTED, first_ctx),
        call("job-1", RunStatus.FINISHED_ABORTED, second_ctx),
    ]
    runner.log_exception.assert_called_once()
    assert runner.fire_event.call_args_list == [
        call(EventType.JOB_ABORTED, second_ctx),
        call(EventType.JOB_COMPLETED, second_ctx),
    ]
    assert "job-1" not in runner.running_jobs
    assert "job-1" not in runner._finished_job_states


@patch("nvflare.private.fed.server.job_runner.check_client_replies")
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_raises_when_required_site_times_out(mock_get_bool, mock_check_replies):
    """A timed-out required site must abort the job even if active_count >= min_sites."""
    mock_check_replies.return_value = ["site-2"]  # site-2 timed out
    runner, fl_ctx, engine, job, _client_sites = _make_runner_inputs()

    site1 = MagicMock()
    site1.name = "site-1"
    site1.to_dict.return_value = {"name": "site-1"}
    site2 = MagicMock()
    site2.name = "site-2"
    site2.to_dict.return_value = {"name": "site-2"}
    engine.get_job_clients.return_value = {"token-1": site1, "token-2": site2}

    client_sites = {"site-1": MagicMock(), "site-2": MagicMock()}
    job.min_sites = 1  # still satisfied after site-2 drops out
    job.required_sites = ["site-2"]  # but site-2 is required

    with pytest.raises(RuntimeError, match="required client site-2 timed out"):
        runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)


@patch("nvflare.private.fed.server.job_runner.check_client_replies")
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_proceeds_when_non_required_site_times_out(mock_get_bool, mock_check_replies):
    """A timed-out non-required site proceeds normally when min_sites is still satisfied."""
    mock_check_replies.return_value = ["site-2"]  # site-2 timed out but is not required
    runner, fl_ctx, engine, job, _client_sites = _make_runner_inputs()

    site1 = MagicMock()
    site1.name = "site-1"
    site1.to_dict.return_value = {"name": "site-1"}
    site2 = MagicMock()
    site2.name = "site-2"
    site2.to_dict.return_value = {"name": "site-2"}
    engine.get_job_clients.return_value = {"token-1": site1, "token-2": site2}

    client_sites = {"site-1": MagicMock(), "site-2": MagicMock()}
    job.min_sites = 1
    job.required_sites = ["site-1"]  # site-1 is required, site-2 is not

    runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)

    assert job.meta[JobMetaKey.JOB_CLIENTS] == [{"name": "site-1"}]
    runner.log_warning.assert_called_once()


@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_integration_real_reply_check_updates_meta(mock_get_bool):
    """Integration-style check: _start_run + real check_client_replies timeout path."""
    runner, fl_ctx, engine, job, _client_sites = _make_runner_inputs()

    site1 = MagicMock()
    site1.name = "site-1"
    site1.to_dict.return_value = {"name": "site-1"}

    site2 = MagicMock()
    site2.name = "site-2"
    site2.to_dict.return_value = {"name": "site-2"}

    engine.get_job_clients.return_value = {"token-1": site1, "token-2": site2}

    ok_reply = Message(topic="reply", body="ok")
    ok_reply.set_header(MsgHeader.RETURN_CODE, ReturnCode.OK)
    req1 = Message(topic="req", body="")
    req2 = Message(topic="req", body="")
    engine.start_client_job.return_value = [
        ClientReply(client_token="token-site-1", client_name="site-1", req=req1, reply=ok_reply),
        ClientReply(client_token="token-site-2", client_name="site-2", req=req2, reply=None),
    ]

    client_sites = {"site-1": MagicMock(), "site-2": MagicMock()}
    job.min_sites = 1

    runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)

    assert job.meta[JobMetaKey.JOB_CLIENTS] == [{"name": "site-1"}]
    runner.log_warning.assert_called_once()
    warning_msg = runner.log_warning.call_args[0][1]
    assert "site-2" in warning_msg
    assert "timed out" in warning_msg


@patch("nvflare.private.fed.server.job_runner.check_client_replies", return_value=[])
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_continues_when_resource_stats_setup_fails(mock_get_bool, mock_check_replies):
    runner, fl_ctx, engine, job, client_sites = _make_runner_inputs()
    runner.resource_stats.start_job = MagicMock(side_effect=OSError("unsafe path"))

    runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)

    engine.start_app_on_server.assert_called_once()
    assert "Resource statistics are unavailable" in runner.log_warning.call_args[0][1]


@patch("nvflare.private.fed.server.job_runner.check_client_replies", return_value=[])
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_registers_resource_participants_without_copying_job_name(mock_get_bool, mock_check_replies):
    runner, fl_ctx, _engine, job, client_sites = _make_runner_inputs()
    fl_ctx.get_workspace.return_value.get_run_dir.return_value = "/tmp/run_job-1"

    runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)

    runner.resource_stats.start_job.assert_called_once_with("job-1", ["site-1"], "/tmp/run_job-1")


@patch("nvflare.private.fed.server.job_runner.check_client_replies", return_value=[])
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_keeps_selected_but_not_deployable_client_missing(mock_get_bool, mock_check_replies, tmp_path):
    runner, fl_ctx, engine, job, client_sites = _make_runner_inputs()
    runner.resource_stats = type(runner.resource_stats)()
    fl_ctx.get_workspace.return_value.get_run_dir.return_value = str(tmp_path / "run_job-1")

    runner._start_run(
        job_id=job.job_id,
        job=job,
        client_sites=client_sites,
        fl_ctx=fl_ctx,
        expected_client_names=["site-1", "site-2"],
    )
    summary = runner.resource_stats.finalize_job(job.job_id)

    site2 = next(entry for entry in summary["participants"] if entry["participant_name"] == "site-2")
    assert site2["status"] == "missing"
    assert job.meta[JobMetaKey.RESOURCE_PARTICIPANTS] == ["site-1", "site-2"]
    engine.get_component.return_value.update_meta.assert_called_once_with(
        "job-1",
        {JobMetaKey.RESOURCE_PARTICIPANTS.value: ["site-1", "site-2"]},
        fl_ctx,
    )


@patch("nvflare.private.fed.server.job_runner.check_client_replies", return_value=[])
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_deploy_failed_client_renders_disabled_not_missing(mock_get_bool, mock_check_replies, tmp_path):
    # Mirrors the call sequence run() performs once a site fails to deploy: start
    # the run with that site already excluded from client_sites but still in
    # expected_client_names, then disable it so it is distinguishable from a site
    # that was expected to report and simply never did.
    runner, fl_ctx, engine, job, client_sites = _make_runner_inputs()
    runner.resource_stats = type(runner.resource_stats)()
    fl_ctx.get_workspace.return_value.get_run_dir.return_value = str(tmp_path / "run_job-1")
    failed_clients = ["site-2"]

    runner._start_run(
        job_id=job.job_id,
        job=job,
        client_sites=client_sites,
        fl_ctx=fl_ctx,
        expected_client_names=["site-1", "site-2"],
    )
    runner.resource_stats.disable_clients(job.job_id, failed_clients)
    summary = runner.resource_stats.finalize_job(job.job_id)

    site2 = next(entry for entry in summary["participants"] if entry["participant_name"] == "site-2")
    assert site2["status"] == "disabled"


@pytest.mark.parametrize(
    "traffic",
    [None, {"sent_bytes": 0, "received_bytes": 0}, {"sent_bytes": 1024, "received_bytes": 512}],
)
def test_server_handoff_is_bound_and_accepted_before_finalization(tmp_path, traffic):
    runner = JobRunner(workspace_root=str(tmp_path))
    runner.bind_server_resource_generation("job-1", "server-launch")
    run_dir = tmp_path / "run_job-1"
    runner.resource_stats.start_job("job-1", ["site-1"], run_dir)
    workspace = MagicMock()
    workspace.get_run_dir.return_value = str(run_dir)
    fl_ctx = MagicMock()
    fl_ctx.get_workspace.return_value = workspace
    if traffic is not None:
        handoff = _participant_summary()
        handoff["resource_utilization"]["message_traffic"] = traffic
        write_terminal_handoff(run_dir, handoff, launch_generation="server-launch")

    runner._accept_server_resource_report("job-1", fl_ctx)
    summary = runner.resource_stats.finalize_job("job-1")

    server = next(entry for entry in summary["participants"] if entry["participant_name"] == "server")
    assert "status" not in server
    if traffic is None:
        assert server["resource_capacity"] == {"status": "unavailable"}
        assert {"metric": "resource_capacity", "code": "observation_incomplete"} in server["issues"]
        assert server["resource_utilization"]["message_traffic"] == {"status": "unavailable"}
        assert {"metric": "message_traffic", "code": "observation_incomplete"} in server["issues"]
    else:
        assert server["duration_seconds"] == 2
        assert server["resource_utilization"]["message_traffic"] == traffic
        assert server["issues"] == []
    assert not terminal_handoff_path(run_dir, launch_generation="server-launch").exists()
    assert not hasattr(runner, "f3_counters")


def test_server_generation_discards_only_matching_failed_launch(tmp_path):
    runner = JobRunner(workspace_root=str(tmp_path))
    runner.bind_server_resource_generation("job-1", "old-launch")
    runner.discard_server_resource_generation("job-1", "old-launch")
    assert runner._server_resource_generations == {}

    runner.bind_server_resource_generation("job-1", "new-launch")
    runner.discard_server_resource_generation("job-1", "old-launch")
    assert runner._server_resource_generations == {"job-1": "new-launch"}


@pytest.mark.parametrize("bound_generation", [None, "new-launch"])
def test_server_missing_generation_or_report_never_uses_old_or_unbound_file(tmp_path, bound_generation):
    runner = JobRunner(workspace_root=str(tmp_path))
    run_dir = tmp_path / "run_job-1"
    runner.resource_stats.start_job("job-1", [], run_dir)
    if bound_generation:
        runner.bind_server_resource_generation("job-1", bound_generation)
    # Neither the old generation nor the legacy filename belongs to this execution.
    unavailable = {"status": "unavailable"}
    handoff = {
        "duration_seconds": 10,
        "resource_capacity": unavailable,
        "resource_time": unavailable,
        "resource_utilization": {
            "cpu_consumed": {"cpu_seconds": 99},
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
    }
    old_path = write_terminal_handoff(run_dir, handoff, launch_generation="old-launch")
    diagnostic_path = old_path.with_name("terminal_handoff.json")
    diagnostic_path.write_text(json.dumps(handoff))
    fl_ctx = MagicMock()
    fl_ctx.get_workspace.return_value.get_run_dir.return_value = str(run_dir)

    runner.resource_stats.accept_resource_report = MagicMock(return_value="accepted")
    runner._accept_server_resource_report("job-1", fl_ctx)
    server = json.loads(runner.resource_stats.accept_resource_report.call_args.args[2]["participant_summary"])
    assert "duration_seconds" not in server
    assert server["resource_utilization"]["cpu_consumed"] == unavailable
    assert old_path.exists()
    assert diagnostic_path.exists()
