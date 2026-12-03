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

import io
import logging
import os
from unittest.mock import MagicMock, call, patch
from zipfile import ZipFile

import pytest

from nvflare.apis.fl_constant import WorkspaceConstants
from nvflare.apis.impl.job_def_manager import SimpleJobDefManager
from nvflare.apis.workspace import Workspace
from nvflare.app_common.storages.filesystem_storage import FilesystemStorage
from nvflare.fuel.utils.zip_utils import get_all_file_paths
from nvflare.private.fed.server import job_archive, job_record
from nvflare.private.fed.server.job_archive import (
    ArchiveState,
    _archive_source_dirs,
    archive_meta,
    archive_workspace,
    remove_archive_sources,
)
from nvflare.private.fed.utils.job_cert_utils import write_job_cert

_STORED = ("job-1", archive_meta(ArchiveState.STORED))


def _make_workspace_save_inputs(run_dir, result_root, log_root, audit_root):
    workspace = MagicMock()
    workspace.get_job_archive_dirs.return_value = (run_dir, result_root, log_root, audit_root)

    job_manager = MagicMock()
    # no stored job by default, so the workspace is archived whole; tests of the outputs split set one with
    # _deployed_job
    job_manager.get_job.return_value = None
    return workspace, MagicMock(), job_manager


def _save_workspace(job_manager, workspace, fl_ctx, job_id="job-1", client_names=()):
    """Archives the job's workspace and, once it is stored, removes its folders: the two steps of a job's end."""
    state = archive_workspace(job_manager, workspace, job_id, client_names, fl_ctx)
    if state is ArchiveState.STORED:
        remove_archive_sources(workspace, job_id)
    return state


def _job_store(tmp_path, monkeypatch, job_id, meta=None):
    """A job manager on a file store that holds a job with the given meta."""
    monkeypatch.delenv("NVFL_JOB_STORE_ROOT", raising=False)
    store = FilesystemStorage()
    manager = SimpleJobDefManager(uri_root=str(tmp_path / "jobs"))
    store.create_object(manager.job_uri(job_id), b"job", dict(meta or {}))
    monkeypatch.setattr(manager, "_get_job_store", lambda ctx: store)
    return store, manager


def _warnings(caplog):
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == job_archive.__name__ and record.levelno == logging.WARNING
    ]


def test_archive_state_is_one_class():
    """The job record compares archive states by identity, so the archive must return the record's own members."""
    assert job_archive.ArchiveState is job_record.ArchiveState


def test_save_workspace_skips_duplicate_missing_sources(tmp_path, caplog):
    missing = str(tmp_path / "missing")
    workspace, fl_ctx, job_manager = _make_workspace_save_inputs(missing, missing, missing, missing)

    assert _save_workspace(job_manager, workspace, fl_ctx) is ArchiveState.SKIPPED

    job_manager.save_workspace.assert_not_called()
    job_manager.update_meta.assert_not_called()
    assert _warnings(caplog) == [
        f"Skipping unavailable workspace archive source for job job-1: {missing}",
        "No workspace archive sources are available for finished job job-1",
    ]


def _deployed_job(job_manager, app_files=None, deploy_to=("server",), meta=None):
    """A stored job whose server app holds ``app_files``: path in the app -> content as deployed."""
    data = io.BytesIO()
    with ZipFile(data, "w") as z:
        for name, content in dict(app_files or {}).items():
            z.writestr(name, content)
    job = MagicMock(meta=dict(meta or {}))
    job.get_deployment.return_value = {"app": list(deploy_to)}
    job.get_application.return_value = data.getvalue()
    job_manager.get_job.return_value = job
    return job


def _files(root):
    return sorted(
        os.path.relpath(os.path.join(d, f), root).replace(os.sep, "/") for d, _, files in os.walk(root) for f in files
    )


def _run_dir_with_model(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "app_server").mkdir(parents=True)
    (run_dir / "app_server" / "FL_global_model.pt").write_bytes(b"model")
    (run_dir / "log.txt").write_text("log")
    return run_dir


def _capture_archives(job_manager):
    archived = {}

    def _save_job_outputs(job_id, folders, ctx):
        archived["outputs"] = [f for folder in folders for f in _files(folder)]
        return "/store/job-1/outputs"

    def _save_workspace(job_id, folders, ctx):
        archived["workspace"] = [f for folder in folders for f in _files(folder)]
        return "/store/job-1/workspace"

    job_manager.save_job_outputs.side_effect = _save_job_outputs
    job_manager.save_workspace.side_effect = _save_workspace
    return archived


def _no_link_folders_left(tmp_path):
    return sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".")) == []


def test_save_workspace_stores_the_jobs_outputs_once_apart_from_the_rest(tmp_path):
    run_dir = _run_dir_with_model(tmp_path)
    workspace, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    _deployed_job(job_manager)
    archived = _capture_archives(job_manager)

    _save_workspace(job_manager, workspace, fl_ctx)

    assert archived == {"outputs": ["app_server/FL_global_model.pt"], "workspace": ["log.txt"]}
    assert not run_dir.exists()
    assert _no_link_folders_left(tmp_path)


@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("linked_credentials", [False, True])
def test_workspace_download_archive_symlink_policy(tmp_path, monkeypatch, split, linked_credentials):
    job_id = "job-1"
    workspace_root = tmp_path / "workspace"
    (workspace_root / "startup").mkdir(parents=True)
    (workspace_root / "local").mkdir()
    result_root = tmp_path / "results"
    monkeypatch.setenv(WorkspaceConstants.ENV_VAR_RESULT_ROOT, str(result_root))
    monkeypatch.delenv(WorkspaceConstants.ENV_VAR_LOG_ROOT, raising=False)
    monkeypatch.delenv(WorkspaceConstants.ENV_VAR_AUDIT_ROOT, raising=False)
    workspace = Workspace(str(workspace_root), "server")

    run_dir = workspace_root / f"{WorkspaceConstants.WORKSPACE_PREFIX}{job_id}"
    run_dir.mkdir()
    (run_dir / "model.pt").write_bytes(b"model")
    (run_dir / "log.txt").write_bytes(b"log")
    external = tmp_path / "external"
    external.mkdir()
    (external / "sentinel.txt").write_bytes(b"external")
    (run_dir / "external.txt").symlink_to(external / "sentinel.txt")
    (run_dir / "external_dir").symlink_to(external, target_is_directory=True)
    (run_dir / "latest.pt").symlink_to("model.pt")
    if linked_credentials:
        write_job_cert(str(run_dir), b"cert", b"key")
        (run_dir / "job_cert").rename(run_dir / "private-identity")
        (run_dir / "job_cert").symlink_to("private-identity", target_is_directory=True)
    # A configured job result directory is also an archive input. Its name must
    # be checked before a workspace getter can resolve it to another directory.
    unrelated = result_root / "unrelated"
    unrelated.mkdir()
    (unrelated / "sentinel.txt").write_bytes(b"unrelated")
    (result_root / "server" / job_id).symlink_to(unrelated, target_is_directory=True)

    _, fl_ctx, job = _make_workspace_save_inputs("", "", "", "")
    store, manager = _job_store(tmp_path, monkeypatch, job_id)
    if split:
        _deployed_job(job)
    monkeypatch.setattr(manager, "get_job", job.get_job)

    if linked_credentials:
        with pytest.raises(OSError, match="job_cert"):
            _save_workspace(manager, workspace, fl_ctx)
        assert {"workspace", "outputs"}.isdisjoint(store.list_components_of_object(manager.job_uri(job_id)))
        assert (run_dir / "job_cert").is_symlink()
        assert (run_dir / "private-identity" / "job.key").read_bytes() == b"key"
        assert (run_dir / "model.pt").read_bytes() == b"model"
        return

    assert _save_workspace(manager, workspace, fl_ctx) is ArchiveState.STORED

    assert store.get_meta(manager.job_uri(job_id))["archive"] == {"state": "stored", "detail": ""}
    with ZipFile(io.BytesIO(manager.get_storage_component(job_id, "workspace", fl_ctx))) as archive:
        expected = {"log.txt": b"log"}
        if not split:
            expected["model.pt"] = b"model"
        assert {name: archive.read(name) for name in archive.namelist()} == expected

    if split:
        with ZipFile(io.BytesIO(manager.get_storage_component(job_id, "outputs", fl_ctx))) as archive:
            assert archive.namelist() == ["model.pt"]
            assert archive.read("model.pt") == b"model"
    assert (unrelated / "sentinel.txt").read_bytes() == b"unrelated"
    assert (external / "sentinel.txt").read_bytes() == b"external"
    assert not run_dir.exists()


def test_save_workspace_keeps_the_running_jobs_client_logs_in_the_workspace(tmp_path):
    run_dir = _run_dir_with_model(tmp_path)
    (run_dir / "site-1").mkdir()
    (run_dir / "site-1" / "log.txt").write_text("client training log")  # streamed by JobLogReceiver
    workspace, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    _deployed_job(job_manager)  # the stored meta lacks the job's clients
    archived = _capture_archives(job_manager)

    _save_workspace(job_manager, workspace, fl_ctx, client_names={"site-1"})

    assert archived == {"outputs": ["app_server/FL_global_model.pt"], "workspace": ["log.txt", "site-1/log.txt"]}


def test_save_workspace_keeps_everything_in_the_workspace_when_nothing_was_produced(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "app_server" / "config").mkdir(parents=True)
    (run_dir / "app_server" / "config" / "config_fed_server.json").write_text("{}")
    (run_dir / "log.txt").write_text("log")
    workspace, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    _deployed_job(job_manager, {"config/config_fed_server.json": "{}"})
    archived = _capture_archives(job_manager)

    _save_workspace(job_manager, workspace, fl_ctx)

    job_manager.save_job_outputs.assert_not_called()
    assert archived == {"workspace": ["app_server/config/config_fed_server.json", "log.txt"]}


@pytest.mark.parametrize("deploy_to", [("server",), ("@ALL",)])
def test_every_file_the_job_produced_is_stored_apart(tmp_path, deploy_to):
    run_dir = _run_dir_with_model(tmp_path)
    for name, content in {
        "app_server/config/config_fed_server.json": "{}",
        "app_server/custom/net.py": "net",
        "metrics/metrics_summary.json": "{}",
        "meta.json": "{}",
    }.items():
        (run_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (run_dir / name).write_text(content)
    workspace, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    _deployed_job(job_manager, {"config/config_fed_server.json": "{}", "custom/net.py": "net"}, deploy_to)
    archived = _capture_archives(job_manager)

    _save_workspace(job_manager, workspace, fl_ctx)

    # the server app and job files deployed with the job, and the server's log, stay with the rest
    assert archived == {
        "outputs": ["app_server/FL_global_model.pt", "metrics/metrics_summary.json"],
        "workspace": ["app_server/config/config_fed_server.json", "app_server/custom/net.py", "log.txt", "meta.json"],
    }
    assert job_manager.update_meta.call_args_list == [
        call("job-1", {"job_outputs_stored": True}, fl_ctx),
        call(*_STORED, fl_ctx),
    ]


def test_a_trained_model_saved_over_the_deployed_seed_checkpoint_is_stored_apart(tmp_path):
    run_dir = _run_dir_with_model(tmp_path)
    (run_dir / "app_server" / "custom").mkdir()
    (run_dir / "app_server" / "custom" / "seed.pt").write_text("trained")  # shipped as "seed", then rewritten
    workspace, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    _deployed_job(job_manager, {"custom/seed.pt": "seed"})
    archived = _capture_archives(job_manager)

    _save_workspace(job_manager, workspace, fl_ctx)

    assert archived["outputs"] == ["app_server/FL_global_model.pt", "app_server/custom/seed.pt"]


def test_a_retry_that_cannot_read_the_job_clears_an_earlier_outputs_record(tmp_path):
    run_dir = _run_dir_with_model(tmp_path)
    workspace, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    _deployed_job(job_manager)
    archived = _capture_archives(job_manager)
    job_manager.save_workspace.side_effect = [OSError("store unavailable"), "/store/job-1/workspace"]

    with pytest.raises(OSError):
        _save_workspace(job_manager, workspace, fl_ctx)  # outputs v1 stored and recorded, the workspace save failed
    (run_dir / "app_server" / "FL_global_model.pt").write_text("model v2")
    job_manager.get_job.return_value = None  # the job's meta cannot be read on the retry
    job_manager.update_meta.reset_mock()
    job_manager.save_workspace.side_effect = lambda job_id, folders, ctx: archived.update(
        workspace=[f for folder in folders for f in _files(folder)]
    )

    _save_workspace(job_manager, workspace, fl_ctx)

    # stored whole, with v2: downloads must no longer select the v1 outputs archive
    assert archived["workspace"] == ["app_server/FL_global_model.pt", "log.txt"]
    assert job_manager.update_meta.call_args_list == [
        call("job-1", {"job_outputs_stored": False}, fl_ctx),
        call(*_STORED, fl_ctx),
    ]


def test_an_unreadable_server_app_keeps_the_workspace_whole(tmp_path):
    run_dir = _run_dir_with_model(tmp_path)
    workspace, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    job = _deployed_job(job_manager)
    job.get_application.side_effect = RuntimeError("store unavailable")  # its own files could pass as outputs
    archived = _capture_archives(job_manager)

    _save_workspace(job_manager, workspace, fl_ctx)

    job_manager.save_job_outputs.assert_not_called()
    assert archived == {"workspace": ["app_server/FL_global_model.pt", "log.txt"]}


@pytest.mark.parametrize("failure", ["raises", "not_saved"])
def test_save_workspace_keeps_outputs_in_the_workspace_when_they_are_not_stored(tmp_path, failure):
    run_dir = _run_dir_with_model(tmp_path)
    workspace, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    _deployed_job(job_manager)
    archived = _capture_archives(job_manager)
    if failure == "raises":
        job_manager.save_job_outputs.side_effect = OSError("disk full")
    else:
        job_manager.save_job_outputs.side_effect = None
        job_manager.save_job_outputs.return_value = None  # a job store that does not save it

    _save_workspace(job_manager, workspace, fl_ctx)

    # nothing was moved, so the model is simply archived with the rest
    assert archived["workspace"] == ["app_server/FL_global_model.pt", "log.txt"]
    assert _no_link_folders_left(tmp_path)


def test_a_retry_after_a_failed_workspace_save_stores_the_same_outputs_again(tmp_path):
    run_dir = _run_dir_with_model(tmp_path)
    workspace, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    _deployed_job(job_manager)
    stored_outputs = []
    job_manager.save_job_outputs.side_effect = (
        lambda job_id, folders, ctx: stored_outputs.append([f for folder in folders for f in _files(folder)])
        or "/store/job-1/outputs"
    )
    job_manager.save_workspace.side_effect = [OSError("store unavailable"), "/store/job-1/workspace"]

    with pytest.raises(OSError):
        _save_workspace(job_manager, workspace, fl_ctx)
    assert (run_dir / "app_server" / "FL_global_model.pt").exists()  # untouched by the failed attempt
    assert _no_link_folders_left(tmp_path)
    _save_workspace(job_manager, workspace, fl_ctx)

    assert stored_outputs == [["app_server/FL_global_model.pt"]] * 2


def test_save_workspace_records_that_the_outputs_are_stored_apart(tmp_path):
    run_dir = _run_dir_with_model(tmp_path)
    workspace, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    _deployed_job(job_manager)
    _capture_archives(job_manager)

    _save_workspace(job_manager, workspace, fl_ctx)

    assert job_manager.update_meta.call_args_list == [
        call("job-1", {"job_outputs_stored": True}, fl_ctx),
        call(*_STORED, fl_ctx),
    ]


def test_a_fallback_after_an_earlier_split_clears_the_record(tmp_path, monkeypatch):
    run_dir = _run_dir_with_model(tmp_path)
    workspace, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    _deployed_job(job_manager, meta={"job_outputs_stored": True})
    archived = _capture_archives(job_manager)

    def cross_device(*args, **kwargs):
        raise OSError(18, "Invalid cross-device link")

    monkeypatch.setattr(os, "link", cross_device)

    _save_workspace(job_manager, workspace, fl_ctx)

    # the whole workspace is stored, and downloads must not use the older outputs archive
    assert archived == {"workspace": ["app_server/FL_global_model.pt", "log.txt"]}
    assert job_manager.update_meta.call_args_list == [
        call("job-1", {"job_outputs_stored": False}, fl_ctx),
        call(*_STORED, fl_ctx),
    ]


def test_a_fallback_clears_the_record_even_when_the_job_cannot_be_read(tmp_path):
    run_dir = _run_dir_with_model(tmp_path)
    workspace, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    job_manager.get_job.side_effect = RuntimeError("store unavailable")
    archived = _capture_archives(job_manager)

    _save_workspace(job_manager, workspace, fl_ctx)

    assert archived == {"workspace": ["app_server/FL_global_model.pt", "log.txt"]}
    assert job_manager.update_meta.call_args_list == [
        call("job-1", {"job_outputs_stored": False}, fl_ctx),
        call(*_STORED, fl_ctx),
    ]


def test_a_record_that_may_have_been_set_before_failing_is_cleared(tmp_path):
    run_dir = _run_dir_with_model(tmp_path)
    workspace, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    _deployed_job(job_manager)  # the meta read before the attempt: not set
    archived = _capture_archives(job_manager)
    # the store saved the record, then raised (e.g. a timeout after the write)
    job_manager.update_meta.side_effect = [RuntimeError("timed out"), True, True]

    _save_workspace(job_manager, workspace, fl_ctx)

    # the workspace is stored whole, so the record must not say the outputs are stored apart
    assert archived["workspace"] == ["app_server/FL_global_model.pt", "log.txt"]
    assert job_manager.update_meta.call_args_list[1:] == [
        call("job-1", {"job_outputs_stored": False}, fl_ctx),
        call(*_STORED, fl_ctx),
    ]


def test_a_failed_record_clear_fails_the_archival_so_it_is_retried(tmp_path, monkeypatch):
    run_dir = _run_dir_with_model(tmp_path)
    workspace, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    _deployed_job(job_manager, meta={"job_outputs_stored": True})
    job_manager.update_meta.side_effect = RuntimeError("meta store unavailable")
    monkeypatch.setattr(os, "link", MagicMock(side_effect=OSError(18, "Invalid cross-device link")))

    with pytest.raises(RuntimeError):
        _save_workspace(job_manager, workspace, fl_ctx)

    job_manager.save_workspace.assert_not_called()
    assert (run_dir / "app_server" / "FL_global_model.pt").exists()  # nothing lost; the retry starts over


def test_a_job_store_without_save_job_outputs_skips_the_split(tmp_path):
    from nvflare.apis.job_def_manager_spec import JobDefManagerSpec

    run_dir = _run_dir_with_model(tmp_path)
    workspace, fl_ctx, _ = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))

    class _OlderStore:
        save_job_outputs = JobDefManagerSpec.save_job_outputs

        def __init__(self):
            self.get_job = MagicMock()
            self.update_meta = MagicMock(return_value=True)
            self.archived = None

        def save_workspace(self, job_id, folders, ctx):
            self.archived = [f for folder in folders for f in _files(folder)]
            return "/store/job-1/workspace"

    store = _OlderStore()

    _save_workspace(store, workspace, fl_ctx)

    store.get_job.assert_not_called()  # no walk, no links
    assert store.archived == ["app_server/FL_global_model.pt", "log.txt"]
    store.update_meta.assert_called_once_with(*_STORED, fl_ctx)


def test_save_workspace_archives_only_existing_deduplicated_sources(tmp_path, caplog):
    run_dir = tmp_path / "run"
    result_root = tmp_path / "result"
    missing = str(tmp_path / "missing")
    run_dir.mkdir()
    result_root.mkdir()
    workspace, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(result_root), missing)
    job_manager.save_workspace.return_value = "/store/job-1/workspace"

    assert _archive_source_dirs(workspace, "job-1") == [str(run_dir), str(result_root)]
    assert _save_workspace(job_manager, workspace, fl_ctx) is ArchiveState.STORED

    job_manager.save_workspace.assert_called_once_with("job-1", [str(run_dir), str(result_root)], fl_ctx)
    assert _warnings(caplog) == [f"Skipping unavailable workspace archive source for job job-1: {missing}"]
    assert not run_dir.exists()
    assert not result_root.exists()


def test_archive_workspace_records_the_stored_archive_and_keeps_the_sources(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    workspace, fl_ctx, job_manager = _make_workspace_save_inputs(*([str(run_dir)] * 4))
    job_manager.save_workspace.return_value = "/store/job-1/workspace"
    parent = MagicMock()
    parent.attach_mock(job_manager.save_workspace, "save_workspace")
    parent.attach_mock(job_manager.update_meta, "update_meta")

    assert archive_workspace(job_manager, workspace, "job-1", (), fl_ctx) is ArchiveState.STORED

    assert parent.mock_calls[-2:] == [
        call.save_workspace("job-1", [str(run_dir)], fl_ctx),
        call.update_meta("job-1", {"archive": {"state": "stored", "detail": ""}}, fl_ctx),
    ]
    assert run_dir.is_dir()


@pytest.mark.parametrize("failure", [RuntimeError("meta store unavailable"), False])
def test_sources_stay_when_the_stored_archive_cannot_be_recorded(tmp_path, failure):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    workspace, fl_ctx, job_manager = _make_workspace_save_inputs(*([str(run_dir)] * 4))
    # the first write clears the record of outputs stored apart; False: the job is no longer stored
    job_manager.update_meta.side_effect = [True, failure]

    with pytest.raises(RuntimeError):
        _save_workspace(job_manager, workspace, fl_ctx)

    job_manager.save_workspace.assert_called_once()
    job_manager.update_meta.assert_called_with(*_STORED, fl_ctx)
    assert run_dir.is_dir()


def test_archive_cleanup_uses_derived_dirs_only(tmp_path, monkeypatch):
    job_id = "job-1"
    workspace_root = tmp_path / "workspace"
    (workspace_root / "startup").mkdir(parents=True)
    (workspace_root / "local").mkdir()
    monkeypatch.setenv(WorkspaceConstants.ENV_VAR_RESULT_ROOT, str(tmp_path / "results"))
    monkeypatch.delenv(WorkspaceConstants.ENV_VAR_LOG_ROOT, raising=False)
    monkeypatch.delenv(WorkspaceConstants.ENV_VAR_AUDIT_ROOT, raising=False)
    workspace = Workspace(str(workspace_root), "server")
    run_dir = workspace_root / f"{WorkspaceConstants.WORKSPACE_PREFIX}{job_id}"
    result_dir = tmp_path / "results" / "server" / job_id
    for folder, name in ((run_dir, "log.txt"), (result_dir, "result.txt")):
        folder.mkdir(parents=True)
        (folder / name).write_bytes(b"data")
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    (other_dir / "keep.txt").write_bytes(b"keep")
    # the job's folders come from its id; the stored job meta is not a source of them
    store, manager = _job_store(
        tmp_path,
        monkeypatch,
        job_id,
        {
            "archive": {"state": "none", "detail": str(other_dir), "sources": [str(other_dir)]},
            "workspace_archive_sources": [str(other_dir)],
            "run_dir": str(other_dir),
        },
    )
    monkeypatch.setattr(manager, "get_job", lambda jid, ctx: None)
    fl_ctx = MagicMock()

    assert archive_workspace(manager, workspace, job_id, (), fl_ctx) is ArchiveState.STORED

    with ZipFile(io.BytesIO(manager.get_storage_component(job_id, "workspace", fl_ctx))) as archive:
        assert sorted(archive.namelist()) == ["log.txt", "result.txt"]
    stored_meta = store.get_meta(manager.job_uri(job_id))
    assert stored_meta["archive"] == {"state": "stored", "detail": ""}
    assert run_dir.is_dir() and result_dir.is_dir()

    # what a server does that finds the job stored like this, also after a restart: it only removes
    stored_meta["archive"]["detail"] = str(other_dir)
    store.update_meta(manager.job_uri(job_id), stored_meta, replace=True)
    remove_archive_sources(workspace, job_id)

    assert not run_dir.exists()
    assert not result_dir.exists()
    assert (other_dir / "keep.txt").read_bytes() == b"keep"
    assert _archive_source_dirs(workspace, job_id) == []


def test_save_workspace_destroys_job_credential_before_archiving(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "app_server").mkdir()
    (run_dir / "app_server" / "result.txt").write_text("2")
    write_job_cert(str(run_dir), b"cert", b"key")
    workspace, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    archived = {}

    def _capture(job_id, sources, ctx):
        archived[job_id] = sorted(
            os.path.relpath(f, sources[0]) for f in get_all_file_paths(sources[0]) if os.path.isfile(f)
        )
        return "/store/job-1/workspace"

    job_manager.save_workspace.side_effect = _capture

    _save_workspace(job_manager, workspace, fl_ctx)

    assert archived["job-1"] == [os.path.join("app_server", "result.txt")]
    assert not run_dir.exists()


def test_save_workspace_leaves_credentials_outside_a_symlink_untouched(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    other_run = tmp_path / "other"
    write_job_cert(str(other_run), b"other-cert", b"other-key")
    (run_dir / "job_cert").symlink_to(other_run / "job_cert", target_is_directory=True)
    workspace, fl_ctx, job_manager = _make_workspace_save_inputs(*([str(run_dir)] * 4))
    with pytest.raises(OSError, match="job_cert"):
        _save_workspace(job_manager, workspace, fl_ctx)

    job_manager.save_workspace.assert_not_called()
    job_manager.save_job_outputs.assert_not_called()
    job_manager.update_meta.assert_not_called()
    assert (other_run / "job_cert" / "job.crt").read_bytes() == b"other-cert"
    assert (other_run / "job_cert" / "job.key").read_bytes() == b"other-key"
    assert (run_dir / "job_cert").is_symlink()


def test_save_workspace_tolerates_source_removed_while_it_was_archived(tmp_path, caplog):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    workspace, fl_ctx, job_manager = _make_workspace_save_inputs(*([str(run_dir)] * 4))

    def _archive_then_remove_source(*_args):
        run_dir.rmdir()
        return "/store/job-1/workspace"

    job_manager.save_workspace.side_effect = _archive_then_remove_source

    assert _save_workspace(job_manager, workspace, fl_ctx) is ArchiveState.STORED

    job_manager.save_workspace.assert_called_once_with("job-1", [str(run_dir)], fl_ctx)
    assert _warnings(caplog) == []


def test_save_workspace_tolerates_source_disappearing_during_cleanup(tmp_path, caplog):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    workspace, fl_ctx, job_manager = _make_workspace_save_inputs(*([str(run_dir)] * 4))

    def _already_gone(path):
        run_dir.rmdir()
        raise FileNotFoundError(path)

    with patch("nvflare.private.fed.server.job_archive.shutil.rmtree", side_effect=_already_gone):
        assert _save_workspace(job_manager, workspace, fl_ctx) is ArchiveState.STORED

    job_manager.save_workspace.assert_called_once_with("job-1", [str(run_dir)], fl_ctx)
    assert _warnings(caplog) == [f"Workspace archive source disappeared before cleanup for job job-1: {run_dir}"]


def test_save_workspace_retries_cleanup_without_rewriting_archive(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    workspace, fl_ctx, job_manager = _make_workspace_save_inputs(*([str(run_dir)] * 4))

    cleanup_attempts = 0

    def _fail_cleanup_once(_path):
        nonlocal cleanup_attempts
        cleanup_attempts += 1
        if cleanup_attempts == 1:
            raise PermissionError("denied")
        run_dir.rmdir()

    assert archive_workspace(job_manager, workspace, "job-1", (), fl_ctx) is ArchiveState.STORED
    with patch("nvflare.private.fed.server.job_archive.shutil.rmtree", side_effect=_fail_cleanup_once):
        with pytest.raises(PermissionError, match="denied"):
            remove_archive_sources(workspace, "job-1")
        remove_archive_sources(workspace, "job-1")

    job_manager.save_workspace.assert_called_once_with("job-1", [str(run_dir)], fl_ctx)
    assert job_manager.update_meta.call_args_list.count(call(*_STORED, fl_ctx)) == 1
    assert cleanup_attempts == 2
    assert not run_dir.exists()


def test_save_workspace_retries_remaining_cleanup_after_earlier_source_was_removed(tmp_path, caplog):
    run_dir = tmp_path / "run"
    result_root = tmp_path / "result"
    run_dir.mkdir()
    result_root.mkdir()
    workspace, fl_ctx, job_manager = _make_workspace_save_inputs(
        str(run_dir), str(run_dir), str(result_root), str(result_root)
    )

    cleanup_calls = []
    result_cleanup_attempts = 0

    def _fail_second_source_once(path):
        nonlocal result_cleanup_attempts
        cleanup_calls.append(path)
        if path == str(run_dir):
            run_dir.rmdir()
            return

        result_cleanup_attempts += 1
        if result_cleanup_attempts == 1:
            raise PermissionError("denied")
        result_root.rmdir()

    assert archive_workspace(job_manager, workspace, "job-1", (), fl_ctx) is ArchiveState.STORED
    with patch("nvflare.private.fed.server.job_archive.shutil.rmtree", side_effect=_fail_second_source_once):
        with pytest.raises(PermissionError, match="denied"):
            remove_archive_sources(workspace, "job-1")
        remove_archive_sources(workspace, "job-1")

    job_manager.save_workspace.assert_called_once_with("job-1", [str(run_dir), str(result_root)], fl_ctx)
    assert cleanup_calls == [str(run_dir), str(result_root), str(result_root)]
    assert _warnings(caplog) == []
    assert not run_dir.exists()
    assert not result_root.exists()


def test_save_workspace_uses_explicit_job_id_over_sticky_context_id(tmp_path):
    job_a_dir = tmp_path / "job-A"
    job_a_dir.mkdir()
    job_b_dir = tmp_path / "job-B"
    job_b_dir.mkdir()

    workspace, fl_ctx, job_manager = _make_workspace_save_inputs("", "", "", "")
    fl_ctx.get_prop.return_value = "job-B"  # racy sticky CURRENT_JOB_ID points at another job
    workspace.get_job_archive_dirs.side_effect = lambda job_id: (str(tmp_path / job_id),) * 4

    _save_workspace(job_manager, workspace, fl_ctx, job_id="job-A")

    job_manager.save_workspace.assert_called_once_with("job-A", [str(job_a_dir)], fl_ctx)
    job_manager.update_meta.assert_called_with("job-A", archive_meta(ArchiveState.STORED), fl_ctx)
    assert not job_a_dir.exists()
    assert job_b_dir.exists()
