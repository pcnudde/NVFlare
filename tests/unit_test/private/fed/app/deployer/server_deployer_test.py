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

"""The server deployer starts what a deployed server needs to run jobs."""

import os
import re
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nvflare.apis.fl_component import FLComponent
from nvflare.apis.fl_constant import SystemComponents
from nvflare.apis.impl.job_def_manager import SimpleJobDefManager
from nvflare.apis.job_def import JobMetaKey, RunStatus
from nvflare.app_common.storages.filesystem_storage import FilesystemStorage
from nvflare.private.fed.app.deployer import server_deployer
from nvflare.private.fed.app.deployer.server_deployer import ServerDeployer
from nvflare.private.fed.server.fed_server import FederatedServer
from nvflare.private.fed.server.server_status import ServerStatus
from tests.job_lifecycle_test_utils import StoreProbe, Timeline, release_workspace


class _Scheduler(FLComponent):
    pass


@pytest.fixture
def deploy(tmp_path, monkeypatch):
    """Deploys a server with the given job manager, on the workspace of the test unless one is named; returns the server.

    No listener is opened: the cell of the server is not under test. ``deploy.cells`` gets each server whose
    cell would have been started, ``deploy.started`` the threads that the job runners were to start.
    """
    created, cells, started = [], [], []
    create_fl_server = ServerDeployer.create_fl_server

    def create_and_keep(self, *args, **kwargs):
        first_server, server = create_fl_server(self, *args, **kwargs)
        created.append(server)
        return first_server, server

    monkeypatch.setattr(ServerDeployer, "create_fl_server", create_and_keep)
    monkeypatch.setattr(FederatedServer, "deploy", lambda self, args, **kwargs: cells.append(self))
    monkeypatch.setattr(server_deployer, "component_security_check", lambda fl_ctx: None)
    monkeypatch.setattr(
        server_deployer.JobRunner, "_spawn", lambda self, name, target, *args: started.append((name, target))
    )

    def deploy(job_manager, workspace=tmp_path, **components):
        for folder in ("startup", "local"):
            (workspace / folder).mkdir(parents=True, exist_ok=True)
        args = SimpleNamespace(workspace=str(workspace), set=[], config_folder="config")
        deployer = ServerDeployer()
        deployer.build(
            {
                "server_config": [{"name": "project", "service": {"target": "localhost:8002"}}],
                "secure_train": False,
                "app_validator": None,
                "server_host": None,
                "server_components": {
                    SystemComponents.JOB_MANAGER: job_manager,
                    SystemComponents.JOB_SCHEDULER: _Scheduler(),
                    **components,
                },
                "server_handlers": [],
            }
        )
        return deployer.deploy(args)

    deploy.cells, deploy.started = cells, started
    try:
        yield deploy
    finally:
        for server in created:
            if server.engine.job_runner is not None:
                release_workspace(server.engine.job_runner)
            server.engine.close()


def _job_manager():
    job_manager = MagicMock()
    job_manager.get_jobs_by_status.return_value = []
    return job_manager


def test_deploy_starts_the_job_runner(deploy):
    job_manager = _job_manager()

    server = deploy(job_manager)

    runner = server.engine.job_runner
    # Without these the server takes no job from its queue and closes none.
    assert deploy.started == [
        ("job-admission", runner.admission._loop),
        ("job-finalizer", runner._finalizer_loop),
        ("job-close", runner._close_loop),
    ]
    assert runner.engine is server.engine
    assert server.engine.job_def_manager is job_manager
    assert server.engine.get_component(SystemComponents.JOB_RUNNER) is runner
    # The start of the system gives the job runner its scheduler and makes admission look for queued jobs.
    assert isinstance(runner.scheduler, _Scheduler)
    assert runner.admission._wake.is_set()
    assert server.status == ServerStatus.STARTED


def test_reconciliation_precedes_the_cell_and_admission(deploy, tmp_path, monkeypatch):
    store = StoreProbe(tmp_path / "store", Timeline())
    left_running = store.add(RunStatus.RUNNING)
    seen = []

    def status():
        return store.meta(left_running)[JobMetaKey.STATUS.value]

    def start_cell(server, args, **kwargs):
        # From here on a site, a job process or an admin can reach the server.
        seen.append(("cell", server.engine.job_runner is not None, status()))

    monkeypatch.setattr(FederatedServer, "deploy", start_cell)
    monkeypatch.setattr(
        server_deployer.JobRunner, "start", lambda runner, fl_ctx: seen.append(("job runner started", status()))
    )

    deploy(store)

    # Every request finds the job runner, and no job that is stored as running without being tracked.
    abandoned = RunStatus.ABANDONED.value
    assert seen == [("cell", True, abandoned), ("job runner started", abandoned)]


def test_second_server_on_workspace_refuses_to_start(deploy, tmp_path):
    store = StoreProbe(tmp_path / "store", Timeline())
    first = deploy(store)
    left_running = store.add(RunStatus.RUNNING)

    with pytest.raises(RuntimeError, match=f"another server process is using workspace {tmp_path}"):
        deploy(store)

    # The second process opened no listener and changed no stored job.
    assert deploy.cells == [first]
    assert store.meta(left_running)[JobMetaKey.STATUS.value] == RunStatus.RUNNING.value
    assert len(deploy.started) == 3


def test_second_server_on_job_store_refuses_to_start(deploy, tmp_path, monkeypatch):
    monkeypatch.delenv("NVFL_JOB_STORE_ROOT", raising=False)
    job_store = tmp_path / "jobs-storage"

    def server_on(workspace):
        # Each server has a workspace, a job manager and a storage of its own; the job store is a path of the host.
        job_manager = SimpleJobDefManager(uri_root=str(job_store))
        return deploy(job_manager, workspace=tmp_path / workspace, job_store=FilesystemStorage())

    first = server_on("first")
    job_manager = first.engine.job_def_manager
    with first.engine.new_context() as fl_ctx:
        running = job_manager.create({}, b"job content", fl_ctx)[JobMetaKey.JOB_ID.value]
        for left, status in ((RunStatus.SUBMITTED, RunStatus.DISPATCHED), (RunStatus.DISPATCHED, RunStatus.RUNNING)):
            assert job_manager.transition_status(running, left, status, fl_ctx)

    in_use = f"another server process is using job store {re.escape(os.path.realpath(job_store))}$"
    with pytest.raises(RuntimeError, match=in_use):
        server_on("second")

    # The second process opened no listener and changed no job of the first.
    assert deploy.cells == [first]
    with first.engine.new_context() as fl_ctx:
        assert job_manager.get_job(running, fl_ctx).meta[JobMetaKey.STATUS.value] == RunStatus.RUNNING.value
    assert len(deploy.started) == 3


def test_server_starts_on_a_job_store_that_holds_no_job_yet(deploy, tmp_path, monkeypatch):
    # The environment names the folder of the job store; nothing was stored in it before this server.
    monkeypatch.setenv("NVFL_JOB_STORE_ROOT", str(tmp_path / "store" / "jobs"))
    job_manager = SimpleJobDefManager(uri_root=str(tmp_path / "configured"))

    server = deploy(job_manager, job_store=FilesystemStorage())

    assert deploy.cells == [server] and len(deploy.started) == 3
    assert server.status == ServerStatus.STARTED


def test_server_starts_on_a_storage_root_that_holds_no_jobs_path_yet(deploy, tmp_path, monkeypatch):
    monkeypatch.delenv("NVFL_JOB_STORE_ROOT", raising=False)
    job_manager = SimpleJobDefManager(uri_root=str(tmp_path / "jobs"))
    job_store = FilesystemStorage(root_dir=str(tmp_path / "store"))
    # The storage keeps its objects below its own root, where no job has created the jobs path.
    assert list((tmp_path / "store").iterdir()) == []

    server = deploy(job_manager, job_store=job_store)

    assert deploy.cells == [server] and len(deploy.started) == 3
    assert server.status == ServerStatus.STARTED
    with server.engine.new_context() as fl_ctx:
        assert job_manager.get_all_jobs(fl_ctx) == []
        job_id = job_manager.create({}, b"job content", fl_ctx)[JobMetaKey.JOB_ID.value]
        assert [job.job_id for job in job_manager.get_all_jobs(fl_ctx)] == [job_id]
    assert [stored.name for stored in (tmp_path / "store").rglob(job_id)] == [job_id]
    # The jobs path is a path of the storage: the host has no folder of that name.
    assert not (tmp_path / "jobs").exists()


def test_server_does_not_start_when_it_cannot_list_its_jobs(deploy):
    job_manager = MagicMock()
    job_manager.get_jobs_by_status.side_effect = OSError("store down")

    with pytest.raises(OSError, match="store down"):
        deploy(job_manager)

    assert deploy.cells == [] and deploy.started == []
