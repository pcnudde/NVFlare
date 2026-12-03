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

from types import SimpleNamespace
from unittest.mock import MagicMock

from nvflare.apis.fl_component import FLComponent
from nvflare.apis.fl_constant import SystemComponents
from nvflare.private.fed.app.deployer import server_deployer
from nvflare.private.fed.app.deployer.server_deployer import ServerDeployer
from nvflare.private.fed.server.fed_server import FederatedServer
from nvflare.private.fed.server.server_status import ServerStatus


class _Scheduler(FLComponent):
    pass


def test_deploy_starts_the_job_runner(tmp_path, monkeypatch):
    for folder in ("startup", "local"):
        (tmp_path / folder).mkdir()
    args = SimpleNamespace(workspace=str(tmp_path), set=[], config_folder="config")
    # No listener is opened: the cell of the server is not under test.
    monkeypatch.setattr(FederatedServer, "deploy", lambda self, args, **kwargs: None)
    monkeypatch.setattr(server_deployer, "component_security_check", lambda fl_ctx: None)
    started = []
    monkeypatch.setattr(
        server_deployer.JobRunner, "_spawn", lambda self, name, target, *args: started.append((name, target))
    )
    job_manager, scheduler = MagicMock(), _Scheduler()
    deployer = ServerDeployer()
    deployer.build(
        {
            "server_config": [{"name": "project", "service": {"target": "localhost:8002"}}],
            "secure_train": False,
            "app_validator": None,
            "server_host": None,
            "server_components": {
                SystemComponents.JOB_MANAGER: job_manager,
                SystemComponents.JOB_SCHEDULER: scheduler,
            },
            "server_handlers": [],
        }
    )

    server = deployer.deploy(args)
    try:
        runner = server.engine.job_runner
        # Without these the server takes no job from its queue and closes none.
        assert started == [
            ("job-admission", runner.admission._loop),
            ("job-finalizer", runner._finalizer_loop),
            ("job-close", runner._close_loop),
        ]
        assert runner.engine is server.engine
        assert server.engine.job_def_manager is job_manager
        assert server.engine.get_component(SystemComponents.JOB_RUNNER) is runner
        # The start of the system gives the job runner its scheduler and makes admission look for queued jobs.
        assert runner.scheduler is scheduler
        assert runner.admission._wake.is_set()
        assert server.status == ServerStatus.STARTED
    finally:
        server.engine.close()
