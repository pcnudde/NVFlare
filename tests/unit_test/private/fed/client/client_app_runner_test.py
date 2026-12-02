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

"""Client job boot: the job cell, the job config and the task accounting selected from it."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nvflare.fuel.common.excepts import ConfigError
from nvflare.private.fed.client import client_app_runner

_JOB_ARGS = SimpleNamespace(job_id="job-1", sp_target="server:8002", sp_scheme="grpc")


def _boot(events):
    """A ClientAppRunner and a fed client whose boot steps record their order."""
    client = MagicMock()
    client._get_project_name.return_value = "project"
    client.connect_to_server.side_effect = lambda *target: events.append(("cell", target))
    client.set_client_runner.side_effect = lambda _runner: events.append("runner bound to cell")
    app = client_app_runner.ClientAppRunner()
    app.start_command_agent = lambda *_args: events.append("command agent")
    app.sync_up_parents_process = lambda _client: events.append("sync")
    app.notify_job_status = MagicMock()
    return app, client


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
