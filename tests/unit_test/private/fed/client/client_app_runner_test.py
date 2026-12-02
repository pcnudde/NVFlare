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

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nvflare.fuel.common.excepts import ConfigError
from nvflare.private.defs import ClientEndReason
from nvflare.private.fed.client import client_app_runner
from nvflare.private.fed.utils.end_cause import EndOutcome, ProcessEndCause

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


def test_client_runner_records_into_the_end_cause_of_the_job_process(tmp_path, monkeypatch):
    runner_class = MagicMock()
    monkeypatch.setattr(client_app_runner, "Workspace", MagicMock())
    monkeypatch.setattr(client_app_runner, "ClientJsonConfigurator", lambda **_kwargs: MagicMock(config_data={}))
    monkeypatch.setattr(client_app_runner, "get_job_meta_from_workspace", lambda *_args: {})
    monkeypatch.setattr(client_app_runner, "validate_cj_execution_lifetime", lambda *_args: None)
    monkeypatch.setattr(client_app_runner, "create_privacy_manager", MagicMock())
    monkeypatch.setattr(client_app_runner.PrivacyService, "initialize", MagicMock())
    monkeypatch.setattr(client_app_runner, "ClientRunner", runner_class)
    cause = ProcessEndCause()
    app = client_app_runner.ClientAppRunner(end_cause=cause)
    app.create_run_manager = MagicMock()
    args = SimpleNamespace(
        workspace=str(tmp_path), client_name="site", job_id="job", client_config="config.json", set=[]
    )

    runner = app.create_client_runner(str(tmp_path), args, "config", MagicMock(), False)

    assert runner is runner_class.return_value
    assert runner_class.call_args.kwargs["end_cause"] is cause
    assert app.end_cause is cause


@pytest.mark.parametrize("runner_exists", [True, False])
def test_parent_loss_is_the_end_cause_and_stops_the_run(runner_exists):
    app = client_app_runner.ClientAppRunner()
    if runner_exists:
        app.client_runner = MagicMock()

    app.parent_lost()

    # Without a runner there is no run to stop yet: the recorded cause keeps the run from starting.
    assert (app.end_cause.outcome, app.end_cause.reason) == (EndOutcome.ABORTED, ClientEndReason.PARENT_LOST)
    if runner_exists:
        app.client_runner.abort.assert_called_once_with()


def test_end_of_the_run_is_logged_with_its_cause(caplog):
    events = []
    app, client = _boot(events)
    runner = MagicMock()

    def run(*_args, on_end, **_kwargs):
        app.end_cause.set(EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.RUNNER_FAILED, "task loop failed")
        on_end()

    runner.run.side_effect = run
    app.create_client_runner = lambda *_args: runner

    with caplog.at_level(logging.INFO):
        app.start_run("/app", _JOB_ARGS, "config", client, True, [])

    assert "outcome=execution_exception, reason=runner_failed, detail=task loop failed" in caplog.text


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
