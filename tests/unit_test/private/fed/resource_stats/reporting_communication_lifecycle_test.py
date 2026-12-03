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

"""Reporting samples counters without changing normal job lifecycle."""

import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nvflare.apis.job_def import RunStatus
from nvflare.apis.job_launcher_spec import JobReturnCode
from nvflare.private.defs import RequestHeader
from nvflare.private.fed.app import job_process_cleanup
from nvflare.private.fed.app.client import worker_process
from nvflare.private.fed.app.server import runner_process
from nvflare.private.fed.resource_stats.handoff import LAUNCH_GENERATION_OPTION
from nvflare.private.fed.server import job_runner
from nvflare.private.fed.server.job_record import CLOSE_RETRY_CAP
from tests.job_lifecycle_test_utils import RIG_WATCHDOG, RunnerRig


class _StartupObserved(Exception):
    pass


@pytest.mark.parametrize("module", [worker_process, runner_process])
@pytest.mark.parametrize("failed", [False, True])
def test_collection_keeps_existing_workspace_and_import_order(module, failed, tmp_path, monkeypatch):
    events = []
    args = SimpleNamespace(set=[], workspace=str(tmp_path), client_name="site-1", job_id="job-1")
    monkeypatch.setenv("PYTHONPATH", "existing-custom-import-path")
    original_path = sys.path[:]
    monkeypatch.setattr(module, "parse_vars", lambda _: {})
    monkeypatch.setattr(module, "Workspace", MagicMock())

    collector_options = []

    def collect(**kwargs):
        events.append("capacity")
        collector_options.append(kwargs)
        if failed:
            raise OSError("optional observation unavailable")

    monkeypatch.setattr(module, "JobResourceCollector", collect)
    monkeypatch.setattr(module, "download_workspace", lambda *_: events.append("download"))
    monkeypatch.setattr(module, "refresh_custom_dir_import_path", lambda *_: events.append("refresh"))

    def normal_configuration(*_):
        events.append("configuration")
        raise _StartupObserved()

    monkeypatch.setattr(module, "set_stats_pool_config_for_job", normal_configuration)
    with pytest.raises(_StartupObserved):
        module.main(args)

    assert events == ["download", "refresh", "capacity", "configuration"]
    assert collector_options == [{}]
    assert sys.path == original_path
    assert os.environ["PYTHONPATH"] == "existing-custom-import-path"


@pytest.mark.parametrize("module", [worker_process, runner_process])
@pytest.mark.parametrize("callbacks_drained", [False, True])
def test_job_samples_actual_cell_before_existing_archive(module, callbacks_drained, tmp_path, monkeypatch):
    events = []
    generation_option = RequestHeader.CJ_LAUNCH_ID if module is worker_process else LAUNCH_GENERATION_OPTION
    args = SimpleNamespace(
        set=[f"{generation_option}=00017"],
        workspace=str(tmp_path),
        client_name="site-1",
        job_id="job-1",
        token="token",
        token_signature="signature",
        ssid="session",
        app_root=str(tmp_path),
        root_url="root",
        parent_url="parent",
    )
    workspace = MagicMock()
    app_runner, server, client, config = MagicMock(), MagicMock(), MagicMock(), MagicMock()
    collector = MagicMock()

    def parse_options(options):
        options.clear()  # Configurers may later replace the mutable option list.
        return {"secure_train": False}

    monkeypatch.setattr(module, "parse_vars", parse_options)
    monkeypatch.setattr(module, "Workspace", lambda *_, **__: workspace)
    monkeypatch.setattr(module, "JobResourceCollector", lambda *_, **__: collector)
    local_threading = SimpleNamespace(**vars(module.threading))
    local_threading.Thread = MagicMock()
    monkeypatch.setattr(module, "threading", local_threading)
    for name in (
        "download_workspace",
        "refresh_custom_dir_import_path",
        "set_stats_pool_config_for_job",
        "fobs_initialize",
        "security_init_for_job",
        "configure_logging",
        "register_ext_decomposers",
    ):
        monkeypatch.setattr(module, name, MagicMock())
    monkeypatch.setattr(module, "get_script_logger", MagicMock())
    monkeypatch.setattr(module, "write_terminal_handoff", MagicMock())
    monkeypatch.setattr(module, "create_stats_pool_files_for_job", lambda *_: events.append("stats"))
    monkeypatch.setattr(module, "upload_results_on_shutdown", lambda *_, **__: events.append("upload"))
    monkeypatch.setattr(job_process_cleanup, "shutdown_f3_streaming", lambda: events.append("streams"))
    monkeypatch.setattr(job_process_cleanup, "security_close", lambda: events.append("security"))

    def snapshot(cell, *, incomplete):
        assert cell is (client.cell if module is worker_process else server.cell)
        assert incomplete is (not callbacks_drained)
        events.append("snapshot")
        return {"sent_bytes": 7, "received_bytes": 11}

    monkeypatch.setattr(module, "snapshot_message_traffic", snapshot)

    callback_timeouts = []

    def drain(timeout):
        callback_timeouts.append(timeout)
        events.append("callbacks")
        return callbacks_drained

    if module is worker_process:
        monkeypatch.setattr(module, "FLClientStarterConfiger", lambda **_: config)
        config.base_deployer.create_fed_client.return_value = client
        monkeypatch.setattr(module, "ClientAppRunner", lambda **_: app_runner)
        app_runner.close.side_effect = lambda: events.append("stop_commands")
        app_runner.wait_for_command_callbacks.side_effect = drain
        client.stop_cell.side_effect = lambda: events.append("cell")
    else:
        monkeypatch.setattr(module.os, "chdir", lambda _: None)
        monkeypatch.setattr(module, "FLServerStarterConfiger", lambda **_: config)
        config.deployer.create_fl_server.return_value = ({}, server)
        monkeypatch.setattr(module, "ServerAppRunner", lambda _: app_runner)
        monkeypatch.setattr(module, "ParentLink", MagicMock())
        module.ParentLink.return_value.report_until_done.side_effect = lambda: events.append("report")
        monkeypatch.setattr(module, "set_add_auth_headers_filters", MagicMock())
        server.command_agent.shutdown.side_effect = lambda: events.append("stop_commands")
        server.command_agent.wait_for_callbacks.side_effect = drain
        server.create_job_cell.return_value = server.cell
        server.cell.stop.side_effect = lambda: events.append("cell")

    module.main(args)

    expected = ["stop_commands", "callbacks", "snapshot", "stats", "upload", "streams", "cell"]
    if module is runner_process:
        assert server.ssid == args.ssid
        module.ParentLink.assert_called_once_with(server.cell, args.job_id, server.end_cause, server.stop_run)
        assert server.parent_link is module.ParentLink.return_value
        # The parent is told the outcome while the process still takes commands and has its cell.
        expected.insert(0, "report")
    if not callbacks_drained:
        collector.mark_cpu_consumption_incomplete.assert_called_once_with()
    expected += ["callbacks", "security"]
    assert events == expected
    assert callback_timeouts == [0.0, 5.0]
    collector.finish.assert_called_once_with(message_traffic={"sent_bytes": 7, "received_bytes": 11})
    assert module.write_terminal_handoff.call_args.kwargs["launch_generation"] == "00017"


@RIG_WATCHDOG
@pytest.mark.parametrize("failure_stage", [None, "archive", "status"])
def test_parent_finalizes_before_archive_and_terminal_publication(failure_stage, tmp_path, monkeypatch):
    rig = RunnerRig(tmp_path, monkeypatch)
    try:
        events = []
        job_id = rig.run_job()
        rig.stop(job_id)
        rig.sj_exit(job_id, JobReturnCode.ABORTED)
        finalize_job = rig.runner.resource_stats.finalize_job
        archive_workspace = job_runner.archive_workspace
        transition_status = rig.store._manager.transition_status

        def finalize(job_id):
            events.append("finalize")
            return finalize_job(job_id)

        def archive(*args):
            events.append("archive")
            if failure_stage == "archive" and events.count("archive") == 1:
                raise OSError("archive not ready")
            return archive_workspace(*args)

        def publish(*args, **kwargs):
            events.append("status")
            if failure_stage == "status" and events.count("status") == 1:
                raise OSError("status store not ready")
            return transition_status(*args, **kwargs)

        monkeypatch.setattr(rig.runner.resource_stats, "finalize_job", finalize)
        monkeypatch.setattr(job_runner, "archive_workspace", archive)
        monkeypatch.setattr(rig.store._manager, "transition_status", publish)

        assert rig.run_close() == 1
        if failure_stage:
            # The statistics of the job are final: the step that failed is repeated, they are not.
            assert rig.view(job_id).stats_done is True
            assert rig.status(job_id) == RunStatus.RUNNING
            rig.clock.advance(CLOSE_RETRY_CAP)
            assert rig.run_close() == 1

        expected = {
            None: ["finalize", "archive", "status"],
            "archive": ["finalize", "archive", "archive", "status"],
            "status": ["finalize", "archive", "status", "status"],
        }
        assert events == expected[failure_stage]
        assert rig.status(job_id) == RunStatus.FINISHED_ABORTED
        assert rig.registry.views() == []
    finally:
        rig.close()
