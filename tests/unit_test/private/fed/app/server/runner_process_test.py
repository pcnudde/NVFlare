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

"""The boot of a server job process, from its arguments to the start of the run."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nvflare.apis.fl_constant import ServerCommandKey, ServerCommandNames
from nvflare.fuel.f3.cellnet.defs import ReturnCode
from nvflare.fuel.f3.cellnet.utils import make_reply
from nvflare.private.defs import JobProcessReplyKey
from nvflare.private.fed.app.server import runner_process
from nvflare.private.fed.server import server_app_runner
from nvflare.private.fed.server.server_engine import ServerEngine
from nvflare.private.fed.utils.end_cause import EndOutcome, EndReason, ProcessEndCause

JOB_ID = "job-1"


class _JobProcess:
    """A server job process whose parent, configuration and runtime are stand-ins; the boot sequence is real."""

    def __init__(self, tmp_path, monkeypatch):
        self.args = SimpleNamespace(
            set=[],
            workspace=str(tmp_path),
            job_id=JOB_ID,
            token_signature="signature",
            ssid="session",
            app_root=str(tmp_path),
            root_url="root",
            parent_url="parent",
        )
        self.parent = MagicMock(name="job_cell")
        self.parent.core_cell.is_cell_connected.return_value = True
        self.end_cause = ProcessEndCause()
        self.server = MagicMock(name="server")
        self.server.end_cause = self.end_cause
        self.server.stop_run.side_effect = lambda outcome, reason, detail="": self.end_cause.set(
            outcome, reason, detail or ""
        )
        self.server.engine = MagicMock(spec=ServerEngine, engine_info=MagicMock(name="engine_info"))
        self.server.create_job_cell.return_value = self.parent

        config = MagicMock(name="starter_config")
        config.deployer.create_fl_server.return_value = ({}, self.server)
        monkeypatch.setattr(runner_process, "parse_vars", lambda _: {"secure_train": False})
        monkeypatch.setattr(runner_process, "FLServerStarterConfiger", lambda **_: config)
        monkeypatch.setattr(runner_process.os, "chdir", lambda _: None)
        local_threading = SimpleNamespace(**vars(runner_process.threading))
        local_threading.Thread = MagicMock(name="parent_monitor")
        monkeypatch.setattr(runner_process, "threading", local_threading)
        for name in (
            "Workspace",
            "JobResourceCollector",
            "download_workspace",
            "refresh_custom_dir_import_path",
            "set_stats_pool_config_for_job",
            "fobs_initialize",
            "security_init_for_job",
            "configure_logging",
            "get_script_logger",
            "register_ext_decomposers",
            "set_add_auth_headers_filters",
            "shutdown_job_process_runtime",
        ):
            monkeypatch.setattr(runner_process, name, MagicMock(name=name))
        monkeypatch.setattr(server_app_runner, "ServerJsonConfigurator", MagicMock(name="job_config"))
        monkeypatch.setattr(server_app_runner, "_set_up_run_config", MagicMock(name="run_config"))

    def parent_answers(self, payload, return_code=ReturnCode.OK):
        self.parent.send_request.return_value = make_reply(return_code, "", payload)

    def run(self):
        return runner_process.main(self.args)

    def requests_to_parent(self):
        return [call.kwargs["topic"] for call in self.parent.send_request.call_args_list]


@pytest.fixture
def process(tmp_path, monkeypatch):
    return _JobProcess(tmp_path, monkeypatch)


def test_hello_participants_are_set_before_start_run(process):
    participants = {ServerCommandKey.JOB_ID: JOB_ID, ServerCommandKey.CLIENTS: {"token-1": "site-1"}}
    process.parent_answers(participants)
    steps = []
    process.server.engine.set_job_participants.side_effect = lambda reply: steps.append(("participants", reply))
    process.server.start_run.side_effect = lambda job_id, *_: steps.append(("run", job_id))

    process.run()

    assert steps == [("participants", participants), ("run", JOB_ID)]
    assert process.requests_to_parent() == [ServerCommandNames.GET_CLIENTS]
    assert not process.end_cause.is_set()


def test_hello_stop_skips_start_run(process):
    process.parent_answers(
        {JobProcessReplyKey.STOP: EndReason.STOP_REQUESTED, JobProcessReplyKey.DETAIL: "aborted while starting"}
    )

    process.run()

    process.server.start_run.assert_not_called()
    process.server.engine.set_job_participants.assert_not_called()
    assert (process.end_cause.outcome, process.end_cause.reason, process.end_cause.detail) == (
        EndOutcome.ABORTED,
        EndReason.STOP_REQUESTED,
        "aborted while starting",
    )
    assert process.requests_to_parent() == [ServerCommandNames.GET_CLIENTS]
    process.server.stop_training.assert_called_once_with()
