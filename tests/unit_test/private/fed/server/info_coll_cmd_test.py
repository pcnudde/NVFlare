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

"""The info collector commands are served only for a job whose server job process can be reached."""

from unittest.mock import MagicMock

import pytest

from nvflare.fuel.hci.conn import Connection
from nvflare.fuel.hci.proto import MetaKey, MetaStatusValue
from nvflare.fuel.hci.server.authz import PreAuthzReturnCode
from nvflare.private.fed.server import info_coll_cmd
from nvflare.private.fed.server.info_coll_cmd import InfoCollectorCommandModule
from nvflare.widgets.info_collector import InfoCollector

JOB_ID = "job-1"


@pytest.fixture
def authorize(monkeypatch):
    """Returns (engine, authorize): authorize() runs the authorization of ``show_stats`` for the job."""
    monkeypatch.setattr(info_coll_cmd, "ServerEngineInternalSpec", object)
    engine = MagicMock()
    engine.get_widget.return_value = InfoCollector()
    module = InfoCollectorCommandModule()
    monkeypatch.setattr(module, "authorize_job", lambda conn, args: PreAuthzReturnCode.REQUIRE_AUTHZ)

    def run():
        conn = Connection(app_ctx=engine, props={InfoCollectorCommandModule.JOB_ID: JOB_ID})
        return module.authorize_info_collection(conn, ["show_stats", JOB_ID, "server"]), conn

    return engine, run


def test_info_collection_is_refused_for_a_job_whose_server_job_cannot_be_reached(authorize):
    engine, run = authorize
    # The job may still be stored as running: it is so until it is closed.
    engine.job_runner.is_server_job_reachable.return_value = False

    result, conn = run()

    assert result == PreAuthzReturnCode.ERROR
    assert conn.buffer.meta == {MetaKey.STATUS: MetaStatusValue.JOB_NOT_RUNNING, MetaKey.INFO: JOB_ID}
    engine.job_runner.is_server_job_reachable.assert_called_once_with(JOB_ID)
    engine.get_app_run_info.assert_not_called()


def test_info_collection_asks_the_server_job_that_can_be_reached(authorize):
    engine, run = authorize
    engine.job_runner.is_server_job_reachable.return_value = True

    result, conn = run()

    assert result == PreAuthzReturnCode.REQUIRE_AUTHZ
    engine.get_app_run_info.assert_called_once_with(JOB_ID)
    assert conn.get_prop(InfoCollectorCommandModule.CONN_KEY_COLLECTOR) is engine.get_widget.return_value


def test_info_collection_is_refused_when_the_server_job_does_not_answer(authorize):
    engine, run = authorize
    engine.job_runner.is_server_job_reachable.return_value = True
    engine.get_app_run_info.return_value = None

    result, conn = run()

    assert result == PreAuthzReturnCode.ERROR
    assert conn.buffer.meta[MetaKey.STATUS] == MetaStatusValue.INVALID_JOB_ID
