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

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nvflare.apis.fl_constant import SystemComponents
from nvflare.private.defs import ERROR_MSG_PREFIX
from nvflare.private.fed.client.client_engine import ClientEngine

JOB_ID = "7c9e6679-7425-40de-944b-e07fc1f90ae7"


def _engine_with_site_deployer(tmp_path):
    (tmp_path / "startup").mkdir()
    (tmp_path / "local").mkdir()
    deployer = MagicMock()
    deployer.deploy.return_value = None
    engine = ClientEngine.__new__(ClientEngine)
    engine.args = SimpleNamespace(workspace=str(tmp_path))
    engine.client = SimpleNamespace(components={SystemComponents.APP_DEPLOYER: deployer})
    engine.new_context = MagicMock()
    return engine, deployer


@pytest.mark.parametrize("job_id", ["job-1", "simulate_job", JOB_ID.upper(), None])
def test_deploy_requires_uuid_job_id(tmp_path, job_id):
    engine, deployer = _engine_with_site_deployer(tmp_path)

    reply = engine.deploy_app("app", job_id, {}, "site-1", b"app content")

    assert reply == f"{ERROR_MSG_PREFIX}: invalid job id"
    deployer.deploy.assert_not_called()


def test_deploy_hands_a_uuid_job_id_to_the_site_deployer(tmp_path):
    engine, deployer = _engine_with_site_deployer(tmp_path)

    reply = engine.deploy_app("app", JOB_ID, {"name": "job"}, "site-1", b"app content")

    assert reply == ""
    deployed = deployer.deploy.call_args.kwargs
    assert (deployed["job_id"], deployed["app_name"], deployed["job_meta"]) == (JOB_ID, "app", {"name": "job"})
    assert deployed["app_data"] == b"app content"


@pytest.mark.parametrize("job_id", ["job-1", "simulate_job", JOB_ID.upper(), None])
def test_delete_run_requires_uuid_job_id(tmp_path, job_id):
    engine, _ = _engine_with_site_deployer(tmp_path)
    engine.client_executor = MagicMock()

    reply = engine.delete_run(job_id)

    assert reply == f"{ERROR_MSG_PREFIX}: invalid job id"
    engine.client_executor.delete_run.assert_not_called()


def test_delete_run_hands_a_uuid_job_id_to_the_executor(tmp_path):
    engine, _ = _engine_with_site_deployer(tmp_path)
    engine.client_executor = MagicMock()

    reply = engine.delete_run(JOB_ID)

    engine.client_executor.delete_run.assert_called_once_with(JOB_ID, str(tmp_path / JOB_ID))
    assert reply == f"Delete run folder: {tmp_path / JOB_ID}."
