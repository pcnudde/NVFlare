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

from unittest.mock import MagicMock, patch

from nvflare.apis.fl_constant import FLContextKey
from nvflare.apis.fl_context import FLContext
from nvflare.private.fed.client.client_engine import ClientEngine
from nvflare.private.fed.simulator.simulator_client_engine import SimulatorParentClientEngine
from nvflare.private.fed.simulator.simulator_const import SimulatorConstants


def _engine():
    context = FLContext()
    with (
        patch.object(ClientEngine, "__init__", return_value=None),
        patch.object(ClientEngine, "new_context", return_value=context),
    ):
        engine = SimulatorParentClientEngine(MagicMock(), MagicMock())
    engine.client_executor = MagicMock()
    return engine, context


def test_simulator_parent_lists_the_simulator_job_without_the_executor():
    engine, context = _engine()

    assert engine.get_all_job_ids() == [SimulatorConstants.JOB_NAME]
    assert context.get_prop(FLContextKey.SIMULATE_MODE) is True
    assert not engine.client_executor.mock_calls


def test_simulator_parent_stop_forgets_the_job_without_the_executor():
    engine, _ = _engine()

    assert engine.stop_job(SimulatorConstants.JOB_NAME, "run ended") == "Abort signal has been sent to the client App."
    assert engine.get_all_job_ids() == []
    assert engine.stop_job(SimulatorConstants.JOB_NAME, "run ended") == "Client app already stopped."
    assert not engine.client_executor.mock_calls
