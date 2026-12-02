# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.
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

from nvflare.apis.fl_constant import FLContextKey
from nvflare.private.fed.client.client_engine import ClientEngine
from nvflare.private.fed.simulator.simulator_const import SimulatorConstants


class SimulatorParentClientEngine(ClientEngine):
    def __init__(self, client, args, rank=0):
        super().__init__(client, args, rank)
        fl_ctx = self.new_context()
        fl_ctx.set_prop(FLContextKey.SIMULATE_MODE, True, private=True, sticky=True)
        self._job_ids = {SimulatorConstants.JOB_NAME}

    def get_all_job_ids(self):
        return list(self._job_ids)

    def stop_job(self, job_id: str, reason: str) -> str:
        if job_id not in self._job_ids:
            return "Client app already stopped."
        self._job_ids.discard(job_id)
        return "Abort signal has been sent to the client App."
