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

"""A job of fixed-length rounds: every site marks its run folder, holds each task for a set time and returns it."""

from pathlib import Path

from nvflare.apis.controller_spec import Task
from nvflare.apis.executor import Executor
from nvflare.apis.fl_constant import ReturnCode
from nvflare.apis.impl.controller import Controller
from nvflare.apis.shareable import Shareable, make_reply

TASK_NAME = "hold"
TASK_STARTED = "hold_task_started"


class RoundController(Controller):
    def __init__(self, rounds=1, task_seconds=0.5):
        super().__init__()
        self.rounds = rounds
        self.task_seconds = task_seconds

    def start_controller(self, fl_ctx):
        pass

    def control_flow(self, abort_signal, fl_ctx):
        for _ in range(self.rounds):
            if abort_signal.triggered:
                return
            data = Shareable()
            data["seconds"] = self.task_seconds
            self.broadcast_and_wait(Task(TASK_NAME, data), fl_ctx, abort_signal=abort_signal)

    def stop_controller(self, fl_ctx):
        pass


class HoldExecutor(Executor):
    def execute(self, task_name, shareable, fl_ctx, abort_signal):
        run_dir = fl_ctx.get_engine().get_workspace().get_run_dir(fl_ctx.get_job_id())
        Path(run_dir, TASK_STARTED).touch()
        if abort_signal.wait(shareable["seconds"]):
            return make_reply(ReturnCode.TASK_ABORTED)
        return make_reply(ReturnCode.OK)
