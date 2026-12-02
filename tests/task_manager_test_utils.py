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

"""Task state for tests that drive a task manager without a communicator.

A task manager keeps no state of its own: it decides from the task and from the assignments recorded on it.
These helpers record them the way WFCommServer does.
"""

from typing import List

from nvflare.apis.client import Client
from nvflare.apis.controller_spec import ClientTask, Task
from nvflare.apis.fl_context import FLContext
from nvflare.apis.impl.task_manager import TaskCheckStatus, TaskManager
from nvflare.apis.shareable import Shareable


def scheduled_task(targets: List[str], now: float) -> Task:
    """A task created and scheduled at `now`. Its manager is built on it before the first assignment."""
    task = Task(name="train", data=Shareable())
    task.targets = list(targets)
    task.create_time = now
    task.schedule_time = now
    return task


def assign(manager: TaskManager, task: Task, client_name: str, now: float) -> ClientTask:
    """The client asks for work at `now` and the manager lets it have the task."""
    client = Client(client_name, f"token-{client_name}")
    asking = task.last_client_task_map.get(client_name) or ClientTask(client, task)
    send_status = manager.check_task_send(asking, FLContext())
    assert send_status == TaskCheckStatus.SEND, f"{client_name} was not given the task: {send_status}"

    assignment = ClientTask(client, task)
    assignment.task_sent_time = now
    assignment.task_send_count = 1
    task.last_client_task_map[client_name] = assignment
    task.client_tasks.append(assignment)
    return assignment


def receive_result(assignment: ClientTask, now: float):
    """The result of the assignment arrives at `now`."""
    assignment.result_received_time = now
