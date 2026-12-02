# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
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

import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

from nvflare.apis.controller_spec import ClientTask, Task, TaskCompletionStatus
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import ReservedHeaderKey, Shareable

from .task_manager import TaskCheckStatus, TaskManager

_KEY_DYNAMIC_TARGETS = "__dynamic_targets"
_KEY_TASK_RESULT_TIMEOUT = "__task_result_timeout"


class AnyRelayTaskManager(TaskManager):
    def __init__(self, task: Task, task_result_timeout, dynamic_targets):
        """Task manager for relay controller on SendOrder.ANY.

        The task goes to one target at a time, in the order the targets ask for it, and is done when one
        result has been received for every occurrence of every target. A target that does not answer within
        task_result_timeout stops holding the task back: the next target that asks gets it, and the result
        of the overdue target still counts when it arrives.

        Args:
            task (Task): an instance of Task
            task_result_timeout (int): timeout value on reply of one client
            dynamic_targets (bool): allow clients to join after this task starts
        """
        TaskManager.__init__(self)

        if task_result_timeout is None:
            task_result_timeout = 0

        task.props[_KEY_DYNAMIC_TARGETS] = dynamic_targets
        task.props[_KEY_TASK_RESULT_TIMEOUT] = task_result_timeout

    @staticmethod
    def _owed(task: Task) -> Dict[str, int]:
        """Target name => results still missing (occurrences in the targets minus results received from it)."""
        owed = Counter(task.targets or [])
        for client_task in task.client_tasks:
            if client_task.result_received_time is not None:
                owed[client_task.client.name] -= 1
        return {name: missing for name, missing in owed.items() if missing > 0}

    @staticmethod
    def _pending(task: Task) -> Optional[ClientTask]:
        """The most recent assignment if it has no result yet."""
        last = task.client_tasks[-1] if task.client_tasks else None
        return last if last is not None and last.result_received_time is None else None

    def check_task_send(self, client_task: ClientTask, fl_ctx: FLContext) -> TaskCheckStatus:
        """Determine whether the task should be sent to the client.

        Args:
            client_task (ClientTask): the task processing state of the client
            fl_ctx (FLContext): fl context that comes with the task request

        Returns:
            TaskCheckStatus: NO_BLOCK for not sending the task, BLOCK for waiting, SEND for OK to send
        """
        client_name = client_task.client.name
        task = client_task.task
        if task.props[_KEY_DYNAMIC_TARGETS]:
            if task.targets is None:
                task.targets = []
            if client_name not in task.targets:
                task.targets.append(client_name)

        if client_name not in self._owed(task):
            # this client is not a target, or it has answered for each of its occurrences
            return TaskCheckStatus.NO_BLOCK

        # only one assignment is waited for at a time
        pending = self._pending(task)
        if pending is not None:
            task_result_timeout = task.props[_KEY_TASK_RESULT_TIMEOUT]
            if not task_result_timeout or time.time() - pending.task_sent_time <= task_result_timeout:
                return TaskCheckStatus.BLOCK

        return TaskCheckStatus.SEND

    def check_task_exit(self, task: Task) -> Tuple[bool, TaskCompletionStatus]:
        """Determine whether the task should exit.

        Args:
            task (Task): an instance of Task

        Returns:
            Tuple[bool, TaskCompletionStatus]:
                first entry in the tuple means whether to exit the task or not.  If it's True, the task should exit.
                second entry in the tuple indicates the TaskCompletionStatus.
        """
        if not task.targets or self._owed(task):
            # nobody has joined yet, or a target has not answered
            return False, TaskCompletionStatus.IGNORED

        return True, TaskCompletionStatus.OK

    def get_blocking_clients(self, task: Task) -> List[str]:
        """Determine the clients that the task is waiting for in its current state.

        Args:
            task (Task): an instance of Task

        Returns:
            List[str]: names of the targets that have not returned all their results; only the name of the
            client that has the task when there is no task result timeout to hand the task to another target.
        """
        pending = self._pending(task)
        if pending is not None and not task.props[_KEY_TASK_RESULT_TIMEOUT]:
            return [pending.client.name]
        return list(self._owed(task))

    def check_task_result(self, result: Shareable, client_task: ClientTask, fl_ctx: FLContext):
        """Check the result received from the client.

        See whether the client_task is the last one in the task's list
        If not, then it is a late response and ReservedHeaderKey.REPLY_IS_LATE is
        set to True in result's header.

        Args:
            result (Shareable): an instance of Shareable
            client_task (ClientTask): the task processing state of the client
            fl_ctx (FLContext): fl context that comes with the task request
        """
        task = client_task.task
        if client_task != task.client_tasks[-1]:
            result.set_header(key=ReservedHeaderKey.REPLY_IS_LATE, value=True)
