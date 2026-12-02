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

import pytest

from nvflare.apis.impl.task_manager import TaskManager
from tests.task_manager_test_utils import assign, receive_result, scheduled_task

_NOW = 1000.0
_TARGETS = ["site-0", "site-1", "site-2"]


def test_default_blocking_clients_are_the_targets_without_a_result():
    manager = TaskManager()
    task = scheduled_task(_TARGETS, _NOW)
    assert manager.get_blocking_clients(task) == _TARGETS

    working = assign(manager, task, "site-1", _NOW)
    receive_result(assign(manager, task, "site-0", _NOW), _NOW)
    # Having the task is not an answer: site-1 is still waited for.
    assert manager.get_blocking_clients(task) == ["site-1", "site-2"]

    receive_result(working, _NOW)
    receive_result(assign(manager, task, "site-2", _NOW), _NOW)
    assert manager.get_blocking_clients(task) == []


@pytest.mark.parametrize("targets", [None, []])
def test_default_blocking_clients_without_targets(targets):
    task = scheduled_task([], _NOW)
    task.targets = targets

    # A task for whichever client asks is not waiting for a specific one.
    assert TaskManager().get_blocking_clients(task) == []
