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

from nvflare.apis.impl.bcast_manager import BcastForeverTaskManager, BcastTaskManager
from tests.task_manager_test_utils import assign, receive_result, scheduled_task

_NOW = 1000.0
_TARGETS = ["site-0", "site-1", "site-2"]


def test_broadcast_blocking_clients_are_the_targets_without_a_result():
    task = scheduled_task(_TARGETS, _NOW)
    manager = BcastTaskManager(task, min_responses=1)
    assert manager.get_blocking_clients(task) == _TARGETS

    receive_result(assign(manager, task, "site-0", _NOW), _NOW)

    # min_responses decides when the broadcast may end, not which targets it still waits for.
    assert manager.get_blocking_clients(task) == ["site-1", "site-2"]


def test_broadcast_forever_blocking_clients_are_all_targets():
    task = scheduled_task(_TARGETS, _NOW)
    manager = BcastForeverTaskManager()
    assert manager.get_blocking_clients(task) == _TARGETS

    for client_name in ("site-0", "site-1"):
        receive_result(assign(manager, task, client_name, _NOW), _NOW)

    # A target that answered is given the task again when it asks, so it keeps the task going.
    assert manager.get_blocking_clients(task) == _TARGETS


def test_broadcast_forever_blocking_clients_without_targets():
    task = scheduled_task([], _NOW)

    assert BcastForeverTaskManager().get_blocking_clients(task) == []
