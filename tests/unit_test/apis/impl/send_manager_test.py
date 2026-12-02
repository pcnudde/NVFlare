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

from nvflare.apis.controller_spec import SendOrder
from nvflare.apis.impl import send_manager
from nvflare.apis.impl.send_manager import SendTaskManager
from tests.task_manager_test_utils import assign, scheduled_task
from tests.timing_utils import ManualClock

_TARGETS = ["site-0", "site-1", "site-2"]


@pytest.fixture
def clock(monkeypatch):
    clock = ManualClock()
    monkeypatch.setattr(send_manager, "time", clock)
    return clock


@pytest.mark.parametrize(
    "send_order, task_assignment_timeout, expected",
    [
        # without an assignment timeout the order never moves on from the first target
        (SendOrder.SEQUENTIAL, 0, ["site-0"]),
        (SendOrder.SEQUENTIAL, None, ["site-0"]),
        (SendOrder.SEQUENTIAL, 5, _TARGETS),
        (SendOrder.ANY, 0, _TARGETS),
        (SendOrder.ANY, 5, _TARGETS),
    ],
)
def test_unassigned_send_blocks_on_the_targets_that_can_get_it(clock, send_order, task_assignment_timeout, expected):
    task = scheduled_task(_TARGETS, clock.time())
    manager = SendTaskManager(task, send_order, task_assignment_timeout)

    assert manager.get_blocking_clients(task) == expected


@pytest.mark.parametrize(
    "send_order, task_assignment_timeout, assignee",
    [
        (SendOrder.SEQUENTIAL, 0, "site-0"),
        (SendOrder.SEQUENTIAL, 5, "site-0"),
        (SendOrder.ANY, 0, "site-1"),
        (SendOrder.ANY, 5, "site-2"),
    ],
)
def test_assigned_send_blocks_on_its_assignee(clock, send_order, task_assignment_timeout, assignee):
    task = scheduled_task(_TARGETS, clock.time())
    manager = SendTaskManager(task, send_order, task_assignment_timeout)

    assign(manager, task, assignee, clock.time())
    # Time does not hand the task to another target once it is assigned.
    clock.advance(3600)

    assert manager.get_blocking_clients(task) == [assignee]
