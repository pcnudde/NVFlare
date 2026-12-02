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

from nvflare.apis.impl import any_relay_manager
from nvflare.apis.impl.any_relay_manager import AnyRelayTaskManager
from tests.task_manager_test_utils import assign, receive_result, scheduled_task
from tests.timing_utils import ManualClock

_TARGETS = ["site-0", "site-1", "site-2"]
_RESULT_TIMEOUT = 10


@pytest.fixture
def clock(monkeypatch):
    clock = ManualClock()
    monkeypatch.setattr(any_relay_manager, "time", clock)
    return clock


def _relay(clock, targets=_TARGETS, task_result_timeout=0, dynamic_targets=False):
    task = scheduled_task(targets, clock.time())
    manager = AnyRelayTaskManager(task, task_result_timeout=task_result_timeout, dynamic_targets=dynamic_targets)
    return manager, task


def test_any_relay_blocking_clients_without_targets(clock):
    manager, task = _relay(clock, targets=[], dynamic_targets=True)

    # Nobody has joined the relay yet: it is not waiting for a specific client.
    assert manager.get_blocking_clients(task) == []


@pytest.mark.parametrize(
    "targets, expected",
    [
        (_TARGETS, _TARGETS),
        # a target that takes two turns is one client to wait for
        (["site-0", "site-1", "site-0"], ["site-0", "site-1"]),
    ],
)
def test_any_relay_blocking_clients_before_first_assignment(clock, targets, expected):
    manager, task = _relay(clock, targets=targets)

    assert manager.get_blocking_clients(task) == expected


def test_any_relay_without_result_timeout_blocks_on_its_assignee(clock):
    manager, task = _relay(clock)

    assign(manager, task, "site-1", clock.time())
    # No other target gets the task before the assignee answers, however long that takes.
    clock.advance(3600)

    assert manager.get_blocking_clients(task) == ["site-1"]


def test_any_relay_with_result_timeout_blocks_on_every_target_without_a_result(clock):
    manager, task = _relay(clock, task_result_timeout=_RESULT_TIMEOUT)

    assign(manager, task, "site-1", clock.time())
    # The other targets take over once the assignee is overdue, so they count before and after that.
    assert manager.get_blocking_clients(task) == _TARGETS

    clock.advance(_RESULT_TIMEOUT + 1)
    assert manager.get_blocking_clients(task) == _TARGETS


def test_any_relay_blocking_clients_after_results(clock):
    manager, task = _relay(clock)

    receive_result(assign(manager, task, "site-1", clock.time()), clock.time())
    assert manager.get_blocking_clients(task) == ["site-0", "site-2"]

    for client_name in ("site-2", "site-0"):
        receive_result(assign(manager, task, client_name, clock.time()), clock.time())
    assert manager.get_blocking_clients(task) == []


def test_any_relay_blocks_on_overdue_assignee_after_the_others_answered(clock):
    manager, task = _relay(clock, task_result_timeout=_RESULT_TIMEOUT)

    assign(manager, task, "site-0", clock.time())
    clock.advance(_RESULT_TIMEOUT + 1)
    for client_name in ("site-1", "site-2"):
        receive_result(assign(manager, task, client_name, clock.time()), clock.time())

    # Only the result of the overdue assignee is missing.
    assert manager.get_blocking_clients(task) == ["site-0"]
