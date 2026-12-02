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

import time
import uuid

import pytest

from nvflare.apis.client import Client
from nvflare.apis.controller_spec import ClientTask, Task, TaskCompletionStatus
from nvflare.apis.fl_context import FLContext
from nvflare.apis.impl import seq_relay_manager
from nvflare.apis.impl.seq_relay_manager import SequentialRelayTaskManager
from nvflare.apis.impl.task_manager import TaskCheckStatus
from nvflare.apis.shareable import Shareable
from tests.task_manager_test_utils import assign, receive_result, scheduled_task
from tests.timing_utils import ManualClock

_TARGETS = ["site-0", "site-1", "site-2"]
_ASSIGNMENT_TIMEOUT = 5
_RESULT_TIMEOUT = 10
# (task_assignment_timeout, the targets that can get the task once site-0 has had its turn): without an assignment
# timeout only the next target in the order can, with one the turn passes on to the targets after it.
_TURN_AFTER_SITE_0 = [(0, ["site-1"]), (_ASSIGNMENT_TIMEOUT, ["site-1", "site-2"])]


def _manager_and_task(targets):
    task = Task(name="__test_task", data=Shareable())
    task.targets = targets
    task.schedule_time = time.time()
    manager = SequentialRelayTaskManager(
        task=task,
        task_assignment_timeout=1,
        task_result_timeout=1,
        dynamic_targets=True,
    )
    return manager, task


class TestSequentialRelayTaskManager:
    def test_check_task_exit_with_no_targets_yet(self):
        """The task monitor calls this before any participant has asked for work.

        relay(targets=[], dynamic_targets=True) leaves task.targets empty until
        a participant is appended to it, and the monitor thread has no exception
        handling, so indexing the list there took the thread down and the job
        stopped timing anything out.
        """
        manager, task = _manager_and_task([])

        assert manager.check_task_exit(task) == (False, TaskCompletionStatus.IGNORED)

    def test_check_task_exit_keeps_waiting_with_one_target(self):
        manager, task = _manager_and_task(["__test_client0"])

        assert manager.check_task_exit(task) == (False, TaskCompletionStatus.IGNORED)

    def test_first_client_to_arrive_gets_the_task(self):
        """A relay scheduled with no targets fills in as participants ask for work.

        The monitor may run any number of times in between, so this covers the
        whole transition rather than just the empty window.
        """
        manager, task = _manager_and_task([])
        assert manager.check_task_exit(task) == (False, TaskCompletionStatus.IGNORED)

        client = Client(name="__test_client0", token=str(uuid.uuid4()))
        client_task = ClientTask(client=client, task=task)

        assert manager.check_task_send(client_task, FLContext()) == TaskCheckStatus.SEND
        assert task.targets == ["__test_client0"]
        assert manager.check_task_exit(task) == (False, TaskCompletionStatus.IGNORED)


@pytest.fixture
def clock(monkeypatch):
    clock = ManualClock()
    monkeypatch.setattr(seq_relay_manager, "time", clock)
    return clock


def _relay(clock, targets=_TARGETS, task_assignment_timeout=0, task_result_timeout=0, dynamic_targets=False):
    task = scheduled_task(targets, clock.time())
    manager = SequentialRelayTaskManager(
        task=task,
        task_assignment_timeout=task_assignment_timeout,
        task_result_timeout=task_result_timeout,
        dynamic_targets=dynamic_targets,
    )
    return manager, task


def test_seq_relay_blocking_clients_without_targets(clock):
    manager, task = _relay(clock, targets=[], dynamic_targets=True)

    # Nobody has joined the relay yet: it is not waiting for a specific client.
    assert manager.get_blocking_clients(task) == []


@pytest.mark.parametrize(
    "task_assignment_timeout, expected",
    [(0, ["site-0"]), (_ASSIGNMENT_TIMEOUT, _TARGETS)],
)
def test_seq_relay_blocking_clients_before_first_assignment(clock, task_assignment_timeout, expected):
    manager, task = _relay(clock, task_assignment_timeout=task_assignment_timeout)

    assert manager.get_blocking_clients(task) == expected


@pytest.mark.parametrize("task_assignment_timeout", [0, _ASSIGNMENT_TIMEOUT])
def test_seq_relay_without_result_timeout_blocks_on_its_assignee(clock, task_assignment_timeout):
    manager, task = _relay(clock, task_assignment_timeout=task_assignment_timeout)

    assign(manager, task, "site-0", clock.time())
    # The turn does not pass on before the assignee answers, however long that takes.
    clock.advance(3600)

    assert manager.get_blocking_clients(task) == ["site-0"]


@pytest.mark.parametrize("task_assignment_timeout, turn_after_site_0", _TURN_AFTER_SITE_0)
def test_seq_relay_blocking_clients_after_result(clock, task_assignment_timeout, turn_after_site_0):
    manager, task = _relay(clock, task_assignment_timeout=task_assignment_timeout)

    receive_result(assign(manager, task, "site-0", clock.time()), clock.time())

    assert manager.get_blocking_clients(task) == turn_after_site_0


@pytest.mark.parametrize("task_assignment_timeout, turn_after_site_0", _TURN_AFTER_SITE_0)
def test_seq_relay_blocking_clients_after_result_timeout(clock, task_assignment_timeout, turn_after_site_0):
    manager, task = _relay(clock, task_assignment_timeout=task_assignment_timeout, task_result_timeout=_RESULT_TIMEOUT)

    assign(manager, task, "site-0", clock.time())
    # The assignee may still answer; if it does not, the turn passes on when it is overdue.
    assert manager.get_blocking_clients(task) == ["site-0"] + turn_after_site_0

    clock.advance(_RESULT_TIMEOUT + 1)
    # The relay has given up on the overdue assignee: its result is no longer needed.
    assert manager.get_blocking_clients(task) == turn_after_site_0


def test_seq_relay_last_assignee_has_nobody_to_pass_the_turn_to(clock):
    manager, task = _relay(clock, task_result_timeout=_RESULT_TIMEOUT)

    for client_name in ("site-0", "site-1"):
        receive_result(assign(manager, task, client_name, clock.time()), clock.time())
    assign(manager, task, "site-2", clock.time())

    assert manager.get_blocking_clients(task) == ["site-2"]


def test_seq_relay_that_went_through_its_targets_blocks_on_nobody(clock):
    manager, task = _relay(clock)

    for client_name in _TARGETS:
        receive_result(assign(manager, task, client_name, clock.time()), clock.time())

    assert manager.check_task_exit(task) == (True, TaskCompletionStatus.OK)
    assert manager.get_blocking_clients(task) == []


def test_seq_relay_that_ran_out_of_assignment_time_blocks_on_nobody(clock):
    manager, task = _relay(clock, task_assignment_timeout=_ASSIGNMENT_TIMEOUT)

    # Each target, and one more period after the last, had its time to ask for the task.
    clock.advance(_ASSIGNMENT_TIMEOUT * (len(_TARGETS) + 1))

    assert manager.check_task_exit(task) == (True, TaskCompletionStatus.TIMEOUT)
    assert manager.get_blocking_clients(task) == []
