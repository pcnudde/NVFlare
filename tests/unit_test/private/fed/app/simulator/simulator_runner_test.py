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
import copy
import inspect
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from argparse import Namespace
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, create_autospec, patch

import pytest

from nvflare.apis.client import Client as FLClient
from nvflare.apis.controller_spec import Task, TaskCompletionStatus
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_component import FLComponent
from nvflare.apis.fl_constant import (
    FLContextKey,
    MachineStatus,
    RunnerTask,
    ServerCommandKey,
    ServerCommandNames,
    WorkspaceConstants,
)
from nvflare.apis.fl_context import FLContextManager
from nvflare.apis.fl_exception import NotReadyToEndRun
from nvflare.apis.impl.controller import Controller
from nvflare.apis.impl.wf_comm_server import WFCommServer
from nvflare.apis.job_def import JobMetaKey
from nvflare.apis.shareable import Shareable
from nvflare.apis.signal import Signal
from nvflare.apis.simulation_plan import SIMULATION_PLAN_PROP
from nvflare.apis.utils.event import fire_event_to_components
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, MessagePropKey
from nvflare.fuel.f3.cellnet.defs import ReturnCode as CellReturnCode
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.f3.endpoint import Endpoint
from nvflare.fuel.utils import gpu_utils
from nvflare.private.defs import CellChannel, CellMessageHeaderKeys, ClientEndReason, new_cell_message
from nvflare.private.fed import tbi as tbi_module
from nvflare.private.fed.app.simulator import simulator_runner as simulator_runner_module
from nvflare.private.fed.app.simulator import simulator_worker
from nvflare.private.fed.app.simulator.simulator_runner import SimulatorClientRunner, SimulatorRunner
from nvflare.private.fed.client import client_runner as client_runner_module
from nvflare.private.fed.client.client_runner import ClientRunner
from nvflare.private.fed.server import server_runner as server_runner_module
from nvflare.private.fed.server.fed_server import BaseServer
from nvflare.private.fed.server.job_roster import JobRoster, SiteStatus
from nvflare.private.fed.server.server_app_runner import ServerAppRunner
from nvflare.private.fed.server.server_json_config import WorkFlow
from nvflare.private.fed.simulator.simulator_const import SimulatorConstants
from nvflare.private.fed.simulator.simulator_server import SimulatorServer
from nvflare.private.fed.utils.end_cause import EndOutcome, EndReason, ProcessEndCause
from nvflare.private.fed.utils.fed_utils import split_gpus
from tests.timing_utils import (
    WAIT_TIMEOUT,
    CheckedThread,
    ManualClock,
    ObservedLock,
    ThreadGroup,
    isolate_time,
    join_thread,
    wait_for,
)

_VALID_JOB = os.path.join(os.path.dirname(__file__), "../../../../data/jobs/valid_job")
_SITE = "site-1"
_SITE_TOKEN = "site-1-token"
_OTHER_SITE = "site-2"


class MockCell:
    def get_root_url_for_child(self):
        return "tcp://0:123"

    def get_internal_listener_url(self):
        return "tcp://0:123"


class _BoundedClientPool(list):
    """Make a selector regression fail promptly instead of spinning under the pool lock."""

    probes = 0

    def __getitem__(self, index):
        self.probes += 1
        assert self.probes <= 100, "selector spun on a fully reserved pool"
        return super().__getitem__(index)


@pytest.fixture
def client_scheduler(tmp_path, monkeypatch):
    args = Namespace(workspace=str(tmp_path), log_config=None, set=[])
    clients = _BoundedClientPool(
        SimpleNamespace(client_name=f"site-{i}", simulate_running=False, token="token", cell=Mock())
        for i in range(1, 4)
    )
    for client in clients:
        for directory in ("startup", "local"):
            (tmp_path / client.client_name / directory).mkdir(parents=True)
    runner = SimulatorClientRunner(
        str(tmp_path / "custom"), args, clients, {}, args, {}, Mock(name="report_failed_client")
    )
    select = runner.get_next_run_client

    def bounded_selection(gpu, **kwargs):
        clients.probes = 0
        return select(gpu, **kwargs)

    monkeypatch.setattr(runner, "get_next_run_client", bounded_selection)
    clock = isolate_time(monkeypatch, simulator_runner_module)
    clock.sleep = Mock()
    return runner, clients, threading.Lock()


@pytest.fixture
def client_task_boundary(client_scheduler, monkeypatch):
    runner, clients, lock = client_scheduler
    process, conn = Mock(), Mock()
    process.poll.return_value = None
    monkeypatch.setattr(simulator_runner_module, "get_open_ports", Mock(return_value=[12345]))
    monkeypatch.setattr(simulator_runner_module, "popen_in_new_session", Mock(return_value=process))
    monkeypatch.setattr(runner, "_create_connection", Mock(return_value=conn))
    with lock:
        client = runner.get_next_run_client(None)
    return runner, clients, lock, client, process, conn


def test_client_selection_reserves_before_another_thread_can_select(client_scheduler):
    runner, clients, lock = client_scheduler
    clients[0].simulate_running = clients[1].simulate_running = True
    selected, release = threading.Event(), threading.Event()
    choices = []

    def select_then_pause():
        with lock:
            choices.append(runner.get_next_run_client(None))
        selected.set()
        release.wait()

    with ThreadGroup(release) as workers:
        workers.start(select_then_pause)
        assert selected.wait(5), "first scheduler did not select a client"
        with lock:
            assert choices[0] is clients[2]
            assert clients[2].simulate_running
            assert runner.get_next_run_client(None) is None


def test_client_selection_is_round_robin_and_can_reuse_a_released_client(client_scheduler):
    runner, clients, lock = client_scheduler
    with lock:
        assert [runner.get_next_run_client(None) for _ in clients] == clients
        assert runner.get_next_run_client(None) is None
        clients[1].simulate_running = False
        assert runner.get_next_run_client(None) is clients[1]
        assert all(client.simulate_running for client in clients)


def test_scheduler_selects_replacement_only_after_worker_cleanup(client_task_boundary, monkeypatch):
    runner, clients, lock, client, process, conn = client_task_boundary
    client.simulate_running = False
    runner.run_client_index = -1
    conn.recv.side_effect = [False, True, "site-2", False, None]
    cleaning, release = threading.Event(), threading.Event()
    cleanups = []

    def cleanup(_process):
        cleanups.append(_process)
        if len(cleanups) == 1:
            cleaning.set()
            release.wait()

    monkeypatch.setattr(runner, "_cleanup_process", cleanup)
    with ThreadGroup(release) as workers:
        workers.start(lambda: runner.run_client_thread(2, None, lock, False))
        assert cleaning.wait(5), "worker did not reach cleanup"
        with lock:
            assert client.simulate_running
            assert not any(c.simulate_running for c in clients[1:])
    assert len(cleanups) == 2
    assert runner.clients_finished_end_run == {"site-2"}
    assert not runner.fatal_clients
    assert not any(c.simulate_running for c in clients)


def test_parallel_workers_receive_independent_startup_identities(client_scheduler, monkeypatch):
    runner, clients, lock = client_scheduler
    runner.build_ctx = {"client_name": "template"}
    process = Mock()
    process.poll.return_value = None
    connections = [Mock(), Mock()]
    for client, conn in zip(clients, connections):
        conn.recv.side_effect = [True, client.client_name, False, None]
    sending, second_sent, release = threading.Event(), threading.Event(), threading.Event()
    identities = {}

    def send_first(data):
        if isinstance(data, dict):
            sending.set()
            release.wait()
            identities["site-1"] = data[simulator_runner_module.SimulatorConstants.BUILD_CTX]["client_name"]

    def send_second(data):
        if isinstance(data, dict):
            identities["site-2"] = data[simulator_runner_module.SimulatorConstants.BUILD_CTX]["client_name"]
            second_sent.set()

    connections[0].send.side_effect = send_first
    connections[1].send.side_effect = send_second
    monkeypatch.setattr(simulator_runner_module, "get_open_ports", Mock(side_effect=[[10001], [10002]]))
    monkeypatch.setattr(simulator_runner_module, "popen_in_new_session", Mock(return_value=process))
    monkeypatch.setattr(runner, "_create_connection", lambda port, **kwargs: connections[port - 10001])
    monkeypatch.setattr(runner, "_cleanup_process", Mock())
    with lock:
        first, second = runner.get_next_run_client(None), runner.get_next_run_client(None)
    with ThreadGroup(release) as workers:
        workers.start(lambda: runner.do_one_task(first, 3, None, lock))
        assert sending.wait(5), "first worker did not reach its startup send"
        workers.start(lambda: runner.do_one_task(second, 3, None, lock))
        assert second_sent.wait(5), "second worker did not send its startup identity"
    assert identities == {"site-1": "site-1", "site-2": "site-2"}
    assert runner.build_ctx == {"client_name": "template"}


def test_selection_excludes_finished_and_failed_clients(client_scheduler):
    runner, clients, lock = client_scheduler
    runner.clients_finished_end_run.add("site-1")
    runner.fatal_clients.add("site-2")
    with lock:
        assert runner.get_next_run_client(None) is clients[2]
        assert runner.get_next_run_client(None) is None
    assert not clients[0].simulate_running
    assert not clients[1].simulate_running


def test_end_run_selection_retries_reaped_failures_but_excludes_unreaped_and_attempted_clients(client_scheduler):
    runner, clients, lock = client_scheduler
    runner.fatal_clients.update(c.client_name for c in clients)
    runner.unreaped_clients.add("site-2")
    runner.clients_failed_end_run.add("site-3")
    with lock:
        assert runner.get_next_run_client(None) is None
        assert runner.get_next_run_client(None, task_name=RunnerTask.END_RUN) is clients[0]
        assert runner.get_next_run_client(None, task_name=RunnerTask.END_RUN) is None


def test_overlapping_schedulers_finish_each_client_once(client_scheduler, monkeypatch):
    runner, clients, lock = client_scheduler
    first_started, second_started, third_started = (threading.Event() for _ in range(3))
    release_first, release_second = threading.Event(), threading.Event()
    tasks = []

    def task(client, *args, task_name, **kwargs):
        tasks.append((client.client_name, task_name))
        if client is clients[0]:
            first_started.set()
            release_first.wait()
        elif client is clients[1]:
            second_started.set()
            release_second.wait()
        else:
            third_started.set()
        return True, client.client_name

    def between_tasks(_interval):
        if third_started.is_set():
            release_second.wait()
            wait_for(lambda: "site-2" in runner.clients_finished_end_run)

    monkeypatch.setattr(runner, "do_one_task", task)
    simulator_runner_module.time.sleep.side_effect = between_tasks
    with ThreadGroup(release_first, release_second, timeout=15) as workers:
        workers.start(lambda: runner.run_client_thread(2, None, lock, True))
        assert first_started.wait(5), "first scheduler did not start"
        workers.start(lambda: runner.run_client_thread(2, None, lock, True))
        assert second_started.wait(5), "second scheduler did not start"
        release_first.set()
        assert third_started.wait(5), "remaining client did not receive END_RUN"
        wait_for(lambda: runner.clients_finished_end_run == {"site-1", "site-3"})
    assert tasks == [("site-1", RunnerTask.TASK_EXEC), ("site-2", RunnerTask.TASK_EXEC), ("site-3", RunnerTask.END_RUN)]
    assert runner.clients_finished_end_run == {c.client_name for c in clients}
    assert not runner.fatal_clients
    assert not any(c.simulate_running for c in clients)


@pytest.mark.parametrize("failure", ["connection", "initial-send", "worker-death"])
def test_startup_failure_is_failed_not_completed_and_other_clients_end(client_task_boundary, failure):
    runner, clients, lock, client, process, conn = client_task_boundary
    client.simulate_running = False
    runner.run_client_index = -1
    remaining = [Mock(), Mock()]
    for candidate, connection in zip(clients[1:], remaining):
        connection.recv.side_effect = [True, candidate.client_name, False, None]
    if failure == "connection":
        runner._create_connection.side_effect = [RuntimeError("handshake failed"), *remaining]
    else:
        runner._create_connection.side_effect = [conn, *remaining]
        if failure == "initial-send":
            conn.send.side_effect = BrokenPipeError("startup send failed")
        else:
            # First health check observes death; cleanup and later workers use the normal fake boundary.
            process.poll.side_effect = [1, 1] + [None] * 10
    runner.run_client_thread(2, None, lock, True)
    assert runner.clients_finished_end_run == {"site-2", "site-3"}
    assert runner.fatal_clients == {"site-1"}
    # A worker that is gone before it said anything leaves no reason.
    runner.report_failed_client.assert_called_once_with("site-1", None)
    conn.recv.assert_not_called()
    assert not any(c.simulate_running for c in clients)


@pytest.mark.parametrize("failure", ["exception", "reported"])
@pytest.mark.parametrize("end_run_for_all", [False, True])
def test_local_failure_does_not_send_end_run_to_healthy_clients(
    client_scheduler, monkeypatch, failure, end_run_for_all
):
    runner, clients, lock = client_scheduler
    failing_started, healthy_started, third_started = (threading.Event() for _ in range(3))
    release_failure, release_healthy = threading.Event(), threading.Event()
    tasks = []

    def task(client, *args, task_name, **kwargs):
        tasks.append((client.client_name, task_name))
        if client is clients[0]:
            failing_started.set()
            release_failure.wait()
            if failure == "exception":
                raise RuntimeError("connection setup failed")
            return True, None
        if client is clients[1]:
            healthy_started.set()
        else:
            third_started.set()
        release_healthy.wait()
        return True, client.client_name

    def between_tasks(_interval):
        if third_started.is_set():
            release_healthy.wait()
            wait_for(lambda: "site-2" in runner.clients_finished_end_run)

    monkeypatch.setattr(runner, "do_one_task", task)
    simulator_runner_module.time.sleep.side_effect = between_tasks
    with ThreadGroup(release_failure, release_healthy, timeout=15) as workers:
        workers.start(lambda: runner.run_client_thread(2, None, lock, end_run_for_all))
        assert failing_started.wait(5), "failing worker did not start"
        workers.start(lambda: runner.run_client_thread(2, None, lock, end_run_for_all))
        assert healthy_started.wait(5), "healthy worker did not start"
        release_failure.set()
        assert third_started.wait(5), "idle healthy client was not scheduled"
        assert tasks[-1] == ("site-3", RunnerTask.TASK_EXEC)
        assert not runner.clients_finished_end_run
        assert clients[1].simulate_running
    assert runner.fatal_clients == {"site-1"}
    assert runner.clients_finished_end_run == {"site-2", "site-3"}
    assert runner.clients_failed_end_run == ({"site-1"} if end_run_for_all else set())


@pytest.mark.parametrize("finalizer_outcome", ["success", "error", "earlier-fatal"])
def test_failed_site_gets_one_end_run_attempt_after_worker_exit(client_task_boundary, finalizer_outcome):
    runner, clients, lock, client, process, conn = client_task_boundary
    client.simulate_running = False
    runner.run_client_index = -1
    conn.send.side_effect = BrokenPipeError("task connection failed")
    connections = [Mock(), Mock(), Mock()]
    for name, connection in zip(("site-2", "site-3", "site-1"), connections):
        shutdown_failed = finalizer_outcome == "error" and name == "site-1"
        fatal_error = finalizer_outcome != "success" and name == "site-1"
        connection.recv.side_effect = [True, None if shutdown_failed else name, fatal_error, None]
    runner._create_connection.side_effect = [conn, *connections]

    runner.run_client_thread(1, None, lock, True)

    launches = simulator_runner_module.popen_in_new_session.call_args_list
    assert [
        (call.args[0][call.args[0].index("--client") + 1], call.args[0][call.args[0].index("--task_name") + 1])
        for call in launches
    ] == [
        ("site-1", str(RunnerTask.TASK_EXEC)),
        ("site-2", str(RunnerTask.TASK_EXEC)),
        ("site-3", str(RunnerTask.END_RUN)),
        ("site-1", str(RunnerTask.END_RUN)),
    ]
    finalizer_fails = finalizer_outcome == "error"
    assert runner.clients_finished_end_run == (
        {"site-2", "site-3"} if finalizer_fails else {"site-1", "site-2", "site-3"}
    )
    assert runner.clients_failed_end_run == ({"site-1"} if finalizer_fails else set())
    assert runner.fatal_clients == {"site-1"}  # Finalization cannot erase the earlier execution failure.
    assert process.wait.call_count == 4
    assert not any(c.simulate_running for c in clients)


def test_failed_worker_end_run_ack_is_not_finalized_again(client_task_boundary):
    runner, clients, lock, client, process, conn = client_task_boundary
    client.simulate_running = False
    runner.run_client_index = -1
    conn.recv.side_effect = [True, "site-1", True, None]
    connections = [Mock(), Mock(), Mock()]
    for name, connection in zip(("site-2", "site-3", "site-1"), connections):
        connection.recv.side_effect = [True, name, False, None]
    # The last connection makes a duplicate launch complete on the buggy code,
    # so the regression fails on the launch sequence rather than timing out.
    runner._create_connection.side_effect = [conn, *connections]

    runner.run_client_thread(2, None, lock, True)

    launches = simulator_runner_module.popen_in_new_session.call_args_list
    assert [
        (call.args[0][call.args[0].index("--client") + 1], call.args[0][call.args[0].index("--task_name") + 1])
        for call in launches
    ] == [
        ("site-1", str(RunnerTask.TASK_EXEC)),
        # A fatal worker's shutdown ack must not put healthy sites in END_RUN.
        ("site-2", str(RunnerTask.TASK_EXEC)),
        ("site-3", str(RunnerTask.END_RUN)),
    ]
    assert runner.fatal_clients == {"site-1"}
    assert runner.clients_finished_end_run == {"site-1", "site-2", "site-3"}
    assert not runner.clients_failed_end_run
    assert process.wait.call_count == 3
    assert not any(c.simulate_running for c in clients)


@pytest.mark.parametrize("reported_client", [None, "site-2", EOFError("truncated outcome")])
def test_failed_worker_requires_complete_matching_end_run_ack(client_task_boundary, reported_client):
    runner, clients, lock, client, process, conn = client_task_boundary
    runner.federated_clients = clients[:1]
    client.simulate_running = False
    runner.run_client_index = -1
    conn.recv.side_effect = [True, reported_client, True, None]

    runner.run_client_thread(2, None, lock, False)

    assert runner.fatal_clients == {"site-1"}
    assert not runner.clients_finished_end_run
    assert not client.simulate_running


@pytest.mark.parametrize(
    "reply_end", [[EOFError("truncated outcome")], [True, EOFError("truncated outcome")], [True, None]]
)
def test_worker_end_run_ack_requires_complete_reply(client_task_boundary, reply_end):
    runner, clients, lock, client, process, conn = client_task_boundary
    runner.federated_clients = clients[:1]
    client.simulate_running = False
    runner.run_client_index = -1
    conn.recv.side_effect = [True, "site-1", *reply_end]

    runner.run_client_thread(2, None, lock, False)

    assert runner.clients_finished_end_run == ({"site-1"} if reply_end == [True, None] else set())
    assert runner.fatal_clients == {"site-1"}
    assert not client.simulate_running


@pytest.mark.parametrize("end_reason", [ClientEndReason.UNSAFE_JOB, ClientEndReason.FATAL_SYSTEM_ERROR, None])
def test_failure_that_a_worker_reports_is_reported_once_with_its_reason(client_task_boundary, end_reason):
    runner, clients, lock, client, process, conn = client_task_boundary
    runner.federated_clients = clients[:1]
    client.simulate_running = False
    runner.run_client_index = -1
    conn.recv.side_effect = [True, "site-1", True, end_reason]

    runner.run_client_thread(2, None, lock, False)

    # The worker's reply and the scheduler both record the failure; the server run is told once.
    runner.report_failed_client.assert_called_once_with("site-1", end_reason)
    assert runner.fatal_clients == {"site-1"}


def test_client_whose_run_ended_without_a_failure_is_not_reported(client_task_boundary):
    runner, clients, lock, client, process, conn = client_task_boundary
    runner.federated_clients = clients[:1]
    client.simulate_running = False
    runner.run_client_index = -1
    conn.recv.side_effect = [True, "site-1", False, None]

    runner.run_client_thread(2, None, lock, False)

    assert runner.clients_finished_end_run == {"site-1"}
    runner.report_failed_client.assert_not_called()


def test_failure_that_cannot_be_reported_is_still_recorded(client_task_boundary, caplog):
    runner, clients, lock, client, process, conn = client_task_boundary
    runner.federated_clients = clients[:1]
    client.simulate_running = False
    runner.run_client_index = -1
    conn.recv.side_effect = [True, "site-1", True, None]
    runner.report_failed_client.side_effect = RuntimeError("the server run is gone")

    runner.run_client_thread(2, None, lock, False)

    assert "Could not report the failure of client site-1: RuntimeError: the server run is gone" in caplog.text
    assert runner.fatal_clients == {"site-1"}
    assert runner.clients_finished_end_run == {"site-1"}
    assert not client.simulate_running


@pytest.mark.parametrize("end_run_for_all", [False, True])
def test_scheduler_releases_and_records_failed_task(client_scheduler, monkeypatch, end_run_for_all):
    runner, clients, lock = client_scheduler
    monkeypatch.setattr(runner, "do_one_task", Mock(side_effect=RuntimeError("worker failed")))
    runner.run_client_thread(2, None, lock, end_run_for_all)
    assert runner.fatal_clients == {c.client_name for c in clients}
    assert not runner.clients_finished_end_run
    assert not any(c.simulate_running for c in clients)


def test_default_mode_keeps_single_execution_slot_after_local_failure(client_scheduler, monkeypatch):
    runner, clients, lock = client_scheduler
    task = Mock(side_effect=[RuntimeError("worker died"), (False, None), (True, "site-3")])
    monkeypatch.setattr(runner, "do_one_task", task)
    runner.run_client_thread(1, None, lock, False)
    assert [call.args[0].client_name for call in task.call_args_list] == ["site-1", "site-2", "site-3"]
    assert all(call.kwargs["task_name"] == RunnerTask.TASK_EXEC for call in task.call_args_list)
    assert runner.fatal_clients == {"site-1"}
    assert runner.clients_finished_end_run == {"site-3"}
    assert not any(c.simulate_running for c in clients)


def test_selector_errors_are_logged(client_scheduler, monkeypatch, caplog):
    runner, clients, lock = client_scheduler
    monkeypatch.setattr(runner, "get_next_run_client", Mock(side_effect=RuntimeError("selection failed")))
    runner.run_client_thread(1, None, lock, False)
    assert "run_client_thread error: RuntimeError: selection failed" in caplog.text
    assert not any(c.simulate_running for c in clients)


def test_bookkeeping_error_releases_reservation_and_is_logged(client_scheduler, monkeypatch, caplog):
    runner, clients, lock = client_scheduler
    runner.clients_finished_end_run = Mock()
    runner.clients_finished_end_run.__contains__ = Mock(return_value=False)
    runner.clients_finished_end_run.add.side_effect = RuntimeError("completion bookkeeping failed")
    monkeypatch.setattr(runner, "do_one_task", Mock(return_value=(True, "site-1")))
    runner.run_client_thread(1, None, lock, False)
    assert "completion bookkeeping failed" in caplog.text
    assert runner.fatal_clients == {"site-1"}
    assert not any(c.simulate_running for c in clients)


def test_outer_bookkeeping_error_preserves_confirmed_shutdown(client_scheduler, monkeypatch):
    runner, clients, lock = client_scheduler

    class FailsOnce(set):
        def add(self, name):
            if not self:
                super().add(name)
                raise RuntimeError("failure accounting interrupted")
            super().add(name)

    runner.fatal_clients = FailsOnce()

    def task(client, *args, task_name, **kwargs):
        if client is clients[0]:
            return True, client.client_name
        assert task_name == RunnerTask.END_RUN
        runner.clients_finished_end_run.add(client.client_name)
        return True, None

    monkeypatch.setattr(runner, "do_one_task", task)
    runner.run_client_thread(1, None, lock, True)

    assert runner.clients_finished_end_run == {"site-1", "site-2"}
    assert runner.fatal_clients == {"site-2"}
    assert not runner.clients_failed_end_run
    assert not any(c.simulate_running for c in clients)


def test_busy_pool_keeps_current_worker_without_spinning(client_task_boundary):
    runner, clients, lock, client, process, conn = client_task_boundary
    for candidate in clients:
        candidate.simulate_running = True
    conn.recv.side_effect = [False, True, client.client_name, False, None]
    assert runner.do_one_task(client, 2, None, lock) == (True, client.client_name)
    assert [call.args[0] for call in conn.send.call_args_list[1:]] == [True, False]


def test_scheduler_waits_for_a_client_to_be_released(client_scheduler, monkeypatch):
    runner, clients, lock = client_scheduler
    for client in clients:
        client.simulate_running = True

    def release_after_retry(_interval):
        if simulator_runner_module.time.sleep.call_count == 2:
            with lock:
                clients[0].simulate_running = False

    simulator_runner_module.time.sleep.side_effect = release_after_retry
    task = Mock(return_value=(True, "site-1"))
    monkeypatch.setattr(runner, "do_one_task", task)
    runner.run_client_thread(2, None, lock, False)
    assert simulator_runner_module.time.sleep.call_count == 2
    assert task.call_args.args[0] is clients[0]
    assert runner.clients_finished_end_run == {"site-1"}
    assert not clients[0].simulate_running


@pytest.mark.parametrize("exit_before_kill", [False, True])
def test_worker_cleanup_reaps_after_kill_and_tolerates_exit_race(client_scheduler, exit_before_kill):
    runner, _, _ = client_scheduler
    process = Mock()
    process.poll.return_value = None
    process.wait.side_effect = [subprocess.TimeoutExpired("worker", 5), 0]
    if exit_before_kill:
        process.kill.side_effect = ProcessLookupError()

    assert runner._cleanup_process(process) is True

    methods = [call[0] for call in process.method_calls]
    assert methods == ["poll", "terminate", "wait", "kill", "wait"]


@pytest.mark.parametrize("boundary", ["poll", "terminate", "kill", "wait"])
def test_worker_cleanup_errors_do_not_authorize_another_worker(client_scheduler, boundary, caplog):
    runner, _, _ = client_scheduler
    process = Mock()
    process.poll.return_value = None
    if boundary == "kill":
        process.wait.side_effect = subprocess.TimeoutExpired("worker", 5)
    getattr(process, boundary).side_effect = OSError("worker control unavailable")
    assert runner._cleanup_process(process) is False
    assert "Cannot confirm simulator worker" in caplog.text


@pytest.mark.parametrize("shutdown_confirmed", [False, True])
def test_post_kill_timeout_preserves_reply_and_does_not_reuse_client(client_task_boundary, shutdown_confirmed, caplog):
    runner, clients, lock, client, process, conn = client_task_boundary
    client.simulate_running = False
    runner.run_client_index = -1
    conn.recv.side_effect = [True, "site-1", False, None] if shutdown_confirmed else [False]
    remaining = [Mock(), Mock()]
    for candidate, connection in zip(clients[1:], remaining):
        connection.recv.side_effect = [True, candidate.client_name, False, None]
    runner._create_connection.side_effect = [conn, *remaining]
    process.wait.side_effect = [
        subprocess.TimeoutExpired("worker", 5),
        subprocess.TimeoutExpired("worker", 5),
        None,
        None,
    ]

    runner.run_client_thread(2, None, lock, True)

    assert "after kill" in caplog.text
    assert runner.clients_finished_end_run == (
        {"site-1", "site-2", "site-3"} if shutdown_confirmed else {"site-2", "site-3"}
    )
    assert runner.fatal_clients == (set() if shutdown_confirmed else {"site-1"})
    assert runner.unreaped_clients == {"site-1"}
    launches = simulator_runner_module.popen_in_new_session.call_args_list
    assert len(launches) == 3
    assert [call.args[0][call.args[0].index("--client") + 1] for call in launches] == ["site-1", "site-2", "site-3"]
    assert launches[1].args[0][launches[1].args[0].index("--task_name") + 1] == str(
        RunnerTask.END_RUN if shutdown_confirmed else RunnerTask.TASK_EXEC
    )
    assert not any(c.simulate_running for c in clients)


@pytest.mark.parametrize("extension", ["json", "conf", "yaml"])
def test_exported_task_app_is_rejected_before_simulator_services_start(tmp_path, monkeypatch, extension):
    source = Path(__file__).resolve().parents[4] / "data" / "jobs" / "valid_job"
    job = tmp_path / "exported"
    shutil.copytree(source, job)
    config_path = job / "sag" / "config" / "config_fed_client.json"
    config = json.loads(config_path.read_text())
    config.update(format_version=3, execution_lifetime="task")
    config_path.unlink()
    config_path.with_suffix("." + extension).write_text(json.dumps(config))
    monkeypatch.chdir(tmp_path)
    runner = SimulatorRunner(str(job), str(tmp_path / "workspace"), n_clients=2, threads=1)
    create_server = Mock(side_effect=AssertionError("must reject before simulator server startup"))
    create_client = Mock(side_effect=AssertionError("must reject before simulator client startup"))
    monkeypatch.setattr(runner.deployer, "create_fl_server", create_server)
    monkeypatch.setattr(runner.deployer, "create_fl_client", create_client)

    assert runner.setup() is False

    create_server.assert_not_called()
    create_client.assert_not_called()


def test_async_plan_allows_explicit_site_job_with_smaller_physical_pool(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[4] / "data" / "jobs" / "valid_job"
    job = tmp_path / "explicit_job"
    shutil.copytree(source, job)
    meta_path = job / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta[JobMetaKey.MIN_CLIENTS] = 2
    meta[JobMetaKey.DEPLOY_MAP] = {"sag": ["server", "site-1"]}
    meta_path.write_text(json.dumps(meta))
    monkeypatch.setattr(simulator_runner_module, "SimulatorDeployer", Mock())
    runner = SimulatorRunner(str(job), str(tmp_path / "workspace"), clients="site-1")
    runner.args = Namespace(job_folder=str(job))

    with pytest.raises(RuntimeError, match="min 2 clients required"):
        runner.validate_job_data()
    plan = {
        "format_version": 1,
        "async_execution": {"logical_sequence": ["a", "b"], "arrival_sequence": [1, 0]},
    }
    _, _, validated_meta = runner.validate_job_data(plan)
    assert validated_meta[JobMetaKey.MIN_CLIENTS] == 2
    assert json.loads(meta_path.read_text())[JobMetaKey.MIN_CLIENTS] == 2


@pytest.mark.parametrize(
    "run_status, exit_code, return_code",
    [(2, 0, 2), (None, 101, 101), (0, 101, 101), (None, 0, 0)],
    ids=["failed_run", "process_failed_without_status", "process_failed_after_status", "completed"],
)
def test_simulator_return_code_is_the_run_status_else_the_exit_code_of_its_process(run_status, exit_code, return_code):
    runner = SimulatorRunner(job_folder="", workspace="")
    reported = {} if run_status is None else {"run_status": run_status}

    assert runner._get_return_code(reported, SimpleNamespace(exitcode=exit_code)) == return_code


def test_simulator_runner_can_be_sent_to_the_process_that_runs_the_simulation():
    runner = SimulatorRunner(job_folder="", workspace="")

    ForkingPickler.dumps(runner)


@pytest.fixture
def simulator_gpu_setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(simulator_runner_module, "SimulatorDeployer", Mock())
    runner = SimulatorRunner("job", str(tmp_path / "workspace"), n_clients=2, gpu="0,1", threads=3)
    meta = {JobMetaKey.DEPLOY_MAP: {"app": ["site-1", "site-2"]}}
    monkeypatch.setattr(runner, "validate_job_data", Mock(return_value=(b"job", "job", meta)))
    monkeypatch.setattr(runner, "_deploy_apps", Mock())
    server = Mock()
    server.get_cell.return_value = MockCell()
    monkeypatch.setattr(runner.deployer, "create_fl_server", Mock(return_value=(None, server)))
    for name in (
        "nvflare_fobs_initialize",
        "init_security_content_service",
        "dynamic_log_config",
        "custom_fobs_initialize",
        "register_ext_decomposers",
        "Workspace",
    ):
        monkeypatch.setattr(simulator_runner_module, name, Mock())
    monkeypatch.setattr(simulator_runner_module.AuthorizationService, "initialize", Mock())
    monkeypatch.setattr(simulator_runner_module.AuditService, "the_auditor", None)
    monkeypatch.setattr(gpu_utils, "has_nvidia_smi", lambda: False)
    query = Mock(side_effect=AssertionError("unexpected nvidia-smi execution"))
    monkeypatch.setattr(gpu_utils.subprocess, "run", query)
    return runner, query


def test_simulator_gpu_setup_accepts_explicit_groups_without_nvidia_smi(simulator_gpu_setup):
    runner, query = simulator_gpu_setup

    assert runner.setup()

    assert split_gpus(runner.args.gpu) == ["0", "1"]
    assert runner.args.threads == 1
    assert runner.client_names == ["site-1", "site-2"]
    runner.deployer.create_fl_server.assert_called_once_with(runner.args)
    runner._deploy_apps.assert_called_once()
    query.assert_not_called()


def test_simulator_gpu_setup_still_fails_for_a_present_but_broken_provider(simulator_gpu_setup, monkeypatch, caplog):
    runner, query = simulator_gpu_setup
    monkeypatch.setattr(gpu_utils, "has_nvidia_smi", lambda: True)
    query.side_effect = None
    query.return_value = Mock(returncode=9, stdout="", stderr="query failed")

    assert runner.setup() is False

    assert "Failed to call nvidia-smi" in caplog.text
    runner.deployer.create_fl_server.assert_not_called()
    query.assert_called_once()


@pytest.mark.parametrize(
    "output,error",
    [("index\n0\n1\n", None), ("index\n0\n", "These GPUs are not available"), ("index\n", "GPU inventory")],
)
def test_simulator_gpu_setup_preserves_available_inventory_validation(
    simulator_gpu_setup, monkeypatch, caplog, output, error
):
    runner, query = simulator_gpu_setup
    monkeypatch.setattr(gpu_utils, "has_nvidia_smi", lambda: True)
    query.side_effect = None
    query.return_value = Mock(returncode=0, stdout=output, stderr="")

    assert runner.setup() is (error is None)

    query.assert_called_once()
    if error is None:
        runner.deployer.create_fl_server.assert_called_once()
    else:
        assert error in caplog.text
        runner.deployer.create_fl_server.assert_not_called()


@pytest.fixture
def simulator_server_app(tmp_path, monkeypatch):
    """A simulator whose server and server app runner are stand-ins; its ``start_server_app`` is real."""
    monkeypatch.chdir(tmp_path)  # start_server_app changes the working directory
    (tmp_path / "server").mkdir()
    runner = SimulatorRunner(job_folder="", workspace="")
    runner.simulator_root = str(tmp_path)
    runner.server = MagicMock(name="server", secure_train=False, server_runner=None)
    runner.logger = Mock(name="logger")
    monkeypatch.setattr(runner, "dump_stats", Mock(name="dump_stats"))
    app_runner_class = create_autospec(ServerAppRunner)
    monkeypatch.setattr(simulator_runner_module, "ServerAppRunner", app_runner_class)
    return runner, app_runner_class


def test_simulator_start_server_app_signature(simulator_server_app, tmp_path):
    runner, app_runner_class = simulator_server_app
    args = Namespace(job_id=SimulatorConstants.JOB_NAME)

    runner.start_server_app(args)

    app_runner_class.assert_called_once_with(runner.server)
    call = app_runner_class.return_value.start_server_app.call_args
    passed = inspect.signature(ServerAppRunner.start_server_app).bind(None, *call.args, **call.kwargs).arguments
    server_root = os.path.join(str(tmp_path), "server")
    assert passed["workspace"].get_root_dir() == server_root
    assert passed["args"] is args
    assert passed["app_root"] == os.path.join(server_root, SimulatorConstants.JOB_NAME, "app_server")
    assert passed["job_id"] == SimulatorConstants.JOB_NAME
    assert passed["logger"] is runner.logger
    assert passed["kv_list"] == ["secure_train=False"]
    assert "event_handlers" not in passed
    runner.server.stop_run.assert_not_called()


@pytest.mark.parametrize("runner_exists, reason", [(False, EndReason.BOOT_FAILED), (True, EndReason.RUNNER_FAILED)])
def test_simulator_server_app_failure_is_logged_recorded_and_raised(runner_exists, reason, simulator_server_app):
    runner, app_runner_class = simulator_server_app
    if runner_exists:
        runner.server.server_runner = Mock(name="server_runner")
    error = ValueError("no workflow is defined")
    app_runner_class.return_value.start_server_app.side_effect = error

    with pytest.raises(ValueError) as raised:
        runner.start_server_app(Namespace(job_id=SimulatorConstants.JOB_NAME))

    assert raised.value is error
    runner.server.stop_run.assert_called_once_with(
        EndOutcome.EXECUTION_EXCEPTION, reason, "ValueError: no workflow is defined"
    )
    assert "ValueError: no workflow is defined" in runner.logger.error.call_args_list[0].args[0]


@pytest.fixture
def simulator_run(monkeypatch):
    """A simulator whose ``simulator_run_main`` is real; its setup, server, clients and run status are stand-ins.

    The test sets ``start_server_app`` to what the server app does on its thread.
    """
    runner = SimulatorRunner(job_folder="", workspace="")
    runner.args = Namespace(gpu=None)
    runner.server = MagicMock(name="server", server_runner=None)
    runner.server.engine.engine_info.status = MachineStatus.STOPPED
    runner.deployer = Mock(name="deployer")
    runner.logger = Mock(name="logger")
    monkeypatch.setattr(runner, "setup", Mock(name="setup", return_value=True))
    monkeypatch.setattr(runner, "create_clients", Mock(name="create_clients"))
    monkeypatch.setattr(runner, "client_run", Mock(name="client_run"))
    monkeypatch.setattr(runner, "_get_server_run_status", Mock(name="server_run_status", return_value=0))
    return runner


def test_server_run_that_ended_at_once_is_not_reported_as_not_started(simulator_run):
    runner = simulator_run
    engine_info = runner.server.engine.engine_info

    def server_run_starts_and_ends(_args):
        runner.server.server_runner = SimpleNamespace(status="done")
        engine_info.status = MachineStatus.STARTED
        engine_info.status = MachineStatus.STOPPED

    runner.start_server_app = server_run_starts_and_ends

    run_status = runner.simulator_run_main()

    assert runner.logger.error.call_args_list == []
    # No client has a run to join; the run status is the one of the server run.
    runner.client_run.assert_not_called()
    runner._get_server_run_status.assert_called_once_with()
    assert run_status == 0
    runner.deployer.close.assert_called_once_with()


def test_server_app_that_ended_without_a_run_is_reported_as_not_started(simulator_run):
    runner = simulator_run
    runner.start_server_app = Mock(name="start_server_app")

    run_status = runner.simulator_run_main()

    assert run_status == 2
    assert "Could not start the Server App." in runner.logger.error.call_args.args[0]
    runner.client_run.assert_not_called()
    runner._get_server_run_status.assert_not_called()
    runner.deployer.close.assert_called_once_with()


class _WorkerJobCell:
    """The job cell of a simulator worker of ``_SITE``: hands its requests to the server's parent listener."""

    def __init__(self, server):
        self._server = server

    def send_request(self, target, channel, topic, request, timeout, optional):
        assert (target, channel) == (FQCN.ROOT_SERVER, CellChannel.SERVER_PARENT_LISTENER)
        origin = FQCN.join([_SITE, SimulatorConstants.JOB_NAME])
        # The transport stamps the origin and the peer; the worker's auth filter adds its name and token.
        request.set_header(MessageHeaderKey.ORIGIN, origin)
        request.set_header(MessageHeaderKey.TOPIC, topic)
        request.set_header(CellMessageHeaderKeys.CLIENT_NAME, _SITE)
        request.set_header(CellMessageHeaderKeys.TOKEN, _SITE_TOKEN)
        request.set_prop(MessagePropKey.ENDPOINT, Endpoint(origin))
        return self._server._listen_command(request)


def _clients_answer_to_worker(server):
    """Asks the server, as a worker that could not sync does, whether its job still goes on.

    Returns the ``CLIENTS`` value of the reply: ``None`` says that the job has ended.
    """
    reply = _WorkerJobCell(server).send_request(
        target=FQCN.ROOT_SERVER,
        channel=CellChannel.SERVER_PARENT_LISTENER,
        topic=ServerCommandNames.GET_CLIENTS,
        request=new_cell_message({CellMessageHeaderKeys.JOB_ID: SimulatorConstants.JOB_NAME}, {}),
        timeout=1.0,
        optional=True,
    )
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == CellReturnCode.OK
    return reply.payload[ServerCommandKey.CLIENTS]


def _simulator_workspace_without_cells(tmp_path, monkeypatch):
    """Prepares a workspace for a ``simulator_run_main`` in this process whose server has stand-ins for its cells.

    Returns the workspace and the stand-in for the server job cell.
    """
    monkeypatch.chdir(tmp_path)  # the server app changes the working directory
    workspace = str(tmp_path / "workspace")
    TestSimulatorRunner._write_resources(workspace)
    job_cell = MagicMock(name="job_cell")
    monkeypatch.setattr(SimulatorServer, "deploy", Mock())
    monkeypatch.setattr(SimulatorServer, "create_job_cell", Mock(return_value=job_cell))
    monkeypatch.setattr(BaseServer, "get_cell", Mock(return_value=MockCell()))
    monkeypatch.setattr("nvflare.private.fed.app.utils.FedAdminServer", MagicMock())
    return workspace, job_cell


@pytest.fixture
def run_simulator(tmp_path, monkeypatch):
    """Returns ``run(client_side)``: one ``simulator_run_main`` in this process.

    The server, its server app and the supervision of the run are real. Stand-ins: the cells, the workflows
    (they complete once the client side has run) and the client workers, which are ``client_side(server)``,
    called while the job runs. ``run`` returns the simulator runner, its run status and the server job cell.
    """
    workspace, job_cell = _simulator_workspace_without_cells(tmp_path, monkeypatch)
    clients_ran, workflows_done = threading.Event(), threading.Event()

    def run_workflows(server):
        clients_ran.wait(WAIT_TIMEOUT)
        server.end_cause.set(EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE)
        workflows_done.set()

    monkeypatch.setattr(SimulatorServer, "run_engine", run_workflows)

    def run(client_side):
        runner = SimulatorRunner(job_folder=_VALID_JOB, workspace=workspace)
        client_side_errors = []
        server_threads = []

        def register_site():
            site = FLClient(_SITE, _SITE_TOKEN)
            site.set_fqcn(_SITE)
            runner.server.client_manager.clients[site.token] = site

        def run_clients(*_):
            try:
                client_side(runner.server)
            except BaseException as error:
                client_side_errors.append(error)
            finally:
                clients_ran.set()
            # As a real worker does, the client side ends when the workflows have ended.
            workflows_done.wait(WAIT_TIMEOUT)

        start_server_app = runner.start_server_app

        def start_server_app_on_an_owned_thread(args):
            server_threads.append(threading.current_thread())
            start_server_app(args)

        runner.create_clients = register_site
        runner.client_run = run_clients
        runner.start_server_app = start_server_app_on_an_owned_thread
        try:
            run_status = runner.simulator_run_main()
        finally:
            clients_ran.set()
            for thread in server_threads:
                join_thread(thread)
        if client_side_errors:
            raise client_side_errors[0]
        return runner, run_status, job_cell

    return run


def test_simulator_job_is_not_stopped_as_untracked(run_simulator):
    seen = {}

    def client_side(server):
        seen["job runner"] = server.engine.job_runner
        seen["parent link"] = server.parent_link

    runner, run_status, job_cell = run_simulator(client_side)

    # A server keeps a record of each job that it launches as a process, and stops a server job that asks about
    # a job without record. The simulator server has no job runner to keep one, and its server job never asks.
    assert seen == {"job runner": None, "parent link": None}
    requests_to_parent = [
        request
        for request in job_cell.mock_calls
        if CellChannel.SERVER_PARENT_LISTENER in (*request.args, *request.kwargs.values())
    ]
    assert requests_to_parent == []
    assert run_status == 0
    assert runner.server.end_cause.outcome == EndOutcome.COMPLETED


def test_simulator_late_worker_learns_job_ended(run_simulator, monkeypatch):
    answers_while_job_runs = []
    runner, _, _ = run_simulator(lambda server: answers_while_job_runs.append(_clients_answer_to_worker(server)))
    server = runner.server
    run_events = []

    class RunEvents(FLComponent):
        def handle_event(self, event_type, fl_ctx):
            if event_type in (
                EventType.ABOUT_TO_START_RUN,
                EventType.START_RUN,
                EventType.ABOUT_TO_END_RUN,
                EventType.END_RUN,
            ):
                run_events.append(event_type)

    engine = Mock()
    engine.get_cell.return_value = _WorkerJobCell(server)
    client_runner = ClientRunner.__new__(ClientRunner)
    FLComponent.__init__(client_runner)
    client_runner.engine = engine
    client_runner.job_id = SimulatorConstants.JOB_NAME
    client_runner.parent_target = FQCN.ROOT_SERVER
    client_runner.run_abort_signal = Signal()
    client_runner.end_cause = ProcessEndCause()
    client_runner.get_positive_float_var = lambda var_name, default: default
    manager = FLContextManager(engine=engine, private_stickers={FLContextKey.RUNNER: client_runner})
    engine.new_context.side_effect = manager.new_context
    components = [client_runner, RunEvents()]
    engine.fire_event.side_effect = lambda event, ctx: fire_event_to_components(event, components, ctx)

    sync_clock = ManualClock(now=0.0)
    monkeypatch.setattr(client_runner_module, "time", sync_clock)

    def server_job_does_not_answer(**_kwargs):
        sync_clock.advance(3600.0)  # longer than a worker keeps trying to sync
        return {}

    engine.send_aux_request.side_effect = server_job_does_not_answer
    monkeypatch.setattr(client_runner_module.DownloadService, "initialize", Mock())

    def create_client_runner(app_root, args, config_folder, client, secure_train):
        client.run_manager = engine
        return client_runner

    app_runner = Mock(name="client_app_runner")
    app_runner.create_client_runner.side_effect = create_client_runner
    monkeypatch.setattr(simulator_worker, "SimulatorClientAppRunner", lambda: app_runner)
    client = SimpleNamespace(
        client_name=_SITE,
        token=_SITE_TOKEN,
        app_client_root="/app",
        args=Namespace(config_folder="config"),
        cell=engine.get_cell.return_value,
        run_manager=None,
    )

    _, stop_run, end_run_client, fatal_error, _ = simulator_worker.ClientTaskWorker().do_one_task(
        client, Namespace(task_name=RunnerTask.TASK_EXEC)
    )

    # While the job ran, the server said that it goes on: a worker that cannot sync then is a failure.
    assert answers_while_job_runs == [{}]
    # After the run the server says that the job has ended, and the worker ends without a run of its own.
    assert _clients_answer_to_worker(server) is None
    assert client_runner.run_abort_signal.triggered
    assert run_events == []
    engine.get_task_assignment.assert_not_called()
    assert (stop_run, end_run_client, fatal_error) == (True, _SITE, False)


class _OneTaskWorkflow(Controller):
    """A workflow of one task, which needs a result of every one of ``sites``."""

    def __init__(self, sites):
        super().__init__()
        self.sites = list(sites)
        self.task = Task("train", Shareable())

    def start_controller(self, fl_ctx):
        pass

    def stop_controller(self, fl_ctx):
        pass

    def process_result_of_unknown_task(self, client, task_name, client_task_id, result, fl_ctx):
        pass

    def control_flow(self, abort_signal, fl_ctx):
        self.broadcast_and_wait(
            self.task, fl_ctx, targets=self.sites, min_responses=len(self.sites), abort_signal=abort_signal
        )


class _WorkerConnection:
    """The simulator's end of the connection to the worker process of a site.

    The worker stays in its turn until ``run_ends()`` returns what it reports about the end of the site's run.
    """

    def __init__(self, run_ends):
        self._run_ends = run_ends
        self._reply = None

    def send(self, _message):
        pass

    def recv(self):
        if self._reply is None:
            self._reply = [True, *self._run_ends()]
        return self._reply.pop(0)


@pytest.fixture
def run_two_site_simulator(tmp_path, monkeypatch):
    """Returns ``run(workflow, site_runs)``: one ``simulator_run_main`` in this process with two sites.

    The server, its server app, its run and the scheduling of the client workers are real. Stand-ins: the
    cells, the workflows of the job (``workflow`` runs in their place) and the worker processes. The worker of a
    site stays in its turn until ``site_runs[site](server)`` returns the ``(fatal_error, end_reason)`` that it
    reports with the end of the site's run. ``run`` returns the simulator runner and its run status.
    """
    workspace, _ = _simulator_workspace_without_cells(tmp_path, monkeypatch)
    # Both keep process-wide state across the tests of a test process.
    monkeypatch.setattr(server_runner_module, "ReliableMessage", Mock(spec=server_runner_module.ReliableMessage))
    monkeypatch.setattr(server_runner_module, "DownloadService", Mock(spec=server_runner_module.DownloadService))
    # The pool of client workers polls once a second.
    pool_clock = isolate_time(monkeypatch, simulator_runner_module)
    pool_clock.sleep = lambda seconds: time.sleep(min(seconds, 0.005))

    def run(workflow, site_runs):
        runner = SimulatorRunner(job_folder=_VALID_JOB, workspace=workspace, threads=len(site_runs))
        site_run_errors = []
        server_threads = []
        connections = {}

        def create_sites():
            for name in site_runs:
                site = FLClient(name, f"{name}-token")
                site.set_fqcn(name)
                runner.server.client_manager.clients[site.token] = site
                runner.federated_clients.append(
                    Mock(client_name=name, token=site.token, simulate_running=False, cell=MockCell())
                )
            runner.client_config, runner.build_ctx = {}, {}
            runner.deploy_args = Namespace(workspace=workspace)

        def run_ends(site):
            try:
                return site, *site_runs[site](runner.server)
            except BaseException as error:
                site_run_errors.append(error)
                raise

        def start_worker(args, **_kwargs):
            site, port = (args[args.index(option) + 1] for option in ("--client", "--port"))
            connections[int(port)] = _WorkerConnection(lambda: run_ends(site))
            return Mock(name=f"{site}-worker", **{"poll.return_value": None})

        run_engine = SimulatorServer.run_engine

        def run_the_workflow(server):
            workflow.set_communicator(WFCommServer(task_check_period=0.01))
            server.server_runner.config.workflows = [WorkFlow("workflow", workflow)]
            run_engine(server)

        start_server_app = runner.start_server_app

        def start_server_app_on_an_owned_thread(args):
            server_threads.append(threading.current_thread())
            start_server_app(args)

        ports = iter(range(20000, 30000))
        monkeypatch.setattr(simulator_runner_module, "get_open_ports", lambda _n: [next(ports)])
        monkeypatch.setattr(simulator_runner_module, "popen_in_new_session", start_worker)
        monkeypatch.setattr(
            SimulatorClientRunner, "_create_connection", lambda _self, port, timeout=None: connections[port]
        )
        monkeypatch.setattr(SimulatorServer, "run_engine", run_the_workflow)
        runner.create_clients = create_sites
        runner.start_server_app = start_server_app_on_an_owned_thread
        try:
            run_status = runner.simulator_run_main()
        finally:
            for thread in server_threads:
                join_thread(thread)
        if site_run_errors:
            raise site_run_errors[0]
        return runner, run_status

    return run


def _runs_until_the_server_run_ends(server):
    """The run of a healthy site: its worker keeps fetching tasks until the server tells it to end the run."""
    wait_for(
        lambda: server.server_runner.status == "done",
        message="the server run did not end while a healthy site kept fetching tasks",
    )
    return False, None


def test_site_that_rejects_the_job_as_unsafe_ends_the_server_run_as_failed(run_two_site_simulator):
    workflow = _OneTaskWorkflow([_SITE, _OTHER_SITE])

    runner, run_status = run_two_site_simulator(
        workflow,
        {
            _SITE: _runs_until_the_server_run_ends,
            _OTHER_SITE: lambda server: (True, ClientEndReason.UNSAFE_JOB),
        },
    )

    # The workflow waits for both sites, and a simulated site has no client parent that reports its end: the
    # simulator tells the server run, which ends a job that a site rejects as unsafe.
    end_cause = runner.server.end_cause
    assert (end_cause.outcome, end_cause.reason) == (EndOutcome.EXECUTION_EXCEPTION, EndReason.SITE_POLICY_VIOLATED)
    assert end_cause.detail.startswith(f"site {_OTHER_SITE} rejected the job as unsafe")
    assert run_status == 2


def test_task_of_a_site_whose_run_ended_with_a_system_panic_completes_as_client_dead(run_two_site_simulator):
    workflow = _OneTaskWorkflow([_OTHER_SITE])

    def panics_while_its_task_is_pending(server):
        wait_for(lambda: workflow.task.schedule_time is not None, message="the task was not scheduled")
        return True, ClientEndReason.FATAL_SYSTEM_ERROR

    runner, run_status = run_two_site_simulator(
        workflow,
        {
            _SITE: _runs_until_the_server_run_ends,
            _OTHER_SITE: panics_while_its_task_is_pending,
        },
    )

    # The site is lost for the server run, so the task that only it could answer ends and the workflow goes on.
    assert runner.server.engine.job_roster.status(_OTHER_SITE) == SiteStatus.LOST
    assert workflow.task.completion_status == TaskCompletionStatus.CLIENT_DEAD
    assert runner.server.end_cause.outcome == EndOutcome.COMPLETED
    # A client failure fails the simulation only if the workflows could not finish.
    assert run_status == 0


class TestSimulatorRunner:
    @staticmethod
    def _write_resources(workspace):
        local_dir = os.path.join(workspace, WorkspaceConstants.SITE_FOLDER_NAME)
        os.makedirs(local_dir, exist_ok=True)
        with open(os.path.join(local_dir, "resources.json"), "w") as f:
            json.dump({"class_allow_list": ["nvflare."]}, f)

    def setup_method(self, method):
        self.workspace_name = str(uuid.uuid4())
        self.cwd = os.getcwd()
        os.makedirs(os.path.join(self.cwd, self.workspace_name, WorkspaceConstants.STARTUP_FOLDER_NAME))
        self._write_resources(os.path.join(self.cwd, self.workspace_name))

    def teardown_method(self, method):
        os.chdir(self.cwd)
        shutil.rmtree(os.path.join(self.cwd, self.workspace_name))

    @patch("nvflare.private.fed.app.deployer.simulator_deployer.SimulatorServer.deploy")
    @patch("nvflare.private.fed.app.utils.FedAdminServer")
    @patch("nvflare.private.fed.client.fed_client.FederatedClient.register")
    @patch("nvflare.private.fed.server.fed_server.BaseServer.get_cell", return_value=MockCell())
    def test_valid_job_simulate_setup(self, mock_deploy, mock_admin, mock_register, mock_cell):
        job_folder = os.path.join(os.path.dirname(__file__), "../../../../data/jobs/valid_job")
        runner = SimulatorRunner(job_folder=job_folder, workspace=self.workspace_name, threads=1)
        assert runner.setup()

        expected_clients = ["site-1", "site-2"]
        client_names = []
        for client in runner.client_names:
            client_names.append(client)
        assert sorted(client_names) == sorted(expected_clients)

    @patch("nvflare.private.fed.app.deployer.simulator_deployer.SimulatorServer.deploy")
    @patch("nvflare.private.fed.app.utils.FedAdminServer")
    @patch("nvflare.private.fed.client.fed_client.FederatedClient.register")
    @patch("nvflare.private.fed.server.fed_server.BaseServer.get_cell", return_value=MockCell())
    def test_client_names_setup(self, mock_deploy, mock_admin, mock_register, mock_cell):
        job_folder = os.path.join(os.path.dirname(__file__), "../../../../data/jobs/valid_job")
        runner = SimulatorRunner(job_folder=job_folder, workspace=self.workspace_name, clients="site-1", threads=1)
        assert runner.setup()

        expected_clients = ["site-1"]
        client_names = []
        for client in runner.client_names:
            client_names.append(client)
        assert sorted(client_names) == sorted(expected_clients)

    @patch("nvflare.private.fed.app.deployer.simulator_deployer.SimulatorServer.deploy")
    @patch("nvflare.private.fed.app.utils.FedAdminServer")
    @patch("nvflare.private.fed.client.fed_client.FederatedClient.register")
    @patch("nvflare.private.fed.server.fed_server.BaseServer.get_cell", return_value=MockCell())
    def test_no_app_for_client(self, mock_deploy, mock_admin, mock_register, mock_cell):
        job_folder = os.path.join(os.path.dirname(__file__), "../../../../data/jobs/valid_job")
        runner = SimulatorRunner(job_folder=job_folder, workspace=self.workspace_name, n_clients=3, threads=1)
        assert not runner.setup()

    @pytest.mark.parametrize(
        "client_names, gpus, expected_split_names",
        [
            (["1", "2", "3", "4"], ["0", "1"], [["1", "3"], ["2", "4"]]),
            (["1", "2", "3", "4", "5"], ["0", "1"], [["1", "3", "5"], ["2", "4"]]),
            (["1", "2", "3", "4", "5"], ["0", "1", "2"], [["1", "4"], ["2", "5"], ["3"]]),
        ],
    )
    def test_split_names(self, client_names, gpus, expected_split_names):
        runner = SimulatorRunner(job_folder="", workspace="")
        split_names = runner.split_clients(client_names, gpus)
        assert sorted(split_names) == sorted(expected_split_names)

    @pytest.mark.parametrize(
        "execution_error,end_cause_failed,expected_status",
        [(False, False, 0), (True, False, 2), (False, True, 2)],
        ids=["no_failure", "fatal_error_flag", "failure_in_the_end_cause"],
    )
    def test_server_fatal_error_sets_simulator_status(self, execution_error, end_cause_failed, expected_status):
        runner = SimulatorRunner(job_folder="", workspace="")
        runner.server = MagicMock()
        runner.server.end_cause.failed = end_cause_failed
        fl_ctx = runner.server.engine.new_context.return_value.__enter__.return_value
        fl_ctx.get_prop.side_effect = lambda key, default=None: (
            execution_error if key == FLContextKey.FATAL_SYSTEM_ERROR else None
        )

        assert runner._get_server_run_status() == expected_status

        assert fl_ctx.get_prop.call_args_list[0].args == (FLContextKey.FATAL_SYSTEM_ERROR, False)
        assert fl_ctx.get_prop.call_args_list[1].args == (SIMULATION_PLAN_PROP,)

    @pytest.mark.parametrize("server_workflow_done,expected_status", [(False, 2), (True, 0)])
    def test_client_fatal_error_sets_simulator_status(self, server_workflow_done, expected_status):
        runner = SimulatorRunner(job_folder="", workspace="")
        runner.server = MagicMock()
        runner.server.end_cause.failed = False
        fl_ctx = runner.server.engine.new_context.return_value.__enter__.return_value
        fl_ctx.get_prop.side_effect = lambda key, default=None: (
            False if key == FLContextKey.FATAL_SYSTEM_ERROR else None
        )
        runner.client_fatal_error = True
        runner.server_workflow_done = server_workflow_done

        assert runner._get_server_run_status() == expected_status

    @pytest.mark.parametrize(
        "end_reason, violations",
        [
            (ClientEndReason.UNSAFE_JOB, ["site site-1 rejected the job as unsafe: "]),
            (ClientEndReason.FATAL_SYSTEM_ERROR, []),
            (None, []),
        ],
    )
    def test_failed_client_is_stated_to_the_roster_of_the_server_run_as_lost(self, end_reason, violations):
        runner = SimulatorRunner(job_folder="", workspace="")
        clients = [FLClient(site, f"token-of-{site}") for site in ("site-1", "site-2", "site-3")]
        found, fired = [], []
        roster = JobRoster(
            SimulatorConstants.JOB_NAME,
            clients,
            grace=60.0,
            on_violation=found.append,
            fire_event=lambda event_type, arg: fired.append((event_type, arg)),
        )
        runner.server = SimpleNamespace(engine=SimpleNamespace(job_roster=roster))

        runner._report_failed_client("site-1", end_reason)
        runner._report_failed_client("site-1", end_reason)
        roster.poll()

        # Its worker is not started again: the site is lost for good, never only suspected.
        assert (roster.status("site-1"), roster.serves("site-1")) == (SiteStatus.LOST, False)
        assert [roster.status(site) for site in ("site-2", "site-3")] == [SiteStatus.ACTIVE] * 2
        assert found == violations
        assert fired.count((EventType.CLIENT_DISCONNECTED, "site-1")) == 1

        # The loss of another site is one more statement, whatever was stated before.
        runner._report_failed_client("site-2", None)

        assert [roster.status(site) for site in ("site-1", "site-2", "site-3")] == [
            SiteStatus.LOST,
            SiteStatus.LOST,
            SiteStatus.ACTIVE,
        ]
        assert found == violations

    def test_failed_clients_of_two_gpu_groups_are_stated_one_after_the_other(self, monkeypatch):
        runner = SimulatorRunner(job_folder="", workspace="")
        clients = [FLClient(site, f"token-of-{site}") for site in ("site-1", "site-2", "site-3")]
        found = []
        roster = JobRoster(
            SimulatorConstants.JOB_NAME,
            clients,
            grace=60.0,
            on_violation=found.append,
            fire_event=lambda event_type, site: None,
        )
        runner.server = SimpleNamespace(engine=SimpleNamespace(job_roster=roster))
        statement_lock = ObservedLock()
        monkeypatch.setattr(simulator_runner_module, "_roster_statement_lock", statement_lock)
        first_is_applying, second_is_applying, release_first = (threading.Event() for _ in range(3))
        apply_update = roster.apply_update

        def gated_apply_update(update):
            if first_is_applying.is_set():
                second_is_applying.set()
            else:
                first_is_applying.set()
                release_first.wait()
            return apply_update(update)

        monkeypatch.setattr(roster, "apply_update", gated_apply_update)

        with ThreadGroup(release_first) as group:
            group.start(runner._report_failed_client, "site-1", None)
            assert first_is_applying.wait(WAIT_TIMEOUT)
            group.start(runner._report_failed_client, "site-2", ClientEndReason.UNSAFE_JOB)
            wait_for(lambda: statement_lock.blocked.is_set() or second_is_applying.is_set())
            assert not second_is_applying.is_set()

        assert [roster.status(site) for site in ("site-1", "site-2", "site-3")] == [
            SiteStatus.LOST,
            SiteStatus.LOST,
            SiteStatus.ACTIVE,
        ]
        assert found == ["site site-2 rejected the job as unsafe: "]

    @pytest.mark.parametrize(
        "gpus, expected_gpus",
        [
            ("[0,1],[1, 2]", ["0,1", "1,2"]),
            ("[0,1],[3]", ["0,1", "3"]),
            ("[0,1],[ 3 ]", ["0,1", "3"]),
            ("[02,1],[ a ]", ["02,1", "a"]),
            ("[]", [""]),
            ("[0,1],3", ["0,1", "3"]),
            ("[0,1],[1,2,3],3", ["0,1", "1,2,3", "3"]),
            ("0,1,2", ["0", "1", "2"]),
        ],
    )
    def test_split_gpus_success(self, gpus, expected_gpus):
        splitted_gpus = split_gpus(gpus)
        assert splitted_gpus == expected_gpus

    @pytest.mark.parametrize(
        "gpus",
        [
            "[0,1],3]",
            "0,1,[2",
            "[0,1]extra",
            "[1, [2, 3], 4]",
        ],
    )
    def test_split_gpus_fail(self, gpus):
        with pytest.raises(ValueError):
            split_gpus(gpus)

    @patch("nvflare.private.fed.app.deployer.simulator_deployer.SimulatorServer.deploy")
    @patch("nvflare.private.fed.app.utils.FedAdminServer")
    @patch("nvflare.private.fed.client.fed_client.FederatedClient.register")
    @patch("nvflare.private.fed.server.fed_server.BaseServer.get_cell", return_value=MockCell())
    def test_start_server_app(self, mock_deploy, mock_admin, mock_register, mock_cell):
        with TemporaryDirectory() as workspace:
            self._write_resources(workspace)
            job_folder = os.path.join(os.path.dirname(__file__), "../../../../data/jobs/valid_job")
            runner = SimulatorRunner(
                job_folder=job_folder,
                workspace=workspace,
            )
            runner.setup()

            with patch("nvflare.private.fed.simulator.simulator_server.SimulatorServer.run_engine"):
                with patch("nvflare.private.fed.simulator.simulator_server.SimulatorServer.create_job_cell"):
                    server_thread = CheckedThread(target=runner.start_server_app, args=[runner.args])
                    server_thread.start()

                    try:

                        def server_started():
                            server_thread.raise_if_failed()
                            return runner.server.engine.engine_info.status == MachineStatus.STARTED

                        wait_for(server_started, message="simulator server app did not start")
                        fl_ctx = runner.server.engine.new_context()
                        workspace_obj = fl_ctx.get_prop(FLContextKey.WORKSPACE_OBJECT)
                        assert workspace_obj.get_root_dir() == os.path.join(workspace, "server")
                        job_meta = fl_ctx.get_prop(FLContextKey.JOB_META)
                        assert job_meta[JobMetaKey.JOB_NAME.value] == "sag"
                        assert runner.server.engine.get_cell() is runner.server.job_cell
                        assert runner.server.engine.run_manager.cell is runner.server.job_cell

                    finally:
                        runner.server.logger = Mock()
                        runner.server.stop_run(EndOutcome.ABORTED, EndReason.STOP_REQUESTED)
                        join_thread(server_thread)

    def test_get_new_sys_path_with_empty(self):
        args = Namespace(workspace="/tmp")
        args.set = []
        runner = SimulatorClientRunner(None, args, [], None, None, None, Mock())
        old_sys_path = copy.deepcopy(sys.path)
        sys.path.insert(0, "")
        sys.path.append("/temp/test")
        new_sys_path = runner._get_new_sys_path()
        assert old_sys_path == new_sys_path
        sys.path = old_sys_path

    def test_get_new_sys_path_with_multiple_empty(self):
        args = Namespace(workspace="/tmp")
        args.set = []
        runner = SimulatorClientRunner(None, args, [], None, None, None, Mock())
        old_sys_path = copy.deepcopy(sys.path)
        sys.path.insert(0, "")
        if len(sys.path) > 2:
            sys.path.insert(2, "")
        sys.path.append("/temp/test")
        new_sys_path = runner._get_new_sys_path()
        assert old_sys_path == new_sys_path
        sys.path = old_sys_path

    def test_get_new_sys_path(self):
        args = Namespace(workspace="/tmp")
        args.set = []
        runner = SimulatorClientRunner(None, args, [], None, None, None, Mock())
        old_sys_path = copy.deepcopy(sys.path)
        sys.path.append("/temp/test")
        new_sys_path = runner._get_new_sys_path()
        assert old_sys_path == new_sys_path
        sys.path = old_sys_path

    def test_create_connection_does_not_require_authkey(self):
        args = Namespace(workspace="/tmp")
        args.set = []
        runner = SimulatorClientRunner(None, args, [], None, None, None, Mock())
        conn = Mock()

        with patch("nvflare.private.fed.app.simulator.simulator_runner.Client", return_value=conn) as client:
            result = runner._create_connection(1234)

        assert result is conn
        client.assert_called_once_with(("localhost", 1234))

    def test_do_one_task_keeps_paths_with_spaces_intact(self, tmp_path):
        workspace = str(tmp_path / "work space")
        log_config = str(tmp_path / "log dir" / "log_config.json")
        executable = str(tmp_path / "py env" / "bin" / "python")
        for folder in ("startup", "local"):  # Workspace() requires both
            (tmp_path / "work space" / "site-1" / folder).mkdir(parents=True)
        args = Namespace(workspace=workspace, log_config=log_config)
        args.set = []
        runner = SimulatorClientRunner(
            str(tmp_path / "server custom"), args, [], None, Namespace(workspace=workspace), {}, Mock()
        )
        client = Mock()
        client.client_name = "site-1"
        client.token = "token"
        client.cell.get_root_url_for_child.return_value = "tcp://root"
        client.cell.get_internal_listener_url.return_value = "tcp://parent"
        process = Mock()
        process.poll.return_value = None
        conn = Mock()
        conn.recv.side_effect = [True, None, False, None]  # stop_run, end_run_client, fatal_error, end_reason

        with patch("nvflare.private.fed.app.simulator.simulator_runner.sys.executable", executable):
            with patch("nvflare.private.fed.app.simulator.simulator_runner.get_open_ports", return_value=[12345]):
                with patch.object(runner, "_create_connection", return_value=conn):
                    with patch(
                        "nvflare.private.fed.app.simulator.simulator_runner.popen_in_new_session", return_value=process
                    ) as popen:
                        runner.do_one_task(client, num_of_threads=0, gpu=None, lock=threading.Lock())

        launched = popen.call_args.args[0]
        assert launched[0] == executable
        assert launched[launched.index("-o") + 1] == os.path.join(workspace, "site-1")
        assert launched[launched.index("--logging_config") + 1] == log_config
        assert launched[launched.index("--simulator_root") + 1] == workspace

    @pytest.mark.parametrize("fatal_error,expected", [(False, []), (True, ["site-1"])])
    def test_do_one_task_records_client_fatal_error(self, tmp_path, fatal_error, expected):
        workspace = str(tmp_path)
        for folder in ("startup", "local"):
            (tmp_path / "site-1" / folder).mkdir(parents=True)
        args = Namespace(workspace=workspace, log_config=None)
        args.set = []
        runner = SimulatorClientRunner(
            str(tmp_path / "custom"), args, [], None, Namespace(workspace=workspace), {}, Mock()
        )
        client = Mock()
        client.client_name = "site-1"
        client.token = "token"
        process = Mock()
        process.poll.return_value = None
        conn = Mock()
        # stop_run, end_run_client, fatal_error, end_reason
        conn.recv.side_effect = [True, "site-1", fatal_error, None]

        with patch("nvflare.private.fed.app.simulator.simulator_runner.get_open_ports", return_value=[12345]):
            with patch.object(runner, "_create_connection", return_value=conn):
                with patch(
                    "nvflare.private.fed.app.simulator.simulator_runner.popen_in_new_session", return_value=process
                ):
                    runner.do_one_task(client, num_of_threads=0, gpu=None, lock=threading.Lock())

        assert runner.fatal_clients == set(expected)

    @pytest.mark.parametrize("task_name", [RunnerTask.END_RUN, RunnerTask.TASK_EXEC])
    def test_worker_reports_client_fatal_error(self, task_name):
        worker = simulator_worker.ClientTaskWorker()
        client = MagicMock()
        client.client_name = "site-1"
        client_runner = Mock()
        client_runner.fetch_and_run_one_task.return_value = (1.0, True)
        client_runner.run_abort_signal.triggered = True
        fl_ctx = client.run_manager.new_context.return_value.__enter__.return_value
        fl_ctx.get_prop.side_effect = lambda key, default=None: {
            FLContextKey.RUNNER: client_runner,
            FLContextKey.FATAL_SYSTEM_ERROR: True,
        }.get(key, default)

        with patch.object(worker, "fire_event"):
            _, stop_run, end_run_client, fatal_error, _ = worker.do_one_task(client, Namespace(task_name=task_name))

        assert stop_run
        assert end_run_client == client.client_name
        assert fatal_error

    @pytest.mark.parametrize("phase", ["initialize", "swap-in", "execute"])
    def test_worker_uncaught_exceptions_are_simulation_failures(self, phase, caplog):
        worker = simulator_worker.ClientTaskWorker()
        client = MagicMock(client_name="site-1")
        client_runner = Mock()
        fl_ctx = client.run_manager.new_context.return_value.__enter__.return_value
        fl_ctx.get_prop.side_effect = lambda key, default=None: {
            FLContextKey.RUNNER: client_runner,
            FLContextKey.FATAL_SYSTEM_ERROR: False,
        }.get(key, default)
        failure = RuntimeError(f"{phase} failed")
        if phase == "initialize":
            client.run_manager = None
            worker.create_client_runner = Mock(side_effect=failure)
        elif phase == "swap-in":
            worker.fire_event = Mock(side_effect=failure)
        else:
            worker.fire_event = Mock()
            client_runner.fetch_and_run_one_task.side_effect = failure

        _, stop_run, end_run_client, failed, _ = worker.do_one_task(client, Namespace(task_name=RunnerTask.TASK_EXEC))

        assert stop_run and failed
        assert end_run_client is None
        assert f"{phase} failed" in caplog.text
        assert "END_RUN event handlers failed" not in caplog.text

    @pytest.mark.parametrize("task_name", [RunnerTask.END_RUN, RunnerTask.TASK_EXEC])
    @pytest.mark.parametrize(
        "failure_event",
        [
            None,
            EventType.ABORT_TASK,
            EventType.ABOUT_TO_END_RUN,
            EventType.END_RUN,
            "readiness-flag",
            "readiness-exception",
            "readiness-error",
            "end-run-not-ready",
            "earlier-fatal",
            "end-run-panic",
            "earlier-fatal-end-run-panic",
            "background-panic",
            "end-run-panic-new-context",
            "end-run-writer-panic",
        ],
    )
    def test_worker_checks_actual_end_run_dispatch_context(self, monkeypatch, caplog, task_name, failure_event):
        events = []

        class Finalizer(FLComponent):
            def handle_event(self, event_type, fl_ctx):
                events.append(event_type)
                if event_type == EventType.CHECK_END_RUN_READINESS:
                    if failure_event in ("readiness-flag", "readiness-error"):
                        fl_ctx.set_prop(FLContextKey.NOT_READY_TO_END_RUN, True, private=True, sticky=False)
                    if failure_event == "readiness-exception":
                        raise NotReadyToEndRun("cleanup is not ready")
                    if failure_event == "readiness-error":
                        raise OSError("readiness handler failed")
                if event_type == failure_event:
                    raise OSError("could not write final artifact")
                if event_type == EventType.END_RUN and failure_event == "end-run-not-ready":
                    raise NotReadyToEndRun("END_RUN handler did not finish")
                if event_type == EventType.END_RUN and failure_event in (
                    "end-run-panic",
                    "earlier-fatal-end-run-panic",
                ):
                    self.system_panic("could not write final artifact", fl_ctx)
                if event_type == EventType.END_RUN and failure_event == "end-run-panic-new-context":
                    with engine.new_context() as handler_ctx:
                        self.system_panic("could not write final artifact", handler_ctx)
                if event_type == EventType.END_RUN and failure_event in ("background-panic", "end-run-writer-panic"):

                    def delegated_panic():
                        if failure_event == "end-run-writer-panic":
                            self.system_panic("could not write final artifact", fl_ctx)
                        else:
                            with engine.new_context() as background_ctx:
                                self.system_panic("training monitor failed", background_ctx)

                    with ThreadGroup() as workers:
                        workers.start(delegated_panic)

        clock = isolate_time(monkeypatch, tbi_module)
        clock.time = Mock(side_effect=[0, 6])
        worker = simulator_worker.ClientTaskWorker()
        client_runner = ClientRunner.__new__(ClientRunner)
        FLComponent.__init__(client_runner)
        client_runner.running_tasks = {}
        client_runner.task_lock = threading.Lock()
        client_runner.end_cause = ProcessEndCause()
        client_runner._run_abort_requested = True
        client_runner._end_run_state = threading.local()
        client_runner.get_positive_float_var = lambda name, default: default
        client_runner.log_info = Mock()
        client_runner.log_debug = Mock()
        client_runner.fetch_and_run_one_task = Mock(return_value=(1.0, True))
        client_runner.run_abort_signal = Signal()
        client_runner.run_abort_signal.trigger(True)
        engine = Mock()
        client_runner.engine = engine
        manager = FLContextManager(
            engine=engine,
            private_stickers={
                FLContextKey.RUNNER: client_runner,
                FLContextKey.FATAL_SYSTEM_ERROR: failure_event in ("earlier-fatal", "earlier-fatal-end-run-panic"),
            },
        )
        contexts = []

        def new_context():
            ctx = manager.new_context()
            contexts.append(ctx)
            return ctx

        engine.new_context.side_effect = new_context
        finalizer = Finalizer()
        engine.fire_event.side_effect = lambda event, ctx: fire_event_to_components(
            event, [client_runner, finalizer], ctx
        )
        client = SimpleNamespace(client_name="site-1", run_manager=engine)

        _, stop_run, end_run_client, fatal_error, _ = worker.do_one_task(client, Namespace(task_name=task_name))

        handler_fails = failure_event not in (
            None,
            "readiness-flag",
            "readiness-exception",
            "earlier-fatal",
            "background-panic",
        )
        assert stop_run
        assert end_run_client == (None if handler_fails else "site-1")
        assert fatal_error is (handler_fails or failure_event in ("earlier-fatal", "background-panic"))
        if failure_event == "earlier-fatal":
            assert "END_RUN event handlers failed" not in caplog.text
        assert not contexts[0].get_prop(FLContextKey.EXCEPTIONS)  # The worker's outer context cannot see the failure.
        # Readiness cleared earlier event errors, but they must still make the outcome fail.
        assert bool(contexts[1].get_prop(FLContextKey.EXCEPTIONS)) is (
            failure_event in (EventType.END_RUN, "readiness-error", "end-run-not-ready")
        )
        assert events.count(EventType.CHECK_END_RUN_READINESS) == 1
        assert events.count(EventType.END_RUN) == 1

    def test_worker_create_connection_does_not_require_authkey(self):
        conn = Mock()
        listener = Mock()
        listener.accept.return_value = conn

        with patch(
            "nvflare.private.fed.app.simulator.simulator_worker.Listener", return_value=listener
        ) as listener_cls:
            result = simulator_worker._create_connection(1234)

        assert result is conn
        listener_cls.assert_called_once_with(("localhost", 1234))
