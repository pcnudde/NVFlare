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

import threading
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_component import FLComponent
from nvflare.apis.fl_constant import FLContextKey, ReservedTopic, ReturnCode, RunnerTask
from nvflare.apis.fl_context import FLContextManager
from nvflare.apis.shareable import ReservedHeaderKey, Shareable, make_reply
from nvflare.apis.signal import Signal
from nvflare.apis.utils.event import fire_event_to_components
from nvflare.private.fed.app.simulator import simulator_worker
from nvflare.private.fed.client.client_runner import ClientRunner
from nvflare.private.fed.utils.end_cause import ProcessEndCause

_RUN_EVENTS = (
    EventType.ABOUT_TO_START_RUN,
    EventType.START_RUN,
    EventType.ABOUT_TO_END_RUN,
    EventType.END_RUN,
)


class _RunEventRecorder(FLComponent):
    def __init__(self):
        super().__init__()
        self.run_events = []

    def handle_event(self, event_type, fl_ctx):
        if event_type in _RUN_EVENTS:
            self.run_events.append(event_type)


class _PreparedAppRunner:
    """Stands in for the job config build: hands the worker a runner that is ready to sync."""

    def __init__(self, client_runner):
        self._client_runner = client_runner

    def create_client_runner(self, app_root, args, config_folder, client, secure_train):
        client.run_manager = self._client_runner.engine
        return self._client_runner

    def start_command_agent(self, args, client, fl_ctx):
        pass

    def sync_up_parents_process(self, client):
        pass


def _first_turn(monkeypatch, task_name, sync_answered=True, during_sync=None, during_task_fetch=None):
    """Runs the first turn of a worker; the server gives it no task.

    ``during_sync(client_runner, fl_ctx)`` is called while the runner syncs with the server, and
    ``during_task_fetch(client_runner)`` while it fetches a task.

    Returns the outcome the worker reports, the run events its components saw, and the engine.
    """
    engine = Mock()
    engine.get_cell.return_value = None

    client_runner = ClientRunner.__new__(ClientRunner)
    FLComponent.__init__(client_runner)
    client_runner.engine = engine
    client_runner.job_id = "simulate_job"
    client_runner.parent_target = "server"
    client_runner.run_abort_signal = Signal()
    client_runner.end_cause = ProcessEndCause()
    client_runner._run_abort_requested = False
    client_runner._end_run_state = threading.local()
    client_runner.task_lock = threading.Lock()
    client_runner.running_tasks = {}
    client_runner.default_task_fetch_interval = 0.5
    client_runner.get_task_timeout = 5.0
    client_runner.get_positive_float_var = lambda var_name, default: default

    recorder = _RunEventRecorder()
    manager = FLContextManager(engine=engine, private_stickers={FLContextKey.RUNNER: client_runner})
    engine.new_context.side_effect = manager.new_context
    engine.fire_event.side_effect = lambda event, ctx: fire_event_to_components(event, [client_runner, recorder], ctx)

    def sync(**kwargs):
        if during_sync:
            during_sync(client_runner, kwargs["fl_ctx"])
        return {"server": make_reply(ReturnCode.OK)} if sync_answered else {}

    def fetch_task(*_args):
        if during_task_fetch:
            during_task_fetch(client_runner)
        return None

    engine.send_aux_request.side_effect = sync
    engine.get_task_assignment.side_effect = fetch_task
    monkeypatch.setattr("nvflare.private.fed.client.client_runner.ReliableMessage.enable", MagicMock())
    monkeypatch.setattr(simulator_worker, "SimulatorClientAppRunner", lambda: _PreparedAppRunner(client_runner))
    client = SimpleNamespace(
        client_name="site-1",
        token="token",
        app_client_root="/app",
        args=Namespace(config_folder="config"),
        cell=object(),
        run_manager=None,
    )

    _, stop_run, end_run_client, fatal_error = simulator_worker.ClientTaskWorker().do_one_task(
        client, Namespace(task_name=task_name)
    )

    return (stop_run, end_run_client, fatal_error), recorder.run_events, engine


def _server_ends_the_run(client_runner, fl_ctx):
    client_runner._handle_end_run(ReservedTopic.END_RUN, Shareable(), fl_ctx)


def _peer_task_for_a_job_that_the_site_rejected(client_runner):
    """A task that another client job sends directly, after this site has rejected the job as unsafe."""
    request = Shareable()
    request.set_header(ReservedHeaderKey.TASK_NAME, "train")
    request.set_header(ReservedHeaderKey.TASK_ID, "peer-task")
    with client_runner.engine.new_context() as fl_ctx:
        fl_ctx.set_job_is_unsafe()
        reply = client_runner._handle_do_task(ReservedTopic.DO_TASK, request, fl_ctx)
    assert reply.get_return_code() == ReturnCode.UNSAFE_JOB


def _site_stops_its_run(client_runner):
    client_runner.abort("stopped by the site")


@pytest.mark.parametrize("task_name", [RunnerTask.END_RUN, RunnerTask.TASK_EXEC])
def test_worker_fires_no_end_run_events_for_a_run_that_was_not_started(monkeypatch, task_name):
    outcome, run_events, engine = _first_turn(
        monkeypatch, task_name, sync_answered=False, during_sync=_server_ends_the_run
    )

    # Components that never got START_RUN get no END_RUN, and a run that was not started fetches no task.
    assert run_events == []
    engine.get_task_assignment.assert_not_called()
    # The client still counts as ended, without a failure.
    assert outcome == (True, "site-1", False)


@pytest.mark.parametrize("task_name", [RunnerTask.END_RUN, RunnerTask.TASK_EXEC])
def test_worker_ends_a_started_run_that_was_stopped_during_the_sync(monkeypatch, task_name):
    outcome, run_events, _ = _first_turn(monkeypatch, task_name, during_sync=_server_ends_the_run)

    assert run_events == list(_RUN_EVENTS)
    assert outcome == (True, "site-1", False)


def test_worker_reports_a_site_that_rejected_the_job_as_unsafe_as_failed(monkeypatch):
    outcome, run_events, engine = _first_turn(
        monkeypatch, RunnerTask.TASK_EXEC, during_task_fetch=_peer_task_for_a_job_that_the_site_rejected
    )

    # The run of the site ended in order, and the site still counts as a failed client of the simulation.
    assert run_events == list(_RUN_EVENTS)
    assert engine.get_task_assignment.call_count == 1
    assert outcome == (True, "site-1", True)


def test_worker_does_not_report_a_site_that_stopped_its_run_as_failed(monkeypatch):
    outcome, run_events, engine = _first_turn(monkeypatch, RunnerTask.TASK_EXEC, during_task_fetch=_site_stops_its_run)

    assert run_events == list(_RUN_EVENTS)
    assert engine.get_task_assignment.call_count == 1
    assert outcome == (True, "site-1", False)
