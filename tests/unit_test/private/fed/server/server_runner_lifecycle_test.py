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

"""How a server run ends: which outcome is recorded, and that the end sequence always runs."""

import inspect
from typing import NamedTuple, Optional
from unittest.mock import Mock

import pytest

from nvflare.apis.client import Client
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_component import FLComponent
from nvflare.apis.fl_constant import EventScope, FedEventHeader, FLContextKey, ReservedTopic
from nvflare.apis.fl_context import FLContextManager
from nvflare.apis.shareable import Shareable
from nvflare.apis.utils.event import fire_event_to_components
from nvflare.apis.utils.reliable_message import ReliableMessage
from nvflare.fuel.f3.streaming.download_service import DownloadService
from nvflare.private.defs import SpecialTaskName
from nvflare.private.fed.server import server_runner as subject
from nvflare.private.fed.server.server_engine import ServerEngine
from nvflare.private.fed.server.server_json_config import WorkFlow
from nvflare.private.fed.server.server_runner import ServerRunner, ServerRunnerConfig
from nvflare.private.fed.utils.end_cause import EndOutcome, EndReason, ProcessEndCause

JOB_ID = "job-1"
END_EVENTS = (EventType.ABOUT_TO_END_RUN, EventType.END_RUN)
COMPLETED = (EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE)


class _Seen(NamedTuple):
    event: str
    status: str
    failure_flag: bool
    outcome: Optional[str]


class _Probe(FLComponent):
    """Records the state of the run at every event, and reacts once to the events a test names."""

    def __init__(self, end_cause):
        super().__init__()
        self.end_cause = end_cause
        self.runner = None
        self.seen = []
        self.reactions = {}

    def handle_event(self, event_type, fl_ctx):
        self.seen.append(
            _Seen(
                event_type,
                self.runner.status,
                bool(fl_ctx.get_prop(FLContextKey.FATAL_SYSTEM_ERROR)),
                self.end_cause.outcome,
            )
        )
        reaction = self.reactions.pop(event_type, None)
        if reaction:
            reaction(fl_ctx)


class _StatusWatchingRunner(ServerRunner):
    """Notes, at every status change, whether the abort signal was already triggered."""

    def __init__(self, *args, **kwargs):
        self.status_changes = []
        super().__init__(*args, **kwargs)

    def __setattr__(self, name, value):
        if name == "status":
            self.status_changes.append((value, self.abort_signal.triggered))
        super().__setattr__(name, value)


def _new_runner(runner_class, config, engine, end_cause):
    kwargs = {"end_cause": end_cause} if "end_cause" in inspect.signature(ServerRunner.__init__).parameters else {}
    return runner_class(config=config, job_id=JOB_ID, engine=engine, **kwargs)


class _Run:
    """One server run on an engine that records what the runner asks of it: no cell, no thread."""

    def __init__(self, workflows=1, runner_class=ServerRunner):
        self.end_cause = ProcessEndCause()
        self.probe = _Probe(self.end_cause)
        self.controllers = [Mock(name=f"controller-{i}") for i in range(workflows)]
        self.clients = [Client("site-1", "token-1"), Client("site-2", "token-2")]

        self.engine = Mock(spec=ServerEngine)
        context_manager = FLContextManager(engine=self.engine, identity_name="server", job_id=JOB_ID)
        self.engine.new_context.side_effect = context_manager.new_context
        self.engine.get_participating_clients.side_effect = lambda: {c.token: c for c in self.clients}
        self.engine.fire_event.side_effect = lambda event_type, fl_ctx: fire_event_to_components(
            event_type, [self.probe, self.runner], fl_ctx
        )

        config = ServerRunnerConfig(
            heartbeat_timeout=600,
            task_request_interval=0.1,
            workflows=[WorkFlow(f"wf-{i}", controller) for i, controller in enumerate(self.controllers)],
            task_data_filters={},
            task_result_filters={},
            handlers=[],
            components={},
        )
        self.runner = _new_runner(runner_class, config, self.engine, self.end_cause)
        self.probe.runner = self.runner

    def on(self, event_type, reaction):
        self.probe.reactions[event_type] = reaction

    def execute(self):
        """Runs to the end, as the run thread does.

        Returns: what escaped from the run, if anything
        """
        try:
            self.runner.run()
        except BaseException as e:
            return e
        return None

    def events(self):
        return [seen.event for seen in self.probe.seen]

    def seen(self, event_type):
        (seen,) = [seen for seen in self.probe.seen if seen.event == event_type]
        return seen

    def cause(self):
        return self.end_cause.outcome, self.end_cause.reason

    def aux_topics(self):
        return [call.kwargs["topic"] for call in self.engine.send_aux_request.call_args_list]

    def panic(self, reason):
        return lambda fl_ctx: self.probe.system_panic(reason, fl_ctx)

    def post_fed_event(self, event_type, origin):
        """Delivers a federation event the way the fed event runner posts it; without origin if that is None."""
        event = Shareable()
        if origin is not None:
            event.set_header(FedEventHeader.ORIGIN, origin)
        event.set_header(FedEventHeader.EVENT_TYPE, event_type)
        with self.engine.new_context() as fl_ctx:
            fl_ctx.set_prop(FLContextKey.EVENT_DATA, event, private=True, sticky=False)
            fl_ctx.set_prop(FLContextKey.EVENT_SCOPE, EventScope.FEDERATION, private=True, sticky=False)
            self.engine.fire_event(event_type, fl_ctx)

    def request_task(self):
        with self.engine.new_context() as fl_ctx:
            task_name, _, _ = self.runner.process_task_request(self.clients[0], fl_ctx)
        return task_name


@pytest.fixture(autouse=True)
def reliable_message(monkeypatch):
    """ReliableMessage and DownloadService keep process-wide state: the runner gets stand-ins for both.

    Returns: the stand-in for ReliableMessage
    """
    stand_in = Mock(spec=ReliableMessage)
    monkeypatch.setattr(subject, "ReliableMessage", stand_in)
    monkeypatch.setattr(subject, "DownloadService", Mock(spec=DownloadService))
    return stand_in


@pytest.mark.parametrize("failure", ["hierarchy", "reliable_message"])
def test_start_failure_reports_failure_and_runs_end_sequence(failure, reliable_message):
    run = _Run()
    if failure == "hierarchy":
        child_without_parent = Client("site-1a", "token-1a")
        child_without_parent.set_fqsn("site-1.site-1a")
        run.clients = [child_without_parent, Client("site-2", "token-2")]
    else:
        reliable_message.enable.side_effect = ValueError("max_workers must be greater than 0")

    escaped = run.execute()

    assert run.aux_topics() == [ReservedTopic.END_RUN]
    assert run.cause() == (EndOutcome.EXECUTION_EXCEPTION, EndReason.RUNNER_FAILED)
    assert "ValueError" in run.end_cause.detail
    assert run.controllers[0].mock_calls == []
    if failure == "hierarchy":
        assert run.events() == [
            EventType.START_RUN,
            EventType.ABOUT_TO_END_RUN,
            EventType.CHECK_END_RUN_READINESS,
            EventType.END_RUN,
        ]
        assert all(run.seen(event).failure_flag for event in END_EVENTS)
    else:
        assert run.events() == []
    assert run.runner.status == "done"
    reliable_message.shutdown.assert_called_once_with()
    assert escaped is None


def test_run_stopped_before_it_starts_runs_nothing_and_ends_the_clients(reliable_message):
    run = _Run()
    run.end_cause.set(EndOutcome.ABORTED, EndReason.STOP_REQUESTED, "aborted by admin")
    run.runner.abort(run.engine.new_context())

    assert run.execute() is None

    assert run.events() == []
    reliable_message.enable.assert_not_called()
    assert run.controllers[0].mock_calls == []
    assert run.aux_topics() == [ReservedTopic.END_RUN]
    assert run.cause() == (EndOutcome.ABORTED, EndReason.STOP_REQUESTED)
    assert run.request_task() == SpecialTaskName.END_RUN


def test_system_exit_in_workflow_is_a_failure():
    run = _Run()
    controller = run.controllers[0]
    controller.control_flow.side_effect = SystemExit(3)

    escaped = run.execute()

    assert run.cause() == (EndOutcome.EXECUTION_EXCEPTION, EndReason.RUNNER_FAILED)
    assert "SystemExit" in run.end_cause.detail
    controller.stop_controller.assert_called_once()
    controller.communicator.finalize_run.assert_called_once()
    assert run.aux_topics() == [ReservedTopic.END_RUN]
    assert all(run.seen(event).failure_flag for event in END_EVENTS)
    assert run.runner.status == "done"
    assert escaped is None


def test_panic_in_start_run_starts_no_workflow():
    run = _Run()
    run.on(EventType.START_RUN, run.panic("cannot find model component 'net'"))

    assert run.execute() is None

    assert EventType.START_WORKFLOW not in run.events()
    assert run.controllers[0].mock_calls == []
    assert "started" not in [seen.status for seen in run.probe.seen]
    assert run.request_task() == SpecialTaskName.END_RUN
    assert run.cause() == (EndOutcome.EXECUTION_EXCEPTION, EndReason.FATAL_SYSTEM_ERROR)
    assert run.end_cause.detail == "cannot find model component 'net'"
    assert run.events()[-1] == EventType.END_RUN
    assert run.aux_topics() == [ReservedTopic.END_RUN]


def test_abort_triggers_signal_before_status():
    run = _Run(runner_class=_StatusWatchingRunner)

    run.runner.abort(run.engine.new_context())

    assert run.runner.status_changes == [("init", False), ("done", True)]


def test_stop_after_workflows_returned_keeps_completed():
    run = _Run()
    accepted = []

    def stop(fl_ctx):
        accepted.append(run.end_cause.set(EndOutcome.ABORTED, EndReason.STOP_REQUESTED, "aborted by admin"))
        run.runner.abort()

    run.on(EventType.END_RUN, stop)

    assert run.execute() is None

    assert run.seen(EventType.ABOUT_TO_END_RUN).outcome == EndOutcome.COMPLETED
    assert accepted == [False]
    assert run.runner.abort_signal.triggered
    assert run.cause() == COMPLETED
    assert not run.end_cause.failed


def test_panic_during_end_sequence_keeps_completed_and_records_late_error():
    run = _Run()
    run.on(EventType.ABOUT_TO_END_RUN, run.panic("cannot save the final model"))
    run.on(EventType.END_RUN, run.panic("cannot close the report"))

    assert run.execute() is None

    run.controllers[0].control_flow.assert_called_once()
    assert run.cause() == COMPLETED
    assert run.end_cause.late_error == f"{EndReason.FATAL_SYSTEM_ERROR}: cannot save the final model"
    assert run.end_cause.failed
    assert run.seen(EventType.END_RUN).failure_flag


def test_late_fatal_fed_event_keeps_completed():
    run = _Run()
    run.on(EventType.ABOUT_TO_END_RUN, lambda fl_ctx: run.post_fed_event(EventType.FATAL_SYSTEM_ERROR, "site-1"))

    assert run.execute() is None

    assert run.cause() == COMPLETED
    assert run.end_cause.late_error == f"{EndReason.FATAL_SYSTEM_ERROR}: fatal system error reported by site-1"
    assert run.end_cause.failed


def test_controller_triggered_abort_signal_without_panic_is_completed():
    run = _Run(workflows=2)
    first, second = run.controllers
    first.control_flow.side_effect = lambda abort_signal, fl_ctx: abort_signal.trigger(True)

    assert run.execute() is None

    first.stop_controller.assert_called_once()
    assert second.mock_calls == []
    assert run.cause() == COMPLETED
    assert not run.end_cause.failed
    assert not any(seen.failure_flag for seen in run.probe.seen)
    assert run.events()[-1] == EventType.END_RUN


def test_fed_event_panic_detail_names_origin():
    run = _Run()
    run.controllers[0].control_flow.side_effect = lambda abort_signal, fl_ctx: run.post_fed_event(
        EventType.FATAL_SYSTEM_ERROR, "site-1"
    )

    assert run.execute() is None

    assert run.cause() == (EndOutcome.EXECUTION_EXCEPTION, EndReason.FATAL_SYSTEM_ERROR)
    assert run.end_cause.detail == "fatal system error reported by site-1"
    assert run.runner.abort_signal.triggered
    assert run.seen(EventType.END_RUN).failure_flag


@pytest.mark.parametrize("origin", ["server", None], ids=["fired_by_the_server", "origin_not_stamped"])
def test_fed_event_panic_detail_names_no_origin_but_another_site(origin):
    run = _Run()
    run.controllers[0].control_flow.side_effect = lambda abort_signal, fl_ctx: run.post_fed_event(
        EventType.FATAL_SYSTEM_ERROR, origin
    )

    assert run.execute() is None

    assert run.cause() == (EndOutcome.EXECUTION_EXCEPTION, EndReason.FATAL_SYSTEM_ERROR)
    assert run.end_cause.detail == "fatal system error"
