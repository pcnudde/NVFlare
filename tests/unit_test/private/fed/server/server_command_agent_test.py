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
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from nvflare.apis.client import Client
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey, MachineStatus, ReservedKey, ServerCommandKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.fuel.f3.cellnet.core_cell import ReturnCode
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, MessagePropKey
from nvflare.fuel.f3.message import Message as CellMessage
from nvflare.private.defs import CellMessageHeaderKeys
from nvflare.private.fed.server.fed_server import FederatedServer
from nvflare.private.fed.server.job_roster import JobRoster, SiteStatus
from nvflare.private.fed.server.server_command_agent import ServerCommandAgent
from nvflare.private.fed.server.server_commands import ServerCommands
from nvflare.private.fed.server.server_engine_internal_spec import EngineInfo
from nvflare.private.fed.server.server_runner import ServerRunner
from nvflare.private.fed.simulator.simulator_server import SimulatorServer
from nvflare.private.fed.utils.end_cause import EndOutcome, EndReason, ProcessEndCause
from tests.timing_utils import WAIT_TIMEOUT, ManualClock, ThreadGroup, wait_for

RECONNECTED = EventType.CLIENT_RECONNECTED


def _parent_request(topic, data=None):
    request = CellMessage(
        {MessageHeaderKey.TOPIC: topic, MessageHeaderKey.ORIGIN: "server"}, Shareable() if data is None else data
    )
    request.set_prop(MessagePropKey.ENDPOINT, SimpleNamespace(name="server"))
    return request


def _server_job_engine():
    """The engine of a server job process that has its cell and no run yet.

    The server has the real stop entry and end cause. Until ``_publish_runner`` the engine hands out bare
    contexts, as it does while it has no run manager.
    """
    server = object.__new__(FederatedServer)
    server.end_cause = ProcessEndCause()
    server.server_runner = None
    engine = MagicMock()
    engine.server = server
    engine.run_manager = None
    engine.engine_info = EngineInfo()
    engine.new_context.side_effect = FLContext
    return engine


def _publish_runner(engine):
    """Gives the server job its runner, as the start of the run does."""
    runner = ServerRunner(config=MagicMock(), job_id="job-1", engine=engine, end_cause=engine.server.end_cause)
    engine.server.server_runner = runner
    engine.engine_info.status = MachineStatus.STARTED

    def new_context():
        fl_ctx = FLContext()
        fl_ctx.put(ReservedKey.ENGINE, engine, private=True, sticky=False)
        fl_ctx.put(FLContextKey.RUNNER, runner, private=True, sticky=False)
        return fl_ctx

    engine.new_context.side_effect = new_context
    return runner


class TestAuxCommunicateAuthCheck:
    """Verify that aux_communicate returns early when authentication fails."""

    def test_dispatch_not_called_on_auth_failure(self):
        mock_engine = MagicMock()
        mock_fl_ctx = MagicMock()
        mock_engine.new_context.return_value.__enter__ = MagicMock(return_value=mock_fl_ctx)
        mock_engine.new_context.return_value.__exit__ = MagicMock(return_value=False)
        mock_fl_ctx.get_engine.return_value = mock_engine

        # authentication_check returns an error string
        mock_engine.server.authentication_check.return_value = "auth_failed"

        agent = ServerCommandAgent(engine=mock_engine, cell=MagicMock())

        request = CellMessage()
        request.payload = {"test": "data"}
        request.set_header(MessageHeaderKey.TOPIC, "test_topic")
        result = agent.aux_communicate(request)

        mock_engine.server.authentication_check.assert_called_once_with(request)
        assert not mock_engine.dispatch.called, "engine.dispatch should NOT be called when authentication fails"
        assert result is not None, "aux_communicate should return an error reply, not None"
        assert result.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.AUTHENTICATION_ERROR


def test_aux_communicate_binds_authenticated_sender_for_job_log_streams():
    engine = MagicMock()
    fl_ctx = FLContext()
    fl_ctx.put(ReservedKey.ENGINE, engine, private=True, sticky=False)
    engine.new_context.return_value.__enter__.return_value = fl_ctx
    engine.server.authentication_check.return_value = None
    engine.dispatch.return_value = Shareable()
    request = CellMessage(
        {MessageHeaderKey.TOPIC: "log_stream", CellMessageHeaderKeys.CLIENT_NAME: "site-1"}, Shareable()
    )

    with patch("nvflare.private.fed.server.server_command_agent.gen_new_peer_ctx", return_value=FLContext()):
        result = ServerCommandAgent(engine=engine, cell=MagicMock()).aux_communicate(request)

    assert result.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
    assert fl_ctx.get_prop(FLContextKey.CLIENT_NAME) == "site-1"
    engine.dispatch.assert_called_once_with(topic="log_stream", request=request.payload, fl_ctx=fl_ctx)


def _roster_with_both_sites_lost_by_silence():
    """A job roster whose two sites are suspected and were silent for the grace period: a request revives its sender."""
    clock = ManualClock()
    reconnected = []
    roster = JobRoster(
        "job-1",
        [Client("site-1", "token-1"), Client("site-2", "token-2")],
        grace=60.0,
        on_violation=lambda text: None,
        fire_event=lambda event_type, site: reconnected.append(site) if event_type == RECONNECTED else None,
        clock=clock.monotonic,
    )
    for site in ("site-1", "site-2"):
        roster.report_suspect(site, "missing job on client")
    clock.advance(60.0)
    roster.poll()
    assert [roster.status(site) for site in ("site-1", "site-2")] == [SiteStatus.LOST, SiteStatus.LOST]
    return roster, reconnected


def _request_that_claims_to_be(claimed_site, headers):
    """A request whose sender states the identity of another site about itself."""
    data = Shareable()
    data.set_peer_props({ReservedKey.IDENTITY_NAME: claimed_site, ReservedKey.RUN_NUM: "job-1"})
    return CellMessage(headers, data)


@pytest.mark.parametrize("request_kind", ["get_task", "submit_update", "aux"])
def test_liveness_identity_is_the_authenticated_sender(request_kind, monkeypatch):
    """A site cannot keep another site of the job alive: what counts is who sent the request, not who it says it is."""
    roster, reconnected = _roster_with_both_sites_lost_by_silence()
    engine = MagicMock()
    engine.job_roster = roster
    engine.server.authentication_check.return_value = None
    engine.server.client_manager.clients = {"token-2": Client("site-2", "token-2")}
    fl_ctx = FLContext()
    fl_ctx.put(ReservedKey.ENGINE, engine, private=True, sticky=False)
    engine.new_context.return_value.__enter__.return_value = fl_ctx
    engine.dispatch.return_value = Shareable()
    command = MagicMock()
    command.process.return_value = Shareable()
    monkeypatch.setattr(ServerCommands, "get_command", lambda name: command)
    agent = ServerCommandAgent(engine=engine, cell=MagicMock())

    if request_kind == "aux":
        request = _request_that_claims_to_be(
            "site-1", {MessageHeaderKey.TOPIC: "__job_heartbeat__", CellMessageHeaderKeys.CLIENT_NAME: "site-2"}
        )
        reply = agent.aux_communicate(request)
    else:
        request = _request_that_claims_to_be(
            "site-1", {MessageHeaderKey.TOPIC: request_kind, CellMessageHeaderKeys.TOKEN: "token-2"}
        )
        reply = agent.execute_command(request)
    roster.poll()

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
    assert [roster.status(site) for site in ("site-1", "site-2")] == [SiteStatus.LOST, SiteStatus.SUSPECT]
    assert reconnected == ["site-2"]


@pytest.mark.parametrize("request_kind", ["get_task", "aux"])
def test_request_that_fails_authentication_is_no_sign_of_life(request_kind):
    roster, reconnected = _roster_with_both_sites_lost_by_silence()
    engine = MagicMock()
    engine.job_roster = roster
    engine.server.authentication_check.return_value = "Request from unknown client SSID"
    engine.server.client_manager.clients = {"token-2": Client("site-2", "token-2")}
    agent = ServerCommandAgent(engine=engine, cell=MagicMock())
    headers = {CellMessageHeaderKeys.TOKEN: "token-2", CellMessageHeaderKeys.CLIENT_NAME: "site-2"}

    if request_kind == "aux":
        reply = agent.aux_communicate(
            CellMessage({MessageHeaderKey.TOPIC: "__job_heartbeat__", **headers}, Shareable())
        )
    else:
        reply = agent.execute_command(CellMessage({MessageHeaderKey.TOPIC: "get_task", **headers}, Shareable()))
    roster.poll()

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.AUTHENTICATION_ERROR
    assert [roster.status(site) for site in ("site-1", "site-2")] == [SiteStatus.LOST, SiteStatus.LOST]
    assert reconnected == []


def test_simulator_server_job_serves_aux_request_without_session_id():
    engine = MagicMock()
    engine.server = object.__new__(SimulatorServer)
    fl_ctx = FLContext()
    fl_ctx.put(ReservedKey.ENGINE, engine, private=True, sticky=False)
    engine.new_context.return_value.__enter__.return_value = fl_ctx
    engine.dispatch.return_value = Shareable()
    request = CellMessage({MessageHeaderKey.TOPIC: "test_topic"}, Shareable())

    result = ServerCommandAgent(engine=engine, cell=MagicMock()).aux_communicate(request)

    assert result.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
    engine.dispatch.assert_called_once_with(topic="test_topic", request=request.payload, fl_ctx=fl_ctx)


def test_stopped_server_command_agent_rejects_requests_without_engine_access():
    engine = MagicMock()
    agent = ServerCommandAgent(engine=engine, cell=MagicMock())
    agent.shutdown()
    request = CellMessage()

    execute_reply = agent.execute_command(request)
    aux_reply = agent.aux_communicate(request)

    assert execute_reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.SERVICE_UNAVAILABLE
    assert aux_reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.SERVICE_UNAVAILABLE
    engine.new_context.assert_not_called()


@pytest.mark.parametrize("topic", ["abort", "show_stats"])
@pytest.mark.parametrize(
    "origin,peer",
    [
        ("site-1.attacker", "server"),  # authenticated client traffic relayed by the server
        ("server", "site-1.attacker"),  # claimed server origin on a direct client connection
        ("server", None),
    ],
)
def test_control_commands_require_parent_origin_and_transport_peer(monkeypatch, origin, peer, topic):
    engine = MagicMock()
    command = MagicMock()
    monkeypatch.setattr(ServerCommands, "get_command", lambda name: command)
    request = CellMessage({MessageHeaderKey.TOPIC: topic, MessageHeaderKey.ORIGIN: origin}, Shareable())
    # A wire header with a property key is not receiver-owned transport provenance.
    request.set_header(MessagePropKey.ENDPOINT, SimpleNamespace(name="server"))
    if peer is not None:
        request.set_prop(MessagePropKey.ENDPOINT, SimpleNamespace(name=peer))

    reply = ServerCommandAgent(engine, MagicMock()).execute_command(request)

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.AUTHENTICATION_ERROR
    command.process.assert_not_called()
    engine.server.stop_run.assert_not_called()
    engine.new_context.assert_not_called()


@pytest.mark.parametrize(
    "reason,recorded_detail",
    [("aborted by admin", "aborted by admin"), (None, "abort requested by the server")],
)
def test_abort_before_runner_is_recorded(reason, recorded_detail):
    engine = _server_job_engine()
    data = Shareable()
    if reason is not None:
        data.set_header(ServerCommandKey.REASON, reason)

    reply = ServerCommandAgent(engine, MagicMock()).execute_command(_parent_request("abort", data))

    cause = engine.server.end_cause
    assert (cause.outcome, cause.reason, cause.detail) == (
        EndOutcome.ABORTED,
        EndReason.STOP_REQUESTED,
        recorded_detail,
    )
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
    assert reply.payload == {"outcome": EndOutcome.ABORTED, "reason": EndReason.STOP_REQUESTED}
    # No run manager yet: nothing of the abort may depend on a context of the run.
    engine.new_context.assert_not_called()


def test_abort_replies_while_workflow_is_blocked():
    engine = _server_job_engine()
    runner = _publish_runner(engine)
    workflow_entered = threading.Event()
    release_workflow = threading.Event()

    def run_thread():
        # A workflow that does not look at the abort signal keeps the run thread.
        workflow_entered.set()
        release_workflow.wait()
        engine.engine_info.status = MachineStatus.STOPPED

    agent = ServerCommandAgent(engine, MagicMock())
    replies = []
    with ThreadGroup(release_workflow) as threads:
        threads.start(run_thread)
        assert workflow_entered.wait(WAIT_TIMEOUT), "the workflow did not start"

        threads.start(lambda: replies.append(agent.execute_command(_parent_request("abort"))))
        wait_for(lambda: replies, message="the abort was not answered while the workflow was blocked")

        assert not release_workflow.is_set()
        assert engine.engine_info.status == MachineStatus.STARTED
        assert runner.abort_signal.triggered

    assert replies[0].get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
    assert replies[0].payload == {"outcome": EndOutcome.ABORTED, "reason": EndReason.STOP_REQUESTED}


def test_abort_after_the_run_ended_reports_the_kept_outcome():
    engine = _server_job_engine()
    runner = _publish_runner(engine)
    engine.server.end_cause.set(EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE)

    reply = ServerCommandAgent(engine, MagicMock()).execute_command(_parent_request("abort"))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
    assert reply.payload == {"outcome": EndOutcome.COMPLETED, "reason": EndReason.WORKFLOWS_DONE}
    # The end sequence of the completed run is cut short: the parent wants the process gone.
    assert runner.abort_signal.triggered


def test_parent_can_issue_status_command(monkeypatch):
    command = MagicMock()
    command.process.return_value = Shareable({"result": "parent command processed"})
    monkeypatch.setattr(ServerCommands, "get_command", lambda name: command)
    request = CellMessage({MessageHeaderKey.TOPIC: "show_stats", MessageHeaderKey.ORIGIN: "server"}, Shareable())
    request.set_prop(MessagePropKey.ENDPOINT, SimpleNamespace(name="server"))

    reply = ServerCommandAgent(MagicMock(), MagicMock()).execute_command(request)

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
    assert reply.payload["result"] == "parent command processed"


def test_server_job_handles_only_sent_commands():
    # "abort" is not in this list: the agent answers it itself, before there is a run.
    assert {command.get_command_name() for command in ServerCommands.commands} == {
        "get_run_info",
        "show_stats",
        "get_errors",
        "reset_errors",
        "configure_job_log",
        "app_command",
        "handle_dead_job",
        "get_task",
        "submit_update",
    }

    for topic in ("server_state", "shutdown", "heartbeat"):
        server = SimpleNamespace()
        engine = MagicMock()
        engine.server = server
        engine.new_context.return_value.__enter__.return_value.get_engine.return_value = engine
        request = CellMessage({MessageHeaderKey.TOPIC: topic, MessageHeaderKey.ORIGIN: "server"}, Shareable())
        request.set_prop(MessagePropKey.ENDPOINT, SimpleNamespace(name="server"))

        reply = ServerCommandAgent(engine, MagicMock()).execute_command(request)

        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.INVALID_REQUEST, topic
        engine.new_context.assert_not_called()
        assert vars(server) == {}, topic
