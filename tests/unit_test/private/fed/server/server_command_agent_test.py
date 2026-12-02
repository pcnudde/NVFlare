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

from nvflare.apis.fl_constant import FLContextKey, MachineStatus, ReservedKey, ServerCommandKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.fuel.f3.cellnet.core_cell import ReturnCode
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, MessagePropKey
from nvflare.fuel.f3.message import Message as CellMessage
from nvflare.private.defs import CellMessageHeaderKeys
from nvflare.private.fed.server.fed_server import FederatedServer
from nvflare.private.fed.server.server_command_agent import ServerCommandAgent
from nvflare.private.fed.server.server_commands import ServerCommands
from nvflare.private.fed.server.server_engine_internal_spec import EngineInfo
from nvflare.private.fed.server.server_runner import ServerRunner
from nvflare.private.fed.simulator.simulator_server import SimulatorServer
from nvflare.private.fed.utils.end_cause import EndOutcome, EndReason, ProcessEndCause
from tests.timing_utils import WAIT_TIMEOUT, ThreadGroup, wait_for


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
