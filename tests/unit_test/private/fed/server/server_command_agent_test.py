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
from nvflare.private.defs import CellMessageHeaderKeys, SpecialTaskName
from nvflare.private.fed.server.fed_server import FederatedServer
from nvflare.private.fed.server.job_roster import JobRoster, Liveness, RosterKey, RosterReason, SiteStatus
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


JOB_SITES = ("site-1", "site-2", "site-3")
SITE_WITHOUT_TOKEN = "site-3"


def _stated(state, reason):
    return {RosterKey.STATE: state, RosterKey.REASON: reason, RosterKey.DETAIL: ""}


def _roster_with_every_site_lost_by_silence(lost_for_good=()):
    """The roster of job-1 whose sites are suspected and were silent for the grace period: a request revives its sender.

    Each site holds the token that the parent stated for it; it stated none for site-3. The parent states the
    sites of ``lost_for_good`` as lost: nothing brings those back.
    """
    clock = ManualClock()
    reconnected = []
    clients = [Client(site, "" if site == SITE_WITHOUT_TOKEN else f"token-of-{site}") for site in JOB_SITES]
    roster = JobRoster(
        "job-1",
        clients,
        grace=60.0,
        on_violation=lambda text: None,
        fire_event=lambda event_type, site: reconnected.append(site) if event_type == RECONNECTED else None,
        clock=clock.monotonic,
    )
    roster.apply_update(
        {
            RosterKey.VERSION: 0,
            RosterKey.MIN_SITES: None,
            RosterKey.REQUIRED_SITES: [],
            RosterKey.SITES: {
                site: (
                    _stated(Liveness.LOST, RosterReason.CJ_ENDED)
                    if site in lost_for_good
                    else _stated(Liveness.SUSPECT, RosterReason.JOB_NOT_LISTED)
                )
                for site in JOB_SITES
            },
        }
    )
    clock.advance(60.0)
    roster.poll()
    assert _statuses(roster) == [SiteStatus.LOST] * 3
    return roster, reconnected


def _statuses(roster):
    return [roster.status(site) for site in JOB_SITES]


def _server_job_with(roster, monkeypatch=None):
    """The command agent of the server job of job-1, with that roster, in front of stand-ins for what it serves.

    Returns: (agent, engine, the command that handles every server command topic, the context of a request)
    """
    engine = MagicMock()
    engine.job_roster = roster
    engine.server.authentication_check.return_value = None
    fl_ctx = FLContext()
    fl_ctx.put(ReservedKey.ENGINE, engine, private=True, sticky=False)
    engine.new_context.return_value.__enter__.return_value = fl_ctx
    engine.dispatch.return_value = Shareable()
    command = MagicMock()
    command.process.return_value = Shareable()
    if monkeypatch is not None:
        monkeypatch.setattr(ServerCommands, "get_command", lambda name: command)
    return ServerCommandAgent(engine=engine, cell=MagicMock()), engine, command, fl_ctx


def _job_cell_request(topic, origin, token=None, claimed_site=None, **headers):
    """A request as the job cell of the server job receives it.

    Args:
        topic: the topic
        origin: the FQCN of the cell that sent it
        token: the session token that the sender shows
        claimed_site: the site that the sender says it is, in the peer context and in the client name header
    """
    headers = {MessageHeaderKey.TOPIC: topic, MessageHeaderKey.ORIGIN: origin, **headers}
    if token is not None:
        headers[CellMessageHeaderKeys.TOKEN] = token
    data = Shareable()
    if claimed_site is not None:
        headers[CellMessageHeaderKeys.CLIENT_NAME] = claimed_site
        data.set_peer_props({ReservedKey.IDENTITY_NAME: claimed_site, ReservedKey.RUN_NUM: "job-1"})
    return CellMessage(headers, data)


@pytest.mark.parametrize(
    "origin, name_header, bound_name",
    [
        pytest.param("site-1.job-1", "site-2", "site-1", id="job_cell_of_a_participant"),
        pytest.param("site-2", "site-2", "site-2", id="cell_that_is_no_job_cell_of_a_participant"),
    ],
)
def test_aux_communicate_binds_authenticated_sender_for_job_log_streams(origin, name_header, bound_name):
    """The sender is the participant whose job cell the request comes from; for any other cell, the name it carries."""
    roster, _ = _roster_with_every_site_lost_by_silence()
    agent, engine, _, fl_ctx = _server_job_with(roster)
    request = _job_cell_request("log_stream", origin, **{CellMessageHeaderKeys.CLIENT_NAME: name_header})

    with patch("nvflare.private.fed.server.server_command_agent.gen_new_peer_ctx", return_value=FLContext()):
        result = agent.aux_communicate(request)

    assert result.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
    assert fl_ctx.get_prop(FLContextKey.CLIENT_NAME) == bound_name
    engine.dispatch.assert_called_once_with(topic="log_stream", request=request.payload, fl_ctx=fl_ctx)


@pytest.mark.parametrize("request_kind", ["get_task", "submit_update", "aux"])
def test_liveness_identity_is_the_message_origin(request_kind, monkeypatch):
    """A site cannot keep another site of the job alive: what counts is where the request comes from, not who it says it is."""
    roster, reconnected = _roster_with_every_site_lost_by_silence()
    agent, _, command, fl_ctx = _server_job_with(roster, monkeypatch)

    if request_kind == "aux":
        reply = agent.aux_communicate(_job_cell_request("__job_heartbeat__", "site-2.job-1", claimed_site="site-1"))
    else:
        request = _job_cell_request(request_kind, "site-2.job-1", "token-of-site-2", claimed_site="site-1")
        reply = agent.execute_command(request)
    roster.poll()

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
    assert _statuses(roster) == [SiteStatus.LOST, SiteStatus.SUSPECT, SiteStatus.LOST]
    assert reconnected == ["site-2"]
    site_2 = roster.client_of_origin("site-2.job-1")
    if request_kind == "aux":
        assert fl_ctx.get_prop(FLContextKey.CLIENT_NAME) == "site-2"
    else:
        assert command.process.call_args.kwargs["data"].get_header(ServerCommandKey.FL_CLIENT) is site_2


@pytest.mark.parametrize("topic", ["get_task", "submit_update"])
@pytest.mark.parametrize(
    "origin, token, served_site",
    [
        pytest.param("site-1.job-1", "token-of-site-1", "site-1", id="ok"),
        pytest.param("site-1.job-1", "token-of-a-later-session", None, id="wrong_token"),
        pytest.param("site-1.job-1", None, None, id="no_token"),
        pytest.param("site-1.job-1", "token-of-site-2", None, id="other_site_token"),
        pytest.param("site-9.job-1", "token-of-site-1", None, id="unknown_origin"),
        pytest.param("site-1.job-2", "token-of-site-1", None, id="origin_of_another_job"),
        pytest.param("site-1", "token-of-site-1", None, id="origin_is_no_job_cell"),
        pytest.param(None, "token-of-site-1", None, id="no_origin"),
        pytest.param("site-1.job-1", 7, None, id="token_is_no_text"),
        pytest.param("site-3.job-1", "", None, id="site_without_token"),
    ],
)
def test_job_cell_request_needs_origin_and_start_token(topic, origin, token, served_site, monkeypatch):
    """A task request or a result is served for the job cell of a participant that shows the token the parent stated."""
    roster, reconnected = _roster_with_every_site_lost_by_silence()
    agent, engine, command, _ = _server_job_with(roster, monkeypatch)

    reply = agent.execute_command(_job_cell_request(topic, origin, token))
    roster.poll()

    if served_site:
        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
        (served,) = command.process.call_args_list
        assert served.kwargs["data"].get_header(ServerCommandKey.FL_CLIENT) is roster.client_of_origin(origin)
        assert reconnected == [served_site]
    else:
        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.AUTHENTICATION_ERROR
        assert reply.get_header(MessageHeaderKey.ERROR) == "Request from client: missing client token"
        command.process.assert_not_called()
        engine.new_context.assert_not_called()
        # A request that is not served is no sign of life of any site.
        assert _statuses(roster) == [SiteStatus.LOST] * 3
        assert reconnected == []


def test_lost_site_is_not_served(monkeypatch):
    """The job process of a site that the parent states as lost is told to end its run, and its results are refused."""
    roster, reconnected = _roster_with_every_site_lost_by_silence(lost_for_good=["site-1"])
    agent, _, command, _ = _server_job_with(roster, monkeypatch)

    task = agent.execute_command(_job_cell_request("get_task", "site-1.job-1", "token-of-site-1"))
    result = agent.execute_command(_job_cell_request("submit_update", "site-1.job-1", "token-of-site-1"))
    roster.poll()

    assert task.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
    assert task.payload.get_header(ServerCommandKey.TASK_NAME) == SpecialTaskName.END_RUN
    assert task.payload.get_header(FLContextKey.TASK_ID) == ""
    # The site reads the answer as it reads any task.
    assert task.payload.get_peer_context() is not None
    assert result.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.AUTHENTICATION_ERROR
    assert result.get_header(MessageHeaderKey.ERROR) == "site site-1 is no longer part of this job"
    command.process.assert_not_called()
    # A request that is refused is no sign of life.
    assert (roster.status("site-1"), roster.serves("site-1"), reconnected) == (SiteStatus.LOST, False, [])

    # A site that is lost only because it was silent is served, and it is back with its request.
    served = agent.execute_command(_job_cell_request("get_task", "site-2.job-1", "token-of-site-2"))
    roster.poll()

    assert served.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
    (processed,) = command.process.call_args_list
    assert processed.kwargs["data"].get_header(ServerCommandKey.FL_CLIENT) is roster.client_of_origin("site-2.job-1")
    assert (roster.status("site-2"), reconnected) == (SiteStatus.SUSPECT, ["site-2"])


@pytest.mark.parametrize("topic", ["get_task", "submit_update"])
def test_lost_site_that_does_not_show_its_token_learns_nothing(topic, monkeypatch):
    roster, _ = _roster_with_every_site_lost_by_silence(lost_for_good=["site-1"])
    agent, engine, command, _ = _server_job_with(roster, monkeypatch)

    reply = agent.execute_command(_job_cell_request(topic, "site-1.job-1", "token-of-a-later-session"))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.AUTHENTICATION_ERROR
    assert reply.get_header(MessageHeaderKey.ERROR) == "Request from client: missing client token"
    command.process.assert_not_called()
    engine.new_context.assert_not_called()


def test_aux_request_of_a_lost_site_is_not_refused():
    roster, reconnected = _roster_with_every_site_lost_by_silence(lost_for_good=["site-1"])
    agent, engine, _, fl_ctx = _server_job_with(roster)
    request = _job_cell_request("__job_heartbeat__", "site-1.job-1")

    with patch("nvflare.private.fed.server.server_command_agent.gen_new_peer_ctx", return_value=FLContext()):
        reply = agent.aux_communicate(request)
    roster.poll()

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
    engine.dispatch.assert_called_once_with(topic="__job_heartbeat__", request=request.payload, fl_ctx=fl_ctx)
    assert (roster.status("site-1"), reconnected) == (SiteStatus.LOST, [])


@pytest.mark.parametrize("token", [None, "token-of-a-later-session", "token-of-site-2"])
def test_aux_topics_are_not_token_checked(token):
    roster, reconnected = _roster_with_every_site_lost_by_silence()
    agent, engine, _, fl_ctx = _server_job_with(roster)
    request = _job_cell_request("__job_heartbeat__", "site-1.job-1", token)

    with patch("nvflare.private.fed.server.server_command_agent.gen_new_peer_ctx", return_value=FLContext()):
        reply = agent.aux_communicate(request)
    roster.poll()

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
    engine.dispatch.assert_called_once_with(topic="__job_heartbeat__", request=request.payload, fl_ctx=fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.CLIENT_NAME) == "site-1"
    assert reconnected == ["site-1"]


@pytest.mark.parametrize("request_kind", ["get_task", "aux"])
def test_request_that_fails_authentication_is_no_sign_of_life(request_kind, monkeypatch):
    roster, reconnected = _roster_with_every_site_lost_by_silence()
    agent, engine, command, _ = _server_job_with(roster, monkeypatch)
    engine.server.authentication_check.return_value = "Request from unknown client SSID"

    if request_kind == "aux":
        reply = agent.aux_communicate(_job_cell_request("__job_heartbeat__", "site-2.job-1", "token-of-site-2"))
    else:
        reply = agent.execute_command(_job_cell_request("get_task", "site-2.job-1", "token-of-site-2"))
    roster.poll()

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.AUTHENTICATION_ERROR
    assert reply.get_header(MessageHeaderKey.ERROR) == "Request from unknown client SSID"
    command.process.assert_not_called()
    engine.dispatch.assert_not_called()
    assert _statuses(roster) == [SiteStatus.LOST] * 3
    assert reconnected == []


def test_simulator_server_job_serves_aux_request_without_session_id():
    engine = MagicMock()
    engine.job_roster = None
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
