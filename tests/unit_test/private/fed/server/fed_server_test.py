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

import logging
import threading
import time
from contextlib import nullcontext
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
from cryptography.hazmat.primitives import serialization

import nvflare
from nvflare.apis.client import Client, ClientDictKey, ClientPropKey
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import (
    AdminCommandNames,
    ConnPropKey,
    FLContextKey,
    MachineStatus,
    ReservedKey,
    SecureTrainConst,
    ServerCommandKey,
    ServerCommandNames,
)
from nvflare.apis.fl_context import FLContext, FLContextManager
from nvflare.apis.job_def import JobMetaKey, RunStatus
from nvflare.apis.shareable import Shareable
from nvflare.apis.utils.event import fire_event_to_components
from nvflare.app_opt.confidential_computing.cc_manager import CC_INFO, CC_NAMESPACE, CC_TOKEN, CCManager
from nvflare.fuel.common.excepts import ConfigError
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.fuel.f3.cellnet.defs import CellChannelTopic, MessageHeaderKey, MessagePropKey
from nvflare.fuel.f3.cellnet.defs import ReturnCode as F3ReturnCode
from nvflare.fuel.f3.cellnet.identity import ADMIN_LISTENER_KEY
from nvflare.fuel.f3.drivers.driver_params import DriverParams
from nvflare.fuel.f3.endpoint import Endpoint, EndpointState
from nvflare.fuel.utils.admin_name_utils import new_admin_client_name
from nvflare.lighter.utils import Identity, generate_cert, generate_keys, sign_content
from nvflare.private.defs import (
    CellChannel,
    CellMessageHeaderKeys,
    ClientEndReason,
    ClientRegMsgKey,
    ClientType,
    JobOutcomeMsgKey,
    JobProcessReplyKey,
    TrainingTopic,
    new_cell_message,
)
from nvflare.private.fed.authenticator import MISSING_CLIENT_FQCN
from nvflare.private.fed.resource_stats.coordinator import RESOURCE_REPORT_NOT_PROVIDED
from nvflare.private.fed.server import fed_server
from nvflare.private.fed.server.auth_registry import NonRegularAuthRegistry
from nvflare.private.fed.server.client_manager import ClientManager
from nvflare.private.fed.server.fed_server import DEFAULT_SERVICE_SESSION_ID, BaseServer, FederatedServer
from nvflare.private.fed.server.job_record import LifecycleConfig, StopSource
from nvflare.private.fed.server.job_roster import JobRoster, Liveness, RosterKey, RosterReason, SiteStatus
from nvflare.private.fed.server.server_command_agent import ServerCommandAgent
from nvflare.private.fed.server.server_commands import GetTaskCommand
from nvflare.private.fed.server.server_engine import ServerEngine
from nvflare.private.fed.server.server_json_config import ServerJsonConfigurator
from nvflare.private.fed.server.server_runner import ServerRunner
from nvflare.private.fed.utils.end_cause import EndOutcome, EndReason, ProcessEndCause
from nvflare.private.fed.utils.fed_utils import job_process_version_error
from tests.job_lifecycle_test_utils import RIG_WATCHDOG, RunnerRig
from tests.timing_utils import WAIT_TIMEOUT, ObservedLock, ThreadGroup, join_thread, wait_for


@pytest.fixture(scope="module")
def auth_identity():
    private_key, public_key = generate_keys()
    cert = generate_cert(Identity("server"), Identity("server"), private_key, public_key)
    return SimpleNamespace(cert=cert), private_key


@pytest.fixture
def auth_server(auth_identity):
    identity, private_key = auth_identity
    server = object.__new__(FederatedServer)
    server.logger = MagicMock()
    server.cell = SimpleNamespace(
        get_fqcn=lambda: "server",
        core_cell=SimpleNamespace(communicator=SimpleNamespace(local_endpoint=Endpoint("server"))),
    )
    server.client_manager = SimpleNamespace(clients={})
    server._get_id_asserter = lambda: identity
    return server, private_key


@pytest.mark.parametrize("client_name", ["site-1", "site-2"])
def test_registration_event_receives_client_name_from_request(client_name):
    server = object.__new__(FederatedServer)
    server.logger = MagicMock()
    server.engine = MagicMock()
    context = FLContext()
    server.engine.new_context.return_value = nullcontext(context)
    server.client_manager = MagicMock()
    server.client_manager.authenticate.return_value = None
    server._generate_reply = MagicMock(return_value="registration reply")

    def check_registration_event(event_type, fl_ctx):
        if event_type == EventType.CLIENT_REGISTER_RECEIVED:
            assert fl_ctx.get_prop_detail(FLContextKey.CLIENT_NAME) == {
                "value": client_name,
                "private": True,
                "sticky": False,
            }

    server.engine.fire_event.side_effect = check_registration_event
    request = new_cell_message(
        {CellMessageHeaderKeys.CLIENT_NAME: client_name, CellMessageHeaderKeys.CLIENT_TYPE: ClientType.REGULAR},
        Shareable(),
    )

    assert server.register_client(request) == "registration reply"
    server.engine.fire_event.assert_any_call(EventType.CLIENT_REGISTER_RECEIVED, fl_ctx=context)


@pytest.mark.parametrize("stage", ["verification", "issuance"])
@pytest.mark.parametrize("failure", [RuntimeError, TimeoutError])
def test_registration_rejects_unexpected_cc_exceptions(stage, failure, caplog):
    site = "cc-client"
    context = FLContext()
    context.set_prop(FLContextKey.SECURE_MODE, True)
    manager = CCManager([], [], cc_enabled_sites=[site])
    verifier = MagicMock()
    verifier.verify_for_site.return_value = True
    manager.cc_verifiers = {"test": verifier}
    issuer = MagicMock()
    manager.cc_issuers = {issuer: 3600}
    if stage == "verification":
        verifier.verify_for_site.side_effect = failure("sensitive-provider-detail")
    else:
        issuer.generate_with_retry.side_effect = failure("sensitive-provider-detail")

    server = object.__new__(FederatedServer)
    server.logger = logging.getLogger(__name__)
    server.engine = MagicMock()
    server.engine.new_context.return_value = nullcontext(context)
    server.engine.fire_event.side_effect = lambda event, fl_ctx: fire_event_to_components(event, [manager], fl_ctx)
    server.reg_lock = Lock()
    server.name_to_reg = {site: object()}
    server.client_manager = MagicMock()
    server.client_manager.authenticate.return_value = Client(site, "registration-token")
    server.sign_auth_token = MagicMock(return_value="signature")
    server.project_name = "test-project"
    server.admin_server = None
    server.ssid = "test-session"

    peer = FLContext()
    peer.set_prop(CC_INFO, {site: [{CC_NAMESPACE: "test", CC_TOKEN: "test-evidence"}]})
    payload = Shareable()
    payload.set_peer_context(peer)
    request = new_cell_message(
        {
            MessageHeaderKey.ORIGIN: site,
            CellMessageHeaderKeys.CLIENT_NAME: site,
            CellMessageHeaderKeys.CLIENT_TYPE: ClientType.REGULAR,
        },
        payload,
    )

    reply = server.register_client(request)

    verifier.verify_for_site.assert_called_once_with("test-evidence", site)
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
    server.client_manager.authenticate.assert_not_called()
    server.sign_auth_token.assert_not_called()
    if stage == "verification":
        issuer.generate_with_retry.assert_not_called()
        diagnostic = "CC verifier test"
    else:
        issuer.generate_with_retry.assert_called_once()
        diagnostic = "CC token generation"
    assert f"{diagnostic} raised {failure.__name__} for site {site}" in caplog.messages
    for sensitive in ("sensitive-provider-detail", "test-evidence"):
        assert sensitive not in caplog.text
        assert sensitive not in str(reply.headers)
        assert sensitive not in str(reply.payload)


@pytest.fixture
def parent_command_server():
    server = FederatedServer.__new__(FederatedServer)
    server.logger = MagicMock()
    client = Client("site-1", "test-token")
    server.client_manager = SimpleNamespace(clients={client.token: client})
    server.engine = MagicMock()
    return server


def _parent_command(
    origin,
    peer,
    command=ServerCommandNames.GET_CLIENTS,
    job_id="job-a",
    payload=None,
    version=None,
    token="test-token",
):
    headers = {
        MessageHeaderKey.ORIGIN: origin,
        MessageHeaderKey.TOPIC: command,
        CellMessageHeaderKeys.JOB_ID: job_id,
        CellMessageHeaderKeys.CLIENT_NAME: "site-1",
        CellMessageHeaderKeys.TOKEN: token,
    }
    if version is not None:
        headers[CellMessageHeaderKeys.NVFLARE_VERSION] = version
    request = new_cell_message(headers, payload)
    if peer:
        request.set_prop(MessagePropKey.ENDPOINT, Endpoint(peer))
    return request


def _server_job_command(job_id, command=ServerCommandNames.GET_CLIENTS, **content):
    """A request of the server job process of the job, as the server parent receives it."""
    origin = f"server.{job_id}"
    return _parent_command(origin, origin, command, job_id, **content)


def _report(outcome=EndOutcome.COMPLETED, reason=EndReason.WORKFLOWS_DONE, detail=""):
    return {"outcome": outcome, "reason": reason, "detail": detail, "time": 1.0}


@pytest.fixture
def make_rig(tmp_path, monkeypatch):
    """Makes server parents with a real job runner; their sites and server jobs are fakes."""
    rigs = []

    def make(**settings):
        rigs.append(RunnerRig(tmp_path / f"rig-{len(rigs)}", monkeypatch, **settings))
        return rigs[-1]

    yield make
    for rig in rigs:
        rig.close()


@pytest.fixture
def rig(make_rig):
    return make_rig()


@RIG_WATCHDOG
def test_get_clients_reply_is_keyed_by_name_and_includes_lost_sites(make_rig):
    rig = make_rig(sites=("site-1", "site-2", "site-3"))
    job_id = rig.run_job()
    assert rig.sj_hello(job_id).reject is None
    rig.client_report("site-2", job_id, ClientEndReason.CRASHED, "execution_exception: crashed")
    rig.logout("site-3")

    reply = rig.server._listen_command(_server_job_command(job_id))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    payload = reply.payload
    assert set(payload) == {
        ServerCommandKey.JOB_ID,
        ServerCommandKey.CLIENTS,
        ServerCommandKey.ROSTER,
        ServerCommandKey.CLIENT_TOKENS,
    }
    assert payload[ServerCommandKey.JOB_ID] == job_id
    # Every participant is listed, whatever became of it; no entry carries a token.
    assert payload[ServerCommandKey.CLIENTS] == [{"name": "site-1"}, {"name": "site-2"}, {"name": "site-3"}]
    roster = payload[ServerCommandKey.ROSTER]
    assert {
        site: (entry[RosterKey.STATE], entry[RosterKey.REASON]) for site, entry in roster[RosterKey.SITES].items()
    } == {
        "site-1": (Liveness.OK, ""),
        "site-2": (Liveness.LOST, RosterReason.CJ_ENDED),
        "site-3": (Liveness.OK, ""),
    }
    assert (roster[RosterKey.MIN_SITES], roster[RosterKey.REQUIRED_SITES]) == (1, [])
    # The server job gets the session that each participant holds now; one without a session has no entry.
    assert payload[ServerCommandKey.CLIENT_TOKENS] == {"site-1": rig.token("site-1"), "site-2": rig.token("site-2")}


@RIG_WATCHDOG
def test_server_job_hello_of_another_version_is_rejected_and_fails_the_start(rig):
    job_id = rig.run_job()

    reply = rig.server._listen_command(_server_job_command(job_id, version="0.1.0"))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.INVALID_REQUEST
    assert reply.get_header(MessageHeaderKey.ERROR) == job_process_version_error(nvflare.__version__, "0.1.0")
    assert reply.payload is None
    assert rig.view(job_id).end_cause.status == RunStatus.FAILED_TO_RUN


@RIG_WATCHDOG
def test_get_clients_from_cj_and_job_code_is_never_version_checked(rig):
    job_id = rig.run_job()
    assert rig.sj_hello(job_id).reject is None
    rig.engine.get_client_from_name("site-1").set_fqcn("site-1")
    client_job = f"site-1.{job_id}"

    replies = [
        rig.server._listen_command(_parent_command(client_job, client_job, job_id=job_id, token=rig.token("site-1"))),
        # Job code that runs in the server job process asks without a version.
        rig.server._listen_command(_server_job_command(job_id)),
    ]

    assert [reply.get_header(MessageHeaderKey.RETURN_CODE) for reply in replies] == [F3ReturnCode.OK] * 2
    assert replies[0].payload == {ServerCommandKey.JOB_ID: job_id, ServerCommandKey.CLIENTS: {}}
    assert replies[1].payload[ServerCommandKey.CLIENTS] == [{"name": "site-1"}, {"name": "site-2"}]
    assert rig.view(job_id).end_cause is None


@RIG_WATCHDOG
@pytest.mark.parametrize(
    "command", [ServerCommandNames.GET_CLIENTS, ServerCommandNames.UPDATE_RUN_STATUS, ServerCommandNames.HEARTBEAT]
)
def test_server_job_that_the_server_does_not_track_is_told_to_stop(rig, command):
    writes_before = rig.timeline.kinds()

    reply = rig.server._listen_command(_server_job_command("job-of-an-earlier-server", command, payload=_report()))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    assert reply.payload[JobProcessReplyKey.STOP] == EndReason.NOT_TRACKED
    assert reply.payload[JobProcessReplyKey.DETAIL]
    if command == ServerCommandNames.GET_CLIENTS:
        assert reply.payload[ServerCommandKey.CLIENTS] is None
    assert ServerCommandKey.ROSTER not in reply.payload
    assert ServerCommandKey.CLIENT_TOKENS not in reply.payload
    # Nothing is stored for the job and nothing is sent to its process.
    assert rig.timeline.kinds() == writes_before
    assert rig.registry.views() == []


@RIG_WATCHDOG
def test_server_job_report_is_acknowledged_once_its_end_cause_is_stored(rig):
    job_id = rig.run_job()
    request = _server_job_command(
        job_id, ServerCommandNames.UPDATE_RUN_STATUS, payload=_report(EndOutcome.EXECUTION_EXCEPTION, "runner_failed")
    )

    reply = rig.server._listen_command(request)

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    assert reply.payload == {}
    stored = rig.meta(job_id)[JobMetaKey.END_CAUSE.value]
    assert (stored["status"], stored["reason"]) == (RunStatus.FINISHED_EXECUTION_EXCEPTION.value, "runner_failed")
    assert rig.status(job_id) == RunStatus.RUNNING


@RIG_WATCHDOG
@pytest.mark.parametrize("payload", [None, "completed", {"outcome": "finished"}])
def test_server_job_report_that_makes_no_sense_ends_the_job_as_failed(rig, payload):
    job_id = rig.run_job()

    reply = rig.server._listen_command(
        _server_job_command(job_id, ServerCommandNames.UPDATE_RUN_STATUS, payload=payload)
    )

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    assert rig.view(job_id).end_cause.status == RunStatus.FINISHED_EXECUTION_EXCEPTION


def test_server_job_report_is_answered_with_the_return_code_of_the_job_runner(parent_command_server):
    server = parent_command_server
    server.engine.job_runner.on_sj_report.return_value = (F3ReturnCode.SERVICE_UNAVAILABLE, {})
    request = _server_job_command("job-a", ServerCommandNames.UPDATE_RUN_STATUS, payload=_report(detail="done"))

    reply = server._listen_command(request)

    # The server job repeats a report that is not acknowledged.
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.SERVICE_UNAVAILABLE
    server.engine.job_runner.on_sj_report.assert_called_once_with(
        "job-a", EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE, "done"
    )


@RIG_WATCHDOG
def test_server_job_probe_is_answered_with_the_stop_of_its_job(rig):
    job_id = rig.run_job()
    probe = _server_job_command(job_id, ServerCommandNames.HEARTBEAT)

    running = rig.server._listen_command(probe)
    rig.stop(job_id, reason="aborted by admin")
    stopped = rig.server._listen_command(probe)

    assert [reply.get_header(MessageHeaderKey.RETURN_CODE) for reply in (running, stopped)] == [F3ReturnCode.OK] * 2
    assert running.payload == {}
    assert stopped.payload == {
        JobProcessReplyKey.STOP: EndReason.STOP_REQUESTED,
        JobProcessReplyKey.DETAIL: "aborted by admin",
    }


@pytest.mark.parametrize(
    "command", [ServerCommandNames.GET_CLIENTS, ServerCommandNames.UPDATE_RUN_STATUS, ServerCommandNames.HEARTBEAT]
)
def test_server_job_is_not_served_by_a_server_without_job_runner(parent_command_server, command):
    parent_command_server.engine.job_runner = None

    reply = parent_command_server._listen_command(_server_job_command("job-a", command, payload=_report()))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.SERVICE_UNAVAILABLE


@pytest.mark.parametrize("server_runs_job", [True, False])
@pytest.mark.parametrize(
    "site,origin,peer",
    [
        ("site-1", "site-1.job-a", "site-1.job-a"),
        ("site-1", "site-1.job-a", "site-1"),
        ("relay.site-1", "relay.site-1.job-a", "relay.site-1"),
        ("relay.site-1", "relay.site-1.job-a", "relay"),
    ],
)
def test_client_job_get_clients_is_answered_by_the_job_lookup_a_server_can_replace(
    parent_command_server, site, origin, peer, server_runs_job
):
    server = parent_command_server
    server.client_manager.clients["test-token"].set_fqcn(site)
    server._cj_job_exists = MagicMock(return_value=server_runs_job)

    reply = server._listen_command(_parent_command(origin, peer))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    assert reply.payload == {
        ServerCommandKey.JOB_ID: "job-a",
        ServerCommandKey.CLIENTS: {} if server_runs_job else None,
    }
    server._cj_job_exists.assert_called_once_with("job-a")
    # A client job is not a server job: its request does not reach the record of the job.
    assert server.engine.job_runner.mock_calls == []


@pytest.mark.parametrize("job_runner_answer", [True, False, None])
def test_client_job_has_a_server_job_as_long_as_the_job_runner_says_so(parent_command_server, job_runner_answer):
    server = parent_command_server
    if job_runner_answer is None:
        server.engine.job_runner = None
    else:
        server.engine.job_runner.cj_may_run.return_value = job_runner_answer

    assert server._cj_job_exists("job-a") is bool(job_runner_answer)


@pytest.mark.parametrize(
    "origin,peer,job_id",
    [
        ("site-1.job-b", "site-1.job-b", "job-a"),
        ("server.job-b", "server.job-b", "job-a"),
        ("site-1", "site-1", "job-a"),
        ("server.job-a", "site-1.job-a", "job-a"),
        ("server.job-a", "server.job-b", "job-a"),
        ("server", "site-1", "job-a"),
        ("server", "server", "job-a"),
        ("site-1.job-b.job-a", "site-1.job-b", "job-a"),
        ("server.job-a", None, "job-a"),  # e.g. a bulk item without transport metadata
        (None, "server.job-a", "job-a"),
        (42, "server.job-a", "job-a"),
        ("server.job-a", "server.job-a", None),
        ("server.job-a", "server.job-a", ["job-a"]),
        ("server.job-a.child", "server.job-a.child", "job-a.child"),
    ],
)
@pytest.mark.parametrize(
    "command", [ServerCommandNames.GET_CLIENTS, ServerCommandNames.UPDATE_RUN_STATUS, ServerCommandNames.HEARTBEAT]
)
def test_parent_commands_reject_wrong_job_or_peer_without_side_effects(
    parent_command_server, origin, peer, job_id, command
):
    server = parent_command_server

    reply = server._listen_command(_parent_command(origin, peer, command, job_id, payload=_report()))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
    assert reply.payload is None
    assert server.engine.job_runner.mock_calls == []


@pytest.mark.parametrize("command", [ServerCommandNames.UPDATE_RUN_STATUS, ServerCommandNames.HEARTBEAT])
def test_client_job_cannot_report_server_job_lifecycle(parent_command_server, command):
    reply = parent_command_server._listen_command(
        _parent_command("site-1.job-a", "site-1.job-a", command, payload=_report())
    )

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
    assert parent_command_server.engine.job_runner.mock_calls == []


@pytest.mark.parametrize("header", [CellMessageHeaderKeys.CLIENT_NAME, CellMessageHeaderKeys.TOKEN])
def test_client_job_lookup_requires_registered_identity(parent_command_server, header):
    request = _parent_command("site-1.job-a", "site-1.job-a")
    request.set_header(header, "unknown")

    reply = parent_command_server._listen_command(request)

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
    assert reply.payload is None


def test_parent_rejects_unknown_command(parent_command_server):
    request = _parent_command("server.job-a", "server.job-a", command="unknown")

    reply = parent_command_server._listen_command(request)

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.INVALID_REQUEST
    assert parent_command_server.engine.job_runner.mock_calls == []


def test_base_server_close_only_logs_server_off(caplog):
    server = BaseServer()
    caplog.set_level(logging.INFO, logger=server.logger.name)

    assert server.close() == 0

    assert [record.getMessage() for record in caplog.records if record.name == server.logger.name] == ["server off"]


HEART_BEAT_TIMEOUT = 600


def _server_with_fake_engine():
    with patch("nvflare.private.fed.server.fed_server.ServerEngine"):
        return FederatedServer(
            project_name="project",
            min_num_clients=1,
            max_num_clients=100,
            heart_beat_timeout=HEART_BEAT_TIMEOUT,
            args=MagicMock(),
            secure_train=False,
        )


def _client(name, silent_for=0.0):
    client = Client(name, f"{name}-token")
    client.last_connect_time = time.time() - silent_for
    return client


def _add_sessions(client_manager, *clients):
    """Puts clients in the client table; the caller holds the table lock."""
    for client in clients:
        client_manager.clients[client.token] = client
        client_manager.name_to_clients[client.name] = client


def _sweep_failures(caplog, server):
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == server.logger.name
        and record.levelno >= logging.ERROR
        and not record.getMessage().startswith("Traceback")
    ]


def test_sweep_survives_step_failure_and_concurrent_mutation(monkeypatch, caplog):
    monkeypatch.setattr(fed_server, "_SWEEP_INTERVAL", 0.01, raising=False)
    server = _server_with_fake_engine()
    caplog.set_level(logging.ERROR, logger=server.logger.name)
    manager = server.client_manager
    manager.lock = ObservedLock()
    live = _client("site-live")
    timed_out = _client("site-timed-out", silent_for=HEART_BEAT_TIMEOUT + 1)
    quitting = _client("site-quitting", silent_for=HEART_BEAT_TIMEOUT + 1)
    late = _client("site-late", silent_for=HEART_BEAT_TIMEOUT + 1)

    def quit_while_the_sweep_logs_out_another_client(token):
        if token == timed_out.token:
            manager.remove_client(quitting.token)

    admin_server = MagicMock()
    admin_server.client_dead.side_effect = quit_while_the_sweep_logs_out_another_client
    server.set_admin_server(admin_server)

    passes = []
    remove_dead_clients = server.remove_dead_clients

    def fail_the_first_pass():
        passes.append(None)
        if len(passes) == 1:
            raise RuntimeError("job table changed during the sweep")
        remove_dead_clients()

    server.remove_dead_clients = fail_the_first_pass

    with ThreadGroup() as threads:
        sweep = threads.start(server.client_cleanup)

        def sweep_reaches(state, message):
            wait_for(lambda: state() or not sweep.is_alive(), message=message)
            assert sweep.is_alive(), "the client sweep thread ended"

        def sweep_finishes_its_pass():
            started = len(passes)
            sweep_reaches(lambda: len(passes) > started, "the sweep did not start another pass")

        try:
            sweep_reaches(lambda: len(passes) > 1, "no sweep pass followed the failing one")

            with manager.lock:
                _add_sessions(manager, live, timed_out, quitting)
            sweep_reaches(
                lambda: timed_out.token not in manager.clients and quitting.token not in manager.clients,
                "the timed-out client was not removed",
            )
            sweep_finishes_its_pass()

            with manager.lock:
                manager.lock.blocked.clear()
                sweep_reaches(manager.lock.blocked.is_set, "the sweep read the client table without its lock")
                _add_sessions(manager, late)
            sweep_reaches(lambda: late.token not in manager.clients, "a client that timed out later was not removed")
        finally:
            server.close()

    assert list(manager.clients) == [live.token]
    assert admin_server.client_dead.call_args_list == [call(timed_out.token), call(late.token)]
    failures = _sweep_failures(caplog, server)
    assert len(failures) == 1 and failures[0].startswith("client sweep step failed"), failures


def test_sweep_logs_out_the_other_dead_clients_when_one_logout_fails(caplog):
    server = _server_with_fake_engine()
    caplog.set_level(logging.ERROR, logger=server.logger.name)
    first = _client("site-1", silent_for=HEART_BEAT_TIMEOUT + 1)
    second = _client("site-2", silent_for=HEART_BEAT_TIMEOUT + 1)
    with server.client_manager.lock:
        _add_sessions(server.client_manager, first, second)

    def fail_for_the_first_client(token):
        if token == first.token:
            raise RuntimeError("admin table unavailable")

    admin_server = MagicMock()
    admin_server.client_dead.side_effect = fail_for_the_first_client
    server.set_admin_server(admin_server)

    server.remove_dead_clients()

    assert server.client_manager.clients == {}
    assert admin_server.client_dead.call_args_list == [call(first.token), call(second.token)]
    failures = _sweep_failures(caplog, server)
    assert len(failures) == 1 and failures[0].startswith("failed to log out dead client site-1"), failures


def test_logout_of_a_token_without_a_session_tells_nobody():
    server = _server_with_fake_engine()
    server.set_admin_server(MagicMock())
    server.notify_dead_client = MagicMock()

    assert server.logout_client("unknown-token") is None

    server.admin_server.client_dead.assert_not_called()
    server.notify_dead_client.assert_not_called()


@pytest.mark.parametrize("stop", ["fl_shutdown", "close"])
def test_sweep_ends_as_soon_as_the_server_stops(monkeypatch, stop):
    monkeypatch.setattr(fed_server, "_SWEEP_INTERVAL", 3600.0)
    server = _server_with_fake_engine()

    with ThreadGroup(server._stop_event) as threads:
        sweep = threads.start(server.client_cleanup)

        getattr(server, stop)()

        sweep.join(WAIT_TIMEOUT)
        assert not sweep.is_alive(), "the sweep kept waiting for its next pass after the server stopped"


class _RunOverAtStart(threading.Thread):
    """A run thread whose work is over when start() returns: the shortest run a server job can have."""

    def start(self):
        super().start()
        join_thread(self)


def test_start_run_returns_when_the_run_is_over_before_its_thread_start_returns(monkeypatch):
    server = _server_with_fake_engine()
    server.create_run_manager = MagicMock()
    runner = MagicMock(spec=ServerRunner)
    runner.run.side_effect = lambda: server.end_cause.set(EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE)
    monkeypatch.setattr(fed_server, "ServerRunner", MagicMock(return_value=runner))
    monkeypatch.setattr(fed_server, "Workspace", MagicMock())
    monkeypatch.setattr(fed_server, "threading", SimpleNamespace(**{**vars(threading), "Thread": _RunOverAtStart}))

    server.start_run("job-1", "run-root", MagicMock(), MagicMock())

    runner.run.assert_called_once_with()
    assert server.engine.engine_info.status == MachineStatus.STOPPED


_JOB_SITES = ("site-1", "site-2", "site-3")


def _hello_answer(job_id, min_sites=None, required_sites=()):
    """The answer of a parent process to the hello of its server job: three sites that it holds as ok."""
    return {
        ServerCommandKey.JOB_ID: job_id,
        ServerCommandKey.CLIENTS: [{ClientDictKey.NAME: site} for site in _JOB_SITES],
        ServerCommandKey.ROSTER: {
            RosterKey.VERSION: 0,
            RosterKey.MIN_SITES: min_sites,
            RosterKey.REQUIRED_SITES: list(required_sites),
            RosterKey.SITES: {
                site: {RosterKey.STATE: Liveness.OK, RosterKey.REASON: "", RosterKey.DETAIL: ""} for site in _JOB_SITES
            },
        },
        ServerCommandKey.CLIENT_TOKENS: {site: f"token-of-{site}" for site in _JOB_SITES},
    }


def _server_job(monkeypatch, job_id, run, hello=None):
    """A server job process on its real engine, with three sites, whose runner only does what ``run`` does.

    The sites are the participants of ``hello``, the answer of the parent process to the hello of the job
    process. Without one they are registered with the server of the job process itself, as in the simulator.

    Returns: (server, runner, run manager, the three clients)
    """
    monkeypatch.setattr(fed_server, "Workspace", MagicMock())
    server = FederatedServer(
        project_name="project", args=SimpleNamespace(set=[], workspace=None, config_folder="", job_id=job_id)
    )
    if hello is None:
        clients = [Client(site, f"token-of-{site}") for site in _JOB_SITES]
        server.client_manager.set_clients({client.token: client for client in clients})
    else:
        server.engine.set_job_participants(hello)
    run_manager = MagicMock()
    run_manager.new_context.side_effect = FLContextManager(
        engine=server.engine, identity_name="server", job_id=job_id
    ).new_context
    server.create_run_manager = MagicMock(return_value=run_manager)
    runner = MagicMock(spec=ServerRunner)
    runner.run.side_effect = lambda: run(server)
    monkeypatch.setattr(fed_server, "ServerRunner", MagicMock(return_value=runner))
    return server, runner, run_manager, server.engine.get_clients()


def _start_run(server, job_id):
    """Runs the job to its end. The roster thread must end with the run; a failed test does not leave it waiting."""
    try:
        server.start_run(job_id, "run-root", MagicMock(spec=ServerJsonConfigurator), MagicMock())
        join_thread(server.engine.job_roster._thread)
    finally:
        if server.engine.job_roster is not None:
            server.engine.job_roster.close()


def test_start_run_creates_roster_without_parent_link(monkeypatch):
    """A server job that has no parent process, as in the simulator, holds every client of its engine as active."""
    seen_in_the_run = []

    def run(server):
        roster = server.engine.job_roster
        seen_in_the_run.append((roster._thread.is_alive(), roster.status("site-1"), roster.status("site-2")))
        server.end_cause.set(EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE)

    server, _, _, (site_1, site_2, _) = _server_job(monkeypatch, "simulate_job", run)
    assert server.engine.job_roster is None and server.parent_link is None

    _start_run(server, "simulate_job")

    roster = server.engine.job_roster
    assert seen_in_the_run == [(True, SiteStatus.ACTIVE, SiteStatus.ACTIVE)]
    assert roster.version == -1
    assert roster.client_of_origin("site-1.simulate_job") is site_1
    assert roster.client_of_origin("site-2.simulate_job") is site_2
    assert server.engine.get_client_disconnect_time("site-1") is None


_WORKFLOWS_DONE = (EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE, "")


def _site_policy_violated(violation):
    return EndOutcome.EXECUTION_EXCEPTION, EndReason.SITE_POLICY_VIOLATED, violation


@pytest.mark.parametrize(
    "site_policy, lost, expected_cause",
    [
        pytest.param(
            {"min_sites": 1, "required_sites": ["site-2"]},
            ["site-1", "site-2"],
            _site_policy_violated("required site(s) lost: ['site-2']"),
            id="required_site",
        ),
        pytest.param(
            {"min_sites": 2},
            ["site-1", "site-3"],
            _site_policy_violated("1 usable site(s) < min_sites 2; lost: ['site-1', 'site-3']"),
            id="min_sites",
        ),
        pytest.param(
            {"min_sites": 1, "required_sites": ["site-2"]},
            ["site-1", "site-3"],
            _WORKFLOWS_DONE,
            id="tolerated",
        ),
    ],
)
def test_start_run_judges_a_lost_site_by_the_site_policy_of_the_hello_roster(
    monkeypatch, site_policy, lost, expected_cause
):
    """With a parent process, sites that the parent reports lost end the run only when the site policy rules it out.

    The policy is the one of the roster in the parent's answer to the hello. Each violation comes with the
    second loss: the policy tolerates the first one. The run ends as completed after its reports, so a loss that
    does not stop it shows as that cause.
    """

    def run(server):
        for site in lost:
            server.engine.job_roster.report_suspect(site, RosterReason.CJ_ENDED)
        server.end_cause.set(*_WORKFLOWS_DONE)

    server, runner, run_manager, _ = _server_job(monkeypatch, "job-1", run, _hello_answer("job-1", **site_policy))
    assert server.engine.job_roster.version == 0
    # a parent that goes on owning the job
    server.parent_link = SimpleNamespace(owner_gone=Event(), probe=lambda: None, contact=lambda period: period)

    _start_run(server, "job-1")

    cause = server.end_cause
    assert (cause.outcome, cause.reason, cause.detail) == expected_cause
    if expected_cause == _WORKFLOWS_DONE:
        runner.abort.assert_not_called()
        runner.system_panic.assert_not_called()
    else:
        runner.abort.assert_called_once_with()
        (panic,) = runner.system_panic.call_args_list
        assert panic.args[0] == "Aborting job due to deployment policy violation: " + cause.detail
    disconnected = [
        fl_ctx.get_prop(FLContextKey.DISCONNECTED_CLIENT_NAME)
        for event_type, fl_ctx in (fired.args for fired in run_manager.fire_event.call_args_list)
        if event_type == EventType.CLIENT_DISCONNECTED
    ]
    assert disconnected == lost
    assert all(server.engine.get_client_disconnect_time(site) is not None for site in lost)


@pytest.mark.parametrize(
    "enable_admin_listener, admin_port, admin_host, expected_root_urls",
    [
        (True, 8003, None, ["tcp://127.0.0.1:8002", f"tcp://127.0.0.1:8003?{ADMIN_LISTENER_KEY}=true"]),
        (True, 8003, "127.0.0.2", ["tcp://127.0.0.1:8002", f"tcp://127.0.0.2:8003?{ADMIN_LISTENER_KEY}=true"]),
        (True, 8003, "::1", ["tcp://127.0.0.1:8002", f"tcp://127.0.0.1:8003?{ADMIN_LISTENER_KEY}=true"]),
        (True, 8003, "admin.example", ["tcp://127.0.0.1:8002", f"tcp://admin.example:8003?{ADMIN_LISTENER_KEY}=true"]),
        (True, 8003, " 192.0.2.1 ", ["tcp://127.0.0.1:8002", f"tcp://192.0.2.1:8003?{ADMIN_LISTENER_KEY}=true"]),
        (
            True,
            8003,
            " admin.example ",
            ["tcp://127.0.0.1:8002", f"tcp://admin.example:8003?{ADMIN_LISTENER_KEY}=true"],
        ),
        (True, None, None, [f"tcp://127.0.0.1:8002?{ADMIN_LISTENER_KEY}=true"]),
        (False, 8003, "admin.example", ["tcp://127.0.0.1:8002"]),
    ],
)
def test_base_server_deploy_admin_listener(enable_admin_listener, admin_port, admin_host, expected_root_urls):
    server = BaseServer()
    server_config = {"service": {"target": "localhost:8002", "scheme": "tcp"}}
    if admin_port is not None:
        server_config["admin_port"] = admin_port
    if admin_host is not None:
        server_config["admin_host"] = admin_host

    with (
        patch("nvflare.private.fed.server.fed_server.Cell") as cell_cls,
        patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
        patch("nvflare.private.fed.server.fed_server.threading.Thread"),
    ):
        server.deploy(
            args=MagicMock(),
            grpc_args=server_config,
            enable_admin_listener=enable_admin_listener,
        )

    cell_args = cell_cls.call_args.kwargs
    assert cell_args["root_url"] == expected_root_urls
    assert cell_args["internal_listener_host"] == "127.0.0.1"


def test_insecure_non_loopback_admin_listener_emits_warning():
    server = BaseServer()

    with (
        patch("nvflare.private.fed.server.fed_server.Cell"),
        patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
        patch("nvflare.private.fed.server.fed_server.threading.Thread"),
        patch.object(server.logger, "warning") as warning,
    ):
        server.deploy(
            args=MagicMock(),
            grpc_args={
                "service": {"target": "server.example:8002", "scheme": "tcp"},
                "admin_host": "admin.example",
                "admin_port": 8003,
            },
            secure_train=False,
        )

    warning.assert_called_once()


def test_advertised_admin_server_is_not_used_as_bind_host():
    server = BaseServer()

    with (
        patch("nvflare.private.fed.server.fed_server.Cell") as cell_cls,
        patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
        patch("nvflare.private.fed.server.fed_server.threading.Thread"),
    ):
        server.deploy(
            args=MagicMock(),
            grpc_args={
                "service": {"target": "server.example:8002", "scheme": "tcp"},
                "admin_server": "admin.example",
                "admin_port": 8003,
            },
            secure_train=False,
        )

    assert cell_cls.call_args.kwargs["root_url"] == [
        "tcp://0:8002",
        f"tcp://0:8003?{ADMIN_LISTENER_KEY}=true",
    ]


def test_non_loopback_ipv6_admin_host_is_rejected():
    server = BaseServer()

    with pytest.raises(ConfigError, match="IPv6 admin_host is not supported: 2001:db8::1"):
        server.deploy(
            args=MagicMock(),
            grpc_args={
                "service": {"target": "server.example:8002", "scheme": "tcp"},
                "admin_host": "2001:db8::1",
                "admin_port": 8003,
            },
            secure_train=False,
        )


def test_whitespace_padded_non_loopback_ipv6_admin_host_is_rejected():
    server = BaseServer()

    with pytest.raises(ConfigError, match="IPv6 admin_host is not supported"):
        server.deploy(
            args=MagicMock(),
            grpc_args={
                "service": {"target": "server.example:8002", "scheme": "tcp"},
                "admin_host": "  [2001:db8::1]  ",
                "admin_port": 8003,
            },
            secure_train=False,
        )


def test_admin_host_requires_distinct_port_when_fl_listener_is_external():
    server = BaseServer()

    with pytest.raises(ConfigError, match="admin_port must differ from the FL service port"):
        server.deploy(
            args=MagicMock(),
            grpc_args={
                "service": {"target": "server.example:8002", "scheme": "tcp"},
                "admin_host": "127.0.0.1",
            },
            secure_train=False,
        )


@pytest.mark.parametrize("admin_host", ["", "   "])
def test_empty_admin_host_is_rejected(admin_host):
    server = BaseServer()

    with pytest.raises(ConfigError, match="admin_host must not be empty"):
        server.deploy(
            args=MagicMock(),
            grpc_args={
                "service": {"target": "localhost:8002", "scheme": "tcp"},
                "admin_host": admin_host,
                "admin_port": 8003,
            },
            secure_train=False,
        )


def test_non_string_admin_host_is_rejected_as_config_error():
    server = BaseServer()

    with pytest.raises(ConfigError, match="admin_host must be a string"):
        server.deploy(
            args=MagicMock(),
            grpc_args={
                "service": {"target": "localhost:8002", "scheme": "tcp"},
                "admin_host": 8003,
                "admin_port": 8003,
            },
            secure_train=False,
        )


def test_ipv6_loopback_admin_host_coercion_emits_warning():
    server = BaseServer()

    with (
        patch("nvflare.private.fed.server.fed_server.Cell"),
        patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
        patch("nvflare.private.fed.server.fed_server.threading.Thread"),
        patch.object(server.logger, "warning") as warning,
    ):
        server.deploy(
            args=MagicMock(),
            grpc_args={
                "service": {"target": "localhost:8002", "scheme": "tcp"},
                "admin_host": "::1",
                "admin_port": 8003,
            },
            secure_train=False,
        )

    warning.assert_called_once_with(
        "IPv6 loopback admin_host '::1' is bound as '127.0.0.1' "
        "because F3 listeners do not yet support IPv6 end to end"
    )


def test_configured_ipv4_loopback_service_host_is_preserved():
    server = BaseServer()

    with (
        patch("nvflare.private.fed.server.fed_server.Cell") as cell_cls,
        patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
        patch("nvflare.private.fed.server.fed_server.threading.Thread"),
    ):
        server.deploy(
            args=MagicMock(),
            grpc_args={"service": {"target": "127.0.0.2:8002", "scheme": "tcp"}},
            enable_admin_listener=False,
        )

    cell_args = cell_cls.call_args.kwargs
    assert cell_args["root_url"] == ["tcp://127.0.0.2:8002"]
    assert cell_args["internal_listener_host"] == "127.0.0.2"


def test_empty_service_host_preserves_wildcard_binding():
    server = BaseServer()

    with (
        patch("nvflare.private.fed.server.fed_server.Cell") as cell_cls,
        patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
        patch("nvflare.private.fed.server.fed_server.threading.Thread"),
    ):
        server.deploy(
            args=MagicMock(),
            grpc_args={"service": {"target": ":8002", "scheme": "tcp"}},
            enable_admin_listener=False,
        )

    cell_args = cell_cls.call_args.kwargs
    assert cell_args["root_url"] == ["tcp://0:8002"]
    assert cell_args["internal_listener_host"] is None


def test_abbreviated_ipv4_loopback_service_host_is_not_exposed():
    server = BaseServer()

    with (
        patch("nvflare.private.fed.server.fed_server.Cell") as cell_cls,
        patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
        patch("nvflare.private.fed.server.fed_server.threading.Thread"),
    ):
        server.deploy(
            args=MagicMock(),
            grpc_args={"service": {"target": "127.1:8002", "scheme": "tcp"}},
            enable_admin_listener=False,
        )

    cell_args = cell_cls.call_args.kwargs
    assert cell_args["root_url"] == ["tcp://127.0.0.1:8002"]
    assert cell_args["internal_listener_host"] == "127.0.0.1"


def test_ipv4_mapped_ipv6_loopback_admin_host_is_normalized_consistently():
    server = BaseServer()

    with (
        patch("nvflare.private.fed.server.fed_server.Cell") as cell_cls,
        patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
        patch("nvflare.private.fed.server.fed_server.threading.Thread"),
    ):
        server.deploy(
            args=MagicMock(),
            grpc_args={
                "service": {"target": "localhost:8002", "scheme": "tcp"},
                "admin_host": "::ffff:127.0.0.2",
                "admin_port": 8003,
            },
            secure_train=False,
        )

    assert cell_cls.call_args.kwargs["root_url"][-1] == "tcp://127.0.0.2:8003?admin_listener=true"


class TestFederatedServer:
    def test_production_listener_bindings_remain_wildcard_by_default(self):
        server = object.__new__(FederatedServer)
        server.logger = MagicMock()

        with (
            patch("nvflare.private.fed.server.fed_server.Cell") as cell_cls,
            patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
            patch("nvflare.private.fed.server.fed_server.threading.Thread"),
        ):
            BaseServer.deploy(
                server,
                args=MagicMock(),
                grpc_args={
                    "service": {"target": "server.example:8002", "scheme": "tcp"},
                    "admin_port": 8003,
                },
            )

        cell_args = cell_cls.call_args.kwargs
        assert cell_args["root_url"] == ["tcp://0:8002", "tcp://0:8003?admin_listener=true"]
        assert cell_args["internal_listener_host"] is None
        server.logger.warning.assert_not_called()

    @staticmethod
    def _registered_request_cb(cell, channel):
        calls = [
            call
            for call in cell.register_request_cb.call_args_list
            if call.kwargs["channel"] == channel and call.kwargs["topic"] == "*"
        ]
        assert len(calls) == 1
        return calls[0].kwargs["cb"]

    @classmethod
    def _create_job_cell_with_command_agent(cls, ssid):
        server = object.__new__(FederatedServer)
        engine = ServerEngine.__new__(ServerEngine)
        engine.server = server
        engine.run_manager = None
        engine.job_roster = None
        server.engine = engine
        server.ssid = ssid

        with (
            patch("nvflare.private.fed.server.fed_server.Cell") as cell_cls,
            patch("nvflare.private.fed.server.fed_server.NetAgent"),
            patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
        ):
            cell = MagicMock()
            cell_cls.return_value = cell
            server.create_job_cell("job-1", "tcp://root", "tcp://parent", False, None)

        engine.set_cell(cell)
        return server, engine, cell, cls._registered_request_cb(cell, CellChannel.AUX_COMMUNICATION)

    def test_resolve_client_fqcn_for_auth_fails_closed_for_registered_client_with_missing_fqcn(self):
        server = object.__new__(FederatedServer)
        client = MagicMock()
        client.name = "site-a"
        client.get_fqcn.return_value = None
        server.client_manager = MagicMock()
        server.client_manager.clients = {"token-a": client}

        assert server._resolve_client_fqcn_for_auth("site-a", "token-a") == MISSING_CLIENT_FQCN

    @pytest.mark.parametrize(
        "origin,accepted",
        [
            ("server.job-a", True),
            ("server.job-a.child", True),
            ("server.ws_transfer_job-a", True),
            ("server", False),
            ("server.job-b", False),
            ("server.ws_transfer_job-b", False),
            ("server.ws_transfer_job-a_suffix", False),
        ],
    )
    def test_server_job_token_only_authenticates_its_own_cells(self, auth_server, origin, accepted):
        server, private_key = auth_server
        request = new_cell_message(
            {
                MessageHeaderKey.ORIGIN: origin,
                MessageHeaderKey.DESTINATION: "server",
                CellMessageHeaderKeys.CLIENT_NAME: "server_job",
                CellMessageHeaderKeys.TOKEN: "job-a",
                CellMessageHeaderKeys.TOKEN_SIGNATURE: sign_content("server_jobjob-a", private_key),
            },
            None,
        )
        request.set_prop(MessagePropKey.ENDPOINT, Endpoint(origin))
        reply = server._validate_auth_headers(request)
        if accepted:
            assert reply is None
        else:
            assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED

    @pytest.mark.parametrize(
        "name,token,origin,peer,accepted",
        [
            ("server", "server", "server", "local", True),
            ("server", "server", "server", "server", False),
            ("server", "server", "server", "site-a", False),
            ("server", "server", "server", "relay-1", False),
            ("server", "server", "server", None, False),
            ("server", "server", "server.job-a", "local", False),
            ("site-a", "unknown", "server", "relay-1", False),
            ("site-a", "registered", "server", "site-a", False),
        ],
    )
    def test_parent_identity_requires_the_local_server_endpoint(self, auth_server, name, token, origin, peer, accepted):
        server, private_key = auth_server
        if token == "registered":
            client = Client(name, token)
            client.set_fqcn("server")
            server.client_manager.clients[token] = client
        request = new_cell_message(
            {
                MessageHeaderKey.ORIGIN: origin,
                MessageHeaderKey.DESTINATION: "server.job-a",
                CellMessageHeaderKeys.CLIENT_NAME: name,
                CellMessageHeaderKeys.TOKEN: token,
                CellMessageHeaderKeys.TOKEN_SIGNATURE: sign_content(name + token, private_key),
            },
            None,
        )
        if peer:
            endpoint = server.cell.core_cell.communicator.local_endpoint if peer == "local" else Endpoint(peer)
            request.set_prop(MessagePropKey.ENDPOINT, endpoint)
        reply = server._validate_auth_headers(request)
        if accepted:
            assert reply is None
        else:
            assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED

    @pytest.mark.parametrize(
        "name,origin,peer",
        [
            ("site-a", "site-a", "site-a"),
            ("site-a", "relay-1.site-a", "relay-1"),
            ("lead@test.org", "admin", "admin"),
        ],
    )
    def test_delegated_tls_authentication_cannot_claim_the_parent(self, auth_server, name, origin, peer):
        server, private_key = auth_server
        server.client_manager = ClientManager()
        if origin == "admin":
            origin = peer = new_admin_client_name()
            server._non_regular_auth_clients = NonRegularAuthRegistry()
            server._non_regular_auth_clients.register(name, "delegated", origin, Endpoint(peer))
        request = new_cell_message(
            {
                MessageHeaderKey.CHANNEL: CellChannel.SERVER_MAIN,
                MessageHeaderKey.TOPIC: CellChannelTopic.HEART_BEAT,
                MessageHeaderKey.ORIGIN: origin,
                MessageHeaderKey.DESTINATION: "server",
                CellMessageHeaderKeys.CLIENT_NAME: name,
                CellMessageHeaderKeys.TOKEN: "delegated",
                CellMessageHeaderKeys.TOKEN_SIGNATURE: sign_content(name + "delegated", private_key),
            },
            None,
        )
        request.set_prop(MessagePropKey.ENDPOINT, Endpoint(peer))
        assert request.get_prop(MessagePropKey.COMMON_NAME) is None
        assert server._validate_auth_headers(request) is None
        if name == "site-a":
            assert server.client_manager.heartbeat("delegated", name, origin, FLContext()) is True
            assert server.client_manager.clients["delegated"].get_fqcn() == origin
        request.set_header(MessageHeaderKey.ORIGIN, "server")
        reply = server._validate_auth_headers(request)
        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED

    @pytest.mark.parametrize("secure", [False, True])
    def test_server_registers_auth_or_transit_filter_and_secure_disconnect_cleanup(self, secure):
        server = object.__new__(FederatedServer)
        server.cell = MagicMock()
        server.engine = MagicMock()
        server._register_cellnet_cbs = MagicMock()
        server._non_regular_auth_clients = NonRegularAuthRegistry()

        with patch("nvflare.private.fed.server.fed_server.BaseServer.deploy"):
            server.deploy(
                args=MagicMock(),
                grpc_args={"service": {"target": "localhost:8002"}},
                secure_train=secure,
            )

        server.cell.core_cell.add_incoming_filter.assert_called_once_with(
            channel="*",
            topic="*",
            cb=server._validate_auth_headers if secure else server._strip_peer_transit_headers,
        )
        if secure:
            monitor = server.cell.core_cell.communicator.register_monitor.call_args.args[0]
            peer = Endpoint("relay-1")
            monitor.register("relay-1", "live", peer.name, peer)
            assert monitor.resolve("relay-1", "live") == peer.name
            peer.state = EndpointState.DISCONNECTED
            monitor.state_change(peer)
            assert monitor.resolve("relay-1", "live") is None

    def test_create_job_cell_allows_missing_server_config_for_non_secure_cell(self):
        server = object.__new__(FederatedServer)
        server.engine = MagicMock()

        with (
            patch("nvflare.private.fed.server.fed_server.Cell") as cell_cls,
            patch("nvflare.private.fed.server.fed_server.NetAgent") as net_agent_cls,
            patch("nvflare.private.fed.server.fed_server.ServerCommandAgent") as command_agent_cls,
            patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
        ):
            cell = MagicMock()
            cell_cls.return_value = cell
            net_agent_cls.return_value = MagicMock()
            command_agent_cls.return_value = MagicMock()

            result = server.create_job_cell("job-1", "tcp://root", "tcp://parent", False, None)

        assert result is cell
        assert cell_cls.call_args.kwargs["credentials"] == {}
        assert cell_cls.call_args.kwargs["auth_identity"] is None
        assert cell_cls.call_args.kwargs["auth_identity_map"] is None

    def test_create_job_cell_uses_auth_identity_from_server_config(self):
        server = object.__new__(FederatedServer)
        server.engine = MagicMock()
        auth_identity_map = {"server": "server-cn"}

        with (
            patch("nvflare.private.fed.server.fed_server.Cell") as cell_cls,
            patch("nvflare.private.fed.server.fed_server.NetAgent") as net_agent_cls,
            patch("nvflare.private.fed.server.fed_server.ServerCommandAgent") as command_agent_cls,
            patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
        ):
            cell_cls.return_value = MagicMock()
            net_agent_cls.return_value = MagicMock()
            command_agent_cls.return_value = MagicMock()

            server.create_job_cell(
                "job-1",
                "tcp://root",
                "tcp://parent",
                False,
                {
                    ConnPropKey.AUTH_IDENTITY: "server-cn",
                    ConnPropKey.AUTH_IDENTITY_MAP: auth_identity_map,
                },
            )

        assert cell_cls.call_args.kwargs["auth_identity"] == "server-cn"
        assert cell_cls.call_args.kwargs["auth_identity_map"] == auth_identity_map

    def test_create_job_cell_pins_both_tls_roles_to_job_credential(self):
        server = object.__new__(FederatedServer)
        server.engine = MagicMock()

        with (
            patch("nvflare.private.fed.server.fed_server.Cell") as cell_cls,
            patch("nvflare.private.fed.server.fed_server.NetAgent") as net_agent_cls,
            patch("nvflare.private.fed.server.fed_server.ServerCommandAgent") as command_agent_cls,
            patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
        ):
            cell_cls.return_value = MagicMock()
            net_agent_cls.return_value = MagicMock()
            command_agent_cls.return_value = MagicMock()

            server.create_job_cell(
                "job-1",
                "tcp://root",
                "tcp://parent",
                True,
                {
                    SecureTrainConst.SSL_ROOT_CERT: "/ws/startup/rootCA.pem",
                    SecureTrainConst.SSL_CERT: "/ws/job-1/job_cert/job.crt",
                    SecureTrainConst.PRIVATE_KEY: "/ws/job-1/job_cert/job.key",
                },
            )

        credentials = cell_cls.call_args.kwargs["credentials"]
        assert credentials[DriverParams.CA_CERT.value] == "/ws/startup/rootCA.pem"
        for role in (DriverParams.SERVER_CERT, DriverParams.CLIENT_CERT):
            assert credentials[role.value] == "/ws/job-1/job_cert/job.crt"
        for role in (DriverParams.SERVER_KEY, DriverParams.CLIENT_KEY):
            assert credentials[role.value] == "/ws/job-1/job_cert/job.key"

    def test_set_cell_preserves_server_command_agent_aux_callback(self):
        server, engine, cell, aux_callback = self._create_job_cell_with_command_agent("ssid")

        assert engine.cell is cell
        assert aux_callback.__self__ is server.command_agent
        assert aux_callback.__func__ is ServerCommandAgent.aux_communicate

    @pytest.mark.parametrize("request_ssid", ["wrong-ssid", None], ids=["wrong", "missing"])
    @pytest.mark.parametrize(
        "channel,topic",
        [(CellChannel.AUX_COMMUNICATION, "test_topic"), (CellChannel.SERVER_COMMAND, ServerCommandNames.GET_TASK)],
        ids=["aux", "get_task"],
    )
    def test_server_job_rejects_wrong_or_missing_ssid(self, channel, topic, request_ssid):
        server, engine, cell, _ = self._create_job_cell_with_command_agent("expected-ssid")
        client = Client("site-1", "token-1")
        fl_ctx = MagicMock()
        fl_ctx.get_engine.return_value = engine
        engine.new_context = MagicMock(return_value=nullcontext(fl_ctx))
        engine.dispatch = MagicMock(return_value=Shareable())
        engine.job_roster = roster = JobRoster(
            "job-1", [client], grace=60.0, on_violation=MagicMock(), fire_event=MagicMock()
        )
        roster.touch = MagicMock()
        request_cb = self._registered_request_cb(cell, channel)

        def return_code_for(ssid):
            headers = {
                MessageHeaderKey.TOPIC: topic,
                MessageHeaderKey.ORIGIN: "site-1.job-1",
                CellMessageHeaderKeys.TOKEN: client.token,
                CellMessageHeaderKeys.CLIENT_NAME: client.name,
            }
            if ssid is not None:
                headers[CellMessageHeaderKeys.SSID] = ssid
            return request_cb(new_cell_message(headers, Shareable())).get_header(MessageHeaderKey.RETURN_CODE)

        with patch.object(GetTaskCommand, "process", return_value=Shareable()) as get_task:
            served = engine.dispatch if channel == CellChannel.AUX_COMMUNICATION else get_task

            assert return_code_for(request_ssid) == F3ReturnCode.AUTHENTICATION_ERROR
            served.assert_not_called()
            roster.touch.assert_not_called()

            assert return_code_for("expected-ssid") == F3ReturnCode.OK
            served.assert_called_once()
            roster.touch.assert_called_once_with(client.name)

    def test_server_defaults_to_non_empty_session_id(self):
        with patch("nvflare.private.fed.server.fed_server.ServerEngine"):
            server = FederatedServer(
                project_name="project_name",
                min_num_clients=1,
                max_num_clients=100,
                cmd_modules=None,
                heart_beat_timeout=600,
                args=MagicMock(),
                secure_train=False,
            )

        assert server.ssid == DEFAULT_SERVICE_SESSION_ID
        assert isinstance(server.ssid, str) and server.ssid

    def test_disabled_client_heartbeat_is_rejected(self, tmp_path):
        with patch("nvflare.private.fed.server.fed_server.ServerEngine"):
            args = MagicMock()
            args.workspace = str(tmp_path)
            server = FederatedServer(
                project_name="project_name",
                min_num_clients=1,
                max_num_clients=10,
                cmd_modules=None,
                heart_beat_timeout=600,
                args=args,
                secure_train=False,
            )
            server.engine.new_context.side_effect = FLContext
            server.client_manager.disable_client("client_name")

            request = new_cell_message(
                {
                    CellMessageHeaderKeys.TOKEN: "token",
                    CellMessageHeaderKeys.SSID: "ssid",
                    CellMessageHeaderKeys.CLIENT_NAME: "client_name",
                    CellMessageHeaderKeys.PROJECT_NAME: "project_name",
                    CellMessageHeaderKeys.JOB_IDS: [],
                },
                Shareable(),
            )

            result = server.client_heartbeat(request)

            assert result.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
            assert "disabled" in result.get_header(MessageHeaderKey.ERROR)
            assert "token" not in server.client_manager.clients
            assert server.engine.job_runner.mock_calls == []

    def test_heartbeat_after_restart_restores_org_from_direct_mtls_peer(self):
        with patch("nvflare.private.fed.server.fed_server.ServerEngine"):
            server = FederatedServer(
                project_name="project_name",
                min_num_clients=1,
                max_num_clients=10,
                cmd_modules=None,
                heart_beat_timeout=600,
                args=MagicMock(),
                secure_train=False,
            )
            server.engine.new_context.side_effect = FLContext
            server.engine.job_runner.get_abort_jobs.return_value = []
            private_key, public_key = generate_keys()
            cert = generate_cert(Identity("site-a", org="org_a"), Identity("root"), private_key, public_key)
            connection = MagicMock()
            connection.connector.params = {DriverParams.SCHEME.value: "grpcs"}
            connection.get_conn_properties.return_value = {
                DriverParams.PEER_CERT.value: cert.public_bytes(serialization.Encoding.DER)
            }
            request = new_cell_message(
                {
                    MessageHeaderKey.ORIGIN: "site-a",
                    CellMessageHeaderKeys.TOKEN: "token-from-before-restart",
                    CellMessageHeaderKeys.SSID: "ssid",
                    CellMessageHeaderKeys.CLIENT_NAME: "site-a",
                    CellMessageHeaderKeys.PROJECT_NAME: "project_name",
                    CellMessageHeaderKeys.JOB_IDS: [],
                },
                Shareable(),
            )
            request.set_prop(MessagePropKey.ENDPOINT, Endpoint("site-a"))
            request.set_prop(MessagePropKey.CONNECTION, connection)

            reply = server.client_heartbeat(request)

            assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
            client = server.client_manager.clients["token-from-before-restart"]
            assert client.get_prop(ClientPropKey.ORG) == "org_a"
            server.engine.job_runner.observe_site_heartbeat.assert_called_once_with("site-a", set())

    def test_registered_job_outcome_callback_preserves_handler_override(self):
        calls = []
        expected_reply = new_cell_message({}, {})

        class CustomServer(FederatedServer):
            def process_job_outcome(self, request):
                calls.append((self, request))
                return expected_reply

        server = object.__new__(CustomServer)
        server.cell = MagicMock()
        server.logger = MagicMock()
        with patch("nvflare.private.fed.server.fed_server.threading.Thread"):
            server._register_cellnet_cbs()
        outcome_cb = next(
            call.kwargs["cb"]
            for call in server.cell.register_request_cb.call_args_list
            if call.kwargs["topic"] == "report_job_failure"
        )
        request = new_cell_message({}, {})

        reply = outcome_cb(request)

        assert calls == [(server, request)]
        assert reply is expected_reply

    def test_registered_job_outcome_callback_rejects_unauthorized_token(self):
        server = object.__new__(FederatedServer)
        server.cell = MagicMock()
        server.logger = MagicMock()
        server.client_manager = MagicMock()
        server.client_manager.is_from_authorized_client.return_value = False
        server.engine = MagicMock()
        with patch("nvflare.private.fed.server.fed_server.threading.Thread"):
            server._register_cellnet_cbs()
        outcome_cb = next(
            call.kwargs["cb"]
            for call in server.cell.register_request_cb.call_args_list
            if call.kwargs["topic"] == "report_job_failure"
        )
        request = new_cell_message(
            {CellMessageHeaderKeys.TOKEN: "unauthorized-token", MessageHeaderKey.ORIGIN: "site-1"},
            {JobOutcomeMsgKey.JOB_ID: "job-1"},
        )

        reply = outcome_cb(request)

        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
        server.client_manager.is_from_authorized_client.assert_called_once_with("unauthorized-token")
        server.engine.job_runner.on_client_report.assert_not_called()

    def test_job_outcome_is_served_on_the_wire_topic_that_client_sites_send_it_on(self):
        server = object.__new__(FederatedServer)
        server.cell = MagicMock()
        server.logger = MagicMock()
        with patch("nvflare.private.fed.server.fed_server.threading.Thread"):
            server._register_cellnet_cbs()

        server.cell.register_request_cb.assert_any_call(
            channel=CellChannel.SERVER_MAIN,
            topic=CellChannelTopic.REPORT_JOB_OUTCOME,
            cb=server.process_job_outcome,
        )
        assert CellChannelTopic.REPORT_JOB_OUTCOME == "report_job_failure"


class TestGetValidatedSiteConfig:
    """_get_validated_site_config doesn't depend on instance state beyond
    self.logger and the class-level size cap, so we drive it with a MagicMock
    self instead of constructing a full FederatedServer."""

    def _call(self, shareable):
        mock_self = MagicMock()
        mock_self._SITE_CONFIG_MAX_SERIALIZED_BYTES = FederatedServer._SITE_CONFIG_MAX_SERIALIZED_BYTES
        return FederatedServer._get_validated_site_config(mock_self, shareable, "site-1")

    def test_returns_none_when_missing(self):
        assert self._call(Shareable()) is None

    def test_returns_none_when_not_a_dict(self):
        s = Shareable()
        s[ClientRegMsgKey.SITE_CONFIG] = ["bad"]
        assert self._call(s) is None

    def test_returns_none_when_not_json_serializable(self):
        s = Shareable()
        s[ClientRegMsgKey.SITE_CONFIG] = {"x": {1, 2, 3}}  # set is not JSON-serializable
        assert self._call(s) is None

    def test_returns_none_when_oversized(self):
        s = Shareable()
        s[ClientRegMsgKey.SITE_CONFIG] = {"blob": "a" * (FederatedServer._SITE_CONFIG_MAX_SERIALIZED_BYTES + 1)}
        assert self._call(s) is None

    def test_returns_dict_when_valid(self):
        site_config = {"format_version": 1, "labels": {"region": "us-east"}}
        s = Shareable()
        s[ClientRegMsgKey.SITE_CONFIG] = site_config
        assert self._call(s) == site_config


SITE_CONFIG = {"allow_log_streaming": False, "labels": {"region": "us-east"}}


def _server_with_request_contexts():
    server = _server_with_fake_engine()
    server.engine.new_context.side_effect = FLContext
    # The job runner of a server that works on no job tells a site to stop every job that it lists.
    server.engine.job_runner.get_abort_jobs.side_effect = lambda site, job_ids: sorted(job_ids)
    return server


def _heartbeat_request(site, token, site_config=None, job_ids=()):
    """A client parent's heartbeat as the server receives it."""
    peer_ctx = FLContext()
    peer_ctx.set_prop(ReservedKey.FQSN, site, private=False, sticky=False)
    peer_ctx.set_prop(ReservedKey.IS_LEAF, True, private=False, sticky=False)
    payload = Shareable()
    payload.set_peer_context(peer_ctx)
    if site_config is not None:
        payload[ClientRegMsgKey.SITE_CONFIG] = site_config
    return new_cell_message(
        {
            MessageHeaderKey.ORIGIN: site,
            CellMessageHeaderKeys.TOKEN: token,
            CellMessageHeaderKeys.SSID: "ssid",
            CellMessageHeaderKeys.CLIENT_NAME: site,
            CellMessageHeaderKeys.PROJECT_NAME: "project",
            CellMessageHeaderKeys.JOB_IDS: list(job_ids),
        },
        payload,
    )


def _register_request(site):
    """A client parent's registration as the server receives it."""
    return new_cell_message(
        {
            MessageHeaderKey.ORIGIN: site,
            CellMessageHeaderKeys.CLIENT_NAME: site,
            CellMessageHeaderKeys.PROJECT_NAME: "project",
            CellMessageHeaderKeys.CLIENT_TYPE: ClientType.REGULAR,
            CellMessageHeaderKeys.CLIENT_IP: "127.0.0.1",
        },
        Shareable(),
    )


def _register(server, site):
    """The site registers with the client manager; a session it held before is superseded."""
    return server.client_manager.authenticate(_register_request(site), FLContext())


def _heartbeat(rig, site, job_ids):
    """The heartbeat of the site's current session; returns the server's reply."""
    return rig.server.client_heartbeat(_heartbeat_request(site, rig.token(site), job_ids=job_ids))


def _abort_jobs(reply):
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    return reply.get_header(CellMessageHeaderKeys.ABORT_JOBS)


def _told_to_server_job(rig, job_id):
    """What the server job of the job was told about its sites: (site, reason) in order."""
    return [
        (told["site"], told["reason"]) for told in rig.sent(f"sj:{ServerCommandNames.HANDLE_DEAD_JOB}", job_id=job_id)
    ]


@RIG_WATCHDOG
def test_heart_beat_abort_jobs(rig):
    job_id = rig.run_job()

    abort_jobs = _abort_jobs(_heartbeat(rig, "site-1", [job_id, "job-b", "job-a"]))

    # The client takes the header only as a list.
    assert abort_jobs == ["job-a", "job-b"] and type(abort_jobs) is list
    assert _abort_jobs(_heartbeat(rig, "site-1", [job_id])) is None


@RIG_WATCHDOG
@pytest.mark.parametrize("job_ids", [None, "job-1", 7, {"job-1": True}])
def test_heartbeat_without_a_list_of_jobs_lists_none(rig, job_ids):
    job_id = rig.run_job()
    _heartbeat(rig, "site-1", [job_id])
    request = _heartbeat_request("site-1", rig.token("site-1"))
    request.set_header(CellMessageHeaderKeys.JOB_IDS, job_ids)

    reply = rig.server.client_heartbeat(request)

    assert _abort_jobs(reply) is None
    assert rig.view(job_id).unhealthy == {"site-1": RosterReason.JOB_NOT_LISTED}


@RIG_WATCHDOG
def test_heartbeat_that_does_not_list_a_job_suspects_the_site_until_it_lists_the_job_again(rig):
    job_id = rig.run_job()

    # The site answered the start request: its client parent knows the job from then on.
    assert _abort_jobs(_heartbeat(rig, "site-1", [])) is None
    assert rig.view(job_id).unhealthy == {"site-1": RosterReason.JOB_NOT_LISTED}
    assert _told_to_server_job(rig, job_id) == [("site-1", RosterReason.JOB_NOT_LISTED)]

    # The server job is told again with every heartbeat, for as long as the suspicion stands.
    _heartbeat(rig, "site-1", [])
    assert _told_to_server_job(rig, job_id) == [("site-1", RosterReason.JOB_NOT_LISTED)] * 2
    _heartbeat(rig, "site-1", [job_id])
    assert rig.view(job_id).unhealthy == {}
    assert len(_told_to_server_job(rig, job_id)) == 2


@RIG_WATCHDOG
def test_heartbeat_of_a_site_that_did_not_answer_the_start_request_makes_it_a_participant_that_runs_the_job(rig):
    rig.transport.silence(f"cp:{TrainingTopic.START_JOB}", "site-1")
    job_id = rig.run_job()
    assert rig.view(job_id).unhealthy == {"site-1": RosterReason.START_NO_REPLY}

    # Not listing the job is no news about a site that never said it has the job.
    assert _abort_jobs(_heartbeat(rig, "site-1", [])) is None
    assert rig.view(job_id).unhealthy == {"site-1": RosterReason.START_NO_REPLY}

    assert _abort_jobs(_heartbeat(rig, "site-1", [job_id])) is None
    assert rig.view(job_id).unhealthy == {}


@RIG_WATCHDOG
@pytest.mark.parametrize(
    "outcome, protected",
    [(EndOutcome.COMPLETED, True), (EndOutcome.EXECUTION_EXCEPTION, False), (EndOutcome.ABORTED, False)],
)
def test_heartbeat_protects_the_sites_of_a_completed_job_until_the_client_grace_is_over(rig, outcome, protected):
    job_id = rig.run_job()
    rig.sj_report(job_id, outcome)

    # Only the client jobs of a job that completed may end by themselves.
    assert _abort_jobs(_heartbeat(rig, "site-1", [job_id])) == (None if protected else [job_id])

    rig.clock.advance(LifecycleConfig().client_end_grace)
    assert _abort_jobs(_heartbeat(rig, "site-1", [job_id])) == [job_id]


@RIG_WATCHDOG
def test_reregistered_site_is_suspected_by_name(rig):
    job_id = rig.run_job()
    for site in rig.sites:
        _heartbeat(rig, site, [job_id])
    old_token = rig.token("site-1")

    rig.register("site-1")
    assert rig.token("site-1") != old_token
    reply = _heartbeat(rig, "site-1", [])

    # The new session of the site runs no client job: the job has lost what the old session ran.
    assert _abort_jobs(reply) is None
    assert rig.view(job_id).unhealthy == {"site-1": RosterReason.JOB_NOT_LISTED}
    assert _told_to_server_job(rig, job_id) == [("site-1", RosterReason.JOB_NOT_LISTED)]
    rig.stop(job_id)
    assert sorted(rig.told(f"cp:{TrainingTopic.ABORT}", job_id)) == ["site-1", "site-2"]


@RIG_WATCHDOG
def test_site_without_session_is_suspected_in_the_jobs_it_takes_part_in(make_rig):
    rig = make_rig(sites=("site-1", "site-2", "site-3"))
    with_site_2 = rig.run_job()
    without_site_2 = rig.run_job(**{JobMetaKey.DEPLOY_MAP.value: {"app": ["server", "site-1", "site-3"]}})
    ended = rig.run_job()
    rig.sj_report(ended, EndOutcome.COMPLETED)

    assert rig.server.logout_client(rig.token("site-2")).name == "site-2"

    assert rig.view(with_site_2).unhealthy == {"site-2": RosterReason.NO_SESSION}
    assert _told_to_server_job(rig, with_site_2) == [("site-2", RosterReason.NO_SESSION)]
    # A job that has its end cause loses no site any more.
    assert rig.view(without_site_2).unhealthy == {} and rig.view(ended).unhealthy == {}
    assert rig.view(ended).end_cause.status == RunStatus.FINISHED_COMPLETED


def test_dead_client_is_ignored_by_a_server_without_job_runner():
    server = _server_with_fake_engine()
    server.engine.job_runner = None

    server.notify_dead_client(_client("site-1"))


def _job_outcome_request(token, origin="site-1", **payload):
    return new_cell_message({CellMessageHeaderKeys.TOKEN: token, MessageHeaderKey.ORIGIN: origin}, payload)


@RIG_WATCHDOG
@pytest.mark.parametrize(
    "reason, lost_as",
    [
        (ClientEndReason.UNSAFE_JOB, RosterReason.UNSAFE_JOB),
        (ClientEndReason.RUNNER_FAILED, RosterReason.CJ_ENDED),
        (ClientEndReason.CRASHED, RosterReason.CJ_ENDED),
        (ClientEndReason.STOP_REQUESTED, RosterReason.CJ_ENDED),
    ],
)
def test_job_outcome_of_a_client_marks_the_site_lost_and_leaves_the_job_to_the_server_job(rig, reason, lost_as):
    job_id = rig.run_job()
    request = _job_outcome_request(
        rig.token("site-1"),
        **{
            JobOutcomeMsgKey.JOB_ID: job_id,
            JobOutcomeMsgKey.OUTCOME: EndOutcome.EXECUTION_EXCEPTION,
            JobOutcomeMsgKey.REASON: reason,
            JobOutcomeMsgKey.DETAIL: "what went wrong",
            JobOutcomeMsgKey.FINAL: True,
            JobOutcomeMsgKey.CODE: ProcessExitCode.EXCEPTION,
        },
    )

    reply = rig.server.process_job_outcome(request)

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    assert reply.payload == {JobOutcomeMsgKey.RESOURCE_REPORT_STATUS: RESOURCE_REPORT_NOT_PROVIDED}
    # The server parent ends no job for a client: the server job decides with the site policy of the job.
    assert rig.view(job_id).end_cause is None and rig.status(job_id) == RunStatus.RUNNING
    assert rig.view(job_id).unhealthy == {"site-1": lost_as}
    assert _told_to_server_job(rig, job_id) == [("site-1", lost_as)]
    assert rig.sent(f"sj:{AdminCommandNames.ABORT}") == [] and rig.sent(f"cp:{TrainingTopic.ABORT}") == []
    # The site said that its client job is gone: it is told to stop whatever it still lists.
    assert _abort_jobs(_heartbeat(rig, "site-1", [job_id])) == [job_id]


@pytest.mark.parametrize("final, expected_final", [(None, True), (True, True), (False, False)])
def test_job_outcome_reaches_the_job_runner_under_the_name_of_the_authenticated_client(final, expected_final, caplog):
    server = _server_with_fake_engine()
    caplog.set_level(logging.INFO, logger=server.logger.name)
    server.client_manager.is_from_authorized_client = MagicMock(return_value=True)
    server.client_manager.clients = {"token-1": Client("site-1", "token-1")}
    server.engine.job_runner.on_client_report.return_value = "accepted"
    report = {JobOutcomeMsgKey.PARTICIPANT_SUMMARY: b"{}"}
    payload = {
        JobOutcomeMsgKey.JOB_ID: "job-1",
        JobOutcomeMsgKey.OUTCOME: EndOutcome.ABORTED,
        JobOutcomeMsgKey.REASON: ClientEndReason.STOP_REQUESTED,
        JobOutcomeMsgKey.DETAIL: "stopped by the server",
        JobOutcomeMsgKey.RESOURCE_REPORT: report,
    }
    if final is not None:
        payload[JobOutcomeMsgKey.FINAL] = final

    reply = server.process_job_outcome(_job_outcome_request("token-1", origin="spoofed-name", **payload))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    assert reply.payload == {JobOutcomeMsgKey.RESOURCE_REPORT_STATUS: "accepted"}
    server.engine.job_runner.on_client_report.assert_called_once_with(
        "job-1", "site-1", ClientEndReason.STOP_REQUESTED, "aborted: stopped by the server", expected_final, report
    )
    # The server log says why the client job of the site ended.
    assert "job job-1: site site-1 ended (stop_requested): aborted: stopped by the server" in caplog.messages


@pytest.mark.parametrize(
    "token, payload, return_code",
    [
        ("token-1", "not a dict", F3ReturnCode.INVALID_REQUEST),
        ("token-1", {JobOutcomeMsgKey.OUTCOME: EndOutcome.COMPLETED}, F3ReturnCode.INVALID_REQUEST),
        ("token-of-no-session", {JobOutcomeMsgKey.JOB_ID: "job-1"}, F3ReturnCode.UNAUTHENTICATED),
        (None, {JobOutcomeMsgKey.JOB_ID: "job-1"}, F3ReturnCode.UNAUTHENTICATED),
    ],
)
def test_job_outcome_that_cannot_be_taken_does_not_reach_the_job_runner(token, payload, return_code):
    server = _server_with_fake_engine()
    server.client_manager.clients = {"token-1": Client("site-1", "token-1")}
    request = new_cell_message({CellMessageHeaderKeys.TOKEN: token, MessageHeaderKey.ORIGIN: "site-1"}, payload)

    reply = server.process_job_outcome(request)

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == return_code
    server.engine.job_runner.on_client_report.assert_not_called()


def _ended_log_lines(caplog):
    return [record.getMessage() for record in caplog.records if "ended (" in record.getMessage()]


@RIG_WATCHDOG
def test_job_outcome_with_a_huge_multi_line_detail_leaves_one_bounded_log_line_and_site_detail(rig, caplog):
    caplog.set_level(logging.INFO, logger=rig.server.logger.name)
    job_id = rig.run_job()
    detail = "Traceback (most recent call last):\r\n\tin a frame\n" * 25_000
    assert len(detail) >= 1_000_000
    request = _job_outcome_request(
        rig.token("site-1"),
        **{
            JobOutcomeMsgKey.JOB_ID: job_id,
            JobOutcomeMsgKey.OUTCOME: EndOutcome.EXECUTION_EXCEPTION,
            JobOutcomeMsgKey.REASON: f"{ClientEndReason.CRASHED}\nnot a line of its own",
            JobOutcomeMsgKey.DETAIL: detail,
        },
    )

    reply = rig.server.process_job_outcome(request)

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    # No reader of the job record shows the text of a site uncut, so the record itself is read.
    kept = rig.runner.registry._records[job_id].sites["site-1"].detail
    assert len(kept) == ProcessEndCause.MAX_DETAIL and kept.isprintable()
    assert kept.startswith("execution_exception: Traceback (most recent call last):   in a frame Traceback")
    # One report is one line of the server log, whatever line breaks its text carries.
    assert _ended_log_lines(caplog) == [f"job {job_id}: site site-1 ended (crashed not a line of its own): {kept}"]
    # The report itself is taken: the site said that its client job is gone.
    assert _abort_jobs(_heartbeat(rig, "site-1", [job_id])) == [job_id]


@RIG_WATCHDOG
@pytest.mark.parametrize(
    "no_text", [lambda job_id: [job_id], lambda job_id: job_id.encode(), lambda job_id: 7], ids=["list", "bytes", "int"]
)
def test_job_outcome_whose_job_id_is_no_text_is_refused(rig, caplog, no_text):
    caplog.set_level(logging.INFO, logger=rig.server.logger.name)
    job_id = rig.run_job()
    request = _job_outcome_request(
        rig.token("site-1"),
        **{
            JobOutcomeMsgKey.JOB_ID: no_text(job_id),
            JobOutcomeMsgKey.OUTCOME: EndOutcome.EXECUTION_EXCEPTION,
            JobOutcomeMsgKey.REASON: ClientEndReason.CRASHED,
        },
    )

    reply = rig.server.process_job_outcome(request)

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.INVALID_REQUEST
    assert _ended_log_lines(caplog) == []
    assert _abort_jobs(_heartbeat(rig, "site-1", [job_id])) is None


def test_job_outcome_fields_reach_the_job_runner_and_the_log_as_bounded_single_line_text(caplog):
    server = _server_with_fake_engine()
    caplog.set_level(logging.INFO, logger=server.logger.name)
    server.client_manager.is_from_authorized_client = MagicMock(return_value=True)
    server.client_manager.clients = {"token-1": Client("site-1", "token-1")}
    payload = {
        JobOutcomeMsgKey.JOB_ID: "job-1\nx" + "j" * 1000,
        JobOutcomeMsgKey.OUTCOME: ["no text"],
        JobOutcomeMsgKey.REASON: "r" * 1000,
        JobOutcomeMsgKey.DETAIL: {"no": "text"},
    }

    reply = server.process_job_outcome(_job_outcome_request("token-1", **payload))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    job_id, reason = "job-1 x" + "j" * 121, "r" * 64
    # A field that is no text reads as empty.
    server.engine.job_runner.on_client_report.assert_called_once_with(job_id, "site-1", reason, ": ", True, None)
    assert _ended_log_lines(caplog) == [f"job {job_id}: site site-1 ended ({reason}): : "]


def test_server_shutdown_stops_every_job_before_it_announces_the_end_of_the_system():
    server = _server_with_fake_engine()
    fl_ctx = MagicMock()
    server.engine.new_context.return_value.__enter__.return_value = fl_ctx
    server.shutdown_period = 0.0
    server.close = MagicMock()

    server.fl_shutdown()

    order = [name for name, _, _ in server.engine.mock_calls if name in ("job_runner.stop_all", "fire_event")]
    assert order == ["job_runner.stop_all", "fire_event"]
    server.engine.job_runner.stop_all.assert_called_once_with(StopSource.SERVER_SHUTDOWN, "server shutdown", fl_ctx)
    assert server.engine.fire_event.call_args.args[0] == EventType.SYSTEM_END
    server.close.assert_called_once_with()


def _sessions_seen_by_admission_wakes(server):
    """The names of the sites with a session, as the job runner finds them each time admission is woken."""
    seen = []
    server.engine.job_runner.wake_admission.side_effect = lambda: seen.append(
        sorted(client.name for client in server.client_manager.get_clients().values())
    )
    return seen


def test_register_wakes_admission():
    server = _server_with_request_contexts()
    sessions_at_wake = _sessions_seen_by_admission_wakes(server)

    reply = server.register_client(_register_request("site-a"))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    assert reply.payload[CellMessageHeaderKeys.TOKEN] == server.client_manager.get_client_from_name("site-a").token
    assert sessions_at_wake == [["site-a"]]


def test_register_is_served_before_the_job_runner_is_set():
    server = _server_with_request_contexts()
    server.engine.job_runner = None

    reply = server.register_client(_register_request("site-a"))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    assert server.client_manager.get_client_from_name("site-a") is not None


def test_heartbeat_reactivation_wakes_admission():
    server = _server_with_request_contexts()
    sessions_at_wake = _sessions_seen_by_admission_wakes(server)
    heartbeat = _heartbeat_request("site-a", "token-from-before-restart")

    reply = server.client_heartbeat(heartbeat)

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    assert sessions_at_wake == [["site-a"]]

    reply = server.client_heartbeat(heartbeat)

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    assert sessions_at_wake == [["site-a"]]


def test_rejected_heartbeat_does_not_wake_admission():
    server = _server_with_request_contexts()
    _register(server, "site-a")

    reply = server.client_heartbeat(_heartbeat_request("site-a", "token-of-no-session"))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.COMM_ERROR
    server.engine.job_runner.wake_admission.assert_not_called()


def test_superseded_token_heartbeat_changes_no_roster():
    server = _server_with_request_contexts()
    superseded = _register(server, "site-a")
    current = _register(server, "site-a")
    server.set_admin_server(MagicMock())

    reply = server.client_heartbeat(_heartbeat_request("site-a", superseded.token, job_ids=["job-of-no-server"]))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.COMM_ERROR
    server.admin_server.client_heartbeat.assert_not_called()
    server.engine.job_runner.observe_site_heartbeat.assert_not_called()
    assert server.client_manager.clients == {current.token: current}
    assert reply.get_header(CellMessageHeaderKeys.ABORT_JOBS) == ["job-of-no-server"]


def test_heartbeat_name_must_match_token():
    server = _server_with_request_contexts()
    sender = _client("site-a", silent_for=60.0)
    named = _client("site-b", silent_for=60.0)
    with server.client_manager.lock:
        _add_sessions(server.client_manager, sender, named)
    last_heard = (sender.last_connect_time, named.last_connect_time)
    server.set_admin_server(MagicMock())

    reply = server.client_heartbeat(_heartbeat_request("site-b", sender.token))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.COMM_ERROR
    assert reply.get_header(MessageHeaderKey.ERROR) == "token is not registered to client site-b"
    server.admin_server.client_heartbeat.assert_not_called()
    assert (sender.last_connect_time, named.last_connect_time) == last_heard


def test_reactivation_restores_site_config():
    server = _server_with_request_contexts()

    reply = server.client_heartbeat(_heartbeat_request("site-a", "token-from-before-restart", SITE_CONFIG))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    client = server.client_manager.get_client_from_name("site-a")
    assert client.token == "token-from-before-restart"
    assert client.get_site_config() == SITE_CONFIG
    assert client.to_dict()[ClientDictKey.SITE_CONFIG] == SITE_CONFIG


@pytest.mark.parametrize(
    "site_config",
    [
        ["allow_log_streaming"],
        {"labels": {"us-east"}},
        {"blob": "a" * FederatedServer._SITE_CONFIG_MAX_SERIALIZED_BYTES},
    ],
    ids=["not-a-dict", "not-json-serializable", "oversized"],
)
def test_reactivation_drops_site_config_that_fails_validation(site_config):
    server = _server_with_request_contexts()

    reply = server.client_heartbeat(_heartbeat_request("site-a", "token-from-before-restart", site_config))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    client = server.client_manager.get_client_from_name("site-a")
    assert client.token == "token-from-before-restart"
    assert client.get_site_config() is None


def test_heartbeat_of_a_live_session_does_not_read_site_config():
    server = _server_with_request_contexts()
    client = _client("site-a")
    client.set_site_config(SITE_CONFIG)
    with server.client_manager.lock:
        _add_sessions(server.client_manager, client)

    with patch.object(server, "_get_validated_site_config", wraps=server._get_validated_site_config) as validate:
        reply = server.client_heartbeat(
            _heartbeat_request("site-a", client.token, {"allow_log_streaming": True, "labels": {"region": "eu-west"}})
        )

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    validate.assert_not_called()
    assert server.client_manager.get_client_from_name("site-a").get_site_config() == SITE_CONFIG


def test_session_removed_while_its_heartbeat_is_handled_is_reactivated_with_site_config(monkeypatch):
    server = _server_with_request_contexts()
    removed = _client("site-a")
    with server.client_manager.lock:
        _add_sessions(server.client_manager, removed)
    locked_step = server.client_manager.heartbeat

    def remove_session_first(*args, **kwargs):
        server.client_manager.remove_client(removed.token)
        return locked_step(*args, **kwargs)

    monkeypatch.setattr(server.client_manager, "heartbeat", remove_session_first)

    reply = server.client_heartbeat(_heartbeat_request("site-a", removed.token, SITE_CONFIG))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    reactivated = server.client_manager.get_client_from_name("site-a")
    assert reactivated is not removed
    assert reactivated.get_site_config() == SITE_CONFIG


@pytest.mark.parametrize("origin", ["site-a", "relay-1.site-a", "site-a.job"])
def test_unmapped_signed_token_cannot_authorize_application_traffic(auth_server, origin):
    server, private_key = auth_server
    request = new_cell_message(
        {
            MessageHeaderKey.ORIGIN: origin,
            MessageHeaderKey.DESTINATION: "server.job-a",
            MessageHeaderKey.CHANNEL: "collab",
            CellMessageHeaderKeys.CLIENT_NAME: "site-a",
            CellMessageHeaderKeys.TOKEN: "unmapped",
            CellMessageHeaderKeys.TOKEN_SIGNATURE: sign_content("site-aunmapped", private_key),
        },
        None,
    )
    request.set_prop(MessagePropKey.ENDPOINT, Endpoint(origin))
    reply = server._validate_auth_headers(request)
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED


@pytest.mark.parametrize("disconnected", [False, True])
def test_registration_reply_retains_live_token_or_rejects_disconnected_transport(disconnected):
    server = object.__new__(FederatedServer)
    server.logger = MagicMock()
    server.engine = MagicMock()
    context = FLContext()
    server.engine.new_context.return_value = nullcontext(context)
    server.client_manager = MagicMock()
    client = Client("relay-1", "proposed-token")
    client.set_fqcn("relay-1")
    server.client_manager.authenticate.return_value = client
    server.ssid = "session"
    server.sign_auth_token = MagicMock(return_value="signature")
    server._generate_reply = lambda headers, payload, fl_ctx: payload
    server._non_regular_auth_clients = NonRegularAuthRegistry()
    peer = Endpoint("relay-1")
    server._non_regular_auth_clients.register("relay-1", "live-token", "relay-1", peer)
    if disconnected:
        peer.state = EndpointState.DISCONNECTED
        server._non_regular_auth_clients.state_change(peer)
    request = new_cell_message(
        {CellMessageHeaderKeys.CLIENT_NAME: "relay-1", CellMessageHeaderKeys.CLIENT_TYPE: ClientType.RELAY}, Shareable()
    )
    request.set_prop(MessagePropKey.ENDPOINT, peer)
    result = server.register_client(request)
    if disconnected:
        assert result.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
        server.sign_auth_token.assert_not_called()
        assert server._non_regular_auth_clients.resolve("relay-1", "live-token") is None
        return
    assert result[CellMessageHeaderKeys.TOKEN] == "live-token"
    assert result[CellMessageHeaderKeys.SSID] == "session"
    server.sign_auth_token.assert_called_once_with("relay-1", "live-token")
    assert server._non_regular_auth_clients.resolve("relay-1", "live-token") == "relay-1"
    assert server._non_regular_auth_clients.resolve("relay-1", "proposed-token") is None
