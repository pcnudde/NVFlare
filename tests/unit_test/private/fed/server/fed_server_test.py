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

from nvflare.apis.client import Client, ClientDictKey, ClientPropKey
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import (
    ConnPropKey,
    FLContextKey,
    MachineStatus,
    ReservedKey,
    RunProcessKey,
    SecureTrainConst,
    ServerCommandKey,
    ServerCommandNames,
)
from nvflare.apis.fl_context import FLContext, FLContextManager
from nvflare.apis.job_def import JobMetaKey, RunStatus
from nvflare.apis.job_launcher_spec import JobReturnCode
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
    ClientRegMsgKey,
    ClientType,
    JobOutcomeMsgKey,
    new_cell_message,
)
from nvflare.private.fed.authenticator import MISSING_CLIENT_FQCN
from nvflare.private.fed.server import fed_server
from nvflare.private.fed.server.auth_registry import NonRegularAuthRegistry
from nvflare.private.fed.server.client_manager import ClientManager
from nvflare.private.fed.server.fed_server import DEFAULT_SERVICE_SESSION_ID, BaseServer, FederatedServer
from nvflare.private.fed.server.job_roster import JobRoster, RosterReason, SiteStatus
from nvflare.private.fed.server.server_command_agent import ServerCommandAgent
from nvflare.private.fed.server.server_commands import GetTaskCommand
from nvflare.private.fed.server.server_engine import ServerEngine
from nvflare.private.fed.server.server_json_config import ServerJsonConfigurator
from nvflare.private.fed.server.server_runner import ServerRunner
from nvflare.private.fed.utils.end_cause import EndOutcome, EndReason
from tests.timing_utils import WAIT_TIMEOUT, ObservedLock, ThreadGroup, join_thread, wait_for


def assert_client_outcome_unresolved(job_runner):
    job_runner.resolve_client_outcome.assert_not_called()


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
    server.lock = Lock()
    client = Client("site-1", "test-token")
    server.client_manager = SimpleNamespace(clients={client.token: client})
    server.engine = MagicMock()
    server.engine.run_processes = {"job-a": {RunProcessKey.PARTICIPANTS: server.client_manager.clients}}
    server.engine.exception_run_processes = {}
    server._set_job_aborted = MagicMock()
    return server


def _parent_command(origin, peer, command=ServerCommandNames.GET_CLIENTS, job_id="job-a", execution_error=False):
    request = new_cell_message(
        {
            MessageHeaderKey.ORIGIN: origin,
            MessageHeaderKey.TOPIC: command,
            CellMessageHeaderKeys.JOB_ID: job_id,
            CellMessageHeaderKeys.CLIENT_NAME: "site-1",
            CellMessageHeaderKeys.TOKEN: "test-token",
        },
        {"execution_error": execution_error},
    )
    if peer:
        request.set_prop(MessagePropKey.ENDPOINT, Endpoint(peer))
    return request


@pytest.mark.parametrize("active", [True, False])
@pytest.mark.parametrize(
    "site,origin,peer,full_clients",
    [
        ("site-1", "server.job-a", "server.job-a", True),
        ("site-1", "site-1.job-a", "site-1.job-a", False),
        ("site-1", "site-1.job-a", "site-1", False),
        ("relay.site-1", "relay.site-1.job-a", "relay.site-1", False),
        ("relay.site-1", "relay.site-1.job-a", "relay", False),
    ],
)
def test_parent_get_clients_preserves_role_and_job_presence(
    parent_command_server, site, origin, peer, full_clients, active
):
    server = parent_command_server
    server.client_manager.clients["test-token"].set_fqcn(site)
    if not active:
        server.engine.run_processes.clear()

    reply = server._listen_command(_parent_command(origin, peer))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    assert reply.payload[ServerCommandKey.JOB_ID] == "job-a"
    clients = reply.payload[ServerCommandKey.CLIENTS]
    if not active:
        assert clients is None
    elif full_clients:
        assert clients is server.client_manager.clients
    else:
        assert clients == {}


@pytest.mark.parametrize("server_runs_job", [True, False])
def test_client_job_get_clients_is_answered_by_the_job_lookup_a_server_can_replace(
    parent_command_server, server_runs_job
):
    server = parent_command_server
    server.client_manager.clients["test-token"].set_fqcn("site-1")
    # The server job table says the opposite of the lookup: the two origins must not share an answer.
    if server_runs_job:
        server.engine.run_processes.clear()
    server._cj_job_exists = MagicMock(return_value=server_runs_job)

    client_job_reply = server._listen_command(_parent_command("site-1.job-a", "site-1.job-a"))

    assert client_job_reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    assert client_job_reply.payload == {
        ServerCommandKey.JOB_ID: "job-a",
        ServerCommandKey.CLIENTS: {} if server_runs_job else None,
    }
    server._cj_job_exists.assert_called_once_with("job-a")

    server_job_reply = server._listen_command(_parent_command("server.job-a", "server.job-a"))

    assert server_job_reply.payload[ServerCommandKey.CLIENTS] is (
        None if server_runs_job else server.client_manager.clients
    )
    server._cj_job_exists.assert_called_once()


@pytest.mark.parametrize(
    "origin,peer,job_id",
    [
        ("site-1.job-b", "site-1.job-b", "job-a"),
        ("server.job-b", "server.job-b", "job-a"),
        ("site-1", "site-1", "job-a"),
        ("server.job-a", "site-1.job-a", "job-a"),
        ("server.job-a", "server.job-b", "job-a"),
        ("server", "site-1", "job-a"),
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

    reply = server._listen_command(_parent_command(origin, peer, command, job_id, execution_error=True))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
    assert reply.payload is None
    assert set(server.engine.run_processes["job-a"]) == {RunProcessKey.PARTICIPANTS}
    assert server.engine.exception_run_processes == {}
    server.engine.abort_app_on_server.assert_not_called()
    server._set_job_aborted.assert_not_called()


@pytest.mark.parametrize("command", [ServerCommandNames.UPDATE_RUN_STATUS, ServerCommandNames.HEARTBEAT])
def test_client_job_cannot_report_server_job_lifecycle(parent_command_server, command):
    reply = parent_command_server._listen_command(_parent_command("site-1.job-a", "site-1.job-a", command))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
    assert set(parent_command_server.engine.run_processes["job-a"]) == {RunProcessKey.PARTICIPANTS}
    parent_command_server.engine.abort_app_on_server.assert_not_called()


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
    parent_command_server.engine.abort_app_on_server.assert_not_called()


@pytest.mark.parametrize("execution_error", [False, True])
def test_server_job_can_update_its_own_status(parent_command_server, execution_error):
    server = parent_command_server
    request = _parent_command(
        "server.job-a", "server.job-a", ServerCommandNames.UPDATE_RUN_STATUS, execution_error=execution_error
    )

    reply = server._listen_command(request)

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    info = server.engine.run_processes["job-a"]
    assert info[RunProcessKey.PROCESS_FINISHED] is True
    assert info.get(RunProcessKey.PROCESS_EXE_ERROR, False) is execution_error
    assert ("job-a" in server.engine.exception_run_processes) is execution_error


@pytest.mark.parametrize("origin", ["server.job-a", "server"])
@pytest.mark.parametrize("active", [True, False])
def test_parent_accepts_server_job_and_simulator_self_heartbeat(parent_command_server, origin, active):
    server = parent_command_server
    if not active:
        server.engine.run_processes.clear()

    reply = server._listen_command(_parent_command(origin, origin, ServerCommandNames.HEARTBEAT))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    if active:
        server.engine.abort_app_on_server.assert_not_called()
        server._set_job_aborted.assert_not_called()
    else:
        server.engine.abort_app_on_server.assert_called_once_with("job-a")
        server._set_job_aborted.assert_called_once_with("job-a")


@pytest.mark.parametrize("held_by_another_thread", [False, True])
def test_base_server_close_leaves_lock_alone(held_by_another_thread, caplog):
    server = BaseServer()
    caplog.set_level(logging.INFO, logger=server.logger.name)
    holding = Event()
    release = Event()

    def hold_lock():
        with server.lock:
            holding.set()
            assert release.wait(WAIT_TIMEOUT), "holder was never released"

    with ThreadGroup(release) as threads:
        if held_by_another_thread:
            threads.start(hold_lock)
            assert holding.wait(WAIT_TIMEOUT), "holder did not take the server lock"

        assert server.close() == 0
        assert server.lock.locked() == held_by_another_thread

    assert not server.lock.locked()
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


def _server_job(monkeypatch, job_id, run, job_meta=None):
    """A server job process on its real engine, with three sites, whose runner only does what ``run`` does.

    Returns: (server, runner, run manager, the three clients)
    """
    monkeypatch.setattr(fed_server, "Workspace", MagicMock())
    server = FederatedServer(project_name="project", args=SimpleNamespace(set=[], workspace=None, config_folder=""))
    clients = [Client(f"site-{i}", f"token-{i}") for i in (1, 2, 3)]
    server.client_manager.set_clients({client.token: client for client in clients})
    run_manager = MagicMock()
    run_manager.new_context.side_effect = FLContextManager(
        engine=server.engine,
        identity_name="server",
        job_id=job_id,
        private_stickers={FLContextKey.JOB_META: job_meta or {}},
    ).new_context
    server.create_run_manager = MagicMock(return_value=run_manager)
    runner = MagicMock(spec=ServerRunner)
    runner.run.side_effect = lambda: run(server)
    monkeypatch.setattr(fed_server, "ServerRunner", MagicMock(return_value=runner))
    return server, runner, run_manager, clients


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
    "job_meta, lost, expected_cause",
    [
        pytest.param(
            {JobMetaKey.MIN_CLIENTS: 1, JobMetaKey.MANDATORY_CLIENTS: ["site-2"]},
            ["site-1", "site-2"],
            _site_policy_violated("required site(s) lost: ['site-2']"),
            id="required_site",
        ),
        pytest.param(
            {JobMetaKey.MIN_CLIENTS: 2},
            ["site-1", "site-3"],
            _site_policy_violated("1 usable site(s) < min_sites 2; lost: ['site-1', 'site-3']"),
            id="min_sites",
        ),
        pytest.param(
            {JobMetaKey.MIN_CLIENTS: 1, JobMetaKey.MANDATORY_CLIENTS: ["site-2"]},
            ["site-1", "site-3"],
            _WORKFLOWS_DONE,
            id="tolerated",
        ),
    ],
)
def test_start_run_judges_a_lost_site_by_the_site_policy_of_the_job_meta(monkeypatch, job_meta, lost, expected_cause):
    """With a parent process, sites that the parent reports lost end the run only when the job meta rules it out.

    Each violation comes with the second loss: the policy of the job meta tolerates the first one. The run ends
    as completed after its reports, so a loss that does not stop it shows as that cause.
    """

    def run(server):
        for site in lost:
            server.engine.job_roster.report_suspect(site, RosterReason.CJ_ENDED)
        server.end_cause.set(*_WORKFLOWS_DONE)

    server, runner, run_manager, _ = _server_job(monkeypatch, "job-1", run, job_meta)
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
        server.lock = MagicMock()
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
        server.client_manager = SimpleNamespace(clients={client.token: client})
        fl_ctx = MagicMock()
        fl_ctx.get_engine.return_value = engine
        engine.new_context = MagicMock(return_value=nullcontext(fl_ctx))
        engine.dispatch = MagicMock(return_value=Shareable())
        engine.job_roster = roster = MagicMock(spec=JobRoster)
        request_cb = self._registered_request_cb(cell, channel)

        def return_code_for(ssid):
            headers = {
                MessageHeaderKey.TOPIC: topic,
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

    def test_heart_beat_abort_jobs(self):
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

            request = new_cell_message(
                {
                    CellMessageHeaderKeys.TOKEN: "token",
                    CellMessageHeaderKeys.SSID: "ssid",
                    CellMessageHeaderKeys.CLIENT_NAME: "client_name",
                    CellMessageHeaderKeys.PROJECT_NAME: "task_name",
                    CellMessageHeaderKeys.JOB_IDS: ["extra_job"],
                },
                Shareable(),
            )

            result = server.client_heartbeat(request)
            assert result.get_header(CellMessageHeaderKeys.ABORT_JOBS, []) == ["extra_job"]

    @pytest.mark.parametrize(
        "run_processes, exception_run_processes, expected",
        [
            ({"job1": {}}, {}, []),
            ({}, {}, []),
            ({}, {"job1": {}}, ["job1"]),
        ],
        ids=["server-running", "awaiting-client-outcome", "server-failed"],
    )
    def test_sync_client_jobs_keeps_outcome_barrier_only_without_terminal_server_failure(
        self, run_processes, exception_run_processes, expected
    ):
        with (
            patch("nvflare.private.fed.server.fed_server.ServerEngine"),
            patch("nvflare.private.fed.server.fed_server.ConfigService.get_bool_var", return_value=True),
        ):
            server = FederatedServer(
                project_name="project_name",
                min_num_clients=1,
                max_num_clients=10,
                cmd_modules=None,
                heart_beat_timeout=600,
                args=MagicMock(),
                secure_train=False,
            )
            server.engine.run_processes = run_processes
            server.engine.exception_run_processes = exception_run_processes
            server.engine.job_runner.get_client_outcome_jobs.return_value = {"job1"}
            request = new_cell_message({CellMessageHeaderKeys.JOB_IDS: ["job1"]}, Shareable())

            assert server._sync_client_jobs(request, "token-1") == expected
            if exception_run_processes:
                client = MagicMock()
                client.name = "C1"
                server.client_manager.clients = {"token-1": client}
                server.engine.job_runner.is_client_outcome_pending.return_value = True
                request = new_cell_message({CellMessageHeaderKeys.JOB_IDS: []}, Shareable())

                assert server._sync_client_jobs(request, "token-1") == []
                server.engine.job_runner.fail_run.assert_not_called()
                server.engine.job_runner.resolve_client_outcome.assert_called_once_with("job1", "C1")

    def test_set_job_aborted_marks_runner_without_publishing_status(self):
        server = object.__new__(FederatedServer)
        server.logger = MagicMock()
        server.engine = MagicMock()

        job_manager = MagicMock()
        server.engine.get_component.return_value = job_manager
        job_manager.get_job.return_value = MagicMock(meta={JobMetaKey.STATUS: RunStatus.RUNNING})

        fl_ctx = MagicMock()
        server.engine.new_context.return_value = nullcontext(fl_ctx)
        server.engine.job_runner.mark_run_aborted.return_value = ""

        server._set_job_aborted("job-1")

        server.engine.job_runner.mark_run_aborted.assert_called_once_with("job-1", fl_ctx)
        job_manager.set_status.assert_not_called()

    def test_sync_client_jobs_legacy_reports_missing_immediately(self):
        with (
            patch("nvflare.private.fed.server.fed_server.ServerEngine"),
            patch("nvflare.private.fed.server.fed_server.ConfigService.get_bool_var", return_value=False),
        ):
            server = FederatedServer(
                project_name="project_name",
                min_num_clients=1,
                max_num_clients=10,
                cmd_modules=None,
                heart_beat_timeout=600,
                args=MagicMock(),
                secure_train=False,
            )

            token = "token-1"
            client = MagicMock()
            client.name = "C1"
            server.engine.run_processes = {"job1": {RunProcessKey.PARTICIPANTS: {token: client}}}
            server.engine.notify_dead_job = MagicMock()

            no_job_request = new_cell_message({CellMessageHeaderKeys.JOB_IDS: []}, Shareable())
            server._sync_client_jobs(no_job_request, token)

            server.engine.notify_dead_job.assert_called_once_with("job1", "C1", "missing job on client")

    def test_sync_client_jobs_reports_missing_only_after_prior_seen_when_enabled(self):
        with (
            patch("nvflare.private.fed.server.fed_server.ServerEngine"),
            patch("nvflare.private.fed.server.fed_server.ConfigService.get_bool_var", return_value=True),
        ):
            server = FederatedServer(
                project_name="project_name",
                min_num_clients=1,
                max_num_clients=10,
                cmd_modules=None,
                heart_beat_timeout=600,
                args=MagicMock(),
                secure_train=False,
            )

            token = "token-1"
            client = MagicMock()
            client.name = "C1"
            server.engine.run_processes = {"job1": {RunProcessKey.PARTICIPANTS: {token: client}}}
            server.engine.notify_dead_job = MagicMock()

            no_job_request = new_cell_message({CellMessageHeaderKeys.JOB_IDS: []}, Shareable())
            server._sync_client_jobs(no_job_request, token)
            server.engine.notify_dead_job.assert_not_called()

            job_present_request = new_cell_message({CellMessageHeaderKeys.JOB_IDS: ["job1"]}, Shareable())
            server._sync_client_jobs(job_present_request, token)
            server.engine.notify_dead_job.assert_not_called()

            server._sync_client_jobs(no_job_request, token)
            server.engine.notify_dead_job.assert_called_once_with("job1", "C1", "missing job on client")

    def test_sync_client_jobs_default_requires_prior_report(self):
        """Default behaviour (require_previous_report=True) must not fire on the
        first missing-job heartbeat — no config override needed."""
        with (
            patch("nvflare.private.fed.server.fed_server.ServerEngine"),
            patch("nvflare.private.fed.server.fed_server.ConfigService.get_bool_var", return_value=True),
        ):
            server = FederatedServer(
                project_name="project_name",
                min_num_clients=1,
                max_num_clients=10,
                cmd_modules=None,
                heart_beat_timeout=600,
                args=MagicMock(),
                secure_train=False,
            )

            token = "token-1"
            client = MagicMock()
            client.name = "C1"
            server.engine.run_processes = {"job1": {RunProcessKey.PARTICIPANTS: {token: client}}}
            server.engine.notify_dead_job = MagicMock()

            # First heartbeat: client says it has no job1 — should NOT fire yet
            no_job_request = new_cell_message({CellMessageHeaderKeys.JOB_IDS: []}, Shareable())
            server._sync_client_jobs(no_job_request, token)
            server.engine.notify_dead_job.assert_not_called()

    def test_sync_client_jobs_tracking_in_server_attr_not_job_info(self):
        """Positive observations must be recorded in server._job_reported_clients,
        NOT injected into the job_info dict."""
        with (
            patch("nvflare.private.fed.server.fed_server.ServerEngine"),
            patch("nvflare.private.fed.server.fed_server.ConfigService.get_bool_var", return_value=True),
        ):
            server = FederatedServer(
                project_name="project_name",
                min_num_clients=1,
                max_num_clients=10,
                cmd_modules=None,
                heart_beat_timeout=600,
                args=MagicMock(),
                secure_train=False,
            )

            token = "token-1"
            client = MagicMock()
            client.name = "C1"
            job_info = {RunProcessKey.PARTICIPANTS: {token: client}}
            server.engine.run_processes = {"job1": job_info}
            server.engine.notify_dead_job = MagicMock()

            # Positive observation heartbeat
            job_present_request = new_cell_message({CellMessageHeaderKeys.JOB_IDS: ["job1"]}, Shareable())
            server._sync_client_jobs(job_present_request, token)

            # Token recorded in server attribute
            assert "job1" in server._job_reported_clients
            assert token in server._job_reported_clients["job1"]

            # NOT injected into job_info dict
            assert "_reported_clients" not in job_info

    def test_sync_client_jobs_cleans_up_stale_job_tracking(self):
        """When a job is removed from run_processes the corresponding tracking
        entry in _job_reported_clients must be purged on the next sync call."""
        with (
            patch("nvflare.private.fed.server.fed_server.ServerEngine"),
            patch("nvflare.private.fed.server.fed_server.ConfigService.get_bool_var", return_value=True),
        ):
            server = FederatedServer(
                project_name="project_name",
                min_num_clients=1,
                max_num_clients=10,
                cmd_modules=None,
                heart_beat_timeout=600,
                args=MagicMock(),
                secure_train=False,
            )

            token = "token-1"
            client = MagicMock()
            client.name = "C1"
            server.engine.run_processes = {"job1": {RunProcessKey.PARTICIPANTS: {token: client}}}
            server.engine.notify_dead_job = MagicMock()

            # Positive observation — entry created in _job_reported_clients
            job_present = new_cell_message({CellMessageHeaderKeys.JOB_IDS: ["job1"]}, Shareable())
            server._sync_client_jobs(job_present, token)
            assert "job1" in server._job_reported_clients

            # Job finishes — removed from run_processes
            server.engine.run_processes = {}

            # Next sync call for any client should purge the stale entry
            other_request = new_cell_message({CellMessageHeaderKeys.JOB_IDS: []}, Shareable())
            server._sync_client_jobs(other_request, token)
            assert "job1" not in server._job_reported_clients

            # A client that no longer has a barrier-only job cannot report again.
            server.client_manager.clients = {token: client}
            server.engine.job_runner.get_client_outcome_jobs.return_value = {"job1"}
            server.engine.job_runner.is_client_outcome_pending.return_value = True
            fl_ctx = MagicMock()
            server.engine.new_context.return_value = nullcontext(fl_ctx)
            server._sync_client_jobs(other_request, token)
            server.engine.job_runner.fail_run.assert_called_once_with(
                "job1", ProcessExitCode.INFRASTRUCTURE_ERROR, fl_ctx
            )
            server.engine.job_runner.resolve_client_outcome.assert_called_once_with("job1", "C1")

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

            server.client_heartbeat(request)

            client = server.client_manager.clients["token-from-before-restart"]
            assert client.get_prop(ClientPropKey.ORG) == "org_a"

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
        server.engine.job_runner.resolve_client_outcome.assert_not_called()
        server.engine.job_runner.fail_run.assert_not_called()
        server.engine.job_runner.stop_run.assert_not_called()

    def test_process_job_outcome_stops_run_for_reported_unsafe_client_failure(self):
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

            server.client_manager.is_from_authorized_client = MagicMock(return_value=True)
            server.client_manager.clients = {"token-1": MagicMock(name="site-1")}
            server.client_manager.clients["token-1"].name = "site-1"
            server.engine.job_runner.is_client_outcome_pending.return_value = True
            fl_ctx = MagicMock()
            server.engine.new_context.return_value = nullcontext(fl_ctx)
            server.engine.job_runner.stop_run = MagicMock()
            server.engine.job_runner.fail_run = MagicMock()

            request = new_cell_message(
                {
                    CellMessageHeaderKeys.TOKEN: "token-1",
                    MessageHeaderKey.ORIGIN: "site-1",
                },
                {
                    JobOutcomeMsgKey.JOB_ID: "job-1",
                    JobOutcomeMsgKey.CODE: ProcessExitCode.UNSAFE_COMPONENT,
                    JobOutcomeMsgKey.REASON: "fatal client failure",
                },
            )

            server.process_job_outcome(request)

            server.engine.job_runner.stop_run.assert_called_once_with("job-1", fl_ctx)
            server.engine.job_runner.fail_run.assert_not_called()
            server.engine.job_runner.resolve_client_outcome.assert_called_once_with("job-1", "site-1")

    @pytest.mark.parametrize(
        "failure_code, expected_code",
        [
            (ProcessExitCode.CONFIG_ERROR, ProcessExitCode.EXCEPTION),
            (ProcessExitCode.EXCEPTION, ProcessExitCode.EXCEPTION),
            (ProcessExitCode.INFRASTRUCTURE_ERROR, ProcessExitCode.INFRASTRUCTURE_ERROR),
            (JobReturnCode.ABORTED, JobReturnCode.ABORTED),
        ],
    )
    def test_process_job_outcome_fails_run_for_reported_client_failures(self, failure_code, expected_code):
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

            server.client_manager.is_from_authorized_client = MagicMock(return_value=True)
            server.client_manager.clients = {"token-1": MagicMock(name="site-1")}
            server.client_manager.clients["token-1"].name = "site-1"
            server.engine.job_runner.is_client_outcome_pending.return_value = True
            fl_ctx = MagicMock()
            server.engine.new_context.return_value = nullcontext(fl_ctx)
            server.engine.job_runner.stop_run = MagicMock()
            server.engine.job_runner.fail_run = MagicMock()
            server.engine.job_runner.fail_run.side_effect = lambda *_: assert_client_outcome_unresolved(
                server.engine.job_runner
            )

            request = new_cell_message(
                {
                    CellMessageHeaderKeys.TOKEN: "token-1",
                    MessageHeaderKey.ORIGIN: "site-1",
                },
                {
                    JobOutcomeMsgKey.JOB_ID: "job-1",
                    JobOutcomeMsgKey.CODE: failure_code,
                    JobOutcomeMsgKey.REASON: "fatal client failure",
                },
            )

            server.process_job_outcome(request)

            server.engine.job_runner.fail_run.assert_called_once_with("job-1", expected_code, fl_ctx)
            server.engine.job_runner.stop_run.assert_not_called()
            server.engine.job_runner.resolve_client_outcome.assert_called_once_with("job-1", "site-1")

    @pytest.mark.parametrize(
        "return_code", [JobReturnCode.SUCCESS, JobReturnCode.EXECUTION_ERROR, JobReturnCode.UNKNOWN]
    )
    def test_process_job_outcome_resolves_non_failure_result_without_failing_run(self, return_code):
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

            server.client_manager.is_from_authorized_client = MagicMock(return_value=True)
            server.client_manager.clients = {"token-1": MagicMock(name="site-1")}
            server.client_manager.clients["token-1"].name = "site-1"
            server.engine.job_runner.is_client_outcome_pending.return_value = True
            server.engine.job_runner.stop_run = MagicMock()
            server.engine.job_runner.fail_run = MagicMock()

            request = new_cell_message(
                {
                    CellMessageHeaderKeys.TOKEN: "token-1",
                    MessageHeaderKey.ORIGIN: "site-1",
                },
                {
                    JobOutcomeMsgKey.JOB_ID: "job-1",
                    JobOutcomeMsgKey.CODE: return_code,
                    JobOutcomeMsgKey.REASON: None,
                },
            )

            # Clients send the report on the wire topic "report_job_failure". Exercise dispatch
            # through the registered callback so the wire contract is covered.
            server.cell = MagicMock()
            with patch("nvflare.private.fed.server.fed_server.threading.Thread"):
                server._register_cellnet_cbs()
            server.cell.register_request_cb.assert_any_call(
                channel=CellChannel.SERVER_MAIN,
                topic=CellChannelTopic.REPORT_JOB_OUTCOME,
                cb=server.process_job_outcome,
            )
            outcome_cb = next(
                call.kwargs["cb"]
                for call in server.cell.register_request_cb.call_args_list
                if call.kwargs["topic"] == "report_job_failure"
            )
            result = outcome_cb(request)

            assert result.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
            server.engine.job_runner.fail_run.assert_not_called()
            server.engine.job_runner.stop_run.assert_not_called()
            server.engine.job_runner.is_client_outcome_pending.return_value = False
            result = server.process_job_outcome(request)
            assert result.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
            server.engine.job_runner.resolve_client_outcome.assert_called_once_with("job-1", "site-1")

    def test_process_job_outcome_binds_resource_report_to_authenticated_client(self):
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
            server.client_manager.is_from_authorized_client = MagicMock(return_value=True)
            client = MagicMock()
            client.name = "site-1"
            server.client_manager.clients = {"token-1": client}
            server.engine.job_runner.is_client_outcome_pending.return_value = True
            server.engine.job_runner.accept_client_resource_report.return_value = "accepted"
            report = {JobOutcomeMsgKey.PARTICIPANT_SUMMARY: b"{}"}
            request = new_cell_message(
                {CellMessageHeaderKeys.TOKEN: "token-1", MessageHeaderKey.ORIGIN: "spoofed-name"},
                {
                    JobOutcomeMsgKey.JOB_ID: "job-1",
                    JobOutcomeMsgKey.CODE: 0,
                    JobOutcomeMsgKey.REASON: "",
                    JobOutcomeMsgKey.RESOURCE_REPORT: report,
                },
            )

            reply = server.process_job_outcome(request)

            server.engine.job_runner.accept_client_resource_report.assert_called_once_with("job-1", "site-1", report)
            assert reply.payload == {JobOutcomeMsgKey.RESOURCE_REPORT_STATUS: "accepted"}

            server.engine.job_runner.resolve_client_outcome.reset_mock()
            server.engine.job_runner.accept_client_resource_report.side_effect = RuntimeError("write failed")
            reply = server.process_job_outcome(request)

            assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
            assert reply.payload == {JobOutcomeMsgKey.RESOURCE_REPORT_STATUS: "server_error"}
            server.engine.job_runner.resolve_client_outcome.assert_called_once_with("job-1", "site-1")

    def test_notify_dead_client_fails_barrier_only_job(self):
        server = object.__new__(FederatedServer)
        server.logger = MagicMock()
        server.engine = MagicMock()
        server.engine.run_processes = {}
        server.engine.job_runner.get_client_outcome_jobs.return_value = {"job-1"}
        server.engine.job_runner.is_client_outcome_pending.return_value = True
        fl_ctx = MagicMock()
        server.engine.new_context.return_value = nullcontext(fl_ctx)
        client = MagicMock()
        client.name = "site-1"

        server.notify_dead_client(client)

        server.engine.job_runner.fail_run.assert_called_once_with("job-1", ProcessExitCode.INFRASTRUCTURE_ERROR, fl_ctx)
        server.engine.job_runner.resolve_client_outcome.assert_called_once_with("job-1", "site-1")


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
