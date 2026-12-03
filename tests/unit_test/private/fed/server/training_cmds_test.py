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

from unittest.mock import MagicMock

import pytest

from nvflare.apis.fl_constant import AdminCommandNames
from nvflare.apis.job_def import RunStatus
from nvflare.apis.job_launcher_spec import JobReturnCode
from nvflare.fuel.hci.conn import Connection
from nvflare.fuel.hci.proto import MetaKey, MetaStatusValue
from nvflare.fuel.hci.server.authz import PreAuthzReturnCode
from nvflare.fuel.hci.server.constants import ConnProps
from nvflare.fuel.sec.admin_audit import AdminContext, audit_context
from nvflare.private.defs import TrainingTopic
from nvflare.private.fed.server import training_cmds as training_cmds_module
from nvflare.private.fed.server.job_record import StopKind
from nvflare.private.fed.server.training_cmds import TrainingCommandModule
from nvflare.private.fed.utils.end_cause import EndOutcome
from tests.job_lifecycle_test_utils import RIG_WATCHDOG, RunnerRig


class _FakeConnection:
    def __init__(self, engine):
        self.app_ctx = engine
        self.errors = []
        self.dicts = []

    def append_error(self, msg, meta=None):
        self.errors.append((msg, meta))

    def append_dict(self, data, meta=None):
        self.dicts.append((data, meta))


class _FakeEngine:
    def __init__(self, disable_error=None, enable_error=None):
        self.disable_error = disable_error
        self.enable_error = enable_error

    def disable_clients(self, client_names):
        if self.disable_error:
            raise self.disable_error
        return {"disabled": client_names}

    def enable_clients(self, client_names):
        if self.enable_error:
            raise self.enable_error
        return {"enabled": client_names}


def test_disable_client_reports_engine_exception_as_structured_error(monkeypatch):
    monkeypatch.setattr(training_cmds_module, "ServerEngineInternalSpec", _FakeEngine)
    conn = _FakeConnection(_FakeEngine(disable_error=RuntimeError("persist failed")))

    TrainingCommandModule().disable_client(conn, ["disable_client", "site-1"])

    assert conn.dicts == []
    assert len(conn.errors) == 1
    assert "persist failed" in conn.errors[0][0]
    assert conn.errors[0][1][MetaKey.STATUS] == MetaStatusValue.INTERNAL_ERROR


def test_enable_client_reports_engine_exception_as_structured_error(monkeypatch):
    monkeypatch.setattr(training_cmds_module, "ServerEngineInternalSpec", _FakeEngine)
    conn = _FakeConnection(_FakeEngine(enable_error=RuntimeError("persist failed")))

    TrainingCommandModule().enable_client(conn, ["enable_client", "site-1"])

    assert conn.dicts == []
    assert len(conn.errors) == 1
    assert "persist failed" in conn.errors[0][0]
    assert conn.errors[0][1][MetaKey.STATUS] == MetaStatusValue.INTERNAL_ERROR


def test_remove_client_is_hidden_and_described_as_token_cleanup():
    spec = TrainingCommandModule().get_spec()
    commands = {cmd.name: cmd for cmd in spec.cmd_specs}

    remove_cmd = commands[AdminCommandNames.REMOVE_CLIENT]

    assert remove_cmd.visible is False
    assert remove_cmd.usage == "remove_client <client-name>"
    assert "active token" in remove_cmd.description
    assert "register again" in remove_cmd.description


# What tells the sites that the server is going down, by the command that sends it.
_SITE_REQUESTS = {"shutdown": f"cp:{TrainingTopic.SHUTDOWN}", "restart": f"cp:{TrainingTopic.RESTART}"}
_COMMANDS = pytest.mark.parametrize("command", ["shutdown", "restart"])


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """A server parent with a real job runner; the stop of the server process itself is not carried out."""
    rig = RunnerRig(tmp_path, monkeypatch)
    rig.engine.shutdown_server = MagicMock(return_value="")
    rig.engine.restart_server = MagicMock(return_value="")
    yield rig
    rig.close()


def _system_command(rig, command):
    """Reply meta of the admin command ``shutdown all`` or ``restart all``."""
    module, args = TrainingCommandModule(), [command, "all"]
    with audit_context(AdminContext()):
        conn = Connection(app_ctx=rig.engine, props={ConnProps.ADMIN_SERVER: rig.server.admin_server})
        assert module.authorize_server_operation(conn, args) != PreAuthzReturnCode.ERROR
        getattr(module, command)(conn, args)
    return dict(conn.buffer.meta)


def _assert_refused(rig, command, reply, job_ids):
    assert reply[MetaKey.STATUS] == MetaStatusValue.JOB_RUNNING
    assert reply[MetaKey.INFO] == ", ".join(job_ids)
    rig.engine.shutdown_server.assert_not_called()
    rig.engine.restart_server.assert_not_called()
    assert rig.sent(_SITE_REQUESTS[command]) == []


def _assert_accepted(rig, command, reply):
    assert reply[MetaKey.STATUS] == MetaStatusValue.OK
    stop_of_the_server = getattr(rig.engine, f"{command}_server")
    stop_of_the_server.assert_called_once_with()
    assert {sent["site"] for sent in rig.sent(_SITE_REQUESTS[command])} == set(rig.sites)


@RIG_WATCHDOG
@_COMMANDS
def test_guards_answer_the_same_for_starting_and_running_jobs(rig, command):
    running = rig.run_job()
    replies = []
    rig.during("start_clients", lambda: replies.append(_system_command(rig, command)))
    starting = rig.run_job()
    replies.append(_system_command(rig, command))

    # A job that is being started holds the server up as one that runs.
    assert len(replies) == 2
    for reply in replies:
        _assert_refused(rig, command, reply, [running, starting])
    # The refusal closed nothing: the start went on, and the next job is admitted.
    assert rig.status(starting) == RunStatus.RUNNING
    assert rig.status(rig.run_job()) == RunStatus.RUNNING


@RIG_WATCHDOG
@_COMMANDS
def test_guard_refuses_while_a_self_ended_job_is_finishing(rig, command):
    job_id = rig.run_job()
    rig.sj_report(job_id, EndOutcome.COMPLETED)

    _assert_refused(rig, command, _system_command(rig, command), [job_id])

    # Also once its server job is gone and only its close is left: its final status is not stored yet.
    rig.sj_exit(job_id, JobReturnCode.SUCCESS)
    assert rig.status(job_id) == RunStatus.RUNNING
    _assert_refused(rig, command, _system_command(rig, command), [job_id])


@RIG_WATCHDOG
@_COMMANDS
@pytest.mark.parametrize("job_is", ["running", "ending_by_itself"])
def test_guard_allows_jobs_stopped_by_request(rig, command, job_is):
    job_id = rig.run_job()
    if job_is == "ending_by_itself":
        rig.sj_report(job_id, EndOutcome.COMPLETED)
    stop = rig.stop(job_id)
    assert stop.kind is (StopKind.STOP_ACCEPTED if job_is == "running" else StopKind.ALREADY_ENDING)

    reply = _system_command(rig, command)

    # The job is not closed yet: what is left of it is finished by this server or by the next one.
    assert rig.status(job_id) == RunStatus.RUNNING
    _assert_accepted(rig, command, reply)


@RIG_WATCHDOG
def test_shutdown_tells_its_caller_whether_the_stop_of_the_server_was_scheduled(rig):
    module = TrainingCommandModule()

    def do_shutdown(target):
        with audit_context(AdminContext()):
            conn = Connection(app_ctx=rig.engine, props={ConnProps.ADMIN_SERVER: rig.server.admin_server})
            module.validate_command_targets(conn, [target])
            return module.do_shutdown(conn, target)

    # Clients are connected: the server alone cannot be shut down, and a shutdown of the clients stops no server.
    assert do_shutdown("server") is False
    assert do_shutdown("client") is False
    rig.engine.shutdown_server.assert_not_called()

    rig.engine.shutdown_server.return_value = "Server app is starting, please wait for started before shutdown."
    assert do_shutdown("all") is False
    rig.engine.shutdown_server.return_value = ""
    assert do_shutdown("all") is True

    job_id = rig.run_job()
    assert do_shutdown("all") is False
    assert rig.status(job_id) == RunStatus.RUNNING
