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
import copy
import json
import shlex
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from nvflare.apis.app_validation import AppValidationKey
from nvflare.apis.client import Client, ClientDictKey
from nvflare.apis.fl_constant import (
    AdminCommandNames,
    FLContextKey,
    MachineStatus,
    ServerCommandKey,
    ServerCommandNames,
    SiteType,
    SystemConfigs,
)
from nvflare.apis.fl_context import FLContext, FLContextManager
from nvflare.apis.job_def import Job
from nvflare.apis.job_launcher_spec import JobProcessArgs
from nvflare.apis.shareable import ReturnCode, Shareable
from nvflare.apis.workspace import Workspace
from nvflare.fuel.f3.cellnet.defs import ReturnCode as CellReturnCode
from nvflare.fuel.f3.cellnet.utils import make_reply
from nvflare.fuel.utils.argument_utils import parse_vars
from nvflare.private.admin_defs import Message, MsgHeader
from nvflare.private.admin_defs import ReturnCode as AdminReturnCode
from nvflare.private.aux_runner import AuxMsgTarget
from nvflare.private.defs import CellChannel, CellMessageHeaderKeys
from nvflare.private.fed.app.server.runner_process import parse_arguments as parse_server_job_arguments
from nvflare.private.fed.server import server_engine
from nvflare.private.fed.server.client_manager import ClientManager
from nvflare.private.fed.server.job_admission import launch_server_job
from nvflare.private.fed.server.job_roster import (
    SUSPECT_MIN_GRACE,
    JobRoster,
    Liveness,
    RosterKey,
    RosterReason,
    SiteStatus,
)
from nvflare.private.fed.server.message_send import ClientReply
from nvflare.private.fed.server.parent_link import ParentLink
from nvflare.private.fed.server.server_engine import ServerEngine
from nvflare.private.fed.utils.end_cause import EndOutcome, EndReason, ProcessEndCause
from nvflare.private.scheduler_constants import ShareableHeader
from nvflare.utils.job_launcher_utils import generate_server_command, get_credential_env


def _make_server_job_launch(tmp_path, job_meta=None, deployed_job_meta=None, options=()):
    """Builds the job and context that ``job_admission.launch_server_job`` launches a server job from."""
    job = Job(job_id="job-1", resource_spec={}, deploy_map={}, meta=job_meta or {})
    tmp_path.joinpath("startup").mkdir()
    tmp_path.joinpath("local").mkdir()
    workspace = Workspace(str(tmp_path), site_name=SiteType.SERVER)
    Path(workspace.get_app_dir(job.job_id)).mkdir(parents=True)
    with open(workspace.get_job_meta_path(job.job_id), "w") as f:
        json.dump(deployed_job_meta or {}, f)

    args = SimpleNamespace(set=list(options), workspace=str(tmp_path))
    cell = MagicMock()
    cell.get_internal_listener_url.return_value = "tcp://server:8002"
    cell.get_root_url_for_child.return_value = "tcp://server:8003"
    cell.get_internal_listener_params.return_value = {}
    site = SimpleNamespace(cell=cell, ssid="ssid", sign_auth_token=MagicMock(return_value="signature"))
    context_manager = FLContextManager(private_stickers={FLContextKey.ARGS: args})
    fl_ctx = context_manager.new_context()
    fl_ctx.set_prop(FLContextKey.WORKSPACE_OBJECT, workspace, private=True, sticky=False)
    fl_ctx.set_prop(FLContextKey.SITE_OBJ, site, private=True, sticky=False)
    return SimpleNamespace(job=job, args=args, context_manager=context_manager, fl_ctx=fl_ctx)


@pytest.mark.parametrize(
    ("stored_byoc", "deployed_byoc", "expected_byoc"),
    [(None, True, True), (True, False, False)],
)
@pytest.mark.parametrize("launch_failure", [None, "error", "no-handle"])
def test_launch_server_job_uses_deployed_byoc_decision(
    tmp_path, stored_byoc, deployed_byoc, expected_byoc, launch_failure
):
    job_meta = {"launcher_spec": {"default": {"docker": {"entrypoint": "/bin/sh"}}}}
    if stored_byoc is not None:
        job_meta[AppValidationKey.BYOC] = stored_byoc
    original_options = [
        "resource_launch_generation=stale",
        "data_dir=/data/train set#1",
        "label=Alice's model",
        r"path=C:\data",
    ]
    launch = _make_server_job_launch(tmp_path, job_meta, {AppValidationKey.BYOC: deployed_byoc}, original_options)
    job, args, context_manager, fl_ctx = launch.job, launch.args, launch.context_manager, launch.fl_ctx
    stored_job_meta = copy.deepcopy(job.meta)

    launcher = MagicMock()
    launcher.launch_job.return_value = MagicMock()
    launch_options = []

    def check_launch_context(*_):
        launch_options.extend(fl_ctx.get_prop(FLContextKey.ARGS).set)
        assert context_manager.new_context().get_prop(FLContextKey.ARGS) is args
        if launch_failure == "error":
            raise RuntimeError("launch failed")
        if launch_failure == "no-handle":
            return None
        return launcher.launch_job.return_value

    launcher.launch_job.side_effect = check_launch_context
    with patch("nvflare.private.fed.server.job_admission.get_job_launcher", return_value=launcher) as get_launcher:
        if launch_failure:
            message = "no job handle" if launch_failure == "no-handle" else "launch failed"
            with pytest.raises(RuntimeError, match=message):
                launch_server_job(job, fl_ctx)
        else:
            job_handle, generation = launch_server_job(job, fl_ctx)

    assert context_manager.new_context().get_prop(FLContextKey.ARGS) is args
    assert fl_ctx.get_prop(FLContextKey.ARGS) is args
    assert args.set == original_options
    assert "resource_launch_generation=stale" not in launch_options
    assert len([option for option in launch_options if option.startswith("resource_launch_generation=")]) == 1
    if launch_failure:
        return
    assert job_handle is launcher.launch_job.return_value
    assert f"resource_launch_generation={generation}" in launch_options
    launch_meta = launcher.launch_job.call_args.args[0]
    assert launch_meta.get(AppValidationKey.BYOC, False) is expected_byoc
    assert get_launcher.call_args.args[0] == launch_meta
    assert job.meta == stored_job_meta
    job_args = fl_ctx.get_prop(FLContextKey.JOB_PROCESS_ARGS)
    options = job_args[JobProcessArgs.OPTIONS][1]
    assert shlex.split(options, comments=False)[:3] == original_options[1:]
    assert "resource_prior_attempt_incomplete" not in options
    assert f"resource_launch_generation={generation}" in options
    assert "resource_launch_generation=stale" not in options


def test_server_job_args_have_no_service_host_or_port(tmp_path, monkeypatch):
    launch = _make_server_job_launch(tmp_path)

    with patch("nvflare.private.fed.server.job_admission.get_job_launcher", return_value=MagicMock()):
        launch_server_job(launch.job, launch.fl_ctx)

    job_args = launch.fl_ctx.get_prop(FLContextKey.JOB_PROCESS_ARGS)
    assert "service_host" not in job_args
    assert "service_port" not in job_args
    assert job_args[JobProcessArgs.SSID] == ("--ssid", "ssid")
    command = shlex.split(generate_server_command(launch.fl_ctx))
    assert "--host" not in command
    assert "--port" not in command

    _interpreter, _module_option, *module_argv = command
    for env_name, value in get_credential_env(job_args).items():
        monkeypatch.setenv(env_name, value)
    monkeypatch.setattr("sys.argv", module_argv)
    parsed = parse_server_job_arguments()
    assert (parsed.job_id, parsed.ssid, parsed.token_signature) == ("job-1", "ssid", "signature")


def test_launch_server_job_emits_no_snapshot_options(tmp_path):
    launch = _make_server_job_launch(tmp_path, options=["data_dir=/data"])

    with patch("nvflare.private.fed.server.job_admission.get_job_launcher", return_value=MagicMock()):
        launch_server_job(launch.job, launch.fl_ctx)

    job_args = launch.fl_ctx.get_prop(FLContextKey.JOB_PROCESS_ARGS)
    options = parse_vars(shlex.split(job_args[JobProcessArgs.OPTIONS][1]))
    assert options["data_dir"] == "/data"
    assert "restore_snapshot" not in options
    assert "resource_prior_attempt_incomplete" not in options


def test_launch_server_job_requires_deployed_job_metadata(tmp_path):
    tmp_path.joinpath("startup").mkdir()
    tmp_path.joinpath("local").mkdir()
    workspace = Workspace(str(tmp_path), site_name=SiteType.SERVER)
    fl_ctx = FLContext()
    fl_ctx.set_prop(FLContextKey.WORKSPACE_OBJECT, workspace, private=True, sticky=False)
    job = SimpleNamespace(job_id="job-1", meta={})

    with pytest.raises(RuntimeError, match="missing deployed job metadata file for server job 'job-1'"):
        launch_server_job(job, fl_ctx)


def _make_cancel_resource_reply(reply=None):
    return ClientReply(client_token="client-token", client_name="site-1", req=None, reply=reply)


def _make_cancel_resource_engine(replies):
    engine = ServerEngine.__new__(ServerEngine)
    engine.get_client_from_name = MagicMock(return_value=SimpleNamespace(token="client-token"))
    engine._send_admin_requests = MagicMock(return_value=replies)
    engine.logger = MagicMock()
    return engine


def test_cancel_client_resources_accepts_successful_acknowledgement():
    reply = Message(topic="reply_cancel_resource", body=Shareable())
    engine = _make_cancel_resource_engine([_make_cancel_resource_reply(reply)])

    engine.cancel_client_resources(
        resource_check_results={"site-1": (True, "reservation-token")},
        resource_reqs={"site-1": {"gpu": 1}},
        fl_ctx=FLContext(),
    )

    engine._send_admin_requests.assert_called_once()


@pytest.mark.parametrize("failure_mode", ["missing", "timeout", "message-error", "invalid-body", "cancellation-error"])
def test_cancel_client_resources_logs_missing_or_failed_acknowledgement(failure_mode):
    if failure_mode == "missing":
        replies = []
    elif failure_mode == "timeout":
        replies = [_make_cancel_resource_reply()]
    else:
        body = "invalid" if failure_mode == "invalid-body" else Shareable()
        reply = Message(topic="reply_cancel_resource", body=body)
        if failure_mode == "message-error":
            reply.set_header(MsgHeader.RETURN_CODE, AdminReturnCode.ERROR)
        elif failure_mode == "cancellation-error":
            body.set_return_code(ReturnCode.EXECUTION_EXCEPTION)
        replies = [_make_cancel_resource_reply(reply)]
    engine = _make_cancel_resource_engine(replies)

    engine.cancel_client_resources(
        resource_check_results={"site-1": (True, "reservation-token")},
        resource_reqs={"site-1": {"gpu": 1}},
        fl_ctx=FLContext(),
    )

    engine.logger.error.assert_called_once()
    assert "site-1" in engine.logger.error.call_args.args[0]


def test_cancel_client_resources_logs_disconnected_client():
    engine = _make_cancel_resource_engine([])
    engine.get_client_from_name.return_value = None

    engine.cancel_client_resources(
        resource_check_results={"site-1": (True, "reservation-token")},
        resource_reqs={"site-1": {"gpu": 1}},
        fl_ctx=FLContext(),
    )

    engine._send_admin_requests.assert_not_called()
    engine.logger.error.assert_called_once()
    assert "site-1" in engine.logger.error.call_args.args[0]


@pytest.mark.parametrize(
    "body, expected",
    [
        ("no gpu\nFORGED log line\n" + "A" * 200000, "no gpu FORGED log line AAA"),
        (Shareable(), ""),
    ],
    ids=["long-multi-line-text", "no-text"],
)
def test_resource_check_refusal_of_a_site_is_logged_and_returned_as_one_bounded_line(body, expected):
    reply = Message(topic="reply_check_resource", body=body)
    reply.set_header(MsgHeader.RETURN_CODE, AdminReturnCode.ERROR)
    engine = _make_cancel_resource_engine([_make_cancel_resource_reply(reply)])
    engine._make_message_for_check_resource = MagicMock()

    result = engine.check_client_resources(SimpleNamespace(job_id="job-1"), {"site-1": {"gpu": 1}}, FLContext())

    enough, refusal = result["site-1"]
    assert not enough
    assert refusal.startswith(expected) and "\n" not in refusal and len(refusal) <= ProcessEndCause.MAX_DETAIL
    logged = engine.logger.error.call_args.args[0]
    assert "\n" not in logged and len(logged) <= ProcessEndCause.MAX_DETAIL + 100


@pytest.mark.parametrize(
    "enough, token",
    [
        (False, "blocked\nFORGED log line\n" + "A" * 200000),
        (True, "token\n" + "A" * 2000),
    ],
    ids=["not-enough-is-bounded", "granted-token-is-kept"],
)
def test_resource_check_reply_of_a_site_bounds_only_a_refusal(enough, token):
    resp = Shareable()
    resp.set_header(ShareableHeader.IS_RESOURCE_ENOUGH, enough)
    resp.set_header(ShareableHeader.RESOURCE_RESERVE_TOKEN, token)
    reply = Message(topic="reply_check_resource", body=resp)
    engine = _make_cancel_resource_engine([_make_cancel_resource_reply(reply)])
    engine._make_message_for_check_resource = MagicMock()

    result = engine.check_client_resources(SimpleNamespace(job_id="job-1"), {"site-1": {"gpu": 1}}, FLContext())

    if enough:
        assert result["site-1"] == (True, token)
    else:
        returned_enough, refusal = result["site-1"]
        assert not returned_enough
        assert refusal.startswith("blocked FORGED log line A")
        assert "\n" not in refusal and len(refusal) <= ProcessEndCause.MAX_DETAIL


class _FakeClientManager:
    def __init__(self):
        self.disabled = set()
        self.disable_errors = {}
        self.enable_errors = {}

    def is_client_disabled(self, client_name):
        return client_name in self.disabled

    def disable_client(self, client_name):
        if client_name in self.disable_errors:
            raise self.disable_errors[client_name]
        self.disabled.add(client_name)
        return []

    def enable_client(self, client_name):
        if client_name in self.enable_errors:
            raise self.enable_errors[client_name]
        was_disabled = client_name in self.disabled
        self.disabled.discard(client_name)
        return was_disabled


class _FakeServer:
    def __init__(self):
        self.client_manager = _FakeClientManager()
        self.admin_server = None


def test_disable_clients_reports_already_disabled_state():
    server = _FakeServer()
    engine = ServerEngine.__new__(ServerEngine)
    engine.server = server

    first = engine.disable_clients(["site-1"])
    second = engine.disable_clients(["site-1"])

    assert first["clients"][0]["already_disabled"] is False
    assert second["clients"][0]["already_disabled"] is True


def test_disable_clients_continues_after_per_client_error():
    server = _FakeServer()
    server.client_manager.disable_errors["site-2"] = RuntimeError("persist failed")
    engine = ServerEngine.__new__(ServerEngine)
    engine.server = server

    result = engine.disable_clients(["site-1", "site-2", "site-3"])

    assert [client["client_name"] for client in result["clients"]] == ["site-1", "site-2", "site-3"]
    assert [client["state"] for client in result["clients"]] == ["disabled", "error", "disabled"]
    assert result["clients"][1]["error"] == "persist failed"
    assert server.client_manager.disabled == {"site-1", "site-3"}


def test_disable_clients_single_error_still_raises():
    server = _FakeServer()
    server.client_manager.disable_errors["site-1"] = RuntimeError("persist failed")
    engine = ServerEngine.__new__(ServerEngine)
    engine.server = server

    try:
        engine.disable_clients(["site-1"])
    except RuntimeError as e:
        assert str(e) == "persist failed"
    else:
        raise AssertionError("expected RuntimeError")


def test_enable_clients_continues_after_per_client_error():
    server = _FakeServer()
    server.client_manager.disabled.update({"site-1", "site-2", "site-3"})
    server.client_manager.enable_errors["site-2"] = RuntimeError("persist failed")
    engine = ServerEngine.__new__(ServerEngine)
    engine.server = server

    result = engine.enable_clients(["site-1", "site-2", "site-3"])

    assert [client["client_name"] for client in result["clients"]] == ["site-1", "site-2", "site-3"]
    assert [client["state"] for client in result["clients"]] == ["enabled", "error", "enabled"]
    assert result["clients"][1]["error"] == "persist failed"
    assert server.client_manager.disabled == {"site-2"}


def test_enable_clients_single_error_still_raises():
    server = _FakeServer()
    server.client_manager.disabled.add("site-1")
    server.client_manager.enable_errors["site-1"] = RuntimeError("persist failed")
    engine = ServerEngine.__new__(ServerEngine)
    engine.server = server

    try:
        engine.enable_clients(["site-1"])
    except RuntimeError as e:
        assert str(e) == "persist failed"
    else:
        raise AssertionError("expected RuntimeError")


def _basic_engine():
    engine = ServerEngine.__new__(ServerEngine)
    engine.logger = MagicMock()
    engine.client_manager = MagicMock()
    engine.server = MagicMock()
    engine.run_manager = None
    engine.cell = None
    engine.widgets = {}
    return engine


def test_client_and_run_manager_accessors_delegate():
    engine = _basic_engine()
    clients = {"token-1": Client("site-1", "token-1")}
    engine.client_manager.get_clients.return_value = clients
    engine.client_manager.get_all_clients_from_inputs.return_value = ([clients["token-1"]], [])
    engine.client_manager.get_client_from_name.return_value = clients["token-1"]

    assert engine.has_relays() is engine.client_manager.has_relays.return_value
    assert engine.get_clients() == [clients["token-1"]]
    assert engine.validate_targets(["site-1"]) == ([clients["token-1"]], [])
    assert engine.get_client_from_name("site-1") is clients["token-1"]
    assert engine.get_run_info() is None

    engine.client_manager = None
    assert not engine.has_relays()


def test_widget_and_component_accessors():
    engine = _basic_engine()
    widget = object()
    engine.widgets = {"widget": widget}
    engine.server.runner_config = MagicMock()
    engine.run_manager = MagicMock()

    assert engine.get_widget("widget") is widget
    assert engine.get_component("component") is engine.run_manager.get_component.return_value
    engine.add_component("component", widget)
    engine.server.runner_config.add_component.assert_called_once_with("component", widget)


def test_set_run_manager_links_cell_and_registers_widgets():
    engine = _basic_engine()
    engine.cell = object()
    engine.widgets = {"one": object(), "two": object()}
    run_manager = MagicMock()

    engine.set_run_manager(run_manager)

    assert engine.run_manager is run_manager
    assert run_manager.cell is engine.cell
    assert run_manager.add_handler.call_count == 2


@pytest.mark.parametrize("has_run_manager", [False, True])
def test_set_cell_links_run_manager_without_registering_handler(has_run_manager):
    engine = _basic_engine()
    engine.run_manager = MagicMock() if has_run_manager else None
    cell = MagicMock()

    engine.set_cell(cell)

    assert engine.cell is cell
    if has_run_manager:
        assert engine.run_manager.cell is cell
    cell.register_request_cb.assert_not_called()


def test_initialize_comm_links_run_manager_and_registers_handler():
    engine = _basic_engine()
    engine.run_manager = MagicMock()
    cell = MagicMock()

    engine.initialize_comm(cell)

    assert engine.cell is cell
    assert engine.run_manager.cell is cell
    cell.register_request_cb.assert_called_once_with(
        channel=CellChannel.AUX_COMMUNICATION,
        topic="*",
        cb=engine._handle_aux_message,
    )


def test_aux_target_translation_handles_special_clients_and_invalid_input():
    engine = _basic_engine()
    client = Client("site-1", "token-1")
    client.set_fqcn("site-1.job")
    engine.get_client_from_name = MagicMock(side_effect=lambda name: client if name == "site-1" else None)
    engine.get_clients = MagicMock(return_value=[client])

    assert engine._get_aux_msg_target(SiteType.SERVER).fqcn == "server"
    assert not engine._get_aux_msg_target(SiteType.SERVER_PARENT).job_scoped
    assert engine._get_aux_msg_target("site-1").fqcn == "site-1.job"
    assert engine._get_aux_msg_target("missing") is None
    assert [target.name for target in engine._to_aux_msg_targets([])] == ["site-1"]
    assert engine._to_aux_msg_targets(["site-1"])[0].fqcn == "site-1.job"
    assert not engine._to_aux_msg_targets(["missing"])
    with pytest.raises(TypeError, match="invalid target_names"):
        engine._to_aux_msg_targets("site-1")
    with pytest.raises(TypeError, match="target name must be str"):
        engine._to_aux_msg_targets([1])


def test_send_aux_to_targets_delegates_translated_targets():
    engine = _basic_engine()
    engine.run_manager = MagicMock()
    targets = [AuxMsgTarget.server_target()]
    engine._to_aux_msg_targets = MagicMock(return_value=targets)
    request = Shareable()
    fl_ctx = FLContext()

    result = engine.send_aux_to_targets([SiteType.SERVER], "topic", request, 2.0, fl_ctx, True, False)

    assert result is engine.run_manager.aux_runner.send_aux_request.return_value
    engine.run_manager.aux_runner.send_aux_request.assert_called_once_with(
        targets=targets,
        topic="topic",
        request=request,
        timeout=2.0,
        fl_ctx=fl_ctx,
        optional=True,
        secure=False,
    )


def test_multicast_aux_requests_skips_unknown_targets_and_delegates_known_ones():
    engine = _basic_engine()
    engine.run_manager = MagicMock()
    server_target = AuxMsgTarget.server_target()
    engine._get_aux_msg_target = MagicMock(side_effect=lambda name: server_target if name == "server" else None)
    request = Shareable()

    assert engine.multicast_aux_requests("topic", {}, 1.0, FLContext()) == {}
    result = engine.multicast_aux_requests(
        "topic", {"server": request, "missing": Shareable()}, 1.0, FLContext(), optional=True
    )

    assert result is engine.run_manager.aux_runner.multicast_aux_requests.return_value
    assert engine.run_manager.aux_runner.multicast_aux_requests.call_args.kwargs["target_requests"] == [
        (server_target, request)
    ]


def test_send_child_command_supports_fire_and_forget_and_request_reply():
    engine = _basic_engine()
    engine.server.cell.send_request.return_value = MagicMock(
        payload={"value": 1},
        get_header=MagicMock(return_value=CellReturnCode.OK),
    )
    assert engine.send_command_to_child_runner_process("job-1", "command", {}, timeout=0.0, optional=True) is None
    fire_call = engine.server.cell.fire_and_forget.call_args.kwargs
    assert fire_call["targets"] == "server.job-1"
    assert fire_call["topic"] == "command"
    assert fire_call["optional"] is True

    assert engine.send_command_to_child_runner_process("job-1", "command", {"input": 1}) == {"value": 1}
    engine.server.cell.send_request.return_value.get_header.return_value = CellReturnCode.TIMEOUT
    assert engine.send_command_to_child_runner_process("job-1", "command", {}) is None


def test_server_is_started_while_it_works_on_a_job_and_names_the_app_of_each(tmp_path):
    engine = _basic_engine()
    engine.args = SimpleNamespace(workspace=str(tmp_path))
    engine.engine_info = server_engine.EngineInfo()
    engine.job_runner = MagicMock()
    engine.job_runner.unpublished_job_ids.return_value = ["job-1", "job-2"]
    for folder in ("startup", "local"):
        tmp_path.joinpath(folder).mkdir()
    run_dir = Path(Workspace(str(tmp_path)).get_run_dir("job-1"))
    run_dir.mkdir(parents=True)
    (run_dir / "fl_app.txt").write_text("app_one\n")

    info = engine.get_engine_info()

    # The app of a job is not known before it is deployed and after its run folder was archived.
    assert (info.status, info.app_names) == (MachineStatus.STARTED, {"job-1": "app_one", "job-2": "?"})

    engine.job_runner.unpublished_job_ids.return_value = []
    info = engine.get_engine_info()
    assert (info.status, info.app_names) == (MachineStatus.STOPPED, {})


def test_engine_without_job_runner_is_stopped():
    engine = _basic_engine()
    engine.engine_info = server_engine.EngineInfo()
    engine.job_runner = None

    info = engine.get_engine_info()

    assert (info.status, info.app_names) == (MachineStatus.STOPPED, {})


def _server_job_engine():
    """The engine of a server job process before the parent process answered its hello."""
    engine = _basic_engine()
    engine.args = SimpleNamespace(job_id="job-1")
    engine.client_manager = ClientManager()
    engine.server.end_cause = ProcessEndCause()
    engine.job_roster = None
    return engine


def _roster_entry(state=Liveness.OK, reason="", detail=""):
    return {RosterKey.STATE: state, RosterKey.REASON: reason, RosterKey.DETAIL: detail}


def _roster(client_dicts, version=0, min_sites=None, required_sites=(), states=None):
    """The roster that the parent process states: every site is ok unless ``states`` has another entry for it."""
    states = states or {}
    return {
        RosterKey.VERSION: version,
        RosterKey.MIN_SITES: min_sites,
        RosterKey.REQUIRED_SITES: list(required_sites),
        RosterKey.SITES: {
            client_dict[ClientDictKey.NAME]: states.get(client_dict[ClientDictKey.NAME], _roster_entry())
            for client_dict in client_dicts
        },
    }


def _hello_answer(client_dicts, tokens, **roster):
    """The answer of the parent process to the hello of the server job process of job-1."""
    return {
        ServerCommandKey.JOB_ID: "job-1",
        ServerCommandKey.CLIENTS: client_dicts,
        ServerCommandKey.ROSTER: _roster(client_dicts, **roster),
        ServerCommandKey.CLIENT_TOKENS: tokens,
    }


def _lost(reason, detail=""):
    return _roster_entry(Liveness.LOST, reason, detail)


_THREE_SITES = [{ClientDictKey.NAME: "site-1"}, {ClientDictKey.NAME: "site-2"}, {ClientDictKey.NAME: "site-3"}]
_SESSIONS_OF_TWO = {"site-1": "token-1", "site-2": "token-2"}


def test_set_job_participants_keys_the_clients_by_name_and_gives_each_the_token_of_its_session():
    engine = _server_job_engine()
    relayed = {
        ClientDictKey.NAME: "site-2",
        ClientDictKey.FQCN: "relay.site-2",
        ClientDictKey.FQSN: "relay.site-2",
        ClientDictKey.IS_LEAF: False,
        ClientDictKey.SITE_CONFIG: {"gpu": 2},
    }
    answer = _hello_answer(
        [{ClientDictKey.NAME: "site-1"}, relayed, {ClientDictKey.NAME: "site-3"}], _SESSIONS_OF_TWO, version=4
    )

    engine.set_job_participants(answer)

    participants = engine.get_participating_clients()
    assert list(participants) == ["site-1", "site-2", "site-3"]
    assert engine.client_manager.get_clients() == participants
    assert engine.get_clients() == list(participants.values())
    assert all(participants[name].name == name for name in participants)
    # A participant for which the parent stated no token can never show one.
    assert [client.get_token() for client in participants.values()] == ["token-1", "token-2", ""]
    site_2 = participants["site-2"]
    assert (site_2.get_fqcn(), site_2.get_fqsn(), site_2.get_is_leaf(), site_2.get_site_config()) == (
        "relay.site-2",
        "relay.site-2",
        False,
        {"gpu": 2},
    )
    assert engine.get_client_from_name("site-2") is site_2
    assert engine.validate_targets(["site-3", "site-9"]) == ([participants["site-3"]], ["site-9"])
    assert engine.job_roster.version == 4
    assert engine.job_roster.client_of_origin("relay.site-2.job-1") is site_2
    assert engine.job_roster.client_of_origin("site-3.job-1") is participants["site-3"]
    engine.server.cell.send_request.assert_not_called()


def test_set_job_participants_takes_the_state_and_the_site_policy_of_the_hello_roster():
    engine = _server_job_engine()
    states = {"site-1": _roster_entry(Liveness.LOST, RosterReason.START_FAILED, "no gpu")}

    engine.set_job_participants(_hello_answer(_THREE_SITES, _SESSIONS_OF_TWO, min_sites=2, states=states))

    roster = engine.job_roster
    assert [roster.status(site) for site in ("site-1", "site-2", "site-3")] == [
        SiteStatus.LOST,
        SiteStatus.ACTIVE,
        SiteStatus.ACTIVE,
    ]
    assert engine.get_client_disconnect_time("site-1") is not None
    # Two usable sites satisfy the policy of the hello; the loss of a second site does not.
    engine.server.stop_run.assert_not_called()

    # The roster knows a participant for which the parent stated no token: its loss counts.
    states["site-3"] = _lost(RosterReason.CJ_ENDED)
    roster.apply_update(_roster(_THREE_SITES, version=1, min_sites=2, states=states))

    assert roster.status("site-3") == SiteStatus.LOST
    engine.server.stop_run.assert_called_once_with(
        EndOutcome.EXECUTION_EXCEPTION,
        EndReason.SITE_POLICY_VIOLATED,
        "1 usable site(s) < min_sites 2; lost: ['site-1', 'site-3']",
    )


def test_set_job_participants_with_a_violated_site_policy_stops_the_run_and_does_not_raise():
    engine = _server_job_engine()
    states = {"site-2": _roster_entry(Liveness.LOST, RosterReason.CJ_ENDED)}

    engine.set_job_participants(
        _hello_answer(_THREE_SITES, _SESSIONS_OF_TWO, min_sites=1, required_sites=["site-2"], states=states)
    )

    engine.server.stop_run.assert_called_once_with(
        EndOutcome.EXECUTION_EXCEPTION, EndReason.SITE_POLICY_VIOLATED, "required site(s) lost: ['site-2']"
    )
    assert list(engine.get_participating_clients()) == ["site-1", "site-2", "site-3"]


def test_set_job_participants_of_a_job_without_client_sites_gives_the_job_no_clients():
    engine = _server_job_engine()

    engine.set_job_participants(_hello_answer([], {}))

    assert engine.get_clients() == []
    assert engine.get_participating_clients() == {}
    assert engine.job_roster.version == 0


def test_set_job_participants_roster_is_closed_by_the_end_cause_of_the_run():
    engine = _server_job_engine()
    engine.set_job_participants(_hello_answer(_THREE_SITES, _SESSIONS_OF_TWO))

    engine.server.end_cause.set(EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE)
    lost = _roster(_THREE_SITES, version=1, states={"site-1": _lost(RosterReason.CJ_ENDED)})

    assert engine.job_roster.apply_update(lost) is False
    assert engine.job_roster.status("site-1") == SiteStatus.ACTIVE


class _ParentCell:
    """The parent's end of the job cell of a server job process: answers every request with ``payload``."""

    def __init__(self):
        self.requests = []
        self.payload = {}

    def send_request(self, **request):
        self.requests.append(request)
        return make_reply(CellReturnCode.OK, "", self.payload)

    def roster_version_of_the_last_probe(self):
        sent = self.requests[-1]
        assert sent["topic"] == ServerCommandNames.HEARTBEAT
        return sent["request"].get_header(CellMessageHeaderKeys.ROSTER_VERSION)


def _server_job_engine_with_parent():
    """The engine of a server job process that got the answer to its hello: three sites, all ok.

    Returns: (engine, the parent's end of the job cell, the link of the process to its parent)
    """
    engine, parent = _server_job_engine(), _ParentCell()
    link = ParentLink(parent, "job-1", engine.server.end_cause, engine.server.stop_run)
    engine.server.parent_link = link
    return engine, parent, link


@pytest.mark.parametrize("min_sites", [None, 1, 3])
def test_unsafe_site_in_roster_stops_the_run(min_sites):
    """A site that rejected the job as unsafe ends the run when the next probe brings the roster, whatever the policy."""
    engine, parent, link = _server_job_engine_with_parent()
    engine.set_job_participants(_hello_answer(_THREE_SITES, _SESSIONS_OF_TWO, min_sites=min_sites))
    engine.server.stop_run.assert_not_called()
    unsafe = {"site-2": _lost(RosterReason.UNSAFE_JOB, "execution_exception: bad component")}
    parent.payload = {ServerCommandKey.ROSTER: _roster(_THREE_SITES, version=1, min_sites=min_sites, states=unsafe)}

    link.probe()

    engine.server.stop_run.assert_called_once_with(
        EndOutcome.EXECUTION_EXCEPTION,
        EndReason.SITE_POLICY_VIOLATED,
        "site site-2 rejected the job as unsafe: execution_exception: bad component",
    )
    assert engine.job_roster.serves("site-2") is False
    assert engine.get_client_disconnect_time("site-2") is not None


def test_probes_of_the_server_job_carry_the_roster_version_it_holds_and_take_the_roster_of_the_answer():
    engine, parent, link = _server_job_engine_with_parent()
    engine.set_job_participants(_hello_answer(_THREE_SITES, _SESSIONS_OF_TWO, version=4, min_sites=2))

    # An answer without a roster leaves the roster as it is.
    link.probe()
    assert parent.roster_version_of_the_last_probe() == 4
    assert engine.job_roster.version == 4

    suspected = {"site-1": _roster_entry(Liveness.SUSPECT, RosterReason.JOB_NOT_LISTED)}
    parent.payload = {ServerCommandKey.ROSTER: _roster(_THREE_SITES, version=5, min_sites=2, states=suspected)}
    link.probe()
    assert engine.job_roster.status("site-1") == SiteStatus.SUSPECT

    # The parent states the site as ok again: the server job takes that, and tells the version it holds now.
    parent.payload = {ServerCommandKey.ROSTER: _roster(_THREE_SITES, version=6, min_sites=2)}
    link.probe()
    link.probe()
    assert parent.roster_version_of_the_last_probe() == 6
    assert engine.job_roster.status("site-1") == SiteStatus.ACTIVE
    engine.server.stop_run.assert_not_called()


def test_set_job_participants_that_fails_leaves_the_probes_of_the_server_job_without_roster_version():
    engine, parent, link = _server_job_engine_with_parent()

    with pytest.raises(KeyError):
        engine.set_job_participants(_without(_hello_answer(_THREE_SITES, _SESSIONS_OF_TWO), ServerCommandKey.ROSTER))

    link.probe()
    assert parent.roster_version_of_the_last_probe() is None
    assert link.on_roster is None


def _without(answer, key):
    return {name: value for name, value in answer.items() if name != key}


def _with_roster(answer, **changes):
    return {**answer, ServerCommandKey.ROSTER: {**answer[ServerCommandKey.ROSTER], **changes}}


@pytest.mark.parametrize(
    "malformed, error",
    [
        pytest.param(lambda answer: _without(answer, ServerCommandKey.CLIENTS), KeyError, id="no_clients"),
        pytest.param(lambda answer: _without(answer, ServerCommandKey.ROSTER), KeyError, id="no_roster"),
        pytest.param(
            lambda answer: {**answer, ServerCommandKey.CLIENTS: [{ClientDictKey.FQCN: "site-1"}]},
            ValueError,
            id="client_without_name",
        ),
        pytest.param(
            lambda answer: {**answer, ServerCommandKey.CLIENTS: {"token-1": Client("site-1", "token-1")}},
            ValueError,
            id="clients_by_token",
        ),
        pytest.param(lambda answer: _with_roster(answer, version="0"), ValueError, id="roster_version_not_int"),
        pytest.param(
            lambda answer: _with_roster(answer, sites={"site-1": _roster_entry("gone")}),
            ValueError,
            id="roster_state_unknown",
        ),
    ],
)
def test_set_job_participants_raises_for_a_malformed_answer_and_takes_nothing_of_it(malformed, error):
    engine = _server_job_engine()

    with pytest.raises(error):
        engine.set_job_participants(malformed(_hello_answer(_THREE_SITES, _SESSIONS_OF_TWO)))

    assert engine.job_roster is None
    assert engine.get_participating_clients() == {}
    engine.server.stop_run.assert_not_called()


def test_participating_clients_are_keyed_by_name_where_clients_register_with_the_server_of_the_job():
    """In the simulator the server of the job holds its clients by the token of their registration."""
    engine = _basic_engine()
    engine.client_manager = ClientManager()
    clients = [Client("site-1", "token-1"), Client("site-2", "token-2")]
    engine.client_manager.set_clients({client.token: client for client in clients})

    assert engine.get_participating_clients() == {"site-1": clients[0], "site-2": clients[1]}


def _server_job_roster(monkeypatch, configured_grace):
    """The roster that the engine of a server job creates when the job configures this dead-client grace period.

    Returns: (engine, roster, the grace that the roster was created with)
    """

    def configured(name, conf, default):
        assert (name, conf, default) == ("dead_client_grace_period", SystemConfigs.APPLICATION_CONF, 60.0)
        return configured_grace

    monkeypatch.setattr(server_engine.ConfigService, "get_float_var", configured)
    create_roster = MagicMock(wraps=JobRoster)
    monkeypatch.setattr(server_engine, "JobRoster", create_roster)
    engine = _basic_engine()
    engine.server.end_cause = ProcessEndCause()
    clients = [Client("site-1", "token-1"), Client("site-2", "token-2"), Client("site-3", "token-3")]

    engine.job_roster = engine._create_roster("job-1", clients)

    return engine, engine.job_roster, create_roster.call_args.kwargs["grace"]


@pytest.mark.parametrize(
    "configured_grace, grace", [(0.0, SUSPECT_MIN_GRACE), (10.0, SUSPECT_MIN_GRACE), (60.0, 60.0), (300.0, 300.0)]
)
def test_roster_grace_is_the_configured_one_but_not_below_the_floor_for_suspicions(
    monkeypatch, configured_grace, grace
):
    _, _, roster_grace = _server_job_roster(monkeypatch, configured_grace)

    assert roster_grace == grace


def test_fail_fast_zero_grace_marks_site_lost_at_once(monkeypatch):
    """A fail-fast job loses a site whose job process ended at once; a site that is only suspected keeps a grace."""
    engine, roster, _ = _server_job_roster(monkeypatch, configured_grace=0.0)

    states = {
        "site-1": _lost(RosterReason.CJ_ENDED),
        "site-2": _roster_entry(Liveness.SUSPECT, RosterReason.JOB_NOT_LISTED),
    }
    roster.apply_update(_roster(_THREE_SITES, states=states))

    assert (roster.status("site-1"), roster.status("site-2")) == (SiteStatus.LOST, SiteStatus.SUSPECT)
    assert engine.get_client_disconnect_time("site-1") is not None
    assert engine.get_client_disconnect_time("site-2") is None
    engine.server.stop_run.assert_not_called()


def test_roster_is_closed_by_the_end_cause_of_the_run(monkeypatch):
    engine, roster, _ = _server_job_roster(monkeypatch, configured_grace=60.0)

    engine.server.end_cause.set(EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE)
    roster.apply_update(_roster(_THREE_SITES, states={"site-1": _lost(RosterReason.CJ_ENDED)}))

    assert roster.status("site-1") == SiteStatus.ACTIVE
    assert engine.get_client_disconnect_time("site-1") is None


def test_no_client_is_disconnected_for_an_engine_without_a_roster():
    engine = ServerEngine(server=MagicMock(), args=SimpleNamespace(set=[]), client_manager=MagicMock())

    assert engine.job_roster is None
    assert engine.get_client_disconnect_time("site-1") is None


def test_dispatch_returns_not_ready_or_delegates():
    engine = _basic_engine()
    request = Shareable()
    fl_ctx = FLContext()

    assert engine.dispatch("topic", request, fl_ctx).get_return_code() == ReturnCode.SERVER_NOT_READY

    engine.run_manager = MagicMock()
    result = engine.dispatch("topic", request, fl_ctx)
    assert result is engine.run_manager.aux_runner.dispatch.return_value


@pytest.mark.parametrize(
    "method_name, command",
    [("show_stats", ServerCommandNames.SHOW_STATS), ("get_errors", ServerCommandNames.GET_ERRORS)],
)
def test_stats_accessors_return_child_data_or_empty_dict(method_name, command):
    engine = _basic_engine()
    engine.send_command_to_child_runner_process = MagicMock(return_value={"value": 1})

    assert getattr(engine, method_name)("job-1") == {"value": 1}
    assert engine.send_command_to_child_runner_process.call_args.kwargs["command_name"] == command

    engine.send_command_to_child_runner_process.side_effect = RuntimeError("unavailable")
    assert getattr(engine, method_name)("job-1") == {}


def test_reset_errors_and_configure_job_log_handle_child_errors():
    engine = _basic_engine()
    engine.send_command_to_child_runner_process = MagicMock(return_value="configuration error")

    assert engine.reset_errors("job-1") == "reset the server error stats for job: job-1"
    assert engine.configure_job_log("job-1", {"level": "DEBUG"}) == "configuration error"
    assert engine.send_command_to_child_runner_process.call_args.kwargs["command_name"] == (
        AdminCommandNames.CONFIGURE_JOB_LOG
    )

    engine.send_command_to_child_runner_process.side_effect = RuntimeError("unavailable")
    assert "Failed to configure_job_log" in engine.configure_job_log("job-1", {})


def test_streamer_preconditions_and_shutdown():
    engine = _basic_engine()
    with pytest.raises(RuntimeError, match="run_manager has not been created"):
        engine.stream_objects("channel", "topic", MagicMock(), [], MagicMock(), FLContext())
    with pytest.raises(RuntimeError, match="run_manager has not been created"):
        engine.register_stream_processing("channel", "topic", MagicMock())

    engine.run_manager = SimpleNamespace(object_streamer=MagicMock())
    engine.shutdown_streamer()
    engine.run_manager.object_streamer.shutdown.assert_called_once()
