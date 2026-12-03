# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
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

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock
from typing import Dict, List, Optional, Tuple

from nvflare.apis.client import Client
from nvflare.apis.client import from_dict as client_from_dict
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import (
    AdminCommandNames,
    ConfigVarName,
    FLContextKey,
    MachineStatus,
    ServerCommandKey,
    ServerCommandNames,
    SiteType,
    SystemConfigs,
)
from nvflare.apis.fl_context import FLContext
from nvflare.apis.fl_snapshot import RunSnapshot
from nvflare.apis.impl.job_def_manager import JobDefManagerSpec
from nvflare.apis.job_def import Job
from nvflare.apis.shareable import ReturnCode, Shareable, make_reply
from nvflare.apis.streaming import ConsumerFactory, ObjectProducer, StreamableEngine, StreamContext
from nvflare.apis.utils.fl_context_utils import gen_new_peer_ctx
from nvflare.apis.workspace import Workspace
from nvflare.fuel.f3.cellnet.cell import Cell
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey
from nvflare.fuel.f3.cellnet.defs import ReturnCode as CellMsgReturnCode
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.f3.message import Message as CellMessage
from nvflare.fuel.sec.admin_audit import prepare, record, snapshot
from nvflare.fuel.utils.argument_utils import parse_vars
from nvflare.fuel.utils.config_service import ConfigService
from nvflare.fuel.utils.log_utils import get_obj_logger
from nvflare.private.admin_defs import Message, MsgHeader
from nvflare.private.aux_runner import AuxMsgTarget
from nvflare.private.defs import CellChannel, CellMessageHeaderKeys, RequestHeader, TrainingTopic, new_cell_message
from nvflare.private.fed.server.server_json_config import ServerJsonConfigurator
from nvflare.private.fed.utils.end_cause import EndOutcome, EndReason, ProcessEndCause
from nvflare.private.fed.utils.fed_utils import security_close, set_message_security_data
from nvflare.private.fed.utils.reported_text import reported_text
from nvflare.private.scheduler_constants import ShareableHeader
from nvflare.security.logging import secure_format_exception
from nvflare.widgets.info_collector import InfoCollector
from nvflare.widgets.widget import Widget, WidgetID

from .admin import check_client_replies
from .client_manager import ClientManager
from .job_roster import SUSPECT_MIN_GRACE, JobRoster
from .job_runner import JobRunner
from .message_send import ClientReply
from .run_info import RunInfo
from .run_manager import RunManager
from .server_commands import ServerCommands
from .server_engine_internal_spec import EngineInfo, ServerEngineInternalSpec
from .server_status import ServerStatus

_removal_audit_targets = ContextVar("removal_audit_targets", default=None)


@contextmanager
def client_removal_audit_targets(targets):
    """Keep the validated target snapshot for the synchronous removal command."""
    token = _removal_audit_targets.set(targets)
    try:
        yield
    finally:
        _removal_audit_targets.reset(token)


def _record_admin_control(action, *, reason):
    if snapshot().command.rsplit(".", 1)[-1] in ("shutdown", "restart"):
        record(action, reason=reason)


class ServerEngine(ServerEngineInternalSpec, StreamableEngine):
    def __init__(self, server, args, client_manager: ClientManager, workers=3):
        """Server engine.

        Args:
            server: server
            args: arguments
            client_manager (ClientManager): client manager.
            workers: number of worker threads.
        """
        self.server = server
        self.args = args
        self.run_manager = None
        self.conf = None
        self.cell = None
        self.client_manager = client_manager

        self.widgets = {
            WidgetID.INFO_COLLECTOR: InfoCollector(),
            # WidgetID.FED_EVENT_RUNNER: ServerFedEventRunner()
        }

        self.engine_info = EngineInfo()

        if not workers >= 1:
            raise ValueError("workers must >= 1 but got {}".format(workers))

        self.executor = ThreadPoolExecutor(max_workers=workers)
        self.resource_query_lock = Lock()
        self.logger = get_obj_logger(self)

        self.job_runner = None
        self.job_def_manager = None
        # Only in a server job process: from the answer of the parent process to its hello, or from the start of
        # a run that has no parent process.
        self.job_roster: Optional[JobRoster] = None

        self.kv_list = parse_vars(args.set)

    def has_relays(self):
        if not self.client_manager:
            return False
        else:
            return self.client_manager.has_relays()

    def _get_run_folder(self, job_id):
        workspace = Workspace(self.args.workspace)
        return workspace.get_run_dir(job_id)

    def get_engine_info(self) -> EngineInfo:
        """Returns the status of the server parent process: started while it works on a job, with those jobs."""
        job_ids = self.job_runner.unpublished_job_ids() if self.job_runner else []
        self.engine_info.status = MachineStatus.STARTED if job_ids else MachineStatus.STOPPED
        self.engine_info.app_names = {job_id: self._get_app_name(job_id) for job_id in job_ids}
        return self.engine_info

    def _get_app_name(self, job_id) -> str:
        app_file = os.path.join(self._get_run_folder(job_id), "fl_app.txt")
        if not os.path.exists(app_file):
            return "?"
        with open(app_file, "r") as f:
            return f.readline().strip()

    def get_run_info(self) -> Optional[RunInfo]:
        if self.run_manager:
            run_info: RunInfo = self.run_manager.get_run_info()
            return run_info
        return None

    def get_clients(self) -> [Client]:
        return list(self.client_manager.get_clients().values())

    def validate_targets(self, client_names: List[str]) -> Tuple[List[Client], List[str]]:
        return self.client_manager.get_all_clients_from_inputs(client_names)

    def shutdown_server(self) -> str:
        status = self.server.status
        if status == ServerStatus.STARTING:
            _record_admin_control("server.shutdown.rejected", reason="starting")
            return "Server app is starting, please wait for started before shutdown."

        self.logger.info("FL server shutdown.")

        touch_file = os.path.join(self.args.workspace, "shutdown.fl")
        try:
            _ = self.executor.submit(lambda p: server_shutdown(*p), [self.server, touch_file])
        except Exception:
            _record_admin_control("server.shutdown.error", reason="scheduling_failed")
            raise
        _record_admin_control("server.shutdown.scheduled", reason="submitted")
        return ""

    def restart_server(self) -> str:
        status = self.server.status
        if status == ServerStatus.STARTING:
            _record_admin_control("server.restart.rejected", reason="starting")
            return "Server is starting, please wait for started before restart."

        self.logger.info("FL server restart.")

        touch_file = os.path.join(self.args.workspace, "restart.fl")
        try:
            _ = self.executor.submit(lambda p: server_shutdown(*p), [self.server, touch_file])
        except Exception:
            _record_admin_control("server.restart.error", reason="scheduling_failed")
            raise
        _record_admin_control("server.restart.scheduled", reason="submitted")
        return ""

    def get_widget(self, widget_id: str) -> Widget:
        return self.widgets.get(widget_id)

    def get_client_from_name(self, client_name):
        return self.client_manager.get_client_from_name(client_name)

    def get_app_run_info(self, job_id) -> Optional[RunInfo]:
        run_info = None
        try:
            run_info = self.send_command_to_child_runner_process(
                job_id=job_id,
                command_name=ServerCommandNames.GET_RUN_INFO,
                command_data={},
            )
        except Exception:
            self.logger.error(f"Failed to get_app_run_info for run: {job_id}")
        return run_info

    def send_app_command(self, job_id: str, topic: str, cmd_data, timeout: float) -> Shareable:
        cmd = Shareable()
        cmd[ServerCommandKey.TOPIC] = topic
        cmd[ServerCommandKey.DATA] = cmd_data
        try:
            result = self.send_command_to_child_runner_process(
                job_id=job_id,
                command_name=ServerCommandNames.APP_COMMAND,
                command_data=cmd,
                timeout=timeout,
            )
        except Exception as ex:
            self.logger.error(f"Exception sending app command to SJ {job_id}: {secure_format_exception(ex)}")
            return make_reply(ReturnCode.EXECUTION_EXCEPTION)
        return result

    def set_run_manager(self, run_manager: RunManager):
        self.logger.debug("set_run_manager is called")
        self.run_manager = run_manager

        # we set the run_manager's cell if we have the cell.
        if self.cell:
            self.run_manager.cell = self.cell

        for _, widget in self.widgets.items():
            self.run_manager.add_handler(widget)

    def get_cell(self):
        return self.cell

    def set_cell(self, cell: Cell):
        """Set the communication cell without registering message handlers."""
        self.cell = cell
        if self.run_manager:
            self.run_manager.cell = cell

    def initialize_comm(self, cell: Cell):
        """This is called when the communication cell has been created.
        We will set up aux message handler here.

        Args:
            cell:

        Returns:

        """
        self.logger.debug("initialize_comm called!")
        self.set_cell(cell)

        cell.register_request_cb(
            channel=CellChannel.AUX_COMMUNICATION,
            topic="*",
            cb=self._handle_aux_message,
        )

    def _handle_aux_message(self, request: CellMessage) -> CellMessage:
        assert isinstance(request, CellMessage), "request must be CellMessage but got {}".format(type(request))
        data = request.payload

        topic = request.get_header(MessageHeaderKey.TOPIC)
        with self.new_context() as fl_ctx:
            # Auth filters validate this transport header before dispatch.
            fl_ctx.set_prop(
                FLContextKey.CLIENT_NAME,
                request.get_header(CellMessageHeaderKeys.CLIENT_NAME),
                private=True,
                sticky=False,
            )
            reply = self.run_manager.aux_runner.dispatch(topic=topic, request=data, fl_ctx=fl_ctx)
            shared_fl_ctx = gen_new_peer_ctx(fl_ctx)
            reply.set_peer_context(shared_fl_ctx)

            if reply is not None:
                return_message = new_cell_message({}, reply)
                return_message.set_header(MessageHeaderKey.RETURN_CODE, CellMsgReturnCode.OK)
            else:
                return_message = new_cell_message({}, None)
            return return_message

    def set_job_runner(self, job_runner: JobRunner, job_manager: JobDefManagerSpec):
        self.job_runner = job_runner
        self.job_def_manager = job_manager

    def set_configurator(self, conf: ServerJsonConfigurator):
        if not isinstance(conf, ServerJsonConfigurator):
            raise TypeError("conf must be ServerJsonConfigurator but got {}".format(type(conf)))
        self.conf = conf

    def build_component(self, config_dict):
        if not self.conf:
            raise RuntimeError("No configurator set up.")
        has_authorizer = getattr(self.conf, "has_component_build_authorizer", None)
        if not callable(has_authorizer) or not has_authorizer():
            raise RuntimeError("No component build authorizer set up.")
        return self.conf.build_component(config_dict)

    def new_context(self) -> FLContext:
        if self.run_manager:
            return self.run_manager.new_context()
        else:
            # this call should never be made before the run_manager is created!
            self.logger.debug("no run_manager in Server Engine.")
            return FLContext()

    def add_component(self, component_id: str, component):
        self.server.runner_config.add_component(component_id, component)

    def get_component(self, component_id: str) -> object:
        return self.run_manager.get_component(component_id)

    def fire_event(self, event_type: str, fl_ctx: FLContext):
        self.run_manager.fire_event(event_type, fl_ctx)

    def get_workspace(self) -> Workspace:
        return self.run_manager.get_workspace()

    def remove_clients(self, clients: List[str]) -> str:
        """Remove active client-token entries so those clients can register again."""
        for client in clients:
            self._remove_dead_client(client)
        return ""

    @staticmethod
    def _client_operation_error(client_name: str, e: Exception) -> dict:
        return {"client_name": client_name, "state": "error", "error": str(e)}

    def disable_clients(self, client_names: List[str]) -> dict:
        results = []
        for client_name in client_names:
            policy_applied = False
            try:
                already_disabled = self.server.client_manager.is_client_disabled(client_name)
                removed_tokens = self.server.client_manager.disable_client(client_name)
                policy_applied = True
                for token in removed_tokens:
                    if self.server.admin_server:
                        self.server.admin_server.client_dead(token)
                results.append(
                    {
                        "client_name": client_name,
                        "state": "disabled",
                        "already_disabled": already_disabled,
                        "active_session_removed": bool(removed_tokens),
                        "credential_revoked": False,
                        "rejoin_allowed": False,
                    }
                )
            except Exception as e:
                if policy_applied and snapshot().command.rsplit(".", 1)[-1] == "disable_client":
                    record("client.disable.cleanup_error", site=client_name, reason="cleanup_failed")
                if len(client_names) == 1:
                    raise
                results.append(self._client_operation_error(client_name, e))
        return {"clients": results}

    def enable_clients(self, client_names: List[str]) -> dict:
        results = []
        for client_name in client_names:
            try:
                was_disabled = self.server.client_manager.enable_client(client_name)
                results.append(
                    {
                        "client_name": client_name,
                        "state": "enabled",
                        "was_disabled": was_disabled,
                        "credential_revoked": False,
                        "rejoin_allowed": True,
                    }
                )
            except Exception as e:
                if len(client_names) == 1:
                    raise
                results.append(self._client_operation_error(client_name, e))
        return {"clients": results}

    def _remove_dead_client(self, token):
        # Token removal is the operation; notifying the admin server is a later
        # step whose failure must not erase the already applied fact.
        is_admin_removal = snapshot().command.rsplit(".", 1)[-1] == "remove_client"
        site = ""
        if is_admin_removal:
            site = prepare(lambda: (_removal_audit_targets.get() or {}).get(token, ""), default="")
        try:
            removed = self.server.client_manager.remove_client(token)
        except Exception:
            if is_admin_removal:
                record("client.remove.error", site=site, reason="manager_failed")
            raise
        if is_admin_removal:
            if removed:
                site = prepare(lambda: removed.name, default=site)
            outcome = "applied" if removed else "unchanged"
            record(f"client.remove.{outcome}", site=site, reason="active_entry")
        try:
            if self.server.admin_server:
                self.server.admin_server.client_dead(token)
        except Exception:
            if is_admin_removal:
                record("client.remove.cleanup_error", site=site, reason="cleanup_failed")
            raise

    def register_aux_message_handler(self, topic: str, message_handle_func):
        self.run_manager.aux_runner.register_aux_message_handler(topic, message_handle_func)

    def send_aux_request(
        self,
        targets: [],
        topic: str,
        request: Shareable,
        timeout: float,
        fl_ctx: FLContext,
        optional=False,
        secure=False,
    ) -> dict:
        try:
            return self.send_aux_to_targets(targets, topic, request, timeout, fl_ctx, optional, secure)
        except Exception as e:
            self.logger.error(f"Failed to send the aux_message: {topic} with exception: {secure_format_exception(e)}.")

    def multicast_aux_requests(
        self,
        topic: str,
        target_requests: Dict[str, Shareable],
        timeout: float,
        fl_ctx: FLContext,
        optional: bool = False,
        secure: bool = False,
    ) -> dict:
        if not target_requests:
            return {}

        aux_target_reqs = []
        for name, req in target_requests.items():
            amt = self._get_aux_msg_target(name)
            if not amt:
                self.logger.error(f"unknown AuxMessage target {name}")
            else:
                aux_target_reqs.append((amt, req))

        if not aux_target_reqs:
            return {}

        return self.run_manager.aux_runner.multicast_aux_requests(
            topic=topic,
            target_requests=aux_target_reqs,
            timeout=timeout,
            fl_ctx=fl_ctx,
            optional=optional,
            secure=secure,
        )

    def _get_aux_msg_target(self, name: str):
        if name.lower() == SiteType.SERVER_PARENT:
            return AuxMsgTarget.server_parent_target()

        if name.lower() == SiteType.SERVER:
            return AuxMsgTarget.server_target()

        c = self.get_client_from_name(name)
        if c:
            return AuxMsgTarget.client_target(c)
        else:
            return None

    def _to_aux_msg_targets(self, target_names: List[str]):
        msg_targets = []
        if not target_names:
            # all clients
            for c in self.get_clients():
                msg_targets.append(AuxMsgTarget.client_target(c))
        elif not isinstance(target_names, list):
            raise TypeError(f"invalid target_names {type(target_names)}")
        else:
            # this is a list of targets: check targets
            for t in target_names:
                if not isinstance(t, str):
                    raise TypeError(f"target name must be str but got {type(t)}")

                amt = self._get_aux_msg_target(t)
                if not amt:
                    self.logger.error(f"invalid target {t}")
                    return {}
                else:
                    msg_targets.append(amt)
        return msg_targets

    def send_aux_to_targets(self, targets, topic, request, timeout, fl_ctx, optional, secure):
        msg_targets = self._to_aux_msg_targets(targets)
        if msg_targets:
            return self.run_manager.aux_runner.send_aux_request(
                targets=msg_targets,
                topic=topic,
                request=request,
                timeout=timeout,
                fl_ctx=fl_ctx,
                optional=optional,
                secure=secure,
            )
        else:
            return {}

    def stream_objects(
        self,
        channel: str,
        topic: str,
        stream_ctx: StreamContext,
        targets: List[str],
        producer: ObjectProducer,
        fl_ctx: FLContext,
        optional=False,
        secure=False,
    ):
        if not self.run_manager:
            raise RuntimeError("run_manager has not been created")

        if not self.run_manager.object_streamer:
            raise RuntimeError("object_streamer has not been created")

        return self.run_manager.object_streamer.stream(
            channel=channel,
            topic=topic,
            stream_ctx=stream_ctx,
            targets=self._to_aux_msg_targets(targets),
            producer=producer,
            fl_ctx=fl_ctx,
            secure=secure,
            optional=optional,
        )

    def register_stream_processing(
        self,
        channel: str,
        topic: str,
        factory: ConsumerFactory,
        stream_done_cb=None,
        consumed_cb=None,
        **cb_kwargs,
    ):
        if not self.run_manager:
            raise RuntimeError("run_manager has not been created")

        if not self.run_manager.object_streamer:
            raise RuntimeError("object_streamer has not been created")

        self.run_manager.object_streamer.register_stream_processing(
            channel=channel,
            topic=topic,
            factory=factory,
            stream_done_cb=stream_done_cb,
            consumed_cb=consumed_cb,
            **cb_kwargs,
        )

    def shutdown_streamer(self):
        if self.run_manager and self.run_manager.object_streamer:
            self.run_manager.object_streamer.shutdown()

    def set_job_participants(self, reply: dict) -> None:
        """Takes the participants of the job from the answer of the parent process to the hello of this job process.

        The clients of this process are from then on the participants, by name, whatever became of them. Each
        holds the session token that the parent stated for it; a site without one holds an empty token. The
        roster of the job starts from the state and the site policy that the parent stated, and from then on
        it follows the state that the parent sends with the answers to the probes of this process. A site
        policy that the stated state already violates stops the run; it is not an error of the answer. A site
        that the parent states as lost is announced to the components of the run once the run has started.

        Args:
            reply: the payload of the answer

        Raises:
            Exception: the payload is malformed; nothing of it is taken
        """
        clients = [client_from_dict(client_dict) for client_dict in reply[ServerCommandKey.CLIENTS]]
        stated_roster = reply[ServerCommandKey.ROSTER]
        tokens = reply.get(ServerCommandKey.CLIENT_TOKENS) or {}
        for client in clients:
            client.set_token(tokens.get(client.name) or "")
        roster = self._create_roster(self.args.job_id, clients)
        roster.apply_update(stated_roster)

        self.client_manager.set_clients({client.name: client for client in clients})
        self.job_roster = roster
        link = self.server.parent_link
        # Read on the thread that sends the probes: one attribute, no lock.
        link.roster_version = lambda: roster.version
        link.on_roster = roster.apply_update

    def get_participating_clients(self) -> Dict[str, Client]:
        """Returns the clients of the job that this process runs, by name."""
        return {client.name: client for client in self.client_manager.get_clients().values()}

    def _create_roster(self, job_id: str, clients: List[Client]) -> JobRoster:
        """Creates the roster of the job that this process runs. It is closed when the run gets its end cause."""
        grace = ConfigService.get_float_var(
            name=ConfigVarName.DEAD_CLIENT_GRACE_PERIOD, conf=SystemConfigs.APPLICATION_CONF, default=60.0
        )
        roster = JobRoster(
            job_id,
            clients,
            grace=max(grace, SUSPECT_MIN_GRACE),
            on_violation=self._on_roster_violation,
            fire_event=self._fire_roster_event,
        )
        self.server.end_cause.add_listener(roster.close)
        return roster

    def _on_roster_violation(self, text: str) -> None:
        self.server.stop_run(EndOutcome.EXECUTION_EXCEPTION, EndReason.SITE_POLICY_VIOLATED, text)

    def _fire_roster_event(self, event_type: str, arg: str) -> None:
        if not self.run_manager:
            return
        with self.new_context() as fl_ctx:
            if event_type == EventType.FATAL_SYSTEM_ERROR:
                runner = self.server.server_runner
                if runner:
                    runner.system_panic(arg, fl_ctx)
                return
            if event_type == EventType.CLIENT_DISCONNECTED:
                key = FLContextKey.DISCONNECTED_CLIENT_NAME
            else:
                key = FLContextKey.RECONNECTED_CLIENT_NAME
            fl_ctx.set_prop(key, arg, private=True, sticky=False)
            self.fire_event(event_type, fl_ctx)

    def get_client_disconnect_time(self, client_name: str) -> Optional[float]:
        roster = self.job_roster
        return roster.get_disconnect_time(client_name) if roster else None

    def send_command_to_child_runner_process(
        self, job_id: str, command_name: str, command_data, timeout=5.0, optional=False
    ):
        fqcn = FQCN.join([FQCN.ROOT_SERVER, job_id])
        request = new_cell_message({}, command_data)
        if timeout <= 0.0:
            self.server.cell.fire_and_forget(
                targets=fqcn,
                channel=CellChannel.SERVER_COMMAND,
                topic=command_name,
                message=request,
                optional=optional,
            )
            return None

        return_data = self.server.cell.send_request(
            target=fqcn,
            channel=CellChannel.SERVER_COMMAND,
            topic=command_name,
            request=request,
            timeout=timeout,
            optional=optional,
        )
        rc = return_data.get_header(MessageHeaderKey.RETURN_CODE, CellMsgReturnCode.OK)
        if rc == CellMsgReturnCode.OK:
            return return_data.payload
        return None

    def persist_components(self, fl_ctx: FLContext, completed: bool):
        # Components are not persisted; workflows may still call this.
        return

    def restore_components(self, snapshot: RunSnapshot, fl_ctx: FLContext):
        # A job is never resumed from a component snapshot; the engine spec requires the method.
        return

    def dispatch(self, topic: str, request: Shareable, fl_ctx: FLContext) -> Shareable:
        if self.run_manager and self.run_manager.aux_runner:
            return self.run_manager.aux_runner.dispatch(topic=topic, request=request, fl_ctx=fl_ctx)
        else:
            self.logger.warning("Server is not ready")
            return make_reply(ReturnCode.SERVER_NOT_READY)

    def show_stats(self, job_id) -> dict:
        stats = None
        try:
            stats = self.send_command_to_child_runner_process(
                job_id=job_id,
                command_name=ServerCommandNames.SHOW_STATS,
                command_data={},
            )
        except Exception as ex:
            self.logger.error(f"Failed to show_stats for JOB: {job_id}: {secure_format_exception(ex)}")

        if stats is None:
            stats = {}
        return stats

    def get_errors(self, job_id) -> dict:
        errors = None
        try:
            errors = self.send_command_to_child_runner_process(
                job_id=job_id,
                command_name=ServerCommandNames.GET_ERRORS,
                command_data={},
            )
        except Exception as ex:
            self.logger.error(f"Failed to get_errors for JOB: {job_id}: {secure_format_exception(ex)}")

        if errors is None:
            errors = {}
        return errors

    def reset_errors(self, job_id) -> str:
        errors = None
        try:
            self.send_command_to_child_runner_process(
                job_id=job_id,
                command_name=ServerCommandNames.RESET_ERRORS,
                command_data={},
            )
        except Exception as ex:
            self.logger.error(f"Failed to reset_errors for JOB: {job_id}: {secure_format_exception(ex)}")

        return f"reset the server error stats for job: {job_id}"

    def configure_job_log(self, job_id, data) -> str:
        error = None
        try:
            error = self.send_command_to_child_runner_process(
                job_id=job_id,
                command_name=AdminCommandNames.CONFIGURE_JOB_LOG,
                command_data=data,
            )
        except Exception as ex:
            err = f"Failed to configure_job_log for JOB: {job_id}: {secure_format_exception(ex)}"
            self.logger.error(err)
            return err

        return error

    def _send_admin_requests(self, requests, fl_ctx: FLContext, timeout_secs=10) -> List[ClientReply]:
        return self.server.admin_server.send_requests(requests, fl_ctx, timeout_secs=timeout_secs)

    def check_client_resources(self, job: Job, resource_reqs, fl_ctx: FLContext) -> Dict[str, Tuple[bool, str]]:
        requests = {}
        for site_name, resource_requirements in resource_reqs.items():
            # assume server resource is unlimited
            if site_name == SiteType.SERVER:
                continue
            request = self._make_message_for_check_resource(job, resource_requirements, fl_ctx)

            client = self.get_client_from_name(site_name)
            if client:
                requests.update({client.token: request})
        replies = []
        if requests:
            replies = self._send_admin_requests(requests, fl_ctx, 15)
        result = {}
        for r in replies:
            site_name = r.client_name
            if r.reply:
                error_code = r.reply.get_header(MsgHeader.RETURN_CODE, ReturnCode.OK)
                message = r.reply.body
                if error_code != ReturnCode.OK:
                    refusal = reported_text(message, ProcessEndCause.MAX_DETAIL)
                    self.logger.error(f"Client reply error: {refusal}")
                    result[site_name] = (False, refusal)
                else:
                    enough = message.get_header(ShareableHeader.IS_RESOURCE_ENOUGH, False)
                    token = message.get_header(ShareableHeader.RESOURCE_RESERVE_TOKEN, "")
                    if not enough:
                        token = reported_text(token, ProcessEndCause.MAX_DETAIL)
                    result[site_name] = (enough, token)
            else:
                result[site_name] = (False, "")
        return result

    def _make_message_for_check_resource(self, job, resource_requirements, fl_ctx):
        request = Message(topic=TrainingTopic.CHECK_RESOURCE, body=resource_requirements)
        request.set_header(RequestHeader.JOB_ID, job.job_id)
        request.set_header(RequestHeader.REQUIRE_AUTHZ, "false")
        request.set_header(RequestHeader.ADMIN_COMMAND, AdminCommandNames.CHECK_RESOURCES)

        set_message_security_data(request, job, fl_ctx)
        return request

    def cancel_client_resources(
        self, resource_check_results: Dict[str, Tuple[bool, str]], resource_reqs: Dict[str, dict], fl_ctx: FLContext
    ):
        requests = {}
        reservation_sites = set()
        for site_name, result in resource_check_results.items():
            is_resource_enough, token = result
            if is_resource_enough and token:
                reservation_sites.add(site_name)
                resource_requirements = resource_reqs.get(site_name, {})
                request = Message(topic=TrainingTopic.CANCEL_RESOURCE, body=resource_requirements)
                request.set_header(ShareableHeader.RESOURCE_RESERVE_TOKEN, token)
                client = self.get_client_from_name(site_name)
                if client:
                    requests.update({client.token: request})

        replies = self._send_admin_requests(requests, fl_ctx) if requests else []
        replies_by_site = {reply.client_name: reply for reply in replies}
        for site_name in sorted(reservation_sites):
            client_reply = replies_by_site.get(site_name)
            try:
                timed_out = check_client_replies(
                    [client_reply] if client_reply else [], [site_name], "cancel resources"
                )
            except RuntimeError as e:
                self.logger.error(f"resource cancellation for {site_name} was not acknowledged: {e}")
                continue
            if timed_out:
                self.logger.error(f"resource cancellation for {site_name} timed out")
                continue

            reply = client_reply.reply
            if not isinstance(reply.body, Shareable):
                self.logger.error(f"resource cancellation for {site_name} returned an invalid acknowledgement")
                continue

            cancellation_rc = reply.body.get_return_code()
            if cancellation_rc != ReturnCode.OK:
                self.logger.error(f"resource cancellation for {site_name} returned code {cancellation_rc}")

    def start_client_job(self, job, client_sites, fl_ctx: FLContext):
        requests = {}
        for site, dispatch_info in client_sites.items():
            resource_requirement = dispatch_info.resource_requirements
            token = dispatch_info.token
            request = Message(topic=TrainingTopic.START_JOB, body=resource_requirement)
            request.set_header(RequestHeader.JOB_ID, job.job_id)
            request.set_header(RequestHeader.JOB_META, job.meta)
            request.set_header(ShareableHeader.RESOURCE_RESERVE_TOKEN, token)
            client = self.get_client_from_name(site)
            if client:
                requests.update({client.token: request})
        replies = []
        if requests:
            replies = self._send_admin_requests(requests, fl_ctx, timeout_secs=20)
        return replies

    def register_app_command(self, topic: str, cmd_func, *args, **kwargs):
        self.logger.debug(f"registering app command {topic}")
        ServerCommands.register_app_command(topic, cmd_func, *args, *kwargs)

    def close(self):
        self.executor.shutdown()
        self.shutdown_streamer()


def server_shutdown(server, touch_file):
    with open(touch_file, "a"):
        os.utime(touch_file, None)

    try:
        # server.admin_server.stop()
        server.fl_shutdown()
        # time.sleep(3.0)
    finally:
        security_close()
        server.status = ServerStatus.SHUTDOWN
        # sys.exit(2)
