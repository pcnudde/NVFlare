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
import os
import threading
import time
from typing import Callable, Optional, Tuple

import nvflare
from nvflare.apis.fl_constant import ConfigVarName, FLContextKey, SystemConfigs
from nvflare.apis.fl_context import FLContext
from nvflare.apis.workspace import Workspace
from nvflare.fuel.f3.cellnet.cell import ReturnCode as CellReturnCode
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.utils.config_service import ConfigService
from nvflare.fuel.utils.log_utils import get_module_logger
from nvflare.job_config.defs import ExecutionLifetime
from nvflare.job_config.task_execution import get_client_execution_lifetime
from nvflare.private.admin_defs import Message, MsgHeader
from nvflare.private.admin_defs import ReturnCode as AdminReturnCode
from nvflare.private.defs import (
    CellChannel,
    CellMessageHeaderKeys,
    ClientEndReason,
    JobStatusAck,
    JobStatusReplyKey,
    RequestHeader,
    TrainingTopic,
    new_cell_message,
)
from nvflare.private.fed.app.fl_conf import create_privacy_manager
from nvflare.private.fed.client.client_json_config import ClientJsonConfigurator
from nvflare.private.fed.client.client_run_manager import ClientRunManager
from nvflare.private.fed.client.client_runner import ClientRunner
from nvflare.private.fed.client.client_status import ClientStatus
from nvflare.private.fed.client.command_agent import CommandAgent
from nvflare.private.fed.resource_stats.collector import configure_task_collection
from nvflare.private.fed.runner import Runner
from nvflare.private.fed.utils.end_cause import EndOutcome, ProcessEndCause
from nvflare.private.fed.utils.fed_utils import authorize_build_component, get_job_meta_from_workspace
from nvflare.private.privacy_manager import PrivacyService
from nvflare.utils.job_launcher_utils import validate_cj_execution_lifetime

_NOTIFY_RETRY_INTERVAL = 0.5


class ClientAppRunner(Runner):

    logger = get_module_logger(__module__, __qualname__)

    def __init__(
        self,
        end_cause: Optional[ProcessEndCause] = None,
        launch_id: str = "",
        orphan_end_grace: float = 0.0,
        orphan_exit: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Initializes the ClientAppRunner.

        Args:
            end_cause: where the cause that ends the run of this job process is recorded. It exists before the
                client runner does, so whatever ends the run first is kept, also before there is a runner.
            launch_id: the id that the client parent gave to this launch of the client job. Every status
                notification carries it, so that the parent can tell this job process from an earlier one.
            orphan_end_grace: how long the end of the run may take, in seconds, once nobody is left who could
                stop this job process: its client parent is gone or does not track it.
            orphan_exit: called with the reason when that time is over; it ends the process. Without it the
                end of the run is not bounded.
        """
        super().__init__()
        self.end_cause = end_cause if end_cause is not None else ProcessEndCause()
        self.launch_id = launch_id
        self.orphan_end_grace = orphan_end_grace
        self.orphan_exit = orphan_exit
        self.command_agent = None
        self.client_runner = None
        self.run_started = False
        self.job_id = None
        self.notify_timeout = 5.0
        self.retry_timeout = 15.0
        self._cell = None
        self._cp_fqcn = None
        self._cp_connected = threading.Event()
        self._parent_gone = threading.Event()
        self._last_status = None  # the latest STARTED or READY sent; repeated after a reconnection to the parent
        self._report_settled = False  # the parent has the terminal report, or will not take one from this process
        self._orphan_lock = threading.Lock()
        self._orphan_timer = None

    def start_run(self, app_root, args, config_folder, federated_client, secure_train, event_handlers):
        # Connect the CJ to its CP and the FL server using args populated by the CP. The job cell comes
        # first, so the job config is built, and can fail, with the connection to the parent in place.
        project_name = federated_client._get_project_name()
        federated_client.connect_to_server(project_name, args.sp_target, args.sp_scheme)
        self._bind_parent(federated_client.cell, args.job_id)

        self.client_runner = self.create_client_runner(
            app_root, args, config_folder, federated_client, secure_train, event_handlers
        )
        federated_client.set_client_runner(self.client_runner)
        self._read_notify_timeouts()

        with self.client_runner.engine.new_context() as fl_ctx:
            self.start_command_agent(args, federated_client, fl_ctx)

        self.sync_up_parents_process(federated_client)

        self._announce(ClientStatus.STARTED)
        federated_client.status = ClientStatus.STARTED

        def on_ready():
            self.run_started = True
            self._announce(ClientStatus.READY)

        # A run whose end cause is already recorded is not started. The end is reported when the task loop is
        # left, before any END_RUN handler; report_end() repeats a report that the parent did not acknowledge.
        self.client_runner.run(app_root, args, on_ready=on_ready, on_end=lambda: self.report_end(retry=False))
        federated_client.status = ClientStatus.STOPPED

    def _bind_parent(self, cell, job_id) -> None:
        """Takes the cell that reaches the client parent, and watches the connection to the parent."""
        self.job_id = str(job_id)
        self._cp_fqcn = FQCN.get_parent(cell.core_cell.get_fqcn())
        # Registered before the connection is looked at, so that a connection made in between is not missed.
        cell.core_cell.set_cell_connected_cb(self._on_cell_connected)
        self._cell = cell

    def _read_notify_timeouts(self) -> None:
        """Takes the notification timeouts of the job config.

        Called once the job config is loaded: a value that is looked up before stays the default for the whole
        process. A job config that cannot be used is reported with the defaults.
        """
        self.notify_timeout = ConfigService.get_float_var(
            name=ConfigVarName.NOTIFY_CP_MSG_TIMEOUT, conf=SystemConfigs.APPLICATION_CONF, default=self.notify_timeout
        )
        self.retry_timeout = ConfigService.get_float_var(
            name=ConfigVarName.NOTIFY_CP_RETRY_TIMEOUT,
            conf=SystemConfigs.APPLICATION_CONF,
            default=self.retry_timeout,
        )

    @staticmethod
    def _set_fl_context(fl_ctx: FLContext, app_root, args, workspace, secure_train):
        fl_ctx.set_prop(FLContextKey.CLIENT_NAME, args.client_name, private=False)
        fl_ctx.set_prop(FLContextKey.WORKSPACE_ROOT, args.workspace, private=True)
        fl_ctx.set_prop(FLContextKey.ARGS, args, sticky=True)
        fl_ctx.set_prop(FLContextKey.APP_ROOT, app_root, private=True, sticky=True)
        fl_ctx.set_prop(FLContextKey.WORKSPACE_OBJECT, workspace, private=True)
        fl_ctx.set_prop(FLContextKey.SECURE_MODE, secure_train, private=True, sticky=True)
        fl_ctx.set_prop(FLContextKey.CURRENT_RUN, args.job_id, private=False, sticky=True)
        fl_ctx.set_prop(FLContextKey.CURRENT_JOB_ID, args.job_id, private=False, sticky=True)

    def create_client_runner(self, app_root, args, config_folder, federated_client, secure_train, event_handlers=None):
        workspace = Workspace(args.workspace, args.client_name, config_folder)
        fl_ctx = FLContext()
        self._set_fl_context(fl_ctx, app_root, args, workspace, secure_train)
        client_config_file_name = os.path.join(app_root, args.client_config)
        args.set.append(f"secure_train={secure_train}")
        conf = ClientJsonConfigurator(
            workspace_obj=workspace,
            config_file_name=client_config_file_name,
            app_root=app_root,
            args=args,
            kv_list=args.set,
        )
        # Includes, format search and image environment can resolve differently
        # here than at submission/CP. Check before building any app component.
        execution_lifetime = get_client_execution_lifetime(conf.config_data)
        validate_cj_execution_lifetime(
            get_job_meta_from_workspace(workspace, args.job_id),
            args.client_name,
            execution_lifetime,
        )
        if execution_lifetime == ExecutionLifetime.TASK:
            # Reuse the existing configuration decision before components or
            # workers are built, without resetting the measurement window.
            configure_task_collection()
        conf.set_component_build_authorizer(
            authorize_build_component, fl_ctx=fl_ctx, event_handlers=event_handlers or []
        )
        conf.configure()

        runner_config = conf.runner_config

        # configure privacy control!
        privacy_manager = create_privacy_manager(workspace, names_only=False)
        if privacy_manager.is_policy_defined():
            if privacy_manager.components:
                for cid, comp in privacy_manager.components.items():
                    runner_config.add_component(cid, comp)

        # initialize Privacy Service
        PrivacyService.initialize(privacy_manager)

        run_manager = self.create_run_manager(args, conf, federated_client, workspace)
        federated_client.run_manager = run_manager
        federated_client.runner_config = runner_config
        federated_client.handlers = conf.runner_config.handlers
        with run_manager.new_context() as fl_ctx:
            self._set_fl_context(fl_ctx, app_root, args, workspace, secure_train)
            client_runner = ClientRunner(
                config=conf.runner_config,
                client_config=federated_client.client_args,
                job_id=args.job_id,
                engine=run_manager,
                end_cause=self.end_cause,
            )
            run_manager.add_handler(client_runner)
            fl_ctx.set_prop(FLContextKey.RUNNER, client_runner, private=True)

            # self.start_command_agent(args, client_runner, federated_client, fl_ctx)
        return client_runner

    def create_run_manager(self, args, conf, federated_client, workspace):
        return ClientRunManager(
            client_name=args.client_name,
            job_id=args.job_id,
            workspace=workspace,
            client=federated_client,
            components=conf.runner_config.components,
            handlers=conf.runner_config.handlers,
            conf=conf,
        )

    def start_command_agent(self, args, federated_client, fl_ctx):
        # Start the command agent
        self.command_agent = CommandAgent(federated_client)
        self.command_agent.start(fl_ctx)

    def sync_up_parents_process(self, federated_client):
        run_manager = federated_client.run_manager
        with run_manager.new_context() as fl_ctx:
            run_manager.get_job_clients(fl_ctx)

    def _announce(self, status) -> None:
        """Tells the client parent that this client job has started or is ready, and acts on the answer."""
        ack, detail = self._notify(status)
        self._last_status = status
        self._on_ack(ack, detail)

    def _notify(self, status, body: Optional[dict] = None, retry: bool = True) -> Tuple[str, str]:
        """Tells the client parent the status of this client job.

        Args:
            status: ClientStatus.STARTED, READY or STOPPED
            body: for STOPPED the cause that ended the run, as ``ProcessEndCause.to_dict()`` gives it
            retry: repeat the notification until the parent answers it or the retry time is over

        Returns: (JobStatusAck, detail) of the parent's answer; ("", "") when the parent did not answer. Only
            JobStatusAck.ACCEPTED acknowledges the notification; NOT_TRACKED and REJECTED are final as well.
        """
        message = Message(topic=TrainingTopic.NOTIFY_JOB_STATUS, body=body or {})
        message.set_header(RequestHeader.JOB_ID, self.job_id)
        message.set_header(RequestHeader.JOB_STATUS, status)
        message.set_header(RequestHeader.CJ_LAUNCH_ID, self.launch_id)
        message.set_header(CellMessageHeaderKeys.NVFLARE_VERSION, nvflare.__version__)

        start_time = time.monotonic()
        deadline = start_time + self.retry_timeout
        if not self._cell.core_cell.is_cell_connected(self._cp_fqcn):
            self._cp_connected.wait(self.retry_timeout)
        num_tries = 0
        while True:
            num_tries += 1
            reply = self._cell.send_request(
                target=self._cp_fqcn,
                channel=CellChannel.CLIENT_MAIN,
                topic=message.topic,
                request=new_cell_message({}, message),
                timeout=self.notify_timeout,
                optional=True,
            )
            ack, detail, final = self._read_answer(reply)
            duration = time.monotonic() - start_time
            if ack:
                self.logger.info(
                    f"notified status {status} to {self._cp_fqcn} in {duration} seconds after {num_tries} tries: "
                    f"{ack}{f' ({detail})' if detail else ''}"
                )
                return ack, detail
            if final or not retry or time.monotonic() >= deadline or not self._wait_before_retry(status):
                self.logger.error(
                    f"cannot notify status {status} to {self._cp_fqcn} in {duration} seconds after {num_tries} "
                    f"tries: {detail}"
                )
                return "", ""

    @staticmethod
    def _read_answer(reply) -> Tuple[str, str, bool]:
        """Returns (ack, detail, final) of a reply. Without an ack, final says that a repetition cannot help."""
        return_code = reply.get_header(MessageHeaderKey.RETURN_CODE)
        if return_code != CellReturnCode.OK:
            return "", f"return code {return_code}", False
        answer = reply.payload
        if not isinstance(answer, Message):
            return "", f"invalid reply of type {type(answer)}", True
        if answer.get_header(MsgHeader.RETURN_CODE) != AdminReturnCode.OK:
            return "", f"error reply: {answer.body}", True
        body = answer.body if isinstance(answer.body, dict) else {}
        ack = body.get(JobStatusReplyKey.ACK)
        if ack not in (JobStatusAck.ACCEPTED, JobStatusAck.NOT_TRACKED, JobStatusAck.REJECTED):
            return "", f"reply without a known answer: {answer.body}", True
        return ack, str(body.get(JobStatusReplyKey.DETAIL) or ""), True

    def _wait_before_retry(self, status) -> bool:
        """Waits until the next try of a notification is due. Returns whether the notification is still wanted."""
        if status == ClientStatus.STOPPED:
            return not self._parent_gone.wait(_NOTIFY_RETRY_INTERVAL)
        # A status of a run that has ended meanwhile says nothing: the terminal report follows.
        return not self.client_runner.run_abort_signal.wait(_NOTIFY_RETRY_INTERVAL)

    def _on_ack(self, ack: str, detail: str) -> None:
        """Ends the run when the client parent answered that it does not want this job process."""
        if ack == JobStatusAck.NOT_TRACKED:
            self.end_cause.set(
                EndOutcome.ABORTED, ClientEndReason.NOT_TRACKED, detail or "not tracked by the client parent"
            )
            self._arm_orphan_exit("not tracked by the client parent")
        elif ack == JobStatusAck.REJECTED:
            self.end_cause.set(
                EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.CONFIG_ERROR, detail or "rejected by the client parent"
            )
        else:
            return
        # The parent said what it has to say to this job process: it takes no report of the end.
        self._report_settled = True
        self.stop()

    def report_end(self, retry: bool = True) -> None:
        """Sends the terminal report of this client job to the client parent, unless that is settled.

        Args:
            retry: repeat the report until the parent answers it or the retry time is over
        """
        if self._cell is None or self._report_settled or self._parent_gone.is_set():
            return
        cause = self.end_cause
        self.logger.info(f"client job run ended: outcome={cause.outcome}, reason={cause.reason}, detail={cause.detail}")
        ack, _ = self._notify(ClientStatus.STOPPED, cause.to_dict(), retry=retry)
        if not ack:
            return
        self._report_settled = True
        if ack == JobStatusAck.NOT_TRACKED:
            self._arm_orphan_exit("not tracked by the client parent")

    def _on_cell_connected(self, agent) -> None:
        """Called by the cell, in its own thread, when a connection to another cell is established."""
        if agent.get_fqcn() != self._cp_fqcn:
            return
        self._cp_connected.set()
        if self._last_status is not None and not self.end_cause.is_set():
            # The parent on the other side may be a new process that knows nothing of this client job.
            threading.Thread(target=self._reannounce, name="cp_reannounce", daemon=True).start()

    def _reannounce(self) -> None:
        if self.end_cause.is_set():
            return
        self._on_ack(*self._notify(self._last_status))

    def _arm_orphan_exit(self, why: str) -> None:
        """Bounds the end of a run that nobody can stop any more. Called from any thread; never blocks."""
        if self.orphan_exit is None:
            return
        with self._orphan_lock:
            if self._orphan_timer is not None:
                return
            self._orphan_timer = threading.Timer(self.orphan_end_grace, self.orphan_exit, args=(why,))
            self._orphan_timer.daemon = True
            self._orphan_timer.start()

    def close(self):
        if self.command_agent:
            self.command_agent.shutdown()

    def wait_for_command_callbacks(self, timeout: float) -> bool:
        if not self.command_agent:
            return True
        return self.command_agent.wait_for_callbacks(timeout)

    def stop(self):
        if self.client_runner:
            self.client_runner.abort()

    def parent_lost(self):
        """Ends the run because the client parent process is gone."""
        self.end_cause.set(EndOutcome.ABORTED, ClientEndReason.PARENT_LOST, "client parent process is gone")
        self._parent_gone.set()
        self._arm_orphan_exit("client parent process is gone")
        self.stop()
