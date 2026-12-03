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

import hmac
from typing import Optional

from nvflare.apis.client import Client
from nvflare.apis.fl_constant import AdminCommandNames, FLContextKey, ServerCommandKey, ServerCommandNames
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import ReservedHeaderKey, Shareable
from nvflare.apis.utils.fl_context_utils import gen_new_peer_ctx
from nvflare.fuel.f3.cellnet.cell import Cell
from nvflare.fuel.f3.cellnet.core_cell import MessageHeaderKey, ReturnCode, make_reply
from nvflare.fuel.f3.cellnet.defs import MessagePropKey
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.f3.message import Message as CellMessage
from nvflare.fuel.utils.log_utils import get_obj_logger
from nvflare.private.defs import CellChannel, CellMessageHeaderKeys, SpecialTaskName, new_cell_message
from nvflare.private.fed.app.callback_admission import CallbackAdmission
from nvflare.private.fed.utils.end_cause import EndOutcome, EndReason

from .server_commands import ServerCommands


class ServerCommandAgent(object):
    _PARENT_REQUIRED = "Server control requires the parent server"

    def __init__(self, engine, cell: Cell) -> None:
        """To init the CommandAgent.

        Args:
            listen_port: port to listen the command
        """
        self.logger = get_obj_logger(self)
        self._callback_admission = CallbackAdmission()
        self.engine = engine
        self.cell = cell

    def start(self):
        self.cell.register_request_cb(
            channel=CellChannel.SERVER_COMMAND,
            topic="*",
            cb=self.execute_command,
        )
        self.cell.register_request_cb(
            channel=CellChannel.AUX_COMMUNICATION,
            topic="*",
            cb=self.aux_communicate,
        )
        self.logger.info(f"ServerCommandAgent cell register_request_cb: {self.cell.get_fqcn()}")

    def execute_command(self, request: CellMessage) -> CellMessage:

        if not isinstance(request, CellMessage):
            raise RuntimeError("request must be CellMessage but got {}".format(type(request)))
        if not self._callback_admission.enter():
            return make_reply(ReturnCode.SERVICE_UNAVAILABLE)
        try:
            return self._execute_command(request)
        finally:
            self._callback_admission.leave()

    def _execute_command(self, request: CellMessage) -> CellMessage:

        command_name = request.get_header(MessageHeaderKey.TOPIC)
        if command_name == AdminCommandNames.ABORT:
            return self._abort(request)

        command = ServerCommands.get_command(command_name)
        if not command:
            return make_reply(ReturnCode.INVALID_REQUEST, "No server command found", None)

        data = request.payload
        client = None
        if command_name in ServerCommands.client_request_commands_names:
            client = self._resolve_client(request)
            if client is None or not self._token_ok(request, client):
                return make_reply(ReturnCode.AUTHENTICATION_ERROR, "Request from client: missing client token", None)
            data.set_header(ServerCommandKey.FL_CLIENT, client)
        elif not self._from_parent(request):
            return make_reply(ReturnCode.AUTHENTICATION_ERROR, self._PARENT_REQUIRED)

        with self.engine.new_context() as new_fl_ctx:
            if client is not None:
                error = self.engine.server.authentication_check(request)
                if error:
                    return make_reply(ReturnCode.AUTHENTICATION_ERROR, error, None)
                roster = self.engine.job_roster
                if not roster.serves(client.name):
                    return self._refuse_lost_site(command_name, client, new_fl_ctx)
                roster.touch(client.name)

            reply = command.process(data=data, fl_ctx=new_fl_ctx)
            if reply is None:
                return make_reply(ReturnCode.PROCESS_EXCEPTION, "No process results", None)

            return_message = new_cell_message({}, reply)
            return_message.set_header(MessageHeaderKey.RETURN_CODE, ReturnCode.OK)
            if isinstance(reply, Shareable):
                msg_root_id = reply.get_header(ReservedHeaderKey.MSG_ROOT_ID)
                msg_root_ttl = reply.get_header(ReservedHeaderKey.MSG_ROOT_TTL)
                if msg_root_id:
                    return_message.set_header(MessageHeaderKey.MSG_ROOT_ID, msg_root_id)
                if msg_root_ttl:
                    return_message.set_header(MessageHeaderKey.MSG_ROOT_TTL, msg_root_ttl)
            return return_message

    def _resolve_client(self, request: CellMessage) -> Optional[Client]:
        """Returns the participant of the job whose job process sent the request.

        It is the participant whose job cell is the origin of the message. What the sender states about itself
        in the request is not used. None for any other sender.
        """
        roster = self.engine.job_roster
        if roster is None:
            return None
        return roster.client_of_origin(request.get_header(MessageHeaderKey.ORIGIN))

    @staticmethod
    def _token_ok(request: CellMessage, client: Client) -> bool:
        """Tells whether the request shows the session token of the participant.

        It is the token that the parent stated for the participant when it answered the hello of this process.
        A participant without a token is never served.
        """
        shown, held = request.get_header(CellMessageHeaderKeys.TOKEN, None), client.get_token()
        if not (isinstance(shown, str) and isinstance(held, str) and shown and held):
            return False
        return hmac.compare_digest(shown.encode(), held.encode())

    def _refuse_lost_site(self, command_name: str, client: Client, fl_ctx: FLContext) -> CellMessage:
        """Answers the job process of a participant that the parent holds as lost: it takes no part any more.

        A task request is answered with the task that makes the job process end its run; a result is refused.
        """
        self.logger.info(f"refused {command_name} of site {client.name}: the site is no longer part of this job")
        if command_name != ServerCommandNames.GET_TASK:
            return make_reply(
                ReturnCode.AUTHENTICATION_ERROR, f"site {client.name} is no longer part of this job", None
            )
        task = Shareable()
        task.set_header(ServerCommandKey.TASK_NAME, SpecialTaskName.END_RUN)
        task.set_header(FLContextKey.TASK_ID, "")
        task.add_cookie(FLContextKey.TASK_ID, "")
        task.set_peer_context(gen_new_peer_ctx(fl_ctx))
        return new_cell_message({MessageHeaderKey.RETURN_CODE: ReturnCode.OK}, task)

    @staticmethod
    def _from_parent(request: CellMessage) -> bool:
        # Relayed client traffic also arrives through the parent server. Require both
        # the original sender and the authenticated last-hop peer to be the parent.
        peer = request.get_prop(MessagePropKey.ENDPOINT)
        return (
            request.get_header(MessageHeaderKey.ORIGIN) == FQCN.ROOT_SERVER
            and peer is not None
            and peer.name == FQCN.ROOT_SERVER
        )

    def _abort(self, request: CellMessage) -> CellMessage:
        """Records the stop of the run and answers with the end cause of this process.

        It needs neither a run manager nor a runner, so it works from the moment the job cell exists, and it
        does not wait for the run to end.
        """
        if not self._from_parent(request):
            return make_reply(ReturnCode.AUTHENTICATION_ERROR, self._PARENT_REQUIRED)

        data = request.payload
        reason = data.get_header(ServerCommandKey.REASON) if isinstance(data, Shareable) else None
        detail = str(reason or "abort requested by the server")
        server = self.engine.server
        if server.stop_run(EndOutcome.ABORTED, EndReason.STOP_REQUESTED, detail):
            self.logger.info(f"the parent server stops the run: {detail}")
        cause = server.end_cause.to_dict()
        return new_cell_message(
            {MessageHeaderKey.RETURN_CODE: ReturnCode.OK}, {key: cause[key] for key in ("outcome", "reason")}
        )

    def aux_communicate(self, request: CellMessage) -> CellMessage:

        assert isinstance(request, CellMessage), "request must be CellMessage but got {}".format(type(request))
        if not self._callback_admission.enter():
            return make_reply(ReturnCode.SERVICE_UNAVAILABLE)
        try:
            return self._aux_communicate(request)
        finally:
            self._callback_admission.leave()

    def _aux_communicate(self, request: CellMessage) -> CellMessage:
        data = request.payload

        topic = request.get_header(MessageHeaderKey.TOPIC)
        with self.engine.new_context() as fl_ctx:
            error = self.engine.server.authentication_check(request)
            if error:
                return make_reply(ReturnCode.AUTHENTICATION_ERROR, error, None)

            engine = fl_ctx.get_engine()
            if not engine:
                # I (SJ) cannot process this request because my engine is not set yet.
                # This happens only when a CJ became ready quickly and send runner_sync request to the SJ.
                # I'll simply tell it that my service is not available, and it will retry.
                return make_reply(ReturnCode.SERVICE_UNAVAILABLE)

            # The sender is kept separate from the sender-controlled peer context that aux handlers use. For a
            # cell that is not the job cell of a participant it is the transport header that the cell
            # authenticator validates.
            client = self._resolve_client(request)
            if client is None:
                client_name = request.get_header(CellMessageHeaderKeys.CLIENT_NAME)
            else:
                client_name = client.name
                self.engine.job_roster.touch(client_name)
            fl_ctx.set_prop(FLContextKey.CLIENT_NAME, client_name, private=True, sticky=False)
            reply = engine.dispatch(topic=topic, request=data, fl_ctx=fl_ctx)
            if reply:
                shared_fl_ctx = gen_new_peer_ctx(fl_ctx)
                reply.set_peer_context(shared_fl_ctx)
            return new_cell_message({MessageHeaderKey.RETURN_CODE: ReturnCode.OK}, reply)

    def shutdown(self):
        self._callback_admission.close()

    def wait_for_callbacks(self, timeout: float) -> bool:
        return self._callback_admission.wait(timeout)
