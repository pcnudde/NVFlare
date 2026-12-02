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

from nvflare.apis.fl_constant import AdminCommandNames, FLContextKey, ServerCommandKey
from nvflare.apis.shareable import ReservedHeaderKey, Shareable
from nvflare.apis.utils.fl_context_utils import gen_new_peer_ctx
from nvflare.fuel.f3.cellnet.cell import Cell
from nvflare.fuel.f3.cellnet.core_cell import MessageHeaderKey, ReturnCode, make_reply
from nvflare.fuel.f3.cellnet.defs import MessagePropKey
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.f3.message import Message as CellMessage
from nvflare.fuel.utils.log_utils import get_obj_logger
from nvflare.private.defs import CellChannel, CellMessageHeaderKeys, new_cell_message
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

        # data = fobs.loads(request.payload)
        data = request.payload

        token = request.get_header(CellMessageHeaderKeys.TOKEN, None)
        # client_name = request.get_header(CellMessageHeaderKeys.CLIENT_NAME, None)
        client = None
        if token:
            client = self._get_client(token)
            if client:
                data.set_header(ServerCommandKey.FL_CLIENT, client)

        command = ServerCommands.get_command(command_name)
        if command:
            if command_name in ServerCommands.client_request_commands_names:
                if not client:
                    return make_reply(
                        ReturnCode.AUTHENTICATION_ERROR,
                        "Request from client: missing client token",
                        None,
                    )
            elif not self._from_parent(request):
                return make_reply(ReturnCode.AUTHENTICATION_ERROR, self._PARENT_REQUIRED)

            with self.engine.new_context() as new_fl_ctx:
                if command_name in ServerCommands.client_request_commands_names:
                    error = self.engine.server.authentication_check(request)
                    if error:
                        return make_reply(ReturnCode.AUTHENTICATION_ERROR, error, None)
                    self._note_request_of(client.name)

                reply = command.process(data=data, fl_ctx=new_fl_ctx)
                if reply is not None:
                    return_message = new_cell_message({}, reply)
                    return_message.set_header(MessageHeaderKey.RETURN_CODE, ReturnCode.OK)

                    if isinstance(reply, Shareable):
                        msg_root_id = reply.get_header(ReservedHeaderKey.MSG_ROOT_ID)
                        msg_root_ttl = reply.get_header(ReservedHeaderKey.MSG_ROOT_TTL)
                        if msg_root_id:
                            return_message.set_header(MessageHeaderKey.MSG_ROOT_ID, msg_root_id)
                        if msg_root_ttl:
                            return_message.set_header(MessageHeaderKey.MSG_ROOT_TTL, msg_root_ttl)
                else:
                    return_message = make_reply(ReturnCode.PROCESS_EXCEPTION, "No process results", None)
                return return_message
        else:
            return make_reply(ReturnCode.INVALID_REQUEST, "No server command found", None)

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

    def _get_client(self, token):
        fl_server = self.engine.server
        client_manager = fl_server.client_manager
        clients = client_manager.clients
        return clients.get(token)

    def _note_request_of(self, client_name) -> None:
        """Tells the roster of the job that a request of this site's job process arrived.

        The name is that of the authenticated sender; what the sender states about itself in the request is not
        used.
        """
        roster = self.engine.job_roster
        if roster is not None and isinstance(client_name, str):
            roster.touch(client_name)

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

            # The cell authenticator validates this transport header. Keep it
            # separate from sender-controlled peer context used by aux handlers.
            client_name = request.get_header(CellMessageHeaderKeys.CLIENT_NAME)
            fl_ctx.set_prop(FLContextKey.CLIENT_NAME, client_name, private=True, sticky=False)
            self._note_request_of(client_name)
            reply = engine.dispatch(topic=topic, request=data, fl_ctx=fl_ctx)
            if reply:
                shared_fl_ctx = gen_new_peer_ctx(fl_ctx)
                reply.set_peer_context(shared_fl_ctx)
            return new_cell_message({MessageHeaderKey.RETURN_CODE: ReturnCode.OK}, reply)

    def shutdown(self):
        self._callback_admission.close()

    def wait_for_callbacks(self, timeout: float) -> bool:
        return self._callback_admission.wait(timeout)
