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


"""Isolated worker startup shared by unit checks and process integration tests."""

import logging
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, ReturnCode
from nvflare.fuel.f3.message import Message as CellMessage
from nvflare.private.admin_defs import error_reply, ok_reply
from nvflare.private.defs import JobStatusAck, JobStatusReplyKey, RequestHeader
from nvflare.private.fed.app.client import worker_process
from nvflare.private.fed.client.client_app_runner import ClientAppRunner

JOB_CELL_FQCN = "site-1.job-1"
PARENT_FQCN = "site-1"


def status_reply(ack=JobStatusAck.ACCEPTED, detail="", return_code=ReturnCode.OK, error=None):
    """What comes back for a status notification that a client job sent to its client parent.

    Args:
        ack, detail: the answer of the parent
        return_code: how the request ended on the way; only ReturnCode.OK carries an answer
        error: the text of an error reply, for a parent that refused or failed to process the notification
    """
    payload = None
    if return_code == ReturnCode.OK:
        if error is not None:
            payload = error_reply(error)
        else:
            payload = ok_reply(body={JobStatusReplyKey.ACK: ack, JobStatusReplyKey.DETAIL: detail})
    reply = CellMessage(payload=payload)
    reply.set_header(MessageHeaderKey.RETURN_CODE, return_code)
    return reply


def fed_client_with_parent(answer=None):
    """A fed client whose job cell is connected to a client parent.

    Args:
        answer: called with the keyword arguments of each request to the parent, returns the reply; without
            it the parent accepts every status notification.
    """
    client = MagicMock()
    client._get_project_name.return_value = "project"
    client.cell.core_cell.get_fqcn.return_value = JOB_CELL_FQCN
    client.cell.core_cell.is_cell_connected.return_value = True
    client.cell.send_request.side_effect = answer if answer is not None else lambda **_request: status_reply()
    return client


def notifications(client):
    """Every status notification the client job sent to its parent so far, in order."""
    return [call.kwargs["request"].payload for call in client.cell.send_request.call_args_list]


def notified_statuses(client):
    """The status of every notification the client job sent to its parent so far, in order."""
    return [message.get_header(RequestHeader.JOB_STATUS) for message in notifications(client)]


@contextmanager
def _worker_runtime(workspace_root, runner, mock_upload=True):
    """Use the real worker/app runner with isolated startup and transport.

    The client parent accepts every status notification. A worker that loses its parent arms the timer that
    ends an orphaned job process; what the timer calls is replaced, so that it cannot end the test process.
    """
    args = SimpleNamespace(
        set=[],
        workspace=str(workspace_root),
        client_name="site-1",
        job_id="job-1",
        token="test",
        token_signature="test",
        ssid="test",
        sp_target="localhost:8002",
        sp_scheme="tcp",
    )
    client = fed_client_with_parent()
    config = MagicMock()
    config.base_deployer.create_fed_client.return_value = client
    workspace = MagicMock()
    workspace.get_app_dir.return_value = str(workspace_root / "job-1" / "app_site-1")
    workspace.get_file_path_in_root.side_effect = lambda name: str(workspace_root / name)

    with ExitStack() as stack:
        for name in (
            "download_workspace",
            "refresh_custom_dir_import_path",
            "set_stats_pool_config_for_job",
            "fobs_initialize",
            "security_init_for_job",
            "register_ext_decomposers",
            "configure_logging",
            "JobResourceCollector",
            "snapshot_message_traffic",
            "write_terminal_handoff",
        ):
            stack.enter_context(patch.object(worker_process, name))
        if mock_upload:
            stack.enter_context(patch.object(worker_process, "upload_results_on_shutdown"))
        stack.enter_context(patch.object(worker_process, "_orphan_exit"))
        stack.enter_context(patch.object(worker_process, "Workspace", return_value=workspace))
        stack.enter_context(patch.object(worker_process, "FLClientStarterConfiger", return_value=config))
        stack.enter_context(patch.object(worker_process, "create_stats_pool_files_for_job", return_value=None))
        stack.enter_context(patch.object(worker_process, "get_script_logger", return_value=logging.getLogger("worker")))
        stack.enter_context(
            patch.object(worker_process, "monitor_parent_process", lambda _runner, _pid, event: event.wait())
        )
        stack.enter_context(patch.object(ClientAppRunner, "create_client_runner", return_value=runner))
        stack.enter_context(patch.object(ClientAppRunner, "start_command_agent"))
        stack.enter_context(patch.object(ClientAppRunner, "sync_up_parents_process"))
        yield args, client
