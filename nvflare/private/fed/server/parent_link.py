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

"""What a server job process asks of its parent, the server process that owns the job.

The parent answers every request with what it wants from the job process: nothing, or a stop of the run. A job
process whose parent is gone, or does not own it any more, stops its run.
"""

import threading
from typing import Callable, Optional

from nvflare.apis.fl_constant import ServerCommandKey, ServerCommandNames
from nvflare.fuel.f3.cellnet.cell import Cell
from nvflare.fuel.f3.cellnet.core_cell import Message
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, ReturnCode
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.utils.log_utils import get_obj_logger
from nvflare.private.defs import CellChannel, CellMessageHeaderKeys, JobProcessReplyKey, new_cell_message
from nvflare.private.fed.utils.end_cause import EndOutcome, EndReason, ProcessEndCause
from nvflare.security.logging import secure_format_exception, secure_log_traceback


class ParentLink:
    """The requests of a server job process to its parent process.

    ``parent_lost`` is called by the thread that watches the parent process; everything else runs on the main
    thread. No method raises: a request that fails counts as one that got no answer.
    """

    PROBE_TIMEOUT = 2.0

    def __init__(self, cell: Cell, job_id: str, end_cause: ProcessEndCause, stop_run: Callable[[str, str, str], bool]):
        """Creates the link.

        Args:
            cell: the cell of the job process
            job_id: the job of this process, as given to the process when it was launched
            end_cause: the end cause of this process
            stop_run: records an end cause (outcome, reason, detail) and stops the run; never blocks
        """
        self._cell = cell
        self._job_id = job_id
        self._end_cause = end_cause
        self._stop_run = stop_run
        self._logger = get_obj_logger(self)

        # Set once: the parent process is gone, or it answered that it does not own this job process.
        self.owner_gone = threading.Event()

        # Set by the owner of the job roster: the version of the roster that this process holds, sent with every
        # probe, and the receiver of a roster that the parent sends back. The receiver must not block.
        self.roster_version: Optional[Callable[[], int]] = None
        self.on_roster: Optional[Callable[[dict], bool]] = None

    def probe(self) -> None:
        """Asks the parent whether it still owns this job process and wants the run to go on.

        A stop in the answer is applied before the roster of the same answer is handed over, so that a stop by
        the parent is never taken for a loss of sites. No answer changes nothing: the next probe follows.
        """
        headers = {}
        if self.roster_version is not None:
            headers[CellMessageHeaderKeys.ROSTER_VERSION] = self.roster_version()
        reply = self._request(ServerCommandNames.HEARTBEAT, self.PROBE_TIMEOUT, headers)
        if not self._answered(reply):
            return

        payload = reply.payload
        self._apply_directive(payload)
        roster = payload.get(ServerCommandKey.ROSTER) if isinstance(payload, dict) else None
        if roster is not None and self.on_roster is not None:
            try:
                self.on_roster(roster)
            except Exception as e:
                self._logger.error(f"cannot apply the job roster sent by the parent: {secure_format_exception(e)}")
                secure_log_traceback(self._logger)

    def contact(self, period: float) -> float:
        """Talks to the parent once while the run is in its end sequence.

        Args:
            period: the probe period

        Returns: seconds until the next contact is due
        """
        self.probe()
        return period

    def parent_lost(self) -> None:
        """Stops the run because the parent process is gone."""
        self.owner_gone.set()
        self._stop_run(EndOutcome.ABORTED, EndReason.PARENT_LOST, "parent process is gone")

    def _apply_directive(self, payload) -> Optional[str]:
        """Applies the stop that the parent may have put into its answer.

        Returns: the reason code of the stop, None when the answer has none
        """
        code = payload.get(JobProcessReplyKey.STOP) if isinstance(payload, dict) else None
        if not code:
            return None

        detail = str(payload.get(JobProcessReplyKey.DETAIL) or "")
        if code == EndReason.STOP_REQUESTED:
            detail = detail or "stop requested by the server"
        else:
            # Anything but a stop request means that the parent is not the owner of this job process.
            code = EndReason.NOT_TRACKED
            detail = detail or "the server does not track this job"
            self.owner_gone.set()
        self._stop_run(EndOutcome.ABORTED, code, detail)
        return code

    def _request(self, topic: str, timeout: float, headers: Optional[dict] = None) -> Optional[Message]:
        """Sends a request to the parent.

        Returns: the reply, None when the request could not be sent
        """
        request = new_cell_message({CellMessageHeaderKeys.JOB_ID: self._job_id, **(headers or {})}, {})
        try:
            return self._cell.send_request(
                target=FQCN.ROOT_SERVER,
                channel=CellChannel.SERVER_PARENT_LISTENER,
                topic=topic,
                request=request,
                timeout=timeout,
                optional=True,
            )
        except Exception as e:
            self._logger.debug(f"cannot send {topic} to the parent: {secure_format_exception(e)}")
            return None

    @staticmethod
    def _answered(reply: Optional[Message]) -> bool:
        return reply is not None and reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
