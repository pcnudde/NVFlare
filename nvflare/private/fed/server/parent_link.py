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

"""What a server job process asks of and tells its parent, the server process that owns the job.

The parent answers every request with what it wants from the job process: nothing, or a stop of the run. A job
process whose parent is gone, or does not own it any more, stops its run. How the run ended is told to the
parent until the parent has acknowledged it.
"""

import threading
import time
from typing import Callable, Optional

import nvflare
from nvflare.apis.fl_constant import ServerCommandKey, ServerCommandNames
from nvflare.fuel.f3.cellnet.cell import Cell
from nvflare.fuel.f3.cellnet.core_cell import Message
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, ReturnCode
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.utils.log_utils import get_obj_logger
from nvflare.private.defs import CellChannel, CellMessageHeaderKeys, JobProcessReplyKey, new_cell_message
from nvflare.private.fed.utils.end_cause import EndOutcome, EndReason, ProcessEndCause
from nvflare.private.fed.utils.fed_utils import wait_for_cell_connection
from nvflare.security.logging import secure_format_exception, secure_log_traceback


class ParentLink:
    """The requests of a server job process to its parent process.

    ``parent_lost`` is called by the thread that watches the parent process; everything else runs on the main
    thread. Only ``hello`` raises: any other request that fails counts as one that got no answer.

    The terminal report tells the parent the end cause of the run. It is owed for every cause that the parent
    did not create itself, as soon as the cause is set and until the parent acknowledges it or is gone.
    """

    # The hello has one budget for the wait for the connection to the parent and for all its attempts.
    HELLO_BUDGET = 30.0
    # The parent can lose a hello that reaches it before it has finished setting up the connection. The time
    # allowed for an answer therefore starts short and doubles with every attempt, so that a lost hello is cheap.
    HELLO_TIMEOUT_MIN = 0.5
    HELLO_TIMEOUT = 5.0
    HELLO_RETRY_MIN = 0.1
    HELLO_RETRY_MAX = 1.0
    PROBE_TIMEOUT = 2.0
    REPORT_TIMEOUT = 5.0
    REPORT_RETRY_INTERVAL = 2.0
    # How long the process goes on reporting after its run thread ended, before it exits without an acknowledgement.
    REPORT_BUDGET = 30.0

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
        # Ends the wait for the connection to the parent that precedes a report: set when the connection is
        # made, and when the parent process is gone.
        self._connection_wake = threading.Event()

        # Set by the owner of the job roster: the version of the roster that this process holds, sent with every
        # probe, and the receiver of a roster that the parent sends back. The receiver must not block.
        self.roster_version: Optional[Callable[[], int]] = None
        self.on_roster: Optional[Callable[[dict], bool]] = None

        self._parent_answered = False
        self._report_acknowledged = False
        self._next_report_attempt = 0.0

    def hello(self) -> Optional[dict]:
        """Tells the parent the version of this job process and asks it for the participants of the job.

        It is the first request of the process: it is sent once the cell is connected to the parent, and
        repeated until the parent answers it. The wait ends as soon as the process has an end cause.

        Returns: the answer of the parent, with the participants of the job; None when the process has an end
            cause, from a stop in the answer or from anywhere else: there must be no run

        Raises:
            RuntimeError: the parent rejected this job process, it answered with neither a stop nor the
                participants, or it did not answer within the budget
        """
        deadline = time.monotonic() + self.HELLO_BUDGET
        wake = threading.Event()
        self._end_cause.add_listener(wake.set)
        connected = wait_for_cell_connection(self._cell, FQCN.ROOT_SERVER, self.HELLO_BUDGET, wake)
        if not connected and not self._end_cause.is_set():
            raise RuntimeError(f"job {self._job_id} is not connected to the parent after {self.HELLO_BUDGET} seconds")

        headers = {CellMessageHeaderKeys.NVFLARE_VERSION: nvflare.__version__}
        attempts = 0
        timeout = self.HELLO_TIMEOUT_MIN
        delay = self.HELLO_RETRY_MIN
        while not self._end_cause.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(
                    f"cannot get the participants of job {self._job_id} from the parent "
                    f"within {self.HELLO_BUDGET} seconds ({attempts} attempts)"
                )

            attempts += 1
            reply = self._request(ServerCommandNames.GET_CLIENTS, min(timeout, remaining), headers)
            if reply is not None and reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.INVALID_REQUEST:
                error = reply.get_header(MessageHeaderKey.ERROR)
                raise RuntimeError(error or f"the parent rejected the job process of job {self._job_id}")
            if self._answered(reply):
                payload = reply.payload
                if self._apply_directive(payload):
                    return None
                if not isinstance(payload, dict) or payload.get(ServerCommandKey.CLIENTS) is None:
                    raise RuntimeError(f"the parent answered the hello of job {self._job_id} without participants")
                self._logger.info(f"the parent answered the hello of job {self._job_id} at attempt {attempts}")
                return payload

            remaining = deadline - time.monotonic()
            if remaining > 0:
                self._end_cause.wait(min(delay, remaining))
                delay = min(delay * 2, self.HELLO_RETRY_MAX)
            timeout = min(timeout * 2, self.HELLO_TIMEOUT)
        return None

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

        It sends the terminal report while one is owed, and a probe otherwise.

        Args:
            period: the probe period

        Returns: seconds until the next contact is due
        """
        if not self.report_owed():
            self.probe()
            return period

        self.report_once()
        if self.report_owed():
            return max(0.0, self._next_report_attempt - time.monotonic())
        # The answer that acknowledged the report also said what the parent wants, as the answer to a probe does.
        return period

    def report_owed(self) -> bool:
        """Whether the parent still has to be told how the run ended."""
        cause = self._end_cause
        return (
            cause.is_set()
            and cause.reason not in EndReason.PARENT_KNOWN
            and not self._report_acknowledged
            and not self.owner_gone.is_set()
        )

    def report_once(self, timeout: float = REPORT_TIMEOUT) -> None:
        """Sends the terminal report, unless none is owed or the last unanswered attempt is too recent.

        An answer acknowledges the report, and a stop in it is applied: the run may still be in its end sequence.

        Args:
            timeout: seconds that the parent gets to answer
        """
        if not self.report_owed() or time.monotonic() < self._next_report_attempt:
            return

        cause = self._end_cause
        reply = self._request(ServerCommandNames.UPDATE_RUN_STATUS, timeout, payload=cause.to_dict())
        if not self._answered(reply):
            self._next_report_attempt = time.monotonic() + self.REPORT_RETRY_INTERVAL
            return

        self._report_acknowledged = True
        self._logger.info(f"the parent acknowledged the end of job {self._job_id}: {cause.outcome} ({cause.reason})")
        self._apply_directive(reply.payload)

    def report_until_done(self, budget: float = REPORT_BUDGET) -> bool:
        """Repeats the terminal report until the parent acknowledges it or the budget is spent.

        It is called before the process stops its cell. Every wait ends at once when the parent is lost. A
        parent that has never answered a request of this process gets one attempt, once the cell is connected
        to it: a process that fails while it boots reports before it has said hello.

        Args:
            budget: seconds that all waits and attempts get together

        Returns: whether no report is owed any more
        """
        deadline = time.monotonic() + budget
        if self.report_owed() and not self._parent_answered:
            wait_for_cell_connection(
                self._cell, FQCN.ROOT_SERVER, min(self.REPORT_TIMEOUT, budget), self._connection_wake
            )

        remaining = deadline - time.monotonic()
        while self.report_owed() and remaining > 0:
            self.report_once(min(self.REPORT_TIMEOUT, remaining))
            remaining = deadline - time.monotonic()
            if not self.report_owed() or remaining <= 0 or not self._parent_answered:
                break
            self.owner_gone.wait(min(max(0.0, self._next_report_attempt - time.monotonic()), remaining))
            remaining = deadline - time.monotonic()

        owed = self.report_owed()
        if owed:
            self._logger.warning(f"the parent did not acknowledge the end of job {self._job_id}")
        return not owed

    def parent_lost(self) -> None:
        """Stops the run because the parent process is gone."""
        self.owner_gone.set()
        self._connection_wake.set()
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

    def _request(
        self, topic: str, timeout: float, headers: Optional[dict] = None, payload: Optional[dict] = None
    ) -> Optional[Message]:
        """Sends a request to the parent.

        Returns: the reply, None when the request could not be sent
        """
        request = new_cell_message({CellMessageHeaderKeys.JOB_ID: self._job_id, **(headers or {})}, payload or {})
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

    def _answered(self, reply: Optional[Message]) -> bool:
        answered = reply is not None and reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
        if answered:
            self._parent_answered = True
        return answered
