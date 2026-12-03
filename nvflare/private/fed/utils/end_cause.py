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

"""Why a job process ends its run.

A job process has one ``ProcessEndCause``. It exists before anything that can run, so a stop request or a
failure can be recorded at any time, and whatever is recorded first is the outcome of the run.
"""

import threading
import time
from typing import Callable, List, NamedTuple, Optional

from nvflare.fuel.utils.log_utils import get_obj_logger
from nvflare.security.logging import secure_format_exception, secure_log_traceback


class EndOutcome:
    """How the run of a job process ended (wire values)."""

    COMPLETED = "completed"
    ABORTED = "aborted"
    EXECUTION_EXCEPTION = "execution_exception"


class EndReason:
    """What ended the run of a server job process (wire values)."""

    WORKFLOWS_DONE = "workflows_done"
    STOP_REQUESTED = "stop_requested"  # the parent process stops the job
    PARENT_LOST = "parent_lost"  # the parent process is gone
    NOT_TRACKED = "not_tracked"  # the parent process answered that it does not own this job
    FATAL_SYSTEM_ERROR = "fatal_system_error"  # system panic, raised here or reported by a client
    SITE_POLICY_VIOLATED = "site_policy_violated"  # the job cannot go on without the sites it has lost
    BOOT_FAILED = "boot_failed"  # failure before there was a run
    RUNNER_FAILED = "runner_failed"  # failure in or around the run

    # The parent process created these causes itself: it is not told about them.
    PARENT_KNOWN = (STOP_REQUESTED, PARENT_LOST, NOT_TRACKED)


class _Cause(NamedTuple):
    outcome: Optional[str] = None
    reason: Optional[str] = None
    detail: str = ""
    time: Optional[float] = None


class ProcessEndCause:
    """The cause that ends the run of this process: set once, never changed."""

    MAX_DETAIL = 1024

    def __init__(self):
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._cause = _Cause()
        self._late_error = ""
        self._listeners: List[Callable[[], None]] = []
        self._logger = get_obj_logger(self)

    @property
    def outcome(self) -> Optional[str]:
        """The ``EndOutcome`` of the run; None until the cause is set."""
        return self._cause.outcome

    @property
    def reason(self) -> Optional[str]:
        """The reason code of the cause; None until the cause is set."""
        return self._cause.reason

    @property
    def detail(self) -> str:
        """Text that explains the cause, at most ``MAX_DETAIL`` characters."""
        return self._cause.detail

    @property
    def time(self) -> Optional[float]:
        """When the cause was set, in epoch seconds; None until then."""
        return self._cause.time

    @property
    def late_error(self) -> str:
        """The first failure that came after the run completed, else empty.

        It reads ``"<reason>: <detail>"``, or ``"<reason>"`` when the failure has no detail.
        """
        return self._late_error

    @property
    def failed(self) -> bool:
        """Whether the process ends with a failure: of the run, or after the run completed."""
        return self._cause.outcome == EndOutcome.EXECUTION_EXCEPTION or bool(self._late_error)

    def set(self, outcome: str, reason: str, detail: str = "") -> bool:
        """Sets the cause unless there is one already.

        A failure that comes after the run completed does not change the cause; the first one is kept as
        ``late_error``.

        Args:
            outcome: an ``EndOutcome``
            reason: reason code of the cause
            detail: text that explains the cause, cut to ``MAX_DETAIL``; for an exception pass
                ``secure_format_exception(e)``

        Returns: True only for the call that set the cause
        """
        detail = detail[: self.MAX_DETAIL]
        with self._lock:
            if self._event.is_set():
                if (
                    outcome == EndOutcome.EXECUTION_EXCEPTION
                    and self._cause.outcome == EndOutcome.COMPLETED
                    and not self._late_error
                ):
                    self._late_error = f"{reason}: {detail}" if detail else reason
                return False
            self._cause = _Cause(outcome, reason, detail, time.time())
            self._event.set()
            listeners, self._listeners = self._listeners, []
        for listener in listeners:
            self._call(listener)
        return True

    def is_set(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Waits until the cause is set.

        Returns: whether the cause is set
        """
        return self._event.wait(timeout)

    def add_listener(self, cb: Callable[[], None]) -> None:
        """Registers a callback for the moment the cause is set.

        The callback runs once: in the thread that sets the cause or, when the cause is already set, at once
        in the calling thread. It must not block. An exception that it raises is logged and goes no further.
        """
        with self._lock:
            if not self._event.is_set():
                self._listeners.append(cb)
                return
        self._call(cb)

    def to_dict(self) -> dict:
        """Returns the cause as the payload of the terminal report of the process."""
        return self._cause._asdict()

    def _call(self, listener: Callable[[], None]) -> None:
        try:
            listener()
        except Exception as e:
            self._logger.error(f"end cause listener {listener} failed: {secure_format_exception(e)}")
            secure_log_traceback(self._logger)
