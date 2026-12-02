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

"""Test control over when a CP task owner observes its backend."""

import threading
from contextlib import contextmanager

from tests.timing_utils import WAIT_TIMEOUT


class OwnerPace(threading.Event):
    """An owner's wake event whose poll interval elapses only when the test says so.

    The owner then makes a pass for exactly two reasons: the service woke it,
    or the test let one interval elapse. Counting passes needs no real time.
    """

    def __init__(self):
        super().__init__()
        self._turn = threading.Condition()
        self._intervals = 0
        self._idle = False
        self._passes = 0

    def set(self):
        with self._turn:
            super().set()
            self._turn.notify_all()

    def wait(self, timeout=None):
        with self._turn:
            self._passes += 1
            self._idle = True
            self._turn.notify_all()
            self._turn.wait_for(lambda: self.is_set() or self._intervals)
            self._idle = False
            if not self.is_set():
                self._intervals -= 1
            return self.is_set()

    def wait_idle(self):
        """Return how many passes the owner has finished once nothing is left that could start another."""
        with self._turn:
            idle = self._turn.wait_for(lambda: self._idle and not self.is_set() and not self._intervals, WAIT_TIMEOUT)
            assert idle, "CP task owner did not return to its wait"
            return self._passes

    def elapse(self):
        """Let one poll interval pass; return the pass count once the owner is idle again."""
        with self._turn:
            self._intervals += 1
            self._turn.notify_all()
        return self.wait_idle()


@contextmanager
def paced_owner(owner):
    """Hold a running CP task owner between passes; its own poll interval resumes on exit."""
    pace = OwnerPace()
    interrupted, owner.wake = owner.wake, pace
    interrupted.set()
    try:
        pace.wait_idle()
        yield pace
    finally:
        owner.wake = threading.Event()
        pace.set()
