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
import threading
import time
from typing import Optional


class Signal:
    # Shared by all signals so that a parent's trigger wakes waiters on its children, and kept
    # off the instance so that copies and serialized signals carry no lock.
    _cond = threading.Condition()

    def __init__(self, parent=None):
        """Init the Signal.

        Used to signal between and within FL Components.
        """
        self._value = None
        self._trigger_time = None
        self._triggered = False
        self._parent = parent

    def trigger(self, value):
        """Trigger the Signal.

        Args:
            value: set the value of the signal
        """
        with Signal._cond:
            self._value = value
            self._trigger_time = time.time()
            self._triggered = True
            Signal._cond.notify_all()

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Block until this Signal or one of its parents is triggered, or until the timeout expires.

        Waiters are woken by ``trigger``. A subclass that derives ``triggered`` from other state is
        only re-checked when some Signal is triggered or the timeout expires.

        Args:
            timeout: maximum number of seconds to wait; None waits until triggered.

        Returns:
            True if the Signal is triggered, False if the timeout expired first.
        """
        with Signal._cond:
            return Signal._cond.wait_for(lambda: self.triggered, timeout)

    @property
    def value(self):
        return self._value

    @property
    def trigger_time(self):
        return self._trigger_time

    def reset(self, value=None):
        """Reset the Signal.

        Args:
            value: reset the value of the signal
        """
        self._value = value
        self._trigger_time = None
        self._triggered = False

    @property
    def triggered(self):
        if self._triggered:
            return True
        if self._parent:
            return self._parent.triggered
        else:
            return False


def _renew_condition_after_fork():
    # Only the forking thread survives. A thread that was inside trigger or wait would
    # leave the shared condition locked in the child, with nobody left to release it.
    Signal._cond = threading.Condition()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_renew_condition_after_fork)
