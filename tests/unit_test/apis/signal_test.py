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

import copy
import pickle
import threading
import time

import pytest

from nvflare.apis import signal as signal_module
from nvflare.apis.signal import Signal
from nvflare.apis.utils.decomposers import flare_decomposers
from nvflare.fuel.utils import fobs
from tests.timing_utils import WAIT_TIMEOUT, ThreadGroup, join_thread

# A woken waiter returns long before its own timeout; one that is not woken returns at WAIT_TIMEOUT.
WAKE_BOUND = WAIT_TIMEOUT / 2


class _ReleaseWaiters:
    """Lets ThreadGroup end a waiter that is still blocked when a test fails."""

    def __init__(self, signal):
        self._signal = signal

    def set(self):
        self._signal.trigger("test ended")


class _Waiter:
    """Runs Signal.wait on an owned thread and records what it returned and when."""

    def __init__(self, group, signal, timeout=WAIT_TIMEOUT):
        self.triggered = None
        self.returned_at = None
        self._thread = group.start(self._wait, signal, timeout)

    def _wait(self, signal, timeout):
        self.triggered = signal.wait(timeout)
        self.returned_at = time.monotonic()

    def join(self):
        join_thread(self._thread)


def _observe_untriggered(monkeypatch, signal):
    """Return an event that is set whenever ``signal`` is found untriggered, as a blocking waiter does first."""
    found = threading.Event()
    evaluate = Signal.triggered.fget

    def triggered(self):
        result = evaluate(self)
        if self is signal and not result:
            found.set()
        return result

    monkeypatch.setattr(Signal, "triggered", property(triggered))
    return found


def _hold(condition, acquired, release):
    with condition:
        acquired.set()
        release.wait()


def _fobs_round_trip(signal):
    flare_decomposers.register()
    return fobs.loads(fobs.dumps(signal))


def _pickle_round_trip(signal):
    return pickle.loads(pickle.dumps(signal))


def test_wait_returns_true_without_blocking_when_already_triggered():
    signal = Signal()
    signal.trigger("stop")

    assert signal.wait(timeout=0) is True
    assert Signal(parent=signal).wait(timeout=0) is True


def test_wait_without_timeout_returns_at_once_when_already_triggered():
    signal = Signal()
    signal.trigger("stop")

    with ThreadGroup(_ReleaseWaiters(signal)) as group:
        waiter = _Waiter(group, signal, timeout=None)
        waiter.join()

        assert waiter.triggered is True
        assert signal.value == "stop"


def test_wait_returns_false_without_blocking_for_zero_timeout():
    parent = Signal()
    child = Signal(parent=parent)

    assert child.wait(timeout=0) is False
    assert not child.triggered
    assert not parent.triggered


def test_wait_returns_false_when_timeout_expires():
    signal = Signal()

    with ThreadGroup(_ReleaseWaiters(signal)) as group:
        waiter = _Waiter(group, signal, timeout=0.05)
        waiter.join()

        assert waiter.triggered is False
        assert not signal.triggered


def test_trigger_wakes_blocked_waiter(monkeypatch):
    signal = Signal()
    found_untriggered = _observe_untriggered(monkeypatch, signal)

    with ThreadGroup(_ReleaseWaiters(signal)) as group:
        waiter = _Waiter(group, signal)
        assert found_untriggered.wait(WAIT_TIMEOUT), "waiter did not start waiting"

        triggered_at = time.monotonic()
        signal.trigger("stop")
        waiter.join()

        assert waiter.triggered is True
        assert waiter.returned_at - triggered_at < WAKE_BOUND
        assert signal.value == "stop"


def test_parent_trigger_wakes_waiter_on_child(monkeypatch):
    parent = Signal()
    child = Signal(parent=parent)
    found_untriggered = _observe_untriggered(monkeypatch, parent)

    with ThreadGroup(_ReleaseWaiters(parent)) as group:
        waiter = _Waiter(group, child)
        assert found_untriggered.wait(WAIT_TIMEOUT), "waiter did not start waiting"

        triggered_at = time.monotonic()
        parent.trigger("stop")
        waiter.join()

        assert waiter.triggered is True
        assert waiter.returned_at - triggered_at < WAKE_BOUND
        assert child.value is None


def test_waiter_rechecks_and_keeps_waiting_when_another_signal_triggers(monkeypatch):
    signal = Signal()
    other = Signal()
    found_untriggered = _observe_untriggered(monkeypatch, signal)

    with ThreadGroup(_ReleaseWaiters(signal)) as group:
        waiter = _Waiter(group, signal)
        assert found_untriggered.wait(WAIT_TIMEOUT), "waiter did not start waiting"

        found_untriggered.clear()
        other.trigger("unrelated")
        assert found_untriggered.wait(WAIT_TIMEOUT), "waiter did not go back to waiting"

        signal.trigger("stop")
        waiter.join()

        assert waiter.triggered is True
        assert signal.value == "stop"


@pytest.mark.parametrize(
    "make_copy",
    [copy.deepcopy, _pickle_round_trip, _fobs_round_trip],
    ids=["deepcopy", "pickle", "fobs"],
)
def test_signal_with_blocked_waiter_copies_to_independent_signal(monkeypatch, make_copy):
    signal = Signal()
    found_untriggered = _observe_untriggered(monkeypatch, signal)

    with ThreadGroup(_ReleaseWaiters(signal)) as group:
        waiter = _Waiter(group, signal)
        assert found_untriggered.wait(WAIT_TIMEOUT), "waiter did not start waiting"

        clone = make_copy(signal)

        assert set(vars(signal)) == {"_value", "_trigger_time", "_triggered", "_parent"}
        assert vars(clone) == vars(signal)
        assert clone.wait(timeout=0) is False

        clone.trigger("clone")

        assert clone.wait(timeout=0) is True
        assert signal.wait(timeout=0) is False

        triggered_at = time.monotonic()
        signal.trigger("original")
        waiter.join()

        assert waiter.triggered is True
        assert waiter.returned_at - triggered_at < WAKE_BOUND
        assert (signal.value, clone.value) == ("original", "clone")


def test_fork_hook_replaces_condition_held_by_thread_that_the_child_does_not_have(monkeypatch):
    held_at_fork = threading.Condition()
    monkeypatch.setattr(Signal, "_cond", held_at_fork)
    signal = Signal()
    found_untriggered = _observe_untriggered(monkeypatch, signal)
    acquired = threading.Event()
    release = threading.Event()

    with ThreadGroup(release, _ReleaseWaiters(signal)) as group:
        group.start(_hold, held_at_fork, acquired, release)
        assert acquired.wait(WAIT_TIMEOUT), "condition was not acquired"

        signal_module._renew_condition_after_fork()

        assert Signal._cond is not held_at_fork, "child would block on the condition held at fork"

        waiter = _Waiter(group, signal)
        assert found_untriggered.wait(WAIT_TIMEOUT), "waiter did not start waiting"

        triggered_at = time.monotonic()
        signal.trigger("stop")
        waiter.join()

        assert waiter.triggered is True
        assert waiter.returned_at - triggered_at < WAKE_BOUND
        assert signal.value == "stop"
        assert not release.is_set()
