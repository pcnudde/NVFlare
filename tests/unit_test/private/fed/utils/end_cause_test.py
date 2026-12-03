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

import logging
import sys
import threading

import pytest

from nvflare.private.fed.utils import end_cause as end_cause_module
from nvflare.private.fed.utils.end_cause import EndOutcome, EndReason, ProcessEndCause
from nvflare.security.logging import SECURE_LOGGING_VAR_NAME
from tests.timing_utils import WAIT_TIMEOUT, CheckedThread, ManualClock, ObservedLock, ThreadGroup, join_thread

CAUSE_LOGGER = "nvflare.private.fed.utils.end_cause.ProcessEndCause"
SET_AT = 1_700_000_000.0


@pytest.fixture
def clock(monkeypatch):
    clock = ManualClock(now=SET_AT)
    monkeypatch.setattr(end_cause_module, "time", clock)
    return clock


def _run_guarded(target):
    """Runs a call that a wrong implementation would deadlock; a stuck daemon thread fails the test only."""
    thread = CheckedThread(target=target, daemon=True)
    thread.start()
    join_thread(thread)


def test_outcomes_and_reasons_are_the_wire_values():
    assert (EndOutcome.COMPLETED, EndOutcome.ABORTED, EndOutcome.EXECUTION_EXCEPTION) == (
        "completed",
        "aborted",
        "execution_exception",
    )
    assert (
        EndReason.WORKFLOWS_DONE,
        EndReason.STOP_REQUESTED,
        EndReason.PARENT_LOST,
        EndReason.NOT_TRACKED,
        EndReason.FATAL_SYSTEM_ERROR,
        EndReason.SITE_POLICY_VIOLATED,
        EndReason.BOOT_FAILED,
        EndReason.RUNNER_FAILED,
    ) == (
        "workflows_done",
        "stop_requested",
        "parent_lost",
        "not_tracked",
        "fatal_system_error",
        "site_policy_violated",
        "boot_failed",
        "runner_failed",
    )
    assert ProcessEndCause.MAX_DETAIL == 1024


def test_only_causes_created_by_the_parent_are_parent_known():
    assert set(EndReason.PARENT_KNOWN) == {EndReason.STOP_REQUESTED, EndReason.PARENT_LOST, EndReason.NOT_TRACKED}


def test_new_cause_is_not_set():
    cause = ProcessEndCause()

    assert not cause.is_set()
    assert cause.wait(0) is False
    assert not cause.failed
    assert cause.late_error == ""
    assert cause.to_dict() == {"outcome": None, "reason": None, "detail": "", "time": None}


def test_first_cause_is_kept(clock):
    cause = ProcessEndCause()

    assert cause.set(EndOutcome.ABORTED, EndReason.STOP_REQUESTED, "stopped by the admin") is True
    clock.advance(5.0)
    assert cause.set(EndOutcome.EXECUTION_EXCEPTION, EndReason.RUNNER_FAILED, "too late") is False
    assert cause.set(EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE) is False

    assert cause.is_set()
    assert cause.wait(0) is True
    assert (cause.outcome, cause.reason, cause.detail, cause.time) == (
        EndOutcome.ABORTED,
        EndReason.STOP_REQUESTED,
        "stopped by the admin",
        SET_AT,
    )
    assert not cause.failed


def test_report_payload_is_a_copy_of_the_cause(clock):
    cause = ProcessEndCause()
    cause.set(EndOutcome.EXECUTION_EXCEPTION, EndReason.BOOT_FAILED, "ConfigError: no workflow")

    report = cause.to_dict()
    assert report == {
        "outcome": "execution_exception",
        "reason": "boot_failed",
        "detail": "ConfigError: no workflow",
        "time": SET_AT,
    }

    report["outcome"] = EndOutcome.COMPLETED
    assert cause.outcome == EndOutcome.EXECUTION_EXCEPTION
    assert cause.to_dict()["outcome"] == EndOutcome.EXECUTION_EXCEPTION


@pytest.mark.parametrize("name", ["outcome", "reason", "detail", "time", "late_error", "failed"])
def test_cause_can_only_be_written_through_set(name):
    cause = ProcessEndCause()

    with pytest.raises(AttributeError):
        setattr(cause, name, EndOutcome.COMPLETED)


@pytest.mark.parametrize(
    "outcome, reason, failed",
    [
        (EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE, False),
        (EndOutcome.ABORTED, EndReason.STOP_REQUESTED, False),
        (EndOutcome.EXECUTION_EXCEPTION, EndReason.RUNNER_FAILED, True),
    ],
)
def test_only_an_execution_exception_is_a_failed_run(outcome, reason, failed):
    cause = ProcessEndCause()
    cause.set(outcome, reason)

    assert cause.failed is failed
    assert cause.detail == ""


def test_detail_is_cut_to_max_detail():
    cause = ProcessEndCause()

    cause.set(EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE, "d" * (ProcessEndCause.MAX_DETAIL + 1))
    cause.set(EndOutcome.EXECUTION_EXCEPTION, EndReason.FATAL_SYSTEM_ERROR, "e" * (ProcessEndCause.MAX_DETAIL + 1))

    assert cause.detail == "d" * ProcessEndCause.MAX_DETAIL
    assert cause.late_error == "fatal_system_error: " + "e" * ProcessEndCause.MAX_DETAIL


def test_failure_after_completed_is_kept_as_late_error(clock):
    cause = ProcessEndCause()
    notified = []
    cause.add_listener(lambda: notified.append(cause.outcome))
    cause.set(EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE)
    report = cause.to_dict()
    clock.advance(5.0)

    assert cause.set(EndOutcome.EXECUTION_EXCEPTION, EndReason.FATAL_SYSTEM_ERROR, "panic in END_RUN") is False
    assert cause.set(EndOutcome.EXECUTION_EXCEPTION, EndReason.RUNNER_FAILED, "second failure") is False

    assert cause.late_error == "fatal_system_error: panic in END_RUN"
    assert cause.failed
    assert cause.to_dict() == report
    assert report["outcome"] == EndOutcome.COMPLETED
    assert notified == [EndOutcome.COMPLETED]


def test_late_error_without_detail_is_the_reason_alone():
    cause = ProcessEndCause()
    cause.set(EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE)

    cause.set(EndOutcome.EXECUTION_EXCEPTION, EndReason.RUNNER_FAILED)

    assert cause.late_error == "runner_failed"
    assert cause.failed


@pytest.mark.parametrize(
    "first, later",
    [
        (EndOutcome.COMPLETED, EndOutcome.ABORTED),
        (EndOutcome.COMPLETED, EndOutcome.COMPLETED),
        (EndOutcome.ABORTED, EndOutcome.EXECUTION_EXCEPTION),
        (EndOutcome.ABORTED, EndOutcome.COMPLETED),
        (EndOutcome.EXECUTION_EXCEPTION, EndOutcome.EXECUTION_EXCEPTION),
        (EndOutcome.EXECUTION_EXCEPTION, EndOutcome.COMPLETED),
    ],
)
def test_other_refused_calls_leave_no_trace(first, later):
    cause = ProcessEndCause()
    cause.set(first, EndReason.STOP_REQUESTED, "first")
    report = cause.to_dict()

    assert cause.set(later, EndReason.RUNNER_FAILED, "later") is False

    assert cause.late_error == ""
    assert cause.failed is (first == EndOutcome.EXECUTION_EXCEPTION)
    assert cause.to_dict() == report


def test_wait_ends_when_the_cause_is_set():
    cause = ProcessEndCause()
    waited = []

    with ThreadGroup() as threads:
        threads.start(lambda: waited.append(cause.wait(WAIT_TIMEOUT)))
        cause.set(EndOutcome.ABORTED, EndReason.PARENT_LOST)

    assert waited == [True]


def test_listener_runs_once_in_the_thread_that_sets_the_cause():
    cause = ProcessEndCause()
    seen = []
    cause.add_listener(lambda: seen.append((threading.get_ident(), cause.is_set(), cause.wait(0), cause.reason)))
    assert seen == []

    with ThreadGroup() as threads:
        setter = threads.start(cause.set, EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE)

    assert seen == [(setter.ident, True, True, EndReason.WORKFLOWS_DONE)]
    assert cause.set(EndOutcome.ABORTED, EndReason.STOP_REQUESTED) is False
    assert len(seen) == 1


def test_listener_added_to_a_set_cause_runs_at_once_in_the_caller():
    cause = ProcessEndCause()
    with ThreadGroup() as threads:
        threads.start(cause.set, EndOutcome.ABORTED, EndReason.NOT_TRACKED)
    seen = []

    cause.add_listener(lambda: seen.append((threading.get_ident(), cause.reason)))

    assert seen == [(threading.get_ident(), EndReason.NOT_TRACKED)]
    assert cause.set(EndOutcome.ABORTED, EndReason.STOP_REQUESTED) is False
    assert len(seen) == 1


def test_listener_added_while_listeners_run_is_not_lost():
    cause = ProcessEndCause()
    running, release = threading.Event(), threading.Event()
    released, late = [], []

    def slow_listener():
        running.set()
        released.append(release.wait(WAIT_TIMEOUT))

    cause.add_listener(slow_listener)
    with ThreadGroup(release) as threads:
        threads.start(cause.set, EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE)
        assert running.wait(WAIT_TIMEOUT)
        assert cause.is_set()

        cause.add_listener(lambda: late.append(threading.get_ident()))

        assert late == [threading.get_ident()]
        assert released == []
    assert released == [True]


@pytest.mark.parametrize("added_before_set", [True, False])
def test_listener_may_use_the_cause(added_before_set):
    cause = ProcessEndCause()
    refused, nested = [], []

    def listener():
        refused.append(cause.set(EndOutcome.ABORTED, EndReason.STOP_REQUESTED))
        cause.add_listener(lambda: nested.append(cause.to_dict()["reason"]))

    def end():
        if added_before_set:
            cause.add_listener(listener)
        cause.set(EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE)
        if not added_before_set:
            cause.add_listener(listener)

    _run_guarded(end)

    assert refused == [False]
    assert nested == [EndReason.WORKFLOWS_DONE]


def test_failing_listener_is_logged_and_does_not_stop_the_others(caplog, monkeypatch):
    # the text of an error is logged only when secure logging is off
    monkeypatch.delenv(SECURE_LOGGING_VAR_NAME, raising=False)
    cause = ProcessEndCause()
    called = []

    def broken():
        raise RuntimeError("listener broke")

    cause.add_listener(broken)
    cause.add_listener(lambda: called.append("after the broken one"))

    with caplog.at_level(logging.ERROR, logger=CAUSE_LOGGER):
        assert cause.set(EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE) is True
        cause.add_listener(broken)

    assert called == ["after the broken one"]
    errors = [record.getMessage() for record in caplog.records if record.name == CAUSE_LOGGER]
    failures = [message for message in errors if message.startswith("end cause listener")]
    assert len(failures) == 2
    assert all(message.endswith("failed: RuntimeError: listener broke") for message in failures)
    assert len([message for message in errors if message.startswith("Traceback")]) == 2


def test_listener_registration_waits_for_the_cause_lock():
    cause = ProcessEndCause()
    lock = cause._lock = ObservedLock(cause._lock)
    notified = []

    with ThreadGroup() as threads:
        with lock:
            threads.start(cause.add_listener, lambda: notified.append(cause.reason))
            assert lock.blocked.wait(WAIT_TIMEOUT)

    assert notified == []
    cause.set(EndOutcome.ABORTED, EndReason.PARENT_LOST)
    assert notified == [EndReason.PARENT_LOST]


def _race(setters):
    cause = ProcessEndCause()
    start = threading.Barrier(setters + 1)
    winners, early, late = [], [], []
    cause.add_listener(lambda: early.append(cause.reason))

    def end(reason):
        start.wait(WAIT_TIMEOUT)
        if cause.set(EndOutcome.ABORTED, reason, f"detail of {reason}"):
            winners.append(reason)

    def listen():
        start.wait(WAIT_TIMEOUT)
        cause.add_listener(lambda: late.append(cause.reason))

    with ThreadGroup() as threads:
        for index in range(setters):
            threads.start(end, f"reason-{index}")
        threads.start(listen)

    assert len(winners) == 1
    assert (cause.reason, cause.detail) == (winners[0], f"detail of {winners[0]}")
    assert early == winners
    assert late == winners


def test_racing_calls_set_one_cause_and_run_each_listener_once():
    switch_interval = sys.getswitchinterval()
    # Threads that switch this often interleave inside the calls instead of running them one after the other.
    sys.setswitchinterval(1e-6)
    try:
        for _ in range(100):
            _race(setters=4)
    finally:
        sys.setswitchinterval(switch_interval)
