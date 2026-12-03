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

"""The job runner under concurrency: what its callers get while another thread is in a store write, a message
or an event handler, and what two callers leave behind that reach the same job at the same time.

The entry points of the runner are called from threads that the test joins. A thread that has to be seen
waiting is held at a gate where the runner leaves the server process; whatever has to be served meanwhile runs
on a thread of its own and has to return while the gate is closed. The races start their two sides together
and repeat (see ``race_rounds``); two of them are also run with one side let in at each place where the other
leaves the lock of the registry (see ``_LockGaps``). Only the two tests about the worker loops run a loop of
the runner, on a thread that the end of the test ends where the loop waits for work.
"""

import itertools
import logging
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import pytest

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import AdminCommandNames, ServerCommandNames
from nvflare.apis.fl_context import FLContext
from nvflare.apis.job_def import JobMetaKey, RunStatus
from nvflare.apis.job_launcher_spec import JobReturnCode
from nvflare.fuel.f3.cellnet.core_cell import make_reply as make_cellnet_reply
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, MessagePropKey
from nvflare.fuel.f3.cellnet.defs import ReturnCode as CellReturnCode
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.f3.endpoint import Endpoint
from nvflare.private.defs import CellMessageHeaderKeys, RequestHeader, TrainingTopic, new_cell_message
from nvflare.private.fed.server.job_admission import ADMISSION_IDLE_RESCAN
from nvflare.private.fed.server.job_archive import archive_meta
from nvflare.private.fed.server.job_record import (
    ArchiveState,
    CauseSource,
    EndCause,
    JobRegistry,
    LifecycleConfig,
    Phase,
    SJExit,
    StopKind,
    StopResult,
)
from nvflare.private.fed.utils.end_cause import EndOutcome, EndReason
from tests.job_lifecycle_test_utils import WORKSPACE_STORED, Gate, RunnerRig
from tests.timing_utils import WAIT_TIMEOUT, ObservedLock, ThreadGroup, wait_for

# The runner reads a manual clock: a wait that the code under test should not make would never end by itself.
pytestmark = pytest.mark.timeout(3 * WAIT_TIMEOUT)

CHECK = f"cp:{TrainingTopic.CHECK_RESOURCE}"
CANCEL = f"cp:{TrainingTopic.CANCEL_RESOURCE}"
DEPLOY = f"cp:{TrainingTopic.DEPLOY}"
ABORT = f"cp:{TrainingTopic.ABORT}"
SJ_ABORT = f"sj:{AdminCommandNames.ABORT}"

SUBMITTED = RunStatus.SUBMITTED.value
DISPATCHED = RunStatus.DISPATCHED.value
RUNNING = RunStatus.RUNNING.value
COMPLETED = RunStatus.FINISHED_COMPLETED.value
ABORTED = RunStatus.FINISHED_ABORTED.value
EXECUTION_EXCEPTION = RunStatus.FINISHED_EXECUTION_EXCEPTION.value
ABANDONED = RunStatus.ABANDONED.value
ACTIVE = (RunStatus.DISPATCHED, RunStatus.RUNNING)

END_CAUSE = JobMetaKey.END_CAUSE.value
SJ_EXIT = JobMetaKey.SJ_EXIT.value

CFG = LifecycleConfig()

# Real seconds within which an event has to wake a thread that waits in the registry of a rig. The clock of
# the rig does not move by itself: no such wait ends because its time is up.
WAKE_TIMEOUT = WAIT_TIMEOUT / 2

RACE_ROUNDS = 200
# The rounds of a race take a few seconds together on an idle machine and several times that on a busy one.
# No round can be slow and pass: each wait of its threads fails after WAIT_TIMEOUT or WAKE_TIMEOUT.
RACE_WATCHDOG = pytest.mark.timeout(6 * WAIT_TIMEOUT)
# Seconds after which the interpreter may take the running thread off the processor: after any instruction.
EAGER_THREAD_SWITCH = 1.0e-6


class _EndOfTest(BaseException):
    """Ends a worker loop that a test runs on its own thread."""


@pytest.fixture
def race_rounds():
    """The rounds of a race: ``race_rounds(count)`` yields, for each round, which side gets the head start.

    The sides take turns. With the thread switching of the interpreter as it is, the side with the head
    start gets as far as its first store access before the other one runs; in every second pair of rounds
    the interpreter may switch threads after any instruction, so that the sides also meet halfway.
    """
    interval = sys.getswitchinterval()

    def rounds(count):
        for number in range(count):
            sys.setswitchinterval(EAGER_THREAD_SWITCH if number % 4 >= 2 else interval)
            yield bool(number % 2)

    yield rounds
    sys.setswitchinterval(interval)


def _new_rig(folder, monkeypatch, **settings):
    """A job runner in whose registry a thread that waits for an event fails when none wakes it."""
    rig = RunnerRig(folder, monkeypatch, **settings)
    registry = rig.registry

    def wait_for_an_event(deadline):
        # Called, as the wait that it replaces, with the lock of the registry held.
        assert registry._cond.wait(WAKE_TIMEOUT), "no event woke a thread that waits in the job registry"

    registry._wait_until = wait_for_an_event
    return rig


@pytest.fixture
def make_rig(tmp_path, monkeypatch):
    rigs = []

    def make(**settings):
        rig = _new_rig(tmp_path / f"rig-{len(rigs)}", monkeypatch, **settings)
        rigs.append(rig)
        return rig

    yield make
    for rig in rigs:
        rig.close()


@pytest.fixture
def rig(make_rig):
    return make_rig()


@contextmanager
def _rig_of_round(tmp_path, monkeypatch, round_number, **settings):
    """A job runner for one round of a test that needs a new one for each round."""
    rig = _new_rig(tmp_path / f"round-{round_number}", monkeypatch, **settings)
    try:
        yield rig
    finally:
        rig.close()


def _hold_calls(monkeypatch, owner, name, concerns):
    """Hold each call of ``owner.name`` whose arguments ``concerns`` accepts, before it runs; returns the gate."""
    gate, call = Gate(), getattr(owner, name)

    def hold_then_call(*args, **kwargs):
        if concerns(*args, **kwargs):
            gate.pass_through()
        return call(*args, **kwargs)

    monkeypatch.setattr(owner, name, hold_then_call)
    return gate


def _at_store_write(operation):
    """Where the job manager operation is called for the job."""

    def hold(rig, monkeypatch, job_id):
        return _hold_calls(monkeypatch, rig.store._manager, operation, lambda jid, *args, **kwargs: jid == job_id)

    return hold


def _at_status_write(status):
    """Where the job is given the status in the job store."""

    def hold(rig, monkeypatch, job_id):
        def gives_the_status(jid, expected, new, *args, **kwargs):
            return jid == job_id and new == status

        return _hold_calls(monkeypatch, rig.store._manager, "transition_status", gives_the_status)

    return hold


def _at_server_job_command(rig, monkeypatch, job_id):
    """Where a command is sent to the server job process of the job."""
    return _hold_calls(
        monkeypatch,
        rig.engine,
        "send_command_to_child_runner_process",
        lambda **command: command["job_id"] == job_id,
    )


def _at_stop_request_to_sites(rig, monkeypatch, job_id):
    """Where the sites are told to stop their job process of the job."""

    def stops_the_job(requests, *args, **kwargs):
        return any(
            request.topic == TrainingTopic.ABORT and request.get_header(RequestHeader.JOB_ID) == job_id
            for request in requests.values()
        )

    return _hold_calls(monkeypatch, rig.server.admin_server, "send_requests", stops_the_job)


def _at_event_handler(event_type):
    """Where a handler of the event runs. Only the job of the test fires the event once the gate is set."""

    def hold(rig, monkeypatch, job_id):
        return rig.events.gate(event_type)

    return hold


def _served_while_held(gate, threads, call, *args):
    """What ``call`` returns on a thread of its own; it has to return while ``gate`` holds another thread."""
    assert gate.entered.is_set() and not gate.release.is_set()
    results = []
    server = threads.start(lambda: results.append(call(*args)))
    server.join(WAIT_TIMEOUT)
    # A caller that waited for the held thread returns when the gate gives up: that is no service either.
    assert not server.is_alive() and not gate.expired, "a caller waited for a thread that is held outside the server"
    server.raise_if_failed()
    return results[0]


def _race(*calls):
    """Run the calls on threads that are released together; returns their results in the order of the calls.

    The call that reaches the start line last runs first.
    """
    start = threading.Barrier(len(calls))
    results = [None] * len(calls)

    def run(position, call):
        start.wait(WAIT_TIMEOUT)
        results[position] = call()

    with ThreadGroup() as threads:
        for position, call in enumerate(calls):
            threads.start(run, position, call)
    return results


class _ClaimRace:
    """Starts a call together with the claim that an admission pass of the rig makes for its job."""

    def __init__(self, rig, monkeypatch):
        self._rig = rig
        self._claiming = threading.Event()
        self._start = threading.Barrier(2)
        begin_claim = rig.registry.begin_claim

        def begin_claim_from_the_start_line(record):
            self._claiming.set()
            self._start.wait(WAIT_TIMEOUT)
            return begin_claim(record)

        monkeypatch.setattr(rig.registry, "begin_claim", begin_claim_from_the_start_line)

    def run(self, contender, contender_first):
        """Run an admission pass and ``contender`` on two threads; returns what ``contender`` returned.

        Both are released when the pass is about to claim the job that the scheduler gave it. The side that
        reaches the start line last runs first: the contender when ``contender_first``, else the claim.
        """
        self._claiming.clear()
        results = []

        def contend():
            if contender_first:
                assert self._claiming.wait(WAIT_TIMEOUT)
            self._start.wait(WAIT_TIMEOUT)
            results.append(contender())

        with ThreadGroup() as threads:
            threads.start(contend)
            threads.start(self._rig.admit)
        return results[0]


class _LockGaps:
    """In place of the lock of a rig's registry: lets a second caller in where a first one leaves the lock."""

    def __init__(self, rig, monkeypatch):
        self._cond = rig.registry._cond
        self._first = self._second = None
        self._depth = self._left = 0
        self._gap = self._let_second_in = None
        self._settled = threading.Event()
        monkeypatch.setattr(rig.registry, "_cond", self)

    def interleave(self, first, second, gap):
        """Run ``first`` on the calling thread and ``second`` in the ``gap``-th gap that ``first`` leaves.

        A gap is where ``first`` has released the lock of the registry. There ``second`` starts on a thread
        of its own, and ``first`` goes on when ``second`` has returned or waits in the registry for an event.
        When ``first`` leaves fewer gaps, ``second`` runs after it.

        Returns: (what ``first`` returned, what ``second`` returned, whether ``first`` left that many gaps)
        """
        results = {}
        settled = []

        def run_second():
            self._second = threading.get_ident()
            try:
                results["second"] = second()
            finally:
                self._settled.set()

        with ThreadGroup() as threads:

            def let_second_in():
                threads.start(run_second)
                settled.append(self._settled.wait(WAIT_TIMEOUT))

            self._settled.clear()
            self._depth = self._left = 0
            self._gap, self._let_second_in = gap, let_second_in
            self._first = threading.get_ident()
            try:
                results["first"] = first()
            finally:
                self._first = None
            if not settled:
                results["second"] = second()
        # Code under test may catch what is raised inside it: a second caller that got stuck fails the test here.
        assert all(settled), "the second caller neither returned nor waited in the job registry"
        return results["first"], results["second"], bool(settled)

    # What the registry uses of its lock

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *error):
        self.release()

    def acquire(self):
        self._cond.acquire()
        if threading.get_ident() == self._first:
            self._depth += 1

    def release(self):
        self._cond.release()
        if threading.get_ident() == self._first:
            self._depth -= 1
            if self._depth == 0:
                self._left += 1
                if self._left == self._gap:
                    self._let_second_in()

    def wait(self, timeout=None):
        if threading.get_ident() == self._second:
            self._settled.set()
        return self._cond.wait(timeout)

    def notify_all(self):
        self._cond.notify_all()


class _AdmissionWake(threading.Event):
    """In place of the event that job admission waits on: a wait ends the admission loop once the test is over."""

    def __init__(self):
        super().__init__()
        self.waiting = threading.Event()
        self.timeouts = []
        self.over = False

    def wait(self, timeout=None):
        woken = False
        if not self.over:
            self.timeouts.append(timeout)
            self.waiting.set()
            woken = super().wait(timeout)
        if self.over:
            raise _EndOfTest()
        return woken


class _WorkerLoops:
    """Runs worker loops of a rig's runner on threads of the test; ``set`` ends each where it waits for work."""

    def __init__(self, rig, monkeypatch):
        self._rig = rig
        self._registry = registry = rig.registry
        self._over = False
        self.admission_wake = _AdmissionWake()
        monkeypatch.setattr(rig.runner.admission, "_wake", self.admission_wake)

        def wait_until_the_test_is_over(deadline):
            # Called, as the wait that it replaces, with the lock of the registry held. A loop waits as long
            # as the runner lets it: until its next deadline, or for an event when it has none.
            if not self._over:
                JobRegistry._wait_until(registry, deadline)
            if self._over:
                raise _EndOfTest()

        monkeypatch.setattr(registry, "_wait_until", wait_until_the_test_is_over)

    def start(self, threads, name):
        """Run the loop that the runner started as thread ``name``; returns the thread that runs it."""
        return threads.start(self._run, name)

    def set(self):
        with self._registry._cond:
            self._over = True
            self._registry._cond.notify_all()
        self.admission_wake.over = True
        self.admission_wake.set()

    def _run(self, name):
        with pytest.raises(_EndOfTest):
            self._rig.spawner.run(name)


def _finish(rig, job_id, sj_code=JobReturnCode.ABORTED):
    """Take a job that has its end cause to its final status and out of the registry."""
    for site in rig.sites:
        rig.client_report(site, job_id)
    if job_id in rig.server_jobs:
        rig.sj_exit(job_id, sj_code)
    rig.run_sj_threads()
    rig.run_close()
    assert rig.view(job_id) is None


def _stored_cause(rig, job_id):
    """The end cause that the job store holds for the job, as the meta update that stores a cause."""
    return {END_CAUSE: rig.meta(job_id)[END_CAUSE]}


def _sj_report_request(job_id, outcome, reason):
    """The request with which the server job process of the job reports how its run ended."""
    fqcn = FQCN.join([FQCN.ROOT_SERVER, job_id])
    request = new_cell_message(
        {
            CellMessageHeaderKeys.JOB_ID: job_id,
            MessageHeaderKey.TOPIC: ServerCommandNames.UPDATE_RUN_STATUS,
            MessageHeaderKey.ORIGIN: fqcn,
        },
        {"outcome": outcome, "reason": reason, "detail": ""},
    )
    request.set_prop(MessagePropKey.ENDPOINT, Endpoint(fqcn))
    return request


# No lock is held where the runner leaves the server process


def _queued(rig):
    return rig.submit()


def _running(rig):
    return rig.run_job()


def _exited(rig):
    job_id = rig.run_job()
    rig.sj_exit(job_id, 1)
    return job_id


def _stopped_and_exited(rig):
    job_id = rig.run_job()
    rig.stop(job_id)
    rig.sj_exit(job_id, JobReturnCode.ABORTED)
    return job_id


def _left_running_by_an_earlier_server(rig):
    return rig.store.add(RunStatus.RUNNING)


@dataclass(frozen=True)
class _Boundary:
    """A place where the runner leaves the server process on behalf of a job."""

    job: Callable  # (rig) -> id of a new job that the next call of ``reach`` takes to the place
    hold: Callable  # (rig, monkeypatch, job_id) -> the gate that holds the job at the place
    reach: Callable  # (rig, job_id): the call of the runner that gets to the place
    passed: Callable  # (rig, job_id) -> whether the call went on behind the place


BOUNDARIES = {
    "claim_cas": _Boundary(
        _queued,
        _at_status_write(RunStatus.DISPATCHED),
        lambda rig, job_id: rig.admit(),
        lambda rig, job_id: rig.status(job_id) != SUBMITTED,
    ),
    "reconcile": _Boundary(
        _left_running_by_an_earlier_server,
        _at_status_write(RunStatus.ABANDONED),
        lambda rig, job_id: rig.stop(job_id),
        lambda rig, job_id: rig.status(job_id) == ABANDONED,
    ),
    "persist_cause": _Boundary(
        _running,
        _at_store_write("update_meta"),
        lambda rig, job_id: rig.stop(job_id),
        lambda rig, job_id: rig.meta(job_id)[END_CAUSE] is not None,
    ),
    "sj_send": _Boundary(
        _running,
        _at_server_job_command,
        lambda rig, job_id: rig.stop(job_id),
        lambda rig, job_id: bool(rig.sent(SJ_ABORT, job_id=job_id)),
    ),
    "cp_send": _Boundary(
        _running,
        _at_stop_request_to_sites,
        lambda rig, job_id: rig.stop(job_id),
        lambda rig, job_id: bool(rig.sent(ABORT, job_id=job_id)),
    ),
    "start_event_handler": _Boundary(
        _queued,
        _at_event_handler(EventType.JOB_STARTED),
        lambda rig, job_id: rig.admit(),
        lambda rig, job_id: rig.view(job_id).admission is None,
    ),
    "end_event_handler": _Boundary(
        _stopped_and_exited,
        _at_event_handler(EventType.JOB_ABORTED),
        lambda rig, job_id: rig.run_close(),
        lambda rig, job_id: EventType.JOB_COMPLETED in rig.events.of(job_id),
    ),
    "archive": _Boundary(
        _exited,
        _at_store_write("save_workspace"),
        lambda rig, job_id: rig.run_close(),
        lambda rig, job_id: WORKSPACE_STORED in rig.timeline.kinds(job_id=job_id),
    ),
    "publish": _Boundary(
        _exited,
        _at_status_write(RunStatus.FINISHED_EXECUTION_EXCEPTION),
        lambda rig, job_id: rig.run_close(),
        lambda rig, job_id: rig.status(job_id) == EXECUTION_EXCEPTION,
    ),
}


@pytest.mark.parametrize("boundary", list(BOUNDARIES.values()), ids=list(BOUNDARIES))
def test_no_io_under_the_registry_lock(rig, monkeypatch, boundary):
    stopped, reporting = rig.run_job(), rig.run_job()
    job_id = boundary.job(rig)
    gate = boundary.hold(rig, monkeypatch, job_id)

    def serve_the_others():
        heartbeat = rig.heartbeat("site-1", [job_id, stopped, reporting])
        return rig.stop(stopped), rig.sj_report(reporting), heartbeat, rig.view(job_id)

    with ThreadGroup(gate.release) as threads:
        held = threads.start(boundary.reach, rig, job_id)
        assert gate.entered.wait(WAIT_TIMEOUT)
        assert not boundary.passed(rig, job_id)

        stop, report, _, _ = _served_while_held(gate, threads, serve_the_others)

        # Another job is stopped and another server job is acknowledged, both with their cause stored, and
        # a heartbeat and a reader of the held job are answered, while the store, a site, a server job or an
        # event handler keeps the thread of the held job.
        assert stop == StopResult(StopKind.STOP_ACCEPTED, RUNNING, ABORTED)
        assert report == (CellReturnCode.OK, {})
        assert rig.meta(stopped)[END_CAUSE]["source"] == CauseSource.ADMIN_ABORT.value
        assert rig.meta(reporting)[END_CAUSE]["source"] == CauseSource.SJ_REPORT.value
        assert held.is_alive() and not boundary.passed(rig, job_id)
        gate.release.set()

    assert not gate.expired
    assert boundary.passed(rig, job_id)


# Two callers at one job


@RACE_WATCHDOG
def test_stop_and_completed_report_race_sets_one_cause(make_rig, race_rounds):
    # The job of each round stays as its race left it: the scheduler has to give out a job in every round.
    rig = make_rig(max_jobs=RACE_ROUNDS)

    for stop_first in race_rounds(RACE_ROUNDS):
        job_id = rig.run_job()

        def stop():
            return rig.stop(job_id)

        def report():
            return rig.sj_report(job_id)

        if stop_first:
            reported, stopped = _race(report, stop)
        else:
            stopped, reported = _race(stop, report)

        _assert_one_cause(rig, job_id, stopped, reported)


def test_stop_or_completed_report_in_each_lock_gap_of_the_other_sets_one_cause(make_rig, monkeypatch):
    rig = make_rig(max_jobs=RACE_ROUNDS)
    gaps = _LockGaps(rig, monkeypatch)

    for stop_first in (True, False):
        for gap in itertools.count(1):
            job_id = rig.run_job()

            def stop():
                return rig.stop(job_id)

            def report():
                return rig.sj_report(job_id)

            if stop_first:
                stopped, reported, in_gap = gaps.interleave(stop, report, gap)
            else:
                reported, stopped, in_gap = gaps.interleave(report, stop, gap)

            _assert_one_cause(rig, job_id, stopped, reported)
            if not in_gap:
                break


def _assert_one_cause(rig, job_id, stopped, reported):
    """A stop and a report of completion met at a running job: the one that was first is its end cause."""
    view = rig.view(job_id)
    cause = view.end_cause
    assert view.cause_persist is True
    assert _stored_cause(rig, job_id) == cause.to_meta()
    # The job store never held another cause.
    assert rig.timeline.kinds(job_id=job_id).count(f"meta:{END_CAUSE}") == 1
    # The side that lost is told so: the stop names the outcome that the job has, the report is acknowledged.
    assert reported[0] == CellReturnCode.OK
    if cause.source is CauseSource.SJ_REPORT:
        assert cause.status == RunStatus.FINISHED_COMPLETED
        assert stopped == StopResult(StopKind.ALREADY_ENDING, RUNNING, COMPLETED)
        assert reported == (CellReturnCode.OK, {})
    else:
        assert cause.source is CauseSource.ADMIN_ABORT
        assert stopped == StopResult(StopKind.STOP_ACCEPTED, RUNNING, ABORTED)


@RACE_WATCHDOG
def test_delete_and_claim_race_has_one_winner(make_rig, monkeypatch, race_rounds):
    # A job that was admitted keeps running: the scheduler has to give out a job in every round.
    rig = make_rig(max_jobs=RACE_ROUNDS)
    race = _ClaimRace(rig, monkeypatch)

    for delete_first in race_rounds(RACE_ROUNDS):
        job_id = rig.submit()
        cancelled_before = len(rig.sent(CANCEL))

        deleted = race.run(lambda: rig.store.delete(job_id, FLContext(), unless_status=ACTIVE), delete_first)

        if deleted:
            # Deleted and never admitted: nothing is left of the claim, and the sites get their resources back.
            assert rig.status(job_id) is None
            assert rig.view(job_id) is None
            assert rig.sent(DEPLOY, job_id=job_id) == []
            assert len(rig.sent(CANCEL)) - cancelled_before == len(rig.sites)
        else:
            # Admitted, and the delete was refused.
            assert rig.status(job_id) == RUNNING
            assert rig.view(job_id).phase is Phase.RUNNING


@RACE_WATCHDOG
def test_abort_and_claim_race_has_one_winner(rig, monkeypatch, race_rounds):
    race = _ClaimRace(rig, monkeypatch)

    for abort_first in race_rounds(RACE_ROUNDS):
        job_id = rig.submit()
        cancelled_before = len(rig.sent(CANCEL))

        result = race.run(lambda: rig.stop(job_id), abort_first)

        view = rig.view(job_id)
        if result.kind is StopKind.ABORTED_BEFORE_START:
            # The abort took the job from the queue: the claim found nothing to claim.
            assert view is None
            assert rig.sent(DEPLOY, job_id=job_id) == []
            assert len(rig.sent(CANCEL)) - cancelled_before == len(rig.sites)
        else:
            # The claim took the job: the abort is the end cause of the record that the claim made.
            assert result.kind is StopKind.STOP_ACCEPTED
            assert view.end_cause.source is CauseSource.ADMIN_ABORT
            assert _stored_cause(rig, job_id) == view.end_cause.to_meta()
            _finish(rig, job_id)
        assert rig.status(job_id) == ABORTED
        assert rig.meta(job_id)[END_CAUSE]["source"] == CauseSource.ADMIN_ABORT.value


def test_abort_that_loses_the_queued_job_to_a_claim_stops_the_claimed_job(rig, monkeypatch):
    job_id = rig.submit()
    # The abort is held where it takes the job from the queue: before that, it found the job not tracked.
    gate = _at_status_write(RunStatus.FINISHED_ABORTED)(rig, monkeypatch, job_id)
    results, at_deploy = [], []

    with ThreadGroup(gate.release) as threads:
        abort = threads.start(lambda: results.append(rig.stop(job_id)))
        assert gate.entered.wait(WAIT_TIMEOUT)
        assert rig.view(job_id) is None and rig.status(job_id) == SUBMITTED

        def let_the_abort_go_on():
            at_deploy.append(rig.status(job_id))
            gate.release.set()
            abort.join(WAIT_TIMEOUT)
            at_deploy.append(abort.is_alive())

        # The claim is stored and its job is being deployed when the abort goes on.
        rig.during("deploy", let_the_abort_go_on)
        rig.admit()

    assert not gate.expired
    assert at_deploy == [DISPATCHED, False]
    # The job is not in the queue any more: the abort is the end cause of the record that the claim made.
    assert results == [StopResult(StopKind.STOP_ACCEPTED, DISPATCHED, ABORTED)]
    view = rig.view(job_id)
    assert view.end_cause.source is CauseSource.ADMIN_ABORT
    assert _stored_cause(rig, job_id) == view.end_cause.to_meta()
    assert job_id not in rig.server_jobs
    _finish(rig, job_id)
    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, ABORTED]


@RACE_WATCHDOG
def test_stop_all_and_claim_race(tmp_path, monkeypatch, race_rounds):
    # A stop of all jobs closes job admission for good: each round has a job runner of its own.
    for round_number, stop_first in enumerate(race_rounds(RACE_ROUNDS)):
        with _rig_of_round(tmp_path, monkeypatch, round_number) as rig:
            race = _ClaimRace(rig, monkeypatch)
            job_id = rig.submit()

            stopped = race.run(rig.stop_all, stop_first)

            _assert_stopped_or_left_in_the_queue(rig, job_id, stopped)


def test_stop_all_or_admission_pass_in_each_lock_gap_of_the_other(tmp_path, monkeypatch):
    for stop_first in (True, False):
        for gap in itertools.count(1):
            with _rig_of_round(tmp_path, monkeypatch, f"{stop_first}-{gap}") as rig:
                gaps = _LockGaps(rig, monkeypatch)
                job_id = rig.submit()

                if stop_first:
                    stopped, _, in_gap = gaps.interleave(rig.stop_all, rig.admit, gap)
                else:
                    _, stopped, in_gap = gaps.interleave(rig.admit, rig.stop_all, gap)

                _assert_stopped_or_left_in_the_queue(rig, job_id, stopped)
            if not in_gap:
                break


def _assert_stopped_or_left_in_the_queue(rig, job_id, stopped):
    """A stop of all jobs met the admission pass that takes the queued job of the rig."""
    view = rig.view(job_id)
    if view is None:
        # The claim came after the stop of all jobs and was refused: the job waits for the next server, and
        # the sites get back what the pass reserved.
        assert stopped == []
        assert rig.status(job_id) == SUBMITTED
        assert rig.sent(DEPLOY, job_id=job_id) == []
        assert len(rig.sent(CANCEL)) == len(rig.sent(CHECK))
    else:
        # The claim came first: the stop of all jobs found the job and is its end cause.
        assert stopped == [job_id]
        assert view.end_cause.source is CauseSource.SERVER_SHUTDOWN
        _finish(rig, job_id)
        assert rig.status(job_id) == ABORTED
    assert not rig.registry.accepts_claims()


def test_stop_all_with_concurrent_exit(rig, monkeypatch):
    held, retiring, ending, running = (rig.run_job() for _ in range(4))
    # The stop of all jobs is held where it stores the stop of the first job, with three jobs still to stop.
    gate = _at_store_write("update_meta")(rig, monkeypatch, held)
    stopped = []

    def exit_while_the_others_are_stopped():
        rig.sj_exit(retiring, 1)
        closed = rig.run_close()
        rig.sj_exit(ending, 1)
        return closed

    with ThreadGroup(gate.release) as threads:
        stopper = threads.start(lambda: stopped.extend(rig.stop_all()))
        assert gate.entered.wait(WAIT_TIMEOUT)

        assert _served_while_held(gate, threads, exit_while_the_others_are_stopped) == 1

        # One job is closed and forgotten meanwhile, and one has ended and waits to be closed.
        assert rig.view(retiring) is None and rig.status(retiring) == EXECUTION_EXCEPTION
        assert rig.view(ending).phase is Phase.ARCHIVING
        assert stopper.is_alive()
        gate.release.set()

    assert not gate.expired
    # The stop goes on with the jobs that are left: it is the end cause of those that had none.
    assert stopped == [held, running]
    assert rig.view(ending).end_cause.source is CauseSource.SJ_EXIT
    for job_id in stopped:
        _finish(rig, job_id)
    statuses = {job_id: rig.status(job_id) for job_id in (held, retiring, ending, running)}
    assert statuses == {held: ABORTED, retiring: EXECUTION_EXCEPTION, ending: EXECUTION_EXCEPTION, running: ABORTED}
    assert rig.registry.views() == []


def _hold_first_read(rig, monkeypatch, job_id):
    """Hold the first read of the job from the job store, when it has read the job; returns the gate."""
    gate, get_job, held = Gate(), rig.store._manager.get_job, []

    def read_then_hold(jid, fl_ctx):
        job = get_job(jid, fl_ctx)
        if jid == job_id and not held:
            held.append(jid)
            gate.pass_through()
        return job

    monkeypatch.setattr(rig.store._manager, "get_job", read_then_hold)
    return gate


def _left_to_be_closed(rig, archive, sj_exit):
    """A job that an earlier server parent left as running, with its outcome stored, for this one to close."""
    cause = EndCause(RunStatus.FINISHED_EXECUTION_EXCEPTION, "runner_failed", CauseSource.SJ_REPORT, rig.wall() - 60.0)
    job_id = rig.store.add(RunStatus.RUNNING, **cause.to_meta(), **archive_meta(archive), **{SJ_EXIT: sj_exit})
    run_dir = Path(rig.run_dir(job_id))
    run_dir.mkdir(parents=True)
    (run_dir / "log.txt").write_text("log")
    return job_id


@pytest.mark.parametrize(
    "archive, sj_exit",
    [(ArchiveState.STORED, None), (ArchiveState.NONE, SJExit(code=0, time=1.0).to_meta(None))],
    ids=["workspace archive stored", "exit of the server job seen"],
)
def test_untracked_job_that_two_callers_find_is_tracked_and_closed_once(rig, monkeypatch, caplog, archive, sj_exit):
    job_id = _left_to_be_closed(rig, archive, sj_exit)
    rig.runner.note_unreconciled(job_id)
    # Without such a lock in the runner nothing holds the stop back: it is seen to end, not to wait.
    one_at_a_time = ObservedLock(getattr(rig.runner, "_reconcile_lock", None))
    monkeypatch.setattr(rig.runner, "_reconcile_lock", one_at_a_time, raising=False)
    # Job admission is held when it has read the job as running, before it tracks the job.
    gate = _hold_first_read(rig, monkeypatch, job_id)
    stopped, closed, stop_ended = [], [], threading.Event()

    def stop_and_close():
        try:
            stopped.append(rig.stop(job_id))
            closed.append(rig.run_close())
        finally:
            stop_ended.set()

    with ThreadGroup(gate.release) as threads:
        threads.start(rig.admit)
        assert gate.entered.wait(WAIT_TIMEOUT)
        threads.start(stop_and_close)

        # The stop finds the same job, and waits for the caller that is looking at it.
        wait_for(lambda: one_at_a_time.blocked.is_set() or stop_ended.is_set())
        stop_waited = one_at_a_time.blocked.is_set() and not stop_ended.is_set()
        gate.release.set()

    assert not gate.expired
    # Job admission tracked the job; the stop found its record, which was then closed.
    assert stopped == [StopResult(StopKind.ALREADY_ENDING, RUNNING, EXECUTION_EXCEPTION)]
    assert closed == [1] and rig.run_close() == 0
    assert rig.history(job_id) == [RUNNING, EXECUTION_EXCEPTION]
    assert rig.registry.views() == []
    errors = [record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR]
    assert [error for error in errors if job_id in error] == []
    assert stop_waited, "the stop did not wait for the caller that had read the job"


# The close worker


def test_slow_archive_does_not_delay_another_jobs_kill_deadline(rig, monkeypatch):
    archived, stopped = rig.run_job(), rig.run_job()
    rig.sj_exit(archived, 1)
    rig.stop(stopped)
    gate = _at_store_write("save_workspace")(rig, monkeypatch, archived)

    with ThreadGroup(gate.release) as threads:
        closer = threads.start(rig.run_close)
        assert gate.entered.wait(WAIT_TIMEOUT)
        rig.clock.advance(CFG.sj_stop_timeout)

        assert _served_while_held(gate, threads, rig.run_due) == 1

        assert rig.spawner.held("sj-terminate-") == [f"sj-terminate-{stopped}"]
        rig.run_sj_threads()
        assert rig.sj(stopped).terminate_calls == 1
        assert closer.is_alive() and rig.status(archived) == RUNNING
        gate.release.set()

    assert not gate.expired
    assert rig.status(archived) == EXECUTION_EXCEPTION


def test_slow_terminal_event_handler_delays_only_other_closes(rig):
    first, stopped, reporting = rig.run_job(), rig.run_job(), rig.run_job()
    rig.sj_exit(first, 1)
    gate = rig.events.gate(EventType.JOB_COMPLETED)

    def end_the_others():
        # The server job of one job reports a failure and exits; the other job is stopped and, a kill
        # deadline later, killed.
        report = rig.sj_report(reporting, EndOutcome.EXECUTION_EXCEPTION, EndReason.RUNNER_FAILED)
        rig.sj_exit(reporting, 1)
        stop = rig.stop(stopped)
        rig.clock.advance(CFG.sj_stop_timeout)
        due = rig.run_due()
        rig.run_sj_threads()
        return report, stop, due

    with ThreadGroup(gate.release) as threads:
        closer = threads.start(rig.run_close)
        assert gate.entered.wait(WAIT_TIMEOUT)
        assert rig.status(first) == EXECUTION_EXCEPTION

        report, stop, due = _served_while_held(gate, threads, end_the_others)

        assert report == (CellReturnCode.OK, {})
        assert stop == StopResult(StopKind.STOP_ACCEPTED, RUNNING, ABORTED)
        assert due == 1 and rig.sj(stopped).terminate_calls == 1
        # Both jobs are ready to be closed, and wait for the one worker that closes jobs.
        assert rig.view(reporting).phase is Phase.ARCHIVING and rig.view(stopped).phase is Phase.ARCHIVING
        assert rig.status(reporting) == RUNNING and rig.status(stopped) == RUNNING
        assert closer.is_alive()
        gate.release.set()

    assert not gate.expired
    assert rig.status(reporting) == EXECUTION_EXCEPTION and rig.status(stopped) == ABORTED
    terminal = (EventType.JOB_ABORTED, EventType.JOB_COMPLETED)
    assert {thread for event, _, thread in rig.events.fired if event in terminal} == {closer.name}
    # The same worker closes them after the held handler returned, the job first that was ready first.
    handled = rig.timeline.index(f"event:{EventType.JOB_COMPLETED}", job_id=first)
    closes = [
        (rig.timeline.index(WORKSPACE_STORED, job_id=job_id), rig.timeline.index(f"store:{status}", job_id=job_id))
        for job_id, status in ((reporting, EXECUTION_EXCEPTION), (stopped, ABORTED))
    ]
    assert handled < closes[0][0] < closes[0][1] < closes[1][0] < closes[1][1]


# The worker loops


def test_finalizer_thread_survives_an_exception_in_one_job(rig, monkeypatch, caplog):
    failing, served, untouched = rig.run_job(), rig.run_job(), rig.run_job()
    rig.stop(failing)
    rig.stop(served)
    spawn = rig.runner._spawn

    def spawn_or_fail(name, target, *args):
        if name == f"sj-terminate-{failing}":
            raise RuntimeError("can't start new thread")
        spawn(name, target, *args)

    monkeypatch.setattr(rig.runner, "_spawn", spawn_or_fail)
    loops = _WorkerLoops(rig, monkeypatch)

    with ThreadGroup(loops) as threads:
        finalizer = loops.start(threads, "job-finalizer")
        rig.clock.advance(CFG.sj_stop_timeout)
        # The manual clock wakes nobody: the finalizer sees the deadlines that passed at the next event, here
        # one of a job that has no deadline, so that nothing but the finalizer applies those of the others.
        rig.sj_probe(untouched)
        wait_for(
            lambda: rig.spawner.held("sj-terminate-") == [f"sj-terminate-{served}"],
            message="the finalizer did not kill the job that follows the one whose kill failed",
        )
        rig.run_sj_threads()
        assert rig.run_close() == 1
        assert rig.status(served) == ABORTED

        # The job whose kill could not be started is still served by the same thread, a deadline later.
        rig.clock.advance(CFG.sj_exit_confirm)
        rig.sj_probe(untouched)
        wait_for(
            lambda: rig.view(failing).sj_exit is not None,
            message="the finalizer did not apply the next deadline of the job whose kill failed",
        )
        assert finalizer.is_alive()

    assert f"job {failing}: TerminateSJ failed: RuntimeError" in caplog.text
    assert rig.view(failing).sj_exit.presumed
    assert rig.run_close() == 1
    assert rig.status(failing) == ABORTED


def test_finalizer_and_admission_react_to_events(rig, monkeypatch):
    loops = _WorkerLoops(rig, monkeypatch)
    # No wait of a loop can end by itself before the test gives up: only an event explains what the loops do.
    assert WAIT_TIMEOUT < min(ADMISSION_IDLE_RESCAN, CFG.sj_stop_timeout)

    with ThreadGroup(loops) as threads:
        for name in ("job-admission", "job-finalizer", "job-close"):
            loops.start(threads, name)
        assert loops.admission_wake.waiting.wait(WAIT_TIMEOUT)
        assert rig.registry.next_deadline() is None

        job_id, untouched = rig.submit(), rig.submit()
        rig.runner.wake_admission()
        wait_for(
            lambda: [view.phase for view in rig.registry.views()] == [Phase.RUNNING, Phase.RUNNING],
            message="job admission did not react to its wake",
        )
        assert rig.status(job_id) == rig.status(untouched) == RUNNING
        assert rig.registry.next_deadline() is None

        assert rig.stop(job_id) == StopResult(StopKind.STOP_ACCEPTED, RUNNING, ABORTED)
        rig.clock.advance(CFG.sj_stop_timeout)
        # The manual clock wakes nobody; the event of a job that has no deadline wakes the finalizer.
        rig.sj_probe(untouched)
        wait_for(
            lambda: rig.spawner.held("sj-terminate-") == [f"sj-terminate-{job_id}"],
            message="the finalizer did not react to the event that followed the kill deadline",
        )

        # The kill ends the server job process; its watcher applies the exit.
        rig.run_sj_threads()
        wait_for(lambda: rig.status(job_id) == ABORTED, message="the close worker did not react to the exit")

    assert rig.view(job_id) is None
    # No loop paused or polled, and job admission only ever waited for a wake.
    assert rig.clock.sleeps == []
    assert set(loops.admission_wake.timeouts) == {ADMISSION_IDLE_RESCAN}


# Requests of the server parent to a server job process


def test_sj_callback_is_served_while_an_sp_to_sj_request_is_outstanding(rig, monkeypatch):
    job_id = rig.run_job()
    gate = Gate()

    def request_that_the_server_job_does_not_answer(**request):
        gate.pass_through()
        return make_cellnet_reply(CellReturnCode.OK, "", {"errors": 0})

    # The engine sends the query itself; only the cell under it is replaced.
    monkeypatch.delattr(rig.engine, "send_command_to_child_runner_process")
    monkeypatch.setattr(rig.server, "cell", SimpleNamespace(send_request=request_that_the_server_job_does_not_answer))
    stats = []

    with ThreadGroup(gate.release) as threads:
        query = threads.start(lambda: stats.append(rig.engine.show_stats(job_id)))
        assert gate.entered.wait(WAIT_TIMEOUT)

        reply = _served_while_held(
            gate,
            threads,
            rig.server._listen_command,
            _sj_report_request(job_id, EndOutcome.EXECUTION_EXCEPTION, EndReason.RUNNER_FAILED),
        )

        # The report of the same server job is acknowledged, stored and acted on while its answer is awaited.
        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == CellReturnCode.OK
        assert rig.meta(job_id)[END_CAUSE]["status"] == EXECUTION_EXCEPTION
        assert rig.told(ABORT, job_id) == list(rig.sites)
        assert query.is_alive()
        gate.release.set()

    assert not gate.expired
    assert stats == [{"errors": 0}]
