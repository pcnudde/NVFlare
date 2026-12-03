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

"""Fakes and recorders for tests of the server-side job lifecycle."""

import functools
import io
import os
import pathlib
import threading
import time
import uuid
import zipfile
from contextlib import contextmanager
from enum import Enum
from types import SimpleNamespace

import pytest

import nvflare
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_component import FLComponent
from nvflare.apis.fl_constant import (
    FLContextKey,
    ReservedKey,
    ReturnCode,
    ServerCommandKey,
    ServerCommandNames,
    SiteType,
    SystemComponents,
)
from nvflare.apis.fl_context import FLContext
from nvflare.apis.impl.job_def_manager import SimpleJobDefManager
from nvflare.apis.job_def import JobMetaKey, RunStatus, is_terminal_job_status
from nvflare.apis.job_launcher_spec import JobHandleSpec, JobReturnCode, publish_job_handle
from nvflare.apis.shareable import Shareable
from nvflare.apis.signal import Signal
from nvflare.apis.storage import DATA, WORKSPACE, StorageException
from nvflare.apis.utils.job_utils import get_event_job_id
from nvflare.apis.workspace import Workspace
from nvflare.app_common.job_schedulers.job_scheduler import DefaultJobScheduler
from nvflare.app_common.storages.filesystem_storage import FilesystemStorage
from nvflare.app_opt.confidential_computing import cc_manager as cc_manager_module
from nvflare.app_opt.confidential_computing.cc_manager import CCManager
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, MessagePropKey
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.f3.endpoint import Endpoint
from nvflare.fuel.hci.conn import Connection
from nvflare.fuel.hci.server.authz import PreAuthzReturnCode
from nvflare.fuel.hci.server.constants import ConnProps
from nvflare.fuel.sec.admin_audit import AdminContext, audit_context
from nvflare.private.admin_defs import Message, MsgHeader
from nvflare.private.admin_defs import ReturnCode as AdminReturnCode
from nvflare.private.admin_defs import error_reply, ok_reply
from nvflare.private.defs import (
    ERROR_MSG_PREFIX,
    CellMessageHeaderKeys,
    ClientEndReason,
    ClientType,
    JobOutcomeMsgKey,
    RequestHeader,
    TrainingTopic,
    new_cell_message,
)
from nvflare.private.fed.server import fed_server as fed_server_module
from nvflare.private.fed.server import job_admission as job_admission_module
from nvflare.private.fed.server import job_runner as job_runner_module
from nvflare.private.fed.server import server_engine as server_engine_module
from nvflare.private.fed.server.fed_server import FederatedServer
from nvflare.private.fed.server.job_archive import ArchiveState, archive_meta
from nvflare.private.fed.server.job_cmds import JobCommandModule
from nvflare.private.fed.server.job_record import LifecycleConfig, StopSource
from nvflare.private.fed.server.job_roster import Liveness, RosterKey
from nvflare.private.fed.server.job_runner import JobRunner
from nvflare.private.fed.server.message_send import ClientReply
from nvflare.private.fed.server.run_manager import RunManager
from nvflare.private.fed.server.server_status import ServerStatus
from nvflare.private.fed.server.training_cmds import TrainingCommandModule
from nvflare.private.fed.utils.end_cause import EndOutcome, EndReason
from nvflare.private.fed.utils.job_cert_utils import write_job_cert
from nvflare.private.scheduler_constants import ShareableHeader
from tests.timing_utils import WAIT_TIMEOUT, ManualClock, isolate_time, wait_for

# A test's shared time-module patch must not replace the harness clock's own yield and wait bound.
_sleep = time.sleep
_monotonic = time.monotonic
_ABSENT = object()
# For a test of a ``RunnerRig``: its runner reads a manual clock, so a wait that the code under test should not
# make would never end by itself.
RIG_WATCHDOG = pytest.mark.timeout(3 * WAIT_TIMEOUT)
_JOB_ID = JobMetaKey.JOB_ID.value
_STATUS = JobMetaKey.STATUS.value

# How a job process ended, as the scenario verbs take it.
COMPLETED = "completed"
ABORTED = "aborted"
EXECUTION_EXCEPTION = "execution_exception"
UNSAFE_JOB = "unsafe_job"

# Timeline kinds beyond those of the job store.
WORKSPACE_STORED = f"data:{WORKSPACE}"
JOB_EVENT = "event:"


def _plain(value):
    return value.value if isinstance(value, Enum) else value


class Timeline:
    """Thread-safe ordered log; the only way tests assert ordering across fakes."""

    def __init__(self):
        self._lock = threading.Lock()
        self._entries = []

    def add(self, kind, **detail):
        with self._lock:
            self._entries.append((kind, detail))

    def kinds(self, **match):
        """Kinds in order; with ``match``, only of the entries whose detail has every ``match`` item."""
        return [kind for kind, detail in self._snapshot() if _has(detail, match)]

    def details(self, kind, **match):
        return [dict(detail) for entry_kind, detail in self._snapshot() if entry_kind == kind and _has(detail, match)]

    def index(self, kind, **match):
        """Position of the first entry of ``kind`` whose detail has every ``match`` item."""
        return _position(self._snapshot(), kind, match)

    def assert_before(self, first, second, **match):
        """Require the first ``first`` entry to precede the first ``second`` entry, both selected by ``match``."""
        entries = self._snapshot()
        if _position(entries, first, match) >= _position(entries, second, match):
            raise AssertionError(f"{first} is not before {second} in {entries}")

    def _snapshot(self):
        with self._lock:
            return list(self._entries)


def _has(detail, match):
    return all(detail.get(name, _ABSENT) == value for name, value in match.items())


def _position(entries, kind, match):
    for position, (entry_kind, detail) in enumerate(entries):
        if entry_kind == kind and _has(detail, match):
            return position
    raise AssertionError(f"no {kind} with {match} in {entries}")


class Gate:
    """Holds a fake at its boundary: the fake sets ``entered``, then blocks until the test sets ``release``.

    A released gate stays open. A caller that is never released fails instead of
    continuing, so a test that requires it to stay blocked cannot pass on a timeout;
    ``expired`` keeps that failure visible when the code under test swallows it.
    """

    def __init__(self, timeout=WAIT_TIMEOUT):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.expired = False
        self._timeout = timeout

    def pass_through(self):
        self.entered.set()
        if not self.release.wait(self._timeout):
            self.expired = True
            raise AssertionError("gate was not released")


class FakeSJHandle(JobHandleSpec):
    """Launcher handle of a server job process that ends only when the test, or ``terminate``, ends it.

    ``wait`` fails after ``wait_timeout`` instead of returning, so a watcher
    never observes an exit that the test did not cause.
    """

    wait_timeout = WAIT_TIMEOUT

    def __init__(self, timeline, job_id, exits_on_terminate=True):
        self.job_id = job_id
        self.terminate_calls = 0
        self._timeline = timeline
        self._exits_on_terminate = exits_on_terminate
        self._lock = threading.Lock()
        self._exited = threading.Event()
        self._code = None

    def exit(self, code):
        """End the process with ``code``; only the first exit counts."""
        with self._lock:
            if self._code is not None:
                return
            self._code = code
            self._timeline.add("sj_exit", job_id=self.job_id, code=code)
        self._exited.set()

    def wait(self):
        if not self._exited.wait(self.wait_timeout):
            raise AssertionError(f"server job {self.job_id} was never ended")

    def poll(self):
        with self._lock:
            return JobReturnCode.UNKNOWN if self._code is None else self._code

    def terminate(self):
        with self._lock:
            self.terminate_calls += 1
            self._timeline.add("terminate", job_id=self.job_id)
        if self._exits_on_terminate:
            self.exit(JobReturnCode.ABORTED)


class _RecordingStorage(FilesystemStorage):
    """Job store that logs each successful write of a job to the timeline.

    ``store:<status>`` when the stored status changes, ``meta:<key>`` when an
    update changes another meta key, ``data:<component>`` when a data component
    is written and ``store:deleted``; each with the ``job_id``.

    A meta change is a difference between the meta read back after an update
    and the meta last logged for the job, so the log ends at what is stored
    also when writers that nothing serializes overwrite each other. Only a
    value that was overwritten before its writer read it back is missing.
    """

    def __init__(self, root_dir, jobs_uri, timeline):
        super().__init__(root_dir=root_dir, uri_root=root_dir)
        self._jobs_uri = jobs_uri
        self._timeline = timeline
        self._lock = threading.Lock()
        self._statuses = {}
        self._logged = {}
        self._muted = threading.local()

    @contextmanager
    def unrecorded(self):
        self._muted.on = True
        try:
            yield
        finally:
            self._muted.on = False

    def statuses(self, job_id):
        with self._lock:
            return list(self._statuses.get(job_id, ()))

    def record_status(self, job_id, status):
        with self._lock:
            self._add_status(job_id, status)

    def create_object(self, uri: str, data, meta: dict, overwrite_existing: bool = False):
        result = super().create_object(uri, data, meta, overwrite_existing)
        self._record_new_object(uri, meta)
        return result

    def clone_object(self, from_uri: str, to_uri: str, meta: dict, overwrite_existing: bool = False):
        result = super().clone_object(from_uri, to_uri, meta, overwrite_existing)
        self._record_new_object(to_uri, meta)
        return result

    def update_meta(self, uri: str, meta: dict, replace: bool):
        job_id = self._recorded_job(uri)
        if job_id is None:
            return super().update_meta(uri, meta, replace)
        with self._lock:
            self._logged[job_id] = self._logged.get(job_id) or self._stored_meta(uri)
        super().update_meta(uri, meta, replace)
        with self._lock:
            logged, stored = self._logged[job_id], self._stored_meta(uri)
            self._logged[job_id] = stored
            changed = {key for key in logged.keys() | stored.keys() if logged.get(key) != stored.get(key)}
            for key in sorted(changed - {_STATUS}):
                self._timeline.add(f"meta:{key}", job_id=job_id)
            if _STATUS in changed and _STATUS in stored:
                self._add_status(job_id, stored[_STATUS])

    def update_object(self, uri: str, data, component_name: str = DATA):
        result = super().update_object(uri, data, component_name)
        job_id = self._recorded_job(uri)
        if job_id is not None:
            self._timeline.add(f"data:{component_name}", job_id=job_id)
        return result

    def delete_object(self, uri: str):
        result = super().delete_object(uri)
        job_id = self._recorded_job(uri)
        if job_id is not None:
            self._timeline.add("store:deleted", job_id=job_id)
        return result

    def _record_new_object(self, uri, meta):
        job_id = self._recorded_job(uri)
        if job_id is None:
            return
        with self._lock:
            self._logged[job_id] = self._stored_meta(uri)
            if _STATUS in meta:
                self._add_status(job_id, meta[_STATUS])

    def _add_status(self, job_id, status):
        status = _plain(status)
        self._statuses.setdefault(job_id, []).append(status)
        self._timeline.add(f"store:{status}", job_id=job_id)

    def _recorded_job(self, uri):
        path = pathlib.PurePath(uri)
        if getattr(self._muted, "on", False) or str(path.parent) != self._jobs_uri:
            return None
        return path.name

    def _stored_meta(self, uri):
        try:
            return self.get_meta(uri)
        except StorageException:
            return {}


class StoreProbe:
    """The real ``SimpleJobDefManager`` on a recording ``FilesystemStorage`` under ``tmp_path``.

    Every job manager operation is delegated to the real manager, so the probe
    offers exactly the operations the manager has, and server code that
    type-checks its job manager accepts the probe. ``gate`` and ``fail_next``
    act where the caller enters an operation, before it reaches the manager.
    ``history``, ``meta`` and the timeline entries of the storage report what
    was stored.
    """

    def __init__(self, tmp_path, timeline):
        root_dir = os.fspath(tmp_path)
        jobs_uri = os.path.join(root_dir, "jobs")
        self.storage = _RecordingStorage(root_dir, jobs_uri, timeline)
        self._manager = SimpleJobDefManager(uri_root=jobs_uri)
        self._manager._get_job_store = lambda fl_ctx: self.storage
        self._fl_ctx = FLContext()
        self._lock = threading.Lock()
        self._gates = {}
        self._failures = {}

    @property
    def __class__(self):
        return type(self._manager)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        attribute = getattr(self._manager, name)
        if not callable(attribute):
            return attribute

        @functools.wraps(attribute)
        def operation(*args, **kwargs):
            self._enter(name)
            return attribute(*args, **kwargs)

        return operation

    def add(self, status=RunStatus.SUBMITTED, content=b"", **meta):
        """Store a new job that is already in ``status``, with a uuid4 id; its history starts there.

        ``content`` is the stored job definition (see ``job_content``); the default is one that cannot be read.
        """
        job_id = str(uuid.uuid4())
        with self.storage.unrecorded():
            self._manager.create({_JOB_ID: job_id}, content, self._fl_ctx)
            self.storage.update_meta(self._manager.job_uri(job_id), {**meta, _JOB_ID: job_id, _STATUS: status}, False)
        self.storage.record_status(job_id, status)
        return job_id

    def history(self, job_id):
        """Every value the stored status of the job took, in order, as read back after each write."""
        return self.storage.statuses(job_id)

    def meta(self, job_id):
        """The stored meta, read past gates and injected failures; None when the job is not stored."""
        try:
            return self.storage.get_meta(self._manager.job_uri(job_id))
        except StorageException:
            return None

    def fail_next(self, op, error, times=1):
        """Make the next ``times`` calls of manager operation ``op`` raise ``error`` instead of running."""
        self._require_operation(op)
        with self._lock:
            self._failures.setdefault(op, []).extend([error] * times)

    def gate(self, op):
        """Hold every call of manager operation ``op`` at a new gate before it runs."""
        self._require_operation(op)
        gate = Gate()
        with self._lock:
            self._gates[op] = gate
        return gate

    def _require_operation(self, op):
        if op.startswith("_") or not callable(getattr(self._manager, op)):
            raise AttributeError(f"{op} is not a job manager operation")

    def _enter(self, op):
        with self._lock:
            gate = self._gates.get(op)
        if gate is not None:
            gate.pass_through()
        with self._lock:
            failures = self._failures.get(op)
            error = failures.pop(0) if failures else None
        if error is not None:
            raise error


def job_content(files, folder="job"):
    """The definition of a job as the job store holds it: a zip of the job folder with ``files``.

    ``files`` maps a path in the job folder, ``<app>/<path in the app>``, to its text. A job stored with this
    content is read by the server when its meta names ``folder`` as its job folder and deploys the app.
    """
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        for path, text in files.items():
            archive.writestr(f"{folder}/{path}", text)
    return data.getvalue()


def _command_detail(command_data):
    """What the timeline keeps of a command to a server job process."""
    if isinstance(command_data, Shareable) and command_data.get_header(ServerCommandKey.REASON) is not None:
        return {"reason": command_data.get_header(ServerCommandKey.REASON)}
    return {}


def _probed_roster(runner, job_id):
    """The sites of the roster that the server job of the job gets when it probes with a version it never holds."""
    roster = runner.on_sj_probe(job_id, -1).roster
    if roster is None:
        raise AssertionError(f"the server job of job {job_id} gets no roster: the job is not tracked or has ended")
    return roster[RosterKey.SITES]


def release_workspace(runner):
    """Give up the server workspace and the job store that the job runner holds, as the exit of its server process does."""
    for lock in (runner._workspace_lock, runner._job_store_lock):
        if lock is not None:
            lock.close()


class HarnessClock(ManualClock):
    """Policy clock for code that pauses or polls: a sleep yields briefly and is recorded.

    Time moves only when the test advances it, so a production pause or poll
    loop keeps spinning without consuming policy time.
    """

    def __init__(self, now=1000.0):
        super().__init__(now)
        self.sleeps = []

    def sleep(self, seconds):
        with self._lock:
            self.sleeps.append(seconds)
        _sleep(0.001)


class FakeTransport:
    """Every request the server parent sends to a client site or to a server job; no cell is opened.

    A request to a site is logged to the timeline as ``cp:<topic>`` with the
    ``site``, a command to a server job as ``sj:<command>``; each with the
    ``job_id`` it names, a request to a site also with the ``reason`` it
    states. A site answers as a client parent that accepts the
    request, that refuses it once ``refuse`` named the site and the kind, or
    not at all once ``silence`` did. ``hold`` is called with the kind after
    the requests of one call are logged and before any of them is answered;
    a kind named to ``fail`` then raises instead of being answered.
    """

    def __init__(self, timeline, hold=lambda kind: None):
        self._timeline = timeline
        self._hold = hold
        self._lock = threading.Lock()
        self._sent = []
        self._refusals = {}
        self._silent = set()
        self._failures = {}

    def refuse(self, kind, site, text="refused"):
        with self._lock:
            self._refusals[(kind, site)] = text

    def silence(self, kind, site):
        """Make ``site`` send no reply to a request of ``kind``, as a site whose reply times out."""
        with self._lock:
            self._silent.add((kind, site))

    def fail(self, kind, error):
        """Make every send of ``kind`` raise ``error`` once it is logged, as a cell that cannot send."""
        with self._lock:
            self._failures[kind] = error

    def sent(self, kind=None):
        """Detail of every logged request, in order; with ``kind``, only of that kind."""
        with self._lock:
            return [dict(detail) for sent_kind, detail in self._sent if kind in (None, sent_kind)]

    def to_sites(self, requests):
        """Send one admin request per site; returns the reply of each site by name."""
        kinds = []
        for site, request in requests.items():
            kind = f"cp:{request.topic}"
            detail = {"site": site, "job_id": request.get_header(RequestHeader.JOB_ID)}
            if request.get_header(RequestHeader.REASON) is not None:
                detail["reason"] = request.get_header(RequestHeader.REASON)
            self._log(kind, **detail)
            if kind not in kinds:
                kinds.append(kind)
        for kind in kinds:
            self._reach(kind)
        return {site: self._site_reply(site, request) for site, request in requests.items()}

    def to_server_job(self, job_id, command, **detail):
        kind = f"sj:{command}"
        self._log(kind, job_id=job_id, **detail)
        self._reach(kind)

    def _log(self, kind, **detail):
        with self._lock:
            self._sent.append((kind, {"kind": kind, **detail}))
        self._timeline.add(kind, **detail)

    def _reach(self, kind):
        self._hold(kind)
        with self._lock:
            error = self._failures.get(kind)
        if error is not None:
            raise error

    def _site_reply(self, site, request):
        """The reply the client parent's processor of the topic sends; None for a site that does not answer."""
        topic = request.topic
        with self._lock:
            refusal = self._refusals.get((f"cp:{topic}", site))
            if (f"cp:{topic}", site) in self._silent:
                return None
        if topic == TrainingTopic.CHECK_RESOURCE:
            checked = Shareable()
            checked.set_header(ShareableHeader.IS_RESOURCE_ENOUGH, refusal is None)
            checked.set_header(ShareableHeader.RESOURCE_RESERVE_TOKEN, refusal or str(uuid.uuid4()))
            return Message(topic=f"reply_{topic}", body=checked)
        if topic == TrainingTopic.CANCEL_RESOURCE:
            cancelled = Shareable()
            if refusal is not None:
                cancelled.set_return_code(ReturnCode.EXECUTION_EXCEPTION)
            return Message(topic=f"reply_{topic}", body=cancelled)
        if topic == TrainingTopic.START_JOB:
            return Message(topic=f"reply_{topic}", body="OK" if refusal is None else f"{ERROR_MSG_PREFIX}: {refusal}")
        if refusal is not None:
            return error_reply(refusal)
        return ok_reply(topic=f"reply_{topic}")


class RecordingEvents(FLComponent):
    """Event handler that records the job events of a server.

    ``fired`` holds (event type, job id, name of the firing thread) in order,
    and each event is logged to the timeline as ``event:<type>`` with the
    ``job_id``. A gate of an event type holds the thread that fires it.
    """

    TYPES = (
        EventType.JOB_DEPLOYED,
        EventType.JOB_STARTED,
        EventType.JOB_COMPLETED,
        EventType.JOB_ABORTED,
        EventType.JOB_CANCELLED,
    )

    def __init__(self, timeline):
        super().__init__()
        self.fired = []
        self._timeline = timeline
        self._lock = threading.Lock()
        self._gates = {}

    def gate(self, event_type):
        """Hold every thread that fires ``event_type`` at a new gate, once the event is recorded."""
        gate = Gate()
        with self._lock:
            self._gates[event_type] = gate
        return gate

    def of(self, job_id):
        """The types of the events fired for the job, in order."""
        with self._lock:
            return [event_type for event_type, event_job_id, _ in self.fired if event_job_id == job_id]

    def handle_event(self, event_type, fl_ctx):
        if event_type not in self.TYPES:
            return
        job_id = get_event_job_id(fl_ctx)
        with self._lock:
            self.fired.append((event_type, job_id, threading.current_thread().name))
            gate = self._gates.get(event_type)
        self._timeline.add(f"{JOB_EVENT}{event_type}", job_id=job_id)
        if gate is not None:
            gate.pass_through()


class Spawner:
    """In place of ``JobRunner._spawn``: the test decides where and when a thread of the runner runs.

    Without ``threads`` every start is held until ``run`` runs it on the
    calling thread. With a ``ThreadGroup`` every start runs at once on a
    thread that the group owns. ``started`` lists the names in order.
    """

    def __init__(self, threads=None):
        self.started = []
        self._threads = threads
        self._lock = threading.Lock()
        self._held = []

    def __call__(self, name, target, *args):
        with self._lock:
            self.started.append(name)
            if self._threads is None:
                self._held.append((name, target, args))
                return
        self._threads.start(target, *args)

    def held(self, name_prefix=""):
        """Names of the held starts whose name begins with ``name_prefix``, in order."""
        with self._lock:
            return [name for name, _, _ in self._held if name.startswith(name_prefix)]

    def run(self, name_prefix):
        """Run, on the calling thread, the held starts whose name begins with ``name_prefix``; returns how many."""
        with self._lock:
            chosen = [start for start in self._held if start[0].startswith(name_prefix)]
            self._held = [start for start in self._held if start not in chosen]
        for _, target, args in chosen:
            target(*args)
        return len(chosen)


def run_due(runner):
    """Apply the deadlines that have passed on the runner's clock, as its finalizer does; returns how many jobs."""
    job_ids = runner.registry.due()
    runner._tick(job_ids)
    return len(job_ids)


def run_close(runner):
    """Close the jobs that are ready to be closed, as the runner's close worker does; returns how many attempts."""
    attempts = 0
    while True:
        job_id = runner.registry.closable()
        if job_id is None:
            return attempts
        runner._close_one(job_id)
        attempts += 1


class _ProcessGone(BaseException):
    """Ends a thread of a server process that the scenario has ended."""


class _Worker:
    """A thread of the server under test, and where the harness last saw it."""

    def __init__(self, name, process, loop=None, handle=None):
        self.name = name
        self.process = process
        self.loop = loop
        self.handle = handle
        self.gate = None
        self.parked = False
        self.spins = 0
        self.done = False
        self.error = None

    def at_rest(self, spins_before):
        """Whether the thread does nothing more until the test acts or advances the clock.

        A thread that polls has looked at the current state once it has slept
        twice since ``spins_before`` was read.
        """
        if self.done or self.parked or self.held():
            return True
        if self.handle is not None and self.handle.poll() == JobReturnCode.UNKNOWN:
            return True
        return self.gate is None and self.spins - spins_before >= 2

    def held(self):
        gate = self.gate
        return gate is not None and gate.entered.is_set() and not gate.release.is_set()


class _Loop:
    """Runs a worker loop of the server one pass at a time.

    The loop's wait for its next piece of work is where a pass ends: the loop
    thread parks there until the test permits the next pass or the loop is
    told to end.
    """

    def __init__(self, ended):
        self.ended = ended
        self.worker = None
        self.passes = 0
        self._permits = 0
        self._changed = threading.Condition()

    def park(self, worker):
        with self._changed:
            self.passes += 1
            worker.parked = True
            self._changed.notify_all()
            while not self._permits and not self.ended():
                self._changed.wait()
            if self._permits:
                self._permits -= 1
            worker.parked = False

    def permit(self):
        """Let the parked loop run one pass; returns the pass count that ends it."""
        with self._changed:
            self._permits += 1
            self._changed.notify_all()
            return self.passes + 1

    def wake(self):
        with self._changed:
            self._changed.notify_all()


class _SweepStop(threading.Event):
    """In place of the stop event of the client sweep: the wait for the next pass is where a pass ends."""

    def __init__(self):
        super().__init__()
        self.loop = _Loop(self.is_set)

    def wait(self, timeout=None):
        self.loop.park(self.loop.worker)
        return self.is_set()

    def set(self):
        super().set()
        self.loop.wake()


class _OnePass:
    """In place of the stop event of the client sweep: the sweep ends after one pass."""

    def __init__(self):
        self._waits = 0

    def wait(self, timeout=None):
        self._waits += 1
        return self._waits > 1


class _AdmissionWake:
    """In place of the event that job admission waits on between two looks for a job to admit.

    The wait is where a look ends. What wakes job admission in a server (a
    stored job, a site that connects, a job that ends) starts no look here:
    only the test does.
    """

    def __init__(self, loop, process):
        self._loop = loop
        self._process = process

    def wait(self, timeout=None):
        self._loop.park(self._loop.worker)
        self._process.require_alive()
        return True

    def set(self):
        pass

    def clear(self):
        pass


class _Threads:
    """The threads of the server under test, the gates that hold them and how they pause.

    A pause of the job runner or of the server is a short yield that is
    counted; policy time is the scenario clock, which the job runner is
    given.
    """

    def __init__(self, clock, monkeypatch):
        self._clock = clock
        self._lock = threading.Lock()
        self._gates = {}
        self._held = []
        self._workers = []
        self._by_thread = {}
        isolate_time(monkeypatch, job_runner_module).sleep = self._spin
        isolate_time(monkeypatch, fed_server_module).sleep = self._spin

    def hold(self, step):
        """Block every thread that reaches ``step`` until the returned gate is released."""
        gate = Gate()
        with self._lock:
            self._gates[step] = gate
            self._held.append(gate)
        return gate

    def at(self, step):
        """Called by a fake at its boundary: pass the gate of ``step``, if that step is held."""
        with self._lock:
            gate = self._gates.get(step)
            worker = self._by_thread.get(threading.get_ident())
        if gate is None:
            return
        if worker is not None:
            worker.gate = gate
        try:
            gate.pass_through()
        finally:
            if worker is not None:
                worker.gate = None

    def release_all(self):
        with self._lock:
            gates, self._gates = list(self._gates.values()), {}
        for gate in gates:
            gate.release.set()

    def expired(self):
        """Whether a thread gave up at a gate that the test never released."""
        with self._lock:
            return any(gate.expired for gate in self._held)

    def as_worker(self, name, target, process, **where):
        """``target``, known as a thread of ``process`` from the moment it is called."""

        @functools.wraps(target)
        def work(*args, **kwargs):
            self._work(self._new_worker(name, process, **where), target, *args, **kwargs)

        return work

    def spawn(self, name, target, process, *args, **where):
        """Start ``target`` on a thread of ``process`` that is known before it runs."""
        worker = self._new_worker(name, process, **where)
        threading.Thread(target=self._work, args=(worker, target, *args), name=name, daemon=True).start()

    def workers(self, process=None, name=None):
        with self._lock:
            workers = list(self._workers)
        return [w for w in workers if process in (None, w.process) and name in (None, w.name)]

    def run_pass(self, loop):
        """Run one pass of a parked loop; a loop that has ended, or whose pass is held at a step, is left alone."""
        worker = loop.worker
        if not worker.parked or loop.ended():
            return
        ends_at = loop.permit()
        wait_for(
            lambda: loop.passes >= ends_at or worker.done or worker.held(),
            message=f"a pass of the {worker.name} loop neither ended nor reached a held step",
        )

    def rest(self, deadline):
        """Wait until no thread does anything more by itself."""
        spins = {worker: worker.spins for worker in self.workers()}
        wait_for(
            lambda: all(worker.at_rest(spins.get(worker, 0)) for worker in self.workers()),
            timeout=deadline - _monotonic(),
            message="the server did not come to rest",
        )

    def _new_worker(self, name, process, **where):
        worker = _Worker(name, process, **where)
        if worker.loop is not None:
            worker.loop.worker = worker
        with self._lock:
            self._workers.append(worker)
        return worker

    def _work(self, worker, target, *args, **kwargs):
        """Run ``target`` as ``worker``; what ends it is kept, since a server thread fails without a caller."""
        ident = threading.get_ident()
        with self._lock:
            caller = self._by_thread.get(ident)
            self._by_thread[ident] = worker
        try:
            target(*args, **kwargs)
        except BaseException as error:
            worker.error = error
        finally:
            worker.done = True
            with self._lock:
                if caller is None:
                    del self._by_thread[ident]
                else:
                    self._by_thread[ident] = caller

    def _spin(self, seconds):
        with self._lock:
            worker = self._by_thread.get(threading.get_ident())
        if worker is not None:
            worker.spins += 1
        self._clock.sleep(seconds)


class _ServerJob(FakeSJHandle):
    """A server job of one server process; ``observed`` is set when that process has handled its exit."""

    def __init__(self, timeline, job_id, process):
        super().__init__(timeline, job_id)
        self.observed = threading.Event()
        self._process = process

    def terminate(self):
        self._process.require_alive()
        super().terminate()


class _AdminServer:
    """The admin server of one server process: the connected sites, reached through the transport."""

    timeout = 10.0

    def __init__(self, process, transport):
        self.sai = process.engine
        self.process = process
        self._transport = transport
        self._sites = {}

    def client_heartbeat(self, token, name, fqcn):
        self._sites[token] = name

    def client_dead(self, token):
        self._sites.pop(token, None)

    def send_requests(self, requests, fl_ctx, timeout_secs=2.0, optional=False):
        self.process.require_alive()
        connected = {token: self._sites[token] for token in requests if token in self._sites}
        replies = self._transport.to_sites({site: requests[token] for token, site in connected.items()})
        self.process.require_alive()
        if timeout_secs <= 0.0:
            return []
        return [ClientReply(token, site, requests[token], replies[site]) for token, site in connected.items()]

    def deploy_to_sites(self, job, sites, fl_ctx, error=None):
        """The ``deploy`` step of a job's start: no app is unpacked on the server, the client sites are asked.

        As ``job_admission.deploy_job``, it leaves a run folder with the job
        credentials and the deploy detail on the context, and returns the
        sites that deployed, the error text of each site that did not, and
        every registered client that was asked, also one that did not deploy.
        ``error`` is raised once the requests are sent, as a server app that
        cannot be deployed.
        """
        self.process.at("deploy")
        asked = [site for site in sites if site != SiteType.SERVER]
        clients, unregistered = self.sai.validate_targets(asked)
        run_dir = self.process.workspace.get_run_dir(job.job_id)
        os.makedirs(run_dir, exist_ok=True)
        write_job_cert(run_dir, b"cert", b"key")
        requests = {}
        for client in clients:
            requests[client.token] = Message(topic=TrainingTopic.DEPLOY, body=b"")
            requests[client.token].set_header(RequestHeader.JOB_ID, job.job_id)
        replies = self.send_requests(requests, fl_ctx, timeout_secs=self.timeout)
        if error is not None:
            fl_ctx.set_prop(FLContextKey.JOB_DEPLOY_DETAIL, [f"server: {error}"])
            raise error
        failed = dict.fromkeys(unregistered, "not registered")
        for reply in replies:
            if reply.reply is None:
                failed[reply.client_name] = "no reply (deployment timeout)"
            elif reply.reply.get_header(MsgHeader.RETURN_CODE) != AdminReturnCode.OK:
                failed[reply.client_name] = reply.reply.body
        fl_ctx.set_prop(FLContextKey.JOB_DEPLOY_DETAIL, [f"{site}: {failed.get(site, 'OK')}" for site in asked])
        ok = frozenset(site for site in asked if site not in failed)
        return ok, failed, list(clients)


class _JobStore:
    """The job manager as one server process reaches it.

    A write of ``RUNNING`` passes the ``commit`` step and a write of a terminal
    status the ``publish`` step; a process that is gone reaches nothing.
    """

    def __init__(self, store, process):
        self._store = store
        self._process = process

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        attribute = getattr(self._store, name)
        if not callable(attribute):
            return attribute

        @functools.wraps(attribute)
        def operation(*args, **kwargs):
            self._process.require_alive()
            return attribute(*args, **kwargs)

        return operation

    def transition_status(self, jid, expected, new, fl_ctx, extra_meta=None):
        self._reach_step_of(new)
        return self._store.transition_status(jid, expected, new, fl_ctx, extra_meta=extra_meta)

    def archive_empty_workspace(self, jid, fl_ctx):
        """The ``archive`` step of the job's end: stores an empty workspace archive of the job."""
        self._process.at("archive")
        self.save_workspace(jid, b"", fl_ctx)
        self.update_meta(jid, archive_meta(ArchiveState.STORED), fl_ctx)
        return ArchiveState.STORED

    def _reach_step_of(self, status):
        self._process.require_alive()
        if status == RunStatus.RUNNING:
            self._process.at("commit")
        elif is_terminal_job_status(status):
            self._process.at("publish")
        self._process.require_alive()


def _deploy_job(job, sites, fl_ctx, **_):
    """In place of ``job_admission.deploy_job``, as job admission calls it with the engine of its process."""
    return fl_ctx.get_engine().server.admin_server.deploy_to_sites(job, sites, fl_ctx)


def _launch_server_job(job, fl_ctx):
    """In place of ``job_admission.launch_server_job``, as job admission calls it with the engine of its process."""
    return fl_ctx.get_engine().server.admin_server.process.launch_server_job(job)


def _archive_workspace(job_manager, workspace, job_id, client_names, fl_ctx):
    """In place of ``job_archive.archive_workspace``, as the job runner calls it with the job store of its process."""
    return job_manager.archive_empty_workspace(job_id, fl_ctx)


def _fail_instead_of_exit(code):
    raise AssertionError(f"the server process was ended with exit code {code}")


class _JobEvents(FLComponent):
    """Logs the job events of one server process to the timeline as ``event:<type>`` with the ``job_id``."""

    TYPES = (EventType.JOB_STARTED, EventType.JOB_COMPLETED, EventType.JOB_ABORTED, EventType.JOB_CANCELLED)

    def __init__(self, timeline, process):
        super().__init__()
        self._timeline = timeline
        self._process = process

    def handle_event(self, event_type, fl_ctx):
        if event_type in self.TYPES and self._process.alive:
            self._timeline.add(f"{JOB_EVENT}{event_type}", job_id=get_event_job_id(fl_ctx))


class _ServerProcess:
    """One life of the server parent on the scenario's workspace, wired as ``ServerDeployer`` wires it.

    Real: ``FederatedServer``, ``ServerEngine``, ``ClientManager``, ``RunManager``,
    ``JobRunner`` with its admission and registry, and ``DefaultJobScheduler``.
    Replaced: the cell and the admin server (``FakeTransport``), the app
    deployment, the server job launch (``FakeSJHandle``) and the workspace
    archive. The job admission, finalizer and close threads of the runner run
    their real loops; each waits for the test where it would wait for work.
    """

    PROJECT = "project"
    _LOOPS = {"job-admission": "admission", "job-finalizer": "finalizer", "job-close": "close"}

    def __init__(self, workspace_root, store, transport, timeline, threads, clock, max_jobs):
        self._transport = transport
        self._timeline = timeline
        self._threads = threads
        self.alive = True
        self.server_jobs = {}
        self.args = SimpleNamespace(workspace=workspace_root, set=[], config_folder="config")
        self.server = FederatedServer(
            project_name=self.PROJECT,
            min_num_clients=1,
            max_num_clients=100,
            args=self.args,
            shutdown_period=0.0,
        )
        self.engine = self.server.engine
        self.server.set_admin_server(_AdminServer(self, transport))
        self.jobs = _JobStore(store, self)
        self.scheduler = DefaultJobScheduler(max_jobs=max_jobs)
        self.runner = JobRunner(workspace_root, clock=clock.monotonic, wall=clock.time)
        self.workspace = Workspace(workspace_root, SiteType.SERVER, self.args.config_folder)
        run_manager = RunManager(
            server_name=SiteType.SERVER,
            engine=self.engine,
            job_id="",
            workspace=self.workspace,
            components={SystemComponents.JOB_MANAGER: self.jobs, SystemComponents.JOB_SCHEDULER: self.scheduler},
            handlers=[self.scheduler, _JobEvents(timeline, self)],
        )
        self.engine.set_run_manager(run_manager)
        self.engine.set_job_runner(self.runner, self.jobs)
        run_manager.add_handler(self.runner)
        run_manager.add_component(SystemComponents.JOB_RUNNER, self.runner)

        self.loops = {name: _Loop(self._ended) for name in self._LOOPS.values()}
        self.admission = self.loops["admission"]
        self.server._stop_event = _SweepStop()
        self.sweep = self.server._stop_event.loop
        runner, engine, registry = self.runner, self.engine, self.runner.registry
        runner._spawn = self._spawn
        runner.admission._wake = _AdmissionWake(self.admission, self)
        registry.wait_due = self._waiting(self.loops["finalizer"], registry.due)
        registry.next_to_close = self._waiting(self.loops["close"], registry.closable)
        engine.send_command_to_child_runner_process = self._command_server_job
        self.server.fl_shutdown = threads.as_worker("server-stop", self._stop_server(self.server.fl_shutdown), self)
        engine.shutdown_server = self._starting("server-stop", engine.shutdown_server)
        engine.restart_server = self._starting("server-stop", engine.restart_server)

    def start(self):
        with self.engine.new_context() as fl_ctx:
            fl_ctx.set_prop(ReservedKey.RUN_ABORT_SIGNAL, Signal(), private=True, sticky=True)
            fl_ctx.set_prop(FLContextKey.WORKSPACE_OBJECT, self.workspace, private=True)
            fl_ctx.set_prop(FLContextKey.ARGS, self.args, private=True, sticky=True)
            fl_ctx.set_prop(FLContextKey.SITE_OBJ, self.server, private=True, sticky=True)
            self.runner.reconcile_at_boot(fl_ctx)
            self.engine.fire_event(EventType.SYSTEM_BOOTSTRAP, fl_ctx)
            self.runner.start(fl_ctx)
            self._threads.spawn("sweep", self.server.client_cleanup, self, loop=self.sweep)
            self.server.status = ServerStatus.STARTED
            self.engine.fire_event(EventType.SYSTEM_START, fl_ctx)
        wait_for(
            lambda: all(loop.passes for loop in (*self.loops.values(), self.sweep)),
            message="the admission, finalizer, close and sweep loops did not start",
        )

    def end(self):
        """The process is gone: its threads end without reaching the store, a site or a server job again."""
        self.alive = False
        release_workspace(self.runner)
        self.server._stop_event.set()
        for loop in self.loops.values():
            loop.wake()
        for server_job in self.server_jobs.values():
            server_job.exit(JobReturnCode.ABORTED)

    def require_alive(self):
        if not self.alive:
            raise _ProcessGone()

    def at(self, step):
        self._threads.at(step)
        self.require_alive()

    def launch_server_job(self, job):
        """The ``launch_sj`` step of a job's start: a fake server job; returns (handle, launch generation)."""
        self.at("launch_sj")
        server_job = _ServerJob(self._timeline, job.job_id, self)
        self.server_jobs[job.job_id] = server_job
        return server_job, f"launch-{len(self.server_jobs)}"

    def _ended(self):
        return not self.alive

    def _spawn(self, name, target, *args):
        """In place of ``JobRunner._spawn``: every thread of the runner is one that the harness knows."""
        if name in self._LOOPS:
            loop_name = self._LOOPS[name]
            self._threads.spawn(loop_name, target, self, *args, loop=self.loops[loop_name])
        elif name.startswith("sj-watch-"):
            self._threads.spawn("sj-watch", self._observing(target), self, *args, handle=args[1])
        else:
            self._threads.spawn("sj-terminate", target, self, *args)

    @staticmethod
    def _observing(watch):
        def watch_and_tell(job_id, server_job):
            try:
                watch(job_id, server_job)
            finally:
                server_job.observed.set()

        return watch_and_tell

    def _waiting(self, loop, poll):
        """In place of a wait of the registry for work: ``poll`` once per pass, until it finds some."""

        def wait():
            while True:
                self.require_alive()
                work = poll()
                if work:
                    return work
                loop.park(loop.worker)

        return wait

    def _starting(self, name, start):
        """``start``, which starts a ``name`` thread unless it returns an error, returning once that thread is known."""

        @functools.wraps(start)
        def start_and_meet(*args, **kwargs):
            known = len(self._threads.workers(self, name))
            error = start(*args, **kwargs)
            if not error:
                wait_for(
                    lambda: len(self._threads.workers(self, name)) > known,
                    message=f"the {name} thread did not start",
                )
            return error

        return start_and_meet

    def _stop_server(self, fl_shutdown):
        def stop():
            self.at("server_stop")
            fl_shutdown()

        return stop

    def _command_server_job(self, job_id, command_name, command_data, timeout=5.0, optional=False):
        """In place of ``ServerEngine.send_command_to_child_runner_process``; the server job answers nothing."""
        self.require_alive()
        self._transport.to_server_job(job_id, command_name, **_command_detail(command_data))


class SPScenario:
    """A server parent that a test drives through its real admin handlers and cell callbacks.

    The stimuli call what the admin server, a client site or a server job
    process calls; the boundaries behind the server are fakes. Nothing runs
    unless the test asks for it: ``admit`` lets job admission look for jobs
    to admit, ``sweep`` runs one pass of the client sweep, ``settle`` lets the
    server finish what it can finish without a new stimulus, and policy time
    moves only by ``clock.advance``. A step named to ``hold`` blocks the server thread that
    reaches it until the returned gate is released. ``timeline`` logs, in
    order, the store writes, the requests to sites and server jobs, the job
    events and the server job exits.
    """

    STEPS = {
        "scan": "scan",
        "check": f"cp:{TrainingTopic.CHECK_RESOURCE}",
        "deploy": "deploy",
        "launch_sj": "launch_sj",
        "start_clients": f"cp:{TrainingTopic.START_JOB}",
        "commit": "commit",
        "archive": "archive",
        "publish": "publish",
        "server_stop": "server_stop",
    }
    REFUSABLE = {
        "check": TrainingTopic.CHECK_RESOURCE,
        "deploy": TrainingTopic.DEPLOY,
        "start_clients": TrainingTopic.START_JOB,
    }
    THREADS = ("admission", "finalizer", "close", "sweep")

    # What a job process that ended in the given way says about why.
    _SJ_REASONS = {
        COMPLETED: EndReason.WORKFLOWS_DONE,
        ABORTED: EndReason.STOP_REQUESTED,
        EXECUTION_EXCEPTION: EndReason.RUNNER_FAILED,
    }
    _CJ_REASONS = {
        COMPLETED: ClientEndReason.RUN_ENDED,
        ABORTED: ClientEndReason.STOP_REQUESTED,
        EXECUTION_EXCEPTION: ClientEndReason.RUNNER_FAILED,
    }
    _EXIT_CODES = {COMPLETED: 0, ABORTED: JobReturnCode.ABORTED, EXECUTION_EXCEPTION: ProcessExitCode.EXCEPTION}

    def __init__(self, tmp_path, monkeypatch, sites=("site-1", "site-2"), min_sites=1, required=(), max_jobs=10):
        self.sites = tuple(sites)
        self.min_sites = min_sites
        self.required = tuple(required)
        self.clock = HarnessClock()
        self.timeline = Timeline()
        self._threads = _Threads(self.clock, monkeypatch)
        self._transport = FakeTransport(self.timeline, hold=self._threads.at)
        monkeypatch.delenv("NVFL_JOB_STORE_ROOT", raising=False)
        self._store = StoreProbe(tmp_path / "store", self.timeline)
        self._hold_scans()
        self._workspace_root = os.fspath(tmp_path / "workspace")
        for folder in ("startup", "local"):
            os.makedirs(os.path.join(self._workspace_root, folder))
        self._max_jobs = max_jobs
        self._tokens = {}
        # The audit service belongs to the test process, not to the server that a scenario stops.
        monkeypatch.setattr(server_engine_module, "security_close", lambda: None)
        # Nor does the test process end, or keep a marker, when a server gives up on a shutdown.
        monkeypatch.setattr(cc_manager_module, "os", SimpleNamespace(**{**vars(os), "_exit": _fail_instead_of_exit}))
        monkeypatch.setattr(CCManager, "_mark_server_shutdown", staticmethod(lambda engine: None))
        monkeypatch.setattr(job_admission_module, "deploy_job", _deploy_job)
        monkeypatch.setattr(job_admission_module, "launch_server_job", _launch_server_job)
        monkeypatch.setattr(job_runner_module, "archive_workspace", _archive_workspace)
        self._server = self._new_server()
        try:
            self._server.start()
            for site in self.sites:
                self.reregister(site)
        except BaseException:
            self.close()
            raise

    @property
    def client_end_grace(self):
        """Policy time after which the server no longer waits for a report of a client site."""
        return LifecycleConfig().client_end_grace

    # stimuli

    def submit(self, name="job", **meta):
        """Store a new job for the scenario's sites; returns its id."""
        job_id = str(uuid.uuid4())
        self._store.create(
            {
                _JOB_ID: job_id,
                JobMetaKey.JOB_NAME.value: name,
                JobMetaKey.JOB_FOLDER_NAME.value: name,
                JobMetaKey.DEPLOY_MAP.value: {"app": [SiteType.SERVER, *self.sites]},
                JobMetaKey.MIN_CLIENTS.value: self.min_sites,
                JobMetaKey.MANDATORY_CLIENTS.value: list(self.required),
                JobMetaKey.RESOURCE_SPEC.value: {},
                **meta,
            },
            b"",
            FLContext(),
        )
        return job_id

    def hold(self, step):
        """Block the server thread that reaches ``step`` until the returned gate is released.

        The admission of a job reaches ``scan``, ``check``, ``deploy``,
        ``launch_sj``, ``start_clients`` and ``commit`` in that order, the end
        of a job ``archive`` and ``publish``, and an accepted shutdown or
        restart ``server_stop`` before the server stops its jobs.
        """
        return self._threads.hold(self.STEPS[step])

    def refuse(self, site, step, text="refused"):
        """Make ``site`` refuse the request of the step ``check``, ``deploy`` or ``start_clients``."""
        self._transport.refuse(f"cp:{self.REFUSABLE[step]}", site, text)

    def admit(self):
        """Let job admission admit the jobs it can; returns when it waits for more work or is held at a step."""
        admission = self._server.admission
        if not admission.worker.done and not admission.worker.parked:
            raise AssertionError("the previous admission pass has not ended")
        self._threads.run_pass(admission)

    def abort(self, job_id):
        """Reply meta of the admin command ``abort_job``."""
        return self._job_command("abort_job", job_id)

    def delete(self, job_id):
        """Reply meta of the admin command ``delete_job``."""
        return self._job_command("delete_job", job_id)

    def shutdown(self, target="all"):
        """Reply meta of the admin command ``shutdown``."""
        return self._system_command("shutdown", target)

    def restart(self, target="server"):
        """Reply meta of the admin command ``restart``."""
        return self._system_command("restart", target)

    def cc_shutdown(self, reason="test"):
        """The system shutdown of a failed confidential computing validation."""
        manager = CCManager([], [], cc_enabled_sites=list(self.sites))
        manager.site_name = SiteType.SERVER
        with self._admin_command(), self._server.engine.new_context() as fl_ctx:
            manager._shutdown_system(reason, fl_ctx)

    def sj_report(self, job_id, outcome):
        """The server job reports how it ended; returns the reply of the parent listener."""
        fqcn = FQCN.join([FQCN.ROOT_SERVER, job_id])
        request = new_cell_message(
            {
                CellMessageHeaderKeys.JOB_ID: job_id,
                MessageHeaderKey.TOPIC: ServerCommandNames.UPDATE_RUN_STATUS,
                MessageHeaderKey.ORIGIN: fqcn,
            },
            {"outcome": outcome, "reason": self._SJ_REASONS[outcome], "detail": "", "time": self.clock.time()},
        )
        request.set_prop(MessagePropKey.ENDPOINT, Endpoint(fqcn))
        return self._server.server._listen_command(request)

    def sj_exit(self, job_id, code):
        """The server job process exits; returns when the server has observed the exit."""
        server_job = self._server.server_jobs[job_id]
        server_job.exit(code)
        if not server_job.observed.wait(WAIT_TIMEOUT):
            raise AssertionError(f"the exit of server job {job_id} was not observed")

    def client_outcome(self, site, job_id, outcome, reason="", report=None):
        """The site reports how its client job ended; returns the reply of the outcome handler."""
        unsafe = reason == UNSAFE_JOB
        payload = {
            JobOutcomeMsgKey.JOB_ID: job_id,
            JobOutcomeMsgKey.OUTCOME: outcome,
            JobOutcomeMsgKey.REASON: ClientEndReason.UNSAFE_JOB if unsafe else self._CJ_REASONS[outcome],
            JobOutcomeMsgKey.DETAIL: "" if unsafe else reason,
            JobOutcomeMsgKey.FINAL: True,
            JobOutcomeMsgKey.CODE: ProcessExitCode.UNSAFE_COMPONENT if unsafe else self._EXIT_CODES[outcome],
        }
        if report is not None:
            payload[JobOutcomeMsgKey.RESOURCE_REPORT] = report
        return self._server.server.process_job_outcome(self._site_request(site, payload))

    def heartbeat(self, site, job_ids):
        """The site's heartbeat with the jobs it runs; returns the jobs the server tells it to abort."""
        reply = self._server.server.client_heartbeat(
            self._site_request(site, Shareable(), **{CellMessageHeaderKeys.JOB_IDS: list(job_ids)})
        )
        return list(reply.get_header(CellMessageHeaderKeys.ABORT_JOBS) or ())

    def reregister(self, site):
        """The site registers, as a client parent does when it starts; it holds a new session afterwards."""
        reply = self._server.server.register_client(
            self._site_request(
                site,
                Shareable(),
                **{CellMessageHeaderKeys.CLIENT_TYPE: ClientType.REGULAR, CellMessageHeaderKeys.CLIENT_IP: "127.0.0.1"},
            )
        )
        self._tokens[site] = reply.payload[CellMessageHeaderKeys.TOKEN]

    def logout(self, site):
        """The site quits."""
        self._server.server.quit_client(self._site_request(site, Shareable()))

    def disable(self, site):
        """The admin command ``disable_client``, as the engine applies it."""
        with self._admin_command():
            self._server.engine.disable_clients([site])

    def remove(self, site):
        """The admin command ``remove_client``, as the engine applies it."""
        with self._admin_command():
            self._server.engine.remove_clients([self._tokens[site]])

    def sweep(self):
        """Run one pass of the client sweep on its thread; returns when the pass has ended or is held at a step."""
        self._threads.run_pass(self._server.sweep)

    def settle(self):
        """Let the server finish what it can without a new stimulus.

        Runs passes of the finalizer and of the close worker until one
        changes nothing, and returns with every server thread waiting for a
        pass, a gate, a server job or time.
        """
        deadline = _monotonic() + WAIT_TIMEOUT
        seen = None
        while True:
            self._threads.rest(deadline)
            for name in ("finalizer", "close"):
                self._threads.run_pass(self._server.loops[name])
            self._threads.rest(deadline)
            progress = self._progress()
            if progress == seen:
                return
            if _monotonic() > deadline:
                raise AssertionError("the server kept changing state and did not settle")
            seen = progress

    def reboot(self):
        """End the server process and start a new one on the same job store and workspace.

        Everything held is released and nothing the old process had in memory
        survives; the sites keep their sessions. Returns when the new process
        has done what it does by itself with the jobs that the old one left.
        """
        self._end_server()
        self._server = self._new_server()
        self._server.start()
        self.settle()

    def close(self):
        """End the server process; fails when one of its threads could not be ended."""
        self._end_server()

    # observations

    def status(self, job_id):
        """The stored status of the job; None when the job is not stored."""
        meta = self._store.meta(job_id)
        return None if meta is None else meta.get(_STATUS)

    def history(self, job_id):
        """Every status ever stored for the job, in order."""
        return self._store.history(job_id)

    def tracked(self):
        """Ids of the jobs the server holds anything about in memory."""
        return {view.job_id for view in self._server.runner.registry.views()}

    def sent(self, kind=None):
        """Every request sent to a site (``cp:<topic>``) or a server job (``sj:<command>``), in order."""
        return self._transport.sent(kind)

    def events(self, job_id):
        """The job events fired for the job, in order."""
        return [kind[len(JOB_EVENT) :] for kind in self.timeline.kinds(job_id=job_id) if kind.startswith(JOB_EVENT)]

    def thread_alive(self, name):
        """Whether the server thread ``admission``, ``finalizer``, ``close`` or ``sweep`` still runs."""
        if name not in self.THREADS:
            raise ValueError(f"no server thread {name}")
        return any(not worker.done for worker in self._threads.workers(self._server, name))

    def sj_liveness(self, job_id):
        """What the server job learns about each participant with its next probe: ``ok``, ``suspect`` or ``lost``.

        Until the start of the job is committed every participant shows as ``ok``. The server job of a job
        that the server does not track, or that has its end cause, learns nothing any more: asking fails.
        """
        return {site: entry[RosterKey.STATE] for site, entry in _probed_roster(self._server.runner, job_id).items()}

    def stop_targets(self, job_id):
        """The sites that were told to stop their client job of the job."""
        return {told["site"] for told in self.sent(f"cp:{TrainingTopic.ABORT}") if told["job_id"] == job_id}

    # the server process

    def _new_server(self):
        return _ServerProcess(
            self._workspace_root, self._store, self._transport, self.timeline, self._threads, self.clock, self._max_jobs
        )

    def _hold_scans(self):
        storage = self._store.storage
        list_objects = storage.list_objects

        def list_then_hold(path, without_tag=None):
            listed = list_objects(path, without_tag=without_tag)
            self._threads.at("scan")
            return listed

        storage.list_objects = list_then_hold

    def _progress(self):
        running = sum(not worker.done for worker in self._threads.workers())
        jobs = frozenset((view.job_id, view.phase, view.sj_live) for view in self._server.runner.registry.views())
        return len(self.timeline.kinds()), jobs, running

    def _end_server(self):
        server = self._server
        server.end()
        self._threads.release_all()
        workers = self._threads.workers(server)
        wait_for(
            lambda: all(worker.done for worker in workers),
            message=f"server threads did not end: {[worker.name for worker in workers if not worker.done]}",
        )
        server.engine.close()
        for worker in workers:
            if isinstance(worker.error, AssertionError):
                raise worker.error
        if self._threads.expired():
            # The server keeps going after a step that failed, also when the step failed at a gate.
            raise AssertionError("a server thread was held at a step that the test never released")

    # requests of a site and admin commands

    def _site_request(self, site, payload, **headers):
        return new_cell_message(
            {
                CellMessageHeaderKeys.CLIENT_NAME: site,
                CellMessageHeaderKeys.PROJECT_NAME: _ServerProcess.PROJECT,
                CellMessageHeaderKeys.TOKEN: self._tokens.get(site),
                MessageHeaderKey.ORIGIN: site,
                **headers,
            },
            payload,
        )

    def _job_command(self, name, job_id):
        module, args = JobCommandModule(), [name, job_id]
        with self._admin_command() as conn:
            if module.authorize_job_id(conn, args) != PreAuthzReturnCode.ERROR:
                getattr(module, name)(conn, args)
        return dict(conn.buffer.meta)

    def _system_command(self, name, target):
        module, args = TrainingCommandModule(), [name, target]
        with self._admin_command() as conn:
            if module.authorize_server_operation(conn, args) != PreAuthzReturnCode.ERROR:
                getattr(module, name)(conn, args)
        return dict(conn.buffer.meta)

    @contextmanager
    def _admin_command(self):
        """A connection to the server in an audit context of its own, as the command register gives each command."""
        server = self._server
        with audit_context(AdminContext()):
            yield Connection(app_ctx=server.engine, props={ConnProps.ADMIN_SERVER: server.server.admin_server})


class _TrafficCell:
    """The parent cell as the end of a job reads it: the message traffic counted per peer."""

    def __init__(self):
        self.traffic = {}

    def get_fqcn(self):
        return FQCN.ROOT_SERVER

    def get_traffic_stats(self):
        return dict(self.traffic)

    def pop_traffic_stats(self, peer):
        return self.traffic.pop(peer, None)


class RunnerRig:
    """A job runner on the real server parts, driven by the test on its own thread.

    Real: ``JobRunner`` with its admission and registry, ``FederatedServer``,
    ``ServerEngine``, ``ClientManager``, ``RunManager``, ``DefaultJobScheduler``
    and the job store (``StoreProbe``). Replaced: the cell and the admin server
    (``FakeTransport``), the app deployment and the server job launch
    (``FakeSJHandle``). Every thread start of the runner is held by ``spawner``.

    Nothing runs unless the test asks for it: ``boot`` does what a server
    parent does at its start with the stored jobs, ``admit`` runs one admission
    pass, ``run_due`` the deadlines that have passed, ``run_close`` the close
    worker, ``sweep`` one pass of the client sweep, ``sj_exit`` and
    ``run_sj_threads`` the threads of a server job.
    Policy time moves only by ``clock.advance``. ``during`` names what the
    test does while a step of an admission pass is in flight.
    """

    runner_module = job_runner_module
    PROJECT = "project"
    # How far the wall clock of the runner is ahead of its deadline clock: a stored time is never a deadline reading.
    WALL_AHEAD = 5.0e8
    STEPS = {
        "check": f"cp:{TrainingTopic.CHECK_RESOURCE}",
        "deploy": "deploy",
        "launch_sj": "launch_sj",
        "start_clients": f"cp:{TrainingTopic.START_JOB}",
    }

    def __init__(self, tmp_path, monkeypatch, sites=("site-1", "site-2"), min_sites=1, required=(), max_jobs=10):
        self.sites = tuple(sites)
        self.min_sites = min_sites
        self.required = tuple(required)
        self.clock = HarnessClock()
        self.timeline = Timeline()
        self.transport = FakeTransport(self.timeline, hold=self._reach)
        monkeypatch.delenv("NVFL_JOB_STORE_ROOT", raising=False)
        self.store = StoreProbe(tmp_path / "store", self.timeline)
        self.events = RecordingEvents(self.timeline)
        self.spawner = Spawner()
        self.cell = _TrafficCell()
        self.server_jobs = {}
        self.deploy_settings = None
        self.deploy_error = None
        self.launch_error = None
        # The exit code of a server job process that has ended when its launch returns; None: it runs.
        self.sj_exit_at_launch = None
        # Whether the launch makes its handle known before it waits, as a launcher does that waits for its process.
        self.launch_publishes_handle = False
        self.sj_exits_on_terminate = True
        self._actions = {}
        self._tokens = {}
        self.runner = None

        workspace_root = os.fspath(tmp_path / "workspace")
        for folder in ("startup", "local"):
            # A rig on the folder of an earlier one is a server parent on the job store and workspace that it left.
            os.makedirs(os.path.join(workspace_root, folder), exist_ok=True)
        self.args = SimpleNamespace(workspace=workspace_root, set=[], config_folder="config")
        self.workspace = Workspace(workspace_root, SiteType.SERVER, self.args.config_folder)
        isolate_time(monkeypatch, self.runner_module).sleep = self.clock.sleep
        monkeypatch.setattr(job_admission_module, "deploy_job", self._deploy_job)
        monkeypatch.setattr(job_admission_module, "launch_server_job", self._launch_server_job)

        self.server = FederatedServer(
            project_name=self.PROJECT, min_num_clients=1, max_num_clients=100, args=self.args, shutdown_period=0.0
        )
        self.engine = self.server.engine
        try:
            self.server.set_admin_server(_AdminServer(self, self.transport))
            self.engine.cell = self.cell
            self.engine.send_command_to_child_runner_process = self._command_server_job
            self.scheduler = DefaultJobScheduler(max_jobs=max_jobs)
            self.runner = self.runner_module.JobRunner(workspace_root, clock=self.clock.monotonic, wall=self.wall)
            self.runner._spawn = self.spawner
            run_manager = RunManager(
                server_name=SiteType.SERVER,
                engine=self.engine,
                job_id="",
                workspace=self.workspace,
                components={SystemComponents.JOB_MANAGER: self.store, SystemComponents.JOB_SCHEDULER: self.scheduler},
                handlers=[self.scheduler, self.events],
            )
            self.engine.set_run_manager(run_manager)
            self.engine.set_job_runner(self.runner, self.store)
            run_manager.add_handler(self.runner)
            run_manager.add_component(SystemComponents.JOB_RUNNER, self.runner)
            fl_ctx = self.engine.new_context()
            fl_ctx.set_prop(ReservedKey.RUN_ABORT_SIGNAL, Signal(), private=True, sticky=True)
            fl_ctx.set_prop(FLContextKey.WORKSPACE_OBJECT, self.workspace, private=True)
            fl_ctx.set_prop(FLContextKey.ARGS, self.args, private=True, sticky=True)
            fl_ctx.set_prop(FLContextKey.SITE_OBJ, self.server, private=True, sticky=True)
            self.runner.start(fl_ctx)
            self.engine.fire_event(EventType.SYSTEM_START, fl_ctx)
            for site in self.sites:
                self.register(site)
        except BaseException:
            self.close()
            raise

    @property
    def registry(self):
        return self.runner.registry

    def wall(self):
        return self.clock.time() + self.WALL_AHEAD

    def close(self):
        if self.runner is not None:
            release_workspace(self.runner)
        self.engine.close()

    # stimuli

    def boot(self):
        """What a server parent does at its start with the jobs that an earlier one left in the job store."""
        with self.engine.new_context() as fl_ctx:
            self.runner.reconcile_at_boot(fl_ctx)

    def submit(self, **meta):
        """Store a new job for the rig's sites; returns its id."""
        job_id = str(uuid.uuid4())
        self.store.create(
            {
                _JOB_ID: job_id,
                JobMetaKey.JOB_NAME.value: "job",
                JobMetaKey.JOB_FOLDER_NAME.value: "job",
                JobMetaKey.DEPLOY_MAP.value: {"app": [SiteType.SERVER, *self.sites]},
                JobMetaKey.MIN_CLIENTS.value: self.min_sites,
                JobMetaKey.MANDATORY_CLIENTS.value: list(self.required),
                JobMetaKey.RESOURCE_SPEC.value: {},
                **meta,
            },
            b"",
            FLContext(),
        )
        return job_id

    def admit(self):
        """Run one admission pass on the calling thread; returns what the pass found."""
        return self.runner.admission._pass()

    def run_job(self, **meta):
        """Store a job and run the admission pass that takes it; returns its id."""
        job_id = self.submit(**meta)
        self.admit()
        return job_id

    def during(self, step, action):
        """Call ``action`` once, when an admission pass is next at ``step``: after its requests are sent, before a reply."""
        self._actions.setdefault(self.STEPS[step], []).append(action)

    def sj(self, job_id):
        """The handle of the job's server job process."""
        return self.server_jobs[job_id]

    def sj_exit(self, job_id, code):
        """The server job process exits and its watcher, if the runner started one, sees the exit."""
        self.sj(job_id).exit(code)
        self.spawner.run(f"sj-watch-{job_id}")

    def run_sj_threads(self):
        """Run the held terminate calls, then the watcher of each server job process that has exited."""
        self.spawner.run("sj-terminate-")
        for job_id, handle in self.server_jobs.items():
            if handle.poll() != JobReturnCode.UNKNOWN:
                self.spawner.run(f"sj-watch-{job_id}")

    def sj_hello(self, job_id, version=nvflare.__version__):
        """The server job process asks for the participants of its job; returns the runner's answer."""
        return self.runner.on_sj_hello(job_id, version)

    def sj_report(self, job_id, outcome=EndOutcome.COMPLETED, reason=EndReason.WORKFLOWS_DONE, detail=""):
        """The server job process reports how its run ended; returns (cell return code, reply payload)."""
        return self.runner.on_sj_report(job_id, outcome, reason, detail)

    def sj_probe(self, job_id, roster_version=None):
        return self.runner.on_sj_probe(job_id, roster_version)

    def site_states(self, job_id):
        """The participants that the server job learns to be suspected or lost with its next probe, with the reason.

        Until the start of the job is committed there are none: the server job is shown every participant as
        ok. The server job of a job that the server does not track, or that has its end cause, learns nothing
        any more: asking fails.
        """
        return {
            site: entry[RosterKey.REASON]
            for site, entry in _probed_roster(self.runner, job_id).items()
            if entry[RosterKey.STATE] != Liveness.OK
        }

    def client_report(
        self, site, job_id, reason=ClientEndReason.RUN_ENDED, detail="completed: ", final=True, report=None
    ):
        """The site reports that its client job ended; returns what became of the resource report."""
        return self.runner.on_client_report(job_id, site, reason, detail, final, report)

    def heartbeat(self, site, job_ids):
        """The site's heartbeat with the jobs it runs; returns the jobs it is told to abort."""
        self.runner.observe_site_heartbeat(site, set(job_ids))
        return self.runner.get_abort_jobs(site, job_ids)

    def stop(self, job_id, source=StopSource.ADMIN_ABORT, reason="aborted by admin"):
        with self.engine.new_context() as fl_ctx:
            return self.runner.request_stop(job_id, source, reason, fl_ctx)

    def stop_all(self, source=StopSource.SERVER_SHUTDOWN, reason="server shutdown"):
        with self.engine.new_context() as fl_ctx:
            return self.runner.stop_all(source, reason, fl_ctx)

    def run_due(self):
        return run_due(self.runner)

    def run_close(self):
        return run_close(self.runner)

    def register(self, site):
        """The site registers, as a client parent does when it starts; it holds a new session afterwards."""
        reply = self.server.register_client(
            self._site_request(
                site,
                **{CellMessageHeaderKeys.CLIENT_TYPE: ClientType.REGULAR, CellMessageHeaderKeys.CLIENT_IP: "127.0.0.1"},
            )
        )
        self._tokens[site] = reply.payload[CellMessageHeaderKeys.TOKEN]

    def token(self, site):
        """The token of the session that the site holds now."""
        return self._tokens[site]

    def logout(self, site):
        """The session of the site ends, as when the site quits: the site has none afterwards."""
        token = self._tokens.pop(site)
        self.server.client_manager.remove_client(token)
        self.server.admin_server.client_dead(token)

    def sweep(self):
        """Run one pass of the client sweep of the server on the calling thread."""
        stop_event, self.server._stop_event = self.server._stop_event, _OnePass()
        try:
            self.server.client_cleanup()
        finally:
            self.server._stop_event = stop_event

    # observations

    def view(self, job_id):
        return self.registry.view(job_id)

    def status(self, job_id):
        """The stored status of the job; None when the job is not stored."""
        meta = self.store.meta(job_id)
        return None if meta is None else meta.get(_STATUS)

    def meta(self, job_id):
        return self.store.meta(job_id)

    def history(self, job_id):
        return self.store.history(job_id)

    def sent(self, kind=None, **match):
        """Every request sent to a site (``cp:<topic>``) or a server job (``sj:<command>``), in order."""
        return [detail for detail in self.transport.sent(kind) if _has(detail, match)]

    def told(self, kind, job_id):
        """The sites that got a request of ``kind`` for the job, in order."""
        return [detail["site"] for detail in self.sent(kind, job_id=job_id)]

    def run_dir(self, job_id):
        return self.workspace.get_run_dir(job_id)

    # the server process, as its fakes reach the rig

    def require_alive(self):
        pass

    def at(self, step):
        self._reach(step)

    def _reach(self, step):
        for action in self._actions.pop(step, ()):
            action()

    def _deploy_job(self, job, sites, fl_ctx, **settings):
        """In place of ``job_admission.deploy_job``: the client sites are asked; returns (ok, failed, clients)."""
        self.deploy_settings = settings
        return self.server.admin_server.deploy_to_sites(job, sites, fl_ctx, error=self.deploy_error)

    def _launch_server_job(self, job, fl_ctx):
        """In place of ``job_admission.launch_server_job``: a fake server job; returns (handle, generation).

        The launch waits where the test acts during the ``launch_sj`` step. With ``launch_publishes_handle``
        the server job exists, and its handle is published, before that wait; otherwise it is created after it.
        """
        handle = None
        if self.launch_publishes_handle:
            handle = self._new_server_job(job.job_id)
            publish_job_handle(handle, fl_ctx)
        self._reach("launch_sj")
        if self.launch_error is not None:
            raise self.launch_error
        if handle is None:
            handle = self._new_server_job(job.job_id)
        if self.sj_exit_at_launch is not None:
            handle.exit(self.sj_exit_at_launch)
        return handle, f"launch-{len(self.server_jobs)}"

    def _new_server_job(self, job_id):
        handle = FakeSJHandle(self.timeline, job_id, exits_on_terminate=self.sj_exits_on_terminate)
        self.server_jobs[job_id] = handle
        return handle

    def _command_server_job(self, job_id, command_name, command_data, timeout=5.0, optional=False):
        """In place of ``ServerEngine.send_command_to_child_runner_process``; the server job answers nothing."""
        self.transport.to_server_job(job_id, command_name, timeout=timeout, **_command_detail(command_data))

    def _site_request(self, site, **headers):
        return new_cell_message(
            {
                CellMessageHeaderKeys.CLIENT_NAME: site,
                CellMessageHeaderKeys.PROJECT_NAME: self.PROJECT,
                CellMessageHeaderKeys.TOKEN: self._tokens.get(site),
                MessageHeaderKey.ORIGIN: site,
                **headers,
            },
            Shareable(),
        )
