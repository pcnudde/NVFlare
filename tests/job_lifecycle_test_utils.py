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
import os
import pathlib
import threading
import time
import uuid
from contextlib import contextmanager
from enum import Enum

from nvflare.apis.fl_context import FLContext
from nvflare.apis.impl.job_def_manager import SimpleJobDefManager
from nvflare.apis.job_def import JobMetaKey, RunStatus
from nvflare.apis.job_launcher_spec import JobHandleSpec, JobReturnCode
from nvflare.apis.storage import DATA, StorageException
from nvflare.app_common.storages.filesystem_storage import FilesystemStorage
from tests.timing_utils import WAIT_TIMEOUT, ManualClock

# A test's shared time-module patch must not replace the harness clock's own yield.
_sleep = time.sleep
_ABSENT = object()
_JOB_ID = JobMetaKey.JOB_ID.value
_STATUS = JobMetaKey.STATUS.value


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

    def add(self, status=RunStatus.SUBMITTED, **meta):
        """Store a new job that is already in ``status``, with a uuid4 id; its history starts there."""
        job_id = str(uuid.uuid4())
        with self.storage.unrecorded():
            self._manager.create({_JOB_ID: job_id}, b"", self._fl_ctx)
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
