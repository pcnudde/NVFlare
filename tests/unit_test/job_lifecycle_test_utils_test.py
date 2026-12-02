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

"""The job lifecycle fakes must behave as the tests built on them assume."""

import threading
import time
import uuid
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from nvflare.apis.fl_constant import FLContextKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.job_def import JobMetaKey, RunStatus, SubmitRecordKey, SubmitRecordState, is_valid_job_id
from nvflare.apis.job_def_manager_spec import JobDefManagerSpec
from nvflare.apis.job_launcher_spec import JobReturnCode, publish_job_handle
from nvflare.apis.storage import StorageException
from nvflare.app_common.storages import filesystem_storage
from tests.job_lifecycle_test_utils import FakeSJHandle, Gate, HarnessClock, StoreProbe, Timeline
from tests.timing_utils import WAIT_TIMEOUT, ThreadGroup, join_thread, wait_for

pytestmark = pytest.mark.timeout(10)

JOB_ID = JobMetaKey.JOB_ID.value
STATUS = JobMetaKey.STATUS.value
JOB_CLIENTS = JobMetaKey.JOB_CLIENTS.value

# Long enough for a caller that is not held to finish, short enough to keep the suite fast.
HELD_CHECK = 0.05


@pytest.fixture
def timeline():
    return Timeline()


@pytest.fixture
def store(tmp_path, timeline):
    return StoreProbe(tmp_path, timeline)


@contextmanager
def stale_meta_write(store, monkeypatch, job_id, meta):
    """Merge ``meta`` into the stored meta of the job on another thread that no manager lock serializes.

    That update is held between its read of the stored meta and its write
    while the block runs, and has finished when the block ends.
    """
    test_thread = threading.current_thread()
    held = Gate()
    write = filesystem_storage._write

    def write_unless_held(*args, **kwargs):
        if threading.current_thread() is not test_thread:
            held.pass_through()
        write(*args, **kwargs)

    monkeypatch.setattr(filesystem_storage, "_write", write_unless_held)
    with ThreadGroup(held.release) as workers:
        workers.start(store.storage.update_meta, store.job_uri(job_id), meta, False)
        assert held.entered.wait(WAIT_TIMEOUT)
        yield


def test_timeline_keeps_insertion_order_and_selects_entries_by_detail(timeline):
    timeline.add("store:RUNNING", job_id="a")
    timeline.add("sj_exit", job_id="a", code=0)
    timeline.add("sj_exit", job_id="b", code=1)

    assert timeline.kinds() == ["store:RUNNING", "sj_exit", "sj_exit"]
    assert timeline.kinds(job_id="a") == ["store:RUNNING", "sj_exit"]
    assert timeline.index("sj_exit") == 1
    assert timeline.index("sj_exit", job_id="b") == 2
    assert timeline.details("sj_exit") == [{"job_id": "a", "code": 0}, {"job_id": "b", "code": 1}]
    assert timeline.details("sj_exit", code=1) == [{"job_id": "b", "code": 1}]


@pytest.mark.parametrize(
    "kind, match",
    [("terminate", {}), ("sj_exit", {"job_id": "b"}), ("sj_exit", {"code": None})],
    ids=["other_kind", "other_detail_value", "detail_not_recorded"],
)
def test_timeline_index_fails_for_an_entry_that_was_not_added(timeline, kind, match):
    timeline.add("sj_exit", job_id="a")

    with pytest.raises(AssertionError, match=f"no {kind}"):
        timeline.index(kind, **match)


def test_timeline_assert_before_compares_the_first_matching_entries(timeline):
    for kind, job_id in (("sj_exit", "a"), ("terminate", "a"), ("terminate", "b"), ("sj_exit", "b")):
        timeline.add(kind, job_id=job_id)

    timeline.assert_before("sj_exit", "terminate")
    timeline.assert_before("sj_exit", "terminate", job_id="a")
    with pytest.raises(AssertionError, match="terminate is not before sj_exit"):
        timeline.assert_before("terminate", "sj_exit")
    with pytest.raises(AssertionError, match="sj_exit is not before terminate"):
        timeline.assert_before("sj_exit", "terminate", job_id="b")
    with pytest.raises(AssertionError, match="sj_exit is not before sj_exit"):
        timeline.assert_before("sj_exit", "sj_exit")
    with pytest.raises(AssertionError, match="no archive"):
        timeline.assert_before("sj_exit", "archive")


def test_timeline_keeps_every_entry_of_concurrent_writers_in_each_writers_order(timeline):
    writers, steps = 4, 200
    start = threading.Barrier(writers)

    def write(writer):
        start.wait(WAIT_TIMEOUT)
        for step in range(steps):
            timeline.add("step", writer=writer, step=step)

    with ThreadGroup() as workers:
        for writer in range(writers):
            workers.start(write, writer)

    assert len(timeline.kinds()) == writers * steps
    for writer in range(writers):
        assert [detail["step"] for detail in timeline.details("step", writer=writer)] == list(range(steps))


def test_gate_holds_its_caller_from_entry_until_release():
    gate = Gate()
    passed = threading.Event()

    def call_boundary():
        gate.pass_through()
        passed.set()

    with ThreadGroup(gate.release) as workers:
        workers.start(call_boundary)
        assert gate.entered.wait(WAIT_TIMEOUT)
        assert not passed.wait(HELD_CHECK)
        gate.release.set()
        assert passed.wait(WAIT_TIMEOUT)

    gate.pass_through()
    assert not gate.expired


def test_gate_fails_a_caller_that_is_never_released():
    gate = Gate(timeout=0.01)

    with pytest.raises(AssertionError, match="gate was not released"):
        gate.pass_through()

    assert gate.entered.is_set()
    assert gate.expired


def test_sj_handle_runs_until_its_first_exit_which_sets_the_return_code(timeline):
    handle = FakeSJHandle(timeline, "job-1")
    handle.wait_timeout = 0.01
    assert handle.poll() == JobReturnCode.UNKNOWN

    handle.exit(JobReturnCode.SUCCESS)
    handle.exit(JobReturnCode.EXECUTION_ERROR)

    handle.wait()
    assert handle.poll() == JobReturnCode.SUCCESS
    assert timeline.details("sj_exit") == [{"job_id": "job-1", "code": JobReturnCode.SUCCESS}]


def test_sj_handle_wait_blocks_until_the_exit(timeline):
    handle = FakeSJHandle(timeline, "job-1")
    waiting = threading.Event()
    returned = threading.Event()

    def watch():
        waiting.set()
        handle.wait()
        returned.set()

    with ThreadGroup() as workers:
        try:
            workers.start(watch)
            assert waiting.wait(WAIT_TIMEOUT)
            assert not returned.wait(HELD_CHECK)
            handle.exit(JobReturnCode.EXECUTION_ERROR)
            assert returned.wait(WAIT_TIMEOUT)
        finally:
            handle.exit(JobReturnCode.ABORTED)

    assert handle.poll() == JobReturnCode.EXECUTION_ERROR


def test_sj_handle_wait_fails_for_a_job_that_is_never_ended(timeline):
    handle = FakeSJHandle(timeline, "job-1")
    handle.wait_timeout = 0.01

    with pytest.raises(AssertionError, match="job-1 was never ended"):
        handle.wait()

    assert handle.poll() == JobReturnCode.UNKNOWN


def test_sj_handle_terminate_ends_the_job_as_aborted(timeline):
    handle = FakeSJHandle(timeline, "job-1")
    handle.wait_timeout = 0.01

    handle.terminate()

    handle.wait()
    assert handle.terminate_calls == 1
    assert handle.poll() == JobReturnCode.ABORTED
    assert timeline.kinds(job_id="job-1") == ["terminate", "sj_exit"]


def test_sj_handle_that_ignores_terminate_runs_until_it_exits(timeline):
    handle = FakeSJHandle(timeline, "job-1", exits_on_terminate=False)

    handle.terminate()
    handle.terminate()

    assert handle.terminate_calls == 2
    assert handle.poll() == JobReturnCode.UNKNOWN
    handle.exit(JobReturnCode.EXECUTION_ERROR)
    assert handle.poll() == JobReturnCode.EXECUTION_ERROR
    assert timeline.kinds() == ["terminate", "terminate", "sj_exit"]


def test_sj_handle_keeps_its_return_code_when_terminated_after_the_exit(timeline):
    handle = FakeSJHandle(timeline, "job-1")

    handle.exit(JobReturnCode.SUCCESS)
    handle.terminate()

    assert handle.terminate_calls == 1
    assert handle.poll() == JobReturnCode.SUCCESS
    assert timeline.kinds() == ["sj_exit", "terminate"]


def test_sj_handle_is_accepted_where_a_launcher_publishes_its_handle(timeline):
    handle = FakeSJHandle(timeline, "job-1")
    published = []
    fl_ctx = FLContext()
    fl_ctx.set_prop(FLContextKey.JOB_HANDLE_CALLBACK, published.append, private=True, sticky=False)

    publish_job_handle(handle, fl_ctx)

    assert published == [handle]


def test_store_probe_adds_a_job_in_the_given_status_that_the_real_manager_reads(store):
    fl_ctx = FLContext()
    start_time = "2026-01-01T00:00:00+00:00"

    queued = store.add()
    running = store.add(RunStatus.RUNNING, min_clients=2, start_time=start_time)

    assert is_valid_job_id(queued) and is_valid_job_id(running)
    job = store.get_job(running, fl_ctx)
    assert job.job_id == running
    assert job.min_sites == 2
    assert job.meta[STATUS] == RunStatus.RUNNING.value
    assert job.meta[JobMetaKey.START_TIME.value] == start_time
    assert [job.job_id for job in store.get_jobs_to_schedule(fl_ctx)] == [queued]
    assert [job.job_id for job in store.get_jobs_by_status(RunStatus.RUNNING, fl_ctx)] == [running]
    assert store.history(queued) == ["SUBMITTED"]
    assert store.history(running) == ["RUNNING"]


def test_store_probe_records_each_status_the_real_manager_stores(store, timeline):
    fl_ctx = FLContext()
    job_id = store.add()
    other = store.add()

    store.set_status(job_id, RunStatus.RUNNING, fl_ctx)
    store.set_status(job_id, RunStatus.FINISHED_COMPLETED, fl_ctx)

    assert store.history(job_id) == ["SUBMITTED", "RUNNING", "FINISHED:COMPLETED"]
    assert store.history(other) == ["SUBMITTED"]
    assert store.meta(job_id)[STATUS] == "FINISHED:COMPLETED"
    assert timeline.kinds(job_id=job_id) == [
        "store:SUBMITTED",
        "meta:start_time",
        "store:RUNNING",
        "meta:duration",
        "store:FINISHED:COMPLETED",
    ]


def test_store_probe_records_jobs_the_real_manager_creates_or_clones(store, timeline):
    fl_ctx = FLContext()
    created, cloned = str(uuid.uuid4()), str(uuid.uuid4())

    store.create({JOB_ID: created}, b"content", fl_ctx)
    store.clone(created, {JOB_ID: cloned}, fl_ctx)

    assert store.history(created) == ["SUBMITTED"]
    assert store.history(cloned) == ["SUBMITTED"]
    assert timeline.kinds() == ["store:SUBMITTED", "store:SUBMITTED"]
    assert store.storage.get_data(store.job_uri(cloned)) == b"content"


def test_store_probe_history_holds_only_changes_of_the_stored_status(store, timeline):
    fl_ctx = FLContext()
    job_id = store.add(RunStatus.RUNNING)
    uri = store.job_uri(job_id)

    store.update_meta(job_id, {JobMetaKey.JOB_DEPLOY_DETAIL.value: ["site-1: OK"]}, fl_ctx)
    store.storage.update_meta(uri, {**store.meta(job_id), JOB_CLIENTS: ["site-1"]}, True)

    assert store.history(job_id) == ["RUNNING"]
    assert timeline.kinds(job_id=job_id) == ["store:RUNNING", "meta:job_deploy_detail", "meta:job_clients"]

    store.storage.update_meta(uri, {**store.meta(job_id), STATUS: RunStatus.FINISHED_ABORTED}, True)

    assert store.history(job_id) == ["RUNNING", "FINISHED:ABORTED"]
    assert timeline.kinds(job_id=job_id)[-1] == "store:FINISHED:ABORTED"


def test_store_probe_history_follows_a_status_that_a_stale_meta_write_reverts(store, timeline, monkeypatch):
    job_id = store.add()

    with stale_meta_write(store, monkeypatch, job_id, {JOB_CLIENTS: ["site-1"]}):
        store.storage.update_meta(store.job_uri(job_id), {STATUS: RunStatus.RUNNING.value}, False)
        assert store.history(job_id) == ["SUBMITTED", "RUNNING"]

    assert store.meta(job_id)[STATUS] == "SUBMITTED"
    assert store.history(job_id) == ["SUBMITTED", "RUNNING", "SUBMITTED"]
    assert timeline.kinds(job_id=job_id) == ["store:SUBMITTED", "store:RUNNING", "meta:job_clients", "store:SUBMITTED"]


@pytest.mark.parametrize(
    "meta, logged",
    [({STATUS: RunStatus.RUNNING.value}, "store:RUNNING"), ({JOB_CLIENTS: ["site-1"]}, "meta:job_clients")],
    ids=["status", "other_key"],
)
def test_store_probe_logs_once_a_change_that_two_unserialized_writers_store(store, timeline, monkeypatch, meta, logged):
    job_id = store.add()

    with stale_meta_write(store, monkeypatch, job_id, meta):
        store.storage.update_meta(store.job_uri(job_id), meta, False)

    assert timeline.kinds(job_id=job_id) == ["store:SUBMITTED", logged]


def test_store_probe_logs_a_job_that_is_created_again_under_its_id_from_its_new_meta(store, timeline):
    fl_ctx = FLContext()
    job_id = str(uuid.uuid4())
    uri = store.job_uri(job_id)

    store.create({JOB_ID: job_id}, b"content", fl_ctx)
    store.storage.update_meta(uri, {STATUS: RunStatus.FINISHED_ABORTED.value}, False)
    store.delete(job_id, fl_ctx)
    store.create({JOB_ID: job_id}, b"content", fl_ctx)
    store.storage.update_meta(uri, {JOB_CLIENTS: ["site-1"]}, False)

    assert store.history(job_id) == ["SUBMITTED", "FINISHED:ABORTED", "SUBMITTED"]
    assert timeline.kinds(job_id=job_id) == [
        "store:SUBMITTED",
        "store:FINISHED:ABORTED",
        "store:deleted",
        "store:SUBMITTED",
        "meta:job_clients",
    ]


def test_store_probe_logs_data_writes_and_the_deletion_of_a_job(store, timeline):
    fl_ctx = FLContext()
    job_id = store.add(RunStatus.FINISHED_COMPLETED)

    store.save_workspace(job_id, b"workspace", fl_ctx)
    store.delete(job_id, fl_ctx)

    assert timeline.kinds(job_id=job_id) == ["store:FINISHED:COMPLETED", "data:workspace", "store:deleted"]
    assert store.meta(job_id) is None
    assert store.history(job_id) == ["FINISHED:COMPLETED"]


def test_store_probe_logs_job_writes_only(store, timeline):
    fl_ctx = FLContext()
    job_id = store.add()
    submitter = {"name": "admin", "org": "org", "role": "lead"}
    record = store.new_submit_record("study", submitter, "token", "content-hash", job_id=job_id)
    created = {**record, SubmitRecordKey.STATE.value: SubmitRecordState.CREATED.value}

    assert store.create_submit_record(record, fl_ctx)
    store.update_submit_record(created, fl_ctx)

    assert store.get_submit_record("study", submitter, "token", fl_ctx) == created
    assert timeline.kinds() == ["store:SUBMITTED"]


def test_store_probe_fail_next_fails_that_many_calls_before_they_reach_the_store(store):
    fl_ctx = FLContext()
    job_id = store.add()
    error = StorageException("store is down")

    store.fail_next("update_meta", error, times=2)

    for _ in range(2):
        with pytest.raises(StorageException) as raised:
            store.update_meta(job_id, {JOB_CLIENTS: ["site-1"]}, fl_ctx)
        assert raised.value is error
        assert store.get_job(job_id, fl_ctx).job_id == job_id
    assert JOB_CLIENTS not in store.meta(job_id)

    store.update_meta(job_id, {JOB_CLIENTS: ["site-1"]}, fl_ctx)
    assert store.meta(job_id)[JOB_CLIENTS] == ["site-1"]


def test_store_probe_gate_holds_an_operation_before_it_changes_the_store(store):
    fl_ctx = FLContext()
    job_id = store.add()
    gate = store.gate("update_meta")
    written = threading.Event()

    def write():
        store.update_meta(job_id, {JOB_CLIENTS: ["site-1"]}, fl_ctx)
        written.set()

    with ThreadGroup(gate.release) as workers:
        workers.start(write)
        assert gate.entered.wait(WAIT_TIMEOUT)
        assert not written.wait(HELD_CHECK)
        assert JOB_CLIENTS not in store.meta(job_id)
        assert store.get_job(job_id, fl_ctx).job_id == job_id
        gate.release.set()
        assert written.wait(WAIT_TIMEOUT)

    assert store.meta(job_id)[JOB_CLIENTS] == ["site-1"]


@pytest.mark.parametrize("name", ["no_such_operation", "uri_root", "_get_job_store"])
def test_store_probe_controls_only_operations_of_the_real_manager(store, name):
    with pytest.raises(AttributeError):
        store.fail_next(name, StorageException("unused"))
    with pytest.raises(AttributeError):
        store.gate(name)


def test_store_probe_has_the_api_of_the_real_manager_and_passes_its_type_check(store, tmp_path):
    assert isinstance(store, JobDefManagerSpec)
    assert store.uri_root == str(tmp_path / "jobs")
    assert not hasattr(store, "no_such_operation")


def test_store_probe_keeps_its_files_under_the_given_directory(tmp_path, monkeypatch):
    working_dir = tmp_path / "cwd"
    working_dir.mkdir()
    monkeypatch.chdir(working_dir)

    store = StoreProbe(tmp_path / "store", Timeline())
    job_id = store.add()

    assert (tmp_path / "store" / "jobs" / job_id / "meta").is_file()
    assert list(working_dir.iterdir()) == []


def test_harness_clock_sleep_is_recorded_without_waiting_or_moving_policy_time():
    clock = HarnessClock()
    started = time.monotonic()

    clock.sleep(30.0)
    clock.sleep(0.5)

    assert time.monotonic() - started < WAIT_TIMEOUT
    assert clock.sleeps == [30.0, 0.5]
    assert clock.monotonic() == clock.time() == 1000.0
    clock.advance(15.0)
    assert clock.monotonic() == clock.time() == 1015.0


def test_harness_clock_lets_a_poll_loop_spin_until_the_test_advances_time(monkeypatch):
    clock = HarnessClock()
    subject = SimpleNamespace(time=time)
    monkeypatch.setattr(subject, "time", clock)
    deadline = clock.monotonic() + 2.5
    stop = threading.Event()

    def poll_until_deadline():
        while subject.time.monotonic() < deadline and not stop.is_set():
            subject.time.sleep(1.0)

    with ThreadGroup(stop) as workers:
        poller = workers.start(poll_until_deadline)
        wait_for(lambda: len(clock.sleeps) >= 5 or not poller.is_alive(), message="poll loop made no progress")
        assert poller.is_alive()
        assert clock.monotonic() < deadline
        clock.advance(2.5)
        join_thread(poller)

    assert set(clock.sleeps) == {1.0}
