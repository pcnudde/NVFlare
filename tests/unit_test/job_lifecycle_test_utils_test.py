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

import io
import logging
import os
import threading
import time
import uuid
import zipfile
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import AdminCommandNames, FLContextKey, ReturnCode
from nvflare.apis.fl_context import FLContext
from nvflare.apis.job_def import JobMetaKey, RunStatus, SubmitRecordKey, SubmitRecordState, is_valid_job_id
from nvflare.apis.job_def_manager_spec import JobDefManagerSpec
from nvflare.apis.job_launcher_spec import JobReturnCode, publish_job_handle
from nvflare.apis.storage import StorageException
from nvflare.app_common.storages import filesystem_storage
from nvflare.fuel.hci.proto import MetaKey, MetaStatusValue
from nvflare.fuel.sec.admin_audit import AdminContext, audit_context, snapshot
from nvflare.private.admin_defs import Message, MsgHeader
from nvflare.private.admin_defs import ReturnCode as AdminReturnCode
from nvflare.private.defs import ClientEndReason, RequestHeader, TrainingTopic
from nvflare.private.fed.server.admin import check_client_replies
from nvflare.private.fed.server.fed_server import FederatedServer
from nvflare.private.fed.server.job_roster import RosterReason
from nvflare.private.fed.server.message_send import ClientReply
from nvflare.private.fed.utils.job_cert_utils import find_job_cert
from nvflare.private.scheduler_constants import ShareableHeader
from tests.job_lifecycle_test_utils import (
    COMPLETED,
    EXECUTION_EXCEPTION,
    WORKSPACE_STORED,
    FakeSJHandle,
    FakeTransport,
    Gate,
    HarnessClock,
    RecordingEvents,
    RunnerRig,
    Spawner,
    SPScenario,
    StoreProbe,
    Timeline,
    job_content,
    run_close,
    run_due,
)
from tests.timing_utils import WAIT_TIMEOUT, ThreadGroup, join_thread, wait_for

pytestmark = pytest.mark.timeout(10)

JOB_ID = JobMetaKey.JOB_ID.value
STATUS = JobMetaKey.STATUS.value
JOB_CLIENTS = JobMetaKey.JOB_CLIENTS.value
SITES = ("site-1", "site-2")
DEPLOY = f"cp:{TrainingTopic.DEPLOY}"
SJ_ABORT = f"sj:{AdminCommandNames.ABORT}"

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


def test_store_probe_adds_a_job_whose_content_the_real_manager_reads(store):
    fl_ctx = FLContext()
    content = job_content({"app/config/config_fed_server.json": "{}", "app/custom/trainer.py": "pass"}, folder="demo")

    job_id = store.add(RunStatus.RUNNING, content=content, **{JobMetaKey.JOB_FOLDER_NAME.value: "demo"})
    unreadable = store.add(RunStatus.RUNNING, **{JobMetaKey.JOB_FOLDER_NAME.value: "demo"})

    app = store.get_app(store.get_job(job_id, fl_ctx), "app", fl_ctx)
    with zipfile.ZipFile(io.BytesIO(app)) as archive:
        files = sorted(info.filename for info in archive.infolist() if not info.is_dir())
    assert files == ["config/config_fed_server.json", "custom/trainer.py"]
    # The default content is no job definition.
    with pytest.raises(Exception):
        store.get_app(store.get_job(unreadable, fl_ctx), "app", fl_ctx)


def test_store_probe_records_each_status_the_real_manager_stores(store, timeline):
    fl_ctx = FLContext()
    job_id = store.add()
    other = store.add()

    assert store.transition_status(job_id, RunStatus.SUBMITTED, RunStatus.RUNNING, fl_ctx)
    assert store.transition_status(job_id, RunStatus.RUNNING, RunStatus.FINISHED_COMPLETED, fl_ctx)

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


def site_requests(topic, sites=SITES):
    requests = {site: Message(topic=topic, body="") for site in sites}
    for request in requests.values():
        request.set_header(RequestHeader.JOB_ID, "job-1")
    return requests


def site_replies(transport, topic):
    replies = transport.to_sites(site_requests(topic))
    return [ClientReply(site, site, None, replies[site]) for site in SITES]


def test_transport_logs_every_request_in_order_with_its_target(timeline):
    transport = FakeTransport(timeline)

    transport.to_sites(site_requests(TrainingTopic.DEPLOY))
    transport.to_server_job("job-1", AdminCommandNames.ABORT, reason="test")

    assert transport.sent(DEPLOY) == [
        {"kind": DEPLOY, "site": "site-1", "job_id": "job-1"},
        {"kind": DEPLOY, "site": "site-2", "job_id": "job-1"},
    ]
    assert transport.sent(SJ_ABORT) == [{"kind": SJ_ABORT, "job_id": "job-1", "reason": "test"}]
    assert [sent["kind"] for sent in transport.sent()] == [DEPLOY, DEPLOY, SJ_ABORT]
    assert timeline.kinds(job_id="job-1") == [DEPLOY, DEPLOY, SJ_ABORT]
    assert timeline.details(DEPLOY, site="site-2") == [{"site": "site-2", "job_id": "job-1"}]


def test_transport_logs_the_reason_that_a_request_to_a_site_states(timeline):
    transport = FakeTransport(timeline)
    requests = site_requests(TrainingTopic.ABORT, sites=("site-1",))
    requests["site-1"].set_header(RequestHeader.REASON, "aborted by admin")

    transport.to_sites(requests)

    abort = f"cp:{TrainingTopic.ABORT}"
    assert transport.sent(abort) == [{"kind": abort, "site": "site-1", "job_id": "job-1", "reason": "aborted by admin"}]


def all_answered_without_error(replies):
    return check_client_replies(replies, list(SITES), "send the request") == []


def test_transport_sites_answer_what_the_server_takes_as_success(timeline):
    transport = FakeTransport(timeline)

    for topic in (TrainingTopic.DEPLOY, TrainingTopic.START_JOB, TrainingTopic.ABORT):
        assert all_answered_without_error(site_replies(transport, topic))
    granted = [reply.reply.body for reply in site_replies(transport, TrainingTopic.CHECK_RESOURCE)]
    assert all(body.get_header(ShareableHeader.IS_RESOURCE_ENOUGH) is True for body in granted)
    assert len({body.get_header(ShareableHeader.RESOURCE_RESERVE_TOKEN) for body in granted}) == len(SITES)
    cancelled = site_replies(transport, TrainingTopic.CANCEL_RESOURCE)
    assert all_answered_without_error(cancelled)
    assert all(reply.reply.body.get_return_code() == ReturnCode.OK for reply in cancelled)


def test_transport_refusal_is_the_reply_of_one_site_to_one_kind_of_request(timeline):
    transport = FakeTransport(timeline)
    for topic in (TrainingTopic.CHECK_RESOURCE, TrainingTopic.DEPLOY, TrainingTopic.START_JOB):
        transport.refuse(f"cp:{topic}", "site-1", "no room")

    checked, other_site = (reply.reply.body for reply in site_replies(transport, TrainingTopic.CHECK_RESOURCE))
    assert checked.get_header(ShareableHeader.IS_RESOURCE_ENOUGH) is False
    assert checked.get_header(ShareableHeader.RESOURCE_RESERVE_TOKEN) == "no room"
    assert other_site.get_header(ShareableHeader.IS_RESOURCE_ENOUGH) is True
    deployed = transport.to_sites(site_requests(TrainingTopic.DEPLOY))
    assert deployed["site-1"].get_header(MsgHeader.RETURN_CODE) == AdminReturnCode.ERROR
    assert deployed["site-1"].body == "no room"
    assert deployed["site-2"].get_header(MsgHeader.RETURN_CODE) == AdminReturnCode.OK
    with pytest.raises(RuntimeError, match="site-1: NVFLARE_ERROR: no room"):
        check_client_replies(site_replies(transport, TrainingTopic.START_JOB), list(SITES), "start the job")
    assert all_answered_without_error(site_replies(transport, TrainingTopic.ABORT))


def test_transport_holds_a_call_after_logging_it_and_before_answering_it(timeline):
    gate = Gate()
    held = []
    answered = []

    def hold(kind):
        held.append(kind)
        gate.pass_through()

    transport = FakeTransport(timeline, hold=hold)

    with ThreadGroup(gate.release) as workers:
        workers.start(lambda: answered.append(transport.to_sites(site_requests(TrainingTopic.DEPLOY))))
        assert gate.entered.wait(WAIT_TIMEOUT)
        assert [sent["site"] for sent in transport.sent(DEPLOY)] == list(SITES)
        assert not answered
        gate.release.set()

    assert held == [DEPLOY]
    assert [set(replies) for replies in answered] == [set(SITES)]


def test_transport_silent_site_sends_no_reply_which_the_server_takes_as_a_timeout(timeline):
    transport = FakeTransport(timeline)
    transport.silence(f"cp:{TrainingTopic.START_JOB}", "site-2")

    replies = site_replies(transport, TrainingTopic.START_JOB)

    assert [reply.reply is None for reply in replies] == [False, True]
    assert check_client_replies(replies, list(SITES), "start the job") == ["site-2"]
    assert [sent["site"] for sent in transport.sent(f"cp:{TrainingTopic.START_JOB}")] == list(SITES)
    # Only that kind of request is not answered.
    assert all_answered_without_error(site_replies(transport, TrainingTopic.ABORT))


def test_transport_failing_kind_raises_once_the_requests_are_logged(timeline):
    transport = FakeTransport(timeline)
    transport.fail(DEPLOY, RuntimeError("cell closed"))
    transport.fail(SJ_ABORT, OSError("no route"))

    with pytest.raises(RuntimeError, match="cell closed"):
        transport.to_sites(site_requests(TrainingTopic.DEPLOY))
    with pytest.raises(OSError, match="no route"):
        transport.to_server_job("job-1", AdminCommandNames.ABORT)

    assert [sent["kind"] for sent in transport.sent()] == [DEPLOY, DEPLOY, SJ_ABORT]
    assert all_answered_without_error(site_replies(transport, TrainingTopic.START_JOB))


def fire_job_event(events, event_type, job_id):
    fl_ctx = FLContext()
    fl_ctx.set_prop(FLContextKey.EVENT_DATA, {JOB_ID: job_id}, private=True, sticky=False)
    events.handle_event(event_type, fl_ctx)


def test_recording_events_keeps_the_job_events_with_their_job_and_firing_thread(timeline):
    events = RecordingEvents(timeline)

    fire_job_event(events, EventType.JOB_STARTED, "job-1")
    fire_job_event(events, EventType.SYSTEM_START, "job-1")
    with ThreadGroup() as workers:
        join_thread(workers.start(fire_job_event, events, EventType.JOB_COMPLETED, "job-2"))
    fire_job_event(events, EventType.JOB_ABORTED, "job-1")

    test_thread = threading.current_thread().name
    assert [(event_type, job_id) for event_type, job_id, _ in events.fired] == [
        (EventType.JOB_STARTED, "job-1"),
        (EventType.JOB_COMPLETED, "job-2"),
        (EventType.JOB_ABORTED, "job-1"),
    ]
    assert [thread == test_thread for _, _, thread in events.fired] == [True, False, True]
    assert events.of("job-1") == [EventType.JOB_STARTED, EventType.JOB_ABORTED]
    assert timeline.kinds(job_id="job-1") == [f"event:{EventType.JOB_STARTED}", f"event:{EventType.JOB_ABORTED}"]


def test_recording_events_gate_holds_the_thread_that_fires_the_event(timeline):
    events = RecordingEvents(timeline)
    gate = events.gate(EventType.JOB_COMPLETED)
    fired = []

    def fire(event_type):
        fire_job_event(events, event_type, "job-1")
        fired.append(event_type)

    fire(EventType.JOB_STARTED)
    with ThreadGroup(gate.release) as workers:
        workers.start(fire, EventType.JOB_COMPLETED)
        assert gate.entered.wait(WAIT_TIMEOUT)
        # The event is recorded when its handler is entered, and the thread that fires it is held there.
        assert events.of("job-1") == [EventType.JOB_STARTED, EventType.JOB_COMPLETED]
        assert fired == [EventType.JOB_STARTED]
        gate.release.set()

    assert fired == [EventType.JOB_STARTED, EventType.JOB_COMPLETED]


def test_spawner_holds_each_start_until_the_test_runs_it_on_its_own_thread():
    spawner = Spawner()
    ran = []

    def target(*args):
        ran.append((threading.current_thread().name, args))

    spawner("sj-watch-job-1", target, "job-1")
    spawner("sj-terminate-job-1", target, "job-1", "kill deadline")
    spawner("sj-watch-job-2", target, "job-2")

    assert spawner.started == ["sj-watch-job-1", "sj-terminate-job-1", "sj-watch-job-2"]
    assert spawner.held("sj-watch-") == ["sj-watch-job-1", "sj-watch-job-2"]
    assert ran == []

    assert spawner.run("sj-watch-") == 2

    test_thread = threading.current_thread().name
    assert ran == [(test_thread, ("job-1",)), (test_thread, ("job-2",))]
    assert spawner.held() == ["sj-terminate-job-1"]
    # A start runs once.
    assert spawner.run("sj-watch-") == 0
    assert spawner.started == ["sj-watch-job-1", "sj-terminate-job-1", "sj-watch-job-2"]


def test_spawner_with_a_thread_group_runs_each_start_on_a_thread_the_group_owns():
    release = threading.Event()
    ran = []

    def target(name):
        assert release.wait(WAIT_TIMEOUT)
        ran.append((name, threading.current_thread() is threading.main_thread()))

    with ThreadGroup(release) as workers:
        spawner = Spawner(workers)
        spawner("job-close", target, "job-close")
        assert spawner.started == ["job-close"] and spawner.held() == []
        assert len(workers.threads) == 1 and ran == []

    assert ran == [("job-close", False)]


class _Deadlines:
    """A registry and runner as ``run_due`` and ``run_close`` use them."""

    def __init__(self, due=(), closable=()):
        self.registry = self
        self.ticked = []
        self.closed = []
        self._due = list(due)
        self._closable = list(closable)

    def due(self):
        due, self._due = self._due, []
        return due

    def closable(self):
        return self._closable.pop(0) if self._closable else None

    def _tick(self, job_ids):
        self.ticked.append(list(job_ids))

    def _close_one(self, job_id):
        self.closed.append(job_id)


def test_run_due_hands_the_jobs_whose_deadline_passed_to_the_finalizer_step():
    runner = _Deadlines(due=["job-1", "job-2"])

    assert run_due(runner) == 2
    assert run_due(runner) == 0

    assert runner.ticked == [["job-1", "job-2"], []]


def test_run_close_closes_job_after_job_until_none_is_ready():
    runner = _Deadlines(closable=["job-1", "job-2"])

    assert run_close(runner) == 2
    assert run_close(runner) == 0

    assert runner.closed == ["job-1", "job-2"]


@pytest.fixture
def rig(tmp_path, monkeypatch):
    rig = RunnerRig(tmp_path, monkeypatch, sites=SITES)
    try:
        yield rig
    finally:
        rig.close()


def test_rig_holds_the_workspace_and_the_job_store_from_its_boot_until_it_is_closed(tmp_path, monkeypatch):
    first = RunnerRig(tmp_path, monkeypatch, sites=SITES)
    later = []
    try:
        first.boot()
        held = (first.runner._workspace_lock, first.runner._job_store_lock)
        assert not any(lock.closed for lock in held)
        left_running = first.run_job()
        # A rig on the same folder is the next server parent on that job store and workspace.
        later.append(RunnerRig(tmp_path, monkeypatch, sites=SITES))
        with pytest.raises(RuntimeError, match="another server process is using workspace"):
            later[0].boot()
        assert later[0].status(left_running) == RunStatus.RUNNING

        first.close()
        assert all(lock.closed for lock in held)
        later[0].boot()
        assert later[0].status(left_running) == RunStatus.ABANDONED
    finally:
        for rig in (first, *later):
            rig.close()


def test_rig_does_nothing_and_moves_no_time_until_the_test_acts(rig):
    job_id = rig.submit()
    started = time.monotonic()

    assert rig.spawner.held() == ["job-admission", "job-finalizer", "job-close"]
    assert rig.status(job_id) == RunStatus.SUBMITTED
    assert rig.sent() == [] and rig.registry.views() == []

    rig.admit()

    assert rig.status(job_id) == RunStatus.RUNNING
    assert rig.spawner.held() == ["job-admission", "job-finalizer", "job-close", f"sj-watch-{job_id}"]
    # A stored time is read from the wall clock, a deadline from the other one; neither moved.
    assert rig.clock.monotonic() == 1000.0 and rig.wall() == 1000.0 + RunnerRig.WALL_AHEAD
    assert time.monotonic() - started < WAIT_TIMEOUT


def test_rig_runs_what_a_test_does_during_a_step_once_while_the_step_is_in_flight(rig):
    first, second = rig.submit(), rig.submit()
    seen = []
    for step in ("check", "deploy", "launch_sj", "start_clients"):
        rig.during(step, lambda step=step: seen.append((step, rig.status(first), len(rig.sent()))))

    rig.admit()
    rig.admit()

    # The requests of a step are out when its action runs, and none of them is answered yet.
    assert seen == [
        ("check", RunStatus.SUBMITTED, 2),
        ("deploy", RunStatus.DISPATCHED, 2),
        ("launch_sj", RunStatus.DISPATCHED, 4),
        ("start_clients", RunStatus.DISPATCHED, 6),
    ]
    assert (rig.status(first), rig.status(second)) == (RunStatus.RUNNING, RunStatus.RUNNING)


def test_rig_deploy_answers_as_the_deploy_of_a_job_does(rig):
    rig.transport.refuse(DEPLOY, "site-2", "no space")
    job_id = rig.submit()
    job = rig.store.get_job(job_id, FLContext())
    fl_ctx = rig.engine.new_context()

    ok, failed, clients = rig._deploy_job(job, {"server": None, "site-1": None, "site-2": None, "site-3": None}, fl_ctx)

    assert (ok, failed) == ({"site-1"}, {"site-2": "no space", "site-3": "not registered"})
    assert [client.name for client in clients] == ["site-1", "site-2"]
    assert fl_ctx.get_prop(FLContextKey.JOB_DEPLOY_DETAIL) == [
        "site-1: OK",
        "site-2: no space",
        "site-3: not registered",
    ]
    assert os.path.isdir(rig.run_dir(job_id)) and find_job_cert(rig.run_dir(job_id)) is not None


def test_rig_deploy_that_fails_leaves_its_detail_on_the_context_as_the_deploy_of_a_job_does(rig):
    rig.deploy_error = RuntimeError("server app cannot be deployed")
    job = rig.store.get_job(rig.submit(), FLContext())
    fl_ctx = rig.engine.new_context()

    with pytest.raises(RuntimeError, match="server app cannot be deployed"):
        rig._deploy_job(job, {"server": None, "site-1": None}, fl_ctx)

    assert fl_ctx.get_prop(FLContextKey.JOB_DEPLOY_DETAIL) == ["server: server app cannot be deployed"]


def test_rig_launch_returns_the_handle_of_an_ended_server_job_when_the_test_set_its_exit_code(rig):
    job = rig.store.get_job(rig.submit(), FLContext())
    fl_ctx = rig.engine.new_context()
    during_launch = []
    rig.during("launch_sj", lambda: during_launch.append(dict(rig.server_jobs)))

    rig.sj_exit_at_launch = JobReturnCode.EXCEPTION
    ended, _ = rig._launch_server_job(job, fl_ctx)
    rig.sj_exit_at_launch = None
    running, _ = rig._launch_server_job(job, fl_ctx)

    # The process ends before the launch returns, and after what the test does during the launch.
    assert during_launch == [{}]
    assert (ended.poll(), running.poll()) == (JobReturnCode.EXCEPTION, JobReturnCode.UNKNOWN)
    assert rig.timeline.kinds(job_id=job.job_id).count("sj_exit") == 1


def test_rig_launch_publishes_its_handle_before_it_waits_only_when_the_test_asks_for_it(rig):
    job = rig.store.get_job(rig.submit(), FLContext())
    fl_ctx = rig.engine.new_context()
    published, during_launch = [], []
    fl_ctx.set_prop(FLContextKey.JOB_HANDLE_CALLBACK, published.append, private=True, sticky=False)

    def launch():
        rig.during("launch_sj", lambda: during_launch.append((list(published), rig.server_jobs.get(job.job_id))))
        return rig._launch_server_job(job, fl_ctx)[0]

    unpublished = launch()
    rig.launch_publishes_handle = True
    waited_for = launch()
    rig.launch_error = RuntimeError("the process did not come up")
    with pytest.raises(RuntimeError, match="the process did not come up"):
        launch()
    failed = rig.sj(job.job_id)

    assert len({unpublished, waited_for, failed}) == 3
    # What the test does during the launch finds the published handle; a launch can fail after it published.
    assert during_launch == [([], None), ([waited_for], waited_for), ([waited_for, failed], failed)]
    assert published == [waited_for, failed]


def test_rig_site_that_logged_out_has_no_session_and_one_that_registered_again_a_new_one(rig):
    old_token = rig.token("site-2")

    rig.register("site-2")
    rig.logout("site-1")

    assert rig.token("site-2") != old_token
    assert [client.name for client in rig.engine.get_clients()] == ["site-2"]
    assert rig.engine.get_client_from_name("site-2").token == rig.token("site-2")
    assert rig.engine.get_client_from_name("site-1") is None


def test_rig_sweep_runs_one_pass_of_the_client_sweep_on_the_calling_thread(rig, monkeypatch):
    stop_event = rig.server._stop_event
    steps = []
    for step in ("remove_dead_clients", "reconcile_job_sites"):
        monkeypatch.setattr(rig.server, step, lambda step=step: steps.append((step, threading.current_thread())))

    rig.sweep()
    assert steps == [(step, threading.current_thread()) for step in ("remove_dead_clients", "reconcile_job_sites")]

    rig.sweep()
    assert len(steps) == 4
    # The server keeps the event that ends its own sweep, and the rig has not set it.
    assert rig.server._stop_event is stop_event and not stop_event.is_set()


def test_rig_site_states_are_what_the_next_probe_of_the_server_job_carries(rig):
    job_id = rig.submit()
    during_start = []

    def lose_site_1():
        rig.client_report("site-1", job_id, ClientEndReason.CRASHED, "execution_exception: crashed")
        during_start.append(rig.site_states(job_id))

    rig.during("start_clients", lose_site_1)
    rig.admit()

    # A loss during the start is shown to the server job once the start is committed.
    assert during_start == [{}]
    assert rig.site_states(job_id) == {"site-1": RosterReason.CJ_ENDED}
    rig.heartbeat("site-2", [])
    assert rig.site_states(job_id) == {"site-1": RosterReason.CJ_ENDED, "site-2": RosterReason.JOB_NOT_LISTED}
    rig.heartbeat("site-2", [job_id])
    assert rig.site_states(job_id) == {"site-1": RosterReason.CJ_ENDED}

    # Asking is not a probe that the server job made: it holds no version, and nothing is sent or stored for it.
    sent, stored = rig.sent(), rig.meta(job_id)
    rig.site_states(job_id)
    assert (rig.sent(), rig.meta(job_id)) == (sent, stored)


def test_rig_site_states_of_a_job_whose_server_job_gets_no_roster_fail(rig):
    job_id = rig.run_job()
    rig.sj_report(job_id)

    for without_roster in (job_id, "job-that-is-not-tracked"):
        with pytest.raises(AssertionError, match="gets no roster"):
            rig.site_states(without_roster)


def test_rig_server_job_threads_run_when_the_test_runs_them(rig):
    job_id = rig.run_job()
    rig.stop(job_id)
    rig.clock.advance(1000.0)
    assert rig.run_due() == 1

    assert rig.sj(job_id).terminate_calls == 0 and rig.view(job_id).sj_live
    rig.run_sj_threads()

    # The kill, and then the watcher that sees the exit it caused.
    assert rig.sj(job_id).terminate_calls == 1
    assert rig.view(job_id).sj_exit.code == JobReturnCode.ABORTED
    assert rig.run_close() == 1
    assert rig.status(job_id) == RunStatus.FINISHED_ABORTED


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    scenario = SPScenario(tmp_path, monkeypatch, sites=SITES)
    try:
        yield scenario
    finally:
        scenario.close()


def run_job(scenario):
    job_id = scenario.submit()
    scenario.admit()
    assert scenario.status(job_id) == RunStatus.RUNNING
    return job_id


def end_job(scenario, job_id):
    scenario.sj_report(job_id, COMPLETED)
    scenario.sj_exit(job_id, JobReturnCode.SUCCESS)
    for site in scenario.sites:
        scenario.client_outcome(site, job_id, COMPLETED)
    scenario.settle()


def sites_asked(scenario, job_id):
    return {sent["site"] for sent in scenario.sent(f"cp:{TrainingTopic.CHECK_RESOURCE}") if sent["job_id"] == job_id}


@pytest.mark.parametrize("step", ["scan", "check", "deploy", "launch_sj", "start_clients", "commit"])
def test_scenario_holds_an_admission_pass_at_a_step_until_its_gate_is_released(scenario, step):
    job_id = scenario.submit()
    gate = scenario.hold(step)

    scenario.admit()
    assert gate.entered.is_set()
    scenario.settle()
    assert scenario.status(job_id) in (RunStatus.SUBMITTED, RunStatus.DISPATCHED)
    with pytest.raises(AssertionError, match="admission pass has not ended"):
        scenario.admit()

    gate.release.set()
    scenario.settle()
    assert scenario.status(job_id) == RunStatus.RUNNING
    assert scenario.thread_alive("admission")


def test_scenario_admit_returns_only_after_the_held_step_was_entered(scenario):
    scenario.submit()
    gate = scenario.hold("deploy")
    pass_through = gate.pass_through

    def reach_the_step_then_enter_late():
        time.sleep(HELD_CHECK)
        pass_through()

    gate.pass_through = reach_the_step_then_enter_late

    scenario.admit()

    assert gate.entered.is_set()


@pytest.mark.parametrize("step", ["archive", "publish"])
def test_scenario_holds_the_end_of_a_job_at_a_step_until_its_gate_is_released(scenario, step):
    job_id = run_job(scenario)
    gate = scenario.hold(step)

    end_job(scenario, job_id)
    assert gate.entered.is_set()
    assert scenario.status(job_id) == RunStatus.RUNNING
    assert scenario.timeline.kinds(job_id=job_id).count(WORKSPACE_STORED) == (step == "publish")

    gate.release.set()
    scenario.settle()
    assert scenario.status(job_id) == RunStatus.FINISHED_COMPLETED
    assert scenario.timeline.kinds(job_id=job_id).count(WORKSPACE_STORED) == 1
    assert scenario.thread_alive("finalizer")


def test_scenario_holds_a_job_that_the_scheduler_gives_up_at_the_publish_step(scenario):
    job_id = scenario.submit(**{JobMetaKey.DEPLOY_MAP.value: {}})
    gate = scenario.hold("publish")

    scenario.admit()
    assert gate.entered.is_set()
    assert scenario.status(job_id) == RunStatus.SUBMITTED

    gate.release.set()
    scenario.settle()
    assert scenario.history(job_id) == [RunStatus.SUBMITTED, RunStatus.FINISHED_CANT_SCHEDULE]
    assert scenario.thread_alive("admission")


def test_scenario_holds_the_server_stop_of_an_accepted_shutdown(scenario):
    gate = scenario.hold("server_stop")

    assert scenario.shutdown()[MetaKey.STATUS] == MetaStatusValue.OK
    scenario.settle()
    assert gate.entered.is_set()
    job_id = run_job(scenario)
    assert not scenario.sent(SJ_ABORT)

    gate.release.set()
    scenario.settle()
    assert [sent["job_id"] for sent in scenario.sent(SJ_ABORT)] == [job_id]


def test_scenario_reboot_ends_the_server_process_before_it_does_anything_more(scenario, caplog):
    job_id = run_job(scenario)
    gate = scenario.hold("publish")
    end_job(scenario, job_id)
    assert gate.entered.is_set()

    with caplog.at_level(logging.INFO):
        scenario.reboot()

    assert gate.release.is_set()
    # The old process wrote nothing more: the new one found the job as it was held, and gave it its final status.
    assert f"job {job_id}: stored as RUNNING and not tracked by this server: closing it as" in caplog.text
    assert scenario.history(job_id)[-2:] == [RunStatus.RUNNING, RunStatus.FINISHED_COMPLETED]
    assert scenario.timeline.kinds(job_id=job_id).count(WORKSPACE_STORED) == 1
    assert scenario.events(job_id) == [EventType.JOB_STARTED]
    assert scenario.tracked() == set()
    assert scenario.thread_alive("admission") and scenario.thread_alive("finalizer")
    assert scenario.heartbeat("site-1", [job_id]) == [job_id]
    assert sites_asked(scenario, run_job(scenario)) == {"site-1"}


def test_scenario_policy_time_moves_only_when_the_test_advances_the_clock(scenario):
    job_id = run_job(scenario)
    scenario.abort(job_id)

    scenario.settle()
    assert "terminate" not in scenario.timeline.kinds(job_id=job_id)

    scenario.clock.advance(scenario.client_end_grace)
    scenario.settle()
    assert "terminate" in scenario.timeline.kinds(job_id=job_id)
    scenario.clock.advance(scenario.client_end_grace)
    scenario.settle()
    assert scenario.status(job_id) == RunStatus.FINISHED_ABORTED


@pytest.mark.parametrize("leave", ["logout", "disable", "remove"])
def test_scenario_site_that_left_is_not_asked_to_run_a_job(scenario, leave):
    getattr(scenario, leave)("site-1")
    scenario.sweep()

    assert sites_asked(scenario, run_job(scenario)) == {"site-2"}
    assert scenario.thread_alive("sweep")


def test_scenario_sweep_goes_on_after_a_pass_that_fails(scenario, monkeypatch):
    passes = []

    def fail_the_first_pass(server):
        passes.append(server)
        if len(passes) == 1:
            raise RuntimeError("client table unavailable")

    monkeypatch.setattr(FederatedServer, "remove_dead_clients", fail_the_first_pass)

    scenario.sweep()
    assert len(passes) == 1
    assert scenario.thread_alive("sweep")

    scenario.sweep()
    assert len(passes) == 2


def test_scenario_site_that_registered_again_is_asked_to_run_a_job(scenario):
    scenario.reregister("site-1")

    job_id = run_job(scenario)

    assert sites_asked(scenario, job_id) == set(SITES)
    assert scenario.heartbeat("site-1", [job_id]) == []


@pytest.mark.parametrize(
    "command, topic",
    [("shutdown", TrainingTopic.SHUTDOWN), ("restart", TrainingTopic.RESTART)],
    ids=["shutdown", "restart"],
)
def test_scenario_system_command_is_refused_for_a_running_job_and_reaches_the_sites_without_one(
    scenario, command, topic
):
    job_id = run_job(scenario)

    refused = getattr(scenario, command)()
    assert refused[MetaKey.STATUS] == MetaStatusValue.JOB_RUNNING
    assert not scenario.sent(f"cp:{topic}")

    end_job(scenario, job_id)
    assert getattr(scenario, command)()[MetaKey.STATUS] == MetaStatusValue.OK
    assert {sent["site"] for sent in scenario.sent(f"cp:{topic}")} == set(SITES)


def test_scenario_cc_shutdown_tells_the_sites_to_shut_down(scenario):
    scenario.cc_shutdown()

    assert {sent["site"] for sent in scenario.sent(f"cp:{TrainingTopic.SHUTDOWN}")} == set(SITES)


def test_scenario_cc_shutdown_that_cannot_be_scheduled_fails_instead_of_ending_the_test_process(scenario, tmp_path):
    scenario._server.engine.shutdown_server = lambda: "the server is starting"

    with pytest.raises(AssertionError, match="ended with exit code 1"):
        scenario.cc_shutdown()

    assert not list(tmp_path.rglob("shutdown.fl"))


def test_scenario_admin_commands_leave_the_audit_context_of_the_test_as_it_was(scenario):
    job_id = run_job(scenario)
    of_the_test = AdminContext(user="tester")

    with audit_context(of_the_test):
        scenario.shutdown()
        scenario.restart()
        scenario.disable("site-1")
        scenario.remove("site-2")
        scenario.abort(job_id)
        scenario.delete(job_id)
        scenario.cc_shutdown()

        assert snapshot() == of_the_test


def test_scenario_close_fails_when_a_held_step_was_never_released(tmp_path, monkeypatch):
    scenario = SPScenario(tmp_path, monkeypatch)
    job_id = scenario.submit()
    gate = scenario.hold("deploy")
    gate._timeout = HELD_CHECK

    scenario.admit()
    wait_for(lambda: gate.expired, message="the thread at the gate did not give up")
    scenario.settle()

    # The server went on after the step failed at its gate: only the close tells the test.
    assert scenario.status(job_id) == RunStatus.FAILED_TO_RUN and scenario.thread_alive("admission")
    with pytest.raises(AssertionError, match="never released"):
        scenario.close()


def test_scenario_waits_for_the_client_reports_of_a_completed_job(scenario):
    job_id = run_job(scenario)
    scenario.sj_report(job_id, COMPLETED)
    scenario.sj_exit(job_id, JobReturnCode.SUCCESS)
    scenario.client_outcome("site-1", job_id, COMPLETED)

    scenario.settle()
    assert scenario.status(job_id) == RunStatus.RUNNING and scenario.thread_alive("close")

    scenario.clock.advance(scenario.client_end_grace)
    scenario.settle()
    assert scenario.status(job_id) == RunStatus.FINISHED_COMPLETED
    assert scenario.tracked() == set()


def test_scenario_server_job_liveness_is_what_its_next_probe_carries(scenario):
    job_id = run_job(scenario)
    assert scenario.sj_liveness(job_id) == {"site-1": "ok", "site-2": "ok"}

    scenario.client_outcome("site-1", job_id, EXECUTION_EXCEPTION)
    scenario.heartbeat("site-2", [])

    assert scenario.sj_liveness(job_id) == {"site-1": "lost", "site-2": "suspect"}
    assert not [kind for kind in scenario.timeline.kinds(job_id=job_id) if kind.startswith("sj:")]

    scenario.sj_report(job_id, COMPLETED)
    for without_roster in (job_id, "job-that-is-not-tracked"):
        with pytest.raises(AssertionError, match="gets no roster"):
            scenario.sj_liveness(without_roster)


def test_scenario_close_ends_the_server_threads_without_a_further_write(tmp_path, monkeypatch):
    scenario = SPScenario(tmp_path, monkeypatch)
    try:
        job_id = run_job(scenario)
        scenario.abort(job_id)
    finally:
        scenario.close()

    assert not any(scenario.thread_alive(name) for name in SPScenario.THREADS)
    assert scenario.history(job_id)[-1] == RunStatus.RUNNING
