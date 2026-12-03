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

"""How the job runner ends a job: the write of the end cause, stop messages, deadlines, the watcher of the
server job process and the close worker.

The tests drive the runner on their own thread: deadlines by ``clock.advance`` and ``run_due``, the close
worker by ``run_close``, the threads of a server job process by ``sj_exit`` and ``run_sj_threads``. A second
thread is used only where a caller has to be seen waiting for a store write, and where it matters which thread
fires an event.
"""

import json
import logging
import os
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import AdminCommandNames, FLContextKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.job_def import JobMetaKey, RunStatus
from nvflare.apis.job_launcher_spec import JobReturnCode
from nvflare.apis.utils.job_utils import get_event_job_id
from nvflare.app_common.utils.tensor_disk_offload_context import server_root_dir_prefix, setup_tensor_disk_offload
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.fuel.f3.cellnet.defs import ReturnCode as CellReturnCode
from nvflare.fuel.utils.archive_source import ArchivePlatformUnsupported
from nvflare.private.defs import JobProcessReplyKey, TrainingTopic
from nvflare.private.fed.resource_stats.coordinator import RESOURCE_REPORT_ACCEPTED, RESOURCE_REPORT_NOT_EXPECTED
from nvflare.private.fed.resource_stats.handoff import terminal_handoff_path, write_terminal_handoff
from nvflare.private.fed.server.job_archive import archive_meta
from nvflare.private.fed.server.job_record import (
    ARCHIVE_RETRY_BUDGET,
    CLOSE_RETRY_CAP,
    WATCH_RETRY_MAX,
    ArchiveState,
    CauseSource,
    CloseFailed,
    CloseProgress,
    EndCause,
    JobRecord,
    LifecycleConfig,
    Phase,
    SiteLost,
    StopKind,
    StopResult,
)
from nvflare.private.fed.server.job_roster import RosterReason
from nvflare.private.fed.utils.end_cause import EndOutcome, EndReason
from nvflare.private.fed.utils.job_cert_utils import find_job_cert
from tests.job_lifecycle_test_utils import FakeSJHandle, RunnerRig
from tests.resource_stats_report_test_utils import _participant_summary
from tests.timing_utils import WAIT_TIMEOUT, ThreadGroup

# The runner reads a manual clock: a wait that the code under test should not make would never end by itself.
pytestmark = pytest.mark.timeout(3 * WAIT_TIMEOUT)

jr = RunnerRig.runner_module

CANCEL = f"cp:{TrainingTopic.CANCEL_RESOURCE}"
START = f"cp:{TrainingTopic.START_JOB}"
ABORT = f"cp:{TrainingTopic.ABORT}"
DELETE_RUN = f"cp:{TrainingTopic.DELETE_RUN}"
SJ_ABORT = f"sj:{AdminCommandNames.ABORT}"

SUBMITTED = RunStatus.SUBMITTED.value
DISPATCHED = RunStatus.DISPATCHED.value
RUNNING = RunStatus.RUNNING.value
COMPLETED = RunStatus.FINISHED_COMPLETED.value
ABORTED = RunStatus.FINISHED_ABORTED.value
EXECUTION_EXCEPTION = RunStatus.FINISHED_EXECUTION_EXCEPTION.value
ABNORMAL = RunStatus.FINISHED_ABNORMAL.value
FAILED_TO_RUN = RunStatus.FAILED_TO_RUN.value

END_CAUSE = JobMetaKey.END_CAUSE.value
SJ_EXIT = JobMetaKey.SJ_EXIT.value
ARCHIVE = JobMetaKey.ARCHIVE.value

JOB_STARTED = EventType.JOB_STARTED
JOB_COMPLETED = EventType.JOB_COMPLETED
JOB_ABORTED = EventType.JOB_ABORTED

CFG = LifecycleConfig()
THREE_SITES = ("site-1", "site-2", "site-3")
STOP_DIRECTIVE = {JobProcessReplyKey.STOP: EndReason.STOP_REQUESTED, JobProcessReplyKey.DETAIL: "aborted by admin"}


class _EndOfTest(BaseException):
    """Ends a worker loop that a test runs on its own thread."""


@pytest.fixture
def make_rig(tmp_path, monkeypatch):
    rigs = []

    def make(**settings):
        rig = RunnerRig(tmp_path / f"rig-{len(rigs)}", monkeypatch, **settings)
        rigs.append(rig)
        return rig

    yield make
    for rig in rigs:
        rig.close()


@pytest.fixture
def rig(make_rig):
    return make_rig()


def _fail(error):
    def fail(*args, **kwargs):
        raise error

    return fail


def _failing_cause_writes(rig, monkeypatch):
    """Make every write of an end cause through ``update_meta`` fail; returns the list of the attempts."""
    update_meta = rig.store._manager.update_meta
    attempts = []

    def fail_cause_writes(jid, meta, fl_ctx):
        if END_CAUSE in meta:
            attempts.append(meta)
            raise OSError("store down")
        return update_meta(jid, meta, fl_ctx)

    monkeypatch.setattr(rig.store._manager, "update_meta", fail_cause_writes)
    return attempts


def _summaries(rig, monkeypatch):
    """Returns the list that gets the resource summary of each job whose statistics are finalized."""
    summaries = []
    finalize_job = rig.runner.resource_stats.finalize_job

    def finalize(job_id):
        summary = finalize_job(job_id)
        summaries.append(summary)
        rig.timeline.add("stats:finalized", job_id=job_id)
        return summary

    monkeypatch.setattr(rig.runner.resource_stats, "finalize_job", finalize)
    return summaries


def _exists_at_archive(monkeypatch, path):
    """Returns the list that gets, for each archive of a run folder, whether the path exists when it begins."""
    archive_workspace, exists = jr.archive_workspace, []

    def archive(*args):
        exists.append(path.exists())
        return archive_workspace(*args)

    monkeypatch.setattr(jr, "archive_workspace", archive)
    return exists


def _statuses(summary):
    return {entry["participant_name"]: entry.get("status") for entry in summary["participants"]}


def _job_events(rig, job_id):
    return [event for event in rig.events.of(job_id) if event != EventType.JOB_DEPLOYED]


def _complete(rig, job_id):
    """The run of the job completes: the server job reports and exits, every site sends its final report."""
    assert rig.sj_report(job_id) == (CellReturnCode.OK, {})
    for site in rig.sites:
        rig.client_report(site, job_id)
    rig.sj_exit(job_id, 0)


# The write of the end cause


def test_no_message_before_cause_is_persisted(rig, monkeypatch):
    job_id = rig.run_job()
    gate = rig.store.gate("update_meta")
    second_waits = threading.Event()
    wait_cause_resolved = rig.registry.wait_cause_resolved

    def observed_wait(*args):
        second_waits.set()
        return wait_cause_resolved(*args)

    monkeypatch.setattr(rig.registry, "wait_cause_resolved", observed_wait)
    results = {}

    with ThreadGroup(gate.release) as threads:
        threads.start(lambda: results.update(first=rig.stop(job_id, reason="aborted by ann")))
        assert gate.entered.wait(WAIT_TIMEOUT)
        threads.start(lambda: results.update(second=rig.stop(job_id, reason="aborted by bob")))
        assert second_waits.wait(WAIT_TIMEOUT)

        # Both callers are held: the first by the store, the second until the first one's write is over.
        assert results == {}
        assert rig.sent(SJ_ABORT) == [] and rig.sent(ABORT) == []
        assert rig.view(job_id).end_cause.reason == "aborted by ann"
        assert rig.meta(job_id)[END_CAUSE] is None
        gate.release.set()

    assert results == {
        "first": StopResult(StopKind.STOP_ACCEPTED, RUNNING, ABORTED),
        "second": StopResult(StopKind.ALREADY_ENDING, RUNNING, ABORTED),
    }
    rig.timeline.assert_before("meta:end_cause", SJ_ABORT, job_id=job_id)
    rig.timeline.assert_before("meta:end_cause", ABORT, job_id=job_id)
    assert rig.meta(job_id)[END_CAUSE] == {
        "status": ABORTED,
        "reason": "aborted by ann",
        "source": CauseSource.ADMIN_ABORT.value,
        "time": rig.wall(),
    }
    assert rig.status(job_id) == RUNNING


@pytest.mark.parametrize("repeated_by", ["stop", "report"])
def test_cause_persist_failure_releases_the_stop_after_three_attempts(rig, repeated_by):
    job_id = rig.run_job()
    rig.store.fail_next("update_meta", OSError("store down"), times=jr.CAUSE_PERSIST_ATTEMPTS)

    result = rig.stop(job_id)

    # The stop is carried out although its cause is in memory only.
    assert result == StopResult(StopKind.STOP_ACCEPTED, RUNNING, ABORTED)
    assert rig.clock.sleeps == [jr.CAUSE_PERSIST_PAUSE] * (jr.CAUSE_PERSIST_ATTEMPTS - 1)
    assert rig.view(job_id).cause_persist is False
    assert rig.meta(job_id)[END_CAUSE] is None
    assert len(rig.sent(SJ_ABORT, job_id=job_id)) == 1
    assert rig.told(ABORT, job_id) == list(rig.sites)

    if repeated_by == "stop":
        assert rig.stop(job_id).kind is StopKind.ALREADY_ENDING
    else:
        assert rig.sj_report(job_id) == (CellReturnCode.OK, STOP_DIRECTIVE)

    # The next request for this job writes the cause again, and sends nothing a second time.
    assert rig.view(job_id).cause_persist is True
    assert rig.meta(job_id)[END_CAUSE]["reason"] == "aborted by admin"
    assert len(rig.sent(SJ_ABORT, job_id=job_id)) == 1
    assert rig.told(ABORT, job_id) == list(rig.sites)


def test_close_writes_a_cause_that_could_not_be_stored(rig, monkeypatch):
    job_id = rig.run_job()
    cause_writes = _failing_cause_writes(rig, monkeypatch)

    rig.stop(job_id)
    assert len(cause_writes) == jr.CAUSE_PERSIST_ATTEMPTS
    rig.sj_exit(job_id, JobReturnCode.ABORTED)
    assert rig.run_close() == 1

    # The close worker tries once more, and the write of the final status carries the cause in any case.
    assert len(cause_writes) == jr.CAUSE_PERSIST_ATTEMPTS + 1
    assert rig.status(job_id) == ABORTED
    assert rig.meta(job_id)[END_CAUSE]["reason"] == "aborted by admin"


def test_failed_cause_write_still_releases_the_stop(rig, monkeypatch, caplog):
    job_id = rig.run_job()
    monkeypatch.setattr(rig.runner, "_write_cause", _fail(RuntimeError("unexpected")))

    result = rig.stop(job_id)

    assert result.kind is StopKind.STOP_ACCEPTED
    assert rig.view(job_id).cause_persist is False
    assert len(rig.sent(SJ_ABORT, job_id=job_id)) == 1
    assert rig.told(ABORT, job_id) == list(rig.sites)
    assert f"job {job_id}: PersistCause failed: RuntimeError: unexpected" in caplog.text


def test_cause_of_a_job_that_is_no_longer_stored_is_not_written_again(rig, caplog):
    job_id = rig.run_job()
    assert rig.store.delete(job_id, FLContext())

    result = rig.stop(job_id)

    # There is nothing to wait for: a job that is gone from the store does not come back.
    assert result.kind is StopKind.STOP_ACCEPTED
    assert rig.clock.sleeps == []
    assert rig.view(job_id).cause_persist is False
    assert f"job {job_id}: cannot store the end cause: the job is no longer stored" in caplog.text
    assert len(rig.sent(SJ_ABORT, job_id=job_id)) == 1
    assert rig.told(ABORT, job_id) == list(rig.sites)


def test_report_not_acknowledged_before_cause_is_stored(rig):
    job_id = rig.run_job()
    gate = rig.store.gate("update_meta")
    acks = []

    with ThreadGroup(gate.release) as threads:
        threads.start(lambda: acks.append(rig.sj_report(job_id)))
        assert gate.entered.wait(WAIT_TIMEOUT)

        assert rig.view(job_id).sj_report.status == RunStatus.FINISHED_COMPLETED
        assert acks == []
        gate.release.set()

    assert acks == [(CellReturnCode.OK, {})]
    assert rig.meta(job_id)[END_CAUSE]["status"] == COMPLETED


def test_report_whose_cause_cannot_be_stored_is_not_acknowledged(rig):
    job_id = rig.run_job()
    rig.store.fail_next("update_meta", OSError("store down"), times=jr.CAUSE_PERSIST_ATTEMPTS)

    assert rig.sj_report(job_id) == (CellReturnCode.SERVICE_UNAVAILABLE, {})
    assert rig.meta(job_id)[END_CAUSE] is None

    # The server job process reports again, as it does until it is acknowledged.
    assert rig.sj_report(job_id) == (CellReturnCode.OK, {})
    assert rig.meta(job_id)[END_CAUSE]["source"] == CauseSource.SJ_REPORT.value


def test_report_is_not_acknowledged_while_the_cause_write_of_an_earlier_report_goes_on(rig, monkeypatch):
    job_id = rig.run_job()
    update_meta = rig.store._manager.update_meta
    during_the_write, waits = [], []

    def report_again_during_the_cause_write(jid, meta, fl_ctx):
        # The server job process got no answer in time and reports again while the first write is not over.
        if END_CAUSE in meta and not during_the_write:
            assert rig.view(job_id).cause_persist is None
            during_the_write.append(rig.sj_report(job_id))
        return update_meta(jid, meta, fl_ctx)

    def nothing_happens_until(deadline):
        waits.append(deadline - rig.clock.monotonic())
        rig.clock.advance(waits[-1])

    monkeypatch.setattr(rig.store._manager, "update_meta", report_again_during_the_cause_write)
    monkeypatch.setattr(rig.registry, "_wait_until", nothing_happens_until)

    assert rig.sj_report(job_id) == (CellReturnCode.OK, {})

    # The repeated report waited for the write, less long than the process waits for an answer, and got none.
    assert during_the_write == [(CellReturnCode.SERVICE_UNAVAILABLE, {})]
    assert waits == [jr.REPORT_RESOLVE_WAIT]
    assert rig.meta(job_id)[END_CAUSE]["source"] == CauseSource.SJ_REPORT.value


# Stop messages


@pytest.mark.parametrize("sends_fail", [False, True])
def test_stop_messages_are_fire_and_forget_and_failures_change_nothing(rig, monkeypatch, caplog, sends_fail):
    job_id = rig.run_job()
    send_requests = rig.server.admin_server.send_requests
    client_sends = []

    def record(requests, fl_ctx, timeout_secs=2.0, optional=False):
        client_sends.append((timeout_secs, optional))
        return send_requests(requests, fl_ctx, timeout_secs=timeout_secs, optional=optional)

    monkeypatch.setattr(rig.server.admin_server, "send_requests", record)
    if sends_fail:
        rig.transport.fail(SJ_ABORT, RuntimeError("cell closed"))
        rig.transport.fail(ABORT, RuntimeError("cell closed"))

    result = rig.stop(job_id)

    assert result == StopResult(StopKind.STOP_ACCEPTED, RUNNING, ABORTED)
    assert [(request["timeout"], request["reason"]) for request in rig.sent(SJ_ABORT, job_id=job_id)] == [
        (0.0, "aborted by admin")
    ]
    assert [(request["site"], request["reason"]) for request in rig.sent(ABORT, job_id=job_id)] == [
        (site, "aborted by admin") for site in rig.sites
    ]
    assert client_sends == [(0.0, True)]
    # Whatever became of the messages, the job ends with this cause and the server job gets its deadline.
    assert rig.view(job_id).end_cause.source is CauseSource.ADMIN_ABORT
    assert rig.registry.next_deadline() == rig.clock.monotonic() + CFG.sj_stop_timeout
    if sends_fail:
        assert f"job {job_id}: StopSJ failed: RuntimeError: cell closed" in caplog.text
        assert f"job {job_id}: StopClients failed: RuntimeError: cell closed" in caplog.text


def _directive(rig, job_id, request_kind):
    """The stop directive, (reason, detail), in the reply to a request of the server job process."""
    if request_kind == "report":
        payload = rig.sj_report(job_id)[1]
        return payload.get(JobProcessReplyKey.STOP), payload.get(JobProcessReplyKey.DETAIL, "")
    answer = rig.sj_hello(job_id) if request_kind == "hello" else rig.sj_probe(job_id)
    return answer.stop, answer.detail


@pytest.mark.parametrize("request_kind", ["hello", "probe", "report"])
def test_stop_directive_in_every_sj_reply(rig, monkeypatch, request_kind):
    job_id = rig.run_job()
    update_meta = rig.store._manager.update_meta
    while_the_cause_is_written = []

    def ask_during_the_cause_write(jid, meta, fl_ctx):
        # A report would wait for this very write; a hello and a probe are answered at once.
        if END_CAUSE in meta and request_kind != "report":
            while_the_cause_is_written.append(_directive(rig, job_id, request_kind))
        return update_meta(jid, meta, fl_ctx)

    monkeypatch.setattr(rig.store._manager, "update_meta", ask_during_the_cause_write)
    if request_kind != "report":
        assert _directive(rig, job_id, request_kind) == (None, "")

    rig.stop(job_id)

    assert while_the_cause_is_written == ([] if request_kind == "report" else [(None, "")])
    for _ in range(2):
        assert _directive(rig, job_id, request_kind) == (EndReason.STOP_REQUESTED, "aborted by admin")
    # The stop message is sent once; the directive in the replies is its repeat.
    assert len(rig.sent(SJ_ABORT, job_id=job_id)) == 1


def test_client_stop_targets_are_names_resolved_at_send_time(make_rig, monkeypatch):
    rig = make_rig(sites=THREE_SITES)
    job_id = rig.run_job()
    old_token = rig.token("site-2")
    rig.register("site-2")
    rig.logout("site-3")
    send_requests = rig.server.admin_server.send_requests
    tokens = []

    def record(requests, fl_ctx, **kwargs):
        tokens.extend(requests)
        return send_requests(requests, fl_ctx, **kwargs)

    monkeypatch.setattr(rig.server.admin_server, "send_requests", record)

    rig.stop(job_id)

    # A site that registered again is reached on its new session; a site without session is skipped.
    assert rig.token("site-2") != old_token
    assert tokens == [rig.token("site-1"), rig.token("site-2")]
    assert rig.told(ABORT, job_id) == ["site-1", "site-2"]


def test_sites_of_a_stopped_job_are_told_to_stop_by_their_heartbeat(rig):
    job_id = rig.run_job()
    assert rig.heartbeat("site-1", [job_id]) == []

    rig.stop(job_id)

    assert rig.heartbeat("site-1", [job_id]) == [job_id]
    assert rig.heartbeat("site-2", [job_id]) == [job_id]


# Kill deadlines of the server job process


@pytest.mark.parametrize("cause, timeout", [("stop", CFG.sj_stop_timeout), ("report", CFG.sj_end_timeout)])
def test_kill_deadline_terminates_only_a_live_sj(rig, cause, timeout):
    job_id = rig.run_job()
    if cause == "stop":
        rig.stop(job_id)
    else:
        rig.sj_report(job_id)

    rig.clock.advance(timeout - 0.1)
    assert rig.run_due() == 0
    assert rig.spawner.held("sj-terminate-") == []

    rig.clock.advance(0.2)
    assert rig.run_due() == 1
    assert rig.spawner.held("sj-terminate-") == [f"sj-terminate-{job_id}"]
    # The kill is a launcher call: it does not run on the thread that applied the deadline.
    assert rig.sj(job_id).terminate_calls == 0
    rig.run_sj_threads()
    assert rig.sj(job_id).terminate_calls == 1
    assert rig.view(job_id).sj_exit.code == JobReturnCode.ABORTED

    rig.clock.advance(10 * timeout)
    rig.run_due()
    rig.run_sj_threads()
    assert rig.sj(job_id).terminate_calls == 1


def test_sj_that_exited_is_not_terminated_at_the_deadline(rig):
    job_id = rig.run_job()
    rig.sj_report(job_id)
    rig.sj_exit(job_id, 0)

    rig.clock.advance(CFG.sj_end_timeout + 1)
    rig.run_due()

    assert rig.spawner.held("sj-terminate-") == []
    assert rig.sj(job_id).terminate_calls == 0


def test_failing_terminate_is_logged_and_the_exit_is_presumed(rig, monkeypatch, caplog):
    job_id = rig.run_job()
    monkeypatch.setattr(rig.sj(job_id), "terminate", _fail(RuntimeError("launcher API is not reachable")))
    rig.stop(job_id)
    rig.clock.advance(CFG.sj_stop_timeout)
    rig.run_due()

    rig.run_sj_threads()

    assert f"job {job_id}: cannot terminate the server job process: RuntimeError" in caplog.text
    assert rig.view(job_id).sj_live
    rig.clock.advance(CFG.sj_exit_confirm)
    assert rig.run_due() == 1 and rig.run_close() == 1
    assert rig.status(job_id) == ABORTED
    assert rig.meta(job_id)[SJ_EXIT]["presumed"] is True


def test_abort_after_sj_report_replies_already_ending(rig):
    job_id = rig.run_job()
    rig.sj_report(job_id)
    assert rig.runner.jobs_blocking_shutdown() == [job_id]

    result = rig.stop(job_id)

    assert result == StopResult(StopKind.ALREADY_ENDING, RUNNING, COMPLETED)
    # The server job process said that its run is over: it is killed now, off the caller's thread.
    assert rig.spawner.held("sj-terminate-") == [f"sj-terminate-{job_id}"]
    assert rig.sj(job_id).terminate_calls == 0
    assert rig.sent(SJ_ABORT) == []
    # The clients of a completed job keep their grace.
    assert rig.sent(ABORT) == []
    assert rig.runner.get_abort_jobs("site-1", [job_id]) == []
    assert rig.runner.jobs_blocking_shutdown() == []


def test_kill_by_server_after_report_is_not_a_post_run_error(rig):
    job_id = rig.run_job()
    rig.sj_report(job_id)
    for site in rig.sites:
        rig.client_report(site, job_id)
    rig.stop(job_id)

    rig.run_sj_threads()
    rig.run_close()

    assert rig.status(job_id) == COMPLETED
    exit_meta = rig.meta(job_id)[SJ_EXIT]
    # The exit code is that of the kill: it says nothing about the run that completed.
    assert exit_meta["code"] == JobReturnCode.ABORTED
    assert exit_meta["post_run_error"] == "terminated by the server after reporting completed"
    assert _job_events(rig, job_id) == [JOB_STARTED, JOB_COMPLETED]


def test_cleanup_terminate_follows_the_recorded_exit(rig):
    job_id = rig.run_job()
    rig.stop(job_id)

    rig.sj_exit(job_id, JobReturnCode.ABORTED)

    # The server job process ended by itself. For the launcher, terminate also releases what the launch made.
    assert rig.view(job_id).sj_exit.code == JobReturnCode.ABORTED
    assert rig.spawner.held("sj-terminate-") == [f"sj-terminate-{job_id}"]
    rig.run_sj_threads()
    assert rig.sj(job_id).terminate_calls == 1
    rig.timeline.assert_before("sj_exit", "terminate", job_id=job_id)
    rig.clock.advance(CFG.sj_stop_timeout + 1)
    rig.run_due()
    assert rig.spawner.held("sj-terminate-") == []


@pytest.mark.parametrize("ended_by", ["report", "crash"])
def test_job_that_ended_by_itself_gets_no_cleanup_terminate(rig, ended_by):
    job_id = rig.run_job()
    if ended_by == "report":
        _complete(rig, job_id)
    else:
        rig.sj_exit(job_id, 1)

    rig.run_close()

    assert rig.spawner.held("sj-terminate-") == []
    assert rig.sj(job_id).terminate_calls == 0


def test_unconfirmed_exit_is_presumed_after_the_confirm_wait(rig):
    rig.sj_exits_on_terminate = False
    job_id = rig.run_job()
    rig.stop(job_id)
    rig.clock.advance(CFG.sj_stop_timeout)
    assert rig.run_due() == 1
    rig.run_sj_threads()
    assert rig.sj(job_id).terminate_calls == 1

    rig.clock.advance(CFG.sj_exit_confirm - 0.1)
    assert rig.run_due() == 0
    assert rig.view(job_id).sj_live and rig.run_close() == 0

    rig.clock.advance(0.2)
    assert rig.run_due() == 1
    presumed_at = rig.wall()
    assert rig.run_close() == 1

    assert rig.status(job_id) == ABORTED
    assert rig.meta(job_id)[SJ_EXIT] == {"code": None, "time": presumed_at, "presumed": True, "post_run_error": None}
    assert rig.sj(job_id).terminate_calls == 1


def test_late_exit_of_retired_job_is_noop(rig):
    rig.sj_exits_on_terminate = False
    job_id = rig.run_job()
    rig.stop(job_id)
    rig.clock.advance(CFG.sj_stop_timeout)
    rig.run_due()
    rig.run_sj_threads()
    rig.clock.advance(CFG.sj_exit_confirm)
    rig.run_due()
    rig.run_close()
    assert rig.registry.views() == []
    stored, fired = rig.meta(job_id), list(rig.events.fired)

    rig.sj_exit(job_id, JobReturnCode.ABORTED)

    # The watcher delivers the exit of a job that is gone from the registry: nothing comes back.
    assert rig.spawner.held("sj-watch-") == []
    assert rig.registry.views() == []
    assert rig.meta(job_id) == stored
    assert rig.events.fired == fired
    assert rig.client_report("site-1", job_id, report={"participant_summary": b"{}"}) == RESOURCE_REPORT_NOT_EXPECTED


# The watcher of the server job process


@pytest.mark.parametrize(
    "code, status, reason",
    [
        (0, ABNORMAL, "server job exited without reporting its outcome"),
        (1, EXECUTION_EXCEPTION, "server job exited with code 1 without reporting its outcome"),
        (ProcessExitCode.INFRASTRUCTURE_ERROR, ABNORMAL, "server job infrastructure was lost"),
        (JobReturnCode.UNKNOWN, ABNORMAL, "server job process was lost"),
    ],
)
def test_watcher_applies_the_exit_code(rig, code, status, reason):
    job_id = rig.run_job()
    leftover = os.path.join(tempfile.gettempdir(), server_root_dir_prefix(rig.runner.workspace_root, job_id) + "x")
    os.makedirs(leftover)
    try:
        rig.sj_exit(job_id, code)

        # A job process that did not end by itself leaves its tensor offload folder to its parent.
        assert not os.path.exists(leftover)
    finally:
        if os.path.exists(leftover):
            os.rmdir(leftover)
    rig.run_close()

    assert rig.status(job_id) == status
    assert rig.meta(job_id)[END_CAUSE]["reason"] == reason
    assert rig.meta(job_id)[END_CAUSE]["source"] == CauseSource.SJ_EXIT.value
    stored_code = None if code == JobReturnCode.UNKNOWN else code
    assert rig.meta(job_id)[SJ_EXIT] == {
        "code": stored_code,
        "time": rig.wall(),
        "presumed": False,
        "post_run_error": None,
    }


class _FlakyHandle(FakeSJHandle):
    """A handle whose ``wait`` fails a number of times, as a launcher whose API is not reachable."""

    def __init__(self, timeline, job_id, failures):
        super().__init__(timeline, job_id)
        self.waits = 0
        self._failures = failures

    def wait(self):
        self.waits += 1
        if self.waits <= self._failures:
            raise RuntimeError("launcher API is not reachable")
        super().wait()


def test_watcher_retries_wait_failure(rig, caplog):
    job_id = rig.run_job()
    handle = _FlakyHandle(rig.timeline, job_id, failures=7)
    handle.exit(1)

    rig.runner._watch_sj(job_id, handle)

    assert handle.waits == 8
    assert rig.clock.sleeps == [1.0, 2.0, 4.0, 8.0, 16.0, WATCH_RETRY_MAX, WATCH_RETRY_MAX]
    # The job is not touched while its server job process cannot be observed, and ends by what is observed then.
    assert handle.terminate_calls == 0 and rig.sj(job_id).terminate_calls == 0
    assert rig.view(job_id).end_cause.status == RunStatus.FINISHED_EXECUTION_EXCEPTION
    assert f"job {job_id}: waiting for the server job failed: RuntimeError" in caplog.text


@pytest.mark.parametrize("gone", ["retired", "exit_recorded"])
def test_watcher_gives_up_when_nothing_is_left_to_watch(rig, gone):
    job_id = "no-such-job" if gone == "retired" else rig.run_job()
    if gone == "exit_recorded":
        rig.sj_exit(job_id, 1)
    handle = _FlakyHandle(rig.timeline, job_id, failures=1000)

    rig.runner._watch_sj(job_id, handle)

    assert handle.waits == 1
    assert rig.clock.sleeps == []


def test_watcher_that_cannot_be_started_is_started_again_later(rig, caplog):
    spawn, failures = rig.runner._spawn, [RuntimeError("can't start new thread")]

    def spawn_or_fail(name, target, *args):
        if name.startswith("sj-watch-") and failures:
            raise failures.pop()
        spawn(name, target, *args)

    rig.runner._spawn = spawn_or_fail

    job_id = rig.run_job()

    assert rig.status(job_id) == RUNNING
    assert rig.spawner.held("sj-watch-") == []
    assert f"job {job_id}: cannot watch the server job process: RuntimeError" in caplog.text
    assert rig.registry.next_deadline() == rig.clock.monotonic() + WATCH_RETRY_MAX
    rig.clock.advance(WATCH_RETRY_MAX)
    assert rig.run_due() == 1
    assert rig.spawner.held("sj-watch-") == [f"sj-watch-{job_id}"]


def _tensor_offload_engine(workspace_root):
    """The engine of a job process as the setup of its tensor offload folder reads it."""
    fobs_ctx = {}
    cell = SimpleNamespace(get_fobs_context=lambda: dict(fobs_ctx), update_fobs_context=fobs_ctx.update)
    workspace = SimpleNamespace(get_root_dir=lambda: str(workspace_root))
    return SimpleNamespace(run_manager=None, get_cell=lambda: cell, get_workspace=lambda: workspace)


def test_watcher_removes_only_the_tensor_offload_roots_that_the_exited_server_job_left(rig, monkeypatch, tmp_path):
    """A killed or fail-fast job process never runs its own cleanup; its parent reclaims the root."""
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    job_id = rig.run_job()
    this_server = _tensor_offload_engine(rig.runner.workspace_root)
    other_server = _tensor_offload_engine(tmp_path / "server_b")
    root_dir = Path(setup_tensor_disk_offload(engine=this_server, enabled=True, job_id=job_id).root_dir)
    (root_dir / "chunk_0.safetensors").write_bytes(b"accepted update")
    # Custom job ids can start with another job's id.
    other_job_root = Path(
        setup_tensor_disk_offload(engine=this_server, enabled=True, job_id=f"{job_id}_retry").root_dir
    )
    # Another server sharing this host and temp dir can run a job with the same custom id.
    other_server_root = Path(setup_tensor_disk_offload(engine=other_server, enabled=True, job_id=job_id).root_dir)
    # A Swarm client of the same job can share this host and temp dir.
    client_root = tmp_path / f"nvflare_tensor_offload_{job_id}_abc"
    client_root.mkdir()
    assert root_dir.exists()

    rig.sj_exit(job_id, ProcessExitCode.EXCEPTION)

    assert not root_dir.exists()
    assert other_job_root.exists() and other_server_root.exists() and client_root.exists()


@pytest.mark.parametrize("exit_at_launch", [ProcessExitCode.EXCEPTION, None], ids=["ended", "running"])
def test_launch_removes_the_tensor_offload_root_of_a_server_job_that_ended_during_it(
    rig, monkeypatch, tmp_path, exit_at_launch
):
    """No watcher is started for a server job process whose exit is read when its launch returns."""
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    rig.sj_exit_at_launch = exit_at_launch
    job_id = rig.submit()
    this_server = _tensor_offload_engine(rig.runner.workspace_root)
    root_dir = Path(setup_tensor_disk_offload(engine=this_server, enabled=True, job_id=job_id).root_dir)
    (root_dir / "chunk_0.safetensors").write_bytes(b"accepted update")
    other_job_root = Path(
        setup_tensor_disk_offload(engine=this_server, enabled=True, job_id=f"{job_id}_retry").root_dir
    )

    rig.admit()

    ended = exit_at_launch is not None
    assert (rig.view(job_id).sj_exit is not None) == ended
    assert rig.spawner.held("sj-watch-") == ([] if ended else [f"sj-watch-{job_id}"])
    assert root_dir.exists() != ended
    assert other_job_root.exists()


@pytest.mark.parametrize("exit_seen_by", ["watcher", "launch"])
def test_failing_removal_of_tensor_offload_leftovers_does_not_lose_the_exit(rig, monkeypatch, caplog, exit_seen_by):
    removals = []

    def fail(job_id):
        removals.append(job_id)
        raise OSError("busy")

    monkeypatch.setattr(rig.runner, "_remove_tensor_offload_leftovers", fail)
    if exit_seen_by == "launch":
        rig.sj_exit_at_launch = 1
    job_id = rig.run_job()
    if exit_seen_by == "watcher":
        rig.sj_exit(job_id, 1)

    assert removals == [job_id]
    assert rig.view(job_id).sj_exit.code == 1
    assert f"job {job_id}: cannot remove tensor offload leftovers: OSError" in caplog.text


# The finalizer


def test_finalizer_survives_failing_effect(rig, caplog):
    first, second = rig.run_job(), rig.run_job()
    rig.stop(first)
    rig.stop(second)
    spawn = rig.runner._spawn

    def spawn_or_fail(name, target, *args):
        if name == f"sj-terminate-{first}":
            raise RuntimeError("can't start new thread")
        spawn(name, target, *args)

    rig.runner._spawn = spawn_or_fail
    rig.clock.advance(CFG.sj_stop_timeout)

    assert rig.run_due() == 2

    assert f"job {first}: TerminateSJ failed: RuntimeError" in caplog.text
    assert rig.spawner.held("sj-terminate-") == [f"sj-terminate-{second}"]


def test_finalizer_serves_the_other_jobs_when_one_cannot_be_ticked(rig, monkeypatch, caplog):
    first, second = rig.run_job(), rig.run_job()
    rig.stop(first)
    rig.stop(second)
    apply = rig.registry.apply

    def apply_or_fail(job_id, event):
        if job_id == first:
            raise RuntimeError("bug")
        return apply(job_id, event)

    monkeypatch.setattr(rig.registry, "apply", apply_or_fail)
    rig.clock.advance(CFG.sj_stop_timeout)

    assert rig.run_due() == 2

    assert f"job {first}: cannot apply a deadline: RuntimeError: bug" in caplog.text
    assert rig.spawner.held("sj-terminate-") == [f"sj-terminate-{second}"]


def test_finalizer_loop_applies_deadlines_and_survives_a_failing_wait(rig, monkeypatch, caplog):
    job_id = rig.run_job()
    rig.stop(job_id)
    rig.clock.advance(CFG.sj_stop_timeout)
    waits = iter([RuntimeError("wait failed"), _EndOfTest()])
    wait_due = rig.registry.wait_due

    def scripted_wait():
        if rig.spawner.held("sj-terminate-"):
            raise next(waits)
        return wait_due()

    monkeypatch.setattr(rig.registry, "wait_due", scripted_wait)

    with pytest.raises(_EndOfTest):
        rig.runner._finalizer_loop()

    assert rig.spawner.held("sj-terminate-") == [f"sj-terminate-{job_id}"]
    assert rig.clock.sleeps == [jr.WORKER_ERROR_PAUSE]
    assert "cannot wait for the next job deadline: RuntimeError: wait failed" in caplog.text


def test_close_loop_closes_jobs_and_survives_a_failing_wait(rig, monkeypatch, caplog):
    job_id = rig.run_job()
    rig.sj_exit(job_id, 1)
    waits = iter([RuntimeError("wait failed"), _EndOfTest()])
    next_to_close = rig.registry.next_to_close

    def scripted_wait():
        if rig.registry.view(job_id) is None:
            raise next(waits)
        return next_to_close()

    monkeypatch.setattr(rig.registry, "next_to_close", scripted_wait)

    with pytest.raises(_EndOfTest):
        rig.runner._close_loop()

    assert rig.status(job_id) == EXECUTION_EXCEPTION
    assert rig.clock.sleeps == [jr.WORKER_ERROR_PAUSE]
    assert "cannot wait for the next job to close: RuntimeError: wait failed" in caplog.text


# The wait for the reports of the client sites


def test_completed_job_waits_for_reports_at_most_grace(rig):
    job_id = rig.run_job()
    rig.sj_report(job_id)
    reported_at = rig.clock.monotonic()
    rig.clock.advance(5.0)
    rig.sj_exit(job_id, 0)

    assert rig.run_close() == 0
    assert rig.view(job_id).phase is Phase.ENDING
    assert rig.registry.next_deadline() == reported_at + CFG.client_end_grace

    # The grace runs from the report of the server job process; nothing a site sends meanwhile moves it.
    rig.clock.advance(CFG.client_end_grace - 5.1)
    assert rig.heartbeat("site-1", [job_id]) == []
    assert rig.run_due() == 0 and rig.run_close() == 0
    rig.clock.advance(0.2)
    assert rig.run_due() == 1 and rig.run_close() == 1

    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, RUNNING, COMPLETED]
    assert _job_events(rig, job_id) == [JOB_STARTED, JOB_COMPLETED]
    assert rig.sent(ABORT) == []


def test_report_wait_ends_with_the_last_final_report(rig, monkeypatch):
    summaries = _summaries(rig, monkeypatch)
    job_id = rig.run_job()
    rig.sj_report(job_id)
    rig.sj_exit(job_id, 0)
    report = {"participant_summary": json.dumps(_participant_summary(job_id, "site-1")).encode()}

    assert rig.client_report("site-1", job_id, report=report) == RESOURCE_REPORT_ACCEPTED
    rig.client_report("site-2", job_id, final=False)
    assert rig.view(job_id).phase is Phase.ENDING and rig.run_close() == 0

    rig.client_report("site-2", job_id)
    assert rig.view(job_id).phase is Phase.ARCHIVING
    assert rig.run_close() == 1

    assert rig.status(job_id) == COMPLETED
    statuses = _statuses(summaries[0])
    assert (statuses["site-1"], statuses["site-2"]) == (None, "missing")


@pytest.mark.parametrize(
    "ended_by, status",
    [("abort", ABORTED), ("sj_failure_report", EXECUTION_EXCEPTION), ("sj_crash", EXECUTION_EXCEPTION)],
)
def test_no_report_wait_after_failure_or_abort(rig, monkeypatch, ended_by, status):
    summaries = _summaries(rig, monkeypatch)
    job_id = rig.run_job()
    if ended_by == "abort":
        rig.stop(job_id)
        rig.sj_exit(job_id, JobReturnCode.ABORTED)
    elif ended_by == "sj_failure_report":
        rig.sj_report(job_id, EndOutcome.EXECUTION_EXCEPTION, EndReason.RUNNER_FAILED, "workflow failed")
        rig.sj_exit(job_id, ProcessExitCode.EXCEPTION)
    else:
        rig.sj_exit(job_id, 1)

    # The job is closed as soon as its server job process is gone; reports that did not come are gaps.
    assert rig.view(job_id).phase is Phase.ARCHIVING
    assert rig.run_close() == 1
    assert rig.status(job_id) == status
    assert _statuses(summaries[0])["site-1"] == "missing"
    assert set(rig.told(ABORT, job_id)) == set(rig.sites)


def test_client_protected_until_final_report_or_grace(rig, monkeypatch):
    # Without resource statistics the close does not wait for the reports of the sites.
    monkeypatch.setattr(rig.runner.resource_stats, "start_job", _fail(OSError("unsafe path")))
    job_id = rig.run_job()

    def told_to_stop(site):
        abort_jobs = rig.runner.get_abort_jobs(site, [job_id, "job-of-another-server"])
        assert "job-of-another-server" in abort_jobs
        return job_id in abort_jobs

    assert not told_to_stop("site-1") and not told_to_stop("site-2")
    rig.sj_report(job_id)
    reported_at = rig.clock.monotonic()
    rig.client_report("site-1", job_id)
    assert told_to_stop("site-1") and not told_to_stop("site-2")

    rig.sj_exit(job_id, 0)
    assert rig.run_close() == 1
    # The job is published, and its record stays until the site that may still run its job process had its grace.
    assert rig.status(job_id) == COMPLETED
    assert rig.view(job_id).published
    assert rig.registry.next_deadline() == reported_at + CFG.client_end_grace
    rig.clock.advance(CFG.client_end_grace - 0.1)
    assert rig.run_due() == 0
    assert not told_to_stop("site-2")

    rig.clock.advance(0.2)
    assert told_to_stop("site-2")
    assert rig.run_due() == 1
    assert rig.registry.views() == []
    assert told_to_stop("site-2")
    assert rig.sent(ABORT) == []


@pytest.mark.parametrize("site_2", ["suspect", "disabled"])
def test_disabled_or_suspect_site_does_not_hold_the_close(rig, site_2):
    job_id = rig.run_job()
    if site_2 == "suspect":
        rig.heartbeat("site-2", [job_id])
        rig.heartbeat("site-2", [])
        assert rig.site_states(job_id) == {"site-2": RosterReason.JOB_NOT_LISTED}
    else:
        rig.runner._dispatch(job_id, SiteLost("site-2", RosterReason.CLIENT_DISABLED))
        assert rig.site_states(job_id) == {"site-2": RosterReason.CLIENT_DISABLED}
    rig.sj_report(job_id)
    rig.client_report("site-1", job_id)

    rig.sj_exit(job_id, 0)

    # No final report can be expected from a site that is not known to run the job.
    assert rig.view(job_id).phase is Phase.ARCHIVING
    assert rig.run_close() == 1
    assert rig.status(job_id) == COMPLETED


@pytest.mark.parametrize("loss", ["lost_report", "reregistered", "logout"])
def test_client_loss_after_completed_report_keeps_completed(rig, caplog, loss):
    job_id = rig.run_job()
    rig.sj_report(job_id)
    rig.sj_exit(job_id, 0)
    rig.client_report("site-1", job_id)

    with caplog.at_level(logging.INFO):
        if loss == "reregistered":
            rig.register("site-2")
        if loss == "logout":
            rig.logout("site-2")
            rig.sweep()
        else:
            assert rig.heartbeat("site-2", []) == []
    assert rig.runner.get_abort_jobs("site-2", [job_id]) == []

    # What happens to a site after the run completed changes nothing; its report is waited for until the grace.
    assert rig.view(job_id).phase is Phase.ENDING
    assert not [record for record in caplog.records if f"job {job_id}: site " in record.getMessage()]
    rig.clock.advance(CFG.client_end_grace)
    assert rig.run_due() == 1 and rig.run_close() == 1
    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, RUNNING, COMPLETED]
    assert rig.sent(ABORT) == []


# The close worker


def test_close_stages_run_in_order_and_are_not_repeated(rig, monkeypatch):
    _summaries(rig, monkeypatch)
    job_id = rig.run_job()
    remove_archive_sources, failures = jr.remove_archive_sources, [OSError("busy")]

    def remove_or_fail(workspace, jid):
        if failures:
            raise failures.pop()
        assert find_job_cert(rig.run_dir(jid)) is None
        remove_archive_sources(workspace, jid)
        rig.timeline.add("sources:removed", job_id=jid)

    retire_job_traffic = jr.retire_job_traffic

    def retire(cell, jid, participants):
        rig.timeline.add("traffic:retired", job_id=jid, participants=list(participants))
        retire_job_traffic(cell, jid, participants)

    monkeypatch.setattr(jr, "remove_archive_sources", remove_or_fail)
    monkeypatch.setattr(jr, "retire_job_traffic", retire)
    rig.stop(job_id)
    rig.sj_exit(job_id, JobReturnCode.ABORTED)

    assert rig.run_close() == 1
    # The archive is stored and its sources could not be removed: the final status has to wait.
    view = rig.view(job_id)
    assert (view.archive, view.stats_done, view.published) == (ArchiveState.STORED, True, False)
    assert rig.status(job_id) == RUNNING
    assert rig.meta(job_id)[ARCHIVE] == {"state": "stored", "detail": ""}
    assert rig.run_close() == 0
    rig.clock.advance(1.0)
    assert rig.run_close() == 1

    kinds = rig.timeline.kinds(job_id=job_id)
    assert kinds[kinds.index("stats:finalized") :] == [
        "stats:finalized",
        "data:workspace",
        "meta:archive",
        "sources:removed",
        "meta:archive",
        "meta:duration",
        f"store:{ABORTED}",
        "traffic:retired",
        f"event:{JOB_ABORTED}",
        f"event:{JOB_COMPLETED}",
    ]
    assert rig.timeline.details("traffic:retired") == [
        {"job_id": job_id, "participants": [{"name": "site-1"}, {"name": "site-2"}]}
    ]
    assert rig.meta(job_id)[ARCHIVE] == {"state": "done", "detail": ""}
    assert not os.path.exists(rig.run_dir(job_id))
    assert rig.registry.views() == []


@pytest.mark.parametrize("stage", ["archive", "cleanup"])
def test_archive_failure_budget_then_publish_without_archive(rig, monkeypatch, caplog, stage):
    summaries = _summaries(rig, monkeypatch)
    job_id = rig.run_job()
    rig.sj_exit(job_id, 1)
    attempts = []

    def fail(*args):
        attempts.append(args)
        raise OSError("store down")

    monkeypatch.setattr(jr, "archive_workspace" if stage == "archive" else "remove_archive_sources", fail)
    started = rig.clock.monotonic()
    failures = 0

    while True:
        assert rig.run_close() == 1
        if rig.view(job_id) is None:
            break
        failures += 1
        assert failures < 20
        # Each failed close is repeated after a pause that doubles up to its cap.
        pause = min(2.0 ** (failures - 1), CLOSE_RETRY_CAP)
        rig.clock.advance(pause - 0.1)
        assert rig.run_close() == 0
        rig.clock.advance(0.1)

    # The step is given up once it has failed for the retry budget; the job is published with what there is.
    assert rig.clock.monotonic() - started >= ARCHIVE_RETRY_BUDGET
    assert rig.clock.monotonic() - started < ARCHIVE_RETRY_BUDGET + 2 * CLOSE_RETRY_CAP
    assert len(attempts) == failures == 7
    # A close that is repeated does not finalize the resource statistics of the job again.
    assert len(summaries) == 1
    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, RUNNING, EXECUTION_EXCEPTION]
    assert _job_events(rig, job_id) == [JOB_STARTED, JOB_COMPLETED]
    assert os.path.isdir(rig.run_dir(job_id))
    kinds = rig.timeline.kinds(job_id=job_id)
    kept_failing = f"kept failing for {ARCHIVE_RETRY_BUDGET:g} seconds"
    if stage == "archive":
        assert rig.meta(job_id)[ARCHIVE] == {"state": "failed", "detail": "OSError: store down"}
        assert "data:workspace" not in kinds
        gave_up = (
            f"job {job_id}: archiving the workspace {kept_failing}; "
            f"the job is published without archive, its run folder is kept: {rig.run_dir(job_id)}"
        )
    else:
        assert rig.meta(job_id)[ARCHIVE] == {"state": "stored", "detail": "OSError: store down"}
        assert kinds.count("data:workspace") == 1
        gave_up = (
            f"job {job_id}: removing the archived workspace {kept_failing}; "
            f"the job is published with the stored archive, left on disk: {os.path.realpath(rig.run_dir(job_id))}"
        )
    assert f"job {job_id}: closing the job failed at stage '{stage}': OSError: store down" in caplog.text
    # The close says once, when it publishes, that it stopped repeating the step and what that leaves behind.
    errors = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]
    assert [text for text in errors if "kept failing" in text] == [gave_up]


@pytest.mark.parametrize(
    "stage, launched, step",
    [
        ("prepare", True, "preparing the close"),
        ("prepare", False, "preparing the close"),
        ("stats", True, "finalizing the resource statistics"),
    ],
)
def test_give_up_line_names_the_step_that_kept_failing(rig, monkeypatch, caplog, stage, launched, step):
    job_id = rig.submit()
    if not launched:
        rig.launch_error = RuntimeError("missing image")
    rig.admit()
    if launched:
        rig.sj_exit(job_id, 1)
    new_context, apply = rig.engine.new_context, rig.registry.apply

    def no_context_while_the_close_is_repeated():
        view = rig.view(job_id)
        if view is not None and view.archive is ArchiveState.NONE:
            raise RuntimeError("bug")
        return new_context()

    def no_record_of_the_finalized_statistics(jid, event):
        if isinstance(event, CloseProgress) and event.stats_done:
            raise RuntimeError("bug")
        return apply(jid, event)

    if stage == "prepare":
        monkeypatch.setattr(rig.engine, "new_context", no_context_while_the_close_is_repeated)
    else:
        monkeypatch.setattr(rig.registry, "apply", no_record_of_the_finalized_statistics)
    failures = 0

    while rig.view(job_id) is not None:
        assert rig.run_close() == 1
        failures += 1
        assert failures < 20
        rig.clock.advance(CLOSE_RETRY_CAP)

    assert rig.status(job_id) == (EXECUTION_EXCEPTION if launched else FAILED_TO_RUN)
    assert rig.meta(job_id)[ARCHIVE] == {"state": "failed", "detail": "RuntimeError: bug"}
    assert f"job {job_id}: closing the job failed at stage '{stage}': RuntimeError: bug" in caplog.text
    # A job that ended before its server job process was launched has no run folder that could be kept.
    assert os.path.isdir(rig.run_dir(job_id)) == launched
    kept = f", its run folder is kept: {rig.run_dir(job_id)}" if launched else ""
    errors = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]
    assert [text for text in errors if "kept failing" in text] == [
        f"job {job_id}: {step} kept failing for {ARCHIVE_RETRY_BUDGET:g} seconds; "
        f"the job is published without archive{kept}"
    ]


def test_unsupported_platform_is_skipped_without_retry(rig, monkeypatch, caplog):
    job_id = rig.run_job()
    rig.sj_exit(job_id, 1)
    monkeypatch.setattr(jr, "archive_workspace", _fail(ArchivePlatformUnsupported("no dir_fd")))

    assert rig.run_close() == 1

    assert rig.status(job_id) == EXECUTION_EXCEPTION
    assert rig.meta(job_id)[ARCHIVE] == {"state": "skipped", "detail": ""}
    assert os.path.isdir(rig.run_dir(job_id))
    assert f"Cannot archive workspace for finished job ({job_id}) on this platform" in caplog.text
    assert rig.registry.views() == []


def test_failing_archive_of_one_job_does_not_hold_another(rig, monkeypatch):
    first, second = rig.run_job(), rig.run_job()
    archive_workspace = jr.archive_workspace

    def fail_the_first(job_manager, workspace, job_id, *args):
        if job_id == first:
            raise OSError("store down")
        return archive_workspace(job_manager, workspace, job_id, *args)

    monkeypatch.setattr(jr, "archive_workspace", fail_the_first)
    rig.sj_exit(first, 1)
    rig.sj_exit(second, 1)

    assert rig.run_close() == 2

    assert rig.status(first) == RUNNING
    assert rig.status(second) == EXECUTION_EXCEPTION


def test_close_worker_archives_with_the_participants_of_the_job(rig, monkeypatch):
    rig.transport.refuse(f"cp:{TrainingTopic.DEPLOY}", "site-2", "no space")
    job_id = rig.run_job()
    archive_workspace, calls = jr.archive_workspace, []

    def record(job_manager, workspace, jid, client_names, fl_ctx):
        calls.append((job_manager, workspace, jid, client_names, fl_ctx.get_prop(FLContextKey.CURRENT_JOB_ID)))
        return archive_workspace(job_manager, workspace, jid, client_names, fl_ctx)

    monkeypatch.setattr(jr, "archive_workspace", record)
    rig.sj_exit(job_id, 1)

    rig.run_close()

    assert calls == [(rig.store, rig.workspace, job_id, {"site-1"}, job_id)]


@pytest.mark.parametrize("stored", [DISPATCHED, RUNNING])
def test_publish_is_a_cas_from_dispatched_or_running(rig, stored):
    job_id = rig.submit()
    if stored == DISPATCHED:
        rig.during("start_clients", lambda: rig.sj_exit(job_id, 1))
    rig.admit()
    if stored == RUNNING:
        rig.sj_exit(job_id, 1)
    assert rig.status(job_id) == stored
    rig.store.fail_next("transition_status", OSError("store down"))

    assert rig.run_close() == 1

    # The status write failed: nothing is announced, and the write is repeated without a second archive.
    assert rig.status(job_id) == stored
    assert not rig.view(job_id).published
    assert JOB_COMPLETED not in rig.events.of(job_id) and JOB_ABORTED not in rig.events.of(job_id)
    rig.clock.advance(1.0)
    assert rig.run_close() == 1
    assert rig.history(job_id)[-2:] == [stored, EXECUTION_EXCEPTION]
    assert rig.timeline.kinds(job_id=job_id).count("data:workspace") == 1
    assert rig.meta(job_id)[ARCHIVE] == {"state": "done", "detail": ""}


def test_job_whose_status_is_no_longer_running_is_closed_all_the_same(rig, monkeypatch, caplog):
    job_id = rig.run_job()
    rig.sj_exit(job_id, 1)
    writes = []

    def refuse(jid, expected, new, fl_ctx, extra_meta=None):
        writes.append((jid, expected, new, sorted(extra_meta)))
        return False

    monkeypatch.setattr(rig.store._manager, "transition_status", refuse)

    assert rig.run_close() == 1

    assert writes == [
        (
            job_id,
            (RunStatus.DISPATCHED, RunStatus.RUNNING),
            RunStatus.FINISHED_EXECUTION_EXCEPTION,
            [ARCHIVE, END_CAUSE, SJ_EXIT],
        )
    ]
    assert f"job {job_id}: status was not DISPATCHED or RUNNING when the job was closed" in caplog.text
    assert rig.registry.views() == []
    assert _job_events(rig, job_id) == [JOB_STARTED, JOB_COMPLETED]


@pytest.mark.parametrize("failing", ["view", "context"])
def test_close_worker_always_ends_in_published_or_failed(rig, monkeypatch, caplog, failing):
    job_id = rig.run_job()
    rig.sj_exit(job_id, 1)
    target = rig.registry if failing == "view" else rig.engine
    name = "view" if failing == "view" else "new_context"
    call, failures = getattr(target, name), [RuntimeError("bug")]

    def fail_once(*args):
        if failures:
            raise failures.pop()
        return call(*args)

    monkeypatch.setattr(target, name, fail_once)

    assert rig.run_close() == 1

    # The close failed before it did anything: the job goes back into the queue of the close worker.
    assert f"job {job_id}: closing the job failed at stage 'prepare': RuntimeError: bug" in caplog.text
    assert rig.status(job_id) == RUNNING
    assert rig.run_close() == 0
    rig.clock.advance(1.0)
    assert rig.run_close() == 1
    assert rig.status(job_id) == EXECUTION_EXCEPTION


def test_job_without_record_cannot_be_closed(rig, caplog):
    rig.runner._close_one("no-such-job")

    assert "job no-such-job: closing the job failed at stage 'prepare'" in caplog.text
    assert rig.registry.views() == []


def test_close_worker_survives_a_failed_close_that_it_cannot_record(rig, monkeypatch, caplog):
    first, second = rig.run_job(), rig.run_job()
    rig.sj_exit(first, 1)
    rig.sj_exit(second, 1)
    archive_workspace, apply = jr.archive_workspace, rig.registry.apply

    def fail_the_first(job_manager, workspace, job_id, *args):
        if job_id == first:
            raise OSError("store down")
        return archive_workspace(job_manager, workspace, job_id, *args)

    def apply_or_fail(job_id, event):
        if isinstance(event, CloseFailed):
            raise RuntimeError("bug")
        return apply(job_id, event)

    monkeypatch.setattr(jr, "archive_workspace", fail_the_first)
    monkeypatch.setattr(rig.registry, "apply", apply_or_fail)

    assert rig.run_close() == 2

    assert f"job {first}: cannot record the failed close: RuntimeError: bug" in caplog.text
    assert rig.status(second) == EXECUTION_EXCEPTION


def test_failing_step_after_the_final_status_is_not_repeated(rig, monkeypatch, caplog):
    rig.transport.refuse(START, "site-2", "no gpu")
    job_id = rig.run_job()
    rig.transport.fail(DELETE_RUN, RuntimeError("cell closed"))
    monkeypatch.setattr(jr, "retire_job_traffic", _fail(RuntimeError("counter unavailable")))
    monkeypatch.setattr(rig.runner.resource_stats, "forget_job", _fail(RuntimeError("bug")))
    rig.runner.admission._wake.clear()
    rig.stop(job_id)
    rig.sj_exit(job_id, JobReturnCode.ABORTED)

    assert rig.run_close() == 1

    assert f"job {job_id}: cannot retire the message traffic: RuntimeError: counter unavailable" in caplog.text
    assert f"job {job_id}: cannot forget the resource statistics: RuntimeError: bug" in caplog.text
    assert f"job {job_id}: cannot remove the deployed app from the sites that never ran the job" in caplog.text
    assert rig.told(DELETE_RUN, job_id) == ["site-2"]
    # Each step is on its own: the job events fire and job admission is told that a job ended.
    assert _job_events(rig, job_id) == [JOB_STARTED, JOB_ABORTED, JOB_COMPLETED]
    assert rig.runner.admission._wake.is_set()
    assert rig.registry.views() == [] and rig.run_close() == 0


def test_boot_record_is_closed_without_statistics_or_events(rig, monkeypatch):
    summaries = _summaries(rig, monkeypatch)
    discarded = []
    monkeypatch.setattr(rig.runner.resource_stats, "discard_run_artifacts", discarded.append)
    # A job as a server parent finds it at its start: stored as running with an end cause, tracked by nobody.
    cause = EndCause(RunStatus.FINISHED_COMPLETED, "workflows_done", CauseSource.SJ_REPORT, rig.wall())
    job_id = rig.store.add(RunStatus.RUNNING, **cause.to_meta(), **archive_meta(ArchiveState.NONE))
    os.makedirs(rig.run_dir(job_id))
    job = rig.store.get_job(job_id, FLContext())
    record = JobRecord.at_boot(job, RunStatus.RUNNING, cause, ArchiveState.NONE, rig.clock.monotonic())
    assert rig.registry.insert_boot(record)

    assert rig.run_close() == 1

    assert rig.history(job_id) == [RUNNING, COMPLETED]
    assert "data:workspace" in rig.timeline.kinds(job_id=job_id)
    assert not os.path.exists(rig.run_dir(job_id))
    # The reports that the earlier server parent accepted are gone with it; no component here saw the job start.
    assert discarded == [rig.run_dir(job_id)] and summaries == []
    assert rig.events.fired == []
    assert rig.transport.sent() == []
    assert rig.registry.views() == []


# Resource statistics of the server job process


@pytest.mark.parametrize(
    "traffic", [None, {"sent_bytes": 0, "received_bytes": 0}, {"sent_bytes": 1024, "received_bytes": 512}]
)
def test_resource_handoff_is_bound_to_the_launch_generation(rig, monkeypatch, traffic):
    summaries = _summaries(rig, monkeypatch)
    job_id = rig.run_job()
    generation = rig.view(job_id).generation
    path = terminal_handoff_path(rig.run_dir(job_id), launch_generation=generation)
    archived_with_the_handoff = _exists_at_archive(monkeypatch, path)
    if traffic is not None:
        handoff = _participant_summary(job_id, "server")
        handoff["resource_utilization"]["message_traffic"] = traffic
        assert write_terminal_handoff(rig.run_dir(job_id), handoff, launch_generation=generation) == path

    rig.sj_exit(job_id, 1)
    rig.run_close()

    server = next(entry for entry in summaries[0]["participants"] if entry["participant_name"] == "server")
    assert "status" not in server
    if traffic is None:
        assert server["resource_capacity"] == {"status": "unavailable"}
        assert {"metric": "resource_capacity", "code": "observation_incomplete"} in server["issues"]
        assert server["resource_utilization"]["message_traffic"] == {"status": "unavailable"}
        assert {"metric": "message_traffic", "code": "observation_incomplete"} in server["issues"]
    else:
        assert server["duration_seconds"] == 2
        assert server["resource_utilization"]["message_traffic"] == traffic
        assert server["issues"] == []
    # The file is used up: it does not go into the archive of the run folder.
    assert archived_with_the_handoff == [False]


def test_handoff_of_another_launch_is_never_used(rig, monkeypatch):
    summaries = _summaries(rig, monkeypatch)
    monkeypatch.setattr(jr, "remove_archive_sources", lambda workspace, job_id: None)
    job_id = rig.run_job()
    handoff = _participant_summary(job_id, "server")
    handoff["resource_utilization"]["cpu_consumed"] = {"cpu_seconds": 99}
    # Neither the file of an earlier launch nor one without launch generation belongs to this server job.
    old_path = write_terminal_handoff(rig.run_dir(job_id), handoff, launch_generation="old-launch")
    unbound_path = old_path.with_name("terminal_handoff.json")
    unbound_path.write_text(json.dumps(handoff))

    rig.sj_exit(job_id, 1)
    rig.run_close()

    server = next(entry for entry in summaries[0]["participants"] if entry["participant_name"] == "server")
    assert "duration_seconds" not in server
    assert server["resource_utilization"]["cpu_consumed"] == {"status": "unavailable"}
    assert old_path.exists() and unbound_path.exists()


@pytest.mark.parametrize("failure", ["assembly", "serialization"])
def test_bad_server_handoff_preserves_client_reports(rig, monkeypatch, caplog, failure):
    summaries = _summaries(rig, monkeypatch)
    job_id = rig.run_job()
    client = _participant_summary(job_id, "site-1")
    report = {"participant_summary": json.dumps(client).encode()}
    assert rig.client_report("site-1", job_id, final=False, report=report) == RESOURCE_REPORT_ACCEPTED
    generation = rig.view(job_id).generation
    handoff = {**_participant_summary(job_id, "server"), "launch_generation": generation}
    path = write_terminal_handoff(rig.run_dir(job_id), handoff, launch_generation=generation)
    if failure == "assembly":
        del handoff["issues"]
    else:
        handoff["resource_utilization"]["cpu_consumed"]["cpu_seconds"] = float("inf")
    path.write_text(json.dumps(handoff))
    archived_with_the_handoff = _exists_at_archive(monkeypatch, path)

    rig.sj_exit(job_id, 1)
    rig.run_close()

    entries = {entry["participant_name"]: entry for entry in summaries[0]["participants"]}
    assert entries["site-1"]["resource_utilization"] == client["resource_utilization"]
    assert "status" not in entries["site-1"]
    assert entries["site-1"]["reported_at"] == client["reported_at"]
    assert entries["server"]["status"] == "missing"
    assert f"Failed to collect server resource statistics for job ({job_id})" in caplog.text
    # A file that cannot be used is removed all the same: it does not go into the archive of the run folder.
    assert archived_with_the_handoff == [False]
    assert rig.status(job_id) == EXECUTION_EXCEPTION


def test_server_resource_report_that_is_not_accepted_is_logged(rig, monkeypatch, caplog):
    job_id = rig.run_job()
    accept_resource_report = rig.runner.resource_stats.accept_resource_report

    def conflict_for_the_server(jid, participant, report):
        return "conflict" if participant == "server" else accept_resource_report(jid, participant, report)

    monkeypatch.setattr(rig.runner.resource_stats, "accept_resource_report", conflict_for_the_server)
    rig.sj_exit(job_id, 1)

    assert rig.run_close() == 1

    assert f"Server resource report for job ({job_id}) was conflict" in caplog.text
    assert rig.status(job_id) == EXECUTION_EXCEPTION


def test_failed_statistics_finalization_does_not_change_the_close(rig, monkeypatch, caplog):
    job_id = rig.run_job()
    discarded = []
    monkeypatch.setattr(rig.runner.resource_stats, "finalize_job", _fail(OSError("disk full")))

    def discard(jid):
        discarded.append(jid)
        raise OSError("still full")

    monkeypatch.setattr(rig.runner.resource_stats, "discard_job_artifacts", discard)
    rig.stop(job_id)
    rig.sj_exit(job_id, JobReturnCode.ABORTED)

    assert rig.run_close() == 1

    assert discarded == [job_id]
    assert f"Failed to finalize resource statistics for job ({job_id}): OSError: disk full" in caplog.text
    assert f"Failed to discard incomplete resource statistics for job ({job_id}): OSError: still full" in caplog.text
    assert rig.status(job_id) == ABORTED
    assert "data:workspace" in rig.timeline.kinds(job_id=job_id)
    assert _job_events(rig, job_id) == [JOB_STARTED, JOB_ABORTED, JOB_COMPLETED]


# Job events


@pytest.mark.parametrize(
    "end_path, status, events",
    [
        ("completed", COMPLETED, [JOB_STARTED, JOB_COMPLETED]),
        ("sj_failure_report", EXECUTION_EXCEPTION, [JOB_STARTED, JOB_COMPLETED]),
        ("sj_crash", ABNORMAL, [JOB_STARTED, JOB_COMPLETED]),
        ("stop_while_running", ABORTED, [JOB_STARTED, JOB_ABORTED, JOB_COMPLETED]),
        ("failed_start", FAILED_TO_RUN, [JOB_ABORTED]),
        ("stop_during_start", ABORTED, [JOB_ABORTED]),
        ("sj_exit_before_running", EXECUTION_EXCEPTION, [JOB_ABORTED]),
        ("completed_before_running", COMPLETED, [JOB_ABORTED]),
        ("queued_abort", ABORTED, []),
    ],
)
def test_job_events_per_end_path(rig, end_path, status, events):
    job_id = rig.submit()
    if end_path == "failed_start":
        rig.launch_error = RuntimeError("missing image")
    elif end_path == "stop_during_start":
        rig.during("start_clients", lambda: rig.stop(job_id))
    elif end_path == "sj_exit_before_running":
        rig.during("start_clients", lambda: rig.sj_exit(job_id, 1))
    elif end_path == "completed_before_running":

        def complete_and_lose_the_store():
            _complete(rig, job_id)
            rig.store.fail_next("transition_status", RuntimeError("store down"))

        rig.during("start_clients", complete_and_lose_the_store)
    elif end_path == "queued_abort":
        rig.stop(job_id)
    rig.admit()

    if end_path == "completed":
        _complete(rig, job_id)
    elif end_path == "sj_failure_report":
        rig.sj_report(job_id, EndOutcome.EXECUTION_EXCEPTION, EndReason.RUNNER_FAILED)
        rig.sj_exit(job_id, ProcessExitCode.EXCEPTION)
    elif end_path == "sj_crash":
        rig.sj_exit(job_id, 0)
    elif end_path == "stop_while_running":
        rig.stop(job_id)
    if job_id in rig.server_jobs:
        rig.sj_exit(job_id, JobReturnCode.ABORTED)
    with ThreadGroup() as threads:
        closer = threads.start(rig.run_close).name

    assert rig.status(job_id) == status
    assert _job_events(rig, job_id) == events
    # The events of the end of a job are fired by the thread that closes it, once its final status is stored;
    # none by the thread that admitted or stopped the job, which fires the events of its start.
    fired_by = [(event, thread) for event, fired_for, thread in rig.events.fired if fired_for == job_id]
    assert fired_by == [
        (event, closer if event in (JOB_ABORTED, JOB_COMPLETED) else threading.current_thread().name)
        for event in rig.events.of(job_id)
    ]
    for event in events:
        if event != JOB_STARTED:
            rig.timeline.assert_before(f"store:{status}", f"event:{event}", job_id=job_id)


@pytest.mark.parametrize("handler_changes_current_job", [False, True])
def test_terminal_events_carry_job_id(rig, monkeypatch, handler_changes_current_job):
    job_id = rig.run_job()
    seen, current_jobs, changed_to = [], [], []
    handle_event = rig.events.handle_event

    def record(event_type, fl_ctx):
        if event_type in (JOB_ABORTED, JOB_COMPLETED):
            seen.append((event_type, get_event_job_id(fl_ctx), dict(fl_ctx.get_prop(FLContextKey.EVENT_DATA))))
            current_jobs.append(fl_ctx.get_prop(FLContextKey.CURRENT_JOB_ID))
            if handler_changes_current_job:
                # What a handler does to the current job of its context reaches neither this event nor the next.
                fl_ctx.set_prop(FLContextKey.CURRENT_JOB_ID, "another-job", sticky=False)
                changed_to.append(fl_ctx.get_prop(FLContextKey.CURRENT_JOB_ID))
        handle_event(event_type, fl_ctx)

    monkeypatch.setattr(rig.events, "handle_event", record)
    rig.stop(job_id)
    rig.sj_exit(job_id, JobReturnCode.ABORTED)

    rig.run_close()

    data = {JobMetaKey.JOB_ID.value: job_id}
    assert seen == [(JOB_ABORTED, job_id, data), (JOB_COMPLETED, job_id, data)]
    # The event dispatcher catches what a handler raises, so the change of each handler is checked here.
    assert changed_to == (["another-job", "another-job"] if handler_changes_current_job else [])
    # The context that each event is fired with names the job as its current job.
    assert current_jobs == [job_id, job_id]


def test_job_started_precedes_terminal_events(make_rig):
    rig = make_rig(max_jobs=1)
    job_id = rig.run_job()
    assert rig.scheduler.scheduled_jobs == [job_id]
    rig.runner.admission._wake.clear()

    _complete(rig, job_id)
    rig.run_close()

    assert _job_events(rig, job_id) == [JOB_STARTED, JOB_COMPLETED]
    rig.timeline.assert_before(f"event:{JOB_STARTED}", f"event:{JOB_COMPLETED}", job_id=job_id)
    # The scheduler has its slot back when job admission is told to look for the next job.
    assert rig.scheduler.scheduled_jobs == []
    assert rig.runner.admission._wake.is_set()
    follower = rig.run_job()
    assert rig.status(follower) == RUNNING


# Retirement


def test_retired_record_leaves_nothing(rig):
    job_id = rig.run_job()
    rig.cell.traffic = {
        f"server.{job_id}": {"sent": 1},
        f"site-1.{job_id}": {"sent": 2},
        "server.another-job": {"sent": 3},
        "site-1": {"sent": 4},
    }

    _complete(rig, job_id)
    rig.run_close()

    assert rig.status(job_id) == COMPLETED
    assert rig.registry.views() == []
    assert rig.registry.next_deadline() is None
    assert rig.runner.unpublished_job_ids() == []
    assert not rig.runner.is_server_job_reachable(job_id)
    assert rig.cell.traffic == {"server.another-job": {"sent": 3}, "site-1": {"sent": 4}}
    assert rig.client_report("site-1", job_id, report={"participant_summary": b"{}"}) == RESOURCE_REPORT_NOT_EXPECTED
    assert rig.sent(ABORT) == [] and rig.sent(DELETE_RUN) == []


def test_success_path_logs_have_no_failure_tokens(rig, caplog):
    caplog.set_level(logging.DEBUG)
    job_id = rig.run_job()

    _complete(rig, job_id)
    rig.run_close()

    assert rig.status(job_id) == COMPLETED
    runner_log = "\n".join(
        record.getMessage() for record in caplog.records if record.name.startswith("nvflare.private.fed.server.job_")
    )
    assert f"job {job_id}: finished as {COMPLETED}" in runner_log
    assert "EXECUTION_EXCEPTION" not in runner_log and "Traceback" not in runner_log
    assert not [
        record for record in caplog.records if record.levelno >= logging.ERROR and job_id in record.getMessage()
    ]
