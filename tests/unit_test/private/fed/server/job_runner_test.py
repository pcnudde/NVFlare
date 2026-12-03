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

"""The job runner as its callers see it: stop requests, the shutdown guard, the queries of the admin commands
and the messages of the server job process and of the client sites."""

import decimal
import json
import logging
import threading
import uuid
from unittest.mock import MagicMock

import pytest

import nvflare
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import AdminCommandNames, ConfigVarName, FLContextKey, SystemConfigs
from nvflare.apis.fl_context import FLContext, FLContextManager
from nvflare.apis.job_def import JobMetaKey, RunStatus
from nvflare.apis.job_launcher_spec import JobReturnCode
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.fuel.f3.cellnet.defs import ReturnCode as CellReturnCode
from nvflare.fuel.utils.config_service import ConfigService
from nvflare.private.defs import ClientEndReason, JobProcessReplyKey, TrainingTopic
from nvflare.private.fed.resource_stats.coordinator import (
    RESOURCE_REPORT_ACCEPTED,
    RESOURCE_REPORT_DUPLICATE,
    RESOURCE_REPORT_NOT_EXPECTED,
    RESOURCE_REPORT_NOT_PROVIDED,
    RESOURCE_REPORT_SERVER_ERROR,
)
from nvflare.private.fed.server.job_admission import PassResult
from nvflare.private.fed.server.job_archive import archive_meta
from nvflare.private.fed.server.job_record import (
    ArchiveState,
    CauseSource,
    EndCause,
    JobRecord,
    LifecycleConfig,
    Phase,
    SiteLost,
    SiteSuspected,
    StopKind,
    StopResult,
    StopSource,
)
from nvflare.private.fed.server.job_roster import Liveness, RosterKey, RosterReason
from nvflare.private.fed.utils.end_cause import EndOutcome, EndReason
from nvflare.private.fed.utils.fed_utils import job_process_version_error
from tests.job_lifecycle_test_utils import RunnerRig, Spawner
from tests.resource_stats_report_test_utils import _participant_summary
from tests.timing_utils import WAIT_TIMEOUT

# The runner reads a manual clock: a wait that the code under test should not make would never end by itself.
pytestmark = pytest.mark.timeout(3 * WAIT_TIMEOUT)

jr = RunnerRig.runner_module

CHECK = f"cp:{TrainingTopic.CHECK_RESOURCE}"
CANCEL = f"cp:{TrainingTopic.CANCEL_RESOURCE}"
DEPLOY = f"cp:{TrainingTopic.DEPLOY}"
START = f"cp:{TrainingTopic.START_JOB}"
ABORT = f"cp:{TrainingTopic.ABORT}"
SJ_ABORT = f"sj:{AdminCommandNames.ABORT}"

SUBMITTED = RunStatus.SUBMITTED.value
DISPATCHED = RunStatus.DISPATCHED.value
RUNNING = RunStatus.RUNNING.value
COMPLETED = RunStatus.FINISHED_COMPLETED.value
ABORTED = RunStatus.FINISHED_ABORTED.value
EXECUTION_EXCEPTION = RunStatus.FINISHED_EXECUTION_EXCEPTION.value
ABNORMAL = RunStatus.FINISHED_ABNORMAL.value
FAILED_TO_RUN = RunStatus.FAILED_TO_RUN.value
ABANDONED = RunStatus.ABANDONED.value

END_CAUSE = JobMetaKey.END_CAUSE.value
SJ_EXIT = JobMetaKey.SJ_EXIT.value

CFG = LifecycleConfig()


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


@pytest.fixture
def clean_config():
    """The config service without sections and without cached values, before and after the test."""
    ConfigService.reset()
    yield
    ConfigService.reset()


def _without_statistics(rig, monkeypatch):
    """Jobs of the rig get no resource statistics, so their close does not wait for the reports of the sites."""

    def unavailable(*args):
        raise OSError("unsafe path")

    monkeypatch.setattr(rig.runner.resource_stats, "start_job", unavailable)


def _sent_to_server_jobs(rig):
    return [told for told in rig.sent() if told["kind"].startswith("sj:")]


# Stop requests


def _queued(rig, monkeypatch):
    job_id = rig.submit()
    return job_id, rig.stop(job_id), StopResult(StopKind.ABORTED_BEFORE_START, ABORTED, ABORTED)


def _in_step(step):
    def during_the_step(rig, monkeypatch):
        job_id, results = rig.submit(), []
        rig.during(step, lambda: results.append(rig.stop(job_id)))
        rig.admit()
        return job_id, results[0], StopResult(StopKind.STOP_ACCEPTED, DISPATCHED, ABORTED)

    return during_the_step


def _running(rig, monkeypatch):
    job_id = rig.run_job()
    return job_id, rig.stop(job_id), StopResult(StopKind.STOP_ACCEPTED, RUNNING, ABORTED)


def _stopped(rig, monkeypatch):
    job_id = rig.run_job()
    rig.stop(job_id, StopSource.SERVER_SHUTDOWN, "server shutdown")
    return job_id, rig.stop(job_id), StopResult(StopKind.ALREADY_ENDING, RUNNING, ABORTED)


def _ended_by_itself(rig, monkeypatch):
    job_id = rig.run_job()
    rig.sj_report(job_id, EndOutcome.EXECUTION_EXCEPTION, EndReason.RUNNER_FAILED)
    return job_id, rig.stop(job_id), StopResult(StopKind.ALREADY_ENDING, RUNNING, EXECUTION_EXCEPTION)


def _closing(rig, monkeypatch):
    job_id = rig.run_job()
    rig.sj_exit(job_id, 1)
    assert rig.view(job_id).phase is Phase.ARCHIVING
    return job_id, rig.stop(job_id), StopResult(StopKind.ALREADY_ENDING, RUNNING, EXECUTION_EXCEPTION)


def _published(rig, monkeypatch):
    _without_statistics(rig, monkeypatch)
    job_id = rig.run_job()
    rig.sj_report(job_id)
    rig.sj_exit(job_id, 0)
    rig.run_close()
    # The record of a completed job stays while a site may still run its job process.
    assert rig.view(job_id).phase is Phase.DONE
    return job_id, rig.stop(job_id), StopResult(StopKind.ALREADY_FINISHED, COMPLETED, COMPLETED)


def _finished(rig, monkeypatch):
    job_id = rig.run_job()
    rig.sj_exit(job_id, 1)
    rig.run_close()
    assert rig.view(job_id) is None
    return job_id, rig.stop(job_id), StopResult(StopKind.ALREADY_FINISHED, EXECUTION_EXCEPTION, EXECUTION_EXCEPTION)


def _missing(rig, monkeypatch):
    job_id = str(uuid.uuid4())
    return job_id, rig.stop(job_id), StopResult(StopKind.NO_SUCH_JOB, None, None)


@pytest.mark.parametrize(
    "job_is",
    [
        _missing,
        _queued,
        _in_step("deploy"),
        _in_step("launch_sj"),
        _in_step("start_clients"),
        _running,
        _stopped,
        _ended_by_itself,
        _closing,
        _published,
        _finished,
    ],
    ids=[
        "missing",
        "queued",
        "deploying",
        "launching",
        "starting",
        "running",
        "ending_after_a_stop",
        "ending_by_itself",
        "closing",
        "published",
        "finished",
    ],
)
def test_request_stop_answer_per_phase(rig, monkeypatch, job_is):
    job_id, result, expected = job_is(rig, monkeypatch)

    assert result == expected

    stored = rig.meta(job_id)
    if expected.kind in (StopKind.ABORTED_BEFORE_START, StopKind.STOP_ACCEPTED):
        # The stop is the end cause of the job, and it is stored when the request is answered.
        assert stored[END_CAUSE] == {
            "status": ABORTED,
            "reason": "aborted by admin",
            "source": CauseSource.ADMIN_ABORT.value,
            "time": rig.wall(),
        }
    elif stored is not None:
        assert (stored[END_CAUSE] or {}).get("source") != CauseSource.ADMIN_ABORT.value
    if expected.kind is StopKind.ABORTED_BEFORE_START:
        assert rig.registry.views() == [] and rig.events.fired == []
    if expected.kind is StopKind.STOP_ACCEPTED:
        assert rig.view(job_id).stop_requested


def test_abort_of_a_reported_server_job_kills_it_and_keeps_the_verdict(rig):
    job_id = rig.run_job()
    rig.sj_report(job_id, EndOutcome.EXECUTION_EXCEPTION, EndReason.RUNNER_FAILED, "workflow failed")

    assert rig.stop(job_id) == StopResult(StopKind.ALREADY_ENDING, RUNNING, EXECUTION_EXCEPTION)

    assert rig.spawner.held("sj-terminate-") == [f"sj-terminate-{job_id}"]
    rig.run_sj_threads()
    rig.run_close()
    assert rig.status(job_id) == EXECUTION_EXCEPTION
    assert rig.meta(job_id)[END_CAUSE]["reason"] == "runner_failed: workflow failed"


def test_request_stop_reconciles_untracked_job(rig):
    # Jobs that an earlier server parent left: stored as running or dispatched, tracked by nobody.
    orphans = {rig.store.add(RunStatus.RUNNING): RUNNING, rig.store.add(RunStatus.DISPATCHED): DISPATCHED}

    for job_id, left_as in orphans.items():
        assert rig.stop(job_id) == StopResult(StopKind.ALREADY_FINISHED, ABANDONED, ABANDONED)

        assert rig.history(job_id) == [left_as, ABANDONED]
        # The stop is not the end cause of a job that nobody was there to stop.
        assert rig.meta(job_id)[END_CAUSE] == {
            "status": ABANDONED,
            "reason": f"server restarted while the job was {left_as}",
            "source": CauseSource.BOOT.value,
            "time": rig.wall(),
        }
    assert rig.registry.views() == [] and rig.events.fired == [] and rig.transport.sent() == []


def test_request_stop_of_an_untracked_job_with_a_stored_archive_answers_from_its_stored_end_cause(rig):
    cause = EndCause(RunStatus.FINISHED_COMPLETED, "workflows_done", CauseSource.SJ_REPORT, rig.wall())
    job_id = rig.store.add(RunStatus.RUNNING, **cause.to_meta(), **archive_meta(ArchiveState.STORED))

    # The job is taken over to be closed: its outcome is the stored one, and the stop does not change it.
    assert rig.stop(job_id) == StopResult(StopKind.ALREADY_ENDING, RUNNING, COMPLETED)
    assert rig.view(job_id).boot and rig.view(job_id).stop_requested

    assert rig.run_close() == 1
    assert rig.history(job_id) == [RUNNING, COMPLETED]
    assert rig.stop(job_id) == StopResult(StopKind.ALREADY_FINISHED, COMPLETED, COMPLETED)


def _fail_a_caller_that_keeps_reading(rig, monkeypatch, job_id, reads=5):
    """Fails each read of the job from the job store that follows ``reads`` reads of it."""
    get_job, seen = rig.store._manager.get_job, []

    def read(jid, fl_ctx):
        if jid == job_id:
            seen.append(jid)
            assert len(seen) <= reads, f"job {job_id} was read more than {reads} times"
        return get_job(jid, fl_ctx)

    monkeypatch.setattr(rig.store._manager, "get_job", read)


@pytest.mark.parametrize("left_with", ["a stored end cause and archive", "nothing more"])
def test_request_stop_of_an_untracked_job_whose_stored_meta_names_another_job_fails(rig, monkeypatch, left_with):
    stored_as, named = str(uuid.uuid4()), str(uuid.uuid4())
    meta = {JobMetaKey.JOB_ID.value: named, JobMetaKey.STATUS.value: RUNNING}
    if left_with == "a stored end cause and archive":
        cause = EndCause(RunStatus.FINISHED_COMPLETED, "workflows_done", CauseSource.SJ_REPORT, rig.wall())
        meta.update(cause.to_meta(), **archive_meta(ArchiveState.STORED))
    rig.store.storage.create_object(rig.store.job_uri(stored_as), b"", meta)
    _fail_a_caller_that_keeps_reading(rig, monkeypatch, stored_as)

    # The request is answered with the error: it does not look at the job again and again.
    with pytest.raises(RuntimeError, match="the stored job names another job id"):
        rig.stop(stored_as)

    # Nothing is tracked, under either id, and nothing is closed or written.
    assert rig.registry.views() == [] and rig.run_close() == 0
    assert rig.history(stored_as) == [RUNNING] and rig.meta(named) is None


def test_stop_request_whose_store_fails_changes_nothing(rig):
    job_id = rig.submit()
    rig.store.fail_next("transition_status", OSError("store down"))

    with pytest.raises(OSError, match="store down"):
        rig.stop(job_id)

    assert rig.status(job_id) == SUBMITTED
    assert rig.meta(job_id).get(END_CAUSE) is None


def test_stop_does_not_change_the_context_of_its_caller(rig):
    jobs = [rig.run_job(), rig.run_job()]
    contexts = []

    for job_id in jobs:
        fl_ctx = rig.engine.new_context()
        fl_ctx.set_prop(FLContextKey.CURRENT_JOB_ID, f"caller-of-{job_id}", sticky=False)
        assert rig.runner.request_stop(job_id, StopSource.ADMIN_ABORT, "aborted", fl_ctx).kind is StopKind.STOP_ACCEPTED
        contexts.append(fl_ctx)

    assert [fl_ctx.get_prop(FLContextKey.CURRENT_JOB_ID) for fl_ctx in contexts] == [
        f"caller-of-{job_id}" for job_id in jobs
    ]
    assert rig.engine.new_context().get_prop(FLContextKey.CURRENT_JOB_ID) is None


def test_stop_request_does_not_publish_the_final_status(rig):
    job_id = rig.run_job()

    rig.stop(job_id)

    # The job is stopped, not finished: its status changes when its server job process is gone and it is closed.
    assert rig.status(job_id) == RUNNING
    assert rig.runner.unpublished_job_ids() == [job_id]
    assert rig.run_close() == 0
    rig.sj_exit(job_id, JobReturnCode.ABORTED)
    assert rig.run_close() == 1
    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, RUNNING, ABORTED]
    assert rig.runner.unpublished_job_ids() == []


# The shutdown guard and the stop of all jobs


@pytest.mark.parametrize("step", ["deploy", "launch_sj", "start_clients"])
def test_shutdown_guard_counts_starting_jobs(rig, step):
    job_id = rig.submit()
    guards = []
    rig.during(step, lambda: guards.append(rig.runner.jobs_blocking_shutdown()))

    rig.admit()

    assert guards == [[job_id]]
    assert rig.runner.jobs_blocking_shutdown() == [job_id]
    # Asking closes nothing: the job goes on and another one is admitted.
    assert rig.status(job_id) == RUNNING
    follower = rig.run_job()
    assert rig.status(follower) == RUNNING
    assert rig.runner.jobs_blocking_shutdown() == [job_id, follower]


def test_self_ended_job_blocks_shutdown_until_done(rig):
    job_id = rig.run_job()
    rig.sj_report(job_id)
    assert rig.runner.jobs_blocking_shutdown() == [job_id]

    for site in rig.sites:
        rig.client_report(site, job_id)
    rig.sj_exit(job_id, 0)
    assert rig.view(job_id).phase is Phase.ARCHIVING
    assert rig.runner.jobs_blocking_shutdown() == [job_id]

    rig.run_close()
    assert rig.status(job_id) == COMPLETED
    assert rig.runner.jobs_blocking_shutdown() == []


def test_published_job_whose_sites_have_their_grace_does_not_block(rig, monkeypatch):
    _without_statistics(rig, monkeypatch)
    job_id = rig.run_job()
    rig.sj_report(job_id)
    rig.sj_exit(job_id, 0)

    rig.run_close()

    assert rig.view(job_id).published
    assert rig.runner.jobs_blocking_shutdown() == []
    assert rig.runner.unpublished_job_ids() == []


@pytest.mark.parametrize("stopped_by", ["abort", "abort_after_the_report", "start_failure", "version_mismatch"])
def test_job_stopped_by_request_does_not_block(make_rig, stopped_by):
    rig = make_rig(min_sites=2)
    if stopped_by == "start_failure":
        rig.transport.refuse(START, "site-2", "no gpu")
    job_id = rig.run_job()
    if stopped_by == "abort":
        rig.stop(job_id)
    elif stopped_by == "abort_after_the_report":
        rig.sj_report(job_id)
        rig.stop(job_id)
    elif stopped_by == "version_mismatch":
        assert rig.sj_hello(job_id, version="1.0.0").reject

    # The job has not finished: its server job process is alive and nothing is published.
    assert rig.view(job_id).sj_live
    assert rig.runner.unpublished_job_ids() == [job_id]
    assert rig.runner.jobs_blocking_shutdown() == []


def test_no_claim_after_stop_all(rig):
    scheduled, queued = rig.submit(), None

    def stop_all():
        nonlocal queued
        queued = rig.submit()
        assert rig.stop_all() == []

    rig.during("check", stop_all)

    # The job was scheduled when admission was closed: it is not claimed, and its reservations are given back.
    rig.admit()
    assert rig.status(scheduled) == SUBMITTED
    assert rig.registry.views() == []
    assert sorted(request["site"] for request in rig.sent(CANCEL)) == list(rig.sites)
    assert rig.sent(DEPLOY) == []

    checks = len(rig.sent(CHECK))
    assert rig.admit() is PassResult.IDLE
    assert len(rig.sent(CHECK)) == checks
    assert (rig.status(scheduled), rig.status(queued)) == (SUBMITTED, SUBMITTED)
    assert rig.meta(scheduled).get(END_CAUSE) is None


def test_stop_all_gives_every_unfinished_job_a_cause(make_rig, monkeypatch):
    rig = make_rig(max_jobs=5)
    _without_statistics(rig, monkeypatch)
    running, self_ended, published = rig.run_job(), rig.run_job(), rig.run_job()
    rig.sj_report(self_ended)
    rig.sj_report(published)
    rig.sj_exit(published, 0)
    rig.run_close()
    queued = rig.submit()
    assert rig.runner.jobs_blocking_shutdown() == [running, self_ended]
    rig.runner.admission._wake.clear()

    stopped = rig.stop_all(StopSource.SERVER_SHUTDOWN, "server shutdown")

    assert stopped == [running]
    assert rig.meta(running)[END_CAUSE] == {
        "status": ABORTED,
        "reason": "server shutdown",
        "source": CauseSource.SERVER_SHUTDOWN.value,
        "time": rig.wall(),
    }
    assert len(rig.sent(SJ_ABORT, job_id=running)) == 1 and rig.told(ABORT, running) == list(rig.sites)
    # A job that ended by itself keeps its verdict; its server job process is ended now.
    assert rig.meta(self_ended)[END_CAUSE]["status"] == COMPLETED
    assert rig.spawner.held("sj-terminate-") == [f"sj-terminate-{self_ended}"]
    assert rig.told(ABORT, self_ended) == []
    assert rig.runner.jobs_blocking_shutdown() == []
    # Nothing is published by the stop, and a queued job stays queued.
    assert (rig.status(running), rig.status(self_ended), rig.status(queued)) == (RUNNING, RUNNING, SUBMITTED)
    assert rig.status(published) == COMPLETED
    assert rig.runner.admission._wake.is_set()
    assert rig.stop_all() == []


def test_stop_all_during_the_start_unwinds_the_job(rig):
    job_id = rig.submit()
    stopped = []
    rig.during("start_clients", lambda: stopped.extend(rig.stop_all(StopSource.CC_SHUTDOWN, "cc policy failed")))

    rig.admit()
    rig.sj_exit(job_id, JobReturnCode.ABORTED)
    rig.run_close()

    assert stopped == [job_id]
    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, ABORTED]
    assert rig.meta(job_id)[END_CAUSE]["source"] == CauseSource.CC_SHUTDOWN.value


def test_stop_all_survives_a_job_that_cannot_be_stopped(rig, monkeypatch, caplog):
    first, second = rig.run_job(), rig.run_job()
    dispatch = rig.runner._dispatch

    def dispatch_or_fail(job_id, event):
        if job_id == first:
            raise RuntimeError("bug")
        return dispatch(job_id, event)

    monkeypatch.setattr(rig.runner, "_dispatch", dispatch_or_fail)

    assert rig.stop_all() == [second]

    assert f"job {first}: stop of all jobs failed: RuntimeError: bug" in caplog.text
    assert rig.meta(second)[END_CAUSE]["source"] == CauseSource.SERVER_SHUTDOWN.value


# Queries


def test_is_server_job_reachable_follows_the_sj(rig):
    job_id = rig.submit()
    before_the_launch = []
    for step in ("deploy", "launch_sj"):
        rig.during(step, lambda: before_the_launch.append(rig.runner.is_server_job_reachable(job_id)))
    assert not rig.runner.is_server_job_reachable(job_id)

    rig.admit()

    assert before_the_launch == [False, False]
    assert rig.runner.is_server_job_reachable(job_id)
    rig.stop(job_id)
    assert rig.runner.is_server_job_reachable(job_id)
    rig.sj_exit(job_id, JobReturnCode.ABORTED)
    assert not rig.runner.is_server_job_reachable(job_id)


def test_unpublished_jobs_are_those_the_server_works_on(rig):
    job_id = rig.submit()
    during_deploy = []
    rig.during("deploy", lambda: during_deploy.append(rig.runner.unpublished_job_ids()))
    assert rig.runner.unpublished_job_ids() == []

    rig.admit()

    assert during_deploy == [[job_id]]
    rig.sj_exit(job_id, 1)
    assert rig.runner.unpublished_job_ids() == [job_id]
    rig.run_close()
    assert rig.runner.unpublished_job_ids() == []


def test_cj_lookup_is_none_once_the_job_has_a_cause(rig):
    job_id = rig.submit()
    in_step = {}
    for step in ("deploy", "start_clients"):
        rig.during(step, lambda step=step: in_step.update({step: rig.runner.cj_may_run(job_id)}))
    assert not rig.runner.cj_may_run(job_id)

    rig.admit()

    assert in_step == {"deploy": False, "start_clients": True}
    assert rig.runner.cj_may_run(job_id)
    rig.sj_report(job_id)
    # The server job has ended: a client job that could not reach it learns so, although its site keeps its grace.
    assert not rig.runner.cj_may_run(job_id)
    assert rig.runner.get_abort_jobs("site-1", [job_id]) == []


# Messages of the server job process


def test_sj_hello_is_answered_with_the_participants_and_the_roster(rig):
    rig.transport.refuse(DEPLOY, "site-2", "no space")
    job_id = rig.run_job()

    answer = rig.sj_hello(job_id)

    assert (answer.tracked, answer.stop, answer.reject) == (True, None, None)
    assert answer.clients == [{"name": "site-1"}]
    assert answer.roster[RosterKey.SITES] == {
        "site-1": {RosterKey.STATE: Liveness.OK, RosterKey.REASON: "", RosterKey.DETAIL: ""}
    }


@pytest.mark.parametrize("version", [None, "1.0.0"])
def test_sj_hello_version_mismatch_fails_the_start(rig, version):
    job_id = rig.submit()
    answers = []
    rig.during("start_clients", lambda: answers.append(rig.sj_hello(job_id, version=version)))

    rig.admit()

    error = job_process_version_error(nvflare.__version__, version)
    assert error
    assert (answers[0].tracked, answers[0].reject, answers[0].clients) == (True, error, None)
    rig.sj_exit(job_id, ProcessExitCode.EXCEPTION)
    rig.run_close()
    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, FAILED_TO_RUN]
    assert rig.meta(job_id)[END_CAUSE] == {
        "status": FAILED_TO_RUN,
        "reason": error,
        "source": CauseSource.SJ_VERSION.value,
        "time": rig.wall(),
    }
    assert set(rig.told(ABORT, job_id)) == set(rig.sites)


def test_job_code_get_clients_is_not_version_checked(rig):
    job_id = rig.run_job()
    assert rig.sj_hello(job_id).reject is None

    # Code of the job may ask for the participants as well; it states no version.
    answer = rig.sj_hello(job_id, version=None)

    assert answer.reject is None and answer.clients == [{"name": "site-1"}, {"name": "site-2"}]
    assert rig.view(job_id).end_cause is None
    # A request that states a version is checked whenever it comes.
    assert rig.sj_hello(job_id, version="1.0.0").reject
    assert rig.view(job_id).end_cause.source is CauseSource.SJ_VERSION


def _untracked_job(rig, case):
    if case == "no_record":
        return str(uuid.uuid4())
    if case == "boot_record":
        cause = EndCause(RunStatus.FINISHED_ABORTED, "aborted", CauseSource.ADMIN_ABORT, rig.wall())
        job_id = rig.store.add(RunStatus.RUNNING, **cause.to_meta(), **archive_meta(ArchiveState.NONE))
        job = rig.store.get_job(job_id, FLContext())
        assert rig.registry.insert_boot(
            JobRecord.at_boot(job, RunStatus.RUNNING, cause, ArchiveState.NONE, rig.clock.monotonic())
        )
        return job_id
    job_id = rig.run_job()
    rig.sj_exit(job_id, 1)
    return job_id


@pytest.mark.parametrize("case", ["no_record", "boot_record", "exited"])
def test_untracked_sj_is_told_to_stop(rig, case):
    job_id = _untracked_job(rig, case)
    stored, sent = rig.meta(job_id), rig.sent()

    for answer in (rig.sj_hello(job_id), rig.sj_probe(job_id, 0)):
        assert (answer.tracked, answer.stop, answer.clients, answer.roster) == (
            False,
            EndReason.NOT_TRACKED,
            None,
            None,
        )
        assert answer.detail
    # There is nothing to record for a report of such a process: it is acknowledged, with the same directive.
    code, payload = rig.sj_report(job_id)
    assert code == CellReturnCode.OK
    assert payload[JobProcessReplyKey.STOP] == EndReason.NOT_TRACKED and payload[JobProcessReplyKey.DETAIL]

    assert rig.meta(job_id) == stored
    assert rig.sent() == sent
    if case != "no_record":
        assert rig.view(job_id).sj_report is None


def test_sj_probe_of_a_running_job_carries_no_directive_and_no_roster_unless_asked(rig):
    job_id = rig.run_job()

    answer = rig.sj_probe(job_id)

    assert (answer.tracked, answer.stop, answer.roster) == (True, None, None)
    assert rig.sj_probe(job_id, 0).roster is None
    rig.heartbeat("site-2", [])
    assert rig.sj_probe(job_id, 0).roster[RosterKey.SITES]["site-2"][RosterKey.STATE] == Liveness.SUSPECT


@pytest.mark.parametrize(
    "outcome, reason, detail, status, stored_reason",
    [
        (EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE, "", COMPLETED, "workflows_done"),
        (EndOutcome.ABORTED, EndReason.PARENT_LOST, "lost", ABORTED, "parent_lost: lost"),
        (EndOutcome.EXECUTION_EXCEPTION, EndReason.RUNNER_FAILED, "boom", EXECUTION_EXCEPTION, "runner_failed: boom"),
        ("finished", "x", "y", EXECUTION_EXCEPTION, "invalid outcome 'finished' reported"),
        (COMPLETED, "x", "y", EXECUTION_EXCEPTION, f"invalid outcome '{COMPLETED}' reported"),
        (None, "x", "y", EXECUTION_EXCEPTION, "invalid outcome reported"),
        ({"outcome": "completed"}, "x", "y", EXECUTION_EXCEPTION, "invalid outcome reported"),
        ("a\nb" + "c" * 100, "x", "y", EXECUTION_EXCEPTION, f"invalid outcome 'a b{'c' * 61}' reported"),
    ],
)
def test_sj_report_is_the_end_cause_of_the_job(rig, outcome, reason, detail, status, stored_reason):
    job_id = rig.run_job()

    assert rig.sj_report(job_id, outcome, reason, detail) == (CellReturnCode.OK, {})

    assert rig.status(job_id) == RUNNING
    cause = rig.meta(job_id)[END_CAUSE]
    assert (cause["status"], cause["reason"], cause["source"]) == (status, stored_reason, CauseSource.SJ_REPORT.value)
    # A repeated report gets the same answer and changes nothing.
    assert rig.sj_report(job_id, EndOutcome.ABORTED, "other", "") == (CellReturnCode.OK, {})
    assert rig.meta(job_id)[END_CAUSE] == cause


def test_exit_zero_without_report_is_abnormal(rig):
    job_id = rig.run_job()

    rig.sj_exit(job_id, 0)
    rig.run_close()

    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, RUNNING, ABNORMAL]
    assert rig.meta(job_id)[END_CAUSE]["reason"] == "server job exited without reporting its outcome"
    assert rig.meta(job_id)[SJ_EXIT]["post_run_error"] is None


@pytest.mark.parametrize(
    "code", [object(), decimal.Decimal(1), "Failed", True], ids=["object", "decimal", "str", "bool"]
)
def test_exit_code_that_is_no_integer_is_an_exit_without_a_readable_code(rig, caplog, code):
    # The handle of a custom launcher may return anything: only an integer is stored as the exit code.
    job_id = rig.run_job()

    rig.sj_exit(job_id, code)
    rig.run_close()

    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, RUNNING, ABNORMAL]
    assert rig.runner.jobs_blocking_shutdown() == []
    assert rig.runner.unpublished_job_ids() == []
    assert rig.meta(job_id)[END_CAUSE]["reason"] == "server job process was lost"
    assert rig.meta(job_id)[SJ_EXIT]["code"] is None
    assert (
        caplog.text.count(f"job {job_id}: the handle of the server job returned an exit code that is no integer") == 1
    )
    assert "stage 'publish'" not in caplog.text


def test_nonzero_exit_after_completed_report_keeps_report(rig):
    job_id = rig.run_job()
    rig.sj_report(job_id)
    for site in rig.sites:
        rig.client_report(site, job_id)

    rig.sj_exit(job_id, 3)
    rig.run_close()

    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, RUNNING, COMPLETED]
    assert rig.meta(job_id)[END_CAUSE]["source"] == CauseSource.SJ_REPORT.value
    assert rig.meta(job_id)[SJ_EXIT] == {
        "code": 3,
        "time": rig.wall(),
        "presumed": False,
        "post_run_error": "exit code 3 after reporting completed",
    }
    assert rig.events.of(job_id)[-1] == EventType.JOB_COMPLETED


# Messages of the client sites


def test_client_failure_report_marks_the_site_lost_only(rig):
    job_id = rig.run_job()

    status = rig.client_report("site-1", job_id, ClientEndReason.CRASHED, "execution_exception: crashed")

    # Whether the job goes on without the site is for the server job to decide: it learns the loss with its next
    # probe, and nothing else happens.
    assert status == RESOURCE_REPORT_NOT_PROVIDED
    assert rig.view(job_id).end_cause is None
    assert rig.site_states(job_id) == {"site-1": RosterReason.CJ_ENDED}
    assert rig.sent(ABORT) == [] and _sent_to_server_jobs(rig) == []
    assert rig.status(job_id) == RUNNING
    # The site is told to stop the job, should it still list it.
    assert rig.heartbeat("site-1", [job_id]) == [job_id]
    assert rig.heartbeat("site-2", [job_id]) == []


def test_client_report_is_idempotent_per_site(rig):
    job_id = rig.run_job()
    report = {"participant_summary": json.dumps(_participant_summary(job_id, "site-1")).encode()}

    early = rig.client_report("site-1", job_id, ClientEndReason.RUN_ENDED, "completed: ", final=False)
    version = rig.sj_probe(job_id, 0).roster[RosterKey.VERSION]
    first = rig.client_report("site-1", job_id, ClientEndReason.RUN_ENDED, "completed: ", report=report)
    again = rig.client_report("site-1", job_id, ClientEndReason.RUN_ENDED, "completed: ", report=report)

    assert (early, first, again) == (RESOURCE_REPORT_NOT_PROVIDED, RESOURCE_REPORT_ACCEPTED, RESOURCE_REPORT_DUPLICATE)
    # The site is lost with its first message; the later ones change nothing.
    assert rig.sj_probe(job_id, 0).roster[RosterKey.VERSION] == version
    assert rig.site_states(job_id) == {"site-1": RosterReason.CJ_ENDED}
    assert rig.view(job_id).end_cause is None


@pytest.mark.parametrize("site", ["site-9", "site-2"])
def test_client_report_of_a_site_without_job_process_is_ignored(rig, site):
    rig.transport.refuse(START, "site-2", "no gpu")
    job_id = rig.run_job()
    version = rig.sj_probe(job_id, 0).roster[RosterKey.VERSION]

    rig.client_report(site, job_id, ClientEndReason.CRASHED, "execution_exception")

    assert rig.site_states(job_id) == {"site-2": RosterReason.START_FAILED}
    assert rig.sj_probe(job_id, version).roster is None


def test_client_report_for_a_job_without_record_answers_the_resource_report_only(rig):
    report = {"participant_summary": b"{}"}

    assert rig.client_report("site-1", str(uuid.uuid4()), report=report) == RESOURCE_REPORT_NOT_EXPECTED
    assert rig.client_report("site-1", str(uuid.uuid4())) == RESOURCE_REPORT_NOT_PROVIDED

    assert rig.registry.views() == [] and rig.sent() == []


def test_resource_report_that_cannot_be_taken_does_not_lose_the_client_report(rig, monkeypatch, caplog):
    job_id = rig.run_job()

    def fail(*args):
        raise RuntimeError("ledger broken")

    monkeypatch.setattr(rig.runner.resource_stats, "accept_resource_report", fail)

    status = rig.client_report("site-1", job_id, report={"participant_summary": b"{}"})

    assert status == RESOURCE_REPORT_SERVER_ERROR
    assert f"Failed to accept resource report for job/client {job_id}/site-1: RuntimeError" in caplog.text
    assert rig.site_states(job_id) == {"site-1": RosterReason.CJ_ENDED}


def _session_lost(rig, job_id):
    rig.runner._dispatch(job_id, SiteSuspected("site-2", RosterReason.NO_SESSION))


def _disabled(rig, job_id):
    rig.runner._dispatch(job_id, SiteLost("site-2", RosterReason.CLIENT_DISABLED))


def _stops_listing_the_job(rig, job_id):
    rig.heartbeat("site-2", [])


def _rejects_the_job(rig, job_id):
    rig.client_report("site-2", job_id, ClientEndReason.UNSAFE_JOB, "execution_exception: bad component")


def _reports_the_end(rig, job_id):
    rig.client_report("site-2", job_id, ClientEndReason.CRASHED, "execution_exception: crashed")


@pytest.mark.parametrize(
    "change, state, reason",
    [
        (_session_lost, Liveness.SUSPECT, RosterReason.NO_SESSION),
        (_disabled, Liveness.LOST, RosterReason.CLIENT_DISABLED),
        (_stops_listing_the_job, Liveness.SUSPECT, RosterReason.JOB_NOT_LISTED),
        (_rejects_the_job, Liveness.LOST, RosterReason.UNSAFE_JOB),
        (_reports_the_end, Liveness.LOST, RosterReason.CJ_ENDED),
    ],
)
def test_change_of_a_site_is_logged_once_and_shown_to_the_server_job_with_its_next_probe(
    rig, caplog, change, state, reason
):
    job_id = rig.run_job()
    held_by_the_server_job = rig.sj_probe(job_id, -1).roster[RosterKey.VERSION]

    with caplog.at_level(logging.INFO):
        change(rig, job_id)
        changed = rig.sj_probe(job_id, held_by_the_server_job).roster
        change(rig, job_id)

    changes = [record.getMessage() for record in caplog.records if f"job {job_id}: site " in record.getMessage()]
    assert changes == [f"job {job_id}: site site-2 is {state} ({reason})"]
    assert changed[RosterKey.VERSION] > held_by_the_server_job
    assert (changed[RosterKey.SITES]["site-2"][RosterKey.STATE], rig.site_states(job_id)) == (state, {"site-2": reason})
    # A server job that holds the changed roster gets none again, however often the change is stated: nothing is
    # sent to it for a change either.
    assert rig.sj_probe(job_id, changed[RosterKey.VERSION]).roster is None
    assert _sent_to_server_jobs(rig) == []
    assert rig.view(job_id).end_cause is None


def test_site_that_lists_the_job_again_is_logged_as_ok(rig, caplog):
    job_id = rig.run_job()
    rig.heartbeat("site-2", [])

    with caplog.at_level(logging.INFO):
        rig.heartbeat("site-2", [job_id])

    assert f"job {job_id}: site site-2 is {Liveness.OK}" in [record.getMessage() for record in caplog.records]


def test_heartbeat_of_a_site_touches_only_the_jobs_it_takes_part_in(make_rig):
    rig = make_rig(sites=("site-1", "site-2", "site-3"))
    rig.transport.refuse(DEPLOY, "site-3", "no space")
    job_id = rig.run_job()

    assert rig.heartbeat("site-3", []) == []
    assert rig.heartbeat("site-9", [job_id]) == [job_id]

    assert rig.site_states(job_id) == {}


def test_site_events_of_an_ended_job_change_no_site(rig, caplog):
    job_id = rig.run_job()
    rig.sj_report(job_id)

    with caplog.at_level(logging.INFO):
        rig.heartbeat("site-2", [])
        rig.client_report("site-1", job_id, ClientEndReason.CRASHED, "execution_exception")

    # The server job of a job that has its end cause gets no roster any more; no change of a site is logged.
    assert not [record for record in caplog.records if f"job {job_id}: site " in record.getMessage()]
    assert rig.sj_probe(job_id, -1).roster is None
    assert _sent_to_server_jobs(rig) == []


def test_disable_client_marks_site_lost_in_running_job(make_rig, caplog):
    rig = make_rig(sites=("site-1", "site-2", "site-3"))
    with_site_2 = rig.run_job()
    without_site_2 = rig.run_job(**{JobMetaKey.DEPLOY_MAP.value: {"app": ["server", "site-1", "site-3"]}})
    ended = rig.run_job()
    rig.sj_report(ended)

    reply = rig.engine.disable_clients(["site-2"])
    with caplog.at_level(logging.INFO):
        rig.sweep()
        rig.sweep()

    assert reply == {
        "clients": [
            {
                "client_name": "site-2",
                "state": "disabled",
                "already_disabled": False,
                "active_session_removed": True,
                "credential_revoked": False,
                "rejoin_allowed": False,
            }
        ]
    }
    assert rig.site_states(with_site_2) == {"site-2": RosterReason.CLIENT_DISABLED}
    assert rig.site_states(without_site_2) == {}
    changes = [record.getMessage() for record in caplog.records if ": site site-2 is " in record.getMessage()]
    assert changes == [f"job {with_site_2}: site site-2 is {Liveness.LOST} ({RosterReason.CLIENT_DISABLED})"]
    # Whether the job goes on without the site is for its server job to say; the site has to stop what it runs.
    assert rig.view(with_site_2).end_cause is None
    assert rig.runner.get_abort_jobs("site-2", [with_site_2, without_site_2]) == sorted([with_site_2, without_site_2])
    assert _sent_to_server_jobs(rig) == []


def test_site_sessions_are_compared_by_name(make_rig):
    rig = make_rig(sites=("site-1", "site-2", "site-3"))
    job_id = rig.run_job()

    rig.runner.reconcile_site_sessions(sessions={"site-1", "site-3", "site-9"}, disabled={"site-3", "site-8"})

    assert rig.site_states(job_id) == {"site-2": RosterReason.NO_SESSION, "site-3": RosterReason.CLIENT_DISABLED}

    # A session alone is no news about the client job of a site: its heartbeat has to list the job.
    rig.runner.reconcile_site_sessions(sessions={"site-1", "site-2", "site-3"}, disabled=set())
    assert rig.site_states(job_id) == {"site-2": RosterReason.NO_SESSION, "site-3": RosterReason.CLIENT_DISABLED}
    rig.heartbeat("site-2", [job_id])
    rig.heartbeat("site-3", [job_id])
    assert rig.site_states(job_id) == {"site-3": RosterReason.CLIENT_DISABLED}

    rig.runner.reconcile_site_sessions(sessions=set(), disabled={"site-1"})
    assert rig.site_states(job_id) == {
        "site-1": RosterReason.CLIENT_DISABLED,
        "site-2": RosterReason.NO_SESSION,
        "site-3": RosterReason.CLIENT_DISABLED,
    }


def test_site_sessions_are_not_compared_for_a_job_that_is_being_deployed_or_has_its_end_cause(rig, caplog):
    def no_site_has_a_session():
        rig.runner.reconcile_site_sessions(sessions=set(), disabled={"site-1"})

    ended = rig.run_job()
    rig.sj_report(ended)
    deployed_meanwhile = rig.submit()
    rig.during("deploy", no_site_has_a_session)

    with caplog.at_level(logging.INFO):
        rig.admit()
        assert rig.site_states(deployed_meanwhile) == {}
        no_site_has_a_session()

    assert rig.site_states(deployed_meanwhile) == {
        "site-1": RosterReason.CLIENT_DISABLED,
        "site-2": RosterReason.NO_SESSION,
    }
    assert not [record for record in caplog.records if f"job {ended}: site " in record.getMessage()]
    assert rig.sj_probe(ended, -1).roster is None


# Start, workers and configuration


def test_start_hands_its_workers_to_spawn(rig):
    assert rig.spawner.started[:3] == ["job-admission", "job-finalizer", "job-close"]
    assert rig.runner.scheduler is rig.scheduler
    assert rig.runner.engine is rig.engine


def test_spawn_starts_a_named_daemon_thread(tmp_path):
    runner = jr.JobRunner(str(tmp_path))
    seen, done = [], threading.Event()

    def target(*args):
        thread = threading.current_thread()
        seen.append((thread.name, thread.daemon, args))
        done.set()

    runner._spawn("job-test", target, 1, 2)

    assert done.wait(WAIT_TIMEOUT)
    assert seen == [("job-test", True, (1, 2))]


def test_start_without_job_manager_starts_no_worker(tmp_path, caplog):
    runner = jr.JobRunner(str(tmp_path))
    runner._spawn = Spawner()
    engine = MagicMock()
    engine.get_component.return_value = None

    runner.start(FLContextManager(engine=engine).new_context())

    assert runner._spawn.started == []
    assert "There's no Job Manager defined. Won't be able to run the jobs." in caplog.text


@pytest.mark.parametrize(
    ("section", "file_name"),
    [(SystemConfigs.STARTUP_CONF, "fed_server.json"), (SystemConfigs.RESOURCES_CONF, "resources.json")],
)
def test_job_settings_are_read_from_the_server_config(tmp_path, clean_config, section, file_name):
    settings = {
        ConfigVarName.JOB_CERT_VALID_DAYS: 7,
        ConfigVarName.CLIENT_END_GRACE: 11,
        ConfigVarName.SERVER_JOB_STOP_TIMEOUT: 12.5,
        ConfigVarName.SERVER_JOB_END_TIMEOUT: 13,
    }
    (tmp_path / file_name).write_text(json.dumps(settings))
    ConfigService.initialize(section_files={section: file_name}, config_path=[str(tmp_path)])

    runner = jr.JobRunner(workspace_root=str(tmp_path))

    assert runner.job_cert_valid_days == 7
    assert runner.registry._cfg == LifecycleConfig(
        client_end_grace=11.0, sj_stop_timeout=12.5, sj_end_timeout=13.0, sj_exit_confirm=CFG.sj_exit_confirm
    )


def test_job_settings_have_the_defaults_of_the_job_record(tmp_path, clean_config):
    assert jr.JobRunner(workspace_root=str(tmp_path)).registry._cfg == CFG


@pytest.mark.parametrize(
    "name, value",
    [
        (ConfigVarName.JOB_CERT_VALID_DAYS, 0),
        (ConfigVarName.CLIENT_END_GRACE, -1),
        (ConfigVarName.SERVER_JOB_STOP_TIMEOUT, -0.5),
        (ConfigVarName.SERVER_JOB_END_TIMEOUT, -30),
    ],
)
def test_job_setting_that_makes_no_sense_is_refused(tmp_path, clean_config, name, value):
    (tmp_path / "resources.json").write_text(json.dumps({name: value}))
    ConfigService.initialize(
        section_files={SystemConfigs.RESOURCES_CONF: "resources.json"}, config_path=[str(tmp_path)]
    )

    with pytest.raises(ValueError, match=name):
        jr.JobRunner(workspace_root=str(tmp_path))


@pytest.mark.parametrize(
    "configured, warned",
    [
        ({}, []),
        ({"client_outcome_wait_timeout": "600"}, ["client_outcome_wait_timeout"]),
        ({"strict_start_job_reply_check": "true"}, ["strict_start_job_reply_check"]),
        ({"sync_client_jobs_require_previous_report": "false"}, ["sync_client_jobs_require_previous_report"]),
        ({"client_outcome_wait_timeout": "soon"}, ["client_outcome_wait_timeout"]),
        ({"sync_client_jobs_require_previous_report": "sometimes"}, ["sync_client_jobs_require_previous_report"]),
        (
            {
                "client_outcome_wait_timeout": "900",
                "strict_start_job_reply_check": "false",
                "sync_client_jobs_require_previous_report": "true",
            },
            ["client_outcome_wait_timeout", "strict_start_job_reply_check", "sync_client_jobs_require_previous_report"],
        ),
    ],
)
def test_obsolete_config_is_warned_once(tmp_path, clean_config, monkeypatch, caplog, configured, warned):
    for name, value in configured.items():
        monkeypatch.setenv(f"NVFLARE_{name.upper()}", value)

    with caplog.at_level(logging.WARNING):
        jr.JobRunner(workspace_root=str(tmp_path))

    warnings = [record.getMessage() for record in caplog.records if "is obsolete and ignored" in record.getMessage()]
    assert len(warnings) == len(warned)
    for name, warning in zip(warned, warnings):
        assert warning.startswith(f"'{name}' is obsolete and ignored: ")


def test_obsolete_config_probe_keeps_value_type(clean_config, monkeypatch):
    monkeypatch.setenv("NVFLARE_STRICT_START_JOB_REPLY_CHECK", "false")
    monkeypatch.setenv("NVFLARE_CLIENT_OUTCOME_WAIT_TIMEOUT", "30")
    monkeypatch.setenv("NVFLARE_SYNC_CLIENT_JOBS_REQUIRE_PREVIOUS_REPORT", "false")
    logger = MagicMock()

    jr.warn_obsolete_config_vars(logger)

    assert logger.warning.call_count == 3
    # Whoever still reads one of the settings gets it as the type it was read with before, not as its text.
    conf = SystemConfigs.APPLICATION_CONF
    assert ConfigService.get_bool_var("strict_start_job_reply_check", conf=conf, default=True) is False
    assert ConfigService.get_float_var("client_outcome_wait_timeout", conf=conf, default=900.0) == 30.0
    assert ConfigService.get_bool_var("sync_client_jobs_require_previous_report", conf=conf, default=True) is False
