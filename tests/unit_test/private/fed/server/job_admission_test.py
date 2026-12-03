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

"""Job admission on the job record: claim, deploy, server job launch, client start, commit and unwind.

Every test runs the admission pass on its own thread. What happens while a step is in flight is given to
``RunnerRig.during``. A second thread is used by the tests of the claim window, in which a stop request waits
for the claim, and by the test that a step in flight holds back no stop request.
"""

import decimal
import logging
import os
import threading

import pytest

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import AdminCommandNames, FLContextKey, SiteType
from nvflare.apis.fl_context import FLContext
from nvflare.apis.job_def import JobMetaKey, RunStatus
from nvflare.apis.job_launcher_spec import JobReturnCode, publish_job_handle
from nvflare.apis.job_scheduler_spec import DispatchInfo
from nvflare.app_common.resource_managers.gpu_resource_manager import GPUResourceManager
from nvflare.private.admin_defs import Message, MsgHeader, ReturnCode
from nvflare.private.defs import ERROR_MSG_PREFIX, ClientEndReason, TrainingTopic
from nvflare.private.fed.resource_stats.coordinator import RESOURCE_REPORT_NOT_EXPECTED
from nvflare.private.fed.server import job_admission
from nvflare.private.fed.server.job_admission import (
    ADMISSION_IDLE_RESCAN,
    ADMISSION_RETRY_INTERVAL,
    PassResult,
    claim_meta,
)
from nvflare.private.fed.server.job_archive import archive_meta
from nvflare.private.fed.server.job_record import (
    Adm,
    ArchiveState,
    CauseSource,
    LifecycleConfig,
    Phase,
    StopKind,
    StopResult,
    StopSource,
)
from nvflare.private.fed.server.job_roster import MAX_DETAIL_LENGTH, Liveness, RosterKey, RosterReason
from nvflare.private.fed.utils.end_cause import ProcessEndCause
from nvflare.private.fed.utils.job_cert_utils import find_job_cert
from tests.job_lifecycle_test_utils import FakeSJHandle, RunnerRig
from tests.timing_utils import WAIT_TIMEOUT, ThreadGroup, wait_for

# The runner reads a manual clock: a wait that the code under test should not make would never end by itself.
pytestmark = pytest.mark.timeout(3 * WAIT_TIMEOUT)

CHECK = f"cp:{TrainingTopic.CHECK_RESOURCE}"
CANCEL = f"cp:{TrainingTopic.CANCEL_RESOURCE}"
DEPLOY = f"cp:{TrainingTopic.DEPLOY}"
START = f"cp:{TrainingTopic.START_JOB}"
ABORT = f"cp:{TrainingTopic.ABORT}"
DELETE_RUN = f"cp:{TrainingTopic.DELETE_RUN}"
SJ_ABORT = f"sj:{AdminCommandNames.ABORT}"

SUBMITTED = RunStatus.SUBMITTED.value
DISPATCHED = RunStatus.DISPATCHED.value
RUNNING = RunStatus.RUNNING.value
ABORTED = RunStatus.FINISHED_ABORTED.value
FAILED_TO_RUN = RunStatus.FAILED_TO_RUN.value
ABANDONED = RunStatus.ABANDONED.value

THREE_SITES = ("site-1", "site-2", "site-3")
CFG = LifecycleConfig()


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


def _end(rig, job_id, sj_code=JobReturnCode.ABORTED):
    """The server job process of a job that was told to stop, if there is one, ends; then the job is closed."""
    if job_id in rig.server_jobs:
        rig.sj_exit(job_id, sj_code)
    rig.run_close()


def _cancelled(rig):
    """The sites whose resource reservation was cancelled, in order of name."""
    return sorted(request["site"] for request in rig.sent(CANCEL))


def _resource_stats_forgotten(rig, job_id):
    return rig.client_report("site-1", job_id, report={"participant_summary": b"{}"}) == RESOURCE_REPORT_NOT_EXPECTED


# The admission pass


@pytest.mark.parametrize(
    "case, expected",
    [
        ("idle_closed", PassResult.IDLE),
        ("idle_no_scheduler", PassResult.IDLE),
        ("idle_no_client", PassResult.IDLE),
        ("idle_empty", PassResult.IDLE),
        ("pending", PassResult.PENDING),
        ("admitted", PassResult.ADMITTED),
    ],
)
def test_pass_result(rig, case, expected):
    job_id = None if case == "idle_empty" else rig.submit()
    if case == "idle_closed":
        rig.stop_all()
    elif case == "idle_no_scheduler":
        rig.runner.scheduler = None
    elif case == "idle_no_client":
        for site in rig.sites:
            rig.logout(site)
    elif case == "pending":
        for site in rig.sites:
            rig.transport.refuse(CHECK, site)

    assert rig.admit() is expected

    if case == "admitted":
        assert rig.status(job_id) == RUNNING
    else:
        assert rig.registry.views() == []
        assert rig.sent(DEPLOY) == []
        if job_id is not None:
            assert rig.status(job_id) == SUBMITTED
    if case.startswith("idle"):
        # An idle pass asks no site for resources that it would have to give back.
        assert rig.sent(CHECK) == []


def test_admission_survives_failing_pass(rig, caplog):
    job_id = rig.submit()
    rig.store.fail_next("get_jobs_to_schedule", RuntimeError("store down"))

    assert rig.runner.admission._guarded_pass() is PassResult.PENDING

    assert "job admission pass failed: RuntimeError" in caplog.text
    assert rig.status(job_id) == SUBMITTED
    assert rig.runner.admission._guarded_pass() is PassResult.ADMITTED
    assert rig.status(job_id) == RUNNING


class _ScriptedWake:
    """In place of the event that the admission loop waits on: records each wait and ends the loop at the last."""

    def __init__(self, waits):
        self.timeouts = []
        self.cleared = 0
        self._waits = waits

    def wait(self, timeout):
        self.timeouts.append(timeout)
        if len(self.timeouts) == self._waits:
            raise _EndOfTest()

    def clear(self):
        self.cleared += 1


def test_admission_loop_waits_by_what_the_pass_found(rig):
    admission = rig.runner.admission
    passes = iter([PassResult.ADMITTED, RuntimeError("pass failed"), PassResult.IDLE])

    def scripted_pass():
        result = next(passes)
        if isinstance(result, Exception):
            raise result
        return result

    admission._pass = scripted_pass
    admission._wake = _ScriptedWake(waits=2)

    with pytest.raises(_EndOfTest):
        admission._loop()

    # No wait after a job was admitted; a failed pass is repeated soon; an idle pass waits for a wake.
    assert admission._wake.timeouts == [ADMISSION_RETRY_INTERVAL, ADMISSION_IDLE_RESCAN]
    assert admission._wake.cleared == 1
    assert next(passes, None) is None


def test_wake_ends_the_idle_wait_of_the_admission_loop(rig):
    admission = rig.runner.admission
    assert rig.spawner.held("job-admission") == ["job-admission"]
    admission._wake.clear()
    idle, passes = threading.Event(), []

    def scripted_pass():
        passes.append(len(passes))
        if len(passes) == 2:
            raise _EndOfTest()
        idle.set()
        return PassResult.IDLE

    def loop():
        with pytest.raises(_EndOfTest):
            admission._loop()

    admission._pass = scripted_pass
    # The loop has to make its second pass long before the idle rescan is due.
    assert WAIT_TIMEOUT < ADMISSION_IDLE_RESCAN
    with ThreadGroup() as threads:
        threads.start(loop)
        assert idle.wait(WAIT_TIMEOUT)
        rig.runner.wake_admission()

    assert passes == [0, 1]


@pytest.mark.parametrize("window", ["scan", "check", "deploy", "start_clients"])
def test_delete_during_admission_keeps_admission_alive(rig, window):
    job_id = rig.submit()
    deleted = []

    def delete():
        blocking = (RunStatus.DISPATCHED, RunStatus.RUNNING)
        deleted.append(rig.store.delete(job_id, FLContext(), unless_status=blocking))

    if window == "scan":
        list_objects = rig.store.storage.list_objects
        scans = []

        def list_then_delete(*args, **kwargs):
            listed = list_objects(*args, **kwargs)
            scans.append(listed)
            if len(scans) == 1:
                delete()
            return listed

        rig.store.storage.list_objects = list_then_delete
    else:
        rig.during(window, delete)

    result = rig.admit()

    if window == "scan":
        assert (deleted, result) == ([True], PassResult.IDLE)
        assert rig.sent(CHECK) == []
    elif window == "check":
        # The job was scheduled and is gone before the claim: the claim is dropped and the sites get their
        # resources back.
        assert (deleted, result) == ([True], PassResult.ADMITTED)
        assert _cancelled(rig) == list(rig.sites)
        assert rig.sent(DEPLOY) == []
    else:
        assert deleted == [False]
        assert rig.status(job_id) == RUNNING
    if window in ("scan", "check"):
        assert rig.status(job_id) is None
        assert rig.registry.views() == []

    follower = rig.run_job()
    assert rig.status(follower) == RUNNING


# Stored meta of the claim


def test_claim_resets_per_run_keys(rig):
    job_id = rig.submit()
    planted = {
        JobMetaKey.END_CAUSE.value: {"status": ABORTED, "reason": "planted", "source": "admin_abort", "time": 1.0},
        JobMetaKey.SJ_EXIT.value: {"code": 0, "time": 1.0, "presumed": False, "post_run_error": None},
        **archive_meta(ArchiveState.DONE, "planted"),
    }
    assert rig.store.update_meta(job_id, planted, FLContext())
    at_deploy = {}
    rig.during("deploy", lambda: at_deploy.update(rig.meta(job_id)))

    rig.admit()

    assert at_deploy[JobMetaKey.STATUS.value] == DISPATCHED
    assert at_deploy[JobMetaKey.END_CAUSE.value] is None
    assert at_deploy[JobMetaKey.SJ_EXIT.value] is None
    assert at_deploy[JobMetaKey.ARCHIVE.value] == {"state": "none", "detail": ""}


def test_schedule_keys_are_persisted_at_claim(rig):
    job_id = rig.submit()
    at_deploy = {}
    rig.during("deploy", lambda: at_deploy.update(rig.meta(job_id)))

    rig.admit()

    assert at_deploy[JobMetaKey.SCHEDULE_COUNT.value] == 1
    assert at_deploy[JobMetaKey.LAST_SCHEDULE_TIME.value] > 0
    assert len(at_deploy[JobMetaKey.SCHEDULE_HISTORY.value]) == 1
    assert "scheduled" in at_deploy[JobMetaKey.SCHEDULE_HISTORY.value][0]


def test_claim_meta_carries_only_the_schedule_keys_that_the_scheduler_set(rig):
    job_id = rig.submit()
    job = rig.store.get_job(job_id, FLContext())
    job.meta[JobMetaKey.SCHEDULE_COUNT.value] = 3

    assert claim_meta(job) == {
        JobMetaKey.END_CAUSE.value: None,
        JobMetaKey.SJ_EXIT.value: None,
        JobMetaKey.ARCHIVE.value: {"state": "none", "detail": ""},
        JobMetaKey.SCHEDULE_COUNT.value: 3,
    }


@pytest.mark.parametrize("claimed", [True, False])
def test_stop_during_claim_writes_nothing_until_claimed(rig, claimed):
    job_id = rig.submit()
    gate = rig.store.gate("transition_status")
    results = []

    with ThreadGroup(gate.release) as threads:
        threads.start(rig.admit)
        assert gate.entered.wait(WAIT_TIMEOUT)
        assert rig.view(job_id).admission is Adm.CLAIM
        threads.start(lambda: results.append(rig.stop(job_id)))
        wait_for(lambda: rig.view(job_id).end_cause is not None, message="the stop did not reach the record")

        # The stop is known to the record and to nobody else: it waits for the outcome of the claim.
        assert results == []
        assert "meta:end_cause" not in rig.timeline.kinds(job_id=job_id)
        assert rig.status(job_id) == SUBMITTED
        if not claimed:
            assert rig.store.delete(job_id, FLContext())
        gate.release.set()

    if claimed:
        assert results == [StopResult(StopKind.STOP_ACCEPTED, DISPATCHED, ABORTED)]
        rig.timeline.assert_before("store:DISPATCHED", "meta:end_cause", job_id=job_id)
        assert rig.meta(job_id)[JobMetaKey.END_CAUSE.value]["source"] == CauseSource.ADMIN_ABORT.value
        rig.run_close()
        assert rig.history(job_id) == [SUBMITTED, DISPATCHED, ABORTED]
    else:
        assert results == [StopResult(StopKind.NO_SUCH_JOB, None, None)]
        assert "meta:end_cause" not in rig.timeline.kinds(job_id=job_id)
        assert rig.registry.views() == []
    assert rig.sent(DEPLOY) == []
    assert rig.server_jobs == {}
    assert _cancelled(rig) == list(rig.sites)


def test_job_stopped_during_its_claim_gets_no_deploy_detail_of_the_job_before_it(rig):
    earlier = rig.run_job()
    assert rig.meta(earlier)[JobMetaKey.JOB_DEPLOY_DETAIL.value] == ["site-1: OK", "site-2: OK"]
    job_id = rig.submit()
    gate = rig.store.gate("transition_status")

    with ThreadGroup(gate.release) as threads:
        threads.start(rig.admit)
        assert gate.entered.wait(WAIT_TIMEOUT)
        assert rig.view(job_id).admission is Adm.CLAIM
        threads.start(rig.stop, job_id)
        wait_for(lambda: rig.view(job_id).end_cause is not None, message="the stop did not reach the record")
        gate.release.set()
    rig.run_close()

    # The job was never deployed: what its unwind stores is not the detail that admission holds of another job.
    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, ABORTED]
    assert rig.told(DEPLOY, job_id) == []
    assert JobMetaKey.JOB_DEPLOY_DETAIL.value not in rig.meta(job_id)


def _pass_whose_claim_write_raises(rig, monkeypatch, written, during=lambda: None):
    """Run an admission pass in which the status write of the claim raises, after the write when ``written``."""
    transition_status = rig.store._manager.transition_status

    def write_and_raise(jid, expected, new, fl_ctx, extra_meta=None):
        if new != RunStatus.DISPATCHED:
            return transition_status(jid, expected, new, fl_ctx, extra_meta=extra_meta)
        if written:
            assert transition_status(jid, expected, new, fl_ctx, extra_meta=extra_meta)
        during()
        raise OSError("store down")

    with monkeypatch.context() as patch:
        patch.setattr(rig.store._manager, "transition_status", write_and_raise)
        # A wait for something that does not happen ends when its time is over.
        patch.setattr(rig.registry, "_wait_until", lambda deadline: rig.clock.advance(deadline - rig.clock.monotonic()))
        return rig.runner.admission._guarded_pass()


@pytest.mark.parametrize("written", [False, True], ids=["not_written", "written"])
def test_claim_whose_status_write_raises_is_settled_by_the_next_pass(rig, monkeypatch, caplog, written):
    job_id = rig.submit()

    assert _pass_whose_claim_write_raises(rig, monkeypatch, written) is PassResult.PENDING

    # Nothing tracks the job, whatever its stored status is now, and its sites got their resources back.
    assert "job admission pass failed: OSError: store down" in caplog.text
    assert rig.registry.views() == [] and _cancelled(rig) == list(rig.sites)
    assert rig.status(job_id) == (DISPATCHED if written else SUBMITTED)

    if written:
        # A job that is stored as dispatched and that no server tracks would stay so for good.
        assert rig.admit() is PassResult.IDLE
        assert rig.history(job_id) == [SUBMITTED, DISPATCHED, ABANDONED]
        assert rig.meta(job_id)[JobMetaKey.END_CAUSE.value]["source"] == CauseSource.BOOT.value
        assert rig.sent(DEPLOY) == [] and rig.server_jobs == {}
    else:
        assert rig.admit() is PassResult.ADMITTED
        assert rig.history(job_id) == [SUBMITTED, DISPATCHED, RUNNING]


@pytest.mark.parametrize("written", [False, True], ids=["not_written", "written"])
def test_stop_accepted_during_a_claim_whose_status_write_raises_is_carried_out(rig, monkeypatch, written):
    job_id = rig.submit()
    asked_at, accepted = rig.wall(), []

    # The write takes longer than a stop request waits for the outcome of the claim.
    result = _pass_whose_claim_write_raises(rig, monkeypatch, written, lambda: accepted.append(rig.stop(job_id)))

    assert result is PassResult.PENDING
    assert accepted == [StopResult(StopKind.STOP_ACCEPTED, SUBMITTED, ABORTED)]
    assert rig.registry.views() == [] and _cancelled(rig) == list(rig.sites)
    assert rig.admit() is PassResult.IDLE
    if written:
        assert rig.history(job_id) == [SUBMITTED, DISPATCHED, ABANDONED]
    else:
        # The job is still queued: it is stopped as a queued job is, with the cause of the request.
        assert rig.history(job_id) == [SUBMITTED, ABORTED]
        assert rig.meta(job_id)[JobMetaKey.END_CAUSE.value] == {
            "status": ABORTED,
            "reason": "aborted by admin",
            "source": CauseSource.ADMIN_ABORT.value,
            "time": asked_at,
        }
    assert rig.sent(DEPLOY) == [] and rig.server_jobs == {}
    assert [event for event, jid, _ in rig.events.fired if jid == job_id] == []


# Deploy


def test_admission_deploys_the_scheduled_job_with_the_runner_settings(rig):
    job_id = rig.run_job()

    assert rig.deploy_settings == {
        "workspace_root": rig.runner.workspace_root,
        "job_cert_valid_days": rig.runner.job_cert_valid_days,
        "fire_event": rig.runner.fire_event,
    }
    assert rig.told(DEPLOY, job_id) == list(rig.sites)
    assert rig.runner.admission._fl_ctx.get_prop(FLContextKey.CURRENT_JOB_ID) == job_id


def test_job_deployed_fires_after_the_deploy_policy_passed(make_rig):
    rig = make_rig(min_sites=2)
    passed = rig.run_job()
    assert rig.events.of(passed)[0] == EventType.JOB_DEPLOYED
    rig.timeline.assert_before("meta:job_clients", f"event:{EventType.JOB_DEPLOYED}", job_id=passed)

    rig.transport.refuse(DEPLOY, "site-2", "no space")
    violated = rig.run_job()
    _end(rig, violated)

    assert rig.status(violated) == FAILED_TO_RUN
    assert rig.events.of(violated) == [EventType.JOB_ABORTED]
    assert violated not in rig.server_jobs


def test_tolerated_deploy_failure_cancels_that_reservation_at_once(rig):
    rig.transport.refuse(DEPLOY, "site-2", "no space")

    job_id = rig.run_job()

    assert rig.status(job_id) == RUNNING
    assert _cancelled(rig) == ["site-2"]
    rig.timeline.assert_before(CANCEL, START)
    assert rig.told(START, job_id) == ["site-1"]
    assert rig.view(job_id).participants == {"site-1"}
    assert rig.meta(job_id)[JobMetaKey.JOB_CLIENTS.value] == [{"name": "site-1"}]
    assert rig.meta(job_id)[JobMetaKey.JOB_DEPLOY_DETAIL.value] == ["site-1: OK", "site-2: no space"]


def test_site_that_left_before_the_deploy_is_a_failed_site(make_rig):
    rig = make_rig(sites=THREE_SITES)
    job_id = rig.submit()
    rig.during("check", lambda: rig.logout("site-3"))

    rig.admit()

    assert rig.status(job_id) == RUNNING
    assert rig.view(job_id).participants == {"site-1", "site-2"}
    assert rig.view(job_id).unstarted_sites == {"site-3"}


def test_deploy_step_that_cannot_store_the_clients_of_the_job_fails_the_start(rig):
    job_id = rig.submit()
    rig.during("deploy", lambda: rig.store.fail_next("update_meta", RuntimeError("store down")))

    rig.admit()
    _end(rig, job_id)

    assert rig.status(job_id) == FAILED_TO_RUN
    assert rig.meta(job_id)[JobMetaKey.END_CAUSE.value]["reason"] == "RuntimeError: store down"
    assert job_id not in rig.server_jobs
    assert _cancelled(rig) == list(rig.sites)


def test_deploy_step_fails_when_the_job_is_no_longer_stored(rig, monkeypatch):
    job_id = rig.submit()
    update_meta = rig.store._manager.update_meta

    def missing_for_the_deploy_step(jid, meta, fl_ctx):
        if JobMetaKey.JOB_CLIENTS.value in meta:
            return False
        return update_meta(jid, meta, fl_ctx)

    monkeypatch.setattr(rig.store._manager, "update_meta", missing_for_the_deploy_step)

    rig.admit()

    assert rig.view(job_id).end_cause.reason == f"RuntimeError: job {job_id} is no longer stored"
    assert job_id not in rig.server_jobs


# Server job launch


def test_launch_hands_the_handle_and_the_launch_generation_to_the_record(rig):
    job_id = rig.submit()
    during_launch = []
    rig.during("launch_sj", lambda: during_launch.append((rig.view(job_id).admission, list(rig.spawner.started))))

    rig.admit()

    view = rig.view(job_id)
    assert (view.sj_live, view.generation, view.has_workspace, view.stats) == (True, "launch-1", True, True)
    assert rig.runner.is_server_job_reachable(job_id)
    # The exit of the server job process is watched once the launch call is over.
    assert during_launch == [(Adm.LAUNCH_SJ, ["job-admission", "job-finalizer", "job-close"])]
    assert rig.spawner.held("sj-watch-") == [f"sj-watch-{job_id}"]


def test_failed_launch_removes_the_run_folder_and_tracks_nothing(rig):
    rig.launch_error = RuntimeError("missing image")
    job_id = rig.submit()
    deployed = []
    rig.during("launch_sj", lambda: deployed.append(find_job_cert(rig.run_dir(job_id)) is not None))

    rig.admit()

    view = rig.view(job_id)
    assert (view.phase, view.has_workspace, view.sj_live, view.stats) == (Phase.ARCHIVING, False, False, False)
    assert view.end_cause.reason == "RuntimeError: missing image"
    assert not rig.runner.is_server_job_reachable(job_id)
    assert rig.spawner.held("sj-watch-") == []
    # Nothing will archive the run folder of a job without server job process: it goes, with the job credential.
    assert deployed == [True]
    assert not os.path.exists(rig.run_dir(job_id))
    assert _cancelled(rig) == list(rig.sites)
    assert rig.sent(START) == []
    assert _resource_stats_forgotten(rig, job_id)

    rig.run_close()

    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, FAILED_TO_RUN]
    assert rig.events.of(job_id) == [EventType.JOB_DEPLOYED, EventType.JOB_ABORTED]
    assert rig.told(DELETE_RUN, job_id) == list(rig.sites)
    assert rig.registry.views() == []
    assert "data:workspace" not in rig.timeline.kinds(job_id=job_id)


@pytest.mark.parametrize(
    "sj_code, status",
    [
        (JobReturnCode.EXCEPTION, RunStatus.FINISHED_EXECUTION_EXCEPTION),
        (JobReturnCode.SUCCESS, RunStatus.FINISHED_ABNORMAL),
    ],
)
def test_terminal_handle_starts_no_client(rig, sj_code, status):
    # A launcher can return the handle of a run that has ended, such as a pod that stayed pending for too long.
    rig.sj_exit_at_launch = sj_code

    job_id = rig.run_job()

    assert rig.sent(START) == []
    view = rig.view(job_id)
    assert (view.sj_live, view.sj_exit.code, view.end_cause.status) == (False, sj_code, status)
    assert view.end_cause.source is CauseSource.SJ_EXIT
    assert rig.spawner.held("sj-watch-") == []
    assert not rig.runner.is_server_job_reachable(job_id)
    assert _cancelled(rig) == list(rig.sites)
    assert rig.meta(job_id)[JobMetaKey.SJ_EXIT.value]["code"] == sj_code
    # The run folder, with whatever the server job process logged, is kept for the archive.
    assert view.has_workspace and os.path.isdir(rig.run_dir(job_id))

    rig.run_close()

    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, status.value]
    assert rig.events.of(job_id) == [EventType.JOB_DEPLOYED, EventType.JOB_ABORTED]
    assert rig.told(DELETE_RUN, job_id) == list(rig.sites)
    assert "data:workspace" in rig.timeline.kinds(job_id=job_id)
    assert not os.path.exists(rig.run_dir(job_id))
    assert rig.registry.views() == []
    # Stop messages go to job processes only: none is left, and none was started at a site.
    assert rig.sent(ABORT) == [] and rig.sent(SJ_ABORT) == []
    assert rig.sj(job_id).terminate_calls == 0
    assert _resource_stats_forgotten(rig, job_id)


class _UnreadableOnceHandle(FakeSJHandle):
    """Handle of a running server job process whose first status read fails."""

    def __init__(self, timeline, job_id):
        super().__init__(timeline, job_id)
        self.failed_polls = 0

    def poll(self):
        if not self.failed_polls:
            self.failed_polls = 1
            raise RuntimeError("cluster API is not reachable")
        return super().poll()


def test_handle_that_cannot_be_read_after_the_launch_is_left_to_the_exit_watcher(rig, monkeypatch, caplog):
    def launch(job, fl_ctx):
        rig.server_jobs[job.job_id] = _UnreadableOnceHandle(rig.timeline, job.job_id)
        return rig.sj(job.job_id), "launch-1"

    monkeypatch.setattr(job_admission, "launch_server_job", launch)

    job_id = rig.run_job()

    # The launch succeeded: the process is tracked and the job starts.
    assert rig.sj(job_id).failed_polls == 1
    assert "cannot read the state of the server job after its launch: RuntimeError" in caplog.text
    view = rig.view(job_id)
    assert (view.sj_live, view.sj_exit, view.end_cause, view.has_workspace) == (True, None, None, True)
    assert rig.status(job_id) == RUNNING
    assert rig.told(START, job_id) == list(rig.sites)
    assert rig.spawner.held("sj-watch-") == [f"sj-watch-{job_id}"]

    rig.sj_exit(job_id, JobReturnCode.EXCEPTION)

    assert rig.view(job_id).sj_exit.code == JobReturnCode.EXCEPTION
    rig.run_close()
    assert rig.status(job_id) == RunStatus.FINISHED_EXECUTION_EXCEPTION.value


@pytest.mark.parametrize(
    "code", [object(), decimal.Decimal(1), "Failed", True], ids=["object", "decimal", "str", "bool"]
)
def test_exit_code_after_the_launch_that_is_no_integer_is_left_to_the_exit_watcher(rig, caplog, code):
    # The handle of a custom launcher may return anything: only an integer tells that the process has ended.
    rig.sj_exit_at_launch = code

    job_id = rig.run_job()
    started = (rig.told(START, job_id), rig.spawner.held("sj-watch-"))
    rig.run_sj_threads()
    rig.run_close()

    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, RUNNING, RunStatus.FINISHED_ABNORMAL.value]
    assert rig.runner.jobs_blocking_shutdown() == []
    assert rig.runner.unpublished_job_ids() == []
    # The launch succeeded: the job was started and the exit watcher read the handle again.
    assert started == (list(rig.sites), [f"sj-watch-{job_id}"])
    assert rig.meta(job_id)[JobMetaKey.END_CAUSE.value]["reason"] == "server job process was lost"
    assert rig.meta(job_id)[JobMetaKey.SJ_EXIT.value]["code"] is None
    # Each of the two readers says what it could not read.
    assert (
        caplog.text.count(f"job {job_id}: the handle of the server job returned an exit code that is no integer") == 2
    )
    assert "stage 'publish'" not in caplog.text


def test_completed_report_during_launch_commits_without_starting_clients(rig, monkeypatch):
    summaries = []
    finalize_job = rig.runner.resource_stats.finalize_job
    monkeypatch.setattr(
        rig.runner.resource_stats, "finalize_job", lambda job_id: summaries.append(finalize_job(job_id))
    )
    job_id = rig.submit()
    acks = []
    rig.during("launch_sj", lambda: acks.append(rig.sj_report(job_id)))

    rig.admit()

    assert acks == [("ok", {})]
    assert rig.status(job_id) == RUNNING
    assert rig.sent(START) == []
    assert _cancelled(rig) == list(rig.sites)
    assert rig.view(job_id).unstarted_sites == set(rig.sites)

    rig.sj_exit(job_id, 0)
    rig.run_close()

    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, RUNNING, RunStatus.FINISHED_COMPLETED.value]
    assert rig.events.of(job_id) == [EventType.JOB_DEPLOYED, EventType.JOB_STARTED, EventType.JOB_COMPLETED]
    assert rig.told(DELETE_RUN, job_id) == list(rig.sites)
    assert rig.sent(ABORT) == []
    statuses = {entry["participant_name"]: entry.get("status") for entry in summaries[0]["participants"]}
    assert [statuses[site] for site in rig.sites] == ["disabled"] * len(rig.sites)


# Server job launch that waits for its process: the launcher makes the handle known before it waits


@pytest.mark.parametrize("stopped", [False, True], ids=["running", "stopped"])
def test_handle_published_during_launch_starts_no_watcher(rig, stopped):
    rig.launch_publishes_handle = True
    job_id = rig.submit()
    during_launch = []

    def while_the_launcher_waits():
        result = rig.stop(job_id) if stopped else None
        view = rig.view(job_id)
        during_launch.append((result, view.admission, view.sj_live, rig.runner.is_server_job_reachable(job_id)))
        during_launch.append(rig.spawner.held("sj-"))

    rig.during("launch_sj", while_the_launcher_waits)

    rig.admit()

    # The process is tracked from the moment its handle is known. The launcher still waits on that handle.
    accepted = StopResult(StopKind.STOP_ACCEPTED, DISPATCHED, ABORTED) if stopped else None
    assert during_launch == [(accepted, Adm.LAUNCH_SJ, True, True), []]
    # The exit is watched once the launch call is over, on the handle that was published.
    assert rig.spawner.started.count(f"sj-watch-{job_id}") == 1
    assert rig.spawner.held("sj-") == [f"sj-watch-{job_id}"]
    view = rig.view(job_id)
    assert (view.sj_live, view.generation, view.has_workspace) == (True, "launch-1", True)
    assert rig.status(job_id) == (DISPATCHED if stopped else RUNNING)
    assert rig.told(START, job_id) == ([] if stopped else list(rig.sites))
    # A stop is told to the process once, while its launch still waits.
    assert len(rig.sent(SJ_ABORT, job_id=job_id)) == (1 if stopped else 0)

    rig.sj_exit(job_id, JobReturnCode.ABORTED)

    assert rig.view(job_id).sj_exit.code == JobReturnCode.ABORTED
    if stopped:
        rig.run_close()
        assert rig.history(job_id) == [SUBMITTED, DISPATCHED, ABORTED]
        assert rig.events.of(job_id) == [EventType.JOB_DEPLOYED, EventType.JOB_ABORTED]
        assert "data:workspace" in rig.timeline.kinds(job_id=job_id)


def test_abort_during_blocking_launch_is_stored_and_kills_at_deadline(rig):
    rig.launch_publishes_handle = True
    job_id = rig.submit()
    seen = {}

    def abort_and_let_the_deadline_pass():
        seen["answer"] = rig.stop(job_id)
        seen["stored cause"] = rig.meta(job_id)[JobMetaKey.END_CAUSE.value]["reason"]
        seen["stop messages"] = len(rig.sent(SJ_ABORT, job_id=job_id))
        rig.clock.advance(CFG.sj_stop_timeout - 0.1)
        rig.run_due()
        seen["threads before the deadline"] = rig.spawner.held("sj-")
        rig.clock.advance(0.2)
        rig.run_due()
        seen["threads at the deadline"] = rig.spawner.held("sj-")
        # The kill is what ends the wait of the launcher.
        rig.spawner.run("sj-terminate-")
        seen["kills"] = rig.sj(job_id).terminate_calls

    rig.during("launch_sj", abort_and_let_the_deadline_pass)

    rig.admit()

    assert seen == {
        "answer": StopResult(StopKind.STOP_ACCEPTED, DISPATCHED, ABORTED),
        "stored cause": "aborted by admin",
        "stop messages": 1,
        "threads before the deadline": [],
        "threads at the deadline": [f"sj-terminate-{job_id}"],
        "kills": 1,
    }
    # The launch returned the handle of the killed process: its exit is read from it, and nobody has to watch it.
    view = rig.view(job_id)
    assert (view.sj_live, view.sj_exit.code, view.sj_exit.presumed) == (False, JobReturnCode.ABORTED, False)
    assert rig.meta(job_id)[JobMetaKey.SJ_EXIT.value]["code"] == JobReturnCode.ABORTED
    assert rig.spawner.held("sj-") == []
    assert rig.sent(START) == []
    assert _cancelled(rig) == list(rig.sites)
    # The run folder, with whatever the server job process logged, is kept for the archive.
    assert view.has_workspace and os.path.isdir(rig.run_dir(job_id))

    rig.run_close()

    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, ABORTED]
    assert rig.events.of(job_id) == [EventType.JOB_DEPLOYED, EventType.JOB_ABORTED]
    assert "data:workspace" in rig.timeline.kinds(job_id=job_id)
    assert rig.told(DELETE_RUN, job_id) == list(rig.sites)
    assert rig.registry.views() == []
    assert len(rig.sent(SJ_ABORT)) == 1 and rig.sj(job_id).terminate_calls == 1


def test_terminate_called_once_after_abort_and_graceful_exit(rig):
    rig.launch_publishes_handle = True
    job_id = rig.submit()
    during_launch = []

    def abort_and_the_process_ends_by_itself():
        rig.stop(job_id)
        stop_messages = len(rig.sent(SJ_ABORT, job_id=job_id))
        rig.sj(job_id).exit(JobReturnCode.ABORTED)
        during_launch.append((stop_messages, rig.view(job_id).sj_live, rig.spawner.held("sj-")))

    rig.during("launch_sj", abort_and_the_process_ends_by_itself)

    rig.admit()

    # The process followed the stop message. Nobody but the launcher waits on it while the launch call is in
    # flight, so its exit is read when that call returns.
    assert during_launch == [(1, True, [])]
    view = rig.view(job_id)
    assert (view.sj_live, view.sj_exit.code, view.sj_exit.presumed) == (False, JobReturnCode.ABORTED, False)
    # For a launcher, terminate() also releases what the launch created: it is called after the exit was read.
    assert rig.spawner.held("sj-") == [f"sj-terminate-{job_id}"]
    assert rig.sj(job_id).terminate_calls == 0
    rig.run_sj_threads()
    assert rig.sj(job_id).terminate_calls == 1

    rig.clock.advance(10 * CFG.sj_stop_timeout)
    rig.run_due()
    rig.run_sj_threads()
    rig.run_close()

    assert rig.sj(job_id).terminate_calls == 1
    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, ABORTED]
    assert rig.sent(START) == [] and len(rig.sent(SJ_ABORT)) == 1


@pytest.mark.parametrize("launch", ["returns", "raises"])
def test_handle_callback_is_on_the_context_only_while_the_launch_call_is_in_flight(rig, launch):
    rig.launch_publishes_handle = True
    if launch == "raises":
        rig.launch_error = RuntimeError("the process did not come up")
    fl_ctx = rig.runner.admission._fl_ctx
    job_id = rig.submit()
    during_launch = []
    rig.during("launch_sj", lambda: during_launch.append(callable(fl_ctx.get_prop(FLContextKey.JOB_HANDLE_CALLBACK))))

    rig.admit()

    assert during_launch == [True]
    # The context serves every job of the admission: the next launch must not find the callback of this job.
    assert fl_ctx.get_prop(FLContextKey.JOB_HANDLE_CALLBACK) is None
    if launch == "returns":
        assert rig.status(job_id) == RUNNING
        return
    # What a failed launch made known is killed at once, and archived with the job.
    assert rig.view(job_id).end_cause.reason == "RuntimeError: the process did not come up"
    assert sorted(rig.spawner.held("sj-")) == [f"sj-terminate-{job_id}", f"sj-watch-{job_id}"]
    rig.run_sj_threads()
    assert rig.sj(job_id).terminate_calls == 1
    assert rig.view(job_id).sj_exit.code == JobReturnCode.ABORTED
    rig.run_close()
    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, FAILED_TO_RUN]
    assert "data:workspace" in rig.timeline.kinds(job_id=job_id)


@pytest.mark.parametrize("second_handle", ["returned", "published"])
def test_launch_that_gives_another_handle_than_it_published_fails(rig, monkeypatch, second_handle):
    handles = []

    def launch(job, fl_ctx):
        published, other = (FakeSJHandle(rig.timeline, job.job_id) for _ in range(2))
        handles.extend([published, other])
        rig.server_jobs[job.job_id] = published
        publish_job_handle(published, fl_ctx)
        # The process of the other handle has ended: a job that took its state for the tracked one would end so.
        other.exit(JobReturnCode.EXECUTION_ERROR)
        if second_handle == "published":
            publish_job_handle(other, fl_ctx)
            return published, "launch-1"
        return other, "launch-1"

    monkeypatch.setattr(job_admission, "launch_server_job", launch)

    job_id = rig.run_job()

    published, other = handles
    assert rig.sent(START) == []
    view = rig.view(job_id)
    assert view.end_cause.reason == "RuntimeError: launcher published a different job handle"
    assert (view.sj_live, view.sj_exit) == (True, None)
    # The server tracks the handle that was published first, and only that one: it is killed at once.
    assert sorted(rig.spawner.held("sj-")) == [f"sj-terminate-{job_id}", f"sj-watch-{job_id}"]
    rig.run_sj_threads()
    assert (published.terminate_calls, other.terminate_calls) == (1, 0)
    assert rig.view(job_id).sj_exit.code == JobReturnCode.ABORTED
    rig.run_close()
    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, FAILED_TO_RUN]


# Client start


def test_job_clients_meta_is_set_before_start_and_not_narrowed(rig):
    job_id = rig.submit()
    rig.transport.silence(START, "site-2")
    start_client_job = rig.engine.start_client_job
    sent_with_the_start_request = []

    def start(job, client_sites, fl_ctx):
        sent_with_the_start_request.append(list(job.meta[JobMetaKey.JOB_CLIENTS.value]))
        return start_client_job(job, client_sites, fl_ctx)

    rig.engine.start_client_job = start
    stored_before_start = []
    rig.during("start_clients", lambda: stored_before_start.append(rig.meta(job_id)[JobMetaKey.JOB_CLIENTS.value]))

    rig.admit()

    both = [{"name": "site-1"}, {"name": "site-2"}]
    assert sent_with_the_start_request == [both]
    assert stored_before_start == [both]
    # A site that did not answer the start request stays a client of the job.
    assert rig.status(job_id) == RUNNING
    assert rig.meta(job_id)[JobMetaKey.JOB_CLIENTS.value] == both
    assert rig.view(job_id).job_clients == both


def test_no_reply_site_stays_tracked(rig, caplog):
    rig.transport.silence(START, "site-2")

    job_id = rig.run_job()

    assert rig.status(job_id) == RUNNING
    assert f"start job ({job_id}): 1 of 2 client(s) did not start the job: site-2: no reply" in caplog.text
    assert rig.site_states(job_id) == {"site-2": RosterReason.START_NO_REPLY}
    assert rig.view(job_id).participants == set(rig.sites)
    # Its reservation is given back; a site that did start the job consumed it.
    assert _cancelled(rig) == ["site-2"]
    # It may run a job process: it is not told to stop it, and its report of the end is taken.
    assert rig.runner.get_abort_jobs("site-2", [job_id]) == []
    assert rig.heartbeat("site-2", [job_id]) == []
    assert rig.site_states(job_id) == {}
    rig.client_report("site-2", job_id, reason=ClientEndReason.CRASHED, detail="execution_exception: crashed")
    assert rig.site_states(job_id) == {"site-2": RosterReason.CJ_ENDED}
    assert rig.runner.get_abort_jobs("site-2", [job_id]) == [job_id]


def test_site_without_session_at_the_start_did_not_answer(make_rig):
    rig = make_rig(sites=THREE_SITES)
    job_id = rig.submit()
    rig.during("launch_sj", lambda: rig.logout("site-3"))

    rig.admit()

    assert rig.told(START, job_id) == ["site-1", "site-2"]
    assert rig.status(job_id) == RUNNING
    assert rig.site_states(job_id) == {"site-3": RosterReason.START_NO_REPLY}


@pytest.mark.parametrize(
    "step, loss",
    [
        ("deploy", "error"),
        ("deploy", "no_reply"),
        ("start_clients", "error"),
        ("start_clients", "no_reply"),
        ("start_clients", "cj_ended"),
    ],
)
@pytest.mark.parametrize(
    "policy, violation",
    [
        ({"min_sites": 1}, None),
        ({"min_sites": 2}, "1 usable site(s) < min_sites 2; lost: ['site-2']"),
        ({"min_sites": 1, "required": ("site-2",)}, "required site(s) lost: ['site-2']"),
    ],
    ids=["tolerant", "min_sites", "required"],
)
def test_start_policy_matches_deploy_policy(make_rig, step, loss, policy, violation):
    rig = make_rig(**policy)
    job_id = rig.submit()
    kind = DEPLOY if step == "deploy" else START
    if loss == "error":
        rig.transport.refuse(kind, "site-2", "no gpu")
    elif loss == "no_reply":
        rig.transport.silence(kind, "site-2")
    else:
        rig.during(
            "start_clients",
            lambda: rig.client_report("site-2", job_id, ClientEndReason.CRASHED, "execution_exception: crashed"),
        )

    rig.admit()

    if violation is None:
        assert rig.status(job_id) == RUNNING
        assert rig.view(job_id).end_cause is None
        if step == "deploy":
            assert rig.view(job_id).participants == {"site-1"}
        else:
            assert list(rig.site_states(job_id)) == ["site-2"]
        return
    cause = rig.view(job_id).end_cause
    assert (cause.status, cause.source, cause.reason) == (
        RunStatus.FAILED_TO_RUN,
        CauseSource.START_FAILURE,
        violation,
    )
    _end(rig, job_id)
    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, FAILED_TO_RUN]
    assert (job_id in rig.server_jobs) == (step == "start_clients")


@pytest.mark.parametrize(
    "body, detail", [("exception_occurred: boom", "exception_occurred: boom"), ("", f"return code {ReturnCode.ERROR}")]
)
def test_start_reply_without_error_prefix_but_with_an_error_code_is_a_failed_start(
    rig, monkeypatch, caplog, body, detail
):
    site_reply = rig.transport._site_reply

    def reply(site, request):
        answer = site_reply(site, request)
        if request.topic == TrainingTopic.START_JOB and site == "site-2":
            answer = Message(topic=answer.topic, body=body)
            answer.set_header(MsgHeader.RETURN_CODE, ReturnCode.ERROR)
        return answer

    monkeypatch.setattr(rig.transport, "_site_reply", reply)

    job_id = rig.run_job()

    # The site answered, and it did not start the job: it is not waited for, its reservation is given back.
    assert rig.status(job_id) == RUNNING
    assert rig.site_states(job_id) == {"site-2": RosterReason.START_FAILED}
    assert rig.view(job_id).unstarted_sites == {"site-2"}
    assert _cancelled(rig) == ["site-2"]
    assert f"start job ({job_id}): 1 of 2 client(s) did not start the job: site-2: {detail}" in caplog.text
    lost = rig.sj_probe(job_id, 0).roster[RosterKey.SITES]["site-2"]
    assert (lost[RosterKey.STATE], lost[RosterKey.DETAIL]) == (Liveness.LOST, detail)


def test_start_refusal_with_a_huge_multi_line_text_is_kept_and_logged_as_one_bounded_line(rig, caplog):
    # 200 kB over three lines, the second of which reads like a line of the server log.
    forged = "2026-01-01 00:00:00,000 - JobRunner - INFO - job x: finished"
    rig.transport.refuse(START, "site-2", f"no gpu\r\n{forged}\n" + "A" * 200_000)

    job_id = rig.run_job()

    assert rig.status(job_id) == RUNNING
    # No reader of the job record shows the text of a site, so the record itself is read.
    kept = rig.runner.registry._records[job_id].sites["site-2"].detail
    assert len(kept) == ProcessEndCause.MAX_DETAIL and kept.isprintable()
    assert kept.startswith(f"{ERROR_MSG_PREFIX}: no gpu  {forged} AAAA")
    # One refusal is one line of the server log, whatever line breaks its text carries.
    warnings = [record.getMessage() for record in caplog.records if "did not start the job" in record.getMessage()]
    assert warnings == [f"start job ({job_id}): 1 of 2 client(s) did not start the job: site-2: {kept}"]
    # The server job, which logs the detail of a lost site, gets the start of that line.
    lost = rig.sj_probe(job_id, 0).roster[RosterKey.SITES]["site-2"]
    assert (lost[RosterKey.STATE], lost[RosterKey.DETAIL]) == (Liveness.LOST, kept[:MAX_DETAIL_LENGTH])


def test_client_report_during_start_does_not_fail_start(make_rig):
    rig = make_rig()
    job_id = rig.submit()
    during_start = {}

    def report():
        rig.client_report("site-1", job_id, ClientEndReason.CRASHED, "execution_exception: boom")
        during_start["roster"] = rig.sj_hello(job_id).roster

    rig.during("start_clients", report)

    rig.admit()

    assert rig.status(job_id) == RUNNING
    assert rig.site_states(job_id) == {"site-1": RosterReason.CJ_ENDED}
    # Until the start is committed the server job sees no loss; from then on it learns it with its next probe.
    ok = {RosterKey.STATE: Liveness.OK, RosterKey.REASON: "", RosterKey.DETAIL: ""}
    assert during_start["roster"][RosterKey.VERSION] == 0
    assert during_start["roster"][RosterKey.SITES] == {"site-1": ok, "site-2": ok}
    roster = rig.sj_probe(job_id, 0).roster
    assert roster[RosterKey.VERSION] > 0
    assert roster[RosterKey.SITES]["site-1"][RosterKey.STATE] == Liveness.LOST
    # The site that ended is not told to stop; its reservation was taken by the start it answered.
    assert rig.sent(ABORT) == []
    assert _cancelled(rig) == []


def test_client_report_during_start_fails_a_start_that_needs_the_site(make_rig):
    rig = make_rig(min_sites=2)
    job_id = rig.submit()
    rig.during(
        "start_clients", lambda: rig.client_report("site-1", job_id, ClientEndReason.CRASHED, "execution_exception")
    )

    rig.admit()
    _end(rig, job_id)

    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, FAILED_TO_RUN]
    assert rig.meta(job_id)[JobMetaKey.END_CAUSE.value]["reason"] == "1 usable site(s) < min_sites 2; lost: ['site-1']"
    assert rig.told(ABORT, job_id) == ["site-2"]
    assert len(rig.sent(SJ_ABORT, job_id=job_id)) == 1
    assert rig.registry.views() == []


def test_unsafe_report_during_start_fails_the_start(rig):
    job_id = rig.submit()
    rig.during(
        "start_clients",
        lambda: rig.client_report("site-1", job_id, ClientEndReason.UNSAFE_JOB, "execution_exception: bad component"),
    )

    rig.admit()
    _end(rig, job_id)

    # The policy of the job would tolerate the loss of one site: a site that rejects the job stops it all the same.
    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, FAILED_TO_RUN]
    reason = rig.meta(job_id)[JobMetaKey.END_CAUSE.value]["reason"]
    assert reason == "site site-1 rejected the job as unsafe: execution_exception: bad component"
    assert rig.told(ABORT, job_id) == ["site-2"]
    assert len(rig.sent(SJ_ABORT, job_id=job_id)) == 1
    assert rig.events.of(job_id) == [EventType.JOB_DEPLOYED, EventType.JOB_ABORTED]


# Commit


def test_job_started_fires_synchronously_before_the_next_schedule_call(make_rig, monkeypatch):
    rig = make_rig(max_jobs=1)
    first, second = rig.submit(), rig.submit()
    handle_event, when_started = rig.events.handle_event, []

    def record(event_type, fl_ctx):
        if event_type == EventType.JOB_STARTED:
            when_started.append((rig.status(first), rig.view(first).admission, rig.registry.closable()))
        handle_event(event_type, fl_ctx)

    monkeypatch.setattr(rig.events, "handle_event", record)

    assert rig.admit() is PassResult.ADMITTED

    assert rig.events.fired[-1][:2] == (EventType.JOB_STARTED, first)
    # The start is announced once it is stored and while admission still holds the job: the job cannot be
    # closed, so its end cannot be announced first.
    assert when_started == [(RUNNING, Adm.COMMIT, None)]
    rig.timeline.assert_before("store:RUNNING", f"event:{EventType.JOB_STARTED}", job_id=first)
    assert rig.scheduler.scheduled_jobs == [first]
    # The scheduler took its slot in the event handler, so the next pass finds it full.
    assert rig.admit() is PassResult.PENDING
    assert rig.status(second) == SUBMITTED


def test_start_that_cannot_be_recorded_is_unwound(rig):
    job_id = rig.submit()
    rig.during("start_clients", lambda: rig.store.fail_next("transition_status", RuntimeError("store down")))

    rig.admit()
    _end(rig, job_id)

    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, FAILED_TO_RUN]
    assert rig.meta(job_id)[JobMetaKey.END_CAUSE.value]["reason"] == "RuntimeError: store down"
    assert EventType.JOB_STARTED not in rig.events.of(job_id)
    assert sorted(rig.told(ABORT, job_id)) == list(rig.sites)


def test_start_whose_running_status_is_refused_is_unwound(rig, monkeypatch):
    job_id = rig.submit()
    transition_status = rig.store._manager.transition_status

    def refuse_running(jid, expected, new, fl_ctx, extra_meta=None):
        if new == RunStatus.RUNNING:
            return False
        return transition_status(jid, expected, new, fl_ctx, extra_meta=extra_meta)

    monkeypatch.setattr(rig.store._manager, "transition_status", refuse_running)

    rig.admit()

    assert rig.view(job_id).end_cause.reason == "cannot record RUNNING"
    assert EventType.JOB_STARTED not in rig.events.of(job_id)


def test_failing_job_started_handler_does_not_fail_the_start(rig, monkeypatch):
    job_id = rig.submit()
    fire_job_event = rig.runner.fire_job_event

    def fire(event_type, *args):
        if event_type == EventType.JOB_STARTED:
            raise RuntimeError("handler failed")
        fire_job_event(event_type, *args)

    monkeypatch.setattr(rig.runner, "fire_job_event", fire)

    rig.admit()

    assert rig.status(job_id) == RUNNING
    assert rig.view(job_id).end_cause is None


# Stop, failure and unwind


@pytest.mark.parametrize("window", ["control", "selection", "after_check", "deploy", "deploy_error"])
def test_abort_wins_prevents_launch(rig, window):
    job_id = rig.submit()
    results = []

    def abort():
        results.append(rig.stop(job_id))

    if window == "selection":
        abort()
    elif window == "after_check":
        rig.during("check", abort)
    elif window in ("deploy", "deploy_error"):
        rig.during("deploy", abort)
        if window == "deploy_error":
            rig.deploy_error = RuntimeError("deployment failed")

    rig.admit()
    rig.run_close()

    if window == "control":
        assert rig.status(job_id) == RUNNING
        assert job_id in rig.server_jobs
        return
    queued = window in ("selection", "after_check")
    kind = StopKind.ABORTED_BEFORE_START if queued else StopKind.STOP_ACCEPTED
    assert results == [StopResult(kind, ABORTED if queued else DISPATCHED, ABORTED)]
    assert rig.status(job_id) == ABORTED
    assert rig.meta(job_id)[JobMetaKey.END_CAUSE.value]["reason"] == "aborted by admin"
    assert rig.server_jobs == {}
    assert rig.sent(START) == []
    assert rig.registry.views() == []
    # A job that was aborted in the queue fires no event; one that was being deployed was announced to nobody.
    assert rig.events.of(job_id) == ([] if queued else [EventType.JOB_ABORTED])
    if window != "selection":
        assert _cancelled(rig) == list(rig.sites)
    if not queued:
        # A job that never got a server job process has no workspace: its close does not look for one to archive.
        assert rig.meta(job_id)[JobMetaKey.ARCHIVE.value] == {"state": "none", "detail": ""}


@pytest.mark.parametrize("step", ["deploy", "launch_sj", "start_clients"])
@pytest.mark.parametrize("secure_logging", ["false", "true"])
def test_abort_while_slow_operation_is_outstanding(rig, step, secure_logging, monkeypatch):
    monkeypatch.setenv("NVFLARE_SECURE_LOGGING", secure_logging)
    job_id, other_job = rig.submit(), None
    results = {}
    answered_during_the_step = []

    def abort_both():
        nonlocal other_job
        other_job = rig.submit()
        # A step that is in flight holds back neither the stop of its own job nor the stop of another one.
        results["other"] = rig.stop(other_job)
        results["own"] = rig.stop(job_id)
        results["again"] = rig.stop(job_id)

    def abort_both_from_another_thread():
        # The thread of the step could take a lock again that the step holds; an admin command cannot.
        stopper = threads.start(abort_both)
        stopper.join(WAIT_TIMEOUT)
        answered_during_the_step.append(not stopper.is_alive())

    rig.during(step, abort_both_from_another_thread)

    with ThreadGroup() as threads:
        rig.admit()
    _end(rig, job_id)

    assert answered_during_the_step == [True]
    assert results["other"] == StopResult(StopKind.ABORTED_BEFORE_START, ABORTED, ABORTED)
    assert results["own"] == StopResult(StopKind.STOP_ACCEPTED, DISPATCHED, ABORTED)
    assert results["again"] == StopResult(StopKind.ALREADY_ENDING, DISPATCHED, ABORTED)
    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, ABORTED]
    assert rig.events.of(job_id)[-1] == EventType.JOB_ABORTED
    assert EventType.JOB_STARTED not in rig.events.of(job_id)
    assert bool(rig.sent(START)) == (step == "start_clients")
    assert (job_id in rig.server_jobs) == (step != "deploy")


@pytest.mark.parametrize("failure", ["deploy", "launch", "start", "stop", "cancel"])
def test_failure_releases_start_claim_and_preserves_abort(rig, failure):
    job_id = rig.submit()
    if failure == "deploy":
        rig.deploy_error = RuntimeError("deploy failed")
    elif failure == "launch":
        rig.launch_error = RuntimeError("launch failed")
    else:

        def fail_the_start(*args):
            raise RuntimeError("start failed")

        rig.engine.start_client_job = fail_the_start
        if failure == "stop":
            rig.transport.fail(SJ_ABORT, RuntimeError("stop failed"))
            rig.transport.fail(ABORT, RuntimeError("stop failed"))
        if failure == "cancel":
            rig.transport.fail(CANCEL, RuntimeError("cancellation failed"))

    rig.admit()
    _end(rig, job_id)

    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, FAILED_TO_RUN]
    assert _cancelled(rig) == list(rig.sites)
    assert rig.registry.views() == []
    assert rig.stop(job_id) == StopResult(StopKind.ALREADY_FINISHED, FAILED_TO_RUN, FAILED_TO_RUN)


@pytest.mark.parametrize("failure", ["launch_exception", "client_exception"])
def test_start_failure_releases_pending_gpu_reservations(rig, monkeypatch, failure):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    ctx = FLContext()
    managers = {
        site: GPUResourceManager(2, 0, ignore_host=True, exclusive=True, expiration_period=300) for site in rig.sites
    }
    requirement = {"num_of_gpus": 1}
    sites = {SiteType.SERVER: DispatchInfo("app", {}, None)}
    for site, manager in managers.items():
        enough, token = manager.check_resources(requirement, ctx)
        assert enough
        sites[site] = DispatchInfo("app", requirement, token)

    def cancel(resource_check_results, resource_reqs, fl_ctx):
        for site, (_, token) in resource_check_results.items():
            managers[site].cancel_resources(resource_reqs[site], token, ctx)

    rig.engine.cancel_client_resources = cancel
    allocated = {}
    started = []

    def start_clients(*args):
        started.append(args)
        allocated["site-1"] = managers["site-1"].allocate_resources(requirement, sites["site-1"].token, ctx)
        raise RuntimeError("client startup failed")

    rig.engine.start_client_job = start_clients
    if failure == "launch_exception":
        rig.launch_error = RuntimeError("missing image")
    job_id = rig.submit()

    admission = rig.runner.admission
    admission._admit(rig.store.get_job(job_id, ctx), sites, admission._fl_ctx)
    _end(rig, job_id)

    assert rig.status(job_id) == FAILED_TO_RUN
    assert bool(started) == (failure == "client_exception")
    # Pending reservations can be used again at once, while a GPU that a started client took stays held.
    for site, manager in managers.items():
        enough, _ = manager.check_resources({"num_of_gpus": 2}, ctx)
        assert enough is (site not in allocated)


def test_abort_before_start_cancels_reservations_and_removes_deployment(rig):
    job_id = rig.submit()
    results = []
    rig.during("deploy", lambda: results.append(rig.stop(job_id)))

    rig.admit()

    assert results == [StopResult(StopKind.STOP_ACCEPTED, DISPATCHED, ABORTED)]
    assert _cancelled(rig) == list(rig.sites)
    assert rig.told(DEPLOY, job_id) == list(rig.sites)
    assert not os.path.exists(rig.run_dir(job_id))
    assert rig.server_jobs == {}
    assert rig.sent(DELETE_RUN) == []

    rig.run_close()

    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, ABORTED]
    assert rig.events.of(job_id) == [EventType.JOB_ABORTED]
    assert rig.told(DELETE_RUN, job_id) == list(rig.sites)
    rig.timeline.assert_before(f"store:{ABORTED}", DELETE_RUN, job_id=job_id)
    assert rig.registry.views() == []
    # Stop messages go to job processes only: none was started.
    assert rig.sent(ABORT) == [] and rig.sent(SJ_ABORT) == []


def test_delete_run_reaches_sites_that_never_started(make_rig):
    rig = make_rig(sites=("site-1", "site-2", "site-3", "site-4"))
    rig.transport.refuse(DEPLOY, "site-2", "no space")
    rig.transport.silence(DEPLOY, "site-3")
    rig.transport.refuse(START, "site-4", "no gpu")
    job_id = rig.run_job()
    assert rig.status(job_id) == RUNNING
    assert rig.view(job_id).unstarted_sites == {"site-2", "site-3", "site-4"}

    rig.sj_report(job_id)
    rig.client_report("site-1", job_id)
    rig.sj_exit(job_id, 0)
    rig.run_close()

    assert rig.status(job_id) == RunStatus.FINISHED_COMPLETED.value
    assert rig.told(DELETE_RUN, job_id) == ["site-2", "site-3", "site-4"]


def test_delete_run_follows_a_deploy_step_that_failed_after_its_requests_were_sent(rig):
    rig.deploy_error = RuntimeError("server app cannot be deployed")

    job_id = rig.run_job()
    rig.run_close()

    assert rig.status(job_id) == FAILED_TO_RUN
    assert rig.told(DEPLOY, job_id) == list(rig.sites)
    assert rig.told(DELETE_RUN, job_id) == list(rig.sites)
    assert not os.path.exists(rig.run_dir(job_id))
    assert rig.meta(job_id)[JobMetaKey.END_CAUSE.value]["reason"] == "RuntimeError: server app cannot be deployed"


@pytest.mark.parametrize("ended_by", ["failed_deploy", "failed_launch", "stop_during_start"])
def test_unwind_persists_deploy_detail(rig, ended_by):
    job_id = rig.submit()
    detail = ["site-1: OK", "site-2: OK"]
    if ended_by == "failed_deploy":
        # The deploy step itself never stored what it had found when it failed.
        rig.deploy_error = RuntimeError("server app cannot be deployed")
        detail = ["server: server app cannot be deployed"]
    elif ended_by == "failed_launch":
        rig.launch_error = RuntimeError("missing image")
    else:
        rig.during("start_clients", lambda: rig.stop(job_id))

    rig.admit()
    _end(rig, job_id)

    assert rig.status(job_id) == (ABORTED if ended_by == "stop_during_start" else FAILED_TO_RUN)
    assert rig.meta(job_id)[JobMetaKey.JOB_DEPLOY_DETAIL.value] == detail


def test_unwind_started_site_needs_abort_not_cancel(make_rig):
    rig = make_rig(sites=THREE_SITES)
    rig.transport.refuse(START, "site-2", "no gpu")
    rig.transport.silence(START, "site-3")
    job_id = rig.submit()
    rig.during("start_clients", lambda: rig.stop(job_id))

    rig.admit()

    # The stop reached every site while its start request was in flight; once the replies are in, the
    # sites that may run a job process are told again and the others get their reservation back.
    assert rig.told(ABORT, job_id) == ["site-1", "site-2", "site-3", "site-1", "site-3"]
    assert _cancelled(rig) == ["site-2", "site-3"]
    rig.timeline.assert_before("meta:end_cause", ABORT, job_id=job_id)

    _end(rig, job_id)

    assert rig.status(job_id) == ABORTED
    assert rig.told(DELETE_RUN, job_id) == ["site-2"]


def test_stop_during_start_ends_aborted(rig):
    job_id = rig.submit()
    results = []
    rig.during("start_clients", lambda: results.append(rig.stop(job_id, StopSource.ADMIN_ABORT, "aborted by ann")))

    rig.admit()

    assert results == [StopResult(StopKind.STOP_ACCEPTED, DISPATCHED, ABORTED)]
    rig.timeline.assert_before("meta:end_cause", SJ_ABORT, job_id=job_id)
    rig.timeline.assert_before("meta:end_cause", ABORT, job_id=job_id)
    assert [request["reason"] for request in rig.sent(SJ_ABORT, job_id=job_id)] == ["aborted by ann"]

    # The server job process may still report that its workflows completed, and exit normally.
    assert rig.sj_report(job_id) == ("ok", {"stop": "stop_requested", "detail": "aborted by ann"})
    rig.sj_exit(job_id, 0)
    rig.run_close()

    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, ABORTED]
    assert rig.events.of(job_id) == [EventType.JOB_DEPLOYED, EventType.JOB_ABORTED]
    assert rig.meta(job_id)[JobMetaKey.END_CAUSE.value] == {
        "status": ABORTED,
        "reason": "aborted by ann",
        "source": CauseSource.ADMIN_ABORT.value,
        "time": rig.wall(),
    }


@pytest.mark.parametrize("window", ["start_clients", "commit"])
def test_running_write_cannot_follow_terminal_status(rig, window, monkeypatch):
    job_id = rig.submit()
    during = {}

    def sj_crashes():
        rig.sj_exit(job_id, 1)
        during["view"] = rig.view(job_id)
        during["closable"] = rig.registry.closable()

    if window == "start_clients":
        rig.during("start_clients", sj_crashes)
    else:
        disable_clients = rig.runner.resource_stats.disable_clients

        def crash_then_disable(jid, names):
            if "view" not in during and rig.view(job_id).admission is Adm.COMMIT:
                sj_crashes()
            disable_clients(jid, names)

        monkeypatch.setattr(rig.runner.resource_stats, "disable_clients", crash_then_disable)

    rig.admit()

    # The job has ended, but it is not closed while its admission is in flight.
    assert during["view"].end_cause.status == RunStatus.FINISHED_EXECUTION_EXCEPTION
    assert (during["view"].phase, during["closable"]) == (Phase.ENDING, None)
    rig.run_close()

    exception = RunStatus.FINISHED_EXECUTION_EXCEPTION.value
    if window == "start_clients":
        assert rig.history(job_id) == [SUBMITTED, DISPATCHED, exception]
        assert rig.events.of(job_id) == [EventType.JOB_DEPLOYED, EventType.JOB_ABORTED]
    else:
        assert rig.history(job_id) == [SUBMITTED, DISPATCHED, RUNNING, exception]
        assert rig.events.of(job_id) == [EventType.JOB_DEPLOYED, EventType.JOB_STARTED, EventType.JOB_COMPLETED]
    assert set(rig.told(ABORT, job_id)) == set(rig.sites)


@pytest.mark.parametrize(
    "case, sj_code, status",
    [
        ("sj_alive", None, RunStatus.FAILED_TO_RUN),
        ("sj_exited_nonzero", 1, RunStatus.FINISHED_EXECUTION_EXCEPTION),
        ("sj_exited_before", 0, RunStatus.FINISHED_ABNORMAL),
    ],
)
def test_failed_start_leaves_nothing_behind(make_rig, case, sj_code, status):
    rig = make_rig(min_sites=2)
    rig.transport.refuse(START, "site-2", "no gpu")
    job_id = rig.submit()
    if sj_code is not None:
        rig.during("start_clients", lambda: rig.sj_exit(job_id, sj_code))

    rig.admit()

    assert rig.view(job_id).end_cause.status == status
    # The site that started the job is stopped once its reply is in, also when the server job process is
    # already gone. A stop that went out while the start requests were in flight reached both sites.
    in_flight = [] if case == "sj_alive" else ["site-1", "site-2"]
    assert rig.told(ABORT, job_id) == in_flight + ["site-1"]
    assert len(rig.sent(SJ_ABORT, job_id=job_id)) == (1 if case == "sj_alive" else 0)
    _end(rig, job_id)

    assert rig.history(job_id) == [SUBMITTED, DISPATCHED, status.value]
    assert rig.events.of(job_id) == [EventType.JOB_DEPLOYED, EventType.JOB_ABORTED]
    assert rig.registry.views() == []
    assert _resource_stats_forgotten(rig, job_id)
    # The workspace of a job whose server job process was launched is archived, without the job credential.
    assert "data:workspace" in rig.timeline.kinds(job_id=job_id)
    assert not os.path.exists(rig.run_dir(job_id))
    assert _cancelled(rig) == ["site-2"]
    assert rig.told(DELETE_RUN, job_id) == ["site-2"]
    assert rig.runner.get_abort_jobs("site-1", [job_id]) == [job_id]


# Resource statistics


@pytest.mark.parametrize("leftovers_removable", [True, False])
def test_start_continues_when_resource_stats_setup_fails(rig, monkeypatch, caplog, leftovers_removable):
    def unsafe_path(*args):
        raise OSError("unsafe path")

    discarded = []

    def discard(run_dir):
        discarded.append(run_dir)
        if not leftovers_removable:
            raise OSError("still unsafe")

    monkeypatch.setattr(rig.runner.resource_stats, "start_job", unsafe_path)
    monkeypatch.setattr(rig.runner.resource_stats, "discard_run_artifacts", discard)

    job_id = rig.run_job()

    assert rig.status(job_id) == RUNNING
    assert rig.view(job_id).stats is False
    assert discarded == [rig.run_dir(job_id)]
    assert f"Resource statistics are unavailable for job ({job_id}): OSError: unsafe path" in caplog.text
    # A job without statistics is closed without them, and without a wait for the reports of the sites.
    caplog.clear()
    rig.sj_report(job_id)
    rig.sj_exit(job_id, 0)
    assert rig.run_close() == 1
    assert rig.status(job_id) == RunStatus.FINISHED_COMPLETED.value
    errors = [record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR]
    assert [text for text in errors if "resource statistics" in text] == []


def test_start_registers_the_scheduled_client_sites_for_resource_statistics(rig, monkeypatch):
    registered = []
    start_job = rig.runner.resource_stats.start_job

    def record(*args):
        registered.append(args)
        start_job(*args)

    monkeypatch.setattr(rig.runner.resource_stats, "start_job", record)
    rig.transport.refuse(DEPLOY, "site-2", "no space")

    job_id = rig.run_job()

    # Every scheduled site is expected, also one that takes no part; the name of the job is not involved.
    assert registered == [(job_id, list(rig.sites), rig.run_dir(job_id))]
    assert "resource_participants" not in rig.meta(job_id)


@pytest.mark.parametrize("failed_at", ["deploy", "start"])
def test_site_that_takes_no_part_renders_disabled_and_a_silent_participant_missing(make_rig, monkeypatch, failed_at):
    rig = make_rig(sites=THREE_SITES)
    rig.transport.refuse(DEPLOY if failed_at == "deploy" else START, "site-2", "refused")
    summaries = []
    finalize_job = rig.runner.resource_stats.finalize_job
    monkeypatch.setattr(
        rig.runner.resource_stats, "finalize_job", lambda job_id: summaries.append(finalize_job(job_id))
    )
    job_id = rig.run_job()
    rig.stop(job_id)

    _end(rig, job_id)

    statuses = {entry["participant_name"]: entry.get("status") for entry in summaries[0]["participants"]}
    assert (statuses["site-1"], statuses["site-2"], statuses["site-3"]) == ("missing", "disabled", "missing")
