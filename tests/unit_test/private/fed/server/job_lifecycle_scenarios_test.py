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

"""What the server parent does to a job, seen from outside.

Each scenario drives the real admin handlers and cell callbacks of a server
parent whose boundaries are fakes, and checks only what an admin, a client site
or a server job can observe: stored statuses, replies, job events and the
requests the server sends.
"""

from functools import partial

import pytest

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import AdminCommandNames
from nvflare.apis.job_def import RunStatus
from nvflare.apis.job_launcher_spec import JobReturnCode
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.fuel.hci.proto import MetaKey, MetaStatusValue
from nvflare.private.defs import TrainingTopic
from tests.job_lifecycle_test_utils import COMPLETED, EXECUTION_EXCEPTION, UNSAFE_JOB, WORKSPACE_STORED, SPScenario

pytestmark = pytest.mark.timeout(10)

SUBMITTED = RunStatus.SUBMITTED.value
DISPATCHED = RunStatus.DISPATCHED.value
RUNNING = RunStatus.RUNNING.value
FINISHED_COMPLETED = RunStatus.FINISHED_COMPLETED.value
FINISHED_ABORTED = RunStatus.FINISHED_ABORTED.value
FINISHED_EXECUTION_EXCEPTION = RunStatus.FINISHED_EXECUTION_EXCEPTION.value
FINISHED_ABNORMAL = RunStatus.FINISHED_ABNORMAL.value
FAILED_TO_RUN = RunStatus.FAILED_TO_RUN.value
ABANDONED = RunStatus.ABANDONED.value

STARTED = EventType.JOB_STARTED
ENDED = EventType.JOB_COMPLETED
STOPPED = EventType.JOB_ABORTED

RESERVATION_CANCELLED = f"cp:{TrainingTopic.CANCEL_RESOURCE}"
SJ_STOP = f"sj:{AdminCommandNames.ABORT}"


@pytest.fixture
def new_sp(tmp_path, monkeypatch):
    scenarios = []

    def create(**options):
        scenarios.append(SPScenario(tmp_path, monkeypatch, **options))
        return scenarios[-1]

    try:
        yield create
    finally:
        for scenario in scenarios:
            scenario.close()


@pytest.fixture
def sp(new_sp):
    return new_sp()


def reply_status(reply):
    return reply[MetaKey.STATUS]


def run_job(sp, name="job"):
    job = sp.submit(name)
    sp.admit()
    assert sp.status(job) == RUNNING
    return job


def complete(sp, job):
    """The workflows of the job end, its server job and its client jobs report and leave."""
    sp.sj_report(job, COMPLETED)
    sp.sj_exit(job, JobReturnCode.SUCCESS)
    for site in sp.sites:
        sp.client_outcome(site, job, COMPLETED)
    sp.settle()


def let_waits_run_out(sp):
    """Let the server do all it does for its jobs when no site reports anything anymore."""
    sp.settle()
    sp.clock.advance(sp.client_end_grace)
    sp.settle()


def test_completed_job(sp):
    job = run_job(sp)

    complete(sp, job)

    assert sp.history(job) == [SUBMITTED, DISPATCHED, RUNNING, FINISHED_COMPLETED]
    assert sp.events(job) == [STARTED, ENDED]
    assert sp.tracked() == set()
    assert sp.thread_alive("admission") and sp.thread_alive("finalizer")


def test_server_job_reports_a_failure(sp):
    job = run_job(sp)

    sp.sj_report(job, EXECUTION_EXCEPTION)
    sp.sj_exit(job, JobReturnCode.SUCCESS)
    let_waits_run_out(sp)

    assert sp.history(job) == [SUBMITTED, DISPATCHED, RUNNING, FINISHED_EXECUTION_EXCEPTION]
    assert sp.events(job) == [STARTED, ENDED]
    assert sp.stop_targets(job) == set(sp.sites)
    assert sp.tracked() == set()


@pytest.mark.parametrize(
    "exit_code, status",
    [
        (JobReturnCode.EXECUTION_ERROR, FINISHED_EXECUTION_EXCEPTION),
        (ProcessExitCode.INFRASTRUCTURE_ERROR, FINISHED_ABNORMAL),
    ],
    ids=["exit_1", "exit_104"],
)
def test_server_job_exits_without_a_report(sp, exit_code, status):
    job = run_job(sp)

    sp.sj_exit(job, exit_code)
    let_waits_run_out(sp)

    assert sp.history(job) == [SUBMITTED, DISPATCHED, RUNNING, status]
    assert sp.events(job) == [STARTED, ENDED]
    assert sp.stop_targets(job) == set(sp.sites)
    assert sp.tracked() == set()


def test_abort_of_a_running_job(sp):
    job = run_job(sp)

    assert reply_status(sp.abort(job)) == MetaStatusValue.OK
    sp.settle()
    assert sp.sent(SJ_STOP) and sp.stop_targets(job) == set(sp.sites)
    sp.sj_exit(job, JobReturnCode.SUCCESS)
    let_waits_run_out(sp)

    assert sp.history(job) == [SUBMITTED, DISPATCHED, RUNNING, FINISHED_ABORTED]
    assert sp.events(job) == [STARTED, STOPPED, ENDED]
    assert sp.tracked() == set()


def test_abort_of_a_queued_job(sp):
    job = sp.submit()

    assert reply_status(sp.abort(job)) == MetaStatusValue.OK
    sp.admit()
    sp.settle()

    assert sp.history(job) == [SUBMITTED, FINISHED_ABORTED]
    assert sp.events(job) == []
    assert sp.sent() == []


def test_deploy_that_breaks_the_site_policy(new_sp):
    sp = new_sp(min_sites=2)
    sp.refuse("site-1", "deploy")
    job = sp.submit()

    sp.admit()
    sp.settle()

    assert sp.status(job) == FAILED_TO_RUN
    assert RUNNING not in sp.history(job)
    assert sp.events(job) == [STOPPED]
    assert {cancelled["site"] for cancelled in sp.sent(RESERVATION_CANCELLED)} == set(sp.sites)
    assert sp.tracked() == set()
    assert sp.thread_alive("admission")


def test_delete_of_a_finished_job(sp):
    job = run_job(sp)
    complete(sp, job)

    assert reply_status(sp.delete(job)) == MetaStatusValue.OK

    assert sp.status(job) is None
    assert sp.events(job) == [STARTED, ENDED]
    assert reply_status(sp.abort(job)) == MetaStatusValue.INVALID_JOB_ID


def test_finished_job_frees_its_scheduler_slot(new_sp):
    sp = new_sp(max_jobs=1)
    first = run_job(sp, "first")
    second = sp.submit("second")

    sp.admit()
    assert sp.status(second) == SUBMITTED

    complete(sp, first)
    sp.admit()
    assert sp.status(second) == RUNNING


def test_site_is_told_to_abort_a_job_the_server_does_not_run(sp):
    job = run_job(sp)

    assert sp.heartbeat("site-1", [job, "job-of-an-earlier-server"]) == ["job-of-an-earlier-server"]


@pytest.mark.parametrize(
    "step",
    [
        pytest.param("scan", marks=pytest.mark.xfail(strict=True, reason="A1")),
        pytest.param("check", marks=pytest.mark.xfail(strict=True, reason="A1")),
        pytest.param("deploy", marks=pytest.mark.xfail(strict=True, reason="A1")),
    ],
)
def test_delete_during_admission_keeps_admission_alive(sp, step):
    claimed = step == "deploy"
    victim = sp.submit("victim")
    held = sp.hold(step)
    sp.admit()
    assert held.entered.is_set()

    reply = sp.delete(victim)
    held.release.set()
    sp.settle()

    assert sp.thread_alive("admission")
    if claimed:
        assert reply_status(reply) == MetaStatusValue.JOB_RUNNING
        assert sp.status(victim) == RUNNING
    else:
        assert reply_status(reply) == MetaStatusValue.OK
        assert sp.history(victim) == [SUBMITTED]
        assert sp.status(victim) is None
        assert sp.tracked() == set()
    if step == "check":
        assert {cancelled["site"] for cancelled in sp.sent(RESERVATION_CANCELLED)} == set(sp.sites)
    follower = sp.submit("follower")
    sp.admit()
    assert sp.status(follower) == RUNNING


@pytest.mark.xfail(strict=True, reason="C6")
def test_abort_then_shutdown_then_boot_publishes_aborted(sp):
    job = run_job(sp)

    assert reply_status(sp.abort(job)) == MetaStatusValue.OK
    assert reply_status(sp.shutdown()) == MetaStatusValue.OK
    sp.reboot()

    assert sp.history(job) == [SUBMITTED, DISPATCHED, RUNNING, FINISHED_ABORTED]
    assert reply_status(sp.abort(job)) == MetaStatusValue.OK
    assert sp.status(job) == FINISHED_ABORTED
    assert reply_status(sp.delete(job)) == MetaStatusValue.OK
    assert sp.status(job) is None


@pytest.mark.xfail(strict=True, reason="A7")
def test_boot_marks_untracked_jobs_abandoned(sp):
    running = run_job(sp, "running")
    sp.hold("start_clients")
    starting = sp.submit("starting")
    sp.admit()
    assert sp.status(starting) == DISPATCHED

    sp.reboot()

    assert sp.history(running) == [SUBMITTED, DISPATCHED, RUNNING, ABANDONED]
    assert sp.history(starting) == [SUBMITTED, DISPATCHED, ABANDONED]
    assert sp.events(running) == [STARTED]
    assert sp.events(starting) == []
    for job in (running, starting):
        assert reply_status(sp.abort(job)) == MetaStatusValue.OK
        assert sp.status(job) == ABANDONED
        assert reply_status(sp.delete(job)) == MetaStatusValue.OK
        assert sp.status(job) is None


@pytest.mark.parametrize(
    "min_sites",
    [
        pytest.param(1, id="tolerated", marks=pytest.mark.xfail(strict=True, reason="B1")),
        pytest.param(2, id="violated", marks=pytest.mark.xfail(strict=True, reason="B1")),
    ],
)
def test_client_failure_during_the_start_window(new_sp, min_sites):
    sp = new_sp(min_sites=min_sites)
    start = sp.hold("start_clients")
    job = sp.submit()
    sp.admit()
    assert start.entered.is_set()

    sp.client_outcome("site-1", job, EXECUTION_EXCEPTION)
    start.release.set()
    sp.settle()

    assert sp.thread_alive("admission")
    if min_sites == 1:
        assert sp.status(job) == RUNNING
        assert sp.sj_liveness(job) == {"site-1": "lost", "site-2": "ok"}
        assert not sp.sent(SJ_STOP)
        sp.sj_report(job, COMPLETED)
        sp.sj_exit(job, JobReturnCode.SUCCESS)
        sp.client_outcome("site-2", job, COMPLETED)
        let_waits_run_out(sp)
        assert sp.history(job) == [SUBMITTED, DISPATCHED, RUNNING, FINISHED_COMPLETED]
        assert sp.events(job) == [STARTED, ENDED]
    else:
        assert sp.sent(SJ_STOP) and "site-2" in sp.stop_targets(job)
        sp.sj_exit(job, JobReturnCode.SUCCESS)
        let_waits_run_out(sp)
        assert sp.history(job) == [SUBMITTED, DISPATCHED, FAILED_TO_RUN]
        assert sp.events(job) == [STOPPED]
    assert sp.tracked() == set()


def admin_abort(sp, job):
    return partial(sp.abort, job)


def server_stop_of_an_earlier_shutdown(sp, job):
    """The shutdown is accepted while the job is queued; its server stop reaches the job after the claim."""
    server_stop = sp.hold("server_stop")
    assert reply_status(sp.shutdown()) == MetaStatusValue.OK
    return server_stop.release.set


def cc_shutdown(sp, job):
    return sp.cc_shutdown


def unsafe_job_report(sp, job):
    return partial(sp.client_outcome, "site-1", job, EXECUTION_EXCEPTION, reason=UNSAFE_JOB)


@pytest.mark.parametrize(
    "prepare_stop, status",
    [
        pytest.param(admin_abort, FINISHED_ABORTED, id="admin", marks=pytest.mark.xfail(strict=True, reason="B2")),
        pytest.param(
            server_stop_of_an_earlier_shutdown,
            FINISHED_ABORTED,
            id="forced_shutdown",
            marks=pytest.mark.xfail(strict=True, reason="B2"),
        ),
        pytest.param(cc_shutdown, FINISHED_ABORTED, id="cc", marks=pytest.mark.xfail(strict=True, reason="B2")),
        pytest.param(
            unsafe_job_report, FAILED_TO_RUN, id="client_unsafe", marks=pytest.mark.xfail(strict=True, reason="B2")
        ),
    ],
)
def test_stop_during_the_start_window_is_kept(sp, prepare_stop, status):
    job = sp.submit()
    stop = prepare_stop(sp, job)
    start = sp.hold("start_clients")
    sp.admit()
    assert start.entered.is_set()

    stop()
    sp.settle()
    start.release.set()
    sp.settle()
    sp.sj_report(job, COMPLETED)
    sp.sj_exit(job, JobReturnCode.SUCCESS)
    let_waits_run_out(sp)

    assert sp.history(job) == [SUBMITTED, DISPATCHED, status]
    assert sp.events(job) == [STOPPED]
    assert sp.sent(SJ_STOP) and "site-2" in sp.stop_targets(job)


@pytest.mark.xfail(strict=True, reason="B5")
def test_shutdown_and_restart_see_a_job_in_the_start_window(sp):
    start = sp.hold("start_clients")
    job = sp.submit()
    sp.admit()
    assert start.entered.is_set()

    for reply in (sp.shutdown(), sp.restart()):
        assert reply_status(reply) == MetaStatusValue.JOB_RUNNING
        assert job in reply[MetaKey.INFO]
    start.release.set()
    sp.settle()

    assert sp.status(job) == RUNNING
    follower = sp.submit("follower")
    sp.admit()
    assert sp.status(follower) == RUNNING


def lose_the_report(sp, site):
    sp.heartbeat(site, [])


def reregister(sp, site):
    sp.reregister(site)
    sp.heartbeat(site, [])


def log_out(sp, site):
    sp.logout(site)


@pytest.mark.parametrize(
    "lose",
    [
        pytest.param(lose_the_report, id="lost_report", marks=pytest.mark.xfail(strict=True, reason="C1")),
        pytest.param(reregister, id="reregistered", marks=pytest.mark.xfail(strict=True, reason="C1")),
        pytest.param(log_out, id="logout", marks=pytest.mark.xfail(strict=True, reason="C1")),
    ],
)
def test_client_loss_after_a_completed_report_keeps_completed(sp, lose):
    job = run_job(sp)
    for site in sp.sites:
        assert sp.heartbeat(site, [job]) == []
    sp.sj_report(job, COMPLETED)
    sp.sj_exit(job, JobReturnCode.SUCCESS)
    sp.client_outcome("site-1", job, COMPLETED)
    sp.settle()
    assert sp.status(job) == RUNNING

    lose(sp, "site-2")
    let_waits_run_out(sp)

    assert sp.history(job) == [SUBMITTED, DISPATCHED, RUNNING, FINISHED_COMPLETED]
    assert sp.events(job) == [STARTED, ENDED]


@pytest.mark.xfail(strict=True, reason="I7")
def test_cc_shutdown_then_boot_publishes_aborted(sp):
    job = run_job(sp)

    sp.cc_shutdown()
    sp.reboot()

    assert sp.history(job) == [SUBMITTED, DISPATCHED, RUNNING, FINISHED_ABORTED]


@pytest.mark.parametrize(
    "stage",
    [
        pytest.param("report_wait", marks=pytest.mark.xfail(strict=True, reason="M5")),
        pytest.param("archive", marks=pytest.mark.xfail(strict=True, reason="M5")),
        pytest.param("publish", marks=pytest.mark.xfail(strict=True, reason="M5")),
    ],
)
def test_shutdown_during_finalization_is_recovered(sp, stage):
    job = run_job(sp)
    sp.sj_report(job, COMPLETED)
    sp.sj_exit(job, JobReturnCode.SUCCESS)
    if stage == "report_wait":
        sp.settle()
    else:
        held = sp.hold(stage)
        for site in sp.sites:
            sp.client_outcome(site, job, COMPLETED)
        sp.settle()
        assert held.entered.is_set()
    assert sp.status(job) == RUNNING

    refused = sp.shutdown()
    assert reply_status(refused) == MetaStatusValue.JOB_RUNNING
    assert job in refused[MetaKey.INFO]
    sp.abort(job)
    assert reply_status(sp.shutdown()) == MetaStatusValue.OK
    sp.reboot()

    assert sp.history(job) == [SUBMITTED, DISPATCHED, RUNNING, FINISHED_COMPLETED]
    assert sp.timeline.kinds(job_id=job).count(WORKSPACE_STORED) <= 1


@pytest.mark.xfail(strict=True, reason="H1")
def test_reregistered_site_reaches_the_server_job(sp):
    job = run_job(sp)
    for site in sp.sites:
        assert sp.heartbeat(site, [job]) == []

    sp.reregister("site-1")
    sp.heartbeat("site-1", [])

    assert sp.sj_liveness(job)["site-1"] in ("suspect", "lost")
    assert sp.sj_liveness(job)["site-2"] == "ok"
    sp.abort(job)
    sp.settle()
    assert sp.stop_targets(job) == set(sp.sites)


@pytest.mark.parametrize(
    "command",
    [
        pytest.param("disable", marks=pytest.mark.xfail(strict=True, reason="H2")),
        pytest.param("remove", marks=pytest.mark.xfail(strict=True, reason="H2")),
    ],
)
def test_disabled_or_removed_site_reaches_the_server_job(sp, command):
    job = run_job(sp)
    for site in sp.sites:
        assert sp.heartbeat(site, [job]) == []

    if command == "disable":
        sp.disable("site-1")
        sp.sweep()
        assert sp.sj_liveness(job) == {"site-1": "lost", "site-2": "ok"}
        assert sp.heartbeat("site-1", [job]) == [job]
    else:
        sp.remove("site-1")
        sp.sweep()
        assert sp.sj_liveness(job) == {"site-1": "suspect", "site-2": "ok"}
        assert sp.heartbeat("site-1", [job]) == []
        assert sp.sj_liveness(job) == {"site-1": "ok", "site-2": "ok"}
    assert sp.thread_alive("sweep")
