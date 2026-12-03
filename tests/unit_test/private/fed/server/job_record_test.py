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

import copy
import dataclasses
import itertools
import logging
import random
import sys
import threading
from dataclasses import dataclass, field
from typing import Callable, Optional

import pytest

from nvflare.apis.client import Client
from nvflare.apis.job_def import Job, JobMetaKey, RunStatus
from nvflare.apis.job_scheduler_spec import DispatchInfo
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.private.defs import ClientEndReason
from nvflare.private.fed.server.job_record import (
    ARCHIVE_RETRY_BUDGET,
    CLIENT_REASON_UNSAFE_JOB,
    CLOSE_RETRY_CAP,
    EXIT_NOT_OBSERVED,
    MAX_REASON_LENGTH,
    NOT_TRACKED,
    STOP_SOURCES,
    TERMINATE_AT_KILL_DEADLINE,
    TERMINATE_FOR_CLEANUP,
    WATCH_RETRY_MAX,
    Adm,
    ArchiveState,
    BootAction,
    BootKind,
    CausePersisted,
    CauseSource,
    Claimed,
    ClientReport,
    ClientsStarted,
    Close,
    CloseFailed,
    CloseProgress,
    CloseStage,
    Commit,
    Deploy,
    Deployed,
    Done,
    Drop,
    EndCause,
    IllegalTransition,
    JobRecord,
    JobRegistry,
    LaunchSJ,
    LifecycleConfig,
    Outcome,
    PersistCause,
    PersistSJExit,
    Phase,
    Published,
    Resolved,
    Site,
    SiteHeartbeat,
    SiteLost,
    SiteState,
    SiteSuspected,
    SJAnswer,
    SJExit,
    SJExited,
    SJHandlePublished,
    SJHello,
    SJLaunched,
    SJProbe,
    SJProc,
    SJReport,
    SJReported,
    StartClients,
    Started,
    StartWatcher,
    StepFailed,
    Stop,
    StopClients,
    StopKind,
    StopReply,
    StopResult,
    StopSJ,
    StopSource,
    TerminateSJ,
    Tick,
    Unwind,
    UnwindPlan,
    Unwound,
    WatchFailed,
    boot_action,
    classify_sj_exit,
)
from nvflare.private.fed.server.job_roster import Liveness, RosterKey, RosterReason
from nvflare.private.fed.utils.end_cause import EndReason, ProcessEndCause
from tests.timing_utils import WAIT_TIMEOUT, ManualClock, ThreadGroup

JOB_ID = "job-1"
SITES = ("site-1", "site-2", "site-3")
GENERATION = "generation-1"
CFG = LifecycleConfig()
WALL_AHEAD = 1_000_000.0
REGISTRY_LOGGER = "nvflare.private.fed.server.job_record.JobRegistry"

COMPLETED = RunStatus.FINISHED_COMPLETED
ABORTED = RunStatus.FINISHED_ABORTED
ABNORMAL = RunStatus.FINISHED_ABNORMAL
EXECUTION_EXCEPTION = RunStatus.FINISHED_EXECUTION_EXCEPTION
FAILED_TO_RUN = RunStatus.FAILED_TO_RUN


class _Handle:
    """Stands for a launcher handle. The record only stores it and hands it back in effects."""

    def __deepcopy__(self, memo):
        return self


HANDLE = _Handle()

STOP_REASON = "aborted by admin"
STOP_CAUSE = EndCause(ABORTED, STOP_REASON, CauseSource.ADMIN_ABORT, time=5.0)
STOP = Stop(STOP_CAUSE)
REPORT_REASON = "workflows_done: all rounds done"
REPORT = SJReported(COMPLETED, REPORT_REASON)
NOT_TRACKED_ANSWER = SJAnswer(
    tracked=False, stop=EndReason.NOT_TRACKED, detail="the server does not track a server job process for this job"
)
TRACKED = SJAnswer(tracked=True)
OK_STATE = (Liveness.OK, "", "")


def _client_dict(name):
    return Client(name, f"token-of-{name}").to_dict()


def _deployed(ok=SITES, failed=None, registered=None):
    registered = ok if registered is None else registered
    return Deployed(frozenset(ok), dict(failed or {}), [Client(name, f"token-of-{name}") for name in registered])


def _launched(exit_code=None, stats=False, handle=HANDLE):
    return SJLaunched(handle, GENERATION, exit_code, stats)


def _clients_started(ok=SITES, failed=None, no_reply=()):
    return ClientsStarted(frozenset(ok), dict(failed or {}), frozenset(no_reply))


def _roster(version, sites, min_sites=1, required_sites=()):
    return {
        RosterKey.VERSION: version,
        RosterKey.MIN_SITES: min_sites,
        RosterKey.REQUIRED_SITES: list(required_sites),
        RosterKey.SITES: {
            name: {RosterKey.STATE: state, RosterKey.REASON: reason, RosterKey.DETAIL: detail}
            for name, (state, reason, detail) in sites.items()
        },
    }


def _exit_meta(code, time, presumed=False, post_run_error=None):
    return {"code": code, "time": time, "presumed": presumed, "post_run_error": post_run_error}


def _new_record(job_id=JOB_ID, sites=SITES, min_sites=1, required_sites=()):
    job = Job(job_id, resource_spec={}, deploy_map={}, meta={}, min_sites=min_sites, required_sites=required_sites)
    return JobRecord(job=job, sites={name: Site(name, DispatchInfo("app", {}, f"token-{name}")) for name in sites})


# Event prefixes that lead a fresh record to a state. A number among the events advances the clock.
CLAIMED = (Claimed(True),)
DEPLOYED = CLAIMED + (_deployed(),)
LAUNCHED = DEPLOYED + (_launched(),)
CLIENTS_STARTED = LAUNCHED + (_clients_started(),)
RUNNING = CLIENTS_STARTED + (Started(True),)
RUNNING_WITH_STATS = DEPLOYED + (_launched(stats=True), _clients_started(), Started(True))
STOPPED = (STOP, CausePersisted(True))
REPORTED = (REPORT, CausePersisted(True))
ENDING = RUNNING + REPORTED
ARCHIVING = ENDING + (SJExited(0),)
DONE = ARCHIVING + (Published(True),)
SITE_2_LOST_DURING_THE_LAUNCH = DEPLOYED + (SiteLost("site-2", RosterReason.CLIENT_DISABLED),)


class _Harness:
    """A registry on a manual clock, with the record of one job.

    The wall clock of the registry reads differently from its monotonic clock, as the real ones do: `wall` is
    what stored times are compared with, `now` what deadlines are compared with.
    """

    def __init__(self, *setup, tracked=True, **record_args):
        self.clock = ManualClock()
        self.registry = JobRegistry(CFG, clock=self.clock.monotonic, wall=lambda: self.wall)
        self.record = _new_record(**record_args)
        if tracked:
            assert self.registry.begin_claim(self.record)
        self.run(*setup)

    @property
    def now(self):
        return self.clock.monotonic()

    @property
    def wall(self):
        return self.clock.time() + WALL_AHEAD

    def apply(self, event, job_id=JOB_ID) -> Outcome:
        outcome = self.registry.apply(job_id, event)
        self.registry.check(job_id)
        return outcome

    def run(self, *steps, job_id=JOB_ID):
        for step in steps:
            if isinstance(step, (int, float)):
                self.clock.advance(step)
            else:
                self.apply(step, job_id)

    def track(self, job_id, *setup, **record_args) -> JobRecord:
        record = _new_record(job_id, **record_args)
        assert self.registry.begin_claim(record)
        self.run(*setup, job_id=job_id)
        return record

    def site(self, name) -> Site:
        return self.record.sites[name]

    def snapshot(self) -> Optional[JobRecord]:
        """Returns a copy of everything the record holds; None when the job has no record."""
        if not self.registry.has(JOB_ID):
            return None
        return copy.deepcopy(dataclasses.replace(self.record, job=None))

    def column(self) -> str:
        return self.registry.view(JOB_ID).phase.value if self.registry.has(JOB_ID) else "absent"


@dataclass(frozen=True)
class Row:
    name: str
    setup: tuple
    event: object
    check: Optional[Callable] = None  # (harness, the record before the event, outcome)
    raises: Optional[type] = None
    column: str = ""  # of the table of external events
    record_args: dict = field(default_factory=dict)


def _unchanged(reply=None):
    def check(h, before, outcome):
        assert outcome == Outcome(reply)
        assert h.snapshot() == before

    return check


def _run_row(row: Row) -> None:
    h = _Harness(*row.setup, tracked=row.column != "absent", **row.record_args)
    if row.column:
        assert h.column() == row.column
    before = h.snapshot()
    if row.raises:
        with pytest.raises(row.raises):
            h.registry.apply(JOB_ID, row.event)
        assert h.snapshot() == before
        return
    outcome = h.apply(row.event)
    row.check(h, before, outcome)


# ---------------------------------------------------------------------------------------------------------------
# Admission events
# ---------------------------------------------------------------------------------------------------------------


def _start_failure(h, reason):
    return EndCause(FAILED_TO_RUN, reason, CauseSource.START_FAILURE, time=h.wall)


def _claim_is_dropped(h, before, outcome):
    assert outcome == Outcome(Drop())
    assert not h.registry.has(JOB_ID)
    assert h.registry.wait_cause_resolved(JOB_ID, 0.0) is Resolved.GONE


def _stopped_claim_is_dropped_with_its_stop(h, before, outcome):
    # The stop was accepted: whoever drops the job is told that the job still has to be stopped.
    assert outcome == Outcome(Drop(STOP_CAUSE))
    assert outcome.reply.stop is STOP_CAUSE
    assert not h.registry.has(JOB_ID)
    assert h.registry.wait_cause_resolved(JOB_ID, 0.0) is Resolved.GONE


def _stopped_claim_unwinds(h, before, outcome):
    # The stop was kept in memory while the claim was in flight: it is written now that the job is claimed.
    assert outcome == Outcome(Unwind(UnwindPlan(cancel=SITES, remove_run_dir=True)), (PersistCause(STOP_CAUSE),))
    assert (h.record.stored_status, h.record.admission) == (RunStatus.DISPATCHED, Adm.UNWIND)
    assert not any(site.reservation_open for site in h.record.sites.values())


def _claim_goes_on_to_deploy(h, before, outcome):
    assert outcome == Outcome(Deploy())
    assert (h.record.stored_status, h.record.admission) == (RunStatus.DISPATCHED, Adm.DEPLOY)
    assert h.record.phase is Phase.DEPLOYING


def _deploy_goes_on_to_launch(h, before, outcome):
    assert outcome == Outcome(LaunchSJ(cancel=("site-3",)))
    assert [(s.state, s.client, s.detail, s.reservation_open) for s in h.record.sites.values()] == [
        (SiteState.DEPLOYED, _client_dict("site-1"), "", True),
        (SiteState.DEPLOYED, _client_dict("site-2"), "", True),
        (SiteState.DEPLOY_FAILED, None, "no space", False),
    ]
    assert h.record.admission is Adm.LAUNCH_SJ
    assert h.record.roster_version == 0
    assert h.record.end_cause is None


def _stopped_deploy_unwinds(h, before, outcome):
    assert outcome == Outcome(Unwind(UnwindPlan(cancel=SITES, remove_run_dir=True)))
    assert h.record.admission is Adm.UNWIND
    assert [s.state for s in h.record.sites.values()] == [SiteState.DEPLOYED] * 3
    assert h.record.end_cause is STOP_CAUSE


def _deploy_fails_the_start(reason):
    def check(h, before, outcome):
        cause = _start_failure(h, reason)
        assert outcome == Outcome(Unwind(UnwindPlan(cancel=SITES, remove_run_dir=True)), (PersistCause(cause),))
        assert h.record.end_cause == cause
        assert h.record.admission is Adm.UNWIND
        assert h.record.stop_requested

    return check


def _handle_is_stored_without_a_watcher(h, before, outcome):
    assert outcome == Outcome()
    assert h.record.sj == SJProc(HANDLE)
    assert h.record.admission is Adm.LAUNCH_SJ


def _launch_goes_on_to_start_the_clients(h, before, outcome):
    assert outcome == Outcome(StartClients(sites=("site-1", "site-2")), (StartWatcher(HANDLE),))
    assert [s.state for s in h.record.sites.values()] == [
        SiteState.START_SENT,
        SiteState.START_SENT,
        SiteState.DEPLOY_FAILED,
    ]
    assert h.record.sj == SJProc(HANDLE, generation=GENERATION, watched=True)
    assert h.record.stats
    assert h.record.admission is Adm.START_CLIENTS
    assert h.record.roster_version == 0


def _launch_starts_only_the_sites_that_are_not_lost(h, before, outcome):
    assert outcome == Outcome(StartClients(sites=("site-1", "site-3")), (StartWatcher(HANDLE),))
    assert [(s.state, s.lost, s.reservation_open) for s in h.record.sites.values()] == [
        (SiteState.START_SENT, "", True),
        (SiteState.DEPLOYED, RosterReason.CLIENT_DISABLED, True),
        (SiteState.START_SENT, "", True),
    ]
    assert h.record.admission is Adm.START_CLIENTS


def _terminal_handle_starts_no_client(h, before, outcome):
    cause = EndCause(
        EXECUTION_EXCEPTION, "server job exited with code 1 without reporting its outcome", CauseSource.SJ_EXIT, h.wall
    )
    assert outcome == Outcome(
        Unwind(UnwindPlan(cancel=SITES, remove_run_dir=False)),
        (PersistCause(cause), PersistSJExit(_exit_meta(1, h.wall))),
    )
    assert h.record.sj.exit == SJExit(1, h.wall)
    assert h.record.end_cause == cause
    assert [s.state for s in h.record.sites.values()] == [SiteState.DEPLOYED] * 3
    assert not h.record.stop_requested


def _stopped_launch_unwinds_and_stops_the_server_job(h, before, outcome):
    assert outcome == Outcome(
        Unwind(UnwindPlan(cancel=SITES, remove_run_dir=False)), (StartWatcher(HANDLE), StopSJ(STOP_REASON))
    )
    assert h.record.sj.kill_at == before.end_mono + CFG.sj_stop_timeout
    assert [s.state for s in h.record.sites.values()] == [SiteState.DEPLOYED] * 3


def _start_is_committed_with_the_tolerated_losses(h, before, outcome):
    assert outcome == Outcome(Commit(disable=("site-2",), cancel=("site-2", "site-3")))
    assert [(s.state, s.suspect, s.lost, s.detail, s.reservation_open) for s in h.record.sites.values()] == [
        (SiteState.STARTED, "", "", "", False),
        (SiteState.DEPLOYED, "", RosterReason.START_FAILED, "launch refused", False),
        (SiteState.START_SENT, RosterReason.START_NO_REPLY, "", "", False),
    ]
    assert h.record.roster_version == before.roster_version + 2
    assert h.record.admission is Adm.COMMIT
    assert h.record.end_cause == before.end_cause


def _start_is_committed_without_the_site_that_was_not_asked(h, before, outcome):
    assert outcome == Outcome(Commit(disable=("site-2",), cancel=("site-2",)))
    assert [(s.state, s.lost, s.reservation_open) for s in h.record.sites.values()] == [
        (SiteState.STARTED, "", False),
        (SiteState.DEPLOYED, RosterReason.CLIENT_DISABLED, False),
        (SiteState.STARTED, "", False),
    ]
    assert h.record.admission is Adm.COMMIT
    assert h.registry.view(JOB_ID).unstarted_sites == {"site-2"}
    assert h.registry.abort_jobs("site-2", [JOB_ID]) == [JOB_ID]


def _stopped_start_unwinds_and_stops_the_clients_again(h, before, outcome):
    assert all(site.stop_issued for site in before.sites.values())
    assert outcome == Outcome(Unwind(UnwindPlan(cancel=(), remove_run_dir=False)), (StopClients(SITES, STOP_REASON),))
    assert [s.state for s in h.record.sites.values()] == [SiteState.STARTED] * 3
    assert h.record.admission is Adm.UNWIND


def _stopped_start_does_not_stop_a_site_that_refused_it(h, before, outcome):
    assert outcome == Outcome(
        Unwind(UnwindPlan(cancel=("site-3",), remove_run_dir=False)),
        (StopClients(("site-1", "site-2"), STOP_REASON),),
    )
    assert [s.state for s in h.record.sites.values()] == [SiteState.STARTED, SiteState.STARTED, SiteState.DEPLOYED]
    assert h.record.admission is Adm.UNWIND


def _missing_reply_fails_the_start(h, before, outcome):
    cause = _start_failure(h, "2 usable site(s) < min_sites 3; lost: ['site-3']")
    assert outcome == Outcome(Unwind(UnwindPlan(cancel=("site-3",), remove_run_dir=False)), (PersistCause(cause),))
    assert (h.site("site-3").state, h.site("site-3").suspect) == (SiteState.START_SENT, RosterReason.START_NO_REPLY)
    assert h.record.admission is Adm.UNWIND


def _start_is_recorded(h, before, outcome):
    assert outcome == Outcome(Done())
    assert (h.record.stored_status, h.record.admission) == (RunStatus.RUNNING, None)
    assert h.record.phase is Phase.RUNNING
    assert h.registry.view(JOB_ID).started


def _unrecorded_start_fails(h, before, outcome):
    cause = _start_failure(h, "cannot record RUNNING")
    assert outcome == Outcome(Unwind(UnwindPlan(cancel=(), remove_run_dir=False)), (PersistCause(cause),))
    assert (h.record.stored_status, h.record.admission) == (RunStatus.DISPATCHED, Adm.UNWIND)
    assert not h.registry.view(JOB_ID).started


def _step_failure_fails_the_start(cancel, remove_run_dir):
    def check(h, before, outcome):
        cause = _start_failure(h, "boom")
        assert outcome.reply == Unwind(UnwindPlan(cancel=cancel, remove_run_dir=remove_run_dir))
        assert outcome.effects[0] == PersistCause(cause)
        assert not [e for e in outcome.effects[1:] if not isinstance(e, StartWatcher)]
        assert h.record.end_cause == cause
        assert h.record.admission is Adm.UNWIND

    return check


def _failed_launch_kills_what_it_published(h, before, outcome):
    cause = _start_failure(h, "boom")
    assert outcome == Outcome(
        Unwind(UnwindPlan(cancel=SITES, remove_run_dir=False)), (PersistCause(cause), StartWatcher(HANDLE))
    )
    assert h.record.sj.kill_at == h.now
    # Not before the cause is written, and a process that is being killed gets no stop message.
    assert h.apply(CausePersisted(True)) == Outcome(None, (TerminateSJ(HANDLE, TERMINATE_AT_KILL_DEADLINE),))


def _step_failure_keeps_the_cause(h, before, outcome):
    assert outcome == Outcome(Unwind(UnwindPlan(cancel=SITES, remove_run_dir=True)))
    assert h.record.end_cause is STOP_CAUSE


def _admission_is_over(h, before, outcome):
    assert outcome == Outcome(Done())
    assert h.record.admission is None
    assert h.record.close == Close(since=h.now)
    assert h.record.phase is Phase.ARCHIVING
    assert not h.registry.view(JOB_ID).has_workspace


ADMISSION_ROWS = [
    Row("Claimed[lost]", (), Claimed(False), _claim_is_dropped),
    Row("Claimed[lost, stopped meanwhile]", (STOP,), Claimed(False), _stopped_claim_is_dropped_with_its_stop),
    Row("Claimed[won, stopped meanwhile]", (STOP,), Claimed(True), _stopped_claim_unwinds),
    Row("Claimed[won]", (), Claimed(True), _claim_goes_on_to_deploy),
    Row(
        "Deployed[tolerated failure]",
        CLAIMED,
        _deployed(ok=("site-1", "site-2"), failed={"site-3": "no space"}),
        _deploy_goes_on_to_launch,
    ),
    Row("Deployed[stopped meanwhile]", CLAIMED + (STOP,), _deployed(), _stopped_deploy_unwinds),
    Row(
        "Deployed[min_sites violated]",
        CLAIMED,
        _deployed(ok=("site-1", "site-2"), failed={"site-3": "no space"}),
        _deploy_fails_the_start("2 usable site(s) < min_sites 3; lost: ['site-3']"),
        record_args={"min_sites": 3},
    ),
    Row(
        "Deployed[required site failed]",
        CLAIMED,
        _deployed(ok=("site-1", "site-2"), failed={"site-3": "no space"}),
        _deploy_fails_the_start("required site(s) lost: ['site-3']"),
        record_args={"required_sites": ["site-3"]},
    ),
    Row(
        "Deployed[every site failed]",
        CLAIMED,
        _deployed(ok=(), failed={name: "no space" for name in SITES}),
        _deploy_fails_the_start("all sites lost: ['site-1', 'site-2', 'site-3']"),
        record_args={"min_sites": 0},
    ),
    Row("SJHandlePublished[first]", DEPLOYED, SJHandlePublished(HANDLE), _handle_is_stored_without_a_watcher),
    Row(
        "SJHandlePublished[again]",
        DEPLOYED + (SJHandlePublished(HANDLE),),
        SJHandlePublished(_Handle()),
        _unchanged(),
    ),
    Row(
        "SJLaunched[start the clients]",
        CLAIMED + (_deployed(ok=("site-1", "site-2"), failed={"site-3": "no space"}),),
        _launched(stats=True),
        _launch_goes_on_to_start_the_clients,
    ),
    Row(
        "SJLaunched[site lost meanwhile]",
        SITE_2_LOST_DURING_THE_LAUNCH,
        _launched(),
        _launch_starts_only_the_sites_that_are_not_lost,
    ),
    Row("SJLaunched[handle is terminal]", DEPLOYED, _launched(exit_code=1), _terminal_handle_starts_no_client),
    Row(
        "SJLaunched[stopped meanwhile]",
        DEPLOYED + STOPPED,
        _launched(),
        _stopped_launch_unwinds_and_stops_the_server_job,
    ),
    Row(
        "ClientsStarted[tolerated losses]",
        LAUNCHED,
        _clients_started(ok=("site-1",), failed={"site-2": "launch refused"}, no_reply=("site-3",)),
        _start_is_committed_with_the_tolerated_losses,
    ),
    Row(
        "ClientsStarted[site lost during the launch]",
        SITE_2_LOST_DURING_THE_LAUNCH + (_launched(),),
        _clients_started(ok=("site-1", "site-3")),
        _start_is_committed_without_the_site_that_was_not_asked,
    ),
    Row(
        "ClientsStarted[stopped meanwhile]",
        LAUNCHED + STOPPED,
        _clients_started(),
        _stopped_start_unwinds_and_stops_the_clients_again,
    ),
    Row(
        "ClientsStarted[stopped meanwhile, one start refused]",
        LAUNCHED + STOPPED,
        _clients_started(ok=("site-1", "site-2"), failed={"site-3": "launch refused"}),
        _stopped_start_does_not_stop_a_site_that_refused_it,
    ),
    Row(
        "ClientsStarted[no reply counts as lost]",
        LAUNCHED,
        _clients_started(ok=("site-1", "site-2"), no_reply=("site-3",)),
        _missing_reply_fails_the_start,
        record_args={"min_sites": 3},
    ),
    Row(
        "ClientsStarted[completed meanwhile]",
        LAUNCHED + REPORTED,
        _clients_started(ok=("site-1",), failed={"site-2": "launch refused"}, no_reply=("site-3",)),
        _start_is_committed_with_the_tolerated_losses,
        record_args={"min_sites": 3},
    ),
    Row("Started[committed]", CLIENTS_STARTED, Started(True), _start_is_recorded),
    Row("Started[not committed]", CLIENTS_STARTED, Started(False), _unrecorded_start_fails),
    Row("StepFailed[deploy]", CLAIMED, StepFailed("boom"), _step_failure_fails_the_start(SITES, True)),
    Row("StepFailed[launch]", DEPLOYED, StepFailed("boom"), _step_failure_fails_the_start(SITES, True)),
    Row("StepFailed[start clients]", LAUNCHED, StepFailed("boom"), _step_failure_fails_the_start(SITES, False)),
    Row("StepFailed[commit]", CLIENTS_STARTED, StepFailed("boom"), _step_failure_fails_the_start((), False)),
    Row(
        "StepFailed[launch after the handle was published]",
        DEPLOYED + (SJHandlePublished(HANDLE),),
        StepFailed("boom"),
        _failed_launch_kills_what_it_published,
    ),
    Row("StepFailed[stopped meanwhile]", CLAIMED + (STOP,), StepFailed("boom"), _step_failure_keeps_the_cause),
    Row(
        "StepFailed[unwind]",
        CLAIMED + (StepFailed("boom"), CausePersisted(True)),
        StepFailed("unwind failed"),
        _admission_is_over,
    ),
    Row("Unwound", CLAIMED + (StepFailed("boom"), CausePersisted(True)), Unwound(), _admission_is_over),
]


@pytest.mark.parametrize("row", ADMISSION_ROWS, ids=lambda row: row.name)
def test_admission_event(row):
    _run_row(row)


ADMISSION_STEPS = {
    Adm.CLAIM: (),
    Adm.DEPLOY: CLAIMED,
    Adm.LAUNCH_SJ: DEPLOYED,
    Adm.START_CLIENTS: LAUNCHED,
    Adm.COMMIT: CLIENTS_STARTED,
    Adm.UNWIND: CLAIMED + (StepFailed("boom"),),
    None: RUNNING,
}
LEGAL_STEPS = [
    (Claimed(True), {Adm.CLAIM}),
    (_deployed(), {Adm.DEPLOY}),
    (SJHandlePublished(HANDLE), {Adm.LAUNCH_SJ}),
    (_launched(), {Adm.LAUNCH_SJ}),
    (_clients_started(), {Adm.START_CLIENTS}),
    (Started(True), {Adm.COMMIT}),
    (StepFailed("boom"), {Adm.DEPLOY, Adm.LAUNCH_SJ, Adm.START_CLIENTS, Adm.COMMIT, Adm.UNWIND}),
    (Unwound(), {Adm.UNWIND}),
]
WRONG_STEPS = [(event, step) for event, legal in LEGAL_STEPS for step in ADMISSION_STEPS if step not in legal]


@pytest.mark.parametrize(
    "event, step",
    WRONG_STEPS,
    ids=[f"{type(event).__name__}@{step.name if step else 'over'}" for event, step in WRONG_STEPS],
)
def test_admission_event_in_wrong_step_raises(event, step):
    h = _Harness(*ADMISSION_STEPS[step])
    assert h.record.admission is step
    before = h.snapshot()

    with pytest.raises(IllegalTransition):
        h.registry.apply(JOB_ID, event)

    assert h.snapshot() == before


@pytest.mark.parametrize("event", [event for event, _ in LEGAL_STEPS], ids=lambda event: type(event).__name__)
def test_admission_event_for_a_job_without_record_raises(event):
    h = _Harness(tracked=False)

    with pytest.raises(IllegalTransition):
        h.registry.apply(JOB_ID, event)

    assert not h.registry.has(JOB_ID)


@pytest.mark.parametrize(
    "event, state, detail",
    [
        (_deployed(ok=SITES, registered=("site-1", "site-2")), SiteState.DEPLOY_FAILED, "the client is not registered"),
        (_deployed(ok=("site-1", "site-2")), SiteState.DEPLOY_FAILED, "no reply to the deploy request"),
        (_deployed(ok=("site-1", "site-2"), failed={"site-3": "no space"}), SiteState.DEPLOY_FAILED, "no space"),
        (_deployed(), SiteState.DEPLOYED, ""),
    ],
    ids=["not registered", "no reply", "error", "deployed"],
)
def test_deployed_tells_participants_from_failed_sites(event, state, detail):
    h = _Harness(*CLAIMED)

    h.apply(event)

    site = h.site("site-3")
    assert (site.state, site.detail) == (state, detail)
    assert (site.client is not None) == (state is SiteState.DEPLOYED)
    assert h.registry.view(JOB_ID).participants == {s.name for s in h.record.sites.values() if s.client}
    assert (site.suspect, site.lost) == ("", "")


@pytest.mark.parametrize("min_sites", [3, 1], ids=["strict policy", "tolerant policy"])
def test_clients_started_with_an_unsafe_site_fails_the_start(min_sites):
    h = _Harness(*LAUNCHED, min_sites=min_sites)
    assert h.apply(ClientReport("site-2", CLIENT_REASON_UNSAFE_JOB, "aborted: unsafe component", False)).reply is True

    outcome = h.apply(_clients_started())

    cause = _start_failure(h, "site site-2 rejected the job as unsafe: aborted: unsafe component")
    assert outcome == Outcome(Unwind(UnwindPlan(cancel=(), remove_run_dir=False)), (PersistCause(cause),))
    assert h.record.end_cause == cause
    assert h.record.stored_status == RunStatus.DISPATCHED


def test_site_that_ended_during_the_start_counts_as_lost_for_the_start_policy():
    h = _Harness(*LAUNCHED, min_sites=3)
    h.apply(ClientReport("site-2", "run_ended", "execution_exception: died", True))

    outcome = h.apply(_clients_started())

    cause = _start_failure(h, "2 usable site(s) < min_sites 3; lost: ['site-2']")
    assert outcome.effects == (PersistCause(cause),)
    assert h.site("site-2").state is SiteState.ENDED


def test_participant_without_start_result_counts_as_lost_for_the_start_policy():
    h = _Harness(*LAUNCHED, min_sites=3)

    outcome = h.apply(_clients_started(ok=("site-1", "site-2")))

    cause = _start_failure(h, "2 usable site(s) < min_sites 3; lost: ['site-3']")
    assert outcome == Outcome(Unwind(UnwindPlan(cancel=("site-3",), remove_run_dir=False)), (PersistCause(cause),))
    site = h.site("site-3")
    assert (site.state, site.suspect, site.lost) == (SiteState.START_SENT, "", "")


@pytest.mark.parametrize(
    "lost, violation",
    [
        (("site-2",), "2 usable site(s) < min_sites 3; lost: ['site-2']"),
        (SITES, "all sites lost: ['site-1', 'site-2', 'site-3']"),
    ],
    ids=["one site", "every site"],
)
def test_site_lost_during_the_launch_counts_as_lost_for_the_start_policy(lost, violation):
    h = _Harness(*DEPLOYED, *(SiteLost(name, RosterReason.CLIENT_DISABLED) for name in lost), min_sites=3)
    asked = tuple(name for name in SITES if name not in lost)
    assert h.apply(_launched()).reply == StartClients(sites=asked)

    outcome = h.apply(_clients_started(ok=asked))

    cause = _start_failure(h, violation)
    assert outcome == Outcome(Unwind(UnwindPlan(cancel=lost, remove_run_dir=False)), (PersistCause(cause),))
    assert {h.site(name).state for name in lost} == {SiteState.DEPLOYED}
    # A site that was not asked to start the job has no job process to stop.
    stops = [effect for effect in h.apply(CausePersisted(True)).effects if isinstance(effect, StopClients)]
    assert stops == ([StopClients(asked, cause.reason)] if asked else [])


@pytest.mark.parametrize(
    "exit_code, post_run_error",
    [(None, None), (0, None), (1, "exit code 1 after reporting completed")],
    ids=["alive", "exited with 0", "exited with 1"],
)
def test_sj_launched_with_a_completed_cause_commits_without_starting_clients(exit_code, post_run_error):
    h = _Harness(*DEPLOYED)
    # A server-only workflow can end while the launcher still waits for the start of its process.
    assert h.apply(REPORT).reply == TRACKED
    h.apply(CausePersisted(True))
    reported_at = h.now
    h.clock.advance(2.0)

    outcome = h.apply(_launched(exit_code=exit_code))

    assert outcome.reply == Commit(disable=SITES, cancel=SITES)
    assert h.record.admission is Adm.COMMIT
    assert [s.state for s in h.record.sites.values()] == [SiteState.DEPLOYED] * 3
    assert h.record.end_cause.status == COMPLETED
    if exit_code is None:
        assert outcome.effects == (StartWatcher(HANDLE),)
        assert h.record.sj.kill_at == reported_at + CFG.sj_end_timeout
    else:
        assert outcome.effects == (PersistSJExit(_exit_meta(exit_code, h.wall, post_run_error=post_run_error)),)
        assert h.record.sj.exit == SJExit(exit_code, h.wall)
    assert h.record.close is None

    assert h.apply(Started(True)).reply == Done()
    assert (h.record.close is None) == (exit_code is None)
    assert h.registry.view(JOB_ID).unstarted_sites == set(SITES)


# ---------------------------------------------------------------------------------------------------------------
# External events, by the phase of the record
# ---------------------------------------------------------------------------------------------------------------

COLUMNS = {
    "absent": (),
    "deploying": CLAIMED,
    "starting": LAUNCHED,
    "running": RUNNING,
    "ending": ENDING,
    "archiving": ARCHIVING,
    "done": DONE,
}
NO_SJ = ("absent", "deploying", "archiving", "done")
LIVE = ("starting", "running")
NOT_LIVE = ("absent", "deploying", "ending", "archiving", "done")
NOT_CLOSING = ("deploying", "starting", "running", "ending", "done")

HELLO = SJHello(has_version=True, version_error=None)
PROBE = SJProbe(roster_version=0)
EXITED = SJExited(0)
CJ_ENDED = ClientReport("site-1", "run_ended", "completed: done", final=True)
NOT_LISTED = SiteHeartbeat("site-1", lists_job=False)
SUSPECTED = SiteSuspected("site-1", RosterReason.NO_SESSION)
DISABLED = SiteLost("site-1", RosterReason.CLIENT_DISABLED)
STATS_AND_ARCHIVE = CloseProgress(stats_done=True, archive=ArchiveState.STORED)
ARCHIVE_FAILED = CloseFailed(CloseStage.ARCHIVE, "store is down")


def _stop_is_the_cause(h, before, outcome):
    assert outcome == Outcome(StopReply(StopKind.STOP_ACCEPTED, ABORTED), (PersistCause(STOP_CAUSE),))
    record = h.record
    assert record.end_cause is STOP_CAUSE
    assert (record.end_mono, record.cause_persist, record.stop_requested) == (h.now, None, True)
    assert record.grace_deadline is None
    assert record.phase is Phase.ENDING
    assert record.admission is before.admission  # the step in flight is not interrupted
    assert record.close is None


def _stop_after_the_report_kills_at_once(h, before, outcome):
    assert outcome == Outcome(
        StopReply(StopKind.ALREADY_ENDING, COMPLETED), (TerminateSJ(HANDLE, TERMINATE_AT_KILL_DEADLINE),)
    )
    assert h.record.end_cause == before.end_cause
    assert h.record.stop_requested
    assert (h.record.sj.kill_at, h.record.sj.presume_at) == (h.now, h.now + CFG.sj_exit_confirm)
    assert h.registry.blocking_shutdown() == []


def _stop_of_a_closing_job_is_noted(h, before, outcome):
    assert outcome == Outcome(
        StopReply(StopKind.ALREADY_ENDING, COMPLETED), (TerminateSJ(HANDLE, TERMINATE_FOR_CLEANUP),)
    )
    assert h.record.end_cause == before.end_cause
    assert h.record.stop_requested
    assert h.registry.blocking_shutdown() == []


def _hello_is_answered(h, before, outcome):
    roster = _roster(0, {name: OK_STATE for name in SITES})
    assert outcome == Outcome(SJAnswer(tracked=True, clients=[_client_dict(name) for name in SITES], roster=roster))
    assert h.snapshot() == dataclasses.replace(before, hello_seen=True)


def _report_is_the_cause(h, before, outcome):
    cause = EndCause(COMPLETED, REPORT_REASON, CauseSource.SJ_REPORT, time=h.wall)
    assert outcome == Outcome(TRACKED, (PersistCause(cause),))
    record = h.record
    assert record.sj_report == SJReport(COMPLETED, REPORT_REASON, h.wall)
    assert (record.end_cause, record.cause_persist, record.stop_requested) == (cause, None, False)
    assert record.grace_deadline == h.now + CFG.client_end_grace
    assert record.sj.kill_at == h.now + CFG.sj_end_timeout
    assert record.admission is before.admission


def _exit_without_report_is_the_cause(h, before, outcome):
    cause = EndCause(ABNORMAL, "server job exited without reporting its outcome", CauseSource.SJ_EXIT, time=h.wall)
    assert outcome == Outcome(None, (PersistCause(cause), PersistSJExit(_exit_meta(0, h.wall))))
    assert h.record.sj.exit == SJExit(0, h.wall)
    assert (h.record.end_cause, h.record.stop_requested) == (cause, False)
    assert h.record.close is None  # not before the cause is written


def _exit_after_the_report_is_recorded(h, before, outcome):
    assert outcome == Outcome(None, (PersistSJExit(_exit_meta(0, h.wall)),))
    assert h.record.sj.exit == SJExit(0, h.wall)
    assert h.record.sj.post_run_error is None
    assert h.record.end_cause == before.end_cause
    assert h.record.close == Close(since=h.now)
    assert h.record.phase is Phase.ARCHIVING


def _watch_is_retried_later(h, before, outcome):
    assert outcome == Outcome()
    assert (h.record.sj.watched, h.record.sj.watch_retry_at) == (False, h.now + WATCH_RETRY_MAX)
    assert h.registry.next_deadline() == h.now + WATCH_RETRY_MAX


def _site_is_lost_by_its_report(h, before, outcome):
    assert outcome == Outcome(True)
    site = h.site("site-1")
    assert (site.state, site.lost, site.suspect, site.detail) == (
        SiteState.ENDED,
        RosterReason.CJ_ENDED,
        "",
        "completed: done",
    )
    assert h.record.roster_version == before.roster_version + 1
    assert h.record.end_cause is None


def _report_of_an_ending_job_only_ends_the_site(h, before, outcome):
    assert outcome == Outcome(False)
    site = h.site("site-1")
    assert (site.state, site.lost, site.detail) == (SiteState.ENDED, "", "completed: done")
    assert h.record.roster_version == before.roster_version
    assert h.record.end_cause == before.end_cause


def _site_is_suspected(reason):
    def check(h, before, outcome):
        assert outcome == Outcome(True)
        site = h.site("site-1")
        assert (site.state, site.suspect, site.lost) == (before.sites["site-1"].state, reason, "")
        assert h.record.roster_version == before.roster_version + 1
        assert h.record.end_cause is None

    return check


def _site_is_lost(h, before, outcome):
    assert outcome == Outcome(True)
    site = h.site("site-1")
    assert (site.state, site.suspect, site.lost) == (before.sites["site-1"].state, "", RosterReason.CLIENT_DISABLED)
    assert h.record.roster_version == before.roster_version + 1
    assert h.record.end_cause is None


def _close_progress_is_recorded(h, before, outcome):
    assert outcome == Outcome()
    assert h.record.close == dataclasses.replace(before.close, stats_done=True, archive=ArchiveState.STORED)
    view = h.registry.view(JOB_ID)
    assert (view.stats_done, view.archive) == (True, ArchiveState.STORED)


def _close_is_retried(h, before, outcome):
    assert outcome == Outcome()
    assert h.record.close == dataclasses.replace(
        before.close, running=False, failures=1, first_failure_at=h.now, retry_at=h.now + 1.0
    )


def _job_is_published(h, before, outcome):
    assert outcome == Outcome()
    assert (h.record.published, h.record.stored_status) == (True, COMPLETED)
    assert h.record.phase is Phase.DONE
    # Its sites are still within their grace: the record stays, so that they are not told to stop.
    assert h.record.retire_at == before.grace_deadline
    assert h.registry.has(JOB_ID)
    assert not h.registry.view(JOB_ID).started


def _external(event, column, check, tag=""):
    return Row(f"{type(event).__name__}@{column}{tag}", COLUMNS[column], event, check, column=column)


def _quiet(event, columns, reply=None):
    return [_external(event, column, _unchanged(reply)) for column in columns]


def _illegal(event, columns):
    return [
        Row(f"{type(event).__name__}@{column}", COLUMNS[column], event, raises=IllegalTransition, column=column)
        for column in columns
    ]


EXTERNAL_ROWS = [
    *_quiet(STOP, ["absent"], NOT_TRACKED),
    *[_external(STOP, column, _stop_is_the_cause) for column in ("deploying", "starting", "running")],
    _external(STOP, "ending", _stop_after_the_report_kills_at_once),
    _external(STOP, "archiving", _stop_of_a_closing_job_is_noted),
    *_quiet(STOP, ["done"], StopReply(StopKind.ALREADY_FINISHED, COMPLETED)),
    #
    *_quiet(HELLO, NO_SJ, NOT_TRACKED_ANSWER),
    *[_external(HELLO, column, _hello_is_answered) for column in ("starting", "running", "ending")],
    #
    *_quiet(REPORT, NO_SJ, NOT_TRACKED_ANSWER),
    *[_external(REPORT, column, _report_is_the_cause) for column in LIVE],
    *_quiet(REPORT, ["ending"], TRACKED),
    #
    *_quiet(PROBE, NO_SJ, NOT_TRACKED_ANSWER),
    *_quiet(PROBE, ["starting", "running", "ending"], TRACKED),
    #
    *_quiet(EXITED, NO_SJ),
    *[_external(EXITED, column, _exit_without_report_is_the_cause) for column in LIVE],
    _external(EXITED, "ending", _exit_after_the_report_is_recorded),
    #
    *_quiet(WatchFailed(), NO_SJ),
    *[_external(WatchFailed(), column, _watch_is_retried_later) for column in ("starting", "running", "ending")],
    #
    *_quiet(CJ_ENDED, ["absent", "deploying", "archiving", "done"], False),
    *[_external(CJ_ENDED, column, _site_is_lost_by_its_report) for column in LIVE],
    _external(CJ_ENDED, "ending", _report_of_an_ending_job_only_ends_the_site),
    #
    *_quiet(NOT_LISTED, NOT_LIVE + ("starting",), False),
    _external(NOT_LISTED, "running", _site_is_suspected(RosterReason.JOB_NOT_LISTED)),
    #
    *_quiet(SUSPECTED, NOT_LIVE, False),
    *[_external(SUSPECTED, column, _site_is_suspected(RosterReason.NO_SESSION)) for column in LIVE],
    #
    *_quiet(DISABLED, NOT_LIVE, False),
    *[_external(DISABLED, column, _site_is_lost) for column in LIVE],
    #
    *_quiet(CausePersisted(True), COLUMNS),
    #
    *_quiet(STATS_AND_ARCHIVE, ["absent"]),
    *_illegal(STATS_AND_ARCHIVE, NOT_CLOSING),
    _external(STATS_AND_ARCHIVE, "archiving", _close_progress_is_recorded),
    #
    *_quiet(ARCHIVE_FAILED, ["absent"]),
    *_illegal(ARCHIVE_FAILED, NOT_CLOSING),
    _external(ARCHIVE_FAILED, "archiving", _close_is_retried),
    #
    *_quiet(Published(True), ["absent"]),
    *_illegal(Published(True), NOT_CLOSING),
    _external(Published(True), "archiving", _job_is_published),
    #
    *_quiet(Tick(), COLUMNS),
]
EXTERNAL_EVENTS = (
    Stop,
    SJHello,
    SJReported,
    SJProbe,
    SJExited,
    WatchFailed,
    ClientReport,
    SiteHeartbeat,
    SiteSuspected,
    SiteLost,
    CausePersisted,
    CloseProgress,
    CloseFailed,
    Published,
    Tick,
)


def test_external_table_is_total():
    cells = [(type(row.event), row.column) for row in EXTERNAL_ROWS]

    assert len(cells) == len(set(cells))
    assert set(cells) == set(itertools.product(EXTERNAL_EVENTS, COLUMNS))


@pytest.mark.parametrize("row", EXTERNAL_ROWS, ids=lambda row: row.name)
def test_external_event(row):
    _run_row(row)


def test_stop_during_the_claim_is_kept_in_memory_only():
    h = _Harness()

    outcome = h.apply(STOP)

    assert outcome == Outcome(StopReply(StopKind.STOP_ACCEPTED, ABORTED))
    assert (h.record.end_cause, h.record.cause_persist) == (STOP_CAUSE, None)
    assert h.apply(STOP) == Outcome(StopReply(StopKind.ALREADY_ENDING, ABORTED))
    # A write that nobody was asked for cannot have finished.
    assert h.apply(CausePersisted(True)) == Outcome()
    assert h.record.cause_persist is None


@pytest.mark.parametrize("phase", ["starting", "running"])
@pytest.mark.parametrize("order", list(itertools.permutations(("stop", "report", "exit"))), ids="-".join)
def test_verdict_is_the_first_cause(order, phase):
    events = {"stop": STOP, "report": SJReported(EXECUTION_EXCEPTION, "runner_failed: boom"), "exit": SJExited(0)}
    verdicts = {"stop": ABORTED, "report": EXECUTION_EXCEPTION, "exit": ABNORMAL}
    h = _Harness(*COLUMNS[phase])

    h.apply(events[order[0]])
    cause = h.record.end_cause
    for name in order[1:]:
        h.apply(events[name])
        h.apply(CausePersisted(True))

    assert h.record.end_cause is cause
    assert cause.status == verdicts[order[0]]
    assert h.registry.view(JOB_ID).end_cause is cause


def test_report_after_a_stop_is_kept_but_does_not_change_the_verdict():
    h = _Harness(*RUNNING, *STOPPED)

    outcome = h.apply(REPORT)

    assert outcome == Outcome(SJAnswer(tracked=True, stop=EndReason.STOP_REQUESTED, detail=STOP_REASON))
    assert h.record.sj_report == SJReport(COMPLETED, REPORT_REASON, h.wall)
    assert h.record.end_cause is STOP_CAUSE
    assert h.record.grace_deadline is None
    assert h.registry.view(JOB_ID).sj_report == h.record.sj_report


def test_report_with_an_unknown_outcome_is_an_execution_exception():
    h = _Harness(*RUNNING)

    outcome = h.apply(SJReported("finished somehow", "whatever"))

    cause = EndCause(EXECUTION_EXCEPTION, "invalid outcome 'finished somehow' reported", CauseSource.SJ_REPORT, h.wall)
    assert outcome == Outcome(TRACKED, (PersistCause(cause),))
    assert h.record.sj_report == SJReport(EXECUTION_EXCEPTION, cause.reason, h.wall)
    assert h.record.grace_deadline is None


@pytest.mark.parametrize("retry", [STOP, REPORT], ids=["stop", "report"])
def test_failed_cause_write_is_repeated_by_the_next_stop_or_report(retry):
    h = _Harness(*RUNNING, REPORT)
    cause = h.record.end_cause

    assert h.apply(retry).effects == ()  # the first write is still in flight
    h.apply(CausePersisted(False))
    assert h.record.cause_persist is False
    outcome = h.apply(retry)

    assert PersistCause(cause) in outcome.effects
    h.apply(CausePersisted(True))
    assert h.record.cause_persist is True
    assert PersistCause(cause) not in h.apply(retry).effects
    # A late answer of an earlier attempt does not take the success back.
    h.apply(CausePersisted(False))
    assert h.record.cause_persist is True
    assert h.registry.wait_cause_resolved(JOB_ID, 0.0) is Resolved.STORED


def test_stop_of_a_closing_job_leaves_the_cause_write_to_the_close():
    h = _Harness(*RUNNING, REPORT, CausePersisted(False), SJExited(0))
    assert h.record.phase is Phase.ARCHIVING

    outcome = h.apply(STOP)

    assert outcome.reply == StopReply(StopKind.ALREADY_ENDING, COMPLETED)
    assert not [effect for effect in outcome.effects if isinstance(effect, PersistCause)]
    h.apply(CausePersisted(True))
    assert h.registry.view(JOB_ID).cause_persist is True


# ---------------------------------------------------------------------------------------------------------------
# What the server job process is told
# ---------------------------------------------------------------------------------------------------------------


def test_hello_is_answered_while_the_launch_call_is_in_flight():
    h = _Harness(*DEPLOYED)
    assert h.record.sj is None

    outcome = h.apply(HELLO)

    assert outcome.reply.tracked
    assert outcome.reply.clients == [_client_dict(name) for name in SITES]
    assert h.apply(PROBE).reply == TRACKED


@pytest.mark.parametrize("has_version", [False, True], ids=["no version", "other version"])
def test_sj_hello_version_mismatch_fails_the_start(has_version):
    h = _Harness(*LAUNCHED)
    error = "server job version 2.9.0 does not fit server version 2.10.0"

    outcome = h.apply(SJHello(has_version, error))

    cause = EndCause(FAILED_TO_RUN, error, CauseSource.SJ_VERSION, time=h.wall)
    assert outcome == Outcome(SJAnswer(tracked=True, reject=error), (PersistCause(cause),))
    assert (h.record.end_cause, h.record.stop_requested, h.record.hello_seen) == (cause, True, True)
    assert h.record.sj.kill_at == h.now + CFG.sj_stop_timeout


def test_job_code_get_clients_is_not_version_checked():
    h = _Harness(*RUNNING, HELLO)
    missing_version = "the server job did not send its version"

    outcome = h.apply(SJHello(has_version=False, version_error=missing_version))

    assert outcome.reply.reject is None
    assert outcome.reply.clients == [_client_dict(name) for name in SITES]
    assert h.record.end_cause is None
    # A request that does carry a version is checked, whenever it comes.
    assert h.apply(SJHello(has_version=True, version_error="wrong version")).reply.reject == "wrong version"
    assert h.record.end_cause.source is CauseSource.SJ_VERSION


def test_version_mismatch_of_an_ending_job_is_refused_and_keeps_the_verdict():
    h = _Harness(*ENDING)
    cause = h.record.end_cause

    outcome = h.apply(SJHello(has_version=True, version_error="wrong version"))

    assert outcome == Outcome(SJAnswer(tracked=True, reject="wrong version"))
    assert h.record.end_cause is cause


@pytest.mark.parametrize("request_event", [HELLO, REPORT, PROBE], ids=["hello", "report", "probe"])
def test_stop_directive_in_every_sj_reply(request_event):
    h = _Harness(*RUNNING, STOP)

    in_flight = h.apply(request_event).reply
    h.apply(CausePersisted(True))
    stored = h.apply(request_event).reply

    assert (in_flight.tracked, in_flight.stop, in_flight.detail) == (True, None, "")
    assert (stored.tracked, stored.stop, stored.detail) == (True, EndReason.STOP_REQUESTED, STOP_REASON)
    assert stored.roster is None or request_event is HELLO


@pytest.mark.parametrize("request_event", [HELLO, REPORT, PROBE], ids=["hello", "report", "probe"])
@pytest.mark.parametrize(
    "setup",
    [RUNNING + (SJExited(1),), RUNNING + STOPPED + (CFG.sj_stop_timeout, Tick(), CFG.sj_exit_confirm, Tick())],
    ids=["exited", "presumed gone"],
)
def test_untracked_sj_is_told_to_stop(setup, request_event):
    h = _Harness(*setup)
    before = h.snapshot()

    assert h.apply(request_event) == Outcome(NOT_TRACKED_ANSWER)

    assert h.snapshot() == before


def test_probe_carries_the_roster_only_when_the_server_job_holds_another_version():
    h = _Harness(*RUNNING, SUSPECTED)
    roster = _roster(
        1, {"site-1": (Liveness.SUSPECT, RosterReason.NO_SESSION, ""), "site-2": OK_STATE, "site-3": OK_STATE}
    )

    assert h.apply(SJProbe(roster_version=0)).reply == SJAnswer(tracked=True, roster=roster)
    assert h.apply(SJProbe(roster_version=1)).reply == TRACKED
    assert h.apply(SJProbe(roster_version=None)).reply == TRACKED
    h.run(*REPORTED)
    assert h.apply(SJProbe(roster_version=0)).reply == TRACKED


def test_losses_of_the_start_window_are_hidden_from_the_server_job_until_the_start_is_committed():
    h = _Harness(*LAUNCHED, min_sites=1)
    h.apply(_clients_started(ok=("site-1", "site-2"), failed={"site-3": "launch refused"}))
    assert h.record.roster_version == 1

    hidden = h.apply(HELLO).reply
    assert hidden.roster == _roster(0, {name: OK_STATE for name in SITES})
    assert h.apply(SJProbe(roster_version=0)).reply == TRACKED

    h.apply(Started(True))
    shown = h.apply(SJProbe(roster_version=0)).reply
    assert shown.roster == _roster(
        1,
        {
            "site-1": OK_STATE,
            "site-2": OK_STATE,
            "site-3": (Liveness.LOST, RosterReason.START_FAILED, "launch refused"),
        },
    )
    # A site that failed to start stays a participant.
    assert h.registry.view(JOB_ID).job_clients == [_client_dict(name) for name in SITES]


# ---------------------------------------------------------------------------------------------------------------
# Sites
# ---------------------------------------------------------------------------------------------------------------

NO_REPLY_FROM_SITE_1 = LAUNCHED + (_clients_started(ok=("site-2", "site-3"), no_reply=("site-1",)), Started(True))


def test_heartbeat_that_lists_the_job_starts_the_site_and_clears_the_suspicion():
    h = _Harness(*NO_REPLY_FROM_SITE_1)
    site = h.site("site-1")
    assert (site.state, site.suspect, h.record.roster_version) == (SiteState.START_SENT, RosterReason.START_NO_REPLY, 1)
    assert h.registry.abort_jobs("site-1", [JOB_ID]) == []

    assert h.apply(SiteHeartbeat("site-1", lists_job=True)) == Outcome(True)

    assert (site.state, site.suspect, h.record.roster_version) == (SiteState.STARTED, "", 2)
    assert h.apply(SiteHeartbeat("site-1", lists_job=True)) == Outcome(False)
    assert h.record.roster_version == 2


def test_heartbeat_before_the_start_reply_starts_the_site():
    h = _Harness(*LAUNCHED)

    assert h.apply(SiteHeartbeat("site-1", lists_job=True)) == Outcome(False)
    assert h.site("site-1").state is SiteState.STARTED
    h.apply(_clients_started(ok=("site-2", "site-3"), no_reply=("site-1",)))

    # The site acknowledged the job itself, so the missing reply is no suspicion.
    assert (h.site("site-1").state, h.site("site-1").suspect) == (SiteState.STARTED, "")
    assert h.record.roster_version == 0


@pytest.mark.parametrize(
    "setup, site_state",
    [
        (RUNNING + (CJ_ENDED,), SiteState.ENDED),
        (RUNNING + (ClientReport("site-1", "run_ended", "", final=False),), SiteState.STARTED),
        (DEPLOYED, SiteState.DEPLOYED),
        (CLAIMED + (_deployed(ok=("site-2", "site-3")), _launched()), SiteState.DEPLOY_FAILED),
    ],
    ids=["ended", "lost", "not started", "no participant"],
)
def test_heartbeat_that_lists_the_job_changes_no_other_site(setup, site_state):
    h = _Harness(*setup)
    before = h.snapshot()

    assert h.apply(SiteHeartbeat("site-1", lists_job=True)) == Outcome(False)

    assert h.site("site-1").state is site_state
    assert h.snapshot() == before


def test_suspicion_and_loss_change_the_roster_once():
    h = _Harness(*RUNNING)

    assert h.apply(SUSPECTED).reply is True
    assert h.apply(SUSPECTED).reply is False
    assert h.apply(NOT_LISTED).reply is False
    assert (h.site("site-1").suspect, h.record.roster_version) == (RosterReason.NO_SESSION, 1)

    assert h.apply(DISABLED).reply is True
    assert h.apply(DISABLED).reply is False
    assert h.apply(SUSPECTED).reply is False
    assert h.apply(SiteHeartbeat("site-1", lists_job=True)).reply is False
    site = h.site("site-1")
    assert (site.suspect, site.lost, h.record.roster_version) == ("", RosterReason.CLIENT_DISABLED, 2)


@pytest.mark.parametrize("event", [SUSPECTED, DISABLED, NOT_LISTED], ids=lambda event: type(event).__name__)
@pytest.mark.parametrize("site", ["site-3", "site-9"], ids=["no participant", "unknown"])
def test_site_event_for_a_site_that_takes_no_part_is_dropped(event, site):
    h = _Harness(*CLAIMED, _deployed(ok=("site-1", "site-2")), _launched(), _clients_started(), Started(True))
    before = h.snapshot()

    assert h.apply(dataclasses.replace(event, site=site)) == Outcome(False)

    assert h.snapshot() == before


def test_site_is_suspected_from_the_launch_of_the_server_job_on():
    h = _Harness(*DEPLOYED)

    assert h.apply(SUSPECTED).reply is True

    assert (h.site("site-1").state, h.site("site-1").suspect) == (SiteState.DEPLOYED, RosterReason.NO_SESSION)


def test_unsafe_job_reason_is_the_code_that_a_client_job_reports():
    assert CLIENT_REASON_UNSAFE_JOB == ClientEndReason.UNSAFE_JOB


@pytest.mark.parametrize(
    "reason, lost", [(CLIENT_REASON_UNSAFE_JOB, RosterReason.UNSAFE_JOB), ("crashed", RosterReason.CJ_ENDED)]
)
def test_first_client_report_loses_the_site_and_the_final_one_ends_it(reason, lost):
    h = _Harness(*RUNNING)
    site = h.site("site-1")

    assert h.apply(ClientReport("site-1", reason, "aborted: early", final=False)) == Outcome(True)
    assert (site.state, site.lost, site.detail, h.record.roster_version) == (
        SiteState.STARTED,
        lost,
        "aborted: early",
        1,
    )
    assert h.record.awaits_final("site-1")

    assert h.apply(ClientReport("site-1", reason, "aborted: final", final=True)) == Outcome(False)
    assert (site.state, site.lost, site.detail, h.record.roster_version) == (SiteState.ENDED, lost, "aborted: final", 1)
    assert h.apply(ClientReport("site-1", reason, "aborted: again", final=True)) == Outcome(False)
    assert site.detail == "aborted: final"
    # A client report never ends the job by itself.
    assert h.record.end_cause is None


def test_client_report_of_a_site_without_job_process_is_ignored():
    h = _Harness(*LAUNCHED, _clients_started(ok=("site-1", "site-2"), failed={"site-3": "launch refused"}))
    before = h.snapshot()

    assert h.apply(ClientReport("site-3", "run_ended", "completed: ", final=True)) == Outcome(False)
    assert h.apply(ClientReport("site-9", "run_ended", "completed: ", final=True)) == Outcome(False)

    assert h.snapshot() == before


@pytest.mark.parametrize(
    "setup", [ENDING, ARCHIVING, DONE, RUNNING + (STOP,)], ids=["ending", "archiving", "done", "stopped"]
)
def test_site_events_ignored_after_end_cause(setup):
    h = _Harness(*setup)
    liveness = [(site.suspect, site.lost) for site in h.record.sites.values()]

    replies = [
        h.apply(event).reply
        for event in (
            NOT_LISTED,
            SUSPECTED,
            DISABLED,
            SiteHeartbeat("site-2", lists_job=True),
            ClientReport("site-3", "run_ended", "completed: ", final=False),
            ClientReport("site-3", CLIENT_REASON_UNSAFE_JOB, "aborted: ", final=True),
        )
    ]

    assert replies == [False] * 6
    assert [(site.suspect, site.lost) for site in h.record.sites.values()] == liveness
    assert h.record.roster_version == 0
    assert not h.registry.view(JOB_ID).accepts_site_events


# ---------------------------------------------------------------------------------------------------------------
# Derived effects and deadlines
# ---------------------------------------------------------------------------------------------------------------


def _tick(h) -> tuple:
    return h.apply(Tick()).effects


@pytest.mark.parametrize(
    "cause_event, timeout",
    [
        (STOP, CFG.sj_stop_timeout),
        (SJHello(True, "wrong version"), CFG.sj_stop_timeout),
        (REPORT, CFG.sj_end_timeout),
        (SJReported(EXECUTION_EXCEPTION, "runner_failed"), CFG.sj_end_timeout),
    ],
    ids=["stop", "version", "completed report", "failure report"],
)
def test_kill_deadline_follows_the_kind_of_cause(cause_event, timeout):
    h = _Harness(*RUNNING)

    h.apply(cause_event)

    kill_at = h.now + timeout
    assert h.record.sj.kill_at == kill_at
    assert h.registry.next_deadline() == kill_at
    h.run(1.0, CausePersisted(True), 1.0, Tick())
    assert h.record.sj.kill_at == kill_at


def test_watcher_starts_once_and_only_after_the_launch_call():
    h = _Harness(*DEPLOYED)

    # While the launcher waits on the handle it published, nobody else may.
    assert h.apply(SJHandlePublished(HANDLE)).effects == ()
    assert _tick(h) == ()
    assert h.apply(HELLO).effects == ()

    assert h.apply(_launched()).effects == (StartWatcher(HANDLE),)
    assert _tick(h) == ()
    assert h.registry.view(JOB_ID).sj_live


def test_watcher_is_started_again_after_the_retry_time():
    h = _Harness(*RUNNING, WatchFailed())

    assert _tick(h) == ()
    h.clock.advance(WATCH_RETRY_MAX - 1.0)
    assert h.registry.due() == []
    h.clock.advance(1.0)
    assert h.registry.due() == [JOB_ID]

    assert _tick(h) == (StartWatcher(HANDLE),)
    assert _tick(h) == ()
    assert h.registry.next_deadline() is None
    assert h.record.end_cause is None  # a process that cannot be watched is not ended for it


def test_watch_failure_of_a_process_that_exited_is_ignored():
    h = _Harness(*RUNNING, SJExited(1))
    before = h.snapshot()

    assert h.apply(WatchFailed()) == Outcome()

    assert h.snapshot() == before


def test_server_job_is_killed_at_the_stop_deadline_once():
    h = _Harness(*RUNNING)

    assert h.apply(STOP).effects == (PersistCause(STOP_CAUSE),)
    assert h.apply(CausePersisted(True)).effects == (StopSJ(STOP_REASON), StopClients(SITES, STOP_REASON))
    h.clock.advance(CFG.sj_stop_timeout - 1.0)
    assert h.registry.due() == []
    assert _tick(h) == ()
    h.clock.advance(1.0)
    assert h.registry.due() == [JOB_ID]

    assert _tick(h) == (TerminateSJ(HANDLE, TERMINATE_AT_KILL_DEADLINE),)
    assert h.record.sj.presume_at == h.now + CFG.sj_exit_confirm
    assert h.registry.next_deadline() == h.now + CFG.sj_exit_confirm
    h.clock.advance(1.0)
    assert _tick(h) == ()
    assert h.record.sj_live


@pytest.mark.parametrize("written", [True, False], ids=["stored", "write failed"])
def test_nothing_follows_from_a_cause_before_its_write_has_finished(written):
    h = _Harness(*RUNNING)

    assert h.apply(STOP).effects == (PersistCause(STOP_CAUSE),)
    h.clock.advance(CFG.sj_stop_timeout + 1.0)
    assert _tick(h) == ()
    assert h.apply(EXITED).effects[0] == PersistSJExit(_exit_meta(0, h.wall))
    assert h.record.close is None

    h.apply(CausePersisted(written))

    # The job is closed also when its cause could not be stored.
    assert h.record.cause_persist is written
    assert h.record.close == Close(since=h.now)


def test_stop_is_carried_out_when_its_cause_could_not_be_stored():
    h = _Harness(*RUNNING, STOP)

    assert h.apply(CausePersisted(False)).effects == (StopSJ(STOP_REASON), StopClients(SITES, STOP_REASON))

    assert h.record.cause_persist is False
    assert h.apply(PROBE).reply == SJAnswer(tracked=True, stop=EndReason.STOP_REQUESTED, detail=STOP_REASON)
    assert h.registry.abort_jobs("site-1", [JOB_ID]) == [JOB_ID]
    h.clock.advance(CFG.sj_stop_timeout)
    assert _tick(h) == (TerminateSJ(HANDLE, TERMINATE_AT_KILL_DEADLINE),)


def test_process_that_is_killed_gets_no_stop_message():
    h = _Harness(*RUNNING, STOP, CFG.sj_stop_timeout)

    outcome = h.apply(CausePersisted(True))

    assert outcome.effects == (TerminateSJ(HANDLE, TERMINATE_AT_KILL_DEADLINE), StopClients(SITES, STOP_REASON))
    assert not h.record.sj.stop_issued


def test_exit_is_presumed_when_a_killed_process_is_not_seen_to_exit():
    h = _Harness(*RUNNING, *STOPPED, CFG.sj_stop_timeout, Tick())
    h.clock.advance(CFG.sj_exit_confirm - 1.0)
    assert _tick(h) == ()
    assert h.record.sj_live
    h.clock.advance(1.0)
    assert h.registry.due() == [JOB_ID]

    # The finalizer writes nothing: the presumed exit is stored with the final status.
    assert _tick(h) == ()

    assert h.record.sj.exit == SJExit(None, h.wall, presumed=True)
    assert h.record.close == Close(since=h.now)
    view = h.registry.view(JOB_ID)
    assert (view.sj_live, view.sj_exit.presumed, view.phase) == (False, True, Phase.ARCHIVING)
    assert h.registry.next_deadline() is None
    # The exit of the process, should it still be seen, changes nothing.
    assert h.apply(SJExited(9)) == Outcome()
    assert h.record.sj.exit.presumed


def test_stop_messages_are_sent_once():
    h = _Harness(*RUNNING, *STOPPED)

    assert _tick(h) == ()
    assert h.apply(STOP) == Outcome(StopReply(StopKind.ALREADY_ENDING, ABORTED))
    assert h.apply(CausePersisted(True)).effects == ()


def test_stop_clients_goes_to_the_sites_that_may_run_a_job_process():
    h = _Harness(
        *LAUNCHED,
        _clients_started(ok=("site-1", "site-3"), failed={"site-2": "launch refused"}),
        Started(True),
        ClientReport("site-3", "run_ended", "completed: ", final=True),
        ClientReport("site-1", "crashed", "execution_exception: ", final=False),
    )

    h.apply(STOP)

    assert h.apply(CausePersisted(True)).effects == (StopSJ(STOP_REASON), StopClients(("site-1",), STOP_REASON))


def test_completed_job_sends_no_stop_message():
    h = _Harness(*RUNNING)

    assert h.apply(REPORT).effects == (PersistCause(h.record.end_cause),)
    assert h.apply(CausePersisted(True)).effects == ()
    assert _tick(h) == ()
    assert h.registry.blocking_shutdown() == [JOB_ID]


def test_reported_server_job_is_killed_at_the_end_deadline():
    h = _Harness(*ENDING)

    h.clock.advance(CFG.sj_end_timeout)

    assert h.registry.due() == [JOB_ID]
    assert _tick(h) == (TerminateSJ(HANDLE, TERMINATE_AT_KILL_DEADLINE),)


@pytest.mark.parametrize(
    "setup, cleanup",
    [
        (RUNNING + STOPPED, True),
        (RUNNING, False),
        (ENDING, False),
        (RUNNING + STOPPED + (CFG.sj_stop_timeout, Tick()), False),
    ],
    ids=["stopped", "ended by itself", "reported", "killed"],
)
def test_launcher_cleanup_follows_only_the_exit_of_a_stopped_job(setup, cleanup):
    h = _Harness(*setup)

    effects = h.apply(SJExited(9)).effects

    assert (TerminateSJ(HANDLE, TERMINATE_FOR_CLEANUP) in effects) == cleanup
    assert not [effect for effect in effects if isinstance(effect, (StopSJ, StartWatcher))]
    assert _tick(h) == ()
    assert h.record.sj.exit == SJExit(9, h.wall)


def test_sj_exit_after_a_server_kill_is_not_a_post_run_error():
    h = _Harness(*ENDING)
    # An abort after the report ends the process at once.
    assert h.apply(STOP).effects == (TerminateSJ(HANDLE, TERMINATE_AT_KILL_DEADLINE),)

    outcome = h.apply(SJExited(1))

    error = "terminated by the server after reporting completed"
    assert outcome.effects == (PersistSJExit(_exit_meta(1, h.wall, post_run_error=error)),)
    assert h.record.end_cause.status == COMPLETED
    assert h.registry.view(JOB_ID).sj_post_run_error == error


@pytest.mark.parametrize(
    "code, post_run_error",
    [(1, "exit code 1 after reporting completed"), (0, None), (None, None)],
    ids=["non-zero", "zero", "not readable"],
)
def test_exit_code_after_a_completed_report_keeps_the_report(code, post_run_error):
    h = _Harness(*ENDING)

    outcome = h.apply(SJExited(code))

    assert outcome.effects == (PersistSJExit(_exit_meta(code, h.wall, post_run_error=post_run_error)),)
    assert h.record.end_cause.status == COMPLETED
    assert h.registry.view(JOB_ID).sj_post_run_error == post_run_error


def test_exit_code_after_another_cause_is_no_post_run_error():
    h = _Harness(*RUNNING, SJReported(EXECUTION_EXCEPTION, "runner_failed"), CausePersisted(True))

    h.apply(SJExited(1))

    assert h.record.sj.post_run_error is None
    assert h.record.end_cause.status == EXECUTION_EXCEPTION


def test_close_waits_for_the_server_job_exit():
    h = _Harness(*RUNNING, *STOPPED)
    assert h.registry.closable() is None

    h.apply(SJExited(9))

    assert h.record.close == Close(since=h.now)
    assert h.registry.closable() == JOB_ID


def test_close_waits_for_admission_to_finish():
    h = _Harness(*LAUNCHED, SJExited(1), CausePersisted(True))
    assert h.record.close is None

    assert h.apply(_clients_started()).reply == Unwind(UnwindPlan(cancel=(), remove_run_dir=False))
    assert h.record.close is None
    assert h.registry.closable() is None
    assert h.apply(Unwound()).reply == Done()

    # The job ended before its start was committed: RUNNING is never stored for it.
    assert h.record.close == Close(since=h.now)
    assert h.record.stored_status == RunStatus.DISPATCHED
    assert not h.registry.view(JOB_ID).started


def test_completed_job_waits_for_reports_at_most_grace():
    h = _Harness(*RUNNING_WITH_STATS, *REPORTED)
    grace_deadline = h.record.grace_deadline

    h.apply(EXITED)
    assert h.record.close is None
    assert h.registry.next_deadline() == grace_deadline
    h.clock.advance(CFG.client_end_grace - 1.0)
    assert _tick(h) == ()
    assert h.record.close is None
    h.clock.advance(1.0)
    assert h.registry.due() == [JOB_ID]
    _tick(h)

    assert h.record.close == Close(since=grace_deadline)


def test_report_wait_of_a_completed_job_ends_with_the_last_final_report():
    h = _Harness(*RUNNING_WITH_STATS, *REPORTED, EXITED)

    h.apply(ClientReport("site-1", "run_ended", "completed: ", final=True))
    h.apply(ClientReport("site-2", "run_ended", "completed: ", final=True))
    h.apply(ClientReport("site-3", "run_ended", "completed: ", final=False))
    assert h.record.close is None
    h.clock.advance(1.0)
    h.apply(ClientReport("site-3", "run_ended", "completed: ", final=True))

    assert h.record.close == Close(since=h.now)
    assert h.registry.next_deadline() is None


@pytest.mark.parametrize(
    "site_3",
    [
        (SiteSuspected("site-3", RosterReason.NO_SESSION),),
        (SiteLost("site-3", RosterReason.CLIENT_DISABLED),),
        (ClientReport("site-3", "run_ended", "completed: ", final=True),),
    ],
    ids=["suspect", "disabled", "ended"],
)
def test_site_that_sends_no_final_report_does_not_hold_the_close(site_3):
    final_reports = tuple(ClientReport(name, "run_ended", "completed: ", final=True) for name in ("site-1", "site-2"))

    h = _Harness(*RUNNING_WITH_STATS, *site_3, *REPORTED, *final_reports, EXITED)

    assert h.record.close == Close(since=h.now)


def test_site_that_never_started_does_not_hold_the_close():
    h = _Harness(
        *DEPLOYED,
        _launched(stats=True),
        _clients_started(ok=("site-1",), failed={"site-2": "launch refused"}, no_reply=("site-3",)),
        Started(True),
        *REPORTED,
        ClientReport("site-1", "run_ended", "completed: ", final=True),
    )

    h.apply(EXITED)

    assert not h.record.awaits_final("site-2") and not h.record.awaits_final("site-3")
    assert h.record.close == Close(since=h.now)


def test_failed_job_does_not_wait_for_client_reports():
    h = _Harness(*RUNNING_WITH_STATS, SJReported(EXECUTION_EXCEPTION, "runner_failed"), CausePersisted(True))

    h.apply(SJExited(1))

    assert h.record.close == Close(since=h.now)


def test_record_is_retired_when_its_final_status_is_stored():
    h = _Harness(*RUNNING, *STOPPED, SJExited(9))

    assert h.apply(Published(True)) == Outcome()

    assert not h.registry.has(JOB_ID)
    assert h.registry.view(JOB_ID) is None
    assert h.registry.views() == []
    assert h.registry.abort_jobs("site-1", [JOB_ID]) == [JOB_ID]
    # The exit of a process whose job is gone changes nothing.
    assert h.apply(SJExited(9)) == Outcome()
    assert not h.registry.has(JOB_ID)


def test_completed_job_protects_its_sites_until_the_grace_and_is_retired_then():
    h = _Harness(*DONE)
    grace_deadline = h.record.grace_deadline

    assert h.registry.abort_jobs("site-1", [JOB_ID]) == []
    assert h.registry.closable() is None  # the record is kept for its sites only: the job is closed
    assert h.registry.next_deadline() == grace_deadline
    h.clock.advance(CFG.client_end_grace - 1.0)
    assert _tick(h) == ()
    assert h.registry.abort_jobs("site-1", [JOB_ID]) == []
    h.clock.advance(1.0)
    assert h.registry.due() == [JOB_ID]
    assert h.registry.abort_jobs("site-1", [JOB_ID]) == [JOB_ID]
    _tick(h)

    assert not h.registry.has(JOB_ID)
    assert h.registry.next_deadline() is None


def test_completed_job_without_running_site_is_retired_at_once():
    final_reports = tuple(ClientReport(name, "run_ended", "completed: ", final=True) for name in SITES)
    h = _Harness(*ENDING, *final_reports, EXITED)

    h.apply(Published(False))

    assert not h.registry.has(JOB_ID)


def test_due_hands_out_each_deadline_once():
    h = _Harness(*RUNNING, STOP)
    h.clock.advance(CFG.sj_stop_timeout)

    assert h.registry.due() == [JOB_ID]
    assert h.registry.due() == []
    # The kill waits for the cause write. The event that ends the wait carries it out: no second tick is needed.
    assert h.registry.next_deadline() is None
    h.clock.advance(5.0)
    assert h.registry.due() == []
    assert TerminateSJ(HANDLE, TERMINATE_AT_KILL_DEADLINE) in h.apply(CausePersisted(True)).effects

    assert h.registry.next_deadline() == h.now + CFG.sj_exit_confirm
    h.clock.advance(CFG.sj_exit_confirm)
    assert h.registry.due() == [JOB_ID]
    assert h.registry.due() == []


def test_next_deadline():
    h = _Harness(*RUNNING)
    assert h.registry.next_deadline() is None
    assert h.registry.due() == []

    h.run(*STOPPED)
    stop_deadline = h.now + CFG.sj_stop_timeout
    h.clock.advance(1.0)
    h.track("job-2", *RUNNING, *REPORTED)
    h.track("job-3", *RUNNING, WatchFailed())

    assert h.registry.next_deadline() == stop_deadline
    h.clock.advance(CFG.sj_stop_timeout)
    assert h.registry.due() == [JOB_ID, "job-3"]
    assert h.registry.next_deadline() == h.now - CFG.sj_stop_timeout + CFG.sj_end_timeout


def test_closable_order_and_retry():
    h = _Harness(*RUNNING, *STOPPED, SJExited(9))
    h.clock.advance(1.0)
    h.track("job-2", *RUNNING, *STOPPED, SJExited(9))

    assert h.registry.closable() == JOB_ID
    assert h.record.close.running
    assert h.registry.closable() == "job-2"
    assert h.registry.closable() is None

    h.apply(ARCHIVE_FAILED)
    assert h.registry.closable() is None
    h.clock.advance(1.0)
    assert h.registry.closable() == JOB_ID

    pauses = []
    for _ in range(7):
        h.apply(ARCHIVE_FAILED)
        pauses.append(h.record.close.retry_at - h.now)
        assert not h.record.close.running
    assert pauses == [2.0, 4.0, 8.0, 16.0, CLOSE_RETRY_CAP, CLOSE_RETRY_CAP, CLOSE_RETRY_CAP]


def test_close_retry_pause_stays_at_the_cap_however_often_the_close_fails():
    h = _Harness(*ARCHIVING)
    failures = sys.float_info.max_exp + 1  # more doublings than a float can hold

    # A final status that cannot be written is retried without limit.
    for _ in range(failures):
        h.apply(CloseFailed(CloseStage.PUBLISH, "store is down"))

    assert h.record.close.failures == failures
    assert h.record.close.retry_at == h.now + CLOSE_RETRY_CAP
    assert h.registry.closable() is None
    h.clock.advance(CLOSE_RETRY_CAP)
    assert h.registry.closable() == JOB_ID


def test_close_progress_keeps_what_an_earlier_step_recorded():
    h = _Harness(*ARCHIVING)

    h.apply(CloseProgress(stats_done=True))
    assert (h.record.close.stats_done, h.record.close.archive) == (True, ArchiveState.NONE)
    h.apply(CloseProgress(archive=ArchiveState.STORED))
    h.apply(CloseProgress())

    # A repeated close does not finalize the statistics or archive the workspace a second time.
    assert (h.record.close.stats_done, h.record.close.archive) == (True, ArchiveState.STORED)


@pytest.mark.parametrize(
    "stage, archive, expected_archive, skip_cleanup",
    [
        (CloseStage.ARCHIVE, ArchiveState.NONE, ArchiveState.FAILED, False),
        (CloseStage.STATS, ArchiveState.NONE, ArchiveState.FAILED, False),
        (CloseStage.PREPARE, ArchiveState.STORED, ArchiveState.STORED, False),
        (CloseStage.CLEANUP, ArchiveState.STORED, ArchiveState.STORED, True),
        (CloseStage.PUBLISH, ArchiveState.NONE, ArchiveState.NONE, False),
    ],
)
def test_failing_close_step_is_given_up_after_the_retry_budget(stage, archive, expected_archive, skip_cleanup):
    h = _Harness(*RUNNING, *STOPPED, SJExited(9), CloseProgress(archive=archive))

    h.apply(CloseFailed(stage, "boom"))
    h.clock.advance(ARCHIVE_RETRY_BUDGET - 1.0)
    h.apply(CloseFailed(stage, "boom"))
    assert (h.record.close.archive, h.record.close.skip_cleanup) == (archive, False)
    view = h.registry.view(JOB_ID)
    assert (view.close_given_up, view.close_error) == ("", "")
    h.clock.advance(1.0)
    last_failure = "store is down " * ProcessEndCause.MAX_DETAIL
    h.apply(CloseFailed(stage, last_failure))

    view = h.registry.view(JOB_ID)
    assert (view.archive, view.skip_cleanup) == (expected_archive, skip_cleanup)
    assert h.record.close.failures == 3
    assert h.record.close.first_failure_at == h.now - ARCHIVE_RETRY_BUDGET
    # The step that is given up leaves its stage and its last failure, cut to what a job meta may hold.
    given_up = skip_cleanup or expected_archive is ArchiveState.FAILED
    kept = (stage, last_failure[: ProcessEndCause.MAX_DETAIL]) if given_up else ("", "")
    assert (view.close_given_up, view.close_error) == kept
    h.apply(CloseFailed(CloseStage.PUBLISH, "status not written"))
    view = h.registry.view(JOB_ID)
    assert (view.close_given_up, view.close_error) == kept


class _ScriptedCondition:
    """Stands in for the condition of a registry: a wait returns as soon as the next scripted step has run."""

    def __init__(self, *steps):
        self.timeouts = []
        self._steps = list(steps)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def notify_all(self):
        pass

    def wait(self, timeout=None):
        self.timeouts.append(timeout)
        assert self._steps, "waited although nothing more is going to happen"
        self._steps.pop(0)()


def test_wait_due_sleeps_until_an_event_or_the_next_deadline():
    h = _Harness(*RUNNING)
    h.registry._cond = cond = _ScriptedCondition(lambda: h.run(*STOPPED), lambda: h.clock.advance(CFG.sj_stop_timeout))

    assert h.registry.wait_due() == [JOB_ID]

    # No deadline, no wake-up: there is no periodic poll.
    assert cond.timeouts == [None, CFG.sj_stop_timeout]


def test_wait_due_returns_at_once_when_a_deadline_has_passed():
    h = _Harness(*RUNNING, *STOPPED, CFG.sj_stop_timeout + 5.0)
    h.registry._cond = cond = _ScriptedCondition()

    assert h.registry.wait_due() == [JOB_ID]

    assert cond.timeouts == []


def test_next_to_close_sleeps_until_a_job_can_be_closed():
    h = _Harness(*ENDING)
    h.registry._cond = cond = _ScriptedCondition(lambda: h.apply(EXITED))

    assert h.registry.next_to_close() == JOB_ID

    assert cond.timeouts == [None]
    assert h.record.close.running


def test_next_to_close_sleeps_until_the_retry_of_a_failed_close():
    h = _Harness(*ARCHIVING)
    assert h.registry.closable() == JOB_ID
    h.apply(ARCHIVE_FAILED)
    h.registry._cond = cond = _ScriptedCondition(lambda: h.clock.advance(1.0))

    assert h.registry.next_to_close() == JOB_ID

    assert cond.timeouts == [1.0]


@pytest.mark.parametrize(
    "setup, during_the_wait, expected, timeouts",
    [
        (RUNNING + STOPPED, None, Resolved.STORED, []),
        (RUNNING + (STOP, CausePersisted(False)), None, Resolved.FAILED, []),
        (RUNNING + (STOP,), CausePersisted(True), Resolved.STORED, [5.0]),
        (RUNNING + (STOP,), 5.0, Resolved.TIMEOUT, [5.0]),
        (RUNNING, 5.0, Resolved.TIMEOUT, [5.0]),
        ((STOP,), Claimed(False), Resolved.GONE, [5.0]),
    ],
    ids=["stored", "failed", "stored meanwhile", "timeout", "no cause", "claim lost meanwhile"],
)
def test_wait_cause_resolved(setup, during_the_wait, expected, timeouts):
    h = _Harness(*setup)
    h.registry._cond = cond = _ScriptedCondition(*([lambda: h.run(during_the_wait)] if during_the_wait else []))

    assert h.registry.wait_cause_resolved(JOB_ID, 5.0) is expected

    assert cond.timeouts == timeouts


def test_wait_cause_resolved_for_a_job_without_record():
    assert _Harness(tracked=False).registry.wait_cause_resolved(JOB_ID, 5.0) is Resolved.GONE


# ---------------------------------------------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------------------------------------------

FAILED_START_OF_SITE_1 = LAUNCHED + (
    _clients_started(ok=("site-2", "site-3"), failed={"site-1": "refused"}),
    Started(True),
)


@pytest.mark.parametrize(
    "setup, protected",
    [
        (DEPLOYED, False),
        (LAUNCHED, True),
        (RUNNING, True),
        (NO_REPLY_FROM_SITE_1, True),
        (RUNNING + (SUSPECTED,), True),
        (RUNNING + (DISABLED,), False),
        (RUNNING + (ClientReport("site-1", "crashed", "", final=False),), False),
        (RUNNING + (CJ_ENDED,), False),
        (FAILED_START_OF_SITE_1, False),
        (RUNNING + STOPPED, False),
        (RUNNING + (SJExited(1),), False),
        (ENDING, True),
        (ENDING + (CFG.client_end_grace - 1.0,), True),
        (ENDING + (CFG.client_end_grace,), False),
        (DONE, True),
    ],
    ids=[
        "not started",
        "start sent",
        "started",
        "no start reply",
        "suspect",
        "disabled",
        "reported its end",
        "ended",
        "start failed",
        "job stopped",
        "job failed",
        "job completed",
        "before the grace ends",
        "grace over",
        "job published",
    ],
)
def test_protects(setup, protected):
    h = _Harness(*setup)

    assert h.record.protects("site-1", h.now) == protected
    assert h.registry.abort_jobs("site-1", [JOB_ID]) == ([] if protected else [JOB_ID])


def test_abort_jobs_lists_what_the_site_must_not_run():
    h = _Harness(*RUNNING)
    h.track("job-2", *RUNNING, *STOPPED)
    h.track("job-3", *RUNNING, sites=("site-2",))

    assert h.registry.abort_jobs("site-1", {"job-9", "job-3", "job-2", JOB_ID}) == ["job-2", "job-3", "job-9"]
    assert h.registry.abort_jobs("site-2", [JOB_ID, "job-3"]) == []
    assert h.registry.abort_jobs("site-9", [JOB_ID]) == [JOB_ID]
    assert h.registry.abort_jobs("site-1", []) == []


@pytest.mark.parametrize(
    "setup, awaited",
    [
        (RUNNING, True),
        (LAUNCHED, True),
        (RUNNING + (ClientReport("site-1", "crashed", "", final=False),), True),
        (RUNNING + (ClientReport("site-1", CLIENT_REASON_UNSAFE_JOB, "", final=False),), True),
        (RUNNING + (SUSPECTED,), False),
        (NO_REPLY_FROM_SITE_1, False),
        (RUNNING + (DISABLED,), False),
        (RUNNING + (CJ_ENDED,), False),
        (FAILED_START_OF_SITE_1, False),
        (DEPLOYED, False),
    ],
    ids=[
        "started",
        "start sent",
        "reported its end",
        "reported unsafe",
        "suspect",
        "no start reply",
        "disabled",
        "ended",
        "start failed",
        "not started",
    ],
)
def test_awaits_final(setup, awaited):
    assert _Harness(*setup).record.awaits_final("site-1") == awaited


@pytest.mark.parametrize(
    "setup, tracked",
    [
        ((), False),
        (CLAIMED, False),
        (DEPLOYED, True),
        (DEPLOYED + (SJHandlePublished(HANDLE),), True),
        (LAUNCHED, True),
        (RUNNING, True),
        (ENDING, True),
        (RUNNING + STOPPED, True),
        (RUNNING + (SJExited(1),), False),
        (ARCHIVING, False),
        (DONE, False),
        (CLAIMED + (StepFailed("boom"),), False),
        (DEPLOYED + (StepFailed("boom"),), False),
        (DEPLOYED + (_launched(exit_code=1),), False),
    ],
    ids=[
        "claim",
        "deploy",
        "launch in flight",
        "handle published",
        "starting",
        "running",
        "reported",
        "stopped",
        "exited",
        "archiving",
        "done",
        "deploy failed",
        "launch failed",
        "terminal handle",
    ],
)
def test_sj_tracked(setup, tracked):
    h = _Harness(*setup)

    assert h.record.sj_tracked() == tracked
    assert h.apply(PROBE).reply.tracked == tracked


def test_view_shows_the_record():
    h = _Harness(*CLAIMED, _deployed(ok=("site-1", "site-2"), failed={"site-3": "no space"}))
    view = h.registry.view(JOB_ID)
    assert (view.job_id, view.phase, view.stored_status, view.admission) == (
        JOB_ID,
        Phase.STARTING,
        RunStatus.DISPATCHED,
        Adm.LAUNCH_SJ,
    )
    assert (view.participants, view.unstarted_sites) == ({"site-1", "site-2"}, set(SITES))
    assert view.job_clients == [_client_dict("site-1"), _client_dict("site-2")]
    assert (view.has_workspace, view.sj_live, view.generation, view.sj_exit, view.stats) == (
        False,
        False,
        "",
        None,
        False,
    )
    assert (view.accepts_site_events, view.started, view.published, view.boot) == (True, False, False, False)
    assert (view.archive, view.stats_done, view.skip_cleanup) == (ArchiveState.NONE, False, False)

    h.run(_launched(stats=True), _clients_started(ok=("site-1", "site-2")), Started(True), STOP)
    view = h.registry.view(JOB_ID)
    assert (view.phase, view.stored_status, view.admission) == (Phase.ENDING, RunStatus.RUNNING, None)
    assert (view.end_cause, view.cause_persist, view.stop_requested) == (STOP_CAUSE, None, True)
    assert (view.has_workspace, view.sj_live, view.generation, view.stats) == (True, True, GENERATION, True)
    assert (view.unstarted_sites, view.started, view.accepts_site_events) == ({"site-3"}, True, False)
    assert h.registry.views() == [view]
    with pytest.raises(dataclasses.FrozenInstanceError):
        view.published = True


def test_probe_roster_names_the_participants_that_are_suspected_or_lost_with_the_reason():
    h = _Harness(*CLAIMED, _deployed(), _launched())

    def not_ok():
        sites = h.apply(SJProbe(roster_version=-1)).reply.roster[RosterKey.SITES]
        return {
            name: (entry[RosterKey.STATE], entry[RosterKey.REASON])
            for name, entry in sites.items()
            if entry[RosterKey.STATE] != Liveness.OK
        }

    assert not_ok() == {}

    h.run(_clients_started(ok=("site-1",), failed={"site-2": "no gpu"}, no_reply=("site-3",)), Started(True))
    assert not_ok() == {
        "site-2": (Liveness.LOST, RosterReason.START_FAILED),
        "site-3": (Liveness.SUSPECT, RosterReason.START_NO_REPLY),
    }

    h.run(SiteHeartbeat("site-3", lists_job=True), ClientReport("site-1", "run_ended", "completed", final=False))
    assert not_ok() == {
        "site-1": (Liveness.LOST, RosterReason.CJ_ENDED),
        "site-2": (Liveness.LOST, RosterReason.START_FAILED),
    }


def test_deploy_time_token_of_a_participant_is_kept_in_memory_and_never_printed():
    h = _Harness(*CLAIMED, _deployed(ok=("site-1", "site-2"), failed={"site-3": "no space"}))

    # Only a site that the job was deployed to has one: it is what the job process of the site shows.
    assert h.registry.view(JOB_ID).deploy_tokens == {"site-1": "token-of-site-1", "site-2": "token-of-site-2"}
    for printed in (repr(h.registry.view(JOB_ID)), repr(h.record), str(h.record.sites["site-1"])):
        assert "token-of-" not in printed


def test_begin_claim_is_refused_after_close_admission_and_claimed_false_drops_the_record():
    h = _Harness()
    h.track("job-2", *RUNNING)
    h.track("job-3", *DONE)
    assert h.registry.accepts_claims()

    assert h.registry.close_admission() == [JOB_ID, "job-2"]

    assert not h.registry.accepts_claims()
    assert not h.registry.begin_claim(_new_record("job-4"))
    assert not h.registry.has("job-4")
    # A claim that began before stays tracked until its outcome is known.
    assert h.apply(STOP).reply.kind is StopKind.STOP_ACCEPTED
    assert h.apply(Claimed(False)).reply == Drop(STOP_CAUSE)
    assert h.registry.close_admission() == ["job-2"]
    assert [view.job_id for view in h.registry.views()] == ["job-2", "job-3"]


def test_begin_claim_of_a_tracked_job_is_refused():
    h = _Harness(*RUNNING)

    assert not h.registry.begin_claim(_new_record())

    assert h.registry.view(JOB_ID).phase is Phase.RUNNING


def test_close_admission_snapshot_is_atomic_with_begin_claim():
    registry = JobRegistry(CFG)
    workers, claims_per_worker = 4, 200
    go = threading.Barrier(workers + 1)
    claimed = [[] for _ in range(workers)]
    snapshot = []

    def claim(worker):
        go.wait(WAIT_TIMEOUT)
        for i in range(claims_per_worker):
            job_id = f"job-{worker}-{i}"
            if registry.begin_claim(_new_record(job_id)):
                claimed[worker].append(job_id)

    def close():
        go.wait(WAIT_TIMEOUT)
        snapshot.extend(registry.close_admission())

    with ThreadGroup() as threads:
        for worker in range(workers):
            threads.start(claim, worker)
        threads.start(close)

    # Every claim is either in the snapshot or was refused, however the threads interleaved.
    assert sorted(snapshot) == sorted(itertools.chain(*claimed))
    assert not registry.begin_claim(_new_record("late"))


@pytest.mark.parametrize(
    "setup, blocks",
    [
        ((), True),
        (LAUNCHED, True),
        (RUNNING, True),
        (RUNNING + (STOP,), False),
        (LAUNCHED + (StepFailed("boom"),), False),
        (ENDING, True),
        (RUNNING + (SJExited(1),), True),
        (ARCHIVING, True),
        (ARCHIVING + (STOP,), False),
        (DONE, False),
    ],
    ids=[
        "claim in flight",
        "starting",
        "running",
        "stopped",
        "start failed",
        "reported",
        "crashed",
        "closing after its own end",
        "stop after its own end",
        "published",
    ],
)
def test_blocking_shutdown(setup, blocks):
    h = _Harness(*setup)

    assert h.registry.blocking_shutdown() == ([JOB_ID] if blocks else [])


# ---------------------------------------------------------------------------------------------------------------
# Jobs left by an earlier server parent process
# ---------------------------------------------------------------------------------------------------------------


def _stored_cause(status=COMPLETED, source=CauseSource.SJ_REPORT):
    return EndCause(status, "stored reason", source, time=77.0)


def _boot_harness(cause, archive=ArchiveState.NONE):
    h = _Harness(tracked=False)
    h.record = JobRecord.at_boot(h.record.job, RunStatus.RUNNING, cause, archive, h.now)
    assert h.registry.insert_boot(h.record)
    h.registry.check(JOB_ID)
    return h


def test_boot_record_is_closed_and_published_without_any_message():
    h = _boot_harness(_stored_cause(), ArchiveState.STORED)
    view = h.registry.view(JOB_ID)
    assert (view.phase, view.boot, view.started, view.has_workspace) == (Phase.ARCHIVING, True, False, True)
    assert (view.archive, view.cause_persist, view.participants) == (ArchiveState.STORED, True, frozenset())
    assert h.registry.next_deadline() is None
    # Job processes of the earlier server parent are not adopted.
    assert h.apply(HELLO).reply == NOT_TRACKED_ANSWER
    assert h.registry.abort_jobs("site-1", [JOB_ID]) == [JOB_ID]
    assert h.apply(CJ_ENDED) == Outcome(False)
    assert h.apply(EXITED) == Outcome()

    assert h.registry.closable() == JOB_ID
    assert h.apply(CloseProgress(archive=ArchiveState.DONE)) == Outcome()
    assert h.apply(Published(True)) == Outcome()

    assert not h.registry.has(JOB_ID)


@pytest.mark.parametrize("source", list(CauseSource), ids=lambda source: source.value)
def test_boot_record_of_a_stopped_job_does_not_block_a_shutdown(source):
    h = _boot_harness(_stored_cause(ABORTED, source))

    assert (h.registry.blocking_shutdown() == []) == (source in STOP_SOURCES)
    assert h.apply(STOP) == Outcome(StopReply(StopKind.ALREADY_ENDING, ABORTED))
    assert h.registry.blocking_shutdown() == []


def test_insert_boot_refuses_when_a_record_exists():
    h = _Harness(*RUNNING)
    boot_record = JobRecord.at_boot(h.record.job, RunStatus.RUNNING, _stored_cause(), ArchiveState.NONE, h.now)

    assert not h.registry.insert_boot(boot_record)

    assert h.registry.view(JOB_ID).phase is Phase.RUNNING
    assert not h.registry.view(JOB_ID).boot


def _meta(archive="none", cause=True, sj_exit=None):
    meta = {"status": "RUNNING"}
    if archive is not None:
        meta[JobMetaKey.ARCHIVE.value] = {"state": archive, "detail": ""} if isinstance(archive, str) else archive
    if cause is True:
        meta.update(_stored_cause().to_meta())
    elif cause is not None:
        meta[JobMetaKey.END_CAUSE.value] = cause
    if sj_exit is not None:
        meta[JobMetaKey.SJ_EXIT.value] = sj_exit
    return meta


OBSERVED_EXIT = _exit_meta(0, 70.0)
RESUME_ARCHIVE = BootAction(BootKind.RESUME, _stored_cause(), ArchiveState.NONE)
REMOVE_SOURCES = BootAction(BootKind.RESUME, _stored_cause(), ArchiveState.STORED)
PUBLISH = BootAction(BootKind.PUBLISH, _stored_cause())
PUBLISH_UNARCHIVED = BootAction(BootKind.PUBLISH, _stored_cause(), ArchiveState.SKIPPED, EXIT_NOT_OBSERVED)
ABANDON = BootAction(BootKind.ABANDON)


@pytest.mark.parametrize(
    "meta, action",
    [
        # 1: the job was never claimed by a server of this kind
        (_meta(archive=None, sj_exit=OBSERVED_EXIT), ABANDON),
        (_meta(archive="stored somewhere"), ABANDON),
        (_meta(archive=["stored"]), ABANDON),
        (_meta(archive={"detail": ""}), ABANDON),
        # 2: no usable end cause
        (_meta(cause=None, sj_exit=OBSERVED_EXIT), ABANDON),
        (_meta(archive="stored", cause=None), ABANDON),
        (_meta(cause={**_stored_cause().to_meta()[JobMetaKey.END_CAUSE.value], "status": "RUNNING"}), ABANDON),
        # 3: the workspace is in the job store
        (_meta(archive="stored"), REMOVE_SOURCES),
        (_meta(archive="done", sj_exit=OBSERVED_EXIT), REMOVE_SOURCES),
        # 4: the archive was given up or not wanted
        (_meta(archive="skipped"), PUBLISH),
        (_meta(archive="failed", sj_exit=OBSERVED_EXIT), PUBLISH),
        # 5: the server job process is known to be gone
        (_meta(sj_exit=OBSERVED_EXIT), RESUME_ARCHIVE),
        (_meta(sj_exit=_exit_meta(None, 70.0)), RESUME_ARCHIVE),
        # 6: the server job process may still write its run folder
        (_meta(), PUBLISH_UNARCHIVED),
        (_meta(sj_exit=_exit_meta(None, 70.0, presumed=True)), PUBLISH_UNARCHIVED),
        (_meta(sj_exit="exited"), PUBLISH_UNARCHIVED),
        (_meta(sj_exit={"code": 0}), PUBLISH_UNARCHIVED),
    ],
    ids=[
        "1 no archive key",
        "1 unknown archive state",
        "1 archive not a dict",
        "1 archive without state",
        "2 no cause",
        "2 no cause, stored",
        "2 cause without final status",
        "3 stored",
        "3 done",
        "4 skipped",
        "4 failed",
        "5 exit observed",
        "5 exit observed, code not read",
        "6 no exit",
        "6 exit presumed",
        "6 exit malformed",
        "6 exit incomplete",
    ],
)
def test_boot_action(meta, action):
    assert boot_action(meta) == action


def test_end_cause_meta_round_trip():
    cause = EndCause(ABORTED, "aborted by admin@nvidia.com", CauseSource.ADMIN_ABORT, time=1234.5)

    meta = cause.to_meta()

    assert meta == {
        JobMetaKey.END_CAUSE.value: {
            "status": "FINISHED:ABORTED",
            "reason": "aborted by admin@nvidia.com",
            "source": "admin_abort",
            "time": 1234.5,
        }
    }
    assert EndCause.from_meta({"status": "RUNNING", **meta}) == cause


def test_end_cause_reason_is_bounded_and_time_defaults_to_now():
    cause = EndCause(ABORTED, "x" * (MAX_REASON_LENGTH + 100), CauseSource.CC_SHUTDOWN)

    assert cause.reason == "x" * MAX_REASON_LENGTH
    assert cause.time > 0
    assert EndCause(ABORTED, None, CauseSource.CC_SHUTDOWN).reason == ""
    with pytest.raises(dataclasses.FrozenInstanceError):
        cause.status = COMPLETED


VALID_CAUSE = {"status": "FINISHED:ABORTED", "reason": "why", "source": "admin_abort", "time": 1.0}


@pytest.mark.parametrize(
    "stored",
    [
        None,
        "FINISHED:ABORTED",
        {},
        {**VALID_CAUSE, "status": "FINISHED:WHATEVER"},
        {**VALID_CAUSE, "status": "RUNNING"},
        {**VALID_CAUSE, "status": "SUBMITTED"},
        {**VALID_CAUSE, "status": ["FINISHED:ABORTED"]},
        {**VALID_CAUSE, "source": "somebody"},
        {**VALID_CAUSE, "reason": None},
        {**VALID_CAUSE, "time": "yesterday"},
        {**VALID_CAUSE, "time": True},
        {key: value for key, value in VALID_CAUSE.items() if key != "source"},
    ],
    ids=[
        "null",
        "not a dict",
        "empty",
        "unknown status",
        "running",
        "submitted",
        "status not a string",
        "unknown source",
        "no reason",
        "time not a number",
        "time a flag",
        "no source",
    ],
)
def test_end_cause_that_cannot_be_used_is_no_cause(stored):
    assert EndCause.from_meta({JobMetaKey.END_CAUSE.value: VALID_CAUSE}) is not None

    assert EndCause.from_meta({JobMetaKey.END_CAUSE.value: stored}) is None
    assert EndCause.from_meta({}) is None


@pytest.mark.parametrize(
    "code, status, reason",
    [
        (None, ABNORMAL, "server job process was lost"),
        (0, ABNORMAL, "server job exited without reporting its outcome"),
        (ProcessExitCode.INFRASTRUCTURE_ERROR, ABNORMAL, "server job infrastructure was lost"),
        (1, EXECUTION_EXCEPTION, "server job exited with code 1 without reporting its outcome"),
        (9, EXECUTION_EXCEPTION, "server job exited with code 9 without reporting its outcome"),
        (
            ProcessExitCode.EXCEPTION,
            EXECUTION_EXCEPTION,
            "server job exited with code 101 without reporting its outcome",
        ),
    ],
)
def test_classify_sj_exit(code, status, reason):
    assert classify_sj_exit(code) == (status, reason)


def test_stop_surface_names():
    assert [source.value for source in StopSource] == [source.value for source in CauseSource][:3]
    assert {CauseSource(source.value) for source in StopSource} < STOP_SOURCES
    assert STOP_SOURCES == set(CauseSource) - {CauseSource.SJ_REPORT, CauseSource.SJ_EXIT, CauseSource.BOOT}
    assert StopResult(StopKind.NO_SUCH_JOB, None, None).verdict is None
    assert repr(NOT_TRACKED) == "NOT_TRACKED"


# ---------------------------------------------------------------------------------------------------------------
# Consistency of a record
# ---------------------------------------------------------------------------------------------------------------


def _set(name, value):
    return lambda record: setattr(record, name, value)


def _set_site(name, value):
    return lambda record: setattr(record.sites["site-1"], name, value)


def _suspect_and_lost(record):
    record.sites["site-1"].suspect = RosterReason.NO_SESSION
    record.sites["site-1"].lost = RosterReason.CJ_ENDED


VIOLATIONS = [
    ("unwinding without an end cause", CLAIMED, _set("admission", Adm.UNWIND)),
    ("closing before the end cause is settled", RUNNING, _set("close", Close(since=0.0))),
    ("closing while admission is in flight", LAUNCHED + STOPPED, _set("close", Close(since=0.0))),
    ("closing while the server job process is alive", RUNNING + STOPPED, _set("close", Close(since=0.0))),
    ("published without a close", RUNNING, _set("published", True)),
    ("site site-1 was started but is no participant", CLAIMED, _set_site("state", SiteState.STARTED)),
    ("site site-1 has liveness but is no participant", CLAIMED, _set_site("lost", RosterReason.CJ_ENDED)),
    ("site site-1 is both suspect and lost", RUNNING, _suspect_and_lost),
    ("client grace without a completed end cause", RUNNING + STOPPED, _set("grace_deadline", 1.0)),
    ("completed without a client grace", ENDING, _set("grace_deadline", None)),
    ("admission in flight for a job that is past it", RUNNING, _set("admission", Adm.COMMIT)),
    ("stop cause without the stop-requested mark", RUNNING + STOPPED, _set("stop_requested", False)),
    ("claim in flight for a job that is not queued", (), _set("stored_status", RunStatus.DISPATCHED)),
    ("end cause written while the claim is in flight", (), _set("cause_persist", True)),
    ("participants while the claim is in flight", (), _set_site("client", {"name": "site-1"})),
]


@pytest.mark.parametrize("text, setup, corrupt", VIOLATIONS, ids=[violation[0] for violation in VIOLATIONS])
def test_check_finds_an_inconsistent_record(text, setup, corrupt, caplog):
    h = _Harness(*setup)
    h.registry.check(JOB_ID)
    corrupt(h.record)

    with pytest.raises(AssertionError, match=text):
        h.registry.check(JOB_ID)

    # In production the violation is logged and the event is carried out all the same.
    with caplog.at_level(logging.ERROR, logger=REGISTRY_LOGGER):
        assert h.registry.apply(JOB_ID, PROBE).reply.tracked == h.record.sj_tracked()
    messages = [r.getMessage() for r in caplog.records if r.name == REGISTRY_LOGGER]
    assert f"job {JOB_ID}: inconsistent job record: {text}" in messages


def test_check_of_a_job_without_record_passes():
    _Harness(tracked=False).registry.check(JOB_ID)


def test_failure_while_deriving_effects_keeps_the_state_step(caplog, monkeypatch):
    h = _Harness(*RUNNING)

    def fail(record, now, effects):
        raise RuntimeError("no rule today")

    monkeypatch.setattr(h.registry, "_settle", fail)
    with caplog.at_level(logging.ERROR, logger=REGISTRY_LOGGER):
        outcome = h.apply(STOP)

    assert outcome == Outcome(StopReply(StopKind.STOP_ACCEPTED, ABORTED), (PersistCause(STOP_CAUSE),))
    assert h.record.end_cause is STOP_CAUSE
    messages = [r.getMessage() for r in caplog.records if r.name == REGISTRY_LOGGER]
    assert messages[0] == f"job {JOB_ID}: cannot settle the job record: RuntimeError: no rule today"


# ---------------------------------------------------------------------------------------------------------------
# Any order of events
# ---------------------------------------------------------------------------------------------------------------

WALK_LENGTH = 60
# Few walks that begin with the claim get past the start, so some begin later in the life of the job.
WALK_STARTS = {
    "queued": (),
    "running": RUNNING_WITH_STATS,
    "completed": RUNNING + (REPORT,),
    "completed, statistics awaited": RUNNING_WITH_STATS + (REPORT,),
}
# Seconds between two events: within every deadline, across the client grace, across every deadline.
WALK_PACES = ((0.0, 0.0, 0.5, 2.0), (0.0, 0.0, 0.5, 2.0, 10.0), (0.0, 0.0, 0.5, 2.0, 10.0, 31.0, 400.0))
PHASE_ORDER = list(Phase)


def _random_subset(rng, names):
    return tuple(name for name in names if rng.random() < 0.8)


def _random_admission_event(rng, record):
    step = record.admission
    if step is Adm.CLAIM:
        return Claimed(rng.random() < 0.9)
    if step is Adm.UNWIND:
        return Unwound() if rng.random() < 0.9 else StepFailed("unwind failed")
    if rng.random() < 0.1:
        return StepFailed("step failed")
    if step is Adm.DEPLOY:
        ok = _random_subset(rng, SITES)
        failed = {name: "deploy error" for name in SITES if name not in ok and rng.random() < 0.5}
        return _deployed(ok, failed, registered=_random_subset(rng, ok))
    if step is Adm.LAUNCH_SJ:
        if rng.random() < 0.3:
            return SJHandlePublished(HANDLE)
        return _launched(exit_code=rng.choice((None,) * 8 + (0, 1, 104)), stats=rng.random() < 0.5)
    if step is Adm.START_CLIENTS:
        ok = _random_subset(rng, SITES)
        failed = {name: "start error" for name in SITES if name not in ok and rng.random() < 0.5}
        return _clients_started(ok, failed, no_reply=[name for name in SITES if name not in ok and name not in failed])
    return Started(rng.random() < 0.9)


def _random_close_event(rng):
    kind = rng.random()
    if kind < 0.4:
        return CloseProgress(stats_done=rng.random() < 0.5, archive=rng.choice((None, *ArchiveState)))
    if kind < 0.7:
        stage = rng.choice(
            (CloseStage.PREPARE, CloseStage.STATS, CloseStage.ARCHIVE, CloseStage.CLEANUP, CloseStage.PUBLISH)
        )
        return CloseFailed(stage, "close failed")
    return Published(rng.random() < 0.9)


def _random_external_event(rng):
    site = rng.choice(SITES)
    return rng.choice(
        (
            STOP,
            SJHello(rng.random() < 0.5, rng.choice((None, None, None, "wrong version"))),
            SJReported(rng.choice((COMPLETED, COMPLETED, ABORTED, EXECUTION_EXCEPTION, "weird")), "reported"),
            SJProbe(rng.choice((None, 0, 3))),
            SJExited(rng.choice((None, 0, 1, 9, 104))),
            WatchFailed(),
            ClientReport(site, rng.choice(("run_ended", CLIENT_REASON_UNSAFE_JOB)), "reported", rng.random() < 0.5),
            SiteHeartbeat(site, rng.random() < 0.7),
            SiteSuspected(site, RosterReason.NO_SESSION),
            SiteLost(site, RosterReason.CLIENT_DISABLED),
            Tick(),
            Tick(),
        )
    )


@pytest.mark.parametrize("seed", range(200))
@pytest.mark.parametrize("start", WALK_STARTS)
def test_random_walk(start, seed):
    rng = random.Random(seed)
    setup = WALK_STARTS[start]
    h = _Harness(*setup, min_sites=rng.choice((0, 1, 2, 3)), required_sites=rng.choice(((), ("site-1",))))
    pace = rng.choice(WALK_PACES)
    record, registry = h.record, h.registry
    writes_in_flight = 0 if record.end_cause is None else 1  # a start with a report leaves its cause to be written
    closing = False
    once = {StopSJ: 0, TERMINATE_AT_KILL_DEADLINE: 0, TERMINATE_FOR_CLEANUP: 0}

    for _ in range(WALK_LENGTH):
        h.clock.advance(rng.choice(pace))
        was_closable = record.close is not None and not record.close.running and not record.published
        if not closing and rng.random() < 0.5 and registry.closable() == JOB_ID:
            assert was_closable and record.close.running
            closing = True

        kind = rng.random()
        if record.admission is not None and kind < 0.5:
            event = _random_admission_event(rng, record)
        elif closing and kind < 0.7:
            event = _random_close_event(rng)
            closing = isinstance(event, CloseProgress)
        elif writes_in_flight and kind < 0.85:
            event = CausePersisted(rng.random() < 0.8)
            writes_in_flight -= 1
        elif registry.due() and kind < 0.95:
            event = Tick()
        else:
            event = _random_external_event(rng)

        phase, cause, report = record.phase, record.end_cause, record.sj_report
        sj_exit = record.sj.exit if record.sj else None
        write_failed = record.cause_persist is False
        retiring = isinstance(event, Published) or record.published

        outcome = registry.apply(JOB_ID, event)

        if not registry.has(JOB_ID):
            assert (isinstance(event, Claimed) and not event.ok) or (retiring and record.retire_at <= h.now)
            break
        registry.check(JOB_ID)
        assert PHASE_ORDER.index(record.phase) >= PHASE_ORDER.index(phase)
        assert cause is None or record.end_cause is cause
        assert report is None or record.sj_report is report
        assert sj_exit is None or record.sj.exit is sj_exit
        assert not record.published or record.stored_status == record.end_cause.status
        for effect in outcome.effects:
            if isinstance(effect, PersistCause):
                assert effect.cause is record.end_cause
                assert record.admission is not Adm.CLAIM
                # The cause is written by one thread, and again only after a failed write.
                assert cause is None or write_failed or isinstance(event, Claimed)
                writes_in_flight += 1
            elif isinstance(effect, (StopSJ, StopClients)):
                assert record.cause_persist is not None
                once[StopSJ] += isinstance(effect, StopSJ)
            elif isinstance(effect, TerminateSJ):
                once[effect.why] += 1
                if effect.why == TERMINATE_AT_KILL_DEADLINE:
                    assert record.cause_persist is not None and record.sj.kill_at <= h.now
                else:
                    assert record.sj.exit is not None and not record.sj.exit.presumed
        assert record.close is None or record.cause_persist is not None
        assert max(once.values()) <= 1
