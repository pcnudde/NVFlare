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

"""The state of a job in the server parent process, from its admission until it is retired.

A job has one ``JobRecord`` and all records live in one ``JobRegistry`` behind one lock.
``JobRegistry.apply(job_id, event)`` is the only way to change a record. It takes the state step of the
event, then derives what follows from the new state (stop messages, kill and close deadlines, retirement),
and returns a reply for the caller together with the effects the caller has to carry out once the lock is
released. Nothing in this module does I/O, sends a message or starts a thread, and time comes from the
clocks given to the registry.

The outcome of a job is its end cause: the first of a stop request, the report of the server job process
and the exit of that process without a report. It is set once. No message that follows from it, and no
close of the job, is derived before the caller reported that the cause has been written to the job store.
"""

import math
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Iterable, Mapping, Optional, Sequence

from nvflare.apis.client import Client
from nvflare.apis.job_def import Job, JobMetaKey, RunStatus, is_terminal_job_status
from nvflare.apis.job_launcher_spec import JobHandleSpec
from nvflare.apis.job_scheduler_spec import DispatchInfo
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.fuel.utils.log_utils import get_obj_logger
from nvflare.private.fed.server.job_roster import (
    RosterReason,
    check_site_policy,
    clear_suspicion,
    client_dicts,
    lose_site,
    roster_if_stale,
    roster_snapshot,
    suspect_site,
)
from nvflare.private.fed.utils.end_cause import EndReason, ProcessEndCause
from nvflare.private.fed.utils.reported_text import reported_text
from nvflare.security.logging import secure_format_exception, secure_log_traceback

MAX_REASON_LENGTH = 512
MAX_REPORTED_OUTCOME = 64

# Seconds
WATCH_RETRY_MAX = 30.0  # longest pause before the exit of a server job process is watched again
CLOSE_RETRY_CAP = 30.0  # longest pause between two attempts to close a job
ARCHIVE_RETRY_BUDGET = 60.0  # how long a failing close step is repeated before the job is closed without it

# The pause before a close is repeated doubles from one second up to the cap; a close can fail without limit.
_CLOSE_RETRY_DOUBLINGS = math.ceil(math.log2(CLOSE_RETRY_CAP))

# The reason code with which a site reports that it rejected the job as unsafe
CLIENT_REASON_UNSAFE_JOB = "unsafe_job"


class IllegalTransition(Exception):
    """An event was applied to a record that cannot take it: an error of the caller."""


class Phase(str, Enum):
    """Where a job is in its life. Derived from the record, never stored."""

    DEPLOYING = "deploying"
    STARTING = "starting"
    RUNNING = "running"
    ENDING = "ending"
    ARCHIVING = "archiving"
    DONE = "done"


class Adm(Enum):
    """The admission step in flight. A record whose admission is over has none."""

    CLAIM = 0
    DEPLOY = 1
    LAUNCH_SJ = 2
    START_CLIENTS = 3
    COMMIT = 4
    UNWIND = 5


class StopSource(str, Enum):
    """Who may ask for a stop."""

    ADMIN_ABORT = "admin_abort"
    SERVER_SHUTDOWN = "server_shutdown"
    CC_SHUTDOWN = "cc_shutdown"


class CauseSource(str, Enum):
    ADMIN_ABORT = "admin_abort"
    SERVER_SHUTDOWN = "server_shutdown"
    CC_SHUTDOWN = "cc_shutdown"
    START_FAILURE = "start_failure"
    SJ_VERSION = "sj_version"
    SJ_REPORT = "sj_report"
    SJ_EXIT = "sj_exit"
    BOOT = "boot"  # a job that a server parent found at its start with no usable end cause


# The causes that the server parent creates itself
STOP_SOURCES = frozenset(
    {
        CauseSource.ADMIN_ABORT,
        CauseSource.SERVER_SHUTDOWN,
        CauseSource.CC_SHUTDOWN,
        CauseSource.START_FAILURE,
        CauseSource.SJ_VERSION,
    }
)


def _is_real_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class EndCause:
    """Why a job ends. Its status is the final status of the job."""

    status: RunStatus
    reason: str
    source: CauseSource
    time: float = field(default_factory=time.time)  # epoch seconds

    def __post_init__(self):
        object.__setattr__(self, "reason", str(self.reason or "")[:MAX_REASON_LENGTH])

    def to_meta(self) -> dict:
        """Returns the job meta update that stores this cause."""
        return {
            JobMetaKey.END_CAUSE.value: {
                "status": self.status.value,
                "reason": self.reason,
                "source": self.source.value,
                "time": self.time,
            }
        }

    @staticmethod
    def from_meta(job_meta: Mapping) -> Optional["EndCause"]:
        """Returns the cause stored in a job meta; None when there is none or it cannot be used."""
        stored = job_meta.get(JobMetaKey.END_CAUSE.value)
        if not isinstance(stored, dict):
            return None
        try:
            status = RunStatus(stored.get("status"))
            source = CauseSource(stored.get("source"))
        except ValueError:
            return None
        reason, when = stored.get("reason"), stored.get("time")
        if not is_terminal_job_status(status) or not isinstance(reason, str) or not _is_real_number(when):
            return None
        return EndCause(status, reason, source, when)


class SiteState(Enum):
    """How far the admission of a job got with a site."""

    RESERVED = 1  # scheduled; nothing sent yet, or the deploy step did not finish
    DEPLOYED = 2  # app deployed, no job process: not asked to start the job, or it refused the start request
    DEPLOY_FAILED = 3  # deploy error, no deploy reply, or not registered at deploy time
    START_SENT = 4  # the start request is being sent, or was sent and got no reply: a job process may exist
    STARTED = 5  # the site acknowledged the job: OK reply to the start request, or a heartbeat that lists it
    ENDED = 6  # the site sent its final report: its job process is gone and will not be replaced


_JOB_PROCESS_MAY_EXIST = (SiteState.START_SENT, SiteState.STARTED)
_NEVER_STARTED = (SiteState.RESERVED, SiteState.DEPLOYED, SiteState.DEPLOY_FAILED)


@dataclass
class Site:
    name: str
    dispatch: DispatchInfo
    state: SiteState = SiteState.RESERVED
    detail: str = ""  # failure text, or the outcome the site reported
    reservation_open: bool = True  # until a cancel was asked for or the site accepted the start request
    stop_issued: bool = False
    # Liveness. "suspect" and "lost" are written by the job_roster helpers only.
    client: Optional[dict] = None  # the client dict of a participant; None for a site that takes no part in the job
    suspect: str = ""  # RosterReason of the standing suspicion
    lost: str = ""  # RosterReason of the final loss
    # The session token that the participant held when the job was deployed to it. Kept in memory only.
    deploy_token: str = field(default="", repr=False)


@dataclass(frozen=True)
class SJReport:
    status: RunStatus
    reason: str
    time: float  # epoch seconds


@dataclass(frozen=True)
class SJExit:
    code: Optional[int]  # None when the exit code could not be read
    time: float  # epoch seconds
    presumed: bool = False  # the process was killed and its exit was not seen within the confirmation time

    def to_meta(self, post_run_error: Optional[str]) -> dict:
        """Returns the value stored in the job meta for this exit."""
        return {"code": self.code, "time": self.time, "presumed": self.presumed, "post_run_error": post_run_error}


@dataclass
class SJProc:
    """The server job process of a job. Exists once a launcher handle is known."""

    handle: JobHandleSpec
    generation: str = ""  # resource-statistics launch generation
    exit: Optional[SJExit] = None
    post_run_error: Optional[str] = None
    # clock readings
    kill_at: Optional[float] = None  # once set it is only ever lowered
    presume_at: Optional[float] = None  # set when the kill was issued
    watch_retry_at: Optional[float] = None  # set when the watcher could not be started
    stop_issued: bool = False
    cleanup_issued: bool = False
    watched: bool = False  # a watcher was asked for


class ArchiveState(str, Enum):
    NONE = "none"
    STORED = "stored"  # the workspace is in the job store; its sources may still be on disk
    DONE = "done"
    SKIPPED = "skipped"
    FAILED = "failed"


class CloseStage:
    """The steps of closing a job, as reported with a failed close."""

    PREPARE = "prepare"
    STATS = "stats"
    ARCHIVE = "archive"
    CLEANUP = "cleanup"
    PUBLISH = "publish"


@dataclass
class Close:
    """The closing of a job: resource statistics, workspace archive and the write of the final status."""

    since: float  # clock reading; jobs are closed in this order
    running: bool = False  # the close worker is working on this job
    stats_done: bool = False
    archive: ArchiveState = ArchiveState.NONE
    skip_cleanup: bool = False  # removing the archived sources kept failing
    given_up: str = ""  # the CloseStage that kept failing for the retry budget and is no longer repeated
    error: str = ""  # the last failure of that stage
    failures: int = 0
    first_failure_at: Optional[float] = None
    retry_at: Optional[float] = None  # earliest clock reading of the next attempt after a failed one


def _invariant(holds: bool, text: str) -> None:
    if not holds:
        raise AssertionError(text)


@dataclass
class JobRecord:
    job: Job
    sites: dict[str, Site]  # every scheduled client site, by name
    stored_status: RunStatus = RunStatus.SUBMITTED  # what this server parent last wrote, or found at its start
    admission: Optional[Adm] = Adm.CLAIM
    roster_version: int = 0  # advanced by the job_roster helpers
    stats: bool = False  # resource statistics are collected for this job
    end_cause: Optional[EndCause] = None
    end_mono: Optional[float] = None  # clock reading at which the cause was set
    grace_deadline: Optional[float] = None  # until then the sites of a completed job may end by themselves
    cause_persist: Optional[bool] = None  # None: write not finished; True: stored; False: the write failed
    stop_requested: bool = False  # a stop request reached this record, as its cause or after it
    hello_seen: bool = False  # the first request of the server job process was answered
    sj: Optional[SJProc] = None
    sj_report: Optional[SJReport] = None  # kept on the record: it can arrive before the handle is known
    close: Optional[Close] = None
    published: bool = False  # the final status is in the job store
    retire_at: Optional[float] = None
    boot: bool = False  # taken over from an earlier server parent process, to be closed only

    @classmethod
    def at_boot(cls, job: Job, stored_status: RunStatus, cause: EndCause, archive: ArchiveState, now: float):
        """Returns the record of a job that an earlier server parent left with a stored end cause.

        Such a job has no site and no server job process here: it is closed and published, nothing else.

        Args:
            job: the stored job
            stored_status: its stored status
            cause: its stored end cause
            archive: how far its archive got
            now: reading of the registry clock
        """
        return cls(
            job=job,
            sites={},
            stored_status=stored_status,
            admission=None,
            end_cause=cause,
            cause_persist=True,
            stop_requested=cause.source in STOP_SOURCES,
            close=Close(since=now, archive=archive),
            boot=True,
        )

    @property
    def job_id(self) -> str:
        return self.job.job_id

    @property
    def phase(self) -> Phase:
        if self.published:
            return Phase.DONE
        if self.close is not None:
            return Phase.ARCHIVING
        if self.end_cause is not None:
            return Phase.ENDING
        if self.admission in (Adm.CLAIM, Adm.DEPLOY):
            return Phase.DEPLOYING
        if self.admission is not None:
            return Phase.STARTING
        return Phase.RUNNING

    @property
    def sj_live(self) -> bool:
        return self.sj is not None and self.sj.exit is None

    @property
    def started(self) -> bool:
        """Whether the job was announced as started and its final status is not stored yet."""
        return self.stored_status == RunStatus.RUNNING and not self.boot

    @property
    def accepts_site_events(self) -> bool:
        return self.end_cause is None and self.admission not in (Adm.CLAIM, Adm.DEPLOY)

    def sj_tracked(self) -> bool:
        """Whether this server parent launched, or is launching, the job's server job process and expects it to run."""
        if self.boot or self.close is not None:
            return False
        if self.sj is not None:
            return self.sj.exit is None
        return self.admission is Adm.LAUNCH_SJ

    def protects(self, site: str, now: float) -> bool:
        """Whether the job process of the site is to be left running."""
        entry = self.sites.get(site)
        if entry is None or entry.state not in _JOB_PROCESS_MAY_EXIST or entry.lost:
            return False
        if self.end_cause is None:
            return True
        return self.end_cause.status == RunStatus.FINISHED_COMPLETED and now < self.grace_deadline

    def awaits_final(self, site: str) -> bool:
        """Whether the final report of the site, which carries its resource report, can still arrive."""
        entry = self.sites[site]
        return (
            entry.state in _JOB_PROCESS_MAY_EXIST
            and not entry.suspect
            and entry.lost in ("", RosterReason.CJ_ENDED, RosterReason.UNSAFE_JOB)
        )

    def check(self) -> None:
        """Raises AssertionError when the record is in a state that no sequence of events can lead to."""
        cause = self.end_cause
        _invariant(self.admission is not Adm.UNWIND or cause is not None, "unwinding without an end cause")
        if self.close is not None:
            _invariant(cause is not None and self.cause_persist is not None, "closing before the end cause is settled")
            _invariant(self.admission is None, "closing while admission is in flight")
            _invariant(not self.sj_live, "closing while the server job process is alive")
        _invariant(not self.published or self.close is not None, "published without a close")
        for site in self.sites.values():
            if site.client is None:
                _invariant(site.state in _NEVER_STARTED, f"site {site.name} was started but is no participant")
                _invariant(not site.suspect and not site.lost, f"site {site.name} has liveness but is no participant")
            _invariant(not (site.suspect and site.lost), f"site {site.name} is both suspect and lost")
        completed = cause is not None and cause.status == RunStatus.FINISHED_COMPLETED
        _invariant(self.grace_deadline is None or completed, "client grace without a completed end cause")
        _invariant(self.boot or not completed or self.grace_deadline is not None, "completed without a client grace")
        if self.stored_status == RunStatus.RUNNING or self.boot:
            _invariant(self.admission is None, "admission in flight for a job that is past it")
        if cause is not None and cause.source in STOP_SOURCES:
            _invariant(self.stop_requested, "stop cause without the stop-requested mark")
        if self.admission is Adm.CLAIM:
            _invariant(self.stored_status == RunStatus.SUBMITTED, "claim in flight for a job that is not queued")
            _invariant(self.cause_persist is None, "end cause written while the claim is in flight")
            _invariant(
                self.roster_version == 0 and all(site.client is None for site in self.sites.values()),
                "participants while the claim is in flight",
            )


@dataclass(frozen=True)
class RecordView:
    """What a reader gets of a record: a copy taken under the registry lock."""

    job_id: str
    phase: Phase
    stored_status: RunStatus
    admission: Optional[Adm]
    end_cause: Optional[EndCause]
    cause_persist: Optional[bool]
    stop_requested: bool
    started: bool
    boot: bool
    stats: bool
    sj_live: bool
    sj_exit: Optional[SJExit]
    sj_post_run_error: Optional[str]
    sj_report: Optional[SJReport]
    generation: str
    has_workspace: bool  # there is, or was, a run folder to archive
    archive: ArchiveState
    stats_done: bool
    skip_cleanup: bool
    close_given_up: str  # the CloseStage that kept failing and is no longer repeated; empty when none is
    close_error: str  # the last failure of that stage
    published: bool
    participants: frozenset  # names of the sites that take part in the job
    accepts_site_events: bool
    job_clients: list  # the client dicts of the participants
    unstarted_sites: frozenset  # names of the sites that never got a job process
    # participant name to the session token that it held when the job was deployed to it
    deploy_tokens: Mapping[str, str] = field(repr=False)


def _view(s: JobRecord) -> RecordView:
    sj, close = s.sj, s.close
    return RecordView(
        job_id=s.job_id,
        phase=s.phase,
        stored_status=s.stored_status,
        admission=s.admission,
        end_cause=s.end_cause,
        cause_persist=s.cause_persist,
        stop_requested=s.stop_requested,
        started=s.started,
        boot=s.boot,
        stats=s.stats,
        sj_live=s.sj_live,
        sj_exit=sj.exit if sj else None,
        sj_post_run_error=sj.post_run_error if sj else None,
        sj_report=s.sj_report,
        generation=sj.generation if sj else "",
        has_workspace=sj is not None or s.boot,
        archive=close.archive if close else ArchiveState.NONE,
        stats_done=close.stats_done if close else False,
        skip_cleanup=close.skip_cleanup if close else False,
        close_given_up=close.given_up if close else "",
        close_error=close.error if close else "",
        published=s.published,
        participants=frozenset(site.name for site in s.sites.values() if site.client is not None),
        accepts_site_events=s.accepts_site_events,
        job_clients=client_dicts(s),
        unstarted_sites=frozenset(site.name for site in s.sites.values() if site.state in _NEVER_STARTED),
        deploy_tokens={site.name: site.deploy_token for site in s.sites.values() if site.deploy_token},
    )


# Events. The admission events are legal only in the admission step that produces them.


@dataclass(frozen=True)
class Stop:
    cause: EndCause


@dataclass(frozen=True)
class Claimed:
    ok: bool  # the stored status went from SUBMITTED to DISPATCHED


@dataclass(frozen=True)
class Deployed:
    ok: frozenset  # names of the sites that deployed the app
    failed: Mapping[str, str]  # site name to error text
    clients: Sequence[Client]  # the registered clients among the sites in "ok"


@dataclass(frozen=True)
class SJHandlePublished:
    """The launcher made the handle known while its launch call is still in flight."""

    handle: JobHandleSpec


@dataclass(frozen=True)
class SJLaunched:
    handle: JobHandleSpec
    generation: str
    exit_code: Optional[int]  # not None: the process had already ended when the launch call returned
    stats: bool


@dataclass(frozen=True)
class ClientsStarted:
    ok: frozenset
    failed: Mapping[str, str]  # sites that answered the start request with an error
    no_reply: frozenset


@dataclass(frozen=True)
class Started:
    committed: bool  # the stored status went from DISPATCHED to RUNNING


@dataclass(frozen=True)
class StepFailed:
    reason: str


@dataclass(frozen=True)
class Unwound:
    pass


@dataclass(frozen=True)
class SJHello:
    """The first kind of request of a server job process: it asks for the participants of its job."""

    has_version: bool
    version_error: Optional[str]  # why the version of the process does not fit; None when it does


@dataclass(frozen=True)
class SJReported:
    status: RunStatus
    reason: str


@dataclass(frozen=True)
class SJProbe:
    roster_version: Optional[int]  # the roster version the server job process holds; None when it did not say


@dataclass(frozen=True)
class SJExited:
    code: Optional[int]


@dataclass(frozen=True)
class WatchFailed:
    pass


@dataclass(frozen=True)
class ClientReport:
    """A site reports that its job process ended its run and will not be replaced."""

    site: str
    reason: str
    detail: str
    final: bool  # the process is gone: this is the last message of the site for this job


@dataclass(frozen=True)
class SiteHeartbeat:
    site: str
    lists_job: bool


@dataclass(frozen=True)
class SiteSuspected:
    site: str
    reason: str


@dataclass(frozen=True)
class SiteLost:
    site: str
    reason: str


@dataclass(frozen=True)
class CausePersisted:
    ok: bool


@dataclass(frozen=True)
class CloseProgress:
    stats_done: bool = False
    archive: Optional[ArchiveState] = None


@dataclass(frozen=True)
class CloseFailed:
    stage: str
    error: str


@dataclass(frozen=True)
class Published:
    ok: bool  # False: the stored status was no longer DISPATCHED or RUNNING. The job counts as published all the same.


@dataclass(frozen=True)
class Tick:
    pass


_ADMISSION_EVENTS = (Claimed, Deployed, SJHandlePublished, SJLaunched, ClientsStarted, Started, StepFailed, Unwound)
_SJ_REQUESTS = (SJHello, SJReported, SJProbe)
_SITE_EVENTS = (ClientReport, SiteHeartbeat, SiteSuspected, SiteLost)

# Replies


class _NotTracked:
    def __repr__(self):
        return "NOT_TRACKED"


NOT_TRACKED = _NotTracked()  # reply to a Stop for a job without record


class StopKind(str, Enum):
    NO_SUCH_JOB = "no_such_job"
    ABORTED_BEFORE_START = "aborted_before_start"  # a queued job went straight to its final status
    STOP_ACCEPTED = "stop_accepted"  # the stop is the end cause of the job
    ALREADY_ENDING = "already_ending"  # the job has another end cause; its final status is not stored yet
    ALREADY_FINISHED = "already_finished"


@dataclass(frozen=True)
class StopReply:
    kind: StopKind
    verdict: RunStatus


@dataclass(frozen=True)
class StopResult:
    kind: StopKind
    stored_status: Optional[str]  # after the call; None when there is no such job
    verdict: Optional[str]  # the status the job has or will get; None when there is no such job


@dataclass(frozen=True)
class Deploy:
    pass


@dataclass(frozen=True)
class LaunchSJ:
    cancel: tuple  # sites whose reservation is to be cancelled


@dataclass(frozen=True)
class StartClients:
    sites: tuple


@dataclass(frozen=True)
class Commit:
    disable: tuple  # sites to take out of the resource statistics
    cancel: tuple


@dataclass(frozen=True)
class UnwindPlan:
    cancel: tuple
    remove_run_dir: bool  # no server job process was launched, so nothing will archive the run folder


@dataclass(frozen=True)
class Unwind:
    plan: UnwindPlan


@dataclass(frozen=True)
class Done:
    pass


@dataclass(frozen=True)
class Drop:
    """The claim failed: the record is gone."""

    stop: Optional[EndCause] = None  # the stop request that reached the record: the job still has to be stopped


@dataclass(frozen=True)
class SJAnswer:
    tracked: bool
    stop: Optional[str] = None  # EndReason.STOP_REQUESTED or EndReason.NOT_TRACKED when the process must stop
    detail: str = ""
    clients: Optional[list] = None
    roster: Optional[dict] = None
    reject: Optional[str] = None  # why the process is refused


_SJ_NOT_TRACKED = SJAnswer(
    tracked=False, stop=EndReason.NOT_TRACKED, detail="the server does not track a server job process for this job"
)

# Effects, for the thread that applied the event to carry out with no lock held


@dataclass(frozen=True)
class PersistCause:
    """Write the cause to the job store, then apply CausePersisted."""

    cause: EndCause


@dataclass(frozen=True)
class PersistSJExit:
    value: dict  # for JobMetaKey.SJ_EXIT


@dataclass(frozen=True)
class StartWatcher:
    handle: JobHandleSpec


@dataclass(frozen=True)
class StopSJ:
    reason: str


@dataclass(frozen=True)
class StopClients:
    sites: tuple
    reason: str


@dataclass(frozen=True)
class TerminateSJ:
    handle: JobHandleSpec
    why: str


TERMINATE_AT_KILL_DEADLINE = "kill deadline"
TERMINATE_FOR_CLEANUP = "cleanup"


@dataclass(frozen=True)
class Outcome:
    reply: object = None
    effects: tuple = ()


class Resolved(Enum):
    """How a wait for the write of an end cause ended."""

    STORED = 1
    FAILED = 2
    TIMEOUT = 3
    GONE = 4  # there is no record of the job


@dataclass(frozen=True)
class LifecycleConfig:
    """Seconds."""

    client_end_grace: float = 60.0  # what the sites of a completed job get to end by themselves
    sj_stop_timeout: float = 30.0  # from a stop request until the server job process is killed
    sj_end_timeout: float = 300.0  # from the report of the server job process until it is killed
    sj_exit_confirm: float = 30.0  # from the kill until the exit is presumed


def classify_sj_exit(code: Optional[int]) -> tuple[RunStatus, str]:
    """Returns the (status, reason) of a job whose server job process ended without reporting an outcome."""
    if code is None:
        return RunStatus.FINISHED_ABNORMAL, "server job process was lost"
    if code == 0:
        return RunStatus.FINISHED_ABNORMAL, "server job exited without reporting its outcome"
    if code == ProcessExitCode.INFRASTRUCTURE_ERROR:
        return RunStatus.FINISHED_ABNORMAL, "server job infrastructure was lost"
    return RunStatus.FINISHED_EXECUTION_EXCEPTION, f"server job exited with code {code} without reporting its outcome"


def invalid_outcome_reason(outcome) -> str:
    """Returns the reason of a job whose server job process reported an outcome that is not one of the known ones."""
    text = reported_text(outcome, MAX_REPORTED_OUTCOME)
    return f"invalid outcome '{text}' reported" if text else "invalid outcome reported"


class BootKind(Enum):
    ABANDON = 1  # publish FINISHED:ABANDONED; the run folder is kept with the job credential
    # publish the stored end cause; the run folder is kept, without the job credential only when the stored
    # server job exit was observed (no server job process can still need it)
    PUBLISH = 2
    RESUME = 3  # close the job from where the earlier server parent got to, then publish the stored end cause


@dataclass(frozen=True)
class BootAction:
    kind: BootKind
    cause: Optional[EndCause] = None  # the stored end cause; None for ABANDON
    archive: Optional[ArchiveState] = None  # RESUME: where the close starts. PUBLISH: the state to store, if any
    detail: str = ""  # stored with "archive" for PUBLISH


EXIT_NOT_OBSERVED = "server restarted before the server job exit was observed"


def _stored_archive_state(job_meta: Mapping) -> Optional[ArchiveState]:
    stored = job_meta.get(JobMetaKey.ARCHIVE.value)
    if not isinstance(stored, dict):
        return None
    try:
        return ArchiveState(stored.get("state"))
    except ValueError:
        return None


def sj_exit_was_observed(job_meta: Mapping) -> bool:
    """Whether the meta of a job holds an exit of its server job process that a server parent saw."""
    stored = job_meta.get(JobMetaKey.SJ_EXIT.value)
    return isinstance(stored, dict) and stored.get("presumed") is False


def boot_action(job_meta: Mapping) -> BootAction:
    """Decides what a starting server parent does with a job that is stored as dispatched or running.

    The job is abandoned unless its meta holds the archive state that every claim of a job writes, and an end
    cause: only then did a server parent of this kind own the job and decide its outcome. The workspace is
    archived only when it is certain that the server job process is gone.
    """
    archive = _stored_archive_state(job_meta)
    cause = EndCause.from_meta(job_meta)
    if archive is None or cause is None:
        return BootAction(BootKind.ABANDON)
    if archive in (ArchiveState.STORED, ArchiveState.DONE):
        return BootAction(BootKind.RESUME, cause, ArchiveState.STORED)
    if archive in (ArchiveState.SKIPPED, ArchiveState.FAILED):
        return BootAction(BootKind.PUBLISH, cause)
    if sj_exit_was_observed(job_meta):
        return BootAction(BootKind.RESUME, cause, ArchiveState.NONE)
    return BootAction(BootKind.PUBLISH, cause, ArchiveState.SKIPPED, EXIT_NOT_OBSERVED)


_REPORTABLE_STATUSES = frozenset(
    {RunStatus.FINISHED_COMPLETED, RunStatus.FINISHED_ABORTED, RunStatus.FINISHED_EXECUTION_EXCEPTION}
)
_NEVER = float("-inf")


def _participants(s: JobRecord) -> list[Site]:
    return [site for site in s.sites.values() if site.client is not None]


def _not_started(s: JobRecord) -> list[Site]:
    """The participants without a job process: not asked to start the job, or the start request was refused."""
    return [site for site in _participants(s) if site.state is SiteState.DEPLOYED]


def _names(sites: Iterable[Site]) -> tuple:
    return tuple(sorted(site.name for site in sites))


def _kill_no_later_than(sj: SJProc, when: float) -> None:
    sj.kill_at = when if sj.kill_at is None else min(sj.kill_at, when)


def _close_reservations(sites: Iterable[Site]) -> tuple:
    """Marks the open reservations of the sites as closed and returns their names: they are to be cancelled."""
    names = []
    for site in sites:
        if site.reservation_open:
            site.reservation_open = False
            names.append(site.name)
    return tuple(sorted(names))


def _unwind(s: JobRecord) -> Unwind:
    s.admission = Adm.UNWIND
    return Unwind(UnwindPlan(cancel=_close_reservations(s.sites.values()), remove_run_dir=s.sj is None))


def _require_admission(s: JobRecord, event, *legal: Adm) -> None:
    if s.admission not in legal:
        raise IllegalTransition(f"job {s.job_id}: {type(event).__name__} is illegal in admission step {s.admission}")


def _closing(s: JobRecord, event) -> Close:
    if s.close is None or s.published:
        raise IllegalTransition(f"job {s.job_id}: {type(event).__name__} is illegal in phase {s.phase.value}")
    return s.close


def _live_participant(s: JobRecord, name: str) -> Optional[Site]:
    if not s.accepts_site_events:
        return None
    site = s.sites.get(name)
    return site if site is not None and site.client is not None else None


def _sj_answer(s: JobRecord, **content) -> SJAnswer:
    if s.stop_requested and s.cause_persist is not None:
        return SJAnswer(tracked=True, stop=EndReason.STOP_REQUESTED, detail=s.end_cause.reason, **content)
    return SJAnswer(tracked=True, **content)


def _can_close(s: JobRecord) -> bool:
    return (
        s.end_cause is not None
        and s.cause_persist is not None
        and s.admission is None
        and not s.sj_live
        and s.close is None
    )


def _awaits_client_reports(s: JobRecord) -> bool:
    return (
        s.end_cause.status == RunStatus.FINISHED_COMPLETED and s.stats and any(s.awaits_final(name) for name in s.sites)
    )


def _deadlines(s: JobRecord) -> list[float]:
    """Returns the clock readings at which the record has to be looked at again without an event."""
    deadlines = []
    sj = s.sj
    if s.sj_live:
        if sj.presume_at is not None:
            deadlines.append(sj.presume_at)
        elif sj.kill_at is not None:
            deadlines.append(sj.kill_at)
        if not sj.watched and sj.watch_retry_at is not None:
            deadlines.append(sj.watch_retry_at)
    if _can_close(s) and _awaits_client_reports(s):
        deadlines.append(s.grace_deadline)
    if s.retire_at is not None:
        deadlines.append(s.retire_at)
    return deadlines


def _reply_without_record(event):
    if isinstance(event, Stop):
        return NOT_TRACKED
    if isinstance(event, _SJ_REQUESTS):
        return _SJ_NOT_TRACKED
    if isinstance(event, _SITE_EVENTS):
        return False
    if isinstance(event, _ADMISSION_EVENTS):
        raise IllegalTransition(f"{type(event).__name__} for a job without record")
    return None


class JobRegistry:
    def __init__(
        self,
        cfg: LifecycleConfig,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ):
        """The records of the jobs that this server parent process owns.

        Args:
            cfg: the grace periods and kill deadlines
            clock: monotonic time source of every deadline
            wall: time source of the times that are stored with a job
        """
        self._cfg = cfg
        self._clock = clock
        self._wall = wall
        self._logger = get_obj_logger(self)

        # Guards the records, every record and the flag. Notified by every apply. Nothing is called while it is held.
        self._cond = threading.Condition()
        self._records: dict[str, JobRecord] = {}
        self._accepting = True
        self._ticked: dict[str, float] = {}  # job id to the clock reading at which due() last handed the job out

        self._steps = {
            Stop: self._stop,
            Claimed: self._claimed,
            Deployed: self._deployed,
            SJHandlePublished: self._sj_handle_published,
            SJLaunched: self._sj_launched,
            ClientsStarted: self._clients_started,
            Started: self._started,
            StepFailed: self._step_failed,
            Unwound: self._unwound,
            SJHello: self._sj_hello,
            SJReported: self._sj_reported,
            SJProbe: self._sj_probe,
            SJExited: self._sj_exited,
            WatchFailed: self._watch_failed,
            ClientReport: self._client_report,
            SiteHeartbeat: self._site_heartbeat,
            SiteSuspected: self._site_suspected,
            SiteLost: self._site_lost,
            CausePersisted: self._cause_persisted,
            CloseProgress: self._close_progress,
            CloseFailed: self._close_failed,
            Published: self._published,
            Tick: self._tick,
        }

    def begin_claim(self, record: JobRecord) -> bool:
        """Starts to track a job that admission is about to claim in the job store.

        Returns: False when admission is closed or the job is already tracked: the job is not to be claimed
        """
        with self._cond:
            if not self._accepting or record.job_id in self._records:
                return False
            self._records[record.job_id] = record
            self._cond.notify_all()
            return True

    def insert_boot(self, record: JobRecord) -> bool:
        """Starts to track a job that an earlier server parent left to be closed (see JobRecord.at_boot).

        Returns: False when the job is already tracked
        """
        with self._cond:
            if record.job_id in self._records:
                return False
            self._records[record.job_id] = record
            self._cond.notify_all()
            return True

    def apply(self, job_id: str, event) -> Outcome:
        """Applies an event to the record of a job.

        Returns: the reply to the event and the effects that the caller carries out, in order, once it holds
            no lock. A job without record gives the reply of an event that does not apply, and no effect.

        Raises:
            IllegalTransition: an admission or close event that the record cannot take, or an admission event
                for a job without record. Nothing is changed.
        """
        step = self._steps[type(event)]
        with self._cond:
            s = self._records.get(job_id)
            if s is None:
                return Outcome(reply=_reply_without_record(event))
            now = self._clock()
            effects = []
            reply = step(s, event, now, effects)
            if job_id in self._records:
                self._settle_guarded(s, now, effects)
            self._cond.notify_all()
            return Outcome(reply, tuple(effects))

    def due(self) -> list[str]:
        """Returns the jobs that have a deadline that passed since they were last returned. Does not wait."""
        with self._cond:
            return self._due()

    def next_deadline(self) -> Optional[float]:
        """Returns the earliest deadline that due() has not covered yet; None when there is none. Does not wait."""
        with self._cond:
            return self._next_deadline()

    def wait_due(self) -> list[str]:
        """Waits until a deadline has passed and returns the jobs to apply a Tick to."""
        with self._cond:
            while True:
                job_ids = self._due()
                if job_ids:
                    return job_ids
                self._wait_until(self._next_deadline())

    def closable(self) -> Optional[str]:
        """Returns the job to close next and marks it as being closed; None when there is none. Does not wait."""
        with self._cond:
            return self._closable()

    def next_to_close(self) -> str:
        """Waits for a job to close and returns it, marked as being closed."""
        with self._cond:
            while True:
                job_id = self._closable()
                if job_id is not None:
                    return job_id
                retries = [s.close.retry_at for s in self._waiting_to_close() if s.close.retry_at is not None]
                self._wait_until(min(retries, default=None))

    def wait_cause_resolved(self, job_id: str, timeout: float) -> Resolved:
        """Waits until the write of the job's end cause has finished, at most for the timeout (seconds)."""
        with self._cond:
            give_up_at = self._clock() + timeout
            while True:
                s = self._records.get(job_id)
                if s is None:
                    return Resolved.GONE
                if s.cause_persist is not None:
                    return Resolved.STORED if s.cause_persist else Resolved.FAILED
                if self._clock() >= give_up_at:
                    return Resolved.TIMEOUT
                self._wait_until(give_up_at)

    def close_admission(self) -> list[str]:
        """Refuses every later claim, for good. Returns the jobs whose final status is not stored yet."""
        with self._cond:
            self._accepting = False
            return [job_id for job_id, s in self._records.items() if not s.published]

    def accepts_claims(self) -> bool:
        """Whether a job can still be claimed: False for good once admission was closed."""
        with self._cond:
            return self._accepting

    def blocking_shutdown(self) -> list[str]:
        """Returns the jobs that a shutdown has to wait for: not published and not stopped by request."""
        with self._cond:
            return [job_id for job_id, s in self._records.items() if not s.published and not s.stop_requested]

    def abort_jobs(self, site: str, job_ids: Iterable[str]) -> list[str]:
        """Returns those of the jobs that the site runs and has to stop."""
        with self._cond:
            now = self._clock()
            return sorted(j for j in job_ids if not (j in self._records and self._records[j].protects(site, now)))

    def has(self, job_id: str) -> bool:
        with self._cond:
            return job_id in self._records

    def view(self, job_id: str) -> Optional[RecordView]:
        with self._cond:
            s = self._records.get(job_id)
            return _view(s) if s is not None else None

    def views(self) -> list[RecordView]:
        with self._cond:
            return [_view(s) for s in self._records.values()]

    def check(self, job_id: str) -> None:
        """Raises AssertionError when the record of the job is inconsistent. For tests."""
        with self._cond:
            s = self._records.get(job_id)
            if s is not None:
                s.check()

    # Everything below runs with the lock held.

    def _wait_until(self, deadline: Optional[float]) -> None:
        self._cond.wait(None if deadline is None else max(0.0, deadline - self._clock()))

    def _due(self) -> list[str]:
        now = self._clock()
        job_ids = []
        for job_id, s in self._records.items():
            last = self._ticked.get(job_id, _NEVER)
            if any(last < deadline <= now for deadline in _deadlines(s)):
                # Every rule of the record is evaluated with this reading, so it covers all deadlines up to it.
                self._ticked[job_id] = now
                job_ids.append(job_id)
        return job_ids

    def _next_deadline(self) -> Optional[float]:
        pending = [
            deadline
            for job_id, s in self._records.items()
            for deadline in _deadlines(s)
            if deadline > self._ticked.get(job_id, _NEVER)
        ]
        return min(pending, default=None)

    def _waiting_to_close(self) -> list[JobRecord]:
        return [s for s in self._records.values() if s.close is not None and not s.close.running and not s.published]

    def _closable(self) -> Optional[str]:
        now = self._clock()
        ready = [s for s in self._waiting_to_close() if s.close.retry_at is None or s.close.retry_at <= now]
        if not ready:
            return None
        s = min(ready, key=lambda record: record.close.since)
        s.close.running = True
        return s.job_id

    def _remove(self, s: JobRecord) -> None:
        del self._records[s.job_id]
        self._ticked.pop(s.job_id, None)

    def _set_cause(self, s: JobRecord, cause: EndCause, now: float, effects: list) -> bool:
        if s.end_cause is not None:
            return False
        s.end_cause = cause
        s.end_mono = now
        s.cause_persist = None
        if cause.status == RunStatus.FINISHED_COMPLETED:
            s.grace_deadline = now + self._cfg.client_end_grace
        if cause.source in STOP_SOURCES:
            s.stop_requested = True
        if s.admission is not Adm.CLAIM:
            # Nothing is written for a job whose claim has not succeeded.
            effects.append(PersistCause(cause))
        return True

    def _fail_start(self, s: JobRecord, reason: str, now: float, effects: list) -> Unwind:
        cause = EndCause(RunStatus.FAILED_TO_RUN, reason, CauseSource.START_FAILURE, self._wall())
        self._set_cause(s, cause, now, effects)
        return _unwind(s)

    def _record_sj_exit(self, s: JobRecord, code: Optional[int], now: float, effects: list) -> None:
        sj = s.sj
        sj.exit = SJExit(code, self._wall())
        cause = s.end_cause
        if cause is None:
            status, reason = classify_sj_exit(code)
            self._set_cause(s, EndCause(status, reason, CauseSource.SJ_EXIT, self._wall()), now, effects)
        elif (
            cause.source is CauseSource.SJ_REPORT
            and cause.status == RunStatus.FINISHED_COMPLETED
            and code not in (0, None)
        ):
            if sj.presume_at is not None:
                # The exit code of a process that this server killed says nothing about the run.
                sj.post_run_error = "terminated by the server after reporting completed"
            else:
                sj.post_run_error = f"exit code {code} after reporting completed"
        effects.append(PersistSJExit(sj.exit.to_meta(sj.post_run_error)))

    # State steps: (record, event, clock reading, effects to extend) -> reply

    def _stop(self, s: JobRecord, event: Stop, now: float, effects: list) -> StopReply:
        if s.published:
            return StopReply(StopKind.ALREADY_FINISHED, s.end_cause.status)
        if self._set_cause(s, event.cause, now, effects):
            return StopReply(StopKind.STOP_ACCEPTED, event.cause.status)
        s.stop_requested = True
        if s.close is None:
            if s.end_cause.source is CauseSource.SJ_REPORT and s.sj_live:
                # The process said that it has ended its run: there is nothing left to wait for.
                _kill_no_later_than(s.sj, now)
            if s.cause_persist is False:
                effects.append(PersistCause(s.end_cause))
        return StopReply(StopKind.ALREADY_ENDING, s.end_cause.status)

    def _claimed(self, s: JobRecord, event: Claimed, now: float, effects: list):
        _require_admission(s, event, Adm.CLAIM)
        if not event.ok:
            self._remove(s)
            # Before the claim nothing but a stop request gives a job an end cause.
            return Drop(s.end_cause)
        s.stored_status = RunStatus.DISPATCHED
        if s.end_cause is not None:
            effects.append(PersistCause(s.end_cause))
            return _unwind(s)
        s.admission = Adm.DEPLOY
        return Deploy()

    def _deployed(self, s: JobRecord, event: Deployed, now: float, effects: list):
        _require_admission(s, event, Adm.DEPLOY)
        registered = {client.name: client for client in event.clients}
        failed = []
        for site in s.sites.values():
            client = registered.get(site.name) if site.name in event.ok else None
            if client is not None:
                site.state = SiteState.DEPLOYED
                site.client = client.to_dict()
                site.deploy_token = client.get_token() or ""
                continue
            site.state = SiteState.DEPLOY_FAILED
            site.detail = event.failed.get(site.name) or (
                "the client is not registered" if site.name in event.ok else "no reply to the deploy request"
            )
            failed.append(site)

        if s.end_cause is not None:
            return _unwind(s)
        violation = check_site_policy(
            [site.name for site in _participants(s)],
            [site.name for site in failed],
            s.job.min_sites,
            s.job.required_sites,
        )
        if violation:
            return self._fail_start(s, violation, now, effects)
        s.admission = Adm.LAUNCH_SJ
        return LaunchSJ(cancel=_close_reservations(failed))

    def _sj_handle_published(self, s: JobRecord, event: SJHandlePublished, now: float, effects: list) -> None:
        _require_admission(s, event, Adm.LAUNCH_SJ)
        if s.sj is None:
            s.sj = SJProc(event.handle)

    def _sj_launched(self, s: JobRecord, event: SJLaunched, now: float, effects: list):
        _require_admission(s, event, Adm.LAUNCH_SJ)
        if s.sj is None:
            s.sj = SJProc(event.handle)
        s.sj.generation = event.generation
        s.stats = event.stats
        if event.exit_code is not None and s.sj.exit is None:
            self._record_sj_exit(s, event.exit_code, now, effects)

        cause = s.end_cause
        if cause is None:
            # A site that the job lost while its server job was launched is not asked to start the job.
            asked = [site for site in _participants(s) if site.state is SiteState.DEPLOYED and not site.lost]
            for site in asked:
                site.state = SiteState.START_SENT
            s.admission = Adm.START_CLIENTS
            return StartClients(sites=tuple(sorted(site.name for site in asked)))
        if cause.status != RunStatus.FINISHED_COMPLETED:
            return _unwind(s)
        # The server job completed while it was being launched: the job is committed without its clients.
        s.admission = Adm.COMMIT
        return Commit(disable=_names(_not_started(s)), cancel=_close_reservations(s.sites.values()))

    def _clients_started(self, s: JobRecord, event: ClientsStarted, now: float, effects: list):
        _require_admission(s, event, Adm.START_CLIENTS)
        participants = _participants(s)
        usable, unusable, unanswered = [], [], []
        for site in participants:
            if site.name in event.ok:
                if site.state is SiteState.START_SENT:
                    site.state = SiteState.STARTED
                site.reservation_open = False
            elif site.name in event.failed:
                site.state = SiteState.DEPLOYED
                site.detail = event.failed[site.name]
                lose_site(s, site, RosterReason.START_FAILED)
            elif site.name in event.no_reply:
                if site.state is SiteState.START_SENT:
                    suspect_site(s, site, RosterReason.START_NO_REPLY)
                unanswered.append(site)
            (usable if site.name in event.ok and not site.lost else unusable).append(site.name)

        cause = s.end_cause
        if cause is not None and cause.status != RunStatus.FINISHED_COMPLETED:
            # A stop that was sent while the start requests were in flight may have reached a site first.
            for site in participants:
                if site.state in _JOB_PROCESS_MAY_EXIST:
                    site.stop_issued = False
            return _unwind(s)
        if cause is None:
            unsafe = sorted(
                (site for site in participants if site.lost == RosterReason.UNSAFE_JOB), key=lambda site: site.name
            )
            if unsafe:
                # A site that rejects the job as unsafe stops it, whatever the site policy tolerates.
                violation = f"site {unsafe[0].name} rejected the job as unsafe: {unsafe[0].detail}"
            else:
                violation = check_site_policy(usable, unusable, s.job.min_sites, s.job.required_sites)
            if violation:
                return self._fail_start(s, violation, now, effects)
        s.admission = Adm.COMMIT
        not_started = _not_started(s)
        return Commit(disable=_names(not_started), cancel=_close_reservations(not_started + unanswered))

    def _started(self, s: JobRecord, event: Started, now: float, effects: list):
        _require_admission(s, event, Adm.COMMIT)
        if not event.committed:
            return self._fail_start(s, "cannot record RUNNING", now, effects)
        s.stored_status = RunStatus.RUNNING
        s.admission = None
        return Done()

    def _step_failed(self, s: JobRecord, event: StepFailed, now: float, effects: list):
        _require_admission(s, event, Adm.DEPLOY, Adm.LAUNCH_SJ, Adm.START_CLIENTS, Adm.COMMIT, Adm.UNWIND)
        if s.admission is Adm.UNWIND:
            s.admission = None
            return Done()
        if s.admission is Adm.LAUNCH_SJ and s.sj_live:
            # The launch call failed after it made a handle known: what it created is killed at once.
            _kill_no_later_than(s.sj, now)
        return self._fail_start(s, event.reason, now, effects)

    def _unwound(self, s: JobRecord, event: Unwound, now: float, effects: list) -> Done:
        _require_admission(s, event, Adm.UNWIND)
        s.admission = None
        return Done()

    def _sj_hello(self, s: JobRecord, event: SJHello, now: float, effects: list) -> SJAnswer:
        if not s.sj_tracked():
            return _SJ_NOT_TRACKED
        # Job code may ask for the participants too, and it sends no version.
        version_is_checked = event.has_version or not s.hello_seen
        s.hello_seen = True
        if version_is_checked and event.version_error is not None:
            cause = EndCause(RunStatus.FAILED_TO_RUN, event.version_error, CauseSource.SJ_VERSION, self._wall())
            self._set_cause(s, cause, now, effects)
            return SJAnswer(tracked=True, reject=event.version_error)
        return _sj_answer(s, clients=client_dicts(s), roster=roster_snapshot(s))

    def _sj_reported(self, s: JobRecord, event: SJReported, now: float, effects: list) -> SJAnswer:
        if not s.sj_tracked():
            return _SJ_NOT_TRACKED
        status, reason = event.status, event.reason
        if status not in _REPORTABLE_STATUSES:
            status, reason = RunStatus.FINISHED_EXECUTION_EXCEPTION, invalid_outcome_reason(event.status)
        if s.sj_report is None:
            s.sj_report = SJReport(status, reason, self._wall())
        cause = EndCause(status, reason, CauseSource.SJ_REPORT, self._wall())
        if not self._set_cause(s, cause, now, effects) and s.cause_persist is False:
            effects.append(PersistCause(s.end_cause))
        return _sj_answer(s)

    def _sj_probe(self, s: JobRecord, event: SJProbe, now: float, effects: list) -> SJAnswer:
        if not s.sj_tracked():
            return _SJ_NOT_TRACKED
        if s.end_cause is None and event.roster_version is not None:
            return _sj_answer(s, roster=roster_if_stale(s, event.roster_version))
        return _sj_answer(s)

    def _sj_exited(self, s: JobRecord, event: SJExited, now: float, effects: list) -> None:
        if s.sj_live:
            self._record_sj_exit(s, event.code, now, effects)

    def _watch_failed(self, s: JobRecord, event: WatchFailed, now: float, effects: list) -> None:
        if s.sj_live:
            s.sj.watched = False
            s.sj.watch_retry_at = now + WATCH_RETRY_MAX

    def _client_report(self, s: JobRecord, event: ClientReport, now: float, effects: list) -> bool:
        site = s.sites.get(event.site)
        if s.close is not None or site is None or site.state not in _JOB_PROCESS_MAY_EXIST:
            return False
        site.detail = event.detail
        if event.final:
            site.state = SiteState.ENDED
        if s.end_cause is not None:
            # The job is ending: a site that goes away now is not a loss.
            return False
        unsafe = event.reason == CLIENT_REASON_UNSAFE_JOB
        return lose_site(s, site, RosterReason.UNSAFE_JOB if unsafe else RosterReason.CJ_ENDED)

    def _site_heartbeat(self, s: JobRecord, event: SiteHeartbeat, now: float, effects: list) -> bool:
        site = _live_participant(s, event.site)
        if site is None:
            return False
        if not event.lists_job:
            # Only a site that acknowledged the job can be suspected for not listing it.
            return site.state is SiteState.STARTED and suspect_site(s, site, RosterReason.JOB_NOT_LISTED)
        if site.lost or site.state not in _JOB_PROCESS_MAY_EXIST:
            return False
        site.state = SiteState.STARTED
        return clear_suspicion(s, site)

    def _site_suspected(self, s: JobRecord, event: SiteSuspected, now: float, effects: list) -> bool:
        site = _live_participant(s, event.site)
        return site is not None and suspect_site(s, site, event.reason)

    def _site_lost(self, s: JobRecord, event: SiteLost, now: float, effects: list) -> bool:
        site = _live_participant(s, event.site)
        return site is not None and lose_site(s, site, event.reason)

    def _cause_persisted(self, s: JobRecord, event: CausePersisted, now: float, effects: list) -> None:
        if s.end_cause is not None and s.admission is not Adm.CLAIM and not s.published:
            s.cause_persist = bool(s.cause_persist or event.ok)

    def _close_progress(self, s: JobRecord, event: CloseProgress, now: float, effects: list) -> None:
        close = _closing(s, event)
        if event.stats_done:
            close.stats_done = True
        if event.archive is not None:
            close.archive = event.archive

    def _close_failed(self, s: JobRecord, event: CloseFailed, now: float, effects: list) -> None:
        close = _closing(s, event)
        close.running = False
        close.failures += 1
        if close.first_failure_at is None:
            close.first_failure_at = now
        close.retry_at = now + min(2.0 ** min(close.failures - 1, _CLOSE_RETRY_DOUBLINGS), CLOSE_RETRY_CAP)
        if now - close.first_failure_at < ARCHIVE_RETRY_BUDGET or event.stage == CloseStage.PUBLISH:
            return
        if event.stage == CloseStage.CLEANUP:
            close.skip_cleanup = True
        elif close.archive is ArchiveState.NONE:
            close.archive = ArchiveState.FAILED
        else:
            return
        close.given_up = event.stage
        close.error = event.error[: ProcessEndCause.MAX_DETAIL]

    def _published(self, s: JobRecord, event: Published, now: float, effects: list) -> None:
        close = _closing(s, event)
        close.running = False
        s.published = True
        s.stored_status = s.end_cause.status
        # A completed job is kept until its sites have had their grace, so that they are not told to stop.
        protected = any(s.protects(name, now) for name in s.sites)
        s.retire_at = s.grace_deadline if protected else now

    def _tick(self, s: JobRecord, event: Tick, now: float, effects: list) -> None:
        pass

    def _settle_guarded(self, s: JobRecord, now: float, effects: list) -> None:
        try:
            self._settle(s, now, effects)
        except Exception as e:
            self._logger.error(f"job {s.job_id}: cannot settle the job record: {secure_format_exception(e)}")
            secure_log_traceback(self._logger)
        if __debug__:
            try:
                s.check()
            except AssertionError as e:
                self._logger.error(f"job {s.job_id}: inconsistent job record: {e}")

    def _settle(self, s: JobRecord, now: float, effects: list) -> None:
        """Derives what follows from the state of the record. Every rule fires at most once per record.

        No rule that sends a message, kills the server job process or starts the close fires before the
        write of the end cause has finished. The order matters: a process that is being killed gets no
        stop message.
        """
        cause, sj = s.end_cause, s.sj
        resolved = cause is not None and s.cause_persist is not None

        if s.sj_live:
            if cause is not None and sj.kill_at is None:
                # A process that reported its outcome ends by itself; one that was told to stop may not.
                reported = cause.source is CauseSource.SJ_REPORT
                sj.kill_at = s.end_mono + (self._cfg.sj_end_timeout if reported else self._cfg.sj_stop_timeout)
            # A launcher that made its handle known keeps waiting on it until its launch call returns.
            if (
                not sj.watched
                and s.admission is not Adm.LAUNCH_SJ
                and (sj.watch_retry_at is None or sj.watch_retry_at <= now)
            ):
                sj.watched = True
                sj.watch_retry_at = None
                effects.append(StartWatcher(sj.handle))
            if resolved and sj.kill_at <= now and sj.presume_at is None:
                sj.presume_at = now + self._cfg.sj_exit_confirm
                effects.append(TerminateSJ(sj.handle, TERMINATE_AT_KILL_DEADLINE))
            if sj.presume_at is not None and sj.presume_at <= now:
                sj.exit = SJExit(None, self._wall(), presumed=True)

        if s.sj_live and resolved and s.stop_requested and sj.presume_at is None and not sj.stop_issued:
            sj.stop_issued = True
            effects.append(StopSJ(cause.reason))

        if resolved and cause.status != RunStatus.FINISHED_COMPLETED:
            running = [
                site for site in s.sites.values() if site.state in _JOB_PROCESS_MAY_EXIST and not site.stop_issued
            ]
            if running:
                for site in running:
                    site.stop_issued = True
                effects.append(StopClients(tuple(sorted(site.name for site in running)), cause.reason))

        if (
            sj is not None
            and sj.exit is not None
            and not sj.exit.presumed
            and s.stop_requested
            and sj.presume_at is None
            and not sj.cleanup_issued
        ):
            # For a launcher, terminate() also releases what the launch created.
            sj.cleanup_issued = True
            effects.append(TerminateSJ(sj.handle, TERMINATE_FOR_CLEANUP))

        if _can_close(s) and (not _awaits_client_reports(s) or now >= s.grace_deadline):
            s.close = Close(since=now)

        if s.published and s.retire_at <= now:
            self._remove(s)
