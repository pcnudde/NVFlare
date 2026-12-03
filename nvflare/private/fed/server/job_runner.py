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

"""Runs the jobs of the server parent process on the job records of ``job_record``.

The ``JobRunner`` owns the registry of job records. Every thread that learns something about a job (an admin
command, a message of the server job process or of a client site, the exit of the server job process, a
deadline) applies one event to the record of the job and then carries out, with no lock held, the effects that
the record returned: the write of the end cause, stop messages, the kill of the server job process.

Three workers do the rest. Job admission (``job_admission``) takes queued jobs to a running server job process.
The finalizer applies the deadlines of the records. The close worker closes one job after the other: resource
statistics, workspace archive, the write of the final status, the job events.

A server parent that starts publishes or takes over, before anything else, the jobs that an earlier server
parent left unfinished in the job store.
"""

import fcntl
import glob
import os
import shutil
import tempfile
import threading
import time
from typing import AbstractSet, Callable, Iterable, Mapping, Optional, Tuple

import nvflare
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_component import FLComponent
from nvflare.apis.fl_constant import (
    AdminCommandNames,
    ConfigVarName,
    FLContextKey,
    ServerCommandKey,
    SiteType,
    SystemComponents,
    SystemConfigs,
)
from nvflare.apis.fl_context import FLContext
from nvflare.apis.job_def import JobMetaKey, RunStatus, is_valid_job_id
from nvflare.apis.job_launcher_spec import JobHandleSpec
from nvflare.apis.shareable import Shareable
from nvflare.apis.storage import StorageException, StorageLockHeld
from nvflare.app_common.utils.tensor_disk_offload_context import server_root_dir_prefix
from nvflare.fuel.f3.cellnet.defs import ReturnCode as CellReturnCode
from nvflare.fuel.utils.archive_source import ArchivePlatformUnsupported
from nvflare.fuel.utils.config_service import ConfigService
from nvflare.private.admin_defs import Message
from nvflare.private.defs import JobProcessReplyKey, RequestHeader, TrainingTopic
from nvflare.private.fed.resource_stats.collector import assemble_participant_summary
from nvflare.private.fed.resource_stats.coordinator import (
    RESOURCE_REPORT_ACCEPTED,
    RESOURCE_REPORT_DUPLICATE,
    RESOURCE_REPORT_NOT_PROVIDED,
    RESOURCE_REPORT_SERVER_ERROR,
    ResourceStatsCoordinator,
)
from nvflare.private.fed.resource_stats.handoff import (
    canonical_json_bytes,
    read_terminal_handoff,
    remove_terminal_handoff,
)
from nvflare.private.fed.resource_stats.message_traffic import retire_job_traffic
from nvflare.private.fed.server.job_admission import JobAdmission, read_exit_code, send_to_sites
from nvflare.private.fed.server.job_archive import archive_meta, archive_workspace, remove_archive_sources
from nvflare.private.fed.server.job_record import (
    ARCHIVE_RETRY_BUDGET,
    CLIENT_REASON_UNSAFE_JOB,
    NOT_TRACKED,
    WATCH_RETRY_MAX,
    ArchiveState,
    BootAction,
    BootKind,
    CausePersisted,
    CauseSource,
    ClientReport,
    CloseFailed,
    CloseProgress,
    CloseStage,
    EndCause,
    JobRecord,
    JobRegistry,
    LifecycleConfig,
    PersistCause,
    PersistSJExit,
    Published,
    RecordView,
    Resolved,
    SiteHeartbeat,
    SiteLost,
    SiteSuspected,
    SJAnswer,
    SJExited,
    SJHello,
    SJProbe,
    SJReported,
    StartWatcher,
    Stop,
    StopClients,
    StopKind,
    StopReply,
    StopResult,
    StopSJ,
    StopSource,
    TerminateSJ,
    Tick,
    WatchFailed,
    boot_action,
    invalid_outcome_reason,
    sj_exit_was_observed,
)
from nvflare.private.fed.server.job_roster import Liveness, RosterReason
from nvflare.private.fed.utils.end_cause import EndOutcome
from nvflare.private.fed.utils.fed_utils import job_process_version_error
from nvflare.private.fed.utils.job_cert_utils import JOB_CERT_VALID_DAYS, remove_job_cert
from nvflare.security.logging import secure_format_exception, secure_log_traceback

# Seconds
CAUSE_PERSIST_PAUSE = 0.5  # between two attempts to write an end cause
CAUSE_RESOLVE_WAIT = 5.0  # how long a stop request waits for the write of an end cause that another thread makes
# A server job process gives one report attempt 5 seconds: the answer has to leave well before that.
REPORT_RESOLVE_WAIT = min(CAUSE_RESOLVE_WAIT, 3.0)
WATCH_RETRY_START = 1.0  # first pause after a failed wait for the exit of a server job process; it doubles
WORKER_ERROR_PAUSE = 0.5  # after a worker failed to wait for its next piece of work

CAUSE_PERSIST_ATTEMPTS = 3

# Held, in the root folder of the server workspace, by the one server process of the workspace
WORKSPACE_LOCK_FILE = "server.lock"

_LEFT_UNFINISHED = (RunStatus.DISPATCHED, RunStatus.RUNNING)

_SITE_EVENTS = (SiteHeartbeat, SiteSuspected, SiteLost, ClientReport)

_STATUS_OF_OUTCOME = {
    EndOutcome.COMPLETED: RunStatus.FINISHED_COMPLETED,
    EndOutcome.ABORTED: RunStatus.FINISHED_ABORTED,
    EndOutcome.EXECUTION_EXCEPTION: RunStatus.FINISHED_EXECUTION_EXCEPTION,
}

_OBSOLETE_APPLICATION_CONF_VARS = (
    # (name, the getter that read the setting, what the server does instead)
    (
        "client_outcome_wait_timeout",
        ConfigService.get_float_var,
        "client reports no longer delay job completion",
    ),
    (
        "strict_start_job_reply_check",
        ConfigService.get_bool_var,
        "min_sites and required sites are always enforced at job start",
    ),
    (
        "sync_client_jobs_require_previous_report",
        ConfigService.get_bool_var,
        "a site that acknowledged a job and no longer lists it is always reported to the job as suspected",
    ),
)


def warn_obsolete_config_vars(logger) -> None:
    """Logs one warning for each obsolete job setting that is still configured."""
    for name, getter, why in _OBSOLETE_APPLICATION_CONF_VARS:
        try:
            configured = getter(name=name, conf=SystemConfigs.APPLICATION_CONF, default=None) is not None
        except ValueError:
            configured = True  # a value that cannot be parsed is ignored as well
        if configured:
            logger.warning(f"'{name}' is obsolete and ignored: {why}")


def _server_config_seconds(name: str, default: float) -> float:
    value = ConfigService.get_float_var(
        name=name, conf=[SystemConfigs.STARTUP_CONF, SystemConfigs.RESOURCES_CONF], default=default
    )
    if value < 0:
        raise ValueError(f"{name} must not be negative, got {value}")
    return value


def _lifecycle_config() -> LifecycleConfig:
    defaults = LifecycleConfig()
    return LifecycleConfig(
        client_end_grace=_server_config_seconds(ConfigVarName.CLIENT_END_GRACE, defaults.client_end_grace),
        sj_stop_timeout=_server_config_seconds(ConfigVarName.SERVER_JOB_STOP_TIMEOUT, defaults.sj_stop_timeout),
        sj_end_timeout=_server_config_seconds(ConfigVarName.SERVER_JOB_END_TIMEOUT, defaults.sj_end_timeout),
        sj_exit_confirm=defaults.sj_exit_confirm,
    )


def sj_reply_content(answer: SJAnswer) -> dict:
    """Returns what a reply to a server job process carries of the answer of the runner.

    That is the stop directive when the process must stop, and the roster of the job when the answer has one.
    """
    content = {}
    if answer.stop is not None:
        content[JobProcessReplyKey.STOP] = answer.stop
        content[JobProcessReplyKey.DETAIL] = answer.detail
    if answer.roster is not None:
        content[ServerCommandKey.ROSTER] = answer.roster
    return content


def _site_change(event) -> Tuple[str, str]:
    """Returns the (liveness, reason) that a site has after an event that changed it."""
    if isinstance(event, SiteSuspected):
        return Liveness.SUSPECT, event.reason
    if isinstance(event, SiteLost):
        return Liveness.LOST, event.reason
    if isinstance(event, SiteHeartbeat):
        return (Liveness.OK, "") if event.lists_job else (Liveness.SUSPECT, RosterReason.JOB_NOT_LISTED)
    unsafe = event.reason == CLIENT_REASON_UNSAFE_JOB
    return Liveness.LOST, RosterReason.UNSAFE_JOB if unsafe else RosterReason.CJ_ENDED


class JobRunner(FLComponent):
    def __init__(
        self,
        workspace_root: str,
        *,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ) -> None:
        """Runs the jobs of the server parent process.

        Args:
            workspace_root: root folder of the server workspace
            clock: monotonic time source of every deadline
            wall: time source of the times that are stored with a job
        """
        super().__init__()
        self.workspace_root = workspace_root
        self.engine = None
        self.scheduler = None
        self.resource_stats = ResourceStatsCoordinator()
        self.job_cert_valid_days = ConfigService.get_int_var(
            name=ConfigVarName.JOB_CERT_VALID_DAYS,
            conf=[SystemConfigs.STARTUP_CONF, SystemConfigs.RESOURCES_CONF],
            default=JOB_CERT_VALID_DAYS,
        )
        if self.job_cert_valid_days <= 0:
            raise ValueError(f"{ConfigVarName.JOB_CERT_VALID_DAYS} must be positive, got {self.job_cert_valid_days}")
        self.registry = JobRegistry(_lifecycle_config(), clock, wall)
        self.admission = JobAdmission(self)
        self._clock = clock
        self._wall = wall
        # The locks of the workspace and of the job store: each is held until it is closed or the process ends.
        self._workspace_lock = None
        self._job_store_lock = None
        # Jobs whose stored status may be DISPATCHED or RUNNING without a record, each with the error of its last
        # failed try (None before the first one). Once the server runs, only the admission thread touches the map.
        self._unreconciled = {}
        # Held by the one caller that reads such a job and, from what it read, starts to track it.
        self._reconcile_lock = threading.Lock()
        self._effects = {
            PersistCause: self._persist_cause,
            PersistSJExit: self._persist_sj_exit,
            StartWatcher: self._start_watcher,
            StopSJ: self._stop_sj,
            StopClients: self._stop_clients,
            TerminateSJ: self._start_terminate,
        }
        warn_obsolete_config_vars(self.logger)

    def handle_event(self, event_type: str, fl_ctx: FLContext):
        if event_type == EventType.SYSTEM_START:
            self.scheduler = fl_ctx.get_engine().get_component(SystemComponents.JOB_SCHEDULER)
            self.wake_admission()

    def reconcile_at_boot(self, fl_ctx: FLContext) -> None:
        """Publishes or takes over every job that an earlier server parent left as dispatched or running.

        To be called once, before the server takes a message or an admin command and before ``start``. A job
        is published with the end cause that is stored for it, or as abandoned when there is none; a job whose
        workspace archive is still to be finished is taken over and closed by the close worker. A job that
        cannot be handled now is tried again by every admission pass.

        The jobs of a server process that is alive are not such jobs: this process first takes the workspace
        and the job store for itself, and does not start while another server process has one of them.

        Args:
            fl_ctx: FLContext

        Raises:
            RuntimeError: another server process uses the workspace or the job store
            Exception: the job store cannot list its jobs
        """
        self.engine = fl_ctx.get_engine()
        self._lock_workspace()
        job_manager = self._job_manager()
        if not job_manager:
            return
        self._lock_job_store(job_manager, fl_ctx)
        for job in job_manager.get_jobs_by_status(list(_LEFT_UNFINISHED), fl_ctx):
            self._reconcile_guarded(job.job_id, fl_ctx)

    def start(self, fl_ctx: FLContext) -> None:
        """Starts job admission, the finalizer and the close worker. They run until the process ends."""
        self.engine = fl_ctx.get_engine()
        if not self._job_manager():
            self.log_error(fl_ctx, "There's no Job Manager defined. Won't be able to run the jobs.")
            return
        self.admission.start(fl_ctx)
        self._spawn("job-finalizer", self._finalizer_loop)
        self._spawn("job-close", self._close_loop)

    def wake_admission(self) -> None:
        """Tells job admission that a job was stored or that a site connected."""
        self.admission.wake()

    # Stop and shutdown

    def request_stop(self, job_id: str, source: StopSource, reason: str, fl_ctx: FLContext) -> StopResult:
        """Stops a job. The stop is recorded, and stored with the job, before anything is told to stop.

        The stop messages to the server job process and to the client sites are sent on the calling thread
        without waiting for a reply; the call does not wait for a job process to end or for the job to be closed.

        Args:
            job_id: the job
            source: who asks
            reason: why, as stored with the job
            fl_ctx: FLContext

        Returns: what the request did, with the status that the job has or will get

        Raises:
            RuntimeError: the job is stored as dispatched or running, is not tracked and cannot be read
        """
        cause = EndCause(RunStatus.FINISHED_ABORTED, reason, CauseSource(source.value), self._wall())
        job_manager = self._job_manager()
        queued_abort_lost = False
        while True:
            outcome = self.registry.apply(job_id, Stop(cause))
            reply = outcome.reply
            if reply is not NOT_TRACKED:
                self._run(job_id, outcome.effects)
                gone = self.registry.wait_cause_resolved(job_id, CAUSE_RESOLVE_WAIT) is Resolved.GONE
                if gone and reply.kind is not StopKind.ALREADY_FINISHED:
                    # The record went away under the stop: answer from what the job is now.
                    continue
                return self._stop_result(job_id, reply)

            if not queued_abort_lost:
                aborted = RunStatus.FINISHED_ABORTED
                if job_manager.transition_status(
                    job_id, RunStatus.SUBMITTED, aborted, fl_ctx, extra_meta=cause.to_meta()
                ):
                    return StopResult(StopKind.ABORTED_BEFORE_START, aborted.value, aborted.value)
                # A claim that took the job from the queue made its record before it wrote the status.
                queued_abort_lost = True
                continue

            job = job_manager.get_job(job_id, fl_ctx)
            status = job.meta.get(JobMetaKey.STATUS.value) if job else None
            if status is None or status == RunStatus.SUBMITTED:
                return StopResult(StopKind.NO_SUCH_JOB, None, None)
            if status in _LEFT_UNFINISHED:
                # Published now, or tracked from now on to be closed: the next round answers from that.
                self._reconcile_one(job_id, fl_ctx)
                continue
            return StopResult(StopKind.ALREADY_FINISHED, status, status)

    def stop_all(self, source: StopSource, reason: str, fl_ctx: FLContext) -> list:
        """Closes job admission for good and stops every job whose final status is not stored yet.

        Returns once the stop of each job is recorded and stored; it does not wait for a job to end. Never
        raises.

        Returns: ids of the jobs that had no end cause and got this one
        """
        job_ids = self.registry.close_admission()
        self.admission.wake()
        cause = EndCause(RunStatus.FINISHED_ABORTED, reason, CauseSource(source.value), self._wall())
        stopped = []
        for job_id in job_ids:
            try:
                reply = self._dispatch(job_id, Stop(cause))
                if isinstance(reply, StopReply) and reply.kind is StopKind.STOP_ACCEPTED:
                    stopped.append(job_id)
            except Exception as e:
                self._log_failure(f"job {job_id}: stop of all jobs failed", e)
        return stopped

    def jobs_blocking_shutdown(self) -> list:
        """Returns the ids of the jobs that a shutdown or restart has to wait for."""
        return self.registry.blocking_shutdown()

    # Jobs that are stored as dispatched or running and that this server does not track

    def note_unreconciled(self, job_id: str) -> None:
        """Marks a job whose stored status may say that it runs although this server does not track it."""
        self._unreconciled.setdefault(job_id, None)

    def retry_unreconciled(self, fl_ctx: FLContext) -> None:
        """Tries again every job that was noted and not handled since.

        A job that fails again is logged as an error when its error is not the one of its last try.
        """
        for job_id in sorted(self._unreconciled):
            self._reconcile_guarded(job_id, fl_ctx)

    def _reconcile_guarded(self, job_id: str, fl_ctx: FLContext) -> None:
        try:
            self._reconcile_one(job_id, fl_ctx)
        except Exception as e:
            error = secure_format_exception(e)
            if self._unreconciled.get(job_id) == error:
                self.logger.debug(f"job {job_id}: still cannot reconcile the job: {error}")
            else:
                self._log_failure(f"job {job_id}: cannot reconcile the job, will try again", e)
            self._unreconciled[job_id] = error
        else:
            self._unreconciled.pop(job_id, None)

    def _reconcile_one(self, job_id: str, fl_ctx: FLContext) -> None:
        """Gives a job that is stored as dispatched or running, and that this server does not track, its end.

        The one rule for such a job, whoever finds it. It leaves the job with its final status stored, or
        tracked by a record that the close worker closes. Nothing is done for any other job, nor for a job
        that is not stored.

        Raises:
            RuntimeError: the job is stored but cannot be read, or what is stored under its id is another job
        """
        registry, job_manager = self.registry, self._job_manager()
        # One caller at a time reads the job and tracks it: the next one finds its record or, once the job is
        # closed, reads its final status.
        with self._reconcile_lock:
            if registry.has(job_id):
                return
            job = job_manager.get_job(job_id, fl_ctx)
            if job is None and self._is_stored(job_id, fl_ctx):
                raise RuntimeError("the job is stored but cannot be read")
            stored = job.meta.get(JobMetaKey.STATUS.value) if job else None
            if stored not in _LEFT_UNFINISHED or registry.has(job_id):
                # A claim tracks its job before it writes the status that was just read.
                return
            if job.job_id != job_id:
                raise RuntimeError("the stored job names another job id")

            found = f"job {job_id}: stored as {stored} and not tracked by this server"
            if is_valid_job_id(job_id):
                action, run_dir = boot_action(job.meta), self.engine.get_workspace().get_run_dir(job_id)
            else:
                # Not an id that this server generates: only the status is set.
                action, run_dir = BootAction(BootKind.ABANDON), None

            if action.kind is BootKind.RESUME:
                record = JobRecord.at_boot(job, RunStatus(stored), action.cause, action.archive, self._clock())
                if registry.insert_boot(record):
                    self.logger.info(f"{found}: closing it as {action.cause.status.value}, its stored end cause")
                return

        # Two callers may get here for one job: the status is set only while it is dispatched or running.
        if action.kind is BootKind.PUBLISH:
            cause, why = action.cause, "its stored end cause"
            meta = archive_meta(action.archive, action.detail) if action.archive is not None else {}
        else:
            reason = f"server restarted while the job was {stored}"
            cause, why = EndCause(RunStatus.ABANDONED, reason, CauseSource.BOOT, self._wall()), "no usable end cause"
            meta = cause.to_meta()
        if not job_manager.transition_status(job_id, _LEFT_UNFINISHED, cause.status, fl_ctx, extra_meta=meta):
            return
        published = f"{found}: published as {cause.status.value} ({why})"
        # Only an exit that the server parent of the job saw rules out a server job process that still runs.
        # Such a process needs the credential of the job to reach this server, which then tells it to stop.
        sj_exited = action.kind is BootKind.PUBLISH and sj_exit_was_observed(job.meta)
        if not run_dir:
            self.logger.info(published)
        elif sj_exited:
            self.logger.info(f"{published}; its run folder {run_dir} is kept without the job credential")
            try:
                remove_job_cert(run_dir)
            except Exception as e:
                self._log_failure(f"job {job_id}: cannot remove the job credential from {run_dir}", e)
        else:
            self.logger.info(
                f"{published}; its run folder {run_dir} is kept as it is: "
                "a server job process that still runs is told to stop when it connects"
            )

    def _is_stored(self, job_id: str, fl_ctx: FLContext) -> bool:
        try:
            return self._job_manager().job_exists(job_id, fl_ctx)
        except NotImplementedError:
            # This job store cannot tell: a job that it does not return is taken as not stored.
            return False

    def _lock_workspace(self) -> None:
        """Makes this process the one server process of the workspace, until the process ends.

        Raises:
            RuntimeError: another server process holds the workspace
        """
        try:
            lock_file = open(os.path.join(self.workspace_root, WORKSPACE_LOCK_FILE), "a")
            try:
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BaseException:
                lock_file.close()
                raise
        except BlockingIOError:
            raise RuntimeError(f"another server process is using workspace {self.workspace_root}") from None
        except OSError as e:
            self.logger.warning(
                f"cannot lock workspace {self.workspace_root}: {secure_format_exception(e)}. "
                "Nothing keeps a second server process from using it."
            )
            return
        self._workspace_lock = lock_file

    def _lock_job_store(self, job_manager, fl_ctx: FLContext) -> None:
        """Makes this process the one server process of the job store, until the process ends.

        A job manager that takes no lock leaves the job store open to a second server process.

        Raises:
            RuntimeError: another server process holds the job store
        """
        try:
            self._job_store_lock = job_manager.lock_job_store(fl_ctx)
        except StorageLockHeld as held:
            raise RuntimeError(f"another server process is using job store {held.path}") from None
        except (StorageException, OSError) as e:
            self.logger.warning(
                f"cannot lock the job store: {secure_format_exception(e)}. "
                "Nothing keeps a second server process from using it."
            )

    # Queries

    def is_server_job_reachable(self, job_id: str) -> bool:
        """Whether the server job process of the job was launched and has not been seen to exit."""
        view = self.registry.view(job_id)
        return view is not None and view.sj_live

    def unpublished_job_ids(self) -> list:
        """Returns the ids of the jobs that this server works on: every job whose final status is not stored."""
        return [view.job_id for view in self.registry.views() if not view.published]

    def cj_may_run(self, job_id: str) -> bool:
        """Whether a client job process of the job still has a server job to work for."""
        view = self.registry.view(job_id)
        return view is not None and not view.boot and view.accepts_site_events

    def get_abort_jobs(self, site: str, job_ids: Iterable[str]) -> list:
        """Returns those of the jobs that the site says it runs and that it has to stop."""
        return self.registry.abort_jobs(site, job_ids)

    def deploy_tokens(self, job_id: str) -> Mapping[str, str]:
        """Returns the session token that each participant of the job held when the job was deployed to it."""
        view = self.registry.view(job_id)
        return view.deploy_tokens if view is not None else {}

    # Messages of the server job process and of the client sites

    def on_sj_hello(self, job_id: str, version: Optional[str]) -> SJAnswer:
        """Answers the request of a server job process for the participants of its job.

        Args:
            job_id: the job
            version: the version that the process stated, None when it stated none
        """
        version_error = job_process_version_error(nvflare.__version__, version)
        return self._dispatch(job_id, SJHello(has_version=version is not None, version_error=version_error))

    def on_sj_report(self, job_id: str, outcome: str, reason: str, detail: str) -> Tuple[str, dict]:
        """Takes the report of a server job process on how its run ended.

        Returns: (cell return code, reply payload). The return code is OK only when the end cause of the job
            is stored, or when there is nothing to store because this server does not track the process.
        """
        status = _STATUS_OF_OUTCOME.get(outcome) if isinstance(outcome, str) else None
        if status is None:
            report = SJReported(RunStatus.FINISHED_EXECUTION_EXCEPTION, invalid_outcome_reason(outcome))
        else:
            report = SJReported(status, f"{reason}: {detail}" if detail else reason)
        answer = self._dispatch(job_id, report)
        if answer.tracked:
            resolved = self.registry.wait_cause_resolved(job_id, REPORT_RESOLVE_WAIT)
            if resolved in (Resolved.FAILED, Resolved.TIMEOUT):
                return CellReturnCode.SERVICE_UNAVAILABLE, {}
        return CellReturnCode.OK, sj_reply_content(answer)

    def on_sj_probe(self, job_id: str, roster_version: Optional[int]) -> SJAnswer:
        """Answers a server job process that asks whether this server still owns it.

        Args:
            job_id: the job
            roster_version: the roster version that the process holds, None when it did not say
        """
        return self._dispatch(job_id, SJProbe(roster_version))

    def on_client_report(self, job_id: str, site: str, reason: str, detail: str, final: bool, resource_report) -> str:
        """Takes the report of a site that its job process ended its run and will not be replaced.

        Returns: what became of the resource report in the message
        """
        status = self._accept_resource_report(job_id, site, resource_report)
        self._dispatch(job_id, ClientReport(site, reason, detail, final))
        return status

    def observe_site_heartbeat(self, site: str, job_ids: Iterable[str]) -> None:
        """Takes the list of jobs that a site says it runs."""
        for view in self.registry.views():
            if view.accepts_site_events and site in view.participants:
                self._dispatch(view.job_id, SiteHeartbeat(site, view.job_id in job_ids))

    def reconcile_site_sessions(self, sessions: AbstractSet[str], disabled: AbstractSet[str]) -> None:
        """Takes the sites that hold a session and the sites that are disabled.

        A participant of a job that is disabled is lost for the job. A participant without a session is
        suspected until a heartbeat of the site lists the job again.
        """
        for view in self.registry.views():
            if not view.accepts_site_events:
                continue
            for site in view.participants:
                if site in disabled:
                    self._dispatch(view.job_id, SiteLost(site, RosterReason.CLIENT_DISABLED))
                elif site not in sessions:
                    self._dispatch(view.job_id, SiteSuspected(site, RosterReason.NO_SESSION))

    def _accept_resource_report(self, job_id: str, site: str, resource_report) -> str:
        if resource_report is None:
            return RESOURCE_REPORT_NOT_PROVIDED
        try:
            return self.resource_stats.accept_resource_report(job_id, site, resource_report)
        except Exception as e:
            self.logger.error(
                f"Failed to accept resource report for job/client {job_id}/{site}: {secure_format_exception(e)}"
            )
            return RESOURCE_REPORT_SERVER_ERROR

    # Events and effects

    def _spawn(self, name: str, target, *args) -> None:
        threading.Thread(target=target, args=args, name=name, daemon=True).start()

    def _dispatch(self, job_id: str, event):
        """Applies an event to the record of a job and carries out the effects, with no lock held.

        Returns: the reply of the record to the event
        """
        outcome = self.registry.apply(job_id, event)
        self._run(job_id, outcome.effects)
        if outcome.reply is True and isinstance(event, _SITE_EVENTS):
            self._log_site_change(job_id, event)
        return outcome.reply

    def _run(self, job_id: str, effects) -> None:
        for effect in effects:
            try:
                self._effects[type(effect)](job_id, effect)
            except Exception as e:
                self._log_failure(f"job {job_id}: {type(effect).__name__} failed", e)

    def _log_site_change(self, job_id: str, event) -> None:
        state, reason = _site_change(event)
        self.logger.info(f"job {job_id}: site {event.site} is {state}" + (f" ({reason})" if reason else ""))

    def _persist_cause(self, job_id: str, effect: PersistCause) -> None:
        cause = effect.cause
        self.logger.info(f"job {job_id}: ends as {cause.status.value} ({cause.source.value}): {cause.reason}")
        stored = False
        try:
            stored = self._write_cause(job_id, cause, CAUSE_PERSIST_ATTEMPTS)
        finally:
            # What follows from the cause is released also when it could not be stored.
            self._dispatch(job_id, CausePersisted(stored))

    def _write_cause(self, job_id: str, cause: EndCause, attempts: int) -> bool:
        """Writes the end cause to the job store. Returns whether it is stored; never raises."""
        for attempt in range(1, attempts + 1):
            try:
                with self.engine.new_context() as fl_ctx:
                    if self._job_manager().update_meta(job_id, cause.to_meta(), fl_ctx) is not False:
                        return True
                self.logger.error(f"job {job_id}: cannot store the end cause: the job is no longer stored")
                return False
            except Exception as e:
                self.logger.error(
                    f"job {job_id}: cannot store the end cause (attempt {attempt} of {attempts}): "
                    f"{secure_format_exception(e)}"
                )
            if attempt < attempts:
                time.sleep(CAUSE_PERSIST_PAUSE)
        return False

    def _persist_sj_exit(self, job_id: str, effect: PersistSJExit) -> None:
        with self.engine.new_context() as fl_ctx:
            self._job_manager().update_meta(job_id, {JobMetaKey.SJ_EXIT.value: effect.value}, fl_ctx)

    def _start_watcher(self, job_id: str, effect: StartWatcher) -> None:
        try:
            self._spawn(f"sj-watch-{job_id}", self._watch_sj, job_id, effect.handle)
        except Exception as e:
            self._log_failure(f"job {job_id}: cannot watch the server job process", e)
            self._dispatch(job_id, WatchFailed())

    def _stop_sj(self, job_id: str, effect: StopSJ) -> None:
        command = Shareable()
        command.set_header(ServerCommandKey.REASON, effect.reason)
        self.engine.send_command_to_child_runner_process(
            job_id=job_id, command_name=AdminCommandNames.ABORT, command_data=command, timeout=0.0, optional=True
        )

    def _stop_clients(self, job_id: str, effect: StopClients) -> None:
        request = Message(topic=TrainingTopic.ABORT, body="")
        request.set_header(RequestHeader.JOB_ID, job_id)
        request.set_header(RequestHeader.REASON, effect.reason)
        send_to_sites(self.engine, effect.sites, request)

    def _start_terminate(self, job_id: str, effect: TerminateSJ) -> None:
        self._spawn(f"sj-terminate-{job_id}", self._terminate_sj, job_id, effect.handle, effect.why)

    def _terminate_sj(self, job_id: str, handle: JobHandleSpec, why: str) -> None:
        self.logger.info(f"job {job_id}: terminating the server job process ({why})")
        try:
            handle.terminate()
        except Exception as e:
            self._log_failure(f"job {job_id}: cannot terminate the server job process", e)

    # Finalizer and watcher of the server job process

    def _finalizer_loop(self) -> None:
        while True:
            try:
                due = self.registry.wait_due()
            except Exception as e:
                self._log_failure("cannot wait for the next job deadline", e)
                time.sleep(WORKER_ERROR_PAUSE)
                continue
            self._tick(due)

    def _tick(self, job_ids) -> None:
        for job_id in job_ids:
            try:
                self._dispatch(job_id, Tick())
            except Exception as e:
                self._log_failure(f"job {job_id}: cannot apply a deadline", e)

    def _watch_sj(self, job_id: str, handle: JobHandleSpec) -> None:
        """Waits for the server job process of a job to exit and applies its exit code."""
        pause = WATCH_RETRY_START
        while True:
            try:
                handle.wait()
                code = read_exit_code(job_id, handle)
                break
            except Exception as e:
                self.logger.error(f"job {job_id}: waiting for the server job failed: {secure_format_exception(e)}")
                view = self.registry.view(job_id)
                if view is None or view.sj_exit is not None:
                    return
                time.sleep(pause)
                pause = min(pause * 2, WATCH_RETRY_MAX)
        try:
            self._remove_tensor_offload_leftovers(job_id)
        except Exception as e:
            self._log_failure(f"job {job_id}: cannot remove tensor offload leftovers", e)
        self._dispatch(job_id, SJExited(code))

    def _remove_tensor_offload_leftovers(self, job_id: str) -> None:
        # A killed or fail-fast job process skips its own tensor offload cleanup.
        prefix = os.path.join(tempfile.gettempdir(), server_root_dir_prefix(self.workspace_root, job_id))
        for root_dir in glob.glob(glob.escape(prefix) + "*"):
            self.logger.warning(f"Job: {job_id} exited without removing tensor offload dir {root_dir}; removing it")
            shutil.rmtree(root_dir, ignore_errors=True)

    # Close worker

    def _close_loop(self) -> None:
        while True:
            try:
                job_id = self.registry.next_to_close()
            except Exception as e:
                self._log_failure("cannot wait for the next job to close", e)
                time.sleep(WORKER_ERROR_PAUSE)
                continue
            self._close_one(job_id)

    def _close_one(self, job_id: str) -> None:
        """Closes a job that the registry handed out for closing: every way out reports back to the record."""
        stage, view = CloseStage.PREPARE, None
        try:
            view = self.registry.view(job_id)
            job_manager, workspace = self._job_manager(), self.engine.get_workspace()
            with self.engine.new_context() as fl_ctx:
                fl_ctx.set_prop(FLContextKey.CURRENT_JOB_ID, job_id, sticky=False)
                if view.cause_persist is False:
                    self._dispatch(job_id, CausePersisted(self._write_cause(job_id, view.end_cause, attempts=1)))
                state = view.archive
                if view.has_workspace and state is ArchiveState.NONE:
                    stage = CloseStage.STATS
                    if not view.stats_done:
                        self._finalize_resource_stats(view, workspace.get_run_dir(job_id))
                        self._dispatch(job_id, CloseProgress(stats_done=True))
                    stage = CloseStage.ARCHIVE
                    try:
                        state = archive_workspace(job_manager, workspace, job_id, view.participants, fl_ctx)
                    except ArchivePlatformUnsupported as e:
                        self.logger.error(
                            f"Cannot archive workspace for finished job ({job_id}) on this platform. "
                            f"Workspace sources were retained. {secure_format_exception(e)}"
                        )
                        state = ArchiveState.SKIPPED
                    self._dispatch(job_id, CloseProgress(archive=state))
                stage = CloseStage.CLEANUP
                if state is ArchiveState.STORED and not view.skip_cleanup:
                    remove_archive_sources(workspace, job_id)
                    state = ArchiveState.DONE
                stage = CloseStage.PUBLISH
                published = job_manager.transition_status(
                    job_id,
                    (RunStatus.DISPATCHED, RunStatus.RUNNING),
                    view.end_cause.status,
                    fl_ctx,
                    extra_meta=self._final_meta(view, state),
                )
                if not published:
                    self.logger.error(f"job {job_id}: status was not DISPATCHED or RUNNING when the job was closed")
            self._dispatch(job_id, Published(published))
        except Exception as e:
            self._close_failed(job_id, stage, e)
            return
        self.logger.info(f"job {job_id}: finished as {view.end_cause.status.value}")
        self._after_publish(view)

    def _close_failed(self, job_id: str, stage: str, error: Exception) -> None:
        text = secure_format_exception(error)
        self.logger.error(f"job {job_id}: closing the job failed at stage '{stage}': {text}")
        secure_log_traceback(self.logger)
        try:
            self._dispatch(job_id, CloseFailed(stage, text))
        except Exception as e:
            self._log_failure(f"job {job_id}: cannot record the failed close", e)

    @staticmethod
    def _final_meta(view: RecordView, archive: ArchiveState) -> dict:
        meta = {**view.end_cause.to_meta(), **archive_meta(archive, view.close_error)}
        if view.sj_exit is not None:
            meta[JobMetaKey.SJ_EXIT.value] = view.sj_exit.to_meta(view.sj_post_run_error)
        return meta

    def _finalize_resource_stats(self, view: RecordView, run_dir: str) -> None:
        """Builds the resource statistics of the job in its run folder. Never raises: they are optional."""
        job_id = view.job_id
        try:
            if view.boot:
                # The reports that an earlier server parent accepted are gone with it.
                self.resource_stats.discard_run_artifacts(run_dir)
            elif view.stats:
                self._accept_server_resource_report(job_id, view.generation, run_dir)
                self.resource_stats.finalize_job(job_id)
        except Exception as e:
            self._log_failure(f"Failed to finalize resource statistics for job ({job_id})", e)
            try:
                self.resource_stats.discard_job_artifacts(job_id)
            except Exception as cleanup_error:
                self._log_failure(f"Failed to discard incomplete resource statistics for job ({job_id})", cleanup_error)

    def _accept_server_resource_report(self, job_id: str, generation: str, run_dir: str) -> None:
        """Takes the resource report that the server job process of this launch left in the run folder."""
        try:
            try:
                handoff = read_terminal_handoff(run_dir, expected_generation=generation)
            finally:
                remove_terminal_handoff(run_dir, expected_generation=generation)
            report = assemble_participant_summary(
                job_id=job_id, participant_name=SiteType.SERVER, child_handoff=handoff
            )
            status = self.resource_stats.accept_resource_report(
                job_id, SiteType.SERVER, {"participant_summary": canonical_json_bytes(report)}
            )
            if status not in {RESOURCE_REPORT_ACCEPTED, RESOURCE_REPORT_DUPLICATE}:
                self.logger.warning(f"Server resource report for job ({job_id}) was {status}")
        except Exception as e:
            # A failed server observation must not discard accepted client reports.
            self._log_failure(f"Failed to collect server resource statistics for job ({job_id})", e)

    def _after_publish(self, view: RecordView) -> None:
        """What follows the stored final status of a job. Each part is tried once."""
        job_id = view.job_id
        for what, part in (
            ("say which step of the close was given up", self._log_given_up_step),
            ("retire the message traffic", self._retire_traffic),
            ("forget the resource statistics", self._forget_resource_stats),
            ("remove the deployed app from the sites that never ran the job", self._delete_unstarted_runs),
            ("fire the job events", self._fire_terminal_events),
        ):
            try:
                part(view)
            except Exception as e:
                self._log_failure(f"job {job_id}: cannot {what}", e)
        self.wake_admission()

    def _log_given_up_step(self, view: RecordView) -> None:
        stage = view.close_given_up
        if not stage:
            return
        job_id, workspace = view.job_id, self.engine.get_workspace()
        kept_failing = f"kept failing for {ARCHIVE_RETRY_BUDGET:g} seconds"
        if stage == CloseStage.CLEANUP:
            left = [path for path in dict.fromkeys(workspace.get_job_archive_dirs(job_id)) if os.path.exists(path)]
            self.logger.error(
                f"job {job_id}: removing the archived workspace {kept_failing}; "
                f"the job is published with the stored archive, left on disk: {', '.join(left)}"
            )
            return
        step = {
            CloseStage.PREPARE: "preparing the close",
            CloseStage.STATS: "finalizing the resource statistics",
            CloseStage.ARCHIVE: "archiving the workspace",
        }[stage]
        run_dir = workspace.get_run_dir(job_id)
        kept = f", its run folder is kept: {run_dir}" if os.path.isdir(run_dir) else ""
        self.logger.error(f"job {job_id}: {step} {kept_failing}; the job is published without archive{kept}")

    def _retire_traffic(self, view: RecordView) -> None:
        retire_job_traffic(self.engine.get_cell(), view.job_id, view.job_clients)

    def _forget_resource_stats(self, view: RecordView) -> None:
        self.resource_stats.forget_job(view.job_id)

    def _delete_unstarted_runs(self, view: RecordView) -> None:
        request = Message(topic=TrainingTopic.DELETE_RUN, body="")
        request.set_header(RequestHeader.JOB_ID, view.job_id)
        send_to_sites(self.engine, sorted(view.unstarted_sites), request)

    def _fire_terminal_events(self, view: RecordView) -> None:
        if view.boot:
            # No component of this process saw the job start.
            return
        job_id, events = view.job_id, []
        if not view.started or view.end_cause.status == RunStatus.FINISHED_ABORTED:
            events.append(EventType.JOB_ABORTED)
        if view.started:
            events.append(EventType.JOB_COMPLETED)
        for event in events:
            # A context of its own: what the handlers of one event set on it is not read by those of the next.
            with self.engine.new_context() as fl_ctx:
                fl_ctx.set_prop(FLContextKey.CURRENT_JOB_ID, job_id, sticky=False)
                self.fire_job_event(event, job_id, fl_ctx)

    def fire_job_event(self, event_type: str, job_id: str, fl_ctx: FLContext) -> None:
        """Fires a job event with the id of the job as its data."""
        self.fire_event_with_data(event_type, fl_ctx, FLContextKey.EVENT_DATA, {JobMetaKey.JOB_ID.value: job_id})

    # Helpers

    def _job_manager(self):
        return self.engine.get_component(SystemComponents.JOB_MANAGER)

    def _stop_result(self, job_id: str, reply: StopReply) -> StopResult:
        view = self.registry.view(job_id)
        # A record that is gone by now was closed with the status that the reply names.
        stored = view.stored_status if view is not None else reply.verdict
        return StopResult(reply.kind, stored.value, reply.verdict.value)

    def _log_failure(self, text: str, error: Exception) -> None:
        self.logger.error(f"{text}: {secure_format_exception(error)}")
        secure_log_traceback(self.logger)
