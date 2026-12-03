# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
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
import json
import math
import os
import shlex
import shutil
import threading
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, Optional, Tuple

import nvflare
from nvflare.apis.app_validation import AppValidationKey
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import (
    AdminCommandNames,
    ConfigVarName,
    ConnPropKey,
    FLContextKey,
    JobConstants,
    ReservedKey,
    SystemConfigs,
    WorkspaceConstants,
)
from nvflare.apis.fl_context import FLContext
from nvflare.apis.job_def import JobMetaKey
from nvflare.apis.job_launcher_spec import JobHandleSpec, JobLauncherSpec, JobProcessArgs, JobReturnCode
from nvflare.apis.resource_manager_spec import ResourceManagerSpec
from nvflare.apis.workspace import Workspace
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.fuel.f3.cellnet.core_cell import FQCN
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, ReturnCode
from nvflare.fuel.f3.message import Message as CellMessage
from nvflare.fuel.utils.config_service import ConfigService
from nvflare.fuel.utils.log_utils import get_obj_logger
from nvflare.job_config.defs import ExecutionLifetime
from nvflare.job_config.task_execution import get_client_execution_lifetime
from nvflare.private.defs import (
    CellChannel,
    CellChannelTopic,
    ClientEndReason,
    JobOutcomeMsgKey,
    JobStatusAck,
    JobStatusReplyKey,
    RequestHeader,
    new_cell_message,
)
from nvflare.private.fed.client.task_runtime import JOB_PARENT_ENVIRONMENT, launch_task_job
from nvflare.private.fed.resource_stats.collector import assemble_participant_summary
from nvflare.private.fed.resource_stats.handoff import (
    canonical_json_bytes,
    read_terminal_handoff,
    remove_terminal_handoff,
)
from nvflare.private.fed.resource_stats.measurements import ordered_issues
from nvflare.private.fed.resource_stats.message_traffic import retire_job_traffic
from nvflare.private.fed.utils.end_cause import EndOutcome, ProcessEndCause
from nvflare.private.fed.utils.fed_utils import get_job_launcher, job_process_version_error
from nvflare.private.fed.utils.job_cert_utils import remove_job_cert
from nvflare.private.fed.utils.reported_text import reported_text
from nvflare.security.logging import secure_format_exception, secure_log_traceback
from nvflare.utils.job_launcher_utils import has_cj_resource_spec, validate_cj_execution_lifetime

from .client_status import ClientStatus, get_status_message

_CPU_ATTEMPT_DIR = ".resource_stats_cpu_attempts"
_CLEANUP_REMINDER_INTERVAL = 300.0
# A client job that ended with one of these codes without saying how its run ended may be replaced.
_RESTARTABLE_CODES = (
    JobReturnCode.EXECUTION_ERROR,
    ProcessExitCode.EXCEPTION,
    ProcessExitCode.INFRASTRUCTURE_ERROR,
)
_END_OUTCOMES = (EndOutcome.COMPLETED, EndOutcome.ABORTED, EndOutcome.EXECUTION_EXCEPTION)
# Waits between the attempts to send the final outcome of a run to the server.
_FINAL_OUTCOME_RETRY_WAITS = (2.0, 4.0)
# The server did not get the outcome message: another attempt can help.
_OUTCOME_NOT_DELIVERED = (ReturnCode.TIMEOUT, ReturnCode.COMM_ERROR, ReturnCode.TARGET_UNREACHABLE)
# The resource report of the run is settled on the server: its attempt marker is not needed any more.
_RESOURCE_REPORT_SETTLED = ("accepted", "duplicate", "too_late", "not_expected")


@dataclass(frozen=True)
class _Stop:
    """Why a run has to end. Set once per run; only the kill time may move, and only earlier."""

    text: str  # sent to the client job; the detail of the outcome when the client job did not report
    # ClientEndReason.STOP_REQUESTED: the server asked, by train.abort or heartbeat ABORT_JOBS. Any other
    # reason is the client parent's own: LAUNCH_FAILED, VERSION_MISMATCH.
    reason: str
    kill_at: float  # time.monotonic()


@dataclass(frozen=True)
class CJReport:
    """What a client job said about its own end."""

    outcome: str
    reason: str
    detail: str


class _Call:
    """One blocking launcher call on its own daemon thread, so that a stuck backend blocks nothing else."""

    def __init__(self, operation: Callable[[], object], wake: threading.Event, name: str):
        self.error: Optional[BaseException] = None
        self.done = threading.Event()
        self.done_at: Optional[float] = None

        def finish(error=None):
            self.error = error
            self.done_at = time.monotonic()
            self.done.set()
            wake.set()

        def run():
            try:
                operation()
            except BaseException as e:
                finish(e)
            else:
                finish()

        self.thread = threading.Thread(target=run, name=name, daemon=True)
        try:
            self.thread.start()
        except BaseException as e:
            finish(e)

    @property
    def ok(self) -> bool:
        return self.done.is_set() and self.error is None

    @property
    def failed(self) -> bool:
        return self.done.is_set() and self.error is not None


@dataclass(eq=False)
class _Execution:
    """One physical client job: the first launch of a run or a replacement."""

    launch_id: str
    handle: Optional[JobHandleSpec] = None  # set once, when the launcher publishes or returns it
    checked_in: bool = False  # the client job announced itself
    report: Optional[CJReport] = None  # set once
    report_at: float = 0.0  # time.monotonic() when the report was accepted
    observe: Optional[_Call] = None  # handle.wait(); None = start one
    cancel: Optional[_Call] = None  # handle.terminate(); None = none wanted yet, or a retry is due
    cancel_since: Optional[float] = None  # time.monotonic() of the first terminate; a retry does not move it
    # The server answered the early outcome message. Written by the monitor thread only, like the next field.
    early_sent: bool = False
    early_retry_at: float = 0.0  # time.monotonic() of the next attempt to send the early outcome message


@dataclass(eq=False)
class _Run:
    """One logical run of a job on this site, from START_JOB to its release. Guarded by JobExecutor.lock."""

    job_id: str
    launcher: JobLauncherSpec
    meta: dict
    args: dict  # job process arguments shared by every launch of the run
    client: object
    allocated_resource: object
    token: object
    resource_manager: Optional[ResourceManagerSpec]
    workspace: str
    fl_ctx: FLContext
    execution: _Execution
    stop: Optional[_Stop] = None
    restart_attempts: int = 0  # replacements since a client job last reported ready
    restart_handle: Optional[JobHandleSpec] = None  # the handle of the execution that was replaced
    prior_attempt_incomplete: bool = False
    unresolved_since: Optional[float] = None  # the backend has not confirmed observation or cancellation
    reminded_at: float = 0.0
    # A launch published its handle, or the first one ended without a runtime: what the START_JOB handler waits for.
    accepted: threading.Event = field(default_factory=threading.Event)
    replied: bool = False  # the START_JOB handler stopped waiting and has its answer
    launch_error: Optional[str] = None  # the first launch ended without a runtime while the handler waited
    wake: threading.Event = field(default_factory=threading.Event)
    monitor: Optional[threading.Thread] = None


def _log_resource_warning(logger, message: str) -> None:
    try:
        logger.warning(message)
    except Exception:
        pass


def _record_client_cpu_attempt(workspace: Workspace, job_id: str, logger) -> bool:
    """Record best-effort launch evidence outside the redeployed run directory.

    Return whether earlier measurements may be missing. This marker is not
    synchronized to storage and does not guarantee recovery after a host crash.
    """

    try:
        checked_job_id = Workspace._check_job_id(job_id)
        marker_dir = Workspace._join_under_root(workspace.root_dir, _CPU_ATTEMPT_DIR)
        try:
            os.mkdir(marker_dir, 0o700)
        except FileExistsError:
            pass
        marker_path = Workspace._join_under_root(workspace.root_dir, _CPU_ATTEMPT_DIR, checked_job_id)
        try:
            marker_fd = os.open(marker_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            return True
        os.close(marker_fd)
        return False
    except Exception as e:
        _log_resource_warning(
            logger,
            f"could not persist resource-measurement attempt history for job {job_id}: {secure_format_exception(e)}",
        )
        return True


def _remove_cpu_attempt_marker(workspace, job_id):
    try:
        marker = Workspace._join_under_root(workspace, _CPU_ATTEMPT_DIR, Workspace._check_job_id(job_id))
        os.unlink(marker)
    except FileNotFoundError:
        pass
    except (OSError, ValueError):
        return False
    return True


def _build_participant_resource_report(
    job_id: str,
    participant_name: str,
    workspace: str,
    logger,
    expected_generation: str,
    prior_attempt_incomplete: bool = False,
) -> bytes | None:
    """Read the private child handoff and build the public report.

    Identity comes from the authenticated client parent, never from the child
    file. Reporting errors are contained so they cannot change the terminal
    outcome. The caller releases compute resources before reading the handoff.
    """

    expected_generation = expected_generation or ""
    run_dir = None
    handoff = None
    try:
        # Use Workspace's path validation without requiring startup and site
        # configuration directories to remain present after the child exits.
        checked_job_id = Workspace._check_job_id(job_id)
        run_dir = Workspace._join_under_root(workspace, WorkspaceConstants.WORKSPACE_PREFIX + checked_job_id)
        handoff = read_terminal_handoff(run_dir, expected_generation=expected_generation)
    except Exception as e:
        _log_resource_warning(
            logger,
            f"could not read resource statistics for job {job_id}: {secure_format_exception(e)}",
        )

    try:
        report = assemble_participant_summary(
            job_id=str(job_id),
            participant_name=participant_name,
            child_handoff=handoff,
        )
        if prior_attempt_incomplete:
            # These are job/participant totals, not current-attempt totals.
            # Preserve the observed subtotal but do not claim that a new
            # worker's counters cover measurements lost with an earlier one.
            for name in ("resource_capacity", "resource_time", "cpu_consumed", "message_traffic"):
                measurement = (
                    report[name]
                    if name in {"resource_capacity", "resource_time"}
                    else report["resource_utilization"][name]
                )
                if measurement.get("status", "reported") in {"reported", "partial"}:
                    measurement["status"] = "partial"
                    report["issues"].append({"metric": name, "code": "observation_incomplete"})
            report["issues"] = ordered_issues(report["issues"])
        return canonical_json_bytes(report)
    except Exception as e:
        _log_resource_warning(
            logger,
            f"could not assemble resource statistics for job {job_id}: {secure_format_exception(e)}",
        )
        return None
    finally:
        if run_dir is not None:
            try:
                remove_terminal_handoff(run_dir, expected_generation=expected_generation)
            except Exception as e:
                _log_resource_warning(
                    logger,
                    f"could not remove resource-statistics handoff for job {job_id}: {secure_format_exception(e)}",
                )


class ClientExecutor(ABC):
    @abstractmethod
    def start_app(
        self,
        client,
        job_id,
        job_meta,
        args,
        allocated_resource,
        token,
        resource_manager,
        fl_ctx: FLContext,
    ):
        """Starts the client app.

        Args:
            client: the FL client object
            job_id: the job_id
            args: admin command arguments for starting the FL client training
            allocated_resource: allocated resources
            token: token from resource manager
            resource_manager: resource manager
            fl_ctx: FLContext
        """
        pass

    @abstractmethod
    def check_status(self, job_id) -> str:
        """Checks the status of the running client.

        Args:
            job_id: the job_id

        Returns:
            A client status message
        """
        pass

    @abstractmethod
    def stop_job(self, job_id, reason) -> bool:
        """Records that the run has to end and tells the running app.

        Args:
            job_id: the job_id
            reason: why the run has to end

        Returns:
            Whether a run is registered for the job.
        """
        pass

    @abstractmethod
    def get_run_info(self, job_id):
        """Gets the run information.

        Args:
            job_id: the job_id

        Returns:
            A dict of run information.
        """

    @abstractmethod
    def get_errors(self, job_id):
        """Get the error information.

        Returns:
            A dict of error information.

        """

    @abstractmethod
    def reset_errors(self, job_id):
        """Resets the error information.

        Args:
            job_id: the job_id
        """


def launch_job(launcher, job_meta, fl_ctx):
    """Select the launch path from the deployed app's execution lifetime."""
    workspace = fl_ctx.get_prop(FLContextKey.WORKSPACE_OBJECT)
    if isinstance(workspace, Workspace):
        config = (
            ConfigService.load_config_dict(
                workspace.get_client_app_config_file_path(job_meta[JobConstants.JOB_ID]), raise_exception=False
            )
            or {}
        )
        if get_client_execution_lifetime(config) == ExecutionLifetime.TASK:
            return launch_task_job(launcher, job_meta, fl_ctx, workspace)
    return launcher.launch_job(job_meta, fl_ctx)


class JobExecutor(ClientExecutor):
    """Run the Client executor in a child process."""

    def __init__(self, client):
        """To init the JobExecutor.

        Args:
            client: the FederatedClient of this site
        """
        self.client = client
        self.logger = get_obj_logger(self)
        self.runs: Dict[str, _Run] = {}
        self._cpu_seen_job_launches: set[str] = set()
        # Keep heartbeat presence until the server's pending outcome is resolved.
        self._finalizing_runs = set()
        self._deleting_runs = set()
        self.lock = threading.Lock()
        self.job_cleanup_poll_interval = 10.0
        self.stop_grace = 10.0
        # The longest a START_JOB reply waits for the first launch: half of the server's wait for that reply.
        self.launch_reply_wait = 10.0

        self.job_query_timeout = ConfigService.get_float_var(
            name="job_query_timeout", conf=SystemConfigs.APPLICATION_CONF, default=5.0
        )
        self.max_cj_restart_failures = ConfigService.get_int_var(
            name="max_cj_restart_failures", conf=SystemConfigs.APPLICATION_CONF, default=3
        )
        if self.max_cj_restart_failures < 0:
            raise ValueError("max_cj_restart_failures must be nonnegative")
        self.job_launch_cleanup_timeout = ConfigService.get_float_var(
            name="job_launch_cleanup_timeout", conf=SystemConfigs.APPLICATION_CONF, default=10.0
        )
        if not math.isfinite(self.job_launch_cleanup_timeout) or self.job_launch_cleanup_timeout <= 0:
            raise ValueError("job_launch_cleanup_timeout must be finite and positive")

        self.end_grace = ConfigService.get_float_var(
            name=ConfigVarName.CLIENT_JOB_END_TIMEOUT,
            conf=[SystemConfigs.STARTUP_CONF, SystemConfigs.RESOURCES_CONF],
            default=300.0,
        )
        if not math.isfinite(self.end_grace) or self.end_grace < 0:
            raise ValueError(f"{ConfigVarName.CLIENT_JOB_END_TIMEOUT} must be finite and nonnegative")

    def start_app(
        self,
        client,
        job_id,
        job_meta,
        args,
        allocated_resource,
        token,
        resource_manager: ResourceManagerSpec,
        fl_ctx: FLContext,
    ):
        """Starts the app.

        Registers the run and hands it to its monitor thread, which launches the client job. Returns once the
        launch is accepted: the launcher published or returned the handle of the runtime, or it is still
        busy without one after launch_reply_wait. From then on the monitor owns the registration, the
        allocation and the job credential until it releases the run, and a later launch failure reaches the
        server as the outcome of the run.

        Args:
            client: the FL client object
            job_id: the job_id
            job_meta: job metadata
            args: admin command arguments for starting the worker process
            allocated_resource: allocated resources
            token: token from resource manager
            resource_manager: resource manager
            fl_ctx: FLContext

        Raises:
            RuntimeError: the job cannot be started, or its launch ended without a runtime while this call
                waited. The executor then holds no registration for the job and the caller keeps the allocation.
        """
        with self.lock:
            self._require_unregistered(job_id)

        # use a deep copy of the args for operation since its content will be changed!
        args = copy.deepcopy(args)

        # update the job meta
        workspace = Workspace(args.workspace, site_name=client.client_name)
        meta_file = workspace.get_job_meta_path(job_id)
        if not os.path.exists(meta_file):
            raise RuntimeError(f"missing deployed job metadata file for job '{job_id}': {meta_file}")
        with open(meta_file) as f:
            deployed_job_meta = json.load(f)
        for meta_key in (
            JobMetaKey.JOB_ID.value,
            JobMetaKey.RESOURCE_SPEC.value,
            JobMetaKey.CJ_RESOURCE_SPEC.value,
            JobMetaKey.JOB_LAUNCHER_SPEC.value,
            JobMetaKey.SCOPE.value,
            JobMetaKey.STUDY.value,
        ):
            deployed_value = deployed_job_meta.get(meta_key)
            if deployed_value != job_meta.get(meta_key):
                raise RuntimeError(f"START_JOB metadata differs from deployed job metadata for '{meta_key}'")
            if meta_key in deployed_job_meta:
                job_meta[meta_key] = copy.deepcopy(deployed_value)
        if has_cj_resource_spec(job_meta, client.client_name):
            client_config = ConfigService.load_config_dict(workspace.get_client_app_config_file_path(job_id))
            validate_cj_execution_lifetime(job_meta, client.client_name, get_client_execution_lifetime(client_config))
        if deployed_job_meta.get(AppValidationKey.BYOC, False):
            job_meta[AppValidationKey.BYOC] = True
        else:
            job_meta.pop(AppValidationKey.BYOC, None)

        # Preserve deploy-time launch metadata while recording scheduler-maintained start metadata.
        with open(meta_file, "w") as f:
            json.dump(job_meta, f, indent=4)

        fl_ctx.set_prop(FLContextKey.ALLOCATED_RESOURCES, allocated_resource, private=True, sticky=False)
        job_launcher: JobLauncherSpec = get_job_launcher(job_meta, fl_ctx)

        # prepare command args for the job process
        workspace_obj: Workspace = fl_ctx.get_prop(FLContextKey.WORKSPACE_OBJECT)
        server_config = fl_ctx.get_prop(FLContextKey.SERVER_CONFIG)
        if not server_config:
            raise RuntimeError(f"missing {FLContextKey.SERVER_CONFIG} in FL context")
        service = server_config[0].get("service", {})
        if not isinstance(service, dict):
            raise RuntimeError(f"expect server config data to be dict but got {type(service)}")
        args.set.append("print_conf=True")
        command_options = shlex.join(args.set)
        fl_ctx.remove_prop(FLContextKey.ARGS, force_removal=True)
        fl_ctx.set_prop(FLContextKey.ARGS, args, private=True, sticky=False)

        # Job process args are the same for all job launchers! Letting each job launcher compute the job
        # args would be error-prone and would require access to internal server components (e.g. cell).
        # We prepare job process args here and save the prepared result in the fl_ctx.
        # This way, the job launcher won't need to compute these args again.
        # The job launcher will only need to use the args properly to launch the job process!
        #
        # Each arg is a tuple of (arg_option, arg_value).
        # Note that the arg_option is fixed for each arg, and is not launcher specific!
        job_args = {
            JobProcessArgs.EXE_MODULE: ("-m", "nvflare.private.fed.app.client.worker_process"),
            JobProcessArgs.JOB_ID: ("-n", job_id),
            JobProcessArgs.CLIENT_NAME: ("-c", client.client_name),
            JobProcessArgs.AUTH_TOKEN: ("-t", client.token),
            JobProcessArgs.TOKEN_SIGNATURE: ("-ts", client.token_signature),
            JobProcessArgs.SSID: ("-d", client.ssid),
            JobProcessArgs.WORKSPACE: ("-m", args.workspace),
            JobProcessArgs.STARTUP_DIR: ("-w", workspace_obj.get_startup_kit_dir()),
            JobProcessArgs.PARENT_URL: ("-p", str(client.cell.get_internal_listener_url())),
            JobProcessArgs.SCHEME: ("-scheme", service.get("scheme", "grpc")),
            JobProcessArgs.TARGET: ("-g", service.get("target")),
            JobProcessArgs.STARTUP_CONFIG_FILE: ("-s", "fed_client.json"),
            JobProcessArgs.OPTIONS: ("--set", command_options),
        }

        params = client.cell.get_internal_listener_params()
        if params:
            parent_conn_sec = params.get(ConnPropKey.CONNECTION_SECURITY)
            if parent_conn_sec:
                job_args[JobProcessArgs.PARENT_CONN_SEC] = ("--parent_conn_sec", parent_conn_sec)

        fl_ctx.set_prop(JOB_PARENT_ENVIRONMENT, dict(os.environ), private=True, sticky=False)
        run = _Run(
            job_id=job_id,
            launcher=job_launcher,
            meta=copy.deepcopy(job_meta),
            args=job_args,
            client=client,
            allocated_resource=allocated_resource,
            token=token,
            resource_manager=resource_manager,
            workspace=args.workspace,
            fl_ctx=fl_ctx,
            execution=_Execution(launch_id=uuid.uuid4().hex),
        )
        with self.lock:
            self._require_unregistered(job_id)
            # Scheduling retries can occur without any prior client execution.
            run.prior_attempt_incomplete = job_id in self._cpu_seen_job_launches
            self._cpu_seen_job_launches.add(job_id)
            self.runs[job_id] = run
        run.prior_attempt_incomplete |= _record_client_cpu_attempt(workspace, job_id, self.logger)

        run.monitor = threading.Thread(target=self._monitor, args=(run,), name=f"cj-monitor-{job_id}", daemon=True)
        try:
            run.monitor.start()
        except BaseException:
            with self.lock:
                if self.runs.get(job_id) is run:
                    retire_job_traffic(client.cell, job_id)
                    self.runs.pop(job_id)
            raise
        # The monitor launches. A launcher's own wait for the runtime to come up follows the publication of
        # its handle, so the answer does not wait for it.
        run.accepted.wait(self.launch_reply_wait)
        with self.lock:
            run.replied = True
            error = run.launch_error
        if error is not None:
            raise RuntimeError(f"job {job_id}: launch failed: {error}")

    def _require_unregistered(self, job_id) -> None:
        if job_id in self._deleting_runs:
            raise RuntimeError(f"job {job_id}: deletion in progress")
        if job_id in self.runs:
            raise RuntimeError(f"client app for job '{job_id}' is still registered")

    def _launch(self, run: _Run, ex: _Execution) -> bool:
        """Launch one execution. Returns whether the monitor has a runtime to supervise."""
        job_id = run.job_id
        with self.lock:
            stop = run.stop
        if stop is not None:
            return self._not_created(run, ex, f"stopped before launch: {stop.text}", cp_failure=False)

        fl_ctx = run.fl_ctx
        parent_args = fl_ctx.get_prop(FLContextKey.ARGS)
        error = None
        try:
            launch_option = f"{RequestHeader.CJ_LAUNCH_ID}={ex.launch_id}"
            job_args = dict(run.args)
            flag, options = job_args[JobProcessArgs.OPTIONS]
            job_args[JobProcessArgs.OPTIONS] = (flag, f"{options} {launch_option}")
            # Container launchers take their --set list from ARGS instead of JOB_PROCESS_ARGS.
            args = copy.copy(parent_args)
            args.set = [option for option in args.set if not option.startswith(f"{RequestHeader.CJ_LAUNCH_ID}=")]
            args.set.append(launch_option)
            # CP may have refreshed its registration while the previous allocation ran.
            for key, value in (
                (JobProcessArgs.AUTH_TOKEN, self.client.token),
                (JobProcessArgs.TOKEN_SIGNATURE, self.client.token_signature),
                (JobProcessArgs.SSID, self.client.ssid),
            ):
                job_args[key] = (job_args[key][0], value)
            fl_ctx.set_prop(FLContextKey.JOB_PROCESS_ARGS, job_args, private=True, sticky=False)
            fl_ctx.set_prop(FLContextKey.ARGS, args, private=True, sticky=False)
            if run.restart_handle is not None:
                fl_ctx.set_prop(FLContextKey.JOB_RESTART_HANDLE, run.restart_handle, private=True, sticky=False)
            # A launcher may wait after it created the runtime. It publishes the handle before
            # that wait, so that a stop can reach the runtime while the launcher is still busy.
            fl_ctx.set_prop(
                FLContextKey.JOB_HANDLE_CALLBACK,
                lambda handle: self._attach(run, ex, handle),
                private=True,
                sticky=False,
            )
            handle = launch_job(run.launcher, copy.deepcopy(run.meta), fl_ctx)
            if handle is None:
                raise RuntimeError(f"job launcher returned no job handle for job '{job_id}'")
            self._attach(run, ex, handle)
            self.logger.info(f"Launched job {job_id} with job launcher: {type(run.launcher)}")
            fl_ctx.set_prop(FLContextKey.JOB_META, run.meta, private=True, sticky=False)
            fl_ctx.get_engine().fire_event(EventType.AFTER_JOB_LAUNCH, fl_ctx)
        except BaseException as e:
            error = secure_format_exception(e)
        finally:
            fl_ctx.remove_prop(FLContextKey.JOB_HANDLE_CALLBACK)
            fl_ctx.remove_prop(FLContextKey.JOB_RESTART_HANDLE)
            fl_ctx.set_prop(FLContextKey.ARGS, parent_args, private=True, sticky=False)

        if error is None:
            return True
        with self.lock:
            created = ex.handle is not None
        if not created:
            return self._not_created(run, ex, error, cp_failure=True)
        # A runtime exists: it is killed now, observed until it is gone, and released like any other.
        self.logger.error(f"job {job_id}: launch failed: {error}")
        self._record_cp_stop(run, ClientEndReason.LAUNCH_FAILED, error)
        return True

    def _attach(self, run: _Run, ex: _Execution, handle: JobHandleSpec) -> None:
        with self.lock:
            if ex.handle is not None:
                if ex.handle is not handle:
                    raise RuntimeError("launcher published a different job handle")
                return
            ex.handle = handle
            self._start_cancel_if_due(run, time.monotonic())
        run.accepted.set()

    def _not_created(self, run: _Run, ex: _Execution, text: str, cp_failure: bool) -> bool:
        """A launch ended without a runtime: answer START_JOB with the error, or release the run.

        Exactly one of the two happens. The decision is taken under the lock, against the START_JOB handler
        that stops waiting: a handler that already answered OK left the run to the monitor. So did a run that
        had a runtime before: its start is accepted, whenever the handler gets to say so.
        """
        with self.lock:
            in_reply = not run.replied and not run.accepted.is_set()
            if in_reply:
                run.launch_error = text
                if self.runs.get(run.job_id) is run:
                    retire_job_traffic(self.client.cell, run.job_id)
                    self.runs.pop(run.job_id)
        run.accepted.set()
        self.logger.error(f"job {run.job_id}: no client job was launched: {text}")
        if not in_reply:
            if cp_failure:
                self._record_cp_stop(run, ClientEndReason.LAUNCH_FAILED, text)
            self._release(run, ex, None, "")
        return False

    def notify_job_status(self, job_id, job_status, launch_id, version, body) -> dict:
        """Takes a status notification of a client job process and answers it.

        STARTED and READY check the job process in. STOPPED is its terminal report: how its run ended, kept
        once per job process. A repeated notification gets the same answer.

        Args:
            job_id: the job_id
            job_status: ClientStatus.STARTED, READY or STOPPED
            launch_id: the id of the launch that the job process was started with
            version: the version that the job process runs, None when it stated none
            body: for STOPPED the cause that ended the run (outcome, reason, detail)

        Returns: the answer: JobStatusReplyKey.ACK with a JobStatusAck, and JobStatusReplyKey.DETAIL
        """

        def answer(ack: str, detail: str = "") -> dict:
            return {JobStatusReplyKey.ACK: ack, JobStatusReplyKey.DETAIL: detail}

        with self.lock:
            run = self.runs.get(job_id)
            if run is None:
                return answer(JobStatusAck.NOT_TRACKED, "no run registered for this job")
            ex = run.execution
            if launch_id != ex.launch_id:
                # A job process of an earlier launch, or one that was started without its launch id.
                return answer(JobStatusAck.NOT_TRACKED, "not the current execution")
            version_error = job_process_version_error(nvflare.__version__, version)
            if version_error:
                first = run.stop is None
                self._stop_by_client_parent(run, ClientEndReason.VERSION_MISMATCH, version_error)
            elif job_status in (ClientStatus.STARTED, ClientStatus.READY):
                ex.checked_in = True
                if job_status == ClientStatus.READY:
                    run.restart_attempts = 0
            elif job_status == ClientStatus.STOPPED:
                if ex.report is None:
                    ex.report = self._read_report(body)
                    ex.report_at = time.monotonic()
                    run.wake.set()
            else:
                return answer(JobStatusAck.REJECTED, "unknown status")
        if version_error:
            if first:
                self.logger.error(f"job {job_id}: client job rejected: {version_error}")
            return answer(JobStatusAck.REJECTED, version_error)
        return answer(JobStatusAck.ACCEPTED)

    @staticmethod
    def _read_report(body) -> CJReport:
        if isinstance(body, dict):
            outcome, reason, detail = body.get("outcome"), body.get("reason"), body.get("detail") or ""
            if outcome in _END_OUTCOMES and isinstance(reason, str) and reason and isinstance(detail, str):
                return CJReport(
                    outcome,
                    reported_text(reason, ProcessEndCause.MAX_DETAIL),
                    reported_text(detail, ProcessEndCause.MAX_DETAIL),
                )
        return CJReport(EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.RUNNER_FAILED, "invalid report")

    def _job_fqcn(self, job_id: str):
        return FQCN.join([self.client.cell.get_fqcn(), job_id])

    @staticmethod
    def _status(ex: _Execution) -> int:
        if ex.report is not None:
            return ClientStatus.STOPPED
        return ClientStatus.STARTED if ex.checked_in else ClientStatus.STARTING

    def check_status(self, job_id):
        """Checks the status of the running client.

        Args:
            job_id: the job_id

        Returns:
            A client status message
        """
        try:
            with self.lock:
                if job_id in self._finalizing_runs:
                    return get_status_message(ClientStatus.STOPPED)
                run = self.runs.get(job_id)
                if run is None:
                    return get_status_message(ClientStatus.NOT_STARTED)
                if run.unresolved_since is not None:
                    operation = "cleanup" if run.stop is not None else "observation"
                    return f"{operation} pending (age {time.monotonic() - run.unresolved_since:.0f}s)"
                return get_status_message(self._status(run.execution))
        except Exception as e:
            self.logger.error(f"check_status execution exception: {secure_format_exception(e)}.")
            secure_log_traceback()
            return "execution exception. Please try again."

    def get_run_info(self, job_id):
        """Gets the run information.

        Args:
            job_id: the job_id

        Returns:
            A dict of run information.
        """
        try:
            data = {}
            request = new_cell_message({}, data)
            return_data = self.client.cell.send_request(
                target=self._job_fqcn(job_id),
                channel=CellChannel.CLIENT_COMMAND,
                topic=AdminCommandNames.SHOW_STATS,
                request=request,
                optional=True,
                timeout=self.job_query_timeout,
            )
            return_code = return_data.get_header(MessageHeaderKey.RETURN_CODE)
            if return_code == ReturnCode.OK:
                run_info = return_data.payload
                return run_info
            else:
                return {}
        except Exception as e:
            self.logger.error(f"get_run_info execution exception: {secure_format_exception(e)}.")
            secure_log_traceback()
            return {"error": "no info collector. Please try again."}

    def get_errors(self, job_id):
        """Get the error information.

        Args:
            job_id: the job_id

        Returns:
            A dict of error information.
        """
        try:
            data = {"command": AdminCommandNames.SHOW_ERRORS, "data": {}}
            request = new_cell_message({}, data)
            return_data = self.client.cell.send_request(
                target=self._job_fqcn(job_id),
                channel=CellChannel.CLIENT_COMMAND,
                topic=AdminCommandNames.SHOW_ERRORS,
                request=request,
                optional=True,
                timeout=self.job_query_timeout,
            )
            return_code = return_data.get_header(MessageHeaderKey.RETURN_CODE)
            if return_code == ReturnCode.OK:
                errors_info = return_data.payload
                return errors_info
            else:
                return None
        except Exception as e:
            self.logger.error(f"get_errors execution exception: {secure_format_exception(e)}.")
            secure_log_traceback()
            return None

    def configure_job_log(self, job_id, config):
        """Configure the job log.

        Args:
            job_id: the job_id
            config: log config

         Returns:
            configure_job_log command message
        """
        try:
            request = new_cell_message({}, config)
            return_data = self.client.cell.send_request(
                target=self._job_fqcn(job_id),
                channel=CellChannel.CLIENT_COMMAND,
                topic=AdminCommandNames.CONFIGURE_JOB_LOG,
                request=request,
                optional=True,
                timeout=self.job_query_timeout,
            )
            return_code = return_data.get_header(MessageHeaderKey.RETURN_CODE)
            if return_code == ReturnCode.OK:
                return return_data.payload
            else:
                return f"failed to configure_job_log with return code: {return_code}"
        except Exception as e:
            err = f"configure_job_log execution exception: {secure_format_exception(e)}."
            self.logger.error(err)
            secure_log_traceback()
            return err

    def reset_errors(self, job_id):
        """Resets the error information.

        Args:
            job_id: the job_id
        """
        try:
            data = {"command": AdminCommandNames.RESET_ERRORS, "data": {}}
            request = new_cell_message({}, data)
            self.client.cell.fire_and_forget(
                targets=self._job_fqcn(job_id),
                channel=CellChannel.CLIENT_COMMAND,
                topic=AdminCommandNames.RESET_ERRORS,
                message=request,
                optional=True,
            )

        except Exception as e:
            self.logger.error(f"reset_errors execution exception: {secure_format_exception(e)}.")
            secure_log_traceback()

    def stop_job(self, job_id: str, reason: str) -> bool:
        """Record that a run has to end and tell its client job.

        The only stop entry, for a server request and for heartbeat cleanup alike. It never waits: the grace
        period and the kill belong to the run's monitor. The first reason is kept; a repeated request tells the
        client job again and retries a kill or an observation that has failed.

        Args:
            job_id: the job_id
            reason: why the run has to end

        Returns:
            Whether a run is registered for the job.
        """
        with self.lock:
            run = self.runs.get(job_id)
            if run is None:
                return False
            ex, now = run.execution, time.monotonic()
            first = run.stop is None
            if first:
                run.stop = _Stop(reason, ClientEndReason.STOP_REQUESTED, self._kill_time(ex, now))
            if ex.cancel is not None and ex.cancel.done.is_set():
                ex.cancel = None
            if ex.observe is not None and ex.observe.failed:
                ex.observe = None
            self._start_cancel_if_due(run, now)
            tell = ex.checked_in and ex.report is None and ex.cancel is None
            text = run.stop.text
            run.wake.set()
        if first:
            self.logger.info(f"job {job_id}: stop requested: {text}")
        if tell:
            try:
                self.client.cell.fire_and_forget(
                    targets=self._job_fqcn(job_id),
                    channel=CellChannel.CLIENT_COMMAND,
                    topic=AdminCommandNames.ABORT,
                    message=new_cell_message({}, {RequestHeader.REASON: text}),
                    optional=True,
                )
            except Exception as e:
                self.logger.warning(f"job {job_id}: cannot send abort: {secure_format_exception(e)}")
        return True

    def _kill_time(self, ex: _Execution, now: float) -> float:
        """When a stop that the server requested may kill the client job."""
        if ex.report is not None:
            # It ended by itself and is in its end sequence (handlers, log and result upload). That also
            # holds for a client job that failed to boot: it reports without having checked in.
            return max(now + self.stop_grace, ex.report_at + self.end_grace)
        if not ex.checked_in:
            return now  # nobody to tell
        return now + self.stop_grace

    def _start_cancel_if_due(self, run: _Run, now: float) -> None:
        """Start the kill when its time has come. The only place a terminate is started; the lock is held."""
        ex, stop = run.execution, run.stop
        if stop is None or ex.handle is None or ex.cancel is not None or now < stop.kill_at:
            return
        if ex.observe is not None and ex.observe.ok:
            return  # it has exited: never signal it
        if ex.cancel_since is None:
            ex.cancel_since = now
        ex.cancel = _Call(ex.handle.terminate, run.wake, f"cj-terminate-{run.job_id}")

    def _record_cp_stop(self, run: _Run, reason: str, text: str) -> None:
        """A stop that the client parent itself decided: the client job is killed now."""
        with self.lock:
            self._stop_by_client_parent(run, reason, text)

    def _stop_by_client_parent(self, run: _Run, reason: str, text: str) -> None:
        """Records a stop of the client parent's own. The first reason of a run is kept; the lock is held."""
        now = time.monotonic()
        if run.stop is None:
            run.stop = _Stop(text, reason, now)
        else:
            run.stop = replace(run.stop, kill_at=min(run.stop.kill_at, now))
        self._start_cancel_if_due(run, now)
        run.wake.set()

    def send_to_job(
        self,
        job_id,
        channel: str,
        topic: str,
        msg: CellMessage,
        timeout: float,
        optional=False,
    ) -> CellMessage:
        """Send a message to CJ

        Args:
            job_id: id of the job
            channel: message channel
            topic: message topic
            msg: the message to be sent
            timeout: how long to wait for reply
            optional: whether the message is optional

        Returns: reply from CJ

        """
        # send any serializable data to the job cell
        return self.client.cell.send_request(
            target=self._job_fqcn(job_id),
            channel=channel,
            topic=topic,
            request=msg,
            timeout=timeout,
            optional=optional,
        )

    def _monitor(self, run: _Run) -> None:
        """Own one run until its release: the only thread that launches, supervises, replaces and releases it."""
        while True:
            ex = run.execution
            if not self._launch(run, ex):
                return
            self.logger.info(f"run ({run.job_id}): waiting for child worker process to finish.")
            code = self._supervise_guarded(run, ex)
            why_not = self._replace(run, ex, code)
            if why_not is None:
                continue
            return self._release(run, ex, code, why_not)

    def _retry_interval(self, ex: _Execution) -> float:
        """Seconds after which a launcher call that failed or had no effect is made again."""
        interval = getattr(ex.handle, "poll_interval", None)
        if isinstance(interval, (int, float)) and not isinstance(interval, bool) and 0 < interval < math.inf:
            return interval
        return self.job_cleanup_poll_interval

    def _supervise_guarded(self, run: _Run, ex: _Execution):
        """Supervise one execution; the run is never left without its observer."""
        while True:
            try:
                return self._supervise(run, ex)
            except Exception as e:
                self.logger.error(f"job {run.job_id}: supervision failed: {secure_format_exception(e)}")
                secure_log_traceback(self.logger)
                self._mark_unresolved(run)
                run.wake.wait(self._retry_interval(ex))
                run.wake.clear()

    def _supervise(self, run: _Run, ex: _Execution):
        """Wait for one execution to end. Returns its code once the exit is confirmed and no kill is running.

        An event loop on run.wake: a pass that changes nothing sleeps until an event (a launcher call
        finished, a stop, a report) or a deadline that is still ahead. A failure that is already final while
        the exit of the client job is not confirmed is sent to the server from here.
        """
        job_id = run.job_id
        interval = self._retry_interval(ex)
        limit = self.job_launch_cleanup_timeout
        poll_retry_at = 0.0
        logged = set()

        def log_once(what: str, error: BaseException):
            if what not in logged:
                logged.add(what)
                self.logger.error(f"job {job_id}: {what}: {secure_format_exception(error)}")

        while True:
            now = time.monotonic()
            with self.lock:
                if ex.observe is not None and ex.observe.failed and now >= ex.observe.done_at + interval:
                    ex.observe = None
                if ex.observe is None:
                    ex.observe = _Call(ex.handle.wait, run.wake, f"cj-wait-{job_id}")
                exited = ex.observe.ok
                if (
                    not exited
                    and ex.cancel is not None
                    and ex.cancel.done.is_set()
                    and now >= ex.cancel.done_at + interval
                ):
                    ex.cancel = None  # it did not end the runtime: call it again
                self._start_cancel_if_due(run, now)
                observe, cancel, cancel_since, stop = ex.observe, ex.cancel, ex.cancel_since, run.stop
                early = self._early_outcome_due(run, ex, now)
            cancelling = cancel is not None and not cancel.done.is_set()
            if exited and not cancelling and now >= poll_retry_at:
                try:
                    code = ex.handle.poll()
                except Exception as e:
                    poll_retry_at = now + interval
                    log_once("cannot query CJ result", e)
                else:
                    # A confirmed exit is followed by the final message: nothing is told early any more.
                    self._resolved(run)
                    # Only an integer is an exit code; True would pass for code 1.
                    return JobReturnCode.UNKNOWN if isinstance(code, bool) else code
            if early is not None:
                # One attempt; the pass starts again with the time that it took.
                self._send_early_outcome(run, ex, early, interval)
                continue

            wake_at, unresolved = [], False
            if observe.failed:
                log_once("cannot observe CJ completion", observe.error)
                unresolved = True
                wake_at.append(observe.done_at + interval)
            if exited and not cancelling:
                unresolved = True
                wake_at.append(poll_retry_at)
            if cancel is not None:
                if not cancelling and not exited:
                    if cancel.error is not None:
                        log_once("cancellation failed", cancel.error)
                    wake_at.append(cancel.done_at + interval)  # it did not end the runtime: it is called again
                if cancelling or not exited:
                    # Lateness counts from the first terminate of the execution, not from a retry.
                    if now >= cancel_since + limit:
                        unresolved = True  # a terminate that is still running wakes the monitor when it ends
                    else:
                        wake_at.append(cancel_since + limit)
            elif stop is not None and not exited:
                wake_at.append(stop.kill_at)
            if not ex.early_sent and ex.early_retry_at > now:
                wake_at.append(ex.early_retry_at)
            if unresolved:
                self._mark_unresolved(run)
            run.wake.wait(min(wake_at) - now if wake_at else None)
            run.wake.clear()

    def _mark_unresolved(self, run: _Run) -> None:
        now = time.monotonic()
        with self.lock:
            if run.unresolved_since is not None:
                return
            run.unresolved_since = now
            run.reminded_at = now
            operation = "cleanup" if run.stop is not None else "observation"
        self.logger.critical(
            f"job {run.job_id}: {operation} unconfirmed (age 0s); retaining handle, admission resources and "
            "credentials. Background observation will continue; operator attention is required if cleanup remains "
            "pending. Do not remove the run or restart CP while its runtime is unresolved."
        )

    def _resolved(self, run: _Run) -> None:
        with self.lock:
            since = run.unresolved_since
            run.unresolved_since = None
            run.reminded_at = 0.0
        if since is not None:
            self.logger.info(
                f"job {run.job_id}: backend completion confirmed after {time.monotonic() - since:.0f}s "
                "of pending cleanup"
            )

    def _replace(self, run: _Run, ex: _Execution, code) -> Optional[str]:
        """Swap in a new execution for one that ended. Returns None when replaced, else why not. Never raises."""
        job_id = run.job_id
        try:
            why_not = self._why_not_replaced(run, ex, code)
            if why_not is None:
                with self.lock:
                    if run.stop is not None:
                        why_not = "stop requested"
                    else:
                        run.restart_attempts += 1
                        attempt = run.restart_attempts
                        run.prior_attempt_incomplete = True
                        run.restart_handle = ex.handle
                        run.execution = _Execution(uuid.uuid4().hex)
        except Exception as e:
            why_not = f"restart check failed: {secure_format_exception(e)}"
            self.logger.error(f"job {job_id}: {why_not}")
        if why_not is None:
            self.logger.info(f"job {job_id}: restarting CJ (attempt {attempt}/{self.max_cj_restart_failures})")
            try:
                # The next process must not inherit an earlier process's final
                # measurements if its own handoff is lost. A run that is not
                # replaced reports from this handoff, so it is kept until the swap.
                remove_terminal_handoff(Workspace.run_dir_path(run.workspace, job_id), expected_generation=ex.launch_id)
            except Exception as e:
                _log_resource_warning(
                    self.logger, f"could not retire prior resource handoff: {secure_format_exception(e)}"
                )
        return why_not

    def _why_not_replaced(self, run: _Run, ex: _Execution, code) -> Optional[str]:
        # A replacement cannot reconstruct an intermediate CJ's child-result receipts.
        if not run.fl_ctx.get_prop(ReservedKey.IS_LEAF, True):
            return "not a leaf site"
        if not self.max_cj_restart_failures:
            return "restart is disabled"
        with self.lock:
            stop, report, attempts = run.stop, ex.report, run.restart_attempts
        if stop is not None:
            return "stop requested"
        if not self._may_be_replaced(report, code):
            if report is not None:
                return f"the client job reported the end of its run ({report.reason})"
            return f"exit code {code} is not restartable"
        if attempts >= self.max_cj_restart_failures:
            self.logger.error(f"job {run.job_id}: exhausted {attempts} consecutive failed CJ restarts")
            return f"exhausted {attempts} consecutive failed restarts"
        if ex.handle.can_restart() is not True:
            return "the launcher did not confirm that the previous runtime is gone"
        return None

    @staticmethod
    def _may_be_replaced(report: Optional[CJReport], code) -> bool:
        """Whether a replacement may continue the job of a client job that ended this way.

        What the client job said about its end decides. Its exit code counts only when it said nothing.
        """
        if report is not None:
            return report.reason in ClientEndReason.RECOVERABLE
        return code in _RESTARTABLE_CODES

    def _final_outcome(
        self, report: Optional[CJReport], stop: Optional[_Stop], code, checked_in: bool, why_not: str
    ) -> Tuple[str, str, str]:
        """How the run ended on this site: (EndOutcome, ClientEndReason, detail).

        The report of the client job, else the stop, else the class of the code its handle ended with.
        """
        if report is not None:
            outcome, reason, detail = report.outcome, report.reason, report.detail
        elif stop is not None:
            requested = stop.reason == ClientEndReason.STOP_REQUESTED
            outcome = EndOutcome.ABORTED if requested else EndOutcome.EXECUTION_EXCEPTION
            reason, detail = stop.reason, stop.text
        else:
            outcome = EndOutcome.EXECUTION_EXCEPTION
            reason = {
                ProcessExitCode.INFRASTRUCTURE_ERROR: ClientEndReason.INFRA_LOST,
                JobReturnCode.ABORTED: ClientEndReason.INFRA_LOST,
                ProcessExitCode.UNSAFE_COMPONENT: ClientEndReason.UNSAFE_JOB,
                ProcessExitCode.CONFIG_ERROR: ClientEndReason.CONFIG_ERROR,
            }.get(code, ClientEndReason.CRASHED)
            if code == JobReturnCode.SUCCESS:
                detail = "client job exited without reporting its outcome"
            else:
                detail = f"client job ended without a report (code {code})"
            if not checked_in:
                detail += " before check-in"
        if why_not and stop is None and self._may_be_replaced(report, code):
            detail = f"{detail}; not replaced: {why_not}" if detail else f"not replaced: {why_not}"
        return outcome, reason, detail[: ProcessEndCause.MAX_DETAIL]

    @staticmethod
    def _outcome_message(job_id: str, outcome: Tuple[str, str, str], final: bool, code) -> dict:
        """The message that tells the server how the run ended on this site.

        Args:
            code: what the job handle returned for the client job that ended; None while the client job
                still exists and for a run that never had one. It is there for an operator who reads the
                message: the server acts on the outcome and the reason only. A handle may return anything:
                only a number is sent.
        """
        result, reason, detail = outcome
        return {
            JobOutcomeMsgKey.JOB_ID: job_id,
            JobOutcomeMsgKey.OUTCOME: result,
            JobOutcomeMsgKey.REASON: reason,
            JobOutcomeMsgKey.DETAIL: detail,
            JobOutcomeMsgKey.FINAL: final,
            JobOutcomeMsgKey.CODE: code if isinstance(code, int) else None,
        }

    def _send_outcome(self, job_id: str, payload: dict) -> Tuple[bool, Optional[dict]]:
        """Makes one attempt to send an outcome message to the server.

        Returns: (settled, reply). settled: the server answered or refused the message, or it cannot be asked
            any more, so that another attempt cannot help. reply: the payload of the server's answer, else None.
        """
        try:
            reply = self.client.send_request_before_shutdown(
                target=FQCN.ROOT_SERVER,
                channel=CellChannel.SERVER_MAIN,
                topic=CellChannelTopic.REPORT_JOB_OUTCOME,
                request=new_cell_message(headers={}, payload=payload),
                timeout=self.job_query_timeout,
                optional=True,
            )
        except Exception as e:
            self.logger.error(f"could not report outcome of job {job_id}: {secure_format_exception(e)}")
            return True, None
        if reply is None:
            # Shutdown invalidates the site token. The server's client-quit/dead-client
            # path resolves any outcome still pending after communication stops.
            self.logger.info(f"not reporting outcome of job {job_id}: client communication has stopped")
            return True, None
        return_code = reply.get_header(MessageHeaderKey.RETURN_CODE)
        if return_code == ReturnCode.OK:
            return True, reply.payload if isinstance(reply.payload, dict) else {}
        self.logger.error(f"could not report outcome of job {job_id}: {return_code}")
        return return_code not in _OUTCOME_NOT_DELIVERED, None

    def _early_outcome_due(self, run: _Run, ex: _Execution, now: float) -> Optional[Tuple[str, str, str]]:
        """The outcome to tell the server while the client job still exists, when it is time to; the lock is held.

        A failure is told early once it is final: the client job reported a failure that no replacement can
        continue, or the client parent itself stopped the run.
        """
        if ex.early_sent or now < ex.early_retry_at:
            return None
        report, stop = ex.report, run.stop
        if report is not None:
            final = report.outcome == EndOutcome.EXECUTION_EXCEPTION and not self._may_be_replaced(report, None)
        else:
            final = stop is not None and stop.reason != ClientEndReason.STOP_REQUESTED
        return self._final_outcome(report, stop, None, ex.checked_in, "") if final else None

    def _send_early_outcome(self, run: _Run, ex: _Execution, outcome: Tuple[str, str, str], retry_after: float):
        """Makes one attempt to tell the server an outcome that is final before the client job is gone."""
        job_id = run.job_id
        settled, _ = self._send_outcome(job_id, self._outcome_message(job_id, outcome, final=False, code=None))
        if settled:
            ex.early_sent = True
            self.logger.info(f"job {job_id}: reported that the client job ended its run: {outcome[1]}")
        else:
            ex.early_retry_at = time.monotonic() + retry_after

    def _send_final_outcome(self, run: _Run, payload: dict) -> Optional[dict]:
        """Sends the last outcome message of a run. Returns the payload of the server's answer, else None."""
        for wait in (*_FINAL_OUTCOME_RETRY_WAITS, None):
            settled, reply = self._send_outcome(run.job_id, payload)
            if settled:
                return reply
            if wait is not None:
                run.wake.wait(wait)
                run.wake.clear()
        return None

    def _release(self, run: _Run, ex: _Execution, code, why_not: str) -> None:
        """Give up what the run holds and tell the server how it ended."""
        job_id, client, fl_ctx = run.job_id, run.client, run.fl_ctx
        with self.lock:
            # Removing the exact registration is the sole release commit point.
            if self.runs.get(job_id) is not run:
                return
            self.runs.pop(job_id)
            self._finalizing_runs.add(job_id)
            # Fence the directory until credentials and outcome handling finish.
            self._deleting_runs.add(job_id)
            report, stop, checked_in = ex.report, run.stop, ex.checked_in
        try:
            if run.allocated_resource:
                try:
                    run.resource_manager.free_resources(
                        resources=run.allocated_resource, token=run.token, fl_ctx=client.engine.new_context()
                    )
                except Exception as e:
                    self.logger.critical(
                        f"job {job_id}: runtime completed but admission release failed; operator reconciliation required: "
                        f"{secure_format_exception(e)}"
                    )
            try:
                remove_job_cert(Workspace.run_dir_path(run.workspace, job_id))
            except OSError as e:
                self.logger.critical(
                    f"job {job_id}: runtime completed but credential removal failed; operator reconciliation required: "
                    f"{secure_format_exception(e)}"
                )
            try:
                outcome = self._final_outcome(report, stop, code, checked_in, why_not)
            except Exception as e:
                self.logger.error(f"job {job_id}: outcome could not be determined: {secure_format_exception(e)}")
                outcome = (
                    EndOutcome.EXECUTION_EXCEPTION,
                    ClientEndReason.CRASHED,
                    "outcome could not be determined",
                )

            not_replaced = f"; not replaced: {why_not}" if why_not else ""
            self.logger.info(
                f"run ({job_id}): child worker process finished with RC {code}: "
                f"{outcome[0]} / {outcome[1]}{not_replaced}"
            )
            if report is not None and code not in (None, JobReturnCode.SUCCESS):
                self.logger.warning(f"job {job_id}: client job exited with code {code} after reporting {outcome[1]}")

            # Every run tells the server how it ended, success included.
            payload = self._outcome_message(job_id, outcome, final=True, code=code)
            participant_summary = None
            try:
                participant_summary = _build_participant_resource_report(
                    job_id=job_id,
                    participant_name=client.client_name,
                    workspace=run.workspace,
                    logger=self.logger,
                    expected_generation=ex.launch_id,
                    prior_attempt_incomplete=run.prior_attempt_incomplete,
                )
            except Exception as e:
                _log_resource_warning(
                    self.logger,
                    f"could not prepare resource statistics for job {job_id}: {secure_format_exception(e)}",
                )
            if participant_summary is not None:
                payload[JobOutcomeMsgKey.RESOURCE_REPORT] = {
                    JobOutcomeMsgKey.PARTICIPANT_SUMMARY: participant_summary,
                }
            reply = self._send_final_outcome(run, payload)
            if reply is not None:
                report_status = reply.get(JobOutcomeMsgKey.RESOURCE_REPORT_STATUS)
                if report_status in _RESOURCE_REPORT_SETTLED:
                    if _remove_cpu_attempt_marker(run.workspace, job_id):
                        with self.lock:
                            self._cpu_seen_job_launches.discard(job_id)
                elif report_status:
                    _log_resource_warning(
                        self.logger,
                        f"resource statistics for job {job_id} were not accepted: {report_status}",
                    )

            self.logger.debug(f"run ({job_id}): child worker resources freed.")
            engine = fl_ctx.get_engine()
            fl_ctx.set_prop(FLContextKey.CURRENT_JOB_ID, job_id, private=True, sticky=False)
            fl_ctx.set_prop(FLContextKey.CLIENT_NAME, client.client_name, private=True, sticky=False)
            engine.fire_event(EventType.JOB_COMPLETED, fl_ctx)
            self.logger.debug(f"Fired event JOB_COMPLETED {EventType.JOB_COMPLETED}")
        except Exception as e:
            self.logger.error(f"job {job_id}: release did not complete: {secure_format_exception(e)}")
            secure_log_traceback(self.logger)
        finally:
            with self.lock:
                retire_job_traffic(client.cell, job_id)
                self._finalizing_runs.discard(job_id)
                self._deleting_runs.discard(job_id)

    def delete_run(self, job_id, job_dir):
        """Remove files only after the client parent has released the run."""
        with self.lock:
            if job_id in self.runs:
                raise RuntimeError(f"job {job_id}: still registered; cannot delete an owned run")
            if job_id in self._deleting_runs:
                raise RuntimeError(f"job {job_id}: deletion in progress")
            self._deleting_runs.add(job_id)
        try:
            if os.path.exists(job_dir):
                shutil.rmtree(job_dir)
        finally:
            with self.lock:
                self._deleting_runs.discard(job_id)

    def get_run_processes_keys(self):
        now = time.monotonic()
        reminders = []
        with self.lock:
            for job_id, run in self.runs.items():
                since = run.unresolved_since
                if since is not None and now - run.reminded_at >= _CLEANUP_REMINDER_INTERVAL:
                    run.reminded_at = now
                    reminders.append((job_id, now - since, "cleanup" if run.stop is not None else "observation"))
            jobs = list(self.runs) + sorted(self._finalizing_runs.difference(self.runs))
        for job_id, age, operation in reminders:
            self.logger.warning(
                f"job {job_id}: {operation} still pending (age {age:.0f}s); admission resources and credentials remain held. "
                "Check the backend; operator attention is required if it cannot confirm completion."
            )
        return jobs
