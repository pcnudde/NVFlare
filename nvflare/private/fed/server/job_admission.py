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

"""Job admission: takes a queued job to its sites and starts its job processes.

``JobAdmission`` asks the scheduler for the next job, claims it in the job store and takes it through the
admission steps of its job record. ``deploy_job`` unpacks the job's apps on the server, issues the job credentials
and asks the client sites to deploy their app. ``launch_server_job`` starts the server job process of a deployed
job through the job launcher.
"""

import copy
import json
import logging
import os
import shlex
import shutil
import threading
import uuid
from enum import Enum
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from nvflare.apis.app_validation import AppValidationKey
from nvflare.apis.client import Client
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import (
    AdminCommandNames,
    ConnPropKey,
    FLContextKey,
    SecureTrainConst,
    SiteType,
    SystemComponents,
)
from nvflare.apis.fl_context import FLContext
from nvflare.apis.job_def import ALL_SITES, Job, JobMetaKey, RunStatus
from nvflare.apis.job_launcher_spec import JobHandleSpec, JobLauncherSpec, JobProcessArgs, JobReturnCode
from nvflare.apis.job_scheduler_spec import DispatchInfo
from nvflare.apis.utils.fl_context_utils import generate_log_message
from nvflare.apis.workspace import Workspace
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.f3.cellnet.identity import get_cert_common_name_from_file
from nvflare.lighter.tool_consts import NVFLARE_SIG_FILE
from nvflare.lighter.utils import verify_folder_signature
from nvflare.private.admin_defs import Message, MsgHeader, ReturnCode
from nvflare.private.defs import AUTH_CLIENT_NAME_FOR_SJ, RequestHeader, TrainingTopic
from nvflare.private.fed.resource_stats.handoff import LAUNCH_GENERATION_OPTION
from nvflare.private.fed.server.admin import check_client_replies
from nvflare.private.fed.server.job_archive import archive_meta
from nvflare.private.fed.server.job_record import (
    ArchiveState,
    Claimed,
    ClientsStarted,
    Commit,
    Deploy,
    Deployed,
    Done,
    Drop,
    EndCause,
    JobRecord,
    LaunchSJ,
    Site,
    SJHandlePublished,
    SJLaunched,
    StartClients,
    Started,
    StepFailed,
    Unwind,
    Unwound,
)
from nvflare.private.fed.server.message_send import ClientReply
from nvflare.private.fed.utils.app_deployer import AppDeployer
from nvflare.private.fed.utils.end_cause import ProcessEndCause
from nvflare.private.fed.utils.fed_utils import (
    extract_participants,
    get_job_launcher,
    require_signed_jobs,
    set_message_security_data,
)
from nvflare.private.fed.utils.job_cert_utils import (
    JobCertError,
    load_job_cert_issuer,
    pack_job_cert_header,
    remove_job_cert,
    write_job_cert,
)
from nvflare.private.fed.utils.reported_text import reported_text
from nvflare.security.logging import secure_format_exception, secure_log_traceback

logger = logging.getLogger(__name__)

# Seconds
ADMISSION_RETRY_INTERVAL = 1.0  # until the scheduler is asked again while jobs wait that it did not hand out
ADMISSION_IDLE_RESCAN = 30.0  # until the job store is read again when nothing told admission to look


def _make_deploy_message(job: Job, app_data, app_name, fl_ctx: FLContext) -> Message:
    message = Message(topic=TrainingTopic.DEPLOY, body=app_data)
    message.set_header(RequestHeader.REQUIRE_AUTHZ, "true")

    message.set_header(RequestHeader.ADMIN_COMMAND, AdminCommandNames.SUBMIT_JOB)
    message.set_header(RequestHeader.JOB_ID, job.job_id)
    message.set_header(RequestHeader.APP_NAME, app_name)

    set_message_security_data(message, job, fl_ctx)
    return message


def deploy_job(
    job: Job,
    sites: dict,
    fl_ctx: FLContext,
    *,
    workspace_root: str,
    job_cert_valid_days: int,
    fire_event: Callable[[str, FLContext], None],
) -> Tuple[Set[str], Dict[str, str], List[Client]]:
    """Deploys the apps of a job: on the server, and on the scheduled client sites that the apps name.

    Whether the job can run without the sites that failed is not decided here.

    Args:
        job: job to be deployed
        sites: the scheduled sites, by name
        fl_ctx: FLContext
        workspace_root: root folder of the server workspace
        job_cert_valid_days: validity of the job credentials issued for a secure job
        fire_event: fires a deploy event on behalf of the caller

    Returns: (names of the client sites that deployed their app, error text of each client site that did not,
        the registered clients that were asked)

    Raises:
        RuntimeError: the server app or the job credentials could not be deployed
    """
    engine = fl_ctx.get_engine()
    run_number = job.job_id
    fl_ctx.set_prop(FLContextKey.JOB_RUN_NUMBER, run_number)
    workspace = Workspace(root_dir=workspace_root, site_name=SiteType.SERVER)

    client_deploy_requests = {}
    asked_clients = {}
    failed = {}
    deploy_detail = []
    fl_ctx.set_prop(FLContextKey.JOB_DEPLOY_DETAIL, deploy_detail)

    job_cert_issuer = None
    if fl_ctx.get_prop(FLContextKey.SECURE_MODE, False):
        # secure jobs run only on per-job credentials: a missing or expiring job CA fails the deploy
        try:
            job_cert_issuer = load_job_cert_issuer(workspace.get_startup_kit_dir())
        except JobCertError as e:
            deploy_detail.append(f"server: {e}")
            raise RuntimeError(f"cannot issue job credentials: {e}") from e

    for app_name, participants in job.get_deployment().items():
        app_data = job.get_application(app_name, fl_ctx)
        participants = extract_participants(participants)

        if len(participants) == 1 and participants[0].upper() == ALL_SITES:
            participants = [SiteType.SERVER]
            participants.extend([client.name for client in engine.get_clients()])

        client_sites = []
        for p in participants:
            if p == SiteType.SERVER:
                fire_event(EventType.DEPLOY_JOB_TO_SERVER, fl_ctx)
                app_deployer = AppDeployer()
                err = app_deployer.deploy(
                    app_name=app_name,
                    workspace=workspace,
                    job_id=job.job_id,
                    job_meta=job.meta,
                    app_data=app_data,
                    fl_ctx=fl_ctx,
                )
                if err:
                    deploy_detail.append(f"server: {err}")
                    raise RuntimeError(f"Failed to deploy app '{app_name}': {err}")

                app_path = workspace.get_app_dir(job.job_id)
                root_ca_path = os.path.join(workspace.get_startup_kit_dir(), "rootCA.pem")
                sig_file = os.path.join(app_path, NVFLARE_SIG_FILE)
                if os.path.exists(sig_file):
                    if not verify_folder_signature(app_path, root_ca_path):
                        err = "job signature verification failed"
                        deploy_detail.append(f"server: {err}")
                        raise RuntimeError(f"Failed to verify app '{app_name}': {err}")
                elif require_signed_jobs(workspace):
                    err = "unsigned job rejected — require_signed_jobs is enabled"
                    deploy_detail.append(f"server: {err}")
                    raise RuntimeError(f"UNSIGNED_JOB_REJECTED: {err}")

                logger.info(
                    generate_log_message(fl_ctx, f"Application {app_name} deployed to the server for job: {run_number}")
                )
                deploy_detail.append("server: OK")
            else:
                if p in sites:
                    client_sites.append(p)

        if client_sites:
            fire_event(EventType.DEPLOY_JOB_TO_CLIENT, fl_ctx)
            clients, unregistered = engine.validate_targets(client_sites)
            for name in unregistered:
                failed[name] = "the client is not registered"
                deploy_detail.append(f"{name}: not registered")

            # each site receives only its own job credential, so the deploy message is per site
            # (the app bytes stay shared). c.name equals the CN of the client's registered
            # cert (registration enforces CN == client name)
            job_creds = {}
            if job_cert_issuer:
                site_owners = {c.name: c.get_fqcn() or c.name for c in clients}
                job_creds = job_cert_issuer.issue_many(site_owners, job.job_id, job_cert_valid_days)

            for c in clients:
                assert isinstance(c, Client)
                asked_clients[c.token] = c
                client_request = _make_deploy_message(job, app_data, app_name, fl_ctx)
                if c.name in job_creds:
                    client_request.set_header(RequestHeader.JOB_CERT, pack_job_cert_header(*job_creds[c.name]))
                client_deploy_requests[c.token] = client_request

            display_sites = ",".join(c.name for c in clients)
            logger.info(
                generate_log_message(
                    fl_ctx, f"App {app_name} to be deployed to the clients: {display_sites} for run: {run_number}"
                )
            )

    if job_cert_issuer:
        # write the SJ credential only after all apps are deployed: AppDeployer wipes the
        # run dir. The SJ cert must present the CN of the site's server cert — that is the
        # identity peers expect for server FQCNs (fl_ctx.get_identity_name() is the literal
        # "server")
        server_cert_path = fl_ctx.get_prop(FLContextKey.SERVER_CONFIG)[0][SecureTrainConst.SSL_CERT]
        server_cn = get_cert_common_name_from_file(server_cert_path)
        cert_pem, key_pem = job_cert_issuer.issue(server_cn, job.job_id, FQCN.ROOT_SERVER, job_cert_valid_days)
        write_job_cert(workspace.get_run_dir(job.job_id), cert_pem, key_pem)

    if client_deploy_requests:
        admin_server = engine.server.admin_server
        client_token_to_reply = admin_server.send_requests_and_get_reply_dict(
            client_deploy_requests, timeout_secs=admin_server.timeout
        )
        for client_token, client in asked_clients.items():
            client_name = client.name
            reply = client_token_to_reply.get(client_token)
            if not reply:
                failed[client_name] = "no reply (deployment timeout)"
            elif reply.get_header(MsgHeader.RETURN_CODE, ReturnCode.OK) != ReturnCode.OK:
                failed[client_name] = _error_text(reply)
            deploy_detail.append(f"{client_name}: {failed.get(client_name, 'OK')}")

    clients = list(asked_clients.values())
    return {client.name for client in clients if client.name not in failed}, failed, clients


def launch_server_job(job: Job, fl_ctx: FLContext) -> Tuple[JobHandleSpec, str]:
    """Launch the server job process of a deployed job.

    Args:
        job: job whose server app is deployed in the workspace
        fl_ctx: FLContext

    Returns:  job handle, launch generation that the resource report of this server job process carries

    """
    workspace_obj: Workspace = fl_ctx.get_prop(FLContextKey.WORKSPACE_OBJECT)
    job_id = job.job_id
    meta_file = workspace_obj.get_job_meta_path(job_id)
    if not os.path.exists(meta_file):
        raise RuntimeError(f"missing deployed job metadata file for server job '{job_id}': {meta_file}")
    with open(meta_file) as f:
        deployed_job_meta = json.load(f)

    # AppDeployer records the site-local authorization decision only in the
    # deployed metadata. Keep the persisted job-store metadata immutable and
    # pass the locally derived BYOC marker to launcher selection and launch.
    job_meta = copy.deepcopy(job.meta)
    if deployed_job_meta.get(AppValidationKey.BYOC) is True:
        job_meta[AppValidationKey.BYOC] = True
    else:
        job_meta.pop(AppValidationKey.BYOC, None)

    job_launcher: JobLauncherSpec = get_job_launcher(job_meta, fl_ctx)

    # Job process args are the same for all job launchers! Letting each job launcher compute the job
    # args would be error-prone and would require access to internal server components (
    # e.g. cell, server, etc.), which violates component layering.
    #
    # We prepare job process args here and save the prepared result in the fl_ctx.
    # This way, the job launcher won't need to compute these args again.
    # The job launcher will only need to use the args properly to launch the job process!
    #
    # Each arg is a tuple of (arg_option, arg_value).
    # Note that the arg_option is fixed for each arg, and is not launcher specific!
    # use a copy of args; otherwise the args will keep adding command options!
    parent_args = fl_ctx.get_prop(FLContextKey.ARGS)
    args = copy.deepcopy(parent_args)
    args.set = [option for option in args.set if not option.startswith(f"{LAUNCH_GENERATION_OPTION}=")]
    generation = uuid.uuid4().hex
    args.set.append(f"{LAUNCH_GENERATION_OPTION}={generation}")
    server = fl_ctx.get_prop(FLContextKey.SITE_OBJ)
    app_root = workspace_obj.get_app_dir(job_id)
    cell = server.cell
    args.set.append("print_conf=True")
    command_options = shlex.join(args.set)

    # create token and signature for SJ
    token = job_id  # use the run_number as the auth token
    client_name = AUTH_CLIENT_NAME_FOR_SJ
    signature = server.sign_auth_token(client_name, token)

    job_args = {
        JobProcessArgs.JOB_ID: ("-n", job_id),
        JobProcessArgs.EXE_MODULE: ("-m", "nvflare.private.fed.app.server.runner_process"),
        JobProcessArgs.WORKSPACE: ("-m", args.workspace),
        JobProcessArgs.STARTUP_CONFIG_FILE: ("-s", "fed_server.json"),
        JobProcessArgs.APP_ROOT: ("-r", app_root),
        JobProcessArgs.AUTH_TOKEN: ("-t", token),
        JobProcessArgs.TOKEN_SIGNATURE: ("-ts", signature),
        JobProcessArgs.PARENT_URL: ("-p", str(cell.get_internal_listener_url())),
        JobProcessArgs.ROOT_URL: ("-u", str(cell.get_root_url_for_child())),
        JobProcessArgs.SSID: ("--ssid", str(server.ssid)),
        JobProcessArgs.OPTIONS: ("--set", command_options),
    }

    # Pass the parent's listener connection-security mode through to the
    # launched runner so its short-lived bootstrap CellNet child can connect
    # back with the same transport/security settings before the normal job
    # cell is created.
    params = cell.get_internal_listener_params()
    if params:
        parent_conn_sec = params.get(ConnPropKey.CONNECTION_SECURITY)
        if parent_conn_sec:
            job_args[JobProcessArgs.PARENT_CONN_SEC] = ("--parent_conn_sec", parent_conn_sec)

    fl_ctx.set_prop(key=FLContextKey.JOB_PROCESS_ARGS, value=job_args, private=True, sticky=False)
    # Override only this context, leaving the parent's sticky arguments intact.
    fl_ctx.remove_prop(FLContextKey.ARGS, force_removal=True)
    fl_ctx.set_prop(FLContextKey.ARGS, args, private=True, sticky=False)
    try:
        job_handle = job_launcher.launch_job(job_meta, fl_ctx)
        if job_handle is None:
            raise RuntimeError(f"job launcher returned no job handle for job '{job_id}'")
    finally:
        fl_ctx.set_prop(FLContextKey.ARGS, parent_args, private=True, sticky=False)
    logger.info(f"Launch job_id: {job.job_id}  with job launcher: {type(job_launcher)} ")
    return job_handle, generation


def read_exit_code(job_id: str, handle: JobHandleSpec) -> Optional[int]:
    """Returns the exit code that the handle of a server job process gives; None when it gives none.

    Only an integer is an exit code. The handle of a custom launcher may return anything: any other value is
    read as no code, as in the outcome message of a client job, so that nothing but a number reaches the job
    record and the job store.
    """
    code = handle.poll()
    if isinstance(code, int) and not isinstance(code, bool):
        return None if code == JobReturnCode.UNKNOWN else code
    if code is not None:
        logger.warning(
            f"job {job_id}: the handle of the server job returned an exit code that is no integer "
            f"({type(code).__name__}: {code!r:.80}): the exit code is not known"
        )
    return None


def send_to_sites(engine, sites: Iterable[str], request: Message) -> None:
    """Sends an admin request to those of the sites that have a session now. Replies are not waited for."""
    requests = {}
    for name in sites:
        client = engine.get_client_from_name(name)
        if client is not None and client.token:
            requests[client.token] = request
    if requests:
        with engine.new_context() as fl_ctx:
            engine.server.admin_server.send_requests(requests, fl_ctx, timeout_secs=0.0, optional=True)


def claim_meta(job: Job) -> dict:
    """Returns the job meta that is stored with the claim of a job.

    Every key that describes one run of the job starts anew, so that nothing an earlier claim of the job left
    behind is taken for the state of this run. The schedule keys are those the scheduler set on the job.
    """
    schedule_keys = (JobMetaKey.SCHEDULE_COUNT, JobMetaKey.LAST_SCHEDULE_TIME, JobMetaKey.SCHEDULE_HISTORY)
    return {
        JobMetaKey.END_CAUSE.value: None,
        JobMetaKey.SJ_EXIT.value: None,
        **archive_meta(ArchiveState.NONE),
        **{key.value: job.meta[key.value] for key in schedule_keys if key.value in job.meta},
    }


def _error_text(reply: Message) -> str:
    """Returns what a site says with its refusal, as one line of at most ``ProcessEndCause.MAX_DETAIL`` characters.

    The text is the site's: it is cut and flattened here, before it is logged, kept in the job record, stored
    with the job or sent to the server job.
    """
    body = reply.body
    text = body if isinstance(body, str) and body else f"return code {reply.get_header(MsgHeader.RETURN_CODE)}"
    return reported_text(text, ProcessEndCause.MAX_DETAIL)


def _sort_start_replies(
    job_id: str, sites: Sequence[str], replies: List[ClientReply]
) -> Tuple[Set[str], Dict[str, str], Set[str]]:
    """Sorts the sites that were asked to start a job by their reply.

    Returns: (sites that started the job, error text of each site that refused, sites that did not answer).
        A site that has no session, and so was not asked, did not answer.
    """
    replies_by_site = {reply.client_name: reply for reply in replies}
    started, refused, silent = set(), {}, set()
    for site in sites:
        reply = replies_by_site.get(site)
        if reply is None:
            silent.add(site)
            continue
        try:
            unanswered = check_client_replies([reply], [site], f"start job ({job_id})")
        except RuntimeError:
            refused[site] = _error_text(reply.reply)
            continue
        if unanswered:
            silent.add(site)
        else:
            started.add(site)
    return started, refused, silent


class PassResult(Enum):
    """What an admission pass found, which decides when the next pass runs."""

    ADMITTED = 1  # a job was taken from the queue: look for the next one at once
    PENDING = 2  # jobs wait that the scheduler did not hand out: ask it again soon
    IDLE = 3  # nothing to admit until a job is stored or a site connects


class JobAdmission:
    def __init__(self, runner):
        """Takes queued jobs, one at a time, from the job store to their running job processes.

        A job is claimed by a record in the runner's registry followed by the write of its DISPATCHED status;
        from then on every step (deploy, launch of the server job process, start of the client job processes,
        the write of the RUNNING status) ends with an event to the record, whose reply is the next step. A
        stop that reaches the record meanwhile, and a failing step, turn the next step into the unwind.

        Args:
            runner: the JobRunner that owns the registry, the engine and the resource statistics
        """
        self._runner = runner
        self._fl_ctx = None
        self._wake = threading.Event()
        self._steps = {
            Deploy: self._deploy,
            LaunchSJ: self._launch_sj,
            StartClients: self._start_clients,
            Commit: self._commit,
            Unwind: self._unwind,
        }

    def start(self, fl_ctx: FLContext) -> None:
        """Starts the admission thread.

        Args:
            fl_ctx: the context that every admission pass works with
        """
        self._fl_ctx = fl_ctx
        self._runner._spawn("job-admission", self._loop)

    def wake(self) -> None:
        """Makes the admission thread look for a job to admit now."""
        self._wake.set()

    def _loop(self) -> None:
        while True:
            result = self._guarded_pass()
            if result is not PassResult.ADMITTED:
                self._wake.wait(ADMISSION_RETRY_INTERVAL if result is PassResult.PENDING else ADMISSION_IDLE_RESCAN)
                self._wake.clear()

    def _guarded_pass(self) -> PassResult:
        try:
            return self._pass()
        except Exception as e:
            logger.error(f"job admission pass failed: {secure_format_exception(e)}")
            secure_log_traceback(logger)
            return PassResult.PENDING

    def _pass(self) -> PassResult:
        """Admits at most one job."""
        runner, fl_ctx = self._runner, self._fl_ctx
        engine, scheduler = runner.engine, runner.scheduler
        # First, whatever ends the pass: no site is connected when a server starts, and admission can be closed.
        runner.retry_unreconciled(fl_ctx)
        if not runner.registry.accepts_claims() or scheduler is None or not engine.get_clients():
            return PassResult.IDLE
        job_manager = self._job_manager()
        candidates = job_manager.get_jobs_to_schedule(fl_ctx)
        if not candidates:
            return PassResult.IDLE
        job, sites = scheduler.schedule_job(job_manager=job_manager, job_candidates=candidates, fl_ctx=fl_ctx)
        if not job:
            return PassResult.PENDING
        self._admit(job, sites, fl_ctx)
        return PassResult.ADMITTED

    def _admit(self, job: Job, sites: Dict[str, DispatchInfo], fl_ctx: FLContext) -> None:
        runner, job_id = self._runner, job.job_id
        logger.info(f"Got the job: {job_id} from the scheduler to run")
        fl_ctx.set_prop(FLContextKey.CURRENT_JOB_ID, job_id, sticky=False)
        # The detail of the job before this one is replaced: a reserved, sticky prop cannot be removed.
        fl_ctx.set_prop(FLContextKey.JOB_DEPLOY_DETAIL, [])
        client_sites = [name for name in sites if name != SiteType.SERVER]
        record = JobRecord(job=job, sites={name: Site(name, sites[name]) for name in client_sites})
        if not runner.registry.begin_claim(record):
            logger.info(f"Job: {job_id} is not admitted: the server takes no job any more")
            self._cancel_reservations(job_id, sites, client_sites, fl_ctx)
            return

        claimed = False
        try:
            # The record is in the registry before the status is written, so a stop cannot miss the job.
            claimed = self._job_manager().transition_status(
                job_id, RunStatus.SUBMITTED, RunStatus.DISPATCHED, fl_ctx, extra_meta=claim_meta(job)
            )
        except Exception:
            # The status may be written all the same: then nothing tracks a job that is stored as dispatched.
            runner.note_unreconciled(job_id)
            raise
        finally:
            step = runner._dispatch(job_id, Claimed(claimed))
            if isinstance(step, Drop):
                logger.info(f"Job: {job_id} is no longer waiting to be run. It won't be deployed.")
                self._cancel_reservations(job_id, sites, client_sites, fl_ctx)
                if step.stop is not None:
                    # The stop was accepted on the record that is gone now: it is carried out on the queued job.
                    self._guarded(job_id, "stop the queued job", self._stop_queued_job, job_id, step.stop, fl_ctx)

        while not isinstance(step, (Done, Drop)):
            try:
                step = self._steps[type(step)](job, sites, step, fl_ctx)
            except Exception as e:
                logger.error(f"Failed to run the Job ({job_id}): {secure_format_exception(e)}")
                step = runner._dispatch(job_id, StepFailed(secure_format_exception(e)))

    # The admission steps: (job, scheduled sites, step, context) -> next step. A step does its work with no
    # lock held and applies one event to the record of the job; nothing follows that event.

    def _deploy(self, job: Job, sites: Dict[str, DispatchInfo], step: Deploy, fl_ctx: FLContext):
        runner = self._runner
        ok, failed, clients = deploy_job(
            job,
            sites,
            fl_ctx,
            workspace_root=runner.workspace_root,
            job_cert_valid_days=runner.job_cert_valid_days,
            fire_event=runner.fire_event,
        )
        participants = [client for client in clients if client.name in ok]
        # The start request of the client sites carries the job meta, with the clients of the job.
        job.meta[JobMetaKey.JOB_CLIENTS.value] = [client.to_dict() for client in participants]
        meta = {JobMetaKey.JOB_CLIENTS.value: job.meta[JobMetaKey.JOB_CLIENTS.value], **self._deploy_detail(fl_ctx)}
        if self._job_manager().update_meta(job.job_id, meta, fl_ctx) is False:
            raise RuntimeError(f"job {job.job_id} is no longer stored")
        return runner._dispatch(job.job_id, Deployed(frozenset(ok), dict(failed), participants))

    def _launch_sj(self, job: Job, sites: Dict[str, DispatchInfo], step: LaunchSJ, fl_ctx: FLContext):
        runner, job_id = self._runner, job.job_id
        deploy_failed = step.cancel
        self._cancel_reservations(job_id, sites, deploy_failed, fl_ctx)
        runner.fire_event(EventType.JOB_DEPLOYED, fl_ctx)
        stats = self._register_resource_stats(job_id, [name for name in sites if name != SiteType.SERVER])
        if stats:
            # A site that takes no part is known to send no report: it is not shown as missing.
            runner.resource_stats.disable_clients(job_id, deploy_failed)
        # A launcher that waits for the process to come up makes its handle known before that wait, so that a
        # stop can reach the process while the launch call is in flight.
        published = []

        def publish(handle: JobHandleSpec) -> None:
            if not published:
                published.append(handle)
                runner._dispatch(job_id, SJHandlePublished(handle))
            elif handle is not published[0]:
                raise RuntimeError("launcher published a different job handle")

        fl_ctx.set_prop(FLContextKey.JOB_HANDLE_CALLBACK, publish, private=True, sticky=False)
        try:
            handle, generation = launch_server_job(job, fl_ctx)
        finally:
            fl_ctx.remove_prop(FLContextKey.JOB_HANDLE_CALLBACK)
        if published:
            # One launch creates one process: the handle that is tracked is the one the launch returns.
            publish(handle)
        exit_code = self._exit_code_at_launch(job_id, handle)
        if exit_code is not None:
            # No exit watcher is started for a process that has ended.
            self._guarded(job_id, "remove tensor offload leftovers", runner._remove_tensor_offload_leftovers, job_id)
        return runner._dispatch(job_id, SJLaunched(handle, generation, exit_code, stats))

    def _start_clients(self, job: Job, sites: Dict[str, DispatchInfo], step: StartClients, fl_ctx: FLContext):
        runner, job_id = self._runner, job.job_id
        replies = runner.engine.start_client_job(job, {name: sites[name] for name in step.sites}, fl_ctx)
        started, refused, silent = _sort_start_replies(job_id, step.sites, replies)
        logger.info(f"Started run: {job_id} for clients: {','.join(sorted(started))}")
        not_started = [f"{site}: {text}" for site, text in sorted(refused.items())]
        not_started += [f"{site}: no reply" for site in sorted(silent)]
        if not_started:
            logger.warning(
                f"start job ({job_id}): {len(not_started)} of {len(step.sites)} client(s) did not start the job: "
                f"{'; '.join(not_started)}"
            )
        return runner._dispatch(job_id, ClientsStarted(frozenset(started), refused, frozenset(silent)))

    def _commit(self, job: Job, sites: Dict[str, DispatchInfo], step: Commit, fl_ctx: FLContext):
        runner, job_id = self._runner, job.job_id
        runner.resource_stats.disable_clients(job_id, step.disable)
        self._cancel_reservations(job_id, sites, step.cancel, fl_ctx)
        committed = self._job_manager().transition_status(job_id, RunStatus.DISPATCHED, RunStatus.RUNNING, fl_ctx)
        if committed:
            logger.info(f"Job: {job_id} started to run, status changed to RUNNING.")
            # Fired before the record is told: no end of the job can be announced before its start.
            self._guarded(
                job_id, "fire the job started event", runner.fire_job_event, EventType.JOB_STARTED, job_id, fl_ctx
            )
        return runner._dispatch(job_id, Started(committed))

    def _unwind(self, job: Job, sites: Dict[str, DispatchInfo], step: Unwind, fl_ctx: FLContext):
        job_id, plan = job.job_id, step.plan
        self._cancel_reservations(job_id, sites, plan.cancel, fl_ctx)
        if plan.remove_run_dir:
            self._guarded(job_id, "remove the run folder", self._remove_run_dir, job_id)
        self._guarded(job_id, "store the deploy detail", self._store_deploy_detail, job_id, fl_ctx)
        return self._runner._dispatch(job_id, Unwound())

    def _stop_queued_job(self, job_id: str, stop: EndCause, fl_ctx: FLContext) -> None:
        """Ends a job that is still queued with the cause of a stop request. Any other job is left as it is."""
        stopped = self._job_manager().transition_status(
            job_id, RunStatus.SUBMITTED, stop.status, fl_ctx, extra_meta=stop.to_meta()
        )
        if stopped:
            logger.info(f"Job: {job_id} ends as {stop.status.value} ({stop.source.value}): {stop.reason}")

    @staticmethod
    def _exit_code_at_launch(job_id: str, handle: JobHandleSpec) -> Optional[int]:
        """Returns the exit code of a server job process that had ended when its launch returned; None: it runs.

        A launcher may return the handle of a run that has ended. A handle that cannot be read, or that gives no
        integer, is taken for a running process: the launch succeeded, and the exit watcher reads the handle again.
        """
        try:
            return read_exit_code(job_id, handle)
        except Exception as e:
            logger.error(
                f"job {job_id}: cannot read the state of the server job after its launch: {secure_format_exception(e)}"
            )
            secure_log_traceback(logger)
            return None

    def _register_resource_stats(self, job_id: str, client_sites: List[str]) -> bool:
        """Returns whether resource statistics are collected for the job. They are optional: never raises."""
        runner = self._runner
        run_dir = runner.engine.get_workspace().get_run_dir(job_id)
        try:
            runner.resource_stats.start_job(job_id, client_sites, run_dir)
            return True
        except Exception as e:
            runner.resource_stats.forget_job(job_id)
            try:
                runner.resource_stats.discard_run_artifacts(run_dir)
            except Exception:
                pass
            logger.warning(f"Resource statistics are unavailable for job ({job_id}): {secure_format_exception(e)}")
            return False

    def _remove_run_dir(self, job_id: str) -> None:
        runner = self._runner
        run_dir = runner.engine.get_workspace().get_run_dir(job_id)
        runner.resource_stats.discard_job_artifacts(job_id)
        runner.resource_stats.forget_job(job_id)
        remove_job_cert(run_dir)
        if os.path.isdir(run_dir):
            shutil.rmtree(run_dir)

    @staticmethod
    def _deploy_detail(fl_ctx: FLContext) -> dict:
        detail = fl_ctx.get_prop(FLContextKey.JOB_DEPLOY_DETAIL)
        return {JobMetaKey.JOB_DEPLOY_DETAIL.value: detail} if detail else {}

    def _store_deploy_detail(self, job_id: str, fl_ctx: FLContext) -> None:
        meta = self._deploy_detail(fl_ctx)
        if meta:
            self._job_manager().update_meta(job_id, meta, fl_ctx)

    def _cancel_reservations(
        self, job_id: str, sites: Dict[str, DispatchInfo], names: Iterable[str], fl_ctx: FLContext
    ) -> None:
        """Gives back the resources that the sites reserved for the job. A failure is logged only."""
        names = sorted(names)
        if not names:
            return
        self._guarded(
            job_id,
            f"cancel the resource reservations of {names}",
            self._runner.engine.cancel_client_resources,
            {name: (True, sites[name].token) for name in names},
            {name: sites[name].resource_requirements for name in names},
            fl_ctx,
        )

    def _job_manager(self):
        return self._runner.engine.get_component(SystemComponents.JOB_MANAGER)

    @staticmethod
    def _guarded(job_id: str, what: str, call: Callable, *args) -> None:
        try:
            call(*args)
        except Exception as e:
            logger.error(f"job {job_id}: cannot {what}: {secure_format_exception(e)}")
            secure_log_traceback(logger)
