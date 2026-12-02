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

"""The steps that take a scheduled job to its sites and start its server job process.

``deploy_job`` unpacks the job's apps on the server, issues the job credentials and asks the client sites to deploy
their app. ``launch_server_job`` starts the server job process of a deployed job through the job launcher.
"""

import copy
import json
import logging
import os
import shlex
import uuid
from typing import Callable, Tuple

from nvflare.apis.app_validation import AppValidationKey
from nvflare.apis.client import Client
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import AdminCommandNames, ConnPropKey, FLContextKey, SecureTrainConst, SiteType
from nvflare.apis.fl_context import FLContext
from nvflare.apis.job_def import ALL_SITES, Job
from nvflare.apis.job_launcher_spec import JobHandleSpec, JobLauncherSpec, JobProcessArgs
from nvflare.apis.utils.fl_context_utils import generate_log_message
from nvflare.apis.workspace import Workspace
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.f3.cellnet.identity import get_cert_common_name_from_file
from nvflare.lighter.tool_consts import NVFLARE_SIG_FILE
from nvflare.lighter.utils import verify_folder_signature
from nvflare.private.admin_defs import Message, MsgHeader, ReturnCode
from nvflare.private.defs import AUTH_CLIENT_NAME_FOR_SJ, RequestHeader, TrainingTopic
from nvflare.private.fed.resource_stats.handoff import LAUNCH_GENERATION_OPTION
from nvflare.private.fed.utils.app_deployer import AppDeployer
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
    write_job_cert,
)

logger = logging.getLogger(__name__)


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
) -> Tuple[str, list]:
    """Deploy the application to the list of participants

    Args:
        job: job to be deployed
        sites: participating sites
        fl_ctx: FLContext
        workspace_root: root folder of the server workspace
        job_cert_valid_days: validity of the job credentials issued for a secure job
        fire_event: fires a deploy event on behalf of the caller

    Returns:  job id, failed_clients

    """
    fl_ctx.remove_prop(FLContextKey.JOB_RUN_NUMBER)
    fl_ctx.remove_prop(FLContextKey.JOB_DEPLOY_DETAIL)
    engine = fl_ctx.get_engine()
    run_number = job.job_id
    fl_ctx.set_prop(FLContextKey.JOB_RUN_NUMBER, run_number)
    workspace = Workspace(root_dir=workspace_root, site_name=SiteType.SERVER)

    client_deploy_requests = {}
    client_token_to_name = {}
    client_token_to_reply = {}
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
            clients, invalid_inputs = engine.validate_targets(client_sites)

            if invalid_inputs:
                deploy_detail.append("invalid_clients: {}".format(",".join(invalid_inputs)))
                raise RuntimeError(f"unknown clients: {invalid_inputs}.")

            # each site receives only its own job credential, so the deploy message is per site
            # (the app bytes stay shared). c.name equals the CN of the client's registered
            # cert (registration enforces CN == client name)
            job_creds = {}
            if job_cert_issuer:
                site_owners = {c.name: c.get_fqcn() or c.name for c in clients}
                job_creds = job_cert_issuer.issue_many(site_owners, job.job_id, job_cert_valid_days)

            for c in clients:
                assert isinstance(c, Client)
                client_token_to_name[c.token] = c.name
                client_request = _make_deploy_message(job, app_data, app_name, fl_ctx)
                if c.name in job_creds:
                    client_request.set_header(RequestHeader.JOB_CERT, pack_job_cert_header(*job_creds[c.name]))
                client_deploy_requests[c.token] = client_request
                client_token_to_reply[c.token] = None

            display_sites = ",".join(client_sites)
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

    abort_job = False
    failed_clients = []
    if client_deploy_requests:
        engine = fl_ctx.get_engine()
        admin_server = engine.server.admin_server
        client_token_to_reply = admin_server.send_requests_and_get_reply_dict(
            client_deploy_requests, timeout_secs=admin_server.timeout
        )

        # check replies and see whether required clients are okay
        for client_token, reply in client_token_to_reply.items():
            client_name = client_token_to_name[client_token]
            if reply:
                assert isinstance(reply, Message)
                rc = reply.get_header(MsgHeader.RETURN_CODE, ReturnCode.OK)
                if rc != ReturnCode.OK:
                    failed_clients.append(client_name)
                    deploy_detail.append(f"{client_name}: {reply.body}")
                else:
                    deploy_detail.append(f"{client_name}: OK")
            else:
                # No reply means the client timed out during deployment.
                # Count this as a failure so the min_sites / required_sites check
                # can decide whether to abort, rather than silently treating a
                # timed-out client as successfully deployed.
                failed_clients.append(client_name)
                deploy_detail.append(f"{client_name}: no reply (deployment timeout)")

        # see whether any of the failed clients are required
        if failed_clients:
            num_ok_sites = len(client_deploy_requests) - len(failed_clients)
            if job.min_sites and num_ok_sites < job.min_sites:
                abort_job = True
                deploy_detail.append(f"num_ok_sites {num_ok_sites} < required_min_sites {job.min_sites}")
            elif job.required_sites:
                for c in failed_clients:
                    if c in job.required_sites:
                        abort_job = True
                        deploy_detail.append(f"failed to deploy to required client {c}")

    if abort_job:
        raise RuntimeError("deploy failure", deploy_detail)

    fire_event(EventType.JOB_DEPLOYED, fl_ctx)
    return run_number, failed_clients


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
