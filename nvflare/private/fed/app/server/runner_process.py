# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.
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

"""Provides a command line interface for federated server."""

import argparse
import os
import sys
import threading

from nvflare.apis.fl_constant import ConfigVarName, JobConstants, SiteType, SystemConfigs
from nvflare.apis.job_launcher_spec import JobProcessEnv, pop_credential_env
from nvflare.apis.workspace import Workspace
from nvflare.app_opt.job_launcher.workspace_cell_transfer import download_workspace, upload_results_on_shutdown
from nvflare.fuel.common.excepts import ConfigError
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.fuel.f3.mpm import MainProcessMonitor as mpm
from nvflare.fuel.sec.authn import set_add_auth_headers_filters
from nvflare.fuel.utils.argument_utils import parse_vars
from nvflare.fuel.utils.config_service import ConfigService
from nvflare.fuel.utils.log_utils import configure_logging, get_script_logger
from nvflare.private.defs import AUTH_CLIENT_NAME_FOR_SJ, AppFolderConstants
from nvflare.private.fed.app.fl_conf import FLServerStarterConfiger
from nvflare.private.fed.app.job_process_cleanup import shutdown_job_process_runtime
from nvflare.private.fed.app.utils import monitor_parent_process
from nvflare.private.fed.resource_stats.collector import JobResourceCollector
from nvflare.private.fed.resource_stats.handoff import launch_generation_from_options, write_terminal_handoff
from nvflare.private.fed.resource_stats.message_traffic import snapshot_message_traffic
from nvflare.private.fed.server.parent_link import ParentLink
from nvflare.private.fed.server.server_app_runner import ServerAppRunner
from nvflare.private.fed.utils.end_cause import EndOutcome, EndReason
from nvflare.private.fed.utils.fed_utils import (
    create_stats_pool_files_for_job,
    fobs_initialize,
    register_ext_decomposers,
    security_init_for_job,
    set_stats_pool_config_for_job,
)
from nvflare.security.logging import secure_format_exception, secure_log_traceback
from nvflare.utils.job_launcher_utils import refresh_custom_dir_import_path

# The parent monitor ends as soon as it is told to stop: the bound only guards against a monitor that hangs.
PARENT_MONITOR_JOIN_TIMEOUT = 2.0
# How long the threads that the run left behind get to end before the process is forced to exit.
THREAD_GRACE_TIME = 2.0


def _stopped_by(exit_request: BaseException) -> RuntimeError:
    """Returns the failure that stands for a request to leave the interpreter.

    The process then ends through its normal exit path, with the exit code of a failure, as for any other error.
    """
    return RuntimeError(f"server job stopped by {type(exit_request).__name__}")


def main(args):
    launch_generation = launch_generation_from_options(args.set)
    kv_list = parse_vars(args.set)

    config_folder = kv_list.get("config_folder", "")
    if config_folder == "":
        args.server_config = JobConstants.SERVER_JOB_CONFIG
    else:
        args.server_config = os.path.join(config_folder, JobConstants.SERVER_JOB_CONFIG)

    # TODO:: remove env and train config since they are not core
    args.env = os.path.join("config", AppFolderConstants.CONFIG_ENV)
    args.config_folder = config_folder
    args.log_config = None

    # get parent process id
    parent_pid = os.getppid()
    stop_event = threading.Event()
    secure_train = kv_list.get("secure_train", False)
    download_workspace(args, secure_train)
    workspace = Workspace(root_dir=args.workspace, site_name=SiteType.SERVER)
    refresh_custom_dir_import_path(workspace.get_app_custom_dir(args.job_id))
    resource_collector = None
    try:
        # Observe capacity within the existing job startup lifecycle. Keep
        # normal Python imports and dependency paths available throughout.
        resource_collector = JobResourceCollector()
    except Exception:
        # Resource reporting is observational and must never change the job outcome.
        pass
    set_stats_pool_config_for_job(workspace, args.job_id)

    os.chdir(args.workspace)
    try:
        fobs_initialize(workspace=workspace, job_id=args.job_id)
    except (SystemExit, KeyboardInterrupt) as e:
        raise _stopped_by(e) from e

    # initialize security processing and ensure that content in the startup has not been tampered with.
    # The check ends the process itself, with its own exit code, when the content is not secure.
    security_init_for_job(secure_train, workspace, SiteType.SERVER, args.job_id)

    server = None
    logger = None
    parent_monitor = None
    message_traffic_incomplete = False
    try:
        conf = FLServerStarterConfiger(
            workspace=workspace,
            args=args,
            kv_list=args.set,
        )
        configure_logging(workspace, args.job_id)
        logger = get_script_logger()
        logger.info("Runner_process started.")

        conf.configure()
        event_handlers = conf.handlers
        deployer = conf.deployer

        decomposer_module = ConfigService.get_str_var(
            name=ConfigVarName.DECOMPOSER_MODULE, conf=SystemConfigs.RESOURCES_CONF
        )
        register_ext_decomposers(decomposer_module)

        try:
            # create the FL server
            server_config, server = deployer.create_fl_server(args, secure_train=secure_train)

            server.cell = server.create_job_cell(
                args.job_id, args.root_url, args.parent_url, secure_train, server_config
            )
            server.engine.set_cell(server.cell)

            # set filter to add additional auth headers
            set_add_auth_headers_filters(
                cell=server.cell,
                client_name=AUTH_CLIENT_NAME_FOR_SJ,
                auth_token=args.job_id,
                token_signature=args.token_signature,
                ssid=args.ssid,
            )

            server.ssid = args.ssid
            server.parent_link = ParentLink(server.cell, args.job_id, server.end_cause, server.stop_run)

            server_app_runner = ServerAppRunner(server)
            parent_monitor = threading.Thread(
                target=monitor_parent_process,
                args=(server_app_runner, parent_pid, stop_event),
                name="parent_monitor",
                daemon=True,
            )
            parent_monitor.start()

            server_app_runner.start_server_app(
                workspace, args, args.app_root, args.job_id, logger, args.set, event_handlers=event_handlers
            )
        except BaseException as e:
            detail = secure_format_exception(e)
            logger.error(f"FL server execution exception: {detail}")
            secure_log_traceback(logger)
            if server is not None:
                reason = EndReason.BOOT_FAILED if server.server_runner is None else EndReason.RUNNER_FAILED
                # A run that is still going on is stopped, not left behind.
                server.stop_run(EndOutcome.EXECUTION_EXCEPTION, reason, detail)
            if isinstance(e, Exception):
                raise
            raise _stopped_by(e) from e
        finally:
            command_agent = getattr(server, "command_agent", None)
            cell = getattr(server, "cell", None)
            parent_link = getattr(server, "parent_link", None)

            def _archive_results():
                if resource_collector:
                    try:
                        report = resource_collector.finish(
                            message_traffic=snapshot_message_traffic(cell, incomplete=message_traffic_incomplete)
                        )
                        write_terminal_handoff(
                            workspace.get_run_dir(args.job_id), report, launch_generation=launch_generation
                        )
                    except Exception as e:
                        if logger:
                            try:
                                logger.warning(f"Could not write resource statistics: {secure_format_exception(e)}")
                            except Exception:
                                pass
                err = create_stats_pool_files_for_job(workspace, args.job_id)
                if err and logger:
                    logger.warning(err)
                upload_results_on_shutdown(args, secure_train, log=logger)

            def _mark_callback_drain_incomplete():
                nonlocal message_traffic_incomplete
                message_traffic_incomplete = True
                if resource_collector:
                    resource_collector.mark_cpu_consumption_incomplete()

            try:
                # The parent must know how the run ended before the cell that tells it is stopped.
                if parent_link is not None:
                    parent_link.report_until_done()
                shutdown_job_process_runtime(
                    stop_command_admission=command_agent.shutdown if command_agent else None,
                    wait_for_command_callbacks=command_agent.wait_for_callbacks if command_agent else None,
                    stop_cell=cell.stop if cell else None,
                    logger=logger,
                    before_streaming_shutdown=_archive_results,
                    mark_callback_drain_incomplete=_mark_callback_drain_incomplete,
                )
            finally:
                if deployer:
                    deployer.close()
                stop_event.set()
                if parent_monitor is not None:
                    parent_monitor.join(PARENT_MONITOR_JOIN_TIMEOUT)

    except ConfigError as e:
        logger = get_script_logger()
        logger.exception(f"ConfigError: {secure_format_exception(e)}")
        secure_log_traceback(logger)
        raise e
    except (SystemExit, KeyboardInterrupt) as e:
        raise _stopped_by(e) from e

    # A failure of the run, or one after the run completed, also shows in the exit code: it is all that the parent
    # has when no report reached it.
    return ProcessExitCode.EXCEPTION if server.end_cause.failed else 0


def parse_arguments():
    """FL Server program starting point."""
    # Credentials may arrive via the environment; a CLI-supplied value wins.
    # The SJ auth token is the job id (public, already in argv), so AUTH_TOKEN goes unused.
    creds = pop_credential_env()
    ts = creds[JobProcessEnv.TOKEN_SIGNATURE]
    ssid = creds[JobProcessEnv.SSID]

    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", "-m", type=str, help="WORKSPACE folder", required=True)
    parser.add_argument("--fed_server", "-s", type=str, help="server config json file", required=True)
    parser.add_argument("--app_root", "-r", type=str, help="App Root", required=True)
    parser.add_argument("--job_id", "-n", type=str, help="job id", required=True)
    parser.add_argument(
        "--token_signature", "-ts", type=str, help="auth token signature", default=ts, required=ts is None
    )
    parser.add_argument("--root_url", "-u", type=str, help="root_url", required=True)
    parser.add_argument("--ssid", "-id", type=str, help="SSID", default=ssid, required=ssid is None)
    parser.add_argument("--parent_url", "-p", type=str, help="parent_url", required=True)
    parser.add_argument(
        "--parent_conn_sec",
        type=str,
        help="parent conn security",
        required=False,
        default="",
    )
    parser.add_argument("--set", metavar="KEY=VALUE", nargs="*")
    args = parser.parse_args()
    args.job_cert_pem = creds[JobProcessEnv.JOB_CERT]
    args.job_key_pem = creds[JobProcessEnv.JOB_KEY]
    return args


if __name__ == "__main__":
    """
    This is the program when starting the child process for running the NVIDIA FLARE server runner.
    """
    # main()
    args = parse_arguments()
    run_dir = os.path.join(args.workspace, args.job_id)
    # The main function stops the communication of the process itself, so nothing is pending when it returns.
    rc = mpm.run(main_func=main, run_dir=run_dir, shutdown_grace_time=0, thread_grace_time=THREAD_GRACE_TIME, args=args)
    sys.exit(rc)
