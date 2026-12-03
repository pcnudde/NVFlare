# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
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
import os
from abc import ABC, abstractmethod

from nvflare.apis.fl_component import FLComponent
from nvflare.apis.fl_constant import FLContextKey
from nvflare.apis.fl_context import FLContext
from nvflare.fuel.common.exit_codes import ProcessExitCode


class JobProcessArgs:

    EXE_MODULE = "exe_module"
    WORKSPACE = "workspace"
    STARTUP_DIR = "startup_dir"
    APP_ROOT = "app_root"
    AUTH_TOKEN = "auth_token"
    TOKEN_SIGNATURE = "auth_signature"
    SSID = "ssid"
    JOB_ID = "job_id"
    CLIENT_NAME = "client_name"
    ROOT_URL = "root_url"
    PARENT_URL = "parent_url"
    PARENT_CONN_SEC = "parent_conn_sec"
    TARGET = "target"
    SCHEME = "scheme"
    STARTUP_CONFIG_FILE = "startup_config_file"
    OPTIONS = "options"


class JobProcessEnv:
    """Env var names for job-process bootstrap credentials; the CJ/SJ arg parsers consume
    and remove them (a CLI-supplied value wins)."""

    AUTH_TOKEN = "NVFLARE_JOB_AUTH_TOKEN"
    TOKEN_SIGNATURE = "NVFLARE_JOB_TOKEN_SIGNATURE"
    SSID = "NVFLARE_JOB_SSID"

    # PEM job credential for launchers whose job process has no filesystem path to the
    # run dir at startup (K8s workspace transfer); written to the run dir by download_workspace().
    JOB_CERT = "NVFLARE_JOB_CERT"
    JOB_KEY = "NVFLARE_JOB_KEY"

    ALL = (AUTH_TOKEN, TOKEN_SIGNATURE, SSID, JOB_CERT, JOB_KEY)


def pop_credential_env() -> dict:
    """Remove every JobProcessEnv credential from the environment and return it.

    Called at job-process arg parsing; removing all of them — parsed or not — keeps
    job-spawned children from inheriting credentials. Empty values count as absent so
    a blank env var fails parsing like a missing one.
    """
    return {name: os.environ.pop(name, None) or None for name in JobProcessEnv.ALL}


class JobReturnCode(ProcessExitCode):
    SUCCESS = 0
    EXECUTION_ERROR = 1
    ABORTED = 9
    UNKNOWN = 127


PASS_THROUGH_CODES = frozenset(
    {
        JobReturnCode.SUCCESS,
        JobReturnCode.EXECUTION_ERROR,
        JobReturnCode.ABORTED,
        JobReturnCode.EXCEPTION,
        JobReturnCode.UNSAFE_COMPONENT,
        JobReturnCode.CONFIG_ERROR,
        JobReturnCode.INFRASTRUCTURE_ERROR,
    }
)


def normalize_exit_code(exit_code) -> int:
    """Map the raw exit status of an ended job process to a JobHandleSpec.poll() value.

    The codes a job process chooses for itself pass through unchanged. Any other status, such as
    a signal or an exit status that equals JobReturnCode.UNKNOWN, is an execution error.
    """
    return exit_code if exit_code in PASS_THROUGH_CODES else JobReturnCode.EXECUTION_ERROR


def add_launcher(launcher, fl_ctx: FLContext):
    job_launcher: list = fl_ctx.get_prop(FLContextKey.JOB_LAUNCHER, [])
    job_launcher.append(launcher)
    fl_ctx.set_prop(FLContextKey.JOB_LAUNCHER, job_launcher, private=True, sticky=False)


def publish_job_handle(job_handle, fl_ctx: FLContext):
    """Give the parent a created runtime's handle before waiting for startup.

    Launchers that wait for scheduling or startup must publish after runtime
    creation and ownership setup, so a concurrent abort can reclaim it. Parents
    without a callback continue to receive the handle from launch_job().
    """
    if not isinstance(job_handle, JobHandleSpec):
        raise TypeError("job_handle must be a JobHandleSpec")
    callback = fl_ctx.get_prop(FLContextKey.JOB_HANDLE_CALLBACK)
    if callback is not None:
        callback(job_handle)


class JobHandleSpec(ABC):
    def can_restart(self) -> bool:
        """Confirm termination of this handle's execution (e.g. the CJ process group).

        Missing records and communication failures are not proof. Unsupported
        launchers return False. The caller separately applies the retry policy.
        """
        return False

    @abstractmethod
    def terminate(self):
        """To terminate the job run.

        Returns: None

        """
        raise NotImplementedError()

    @abstractmethod
    def poll(self):
        """Report how the job run ended, without blocking.

        Returns:
            JobReturnCode.UNKNOWN while the job run has not ended. Afterwards one of:

            - JobReturnCode.SUCCESS
            - JobReturnCode.ABORTED: the runtime reports that the run was stopped or removed
            - ProcessExitCode.EXCEPTION, UNSAFE_COMPONENT, CONFIG_ERROR or INFRASTRUCTURE_ERROR: chosen by
              the job process, or by the launcher for a runtime that it could not start or lost
            - JobReturnCode.EXECUTION_ERROR: any other end

            A handle that reads a raw exit status maps it with normalize_exit_code(). A run that terminate()
            killed may then end as EXECUTION_ERROR instead of ABORTED, so the caller keeps its own record of
            a stop. The job process reports its outcome to its parent itself; the parent falls back on this
            code when no report arrived.

            Only an integer is an exit code: the caller reads any other value (None, a bool, a str) as an exit
            code that is not known, the same as JobReturnCode.UNKNOWN.

        """
        raise NotImplementedError()

    @abstractmethod
    def wait(self):
        """To wait until the job run complete.

        Returns: returns until the job run complete.

        """
        raise NotImplementedError()


class JobLauncherSpec(FLComponent, ABC):
    @abstractmethod
    def launch_job(self, job_meta: dict, fl_ctx: FLContext) -> JobHandleSpec:
        """To launch a job run.

        The call may block until the runtime is running. A launcher that blocks gives the handle to
        publish_job_handle() once the runtime exists and before it blocks, so that the run can be
        terminated while it starts.

        The returned handle may already be terminal, for example when the runtime failed to start or
        stayed pending for too long. The caller checks poll() on the returned handle before it treats
        the job as running.

        A client site calls it on the thread that monitors the run, for the first launch and for every
        replacement, not on the thread that handles the start request. That request is answered once a
        handle was published or returned. An error raised before any handle was published fails the start
        request while the request still waits for the launch; later it is reported as the outcome of the run.

        Args:
            job_meta: job metadata
            fl_ctx: FLContext

        Returns: a JobHandle instance.

        """
        raise NotImplementedError()
