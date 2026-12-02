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

import time
import uuid

from nvflare.apis.fl_constant import CellMessageAuthHeaderKey

# this import is to let existing scripts import from nvflare.private.defs
from nvflare.fuel.f3.cellnet.defs import CellChannel, CellChannelTopic, SSLConstants  # noqa: F401
from nvflare.fuel.f3.cellnet.utils import new_cell_message  # noqa: F401
from nvflare.fuel.hci.server.constants import ConnProps


class SpecialTaskName(object):

    TRY_AGAIN = "__try_again__"
    END_RUN = "__end_run__"


class TaskConstant(object):
    WAIT_TIME = "__wait_time__"


class EngineConstant(object):

    FEDERATE_CLIENT = "federate_client"
    AUTH_TOKEN = "auth_token"
    AUTH_TOKEN_SIGNATURE = "auth_token_signature"
    ENGINE_TASK_NAME = "engine_task_name"


class InfoCollectorTopic(object):

    SHOW_STATS = "info.show_stats"
    SHOW_ERRORS = "info.show_errors"
    RESET_ERRORS = "info.reset_errors"


class ComponentCallerTopic(object):

    CALL_COMPONENT = "comp_caller.call"


class TrainingTopic(object):

    ABORT = "train.abort"
    DELETE_RUN = "train.delete_run"
    DEPLOY = "train.deploy"
    SHUTDOWN = "train.shutdown"
    RESTART = "train.restart"
    CHECK_STATUS = "train.check_status"
    CHECK_RESOURCE = "scheduler.check_resource"
    CANCEL_RESOURCE = "scheduler.cancel_resource"
    START_JOB = "train.start_job"
    GET_SCOPES = "train.get_scopes"
    NOTIFY_JOB_STATUS = "train.notify_job_status"
    CONFIGURE_JOB_LOG = "train.configure_job_log"


class RequestHeader(object):

    JOB_ID = "job_id"
    JOB_STATUS = "job_status"
    CJ_LAUNCH_ID = "cj_launch_id"
    REASON = "reason"
    TOPIC = "topic"
    JOB_META = "job_meta"
    JOB_CERT = "job_cert"
    APP_NAME = "app_name"
    CALL_NAME = "call_name"
    COMPONENT_TARGET = "component_target"
    ADMIN_COMMAND = "admin_command"
    USER_NAME = ConnProps.USER_NAME
    USER_ORG = ConnProps.USER_ORG
    USER_ROLE = ConnProps.USER_ROLE
    SUBMITTER_NAME = ConnProps.SUBMITTER_NAME
    SUBMITTER_ORG = ConnProps.SUBMITTER_ORG
    SUBMITTER_ROLE = ConnProps.SUBMITTER_ROLE
    REQUIRE_AUTHZ = "require_authz"


class SysCommandTopic(object):

    SYS_INFO = "sys.info"
    SHELL = "sys.shell"
    REPORT_RESOURCES = "resource_manager.report_resources"
    REPORT_ENV = "sys.report_env"
    REPORT_VERSION = "sys.report_version"
    CONFIGURE_SITE_LOG = "sys.configure_site_log"


class ClientStatusKey(object):

    JOB_ID = "job_id"
    CURRENT_TASK = "current_task"
    STATUS = "status"
    APP_NAME = "app_name"
    CLIENT_NAME = "client_name"
    RUNNING_JOBS = "running_jobs"


class ScopeInfoKey(object):

    SCOPE_NAMES = "scope_names"
    DEFAULT_SCOPE = "default_scope"


# TODO:: Remove some of these constants
class AppFolderConstants:
    """hard coded file names inside the app folder."""

    CONFIG_TRAIN = "config_train.json"
    CONFIG_ENV = "environment.json"


ERROR_MSG_PREFIX = "NVFLARE_ERROR"
FEDERATION_PROTOCOL_VERSION = 1


class CellMessageHeaderKeys:

    CLIENT_NAME = CellMessageAuthHeaderKey.CLIENT_NAME
    CLIENT_TYPE = "client_type"
    TOKEN = CellMessageAuthHeaderKey.TOKEN
    TOKEN_SIGNATURE = CellMessageAuthHeaderKey.TOKEN_SIGNATURE
    CLIENT_IP = "client_ip"
    PROJECT_NAME = "project_name"
    SSID = CellMessageAuthHeaderKey.SSID
    UNAUTHENTICATED = "unauthenticated"
    JOB_ID = "job_id"
    JOB_IDS = "job_ids"
    MESSAGE = "message"
    ABORT_JOBS = "abort_jobs"
    FEDERATION_PROTOCOL_VERSION = "federation_protocol_version"
    NVFLARE_VERSION = "nvflare_version"
    ROSTER_VERSION = "roster_version"


class JobProcessReplyKey:
    """Payload keys of the reply that a job process gets from its parent process."""

    # Why the job process must stop its run: "stop_requested" when the parent stops the job, "not_tracked" when
    # the parent does not own this job process. Absent or None: the run goes on.
    STOP = "stop"
    DETAIL = "detail"  # text that explains the stop


class ClientRegMsgKey:
    SITE_CONFIG = "site_config"


class ClientType:
    RELAY = "relay"
    REGULAR = "regular"
    ADMIN = "admin"


AUTH_CLIENT_NAME_FOR_SJ = "server_job"


class JobStatusAck:
    """How a client parent answers a status notification of a client job process (wire values)."""

    ACCEPTED = "accepted"  # also the answer to a repeated notification
    NOT_TRACKED = "not_tracked"  # no run of this job is registered, or the sender is not its current job process
    REJECTED = "rejected"  # the job process runs an incompatible version, or the status is unknown


class JobStatusReplyKey:
    """Body keys of the reply to a status notification of a client job process."""

    ACK = "ack"  # a JobStatusAck
    DETAIL = "detail"  # text that explains the answer


class JobOutcomeMsgKey:
    """Payload keys of the message that tells the server how the run of a job ended on a client.

    Every such message says that the client job has ended its run and that no replacement will be started.
    """

    JOB_ID = "job_id"
    OUTCOME = "outcome"  # an EndOutcome
    REASON = "reason"  # a ClientEndReason
    DETAIL = "detail"
    # False: the job process still exists and another message follows. True or absent: the job process is gone.
    FINAL = "final"
    CODE = "code"
    RESOURCE_REPORT = "resource_report"  # only in the final message
    PARTICIPANT_SUMMARY = "participant_summary"
    RESOURCE_REPORT_STATUS = "resource_report_status"


class ClientEndReason:
    """What ended the run of a client job process (wire values)."""

    # Recorded by the client job process itself.
    RUN_ENDED = "run_ended"  # the server ended the run
    STOP_REQUESTED = "stop_requested"  # the client parent stops the job
    PARENT_LOST = "parent_lost"  # the client parent process is gone
    NOT_TRACKED = "not_tracked"  # the client parent answered that it does not own this job process
    FATAL_SYSTEM_ERROR = "fatal_system_error"  # system panic
    RUNNER_FAILED = "runner_failed"  # failure in or around the task loop
    UNSAFE_JOB = "unsafe_job"  # the site rejects the job: a component is not authorized, or a task is unsafe
    CONFIG_ERROR = "config_error"  # the job config cannot be used
    BOOT_FAILED = "boot_failed"  # another failure before the run was started
    TASK_INTERRUPTED = "task_interrupted"  # the execution of a task was lost

    # Recorded by the client parent for a job process that did not say how its run ended.
    LAUNCH_FAILED = "launch_failed"  # the launch failed after the server was told that it was accepted
    VERSION_MISMATCH = "version_mismatch"  # the job process runs another version than the client parent
    CRASHED = "crashed"  # the job process is gone
    INFRA_LOST = "infra_lost"  # the infrastructure that ran the job process is gone

    # A replacement job process may continue the job.
    RECOVERABLE = (BOOT_FAILED, TASK_INTERRUPTED)


class InternalFLContextKey:

    CLIENT_REG_SESSION = "client_reg_session"


class ClientRegSession:
    def __init__(self, client_name: str):
        self.client_name = client_name
        self.nonce = str(uuid.uuid4())
        self.reg_start_time = time.time()
