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
"""End-to-end verification: when the K8s pod of a server job is stuck Pending past the
launcher's pending_timeout (e.g. cluster resources unavailable), list_jobs
must show FINISHED:EXECUTION_EXCEPTION.

The pieces are exercised individually in their own test modules; this file
chains them:

    K8sJobHandle (Pending -> terminate)
      -> poll() == JobReturnCode.EXCEPTION
      -> the job admission reads the exit code from the handle that the launch returned
      -> the job is closed as FINISHED:EXECUTION_EXCEPTION, and no client site was asked to start it

A client whose pod is stuck is reported by its client parent (client_executor_test.py); what the server makes
of that report is decided by the site policy of the job, in the server job.
"""

from unittest.mock import MagicMock, patch

import pytest

from nvflare.apis.job_def import RunStatus
from nvflare.apis.job_launcher_spec import JobReturnCode
from nvflare.app_opt.job_launcher.k8s_launcher import K8sJobHandle, PodPhase
from nvflare.private.defs import TrainingTopic
from nvflare.private.fed.server import job_admission
from nvflare.private.fed.utils.end_cause import EndOutcome, EndReason
from tests.job_lifecycle_test_utils import RIG_WATCHDOG, RunnerRig
from tests.timing_utils import isolate_time


@pytest.fixture
def rig(tmp_path, monkeypatch):
    rig = RunnerRig(tmp_path, monkeypatch)
    yield rig
    rig.close()


def _stuck_pending_handle(pending_timeout=0):
    """Build a real K8sJobHandle whose pod waits for cluster resources forever.

    Using pending_timeout=0 makes the resource-wait path fail fast, so the
    test doesn't have to wait the default 120s. We patch time.sleep at the call
    site to keep the loop tight.
    """
    api = MagicMock()
    resp = MagicMock()
    resp.status.phase = PodPhase.PENDING.value
    resp.status.node_name = None
    condition = MagicMock()
    condition.type = "PodScheduled"
    condition.status = "False"
    condition.reason = "Unschedulable"
    condition.message = "0/1 nodes are available: 1 Insufficient nvidia.com/gpu."
    resp.status.conditions = [condition]
    resp.status.container_statuses = []
    resp.status.init_container_statuses = []
    api.read_namespaced_pod.return_value = resp

    job_config = {
        "name": "stuck-pod",
        "image": "test:latest",
        "container_name": "ctr",
        "command": "nvflare.private.fed.app.client.worker_process",
        "volume_mount_list": [],
        "volume_list": [],
        "module_args": {},
    }
    return K8sJobHandle(
        job_id="job-1",
        api_instance=api,
        job_config=job_config,
        pending_timeout=pending_timeout,
    )


@patch("nvflare.app_opt.job_launcher.k8s_launcher.time.sleep")
def test_k8s_launcher_returns_exception_when_pod_stuck_pending(_mock_sleep):
    """Sanity: the K8s launcher's contract is that stuck-pending → EXCEPTION."""
    handle = _stuck_pending_handle(pending_timeout=0)

    from nvflare.app_opt.job_launcher.k8s_launcher import JobState

    assert handle.enter_states([JobState.RUNNING]) is False
    assert handle.poll() == JobReturnCode.EXCEPTION


@RIG_WATCHDOG
@patch("nvflare.app_opt.job_launcher.k8s_launcher.time.sleep")
def test_server_side_pending_timeout_reports_finished_execution_exception(_mock_sleep, rig, monkeypatch):
    """Server's SJ pod stuck pending → list_jobs shows FINISHED:EXECUTION_EXCEPTION."""
    handle = _stuck_pending_handle(pending_timeout=0)
    from nvflare.app_opt.job_launcher.k8s_launcher import JobState

    handle.enter_states([JobState.RUNNING])
    assert handle.poll() == JobReturnCode.EXCEPTION
    monkeypatch.setattr(job_admission, "launch_server_job", lambda job, fl_ctx: (handle, "launch-1"))

    job_id = rig.run_job()

    # The pod never ran: no client site is asked to start the job, and there is no exit left to wait for.
    assert rig.sent(f"cp:{TrainingTopic.START_JOB}") == []
    assert rig.spawner.held("sj-watch-") == []
    rig.run_close()

    assert RunStatus.RUNNING not in rig.history(job_id)
    assert rig.status(job_id) == RunStatus.FINISHED_EXECUTION_EXCEPTION


@RIG_WATCHDOG
@pytest.mark.parametrize(
    "sj_exit_code",
    [
        JobReturnCode.ABORTED,  # SJ aborted via SIGTERM, exits with 9
        JobReturnCode.EXECUTION_ERROR,  # SJ exits with 1 (some error)
    ],
)
def test_sj_exit_code_does_not_change_the_status_that_the_server_job_reported(rig, sj_exit_code):
    """The exit code of a server job that said how its run ended must not change the status of the job."""
    job_id = rig.run_job()
    rig.sj_report(job_id, EndOutcome.EXECUTION_EXCEPTION, EndReason.FATAL_SYSTEM_ERROR, "client pod stuck pending")

    rig.sj_exit(job_id, sj_exit_code)
    rig.run_close()

    assert rig.status(job_id) == RunStatus.FINISHED_EXECUTION_EXCEPTION


@pytest.fixture(autouse=True)
def _isolate_module_clocks(monkeypatch):
    isolate_time(
        monkeypatch,
        "nvflare.app_opt.job_launcher.k8s_launcher",
    )
