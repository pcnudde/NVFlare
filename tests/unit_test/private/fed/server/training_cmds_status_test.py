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

from types import SimpleNamespace

from nvflare.apis.fl_constant import MachineStatus
from nvflare.apis.job_def import RunStatus
from nvflare.private.fed.server.training_cmds import _server_status_value
from nvflare.private.fed.utils.end_cause import EndOutcome
from tests.job_lifecycle_test_utils import RIG_WATCHDOG, RunnerRig


def _make_engine(machine_status: MachineStatus):
    engine_info = SimpleNamespace(status=machine_status)
    return SimpleNamespace(get_engine_info=lambda: engine_info)


def test_server_status_value_started_when_jobs_running():
    engine = _make_engine(MachineStatus.STARTED)
    assert _server_status_value(engine) == MachineStatus.STARTED.value


def test_server_status_value_stopped_when_no_jobs():
    engine = _make_engine(MachineStatus.STOPPED)
    assert _server_status_value(engine) == MachineStatus.STOPPED.value


def test_server_status_value_starting():
    engine = _make_engine(MachineStatus.STARTING)
    assert _server_status_value(engine) == MachineStatus.STARTING.value


@RIG_WATCHDOG
def test_server_status_stopped_after_last_job_published(tmp_path, monkeypatch):
    rig = RunnerRig(tmp_path, monkeypatch)
    try:
        seen = {}
        archive_workspace = rig.runner_module.archive_workspace

        def archive(*args):
            seen["during the archive"] = _server_status_value(rig.engine)
            return archive_workspace(*args)

        monkeypatch.setattr(rig.runner_module, "archive_workspace", archive)
        assert _server_status_value(rig.engine) == MachineStatus.STOPPED.value

        rig.during("start_clients", lambda: seen.update({"during the start": _server_status_value(rig.engine)}))
        job_id = rig.run_job()
        # A site that is only suspected is not waited for, and keeps its grace to end by itself.
        rig.heartbeat("site-2", [])
        rig.sj_report(job_id, EndOutcome.COMPLETED)
        rig.client_report("site-1", job_id)
        rig.sj_exit(job_id, 0)
        assert _server_status_value(rig.engine) == MachineStatus.STARTED.value
        rig.run_close()

        started = MachineStatus.STARTED.value
        assert seen == {"during the start": started, "during the archive": started}
        assert rig.status(job_id) == RunStatus.FINISHED_COMPLETED
        # The server still remembers the job for the grace of its sites; it does not work on it any more.
        assert rig.view(job_id).published and rig.heartbeat("site-2", [job_id]) == []
        assert _server_status_value(rig.engine) == MachineStatus.STOPPED.value
        assert rig.engine.get_engine_info().app_names == {}
    finally:
        rig.close()
