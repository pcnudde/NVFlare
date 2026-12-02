# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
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

import pytest

from nvflare.apis.job_def import DEFAULT_STUDY, RunStatus, get_job_meta_study, is_terminal_job_status, is_valid_job_id

_ACTIVE_STATUSES = [RunStatus.SUBMITTED, RunStatus.DISPATCHED, RunStatus.RUNNING]
_FINISHED_STATUSES = [
    RunStatus.FINISHED_COMPLETED,
    RunStatus.FINISHED_ABORTED,
    RunStatus.FINISHED_EXECUTION_EXCEPTION,
    RunStatus.FINISHED_ABNORMAL,
    RunStatus.FINISHED_CANT_SCHEDULE,
    RunStatus.FAILED_TO_RUN,
    RunStatus.ABANDONED,
]
_LEGACY_TERMINAL_STATUSES = ["FINISHED_OK", "FINISHED_EXCEPTION", "ABORTED", "ABANDONED", "FAILED"]
_NOT_A_STATUS = ["UNKNOWN", "", None, 0, b"FINISHED:COMPLETED", ["FINISHED:COMPLETED"]]


class TestJobDef:
    def test_is_valid_job_id(self):
        assert not is_valid_job_id("site-1")
        assert is_valid_job_id("c2564481-536a-4548-8dfa-cf183a3652a1")
        assert is_valid_job_id("c2564481536a45488dfacf183a3652a1")
        assert not is_valid_job_id("c2564481536a45488dfacf183a3652a1ddd")
        assert not is_valid_job_id("c2564481-536a-4548-fdff-df183a3652a1")

    def test_get_job_meta_study_defaults_legacy_jobs(self):
        assert get_job_meta_study({}) == DEFAULT_STUDY


def test_every_run_status_is_classified():
    assert set(_ACTIVE_STATUSES) | set(_FINISHED_STATUSES) == set(RunStatus)


@pytest.mark.parametrize(
    "status,terminal",
    [(s, False) for s in _ACTIVE_STATUSES]
    + [(s.value, False) for s in _ACTIVE_STATUSES]
    + [(s, True) for s in _FINISHED_STATUSES]
    + [(s.value, True) for s in _FINISHED_STATUSES]
    + [(s, True) for s in _LEGACY_TERMINAL_STATUSES]
    + [(s, False) for s in _NOT_A_STATUS],
)
def test_is_terminal_job_status(status, terminal):
    assert is_terminal_job_status(status) is terminal
