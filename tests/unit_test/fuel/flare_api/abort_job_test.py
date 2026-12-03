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
from unittest.mock import Mock

import pytest

from nvflare.fuel.flare_api.api_spec import AuthorizationError, InternalError, JobNotFound
from nvflare.fuel.flare_api.flare_api import Session
from nvflare.fuel.hci.client.api_status import APIStatus
from nvflare.fuel.hci.proto import AbortJobResult, MetaStatusValue
from tests.timing_utils import isolate_time

pytestmark = pytest.mark.timeout(5)

JOB_ID = "abcdef12-1234-5678-1234-567812345678"


def _reply(status, info, **meta):
    return {"status": APIStatus.SUCCESS, "meta": {"status": status, "info": info, **meta}}


@pytest.fixture
def abort_session(monkeypatch):
    clock = SimpleNamespace(now=0.0)

    def advance(delay):
        clock.now += delay

    # A session that waited between requests would move this clock, and end, instead of blocking the test.
    sleep = Mock(side_effect=advance)
    local_time = isolate_time(monkeypatch, "nvflare.fuel.flare_api.flare_api")
    monkeypatch.setattr(local_time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(local_time, "sleep", sleep)
    # Keep the real server-response-to-exception mapping; mock only the transport.
    session = Session.__new__(Session)
    session.username = "admin@nvidia.com"
    session.api = Mock(closed=False)
    return session, sleep


def test_abort_job_result_of_a_reply_without_abort_fields(abort_session):
    session, sleep = abort_session
    session.api.do_command.return_value = _reply(MetaStatusValue.OK, "Abort signal has been sent.")

    # A reply that carries only status and info still yields the full result, with the unknown fields empty.
    assert session.abort_job(JOB_ID) == {
        "job_id": JOB_ID,
        "result": None,
        "job_status": None,
        "verdict": None,
        "message": "Abort signal has been sent.",
        "resent": False,
    }

    session.api.do_command.assert_called_once_with(f"abort_job {JOB_ID}", props=None)
    sleep.assert_not_called()


@pytest.mark.parametrize(
    "abort_result,expected_result,job_status,verdict",
    [
        pytest.param("aborted", AbortJobResult.ABORTED, "FINISHED:ABORTED", "FINISHED:ABORTED", id="aborted"),
        pytest.param(
            "abort_requested", AbortJobResult.ABORT_REQUESTED, "RUNNING", "FINISHED:ABORTED", id="abort_requested"
        ),
        pytest.param(
            "already_finished",
            AbortJobResult.ALREADY_FINISHED,
            "FINISHED:COMPLETED",
            "FINISHED:COMPLETED",
            id="already_finished",
        ),
    ],
)
def test_abort_job_returns_the_result_the_server_reported(
    abort_session, abort_result, expected_result, job_status, verdict
):
    session, sleep = abort_session
    # The reply is spelled out as it is on the wire.
    session.api.do_command.return_value = _reply(
        "ok",
        "what the server did",
        abort_result=abort_result,
        job_status=job_status,
        job_verdict=verdict,
        job_id=JOB_ID,
    )

    # The job id of the result is the one the server resolved.
    assert session.abort_job(JOB_ID.upper()) == {
        "job_id": JOB_ID,
        "result": expected_result,
        "job_status": job_status,
        "verdict": verdict,
        "message": "what the server did",
        "resent": False,
    }

    session.api.do_command.assert_called_once_with(f"abort_job {JOB_ID.upper()}", props=None)
    sleep.assert_not_called()


def test_abort_job_returns_the_finishing_info_without_raising(abort_session):
    session, sleep = abort_session
    message = f"Job {JOB_ID} is already ending with outcome FINISHED:COMPLETED; the outcome is unchanged."
    # The reply is spelled out as it is on the wire: its status is not "ok".
    session.api.do_command.return_value = _reply(
        "job_finishing",
        message,
        abort_result="job_finishing",
        job_status="RUNNING",
        job_verdict="FINISHED:COMPLETED",
        job_id=JOB_ID,
    )

    assert session.abort_job(JOB_ID) == {
        "job_id": JOB_ID,
        "result": AbortJobResult.JOB_FINISHING,
        "job_status": "RUNNING",
        "verdict": "FINISHED:COMPLETED",
        "message": message,
        "resent": False,
    }

    session.api.do_command.assert_called_once_with(f"abort_job {JOB_ID}", props=None)
    sleep.assert_not_called()


def test_abort_job_says_that_the_request_was_sent_again(abort_session):
    session, sleep = abort_session
    session.api.do_command.side_effect = [
        {"status": APIStatus.ERROR_SERVER_CONNECTION, "details": "Server did not respond"},
        _reply(
            "ok",
            f"Job {JOB_ID} already finished with status FINISHED:ABORTED.",
            abort_result="already_finished",
            job_status="FINISHED:ABORTED",
            job_verdict="FINISHED:ABORTED",
            job_id=JOB_ID,
        ),
    ]

    # The server may have handled the request it did not answer: the caller can tell from the result.
    assert session.abort_job(JOB_ID) == {
        "job_id": JOB_ID,
        "result": AbortJobResult.ALREADY_FINISHED,
        "job_status": "FINISHED:ABORTED",
        "verdict": "FINISHED:ABORTED",
        "message": f"Job {JOB_ID} already finished with status FINISHED:ABORTED.",
        "resent": True,
    }

    assert [request.args[0] for request in session.api.do_command.call_args_list] == [f"abort_job {JOB_ID}"] * 2
    assert [wait.args[0] for wait in sleep.call_args_list] == [0.5]


def test_abort_job_sends_one_request_for_any_id_case(abort_session):
    session, sleep = abort_session
    # The server names the job by its resolved, lower-case id, whatever the caller typed.
    session.api.do_command.return_value = _reply(MetaStatusValue.ERROR, f"Job {JOB_ID} is starting; retry abort.")
    typed_ids = {"lower": JOB_ID, "upper": JOB_ID.upper(), "mixed": JOB_ID[:4].upper() + JOB_ID[4:]}
    requests = {}

    for case, typed_id in typed_ids.items():
        session.api.do_command.reset_mock()
        with pytest.raises(InternalError, match="is starting; retry abort."):
            session.abort_job(typed_id)
        requests[case] = [request.args[0] for request in session.api.do_command.call_args_list]

    # The same answer is handled in the same way for every spelling of the id: it is raised after one request.
    assert requests == {case: [f"abort_job {typed_id}"] for case, typed_id in typed_ids.items()}
    sleep.assert_not_called()


@pytest.mark.parametrize(
    "status,info,exception",
    [
        pytest.param(MetaStatusValue.ERROR, "unrelated abort failure", InternalError, id="error"),
        pytest.param(
            MetaStatusValue.INTERNAL_ERROR, "exception <class 'RuntimeError'>", InternalError, id="internal_error"
        ),
        pytest.param(MetaStatusValue.NOT_AUTHORIZED, "not allowed", AuthorizationError, id="not_authorized"),
        pytest.param(MetaStatusValue.INVALID_JOB_ID, JOB_ID, JobNotFound, id="invalid_job_id"),
    ],
)
def test_abort_job_sends_one_request_for_an_error_reply(abort_session, status, info, exception):
    session, sleep = abort_session
    session.api.do_command.return_value = _reply(status, info)

    with pytest.raises(exception):
        session.abort_job(JOB_ID)

    session.api.do_command.assert_called_once_with(f"abort_job {JOB_ID}", props=None)
    sleep.assert_not_called()
