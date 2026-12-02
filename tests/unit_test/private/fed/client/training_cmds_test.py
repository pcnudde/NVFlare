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

from unittest.mock import MagicMock

import pytest

from nvflare.private.admin_defs import Message
from nvflare.private.defs import RequestHeader, TrainingTopic
from nvflare.private.fed.client.client_engine_internal_spec import ClientEngineInternalSpec
from nvflare.private.fed.client.training_cmds import AbortAppProcessor


def _abort_request(**headers):
    request = Message(topic=TrainingTopic.ABORT, body="")
    request.set_header(RequestHeader.JOB_ID, "job-1")
    for name, value in headers.items():
        request.set_header(name, value)
    return request


@pytest.mark.parametrize(
    "headers, reason",
    [
        ({RequestHeader.REASON: "aborted by an administrator"}, "aborted by an administrator"),
        ({}, "aborted by server"),
        ({RequestHeader.REASON: ""}, "aborted by server"),
    ],
    ids=["reason-header", "no-header", "empty-header"],
)
def test_abort_request_stops_the_job_with_the_reason_of_the_server(headers, reason):
    engine = MagicMock(spec=ClientEngineInternalSpec)
    engine.stop_job.return_value = "Abort signal has been sent to the client App."

    reply = AbortAppProcessor().process(_abort_request(**headers), engine)

    engine.stop_job.assert_called_once_with("job-1", reason)
    assert reply.topic == f"reply_{TrainingTopic.ABORT}"
    assert reply.body == "Abort signal has been sent to the client App."


def test_abort_request_needs_the_client_engine():
    with pytest.raises(TypeError, match="ClientEngineInternalSpec"):
        AbortAppProcessor().process(_abort_request(), object())
