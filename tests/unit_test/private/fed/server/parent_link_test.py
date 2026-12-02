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

"""What a server job process asks of its parent, and what it does with the answers."""

import pytest

from nvflare.apis.fl_constant import ServerCommandKey, ServerCommandNames
from nvflare.fuel.f3.cellnet.defs import ReturnCode
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.f3.cellnet.utils import make_reply
from nvflare.private.defs import CellChannel, CellMessageHeaderKeys, JobProcessReplyKey
from nvflare.private.fed.server.parent_link import ParentLink
from nvflare.private.fed.utils.end_cause import EndOutcome, EndReason, ProcessEndCause

JOB_ID = "job-1"
ROSTER = {"version": 8, "sites": {"site-1": {"state": "lost"}}}


def _stop(code, detail=None):
    return {JobProcessReplyKey.STOP: code, JobProcessReplyKey.DETAIL: detail}


class _Parent:
    """The parent's end of the job cell: notes each request and gives it the reply the test scripted."""

    def __init__(self):
        self.requests = []
        self.reply = make_reply(ReturnCode.OK, "", None)

    def send_request(self, **request):
        self.requests.append(request)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply

    def answer(self, payload, return_code=ReturnCode.OK):
        self.reply = make_reply(return_code, "", payload)


class _JobProcess:
    """The link of a job process to a scripted parent, with the end cause and the stop requests of the process."""

    def __init__(self):
        self.parent = _Parent()
        self.end_cause = ProcessEndCause()
        self.stops = []
        self.link = ParentLink(self.parent, JOB_ID, self.end_cause, self._stop_run)

    def _stop_run(self, outcome, reason, detail):
        self.stops.append((outcome, reason, detail))
        return self.end_cause.set(outcome, reason, detail)

    def cause(self):
        return self.end_cause.outcome, self.end_cause.reason, self.end_cause.detail


@pytest.fixture
def process():
    return _JobProcess()


def test_probe_is_a_request_for_this_job_and_no_directive_changes_nothing(process):
    process.link.probe()

    (request,) = process.parent.requests
    message = request.pop("request")
    assert request == {
        "target": FQCN.ROOT_SERVER,
        "channel": CellChannel.SERVER_PARENT_LISTENER,
        "topic": ServerCommandNames.HEARTBEAT,
        "timeout": ParentLink.PROBE_TIMEOUT,
        "optional": True,
    }
    assert message.headers == {CellMessageHeaderKeys.JOB_ID: JOB_ID}
    assert message.payload == {}
    assert process.stops == []
    assert not process.link.owner_gone.is_set()


@pytest.mark.parametrize(
    "directive, expected_stop, owner_gone",
    [
        pytest.param(
            _stop(EndReason.STOP_REQUESTED, "aborted by admin"),
            (EndOutcome.ABORTED, EndReason.STOP_REQUESTED, "aborted by admin"),
            False,
            id="stop_requested",
        ),
        pytest.param(
            _stop(EndReason.STOP_REQUESTED),
            (EndOutcome.ABORTED, EndReason.STOP_REQUESTED, "stop requested by the server"),
            False,
            id="stop_requested_without_detail",
        ),
        pytest.param(
            _stop(EndReason.NOT_TRACKED, "no such job"),
            (EndOutcome.ABORTED, EndReason.NOT_TRACKED, "no such job"),
            True,
            id="not_tracked",
        ),
        pytest.param(
            _stop("retired"),
            (EndOutcome.ABORTED, EndReason.NOT_TRACKED, "the server does not track this job"),
            True,
            id="unknown_directive",
        ),
    ],
)
def test_stop_directive_on_probe_stops_the_run(directive, expected_stop, owner_gone, process):
    process.parent.answer(directive)

    process.link.probe()

    assert process.cause() == expected_stop
    assert process.link.owner_gone.is_set() is owner_gone

    process.link.probe()

    assert process.stops == [expected_stop, expected_stop], "a repeated directive must stop the run again"
    assert process.cause() == expected_stop


@pytest.mark.parametrize("no_answer", ["timeout", "not_ready", "request_fails"])
def test_probe_without_an_answer_changes_nothing(no_answer, process):
    hook_calls = []
    process.link.on_roster = hook_calls.append
    answer_of_another_state = {**_stop(EndReason.STOP_REQUESTED), ServerCommandKey.ROSTER: ROSTER}
    if no_answer == "timeout":
        process.parent.answer(None, return_code=ReturnCode.TIMEOUT)
    elif no_answer == "not_ready":
        process.parent.answer(answer_of_another_state, return_code=ReturnCode.SERVICE_UNAVAILABLE)
    else:
        process.parent.reply = RuntimeError("the cell is closed")

    process.link.probe()

    assert len(process.parent.requests) == 1
    assert process.stops == []
    assert not process.end_cause.is_set()
    assert not process.link.owner_gone.is_set()
    assert hook_calls == []


def test_probe_sends_roster_version_and_hands_roster_to_hook(process):
    link, parent = process.link, process.parent
    parent.answer({ServerCommandKey.ROSTER: ROSTER})

    link.probe()

    assert CellMessageHeaderKeys.ROSTER_VERSION not in parent.requests[-1]["request"].headers

    handed = []
    link.roster_version = lambda: 7
    link.on_roster = lambda roster: handed.append((roster, process.end_cause.reason))
    parent.answer({**_stop(EndReason.STOP_REQUESTED), ServerCommandKey.ROSTER: ROSTER})

    link.probe()

    assert parent.requests[-1]["request"].get_header(CellMessageHeaderKeys.ROSTER_VERSION) == 7
    assert handed == [(ROSTER, EndReason.STOP_REQUESTED)], "the roster must come after the stop of the same answer"

    parent.answer(_stop(EndReason.STOP_REQUESTED))
    link.probe()
    parent.answer(None)
    link.probe()

    assert len(handed) == 1, "an answer without a roster reached the hook"

    def refuse(roster):
        handed.append((roster, "refused"))
        raise ValueError("unknown roster format")

    link.on_roster = refuse
    parent.answer({ServerCommandKey.ROSTER: ROSTER})

    link.probe()

    assert handed[-1] == (ROSTER, "refused")


def test_contact_during_the_end_sequence_probes_and_is_due_again_after_the_period(process):
    process.end_cause.set(EndOutcome.ABORTED, EndReason.STOP_REQUESTED, "aborted by admin")

    assert process.link.contact(3.0) == 3.0

    assert [request["topic"] for request in process.parent.requests] == [ServerCommandNames.HEARTBEAT]


@pytest.mark.parametrize("run_already_ended", [False, True])
def test_parent_loss_stops_the_run_and_marks_the_owner_gone(run_already_ended, process):
    if run_already_ended:
        process.end_cause.set(EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE)

    process.link.parent_lost()

    lost = (EndOutcome.ABORTED, EndReason.PARENT_LOST, "parent process is gone")
    assert process.link.owner_gone.is_set()
    assert process.stops == [lost]
    assert process.cause() == ((EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE, "") if run_already_ended else lost)
    assert process.parent.requests == []
