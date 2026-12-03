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

import threading
from types import SimpleNamespace

import pytest

import nvflare
from nvflare.apis.fl_constant import ServerCommandKey, ServerCommandNames
from nvflare.fuel.f3.cellnet.defs import ReturnCode
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.f3.cellnet.utils import make_reply
from nvflare.private.defs import CellChannel, CellMessageHeaderKeys, JobProcessReplyKey
from nvflare.private.fed.server import parent_link
from nvflare.private.fed.server.parent_link import ParentLink
from nvflare.private.fed.utils.end_cause import EndOutcome, EndReason, ProcessEndCause
from tests.timing_utils import WAIT_TIMEOUT, ManualClock, ThreadGroup

JOB_ID = "job-1"
ROSTER = {"version": 8, "sites": {"site-1": {"state": "lost"}}}
PARTICIPANTS = {
    ServerCommandKey.JOB_ID: JOB_ID,
    ServerCommandKey.CLIENTS: [{"name": "site-1"}],
    ServerCommandKey.ROSTER: {
        "version": 0,
        "min_sites": 1,
        "required_sites": [],
        "sites": {"site-1": {"state": "ok", "reason": "", "detail": ""}},
    },
    ServerCommandKey.CLIENT_TOKENS: {"site-1": "token-1"},
}
PROBE = ServerCommandNames.HEARTBEAT
REPORT = ServerCommandNames.UPDATE_RUN_STATUS
FAILED_RUN = (EndOutcome.EXECUTION_EXCEPTION, EndReason.FATAL_SYSTEM_ERROR, "fatal system error reported by site-1")
PROBE_PERIOD = 3.0


def _stop(code, detail=None):
    return {JobProcessReplyKey.STOP: code, JobProcessReplyKey.DETAIL: detail}


class _Parent:
    """The parent's end of the job cell: notes each request and gives it the reply the test scripted.

    The cell is connected to the parent unless the test says otherwise; ``connect`` then makes the connection.
    """

    def __init__(self):
        self.requests = []
        self.reply = make_reply(ReturnCode.OK, "", None)
        self.script = []
        self.on_request = None
        self.core_cell = self
        self.connected = True
        self.connected_at_request = []
        self.connection_checked = threading.Event()
        self.on_connection_check = None
        self._connected_cb = None

    def send_request(self, **request):
        self.requests.append(request)
        self.connected_at_request.append(self.connected)
        if self.on_request is not None:
            self.on_request()
        reply = self.script.pop(0) if self.script else self.reply
        if isinstance(reply, Exception):
            raise reply
        return reply

    def answer(self, payload, return_code=ReturnCode.OK, error=""):
        self.reply = make_reply(return_code, error, payload)

    def set_cell_connected_cb(self, cb, *args, **kwargs):
        self._connected_cb = cb

    def is_cell_connected(self, target_fqcn):
        assert target_fqcn == FQCN.ROOT_SERVER
        connected = self.connected
        if self.on_connection_check is not None:
            hook, self.on_connection_check = self.on_connection_check, None
            hook()
        self.connection_checked.set()
        return connected

    def connect(self):
        self.connected = True
        if self._connected_cb is not None:
            self._connected_cb(SimpleNamespace(get_fqcn=lambda: FQCN.ROOT_SERVER))

    set = connect  # lets a ThreadGroup end a connection wait that a failed test left behind


# No scripted wait takes real time, so a loop that does not end is failed by the number of its waits.
MAX_WAITS = 50


class _EndCause(ProcessEndCause):
    """The end cause of the process; a wait for it is noted and handed to the test instead of being spent."""

    def __init__(self):
        super().__init__()
        self.waits = []
        self.on_wait = None

    def wait(self, timeout=None):
        assert len(self.waits) < MAX_WAITS, "the wait for the end cause is repeated without end"
        self.waits.append(timeout)
        if self.on_wait is not None:
            self.on_wait(timeout)
        return self.is_set()


class _OwnerGone(threading.Event):
    """The loss of the owner of the process; a wait for it is noted and handed to the test instead of being spent."""

    def __init__(self):
        super().__init__()
        self.waits = []
        self.on_wait = None

    def wait(self, timeout=None):
        assert len(self.waits) < MAX_WAITS, "the wait for the loss of the owner is repeated without end"
        self.waits.append(timeout)
        if self.on_wait is not None:
            self.on_wait(timeout)
        return self.is_set()


class _JobProcess:
    """The link of a job process to a scripted parent, with the end cause and the stop requests of the process."""

    def __init__(self):
        self.parent = _Parent()
        self.end_cause = _EndCause()
        self.stops = []
        self.link = ParentLink(self.parent, JOB_ID, self.end_cause, self._stop_run)
        self.link.owner_gone = self.owner_gone = _OwnerGone()

    def _stop_run(self, outcome, reason, detail):
        self.stops.append((outcome, reason, detail))
        return self.end_cause.set(outcome, reason, detail)

    def cause(self):
        return self.end_cause.outcome, self.end_cause.reason, self.end_cause.detail

    def asked(self):
        return [request["topic"] for request in self.parent.requests]

    def parent_has_answered_before(self):
        self.link.probe()
        assert self.asked() == [PROBE]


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

    assert process.link.contact(PROBE_PERIOD) == PROBE_PERIOD

    assert process.asked() == [PROBE]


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


def _unanswered(return_code=ReturnCode.TIMEOUT):
    return make_reply(return_code, "", None)


def test_hello_carries_version_and_rejection_is_fatal(process):
    process.parent.answer(PARTICIPANTS)

    assert process.link.hello() == PARTICIPANTS

    (request,) = process.parent.requests
    message = request.pop("request")
    assert request == {
        "target": FQCN.ROOT_SERVER,
        "channel": CellChannel.SERVER_PARENT_LISTENER,
        "topic": ServerCommandNames.GET_CLIENTS,
        "timeout": ParentLink.HELLO_TIMEOUT_MIN,
        "optional": True,
    }
    assert message.headers == {
        CellMessageHeaderKeys.JOB_ID: JOB_ID,
        CellMessageHeaderKeys.NVFLARE_VERSION: nvflare.__version__,
    }
    assert message.payload == {}
    assert process.end_cause.waits == [], "an answered hello must not wait"

    rejection = "job process version 2.9.0 does not match parent version 2.10.0; rebuild the job image"
    process.parent.answer(None, return_code=ReturnCode.INVALID_REQUEST, error=rejection)

    with pytest.raises(RuntimeError, match=rejection):
        process.link.hello()

    assert len(process.parent.requests) == 2, "a rejected hello must not be repeated"
    assert process.stops == []


def test_hello_waits_for_parent_connection(process):
    parent = process.parent
    parent.connected = False
    parent.answer(PARTICIPANTS)
    answers = []

    with ThreadGroup(parent) as threads:
        hello = threads.start(lambda: answers.append(process.link.hello()))
        assert parent.connection_checked.wait(WAIT_TIMEOUT), "the hello did not look for the parent connection"
        parent.connect()
        hello.join(WAIT_TIMEOUT)
        assert not hello.is_alive(), "the hello did not go on when the parent connection was made"

    assert answers == [PARTICIPANTS]
    assert parent.connected_at_request == [True], "the hello must be sent once, after the connection was made"
    assert process.end_cause.waits == []


def test_hello_budget_covers_connection_wait(process, monkeypatch):
    clock = ManualClock()
    monkeypatch.setattr(parent_link, "time", clock)
    parent = process.parent
    parent.connected = False
    parent.reply = _unanswered()

    def connect_late():
        clock.advance(ParentLink.HELLO_BUDGET - 2.0)
        parent.connect()

    parent.on_connection_check = connect_late
    parent.on_request = lambda: clock.advance(parent.requests[-1]["timeout"])
    process.end_cause.on_wait = clock.advance

    with pytest.raises(RuntimeError, match=f"job {JOB_ID}"):
        process.link.hello()

    spent = sum(request["timeout"] for request in parent.requests) + sum(process.end_cause.waits)
    assert spent == pytest.approx(2.0), "the attempts must get what the connection wait left of the budget"
    assert not process.end_cause.is_set()


def test_hello_without_parent_connection_fails_after_the_budget(process, monkeypatch):
    monkeypatch.setattr(ParentLink, "HELLO_BUDGET", 0.0)
    process.parent.connected = False

    with pytest.raises(RuntimeError, match="not connected to the parent"):
        process.link.hello()

    assert process.parent.requests == []
    assert not process.end_cause.is_set()


def test_hello_ends_when_cause_is_set_during_connection_wait(process):
    parent = process.parent
    parent.connected = False
    parent.answer(PARTICIPANTS)
    answers = []

    with ThreadGroup(parent) as threads:
        hello = threads.start(lambda: answers.append(process.link.hello()))
        assert parent.connection_checked.wait(WAIT_TIMEOUT), "the hello did not look for the parent connection"
        process.link.parent_lost()
        hello.join(WAIT_TIMEOUT)
        assert not hello.is_alive(), "the end cause did not end the wait for the parent connection"

    assert answers == [None]
    assert parent.requests == []
    assert process.end_cause.reason == EndReason.PARENT_LOST


def test_hello_asks_again_until_the_parent_answers(process):
    parent = process.parent
    parent.script = [
        _unanswered(ReturnCode.TIMEOUT),
        _unanswered(ReturnCode.SERVICE_UNAVAILABLE),
        RuntimeError("the cell is closed"),
        make_reply(ReturnCode.OK, "", PARTICIPANTS),
    ]

    assert process.link.hello() == PARTICIPANTS

    assert len(parent.requests) == 4
    assert process.end_cause.waits == pytest.approx([0.1, 0.2, 0.4])
    assert process.stops == []


@pytest.mark.parametrize(
    "answer",
    [None, {ServerCommandKey.JOB_ID: JOB_ID, ServerCommandKey.CLIENTS: None}, {ServerCommandKey.JOB_ID: JOB_ID}],
    ids=["no_payload", "participants_none", "participants_missing"],
)
def test_hello_answer_without_stop_and_without_participants_is_a_failure(answer, process):
    process.parent.answer(answer)

    # Returning None would mean "there is an end cause, no run": the process would end without one.
    with pytest.raises(RuntimeError, match=f"answered the hello of job {JOB_ID} without participants"):
        process.link.hello()

    assert len(process.parent.requests) == 1, "an answer of the parent must not be asked for again"
    assert process.end_cause.waits == []
    assert process.stops == []
    assert not process.end_cause.is_set()


def test_hello_that_the_parent_lost_is_asked_again_soon(process, monkeypatch):
    clock = ManualClock()
    monkeypatch.setattr(parent_link, "time", clock)
    parent = process.parent
    parent.script = [_unanswered()]
    parent.answer(PARTICIPANTS)

    def no_answer_until_the_timeout():
        if len(parent.requests) == 1:
            clock.advance(parent.requests[-1]["timeout"])

    parent.on_request = no_answer_until_the_timeout
    process.end_cause.on_wait = clock.advance
    start = clock.monotonic()

    assert process.link.hello() == PARTICIPANTS

    assert len(parent.requests) == 2
    lost = clock.monotonic() - start
    assert lost == pytest.approx(ParentLink.HELLO_TIMEOUT_MIN + ParentLink.HELLO_RETRY_MIN)
    assert lost < 1.0, "a hello that the parent lost must not hold up the start of the job"
    assert parent.requests[1]["timeout"] > parent.requests[0]["timeout"], "a slow parent must get more time to answer"


def test_hello_attempts_and_pauses_share_the_budget(process, monkeypatch):
    clock = ManualClock()
    monkeypatch.setattr(parent_link, "time", clock)
    parent = process.parent
    parent.reply = _unanswered()
    parent.on_request = lambda: clock.advance(parent.requests[-1]["timeout"])
    process.end_cause.on_wait = clock.advance

    with pytest.raises(RuntimeError, match=r"within 30.0 seconds \(8 attempts\)"):
        process.link.hello()

    timeouts = [request["timeout"] for request in parent.requests]
    assert timeouts == pytest.approx([0.5, 1.0, 2.0, 4.0, 5.0, 5.0, 5.0, 3.0])
    assert process.end_cause.waits == pytest.approx([0.1, 0.2, 0.4, 0.8, 1.0, 1.0, 1.0])


def test_hello_ends_when_cause_is_set_between_attempts(process):
    process.parent.reply = _unanswered()
    process.end_cause.on_wait = lambda _: process.link.parent_lost()

    assert process.link.hello() is None

    assert len(process.parent.requests) == 1
    assert process.end_cause.reason == EndReason.PARENT_LOST


def test_hello_is_not_sent_when_the_process_already_has_an_end_cause(process):
    process.parent.answer(PARTICIPANTS)
    process.end_cause.set(EndOutcome.ABORTED, EndReason.STOP_REQUESTED, "aborted by admin")

    assert process.link.hello() is None

    assert process.parent.requests == []


@pytest.mark.parametrize(
    "directive, expected_stop, owner_gone",
    [
        pytest.param(
            _stop(EndReason.STOP_REQUESTED, "aborted while starting"),
            (EndOutcome.ABORTED, EndReason.STOP_REQUESTED, "aborted while starting"),
            False,
            id="stop_requested",
        ),
        pytest.param(
            _stop(EndReason.NOT_TRACKED, "no such job"),
            (EndOutcome.ABORTED, EndReason.NOT_TRACKED, "no such job"),
            True,
            id="not_tracked",
        ),
    ],
)
def test_stop_directive_at_hello_means_no_run(directive, expected_stop, owner_gone, process):
    process.parent.answer({**PARTICIPANTS, **directive})

    assert process.link.hello() is None

    assert process.cause() == expected_stop
    assert process.link.owner_gone.is_set() is owner_gone
    assert len(process.parent.requests) == 1


def test_report_is_retried_until_acknowledged(process, monkeypatch):
    clock = ManualClock()
    monkeypatch.setattr(parent_link, "time", clock)
    link, parent = process.link, process.parent
    parent.script = [
        _unanswered(ReturnCode.TIMEOUT),
        _unanswered(ReturnCode.SERVICE_UNAVAILABLE),
        RuntimeError("the cell is closed"),
    ]
    process.end_cause.set(*FAILED_RUN)

    next_contact = link.contact(PROBE_PERIOD)

    assert process.asked() == [REPORT], "the end cause of the run must go to the parent as a request"
    assert next_contact == pytest.approx(ParentLink.REPORT_RETRY_INTERVAL)
    request = dict(parent.requests[0])
    message = request.pop("request")
    assert request == {
        "target": FQCN.ROOT_SERVER,
        "channel": CellChannel.SERVER_PARENT_LISTENER,
        "topic": REPORT,
        "timeout": ParentLink.REPORT_TIMEOUT,
        "optional": True,
    }
    assert message.headers == {CellMessageHeaderKeys.JOB_ID: JOB_ID}
    assert message.payload == {
        "outcome": EndOutcome.EXECUTION_EXCEPTION,
        "reason": EndReason.FATAL_SYSTEM_ERROR,
        "detail": "fatal system error reported by site-1",
        "time": process.end_cause.time,
    }

    assert link.contact(PROBE_PERIOD) == pytest.approx(ParentLink.REPORT_RETRY_INTERVAL)
    assert process.asked() == [REPORT], "an unanswered report must not be repeated before the retry interval"

    for attempts in (2, 3):
        clock.advance(ParentLink.REPORT_RETRY_INTERVAL)
        assert link.contact(PROBE_PERIOD) == pytest.approx(ParentLink.REPORT_RETRY_INTERVAL)
        assert process.asked() == [REPORT] * attempts
        assert link.report_owed()

    clock.advance(ParentLink.REPORT_RETRY_INTERVAL)
    assert link.contact(PROBE_PERIOD) == PROBE_PERIOD
    assert process.asked() == [REPORT] * 4
    assert not link.report_owed()

    assert link.contact(PROBE_PERIOD) == PROBE_PERIOD
    assert link.report_until_done()
    assert process.asked() == [REPORT] * 4 + [PROBE], "an acknowledged report must not be sent again"
    assert process.stops == []
    assert process.cause() == FAILED_RUN


@pytest.mark.parametrize(
    "outcome, reason",
    [
        (EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE),
        (EndOutcome.EXECUTION_EXCEPTION, EndReason.SITE_POLICY_VIOLATED),
        (EndOutcome.EXECUTION_EXCEPTION, EndReason.RUNNER_FAILED),
    ],
)
def test_every_cause_that_the_parent_cannot_know_is_reported(outcome, reason, process):
    process.end_cause.set(outcome, reason, "")

    assert process.link.report_owed()
    process.link.report_once()

    (request,) = process.parent.requests
    assert request["topic"] == REPORT
    assert request["request"].payload == {
        "outcome": outcome,
        "reason": reason,
        "detail": "",
        "time": process.end_cause.time,
    }
    assert not process.link.report_owed()


def test_report_uses_job_id_from_arguments(process):
    # A process that fails before it has a run has no run to take the job from.
    boot_failure = (EndOutcome.EXECUTION_EXCEPTION, EndReason.BOOT_FAILED, "ConfigError: no workflow is defined")
    process.end_cause.set(*boot_failure)

    assert process.link.report_until_done()

    (request,) = process.parent.requests
    assert request["topic"] == REPORT
    message = request["request"]
    assert message.get_header(CellMessageHeaderKeys.JOB_ID) == JOB_ID
    assert (message.payload["outcome"], message.payload["reason"], message.payload["detail"]) == boot_failure
    assert process.owner_gone.waits == []


def test_no_report_is_owed_before_the_run_has_an_end_cause(process):
    assert not process.link.report_owed()
    process.link.report_once()
    assert process.link.report_until_done()

    assert process.link.contact(PROBE_PERIOD) == PROBE_PERIOD
    assert process.asked() == [PROBE]


@pytest.mark.parametrize("reason", EndReason.PARENT_KNOWN)
def test_parent_requested_stop_is_not_reported(reason, process):
    process.end_cause.set(EndOutcome.ABORTED, reason, "the parent ended the job")

    assert not process.link.report_owed()
    process.link.report_once()
    assert process.link.contact(PROBE_PERIOD) == PROBE_PERIOD
    assert process.link.report_until_done()

    assert process.asked() == [PROBE], "the parent must not be told of an end that it caused itself"
    assert process.owner_gone.waits == []


def test_unacknowledged_report_is_given_up_after_the_budget(process, monkeypatch):
    clock = ManualClock()
    monkeypatch.setattr(parent_link, "time", clock)
    link, parent = process.link, process.parent
    process.parent_has_answered_before()
    parent.reply = _unanswered()
    parent.on_request = lambda: clock.advance(parent.requests[-1]["timeout"])
    process.owner_gone.on_wait = clock.advance
    process.end_cause.set(*FAILED_RUN)
    start = clock.monotonic()

    assert not link.report_until_done()

    assert link.report_owed()
    assert process.asked()[1:] == [REPORT] * 5
    assert process.owner_gone.waits == pytest.approx([ParentLink.REPORT_RETRY_INTERVAL] * 4)
    timeouts = [request["timeout"] for request in parent.requests[1:]]
    assert timeouts == pytest.approx([ParentLink.REPORT_TIMEOUT] * 4 + [2.0]), "the last attempt gets what is left"
    assert clock.monotonic() - start == pytest.approx(ParentLink.REPORT_BUDGET), "the budget bounds the attempts too"


def test_wait_for_the_next_report_attempt_ends_with_the_budget(process, monkeypatch):
    clock = ManualClock()
    monkeypatch.setattr(parent_link, "time", clock)
    link, parent = process.link, process.parent
    process.parent_has_answered_before()
    parent.reply = _unanswered()
    process.owner_gone.on_wait = clock.advance
    process.end_cause.set(*FAILED_RUN)

    assert not link.report_until_done(budget=ParentLink.REPORT_RETRY_INTERVAL / 2)

    assert process.asked()[1:] == [REPORT]
    assert process.owner_gone.waits == pytest.approx([ParentLink.REPORT_RETRY_INTERVAL / 2])


@pytest.mark.parametrize("lost", ["before_the_report", "between_attempts"])
def test_report_budget_ends_on_parent_loss(lost, process, monkeypatch):
    clock = ManualClock()
    monkeypatch.setattr(parent_link, "time", clock)
    link, parent = process.link, process.parent
    process.parent_has_answered_before()
    parent.reply = _unanswered()
    process.end_cause.set(*FAILED_RUN)
    if lost == "before_the_report":
        link.parent_lost()
    else:
        process.owner_gone.on_wait = lambda _: link.parent_lost()

    assert link.report_until_done(), "a report is no longer owed to a parent that is gone"

    assert not link.report_owed()
    if lost == "before_the_report":
        assert process.asked()[1:] == []
        assert process.owner_gone.waits == []
    else:
        assert process.asked()[1:] == [REPORT]
        assert process.owner_gone.waits == pytest.approx([ParentLink.REPORT_RETRY_INTERVAL])
    assert process.cause() == FAILED_RUN


def test_report_gets_one_attempt_when_the_parent_never_answered(process):
    process.parent.reply = _unanswered()
    process.end_cause.set(EndOutcome.EXECUTION_EXCEPTION, EndReason.BOOT_FAILED, "the parent did not answer the hello")

    assert not process.link.report_until_done()

    assert process.asked() == [REPORT]
    assert process.owner_gone.waits == []


BOOT_FAILURE = (EndOutcome.EXECUTION_EXCEPTION, EndReason.BOOT_FAILED, "ConfigError: no workflow is defined")


def test_report_of_a_boot_failure_waits_for_the_parent_connection(process):
    parent = process.parent
    parent.connected = False
    process.end_cause.set(*BOOT_FAILURE)
    reported = []

    with ThreadGroup(parent) as threads:
        report = threads.start(lambda: reported.append(process.link.report_until_done()))
        assert parent.connection_checked.wait(WAIT_TIMEOUT), "the report did not look for the parent connection"
        parent.connect()
        report.join(WAIT_TIMEOUT)
        assert not report.is_alive(), "the report did not go on when the parent connection was made"

    assert reported == [True]
    assert process.asked() == [REPORT]
    assert parent.connected_at_request == [True], "a report that is sent before the connection exists is lost"
    payload = parent.requests[0]["request"].payload
    assert (payload["outcome"], payload["reason"], payload["detail"]) == BOOT_FAILURE
    assert not process.owner_gone.is_set(), "the connection must not be taken for the loss of the parent"
    assert process.stops == []


def test_wait_for_the_parent_connection_before_a_report_ends_on_parent_loss(process, monkeypatch):
    # The wait must be ended by the loss of the parent, not by its own bound.
    monkeypatch.setattr(ParentLink, "REPORT_TIMEOUT", 10 * WAIT_TIMEOUT)
    parent = process.parent
    parent.connected = False
    process.end_cause.set(*BOOT_FAILURE)
    reported = []

    with ThreadGroup(parent) as threads:
        report = threads.start(lambda: reported.append(process.link.report_until_done()))
        assert parent.connection_checked.wait(WAIT_TIMEOUT), "the report did not look for the parent connection"
        process.link.parent_lost()
        report.join(WAIT_TIMEOUT)
        assert not report.is_alive(), "the loss of the parent did not end the wait for its connection"

    assert reported == [True], "a report is no longer owed to a parent that is gone"
    assert parent.requests == []
    assert process.cause() == BOOT_FAILURE


def test_report_without_parent_connection_gets_one_attempt_within_the_budget(process, monkeypatch):
    waits = []

    def never_connected(cell, target_fqcn, timeout, wake):
        waits.append((cell, target_fqcn, timeout))
        return False

    monkeypatch.setattr(parent_link, "wait_for_cell_connection", never_connected)
    process.parent.reply = _unanswered()
    process.end_cause.set(*BOOT_FAILURE)

    assert not process.link.report_until_done()

    assert waits == [(process.parent, FQCN.ROOT_SERVER, ParentLink.REPORT_TIMEOUT)]
    assert process.asked() == [REPORT]

    assert not process.link.report_until_done(budget=1.5)

    assert waits[1:] == [(process.parent, FQCN.ROOT_SERVER, 1.5)], "the wait for the connection is part of the budget"
    assert process.owner_gone.waits == []


def test_report_to_a_parent_that_answered_before_does_not_wait_for_the_connection(process, monkeypatch):
    monkeypatch.setattr(parent_link, "wait_for_cell_connection", lambda *_: pytest.fail("waited for the connection"))
    process.parent_has_answered_before()
    process.end_cause.set(*FAILED_RUN)

    assert process.link.report_until_done()

    assert process.asked() == [PROBE, REPORT]


@pytest.mark.parametrize("request_kind", ["hello", "probe", "report"])
def test_not_tracked_at_hello_probe_and_report(request_kind, process):
    link, parent = process.link, process.parent
    not_tracked = (EndOutcome.ABORTED, EndReason.NOT_TRACKED, "no such job")
    parent.answer(_stop(EndReason.NOT_TRACKED, "no such job"))

    if request_kind == "hello":
        assert link.hello() is None
    elif request_kind == "probe":
        link.probe()
    else:
        process.end_cause.set(*FAILED_RUN)
        link.report_once()

    assert link.owner_gone.is_set()
    assert process.stops == [not_tracked]
    assert process.cause() == (FAILED_RUN if request_kind == "report" else not_tracked)
    assert len(parent.requests) == 1

    assert not link.report_owed()
    assert link.report_until_done()
    assert len(parent.requests) == 1, "a parent that does not own the job must not be told how the run ended"


def test_stop_directive_in_the_answer_to_the_report_stops_the_run_again(process):
    stop = (EndOutcome.ABORTED, EndReason.STOP_REQUESTED, "aborted by admin")
    process.parent.answer(_stop(EndReason.STOP_REQUESTED, "aborted by admin"))
    process.end_cause.set(EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE)

    process.link.report_once()

    assert process.stops == [stop], "the stop must reach a run that is in its end sequence"
    assert process.cause() == (EndOutcome.COMPLETED, EndReason.WORKFLOWS_DONE, "")
    assert not process.link.report_owed()
    assert not process.link.owner_gone.is_set()
