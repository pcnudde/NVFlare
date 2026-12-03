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

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

import pytest

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey, SystemComponents, TaskResultReceipt
from nvflare.apis.fl_context import FLContext, FLContextManager
from nvflare.apis.fl_exception import FLCommunicationError
from nvflare.apis.shareable import ReservedHeaderKey, Shareable
from nvflare.fuel.f3.cellnet.core_cell import MessageHeaderKey, ReturnCode
from nvflare.private.defs import CellMessageHeaderKeys, ClientRegMsgKey, new_cell_message
from nvflare.private.fed.client.communicator import Communicator
from tests.timing_utils import ThreadGroup, isolate_time, join_thread, wait_for


class _RecordedStop(threading.Event):
    """Stop event of the heartbeat loop that records the timeout of each wait."""

    def __init__(self):
        super().__init__()
        self.timeouts = []
        self.waiting = threading.Event()

    def wait(self, timeout=None):
        self.timeouts.append(timeout)
        self.waiting.set()
        return super().wait(timeout)


class _InstantStop(_RecordedStop):
    """A recorded stop event whose waits return at once; it is set during the wait number ``end_after``."""

    def __init__(self, end_after=None):
        super().__init__()
        self._end_after = end_after

    def wait(self, timeout=None):
        self.timeouts.append(timeout)
        if len(self.timeouts) == self._end_after:
            self.set()
        return self.is_set()


def _reply(return_code, **headers):
    return new_cell_message({MessageHeaderKey.RETURN_CODE: return_code, **headers}, Shareable())


def _fail_on_sleep(monkeypatch):
    def sleep(seconds):
        pytest.fail(f"the heartbeat loop slept {seconds} s instead of waiting on its stop event")

    monkeypatch.setattr("nvflare.private.fed.client.communicator.time.sleep", sleep)


def _heartbeat_engine():
    engine = Mock()
    engine.new_context.return_value = FLContext()
    engine.get_all_job_ids.return_value = []
    return engine


def _run_heartbeat_loop(communicator, monkeypatch, interval, replies, engine=None):
    """Run the heartbeat loop over scripted replies, without waiting; it has to end in the wait after the last one.

    A reply is a cell message, or an exception for the request to raise. Returns the timeouts of the waits on the
    stop event, and the engine.
    """
    stop = communicator._heartbeat_stop = _InstantStop(end_after=len(replies))
    pending = list(replies)

    def send_request(**_kwargs):
        if not pending:
            pytest.fail(
                f"heartbeat {len(replies) + 1} was sent after {len(stop.timeouts)} waits on the stop event: "
                f"the loop had to end in wait {len(replies)}"
            )
        reply = pending.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    _fail_on_sleep(monkeypatch)
    engine = engine or _heartbeat_engine()
    communicator.cell = Mock()
    communicator.cell.send_request.side_effect = send_request
    communicator.send_heartbeat([], "project", "token", "session", "site-1", engine, interval)
    return SimpleNamespace(waits=stop.timeouts, engine=engine)


def test_get_site_config_from_loaded_client_config():
    site_config = {"labels": {"region": "us-east"}}
    communicator = Communicator(client_config={"client_name": "site-1", ClientRegMsgKey.SITE_CONFIG: site_config})

    assert communicator._get_site_config(FLContext()) == site_config


def test_get_site_config_ignores_non_dict_config():
    communicator = Communicator(client_config={"client_name": "site-1", ClientRegMsgKey.SITE_CONFIG: ["bad"]})

    assert communicator._get_site_config(FLContext()) is None


@pytest.mark.parametrize(
    "acknowledgement",
    [TaskResultReceipt.RECEIVED, TaskResultReceipt.TASK_CLOSED, TaskResultReceipt.RETRY, None, True, "accepted"],
)
@pytest.mark.parametrize("mismatch", [None, "task", "attempt", "workflow", "payload", "headers"])
def test_fenced_submit_requires_explicit_assignment_bound_receipt(monkeypatch, acknowledgement, mismatch):
    communicator = Communicator(client_config={"client_name": "site-1"})
    fl_ctx = FLContextManager(identity_name="site-1", job_id="job-1").new_context()
    fl_ctx.set_prop(FLContextKey.SSID, "session", private=True, sticky=False)
    fl_ctx.set_prop(FLContextKey.TASK_RESULT_RECEIPT, TaskResultReceipt.RECEIVED, private=True, sticky=False)
    response = Shareable()
    for key, value, field in [
        (ReservedHeaderKey.TASK_ID, "task-1", "task"),
        (ReservedHeaderKey.TASK_ATTEMPT_ID, "attempt-1", "attempt"),
        (ReservedHeaderKey.WORKFLOW, "workflow", "workflow"),
    ]:
        response.set_header(key, "other" if mismatch == field else value)
    response.set_header(ReservedHeaderKey.TASK_RESULT_RECEIPT, acknowledgement)
    if mismatch == "headers":
        response[ReservedHeaderKey.HEADERS] = "malformed"
    communicator.cell = Mock()

    def send_request(**kwargs):
        kwargs["request"].set_header(MessageHeaderKey.PAYLOAD_LEN, 0)
        return new_cell_message(
            {MessageHeaderKey.RETURN_CODE: ReturnCode.OK}, None if mismatch == "payload" else response
        )

    communicator.cell.send_request.side_effect = send_request
    monkeypatch.setattr("nvflare.private.fed.client.communicator.determine_parent_fqcn", lambda *_args: "server")
    submitted = Shareable()
    submitted.add_cookie(FLContextKey.TASK_ID, "task-1")
    submitted.add_cookie(FLContextKey.TASK_ATTEMPT_ID, "attempt-1")
    submitted.add_cookie(ReservedHeaderKey.WORKFLOW, "workflow")
    rc = communicator.submit_update("project", "token", "session", fl_ctx, "site-1", submitted, "train")
    valid = mismatch is None and acknowledgement in (
        TaskResultReceipt.RECEIVED,
        TaskResultReceipt.TASK_CLOSED,
        TaskResultReceipt.RETRY,
    )
    expected_rc = ReturnCode.OK if valid and acknowledgement != TaskResultReceipt.RETRY else ReturnCode.COMM_ERROR
    assert rc == expected_rc
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == (acknowledgement if valid else None)


def test_unfenced_old_server_preserves_legacy_transport_success_with_unknown_receipt(monkeypatch):
    communicator = Communicator(client_config={"client_name": "site-1"})
    fl_ctx = FLContextManager(identity_name="site-1", job_id="job-1").new_context()
    fl_ctx.set_prop(FLContextKey.SSID, "session", private=True, sticky=False)
    communicator.cell = Mock()

    def send_request(**kwargs):
        kwargs["request"].set_header(MessageHeaderKey.PAYLOAD_LEN, 0)
        return new_cell_message({MessageHeaderKey.RETURN_CODE: ReturnCode.OK}, Shareable())

    communicator.cell.send_request.side_effect = send_request
    monkeypatch.setattr("nvflare.private.fed.client.communicator.determine_parent_fqcn", lambda *_args: "server")
    assert (
        communicator.submit_update("project", "token", "session", fl_ctx, "site-1", Shareable(), "train")
        == ReturnCode.OK
    )
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) is None


@pytest.mark.parametrize("token_valid", [True, False])
def test_rejected_heartbeat_requires_registration_only_when_old_token_no_longer_verifies(token_valid):
    communicator = Communicator(client_config={"client_name": "site-1"}, secure_train=True)
    communicator.token = "old-token"
    communicator.token_signature = "old-signature"
    communicator._authenticator = MagicMock()
    verifier = MagicMock()
    verifier.verify.return_value = token_valid
    communicator._authenticator.challenge_server.return_value = ("nonce", verifier)
    communicator.client_registration = MagicMock(return_value=("new-token", "new-signature", "new-session"))
    client = SimpleNamespace(token="old-token", token_signature="old-signature", ssid="old-session")
    ctx = FLContext()
    ctx.set_prop(SystemComponents.FED_CLIENT, client)
    communicator._check_server_session("site-1", "project", ctx)

    verifier.verify.assert_called_once_with("site-1", "old-token", "old-signature", log_error=False)
    if token_valid:
        communicator.client_registration.assert_not_called()
        assert client.token == "old-token"
    else:
        communicator.client_registration.assert_called_once_with(
            "site-1", "project", ctx, timeout=communicator.maint_msg_timeout
        )
        assert (client.token, client.token_signature, client.ssid) == ("new-token", "new-signature", "new-session")
        assert ctx.get_prop(FLContextKey.CLIENT_TOKEN) == "new-token"


@pytest.mark.parametrize("first_challenge", ["unreachable", "untrusted", "new-key"])
@pytest.mark.parametrize("failure_code", [ReturnCode.UNAUTHENTICATED, ReturnCode.TIMEOUT])
def test_heartbeat_recovery_retries_without_a_direct_connection_event(monkeypatch, first_challenge, failure_code):
    communicator = Communicator(client_config={"client_name": "site-1"}, secure_train=True)
    communicator.token, communicator.token_signature = "old-token", "old-signature"
    client = SimpleNamespace(token="old-token", token_signature="old-signature", ssid="old-session")
    ctx = FLContext()
    ctx.set_prop(SystemComponents.FED_CLIENT, client)
    engine = Mock()
    engine.new_context.return_value = ctx
    engine.get_all_job_ids.return_value = []
    communicator._authenticator = Mock()
    verifier = Mock()
    verifier.verify.return_value = False
    challenge = ("nonce", verifier)
    first = {
        "unreachable": (None, None),
        "untrusted": FLCommunicationError("Invalid server identity"),
        "new-key": challenge,
    }[first_challenge]
    communicator._authenticator.challenge_server.side_effect = [first, challenge]
    communicator.client_registration = Mock(return_value=("new-token", "new-signature", "new-session"))

    def heartbeat(**kwargs):
        if communicator.cell.send_request.call_count == 3:
            communicator.heartbeat_done = True
            return new_cell_message({MessageHeaderKey.RETURN_CODE: ReturnCode.OK}, Shareable())
        return new_cell_message({MessageHeaderKey.RETURN_CODE: failure_code}, Shareable())

    communicator.cell = Mock()
    communicator.cell.send_request.side_effect = heartbeat
    communicator._heartbeat_stop = _InstantStop()
    communicator.send_heartbeat([], "project", "old-token", "old-session", "site-1", engine, 2)

    assert communicator._authenticator.challenge_server.call_count == 2
    assert communicator.client_registration.call_count == (2 if first_challenge == "new-key" else 1)
    assert client.token == "new-token"


def _heartbeat_payloads(communicator, count):
    """Payloads of the heartbeats sent in ``count`` passes of the heartbeat loop, which run without waiting."""
    passes = []
    payloads = []

    def end_the_loop_after_the_last_pass(event_type, _fl_ctx):
        if event_type == EventType.BEFORE_CLIENT_HEARTBEAT:
            passes.append(event_type)
            communicator.heartbeat_done = len(passes) == count

    def accept(**kwargs):
        payloads.append(kwargs["request"].payload)
        return _reply(ReturnCode.OK)

    engine = _heartbeat_engine()
    engine.fire_event.side_effect = end_the_loop_after_the_last_pass
    communicator.cell = Mock()
    communicator.cell.send_request.side_effect = accept
    communicator._heartbeat_stop = _InstantStop()
    communicator.send_heartbeat([], "project", "token", "session", "site-1", engine, 2)
    return payloads


def test_every_heartbeat_carries_site_config():
    site_config = {"allow_log_streaming": False, "labels": {"region": "us-east"}}
    communicator = Communicator(client_config={"client_name": "site-1", ClientRegMsgKey.SITE_CONFIG: site_config})

    payloads = _heartbeat_payloads(communicator, count=3)

    assert [payload.get(ClientRegMsgKey.SITE_CONFIG) for payload in payloads] == [site_config] * 3


@pytest.mark.parametrize(
    "client_config",
    [{"client_name": "site-1"}, {"client_name": "site-1", ClientRegMsgKey.SITE_CONFIG: ["bad"]}],
    ids=["not-configured", "not-a-dict"],
)
def test_heartbeat_carries_no_site_config_when_the_site_has_none_to_send(client_config):
    communicator = Communicator(client_config=client_config)

    payloads = _heartbeat_payloads(communicator, count=2)

    assert len(payloads) == 2
    assert all(ClientRegMsgKey.SITE_CONFIG not in payload for payload in payloads)


@pytest.mark.parametrize("interval", [1, 1.9, 3, 10])
def test_heartbeat_period(monkeypatch, interval):
    communicator = Communicator(client_config={"client_name": "site-1"})

    loop = _run_heartbeat_loop(communicator, monkeypatch, interval, replies=[_reply(ReturnCode.OK)] * 3)

    assert communicator.cell.send_request.call_count == 3
    assert loop.waits == [float(interval)] * 3


@pytest.mark.parametrize("interval", [0, 0.2, -5, float("nan")])
def test_heartbeat_interval_is_clamped(monkeypatch, interval):
    communicator = Communicator(client_config={"client_name": "site-1"})

    loop = _run_heartbeat_loop(communicator, monkeypatch, interval, replies=[_reply(ReturnCode.OK)] * 2)

    assert communicator.cell.send_request.call_count == 2
    assert loop.waits == [1.0, 1.0]


def test_heartbeat_interval_is_limited_to_the_longest_wait(monkeypatch):
    communicator = Communicator(client_config={"client_name": "site-1"})

    loop = _run_heartbeat_loop(communicator, monkeypatch, float("inf"), replies=[_reply(ReturnCode.OK)] * 2)

    assert communicator.cell.send_request.call_count == 2
    assert loop.waits == [threading.TIMEOUT_MAX] * 2


@pytest.mark.parametrize("failure", ["rejected", "request-raises"])
def test_heartbeat_failure_waits_on_the_event(monkeypatch, failure):
    communicator = Communicator(client_config={"client_name": "site-1"})
    failed = _reply(ReturnCode.UNAUTHENTICATED) if failure == "rejected" else RuntimeError("no route to the server")

    loop = _run_heartbeat_loop(communicator, monkeypatch, interval=30, replies=[failed, _reply(ReturnCode.OK)])

    assert communicator.cell.send_request.call_count == 2
    assert loop.waits == [5.0, 30.0]


@pytest.mark.parametrize("secure_train", [False, True], ids=["plain", "secure"])
def test_heartbeat_answered_with_a_communication_error_waits_the_normal_interval(monkeypatch, secure_train):
    communicator = Communicator(client_config={"client_name": "site-1"}, secure_train=secure_train)
    communicator._authenticator = Mock()
    replies = [_reply(ReturnCode.COMM_ERROR), _reply(ReturnCode.OK)]

    loop = _run_heartbeat_loop(communicator, monkeypatch, interval=30, replies=replies)

    assert communicator.cell.send_request.call_count == 2
    assert loop.waits == [30.0, 30.0]
    communicator._authenticator.challenge_server.assert_not_called()


@pytest.mark.parametrize(
    "secure_train, server_authenticated, expected_waits",
    [(False, False, [30.0, 30.0]), (True, True, [30.0, 30.0]), (True, False, [5.0, 30.0])],
    ids=["plain", "secure-server-authenticated", "secure-server-not-authenticated"],
)
def test_timed_out_heartbeat_is_retried_early_only_when_the_server_check_fails(
    monkeypatch, secure_train, server_authenticated, expected_waits
):
    communicator = Communicator(client_config={"client_name": "site-1"}, secure_train=secure_train)
    verifier = Mock(**{"verify.return_value": True}) if server_authenticated else None
    communicator._authenticator = Mock()
    communicator._authenticator.challenge_server.return_value = (None, verifier)
    replies = [_reply(ReturnCode.TIMEOUT), _reply(ReturnCode.OK)]

    loop = _run_heartbeat_loop(communicator, monkeypatch, interval=30, replies=replies)

    assert communicator.cell.send_request.call_count == 2
    assert loop.waits == expected_waits
    assert communicator._authenticator.challenge_server.call_count == (1 if secure_train else 0)


@pytest.mark.parametrize("secure_train", [False, True], ids=["plain", "server-session-check-fails"])
def test_rejected_heartbeat_still_stops_the_jobs_the_server_names(monkeypatch, secure_train):
    communicator = Communicator(client_config={"client_name": "site-1"}, secure_train=secure_train)
    communicator._authenticator = Mock()
    communicator._authenticator.challenge_server.return_value = (None, None)
    rejected = _reply(ReturnCode.UNAUTHENTICATED, **{CellMessageHeaderKeys.ABORT_JOBS: ["job-1", "job-2"]})

    loop = _run_heartbeat_loop(communicator, monkeypatch, interval=30, replies=[rejected])

    assert loop.engine.stop_job.call_args_list == [
        call("job-1", "job is not running on the server"),
        call("job-2", "job is not running on the server"),
    ]
    assert communicator._authenticator.challenge_server.call_count == (1 if secure_train else 0)
    assert loop.waits == [5.0]


@pytest.mark.parametrize(
    "abort_jobs", ["job-1", ["job-1", 7], {"job-1": True}], ids=["a-string", "a-non-string-entry", "a-dict"]
)
def test_malformed_abort_jobs_stops_nothing_and_does_not_fail_the_heartbeat(monkeypatch, abort_jobs):
    communicator = Communicator(client_config={"client_name": "site-1"})
    replies = [_reply(ReturnCode.OK, **{CellMessageHeaderKeys.ABORT_JOBS: abort_jobs}), _reply(ReturnCode.OK)]

    loop = _run_heartbeat_loop(communicator, monkeypatch, interval=30, replies=replies)

    loop.engine.stop_job.assert_not_called()
    assert loop.waits == [30.0, 30.0]


def test_job_that_cannot_be_stopped_does_not_fail_the_heartbeat(monkeypatch):
    communicator = Communicator(client_config={"client_name": "site-1"})
    replies = [_reply(ReturnCode.OK, **{CellMessageHeaderKeys.ABORT_JOBS: ["job-1", "job-2"]}), _reply(ReturnCode.OK)]
    engine = _heartbeat_engine()
    engine.stop_job.side_effect = RuntimeError("executor unavailable")

    loop = _run_heartbeat_loop(communicator, monkeypatch, interval=30, replies=replies, engine=engine)

    engine.stop_job.assert_called_once_with("job-1", "job is not running on the server")
    assert loop.waits == [30.0, 30.0]


def test_heartbeat_done_ends_the_wait(monkeypatch):
    communicator = Communicator(client_config={"client_name": "site-1"})
    stop = communicator._heartbeat_stop = _RecordedStop()
    _fail_on_sleep(monkeypatch)
    communicator.cell = Mock()
    communicator.cell.send_request.return_value = _reply(ReturnCode.OK)
    assert communicator.heartbeat_done is False

    with ThreadGroup(stop) as threads:
        loop = threads.start(
            communicator.send_heartbeat, [], "project", "token", "session", "site-1", _heartbeat_engine(), 60
        )
        wait_for(
            lambda: stop.waiting.is_set() or not loop.is_alive(),
            message="the heartbeat loop did not wait on its stop event",
        )
        communicator.heartbeat_done = True
        assert communicator.heartbeat_done is True
        join_thread(loop)

    assert stop.timeouts == [60.0]
    assert communicator.cell.send_request.call_count == 1
    communicator.heartbeat_done = False
    assert communicator.heartbeat_done is False
    assert not stop.is_set()


def test_cancelled_registration_preserves_existing_authentication():
    communicator = Communicator(client_config={"client_name": "site-1"}, cell=Mock())
    communicator.token, communicator.token_signature, communicator.ssid = "old-token", "old-signature", "old-session"
    with patch("nvflare.private.fed.client.communicator.Authenticator") as factory:
        factory.return_value.authenticate.return_value = (None, None, None, None)
        with pytest.raises(FLCommunicationError, match="did not complete"):
            communicator.client_registration("site-1", "project", FLContext(), timeout=5)
        assert factory.call_args.kwargs["timeout"] == 5

    assert (communicator.token, communicator.token_signature, communicator.ssid) == (
        "old-token",
        "old-signature",
        "old-session",
    )


@pytest.fixture(autouse=True)
def _isolate_module_clock(monkeypatch):
    isolate_time(monkeypatch, "nvflare.private.fed.client.communicator")
