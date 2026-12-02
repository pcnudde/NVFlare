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
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

import pytest

from nvflare.apis.client import Client
from nvflare.apis.controller_spec import ClientTask, SendOrder, Task, TaskCompletionStatus
from nvflare.apis.dxo import DXO, DataKind, from_file
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey, ReservedKey, ReturnCode, TaskResultReceipt
from nvflare.apis.fl_context import FLContextManager
from nvflare.apis.impl import wf_comm_server as subject
from nvflare.apis.impl.task_manager import TaskCheckStatus, TaskManager
from nvflare.apis.impl.wf_comm_server import WFCommServer, _DeadClientStatus
from nvflare.apis.job_def import JobMetaKey
from nvflare.apis.server_engine_spec import ServerEngineSpec
from nvflare.apis.shareable import ReservedHeaderKey, Shareable, make_reply
from nvflare.apis.signal import Signal
from nvflare.app_common.aggregators.intime_accumulate_model_aggregator import InTimeAccumulateWeightedAggregator
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.workflows.cross_site_model_eval import CrossSiteModelEval
from nvflare.app_common.workflows.fedavg import FedAvg
from nvflare.app_common.workflows.scatter_and_gather import ScatterAndGather
from nvflare.security.logging import SECURE_LOGGING_VAR_NAME
from tests.timing_utils import ManualClock, ThreadGroup, join_thread, wait_for

# A monitor tick no test waits out: a monitor that is stopped promptly was woken, not timed out.
_TICK_BEYOND_ANY_TEST = 60.0
# How long a waiter is watched to show that it stays blocked while nothing can release it.
_BLOCKED_WAITER_OBSERVATION = 0.1


def _make_wf_comm(clients, dead_names, min_sites=1, required_sites=None):
    """Build a WFCommServer with mocked engine, enrolled clients, and pre-declared dead clients."""
    mock_engine = Mock(spec=ServerEngineSpec)
    ctx_mgr = FLContextManager(
        engine=mock_engine,
        identity_name="__mock_server",
        job_id="job_1",
        public_stickers={},
        private_stickers={},
    )
    fl_ctx = ctx_mgr.new_context()
    fl_ctx.set_prop(
        FLContextKey.JOB_META,
        {
            JobMetaKey.MIN_CLIENTS: min_sites,
            JobMetaKey.MANDATORY_CLIENTS: required_sites or [],
        },
    )
    mock_engine.new_context.return_value = fl_ctx
    mock_engine.get_clients.return_value = clients

    wf = WFCommServer()
    wf._engine = mock_engine
    for name in dead_names:
        status = _DeadClientStatus()
        status.disconnect_time = 1.0  # non-None → deemed disconnected
        wf._dead_clients[name] = status
    return wf


@pytest.mark.parametrize("failure", [None, "callback", "filter"])
def test_receipt_survives_processing_failure_for_active_and_retired_retries(failure):
    callback = Mock(side_effect=RuntimeError("callback failed") if failure == "callback" else None)
    client = Client("site-1", "token")
    task = Task("train", Shareable(), result_received_cb=callback)
    task.props["___mgr"] = Mock()
    client_task = ClientTask(client, task)
    wf = WFCommServer()
    wf._client_task_map[client_task.id] = client_task
    client_task.props["___job_id"] = "job-1"
    fl_ctx = FLContextManager(identity_name="server", job_id="job-1").new_context()
    fl_ctx.set_peer_context(FLContextManager(identity_name="site-1", job_id="job-1").new_context())
    result = make_reply(ReturnCode.TASK_RESULT_FILTER_ERROR) if failure == "filter" else Shareable()
    result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, client_task.attempt_id)
    wf.process_submission(client, "train", client_task.id, result, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    # Preserve callback failure's completion status: an active-map retry must
    # keep that failed outcome even before the completed task is swept.
    wf.process_submission(client, "train", client_task.id, result, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    wf._remember_completed_client_task(client_task)
    wf._client_task_map.pop(client_task.id)
    wf.process_submission(client, "train", client_task.id, result, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    callback.assert_called_once()


def _assignment():
    client = Client("site-1", "token")
    task = Task("train", Shareable(), result_received_cb=Mock())
    task.props["___mgr"] = Mock()
    client_task = ClientTask(client, task)
    wf = WFCommServer()
    wf.controller = Mock()
    wf._client_task_map[client_task.id] = client_task
    client_task.props["___job_id"] = "job-1"
    ctx = FLContextManager(identity_name="server", job_id="job-1").new_context()
    ctx.set_peer_context(FLContextManager(identity_name="site-1", job_id="job-1").new_context())
    ctx.set_prop(FLContextKey.TASK_NAME, "train", private=True, sticky=False)
    return wf, client_task, ctx


@pytest.mark.parametrize("attempt_id", [None, "old-attempt", ""])
def test_missing_or_stale_attempt_never_invokes_result_callback(attempt_id):
    wf, client_task, fl_ctx = _assignment()
    result = Shareable()
    if attempt_id is not None:
        result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, attempt_id)
    wf.process_submission(client_task.client, "train", client_task.id, result, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.TASK_CLOSED
    client_task.task.result_received_cb.assert_not_called()
    assert client_task.result is None


@pytest.mark.parametrize("completed", [False, True])
def test_conflicting_duplicate_payload_does_not_replace_first_result(completed):
    wf, client_task, fl_ctx = _assignment()
    first = Shareable({"value": "first"})
    first.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, client_task.attempt_id)
    wf.process_submission(client_task.client, "train", client_task.id, first, fl_ctx)
    if completed:
        wf._remember_completed_client_task(client_task)
        wf._client_task_map.pop(client_task.id)
    second = Shareable({"value": "different"})
    second.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, client_task.attempt_id)
    assert not wf.check_submission(client_task.client, "train", client_task.id, second, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    wf.process_submission(client_task.client, "train", client_task.id, second, fl_ctx)
    client_task.task.result_received_cb.assert_called_once()
    assert client_task.result is first


@pytest.mark.parametrize("return_code", [ReturnCode.EXECUTION_EXCEPTION, ReturnCode.TASK_ABORTED, "custom.failure"])
@pytest.mark.parametrize("completed", [False, True])
def test_failed_result_still_receives_receipt_on_every_retry(return_code, completed):
    wf, client_task, fl_ctx = _assignment()
    first = make_reply(return_code)
    first.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, client_task.attempt_id)
    wf.process_submission(client_task.client, "train", client_task.id, first, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    if completed:
        wf._remember_completed_client_task(client_task)
        wf._client_task_map.pop(client_task.id)
    duplicate = make_reply(ReturnCode.OK)
    duplicate.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, client_task.attempt_id)
    wf.process_submission(client_task.client, "train", client_task.id, duplicate, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    client_task.task.result_received_cb.assert_called_once()
    assert client_task.result is first


@pytest.mark.parametrize("completed", [False, True])
@pytest.mark.parametrize(
    "hook",
    [
        "manager_rc",
        "callback_rc",
        "callback_replacement_rc",
        "callback_task_error",
        "callback_clear",
        "callback_processed_value",
    ],
)
def test_application_outcome_does_not_change_receipt(hook, completed):
    wf, client_task, fl_ctx = _assignment()
    first = Shareable()
    first.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, client_task.attempt_id)
    manager = client_task.task.props["___mgr"]
    if hook == "manager_rc":
        manager.check_task_result.side_effect = lambda result, *_args: result.set_return_code(ReturnCode.TASK_ABORTED)

    def callback(**kwargs):
        current = kwargs["client_task"]
        if hook == "callback_rc":
            current.result.set_return_code(ReturnCode.TASK_ABORTED)
        elif hook == "callback_replacement_rc":
            current.result = make_reply(ReturnCode.EXECUTION_EXCEPTION)
        elif hook == "callback_task_error":
            current.task.completion_status = TaskCompletionStatus.ERROR
        elif hook == "callback_clear":
            current.result = None
        elif hook == "callback_processed_value":
            current.result = {"consumed": True}

    client_task.task.result_received_cb.side_effect = callback
    wf.process_submission(client_task.client, "train", client_task.id, first, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    if completed:
        wf._remember_completed_client_task(client_task)
        wf._client_task_map.pop(client_task.id)
    duplicate = Shareable()
    duplicate.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, client_task.attempt_id)
    wf.process_submission(client_task.client, "train", client_task.id, duplicate, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    manager.check_task_result.assert_called_once()
    client_task.task.result_received_cb.assert_called_once()


@pytest.mark.parametrize("callback_result", [False, None, True])
@pytest.mark.parametrize("failure", [None, "return_code", "task_error"])
@pytest.mark.parametrize("completed", [False, True])
def test_callback_decision_does_not_change_consumed_result_receipt(callback_result, failure, completed):
    wf, assigned, fl_ctx = _assignment()
    first = Shareable()
    first.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)

    def callback(**kwargs):
        current = kwargs["client_task"]
        if failure == "return_code":
            current.result.set_return_code(ReturnCode.EXECUTION_EXCEPTION)
        elif failure == "task_error":
            current.task.completion_status = TaskCompletionStatus.ERROR
        current.result = None
        return callback_result

    assigned.task.result_received_cb.side_effect = callback
    wf.process_submission(assigned.client, "train", assigned.id, first, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    if completed:
        wf._remember_completed_client_task(assigned)
        wf._client_task_map.pop(assigned.id)
    duplicate = Shareable()
    duplicate.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)
    wf.process_submission(assigned.client, "train", assigned.id, duplicate, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    assigned.task.result_received_cb.assert_called_once()


def test_manager_exception_is_rethrown_but_attempt_retries_do_not_repeat_side_effects():
    wf, client_task, fl_ctx = _assignment()
    error = RuntimeError("manager failed after a side effect")
    manager = client_task.task.props["___mgr"]
    manager.check_task_result.side_effect = error
    result = Shareable()
    result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, client_task.attempt_id)
    with pytest.raises(RuntimeError, match="manager failed") as raised:
        wf.process_submission(client_task.client, "train", client_task.id, result, fl_ctx)
    assert raised.value is error
    assert client_task.result_received_time is not None
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    wf.process_submission(client_task.client, "train", client_task.id, result, fl_ctx)
    manager.check_task_result.assert_called_once()
    client_task.task.result_received_cb.assert_not_called()
    assert client_task.task.completion_status is None


def test_unknown_attempt_fenced_result_cannot_use_legacy_unknown_handler():
    wf, client_task, fl_ctx = _assignment()
    result = Shareable()
    result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, client_task.attempt_id)
    wf.process_submission(client_task.client, "train", "unknown", result, fl_ctx)
    wf.controller.process_result_of_unknown_task.assert_not_called()
    wf.process_submission(client_task.client, "train", "unknown", Shareable(), fl_ctx)
    wf.controller.process_result_of_unknown_task.assert_called_once()


def _retired_assignment(task_name="train", status=TaskCompletionStatus.TIMEOUT, swept=True):
    wf, original, _ = _assignment()
    fl_ctx = FLContextManager(identity_name="server", job_id="job-1").new_context()
    fl_ctx.set_peer_context(FLContextManager(identity_name=original.client.name, job_id="job-1").new_context())
    wf._engine = Mock()
    wf._engine.new_context.return_value = fl_ctx
    wf._client_task_map.clear()
    original.task.name = task_name
    original.task.props["___mgr"].check_task_send.return_value = TaskCheckStatus.SEND
    wf._tasks = [original.task]
    _, task_id, data = wf.process_task_request(original.client, fl_ctx)
    assigned = wf._client_task_map[task_id]
    assigned.task.completion_status = status
    if swept:
        wf.check_tasks()
        assert wf.get_num_standing_tasks() == 0
    result = Shareable({"late": True})
    result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, data.get_task_attempt_id())
    return wf, assigned, fl_ctx, result


@pytest.mark.parametrize("accepted", [False, True])
@pytest.mark.parametrize("swept", [False, True])
def test_fatal_retry_cannot_replace_a_received_publication(accepted, swept):
    wf, assigned, fl_ctx = _assignment()
    assigned.task.result_received_cb.return_value = accepted
    result = Shareable({"first": True})
    result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)
    wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    if swept:
        wf._remember_completed_client_task(assigned)
        wf._client_task_map.pop(assigned.id)
    fatal = make_reply(ReturnCode.UNSAFE_JOB)
    fatal.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)
    assert not wf.claim_submission(assigned.client, "train", assigned.id, fatal, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    assert assigned.result is result
    assigned.task.result_received_cb.assert_called_once()


@pytest.mark.parametrize("stage", ["active", "retired", "swept"])
@pytest.mark.parametrize("mismatch", ["client", "task", "attempt", "missing_attempt"])
def test_invalid_submission_cannot_claim_an_assignment(stage, mismatch):
    wf, assigned, fl_ctx, result = _retired_assignment(swept=stage == "swept")
    if stage == "active":
        assigned.task.completion_status = None
    client = Client("other-site", "token") if mismatch == "client" else assigned.client
    task_name = "other-task" if mismatch == "task" else "train"
    if mismatch in ("attempt", "missing_attempt"):
        result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, "other-attempt" if mismatch == "attempt" else None)
    assert not wf.claim_submission(client, task_name, assigned.id, result, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.TASK_CLOSED
    assert assigned.result_received_time is None
    completed = wf._completed_client_task_map.get(assigned.id)
    assert completed is None or not completed.received
    result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)
    assert wf.claim_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    wf.finish_submission(assigned.id, fl_ctx)
    wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    assert assigned.result is None
    assigned.task.result_received_cb.assert_not_called()
    assigned.task.props["___mgr"].check_task_result.assert_not_called()
    wf.controller.process_result_of_unknown_task.assert_not_called()


def test_unfenced_legacy_claim_does_not_fabricate_an_assignment():
    wf, assigned, fl_ctx = _assignment()
    result = Shareable()
    assert wf.claim_submission(assigned.client, "train", "unknown", result, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    assert not wf._completed_client_task_map
    result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)
    assert not wf.claim_submission(assigned.client, "train", "unknown", result, fl_ctx)
    wf.controller.process_result_of_unknown_task.assert_not_called()


@pytest.mark.parametrize("swept", [False, True])
@pytest.mark.parametrize("status", [TaskCompletionStatus.TIMEOUT, TaskCompletionStatus.CANCELLED])
def test_exact_first_late_assigned_result_reaches_unknown_hook_once(status, swept):
    wf, assigned, fl_ctx, result = _retired_assignment(status=status, swept=swept)
    assert wf.check_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    wf.controller.process_result_of_unknown_task.assert_called_once_with(
        assigned.client, "train", assigned.id, result, fl_ctx
    )
    assigned.task.result_received_cb.assert_not_called()
    # A void legacy hook does not invent successful result admission.
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    duplicate = Shareable({"replacement": True})
    duplicate.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)
    wf.process_submission(assigned.client, "train", assigned.id, duplicate, fl_ctx)
    if not swept:
        wf.check_tasks()
        wf.process_submission(assigned.client, "train", assigned.id, duplicate, fl_ctx)
    wf.controller.process_result_of_unknown_task.assert_called_once()
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED


@pytest.mark.parametrize("swept", [False, True])
@pytest.mark.parametrize("cookie_only", [False, True])
def test_scatter_and_gather_aggregates_first_authenticated_late_result_once(swept, cookie_only):
    wf, assigned, fl_ctx, result = _retired_assignment(swept=swept)
    if cookie_only:
        result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, None)
        result.add_cookie(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)
    controller = ScatterAndGather()
    controller._phase = AppConstants.PHASE_TRAIN
    controller._current_round = 0
    controller.fire_event = Mock()
    controller.aggregator = InTimeAccumulateWeightedAggregator(expected_data_kind=DataKind.WEIGHTS)
    controller.aggregator.handle_event(EventType.START_RUN, fl_ctx)
    wf.controller = controller
    DXO(DataKind.WEIGHTS, {"weight": 3.0}).update_shareable(result)
    result.set_peer_props({ReservedKey.IDENTITY_NAME: assigned.client.name})
    result.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
    wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    assert fl_ctx.get_prop(AppConstants.AGGREGATION_ACCEPTED) is True
    # The void late hook preserves its established behavior; it does not opt in
    # to a new admission ACK merely because aggregation accepted a contribution.
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    helper = controller.aggregator.dxo_aggregators[""].aggregation_helper
    assert helper.get_len() == 1
    DXO(DataKind.WEIGHTS, {"weight": 100.0}).update_shareable(result)
    wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    assert helper.get_len() == 1
    assert helper.get_result() == {"weight": 3.0}
    assert controller.fire_event.call_count == 2


@pytest.mark.parametrize("swept", [False, True])
def test_fedavg_first_late_result_keeps_existing_unknown_hook_behavior(swept):
    wf, assigned, fl_ctx, result = _retired_assignment(swept=swept)
    controller = FedAvg(num_clients=1)
    wf.controller = controller
    # Current FedAvg's late hook publishes TRAINING_RESULT for consumers; its
    # ordinary in-time callback is reserved for a standing assignment.
    hook = Mock(wraps=controller.process_result_of_unknown_task)
    controller.process_result_of_unknown_task = hook
    DXO(DataKind.WEIGHTS, {"weight": 3.0}).update_shareable(result)
    wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    assert fl_ctx.get_prop(AppConstants.TRAINING_RESULT) is result
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    retry = make_reply(ReturnCode.OK)
    retry.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)
    wf.process_submission(assigned.client, "train", assigned.id, retry, fl_ctx)
    assert fl_ctx.get_prop(AppConstants.TRAINING_RESULT) is result
    hook.assert_called_once()


@pytest.mark.parametrize("task_name", [AppConstants.TASK_SUBMIT_MODEL, AppConstants.TASK_VALIDATION])
@pytest.mark.parametrize("swept", [False, True])
@pytest.mark.parametrize("cookie_only", [False, True])
def test_cross_site_model_eval_stores_exact_late_assigned_contribution_once(tmp_path, task_name, swept, cookie_only):
    wf, assigned, fl_ctx, result = _retired_assignment(task_name=task_name, swept=swept)
    if cookie_only:
        # Existing job clients echo cookies without adding an attempt header.
        result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, None)
        result.add_cookie(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)
        result.add_cookie(ReservedHeaderKey.TASK_ATTEMPT_REQUIRED, True)
    controller = CrossSiteModelEval()
    controller.fire_event = Mock()
    controller._send_validation_task = Mock()
    controller._cross_val_models_dir = str(tmp_path)
    controller._cross_val_results_dir = str(tmp_path)
    wf.controller = controller
    data = {"weight": 1.0} if task_name == AppConstants.TASK_SUBMIT_MODEL else {"accuracy": 0.8}
    kind = DataKind.WEIGHTS if task_name == AppConstants.TASK_SUBMIT_MODEL else DataKind.METRICS
    DXO(kind, data).update_shareable(result)
    result.add_cookie(AppConstants.MODEL_OWNER, "model-1")
    wf.process_submission(assigned.client, task_name, assigned.id, result, fl_ctx)
    if task_name == AppConstants.TASK_SUBMIT_MODEL:
        path = controller._client_models[assigned.client.name]
        controller._send_validation_task.assert_called_once_with(assigned.client.name, fl_ctx)
    else:
        path = controller._val_results[assigned.client.name]["model-1"]
    assert from_file(path).data == data
    saved = Path(path).read_bytes()
    DXO(kind, {"replacement": 2.0}).update_shareable(result)
    wf.process_submission(assigned.client, task_name, assigned.id, result, fl_ctx)
    assert Path(path).read_bytes() == saved
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED


@pytest.mark.parametrize(
    "mismatch", ["peer_missing", "peer_name", "peer_job", "context_job", "client", "task_name", "task_id", "attempt"]
)
def test_late_assigned_results_require_exact_authority_and_authenticated_job(mismatch):
    wf, assigned, fl_ctx, result = _retired_assignment()
    client, task_name, task_id = assigned.client, "train", assigned.id
    if mismatch == "peer_missing":
        fl_ctx.set_peer_context(None)
    elif mismatch == "peer_name":
        fl_ctx.set_peer_context(FLContextManager(identity_name="other-site", job_id="job-1").new_context())
    elif mismatch == "peer_job":
        fl_ctx.set_peer_context(FLContextManager(identity_name=client.name, job_id="other-job").new_context())
    elif mismatch == "context_job":
        fl_ctx = FLContextManager(identity_name="server", job_id="other-job").new_context()
        fl_ctx.set_peer_context(FLContextManager(identity_name=client.name, job_id="job-1").new_context())
    elif mismatch == "client":
        client = Client("other-site", "token")
    elif mismatch == "task_name":
        task_name = "other-task"
    elif mismatch == "task_id":
        task_id = "unrecognized-assignment"
    else:
        result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, "stale-attempt")
    wf.process_submission(client, task_name, task_id, result, fl_ctx)
    wf.controller.process_result_of_unknown_task.assert_not_called()
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.TASK_CLOSED


@pytest.mark.parametrize("admitted", [False, True])
@pytest.mark.parametrize("failure", [None, "return_code", "exception"])
def test_late_hook_outcome_does_not_change_receipt_or_repeat_effects(admitted, failure):
    wf, assigned, fl_ctx, result = _retired_assignment()

    def hook(*_args):
        if failure == "return_code":
            result.set_return_code(ReturnCode.EXECUTION_EXCEPTION)
        elif failure == "exception":
            raise RuntimeError("late hook failed after a side effect")

    wf.controller.process_result_of_unknown_task.side_effect = hook
    if failure == "exception":
        with pytest.raises(RuntimeError, match="late hook failed"):
            wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    else:
        wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    duplicate = Shareable()
    duplicate.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)
    wf.process_submission(assigned.client, "train", assigned.id, duplicate, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    wf.controller.process_result_of_unknown_task.assert_called_once()


@pytest.mark.parametrize("peer_job, context_job", [("job-1", "job-1"), ("other", "job-1"), ("job-1", "other")])
@pytest.mark.parametrize("swept", [False, True])
def test_retired_pending_assignment_task_check_requires_issued_job_and_peer(peer_job, context_job, swept):
    wf, assigned, _, result = _retired_assignment(swept=swept)
    fl_ctx = FLContextManager(identity_name="server", job_id=context_job).new_context()
    fl_ctx.set_peer_context(FLContextManager(identity_name=assigned.client.name, job_id=peer_job).new_context())
    fl_ctx.set_prop(FLContextKey.TASK_ATTEMPT_ID, result.get_task_attempt_id(), private=True, sticky=False)
    fl_ctx.set_prop(FLContextKey.TASK_NAME, "train", private=True, sticky=False)
    retired = wf.process_task_check(assigned.id, fl_ctx)
    if peer_job == context_job == "job-1":
        assert retired is not None
        assert not retired.received
    else:
        assert retired is None


def test_late_result_without_captured_issuing_job_cannot_use_unknown_hook():
    wf, assigned, fl_ctx, result = _retired_assignment()
    wf._completed_client_task_map[assigned.id].job_id = None
    wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    wf.controller.process_result_of_unknown_task.assert_not_called()
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.TASK_CLOSED


@pytest.mark.parametrize("attempt", [None, "", "conflicting"])
def test_missing_or_conflicting_late_attempt_cannot_downgrade_issued_assignment(attempt):
    wf, assigned, fl_ctx, result = _retired_assignment()
    result.set_header(ReservedHeaderKey.TASK_ATTEMPT_REQUIRED, True)
    if attempt == "conflicting":
        result.add_cookie(ReservedHeaderKey.TASK_ATTEMPT_ID, "other-attempt")
    else:
        result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, attempt)
    wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    wf.controller.process_result_of_unknown_task.assert_not_called()
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.TASK_CLOSED


@pytest.mark.parametrize("swept", [False, True])
@pytest.mark.parametrize(
    "event", [EventType.BEFORE_PROCESS_RESULT_OF_UNKNOWN_TASK, EventType.AFTER_PROCESS_RESULT_OF_UNKNOWN_TASK]
)
def test_late_event_failure_keeps_receipt_before_retries(event, swept):
    wf, assigned, fl_ctx, result = _retired_assignment(swept=swept)

    def fire(event_type, _fl_ctx):
        if event_type == event:
            raise RuntimeError("late event failed")

    wf.fire_event = Mock(side_effect=fire)
    with pytest.raises(RuntimeError, match="late event failed"):
        wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    assert wf.controller.process_result_of_unknown_task.call_count == (
        0 if event == EventType.BEFORE_PROCESS_RESULT_OF_UNKNOWN_TASK else 1
    )
    assert wf.fire_event.call_count == (1 if event == EventType.BEFORE_PROCESS_RESULT_OF_UNKNOWN_TASK else 2)


def test_retired_assignment_cache_is_bounded_and_evicted_fenced_results_stay_unrecognized(monkeypatch):
    monkeypatch.setattr("nvflare.apis.impl.wf_comm_server._COMPLETED_CLIENT_TASK_CACHE_SIZE", 2)
    wf, assigned, fl_ctx, result = _retired_assignment()
    for _ in range(2):
        other = ClientTask(assigned.client, Task("train", Shareable()))
        other.props["___job_id"] = "job-1"
        wf._remember_completed_client_task(other)
    assert len(wf._completed_client_task_map) == 2
    assert assigned.id not in wf._completed_client_task_map
    wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    wf.controller.process_result_of_unknown_task.assert_not_called()


@pytest.mark.parametrize("capacity", [1, 2, 10000, 0, -1])
def test_retired_assignment_history_capacity_comes_from_application_config(monkeypatch, capacity):
    wf, _, ctx = _assignment()
    ctx.set_prop(ReservedKey.ENGINE, Mock(spec=ServerEngineSpec), private=True, sticky=False)

    def configured(name, conf, default):
        assert name == "task_result_history_size"
        assert default == 10000
        return capacity

    monkeypatch.setattr("nvflare.apis.impl.wf_comm_server.ConfigService.get_int_var", configured)
    wf._task_monitor = Mock()
    if capacity <= 0:
        with pytest.raises(ValueError, match="must be positive"):
            wf.initialize_run(ctx)
        wf._task_monitor.start.assert_not_called()
    else:
        wf.initialize_run(ctx)
        assert wf._completed_client_task_cache_size == capacity
        wf._task_monitor.start.assert_called_once()


def test_receipt_claim_does_not_finish_workflow_until_processing_finishes():
    wf, assigned, ctx = _assignment()
    result = Shareable()
    result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)
    assert wf.claim_submission(assigned.client, "train", assigned.id, result, ctx)
    assert assigned.result_received_time is None
    assert ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    wf.process_submission(assigned.client, "train", assigned.id, result, ctx)
    assert assigned.result_received_time is not None
    assigned.task.result_received_cb.assert_called_once()


def test_server_resend_preserves_authority_issued_attempt_identity():
    wf, client_task, fl_ctx = _assignment()
    wf._client_task_map.clear()
    wf._tasks = [client_task.task]
    client_task.task.props["___mgr"].check_task_send.return_value = TaskCheckStatus.SEND
    _, first_id, first_data = wf.process_task_request(client_task.client, fl_ctx)
    _, resend_id, resend_data = wf.process_task_request(client_task.client, fl_ctx)
    assert first_id == resend_id
    assert first_data.get_task_attempt_id() == resend_data.get_task_attempt_id()
    assert first_data.get_header(ReservedHeaderKey.TASK_ATTEMPT_REQUIRED) is True
    assert first_id != first_data.get_task_attempt_id()
    assert len(client_task.task.client_tasks) == 1


def _job_context(peer: Client = None):
    fl_ctx = FLContextManager(identity_name="server", job_id="job-1").new_context()
    if peer is not None:
        fl_ctx.set_peer_context(FLContextManager(identity_name=peer.name, job_id="job-1").new_context())
    return fl_ctx


def _real_manager_system(num_clients=3):
    """A WFCommServer whose tasks are scheduled through the real task managers; the monitor is not started."""
    clients = [Client(f"site-{i}", f"token-{i}") for i in range(num_clients)]
    engine = Mock(spec=ServerEngineSpec)
    engine.get_clients.return_value = clients
    engine.new_context.side_effect = _job_context
    wf = WFCommServer()
    wf._engine = engine
    return wf, clients


def _request_task(wf, client):
    fl_ctx = _job_context(peer=client)
    task_name, task_id, data = wf.process_task_request(client, fl_ctx)
    return task_name, task_id, data, fl_ctx


def _submit_result(wf, client, task_name, task_id, task_data):
    result = Shareable()
    result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, task_data.get_task_attempt_id())
    fl_ctx = _job_context(peer=client)
    wf.process_submission(client, task_name, task_id, result, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED


def test_resend_with_later_no_block_task_registers_assignment_once():
    wf, (c0, c1, c2) = _real_manager_system()
    first = Task("first", Shareable())
    later = Task("later", Shareable())
    wf.broadcast(first, _job_context(), targets=[c0, c1], min_responses=2)
    # c0 is not a target of the later task, so its manager lets the scan pass.
    wf.send(later, _job_context(), targets=[c2])

    task_name, task_id, data, _ = _request_task(wf, c0)
    resent_name, resent_id, resent_data, _ = _request_task(wf, c0)

    assert (task_name, resent_name) == ("first", "first")
    assert resent_id == task_id
    assert resent_data.get_task_attempt_id() == data.get_task_attempt_id()
    assert len(first.client_tasks) == 1
    assert first.client_tasks[0].task_send_count == 2
    assert not later.client_tasks

    _submit_result(wf, c0, "first", task_id, data)
    wf.check_tasks()

    # One of the two required responses arrived: the broadcast must keep waiting for c1.
    assert first.completion_status is None
    assert wf.get_num_standing_tasks() == 2
    assert task_id in wf._client_task_map


def test_resend_is_not_replaced_by_later_task():
    wf, (c0, c1, _) = _real_manager_system()
    first = Task("validate", Shareable())
    later = Task("validate", Shareable())
    for task in (first, later):
        wf.broadcast(task, _job_context(), targets=[c0, c1], min_responses=2)

    _, first_id, first_data, first_ctx = _request_task(wf, c0)
    _, resent_id, resent_data, resent_ctx = _request_task(wf, c0)

    assert resent_id == first_id
    assert resent_data.get_task_attempt_id() == first_data.get_task_attempt_id()
    assert not later.client_tasks
    assert first_ctx.get_prop(FLContextKey.IS_CLIENT_TASK_RESEND) is None
    assert resent_ctx.get_prop(FLContextKey.IS_CLIENT_TASK_RESEND) is True

    # Once the first assignment is answered the client is offered the later task as a new assignment.
    _submit_result(wf, c0, "validate", first_id, first_data)
    _, later_id, later_data, later_ctx = _request_task(wf, c0)

    assert [client_task.id for client_task in later.client_tasks] == [later_id]
    assert later_id != first_id
    assert later_data.get_task_attempt_id() != first_data.get_task_attempt_id()
    assert later_ctx.get_prop(FLContextKey.IS_CLIENT_TASK_RESEND) is None
    assert len(first.client_tasks) == 1


def test_resend_is_not_dropped_by_later_blocking_task():
    wf, (c0, c1, _) = _real_manager_system()
    first = Task("first", Shareable())
    later = Task("later", Shareable())
    wf.broadcast(first, _job_context(), targets=[c1], min_responses=1)
    # c1 is the second target of a sequential send: its manager blocks c1 until c0 was served.
    wf.send(later, _job_context(), targets=[c0, c1], send_order=SendOrder.SEQUENTIAL)

    _, first_id, first_data, _ = _request_task(wf, c1)
    resent_name, resent_id, resent_data, _ = _request_task(wf, c1)

    assert (resent_name, resent_id) == ("first", first_id)
    assert resent_data.get_task_attempt_id() == first_data.get_task_attempt_id()
    assert len(first.client_tasks) == 1

    # With nothing left to resend, the later task's block applies again.
    _submit_result(wf, c1, "first", first_id, first_data)
    assert _request_task(wf, c1)[:3] == ("", "", None)
    assert not later.client_tasks


def _record_status(seen: list):
    def task_done_cb(task, fl_ctx):
        seen.append((task.name, task.completion_status))

    return task_done_cb


def _answered_broadcast(wf, client, seen_by_done_cb):
    """A broadcast whose only target has answered: the next monitor pass retires it with OK."""
    task = Task("train", Shareable(), task_done_cb=_record_status(seen_by_done_cb))
    wf.broadcast(task, _job_context(), targets=[client], min_responses=1)
    task_name, task_id, data, _ = _request_task(wf, client)
    _submit_result(wf, client, task_name, task_id, data)
    return task


def test_cancel_does_not_change_completed_status():
    wf, (c0, _, _) = _real_manager_system()
    seen_by_done_cb = []
    task = _answered_broadcast(wf, c0, seen_by_done_cb)
    wf.check_tasks()
    assert seen_by_done_cb == [("train", TaskCompletionStatus.OK)]
    assert wf.get_num_standing_tasks() == 0

    wf.cancel_task(task)
    assert task.completion_status == TaskCompletionStatus.OK

    wf.cancel_all_tasks(TaskCompletionStatus.ERROR)
    assert task.completion_status == TaskCompletionStatus.OK

    aborted = Signal()
    aborted.trigger(True)
    wf.wait_for_task(task, aborted)
    assert task.completion_status == TaskCompletionStatus.OK


class _AbortSeenAfterMonitorPass(Signal):
    """An abort that the waiter reads while the monitor retires its task, so the monitor sets the status first."""

    def __init__(self, wf):
        super().__init__()
        self._wf = wf

    @property
    def triggered(self):
        self._wf.check_tasks()
        return True


def test_abort_does_not_change_status_set_by_monitor():
    wf, (c0, _, _) = _real_manager_system()
    seen_by_done_cb = []
    task = _answered_broadcast(wf, c0, seen_by_done_cb)

    wf.wait_for_task(task, _AbortSeenAfterMonitorPass(wf))

    assert seen_by_done_cb == [("train", TaskCompletionStatus.OK)]
    assert task.completion_status == TaskCompletionStatus.OK


def test_cancel_all_tasks_keeps_status_of_task_awaiting_retirement():
    wf, (c0, c1, _) = _real_manager_system()
    failure = RuntimeError("result callback failed")
    seen_by_done_cb = []
    failed = Task(
        "failed",
        Shareable(),
        result_received_cb=Mock(side_effect=failure),
        task_done_cb=_record_status(seen_by_done_cb),
    )
    untouched = Task("untouched", Shareable(), task_done_cb=_record_status(seen_by_done_cb))
    wf.broadcast(failed, _job_context(), targets=[c0], min_responses=1)
    wf.broadcast(untouched, _job_context(), targets=[c1], min_responses=1)
    task_name, task_id, data, _ = _request_task(wf, c0)
    _submit_result(wf, c0, task_name, task_id, data)
    # The failed callback marked its task; no monitor pass has removed it yet.
    assert failed.completion_status == TaskCompletionStatus.ERROR
    assert wf.get_num_standing_tasks() == 2

    wf.cancel_all_tasks()

    assert failed.completion_status == TaskCompletionStatus.ERROR
    assert failed.exception is failure
    assert untouched.completion_status == TaskCompletionStatus.CANCELLED
    wf.check_tasks()
    assert seen_by_done_cb == [("failed", TaskCompletionStatus.ERROR), ("untouched", TaskCompletionStatus.CANCELLED)]


@pytest.mark.parametrize("callback", ["before_task_sent_cb", "after_task_sent_cb", "result_received_cb"])
def test_callback_error_does_not_change_status_set_by_its_own_cancel(callback):
    wf, (c0, _, _) = _real_manager_system()

    def cancel_then_fail(client_task, fl_ctx):
        wf.cancel_task(client_task.task)
        raise RuntimeError("callback failed after cancelling its task")

    task = Task("train", Shareable(), **{callback: cancel_then_fail})
    wf.broadcast(task, _job_context(), targets=[c0], min_responses=1)

    task_name, task_id, data, _ = _request_task(wf, c0)
    if callback == "result_received_cb":
        _submit_result(wf, c0, task_name, task_id, data)

    assert task.completion_status == TaskCompletionStatus.CANCELLED


def _retired_event(task):
    return task.props.get("___retired")


class _FailingManager(TaskManager):
    """A task manager whose exit check raises, as a manager defect or corrupted task state makes it."""

    def __init__(self, failure: Exception):
        super().__init__()
        self._failure = failure

    def check_task_exit(self, task):
        raise self._failure


class _MonitoredSystem:
    """A WFCommServer whose engine and tasks record what its task monitor does."""

    def __init__(self, task_check_period):
        self.clients = [Client(f"site-{i}", f"token-{i}") for i in range(3)]
        # "panic" per FATAL_SYSTEM_ERROR and (task name, completion status) per task_done_cb, in the order they happened
        self.events = []
        self.panic_reasons = []
        self.tensor_cleanup = Mock()
        engine = Mock(spec=ServerEngineSpec)
        # the job tolerates the loss of all sites but one, so a partly reported loss is not a policy violation
        self._contexts = FLContextManager(
            engine=engine,
            identity_name="server",
            job_id="job-1",
            private_stickers={FLContextKey.JOB_META: {JobMetaKey.MIN_CLIENTS: 1}},
        )
        engine.new_context.side_effect = self._contexts.new_context
        engine.get_clients.return_value = self.clients
        engine.fire_event.side_effect = self._record_panic
        self.wf = WFCommServer(task_check_period=task_check_period)
        self.wf._engine = engine
        self.wf._cleanup_inflight_tensor_downloads = self.tensor_cleanup

    def new_context(self):
        return self._contexts.new_context()

    def _record_panic(self, event_type, fl_ctx):
        if event_type == EventType.FATAL_SYSTEM_ERROR:
            self.panic_reasons.append(fl_ctx.get_prop(FLContextKey.EVENT_DATA))
            self.events.append("panic")

    def task(self, name, **kwargs):
        def task_done_cb(task, fl_ctx):
            self.events.append((task.name, task.completion_status))

        return Task(name, Shareable(), task_done_cb=task_done_cb, **kwargs)

    def cancelled_task(self, name, target):
        task = self.task(name)
        self.wf.broadcast(task, self.new_context(), targets=[target])
        self.wf.cancel_task(task)
        return task

    def start_monitor(self):
        self.wf.initialize_run(self.new_context())

    def wait_for_event(self, event):
        monitor = self.wf._task_monitor
        wait_for(lambda: event in self.events or not monitor.is_alive(), message=f"{event} did not happen")
        assert event in self.events, f"the task monitor ended before {event}"

    def stop(self):
        monitor = self.wf._task_monitor
        self.wf.finalize_run(self.new_context())
        if monitor.ident is not None:
            join_thread(monitor)


@pytest.fixture
def monitored_system():
    """Builds monitored systems; a task monitor that a test starts is stopped when the test ends."""
    systems = []

    def build(task_check_period=0.005):
        system = _MonitoredSystem(task_check_period)
        systems.append(system)
        return system

    yield build
    errors = []
    for system in systems:
        try:
            system.stop()
        except Exception as error:
            errors.append(error)
    if errors:
        raise errors[0]


@pytest.mark.parametrize("failing_task_first", [True, False])
def test_monitor_failure_panics_once_and_keeps_retiring(failing_task_first, monitored_system, monkeypatch):
    system = monitored_system()
    wf, (c0, c1, c2) = system.wf, system.clients
    clock = ManualClock()
    monkeypatch.setattr(subject, "time", clock)
    failure = RuntimeError("exit check failed")
    failing = system.task("failing")

    def schedule_failing():
        wf._schedule_task(failing, system.new_context(), _FailingManager(failure), targets=[c0])

    if failing_task_first:
        schedule_failing()
    system.cancelled_task("cancelled", c1)
    if not failing_task_first:
        schedule_failing()

    system.start_monitor()
    system.wait_for_event(("failing", TaskCompletionStatus.ERROR))

    # The pass that fails still retires the other task; the failing task is released only after the panic.
    assert system.events == [
        ("cancelled", TaskCompletionStatus.CANCELLED),
        "panic",
        ("failing", TaskCompletionStatus.ERROR),
    ]
    assert failing.exception is failure
    assert "exit check failed" in system.panic_reasons[0]

    also_failing = system.task("also_failing")
    wf._schedule_task(
        also_failing, system.new_context(), _FailingManager(RuntimeError("exit check failed again")), targets=[c0]
    )
    timed = system.task("timed", timeout=10)
    wf.broadcast(timed, system.new_context(), targets=[c2])
    system.wait_for_event(("also_failing", TaskCompletionStatus.ERROR))
    assert timed.completion_status is None

    clock.advance(11)
    system.wait_for_event(("timed", TaskCompletionStatus.TIMEOUT))

    assert system.events.count("panic") == 1
    assert wf._task_monitor.is_alive()
    assert wf.get_num_standing_tasks() == 0


class _ErrorWithoutText(RuntimeError):
    def __str__(self):
        raise ValueError("no text for this error")


def test_monitor_failure_without_text_still_panics_and_keeps_retiring(monitored_system, monkeypatch):
    # the text of an error is read only when secure logging is off
    monkeypatch.delenv(SECURE_LOGGING_VAR_NAME, raising=False)
    system = monitored_system()
    wf, (c0, c1, _) = system.wf, system.clients
    failing = system.task("failing")
    wf._schedule_task(failing, system.new_context(), _FailingManager(_ErrorWithoutText()), targets=[c0])

    system.start_monitor()
    system.wait_for_event(("failing", TaskCompletionStatus.ERROR))
    system.cancelled_task("cancelled", c1)
    system.wait_for_event(("cancelled", TaskCompletionStatus.CANCELLED))

    assert system.events == [
        "panic",
        ("failing", TaskCompletionStatus.ERROR),
        ("cancelled", TaskCompletionStatus.CANCELLED),
    ]
    assert system.panic_reasons == ["task monitor failed: _ErrorWithoutText"]
    assert wf._task_monitor.is_alive()


def test_task_exit_failure_still_releases_every_retired_task(monitored_system, monkeypatch):
    system = monitored_system()
    wf, (c0, c1, _) = system.wf, system.clients
    first = Task("first", Shareable(), task_done_cb=Mock(side_effect=RuntimeError("done callback failed")))
    wf.broadcast(first, system.new_context(), targets=[c0])
    wf.cancel_task(first)
    second = system.cancelled_task("second", c1)
    # Reporting the failed callback fails too, so the exit processing of the first task raises.
    failure = RuntimeError("could not log the done callback failure")
    monkeypatch.setattr(wf, "log_exception", Mock(side_effect=failure))

    with pytest.raises(RuntimeError) as raised:
        wf.check_tasks()

    assert raised.value is failure
    assert system.events == [("second", TaskCompletionStatus.CANCELLED)]
    assert wf.get_num_standing_tasks() == 0
    assert _retired_event(first).is_set()
    assert _retired_event(second).is_set()


def test_task_removal_failure_still_releases_waiters(monitored_system, monkeypatch):
    system = monitored_system()
    wf, (c0, c1, _) = system.wf, system.clients
    first, second = system.task("first"), system.task("second")
    wf.broadcast(first, system.new_context(), targets=[c0])
    wf.broadcast(second, system.new_context(), targets=[c1])
    assert _request_task(wf, c0)[0] == "first"
    assert _request_task(wf, c1)[0] == "second"
    wf.cancel_all_tasks()
    failure = RuntimeError("assignment history failed")
    remember = wf._remember_completed_client_task

    def fail_for_first_task(client_task):
        if client_task.task is first:
            raise failure
        return remember(client_task)

    monkeypatch.setattr(wf, "_remember_completed_client_task", fail_for_first_task)

    with pytest.raises(RuntimeError) as raised:
        wf.check_tasks()

    assert raised.value is failure
    assert wf.get_num_standing_tasks() == 0
    assert system.events == [
        ("first", TaskCompletionStatus.CANCELLED),
        ("second", TaskCompletionStatus.CANCELLED),
    ]
    assert _retired_event(first).is_set()
    assert _retired_event(second).is_set()


@pytest.mark.parametrize("liveness", ["dead_client_check_raises", "policy_check_raises", "policy_violated"])
def test_monitor_survives_liveness_check_failure(liveness, monitored_system, monkeypatch):
    system = monitored_system()
    wf, (c0, _, _) = system.wf, system.clients
    monitor = wf._task_monitor

    if liveness == "policy_violated":
        system.start_monitor()
        wf._dead_client_grace = 0.0
        for client in system.clients:
            wf.process_dead_client_report(client.name, system.new_context())
        system.wait_for_event("panic")

        # Each retirement needs a monitor pass of its own after the panic.
        for name in ("after_panic_1", "after_panic_2", "after_panic_3"):
            system.cancelled_task(name, c0)
            system.wait_for_event((name, TaskCompletionStatus.CANCELLED))
        assert system.panic_reasons == ["Aborting job due to deployment policy violation"]
        return

    failing_check = "_check_dead_clients" if liveness == "dead_client_check_raises" else "_job_policy_violated"
    check = Mock(side_effect=RuntimeError("liveness check failed"))
    monkeypatch.setattr(wf, failing_check, check)
    failed_checks_at_retirement = []
    cancelled = Task(
        "cancelled",
        Shareable(),
        task_done_cb=lambda task, fl_ctx: failed_checks_at_retirement.append(check.call_count),
    )
    wf.broadcast(cancelled, system.new_context(), targets=[c0])
    wf.cancel_task(cancelled)

    system.start_monitor()
    wait_for(lambda: check.call_count >= 3 or not monitor.is_alive(), message="the liveness check was not repeated")

    assert monitor.is_alive()
    # The task is retired by the first pass, the one whose liveness check failed for the first time.
    assert failed_checks_at_retirement == [1]
    assert len(system.panic_reasons) == 1
    assert "liveness check failed" in system.panic_reasons[0]


def test_finalize_run_stops_monitor_when_cleanup_raises(monitored_system, monkeypatch):
    system = monitored_system(task_check_period=_TICK_BEYOND_ANY_TEST)
    wf, (c0, _, _) = system.wf, system.clients
    first, second = system.task("first"), system.task("second")
    for task in (first, second):
        wf.broadcast(task, system.new_context(), targets=[c0])
    monkeypatch.setattr(wf, "_release_task_resources", Mock(side_effect=RuntimeError("release failed")))
    system.start_monitor()

    with pytest.raises(RuntimeError, match="release failed"):
        wf.finalize_run(system.new_context())

    assert not wf._task_monitor.is_alive()
    assert wf.get_num_standing_tasks() == 0
    assert _retired_event(first).is_set()
    assert _retired_event(second).is_set()


def test_finalize_run_is_idempotent_and_joins_monitor(monitored_system):
    system = monitored_system(task_check_period=_TICK_BEYOND_ANY_TEST)
    wf, (c0, _, _) = system.wf, system.clients
    standing = system.task("standing")
    wf.broadcast(standing, system.new_context(), targets=[c0])
    retired = _retired_event(standing)
    system.start_monitor()

    wf.finalize_run(system.new_context())

    assert not wf._task_monitor.is_alive()
    assert wf.get_num_standing_tasks() == 0
    assert standing.completion_status == TaskCompletionStatus.CANCELLED
    assert retired.is_set()

    wf.finalize_run(system.new_context())

    system.tensor_cleanup.assert_called_once()

    # A communicator whose run was never initialized has no monitor to stop and still drops its tasks.
    not_initialized = monitored_system()
    pending = not_initialized.task("pending")
    not_initialized.wf.broadcast(pending, not_initialized.new_context(), targets=[c0])
    not_initialized.wf.finalize_run(not_initialized.new_context())
    assert pending.completion_status == TaskCompletionStatus.CANCELLED
    assert not_initialized.wf.get_num_standing_tasks() == 0


class _WatchedSignal(Signal):
    """An abort signal that counts how often a waiter looked at it."""

    def __init__(self):
        super().__init__()
        self.reads = 0

    @property
    def triggered(self):
        self.reads += 1
        return super().triggered


@contextmanager
def _waiters_released_by_the_run(end_leftover):
    """Runs wait_for_task calls that the run under test has to release.

    The waiters are joined first, so that one the run left blocked fails the test; end_leftover then ends it.
    """
    with ThreadGroup() as waiters:
        try:
            yield waiters
            for waiter in waiters.threads:
                join_thread(waiter)
        finally:
            end_leftover()


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_wait_for_task_returns_after_finalize(cleanup_fails, monitored_system, monkeypatch):
    system = monitored_system(task_check_period=_TICK_BEYOND_ANY_TEST)
    wf, (c0, c1, _) = system.wf, system.clients
    first, second = system.task("first"), system.task("second")
    wf.broadcast(first, system.new_context(), targets=[c0])
    wf.broadcast(second, system.new_context(), targets=[c1])
    if cleanup_fails:
        monkeypatch.setattr(wf, "_release_task_resources", Mock(side_effect=RuntimeError("release failed")))
    system.start_monitor()
    never_aborted = [_WatchedSignal(), _WatchedSignal()]
    # finalize_run clears the props of a task it releases, so the events the waiters hold are taken before it
    retired_events = [wf._retired_event(task) for task in (first, second)]

    def end_waiters():
        for signal, retired in zip(never_aborted, retired_events):
            signal.trigger(True)
            retired.set()

    with _waiters_released_by_the_run(end_waiters) as waiters:
        for task, signal in zip((first, second), never_aborted):
            waiters.start(wf.wait_for_task, task, signal)
        wait_for(lambda: all(signal.reads for signal in never_aborted), message="the waiters did not start to wait")

        if cleanup_fails:
            with pytest.raises(RuntimeError, match="release failed"):
                wf.finalize_run(system.new_context())
        else:
            wf.finalize_run(system.new_context())

    # The cleanup that failed for the first task never reached the second one, whose waiter is released all the same.
    assert first.completion_status == TaskCompletionStatus.CANCELLED
    assert second.completion_status == (None if cleanup_fails else TaskCompletionStatus.CANCELLED)

    def end_late_waiters():
        for task in (first, second):
            wf._retired_event(task).set()

    # A wait that starts after the run was finalized does not block either.
    with _waiters_released_by_the_run(end_late_waiters) as late_waiters:
        for task in (first, second):
            late_waiters.start(wf.wait_for_task, task, None)


def test_abort_releases_waiter_and_ends_standing_task(monitored_system):
    system = monitored_system()
    wf, (c0, _, _) = system.wf, system.clients
    standing = system.task("standing")
    wf.broadcast(standing, system.new_context(), targets=[c0])
    aborted = Signal()
    aborted.trigger(True)

    with ThreadGroup() as waiters:
        waiters.start(wf.wait_for_task, standing, aborted)

    assert standing.completion_status == TaskCompletionStatus.ABORTED
    # The waiter does not wait for task_done_cb, which the next monitor pass still delivers.
    assert system.events == []
    wf.check_tasks()
    assert system.events == [("standing", TaskCompletionStatus.ABORTED)]


def test_failing_task_releases_waiter_without_abort_signal(monitored_system):
    system = monitored_system()
    wf, (c0, _, _) = system.wf, system.clients
    failing = system.task("failing")
    wf._schedule_task(failing, system.new_context(), _FailingManager(RuntimeError("exit check failed")), targets=[c0])
    panic_started, finish_panic = threading.Event(), threading.Event()
    record_panic = wf._engine.fire_event.side_effect

    def held_panic(event_type, fl_ctx):
        if event_type == EventType.FATAL_SYSTEM_ERROR:
            panic_started.set()
            finish_panic.wait()
        record_panic(event_type, fl_ctx)

    wf._engine.fire_event.side_effect = held_panic

    def wait_without_abort_signal():
        wf.wait_for_task(failing, None)
        system.events.append("waiter released")

    with ThreadGroup(finish_panic) as threads:
        waiter = threads.start(wait_without_abort_signal)
        system.start_monitor()
        wait_for(panic_started.is_set, message="the task monitor did not panic")
        assert failing.completion_status == TaskCompletionStatus.ERROR

        # The task is retired by the monitor pass that follows the panic, so its waiter cannot return before.
        waiter.join(_BLOCKED_WAITER_OBSERVATION)
        assert system.events == []

        finish_panic.set()
        join_thread(waiter)

    assert system.events == ["panic", ("failing", TaskCompletionStatus.ERROR), "waiter released"]


@pytest.mark.parametrize("forwarded_header", [False, True])
def test_forwarded_result_data_rebinds_assignment_cookies_without_mutating_source(forwarded_header):
    wf, client_task, fl_ctx = _assignment()
    forwarded = Shareable({"model": "forwarded"})
    forwarded.add_cookie(ReservedHeaderKey.TASK_ID, "prior-task")
    forwarded.add_cookie(ReservedHeaderKey.TASK_ATTEMPT_ID, "prior-attempt")
    forwarded.add_cookie(ReservedHeaderKey.TASK_ATTEMPT_REQUIRED, True)
    forwarded.add_cookie("application-cookie", "preserved")
    if forwarded_header:
        forwarded.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, "prior-attempt")
    client_task.task.data = forwarded
    client_task.task.props["___mgr"].check_task_send.return_value = TaskCheckStatus.SEND
    wf._client_task_map.clear()
    wf._tasks = [client_task.task]

    _, first_id, first_data = wf.process_task_request(client_task.client, fl_ctx)
    _, second_id, second_data = wf.process_task_request(Client("site-2", "token-2"), fl_ctx)
    _, resend_id, resend_data = wf.process_task_request(client_task.client, fl_ctx)

    for task_id, data in ((first_id, first_data), (second_id, second_data), (resend_id, resend_data)):
        assigned = wf._client_task_map[task_id]
        # ServerRunner reads this before GetTaskCommand can stamp wire cookies.
        assert data.get_task_attempt_id() == assigned.attempt_id
        assert data.get_cookie(ReservedHeaderKey.TASK_ID) == task_id
        assert data.get_cookie(ReservedHeaderKey.TASK_ATTEMPT_REQUIRED) is True
        assert data.get_cookie("application-cookie") == "preserved"
        assert data["model"] == "forwarded"
    assert first_id != second_id
    assert first_data.get_task_attempt_id() != second_data.get_task_attempt_id()
    assert resend_id == first_id
    assert resend_data.get_task_attempt_id() == first_data.get_task_attempt_id()
    assert forwarded.get_task_attempt_id() == "prior-attempt"
    assert forwarded.get_cookie(ReservedHeaderKey.TASK_ID) == "prior-task"
    assert forwarded.get_cookie("application-cookie") == "preserved"

    # Rebinding outbound task data must not normalize a forged incoming result.
    forged = Shareable()
    forged.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, first_data.get_task_attempt_id())
    forged.add_cookie(ReservedHeaderKey.TASK_ATTEMPT_ID, "prior-attempt")
    first_assignment = wf._client_task_map[first_id]
    wf.process_submission(first_assignment.client, "train", first_id, forged, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.TASK_CLOSED
    first_assignment.task.result_received_cb.assert_not_called()


@pytest.mark.parametrize("stage", ["active", "retired", "swept"])
@pytest.mark.parametrize("received", [False, True])
@pytest.mark.parametrize("task_name", ["train", "other"])
def test_task_check_exposes_receipt_without_leaking_private_marker(stage, received, task_name, monkeypatch):
    # A private marker rename must not change the public readiness contract.
    monkeypatch.setattr("nvflare.apis.impl.wf_comm_server._CLIENT_TASK_RESULT_RECEIVED", "renamed-private-receipt")
    wf, assigned, ctx = _assignment()
    if received:
        result = Shareable()
        result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)
        assert wf.claim_submission(assigned.client, "train", assigned.id, result, ctx)
        wf.finish_submission(assigned.id, ctx)
    if stage != "active":
        assigned.task.completion_status = TaskCompletionStatus.TIMEOUT
    if stage == "swept":
        wf._remember_completed_client_task(assigned)
        wf._client_task_map.pop(assigned.id)
    ctx.set_prop(FLContextKey.TASK_ATTEMPT_ID, assigned.attempt_id, private=True, sticky=False)
    ctx.set_prop(FLContextKey.TASK_NAME, task_name, private=True, sticky=False)
    record = wf.process_task_check(assigned.id, ctx)
    if task_name == "train":
        assert record is not None
        expected = TaskResultReceipt.RECEIVED if received else TaskResultReceipt.RETRY
    else:
        assert record is None
        expected = TaskResultReceipt.TASK_CLOSED
    assert ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == expected


@pytest.mark.parametrize("completed", [False, True])
@pytest.mark.parametrize("peer_name, correct_attempt", [("site-1", True), ("site-2", True), ("site-1", False)])
def test_attempt_task_check_requires_matching_peer_and_supports_lost_ack(completed, peer_name, correct_attempt):
    wf, client_task, fl_ctx = _assignment()
    if completed:
        client_task.result_received_time = 1.0
        client_task.props["___result_received"] = True
        wf._remember_completed_client_task(client_task)
        wf._client_task_map.pop(client_task.id)
    peer = FLContextManager(identity_name=peer_name, job_id="job-1").new_context()
    fl_ctx.set_peer_context(peer)
    fl_ctx.set_prop(
        FLContextKey.TASK_ATTEMPT_ID, client_task.attempt_id if correct_attempt else "stale", private=True, sticky=False
    )
    assert bool(wf.process_task_check(client_task.id, fl_ctx)) is (peer_name == "site-1" and correct_attempt)
    fl_ctx.set_prop(FLContextKey.TASK_ATTEMPT_ID, None, private=True, sticky=False)
    assert bool(wf.process_task_check(client_task.id, fl_ctx)) is (not completed)


class TestJobPolicyViolated:
    def test_alive_below_min_sites_aborts(self):
        """min_sites=2, 2 enrolled, 1 dead → alive=1 < min_sites=2 → abort."""
        clients = [Client("site-1", "tok-1"), Client("site-2", "tok-2")]
        wf = _make_wf_comm(clients, dead_names=["site-1"], min_sites=2)
        assert wf._job_policy_violated() is True

    def test_non_required_dead_client_no_abort(self):
        """min_sites=1, 2 enrolled, 1 non-required dead → alive=1 >= min_sites=1, not required → no abort."""
        clients = [Client("site-1", "tok-1"), Client("site-2", "tok-2")]
        wf = _make_wf_comm(clients, dead_names=["site-1"], min_sites=1, required_sites=[])
        assert wf._job_policy_violated() is False

    def test_required_dead_client_aborts(self):
        """min_sites=1, 2 enrolled, 1 required dead → required client is dead → abort."""
        clients = [Client("site-1", "tok-1"), Client("site-2", "tok-2")]
        wf = _make_wf_comm(clients, dead_names=["site-1"], min_sites=1, required_sites=["site-1"])
        assert wf._job_policy_violated() is True
