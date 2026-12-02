# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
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


import uuid
from unittest.mock import Mock, patch

import pytest

from nvflare.apis.client import Client
from nvflare.apis.controller_spec import ClientTask, Task, TaskCompletionStatus
from nvflare.apis.fl_constant import ReturnCode
from nvflare.apis.fl_context import FLContext, FLContextManager
from nvflare.apis.impl import seq_relay_manager, wf_comm_server
from nvflare.apis.impl.wf_comm_server import WFCommServer
from nvflare.apis.server_engine_spec import ServerEngineSpec
from nvflare.apis.shareable import Shareable
from nvflare.apis.signal import Signal
from nvflare.app_common.abstract.learnable import Learnable
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.app_event_type import AppEventType
from nvflare.app_common.workflows.cyclic_ctl import CyclicController, RelayOrder
from tests.timing_utils import CheckedThread, ManualClock, join_thread, wait_for

SITE_1_ID = uuid.uuid4()
SITE_2_ID = uuid.uuid4()
SITE_3_ID = uuid.uuid4()

# How long a site that stopped answering is still taken to be alive.
DEAD_CLIENT_GRACE_PERIOD = 60.0

ORDER_TEST_CASES = [
    (
        RelayOrder.FIXED,
        [Client("site-1", SITE_1_ID), Client("site-2", SITE_2_ID)],
        [Client("site-1", SITE_1_ID), Client("site-2", SITE_2_ID)],
    ),
    (
        ["site-1", "site-2"],
        [Client("site-1", SITE_1_ID), Client("site-2", SITE_2_ID)],
        [Client("site-1", SITE_1_ID), Client("site-2", SITE_2_ID)],
    ),
    (
        ["site-2", "site-1"],
        [Client("site-1", SITE_1_ID), Client("site-2", SITE_2_ID)],
        [Client("site-2", SITE_2_ID), Client("site-1", SITE_1_ID)],
    ),
    (
        ["site-2", "site-1", "site-3"],
        [Client("site-3", SITE_3_ID), Client("site-1", SITE_1_ID), Client("site-2", SITE_2_ID)],
        [Client("site-2", SITE_2_ID), Client("site-1", SITE_1_ID), Client("site-3", SITE_3_ID)],
    ),
]


def gen_shareable(is_early_termination: bool = False, is_not_shareable: bool = False):
    if is_not_shareable:
        return [1, 2, 3]
    return_result = Shareable()
    if is_early_termination:
        return_result.set_return_code(ReturnCode.EARLY_TERMINATION)
    return return_result


PROCESS_RESULT_TEST_CASES = [gen_shareable(is_early_termination=True), gen_shareable(is_not_shareable=True)]


def make_client_task(result):
    client_task = ClientTask(
        client=Client("site-1", SITE_1_ID),
        task=Task(
            name="__test_task",
            data=Shareable(),
        ),
    )
    client_task.result = result
    return client_task


class TestCyclicController:
    @pytest.mark.parametrize("order,active_clients,expected_result", ORDER_TEST_CASES)
    def test_get_relay_orders(self, order, active_clients, expected_result):
        ctl = CyclicController(order=order)
        ctx = FLContext()
        ctl._participating_clients = active_clients
        targets = ctl._get_relay_orders(ctx)
        for c, e_c in zip(targets, expected_result):
            assert c.name == e_c.name
            assert c.token == e_c.token

    def test_control_flow_call_relay_and_wait(self):

        def complete_relay(task, **kwargs):
            task.completion_status = TaskCompletionStatus.OK

        with patch(
            "nvflare.app_common.workflows.cyclic_ctl.CyclicController.relay_and_wait", side_effect=complete_relay
        ) as mock_method:
            ctl = CyclicController(persist_every_n_rounds=0, snapshot_every_n_rounds=0, num_rounds=1)
            ctl.shareable_generator = Mock()
            ctl._participating_clients = [
                Client("site-3", SITE_3_ID),
                Client("site-1", SITE_1_ID),
                Client("site-2", SITE_2_ID),
            ]

            abort_signal = Signal()
            fl_ctx = FLContext()

            with (
                patch.object(ctl.shareable_generator, "learnable_to_shareable") as mock_method1,
                patch.object(ctl.shareable_generator, "shareable_to_learnable") as mock_method2,
                patch.object(ctl, "fire_event") as fire_event,
            ):
                mock_method1.return_value = Shareable()
                mock_method2.return_value = Learnable()

                ctl.control_flow(abort_signal, fl_ctx)

                mock_method.assert_called_once()
                assert fire_event.call_args_list[0].args[0] == AppEventType.ROUND_STARTED
                assert fire_event.call_args_list[-1].args[0] == AppEventType.ROUND_DONE

    def test_control_flow_does_not_publish_round_done_after_timeout(self):
        ctl = CyclicController(persist_every_n_rounds=0, snapshot_every_n_rounds=0, num_rounds=1)
        ctl.shareable_generator = Mock()
        ctl.shareable_generator.learnable_to_shareable.return_value = Shareable()
        ctl._participating_clients = [Client("site-1", SITE_1_ID), Client("site-2", SITE_2_ID)]

        def timeout_relay(task, **kwargs):
            task.completion_status = TaskCompletionStatus.TIMEOUT

        with (
            patch.object(ctl, "relay_and_wait", side_effect=timeout_relay),
            patch.object(ctl, "fire_event") as fire_event,
        ):
            ctl.control_flow(Signal(), FLContext())

        events = [call.args[0] for call in fire_event.call_args_list]
        assert AppEventType.ROUND_STARTED in events
        assert AppEventType.ROUND_DONE not in events

    @pytest.mark.parametrize("return_result", PROCESS_RESULT_TEST_CASES)
    def test_process_result(self, return_result):
        ctl = CyclicController(
            persist_every_n_rounds=0, snapshot_every_n_rounds=0, num_rounds=1, allow_early_termination=True
        )
        ctl.shareable_generator = Mock()
        ctl._participating_clients = [
            Client("site-3", SITE_3_ID),
            Client("site-1", SITE_1_ID),
            Client("site-2", SITE_2_ID),
        ]

        fl_ctx = FLContext()
        with (
            patch.object(ctl, "cancel_task") as mock_method,
            patch.object(ctl.shareable_generator, "learnable_to_shareable") as mock_method1,
            patch.object(ctl.shareable_generator, "shareable_to_learnable") as mock_method2,
        ):
            mock_method1.return_value = Shareable()
            mock_method2.return_value = Learnable()

            client_task = make_client_task(return_result)
            ctl._process_result(client_task, fl_ctx)
            mock_method.assert_called_once()
            assert ctl._is_done is True

    def test_process_result_emits_standard_contribution_event(self):
        ctl = CyclicController(persist_every_n_rounds=0, snapshot_every_n_rounds=0, num_rounds=1)
        ctl.shareable_generator = Mock()
        ctl.shareable_generator.shareable_to_learnable.return_value = Learnable()
        ctl.shareable_generator.learnable_to_shareable.return_value = Shareable()
        fl_ctx = FLContext()

        with patch.object(ctl, "fire_event") as fire_event:
            ctl._process_result(make_client_task(Shareable()), fl_ctx)

        fire_event.assert_called_once_with(AppEventType.AFTER_CONTRIBUTION_ACCEPT, fl_ctx)
        assert fl_ctx.get_prop(AppConstants.AGGREGATION_ACCEPTED) is True

    def test_process_result_stops_on_non_ok_rc_without_converting_shareable(self):
        ctl = CyclicController(persist_every_n_rounds=0, snapshot_every_n_rounds=0, num_rounds=1)
        ctl.shareable_generator = Mock()

        fl_ctx = FLContext()
        result = Shareable()
        result.set_return_code(ReturnCode.EXECUTION_EXCEPTION)
        client_task = make_client_task(result)

        with (
            patch.object(ctl, "cancel_task") as mock_cancel,
            patch.object(ctl.shareable_generator, "learnable_to_shareable") as mock_to_shareable,
            patch.object(ctl.shareable_generator, "shareable_to_learnable") as mock_to_learnable,
        ):
            ctl._process_result(client_task, fl_ctx)

            mock_cancel.assert_called_once()
            mock_to_learnable.assert_not_called()
            mock_to_shareable.assert_not_called()
            assert ctl._is_done is True

    def test_process_result_converts_allowed_early_termination_before_stopping(self):
        ctl = CyclicController(
            persist_every_n_rounds=0, snapshot_every_n_rounds=0, num_rounds=1, allow_early_termination=True
        )
        ctl.shareable_generator = Mock()

        fl_ctx = FLContext()
        result = gen_shareable(is_early_termination=True)
        client_task = make_client_task(result)
        learnable = Learnable()

        with (
            patch.object(ctl, "cancel_task") as mock_cancel,
            patch.object(ctl.shareable_generator, "learnable_to_shareable") as mock_to_shareable,
            patch.object(ctl.shareable_generator, "shareable_to_learnable") as mock_to_learnable,
        ):
            mock_to_learnable.return_value = learnable

            ctl._process_result(client_task, fl_ctx)

            mock_cancel.assert_called_once()
            mock_to_learnable.assert_called_once_with(result, fl_ctx)
            mock_to_shareable.assert_not_called()
            assert ctl._last_learnable is learnable
            assert ctl._is_done is True

    def test_process_result_converts_disallowed_early_termination_before_continuing(self):
        ctl = CyclicController(
            persist_every_n_rounds=0, snapshot_every_n_rounds=0, num_rounds=1, allow_early_termination=False
        )
        ctl.shareable_generator = Mock()
        ctl._last_learnable = Learnable()
        ctl._current_round = 3

        fl_ctx = FLContext()
        result = gen_shareable(is_early_termination=True)
        client_task = make_client_task(result)
        learnable = Learnable()
        next_shareable = Shareable()

        with (
            patch.object(ctl, "cancel_task") as mock_cancel,
            patch.object(ctl.shareable_generator, "learnable_to_shareable") as mock_to_shareable,
            patch.object(ctl.shareable_generator, "shareable_to_learnable") as mock_to_learnable,
            patch.object(ctl, "fire_event") as fire_event,
        ):
            mock_to_learnable.return_value = learnable
            mock_to_shareable.return_value = next_shareable

            ctl._process_result(client_task, fl_ctx)

            mock_cancel.assert_not_called()
            mock_to_learnable.assert_called_once_with(result, fl_ctx)
            mock_to_shareable.assert_called_once_with(learnable, fl_ctx)
            assert ctl._last_learnable is learnable
            assert client_task.task.data is next_shareable
            assert client_task.task.data.get_header(AppConstants.CURRENT_ROUND) == ctl._current_round
            assert client_task.task.data.get_header(AppConstants.NUM_ROUNDS) == ctl._num_rounds
            assert client_task.task.data.get_cookie(AppConstants.CONTRIBUTION_ROUND) == ctl._current_round
            assert ctl._is_done is False
            fire_event.assert_any_call(AppEventType.AFTER_CONTRIBUTION_ACCEPT, fl_ctx)
            assert fl_ctx.get_prop(AppConstants.AGGREGATION_ACCEPTED) is True

    def test_process_result_stops_on_unconvertible_disallowed_early_termination(self):
        ctl = CyclicController(
            persist_every_n_rounds=0, snapshot_every_n_rounds=0, num_rounds=1, allow_early_termination=False
        )
        ctl.shareable_generator = Mock()
        ctl._last_learnable = Learnable()
        ctl._current_round = 3

        fl_ctx = FLContext()
        result = gen_shareable(is_early_termination=True)
        client_task = make_client_task(result)
        next_shareable = Shareable()

        with (
            patch.object(ctl, "cancel_task") as mock_cancel,
            patch.object(
                ctl.shareable_generator, "learnable_to_shareable", return_value=next_shareable
            ) as mock_to_shareable,
            patch.object(ctl.shareable_generator, "shareable_to_learnable", side_effect=ValueError("bad result")),
            patch.object(ctl, "fire_event") as fire_event,
        ):
            ctl._process_result(client_task, fl_ctx)

        mock_cancel.assert_called_once_with(client_task.task)
        mock_to_shareable.assert_not_called()
        emitted_events = [
            call.args[0] if call.args else call.kwargs.get("event_type") for call in fire_event.call_args_list
        ]
        assert AppEventType.AFTER_CONTRIBUTION_ACCEPT not in emitted_events
        assert fl_ctx.get_prop(AppConstants.AGGREGATION_ACCEPTED) is None
        assert client_task.task.data is not next_shareable
        assert ctl._is_done is True

    def test_process_result_converts_ok_result(self):
        ctl = CyclicController(persist_every_n_rounds=0, snapshot_every_n_rounds=0, num_rounds=1)
        ctl.shareable_generator = Mock()
        ctl._current_round = 2

        fl_ctx = FLContext()
        result = Shareable()
        client_task = make_client_task(result)
        learnable = Learnable()
        next_shareable = Shareable()

        with (
            patch.object(ctl, "cancel_task") as mock_cancel,
            patch.object(ctl.shareable_generator, "learnable_to_shareable") as mock_to_shareable,
            patch.object(ctl.shareable_generator, "shareable_to_learnable") as mock_to_learnable,
        ):
            mock_to_learnable.return_value = learnable
            mock_to_shareable.return_value = next_shareable

            ctl._process_result(client_task, fl_ctx)

            mock_cancel.assert_not_called()
            mock_to_learnable.assert_called_once_with(result, fl_ctx)
            mock_to_shareable.assert_called_once_with(learnable, fl_ctx)
            assert ctl._last_learnable is learnable
            assert client_task.task.data is next_shareable
            assert client_task.task.data.get_header(AppConstants.CURRENT_ROUND) == ctl._current_round
            assert client_task.task.data.get_header(AppConstants.NUM_ROUNDS) == ctl._num_rounds
            assert client_task.task.data.get_cookie(AppConstants.CONTRIBUTION_ROUND) == ctl._current_round


def test_relay_dead_assignee_ends_round_without_round_done(monkeypatch):
    clock = ManualClock()
    for module in (wf_comm_server, seq_relay_manager):
        monkeypatch.setattr(module, "time", clock)
    sites = [Client("site-1", SITE_1_ID), Client("site-2", SITE_2_ID), Client("site-3", SITE_3_ID)]
    assignee = sites[0]
    engine = Mock(spec=ServerEngineSpec)
    contexts = FLContextManager(engine=engine, identity_name="server", job_id="job-1")
    engine.new_context.side_effect = contexts.new_context
    engine.get_clients.return_value = sites

    # The relays run on a real communicator. The test plays its task monitor and decides which sites it has lost.
    communicator = WFCommServer()
    communicator._engine = engine
    disconnect_times = {}
    monkeypatch.setattr(communicator, "get_client_disconnect_time", disconnect_times.get)

    ctl = CyclicController(num_rounds=2, persist_every_n_rounds=0, snapshot_every_n_rounds=0, memory_gc_rounds=0)
    ctl.set_communicator(communicator)
    ctl.shareable_generator = Mock()
    ctl.shareable_generator.learnable_to_shareable.side_effect = lambda *args: Shareable()
    ctl._participating_clients = sites
    events = []
    monkeypatch.setattr(ctl, "fire_event", lambda event_type, fl_ctx: events.append(event_type))
    # (task, names of its targets) of every relay, in the order the controller started them
    relays = []
    relay_and_wait = ctl.relay_and_wait

    def record_relay(task, targets, **kwargs):
        relays.append((task, [target.name for target in targets]))
        relay_and_wait(task=task, targets=targets, **kwargs)

    monkeypatch.setattr(ctl, "relay_and_wait", record_relay)
    control_flow = CheckedThread(target=ctl.control_flow, args=(Signal(), contexts.new_context()), name="control_flow")
    control_flow.start()
    try:
        # The first round starts at site-1, which takes the task and is then lost.
        wait_for(
            lambda: communicator.process_task_request(assignee, contexts.new_context())[0],
            message="the first site of the relay was not given the task",
        )
        clock.advance(DEAD_CLIENT_GRACE_PERIOD)
        disconnect_times[assignee.name] = clock.time()
        communicator.check_tasks()

        first_task, _ = relays[0]
        assert first_task.completion_status == TaskCompletionStatus.CLIENT_DEAD
        wait_for(lambda: len(relays) == 2, message="the controller did not start the next round")
    finally:
        communicator.finalize_run(contexts.new_context())
        join_thread(control_flow)

    # The round of the lost site is not reported as done, and the next round goes to the sites that are left.
    assert events == [AppEventType.ROUND_STARTED, AppEventType.ROUND_STARTED]
    assert [targets for _, targets in relays] == [["site-1", "site-2", "site-3"], ["site-2", "site-3"]]
