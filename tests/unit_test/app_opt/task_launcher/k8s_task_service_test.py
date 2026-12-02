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

import copy
import json
import logging
import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from nvflare.apis.event_type import EventType
from nvflare.apis.shareable import Shareable
from nvflare.apis.signal import Signal
from nvflare.apis.task_launcher_spec import TaskExecutionPhase, TaskLaunchError, TaskLaunchRejected
from nvflare.app_opt.job_launcher.workspace_cell_transfer import ENV_WORKSPACE_OWNER_FQCN, ENV_WORKSPACE_TRANSFER_TOKEN
from nvflare.app_opt.task_launcher.k8s_launcher import SETTLEMENT_FINALIZER, K8sTaskLauncher
from nvflare.app_opt.task_launcher.k8s_task_service import K8sTaskClient, K8sTaskService
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, ReturnCode
from nvflare.fuel.f3.cellnet.utils import make_reply, new_cell_message
from nvflare.private.fed.client.task_runtime import _TaskExecutionState, add_task_job, shutdown_task_execution
from nvflare.private.fed.task_worker import task_service
from nvflare.private.fed.task_worker.supervisor import TaskSupervisor, TaskSupervisorOptions
from tests.k8s_task_test_utils import ApiError, LoopbackCell, wire_client
from tests.task_service_test_utils import paced_owner

SERVICE_LOGGER = task_service.__name__


def eventually(check, timeout=2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(0.001)
    pytest.fail("CP owner did not reach the expected state")


@pytest.mark.parametrize("exit_code", [0, 137, 143])
def test_worker_exit_recovery_evidence_reaches_cj(control, exit_code):
    _backend, api, request, cell, _service, _owner, client = control
    handle = client.launch(request)
    eventually(lambda: api.pod is not None)
    api.finish(exit_code=exit_code)
    status = eventually(lambda: (status := handle.poll()).settled and status)
    assert status.retryable == (exit_code != 0)
    # A lost later observation must not erase already confirmed execution loss.
    cell.drop_reply = True
    assert handle.poll().retryable == status.retryable


@pytest.fixture
def control(setup, monkeypatch):
    backend, api, request, store, bootstrap = setup
    cell, service = wire_client(monkeypatch)
    owner = service.add_job(backend, "job", "site-1", "job-token")
    client = K8sTaskClient(cell, "job", "site-1", 0.05, 0.001, 0.05)
    yield backend, api, request, cell, service, owner, client
    cell.drop_reply = False
    if api.pod is not None:
        api.read_error = None
        api.patch_error = None
        api.pod.metadata.uid = "uid-1"
        api.pod.metadata.annotations = copy.deepcopy(api.manifest["metadata"]["annotations"])
        api.pod.metadata.finalizers = [SETTLEMENT_FINALIZER]
        api.finish(exit_code=143)
    owner.release()
    owner.thread.join(2)
    assert not owner.thread.is_alive(), "test left a CP owner running"


def raw(cell, **overrides):
    data = dict(
        job_id="job",
        token="job-token",
        action="launch",
        task_id="task",
        attempt_id="attempt",
        bootstrap="/ignored",
        cwd="/ignored",
    )
    data.update(overrides)
    return cell.send_request(request=new_cell_message({}, json.dumps(data)))


@pytest.fixture
def supervised(control, setup, tmp_path):
    """A CJ task supervisor that reaches the CP service through the Kubernetes proxy launcher."""
    _, _, request, store, bootstrap = setup
    _, _, _, cell, _, _, client = control
    proxy = K8sTaskLauncher("site", "trusted", request.cwd, "pvc", "no-api")
    proxy._client = client
    reducer = Mock(register=Mock(return_value=True))
    supervisor = TaskSupervisor(resource_reducer=reducer)
    actions = []
    send = cell.send_request

    def recorded_send(*, request, **kwargs):
        actions.append(json.loads(request.payload)["action"])
        return send(request=request, **kwargs)

    cell.send_request = recorded_send

    def identity(attempt_id):
        return replace(bootstrap.identity, attempt_id=attempt_id)

    def run(attempt_id):
        return supervisor.run(
            bootstrap=replace(bootstrap, identity=identity(attempt_id)),
            store=store,
            input_payload=Shareable(),
            runtime_root=str(tmp_path / "runtime"),
            launcher=proxy,
            abort_signal=Signal(),
            request_factory=lambda actual, path: replace(
                request, attempt_id=actual.attempt_id, argv=(*request.argv[:4], path, *request.argv[5:])
            ),
            options=TaskSupervisorOptions(worker_timeout=10, settlement_timeout=5, poll_interval=0.001),
        )

    return SimpleNamespace(supervisor=supervisor, reducer=reducer, actions=actions, identity=identity, run=run)


@pytest.mark.parametrize(
    "field,value",
    [
        ("token", "other-job-token"),
        ("job_id", "other-job"),
        ("token", ["job-token"]),
    ],
)
def test_other_job_capability_cannot_launch_or_observe(control, field, value):
    _, api, _, cell, _, _, _ = control
    response = raw(cell, **{field: value})
    assert response.get_header(MessageHeaderKey.RETURN_CODE) != ReturnCode.OK
    assert "create" not in api.calls


def test_capability_also_requires_the_expected_cj_origin(control):
    _, api, request, cell, _, _, _ = control
    cell.origin = "site-parent.other-job"
    response = raw(cell, bootstrap=request.argv[4], cwd=request.cwd)
    assert response.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.UNAUTHENTICATED
    assert not api.calls


@pytest.mark.parametrize(
    "field,value",
    [
        ("manifest", {"spec": {"serviceAccountName": "cp-authority", "hostPID": True}}),
        ("namespace", "other-job"),
        ("image", "unapproved/image"),
        ("environment", {"NVFL_WORKSPACE_TRANSFER_TOKEN": "stolen"}),
        ("resources", {"nvidia.com/gpu": "100"}),
        ("site_name", "another-site"),
    ],
)
def test_cj_cannot_choose_pod_authority_or_shape(control, field, value):
    _, api, request, cell, _, _, _ = control
    response = raw(cell, bootstrap=request.argv[4], cwd=request.cwd, **{field: value})
    assert response.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.INVALID_REQUEST
    assert not api.calls


@pytest.mark.parametrize("field", ["bootstrap", "cwd"])
def test_cross_job_paths_are_rejected_before_pod_creation(control, field):
    _, api, request, cell, _, _, _ = control
    paths = dict(bootstrap=request.argv[4], cwd=request.cwd)
    paths[field] = request.cwd + "/../another-job/bootstrap.json"
    response = raw(cell, **paths)
    assert response.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.INVALID_REQUEST
    assert not api.calls


def test_task_result_waits_for_cp_confirmed_physical_settlement(control):
    _, api, request, _, _, _, client = control
    handle = client.launch(request)
    eventually(lambda: api.pod is not None)
    api.running()
    eventually(lambda: handle.poll().phase == TaskExecutionPhase.RUNNING)
    assert not handle.poll().settled
    api.finish(sandbox_down=False)
    eventually(lambda: "delete" in api.calls)
    assert not handle.poll().settled
    api.finish()
    assert handle.wait_for_settlement(2).settled
    assert api.deleted


def test_lost_launch_reply_is_owned_and_idempotent(control):
    _, api, request, cell, _, _, client = control
    cell.drop_reply = True
    with pytest.raises(TaskLaunchError) as failure:
        client.launch(request)
    cell.drop_reply = False
    handle = client.launch(request)
    eventually(lambda: api.pod is not None)
    assert api.calls.count("create") == 1
    api.finish()
    assert handle.wait_for_settlement(2).settled
    assert failure.value.handle.poll().settled


def test_lost_reply_cancel_fences_delayed_launch_before_acquisition(control):
    _, api, request, _, _, owner, client = control
    # Deterministically pause the owner before it can consume the launch.
    owner.release()
    owner.thread.join(2)
    with owner.lock:
        owner.closed = owner.released = False
        owner.attempts.clear()
    # Reinstall this inert owner to model a launch delayed behind cancellation.
    with client.cell.service.lock:
        client.cell.service.jobs["job"] = owner
    client.call("cancel", task_id=request.task_id, attempt_id=request.attempt_id)
    with pytest.raises(TaskLaunchRejected, match="already bound to another request"):
        client.launch(request)
    assert not api.calls
    assert client.call("poll", task_id=request.task_id, attempt_id=request.attempt_id)["settled"]


def test_cp_retains_and_cancels_a_create_returning_after_cj_exit(control):
    backend, api, request, cell, service, owner, client = control
    entered, release = threading.Event(), threading.Event()

    def block_create():
        api.running()
        entered.set()
        assert release.wait(2)

    api.on_create = block_create
    handle = client.launch(request)
    assert entered.wait(2)
    owner.release()  # CP may now tear down CJ without losing the in-flight create.
    assert owner.thread.is_alive()
    assert service.jobs["job"] is owner
    release.set()
    eventually(lambda: "delete" in api.calls)
    assert not owner.attempts[(request.task_id, request.attempt_id)].status.settled
    assert owner.thread.is_alive()
    with pytest.raises(ValueError, match="already owns"):
        service.add_job(backend, "job", "site-1", "replacement-token")
    api.finish(exit_code=143)
    owner.thread.join(2)
    assert api.deleted
    assert "job" not in service.jobs
    assert not owner.thread.is_alive()
    replacement = service.add_job(backend, "job", "site-1", "replacement-token")
    try:
        assert raw(cell).get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.UNAUTHENTICATED
    finally:
        replacement.release()
        replacement.thread.join(2)
        assert not replacement.thread.is_alive()


def test_k8s_task_owner_is_drained_at_system_end(setup, monkeypatch):
    backend, api, request, _, _ = setup
    cp_cell = SimpleNamespace(get_fqcn=lambda: "site-parent", register_request_cb=Mock())
    engine = SimpleNamespace(get_cell=lambda: cp_cell, _task_execution_state=_TaskExecutionState())
    monkeypatch.setenv(ENV_WORKSPACE_OWNER_FQCN, "site-parent")
    monkeypatch.setenv(ENV_WORKSPACE_TRANSFER_TOKEN, "job-token")
    owner = add_task_job(
        engine, K8sTaskService, backend, "job", "site-1", "job-token", cleanup_timeout=backend.cleanup_timeout
    )
    try:
        service = K8sTaskService.get_or_create(cp_cell)
        assert engine._task_execution_state.services == {K8sTaskService: (service, backend.cleanup_timeout)}
        handle = K8sTaskClient(LoopbackCell(service), "job", "site-1", 0.05, 0.001, 0.05).launch(request)
        eventually(lambda: api.pod is not None)
        api.running()
        eventually(lambda: handle.poll().phase == TaskExecutionPhase.RUNNING)
        assert not owner.released and "delete" not in api.calls
        # The worker stops only because CP asks for its deletion.
        api.on_delete = lambda: api.finish(exit_code=143)

        shutdown_task_execution(engine)

        assert owner.released
        assert "delete" in api.calls and api.deleted
        assert owner.attempts[(request.task_id, request.attempt_id)].status.settled
        assert not owner.thread.is_alive()
        assert not service.jobs
    finally:
        if api.pod is not None:
            api.finish(exit_code=143)
        owner.release()
        owner.thread.join(2)
        assert not owner.thread.is_alive(), "test left a CP owner running"


def test_cj_death_cancels_workers_without_cj_rpc(control):
    backend, api, request, _, _, owner, client = control
    client.launch(request)
    eventually(lambda: api.pod is not None)
    api.running()
    read_worker = api.read_namespaced_pod

    def read(*, name, **kwargs):
        if name == "cj":
            raise ApiError(404)
        return read_worker(name=name, **kwargs)

    api.read_namespaced_pod = read
    owner.attach_cj("cj", "cj-uid")
    eventually(lambda: "delete" in api.calls)
    assert owner.released
    assert not owner.attempts[(request.task_id, request.attempt_id)].status.settled
    api.finish(exit_code=143)
    owner.thread.join(2)
    assert api.deleted


def test_new_attempt_cannot_overlap_an_unsettled_worker(control):
    _, api, request, _, _, _, client = control
    client.launch(request)
    eventually(lambda: api.pod is not None)
    api.running()
    with pytest.raises(TaskLaunchRejected, match="already owns an unsettled task"):
        client.launch(replace(request, attempt_id="another"))
    assert api.calls.count("create") == 1


def test_public_cj_launcher_has_no_kubernetes_api_method(control):
    _, _, request, cell, _, _, _ = control
    proxy = K8sTaskLauncher("site", "trusted", request.cwd, "pvc", "no-api")
    assert not hasattr(proxy, "_api")
    context = Mock()
    context.get_job_id.return_value, context.get_identity_name.return_value = "job", "site-1"
    context.get_engine.return_value.get_cell.return_value = cell
    context.get_prop.return_value = {}
    proxy.handle_event(EventType.START_RUN, context)
    handle = proxy.launch_task(request)
    assert handle.request == request


def test_cp_rejects_a_bootstrap_parent_symlink_to_another_job(control, tmp_path):
    _, api, request, _, _, _, client = control
    outside = tmp_path / "other-job"
    outside.mkdir()
    # Copy a syntactically valid bootstrap, then reach it through a job-owned symlink.
    from pathlib import Path

    (outside / "bootstrap.json").write_bytes(Path(request.argv[4]).read_bytes())
    alias = tmp_path / "symlink-parent"
    alias.symlink_to(outside, target_is_directory=True)
    handle = client.launch(replace(request, argv=(*request.argv[:4], str(alias / "bootstrap.json"), *request.argv[5:])))
    status = handle.wait_for_settlement(2)
    assert status.failure_reason
    assert "create" not in api.calls


def test_cp_mount_path_is_translated_without_leaking_into_worker_manifest(control, tmp_path):
    from nvflare.private.fed.task_worker.protocol import WorkerBootstrap, write_bootstrap

    backend, api, request, _, _, _, client = control
    cp_root = tmp_path / "cp-pvc" / "job-subtree"
    (cp_root / "artifacts").mkdir(parents=True)
    worker_root = "/worker/durable-workspace"
    backend.workspace_root, backend.storage_root = worker_root, str(cp_root)
    backend._storage_checked = True  # CP's trusted-root preflight ran before CJ.
    from nvflare.private.fed.task_worker.protocol import read_bootstrap

    original = read_bootstrap(request.argv[4])
    staged = cp_root / "staged" / "bootstrap.json"
    write_bootstrap(
        str(staged),
        WorkerBootstrap(original.identity, worker_root + "/artifacts", worker_root, {"path": "unused.Compute"}),
    )
    request = replace(
        request, argv=(*request.argv[:4], worker_root + "/staged/bootstrap.json", *request.argv[5:]), cwd=worker_root
    )
    client.launch(request)
    eventually(lambda: api.pod is not None)
    container = api.manifest["spec"]["containers"][0]
    assert container["workingDir"] == worker_root
    assert worker_root + "/staged/bootstrap.json" in container["args"]
    assert str(cp_root) not in json.dumps(api.manifest)
    assert container["volumeMounts"][0]["mountPath"] == worker_root


def test_cj_end_run_is_bounded_when_cp_retains_unsettleable_execution(control):
    from nvflare.apis.fl_constant import ReservedKey
    from nvflare.apis.fl_context import FLContext
    from nvflare.apis.task_launcher_spec import TaskSettlementError
    from nvflare.private.fed.client.task_execution_policy import TaskExecutionPolicy
    from nvflare.private.fed.client.task_worker_executor import TaskWorkerExecutor

    backend, api, request, cell, service, owner, client = control
    proxy = K8sTaskLauncher("site", "trusted", request.cwd, "pvc", "no-api")
    proxy._client = client
    adapter = TaskWorkerExecutor({}, (), TaskExecutionPolicy(proxy))
    context = FLContext()
    context.set_prop(ReservedKey.ENGINE, SimpleNamespace(get_cell=lambda: cell))
    handle = client.launch(request)
    eventually(lambda: api.pod is not None)
    api.running()
    api.read_error = ApiError(503)
    adapter.supervisor = Mock()
    adapter.supervisor.take_issues.return_value = []
    adapter.supervisor.settlement_unconfirmed = False
    adapter.supervisor.end_run.side_effect = TaskSettlementError("CP still owns execution", handle.poll())
    adapter._end_native_run = Mock()
    with pytest.raises(TaskSettlementError):
        adapter.handle_event(EventType.END_RUN, context)
    assert adapter._ending
    assert owner.closed
    assert service.jobs["job"] is owner
    assert not owner.released
    adapter._end_native_run.assert_not_called()
    adapter.supervisor.end_run.assert_called_once()
    assert "delete" not in api.calls


def test_unknown_cancel_flood_seals_admission_without_evicting_fences(control, monkeypatch):
    _, api, request, _, _, owner, client = control
    monkeypatch.setattr("nvflare.app_opt.task_launcher.k8s_task_service._MAX_CANCEL_FENCES", 3)
    for index in range(3):
        client.call("cancel", task_id=request.task_id, attempt_id=str(index))
    with pytest.raises(Exception, match="CP task cancel rejected"):
        client.call("cancel", task_id=request.task_id, attempt_id="overflow")
    assert owner.closed
    assert client.call("cancel", task_id=request.task_id, attempt_id="overflow")["settled"]
    assert len(owner.attempts) == 3
    for index in range(3):
        assert client.call("cancel", task_id=request.task_id, attempt_id=str(index))["settled"]
        with pytest.raises(TaskLaunchRejected, match="already bound to another request"):
            client.launch(replace(request, attempt_id=str(index)))
    with pytest.raises(TaskLaunchRejected, match="job task admission is closed"):
        client.launch(request)
    assert not api.calls


def test_cj_observer_is_a_slow_backstop_not_the_task_poll_loop():
    from nvflare.app_opt.task_launcher.k8s_task_service import _Job
    from nvflare.private.fed.task_worker.task_service import _CJ_OBSERVATION_INTERVAL

    backend = SimpleNamespace(core_v1=Mock(), namespace="site", request_timeout=1)
    backend.core_v1.read_namespaced_pod.return_value = SimpleNamespace(
        metadata=SimpleNamespace(uid="cj-uid", deletion_timestamp=None),
        status=SimpleNamespace(phase="Running"),
    )
    owner = _Job(backend, "job", "site", "token", "origin")
    owner.attach_cj("cj", "cj-uid")
    owner.observe_cj()
    for _ in range(100):
        owner.observe_cj()
    backend.core_v1.read_namespaced_pod.assert_called_once()
    assert _CJ_OBSERVATION_INTERVAL == 10
    owner.attach_cj("cj", "cj-uid")
    owner.observe_cj()
    assert backend.core_v1.read_namespaced_pod.call_count == 2


def test_poll_requests_do_not_wake_the_owner(control):
    _, api, request, _, _, owner, client = control
    with paced_owner(owner) as pace:
        handle = client.launch(request)
        pace.wait_idle()
        assert api.calls.count("create") == 1
        api.running()
        pace.elapse()
        assert handle.poll().phase == TaskExecutionPhase.RUNNING
        passes, reads = pace.wait_idle(), api.calls.count("read")

        for _ in range(20):
            assert handle.poll().phase == TaskExecutionPhase.RUNNING
        assert client.launch(request).poll().phase == TaskExecutionPhase.RUNNING
        assert pace.wait_idle() == passes, "a CJ poll or a replayed launch must not make CP observe the Pod"
        assert api.calls.count("read") == reads

        assert pace.elapse() == passes + 1
        assert api.calls.count("read") == reads + 1, "CP keeps observing the Pod at its own interval"


def test_first_cancel_request_wakes_the_owner_repeats_do_not(control):
    _, api, request, _, _, owner, client = control
    cancel = dict(task_id=request.task_id, attempt_id=request.attempt_id)
    with paced_owner(owner) as pace:
        client.launch(request)
        pace.wait_idle()
        api.running()
        passes = pace.elapse()

        assert not client.call("cancel", **cancel)["settled"]
        assert pace.wait_idle() == passes + 1, "the first cancel must reach the Pod without waiting an interval"
        assert api.calls.count("delete") == 1
        reads = api.calls.count("read")

        for _ in range(20):
            assert client.call("cancel", **cancel)["cancel_requested"]
        assert pace.wait_idle() == passes + 1, "a repeated cancel must not make CP observe the Pod"
        assert api.calls.count("read") == reads


def test_end_run_is_safe_after_start_run_fails(control, monkeypatch):
    _, _, request, _, _, _, _ = control
    proxy = K8sTaskLauncher("site", "trusted", request.cwd, "pvc", "no-api")
    monkeypatch.delenv(ENV_WORKSPACE_OWNER_FQCN)
    context = Mock()
    context.get_prop.return_value = {}
    with pytest.raises(RuntimeError, match="CP-provisioned"):
        proxy.handle_event(EventType.START_RUN, context)
    proxy.handle_event(EventType.END_RUN, context)
    proxy.handle_event(EventType.END_RUN, context)


def test_rejected_launch_flood_is_bounded_and_seals_admission(control):
    backend, api, request, _, _, owner, client = control
    backend.max_attempts = 3
    invalid = replace(request, argv=(*request.argv[:4], request.cwd + "/missing.json", *request.argv[5:]))
    for index in range(3):
        handle = client.launch(replace(invalid, attempt_id=str(index)))
        assert handle.wait_for_settlement(2).failure_reason
    with pytest.raises(TaskLaunchRejected, match="task attempt history limit reached"):
        client.launch(replace(invalid, attempt_id="overflow"))
    assert owner.closed
    assert len(owner.attempts) == 3
    assert owner.cancel_fences == 0
    assert not api.calls
    assert client.call("cancel", task_id=request.task_id, attempt_id="0")["settled"]


def test_closed_admission_rejects_launch_without_handle_or_fence(control, supervised):
    _, api, _, _, _, owner, _ = control
    owner.close()
    with pytest.raises(TaskLaunchRejected, match="job task admission is closed"):
        supervised.run("after-close")
    assert supervised.actions == ["launch"], "a rejected launch must not be cancelled or polled"
    assert not supervised.supervisor.settlement_unconfirmed
    assert not supervised.supervisor.owns_execution
    assert not owner.attempts
    assert not api.calls
    supervised.reducer.settle.assert_called_once_with(
        supervised.identity("after-close"), None, started=False, settled=False
    )


def test_attempt_history_limit_fails_task_with_reason(control, setup, supervised):
    backend, api, _, _, _, owner, _ = control
    store = setup[3]
    backend.max_attempts = 1

    def complete_worker():
        store.commit_result(supervised.identity("first"), Shareable({"value": 1}))
        api.finish()

    api.on_create = complete_worker
    assert supervised.run("first").result["value"] == 1
    api.on_create = None
    supervised.actions.clear()

    with pytest.raises(TaskLaunchRejected, match="task attempt history limit reached"):
        supervised.run("second")
    assert supervised.actions == ["launch"], "a rejected launch must not be cancelled or polled"
    assert not supervised.supervisor.settlement_unconfirmed
    assert not supervised.supervisor.owns_execution
    assert owner.closed
    assert list(owner.attempts) == [("task", "first")]
    assert api.calls.count("create") == 1
    assert supervised.reducer.settle.call_args == call(
        supervised.identity("second"), None, started=False, settled=False
    )


@pytest.mark.parametrize("closed_by", ["close_request", "attempt_history_limit"])
def test_lost_launch_reply_on_closed_job_settles_cancel(control, closed_by):
    backend, api, request, cell, _, owner, client = control
    if closed_by == "close_request":
        client.call("close")
    else:
        # The lost launch below is the request that exhausts the history and closes admission.
        backend.max_attempts = 1
        client.call("cancel", task_id="earlier-task", attempt_id="earlier-attempt")
    known_attempts = list(owner.attempts)

    cell.drop_reply = True
    with pytest.raises(TaskLaunchError) as failure:
        client.launch(request)
    cell.drop_reply = False
    assert owner.closed

    # A failed regression must report unconfirmed cleanup immediately, rather
    # than spending the normal cleanup deadline waiting for a nonexistent Pod.
    client.cleanup_timeout = 0
    handle = failure.value.handle
    status = handle.cancel()
    assert status.settled and status.cancel_requested
    assert status.phase == TaskExecutionPhase.TERMINAL
    assert status.failure_reason == "task cancelled before launch"
    assert handle.execution_id == "k8s:pending"
    assert list(owner.attempts) == known_attempts, "a closed job must not retain a fence for an unknown identity"
    assert not api.calls


def test_lost_launch_reply_on_closed_job_does_not_fence_the_supervisor(control, supervised):
    _, api, _, cell, _, owner, _ = control
    owner.close()
    send = cell.send_request

    def lose_launch_reply(*, request, **kwargs):
        reply = send(request=request, **kwargs)
        if json.loads(request.payload)["action"] == "launch":
            raise TimeoutError("reply lost after CP answered the request")
        return reply

    cell.send_request = lose_launch_reply
    with pytest.raises(TaskLaunchError, match="reply unavailable"):
        supervised.run("lost-reply")
    assert supervised.actions == ["launch", "cancel"], "the first cancel must settle the attempt"
    assert not supervised.supervisor.settlement_unconfirmed
    assert not supervised.supervisor.owns_execution
    assert not owner.attempts
    assert not api.calls
    supervised.reducer.settle.assert_called_once_with(
        supervised.identity("lost-reply"), None, started=True, settled=True
    )


@pytest.mark.parametrize(
    "return_code,error,body",
    [
        (ReturnCode.INVALID_REQUEST, "", None),
        (ReturnCode.UNAUTHENTICATED, "origin does not belong to sending peer", None),
        (ReturnCode.INVALID_REQUEST, "", "not a task control reply"),
        (ReturnCode.INVALID_REQUEST, "", json.dumps({"reason": "no rejection marker"})),
        (ReturnCode.INVALID_REQUEST, "", json.dumps({"rejected": "true", "reason": "marker is not a boolean"})),
        (ReturnCode.PROCESS_EXCEPTION, "", json.dumps({"rejected": True, "reason": "not a rejection code"})),
    ],
    ids=["cell-invalid", "cell-unauthenticated", "not-json", "no-marker", "non-boolean-marker", "other-code"],
)
def test_cell_level_rejection_is_not_an_explicit_rejection(control, return_code, error, body):
    _, api, request, cell, _, owner, client = control
    cell.send_request = lambda **kwargs: make_reply(return_code, error, body)
    with pytest.raises(TaskLaunchError, match="reply unavailable") as failure:
        client.launch(request)
    assert failure.value.handle.request == request
    assert not owner.attempts and not api.calls


def test_rejection_is_logged_once_per_job_and_not_before_authentication(control, caplog, monkeypatch):
    _, _, request, cell, _, owner, client = control
    caplog.set_level(logging.WARNING, logger=SERVICE_LOGGER)

    def logged():
        return [record.getMessage() for record in caplog.records if record.name == SERVICE_LOGGER]

    owner.close()
    for _ in range(2):
        with pytest.raises(TaskLaunchRejected, match="job task admission is closed"):
            client.launch(request)
    assert logged() == ["Kubernetes task request rejected for job job: job task admission is closed"]

    for _ in range(2):
        assert raw(cell, action="adopt").get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.INVALID_REQUEST
    assert len(logged()) == 2 and logged()[1].endswith("unsupported task control fields or action")

    monkeypatch.setattr(task_service, "_MAX_LOGGED_REJECTIONS", 2)
    assert raw(cell, task_id="").get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.INVALID_REQUEST
    assert len(logged()) == 2, "the per-job rejection log must stay bounded"

    caplog.clear()
    replies = [
        raw(cell, token="other-job-token"),
        raw(cell, job_id="other-job"),
        raw(cell, token="job-token\N{LATIN SMALL LETTER O WITH DIAERESIS}"),
        cell.send_request(request=new_cell_message({}, "not json")),
    ]
    cell.origin = "site-parent.other-job"
    replies.append(raw(cell, bootstrap=request.argv[4], cwd=request.cwd))
    for reply in replies:
        assert reply.get_header(MessageHeaderKey.RETURN_CODE) in (
            ReturnCode.UNAUTHENTICATED,
            ReturnCode.INVALID_REQUEST,
        )
        assert json.loads(reply.payload) == {"rejected": True, "reason": reply.get_header(MessageHeaderKey.ERROR)}
    assert not logged()
