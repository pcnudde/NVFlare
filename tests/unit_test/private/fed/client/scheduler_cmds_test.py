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
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch

import pytest

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey, SystemComponents
from nvflare.apis.fl_context import FLContext
from nvflare.apis.job_launcher_spec import publish_job_handle
from nvflare.apis.resource_manager_spec import ResourceManagerSpec
from nvflare.apis.workspace import Workspace
from nvflare.fuel.f3.cellnet.defs import ReturnCode
from nvflare.private.admin_defs import Message
from nvflare.private.defs import ERROR_MSG_PREFIX, ClientEndReason, JobOutcomeMsgKey, RequestHeader, TrainingTopic
from nvflare.private.fed.client.client_engine import ClientEngine
from nvflare.private.fed.client.client_engine_internal_spec import ClientEngineInternalSpec
from nvflare.private.fed.client.client_executor import JobExecutor
from nvflare.private.fed.client.client_status import ClientStatus
from nvflare.private.fed.client.scheduler_cmds import CheckResourceProcessor, StartJobProcessor
from nvflare.private.fed.utils.end_cause import EndOutcome
from nvflare.private.fed.utils.job_cert_utils import find_job_cert, write_job_cert
from nvflare.private.scheduler_constants import ShareableHeader
from tests.client_executor_test_utils import (
    ControlledRuntime,
    is_monitor_thread,
    make_start_app_inputs,
    notify_status,
    outcome_messages,
    owned_monitors,
    register_run,
    retain_unresolved,
    run_record,
)
from tests.timing_utils import WAIT_TIMEOUT, ThreadGroup, join_thread, wait_for

ACCEPTED = "Start the client app..."
ALLOCATION = {"gpu": [0]}


def test_check_resource_processor_keeps_resource_manager_error_local():
    resource_manager = MagicMock(spec=ResourceManagerSpec)
    resource_manager.check_resources.side_effect = ValueError("resource_requirement is missing num_gpu_key num_of_gpus")
    engine = MagicMock(spec=ClientEngineInternalSpec)
    engine.get_component.return_value = resource_manager
    engine.new_context.return_value.__enter__.return_value = FLContext()
    request = Message(topic=TrainingTopic.CHECK_RESOURCE, body={"license": 2})
    request.set_header(RequestHeader.JOB_ID, "job-1")

    with (
        patch("nvflare.private.fed.client.scheduler_cmds.logger") as logger,
        patch("nvflare.private.fed.client.scheduler_cmds.secure_format_exception", return_value="sensitive detail"),
    ):
        reply = CheckResourceProcessor().process(request, engine)

    assert not reply.body.get_header(ShareableHeader.IS_RESOURCE_ENOUGH)
    assert (
        reply.body.get_header(ShareableHeader.RESOURCE_RESERVE_TOKEN)
        == "resource manager raised an exception; see site log"
    )
    engine.get_component.assert_called_once_with(SystemComponents.RESOURCE_MANAGER)
    logger.error.assert_called_once_with("Job job-1: resource check failed: sensitive detail")


@pytest.mark.parametrize(
    "runtime_file, job_meta, reason",
    [
        pytest.param("studies:\n  study-a:\n", {"study": "study-a"}, None, id="listed-study"),
        pytest.param(
            "studies:\n  study-a:\n", {"study": "study-b"}, "study 'study-b' is not configured", id="unlisted"
        ),
        pytest.param("studies:\n  study-a:\n", {}, "study 'default' is not configured", id="unlisted-default"),
        pytest.param("studies: {}\n", {"study": "study-b"}, None, id="empty-studies"),
        pytest.param(None, {"study": "study-b"}, None, id="no-file"),
    ],
)
def test_client_runs_only_studies_listed_in_study_runtime(tmp_path, runtime_file, job_meta, reason):
    (tmp_path / "startup").mkdir()
    (tmp_path / "local").mkdir()
    if runtime_file is not None:
        (tmp_path / "local" / "study_runtime.yaml").write_text(f"format_version: 2\n{runtime_file}")
    fl_ctx = FLContext()
    fl_ctx.set_prop(FLContextKey.WORKSPACE_OBJECT, Workspace(str(tmp_path)), private=True)
    resource_manager = MagicMock(spec=ResourceManagerSpec)
    resource_manager.check_resources.return_value = (True, "token-1")
    resource_manager.allocate_resources.return_value = None
    engine = MagicMock(spec=ClientEngineInternalSpec)
    engine.get_component.return_value = resource_manager
    engine.new_context.return_value.__enter__.return_value = fl_ctx
    engine.start_app.return_value = ""

    replies = []
    for topic, processor in [
        (TrainingTopic.CHECK_RESOURCE, CheckResourceProcessor),
        (TrainingTopic.START_JOB, StartJobProcessor),
    ]:
        request = Message(topic=topic, body={})
        request.set_header(RequestHeader.JOB_ID, "job-1")
        request.set_header(RequestHeader.JOB_META, job_meta)
        request.set_header(ShareableHeader.RESOURCE_RESERVE_TOKEN, "token-1")
        replies.append(processor().process(request, engine).body)
    check_reply, start_reply = replies

    assert check_reply.get_header(ShareableHeader.IS_RESOURCE_ENOUGH) is (reason is None)
    assert engine.start_app.called is (reason is None)
    if reason:
        assert reason in check_reply.get_header(ShareableHeader.RESOURCE_RESERVE_TOKEN)
        assert reason in start_reply


def test_start_failure_frees_the_allocation_of_the_request():
    resource_manager = MagicMock(spec=ResourceManagerSpec)
    resource_manager.allocate_resources.return_value = {"gpu": 1}
    engine = MagicMock(spec=ClientEngineInternalSpec)
    engine.new_context.return_value.__enter__.return_value = FLContext()
    engine.start_app.side_effect = RuntimeError("no runtime created")
    request = Message(topic=TrainingTopic.START_JOB, body={"gpu": 1})
    request.set_header(RequestHeader.JOB_ID, "job-1")
    request.set_header(RequestHeader.JOB_META, {})
    request.set_header(ShareableHeader.RESOURCE_RESERVE_TOKEN, "token-1")
    with (
        patch("nvflare.private.fed.client.scheduler_cmds._get_resource_manager", return_value=resource_manager),
        patch("nvflare.private.fed.client.scheduler_cmds._get_resource_consumer"),
    ):
        reply = StartJobProcessor().process(request, engine)
    assert "no runtime created" in reply.body
    resource_manager.free_resources.assert_called_once_with(resources={"gpu": 1}, token="token-1", fl_ctx=ANY)


def test_start_error_is_the_reply_when_the_allocation_cannot_be_freed():
    resource_manager = MagicMock(spec=ResourceManagerSpec)
    resource_manager.allocate_resources.return_value = {"gpu": 1}
    resource_manager.free_resources.side_effect = RuntimeError("resource manager is closed")
    engine = MagicMock(spec=ClientEngineInternalSpec)
    engine.new_context.return_value.__enter__.return_value = FLContext()
    engine.start_app.side_effect = RuntimeError("no runtime created")
    request = Message(topic=TrainingTopic.START_JOB, body={"gpu": 1})
    request.set_header(RequestHeader.JOB_ID, "job-1")
    request.set_header(RequestHeader.JOB_META, {})
    request.set_header(ShareableHeader.RESOURCE_RESERVE_TOKEN, "token-1")
    with (
        patch("nvflare.private.fed.client.scheduler_cmds._get_resource_manager", return_value=resource_manager),
        patch("nvflare.private.fed.client.scheduler_cmds._get_resource_consumer"),
        patch("nvflare.private.fed.client.scheduler_cmds.logger") as logger,
    ):
        reply = StartJobProcessor().process(request, engine)

    assert reply.topic == f"reply_{TrainingTopic.START_JOB}"
    assert reply.body.startswith(ERROR_MSG_PREFIX)
    assert "no runtime created" in reply.body
    resource_manager.free_resources.assert_called_once_with(resources={"gpu": 1}, token="token-1", fl_ctx=ANY)
    logged = [call.args[0] for call in logger.error.call_args_list]
    assert any("job-1" in text and "resource manager is closed" in text for text in logged)


@pytest.mark.parametrize(
    "status, retained",
    [
        (ClientStatus.STARTING, None),
        (ClientStatus.STARTED, None),
        (ClientStatus.STARTING, "cleanup"),
        (ClientStatus.READY, "cleanup"),
        (ClientStatus.STOPPED, "cleanup"),
        (ClientStatus.READY, "observation"),
    ],
    ids=["starting", "started", "cleanup-pending", "ready-cleanup-pending", "stopped", "observation-pending"],
)
def test_repeat_start_rejects_registered_job_and_frees_only_retry_allocation(tmp_path, status, retained):
    for name in ("startup", "local"):
        (tmp_path / name).mkdir()
    resource_manager = MagicMock(spec=ResourceManagerSpec)
    old_resources = {"gpu": [0]}
    retry_resources = {"gpu": [1]}
    resource_manager.allocate_resources.return_value = retry_resources
    executor = JobExecutor(MagicMock(), "startup")
    registered_handle = MagicMock()
    owner = register_run(
        executor,
        "job-1",
        registered_handle,
        allocated_resource=old_resources,
        token="old-token",
        resource_manager=resource_manager,
    )
    if status != ClientStatus.STARTING:
        notify_status(executor, "job-1", status)
    if retained:
        retain_unresolved(executor, "job-1", retained)
    run_dir = tmp_path / "job-1"
    run_dir.mkdir()
    write_job_cert(str(run_dir), b"cert", b"key")
    engine = MagicMock(spec=ClientEngine)
    engine.client_executor = executor
    engine.args = SimpleNamespace(workspace=str(tmp_path), set=[])
    engine.client = executor.client
    engine.client.client_name = "site-1"
    engine.rank = 0
    engine.logger = MagicMock()
    (run_dir / "app_site-1").mkdir()
    engine.new_context.return_value = FLContext()
    engine.start_app.side_effect = lambda *args, **kwargs: ClientEngine.start_app(engine, *args, **kwargs)
    request = Message(topic=TrainingTopic.START_JOB, body={"gpu": 1})
    request.set_header(RequestHeader.JOB_ID, "job-1")
    request.set_header(RequestHeader.JOB_META, {})
    request.set_header(ShareableHeader.RESOURCE_RESERVE_TOKEN, "retry-token")
    launcher = MagicMock()
    with (
        patch("nvflare.private.fed.client.scheduler_cmds._get_resource_manager", return_value=resource_manager),
        patch("nvflare.private.fed.client.scheduler_cmds._get_resource_consumer"),
        patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=launcher),
    ):
        reply = StartJobProcessor().process(request, engine)
    assert "still registered" in reply.body
    resource_manager.allocate_resources.assert_called_once()
    resource_manager.free_resources.assert_called_once_with(resources=retry_resources, token="retry-token", fl_ctx=ANY)
    launcher.launch_job.assert_not_called()
    registered_handle.terminate.assert_not_called()
    registered_handle.wait.assert_not_called()
    assert run_record(executor, "job-1") == owner
    assert owner.admission == (old_resources, "old-token", resource_manager)
    assert find_job_cert(str(run_dir)) is not None


class _Site:
    """A site with one deployed job: StartJobProcessor in front of the real engine start and a real JobExecutor."""

    def __init__(self, tmp_path):
        self.job_meta, workspace, self.client, fl_ctx = make_start_app_inputs(tmp_path)
        self.app_dir = Path(workspace.get_app_dir("job-1"))
        self.app_dir.mkdir()
        self.client.send_request_before_shutdown.return_value.get_header.return_value = ReturnCode.OK
        self.executor = JobExecutor(self.client, workspace.get_startup_kit_dir())
        self.launcher = MagicMock()
        self.resource_manager = MagicMock(spec=ResourceManagerSpec)
        self.resource_manager.allocate_resources.return_value = ALLOCATION
        self._job_engine = fl_ctx.get_engine()
        engine = MagicMock(spec=ClientEngine)
        engine.client_executor = self.executor
        engine.args = SimpleNamespace(workspace=str(tmp_path), set=[])
        engine.client = self.client
        engine.rank = 0
        engine.logger = MagicMock()
        engine.new_context.side_effect = fl_ctx._get_ctx_manager().new_context
        engine.start_app.side_effect = lambda *args, **kwargs: ClientEngine.start_app(engine, *args, **kwargs)
        self._engine = engine

    def start_job(self):
        """Process a START_JOB request for the job; returns the body of the reply."""
        request = Message(topic=TrainingTopic.START_JOB, body={"gpu": 1})
        request.set_header(RequestHeader.JOB_ID, "job-1")
        request.set_header(RequestHeader.JOB_META, self.job_meta)
        request.set_header(ShareableHeader.RESOURCE_RESERVE_TOKEN, "token-1")
        return StartJobProcessor().process(request, self._engine).body

    @property
    def run(self):
        return run_record(self.executor, "job-1")

    @property
    def events(self):
        """The job events the client parent fired so far."""
        return [call.args[0] for call in self._job_engine.fire_event.call_args_list]

    @property
    def outcomes(self):
        """(outcome, reason, final) of every outcome message sent to the server so far."""
        return [
            (message[JobOutcomeMsgKey.OUTCOME], message[JobOutcomeMsgKey.REASON], message[JobOutcomeMsgKey.FINAL])
            for message in outcome_messages(self.client)
        ]

    def assert_allocation_freed_once(self):
        self.resource_manager.free_resources.assert_called_once_with(resources=ALLOCATION, token="token-1", fl_ctx=ANY)


@pytest.fixture
def site(tmp_path, monkeypatch):
    with owned_monitors(monkeypatch):
        site = _Site(tmp_path)
        with (
            patch(
                "nvflare.private.fed.client.scheduler_cmds._get_resource_manager", return_value=site.resource_manager
            ),
            patch("nvflare.private.fed.client.scheduler_cmds._get_resource_consumer"),
            patch("nvflare.private.fed.client.client_executor.get_job_launcher", return_value=site.launcher),
        ):
            yield site


def test_start_job_replies_at_publication_while_launcher_blocks(site):
    """START_JOB is answered once the runtime exists; a launcher's wait for its startup does not hold the reply."""
    runtime = ControlledRuntime()
    published, startup_over = threading.Event(), threading.Event()
    replies = []

    def launch_job(_meta, fl_ctx):
        publish_job_handle(runtime, fl_ctx)
        published.set()
        startup_over.wait()  # A launcher may wait here until the runtime is running.
        return runtime

    site.launcher.launch_job.side_effect = launch_job
    with ThreadGroup(startup_over, runtime.exited) as threads:
        request = threads.start(lambda: replies.append(site.start_job()))
        assert published.wait(WAIT_TIMEOUT)
        request.join(WAIT_TIMEOUT)
        assert replies == [ACCEPTED], "START_JOB waited for the launcher"
        run = site.run
        assert site.executor.get_run_processes_keys() == ["job-1"]  # The next heartbeat lists the job.
        site.resource_manager.free_resources.assert_not_called()

        # A stop reaches the published runtime while the launcher is still busy.
        assert site.executor.stop_job("job-1", "aborted by server")
        wait_for(lambda: runtime.terminate_count == 1)
        assert not startup_over.is_set()

        startup_over.set()
        join_thread(run.monitor)
    assert site.executor.get_run_processes_keys() == []
    assert site.outcomes == [(EndOutcome.ABORTED, ClientEndReason.STOP_REQUESTED, True)]
    site.assert_allocation_freed_once()


def test_start_of_an_undeployed_job_is_an_error_reply_that_frees_the_allocation(site):
    site.app_dir.rmdir()

    reply = site.start_job()

    assert reply.startswith(ERROR_MSG_PREFIX)
    assert "Client app does not exist" in reply
    site.assert_allocation_freed_once()
    site.launcher.launch_job.assert_not_called()
    assert site.executor.get_run_processes_keys() == []


@pytest.mark.parametrize("launch", ["raises", "returns-no-handle"])
def test_launcher_error_before_creation_is_start_job_error(site, launch):
    """A launch that ends without a runtime fails the start: the request frees its allocation, nothing is reported."""
    launch_threads = []

    def launch_job(*_):
        launch_threads.append(threading.current_thread())
        if launch == "raises":
            raise RuntimeError("no job credential for site-1")
        return None

    site.launcher.launch_job.side_effect = launch_job

    reply = site.start_job()

    assert reply.startswith(ERROR_MSG_PREFIX)
    assert ("no job credential for site-1" if launch == "raises" else "returned no job handle") in reply
    site.assert_allocation_freed_once()
    assert len(launch_threads) == 1 and is_monitor_thread(launch_threads[0])
    join_thread(launch_threads[0])
    assert site.executor.get_run_processes_keys() == []
    assert site.outcomes == []
    assert site.events == []


def test_launcher_error_after_reply_window_is_reported(site):
    """A launcher that has no runtime yet when the reply is due gets an OK; its later failure is an outcome."""
    assert site.executor.launch_reply_wait == 10.0  # Half of the server's wait for the reply.
    site.executor.launch_reply_wait = 0.0
    fail = threading.Event()

    def launch_job(*_):
        fail.wait()
        raise RuntimeError("image pull failed")

    site.launcher.launch_job.side_effect = launch_job
    with ThreadGroup(fail):
        assert site.start_job() == ACCEPTED
        run = site.run
        assert site.executor.get_run_processes_keys() == ["job-1"]
        assert site.outcomes == []

        fail.set()
        join_thread(run.monitor)
    assert run.stop.text == "RuntimeError: image pull failed"
    assert site.outcomes == [(EndOutcome.EXECUTION_EXCEPTION, ClientEndReason.LAUNCH_FAILED, True)]
    assert site.events == [EventType.JOB_COMPLETED]
    assert site.executor.get_run_processes_keys() == []
    site.assert_allocation_freed_once()


@pytest.mark.parametrize("failure", ["after-publication", "after-reply-window"])
def test_start_job_failure_after_accept_frees_allocation_on_monitor(site, failure):
    """Once START_JOB is answered OK the run owns the allocation: its monitor frees it, and nobody else does."""
    freed_by = []
    site.resource_manager.free_resources.side_effect = lambda **_: freed_by.append(threading.current_thread())
    runtime = ControlledRuntime()
    fail = threading.Event()

    def launch_job(_meta, fl_ctx):
        if failure == "after-publication":
            publish_job_handle(runtime, fl_ctx)
        fail.wait()
        raise RuntimeError("startup failed")

    site.launcher.launch_job.side_effect = launch_job
    if failure == "after-reply-window":
        site.executor.launch_reply_wait = 0.0
    with ThreadGroup(fail, runtime.exited):
        assert site.start_job() == ACCEPTED
        run = site.run
        assert freed_by == []

        fail.set()
        join_thread(run.monitor)
    assert freed_by == [run.monitor]
    site.assert_allocation_freed_once()
    assert runtime.terminate_count == (1 if failure == "after-publication" else 0)
