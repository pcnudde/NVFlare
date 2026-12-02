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

"""Run-record helpers and controlled boundaries for JobExecutor tests.

A test registers, reads and drives a client run through these helpers. It states what the run holds (handle,
reported status, launch identity, monitor) and leaves the way JobExecutor stores it to this module.
"""

import json
import threading
import uuid
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import nvflare
from nvflare.apis.fl_constant import FLContextKey, JobConstants
from nvflare.apis.fl_context import FLContextManager
from nvflare.apis.job_launcher_spec import JobHandleSpec, JobProcessArgs, JobReturnCode
from nvflare.apis.workspace import Workspace
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, ReturnCode
from nvflare.fuel.f3.message import Message as CellMessage
from nvflare.private.defs import ClientEndReason, JobOutcomeMsgKey, JobStatusReplyKey
from nvflare.private.fed.client import client_executor as subject
from nvflare.private.fed.client.client_executor import CJReport, JobExecutor, _Execution, _Stop
from nvflare.private.fed.client.client_status import ClientStatus
from nvflare.private.fed.utils.end_cause import EndOutcome
from tests.timing_utils import WAIT_TIMEOUT, join_thread, wait_for

_start_thread = threading.Thread.start
_MONITOR_THREAD_PREFIX = "cj-monitor-"


class RunRecord:
    """What a JobExecutor holds for one run. It stays readable after the executor released the run."""

    def __init__(self, executor, run):
        self._executor = executor
        self._run = run

    def __eq__(self, other):
        return isinstance(other, RunRecord) and other._run is self._run

    def __hash__(self):
        return id(self._run)

    @property
    def launch_id(self):
        """Identity of the current physical launch."""
        return self._run.execution.launch_id

    @property
    def restart_attempts(self):
        """Replacement launches since the client job last reported ready."""
        return self._run.restart_attempts

    @property
    def launcher(self):
        return self._run.launcher

    @property
    def handle(self):
        """The handle the launcher published; None while the launch has not published one."""
        return self._run.execution.handle

    @property
    def cancel(self):
        """The latest terminate call on the handle; None when none was started or a retry is due."""
        return self._run.execution.cancel

    @property
    def observation(self):
        """The latest wait call on the handle; None when none was started or a retry is due."""
        return self._run.execution.observe

    @property
    def stop(self):
        """The recorded stop (text, reason, kill_at); None when no stop was requested."""
        return self._run.stop

    @property
    def stop_requested(self):
        return self._run.stop is not None

    @property
    def checked_in(self):
        return self._run.execution.checked_in

    @property
    def report(self):
        """(outcome, reason, detail) the client job reported for the end of its run; None when it did not report."""
        report = self._run.execution.report
        return None if report is None else (report.outcome, report.reason, report.detail)

    @property
    def report_at(self):
        """Monotonic time at which the client job reported its end; None when it did not report."""
        execution = self._run.execution
        return execution.report_at if execution.report is not None else None

    @property
    def early_outcome_sent(self):
        """The server answered the outcome message that the executor sends while the client job still exists."""
        return self._run.execution.early_sent

    @property
    def prior_attempt_incomplete(self):
        return self._run.prior_attempt_incomplete

    @property
    def admission(self):
        """(allocated resources, reservation token, resource manager) the run still owns."""
        return self._run.allocated_resource, self._run.token, self._run.resource_manager

    @property
    def monitor(self):
        """The thread that observes the run; None when none was started."""
        return self._run.monitor

    @property
    def unresolved(self):
        """Why the executor retains the run: "cleanup" or "observation"; None when it does not."""
        if self._run.unresolved_since is None:
            return None
        return "cleanup" if self._run.stop is not None else "observation"

    @property
    def unresolved_since(self):
        """Monotonic time since which the executor retains the run; None when it does not."""
        return self._run.unresolved_since

    @property
    def released(self):
        return self._executor.runs.get(self._run.job_id) is not self._run

    @property
    def sleeps(self):
        """The timeout of every sleep the monitor entered so far; None for a sleep that only an event ends.

        The sleep record, wait_until_sleeping_for and wait_until_idle need a run created inside owned_monitors.
        """
        return self._run.wake.timeouts

    def wake_monitor(self):
        """Make the monitor look at the run again, as it does when a deadline passes."""
        self._run.wake.set()

    def wait_until_sleeping_for(self, timeout):
        """Return once the monitor has handled every event so far and sleeps with the given timeout."""

        def resting():
            wake = self._run.wake
            if not wake.idle or not wake.timeouts:
                return False
            current = wake.timeouts[-1]
            return current is timeout if timeout is None or current is None else abs(current - timeout) < 1e-6

        wait_for(resting, message=f"the monitor did not go to sleep for {timeout}; its sleeps: {self.sleeps[-5:]}")

    def wait_until_idle(self):
        """Return once the monitor has handled every event so far and sleeps. Returns the timeout of that sleep."""
        wait_for(lambda: self._run.wake.idle, message="the monitor did not come to rest")
        return self._run.wake.timeouts[-1]

    def launch(self):
        """Make the launch a monitor starts with, on the calling thread. A monitor entered later supervises it."""
        return self._executor._launch(self._run, self._run.execution)

    def start_monitor(self):
        """Hand a registered run to a monitor thread."""
        _supervise_existing_runtime(self._executor, self._run)
        self._run.monitor = threading.Thread(
            target=self._executor._monitor,
            args=(self._run,),
            name=f"{_MONITOR_THREAD_PREFIX}{self._run.job_id}",
            daemon=True,
        )
        self._run.monitor.start()
        return self._run.monitor

    def run_monitor(self):
        """Enter the monitor on the calling thread with what the run was started or registered with."""
        _supervise_existing_runtime(self._executor, self._run)
        return self._executor._monitor(self._run)

    def join_threads(self):
        """Join the monitor and the latest launcher calls of the run."""
        execution = self._run.execution
        for thread in (self.monitor, *(call.thread for call in (execution.observe, execution.cancel) if call)):
            if thread is not None and thread.ident:
                join_thread(thread)


def _supervise_existing_runtime(executor, run):
    """Let a monitor that is about to be entered take the runtime the run already holds as its first launch.

    A monitor launches before it supervises. A run that was registered with a handle, or whose launch the
    test made itself, is supervised from there; a run without a runtime is launched by the monitor.
    """
    launched = run.execution
    if launched.handle is None:
        return
    launch = executor._launch

    def launch_unless_launched(launching_run, execution):
        return True if execution is launched else launch(launching_run, execution)

    executor._launch = launch_unless_launched


def register_run(
    executor,
    job_id,
    handle=None,
    *,
    status=None,
    stop_requested=False,
    launch_id=None,
    launcher=None,
    client=None,
    allocated_resource=None,
    token=None,
    resource_manager=None,
    workspace=None,
    fl_ctx=None,
):
    """Register a run with the executor without launching anything.

    Args:
        handle: the handle the launcher published; None for a launch that has not published one.
        status: the ClientStatus the client job last reported; None when it reported nothing. A client job
            that reported STOPPED said that the server ended its run.
        stop_requested: the server already asked for the run to stop.
        launch_id, launcher: launch identity and launcher of the run.
        workspace, fl_ctx, client, allocated_resource, token, resource_manager: what the run's monitor works
            with. Needed by RunRecord.start_monitor and RunRecord.run_monitor; run_monitor can also be given
            them directly.

    The run is one whose START_JOB was answered. A monitor that is entered for it supervises the given handle.
    """
    execution = _Execution(launch_id or uuid.uuid4().hex, handle=handle)
    if status in (ClientStatus.STARTED, ClientStatus.READY, ClientStatus.STOPPED):
        execution.checked_in = True
    if status == ClientStatus.STOPPED:
        execution.report = CJReport(EndOutcome.COMPLETED, ClientEndReason.RUN_ENDED, "")
        execution.report_at = subject.time.monotonic()
    run = subject._Run(
        job_id=job_id,
        launcher=launcher if launcher is not None else Mock(),
        meta={},
        args={
            JobProcessArgs.OPTIONS: ("--set", ""),
            JobProcessArgs.AUTH_TOKEN: ("-t", ""),
            JobProcessArgs.TOKEN_SIGNATURE: ("-ts", ""),
            JobProcessArgs.SSID: ("-d", ""),
        },
        client=client if client is not None else executor.client,
        allocated_resource=allocated_resource,
        token=token,
        resource_manager=resource_manager,
        workspace=workspace,
        fl_ctx=fl_ctx if fl_ctx is not None else MagicMock(),
        execution=execution,
        replied=True,
    )
    with executor.lock:
        if stop_requested:
            now = subject.time.monotonic()
            run.stop = _Stop("stop requested", ClientEndReason.STOP_REQUESTED, executor._kill_time(execution, now))
        executor.runs[job_id] = run
    return RunRecord(executor, run)


def run_record(executor, job_id):
    """The record of a registered run; None when the executor holds no registration for the job."""
    run = executor.runs.get(job_id)
    return None if run is None else RunRecord(executor, run)


def is_registered(executor, job_id):
    return job_id in executor.runs


def registered_jobs(executor):
    """Jobs with a registration. get_run_processes_keys() also lists released runs that are still finalizing."""
    return list(executor.runs)


def unregister_run(executor, job_id):
    """Drop a registration behind the executor's back, as an operator reconciliation would."""
    with executor.lock:
        executor.runs.pop(job_id)


def notify_status(executor, job_id, status, launch_id=None, version=nvflare.__version__, body=None):
    """Deliver a status notification of the client job to the executor. Returns the executor's answer (ack, detail).

    Args:
        launch_id: the launch the notifying client job was started with; None for the current launch of the run.
        body: for ClientStatus.STOPPED the cause that ended the run; None for a run that the server ended.
    """
    if launch_id is None:
        run = executor.runs.get(job_id)
        launch_id = run.execution.launch_id if run is not None else ""
    if body is None:
        body = end_report() if status == ClientStatus.STOPPED else {}
    answer = executor.notify_job_status(job_id, status, launch_id, version, body)
    return answer[JobStatusReplyKey.ACK], answer[JobStatusReplyKey.DETAIL]


def end_report(outcome=EndOutcome.COMPLETED, reason=ClientEndReason.RUN_ENDED, detail=""):
    """The body of the terminal report of a client job: by default that of a run the server ended."""
    return {"outcome": outcome, "reason": reason, "detail": detail, "time": 0.0}


def report_end(executor, job_id, outcome=EndOutcome.COMPLETED, reason=ClientEndReason.RUN_ENDED, detail=""):
    """Deliver the terminal report of the current client job of a run. Returns the executor's answer (ack, detail)."""
    return notify_status(executor, job_id, ClientStatus.STOPPED, body=end_report(outcome, reason, detail))


def server_reply(return_code=ReturnCode.OK, resource_report_status=None):
    """The server's reply to an outcome message."""
    payload = None
    if return_code == ReturnCode.OK:
        payload = {JobOutcomeMsgKey.RESOURCE_REPORT_STATUS: resource_report_status or "not_provided"}
    reply = CellMessage(payload=payload)
    reply.set_header(MessageHeaderKey.RETURN_CODE, return_code)
    return reply


def outcome_messages(client):
    """The payload of every outcome message the executor sent to the server so far, in order."""
    return [call.kwargs["request"].payload for call in client.send_request_before_shutdown.call_args_list]


def reported_status(executor, job_id):
    """The ClientStatus the client job last reported; STOPPED for a job without a registration."""
    with executor.lock:
        run = executor.runs.get(job_id)
        return ClientStatus.STOPPED if run is None else executor._status(run.execution)


def attach_handle(executor, job_id, handle):
    """Publish a launcher's handle to a registered run, as the launch step does for the launcher."""
    run = executor.runs[job_id]
    executor._attach(run, run.execution, handle)


def retain_unresolved(executor, job_id, operation="cleanup"):
    """Put a registered run into the state the executor keeps while its backend confirmed nothing.

    Args:
        operation: "cleanup" for a stopped run whose kill is unconfirmed; "observation" for a run nobody
            stopped whose completion cannot be observed.
    """
    run = executor.runs[job_id]
    if operation == "cleanup":
        with executor.lock:
            if run.stop is None:
                run.stop = _Stop("stop requested", ClientEndReason.STOP_REQUESTED, subject.time.monotonic())
    executor._mark_unresolved(run)


@contextmanager
def on_retention(executor, before=None, after=None):
    """Call before(job_id) and after(job_id) around each decision of the executor to retain an unconfirmed run."""
    mark = executor._mark_unresolved

    def marked(run):
        first = run.unresolved_since is None
        if first and before:
            before(run.job_id)
        mark(run)
        if first and after:
            after(run.job_id)

    with patch.object(executor, "_mark_unresolved", side_effect=marked):
        yield


def run_monitor(
    executor,
    job_id,
    *,
    client=None,
    allocated_resource=None,
    token=None,
    resource_manager=None,
    workspace=None,
    fl_ctx=None,
):
    """Run the monitor of a registered job on the calling thread, until it has released the run.

    A run that holds no runtime yet is launched first. Without a workspace the monitor works with what the
    run was started or registered with.
    """
    run = executor.runs[job_id]
    if workspace is not None:
        run.client = client
        run.allocated_resource = allocated_resource
        run.token = token
        run.resource_manager = resource_manager
        run.workspace = workspace
        run.fl_ctx = fl_ctx
    _supervise_existing_runtime(executor, run)
    return executor._monitor(run)


def monitor_until_unresolved(executor, job_id, **monitor_context):
    """Run the monitor on its own thread; return once it retains the run because completion is unconfirmed."""
    unresolved = threading.Event()
    with on_retention(executor, after=lambda _job_id: unresolved.set()):
        thread = threading.Thread(
            target=run_monitor,
            args=(executor, job_id),
            kwargs=monitor_context,
            name=f"{_MONITOR_THREAD_PREFIX}{job_id}",
            daemon=True,
        )
        executor.runs[job_id].monitor = thread
        thread.start()
        assert unresolved.wait(WAIT_TIMEOUT)
    return thread


def is_monitor_thread(thread):
    """Whether a thread about to be started is a run's monitor."""
    return thread.name.startswith(_MONITOR_THREAD_PREFIX)


def _leave_monitor_to_the_test(thread):
    if not is_monitor_thread(thread):
        _start_thread(thread)


@contextmanager
def manual_monitor():
    """start_app registers a run and answers at once, without starting the monitor thread of the run.

    Nothing is launched until the test enters the monitor: RunRecord.launch makes the first launch on the
    calling thread, run_monitor runs the whole monitor there.
    """

    class UnmonitoredRun(subject._Run):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.accepted.set()  # No monitor launches while start_app waits for its answer.

    with (
        patch.object(subject, "_Run", UnmonitoredRun),
        patch.object(threading.Thread, "start", _leave_monitor_to_the_test),
    ):
        yield


@contextmanager
def held_start_reply():
    """Keep start_app from looking at the launch of a run it started until the test lets it.

    Yields the event that lets every held start_app go on. start_app blocks meanwhile: call it on a thread
    the test owns.
    """
    go_on = threading.Event()

    class HeldAcceptance(threading.Event):
        def wait(self, timeout=None):
            go_on.wait()
            return super().wait(timeout)

    class RunWithHeldReply(subject._Run):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.accepted = HeldAcceptance()

    with patch.object(subject, "_Run", RunWithHeldReply):
        try:
            yield go_on
        finally:
            go_on.set()


class _MonitorAbandoned(BaseException):
    """Ends a monitor whose test is over; it is not an error of the run."""


class MonitorWake(threading.Event):
    """The event a run's monitor sleeps on, with a record of its sleeps.

    timeouts lists the timeout of every sleep the monitor entered: None for a sleep that only an event ends.
    """

    def __init__(self, abandoned):
        super().__init__()
        self._abandoned = abandoned
        self._sleeping = False
        self.timeouts = []

    def wait(self, timeout=None):
        if self._abandoned.is_set():
            raise _MonitorAbandoned()
        self.timeouts.append(timeout)
        self._sleeping = True
        try:
            result = super().wait(timeout)
        finally:
            self._sleeping = False
        if self._abandoned.is_set():
            raise _MonitorAbandoned()
        return result

    @property
    def idle(self):
        """The monitor has handled every event so far and sleeps."""
        return self._sleeping and not self.is_set()


@contextmanager
def owned_monitors(monkeypatch):
    """Own the monitors and launcher calls of every JobExecutor created inside; end and join them at exit.

    Runtime gates remain the individual test's responsibility: a launcher call a test left blocked fails the
    join.
    """
    abandoned = threading.Event()
    runs = []
    calls = []
    monitor = JobExecutor._monitor

    class OwnedRun(subject._Run):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.wake = MonitorWake(abandoned)
            runs.append(self)

    class OwnedCall(subject._Call):
        def __init__(self, *args, **kwargs):
            calls.append(self)
            super().__init__(*args, **kwargs)

    def owned_monitor(self, run):
        try:
            monitor(self, run)
        except _MonitorAbandoned:
            pass

    monkeypatch.setattr(subject, "_Run", OwnedRun)
    monkeypatch.setattr(subject, "_Call", OwnedCall)
    monkeypatch.setattr(JobExecutor, "_monitor", owned_monitor)
    try:
        yield
    finally:
        abandoned.set()
        for run in runs:
            run.wake.set()
        threads = [call.thread for call in calls] + [run.monitor for run in runs if run.monitor is not None]
        for thread in threads:
            if thread.ident and thread is not threading.current_thread():
                join_thread(thread)


def stub_launches(executor, launch):
    """Replace the executor's launch step by launch(fl_ctx), which returns the handle of the new runtime.

    Call it before a monitor is entered. Returns the mock that records the launches.
    """

    def launch_step(run, execution):
        executor._attach(run, execution, launch(run.fl_ctx))
        return True

    executor._launch = Mock(side_effect=launch_step)
    return executor._launch


class LaunchAttempt:
    """One launch through the executor's launch step for a job the executor holds no registration for."""

    def __init__(self, executor, job_id, launcher, meta, job_args):
        self._executor = executor
        self._run = subject._Run(
            job_id=job_id,
            launcher=launcher,
            meta=meta,
            args=job_args,
            client=executor.client,
            allocated_resource=None,
            token=None,
            resource_manager=None,
            workspace=None,
            fl_ctx=None,
            execution=_Execution(uuid.uuid4().hex),
        )

    def launch(self, fl_ctx):
        """Launch; raise the launcher's error text when the launch failed, with or without a runtime."""
        self._run.fl_ctx = fl_ctx
        self._executor._launch(self._run, self._run.execution)
        error = self._run.launch_error or (self._run.stop.text if self._run.stop else None)
        if error is not None:
            raise RuntimeError(error)

    @property
    def handle(self):
        """The handle the launcher published; None when it published none."""
        return self._run.execution.handle

    def join_threads(self):
        """Join the kill that the executor starts for a runtime whose launch failed."""
        cancel = self._run.execution.cancel
        if cancel is not None and cancel.thread.ident:
            join_thread(cancel.thread)


def write_deployed_meta(tmp_path, job_id, deployed_meta):
    """Lay out a site workspace under tmp_path that holds the deployed meta of one job."""
    (tmp_path / "startup").mkdir()
    (tmp_path / "local").mkdir()
    workspace = Workspace(str(tmp_path), site_name="site-1")
    (tmp_path / job_id).mkdir()
    with open(workspace.get_job_meta_path(job_id), "w") as f:
        json.dump(deployed_meta, f)
    return workspace


def make_start_app_inputs(tmp_path, job_id="job-1"):
    """What JobExecutor.start_app needs for a deployed job: (job meta, workspace, client, FLContext)."""
    job_meta = {JobConstants.JOB_ID: job_id}
    workspace = write_deployed_meta(tmp_path, job_id, job_meta)
    client = MagicMock()
    client.client_name = "site-1"
    client.cell.get_internal_listener_url.return_value = "tcp://parent:8002"
    client.cell.get_internal_listener_params.return_value = {}
    manager = FLContextManager(
        engine=MagicMock(),
        identity_name="site-1",
        job_id=job_id,
        private_stickers={
            FLContextKey.ARGS: SimpleNamespace(set=["parent-only=True"]),
            FLContextKey.WORKSPACE_OBJECT: workspace,
            FLContextKey.SERVER_CONFIG: [{"service": {"scheme": "grpc", "target": "parent:8002"}}],
        },
        public_stickers={},
    )
    fl_ctx = manager.new_context()
    fl_ctx.get_prop(FLContextKey.ARGS)  # Exercise a cached sticky parent value.
    return job_meta, workspace, client, fl_ctx


class ControlledProcessAdapter:
    def __init__(self, on_terminate, on_wait=None):
        self.on_terminate = on_terminate
        self.on_wait = on_wait
        self.exited = threading.Event()
        self.wait_entered = threading.Event()
        self.release_wait = threading.Event()
        self.release_wait.set()
        self.terminate_count = 0
        self.wait_count = 0
        self.lock = threading.Lock()

    def terminate(self):
        with self.lock:
            self.terminate_count += 1
            attempt = self.terminate_count
        self.on_terminate(self, attempt)

    def wait(self):
        with self.lock:
            self.wait_count += 1
            attempt = self.wait_count
        self.wait_entered.set()
        if self.on_wait:
            self.on_wait(self, attempt)
        self.exited.wait()
        self.release_wait.wait()

    def poll(self):
        return 9 if self.exited.is_set() else None


class ControlledRuntime(JobHandleSpec):
    """A client job runtime that runs until the test, or a terminate call, ends it.

    Args:
        on_terminate: called as on_terminate(runtime, attempt) for every terminate call instead of ending
            the runtime, for a terminate that blocks, fails or has no effect.
        can_restart: what the launcher answers when asked whether the runtime is gone for good.
    """

    def __init__(self, on_terminate=None, can_restart=False):
        self._on_terminate = on_terminate
        self._can_restart = can_restart
        self._code = JobReturnCode.UNKNOWN
        self._lock = threading.Lock()
        self.exited = threading.Event()
        self.wait_entered = threading.Event()
        self.terminate_count = 0
        self.wait_count = 0

    def exit(self, code=JobReturnCode.ABORTED):
        with self._lock:
            if not self.exited.is_set():
                self._code = code
                self.exited.set()

    def terminate(self):
        with self._lock:
            self.terminate_count += 1
            attempt = self.terminate_count
        if self._on_terminate is None:
            self.exit()
        else:
            self._on_terminate(self, attempt)

    def poll(self):
        return self._code

    def wait(self):
        with self._lock:
            self.wait_count += 1
        self.wait_entered.set()
        self.exited.wait()

    def can_restart(self):
        return self._can_restart
