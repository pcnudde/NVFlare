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

import threading
from contextlib import contextmanager
from unittest.mock import Mock, patch

from nvflare.apis.fl_constant import RunProcessKey
from nvflare.private.fed.client.client_executor import (
    _ABORT_REQUESTED_KEY,
    _RESTART_KEY,
    _RUN_STATE_KEY,
    JobExecutor,
    _JobRestart,
    _PendingJobHandle,
    _RunPhase,
    _RunState,
)
from tests.timing_utils import WAIT_TIMEOUT, join_thread

NO_HANDLE = object()

_start_thread = threading.Thread.start
_UNRESOLVED = {_RunPhase.CLEANUP_PENDING: "cleanup", _RunPhase.OBSERVATION_PENDING: "observation"}


class RunRecord:
    """What a JobExecutor holds for one run. It stays readable after the executor released the run."""

    def __init__(self, executor, job_id, process):
        self._executor = executor
        self._job_id = job_id
        self._process = process

    def __eq__(self, other):
        return isinstance(other, RunRecord) and other._process is self._process

    def __hash__(self):
        return id(self._process)

    @property
    def _state(self):
        return self._process[_RUN_STATE_KEY]

    @property
    def launch_id(self):
        """Identity of the current physical launch."""
        return self._process[_RESTART_KEY].launch_id

    @property
    def restart_attempts(self):
        """Replacement launches since the client job last reported ready."""
        return self._process[_RESTART_KEY].attempts

    @property
    def launcher(self):
        return self._process[_RESTART_KEY].launcher

    @property
    def held_handle(self):
        """The handle object the executor passes to its own stop steps."""
        return self._process[RunProcessKey.JOB_HANDLE]

    @property
    def handle(self):
        """The handle the launcher published; None while the launch has not published one."""
        return self.held_handle._job_handle

    @property
    def cancel(self):
        """The latest stop call on the handle; None when none was started."""
        return self.held_handle.cancel_call

    @property
    def stop_requested(self):
        return self._process.get(_ABORT_REQUESTED_KEY, False)

    @property
    def prior_attempt_incomplete(self):
        return self._state.prior_attempt_incomplete

    @property
    def admission(self):
        """(allocated resources, reservation token, resource manager) the run still owns."""
        return self._state.monitor_args[2:5]

    @property
    def monitor(self):
        """The thread that observes the run; None when none was started."""
        return self._state.monitor

    @property
    def handed_to_monitor(self):
        return self._state.handoff.is_set()

    @property
    def unresolved(self):
        """Why the executor retains the run: "cleanup" or "observation"; None when it does not."""
        return _UNRESOLVED.get(self._state.phase)

    @property
    def unresolved_since(self):
        """Monotonic time since which the executor retains the run; None when it does not."""
        return self._state.cleanup_since

    @property
    def released(self):
        return self._state.phase == _RunPhase.RELEASED

    def replace_wake(self, wake):
        """Substitute the event the monitor sleeps on between retries."""
        self._state.wake = wake

    def start_monitor(self):
        """Hand the run to a monitor thread."""
        self._state.handoff.set()
        self._executor._start_monitor(self._job_id, self._state)

    def run_monitor(self):
        """Enter the monitor on the calling thread with what the run was started or registered with."""
        return self._executor._wait_child_process_finish(*self._state.monitor_args)

    def join_threads(self):
        """Release the monitor from the start caller's decision; join it and the latest stop call."""
        self._state.handoff.set()
        cancel = self.cancel
        for thread in (self.monitor, cancel.thread if cancel else None):
            if thread is not None and thread.ident:
                join_thread(thread)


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
        handle: the handle the launcher published; None for a launch that has not published one; NO_HANDLE for
            a registration that holds no handle at all.
        status: the ClientStatus the client job last reported; None when nothing was recorded.
        stop_requested: a stop of the run was already requested.
        launch_id, launcher: launch identity and launcher of the run. A run registered with neither cannot be
            replaced and has no resource-statistics generation.
        workspace, fl_ctx, client, allocated_resource, token, resource_manager: what the run's monitor works
            with. Needed by RunRecord.start_monitor, RunRecord.run_monitor and roll_back_launch; run_monitor
            can also be given them directly.
    """
    process = {_RUN_STATE_KEY: _RunState()}
    if handle is not NO_HANDLE:
        held = _PendingJobHandle()
        if handle is not None:
            held.attach(handle)
        process[RunProcessKey.JOB_HANDLE] = held
    if status is not None:
        process[RunProcessKey.STATUS] = status
    if stop_requested:
        process[_ABORT_REQUESTED_KEY] = True
    if launch_id is not None or launcher is not None:
        restart = _JobRestart(launcher if launcher is not None else Mock(), {}, {})
        if launch_id is not None:
            restart.launch_id = launch_id
        process[_RESTART_KEY] = restart
    if workspace is not None:
        process[_RUN_STATE_KEY].monitor_args = (
            client,
            job_id,
            allocated_resource,
            token,
            resource_manager,
            workspace,
            fl_ctx,
        )
    with executor.lock:
        executor.run_processes[job_id] = process
    return RunRecord(executor, job_id, process)


def run_record(executor, job_id):
    """The record of a registered run; None when the executor holds no registration for the job."""
    process = executor.run_processes.get(job_id)
    return None if process is None else RunRecord(executor, job_id, process)


def is_registered(executor, job_id):
    return job_id in executor.run_processes


def registered_jobs(executor):
    """Jobs with a registration. get_run_processes_keys() also lists released runs that are still finalizing."""
    return list(executor.run_processes)


def unregister_run(executor, job_id):
    """Drop a registration behind the executor's back, as an operator reconciliation or an exited worker would."""
    with executor.lock:
        executor.run_processes.pop(job_id)


def reported_status(executor, job_id):
    """The ClientStatus the client job last reported; STOPPED for a job without a registration."""
    return executor.get_status(job_id)


def attach_handle(executor, job_id, handle):
    """Publish a launcher's handle to a registered run and apply a stop that was requested before publication."""
    saved_stop = executor.run_processes[job_id][RunProcessKey.JOB_HANDLE].attach(handle)
    if saved_stop is not None:
        executor.abort_app(job_id, heartbeat_cleanup=saved_stop)


def retain_cleanup(executor, job_id):
    """Put a registered run into the state the executor keeps while its cleanup is unconfirmed."""
    executor._retain_cleanup_owner(job_id)


@contextmanager
def on_retention(executor, before=None, after=None):
    """Call before(job_id) and after(job_id) around each decision of the executor to retain an unconfirmed run."""
    retain = executor._retain_cleanup_owner

    def retained(job_id, expected_owner=None, **kwargs):
        if before:
            before(job_id)
        retain(job_id, expected_owner, **kwargs)
        if after:
            after(job_id)

    with patch.object(executor, "_retain_cleanup_owner", side_effect=retained):
        yield


def roll_back_launch(executor, job_id):
    """Cancel and observe a registered run as the start caller does after a failed launch.

    Returns whether the runtime was confirmed gone within the executor's cleanup timeout.
    """
    return executor._cleanup_failed_launch(job_id, executor.run_processes[job_id][RunProcessKey.JOB_HANDLE])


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
    """Run the completion monitor of a job on the calling thread.

    Without a workspace the monitor works with what the run was started or registered with.
    """
    if workspace is None:
        return run_record(executor, job_id).run_monitor()
    return executor._wait_child_process_finish(
        client, job_id, allocated_resource, token, resource_manager, workspace, fl_ctx
    )


def monitor_until_unresolved(executor, job_id, **monitor_context):
    """Run the monitor on its own thread; return once it retains the run because completion is unconfirmed."""
    unresolved = threading.Event()
    with on_retention(executor, after=lambda _job_id: unresolved.set()):
        thread = threading.Thread(target=run_monitor, args=(executor, job_id), kwargs=monitor_context)
        thread.start()
        assert unresolved.wait(5)
    return thread


def is_monitor_thread(thread):
    """Whether a thread about to be started is a run's completion monitor."""
    return getattr(thread._target, "__name__", "") == "_wait_child_process_finish"


def _leave_monitor_to_the_test(thread):
    if is_monitor_thread(thread):
        executor = thread._target.__self__
        state = executor.run_processes[thread._args[1]][_RUN_STATE_KEY]
        if state.phase == _RunPhase.MONITORING:
            state.monitor = None
            return
    _start_thread(thread)


@contextmanager
def manual_monitor():
    """start_app launches and registers a run without starting its monitor thread; run_monitor enters it."""
    with patch.object(threading.Thread, "start", _leave_monitor_to_the_test):
        yield


@contextmanager
def owned_monitors(monkeypatch):
    """Own the monitors and stop calls of every JobExecutor created inside; release and join them at exit.

    Runtime gates remain the individual test's responsibility.
    """
    executors = []
    states = []
    original_start_monitor = JobExecutor._start_monitor
    original_init = JobExecutor.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.job_cleanup_poll_interval = 0.01
        executors.append(self)

    def start_monitor(self, job_id, state):
        if all(existing is not state for existing in states):
            states.append(state)
        return original_start_monitor(self, job_id, state)

    monkeypatch.setattr(JobExecutor, "__init__", init)
    monkeypatch.setattr(JobExecutor, "_start_monitor", start_monitor)
    try:
        yield
    finally:
        for executor in executors:
            with executor.lock:
                owners = list(executor.run_processes.values())
                executor.run_processes.clear()
            for owner in owners:
                state = owner.get(_RUN_STATE_KEY)
                if state and all(existing is not state for existing in states):
                    states.append(state)
                handle = owner.get(RunProcessKey.JOB_HANDLE)
                if isinstance(handle, _PendingJobHandle) and handle.cancel_call and handle.cancel_call.thread.ident:
                    join_thread(handle.cancel_call.thread)
        for state in states:
            state.phase = _RunPhase.RELEASED
            state.handoff.set()
            state.wake.set()
            if state.monitor and state.monitor.ident and state.monitor is not threading.current_thread():
                join_thread(state.monitor)


def stub_launches(executor, launch):
    """Replace the executor's launch step by launch(fl_ctx), which returns the handle of the new runtime.

    Returns the mock that records the launches.
    """

    def launch_job(_job_id, _restart, held_handle, fl_ctx):
        held_handle.attach(launch(fl_ctx))

    executor._launch_job = Mock(side_effect=launch_job)
    return executor._launch_job


class LaunchAttempt:
    """One launch through the executor's launch step for a job the executor holds no registration for."""

    def __init__(self, executor, job_id, launcher, meta, job_args):
        self._executor = executor
        self._job_id = job_id
        self._restart = _JobRestart(launcher, meta, job_args)
        self._held_handle = _PendingJobHandle()

    def launch(self, fl_ctx):
        self._executor._launch_job(self._job_id, self._restart, self._held_handle, fl_ctx)

    @property
    def handle(self):
        """The handle the launcher published; None when it published none."""
        return self._held_handle._job_handle


class ControlledCleanupDeadlines:
    """Expire caller waits only after the test observes its blocked backend boundary.

    Completion waits retain an independent real watchdog. Monitor waits and test
    readiness waits use their original events; only the product's caller budget
    is intercepted. No deadline depends on a worker being scheduled in 0.1s.
    """

    def __init__(self, monkeypatch, subject):
        self.timeout = 10.0
        self.cancel_pending = None
        self.observation_pending = None
        self.before_observation_result = None
        controller = self
        original_call = subject._CleanupCall
        original_state = subject._RunState

        class CleanupCall(original_call):
            def __init__(self, operation):
                super().__init__(operation)
                controller._watch(self.done, "cancel")

        class RunState(original_state):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                controller._watch(self.observation_done, "observation")

        monkeypatch.setattr(subject, "_CleanupCall", CleanupCall)
        monkeypatch.setattr(subject, "_RunState", RunState)

    def _watch(self, event, operation):
        original_wait = event.wait

        def wait(timeout=None):
            if timeout is None:
                result = original_wait(WAIT_TIMEOUT)
                assert result, f"unbounded {operation} wait exceeded the independent watchdog"
                return result
            if timeout != self.timeout:
                return original_wait(timeout)
            ready = getattr(self, operation + "_pending")
            if event.is_set():
                result = True
            elif ready is None:
                result = original_wait(WAIT_TIMEOUT)
                assert result, f"{operation} did not complete within the independent watchdog"
            else:
                assert ready.wait(WAIT_TIMEOUT), f"{operation} never reached its blocked boundary"
                result = event.is_set()
            if operation == "observation" and self.before_observation_result:
                self.before_observation_result()
            return result

        event.wait = wait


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
