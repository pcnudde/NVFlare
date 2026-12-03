# Automatic client-job recovery

The client parent is the client process of a site: it starts and supervises the
client job processes of that site. It automatically replaces a failed client job
using the same job ID, launcher, metadata, resource reservation, and persistent
job workspace. The replacement uses normal `GET_TASK` delivery: the server
resends an outstanding assignment with its existing task and attempt IDs. User
code restores its own checkpoint.

Implemented for eligible resident (`execution_lifetime="job"`) Process, Docker
and Slurm client jobs, and for Kubernetes client jobs in job or task lifetime.
Kubernetes requires the persistent jobs PVC profile and confirmed shutdown of the
client job and its workers. See the
[Kubernetes persistence and resume contract](../user_guide/admin_guide/deployment/kubernetes_task_launcher.rst#persistent-files-and-cj-resume).
Local Process/Docker task execution is deferred; the
[retired Process task-mode eligibility gap](#process-task-mode-recovery-gap) is described below.
The client parent and the server must remain running.
Hierarchical federation recovery is outside this feature's scope. Client jobs of
intermediate sites retain their existing failure behavior because replacement
cannot restore their in-memory child-result receipts; automatic recovery is
limited to the client jobs of leaf sites.
The job's client registration must also remain valid: a client parent that
registers again gets a new token that the existing server job does not adopt.
Migrating that registration is outside this client-only recovery feature.

## Recovery setting

`max_cj_restart_failures` is configured on the client parent, with default `3`.
Set `NVFLARE_MAX_CJ_RESTART_FAILURES` in the client parent's environment before
startup, or add `max_cj_restart_failures=<value>` to the `--set` arguments of the
client parent's Python launch command. `--set` takes precedence over the
environment variable. `0` disables recovery. No application opt-in is required.

The limit counts consecutive attempts to get a replacement initialized. There is
no lifetime restart limit. The client parent increments the counter when it
launches a replacement and resets it when that client job completes runner
initialization and reports READY. The original failure does not consume an
attempt. Three replacement startups that fail consecutively end recovery; a
successful replacement restores the full budget. A two-day task can therefore
span twelve or more four-hour allocations without exhausting the budget, provided
its checkpoint and server assignment remain valid.

This measures initialization success, not training progress. A client job that
repeatedly initializes successfully and then crashes can continue restarting.
Application checkpoint compatibility and progress remain the application's
responsibility.

## Allocation wall-time and task lifetime

In Kubernetes task mode, a confirmed worker crash or scheduler timeout ends the
client job without closing the server assignment: the client job reports
`task_interrupted` to its client parent. The client parent waits for the client
job and its workers to stop, then uses the same restart policy. A valid committed
result takes precedence; application errors, rejected submissions and
cancellation do not trigger recovery.

Kubernetes supports this path with the persistent jobs PVC. Slurm
([task adapter](https://github.com/NVIDIA/NVFlare/pull/5513)) uses the shared
workspace: a worker allocation settling as TIMEOUT, PREEMPTED, OUT_OF_MEMORY,
NODE_FAIL, BOOT_FAIL or a signal-killed FAILED ends the client job, and the client
parent replaces it after all workers settle. No signal precedes the wall-time
limit, so work since the last checkpoint repeats. Local Process/Docker task mode
is deferred because its restart gates do not establish worker settlement; see the
[eligibility gap](#process-task-mode-recovery-gap) below.

### Wall-limit and owner-loss timeline

| Event | Recovery behavior |
| --- | --- |
| Kubernetes worker allocation expires | After confirmed worker settlement, the client job exits and the client parent replaces it using the existing recovery policy. Application code restores its partial checkpoint. |
| Kubernetes client job dies while a worker may still exist | The client parent retains cleanup ownership and replaces the client job only after both executions have stopped. |
| Result reply is lost while the client job remains alive | The client job retransmits its saved result without launching another worker. |
| The client parent dies | Ownership adoption is unsupported; persistent files alone do not authorize replacement. A client job that sees its parent process gone, or that a restarted client parent answers `not_tracked`, ends its run. |

Replacement client jobs derive fresh physical worker IDs while normal server
delivery preserves an outstanding assignment's IDs. Existing assignment deadlines
still apply; recovery does not extend them.

### Native task-resume follow-up requirements

Partial-progress checkpoints remain application-owned. Applications must publish
complete, compatible state that survives abrupt termination; the framework's
completion-bound checkpoint handoff does not periodically save unfinished work.
Slurm task-adapter integration, GPU recovery and Lustre qualification remain
separate work. Adoption of running client jobs by a restarted client parent
remains outside this feature.

## Implementation

`JobExecutor` (`nvflare/private/fed/client/client_executor.py`) keeps one
registration for each job, from the start request of the server until the run is
released. The registration holds the launcher, the launch specification, the
admission allocation with its token and resource manager, and the current
execution: one physical client job with its launch ID, its job handle, whether it
has checked in, and its terminal report. A replacement swaps in a new execution.
The registration stays, so the heartbeats of the client parent continue listing
the job.

One daemon thread per run, `cj-monitor-<job id>`, is the only thread that
launches, supervises, replaces and releases the run. It calls
`JobLauncherSpec.launch_job()` itself. `JobHandleSpec.wait()` and
`JobHandleSpec.terminate()` run on helper threads of their own
(`cj-wait-<job id>`, `cj-terminate-<job id>`), so a backend call that hangs blocks
neither the monitor nor the threads that serve the server. A thread that handles
a stop request or a heartbeat answer records what was asked, wakes the monitor
and returns. Only the handler of the start request waits, for at most 10
seconds.

```mermaid
stateDiagram-v2
    [*] --> Launch: start request registers the run
    Launch --> Supervise: the launcher published or returned a handle
    Launch --> [*]: no runtime, start request still waits (error reply)
    Launch --> Release: no runtime, start request already answered
    Supervise --> Launch: exit confirmed, replacement allowed
    Supervise --> Release: exit confirmed, no replacement
    Release --> [*]: final outcome message answered or given up
```

### Launch

- Every launch reuses the launch specification of the start request with the
  current registration token, token signature and session ID of the client
  parent. The per-job certificate stays until the run is released; application
  files and checkpoints are preserved without redeployment.
- Every launch gets a new launch ID. The client parent appends
  `cj_launch_id=<id>` to the `--set` options of the job command, in both option
  representations (`FLContextKey.JOB_PROCESS_ARGS` and `FLContextKey.ARGS`), so
  Process, Docker, Kubernetes and Slurm launchers carry it. A custom launcher
  must pass these options to the client job unchanged.
- The client parent sets `FLContextKey.JOB_HANDLE_CALLBACK` for the duration of
  the `launch_job()` call. A launcher that waits for its runtime gives the handle
  to `publish_job_handle()` before it waits. The handle that `launch_job()`
  returns must be the one that was published; a different handle fails the
  launch.
- A replacement launch carries the handle of the execution that it replaces in
  `FLContextKey.JOB_RESTART_HANDLE`.
- The process launcher starts the client job with the environment that the
  client parent had when it handled the start request
  (`get_job_parent_environment(fl_ctx)`), also for a replacement.
- After a launch that returned a handle, the monitor fires
  `EventType.AFTER_JOB_LAUNCH`.

### Start request

The handler of the start request (`train.start_job`) registers the run, starts
the monitor and waits until the first launch is accepted: the launcher published
a handle or returned one. It waits at most 10 seconds
(`JobExecutor.launch_reply_wait`) and then answers OK without a handle.

| First launch | Start reply | What follows |
| --- | --- | --- |
| A handle is published or returned | OK | The monitor supervises the client job. |
| The launcher is still busy without a handle after 10 seconds | OK | A failure of that launch is the outcome of the run (`launch_failed`). |
| The launch ends without a runtime while the handler waits: `launch_job()` raised or returned no handle before any handle was published, or the run was stopped before the launch | Error; its text has `job <job id>: launch failed: <text>` | The registration is removed and the handler frees the allocation. No outcome message is sent. |
| The launch fails after a handle was published: `launch_job()` raised, or returned no handle or another handle | OK | The client parent stops the run with the reason `launch_failed` and calls `terminate()` at once. The runtime is observed until it is gone; then the run is released and reported. |

The error reply is given only when the handler has not answered yet and no
launch of the run was accepted before (`not run.replied and not
run.accepted.is_set()`, decided under the executor lock against the handler that
stops waiting). A replacement launch that ends without a runtime is therefore
never a start error: the run is released and reported `launch_failed`, or
`stop_requested` when the server had stopped it. The server applies the
`min_sites` and required-sites policy of the job to a site that answers the start
request with an error or not at all, and to a site that reports `launch_failed`
later.

A repeated start request for a registered job is refused (`client app for job
'<job id>' is still registered`) and frees only its own allocation.

### Status notifications and the terminal report

The client job tells its client parent its status on `train.notify_job_status`.
Every notification carries the job ID, the launch ID and the NVFlare version of
the client job.

| Status | Sent | Effect in the client parent |
| --- | --- | --- |
| STARTED | After the command agent is started, before runner initialization | The execution is checked in: it can be told to stop. |
| READY | After `ClientRunner.init_run` | The restart counter is reset. `check_status` keeps showing the job as started. |
| STOPPED | When the task loop is left, before any `END_RUN` handler; again before the results are archived and uploaded when the first one was not acknowledged. A client job whose run was not started sends it at that second point only. | The terminal report: how the run ended (`outcome`, `reason`, `detail`). It is kept once per execution; a repeated report gets the same answer. |

The client parent answers with an acknowledgment and a detail text:

| Answer | Meaning | What the client job does |
| --- | --- | --- |
| `accepted` | The notification is taken; also the answer to a repeated one. | Goes on. |
| `not_tracked` | No run of this job is registered, or the launch ID is not the one of the current execution (an earlier execution, or a client job started without its launch ID). | Records the end cause `not_tracked`, stops its run and sends no terminal report. Its end sequence is bounded: the process exits 10 seconds later (`ORPHAN_END_GRACE`) with exit code 101 when it has not ended by then. |
| `rejected` | The version of the client job does not match (see below), or the status is unknown. | Records the end cause `config_error`, stops its run and sends no terminal report. |

- **Version.** The leading `major.minor` of the version of the client job must
  equal that of the client parent; versions without such a lead must be equal. A
  client job of another version, or one that states none, is answered
  `rejected`. The client parent stops the run with the reason `version_mismatch`
  and calls `terminate()` at once.
- **Retries.** A notification that got no answer is sent again 0.5 seconds
  later, until the client parent answers it or `notify_cp_retry_timeout`
  (default 15 seconds) is over; each request waits `notify_cp_msg_timeout`
  (default 5 seconds) for its answer. The client job
  reads both values after it loaded the job configuration, so the report of a
  failure before that uses the defaults. A STARTED or READY retry is dropped once
  the run is being stopped: the terminal report follows. A retry of the terminal
  report is dropped when the client parent process is gone. A reply that is an
  error reply, or that has no known acknowledgment, ends the retries of that
  call.
- **Terminal report.** The report sent when the task loop is left is one
  attempt, so the `END_RUN` handlers are not held up. If it was not
  acknowledged, the report is sent again, with retries, before the client job
  archives and uploads its results. A client job that exits with code 0 and
  whose terminal report never reached the client parent has not ended normally:
  the run is reported `crashed` and is not replaced.
- **Reconnection.** When the connection to the client parent is established
  again, the client job repeats its last STARTED or READY. A client parent that
  was restarted meanwhile answers `not_tracked`.
- **Parent process.** The client job watches the pid of the process that started
  it, once a second. When that process is gone, the client job records the end
  cause `parent_lost` and stops its run, with the same 10 second bound on its
  end sequence. A client job whose parent pid is 0 (the parent is outside its pid
  namespace, as for the first process of a container) watches nothing; it relies
  on the reconnection rule.

The 10 second bound is set by `nvflare/private/fed/app/client/worker_process.py`.
A `ClientAppRunner` that is created without an exit callback, as in the
simulator, has no such bound.

### Stop

`JobExecutor.stop_job(job_id, reason)` is the only stop entry. The server reaches
it in two ways: `train.abort`, sent for an `abort_job` and for every other end of
a job that did not complete, and the `ABORT_JOBS` header of a heartbeat answer,
which names every job that the site lists and that the server does not want it
to run. `abort_job` is answered by the server in every phase of a job and its
cause is stored with the job; a site that missed the `train.abort` message is
told with its next heartbeat.

`stop_job` records the stop, tells a client job that has checked in and has not
reported (`abort` on the job cell, with the reason) and returns at once; its
reply does not mean that the client job is gone. The first reason of a run is
kept: a later request does not replace it. A repeated request tells the client
job again. It also makes a `terminate()` call that ended without ending the
runtime, and a `wait()` call that failed, run again at once.

The monitor calls `terminate()` when the kill time of the stop is reached:

| State of the client job when the stop is recorded | Kill time |
| --- | --- |
| Not checked in (no STARTED yet) | At once: there is nobody to tell. |
| Checked in, no terminal report | 10 seconds after the stop (`JobExecutor.stop_grace`). |
| Terminal report received | The later of 10 seconds after the stop and `client_job_end_timeout` (default 300 seconds) after the report, so that its `END_RUN` handlers and its log and result upload can finish. |
| The client parent itself stops the run (`launch_failed`, `version_mismatch`) | At once. |

`terminate()` is never called for a client job whose exit is already confirmed.
A stop always ends recovery: a stopped run is not replaced, and a stop that
arrives before a replacement is launched cancels that launch.

## Confirmed failures only

A client job that ended is replaced only when all of the following hold:

1. The site is a leaf site and `max_cj_restart_failures` is not `0`.
2. No stop is recorded for the run.
3. The end is one that a replacement can continue. What the client job reported
   decides: the reasons `boot_failed` (a failure before the run was started that
   is neither a configuration error nor an unauthorized component) and
   `task_interrupted` (the execution of a task was lost) can be continued; any
   other report, also a completed or aborted run, a fatal system error, an unsafe
   job or a configuration error, cannot. The exit code counts only when the
   client job reported nothing: `1`, `101` and `104` can be continued.
4. Fewer than `max_cj_restart_failures` consecutive replacements failed to reach
   READY.
5. `JobHandleSpec.can_restart()` of the ended execution returns `True`.

`JobHandleSpec.can_restart()` supplies termination evidence; unsupported launchers
return false.

| Backend | Required evidence |
| --- | --- |
| Process | The launcher-owned client job has exited, its process group is absent, and no external-trainer launch bootstrap remains. |
| Docker | Container wait/inspection confirms exit, rather than merely losing its record. |
| Slurm | Accounting reports COMPLETED, FAILED, TIMEOUT, OUT_OF_MEMORY, or PREEMPTED, and the allocation has left the active queue. |
| Kubernetes | The same client job Pod UID has confirmed container/sandbox shutdown, read now or observed by the client parent before the Pod object was removed; its PVC workspace finished initialization; and all task workers owned by the client parent have settled. |

Missing accounting, node loss, backend API errors, and network/heartbeat failures
are not proof of termination. A launch exception ends recovery rather than
risking duplicate submission when acceptance is unknown. If a handle was
published or returned before launch setup failed, the client parent calls
`terminate()` and observes the runtime before releasing its resources.
Unconfirmed cleanup retains ownership as described below. Docker physical
launches use unique container names, allowing delayed auto-removal of the
previous container. Existing scheduler queue/startup timeouts remain in effect.

Process recovery is skipped when an `external_process` trainer launch bootstrap
remains in the app directory. The backend writes this existing file before
launching a detached trainer and removes it only after confirming trainer-group
exit. After an abrupt client job loss, the file remains even if the trainer
subsequently exits, so the client parent ends the job instead of risking
overlapping trainers. The existing trainer watchdog handles detached-group
termination. Docker and Slurm retain recovery when the container or allocation is
confirmed dead.

After a failed client job exits, the Process handle waits up to 10 seconds for
its owned group to drain, kills remaining members of that group, and waits up to
10 more seconds to confirm exit. Recovery requires the group to be gone; cleanup
timeout or uncertain observations end recovery. A stop during cleanup prevents
replacement. No restart-blocker file or new orphan-process manager is introduced.
Slurm/container recovery assumes training remains inside the managed allocation
or container. The client parent is the restart owner; independent
scheduler/container requeue policies must not compete with it.

Kubernetes task mode uses the jobs PVC; resident client jobs require
`persist_resident_workspaces`. The PVC replaces the workspace `emptyDir`.
The first client job downloads into it; replacements reuse it to preserve
checkpoints. If shutdown exceeds `cleanup_timeout` (60 seconds for resident
client jobs), recovery stops while the client parent continues worker cleanup.
Replacement Pods get fresh launch IDs, task capabilities and credential Secrets;
the old task capability is closed. Old client job Pod deletion is best effort;
the final Pod is retained for diagnostics.

A client job Pod removed outside FLARE (manual deletion, drain, eviction or
preemption) is reported as an infrastructure failure, never as an abort. A
missing Pod is not shutdown evidence. The client parent replaces such a client
job only when it observed the kubelet's container/sandbox shutdown for that Pod
UID before the Pod object disappeared; otherwise the job ends. Client job Pods
carry no settlement finalizer, so whether that evidence is observed depends on
timing: recovery after Pod removal is best effort, unlike task worker Pods, whose
finalizer keeps them observable. API errors during the recovery check are retried
until `cleanup_timeout`; they neither prove shutdown nor end recovery early, and
a definitive read is still required before replacement.

Native worker attempt IDs include the launch ID of the client job; server task
and attempt IDs stay unchanged. Logs map server attempts to physical worker IDs.

### Process task-mode recovery gap

In the retired Process task implementation, each task worker started a separate
process group. `ProcessHandle.can_restart()` checks the client job's own group and
`client_api_bootstrap_*.json` external-trainer files; it does not check task-worker
groups or exclude task lifetime. Consequently, the client parent could find a
replacement eligible without proof that the task workers had stopped. The
worker's startup parent-PID check was not settlement evidence owned by the client
parent after a later client job failure.

This eligibility gap motivated deferring local Process/Docker task execution.
Shared client-parent admission now rejects local task-lifetime jobs before
launching a client job. The deferral adds no task-worker recovery owner and
leaves resident restart gates unchanged. Exit of the client job's process group
alone must not be used as proof that an independently launched worker has
settled.
See the [backend/lifetime matrix](task_worker_lifecycle.md#backend-and-recovery-boundaries).

## Observation, cancellation and retained ownership

This client-parent behavior applies to first and replacement launches alike.
While the client parent lives, the registration of a run holds the admission
allocation and the job credential. They are released only when the exit of the
client job is confirmed and no `terminate()` call is still running: `wait()`
returned, and `poll()` returned without raising.

### Observation

The monitor keeps one `wait()` call per execution. Its loop sleeps until an
event (a launcher call ended, a stop, a terminal report) or the next deadline.
The retry interval of an execution is the `poll_interval` of its handle, or 10
seconds for a handle without one.

- If `wait()` raises, it is called again after the retry interval.
- If `poll()` raises after `wait()` returned, it is called again after the retry
  interval.
- If `terminate()` returns or raises and the runtime has not ended, it is called
  again after the retry interval. `terminate()` must be safe to repeat.
- If the supervision loop itself fails, it starts again after the retry
  interval; the run is never left without its observer.

A failure of an observation call does not stop the run and does not trigger a
replacement or an application failure. Recovery still applies when later
completion evidence satisfies the rules above.

### Unresolved runs

A run is unresolved while the backend has not confirmed the end of its runtime:
`wait()`, `poll()` or the supervision loop failed, or
`job_launch_cleanup_timeout` seconds have passed
since the first `terminate()` of the execution without a confirmed exit, also
when `terminate()` returned or raised at once. Configure
`job_launch_cleanup_timeout` (default 10 seconds, finite and positive) on the
client parent through `NVFLARE_JOB_LAUNCH_CLEANUP_TIMEOUT` or
`--set job_launch_cleanup_timeout=<seconds>`; `--set` takes precedence. The
setting only decides when a run is shown as unresolved; no thread waits on it.

For an unresolved run the client parent keeps the registration, the exact
handle, the admission allocation with its token and resource-manager reference,
and the job credential. It logs one critical message. `check_status` shows
`cleanup pending (age Ns)` after a stop and `observation pending (age Ns)`
otherwise. The heartbeat job-list read logs at most one reminder per run every
five minutes. The job stays in the heartbeat job list, so the server keeps
telling the site to stop a job that it no longer runs, and each such request
retries a completed `terminate()`. A repeated start request and a deletion are
refused while the run is registered. Completion that is confirmed later is
logged and the run goes on to its release without an admin action.

Slurm cancellation is retried until one `scancel` request is accepted. After that,
the client parent continues observation without sending more cancellation
requests, including while the allocation remains COMPLETING. This also applies to
a later stop request: it does not force another accepted Slurm cancellation.
Cancellation observation uses intervals of at most one second during the first 10
seconds after the initial request, then returns to `poll_interval`. Repeated
requests do not extend this fast window.

### Release and the outcome message

When the exit of the client job is confirmed and it is not replaced, the monitor
releases the run. Removing the exact registration under the executor lock is the
release commit point. Then, outside that lock and in this order, the monitor
frees the admission resources, removes the job credential, sends the final
outcome message to the server and fires `EventType.JOB_COMPLETED`. A per-job
fence rejects a start request and a deletion of the job until these steps have
ended. Errors releasing admission or removing the credential are logged
critically for operator reconciliation; they do not suppress the outcome message
or automatically repeat a possibly partial resource-manager release.

The outcome of a run is the terminal report of the client job. Without a report
it is the recorded stop: `aborted` with `stop_requested` for a stop of the
server, `execution_exception` with `launch_failed` or `version_mismatch` for a
stop of the client parent. Without either it is the class of the code that the
handle returned: `104` and `9` are `infra_lost`, `102` is `unsafe_job`, `103` is
`config_error`, and any other code, also `0`, is `crashed`.

The client parent sends the outcome to the server on
`CellChannelTopic.REPORT_JOB_OUTCOME` (wire value `report_job_failure`). Every
such message says that the run on this site will not continue and that no
replacement will be started; a message with `final: false` is sent while the
client job may still exist.

- **Final message.** Every released run sends one, success included, with
  `final: true`, the exit code that the handle returned (`code`; informational,
  `None` when the handle returned no integer or no client job was created) and
  the resource report of the site. It is sent up to three times, 2 and 4 seconds
  apart, while the server did not get it (`TIMEOUT`, `COMM_ERROR`,
  `TARGET_UNREACHABLE`). The run stays in the heartbeat job list until the
  message is answered or given up, so the server does not suspect the site for
  not listing the job before it has the message. A stop that the server sends
  for the job meanwhile finds no registered run and does nothing.
- **Early message.** A failure that is already final while the client job still
  exists is sent at once, with `final: false` and no code: the client job
  reported a failed run that no replacement can continue, or the client parent
  itself stopped the run. The monitor repeats it after the retry interval while
  the server did not get it, also after the exit while `poll()` still fails. A
  launch that ends without a runtime sends the final message only.

The server takes an outcome message by job and site name while it works on the
job. A message for a site whose client job can still exist marks the site as
lost for the job at once, and the site policy of the job decides whether the job
goes on; a message that arrives once the job has an end cause changes nothing
for the job. A message that arrives after the close of the job began is not
applied to the job. Its resource report is taken only until the resource
statistics of the job are closed; after that the answer is `too_late` or
`not_expected`.

### Guarantees and operator escalation

A normal `JobHandleSpec.wait()` return is the backend's existing completion
contract. The client parent relies on that contract; it does not independently
audit physical GPU reclamation. Cancellation acknowledgment, elapsed time, and a
task's result are separate from runtime completion. Verified task results retain
their existing success semantics.

Uncertainty can persist indefinitely if the backend never provides reliable
completion evidence. Preserve the exact runtime identity, workspace, launch files,
credentials and client parent logs, and involve the backend operator when
reminders persist. For Slurm, cancel only a verified owned allocation and use its
queue/accounting records according to the backend contract. A name match or
absence during a query outage is insufficient. Stuck scheduler/node teardown may
require cluster-admin action; the client parent cannot guarantee that the OS or
scheduler will release resources by a deadline. Do not clear admission state or
restart the client parent to bypass an unresolved run.

The monitor and the launcher calls use daemon threads. This permits the client
parent to exit; it does not terminate an external runtime. Ownership is held in
memory and automatic reconciliation operates only while the client parent lives.
A restarted client parent has no registration: it lists no job in its heartbeat
and answers a surviving client job `not_tracked`, which ends that client job. A
client job that cannot reach the restarted client parent, and whose parent pid it
cannot watch, runs until the server job ends the run. After the loss of a client
parent an operator must reconcile its owned runtimes and rebuild admission state
before restarting or resubmitting. Restart adoption and uncertain submission
before a handle exists remain separate work. There is no force-finalize command
that treats uncertain completion as proof of release.

### Resident Slurm submission gap and qualification

The resident `SlurmJobManager` currently registers its handle only after `sbatch`
returns a usable ID. An accepted submission whose reply times out, raises, or lacks
an ID can therefore fail before publication; its current exception path removes
launch files. `ClientSlurmJobLauncher` also releases the task owner when that
client job launch raises. These paths are **not fixed by caller retention**. The
server sets `FLContextKey.JOB_HANDLE_CALLBACK` during the launch of a server job
too: a published handle is tracked, its server job is told to stop, and
`terminate()` is called at the stop deadline while `launch_job()` still waits. A
submission that fails before publication is not covered on the server either.

A separate Slurm slice must register/persist an uncertain submission identity
before invoking `sbatch`, retain its files, avoid blind retry, reconcile only exact
owned identities, and give both the client parent and the server explicit bounded
cleanup ownership. Nonzero/signal exits and missing replies are not automatically
rejection. That slice must review the existing resident terminal/missing-record
settlement rules, which are weaker than the task submission path owned by the
client parent. It must preserve task success when allocation cleanup remains
unconfirmed.

Unit fault injection verifies caller policy, not scheduler or GPU behavior. Live
Slurm qualification must exercise accepted-but-lost replies, cancellation/query
outages, controller/accounting lag, allocation/step teardown and physical GPU
release for client jobs and server jobs as applicable. Earlier operator-inventory
hardware runs do not qualify this change or the pending Slurm slice.

### Kubernetes settlement limitation

The current `K8sJobHandle.terminate()` marks the handle terminal and releases its
job resources even when Pod deletion raises an API or network error. Its `wait()`
then returns without confirming Pod/container shutdown. The caller can therefore
release ownership despite a surviving Pod; caller retention does not fix that
backend contract. Track the separate [Kubernetes ownership follow-up](https://github.com/NVIDIA/NVFlare/issues/5791).
Do not describe caller retention as Kubernetes settlement protection.

## Task and checkpoint boundaries

Native task checkpoints atomically record the logical assignment and its saved
result. If the client job dies after promotion, its replacement verifies and
resends that result without advancing the checkpoint again; missing result
artifacts fail the assignment instead of rerunning it from already-advanced state.

No task journal, model-input cache, result outbox, or checkpoint API is added.
If the server already accepted the result, its existing receipt handling applies.
If a replacement cannot synchronize with its server job within the existing
timeout, it uses the existing server-parent GET_CLIENTS query to confirm whether
that job has ended. Only an explicit response for this job saying it is no longer
active lets the replacement finish normally; communication errors remain errors.
If the task expired or the workflow moved on, normal task delivery governs what
the new client job receives. Existing task deadlines must cover training and
queue delays.

Task-send callbacks and filters may run again, so this is not byte-identical replay
of arbitrary filters or exactly-once execution. Checkpoints must match the received
task/round. Work since the last complete checkpoint can repeat.

## Validation

The automated provisioned-process test kills the client job four times during one
task, exceeding the default failed-start limit. Five distinct client jobs reuse
the same job/task/attempt IDs, restore an on-disk checkpoint, and produce the
uninterrupted arithmetic result with one server result receipt. Unit coverage
also exercises twelve consecutive successful replacements.
An external-process regression kills the client job while its detached trainer
ignores SIGTERM and verifies that the client parent ends the job without
launching another trainer.

Focused tests cover repeated successful replacements, exhausted/reset failure
budgets, stale status messages, cancellation during launch, unchanged terminal
outcomes, credentials/resources, launcher options, confirmed server-job closure,
and backend termination evidence.

Sources: [client parent lifecycle](../../nvflare/private/fed/client/client_executor.py),
[client job notifications](../../nvflare/private/fed/client/client_app_runner.py),
[existing task redelivery](../../nvflare/apis/impl/wf_comm_server.py),
[executable acceptance test](../../tests/integration_test/fast/cj_recovery_e2e_test.py).
