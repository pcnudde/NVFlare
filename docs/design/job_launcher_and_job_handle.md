# JobLauncher and JobHandle Design Document

## 1. Overview

NVFlare runs each federated job as a backend execution unit — a subprocess, Docker container, Kubernetes pod, or
Slurm batch allocation. Two abstractions govern this:

- **JobLauncherSpec** — starts a job and returns a handle.
- **JobHandleSpec** — represents the running job and provides lifecycle control (poll, wait, terminate).

The upper layers (job admission on the server, the job executor on a client site) program exclusively against these two interfaces. The concrete backend is determined entirely by **site policy**: whichever launcher is registered in the site's `resources.json` handles all jobs. The engine never inspects job metadata to pick a launcher.

```
┌──────────────────────────────────────────────────────────┐
│                    Upper Layer                           │
│     JobAdmission  /  JobExecutor                         │
│                                                          │
│  1. get_job_launcher(job_meta, fl_ctx) → launcher        │
│  2. Build JOB_PROCESS_ARGS                               │
│  3. launcher.launch_job(job_meta, fl_ctx) → job_handle   │
│  4. job_handle.wait() / poll() / terminate()             │
└──────────┬──────────────────────┬──────────┬─────────────┘
           │   BEFORE_JOB_LAUNCH  │          │
           │   (site's launcher   │          │
           │    always registers) │          │
           ▼                      ▼          ▼
┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐
│ ProcessJob      │  │ DockerJob       │  │ K8sJob          │
│ Launcher        │  │ Launcher        │  │ Launcher        │
│ ─────────────── │  │ ─────────────── │  │ ─────────────── │
│ ProcessHandle   │  │ DockerJobHandle │  │ K8sJobHandle    │
└─────────────────┘  └─────────────────┘  └─────────────────┘
    subprocess           Docker container       K8s Pod
```

The Slurm strategy follows the same interface: ``ClientSlurmJobLauncher`` or
``ServerSlurmJobLauncher`` returns a manager-backed ``SlurmJobHandle`` for a
scheduler allocation. It is omitted from the compact diagram only
to keep the three-column layout readable.

---

## 2. Specification Layer (`nvflare/apis/job_launcher_spec.py`)

### 2.1 JobHandleSpec

Abstract base class representing a running job (`class JobHandleSpec(ABC)`).

| Method | Signature | Semantics |
|--------|-----------|-----------|
| `terminate()` | `() -> None` | Stop the job immediately. It can be called on a published handle while `launch_job` still waits, more than once, and on a handle whose run has already ended; it must be safe in all three cases. |
| `poll()` | `() -> JobReturnCode` | Report how the run ended, without blocking. Returns `UNKNOWN` while the run has not ended. |
| `wait()` | `() -> None` | Block until the job finishes. |
| `can_restart()` | `() -> bool` | Confirm that the execution of this handle is gone, so that a client site may start a replacement. Not abstract: the default returns `False`. |

`poll()` returns `JobReturnCode.UNKNOWN` while the run has not ended. After that it returns one of:

- `JobReturnCode.SUCCESS`;
- `JobReturnCode.ABORTED`: the runtime reports that the run was stopped or removed;
- `ProcessExitCode.EXCEPTION`, `UNSAFE_COMPONENT`, `CONFIG_ERROR` or `INFRASTRUCTURE_ERROR` (101 to 104): chosen by
  the job process, or by the launcher for a runtime that it could not start or lost;
- `JobReturnCode.EXECUTION_ERROR`: any other end.

A handle that reads a raw exit status maps it with `normalize_exit_code()`, which keeps the codes in
`PASS_THROUGH_CODES` (0, 1, 9 and 101 to 104) and turns any other status, such as a signal, into
`EXECUTION_ERROR`. A run that `terminate()` killed may therefore end as `EXECUTION_ERROR` instead of `ABORTED`
(a `ProcessHandle` whose process group was killed returns 1), so the caller keeps its own record of a stop. The job
process reports the outcome of its run to its parent itself; the parent falls back on the code of the handle only
when no report arrived. A value that is not an integer is read as an exit code that is not known (section 3.5).

### 2.2 JobLauncherSpec

Abstract base class for launching jobs (`class JobLauncherSpec(FLComponent, ABC)`). Extends `FLComponent` for event-system access.

| Method | Signature | Semantics |
|--------|-----------|-----------|
| `launch_job(job_meta, fl_ctx)` | `(dict, FLContext) -> JobHandleSpec` | Start a job and return its handle. The call may block until the runtime is running. The handle that it returns is the one it gave to `publish_job_handle()`, if it published one, and may already be terminal. |

A launcher that blocks gives the handle to `publish_job_handle(job_handle, fl_ctx)` once the runtime exists and
before it blocks. The function calls the callback that the parent set as `FLContextKey.JOB_HANDLE_CALLBACK`; without
a callback it does nothing. The server and a client site both set the callback for the duration of the
`launch_job` call, so a run can be told to stop, and `terminate()` can be called on its handle, while the launcher
is still waiting. One launch publishes one handle: the parent fails a launch that publishes a second handle or
returns another handle than the published one, and calls `terminate()` on the handle that was published first.

The returned handle may already be terminal, for example when the runtime failed to start or stayed pending for
too long. The server reads `poll()` on the returned handle before it starts the client jobs (section 3.3); a client
site finds such an end through `wait()` and `poll()` like any other (section 3.4).

### 2.3 Supporting Types

**JobProcessArgs** — String constants for the keys the upper layer places in `FLContextKey.JOB_PROCESS_ARGS`. Each value is a `(flag, value)` tuple.

| Constant | Value | Used by |
|----------|-------|---------|
| `EXE_MODULE` | `"exe_module"` | Server, Client |
| `WORKSPACE` | `"workspace"` | Server, Client |
| `STARTUP_DIR` | `"startup_dir"` | Client |
| `APP_ROOT` | `"app_root"` | Server |
| `AUTH_TOKEN` | `"auth_token"` | Server, Client |
| `TOKEN_SIGNATURE` | `"auth_signature"` | Server, Client |
| `SSID` | `"ssid"` | Server, Client |
| `JOB_ID` | `"job_id"` | Server, Client |
| `CLIENT_NAME` | `"client_name"` | Client |
| `ROOT_URL` | `"root_url"` | Server |
| `PARENT_URL` | `"parent_url"` | Server, Client |
| `PARENT_CONN_SEC` | `"parent_conn_sec"` | Server, Client |
| `TARGET` | `"target"` | Client |
| `SCHEME` | `"scheme"` | Client |
| `STARTUP_CONFIG_FILE` | `"startup_config_file"` | Server, Client |
| `OPTIONS` | `"options"` | Server, Client |

`OPTIONS` holds the `--set` list of the job command. The parent adds the id of the launch to it
(`resource_launch_generation` on the server, `cj_launch_id` on a client site), so a launcher must pass the list to the job
process unchanged. A client job that is started without its launch id is not tracked by its client parent and ends
its run at its first status notification.

**JobReturnCode** — Standard exit semantics:

| Code | Value | Meaning |
|------|-------|---------|
| `SUCCESS` | 0 | The job process exited with code 0. |
| `EXECUTION_ERROR` | 1 | Any end that is none of the others, also an exit by a signal. |
| `ABORTED` | 9 | The runtime reports that the run was stopped or removed. |
| `EXCEPTION` | 101 | The job process, or the launcher on its behalf, hit an execution exception. |
| `UNSAFE_COMPONENT` | 102 | A component of the job is not authorized on the site. |
| `CONFIG_ERROR` | 103 | The job configuration cannot be used. |
| `INFRASTRUCTURE_ERROR` | 104 | The infrastructure that ran the job process was lost. |
| `UNKNOWN` | 127 | The run has not ended, or its end cannot be determined. |

`JobReturnCode` inherits the shared `ProcessExitCode` values 101 to 104, so launchers can
also return them when the failure is detected outside the child job process.

**`add_launcher(launcher, fl_ctx)`** — Appends a launcher to the `FLContextKey.JOB_LAUNCHER` list on `fl_ctx`. Called by launchers during the `BEFORE_JOB_LAUNCH` event to register for the current job.

---

## 3. How the Upper Layer Uses Launchers

### 3.1 Launcher Selection — Site Policy, Not Job Config

The launcher is determined by which concrete `JobLauncherSpec` is registered in the site's `resources.json`. The engine calls `get_job_launcher()` from `nvflare/private/fed/utils/fed_utils.py`:

```python
def get_job_launcher(job_meta, fl_ctx) -> JobLauncherSpec:
    engine = fl_ctx.get_engine()
    with engine.new_context() as job_launcher_ctx:
        job_launcher_ctx.remove_prop(FLContextKey.JOB_LAUNCHER)
        job_launcher_ctx.set_prop(FLContextKey.JOB_META, job_meta, private=True, sticky=False)
        engine.fire_event(EventType.BEFORE_JOB_LAUNCH, job_launcher_ctx)
        job_launcher = job_launcher_ctx.get_prop(FLContextKey.JOB_LAUNCHER)
        if not (job_launcher and isinstance(job_launcher, list)):
            raise RuntimeError(f"There's no job launcher can handle this job: {job_meta}.")
    launcher = job_launcher[0]
    if not isinstance(launcher, JobLauncherSpec):
        raise RuntimeError(f"The job launcher must be JobLauncherSpec but got {type(launcher)}")
    return job_launcher[0]
```

Every registered `FLComponent` receives `BEFORE_JOB_LAUNCH`. Every launcher unconditionally calls
`add_launcher(self, fl_ctx)` — none inspect `job_meta` to decide whether to register. The site's `resources.json`
contains exactly one launcher type; that launcher always handles every job on that site.

If a job or resolved site/study policy lacks required configuration for the site's launcher (for example, no
effective image on a container backend), `launch_job` raises a clear launch error. There is no silent fallback to a
different launcher.

### 3.2 Job-Level Launcher Configuration (`launcher_spec`)

`launcher_spec` is an optional top-level key in `meta.json` that carries per-launcher runtime configuration for the
job — container settings for Docker/K8s and image/resource settings for Slurm. It is **not** used for launcher
selection.

```json
{
  "launcher_spec": {
    "default": {
      "docker": { "image": "nvflare-pt:2.7" },
      "k8s":    { "image": "nvflare-pt:2.7" },
      "slurm":  { "image": "/shared/images/nvflare-job.sif", "time": "02:00:00", "pending_timeout": 300 }
    },
    "site-1": {
      "docker": { "image": "nvflare-pt:2.7", "shm_size": "8g" },
      "k8s":    { "image": "nvflare-pt:2.7", "cpu": "4", "memory": "16Gi", "ephemeral_storage": "8Gi" },
      "slurm":  { "cpus_per_node": 16, "mem_per_node": 131072 }
    }
  },
  "resource_spec": {
    "site-1": {
      "num_of_gpus": 1
    }
  }
}
```

Resolution model for new job metadata:

1. Merge `launcher_spec["default"][mode]` with `launcher_spec[site_name][mode]` (site wins on conflict).
2. Keep `resource_spec` separate from launcher settings; it is not a place for new backend-specific configuration.

Resource admission follows the client app's execution lifetime. With job lifetime,
`resource_spec` describes the resident CJ including compute. With task lifetime,
it describes each task worker, and an independent `cj_resource_spec` describes
the resident coordinator. Empty per-site CJ entries select site defaults and keep
compute GPUs out of whole-job admission. CPU/memory enforcement belongs to a
capable backend; unsupported custom resource requirements must be rejected rather
than silently dropped. See the complete
[metadata contract](job_meta_launcher_config.md) and
[task lifecycle](task_worker_lifecycle.md).

Docker, K8s, and Slurm use flat
`resource_spec[site]["num_of_gpus"]` as the portable GPU total. Slurm permits only `nodes`, `gpus_per_node`,
`image`, `cpus_per_node`, `mem_per_node`, `time`, and reduce-only `pending_timeout` in its job block. A job image
requires BYOC authorization and overrides study/site image defaults. Routing, account, QOS, sandbox, setup, and raw
Slurm flags remain site/study-owned.

### 3.3 Server Side (`JobAdmission`, `JobRunner`)

Location: `nvflare/private/fed/server/job_admission.py` (the launch), `nvflare/private/fed/server/job_runner.py`
(the exit watcher and `terminate()`), `nvflare/private/fed/server/job_record.py` (the record of the job, which
decides when each of them happens).

The server admits one job at a time on the thread `job-admission`. The launch of the server job is one step of
that admission, after the deploy and before the start of the client jobs:

```
JobAdmission._launch_sj(job, sites, step, fl_ctx)             thread: job-admission
│
├─ 1. fl_ctx.set_prop(FLContextKey.JOB_HANDLE_CALLBACK, publish)
│     (removed again when step 2 returns or raises)
│
├─ 2. launch_server_job(job, fl_ctx)
│     ├─ a. job_launcher = get_job_launcher(job_meta, fl_ctx)
│     │     (fires BEFORE_JOB_LAUNCH; JOB_PROCESS_ARGS not yet set)
│     ├─ b. Build job_args dict with server-specific JobProcessArgs
│     ├─ c. fl_ctx.set_prop(FLContextKey.JOB_PROCESS_ARGS, job_args)
│     └─ d. job_handle = job_launcher.launch_job(job_meta, fl_ctx)
│           (a launcher that waits calls publish_job_handle() first:
│            event SJHandlePublished, the record tracks the handle)
│
├─ 3. A published handle must be the returned one, else the launch fails
│
├─ 4. exit_code = job_handle.poll()        (no exit code: the process runs)
│
└─ 5. Event SJLaunched(handle, generation, exit_code, ...) → next admission step
      └─ effect StartWatcher → thread sj-watch-<job id>:
         job_handle.wait(), then job_handle.poll()
```

The server keeps no table of job handles and no thread per launch: the handle is a field of the job's record, and
every call on it follows from an event that is applied to that record.

| Call | Thread | When |
|------|--------|------|
| `launch_job()` | `job-admission` | Once per job. A launcher that blocks delays the admission of the next job, not the handling of stop requests. |
| `poll()` | `job-admission` | Once, when `launch_job()` returned. |
| `wait()`, then `poll()` | `sj-watch-<job id>` | Only after `launch_job()` returned or raised, and only for a handle whose run had not ended at step 4. If `wait()` or `poll()` raises, both are called again after a pause of 1 second that doubles up to 30 seconds. |
| `terminate()` | `sj-terminate-<job id>` | See the list below. An exception is logged; nothing else follows from it. |

`terminate()` is called:

- at the kill deadline of a job that has an end cause and whose server job process has not exited:
  `server_job_end_timeout` (default 300 seconds) after the server job process reported the end of its run, and
  `server_job_stop_timeout` (default 30 seconds) after any other end cause, such as a stop request or a failed
  start;
- at once for a stop request (`abort_job`, a server shutdown) that reaches a job whose server job process has
  reported the end of its run;
- at once when `launch_job()` raised, or returned another handle, after it published a handle;
- once, as cleanup, after the observed exit of a server job process that was stopped by request and was not
  killed. A launcher can release there what the launch created. `terminate()` is therefore also called on a
  handle whose process has already ended.

A `terminate()` of the first three cases is not called before the end cause of the job is stored, or the write
was given up after three attempts. A stop request first sends the server job process a stop message;
`terminate()` follows only at the deadline. Thirty seconds after such a `terminate()` the server presumes the exit
when the watcher has not seen it.

What the launch step does with each outcome of `launch_job()`:

| `launch_job()` | The job |
|----------------|---------|
| Returns a handle whose run has not ended | The client jobs are started, then the job is stored `RUNNING`. |
| Returns a handle whose run has ended (`poll()` gives an exit code), for example a pod that stayed pending for too long | No client job is started and no watcher runs. Unless the server job process had reported a completed run, the job ends with the reported outcome or, without a report, with the status of that exit code (section 3.5), and is never `RUNNING`. |
| Raises, or returns no handle, before a handle was published | The start failed (`FINISHED:FAILED_TO_RUN`). The run folder is removed: no server job process existed. |
| Raises, or returns another handle, after a handle was published | The start failed. `terminate()` is called on the published handle at once, `wait()` and `poll()` are then called on it, and the run folder is archived with the job. |
| Still waits when the job is stopped, and has published a handle | The stop is stored, the server job process is sent the stop message, and `terminate()` is called on the published handle when `server_job_stop_timeout` has passed. The watcher starts when `launch_job()` has returned. |
| Still waits when the job is stopped, and has published no handle | The stop is stored. Nothing can be done to the runtime until `launch_job()` returns. Then the handle is tracked: the stop message is sent, and `terminate()` follows at the same deadline, also when it has already passed. |

A job that already has an end cause when a step fails keeps that cause: the end cause of a job is set once.

The server process does not terminate job handles when it shuts down. It stores the stop of every job it works on
and sends each server job process the stop message; the calls above happen only while the server process still
runs.

### 3.4 Client Side (`JobExecutor`)

Location: `nvflare/private/fed/client/client_executor.py`

The handler of the start request registers the run and hands it to a monitor thread. The monitor makes the launcher
call, for the first launch and for every replacement of a failed client job:

```
JobExecutor.start_app(client, job_id, job_meta, ...)          thread: start request handler
│
├─ 1. job_launcher = get_job_launcher(job_meta, fl_ctx)
│     (fires BEFORE_JOB_LAUNCH)
│
├─ 2. Build job_args dict with client-specific JobProcessArgs
│
├─ 3. Register the run, start the thread cj-monitor-<job id>
│
└─ 4. Wait up to 10 seconds for a published or returned handle, then reply

JobExecutor._monitor(run)                                     thread: cj-monitor-<job id>
│
├─ 1. fl_ctx.set_prop(FLContextKey.JOB_PROCESS_ARGS, job_args)   (with a new cj_launch_id)
│     fl_ctx.set_prop(FLContextKey.JOB_HANDLE_CALLBACK, attach)
│
├─ 2. job_handle = job_launcher.launch_job(job_meta, fl_ctx)
│
├─ 3. Fire EventType.AFTER_JOB_LAUNCH
│
├─ 4. Supervise: job_handle.wait() on the thread cj-wait-<job id>,
│     job_handle.terminate() on the thread cj-terminate-<job id>,
│     then job_handle.poll()
│
└─ 5. Replace the client job (back to step 1) or release the run
```

| Call | Thread | When |
|------|--------|------|
| `launch_job()` | `cj-monitor-<job id>` | For the first launch and for every replacement; never on the thread that handles the start request. |
| `wait()` | `cj-wait-<job id>` | One call per execution, started when a handle exists. If it raises, it is called again after the `poll_interval` of the handle (10 seconds for a handle without one). |
| `terminate()` | `cj-terminate-<job id>` | At the kill time of a stop, and at once when the launch failed after a handle was published or the client job runs an incompatible version. While the runtime has not ended, it is called again after the same interval; a repeated stop request of the server calls it again at once. Never after `wait()` returned. |
| `poll()` | `cj-monitor-<job id>` | After `wait()` returned and no `terminate()` is running. If it raises, it is called again after the same interval. |
| `can_restart()` | `cj-monitor-<job id>` | Before a failed client job is replaced, when the other conditions of the restart rule hold. |

The start request is answered OK once a handle was published or returned, or after 10 seconds without one. An
error that `launch_job()` raises before any handle was published fails the start request while the request still
waits; later it is reported to the server as the outcome of the run (`launch_failed`). The kill time of a stop
is 10 seconds after the stop for a client job that has checked in, at once for one that has not, and no earlier
than `client_job_end_timeout` (default 300 seconds) after its own report for one that has reported the end of its
run. A stop request is answered at once; the answer does not mean that the client job is gone.

`get_job_parent_environment(fl_ctx)` returns the environment that the client parent had when it handled the start
request. A launcher that passes the parent environment to the job process copies it instead of `os.environ`: a
replacement can be launched long after the start, when the parent environment holds the resource assignment of
another job.

[Automatic client-job recovery](client_job_recovery.md) describes the run, the stop, the restart rule and what a
client site keeps while a launcher cannot confirm that a runtime is gone.

### 3.5 Exit Code and Outcome

A job process reports the outcome of its run to its parent in a message, and the parent takes the exit code from
`job_handle.poll()` after `job_handle.wait()` returned. These are the only two sources: no file in the run folder
carries an exit code from a job process to its parent.

Only an integer is an exit code. The server reads a `poll()` value that is not an integer (a `bool` counts as not
an integer) as an exit code that is not known, and logs a warning for it; it reads `None`, and
`JobReturnCode.UNKNOWN` after `wait()` returned, the same way without a warning. A client site puts only an integer into the `code` of its
outcome message.

**Server job.** The server job process sends its parent one acknowledged report of how its run ended. The end
cause of a job is set once, by whichever comes first: a stop request or a failed start, the report of the server
job process, or the exit of the process without a report. The exit code decides only in the last case:

| Exit code without a report | Final status |
|----------------------------|--------------|
| Not known (`UNKNOWN` or no integer after `wait()` returned) | `FINISHED:ABNORMAL`, "server job process was lost" |
| 0 | `FINISHED:ABNORMAL`, "server job exited without reporting its outcome" |
| 104 (`INFRASTRUCTURE_ERROR`) | `FINISHED:ABNORMAL`, "server job infrastructure was lost" |
| Any other code | `FINISHED:EXECUTION_EXCEPTION`, "server job exited with code N without reporting its outcome" |

A non-zero exit code after a report of a completed run does not change the verdict; it is recorded with the job
(`sj_exit` in the job meta).

**Client job.** The client job process sends its client parent a terminal report (`outcome`, `reason`,
`detail`). The client parent sends the outcome of the run to the root server on
`CellChannelTopic.REPORT_JOB_OUTCOME`; the topic retains the wire value `report_job_failure`. Every released run
sends one final message, success included; a failure that is final while the client job still exists is also
sent before that, with `final: false`. The payload uses `JobOutcomeMsgKey`:

| Key | Content |
|-----|---------|
| `job_id` | The job. |
| `outcome` | `completed`, `aborted` or `execution_exception`. |
| `reason` | A `ClientEndReason`, for example `run_ended`, `stop_requested`, `launch_failed`, `crashed`. |
| `detail` | Text, at most 1024 characters. |
| `final` | `false` when the client job still exists and another message follows. |
| `code` | The exit code that the job handle returned. Informational: the server does not read it. `None` in a message that is sent before the process has ended, when no process was created, and when the handle returned no integer. |
| `resource_report` | The resource report of the site; only in the final message. |

The outcome is the report of the client job. Without a report it is the stop that the client parent recorded, and
without either the class of the exit code: 104 and 9 are `infra_lost`, 102 is `unsafe_job`, 103 is
`config_error`, any other code, also 0, is `crashed`. `FederatedServer.process_job_outcome()` hands the message to
the record of the job by job and site name. This message reports the end of one client job, not whole-job
completion: the server job decides, by the site policy of the job, whether the job goes on without that site.

### 3.6 A Job Process and Its Parent

A job process (`nvflare.private.fed.app.server.runner_process`,
`nvflare.private.fed.app.client.worker_process`) watches the pid of the process that started it, once a second,
from before its run starts until it has ended. When that process is gone, the job process stops its run. It
watches nothing when that pid is 0: the parent is outside its pid namespace, as for the first process of a
container. Such a job process learns that its parent is gone only from the answers to its own requests.

The job process reads its parent pid when its main function starts, after the interpreter and its imports have
loaded. A parent that ends before that moment is not seen: the job process then watches the process that adopted
it. A client job in that state runs until the server job ends the run, or until a restarted client parent that
it reaches answers that it does not track it; a server job is told to stop when it reaches a restarted server.

Evidence: `app/utils.py::monitor_parent_process`, `worker_process.py::main`, `runner_process.py::main`.

No parent adopts a job process after a restart. Handles are held in memory, so a restarted parent calls no method
on the handle of a job that the earlier process launched:

- A restarted server publishes every job that is stored `DISPATCHED` or `RUNNING` with its stored end cause, or
  as `FINISHED:ABANDONED`. A server job process that still runs and reaches the restarted server is answered that
  it is not tracked, and stops its run.
- A restarted client parent has no run. A client job that still runs and reaches it is answered `not_tracked` at
  its next status notification, which it sends after every reconnection, and stops its run. Its end sequence is
  cut after 10 seconds.
- A job process that cannot reach its restarted parent, and cannot watch its pid, is not stopped by the parent.
  It ends with its run, or when the runtime ends it (a container removed by hand, a Slurm wall-time limit).

---

## 4. The Four Implementations

### 4.1 Process Launcher (Subprocess)

**Files:**

| File | Class |
|------|-------|
| `nvflare/app_common/job_launcher/process_launcher.py` | `ProcessHandle`, `ProcessJobLauncher` |
| `nvflare/app_common/job_launcher/server_process_launcher.py` | `ServerProcessJobLauncher` |
| `nvflare/app_common/job_launcher/client_process_launcher.py` | `ClientProcessJobLauncher` |

#### ProcessHandle

Wraps a `ProcessAdapter` that manages a `subprocess.Popen` or a PID.

| Method | Implementation |
|--------|---------------|
| `terminate()` | Kills the process group that the launcher created for the job process (`SIGKILL`); for a handle that owns no group, delegates to `adapter.terminate()`. |
| `poll()` | `None` → `UNKNOWN` (the process runs). Otherwise `normalize_exit_code()`: 0, 1, 9 and 101 to 104 are returned as they are, any other status is `EXECUTION_ERROR`. A process that `terminate()` killed ends by a signal and therefore returns `EXECUTION_ERROR`, not `ABORTED`. |
| `wait()` | Delegates to `adapter.wait()`. After a non-zero exit it also waits up to 10 seconds for the process group to end, kills what is left and waits up to 10 more seconds. |

#### ProcessJobLauncher

| Step | Action |
|------|--------|
| 1 | Copy `get_job_parent_environment(fl_ctx)`: on a client site the environment that the client parent had when it handled the start request, on the server `os.environ`. If `app_custom_folder` is non-empty, call `add_custom_dir_to_path()`. |
| 2 | Merge `get_credential_env(JOB_PROCESS_ARGS)` into the child env — bootstrap credentials travel in the environment, never in argv (see `job_process_credential_transport_design.md`). |
| 3 | Call `self.get_command(job_meta, fl_ctx)` (abstract). |
| 4 | `shlex.split(command)`, spawn via `spawn_process(argv, new_env)`. |
| 5 | Return `ProcessHandle`. |

**Event registration** — unconditionally registers:

```python
def handle_event(self, event_type, fl_ctx):
    if event_type == EventType.BEFORE_JOB_LAUNCH:
        add_launcher(self, fl_ctx)
```

**Server/Client subclasses** override `get_command()`:

- `ServerProcessJobLauncher` → `generate_server_command(fl_ctx)`
- `ClientProcessJobLauncher` → `generate_client_command(fl_ctx)`

---

### 4.2 Docker Launcher

**File:** `nvflare/app_opt/job_launcher/docker_launcher.py`

See [docker_job_launcher_design.md](docker_job_launcher_design.md) for deployment topology, networking, security posture, and operational details.

**Class hierarchy:**

```
JobHandleSpec (ABC)
  └── DockerJobHandle

JobLauncherSpec (FLComponent, ABC)
  └── DockerJobLauncher           (abstract: get_module_args)
        ├── ClientDockerJobLauncher
        └── ServerDockerJobLauncher
```

#### DockerJobHandle state mapping

| Docker status | `JobReturnCode` | Notes |
|---------------|-----------------|-------|
| `created`, `running`, `paused`, `restarting` | `UNKNOWN` | Still in progress |
| `exited` (code 0) | `SUCCESS` | |
| `exited` (code ≠ 0) | `normalize_exit_code(code)` | 1, 9 and 101 to 104 are returned as they are, any other status is `EXECUTION_ERROR`. The code is read from the container wait result, else from `container.attrs["State"]["ExitCode"]`. |
| `dead`, or removed before its exit code could be read | `ABORTED` | Stopped or removed outside the launcher |
| any, after `terminate()`, when the end had not been recorded yet | `ABORTED` | `terminate()` marks the handle before it stops the container |

Mirrors the `K8sJobHandle` `terminal_state` pattern: once `terminal_state` is set it is never cleared; all subsequent `poll()`/`wait()` calls return immediately.

#### DockerJobLauncher

Constructor parameters (set in `resources.json`):

| Parameter | Default | Purpose |
|-----------|---------|---------|
| `workspace` | env `NVFL_DOCKER_WORKSPACE` | Host path of the NVFlare workspace (bind-mounted into job containers). |
| `network` | `"nvflare-network"` | Docker network. Must already exist. |
| `default_python_path` | `"/usr/local/bin/python"` | Default Python executable inside job containers. Job meta can override with `launcher_spec[site][docker].python_path`. |
| `timeout` | `30` | Seconds to wait for container to reach `running`. |
| `default_job_container_kwargs` | `{}` | Site-level `docker run` kwargs applied to every job container. Job-level `launcher_spec` wins on conflict. |
| `default_job_env` | `{}` | Site-level environment variables injected into every job container. |

Launch sequence:

| Step | Action |
|------|--------|
| 1 | Read `job_image` from `get_job_launcher_spec(job_meta, site_name, "docker").get("image")`. Raise `RuntimeError` if absent. |
| 2 | Override `PARENT_URL`: replace `localhost` with the site container name so SJ/CJ connects back via Docker DNS. |
| 3 | Build `command = [python_path, "-u", "-m", exe_module] + module_args`, using `launcher_spec[site][docker].python_path` when present and `default_python_path` otherwise. Module args exclude bootstrap credentials, which are merged into the container `environment` via `get_credential_env(job_args)` — never into the command. |
| 4 | Resolve `num_of_gpus` from the flat `resource_spec[site]` GPU resource requirement. |
| 5 | Merge `default_job_container_kwargs` with job-level `launcher_spec` keys (job wins). Set `device_requests` from `num_of_gpus` if not already in merged kwargs. |
| 6 | `docker_client.containers.run(job_image, command=..., network=..., volumes=..., **merged_kwargs)`. |
| 7 | Create the `DockerJobHandle` and give it to `publish_job_handle(job_handle, fl_ctx)`, so that the parent can stop the container while the launcher waits for it. |
| 8 | `job_handle.enter_states([DockerStatus.RUNNING])`. Return the handle, also when the container did not reach `running` (it is terminated after `timeout`): the caller detects that through `poll()`. |

**Event registration** — unconditional:

```python
def handle_event(self, event_type, fl_ctx):
    if event_type == EventType.BEFORE_JOB_LAUNCH:
        add_launcher(self, fl_ctx)
```

---

### 4.3 Kubernetes Launcher

**File:** `nvflare/app_opt/job_launcher/k8s_launcher.py`

**Class hierarchy:**

```
JobHandleSpec (ABC)
  └── K8sJobHandle

JobLauncherSpec (FLComponent, ABC)
  └── K8sJobLauncher              (abstract: get_module_args)
        ├── ClientK8sJobLauncher
        └── ServerK8sJobLauncher
```

#### Pod Name Sanitization

`uuid4_to_rfc1123(job_id)`: lowercase, strip non-`[a-z0-9-]` chars, prefix `"j"` if leading digit, strip trailing hyphens, truncate to 63 chars.

#### K8sJobHandle

| Method | Implementation |
|--------|---------------|
| `terminate()` | `delete_namespaced_pod(grace_period_seconds=0)`. Always sets `terminal_state = TERMINATED` regardless of outcome. |
| `poll()` | Returns `terminal_state` if set; otherwise calls `_query_state()` mapped through `JOB_RETURN_CODE_MAPPING`. |
| `wait()` | Loops `_query_state()`; sets `terminal_state` when `SUCCEEDED` or `TERMINATED`; sleeps 1s. No timeout. |
| `_query_phase()` | Calls `read_namespaced_pod`. On 404: sets `terminal_state = TERMINATED`. Returns `PodPhase.UNKNOWN` on any error. |
| `enter_states()` | Polls every 1s. Exits on: (1) stuck-in-pending → delete pod and preserve `EXCEPTION` return code, (2) terminal pod phase → set `terminal_state`, (3) wall-clock timeout → delete pod and preserve `EXCEPTION` return code. Returns `True` on state reached, `False` otherwise. |

Pod phase mapping:

| Pod Phase | JobState | JobReturnCode |
|-----------|----------|---------------|
| `Pending` | `STARTING` | `UNKNOWN` |
| `Running` | `RUNNING` | `UNKNOWN` |
| `Succeeded` | `SUCCEEDED` | `SUCCESS` |
| `Failed` | `TERMINATED` | `ABORTED` |
| `Unknown` | `UNKNOWN` | `UNKNOWN` |

Manual termination still maps to `ABORTED`. Startup timeout paths are different:
when Kubernetes reports that a `Pending` pod is unschedulable due to insufficient
CPU, memory, or GPU resources, `pending_timeout` controls how long to wait before
deleting the pod. Other startup failures detected from pod status or events,
such as image pull errors, volume binding/mount failures, container config
errors, non-resource scheduling failures, or `Unknown` pod phase, fail
immediately with `EXCEPTION`. Missing the wall-clock `timeout` also deletes the
pod and preserves `EXCEPTION`, so the server marks `list_jobs` as
`FINISHED:EXECUTION_EXCEPTION` instead of reporting a user abort.
`pending_timeout=0` fails fast on the first CPU/memory/GPU shortage observation.
`pending_timeout=None` disables resource-shortage timeout unless the broader
launch `timeout` is set.

#### K8sJobLauncher

Constructor parameters:

| Parameter | Default | Purpose |
|-----------|---------|---------|
| `config_file_path` | required | Path to kubeconfig. Loaded lazily on first `launch_job`. |
| `timeout` | `None` | Wall-clock seconds for `enter_states([RUNNING])`. |
| `namespace` | `"default"` | Kubernetes namespace. |
| `pending_timeout` | `120` | Seconds to wait while the scheduler reports insufficient CPU, memory, or GPU resources. Use `0` to fail fast or `None` to wait indefinitely unless `timeout` is set. Job meta can override with `launcher_spec[site][k8s].pending_timeout`. |
| `default_python_path` | `"/usr/local/bin/python3"` | Default Python executable in the pod command. Job meta can override with `launcher_spec[site][k8s].python_path`. |
| `workspace_mount_path` | `"/var/tmp/nvflare/workspace"` | In-container path where job pods mount the transferred job workspace and startup kit. `nvflare deploy prepare` sets this from `parent.workspace_mount_path`. |
| `image_pull_secrets` | `None` | Optional list of existing Kubernetes Secret names attached to launched job pods as `imagePullSecrets`. |
| `ephemeral_storage` | `"1Gi"` | Default job pod workspace `emptyDir` size and `ephemeral-storage` request/limit. Job meta can override with `launcher_spec[site][k8s].ephemeral_storage`. |

Launch sequence:

| Step | Action |
|------|--------|
| 0 | Lazy init: load kubeconfig and create `CoreV1Api`. |
| 1 | Sanitize job ID via `uuid4_to_rfc1123`. Extract `site_name`, `job_image` from `get_job_launcher_spec(job_meta, site_name, "k8s")`. Raise if `WORKSPACE_OBJECT` missing. |
| 2 | Read `JOB_PROCESS_ARGS`; raise if absent or `EXE_MODULE` missing. If `<workspace>/local/study_runtime.yaml` exists, parse it (strict v2) and resolve the job study's datasets, env, secret_env, secret_mounts, container name, and pod template from it; a legacy `local/study_data.yaml` is a hard error. Without the file, no study runtime config applies. |
| 3 | Build `job_config`: name, image, args from `get_module_args()`. Use `launcher_spec[site][k8s].python_path` for the pod command when present, falling back to `default_python_path`. Mount the job workspace at `workspace_mount_path`, mount the startup-kit Secret at `<workspace_mount_path>/startup`, and set custom-code `PYTHONPATH` under `workspace_mount_path`. Add the workspace `emptyDir.sizeLimit` and `resources.requests/limits["ephemeral-storage"]` from `launcher_spec[site][k8s].ephemeral_storage` when present, falling back to the launcher default. Add K8s CPU and memory limits from `launcher_spec`; add GPU limits from the flat `resource_spec[site].num_of_gpus` GPU resource requirement. Apply `launcher_spec[site][k8s].pending_timeout` when present. If a pod template is resolved, preserve template pod fields and sidecars while replacing NVFlare-owned fields such as pod name, job container image/command/args, workspace mounts, transfer env vars, image pull secrets, and resources. |
| 3.5 | Create the per-job credential Secret `nvflare-cred-<pod_name>` (bootstrap credentials, the workspace transfer token, and — when the job has one — the per-job certificate and key as `NVFLARE_JOB_CERT` / `NVFLARE_JOB_KEY`) and reference it from the job container via `env[].valueFrom.secretKeyRef` — credential values never appear in the pod object. The startup Secret never includes `*.key`; in secure mode a job without a credential is refused. |
| 4 | Create `K8sJobHandle` (carries the credential Secret name). |
| 5 | `core_v1.create_namespaced_pod()`, then patch the credential Secret with an ownerReference to the created pod (GC backstop). On any exception: delete the credential Secret if the pod was never created, set `terminal_state = TERMINATED`, preserve `EXCEPTION` as the return code, and return handle. |
| 6 | Publish the created handle through `JOB_HANDLE_CALLBACK` before waiting for Running, so a concurrent abort can delete a never-started Pod. Then call `job_handle.enter_states([RUNNING])`. On any `BaseException`: `terminate()` then re-raise. |
| 7 | Return handle. The handle deletes the credential Secret when the job reaches a terminal state (completed pods are not deleted, so ownerReference GC alone would not fire on success). |

ClientK8sJobLauncher also supports task lifetime: the Client Job (CJ) stays
resident for coordination while the Client Parent (CP) owns disposable compute
Pods. `resource_spec` describes workers; `cj_resource_spec` independently sizes CJ.
The persistent jobs profile uses `job_workspace_pvc`, `job_workspace_pvc_root`
and numeric UID/GID settings to mount only the assigned job/site subtree. Task
mode requires this profile; resident jobs use it only with
`persist_resident_workspaces: true`. CP's private workspace claim is never mounted
in CJ. The [task execution design](task_worker_lifecycle.md) contains the complete
control, resource, settlement and retention contract; the
[Kubernetes operator guide](../user_guide/admin_guide/deployment/kubernetes_task_launcher.rst)
contains deployment instructions.

The `local/study_runtime.yaml` file is re-read on every launch, so edits (including
referenced pod template files) take effect on the next job.

Study-specific configuration:

- `local/study_runtime.yaml`: all study runtime config — datasets, env, secret-backed env vars and mounts, site default job image (`container.image`; a job-supplied image wins), and per-study pod template — comes from the one file. If typed entries are configured and a multi-container template has no main container marked with the `nvflare_job` sentinel, the launch fails rather than falling back to the first container.

When a Pod template is used, `workspace-job` and `startup-kit` remain launcher-owned reserved names. Any same-named template `spec.volumes` or selected job-container `volumeMounts` are replaced by the launcher-generated `emptyDir` workspace and startup-kit Secret mounts. Other named template volumes and mounts are preserved.

**Event registration** — unconditional (site policy, not job config):

```python
def handle_event(self, event_type, fl_ctx):
    if event_type == EventType.BEFORE_JOB_LAUNCH:
        add_launcher(self, fl_ctx)
```

### 4.4 Slurm Launcher

`ClientSlurmJobLauncher` and `ServerSlurmJobLauncher` return a manager-backed `SlurmJobHandle`. One manager per
parent submits, monitors, and cancels scheduler allocations. Its live-handle map prevents duplicate submissions
within that parent. A launch succeeds only when `sbatch --parsable` returns exactly one job ID; otherwise it removes
the transient job artifacts and reports failure.

The deploy tool prepares the appropriate client or server launcher directly in the shared workspace selected by
`--output`. Bootstrap validates the workspace and required Slurm accounting service. Apptainer and Pyxis are single-node;
multi-node allocations require bare mode and application-owned fan-out.

See [`slurm_job_launcher_design.md`](slurm_job_launcher_design.md) for the design and
`docs/user_guide/admin_guide/deployment/slurm_job_launcher.rst` for operator configuration.

---

## 5. Object-Oriented Design Summary

### 5.1 Full Class Hierarchy

```
JobHandleSpec (ABC)
├── ProcessHandle          (wraps ProcessAdapter / subprocess.Popen)
├── DockerJobHandle        (wraps Docker container + terminal_state pattern)
├── K8sJobHandle           (wraps CoreV1Api + pod name + terminal_state pattern)
└── SlurmJobHandle         (manager-backed live scheduler allocation)

JobLauncherSpec (FLComponent, ABC)
├── ProcessJobLauncher     (abstract: get_command)
│   ├── ServerProcessJobLauncher
│   └── ClientProcessJobLauncher
├── DockerJobLauncher      (abstract: get_module_args)
│   ├── ServerDockerJobLauncher
│   └── ClientDockerJobLauncher
├── K8sJobLauncher         (abstract: get_module_args)
│   ├── ServerK8sJobLauncher
│   └── ClientK8sJobLauncher
└── SlurmJobLauncher
    ├── ServerSlurmJobLauncher
    └── ClientSlurmJobLauncher
```

### 5.2 Design Patterns

**Strategy Pattern** — Each launcher is a strategy for running jobs. The engine programs against `JobLauncherSpec`; the concrete strategy is determined by site configuration.

**Template Method Pattern** — Each base launcher implements `launch_job()` with a fixed algorithm, delegating the variable part to an abstract hook:

| Base Launcher | Abstract hook | Returns |
|---------------|---------------|---------|
| `ProcessJobLauncher` | `get_command(job_meta, fl_ctx)` | Shell command string |
| `DockerJobLauncher` | `get_module_args(job_args)` | `{flag: value}` dict |
| `K8sJobLauncher` | `get_module_args(job_id, fl_ctx)` | `{flag: value}` dict |
| `SlurmJobLauncher` | `get_module_args(job_args)` | Structured argument tuple |

**Observer Pattern** — Launchers register for `BEFORE_JOB_LAUNCH` through the `FLComponent` event system. Decouples launcher registration from the engine's control flow.

---

## 6. Comparison: Process vs Docker vs Kubernetes vs Slurm

| Aspect | Process | Docker | Kubernetes | Slurm |
|--------|---------|--------|------------|-------|
| **Execution unit** | OS subprocess | Docker container | K8s Pod | Slurm batch allocation |
| **Isolation** | Shared host env | Per-job image; own env | Per-job image; pod isolation | Apptainer sandbox, trusted Pyxis, or trusted bare process |
| **Image required** | No | Job/study image | Job/study image | Job/study/site image for container backends |
| **Workspace access** | Direct filesystem | Host bind mount | PersistentVolumeClaims | Shared POSIX filesystem; explicit binds in container modes |
| **Data access** | Direct filesystem | Study host-path binds | Study PVC mounts | Validated study host-path binds in container modes |
| **PARENT_URL** | Local parent | Docker DNS rewrite | Prepared comm config | Runtime compute-reachable `parent_host:internal_port` rewrite |
| **GPU config** | `GPUResourceManager` / `CUDA_VISIBLE_DEVICES` | `device_requests` | `nvidia.com/gpu` limit | `--gres=gpu:N` from flat total/topology |
| **Resource manager** | `GPUResourceManager` | `GPUResourceManager` with NVFlare GPU reservations; `PassthroughResourceManager` without reservations | `PassthroughResourceManager` | `PassthroughResourceManager`; Slurm enforces allocation |
| **Start verification** | None | Container running timeout | Pod pending/stuck detection | Parsed submission ID plus pending timeout |
| **Terminate** | Process signals | Stop/remove container | Delete pod | Exact-marker/UID verification then retried `scancel` |
| **Command format** | Shell-derived process argv | Container argv list | Pod command/args | Structured Slurm CLI argv plus generated batch script |
| **Dependencies** | stdlib only | Docker SDK/daemon | Kubernetes SDK/API | Slurm CLI; selected compute backend |
| **Typical use** | Simulator, single-machine POC | Isolated jobs on VM/bare metal | Kubernetes cluster | Scheduler-native HPC deployment |

---

## 7. Resource Management

The [Docker GPU policy table](docker_job_launcher_design.md#resource-management) compares Process, both Docker policies, and Kubernetes/Slurm, including the required consumers and GPU waiting behavior.

### 7.1 PassthroughResourceManager

`PassthroughResourceManager` always approves resource requests and performs no local tracking. Docker without NVFlare GPU reservations forwards GPU requests to Docker without GPU capacity waiting or exclusivity. Kubernetes/Slurm delegate resource acquisition and queuing to their cluster schedulers. Passthrough configurations require no resource consumer because their allocations are empty.

| Method | Behavior |
|--------|----------|
| `check_resources()` | Always returns `(True, <token>)`. |
| `cancel_resources()` | No-op. |
| `allocate_resources()` | Returns `{}`. |
| `free_resources()` | No-op. |

### 7.2 GPUResourceManager `ignore_host` flag

`GPUResourceManager(ignore_host=True)` skips the startup check that validates declared GPUs against host hardware. Useful in K8s where the NVFlare process may run on a CPU node.

---

## 8. Sequence Diagram

```
  Parent                  fed_utils              Launcher                Handle
    │                        │                      │                      │
    │  get_job_launcher()    │                      │                      │
    │───────────────────────>│                      │                      │
    │                        │  fire BEFORE_JOB_LAUNCH                     │
    │                        │─────────────────────>│                      │
    │                        │                      │ add_launcher(self)   │
    │                        │<─────────────────────│ (always, site policy)│
    │    return launcher     │                      │                      │
    │<───────────────────────│                      │                      │
    │                        │                      │                      │
    │  launcher.launch_job(job_meta, fl_ctx)        │                      │
    │─────────────────────────────────────────────->│                      │
    │                        │                      │  create exec unit    │
    │                        │                      │─────────────────────>│
    │  publish_job_handle(handle)  (a launcher that waits)                 │
    │<──────────────────────────────────────────────│                      │
    │  track the handle      │                      │  wait for the runtime│
    │                        │                      │─────────────────────>│
    │  return handle         │                      │                      │
    │<──────────────────────────────────────────────│                      │
    │  [helper thread] handle.wait()                │                      │
    │─────────────────────────────────────────────────────────────────────>│
    │                                               │        blocks/polls  │
    │  (stop, at its kill deadline) handle.terminate()                     │
    │─────────────────────────────────────────────────────────────────────>│
    │  (after wait() returned) handle.poll() → exit code                   │
    │<─────────────────────────────────────────────────────────────────────│
```

"Parent" is the job admission of the server or the monitor thread of a run on a client site. Sections 3.3 and 3.4
give the thread and the condition of each call.

---

## 9. Configuration

Each site configures exactly one launcher in `resources.json` (or `local/resources.json` for local overrides). The configured launcher handles all jobs on that site.

### 9.1 Process Launcher (default)

```json
{
  "id": "job_launcher",
  "path": "nvflare.app_common.job_launcher.client_process_launcher.ClientProcessJobLauncher",
  "args": {}
}
```

### 9.2 Docker Launcher

```json
{
  "id": "job_launcher",
  "path": "nvflare.app_opt.job_launcher.docker_launcher.ClientDockerJobLauncher",
  "args": {
    "workspace": "/host/path/to/workspace",
    "network": "nvflare-network",
    "timeout": 30,
    "default_job_container_kwargs": {"shm_size": "8g"},
    "default_job_env": {"NCCL_P2P_DISABLE": "1"}
  }
}
```

See [docker_job_launcher_design.md](docker_job_launcher_design.md) for the full deployment guide including `start_docker.sh`, Docker network setup, and `study_runtime.yaml`.

### 9.3 Kubernetes Launcher

```json
{
  "id": "job_launcher",
  "path": "nvflare.app_opt.job_launcher.k8s_launcher.ClientK8sJobLauncher",
  "args": {
    "config_file_path": "/path/to/kubeconfig",
    "workspace_pvc": "nvflare-workspace-pvc",
    "workspace_mount_path": "/var/tmp/nvflare/workspace",
    "timeout": 120,
    "namespace": "nvflare"
  }
}
```

Study datasets are configured in the site-local `local/study_runtime.yaml`, which is auto-discovered and needs no launcher argument. For K8s, each dataset `source` is a trusted PVC claim name that is inserted into the pod manifest; for Docker it is a trusted host path. Site operators should validate these site-local values before running jobs.

```yaml
format_version: 2
studies:
  default:
    datasets:
      training: {source: default-data-pvc, mode: ro}
  study-alpha:
    datasets:
      training: {source: alpha-training-pvc, mode: ro}
      output: {source: alpha-output-pvc, mode: rw}
```

### 9.4 Slurm Launcher

Do not hand-author the Slurm launcher component. `nvflare deploy prepare` writes the client or server launcher and
`PassthroughResourceManager` directly into the runtime workspace selected by `--output`. See
`docs/user_guide/admin_guide/deployment/slurm_job_launcher.rst` for public configuration.

---

## 10. Future Improvements

1. **Unified cleanup** — Standardize cleanup policy (auto-remove on exit, configurable retention for debugging) across Docker and K8s handles.

2. **Consistent timeout policy** — The Process launcher has no start timeout. Docker and K8s launchers both call `enter_states` with a configurable timeout.

3. **`ContainerJobLauncher` base class** — If Docker and Kubernetes acquire enough common behavior, extract a base
with `_run_container()` / `_get_status()` / `_stop_container()` as the runtime-specific interface. Slurm remains a
scheduler-native strategy rather than a subclass of the Docker launcher.

4. **Observability** — Add optional `get_info()` to `JobHandleSpec` so the engine can log launcher-specific details (pod name, namespace, PID, container ID, or Slurm job ID) for debugging.

5. **Orphaned workload recovery** — No launcher looks for workloads that survived a restart of their parent. A
surviving job process ends its own run when it reaches the restarted parent and is told that it is not tracked
(section 3.6); one that cannot reach the parent is not cleaned up. A future common policy could add optional
discovery and cleanup.
