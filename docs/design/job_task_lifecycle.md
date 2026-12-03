# Job and Task Lifecycle (as implemented)

Status: descriptive. This document says what the code does from the submission of a job to its stored
final status, and how a task travels between the processes of a job. The decisions behind this shape
are recorded in [job_task_lifecycle_simplification.md](job_task_lifecycle_simplification.md).

Four kinds of process take part in a job. The names below are used throughout:

- **server parent**: the long-lived server process of the federation. It holds the job store, admits
  jobs and decides their final status.
- **server job**: the process that runs the server side of one job (its workflows). The server parent
  launches one for each job.
- **client parent**: the long-lived process of a client site.
- **client job**: the process that runs one job on one client site. The client parent launches it.

"Job process" means a server job or a client job, and "its parent" the process that launched it. A
"site" is a client site. A "participant" of a job is a scheduled site that deployed the app of the
job.

Evidence is given as `file::name`, where `file` is one of the short names below and `name` is a
function, class, method or constant of that file.

| Short name | File |
| --- | --- |
| `job_runner.py` | `nvflare/private/fed/server/job_runner.py` |
| `job_record.py` | `nvflare/private/fed/server/job_record.py` |
| `job_admission.py` | `nvflare/private/fed/server/job_admission.py` |
| `job_archive.py` | `nvflare/private/fed/server/job_archive.py` |
| `job_roster.py` | `nvflare/private/fed/server/job_roster.py` |
| `parent_link.py` | `nvflare/private/fed/server/parent_link.py` |
| `fed_server.py` | `nvflare/private/fed/server/fed_server.py` |
| `server_engine.py` | `nvflare/private/fed/server/server_engine.py` |
| `server_runner.py` | `nvflare/private/fed/server/server_runner.py` |
| `server_commands.py` | `nvflare/private/fed/server/server_commands.py` |
| `server_command_agent.py` | `nvflare/private/fed/server/server_command_agent.py` |
| `server_app_runner.py` | `nvflare/private/fed/server/server_app_runner.py` |
| `client_manager.py` | `nvflare/private/fed/server/client_manager.py` |
| `job_cmds.py` | `nvflare/private/fed/server/job_cmds.py` |
| `server/training_cmds.py` | `nvflare/private/fed/server/training_cmds.py` |
| `server_deployer.py` | `nvflare/private/fed/app/deployer/server_deployer.py` |
| `runner_process.py` | `nvflare/private/fed/app/server/runner_process.py` |
| `end_cause.py` | `nvflare/private/fed/utils/end_cause.py` |
| `app/utils.py` | `nvflare/private/fed/app/utils.py` |
| `job_process_cleanup.py` | `nvflare/private/fed/app/job_process_cleanup.py` |
| `defs.py` | `nvflare/private/defs.py` |
| `job_def_manager.py` | `nvflare/apis/impl/job_def_manager.py` |
| `job_scheduler.py` | `nvflare/app_common/job_schedulers/job_scheduler.py` |
| `wf_comm_server.py` | `nvflare/apis/impl/wf_comm_server.py` |
| `task_manager.py` | `nvflare/apis/impl/task_manager.py` |
| `client_executor.py` | `nvflare/private/fed/client/client_executor.py` |
| `client_engine.py` | `nvflare/private/fed/client/client_engine.py` |
| `client_runner.py` | `nvflare/private/fed/client/client_runner.py` |
| `client_app_runner.py` | `nvflare/private/fed/client/client_app_runner.py` |
| `communicator.py` | `nvflare/private/fed/client/communicator.py` |
| `admin_commands.py` | `nvflare/private/fed/client/admin_commands.py` |
| `client/training_cmds.py` | `nvflare/private/fed/client/training_cmds.py` |
| `scheduler_cmds.py` | `nvflare/private/fed/client/scheduler_cmds.py` |
| `worker_process.py` | `nvflare/private/fed/app/client/worker_process.py` |
| `simulator_runner.py` | `nvflare/private/fed/app/simulator/simulator_runner.py` |
| `mpm.py` | `nvflare/fuel/f3/mpm.py` |
| `job_launcher_spec.py` | `nvflare/apis/job_launcher_spec.py` |

## 1. Processes, threads and channels

| Process | Main objects | Threads that matter |
| --- | --- | --- |
| Admin | `Session` of the FLARE API or the CLI | caller thread |
| Server parent | `FederatedServer`, `ServerEngine`, `JobRunner` with its `JobRegistry` and `JobAdmission`, scheduler, job store | `job-admission` (takes queued jobs to running job processes); `job-finalizer` (applies the deadlines of the job records); `job-close` (closes one job after the other); one `sj-watch-<job id>` for each launched server job (waits for its exit); one `sj-terminate-<job id>` for each kill; the client sweep (every 5 s); cell callback threads (admin commands, client heartbeats, client outcome messages, `quit`, requests of the server jobs) |
| Server job, one for each job | `FederatedServer` with a `ProcessEndCause` and a `ParentLink`, `ServerRunner`, controllers, one `WFCommServer` for each workflow, one `JobRoster` | MainThread (boot, hello, then the probe of the parent every 3 s and the terminal report); `run_engine` (runs `ServerRunner.run`, that is the workflows and the end sequence); `wf_task` for each workflow (task monitor, 0.2 s); `job_roster` (turns expired suspicions into losses, fires the site events); `parent_monitor` (1 s); cell callback threads (task requests, commands of the parent) |
| Client parent, one for each site | `FederatedClient`, `ClientEngine`, `JobExecutor` | heartbeat thread (10 s; it only records stop requests); one `cj-monitor-<job id>` for each run (launches, supervises, replaces and releases the client job); `cj-wait-<job id>` and `cj-terminate-<job id>` (one blocking launcher call each); cell callback threads (`deploy`, `start_job`, `abort`, `delete_run`, `notify_job_status`) |
| Client job, one for each job and site | `ClientAppRunner` with a `ProcessEndCause`, `ClientRunner`, executors | MainThread (boot, sync, task loop, end-run events); job heartbeat thread; `parent_monitor` (1 s); `cp_reannounce` after a reconnection to the parent; cell callback threads |
| Task worker (only with `execution_lifetime: "task"`) | one task attempt | section 9.5 |

Evidence: `job_runner.py::JobRunner.start`, `job_admission.py::JobAdmission.start`,
`job_runner.py::JobRunner._start_watcher`, `job_runner.py::JobRunner._start_terminate`,
`fed_server.py::BaseServer.client_cleanup`, `fed_server.py::FederatedServer._supervise_run`,
`fed_server.py::FederatedServer.start_run`, `job_roster.py::JobRoster.start`,
`client_executor.py::JobExecutor.start_app`, `client_executor.py::JobExecutor._supervise`,
`client_executor.py::JobExecutor._start_cancel_if_due`,
`client_app_runner.py::ClientAppRunner._on_cell_connected`.

```mermaid
flowchart TB
    Admin["Admin"]
    subgraph server["Server site"]
        SrvParent["Server parent"]
        SrvJob["Server job"]
    end
    subgraph client["Client site, one for each site"]
        CliParent["Client parent"]
        CliJob["Client job"]
    end
    Admin -->|"1 admin commands"| SrvParent
    SrvParent -->|"2 launch, abort, queries"| SrvJob
    SrvJob -->|"3 hello, probe, terminal report"| SrvParent
    SrvParent -->|"4 check, deploy, start, abort, delete run"| CliParent
    CliParent -->|"5 heartbeat with job ids, outcome message"| SrvParent
    CliParent -->|"6 launch, abort, queries"| CliJob
    CliJob -->|"7 STARTED, READY, STOPPED"| CliParent
    CliJob -->|"8 tasks, sync, task check, job heartbeat"| SrvJob
    SrvJob -->|"9 end_run"| CliJob
    CliJob -.->|"10 get_clients after a failed sync"| SrvParent
```

| # | From, to | Cell channel | Messages |
| --- | --- | --- | --- |
| 1 | Admin to server parent | admin (HCI) | `submit_job`, `abort_job`, `delete_job`, `shutdown`, `restart`, queries |
| 2 | Server parent to server job | launcher, then `server_command` | `abort` with a `reason` header, sent without waiting for the reply; queries (`get_run_info`, `show_stats`, `get_errors`, `reset_errors`, `configure_job_log`, `app_command`) |
| 3 | Server job to server parent | `server_parent_listener` | `get_clients` (the hello), `heartbeat` (the probe), `update_run_status` (the terminal report). Each is a request whose reply can carry a stop |
| 4 | Server parent to client parent | `admin` | `scheduler.check_resource`, `train.deploy`, `train.start_job`, `train.abort`, `train.delete_run`, `scheduler.cancel_resource` |
| 5 | Client parent to server parent | `task` | `register`, `heart_beat` (lists the jobs of the site; the reply can carry `abort_jobs`), `report_job_failure` (the outcome message of a run, sent for every run, also a completed one), `quit` |
| 6 | Client parent to client job | launcher, then `client_command` | `abort` with a `reason`, queries |
| 7 | Client job to client parent | `admin` | `train.notify_job_status` with `STARTED`, `READY` or `STOPPED`; `STOPPED` is the terminal report. Each is acknowledged |
| 8 | Client job to server job | `server_command` and `aux_communication` | `get_task`, `submit_update`; `__sync_runner__`, `__task_check__`, `__job_heartbeat__` |
| 9 | Server job to client job | `aux_communication` | `__end_run__` |
| 10 | Client job to server parent | `server_parent_listener` | `get_clients`, only after the sync budget ran out (section 4.2) |

Notes on the wire:

- The task and aux traffic of a client job goes to the job cell of its parent in the client hierarchy:
  `server.<job id>` (the server job) for a top-level client, the client job of the parent client
  otherwise (`client_runner.py::ClientRunner._determine_parent_target`). The diagrams in this document
  show the flat case.
- Ad hoc connections are off by default, so the traffic between a client job and the server job is
  forwarded by the cell of the server parent. No handler of the server parent runs for it.
- A client job opens a connection to the server besides the one to its client parent; a server job
  connects to the internal listener of the server parent
  (`job_admission.py::launch_server_job`, `client_app_runner.py::ClientAppRunner.start_run`).
- Sent without waiting for a reply: the `abort` of a parent to its job process, `train.abort` and
  `train.delete_run`, the `__end_run__` of the server job, the `__job_heartbeat__` of a client job.
  Every one of them has a repeating or acknowledged counterpart: the stop in the reply to the next
  probe, `abort_jobs` in the reply to the next client heartbeat, the `__end_run__` task.
- A request of a job process to its parent carries the version of the job process in its first
  message. The versions must agree in `major.minor`
  (`job_runner.py::JobRunner.on_sj_hello`, `client_executor.py::JobExecutor.notify_job_status`).

## 2. Where the state lives

The stored status of a job is coarse. What the server parent knows about a job that it works on is
in one record. The other processes each hold the state of their own run.

| Owner | State | Meaning | Writers |
| --- | --- | --- | --- |
| Job store | meta `status` | the status that users see (`RunStatus`) | section 3 |
| Job store | meta `end_cause` | why the job ends: `status`, `reason`, `source`, `time` | the thread that set the cause, before anything is told to stop (section 6) |
| Job store | meta `sj_exit` | how the server job exited: `code`, `time`, `presumed`, `post_run_error` | the exit watcher; the close worker |
| Job store | meta `archive` | how far the workspace archive got: `state` (`none`, `stored`, `done`, `skipped`, `failed`) and `detail` | the claim (`none`), the close worker |
| Job store | meta `job_clients` | the participants, written at deploy | job admission |
| Server parent | `JobRegistry`: one `JobRecord` for each job from its claim until it is retired | admission step, sites with their state and liveness, end cause and whether it is stored, server job handle with its kill deadlines, exit, report, close progress | `JobRegistry.apply(job_id, event)` only, under one lock |
| Server parent | `JobRunner._unreconciled` | jobs that may be stored as unfinished without a record (section 13) | admission thread |
| Server parent | `ClientManager` | the session of each registered site (token), the disabled sites | register, heartbeat, the client sweep, admin commands |
| Server parent | scheduler `scheduled_jobs` | jobs that hold a concurrency slot (`max_jobs`) | `JOB_STARTED`, `JOB_COMPLETED`, `JOB_ABORTED` events |
| Server job | `ProcessEndCause` | why this process ends its run: set once, exists before the runner | section 6 |
| Server job | `ServerRunner.status` (`init`, `started`, `done`), `abort_signal`, `current_wf` | run phase, gate for client requests | section 8.2 |
| Server job | `JobRoster` | the participants, by name, with what the parent states about each and when a site was lost | answers of the parent to the hello and the probes; requests of the client jobs |
| Server job | `WFCommServer`: `_tasks`, `_client_task_map`, the completed assignments | task state, one set for each workflow | section 9 |
| Client parent | `JobExecutor.runs[job]`: one `_Run` with its current `_Execution` | stop request, report of the client job, launcher handle, restart count | section 8.3 |
| Client job | `ProcessEndCause`, `run_abort_signal`, `running_tasks` | why the run ends; the one loop control | section 8.4 |

A record changes in one way. A thread that learns something about a job (an admin command, a message
of the server job or of a site, the exit of the server job, a deadline) applies one event to the
record. The record takes the state step under the registry lock, derives what follows from the new
state, and returns a reply and a list of effects. The caller carries out the effects with no lock
held: the write of the end cause, the stop messages, the start of the exit watcher, the kill. Nothing
in `job_record.py` does I/O, sends a message or starts a thread.

Readers get a `RecordView`, a copy taken under the lock. A record has no stored phase: its phase is
derived (section 8.1).

Evidence: `job_record.py::JobRegistry.apply`, `job_record.py::JobRegistry._settle`,
`job_record.py::RecordView`, `job_runner.py::JobRunner._dispatch`, `job_runner.py::JobRunner._run`,
`job_record.py::EndCause.to_meta`, `job_record.py::SJExit.to_meta`, `job_archive.py::archive_meta`.

## 3. Persisted job status (`RunStatus`)

```mermaid
stateDiagram-v2
    state "FINISHED:CAN_NOT_SCHEDULE" as CANT
    state "FINISHED:ABORTED" as ABORTED
    state "FINISHED:*" as FINAL
    state "FINISHED:ABANDONED or the stored end cause" as BOOT

    [*] --> SUBMITTED: submit_job or clone_job
    SUBMITTED --> CANT: scheduler gives up, or invalid job id
    SUBMITTED --> ABORTED: abort of a queued job
    SUBMITTED --> DISPATCHED: claim
    DISPATCHED --> RUNNING: commit
    DISPATCHED --> FINAL: close of a job that ended before the commit
    RUNNING --> FINAL: close
    DISPATCHED --> BOOT: found at server start
    RUNNING --> BOOT: found at server start
```

Every status write after the creation of a job is a compare-and-set
(`job_def_manager.py::SimpleJobDefManager.transition_status`): the status is written only when the
stored one is among the expected ones, and the call says whether it wrote. All read-modify-writes of
a job meta and the decision to delete a job are serialized by one lock of the job manager
(`job_def_manager.py::SimpleJobDefManager._mutate_meta`). The keys `job_id`, `status`, `start_time`
and `duration` are written only together with the status; a plain meta update that carries one of
them is refused. A finished status never changes and no job returns to `SUBMITTED`.

| Transition | Writer | Thread |
| --- | --- | --- |
| stored as `SUBMITTED` | `job_def_manager.py::SimpleJobDefManager.create`, `clone` | admin command |
| `SUBMITTED` to `FINISHED:CAN_NOT_SCHEDULE` | `job_scheduler.py::DefaultJobScheduler.schedule_job` (attempt limit reached, or the job cannot be scheduled); `job_def_manager.py::SimpleJobDefManager._end_job_with_invalid_id` | `job-admission` |
| `SUBMITTED` to `DISPATCHED`, with the claim meta | `job_admission.py::JobAdmission._admit` | `job-admission` |
| `DISPATCHED` to `RUNNING` | `job_admission.py::JobAdmission._commit` | `job-admission` |
| `DISPATCHED` or `RUNNING` to the final status | `job_runner.py::JobRunner._close_one` | `job-close` |
| `SUBMITTED` to `FINISHED:ABORTED` | `job_runner.py::JobRunner.request_stop`; `job_admission.py::JobAdmission._stop_queued_job` for a stop that reached a claim that then failed | admin command; `job-admission` |
| `DISPATCHED` or `RUNNING` to `FINISHED:ABANDONED` or to the stored end cause, for a job that no record tracks | `job_runner.py::JobRunner._reconcile_one` | main thread at server start; `job-admission` (retry); admin command (abort of such a job) |

Facts that are easy to miss:

- `DISPATCHED` is written at the claim, before anything is deployed. The claim also resets the keys
  of one run: `end_cause` and `sj_exit` to `None`, `archive` to `none`
  (`job_admission.py::claim_meta`).
- A deploy or start failure is final: the job ends `FINISHED:FAILED_TO_RUN`, it is not queued again.
- `RUNNING` covers the run and everything after it until the final status is stored: the end
  sequence of the server job, the wait for the client reports, the archive (section 5).
- `duration` is computed when the final status is written, from the time of the `RUNNING` write.
  `FINISHED:ABANDONED` gets no `duration`.
- `delete_job` deletes a stored job unless its status is `DISPATCHED` or `RUNNING` at the moment of
  the delete; the check and the removal exclude every other meta write of that job
  (`job_def_manager.py::SimpleJobDefManager.delete`, `job_cmds.py::JobCommandModule.delete_job`). A
  queued job that is deleted while job admission claims it makes the claim fail; admission drops it
  and goes on.
- A submitted `meta.json` cannot set the keys that the server owns: server-owned job meta keys are
  no longer accepted from submitted jobs.

## 4. Happy path

### 4.1 Submit to RUNNING

Job admission is one thread. It sleeps until it is woken (a job was stored, a site registered or
came back, a job was published) and admits one job in each pass.

```mermaid
sequenceDiagram
    autonumber
    actor Admin
    participant SrvParent as Server parent
    participant Store as Job store
    participant CliParent as Client parent (each site)
    participant SrvJob as Server job
    participant CliJob as Client job
    Admin->>SrvParent: submit_job (zip upload)
    SrvParent->>Store: validate, create job, status SUBMITTED
    SrvParent-->>Admin: job id
    Note over SrvParent: job-admission is woken
    SrvParent->>Store: get_jobs_to_schedule
    SrvParent->>CliParent: scheduler.check_resource (15 s)
    CliParent-->>SrvParent: resources ok, reservation token
    Note over SrvParent: record created (step CLAIM)
    SrvParent->>Store: claim: SUBMITTED to DISPATCHED
    SrvParent->>SrvParent: deploy the server app, issue the job credentials
    SrvParent->>CliParent: train.deploy with the app
    CliParent-->>SrvParent: deployed
    SrvParent->>Store: job_clients
    SrvParent->>SrvJob: launch through the job launcher
    Note over SrvParent: exit watcher started
    SrvParent->>CliParent: train.start_job with the reservation token (20 s)
    CliParent->>CliJob: register the run, launch on the monitor thread
    CliParent-->>SrvParent: launch accepted
    SrvParent->>Store: commit: DISPATCHED to RUNNING
    SrvParent->>SrvParent: fire JOB_STARTED
```

Evidence: `job_cmds.py::JobCommandModule.submit_job`, `job_admission.py::JobAdmission._loop`,
`job_admission.py::JobAdmission._pass`, `job_admission.py::JobAdmission._admit`,
`job_scheduler.py::DefaultJobScheduler.schedule_job`, `job_admission.py::deploy_job`,
`job_admission.py::launch_server_job`, `server_engine.py::ServerEngine.start_client_job`,
`job_admission.py::JobAdmission._commit`, `scheduler_cmds.py::StartJobProcessor`,
`client_executor.py::JobExecutor.start_app`.

The steps, each of which ends with one event to the record whose reply is the next step:

1. **Claim.** The record enters the registry first, then the status is written. A stop that arrives
   in between finds the record. When the write fails (the job was aborted or deleted meanwhile) the
   record is dropped and the reservations are canceled.
2. **Deploy.** The server app is unpacked and verified, the job credentials are issued, and each
   scheduled site that the apps name is asked to deploy. A site that is not registered, does not
   answer or answers with an error is a failed site. The job goes on without the failed sites when
   its site policy allows (`min_sites`, required sites, at least one site left;
   `job_roster.py::check_site_policy`); otherwise it ends `FINISHED:FAILED_TO_RUN`.
3. **Launch of the server job.** The reservations of the failed sites are canceled, `JOB_DEPLOYED` is
   fired and the launcher is called. A launcher that waits for its runtime to come up makes the
   handle known before that wait (`job_launcher_spec.py::publish_job_handle`), so a stop can reach
   the runtime while the launch call is in flight. When the call returns, the handle is polled once:
   a handle that already ended gives the job its exit at once, without a watcher.
4. **Start of the client jobs.** Each participant that is deployed and not lost gets
   `train.start_job`. An OK reply means that the launch is accepted (section 8.3). An error reply
   makes the site lost for the job (`start_failed`); no reply makes it suspected (`start_no_reply`)
   and counts against the site policy like a loss. The same site policy as at deploy decides; a site
   that rejected the job as unsafe always fails the start. A participant that the job lost while the
   server job was launched (for example a disabled site) is not asked to start: it stays deployed,
   counts as lost for the start policy, its reservation is canceled at the commit and it gets
   `train.delete_run` at the close.
5. **Commit.** The reservations of the sites that did not start are canceled, `RUNNING` is written
   and `JOB_STARTED` is fired. The scheduler takes its slot on that event. A server job that reports
   `COMPLETED` while it is launched leads to the commit without step 4. Either way, each participant
   that is still deployed, without a client job, is marked `disabled` in the resource statistics of
   the job.

A step that raises, a site policy that is violated and a stop request that reached the record all
turn the next step into the **unwind**: the open reservations are canceled, and the run folder with
the job credentials is removed when no server job was launched. The record then ends like any other
(section 5). What had been started is stopped by the rules of section 10: the stop messages do not
wait for the unwind.

Other details:

- A pass admits nothing while no site is registered, while the scheduler has no free slot
  (`max_jobs`: 1 in code, 4 in a provisioned server), and once admission was closed by a shutdown.
- Scheduler results for one candidate: scheduled; not now (the job stays `SUBMITTED`, with a backoff
  of 10 s doubling to 600 s); never (`FINISHED:CAN_NOT_SCHEDULE`: after 10 attempts, or at once for a
  job that can never be scheduled, for example one without a deploy map).
- A server job that reports `COMPLETED` while its launch call is still in flight is committed
  without its client jobs and closed as completed.
- The start warning of the server parent names the sites that did not start:
  `start job (<id>): N of M client(s) did not start the job: ...`.

### 4.2 Both job processes boot, sync and run tasks

```mermaid
sequenceDiagram
    participant SrvParent as Server parent
    participant SrvJob as Server job
    participant CliParent as Client parent
    participant CliJob as Client job
    Note over SrvJob: boot, job cell server.JOBID with the command agent, job config
    SrvJob->>SrvParent: hello: get_clients with its version
    SrvParent-->>SrvJob: participants, their session tokens, roster (or a stop)
    Note over SrvJob: ServerRunner created, run_engine thread started
    SrvJob->>SrvJob: fire START_RUN, roster thread started, workflow 1
    loop every 3 s, MainThread
        SrvJob->>SrvParent: probe: heartbeat with its roster version
        SrvParent-->>SrvJob: nothing, a newer roster, or a stop
    end
    Note over CliJob: boot, job cell, job config, command agent
    CliJob->>CliParent: notify_job_status STARTED, with launch id and version
    CliParent-->>CliJob: accepted
    CliJob->>SrvJob: sync_runner (2 s for each try, 60 s budget)
    SrvJob-->>CliJob: ok
    CliJob->>CliJob: fire ABOUT_TO_START_RUN, START_RUN
    CliJob->>CliParent: notify_job_status READY
    loop client job MainThread until the run abort signal
        CliJob->>SrvJob: get_task
        SrvJob-->>CliJob: assignment, or try again, or end_run
        CliJob->>CliJob: execute the task
        CliJob->>SrvJob: task_check, then submit_update
        SrvJob-->>CliJob: receipt
    end
    loop every 10 s
        CliJob-)SrvJob: job_heartbeat (no reply)
        CliParent->>SrvParent: heart_beat with job ids
        SrvParent-->>CliParent: reply, may carry abort_jobs
    end
```

Evidence: `runner_process.py::main`, `fed_server.py::FederatedServer.create_job_cell`,
`server_app_runner.py::ServerAppRunner.start_server_app`, `parent_link.py::ParentLink.hello`,
`fed_server.py::FederatedServer._listen_command`, `job_record.py::JobRegistry._sj_hello`,
`server_engine.py::ServerEngine.set_job_participants`, `fed_server.py::FederatedServer.start_run`,
`worker_process.py::main`, `client_app_runner.py::ClientAppRunner.start_run`,
`client_runner.py::ClientRunner.init_run`, `client_runner.py::ClientRunner._try_run`,
`communicator.py::Communicator.send_heartbeat`.

Details:

- The hello is the first request of a server job. It waits for the connection to the parent, then
  asks until the parent answers, with one budget of 30 s for both. The answer is one of: the
  participants; a stop (the job was stopped meanwhile, or the parent does not track this process), in
  which case there is no run; a rejection for a version that does not fit, in which case the job
  ends `FINISHED:FAILED_TO_RUN`.
- The participants that the server job gets are the sites that deployed the app, by name, whatever
  became of them since. Each carries a session token: the one of the session that the site holds
  when the hello is answered, else the one it held when the job was deployed to it
  (`fed_server.py::FederatedServer._session_tokens`).
- The `abort` command of the parent works from the moment the job cell exists: it needs no runner
  (`server_command_agent.py::ServerCommandAgent._abort`).
- `STARTED` means that the command channel of the client job is up, `READY` that the sync succeeded
  and `START_RUN` was fired. The client parent shows `STARTED` for both and resets its restart
  counter at `READY`.
- A client job waits for the connection to its parent before its first notification, so a normal
  boot loses no request. A reconnection to the parent repeats the last `STARTED` or `READY`: the
  parent on the other side may be a new process that does not know this client job.
- There is no readiness handshake between the server job and the client jobs. A client job that
  syncs late starts to pull. While the server job has no engine yet, a sync request is answered
  `SERVICE_UNAVAILABLE` and tried again.
- When the sync budget runs out, the client job asks the server parent `get_clients` once. The
  answer says whether the job still has a server job to work for
  (`job_runner.py::JobRunner.cj_may_run`). If not, the client job ends its run as completed
  (`run_ended`, "the server no longer runs this job for this site") without run events. Anything
  else is a boot failure: the client job reports `boot_failed` and exits with code 101, and the
  client parent may replace it (section 8.3).

### 4.3 Normal end

```mermaid
sequenceDiagram
    participant Store as Job store
    participant SrvParent as Server parent
    participant SrvJob as Server job
    participant CliParent as Client parent
    participant CliJob as Client job
    Note over SrvJob: last workflow returns, end cause COMPLETED is set
    par server side
        SrvJob->>SrvParent: terminal report: update_run_status (outcome, reason, detail)
        SrvParent->>Store: end_cause
        SrvParent-->>SrvJob: acknowledged
        SrvJob->>SrvJob: fire ABOUT_TO_END_RUN
        SrvJob-)CliJob: end_run (not waited for)
        SrvJob->>SrvJob: CHECK_END_RUN_READINESS (at most 5 s), fire END_RUN
        Note over SrvJob: resource handoff, result upload, stop cell, exit code 0
        SrvParent->>SrvParent: exit watcher: exit recorded
        SrvParent->>Store: sj_exit
    and client side, each site
        CliJob->>CliJob: end cause COMPLETED (run_ended), task loop left at once
        CliJob->>CliParent: terminal report: notify_job_status STOPPED
        CliParent-->>CliJob: accepted
        CliJob->>CliJob: ABOUT_TO_END_RUN, readiness (at most 5 s), END_RUN
        Note over CliJob: resource handoff, result upload, stop cell, exit code 0
        CliParent->>CliParent: monitor sees the exit, releases the run
        CliParent->>SrvParent: final outcome message with the resource report
        SrvParent->>SrvParent: site ENDED
    end
    Note over SrvParent: server job gone, final reports in or 60 s over: close
    SrvParent->>Store: resource statistics, archive, final status FINISHED COMPLETED
    SrvParent->>SrvParent: fire JOB_COMPLETED
    CliParent->>SrvParent: heart_beat
    SrvParent-->>CliParent: abort_jobs for a job that the site still lists after the grace
```

Evidence: `server_runner.py::ServerRunner.run`, `server_runner.py::ServerRunner._end_run`,
`fed_server.py::FederatedServer._supervise_run`, `parent_link.py::ParentLink.report_once`,
`job_runner.py::JobRunner.on_sj_report`, `job_runner.py::JobRunner._watch_sj`,
`client_runner.py::ClientRunner.run`, `client_app_runner.py::ClientAppRunner.report_end`,
`client_executor.py::JobExecutor._release`, `fed_server.py::FederatedServer.process_job_outcome`,
`job_runner.py::JobRunner._close_one`, `job_record.py::JobRecord.protects`.

Details:

- The server job reports as soon as its end cause is set, in parallel with its end sequence. The
  parent acknowledges the report only when the end cause is stored; otherwise it answers
  `SERVICE_UNAVAILABLE`, after at most 3 s, and the server job reports again 2 s later. Before it
  stops its cell, the server job repeats a report that is not acknowledged, for at most 30 s.
- The server job never waits for the client jobs. Its only client-facing waits are the readiness
  check and what the `END_RUN` handlers do themselves.
- A synced client job learns that the run is over from the `__end_run__` aux message, from a
  `get_task` reply that is the task `__end_run__` (when the message was lost), or from a stop of its
  client parent. The task loop waits on the run abort signal, so each of them takes effect at once.
- The client job reports `STOPPED` when the task loop is left, before any `END_RUN` handler runs,
  and repeats a report that was not answered before it archives and uploads its results.
- After a `COMPLETED` end the client jobs get `client_end_grace` (60 s) to end by themselves. Until
  then the server parent does not tell them to stop; a client job that still runs afterwards is
  named in `abort_jobs` on the next heartbeat of its site. `FINISHED:COMPLETED` therefore does not
  imply that every client job has exited.
- The close of a completed job waits for the final outcome messages of its sites only when resource
  statistics are collected for it, only for sites that can still send one, and not longer than the
  same 60 s (`job_record.py::JobRecord.awaits_final`). It ends as soon as the last one is in.
- Exit codes are covered in section 7.

## 5. What `RUNNING` hides: the end and the close of a job

For each job, in the server parent:

```mermaid
stateDiagram-v2
    [*] --> ADMISSION: claim
    ADMISSION --> RUNNING_PHASE: commit
    ADMISSION --> ENDING: end cause set (stop, failed start, report or exit of the server job)
    RUNNING_PHASE --> ENDING: end cause set (stop, report or exit of the server job)
    ENDING --> ENDING: cause stored, stop messages, kill deadline, exit recorded
    ENDING --> ARCHIVING: cause write finished, admission over, server job gone, client reports in or grace over
    ARCHIVING --> ARCHIVING: a close step failed, retry
    ARCHIVING --> DONE: final status stored
    DONE --> [*]: record retired
```

Evidence: `job_record.py::JobRecord.phase`, `job_record.py::JobRegistry._settle`,
`job_record.py::_can_close`, `job_runner.py::JobRunner._close_one`,
`job_record.py::JobRegistry._close_failed`, `job_record.py::JobRegistry._published`.

Ending:

- The end cause is written to the job meta by the thread that set it: three attempts, 0.5 s apart.
  Nothing that follows from the cause (stop message, kill, close) happens before that write has
  finished. When the write failed, everything goes on with the cause in memory. The write is
  repeated by the next stop request or report and once more by the close worker, and the publish
  writes the cause together with the final status.
- A live server job gets a kill deadline when the cause is set: `server_job_end_timeout` (300 s)
  after its own report, `server_job_stop_timeout` (30 s) after any other cause. A deadline is only
  ever moved earlier. At the deadline the handle is terminated on a thread of its own, and when no
  exit is seen for 30 s after that, the exit is presumed (`sj_exit.presumed`).
- A stop request for a job whose server job already reported moves the kill deadline to now: the
  process said that its run is over.
- The handle is never terminated before a deadline. After an exit that was observed, a job that was
  stopped by request gets one `terminate()` call as cleanup, because for a launcher that call also
  releases what the launch created.
- The exit watcher waits in `handle.wait()` and reads the exit code. A wait that raises is repeated
  after 1 s, doubling to 30 s.

Closing, on the one `job-close` thread, in the order in which the jobs became ready:

1. Prepare: a cause that is not stored yet is written once more.
2. Resource statistics, when they are collected for the job: the report that the server job left in
   the run folder is taken and the statistics of the job are finalized.
3. Archive: the job credential is removed from the run folder, the folders of the job are stored in
   the job store, and `archive: stored` is recorded.
4. Cleanup: the stored folders are removed, `archive: done`.
5. Publish: the final status is written with `end_cause`, `sj_exit` and `archive`, guarded by
   "the stored status is `DISPATCHED` or `RUNNING`".

Steps 2 to 4 run only for a job that has a workspace: a server job was launched, or the job was
taken over at server start (section 13). A close that raises is repeated after 1 s, doubling to
30 s. After 60 s of failures a step is given up, and one error line names it: when the workspace is
not stored yet, the job is published with `archive: failed` and its run folder is kept; when the
cleanup fails, the job is published with the stored archive and the folders are left on disk. The
publish is never given up. Repeating is safe: a job whose meta says `stored` is only cleaned up,
never archived again from folders that an earlier attempt may have partly removed.

After the publish, each part once: the message traffic of the job is retired, the resource
statistics are forgotten, `train.delete_run` goes to the scheduled sites that never got a client
job (they may hold the deployed app), the job events are fired and job admission is woken.

- `JOB_ABORTED` is fired for a job that was never committed `RUNNING`, and for one that ends
  `FINISHED:ABORTED`. `JOB_COMPLETED` is fired for every job that was committed `RUNNING`. Each
  event is fired on a context of its own that carries the job id. The scheduler frees its slot on
  either. `JOB_CANCELLED` is not fired.
- The record of a completed job is kept after the publish until the client grace is over, while a
  site is still protected; any other record is retired at once.
- A failure in the close of one job is recorded on that job and does not stop the worker.
- The finalizer sleeps until the next deadline of any record; it has no poll period.

## 6. How the final status is decided

The final status of a job is the status of its end cause. The end cause is set once: by whatever
happens first. Nothing changes it afterwards.

| Source (`end_cause.source`) | Set when | Status |
| --- | --- | --- |
| `admin_abort` | `abort_job` of a job that has no cause yet | `FINISHED:ABORTED` |
| `server_shutdown` | shutdown or restart of the server parent | `FINISHED:ABORTED` |
| `cc_shutdown` | confidential computing validation failed on the server | `FINISHED:ABORTED` |
| `start_failure` | an admission step failed, or the site policy is violated at deploy or start, or a site rejected the job as unsafe while the client jobs were started | `FINISHED:FAILED_TO_RUN` |
| `sj_version` | the hello of the server job has no version or one that does not fit | `FINISHED:FAILED_TO_RUN` |
| `sj_report` | the terminal report of the server job | `FINISHED:COMPLETED`, `FINISHED:ABORTED` or `FINISHED:EXECUTION_EXCEPTION` as reported |
| `sj_exit` | the server job exited, or its exit was presumed, with no cause set | by the exit code, see below |
| `boot` | a job that the starting server parent found unfinished with no usable end cause | `FINISHED:ABANDONED` |

Evidence: `job_record.py::CauseSource`, `job_record.py::JobRegistry._set_cause`,
`job_record.py::JobRegistry._stop`, `job_record.py::JobRegistry._fail_start`,
`job_record.py::JobRegistry._sj_hello`, `job_record.py::JobRegistry._sj_reported`,
`job_record.py::JobRegistry._record_sj_exit`, `job_record.py::classify_sj_exit`,
`job_runner.py::JobRunner._reconcile_one`.

Exit of the server job without a report:

| Exit code | Status | Reason text |
| --- | --- | --- |
| none (not readable, or the exit was presumed after a kill) | `FINISHED:ABNORMAL` | `server job process was lost` |
| 0 | `FINISHED:ABNORMAL` | `server job exited without reporting its outcome` |
| 104 | `FINISHED:ABNORMAL` | `server job infrastructure was lost` |
| any other | `FINISHED:EXECUTION_EXCEPTION` | `server job exited with code <n> without reporting its outcome` |

Rules that follow:

- The report is the only source of `FINISHED:COMPLETED`. An exit code never makes a job completed.
- An exit code never changes a report. A non-zero exit after a `COMPLETED` report is recorded as
  `sj_exit.post_run_error` (`exit code <n> after reporting completed`, or `terminated by the server
  after reporting completed` when the server parent killed the process) and the job stays completed.
- A report whose outcome is not one of `completed`, `aborted`, `execution_exception` is taken as
  `FINISHED:EXECUTION_EXCEPTION` with the reason `invalid outcome '<x>' reported`, where `<x>` is the
  outcome as one line of at most 64 characters, or `invalid outcome reported` when that outcome is no text
  (`job_record.py::invalid_outcome_reason`).
- A stop request for a job that already has a cause does not change the outcome. It marks the job
  as stopped by request, and a server job that already reported is terminated now. The caller is
  told that the job is ending and with which outcome (section 10.1).
- The texts of other processes are bounded before they are logged or kept: the reason of a cause to
  512 characters; the reason and the detail of a server job report, the refusal text of a site to a
  deploy, start or resource check request, the detail of a client outcome message and, in the client
  parent, the reason and the detail of the `STOPPED` report of a client job to one line of 1024
  characters; the version that a job process states to one line of 64 characters
  (`reported_text.py::reported_text`: a value that is no text reads as empty, characters that are not
  printable become spaces). A stated version that is no text counts as no version.

What the server job reports is its own end cause, which is also set once and exists before the
runner does (`end_cause.py::ProcessEndCause`):

| Outcome, reason | Set when |
| --- | --- |
| `completed`, `workflows_done` | the workflows returned. This includes a run that a controller ended by triggering the abort signal itself |
| `execution_exception`, `fatal_system_error` | `FATAL_SYSTEM_ERROR`: a `system_panic` in the server job (also the one for an exception in a workflow, or for a result with the return code `RUN_MISMATCH`, `TASK_UNKNOWN` or `UNSAFE_JOB`), or a fatal error event of a client |
| `execution_exception`, `site_policy_violated` | the roster: the job cannot go on without the sites it has lost (section 11) |
| `execution_exception`, `runner_failed` | an exception in `ServerRunner.run` outside a workflow, in the end sequence, or in the main thread after the runner exists |
| `execution_exception`, `boot_failed` | a failure before the runner exists: job config, hello |
| `aborted`, `stop_requested` | the `abort` command of the parent, or a stop in a reply of the parent |
| `aborted`, `parent_lost` | the parent process is gone |
| `aborted`, `not_tracked` | the parent answered that it does not own this job process |

The last three are causes that the parent created or cannot be told: they are not reported. A
failure that comes after `completed` does not change the cause; the first one is kept as the late
error and makes the exit code 101.

Evidence: `end_cause.py::EndReason`, `server_runner.py::ServerRunner.run`,
`server_runner.py::ServerRunner.handle_event`, `server_engine.py::ServerEngine._on_roster_violation`,
`runner_process.py::main`, `fed_server.py::FederatedServer.stop_run`,
`parent_link.py::ParentLink.report_owed`.

What a client can do to the outcome:

- Nothing at the server parent. An outcome message of a site never sets the end cause. It marks
  the site as lost for the job (`cj_ended`, or `unsafe_job`), and the server job decides by the site
  policy whether the job can go on (section 11). A job whose policy tolerates the loss continues.
- A site that rejects the job as unsafe always ends it: `FINISHED:FAILED_TO_RUN` when the rejection
  arrives while the client jobs are started, `FINISHED:EXECUTION_EXCEPTION` through the roster
  afterwards.
- A client job can raise a fatal error event or return a fatal return code, which the server job
  turns into its own cause.
- Once the job has an end cause, a site that goes away is not a loss and changes nothing.

## 7. Exit codes and outcome channels

A job process tells its parent how its run ended in one acknowledged terminal report. The exit code
is read only to classify a process that ended without a report.

| Process | Exit code 0 | Non-zero | Terminal report |
| --- | --- | --- | --- |
| Server job | the run completed or was stopped, with no failure | 101 when the run failed or a failure followed its completion; 101, 102 or 103 when an exception escapes `main` (boot, config); the code of the startup content check; a signal | `update_run_status` to the server parent: outcome, reason, detail. Repeated until acknowledged |
| Client job | `main` returned: the run ended, also with a reported failure of the task loop or a fatal error | 101, 102 or 103 when an exception escapes `main`: boot errors, a failed sync, a lost task worker | `train.notify_job_status` `STOPPED` to the client parent: outcome, reason, detail. Repeated until answered |

Evidence: `runner_process.py::main`, `worker_process.py::main`, `mpm.py::MainProcessMonitor.run`,
`parent_link.py::ParentLink.report_until_done`, `client_app_runner.py::ClientAppRunner.report_end`.

- The handles of the process and the docker launcher pass the codes 0, 1, 9 and 101 to 104 through
  and turn every other exit status into 1 (`job_launcher_spec.py::normalize_exit_code`).
- The server parent takes only an integer for an exit code, and 127 (unknown) as none
  (`job_admission.py::read_exit_code`).
- The client parent classifies a client job that ended without a report by the code of its handle:
  104 and 9 as `infra_lost`, 102 as `unsafe_job`, 103 as `config_error`, anything else as `crashed`
  (0 with the detail `client job exited without reporting its outcome`). A stop that was recorded for
  the run takes precedence over the code (`client_executor.py::JobExecutor._final_outcome`).
- The outcome message of the client parent carries `outcome`, `reason`, `detail`, `final` and
  `code`. `code` is the code of the handle, `None` while the client job exists; the server does not
  read it. The message is sent for every run. A failure that no replacement can continue, and a stop
  of the client parent's own (failed launch, version mismatch), are told early, with `final: false`,
  while the client job still exists; the final message follows when it is gone
  (`defs.py::JobOutcomeMsgKey`, `client_executor.py::JobExecutor._early_outcome_due`).
- Nothing but the report and the handle says how a job process ended.

## 8. Per-process state machines

### 8.1 Server parent: one job record

The phase of a record is derived, never stored (`job_record.py::Phase`):

| Phase | Derived from | Stored status |
| --- | --- | --- |
| `deploying` | admission step `CLAIM` or `DEPLOY`, no cause | `SUBMITTED` until the claim is written, then `DISPATCHED` |
| `starting` | admission step `LAUNCH_SJ`, `START_CLIENTS` or `COMMIT`, no cause | `DISPATCHED` |
| `running` | admission over, no cause | `RUNNING` |
| `ending` | end cause set, close not started (an unwind in flight is part of it) | `DISPATCHED` or `RUNNING` |
| `archiving` | close started | `DISPATCHED` or `RUNNING` |
| `done` | final status stored | `FINISHED:*` |

```mermaid
stateDiagram-v2
    [*] --> CLAIM: record created
    CLAIM --> DEPLOY: status written
    CLAIM --> [*]: claim failed, record dropped
    DEPLOY --> LAUNCH_SJ: site policy holds
    LAUNCH_SJ --> START_CLIENTS: launch returned
    LAUNCH_SJ --> COMMIT: server job completed during its launch
    START_CLIENTS --> COMMIT: site policy holds
    COMMIT --> OVER: RUNNING written
    CLAIM --> UNWIND: stop request
    DEPLOY --> UNWIND: stop, failed step or policy violation
    LAUNCH_SJ --> UNWIND: stop, failed step or failed server job
    START_CLIENTS --> UNWIND: stop, failed step or policy violation
    COMMIT --> UNWIND: RUNNING could not be written
    UNWIND --> OVER: unwound
    OVER --> [*]: admission over
```

The state of a site in a record (`job_record.py::SiteState`):

| State | Meaning |
| --- | --- |
| `RESERVED` | scheduled; nothing sent yet, or the deploy step did not finish |
| `DEPLOYED` | app deployed, no client job: not asked to start, or it refused the start request |
| `DEPLOY_FAILED` | deploy error, no deploy reply, or not registered at deploy time |
| `START_SENT` | the start request is in flight or got no reply: a client job may exist |
| `STARTED` | the site acknowledged the job: OK reply to the start request, or a heartbeat that lists it |
| `ENDED` | the site sent its final outcome message: its client job is gone and will not be replaced |

Next to it a participant has a liveness: none, a suspicion or a final loss, each with a reason
(section 11).

Requests of a server job are answered from the record (`job_record.py::SJAnswer`). The process is
tracked while this server parent launched it and has not seen it exit, and while its launch is in
flight. Any other server job is told to stop with `not_tracked`. A tracked one is told to stop with
`stop_requested` once a stop request reached the record and the write of its cause has finished.

Evidence: `job_record.py::Adm`, `job_record.py::JobRegistry._claimed`,
`job_record.py::JobRegistry._deployed`, `job_record.py::JobRegistry._sj_launched`,
`job_record.py::JobRegistry._clients_started`, `job_record.py::JobRegistry._started`,
`job_record.py::JobRegistry._step_failed`, `job_record.py::JobRecord.sj_tracked`,
`job_record.py::_sj_answer`.

### 8.2 Server job: `ServerRunner.status` and what a client job is told

```mermaid
stateDiagram-v2
    [*] --> init: ServerRunner created
    init --> started: START_RUN fired, no stop so far
    started --> done: workflows returned, or abort()
    init --> done: abort() before the run, or the run failed before it started
    done --> [*]: end sequence over, process shuts down
```

Evidence: `server_runner.py::ServerRunner._set_status`, `server_runner.py::ServerRunner.run`,
`server_runner.py::ServerRunner.abort`, `server_runner.py::ServerRunner._end_run`.

- The status only moves forward. A stop that comes before the run is not lost: the cause is
  recorded first, and the run thread starts no workflow once the abort signal is triggered
  (`fed_server.py::FederatedServer.stop_run`).
- `abort()` triggers the abort signal and sets `done`. It does not interrupt `control_flow`; the
  workflow has to honor the signal.
- An exception inside a workflow becomes a `system_panic`. The teardown of that workflow
  (`stop_controller`, `finalize_run`, `END_WORKFLOW`) still runs; later workflows are skipped. An
  error in `stop_controller` or `finalize_run` is logged and does not change the outcome.
- The end sequence always runs: `ABOUT_TO_END_RUN`, the `__end_run__` message to the clients, the
  readiness check, `END_RUN`. The events are fired only when `START_RUN` was fired; the message to
  the clients is sent in every case, because they may wait for a run that never started.
- The main thread supervises the run. While there is no end cause it asks the parent every
  `check_engine_frequency` (3 s) whether it still owns this process; the end cause ends that wait at
  once. Then it sends the terminal report and waits for the run thread. That wait has no limit while
  the parent owns the job (the parent kills a server job that takes too long). Once the parent is
  gone or does not own the job, the end sequence gets 10 s
  (`fed_server.py::FederatedServer.ORPHAN_END_GRACE`).

| Server job phase | `get_task` reply | `submit_update` | `task_check` reply |
| --- | --- | --- | --- |
| booting, participants not known yet | `AUTHENTICATION_ERROR` | `AUTHENTICATION_ERROR` | `SERVICE_UNAVAILABLE` (also for `sync_runner`) while there is no engine |
| `init`, or `started` with no open workflow | `__try_again__` | receipt `TASK_CLOSED` | `TASK_UNKNOWN` |
| `started`, workflow open | assignment or `__try_again__` | receipt `RECEIVED`, `RETRY` or `TASK_CLOSED` | `OK` with receipt `RETRY` or `RECEIVED`, else `TASK_UNKNOWN` |
| `done` | `__end_run__` | receipt `TASK_CLOSED` | `TASK_UNKNOWN` |
| job id of the peer differs | `__end_run__` | receipt `TASK_CLOSED` | `TASK_UNKNOWN` |
| the sender is a participant that the parent states as lost | `__end_run__` | `AUTHENTICATION_ERROR` | served |
| command admission closed (shutdown) | `SERVICE_UNAVAILABLE` | same | same |

The sender of a `get_task` or `submit_update` is the participant whose job cell is the origin of
the message; what the sender states about itself is not used. The request must show the session
token that the parent stated for that participant.

Evidence: `server_command_agent.py::ServerCommandAgent._execute_command`,
`server_command_agent.py::ServerCommandAgent._resolve_client`,
`server_command_agent.py::ServerCommandAgent._token_ok`,
`server_command_agent.py::ServerCommandAgent._refuse_lost_site`,
`server_runner.py::ServerRunner._process_task_request`,
`server_runner.py::ServerRunner._process_submission_request`,
`server_runner.py::ServerRunner._handle_task_check`.

### 8.3 Client parent: one run and its executions

A run (`client_executor.py::_Run`) is one job on this site from `START_JOB` to its release. An
execution (`client_executor.py::_Execution`) is one physical client job: the first launch or a
replacement, each with its own launch id.

```mermaid
stateDiagram-v2
    [*] --> LAUNCHING: START_JOB accepted the run, monitor thread started
    LAUNCHING --> SUPERVISING: launcher published or returned a handle
    LAUNCHING --> [*]: no runtime was created (error reply, or release)
    SUPERVISING --> SUPERVISING: checked in, reported, stop recorded, kill started
    SUPERVISING --> LAUNCHING: exit confirmed, replaced
    SUPERVISING --> RELEASING: exit confirmed, not replaced
    RELEASING --> [*]: resources freed, credential removed, outcome sent, JOB_COMPLETED
```

Evidence: `client_executor.py::JobExecutor.start_app`, `client_executor.py::JobExecutor._monitor`,
`client_executor.py::JobExecutor._launch`, `client_executor.py::JobExecutor._supervise`,
`client_executor.py::JobExecutor._replace`, `client_executor.py::JobExecutor._release`,
`client_executor.py::JobExecutor.notify_job_status`, `client_executor.py::JobExecutor.stop_job`.

- **Start.** `train.start_job` registers the run and starts its monitor thread, which makes the
  launcher call. The reply waits at most 10 s for the launch to be accepted: the launcher published
  or returned a handle. A launch that ended without a runtime inside that wait is answered with the
  error, and the site holds nothing for the job. After an OK reply the monitor owns the
  registration, the reservation and the job credential until it releases the run, and a later launch
  failure reaches the server as the outcome of the run (`launch_failed`).
- **Status.** The status shown for a run is `starting` until the client job checked in, `started`
  after `STARTED` or `READY`, `stopped` once it reported. A notification of a job process whose
  launch id is not the current one, or for a job with no run, is answered `not_tracked`; one with a
  version that does not fit is answered `rejected` and the run is stopped (`version_mismatch`).
- **Stop.** One entry, `stop_job(job_id, reason)`, serves `train.abort` and `abort_jobs` of the
  heartbeat reply. It records the first reason, tells a client job that checked in and has not
  reported, and returns. It never waits. The kill belongs to the monitor. For a client job that
  reported its own end it comes 10 s (`stop_grace`) after the stop, and not before
  `client_job_end_timeout` (300 s) after the report, so that the end sequence can finish. For one
  that never checked in it comes at once, for any other 10 s after the stop. A repeated stop tells
  the client job again and retries a kill or an observation that failed. A stop that the client
  parent decides itself (failed launch, version mismatch) kills at once.
- **Supervision.** The monitor waits on events: the exit (`handle.wait()` on a helper thread), a
  stop, a report, a deadline. Completion is decided by the handle, never by the `STOPPED` report. A
  launcher call that fails is repeated; a kill or an observation that stays unconfirmed is logged as
  pending and the run keeps its handle, its reservation and its credential.
- **Replacement.** A client job that ended is replaced only on a leaf site, with no stop recorded,
  fewer than `max_cj_restart_failures` (3) replacements since the last `READY`, and a handle that
  confirms that the old runtime is gone. What the client job said decides: a report with the reason
  `boot_failed` or `task_interrupted` allows it, any other report forbids it. Without a report the
  codes 1, 101 and 104 allow it. The server parent never restarts a server job.
- A replacement is silent towards the server: the run stays registered, no outcome message is sent
  and the heartbeat keeps listing the job. The new client job boots as in section 4.2 (`START_RUN`
  fires again) and is sent the unanswered assignment of its predecessor on its first `get_task`
  (section 9.2).
- **Release.** The run is removed from the table, the reservation is freed, the job credential is
  removed and the final outcome message is sent with the resource report of the site: up to three
  attempts, with waits of 2 s and 4 s. Then `JOB_COMPLETED` is fired. The job stays in the heartbeat
  list of the site until the release is over.
- A client parent that shuts down or restarts does not adopt or stop its client jobs by a message.
  With the process launcher, each client job whose main function has started notices that its parent
  is gone and ends its run (section 8.4); a parent that ends before that is not seen
  (`job_launcher_and_job_handle.md` section 3.6). With `execution_lifetime: "task"`, `SYSTEM_END` shuts down the task service of the
  client parent (`client_engine.py::ClientEngine.fire_event`).

### 8.4 Client job: main-thread phases and the single stop signal

```mermaid
stateDiagram-v2
    [*] --> BOOT
    BOOT --> ANNOUNCED: job cell, job config and command agent up, STARTED acknowledged
    ANNOUNCED --> SYNCING: ClientRunner.run
    SYNCING --> RUNNING_TASKS: sync ok, START_RUN fired, READY sent
    SYNCING --> REPORTED: stopped during the sync, or the server no longer runs the job
    SYNCING --> REPORTED: sync failed otherwise (boot_failed, exit 101)
    BOOT --> REPORTED: boot exception (exit 101, 102 or 103)
    RUNNING_TASKS --> REPORTED: end cause set, task loop left, STOPPED sent
    REPORTED --> END_SEQUENCE: only when the run was started
    END_SEQUENCE --> TEARDOWN
    REPORTED --> TEARDOWN
    TEARDOWN --> [*]: resource handoff, result upload, stop cell, exit
```

Evidence: `worker_process.py::main`, `client_app_runner.py::ClientAppRunner.start_run`,
`client_runner.py::ClientRunner.run`, `client_runner.py::ClientRunner.init_run`,
`client_runner.py::ClientRunner.end_run_events_sequence`.

The run abort signal is the only loop control. Whatever ends the run records the end cause first
(`client_runner.py::ClientRunner._end`); the first cause is kept and reported.

| Outcome, reason (`defs.py::ClientEndReason`) | Set when |
| --- | --- |
| `completed`, `run_ended` | the `__end_run__` aux message; a `get_task` reply that is `__end_run__`; a failed sync after which the server parent says that the job has no server job for this site |
| `aborted`, `stop_requested` | the `abort` of the client parent (the detail is the reason it was given: for example `job is not running on the server`, or the reason of the stop on the server); a component that triggered the run abort signal itself |
| `aborted`, `parent_lost` | the parent-pid monitor found the client parent gone |
| `aborted`, `not_tracked` | the client parent answered a notification with `not_tracked` |
| `execution_exception`, `config_error` | the job config cannot be used; the client parent answered `rejected` |
| `execution_exception`, `unsafe_job` | a component is not authorized, or this site rejected a task as unsafe |
| `execution_exception`, `boot_failed` | another failure before the run was started, including a failed sync |
| `execution_exception`, `fatal_system_error` | `system_panic` |
| `execution_exception`, `runner_failed` | an exception that escaped the task loop |
| `execution_exception`, `task_interrupted` | the execution of a task was lost (task worker) |

- The end-run sequence runs in `run()`'s `finally` once the sync succeeded: `ABORT_TASK` (only when
  a task is registered or an abort was among the things that ended the run), `ABOUT_TO_END_RUN`,
  `CHECK_END_RUN_READINESS` (at most 5 s), `END_RUN` (synchronous, no deadline). It is skipped for a
  run that was never started.
- Every wait of the main thread ends when the signal is triggered: the wait between two task
  fetches, the wait between two sync attempts, the backoff of the result publication.
- A client job whose client parent is gone, or does not track it, gets 10 s for the end of its run
  and is then forced to exit with code 101, also when its result upload is not finished
  (`worker_process.py::ORPHAN_END_GRACE`).
- After the sync a client job does not detect a server job that is gone: `get_task` failures are
  tried again without a limit. It ends through its client parent, which stops every job that the
  server parent does not run (section 11), or through the loss of its parent.
- A client job that streams its log (`JobLogStreamer`) joins the stream thread in its `END_RUN`
  handler (60 s cap), which is part of its end sequence.

## 9. Task lifecycle

### 9.1 Server side: `Task`

Tasks are pulled. `broadcast`, `send` and `relay` only append to `WFCommServer._tasks`.

```mermaid
stateDiagram-v2
    [*] --> CREATED: Task constructed
    CREATED --> STANDING: broadcast, send or relay schedules it
    STANDING --> ENDED: completion status set, once
    ENDED --> RETIRED: next monitor pass removes it and runs task_done_cb
    STANDING --> CLEARED: finalize_run
    ENDED --> CLEARED: finalize_run
    RETIRED --> [*]
    CLEARED --> [*]
```

Evidence: `wf_comm_server.py::WFCommServer._schedule_task`, `wf_comm_server.py::WFCommServer._do_check_tasks`,
`wf_comm_server.py::WFCommServer._evaluate_task`, `wf_comm_server.py::WFCommServer._complete_task`,
`wf_comm_server.py::WFCommServer._run_task_exit`, `wf_comm_server.py::WFCommServer.finalize_run`.

- The completion status of a task is set once (`_complete_task`): a task that has one keeps it. The
  one exception is a `task_done_cb` that raises, which ends its task with `ERROR`.
- Only the `wf_task` monitor thread (a pass every 0.2 s) retires tasks. Every other writer sets the
  completion status and leaves the removal to the next pass.
- A failure in one task does not stop a pass. A task that cannot be evaluated ends with `ERROR`. The
  first failure of the monitor is reported as a `system_panic` (`task monitor failed: ...`), which
  ends the job; the monitor thread itself keeps running.
- `finalize_run` stops the monitor, clears the standing tasks without running `task_done_cb`, and
  joins the monitor (5 s bound). Calling it again only makes sure that the monitor has exited.

| `TaskCompletionStatus` | Set when |
| --- | --- |
| `OK` | the exit condition of the task manager holds (table below) |
| `TIMEOUT` | `task.timeout` elapsed since the task was scheduled; or the window of a sequential relay ran out |
| `CLIENT_DEAD` | every client that the task is waiting for is lost (`task_manager.py::TaskManager.get_blocking_clients`). No minimum age of the task applies |
| `ERROR` | an application callback raised (`before_task_sent_cb`, `after_task_sent_cb`, `result_received_cb`, `task_done_cb`); the copy of broadcast data failed; the task could not be evaluated; the application called `cancel_all_tasks(ERROR)` |
| `CANCELLED` | `cancel_task` default; a server task-data filter raised; `finalize_run` |
| `ABORTED` | `wait_for_task` saw the abort signal |

| Manager | Exit with `OK` when | Waiting for (for `CLIENT_DEAD`) |
| --- | --- | --- |
| broadcast | at least one assignment exists and (results from all targets, or `min_responses` reached and `wait_time_after_min_received` elapsed). `min_responses == 0` means all targets | the targets without a result |
| broadcast_forever | never | every target |
| send | an assignment has a result | the client that was sent the task; before that, the targets it can be sent to |
| sequential relay | the window passed the last target: `OK` when the last assigned client answered, else `TIMEOUT` | the client that has the task and those that can get it next |
| any-order relay | every target has answered for each of its occurrences in the targets | the client that has the task when no result timeout hands it on; else the targets that still owe a result |

`*_and_wait` is schedule plus `wait_for_task`, which blocks until the task has fully left the
communicator, that is after `task_done_cb` returned. The wait also ends when the abort signal is
triggered (the task then gets `ABORTED`) or the run is finalized.

Whether a client is lost is the answer of the job roster, the same in every workflow of the job
(`wf_comm_server.py::WFCommServer.get_client_disconnect_time`).

### 9.2 Server side: one assignment (`ClientTask`) and the receipt

```mermaid
stateDiagram-v2
    [*] --> ASSIGNED: get_task, manager says SEND
    ASSIGNED --> ASSIGNED: same client asks again, sent again
    ASSIGNED --> CLAIMED: submit_update passed the checks, receipt RECEIVED
    CLAIMED --> PROCESSED: result filters, result_received_cb, result time set
    ASSIGNED --> HISTORY: task retired
    CLAIMED --> HISTORY: task retired
    PROCESSED --> HISTORY: task retired
    HISTORY --> HISTORY: first late result, delivered as the result of an unknown task
    HISTORY --> [*]: evicted from the history, or finalize_run
```

Evidence: `wf_comm_server.py::WFCommServer._select_client_task`,
`wf_comm_server.py::WFCommServer._do_process_task_request`,
`wf_comm_server.py::WFCommServer.check_submission`, `wf_comm_server.py::WFCommServer.claim_submission`,
`wf_comm_server.py::WFCommServer.process_submission`,
`wf_comm_server.py::WFCommServer._remember_completed_client_task`.

The receipt returned for a submission is `RECEIVED` (the server owns the result, also for a
duplicate), `TASK_CLOSED` (do not try again) or `RETRY`. `RECEIVED` is set before the result filters
and the controller callbacks run, so it means that the server has the bytes, not that the result was
accepted.

Standing tasks are scanned in schedule order, and the scan stops at the first task that decides:
an assignment that the client has not answered is sent again before any later task is looked at;
otherwise the task manager sends a new assignment, blocks the tasks behind it, or lets the scan move
on.

An assignment that is sent again is the same `ClientTask`: same task id and attempt id, the sent
callbacks run again, and the context says that it is a resend. It is keyed by client name, so a
replacement client job (section 8.3) gets the unanswered assignment of its predecessor and executes
it from the start.

### 9.3 One pulled task, end to end

```mermaid
sequenceDiagram
    participant Exec as Executor (in the client job)
    participant CliJob as Client job MainThread
    participant SrvJob as Server job ServerRunner
    participant WF as WFCommServer and Controller
    CliJob->>SrvJob: get_task
    SrvJob->>WF: process_task_request (under wf_lock)
    WF->>WF: pick a standing task, before and after task_sent_cb
    WF-->>SrvJob: task data, task id, attempt id
    SrvJob->>SrvJob: server task-data filters (outside wf_lock)
    SrvJob-->>CliJob: assignment
    CliJob->>CliJob: client task-data filters, BEFORE_TASK_EXECUTION
    CliJob->>Exec: execute with the abort signal
    Exec-->>CliJob: result
    CliJob->>CliJob: AFTER_TASK_EXECUTION, client result filters
    loop until RECEIVED or TASK_CLOSED, 5 s between tries
        CliJob->>SrvJob: task_check
        SrvJob-->>CliJob: RETRY means go ahead
        CliJob->>SrvJob: submit_update
        SrvJob->>WF: check and claim (wf_lock taken, held until the reply)
        SrvJob->>SrvJob: server result filters (under wf_lock)
        SrvJob->>WF: process_submission, result_received_cb (under wf_lock)
        SrvJob-->>CliJob: receipt
    end
    Note over WF: monitor pass sees the exit condition, retires the task, runs task_done_cb
    CliJob->>CliJob: wait on the abort signal (2 s by default), next get_task
```

Evidence: `client_runner.py::ClientRunner.fetch_and_run_one_task`,
`client_runner.py::ClientRunner._send_task_result_impl`, `client_runner.py::ClientRunner._check_task_once`,
`server_runner.py::ServerRunner._try_to_get_task`, `server_runner.py::ServerRunner._process_submission`,
`server_commands.py::GetTaskCommand`, `server_commands.py::SubmitUpdateCommand`.

- One client job thread does fetch, execute, publish and wait strictly in series.
- Lock asymmetry: `get_task` holds `wf_lock` only while the assignment is picked. `submit_update`
  holds it for the whole handler, so one slow result filter or `result_received_cb` blocks the task
  traffic of every client, and the teardown of the workflow.
- The result publication is tried again until the server says `RECEIVED` or `TASK_CLOSED`, with no
  limit; a stop of the run ends it at once. A `task_check` that timed out is tried again.
- A result that cannot be published is answered with an `EXECUTION_EXCEPTION` result for the task, so
  the server is not left waiting (`client_runner.py::ClientRunner._publish_task_result`).
- A result whose return code is `RUN_MISMATCH`, `TASK_UNKNOWN` or `UNSAFE_JOB` makes the server job
  call `system_panic`, which ends the job.
- A task-data filter, an executor or a result filter that rejects the job as unsafe
  (`UnsafeJobError`) answers the task with `UNSAFE_JOB`. For a task that the server job did not
  issue (a peer or a parent client job), the
  run of the site ends with the cause `unsafe_job`, which reaches the server job through the outcome
  message of the client parent (`client_runner.py::ClientRunner._end_run_of_rejected_job`).
- There is no per-task abort. The task signal mirrors the run abort signal. When the run is ending,
  the `ABORT_TASK` event fires in the end-run sequence.
- In a client hierarchy a parent client job hands a copy of its own pending assignment to its
  children and issues its own child receipts
  (`client_runner.py::ClientRunner._child_result_receipt`).

### 9.4 Push-mode tasks

Client-controlled workflows (`WFCommClient`, `TaskController`) send the aux message `__do_task__`.
The receiving client job runs the same processing on a cell callback thread and returns the result
as the reply (`client_runner.py::ClientRunner._handle_do_task`). There is no `task_check`, no submit
and no receipt.

### 9.5 Task workers

Only when the deployed client app has `execution_lifetime: "task"` (default `"job"`), one switch for
the whole client app. Then each task attempt runs in a fresh pod or allocation that executes one
assignment and exits.

- The client job owns the logical attempt (staging, waiting, deadlines, result). An owner in the
  client parent creates, polls and cancels the physical unit.
- A launch that is refused before an execution exists raises `TaskLaunchRejected`
  (`nvflare/apis/task_launcher_spec.py`): there is no handle and nothing to cancel or settle.
- A lost worker (`TaskExecutionInterrupted`) is not turned into a task result. The client job
  records `task_interrupted`, reports it, runs the end-run sequence and exits with code 101. The
  reason allows the client parent to replace the client job (section 8.3).

See [task_worker_lifecycle.md](task_worker_lifecycle.md).

## 10. Abort and failure paths

### 10.1 Admin `abort_job`, by state of the job

| Job is | What happens | Reply (`abort_result`) |
| --- | --- | --- |
| stored `SUBMITTED`, no record | `FINISHED:ABORTED` is written at once with the end cause | `aborted` |
| claimed, deploying, starting or running, no cause yet | the stop becomes the end cause; it is stored, then the stop messages go out (section 10.2). During deploy and start the step in flight returns and the admission unwinds | `abort_requested` |
| ending: it has another cause and its final status is not stored | nothing changes but the kill deadline of a server job that already reported: that process is terminated now | `job_finishing`, with the reply status `job_finishing` and the outcome that the job will get |
| finished | nothing | `already_finished` |
| stored `DISPATCHED` or `RUNNING` with no record (section 13) | the job is reconciled first, then answered as finished or ending | `already_finished` or `job_finishing` |
| not stored | nothing | error `no such job` |

Evidence: `job_cmds.py::JobCommandModule.abort_job`, `job_cmds.py::_ABORT_REPLIES`,
`job_runner.py::JobRunner.request_stop`, `job_record.py::JobRegistry._stop`,
`job_record.py::StopKind`.

The reply meta carries `abort_result`, `job_status` (the stored status when the server replied) and
`job_verdict` (the status that the job has or will get). `job_finishing` is an OK-class reply:
nothing is to be tried again. The request returns once the stop is recorded and stored; it waits at
most 5 s for that write and never for a job process.

Edge rules:

- A stop that reaches the record while the claim write is in flight is kept in the record. When the
  claim succeeds, the admission unwinds; when it fails, job admission ends the queued job with the
  cause of the stop.
- A stop whose record is published and retired while the stop waits for the cause write is answered
  from what the job is then: `already_finished` with the final status.

### 10.2 Admin abort of a running job

```mermaid
sequenceDiagram
    actor Admin
    participant Store as Job store
    participant SrvParent as Server parent
    participant SrvJob as Server job
    participant CliParent as Client parent
    participant CliJob as Client job
    Admin->>SrvParent: abort_job
    SrvParent->>SrvParent: end cause ABORTED (admin_abort), kill deadline in 30 s
    SrvParent->>Store: end_cause
    SrvParent-)SrvJob: abort with the reason (reply not waited for)
    SrvParent-)CliParent: train.abort with the reason (reply not waited for)
    SrvParent-->>Admin: abort_requested
    SrvJob->>SrvJob: end cause ABORTED (stop_requested), abort signal
    Note over SrvJob: workflow sees the signal, end sequence runs, end_run to the clients
    CliParent->>CliParent: stop recorded, kill deadline in 10 s
    CliParent-)CliJob: abort with the reason
    CliJob->>CliParent: STOPPED (aborted, stop_requested)
    Note over CliJob: end-run sequence, exit
    CliParent->>SrvParent: final outcome message
    Note over SrvJob: no report for a cause of the parent, exit code 0
    SrvParent->>SrvParent: exit recorded, one terminate() as cleanup
    SrvParent->>Store: archive, status FINISHED ABORTED
    SrvParent->>SrvParent: fire JOB_ABORTED and JOB_COMPLETED
```

Evidence: `job_runner.py::JobRunner._persist_cause`, `job_runner.py::JobRunner._stop_sj`,
`job_runner.py::JobRunner._stop_clients`, `server_command_agent.py::ServerCommandAgent._abort`,
`client/training_cmds.py::AbortAppProcessor`, `client_executor.py::JobExecutor.stop_job`,
`admin_commands.py::AbortCommand`, `job_runner.py::JobRunner._fire_terminal_events`.

- The intent is recorded and stored before any message is sent. The messages are sent on the
  calling thread without waiting for a reply.
- Each message has a repeat. A server job that missed the `abort` gets the stop in the reply to its
  next probe (within 3 s), or in the reply to its hello when it is still booting. A site that missed
  `train.abort`, or had no session then, gets the job in `abort_jobs` on its next heartbeat.
- A server job that has not exited 30 s after the stop is terminated (section 5). A client job that
  has not exited 10 s after the stop reached its client parent is terminated by the client parent,
  unless it reported its own end (section 8.3).
- The server parent logs one line for each of these steps:
  `job <id>: ends as <status> (<source>): <reason>`,
  `job <id>: terminating the server job process (<why>)` with `kill deadline` or `cleanup`,
  `job <id>: finished as <status>`.

### 10.3 Everything that can end a job

| Trigger | Mechanism | Final status |
| --- | --- | --- |
| workflows finish | report `completed` (section 4.3) | `FINISHED:COMPLETED` |
| scheduler gives up, or the job is stored under an invalid id | section 3 | `FINISHED:CAN_NOT_SCHEDULE` |
| a deploy, launch or start step fails; the site policy is violated at deploy or start | `start_failure`, unwind | `FINISHED:FAILED_TO_RUN` |
| the server job runs another version than its parent | `sj_version` | `FINISHED:FAILED_TO_RUN` |
| admin abort of a queued job | section 10.1 | `FINISHED:ABORTED` |
| admin abort during deploy, start or run | section 10.2 | `FINISHED:ABORTED` |
| admin `delete_job` of a job that is neither `DISPATCHED` nor `RUNNING` | the stored job is removed | job gone |
| workflow exception or `system_panic` in the server job; a fatal error event of a client; a fatal return code in a result | report `execution_exception` (`fatal_system_error`) | `FINISHED:EXECUTION_EXCEPTION` |
| `ServerRunner.run` fails outside a workflow, or task code raises `SystemExit` | report `execution_exception` (`runner_failed`) | `FINISHED:EXECUTION_EXCEPTION` |
| the task monitor of a workflow fails | `system_panic` | `FINISHED:EXECUTION_EXCEPTION` |
| the job config of the server job cannot be used, or its hello gets no answer | report `execution_exception` (`boot_failed`), exit 101 or 103 | `FINISHED:EXECUTION_EXCEPTION` |
| a controller triggers the run abort signal itself | later workflows are skipped; report `completed` | `FINISHED:COMPLETED` |
| the server job crashes or is killed | no report; exit code classified (section 6). The client jobs are told to stop when the cause is stored | `FINISHED:EXECUTION_EXCEPTION`, or `FINISHED:ABNORMAL` for the code 104 or no code |
| the server job exits with code 0 and no report | section 6 | `FINISHED:ABNORMAL` |
| a client job fails, its site is lost, disabled or stops listing the job | the site is lost or suspected for the job; the roster in the server job applies the site policy (section 11) | the job goes on, or `FINISHED:EXECUTION_EXCEPTION` (`site_policy_violated`) |
| a site rejects the job as unsafe | section 6 | `FINISHED:FAILED_TO_RUN` while the client jobs are started, `FINISHED:EXECUTION_EXCEPTION` afterwards |
| confidential computing validation fails on the server | `stop_all` with `cc_shutdown`, then the shutdown of the federation | `FINISHED:ABORTED` |
| admin shutdown or restart of the server | refused while a job runs that was not stopped by request; otherwise `stop_all` with `server_shutdown` (section 13) | `FINISHED:ABORTED` |
| the server parent crashes or is killed | the next server start publishes the job (section 13) | `FINISHED:ABANDONED`, or the stored end cause |

There are three ways in which the server side tells client jobs to stop, and each has one job:

- `train.abort` of the server parent, to each site whose client job may exist, once the write of a
  cause that is not `COMPLETED` has finished.
- `abort_jobs` in the reply to a client heartbeat: every job that the site lists and that the
  server parent does not want it to run. It repeats on every heartbeat and is the stop for a site
  that has no session when the cause is stored, for a client job that outlives the grace of a
  completed job, and for the jobs of a server parent that was restarted.
- The `__end_run__` of the server job, as an aux message and as the task of that name.

A site that is not protected is named in `abort_jobs` (`job_record.py::JobRecord.protects`). A site
is protected while its client job may exist, it is not lost for the job, and the job has no end
cause, or a `COMPLETED` one whose grace is not over. The protection ends as soon as a cause that is
not `COMPLETED` is set, before that cause is stored.

## 11. Liveness and reconciliation

| Signal | From, to | Period | Receiver timeout | Effect of a miss |
| --- | --- | --- | --- | --- |
| client heartbeat | client parent to server parent, request and reply | 10 s (at least 1 s) | 600 s (`heart_beat_timeout`), checked by the client sweep every 5 s | the sweep ends the session of the site and makes the site suspected in every job it takes part in |
| job heartbeat | client job to server job, no reply | 10 s | none | none. Like every request of a client job, it postpones the loss of a suspected site |
| probe | server job to server parent, request and reply | 3 s (`check_engine_frequency`), 2 s for the reply | none: no answer changes nothing | the reply carries a stop, or a newer roster |
| parent pid poll | each job process, local, on the pid of the process that started it, read when its main function starts | 1 s | n/a | server job: end cause `parent_lost`, at most 10 s for the end sequence. Client job: end cause `parent_lost`, forced exit after 10 s. Nothing is watched when that pid is 0 (the first process of a container) |
| exit of a job process | the parent, in `handle.wait()` | n/a | n/a | sections 5 and 8.3 |

Evidence: `communicator.py::Communicator.send_heartbeat`, `fed_server.py::BaseServer.remove_dead_clients`,
`fed_server.py::FederatedServer.client_heartbeat`, `parent_link.py::ParentLink.probe`,
`app/utils.py::monitor_parent_process`.

Neither job process times out on its peer. The server job never loses a site only because its client
job is silent, and a client job tries `get_task` again without a limit. A server job that hangs
while its process lives is not detected: the exit watcher waits for as long as the process exists.

A participant is in one of three states for a job (`job_roster.py::Liveness`): `ok`, `suspect` or
`lost`. A loss that the server parent states is final. A site that the parent suspects is lost by
the server job after the grace, and comes back if its client job is heard again.

| Reason | State | Set by the server parent when |
| --- | --- | --- |
| `no_session` | suspect | the client sweep finds no session for the site |
| `job_not_listed` | suspect | a heartbeat of a site that acknowledged the job does not list it |
| `start_no_reply` | suspect | no reply to the start request, tolerated by the site policy |
| `cj_ended` | lost | the outcome message of the site: its client job ended and will not be replaced |
| `unsafe_job` | lost | the outcome message of the site with the reason `unsafe_job` |
| `start_failed` | lost | an error reply to the start request, tolerated by the site policy |
| `client_disabled` | lost | the client sweep finds the site disabled |

A heartbeat that lists the job clears a suspicion. Site events are taken only between the deploy
step and the end cause of a job; once a job is ending, a site that goes away is not a loss.

```mermaid
flowchart TD
    HB["client heartbeat lists the jobs of the site"] --> OBS["server parent: SiteHeartbeat for each job the site takes part in"]
    HB --> AJ["reply: abort_jobs = listed jobs the site is not protected for"]
    AJ --> ST["client parent: stop_job, returns at once"]
    SW["client sweep, every 5 s"] --> NS["no session: suspect (no_session)"]
    SW --> DIS["disabled: lost (client_disabled)"]
    OUT["outcome message of a site"] --> CE["lost (cj_ended or unsafe_job)"]
    OBS --> REC["record: liveness changed, roster version advanced"]
    NS --> REC
    DIS --> REC
    CE --> REC
    REC --> PR["reply to the next probe of the server job carries the roster"]
    PR --> RO["server job: JobRoster.apply_update"]
    RO --> L{"state of the site?"}
    L -->|lost| LOST["CLIENT_DISCONNECTED, lost at once"]
    L -->|suspect| G{"a request of its client job within the grace?"}
    G -->|yes| KEEP["loss postponed; suspicion stays until the parent withdraws it"]
    G -->|no| SLOST["CLIENT_DISCONNECTED after the grace; CLIENT_RECONNECTED if its client job is heard again"]
    SLOST --> P
    LOST --> P{"site policy violated? all sites lost, below min_sites, a required site lost, or unsafe_job"}
    P -->|yes| END["end cause site_policy_violated, FATAL_SYSTEM_ERROR, job ends EXECUTION_EXCEPTION"]
    P -->|no| TD["a standing task ends CLIENT_DEAD when every client it waits for is lost"]
```

Evidence: `job_runner.py::JobRunner.observe_site_heartbeat`,
`job_runner.py::JobRunner.reconcile_site_sessions`, `job_runner.py::JobRunner.on_client_report`,
`job_runner.py::JobRunner.get_abort_jobs`, `job_roster.py::roster_snapshot`,
`job_roster.py::roster_if_stale`, `job_record.py::JobRegistry._sj_probe`,
`job_roster.py::JobRoster.apply_update`, `job_roster.py::JobRoster.touch`,
`job_roster.py::JobRoster._expire`, `job_roster.py::JobRoster._policy_violation`,
`job_roster.py::check_site_policy`.

- The roster is pulled. The server job states the version it holds with every probe and gets the
  roster back when the record holds another one. The state of a site therefore reaches the server
  job up to 3 s after the server parent learned it. A session loss or a disable is first seen by the
  client sweep, up to 5 s after it happened.
- Until the admission of a job is over, the roster shows every participant as `ok` with version 0:
  a missing site is judged by the start policy of the server parent alone.
- The grace of a suspicion is `dead_client_grace_period` (60 s), at least 30 s. A site that was lost
  because it was silent comes back when a request of its client job arrives, or when the parent
  withdraws the suspicion (`CLIENT_RECONNECTED`); a site that the parent states as lost does not.
- A participant that the parent states as lost is refused: its `get_task` is answered with the task
  `__end_run__`, its `submit_update` with `AUTHENTICATION_ERROR` (section 8.2).
- The roster is the only place where a missing site becomes an event, a disconnect time or the end
  of the job. It belongs to the job, not to a workflow: it exists before the first workflow and
  between workflows.
- The roster thread is started by the last `START_RUN` handler. A site that was already lost at the
  hello is announced (`CLIENT_DISCONNECTED`) after `START_RUN`; a run that is stopped before it
  starts fires no site event. For one loss, `FATAL_SYSTEM_ERROR` of a policy violation is fired
  before its `CLIENT_DISCONNECTED`.
- `disable_client` takes effect on running jobs: the heartbeat of a disabled site is rejected with
  every job it lists in `abort_jobs`, and the next sweep makes the site lost for its jobs.
  `enable_client` does not bring it back into those jobs. `remove_client` ends the session; the site
  is suspected (`no_session`) by the next sweep, until a heartbeat of the site lists the job again.
- A client parent that restarts gets a new session. Its old client jobs end (section 8.4), its
  heartbeat no longer lists the job, and the site is suspected (`job_not_listed`) and then lost
  unless a client job of the site is heard again.
- A heartbeat is taken only from the client that the token belongs to; one whose token is registered
  to another name is not counted (`client_manager.py::ClientManager.heartbeat`).
- Log lines: the server parent logs `job <id>: site <name> is suspect (<reason>)`,
  `job <id>: site <name> is lost (<reason>)`, `job <id>: site <name> is ok` and, for each outcome
  message, `job <id>: site <name> ended (<reason>): <detail>`. The server job logs
  `site <name> is suspect (<reason>): lost after <n> s of silence`,
  `site <name> is lost (<reason>): <detail>`,
  `site <name> is lost: suspect (<reason>) and silent for <n> s` and
  `site <name> is back: its job process sent a request`.
  The client parent logs `job <id>: stop requested: <text>`.

## 12. History note

Earlier versions of this document described a server parent that kept the state of a job in several
maps written by several threads, a client outcome wait before a completed job was published, and a
comparison with a pull request that changed parts of that. None of that code exists any more. What
was decided, why, and what changed for users is in
[job_task_lifecycle_simplification.md](job_task_lifecycle_simplification.md) and in the migration
guide (`docs/migration_guide.rst`).

## 13. Restart, shutdown and recovery

Server start, in this order (`server_deployer.py::ServerDeployer.deploy`,
`job_runner.py::JobRunner.reconcile_at_boot`):

1. The workspace is taken: an exclusive lock on `server.lock` in the root of the server workspace,
   held until the process ends. A second server process on the same workspace does not start
   (`another server process is using workspace <path>`). On a file system that cannot lock, one
   warning is logged and the server starts.
2. The job store is taken in the same way (`another server process is using job store <path>`),
   through the job manager and its storage. A job manager or storage that takes no lock leaves the
   store open to a second server.
3. Every job that is stored `DISPATCHED` or `RUNNING` is reconciled. A job store that cannot list
   its jobs ends the server start.
4. Only then the cell is started, and after it job admission, the finalizer and the close worker.
   Every message and every admin command therefore finds each job either tracked by a record or with
   its final status.

What a starting server does with an unfinished job (`job_record.py::boot_action`):

| Stored for the job | Action | Run folder |
| --- | --- | --- |
| no `archive` state, or no usable `end_cause` | published `FINISHED:ABANDONED`, with the reason `server restarted while the job was <status>` | kept as it is |
| `end_cause`, and `archive` `stored` or `done` | taken over by a record: the cleanup is finished, then the stored cause is published | removed by the cleanup |
| `end_cause`, `archive` `none`, and an observed exit of the server job in `sj_exit` | taken over by a record: resource statistics are discarded, the workspace is archived, the stored cause is published | archived and removed |
| `end_cause`, `archive` `none`, exit of the server job not observed | the stored cause is published, with `archive: skipped` and the detail `server restarted before the server job exit was observed` | kept as it is |
| `end_cause`, and `archive` `skipped` or `failed` | the stored cause is published | kept; the job credential is removed when the exit of the server job was observed |

- A job is reconciled once and only under its own id. A stored job whose meta names another job id
  is not handled at the start; `abort_job` by its store name answers with an error and changes
  nothing.
- A stored job whose id is not one that the server generates is abandoned by its status alone; no
  folder is looked at.
- The job credential is removed at server start only when the stored exit of the server job was
  observed. Otherwise it stays in the kept run folder until it expires: a server job that outlived
  the earlier server parent needs it to connect, and is then told to stop.
- No job event is fired for a job that is published or closed at server start: no component of this
  process saw it start.
- A job whose reconcile raised (its meta cannot be read on the second read, a claim write that
  failed) is tried again by every admission pass, and by an `abort_job` for it. A job whose meta
  cannot be read while the store is listed at start is skipped with one warning and stays as stored;
  an `abort_job` or the next start gives it its end.
- The server parent logs, for each such job,
  `job <id>: stored as <status> and not tracked by this server: published as <status> (...)` or
  `...: closing it as <status>, its stored end cause`.

A job process does not keep running a job that its parent no longer owns:

- A server job that outlives its parent ends when its parent-pid monitor fires (process launcher),
  or when a restarted server parent answers its probe or hello with `not_tracked`.
- The client jobs of such a job are stopped by `abort_jobs`: the restarted server parent does not
  protect any site for a job it does not track.
- A client parent that restarts adopts nothing. The implemented recovery on the client side is the
  replacement of a failed leaf client job by its own parent (section 8.3), see
  [client_job_recovery.md](client_job_recovery.md).
- One exception: a job process whose parent ended before the job process read its parent pid watches
  the process that adopted it. It ends with its run, or when a restarted parent that it reaches
  answers `not_tracked` (`job_launcher_and_job_handle.md` section 3.6).

Shutdown and restart of the server by an admin command
(`server/training_cmds.py::TrainingCommandModule._refuse_for_unfinished_jobs`,
`fed_server.py::FederatedServer.fl_shutdown`, `job_runner.py::JobRunner.stop_all`):

- Both are refused while the server works on a job that was not stopped by request, in any phase
  from the claim to the stored final status. A job that was aborted, and has not been published yet,
  does not block.
- When the server stops, admission is closed for good and every job without an end cause gets the
  cause `server_shutdown`. The call returns once each stop is recorded and stored; it does not wait
  for a job to end. Then `SYSTEM_END` is fired.
- The close worker keeps closing jobs until the process exits, so job events of a job that was
  stopped before or by the shutdown can be fired after `SYSTEM_END`.
- The server does not rely on finishing that work. A job whose final status is not stored when the
  process exits is published by the next server start from its stored end cause, as in the table
  above.
- `check_status server` shows the server as started while it works on any job whose final status is
  not stored (`server_engine.py::ServerEngine.get_engine_info`).

## 14. Simulator

The simulator reuses `ServerRunner`, the controllers, `WFCommServer`, the task commands, the job
roster and the task processing of `ClientRunner`, and replaces what is around them:

- There is no admin, job store, scheduler, `JobRunner`, launcher, parent and job process split,
  client heartbeat, outcome message or parent link. The job id is the constant `simulate_job`.
- One process plays the server parent, the server job and a stub of each client parent. Client work
  runs in `simulator_worker` subprocesses. With fewer threads than sites a worker exits after its
  turn, and the next turn of the site is a new process: a new `ClientRunner`, sync and `START_RUN`
  again.
- The server run has no parent, so it sends no hello, no probe and no report. Its roster holds the
  clients that registered with the simulator and no site policy of the job
  (`fed_server.py::FederatedServer.start_run`).
- A client whose run ended with a failure is stated as lost in that roster by the simulator itself
  (`simulator_runner.py::SimulatorRunner._report_failed_client`). The roster ends the run of a job
  that a site rejected as unsafe and a run that has lost every site. Any other lost site only ends
  the tasks that wait for it alone, and the workflow decides.
- When every client has finished, the main thread stops the server run with
  `stop_run(ABORTED, STOP_REQUESTED, "simulator run ended")` and joins the server thread. After a
  normal end that call changes nothing: the end cause is already `completed`. There is no external
  abort: a workflow that never ends blocks the run.
- The `RunStatus` values seen through `SimEnv` are derived in memory from the exit code of the run.

## 15. Timers

Every value is a default. A row marked "event" is a wait that ends as soon as what it waits for
happens; the value is its bound.

| Timer | Default | Where | Kind and effect |
| --- | --- | --- | --- |
| admission retry / idle rescan | 1 s / 30 s | `job_admission.py::ADMISSION_RETRY_INTERVAL`, `ADMISSION_IDLE_RESCAN` | event. 1 s only while jobs wait that the scheduler did not hand out; 30 s is a safety net when nothing woke admission |
| scheduler slots (`max_jobs`) | 1 in code, 4 provisioned | `job_scheduler.py::DefaultJobScheduler` | policy: no candidate is looked at when full |
| schedule backoff | 10 s doubling, cap 600 s; 10 attempts | `job_scheduler.py::DefaultJobScheduler._do_schedule_job` | policy: then `CAN_NOT_SCHEDULE` |
| `check_resource` / `deploy` / `start_job` | 15 s / 10 s (`admin_timeout`) / 20 s | `server_engine.py::ServerEngine.check_client_resources`, `job_admission.py::deploy_job`, `server_engine.py::ServerEngine.start_client_job` | request timeouts, on the admission thread |
| end cause write | 3 attempts, 0.5 s apart | `job_runner.py::CAUSE_PERSIST_ATTEMPTS`, `CAUSE_PERSIST_PAUSE` | retry after a failure |
| wait for the end cause write | 5 s for a stop request, 3 s for a report | `job_runner.py::CAUSE_RESOLVE_WAIT`, `REPORT_RESOLVE_WAIT` | event |
| kill of the server job after a stop | 30 s (`server_job_stop_timeout`) | `job_record.py::LifecycleConfig` | deadline; void when the process exits |
| kill of the server job after its report | 300 s (`server_job_end_timeout`) | `job_record.py::LifecycleConfig` | deadline; void when the process exits |
| exit presumed after a kill | 30 s | `job_record.py::LifecycleConfig` | deadline |
| client grace after `COMPLETED` | 60 s (`client_end_grace`) | `job_record.py::LifecycleConfig` | deadline: bounds the wait for the client reports and the protection from `abort_jobs` |
| exit watcher retry | 1 s doubling to 30 s | `job_runner.py::WATCH_RETRY_START`, `job_record.py::WATCH_RETRY_MAX` | retry after a failure |
| close retry / budget | 1 s doubling to 30 s / 60 s | `job_record.py::CLOSE_RETRY_CAP`, `ARCHIVE_RETRY_BUDGET` | retry after a failure; then the step is given up (never the publish) |
| worker error pause | 0.5 s | `job_runner.py::WORKER_ERROR_PAUSE` | after a worker failed to wait for its next work |
| client sweep | 5 s | `fed_server.py::BaseServer.client_cleanup` | period: "no heartbeat" is an absence |
| client heartbeat / timeout | 10 s / 600 s; retry 5 s | `communicator.py::Communicator.send_heartbeat` | reconciliation period / session loss |
| hello of the server job | 30 s budget; reply timeout 0.5 s doubling to 5 s; pause 0.1 s doubling to 1 s | `parent_link.py::ParentLink` | event; the budget covers the wait for the connection and all attempts |
| probe of the server job | every 3 s (`check_engine_frequency`), 2 s for the reply | `fed_server.py::FederatedServer._supervise_run`, `parent_link.py::ParentLink` | period; the end cause ends the wait at once |
| terminal report of the server job | 5 s for each attempt, 2 s between, 30 s after the run thread ended | `parent_link.py::ParentLink` | retry until acknowledged |
| end sequence without an owner | 10 s | `fed_server.py::FederatedServer.ORPHAN_END_GRACE`, `worker_process.py::ORPHAN_END_GRACE` | deadline, once the parent is gone or does not track the process |
| dead-client grace | 60 s (`dead_client_grace_period`), at least 30 s | `server_engine.py::ServerEngine._create_roster`, `job_roster.py::SUSPECT_MIN_GRACE` | deadline of a suspicion; a final loss has no grace |
| task monitor | 0.2 s | `wf_comm_server.py::WFCommServer._monitor_tasks` | period: exit conditions are time based |
| `wait_for_task` | 0.2 s | `wf_comm_server.py::WFCommServer.wait_for_task` | poll, kept: the wait has two wake sources, the retirement of the task and the abort signal |
| end-run readiness | 5 s, checked every 0.5 s (server job and client job) | `nvflare/private/fed/tbi.py` | bound; then `END_RUN` |
| `START_JOB` reply wait | 10 s | `client_executor.py::JobExecutor.start_app` | event: the launch was accepted |
| client parent stop grace | 10 s | `client_executor.py::JobExecutor._kill_time` | deadline on the monitor thread |
| client parent end grace | 300 s (`client_job_end_timeout`) | `client_executor.py::JobExecutor._kill_time` | deadline: after the report of a client job, a stop does not kill it earlier |
| launcher call retry | `poll_interval` of the handle, else 10 s | `client_executor.py::JobExecutor._retry_interval` | retry after a failure |
| unconfirmed cleanup | 10 s (`job_launch_cleanup_timeout`); reminder every 300 s | `client_executor.py::JobExecutor._supervise` | time before a run is shown as "cleanup pending" |
| outcome message of the client parent | 5 s for each attempt; final message 3 attempts with waits of 2 s and 4 s | `client_executor.py::JobExecutor._send_final_outcome` | retry while the server did not get it |
| status notification of the client job | 5 s for each try, 0.5 s between, 15 s | `client_app_runner.py::ClientAppRunner._notify` | retry of an acknowledged request |
| sync of the client job | 2 s for each try, 0.5 s between, 60 s | `client_runner.py::ClientRunner.init_run` | event: ends at a stop |
| task fetch interval | 2 s supplied by the server; 0.5 s default | `client_runner.py::ClientRunner._try_run` | pull period; ends at once at a stop |
| result publication backoff | 5 s, no limit | `client_runner.py::ClientRunner._send_task_result_impl` | retry until the server says the task is gone; ends at a stop |
| job heartbeat | 10 s | `client_runner.py::ClientRunner._send_job_heartbeat` | period |
| log stream drain in `END_RUN` | 0.5 s poll, 60 s cap | `nvflare/app_common/logging/job_log_streamer.py` | bounded drain |
| exit of a job process | no sleep before the cleanup; cleanup at most 3 s; command callbacks at most 5 s; other threads at most 2 s; parent monitor join at most 2 s | `mpm.py::MainProcessMonitor.run`, `job_process_cleanup.py::shutdown_job_process_runtime`, `runner_process.py::THREAD_GRACE_TIME` | bounds of event waits |

## 16. Properties to rely on, and limits to know

Properties:

1. One owner. The server parent has one record for each job it works on, one lock, and one way to
   change a record. "Finishing" is a phase of the record, derived from it.
2. One outcome. The end cause is set once and is the final status. It is stored before any process
   is told to stop, so a server restart cannot change an outcome that was decided.
3. One authority for success. Only the report of the server job makes a job `COMPLETED`. Client
   reports and exit codes never do, and never undo it.
4. One policy for losing a site. Every way of losing a site ends in the job roster of the server
   job, which applies `min_sites`, the required sites and "all sites lost".
5. No job process outlives the ownership of its parent for long: a parent answers a job process it
   does not track with a stop, and the client heartbeat stops client jobs that the server does not
   run.
6. No request to another process is sent while a lock of the job state is held, and no stop waits
   for the process it stops.
7. Waits are event waits with a bound, deadlines, or retries after a failure (section 15).
8. A worker thread survives a failure of one job: job admission, the finalizer, the close worker,
   the client sweep and the task monitor each guard their pass.

Limits:

1. A server job that hangs is not detected. Nothing times out a live process before an end cause
   exists.
2. The state of a site reaches the server job with a delay of up to one sweep (5 s) plus one probe
   (3 s).
3. The server job holds, for the whole job, the session token that each participant had when the
   hello was answered. A client job that is launched with a later token of its site is refused for
   the rest of the job.
4. A failure of the server job before its cell exists cannot be reported. The job gets the text of
   the exit code; the error is in the log of the server job only.
5. The reason that a site gives for the end of its client job is logged by the server parent and not
   stored with the job.
6. `abort_job` waits up to 5 s for the write of the end cause. With a slower job store the admin
   client can see a timeout although the stop was accepted.
7. A stopping server does not terminate a server job before its stop deadline. A server job that a
   launcher keeps alive beyond the server parent (a queued allocation, a container) ends when it
   finds no parent or is told `not_tracked`; the job itself is published by the next server start.
8. The locks of the workspace and of the job store are released only by the exit of the process. A
   restart fails while the old server process still holds them. The job store lock does not cover a
   volume that is mounted exactly at a job store path that is not the root of the storage.
9. A job that cannot be reconciled is tried again by every admission pass without a backoff.
10. `wf_lock` is held across a whole result submission (section 9.3).
11. The simulator roster holds no `min_sites` and no required sites (section 14).

## 17. How this is verified, and what is not

- The record is pure: `tests/unit_test/private/fed/server/job_record_test.py` drives it with events
  and a clock, and checks replies, effects and the consistency of the record after each step.
- The runner, job admission, the close worker and the reconciliation at server start are tested
  against a real job manager and file storage, with launcher and site stand-ins
  (`tests/job_lifecycle_test_utils.py`): `job_runner_test.py`, `job_admission_test.py`,
  `job_runner_finalizer_test.py`, `job_runner_reconcile_test.py`, `job_runner_concurrency_test.py`
  and the black-box scenarios of `job_lifecycle_scenarios_test.py`, all under
  `tests/unit_test/private/fed/server/`.
- The job roster, the parent link and the command agent of the server job have their own unit tests
  in the same folder (`job_roster_test.py`, `parent_link_test.py`, `server_command_agent_test.py`),
  the client parent in `tests/unit_test/private/fed/client/client_executor_test.py`, the task layer
  in `tests/unit_test/apis/impl/`.
- Real processes: `tests/integration_test/fast/server_job_process_test.py` starts a server job
  process against a stand-in parent (report, stop in the hello answer, abort, panic, boot failure,
  loss of the parent). `tests/integration_test/fast/job_lifecycle_e2e_test.py` runs a federation with
  the process launcher: abort followed by a server restart, a killed server parent, a restarted
  client parent. `tests/integration_test/fast/cj_recovery_e2e_test.py` covers the replacement of a
  client job. CI runs `server_job_process_test.py` serially through
  `ci/run_process_contracts.py`; the two end-to-end tests are selected in
  `.github/workflows/premerge.yml`.
- The scenarios of a POC federation (abort, kill and restart of each process in each phase of a job)
  are a manual check against the final tree; they are not kept in the repository and are not part
  of this list.
- Not covered by a test that runs a real backend: the docker, Kubernetes and Slurm launchers on the
  server side (the handle callback and the stop rules are tested with stand-ins), the parent-pid
  monitor inside a container, and client hierarchies in a live federation.
