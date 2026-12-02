# Job and Task Lifecycle (as implemented)

Status: descriptive, derived from source at `main` @ `49ef9b95c`. It documents what the code does,
not what it should do. Section 12 describes what the open PR #5865 ("Make server job outcomes
authoritative with bounded report collection") changes.

Evidence is given as `ABBR:lines` using the source map below. Line numbers are for `49ef9b95c`.
Statements marked "(code reading)" are races or orderings derived from the code and not executed;
"(observed)" marks behaviour seen in live POC runs (section 17).

| Abbr | File |
| --- | --- |
| `JR` | `nvflare/private/fed/server/job_runner.py` |
| `SE` | `nvflare/private/fed/server/server_engine.py` |
| `FS` | `nvflare/private/fed/server/fed_server.py` |
| `JC` | `nvflare/private/fed/server/job_cmds.py` |
| `SCH` | `nvflare/app_common/job_schedulers/job_scheduler.py` |
| `SR` | `nvflare/private/fed/server/server_runner.py` |
| `SC` | `nvflare/private/fed/server/server_commands.py` |
| `SCA` | `nvflare/private/fed/server/server_command_agent.py` |
| `SAR` | `nvflare/private/fed/server/server_app_runner.py` |
| `RP` | `nvflare/private/fed/app/server/runner_process.py` |
| `WF` | `nvflare/apis/impl/wf_comm_server.py` |
| `CE` | `nvflare/private/fed/client/client_executor.py` |
| `CEN` | `nvflare/private/fed/client/client_engine.py` |
| `CR` | `nvflare/private/fed/client/client_runner.py` |
| `CAR` | `nvflare/private/fed/client/client_app_runner.py` |
| `COM` | `nvflare/private/fed/client/communicator.py` |
| `WP` | `nvflare/private/fed/app/client/worker_process.py` |
| `MPM` | `nvflare/fuel/f3/mpm.py` |

## 1. Processes, threads and channels

A job involves four kinds of long-lived process (five with task workers):

| Name | Process | Main objects | Threads that matter |
| --- | --- | --- | --- |
| Admin | CLI / FLARE API session | `Session` | caller thread |
| SP | server parent | `FederatedServer`, `ServerEngine`, `JobRunner`, scheduler, job store | `JobRunner.run` (admission, 1 s poll); `_job_complete_process` (the only finalizer, 1 s poll); `client_cleanup` (dead-client sweep every 5 s against `heart_beat_timeout`, runs `notify_dead_client`); one `wait_for_complete` per SJ; one `_remove_run_processes` per abort; cell callback threads (admin commands, heartbeats, outcome reports, `quit`, SJ parent-listener commands) |
| SJ | server job, one per job | `ServerRunner`, controllers, one `WFCommServer` per workflow | MainThread (boot, then a 3 s loop that only sends the parent heartbeat); `run_engine` (runs `ServerRunner.run`, i.e. the workflows); `wf_task` monitor per workflow (0.2 s); cell callback threads (task requests); parent-pid monitor (1 s) |
| CP | client parent, one per site | `FederatedClient`, `ClientEngine`, `JobExecutor` | heartbeat thread (10 s, also runs heartbeat `ABORT_JOBS` cleanup); one monitor thread per job (`_wait_child_process_finish`, reused across CJ replacements); cell callback threads (`deploy`, `start_job` including the launcher call, `abort`, `notify_job_status`); one short-lived thread per handle `terminate()` |
| CJ | client job, one per job per site | `ClientRunner`, executors | MainThread does everything (boot, sync, fetch loop, end-run events); job-heartbeat thread; parent-pid monitor; cell callback threads |
| TW | task worker (only with `execution_lifetime: "task"`) | one task attempt | see section 9.5 |

```mermaid
flowchart TB
    Admin["Admin"]
    subgraph server["Server site"]
        SP["SP server parent"]
        SJ["SJ server job"]
    end
    subgraph client["Client site, one per site"]
        CP["CP client parent"]
        CJ["CJ client job"]
    end
    Admin -->|"1 admin commands"| SP
    SP -->|"2 spawn, abort, dead-job notice"| SJ
    SJ -->|"3 get_clients, run status, heartbeat"| SP
    SP -->|"4 check, deploy, start, abort"| CP
    CP -->|"5 heartbeat with job ids, outcome report"| SP
    CP -->|"6 spawn, abort"| CJ
    CJ -->|"7 STARTED, READY, STOPPED"| CP
    CJ -->|"8 tasks, sync, task check, job heartbeat"| SJ
    SJ -->|"9 end_run"| CJ
    CJ -.->|"10 get_clients after a failed sync"| SP
```

| # | From to | Cell channel | Messages |
| --- | --- | --- | --- |
| 1 | Admin to SP | admin (HCI) | `submit_job`, `abort_job`, `delete_job`, queries |
| 2 | SP to SJ | launcher spawn, then `server_command` | `abort`, `handle_dead_job`, queries (`get_run_info`, `show_stats`, `get_errors`, `reset_errors`, `configure_job_log`, `app_command`) |
| 3 | SJ to SP | `server_parent_listener` | `get_clients`, `update_run_status`, `heartbeat` |
| 4 | SP to CP | `admin` | `scheduler.check_resource`, `train.deploy`, `train.start_job`, `train.abort`, `cancel_resource` |
| 5 | CP to SP | `task` | `register`, `heart_beat`, `report_job_failure` (the job outcome report, sent for success too), `quit` |
| 6 | CP to CJ | launcher spawn, then `client_command` | `abort`, queries |
| 7 | CJ to CP | `admin` | `train.notify_job_status` with `STARTED`, `READY`, `STOPPED` |
| 8 | CJ to SJ | `server_command` and `aux_communication` | `get_task`, `submit_update`; `__sync_runner__`, `__task_check__`, `__job_heartbeat__` |
| 9 | SJ to CJ | `aux_communication` | `__end_run__` |
| 10 | CJ to SP | `server_parent_listener` | `get_clients`, only after the sync budget ran out (section 4.2) |

Notes on the wire:

- CJ task and aux traffic goes to its parent's job cell: `server.<job_id>` (the SJ) for a top-level
  client, `<parent client fqcn>.<job_id>` (the parent's CJ) in a client hierarchy. A CJ therefore
  also serves `get_task`, `submit_update`, `sync_runner`, `task_check` and `job_heartbeat` to child
  CJs (`COM:141-152`, `CR:982-1009`). The diagrams in this document show the flat case.
- With the default `allow_adhoc_conns: false`, CJ to SJ traffic is physically forwarded by the SP
  root cell. No SP handler runs, but in secure mode the SP auth filter validates every transiting
  message. With ad-hoc connections enabled, SJ and CJ can connect directly and bypass SP.
- Each CJ opens its own connection to the SP listener besides the one to its CP; the SJ connects
  only to SP's internal listener. Both close their cell before the 3 s mpm sleep, so a job process
  is unreachable for its last 3 to 4 s while its parent still tracks it (observed).
- Fire-and-forget (no reply read, no retry): SJ `update_run_status`, SJ `heartbeat`, SJ `end_run`
  to clients, CJ `job_heartbeat`, CP `abort` to CJ, SP `handle_dead_job` to SJ.
- Handlers that exist but have no sender: SJ `shutdown`/`heartbeat`/`server_state` commands; CJ
  `check_status`/`shutdown`; `abort_task` end to end (its handler calls a method that does not exist).

## 2. Where the state lives

The persisted job status is coarse. The real lifecycle is spread over in-memory structures in four
processes. None of them survives a restart of its process.

| Owner | Variable | Meaning | Writers |
| --- | --- | --- | --- |
| SP job store | meta `status` | user-visible `RunStatus` | 8 live write sites (`create`, `clone`, 6 `set_status` calls), grouped as W1 to W5 in section 3 |
| SP `JobRunner` | `_starting_jobs` | start claim: admission thread owns the job | `JobRunner.run` (`JR:979-987`, `JR:1083-1085`) |
| SP `JobRunner` | `running_jobs[job]` | job is tracked for completion | set after `_start_run` returned (`JR:1027-1028`); removed by a failed start (`JR:1033-1035`) and by the finalizer (`JR:727-737`) |
| SP `Job` | `run_aborted` | abort intent | `stop_run` / `mark_run_aborted` (`JR:1187-1200`), only if the job is in `running_jobs` |
| SP `JobRunner` | `_pending_client_outcomes[job]` | clients whose outcome report is still awaited | set before `start_job` is sent (`JR:469-470`), narrowed to the clients that replied (`JR:520-521`); resolved by reports, heartbeats, dead clients; popped by `fail_run`, a failed start and the finalizer |
| SP `JobRunner` | `_finished_job_states[job]` | latched verdict + archive progress | finalizer only (`JR:636-650`) |
| SP `ServerEngine` | `run_processes[job]` | SJ is alive: handle, participants (keyed by session token), `PROCESS_FINISHED`, `PROCESS_EXE_ERROR`, `PROCESS_RETURN_CODE` | section 8.1 |
| SP `ServerEngine` | `exception_run_processes[job]` | "this SJ did not end cleanly" | 3 writers, section 6 |
| SP scheduler | `scheduled_jobs` | concurrency slot, limit `max_jobs` | `JOB_STARTED` / `JOB_COMPLETED` / `JOB_ABORTED` events |
| SJ `ServerRunner` | `status` (`init`, `started`, `done`), `abort_signal`, `current_wf` | run phase, gate for client requests | section 8.2 |
| SJ fl_ctx | sticky `FATAL_SYSTEM_ERROR` | the only error signal sent to SP | `SR:288-292` (event handler); `SAR:84-86` (exception escaping `start_server_app`; lost for config and `get_clients` failures, which precede the run manager, so SP sees those only as a non-zero exit code) |
| SJ `WFCommServer` | `_tasks`, `_client_task_map`, history, `_dead_clients` | task state, one set per workflow | section 9 |
| CP `JobExecutor` | `run_processes[job]`: `STATUS`, `_run_state.phase`, `_abort_requested`, handle, restart budget | CP view of one run | section 8.3 |
| CJ `ClientRunner` | `run_abort_signal`, `_run_abort_requested`, `running_tasks` | the only loop control | section 8.4 |

## 3. Persisted job status (`RunStatus`)

```mermaid
stateDiagram-v2
    state "FINISHED:CAN_NOT_SCHEDULE" as CANT
    state "FINISHED:FAILED_TO_RUN" as FAILED
    state "FINISHED:ABORTED" as ABORTED
    state "FINISHED:COMPLETED" as COMPLETED
    state "FINISHED:EXECUTION_EXCEPTION" as EXC
    state "FINISHED:ABNORMAL" as ABNORMAL

    [*] --> SUBMITTED: W1 submit_job or clone_job
    SUBMITTED --> CANT: W2 scheduler gives up
    SUBMITTED --> DISPATCHED: W3 deploy ok and start claimed
    DISPATCHED --> RUNNING: W3 start returned
    SUBMITTED --> FAILED: W3 exception in deploy
    DISPATCHED --> FAILED: W3 exception in start
    SUBMITTED --> ABORTED: W4 admin abort before claim
    DISPATCHED --> ABORTED: W4 only for an orphaned job
    RUNNING --> COMPLETED: W5
    RUNNING --> ABORTED: W5
    RUNNING --> EXC: W5
    RUNNING --> ABNORMAL: W5
```

| Writer | Where | Thread | Guard |
| --- | --- | --- | --- |
| W1 | `SimpleJobDefManager.create` / `clone` (`nvflare/apis/impl/job_def_manager.py:308-352`) | SP upload / admin callback | validation ok; no approval step exists |
| W2 | `DefaultJobScheduler.schedule_job` (`SCH:316-340`) | `JobRunner.run` | `schedule_count >= max_schedule_count` (10) or the job is unschedulable by construction; status is not re-read. Evaluated only on passes with at least one registered client and a free slot |
| W3 | `JobRunner.run` (`JR:968-1030`, failure `JR:1031-1082`) | `JobRunner.run` | status re-read as `SUBMITTED` twice; `FAILED_TO_RUN` is skipped if the stored status is already `FINISHED:ABORTED` |
| W4 | `JobRunner.abort_before_start` (`JR:1090-1099`) | SP admin callback | under `_start_lock`; job not in `_starting_jobs`; status `SUBMITTED` or `DISPATCHED` |
| W5 | `JobRunner._job_complete_process` (`JR:602-743`, write at `JR:720`) | finalizer | job in `running_jobs`, SJ key gone from `run_processes`, verdict latched, archive attempted |

Facts that are easy to miss:

- `APPROVED` is never written or read. `FINISHED:ABANDONED` has only an uncalled writer
  (`update_unfinished_jobs`, `JR:1168-1181`).
- No writer sets `SUBMITTED` again: deploy or start failure is terminal, never retried.
- `RUNNING` is the only pre-terminal state after start, so it also covers "SJ has exited and SP is
  waiting, archiving or publishing" (section 5).
- `duration` in the job meta is computed at the terminal status write, so it includes the
  client-outcome wait and the archive, not only the SJ run (observed).
- Nothing reconciles the store when SP starts. A job left `RUNNING` by a dead SP can be neither
  aborted (`is not running`) nor deleted (`delete_job` refuses `DISPATCHED`/`RUNNING`, `JC:634-705`).
  A job left `DISPATCHED` can be aborted (W4).
- `delete_job` removes the stored job for any other status. It takes neither `_start_lock` nor
  `JobRunner.lock` and ignores `_starting_jobs`. If a `SUBMITTED` job is deleted while the
  admission thread holds it, the next
  status re-read dereferences `None` (`JR:1101-1104`, called at `JR:968` outside the `try` and at
  `JR:1068` inside the failure handler) and the admission thread dies: nothing is scheduled until SP
  restarts (code reading).
- Every status write is an unlocked read-modify-write of the whole meta file from three SP threads.
  Two lost-update windows follow (code reading): W2 can overwrite a W4 abort made during the same
  scheduling pass with `CAN_NOT_SCHEDULE`, and the scheduler's meta refresh for a "not now" job
  (`SCH:329-336`) can restore `SUBMITTED` over a W4 abort.

## 4. Happy path

### 4.1 Submit to RUNNING

Steps 4 to 18 run inline on the single `JobRunner.run` thread, one job per 1 s pass.

```mermaid
sequenceDiagram
    autonumber
    actor Admin
    participant SP
    participant ST as Job store
    participant CP as CP (each site)
    participant SJ
    participant CJ
    Admin->>SP: submit_job (zip upload)
    SP->>ST: validate, create job, status SUBMITTED
    SP-->>Admin: job id
    loop JobRunner.run thread, every 1 s
        SP->>ST: get_jobs_to_schedule (status is SUBMITTED)
        SP->>CP: scheduler.check_resource (15 s)
        CP-->>SP: resources ok, reservation token
        SP->>ST: re-read job, must still be SUBMITTED
        SP->>SP: deploy server app into run dir
        SP->>CP: train.deploy with app zip (10 s)
        CP-->>SP: deployed
        Note over SP: start claim under _start_lock
        SP->>ST: status DISPATCHED
        SP->>SJ: launch through job launcher
        Note over SP: run_processes[job] inserted, wait_for_complete thread spawned
        SP->>SP: pending client outcomes = deployed clients
        SP->>CP: train.start_job with token (20 s)
        CP->>CJ: allocate, launch, spawn monitor thread
        CP-->>SP: started
        SP->>SP: fire JOB_STARTED (slot taken), running_jobs[job] set
        SP->>ST: status RUNNING
        Note over SP: start claim released
    end
```

Evidence: submit `JC:1986-2097`; loop `JR:940-1088`; scheduler `SCH:119-290` (one candidate),
`SCH:316-340`, `SCH:364-430` (attempt limit, backoff, status write); deploy `JR:240-405`; start
`JR:407-525`; SJ launch `SE:207-381`; CP handlers `nvflare/private/fed/client/scheduler_cmds.py:65-152`,
`nvflare/private/fed/client/training_cmds.py:97-154`; CP start `CE:464-610`.

Details:

- The job folder is signed by the admin client only if its kit has a key. `submit_job` does not
  verify signatures; verification happens at deploy on SP and on each CP.
- Two gates sit before any candidate is tried: the pass is skipped while no client is registered
  (`JR:953-955`), and the scheduler looks at no candidate while `scheduled_jobs` is at `max_jobs`
  (`SCH:368-370`; code default 1, provisioned default 4). In both cases jobs stay `SUBMITTED` with
  no attempt counted.
- Scheduler outcomes for one candidate: scheduled; not now (resources or sites missing, job stays
  `SUBMITTED`, backoff 10 s doubling to 600 s); never (`FINISHED:CAN_NOT_SCHEDULE`).
- Deploy tolerates client errors and timeouts unless `min_sites` or a required site is violated.
- Start is both stricter and looser than deploy. An explicit error reply to `start_job` from any
  one client fails the whole job (`FINISHED:FAILED_TO_RUN`). A timeout is tolerated; with the
  default non-strict check (`strict_start_job_reply_check`), `min_sites` and required sites are not
  checked at start. The timed-out client is removed from the job's `JOB_CLIENTS` meta and from the
  pending-outcome set (SP neither waits for nor accepts its outcome), but stays in the
  `run_processes[job]` participants, so SP still aborts it, and the SJ and the other CJs keep the
  original list.
- With docker or k8s launchers the SJ launch blocks the admission thread until the container or pod
  is running or the wait gives up. The launcher returns a handle either way, so the start continues
  and a never-started SJ surfaces through `wait_for_complete` and the finalizer, not as
  `FAILED_TO_RUN`. With the process launcher the launch returns right after spawn.
- Any exception from deploy through the `RUNNING` write: abort what was started, cancel all
  reservations, write `FINISHED:FAILED_TO_RUN`, fire `JOB_ABORTED` (`JR:1031-1082`).

### 4.2 Both job processes boot, sync and run tasks

```mermaid
sequenceDiagram
    participant SP
    participant SJ
    participant CP
    participant CJ
    Note over SJ: boot, create cell server.JOBID, register command handlers, build workflows
    SJ->>SP: get_clients (retry 1 s, 30 s budget)
    SP-->>SJ: participants of run_processes[job]
    Note over SJ: ServerRunner status init, spawn run_engine thread
    SJ->>SJ: fire START_RUN, status started, start workflow 1
    loop every 3 s, MainThread
        SJ-)SP: heartbeat (fire-and-forget)
    end
    Note over CJ: boot, build components, create cell CP.JOBID, register command handlers
    CJ->>CP: notify_job_status STARTED
    CJ->>SJ: sync_runner (2 s per try, 60 s budget)
    SJ-->>CJ: ok
    CJ->>CJ: fire ABOUT_TO_START_RUN, START_RUN
    CJ->>CP: notify_job_status READY
    loop CJ MainThread until run_abort_signal
        CJ->>SJ: get_task
        SJ-->>CJ: assignment, or try_again, or end_run
        CJ->>CJ: execute task
        CJ->>SJ: task_check, then submit_update
        SJ-->>CJ: receipt
    end
    loop every 10 s
        CJ-)SJ: job_heartbeat (fire-and-forget)
        CP->>SP: heart_beat with job ids
        SP-->>CP: reply, may carry ABORT_JOBS
    end
```

Evidence: SJ boot `RP:52-147`, `FS:707-751`, `SAR:53-83`, `SE:924-967`, SP reply `FS:648-664`,
`FS:1223-1275`; ServerRunner `SR:139-273`; CJ boot `WP:50-146`, `CAR:54-103`; CJ sync and loop
`CR:949-1086`, `CR:695-771`; CP notify handler `CE:778-790`; CP heartbeat `COM:686-746`.

Details:

- `get_clients` doubles as the "SP has registered me" handshake. If SP has no `run_processes` entry
  after 30 s the SJ raises and exits.
- `STARTED` means "command channel is up", not "running". `READY` is sent after sync and `START_RUN`;
  CP keeps the public status `STARTED` and only resets the CJ restart counter.
- There is no readiness handshake between SJ and CJs. A CJ that syncs late simply starts polling.
  While the SJ is still booting, a CJ's `sync_runner` gets a cell error, so it cannot get past sync.
- SJ and CJs are spawned within milliseconds and boot concurrently. The first request of a job
  process to its parent goes out before the connection is up and fails fast, so a normal boot pays
  one retry: 1 s for SJ `get_clients`, 0.5 s for the CJ `STARTED` notify. The CJ sync sleeps 0.5 s
  before every try, the first included (observed).
- If the CJ sync budget runs out, the CJ asks SP `get_clients` once: "job not registered" ends the
  CJ cleanly (notify `STOPPED`, exit 0, no run events); anything else raises (exit 101, no
  `STOPPED`). The 101 exit is restartable: on a leaf site the CP replaces the CJ (section 8.3, up to
  3 replacements because `READY` never arrives), each with a fresh 60 s budget. Only then is the
  failure reported to SP.

### 4.3 Normal end

```mermaid
sequenceDiagram
    participant ST as Job store
    participant SP
    participant SJ
    participant CP
    participant CJ
    Note over SJ: last workflow returns
    SJ->>SJ: status done, fire ABOUT_TO_END_RUN
    SJ-)CJ: end_run (fire-and-forget, not awaited)
    par server side
        SJ->>SJ: CHECK_END_RUN_READINESS (max 5 s), fire END_RUN
        Note over SJ: MainThread 3 s loop notices the run thread ended
        SJ-)SP: update_run_status, no error (fire-and-forget)
        SP->>SP: run_processes[job] PROCESS_FINISHED set
        Note over SJ: archive, stop cell, 3 s mpm sleep, exit code 0
        SP->>SP: wait_for_complete sees exit, rc 0, pops run_processes[job]
        loop finalizer, every 1 s
            SP->>SP: job in running_jobs but not in run_processes
            Note over SP: verdict COMPLETED, wait while outcomes are pending (max 900 s)
        end
    and client side, per site
        CJ->>CJ: run_abort_signal set, fetch loop exits
        CJ->>CJ: ABOUT_TO_END_RUN, readiness (max 5 s), END_RUN (no deadline)
        CJ->>CP: notify_job_status STOPPED
        Note over CJ: stop cell, archive, 3 s mpm sleep, exit code 0
        CP->>CP: monitor sees exit, releases run, frees resources
        CP->>SP: outcome report, code 0 (once, 5 s)
        SP->>SP: this client's pending outcome resolved
    end
    SP->>SP: nothing pending, verdict latched
    SP->>ST: save outputs and workspace
    SP->>ST: status FINISHED COMPLETED
    SP->>SP: drop running_jobs[job], fire JOB_COMPLETED (slot freed)
    CP->>SP: heart_beat
    SP-->>CP: ABORT_JOBS for any job the CP still lists
```

Evidence: SJ end `SR:242-273`, `FS:1256-1265`, `SAR:89-99`, `SE:969-980`, `FS:665-677`; SP exit
handling `SE:233-269`; finalizer `JR:602-743`; CJ end `CR:965-980`, `CR:1178-1230`, `CAR:95-103`; CP
finalization `CE:1167-1368`; outcome `FS:995-1061`; heartbeat shield `FS:1112-1125`.

Details:

- The two branches race. Both take a few seconds, so an outcome report can reach SP before the SJ
  entry is popped; SP accepts it at any time after start. The finalizer then finds nothing pending
  on its first pass and does not wait at all.
- The SJ never waits for clients to finish. Its only client-facing waits are drains of inbound
  client traffic after `end_run` was sent: the readiness check (max 5 s) and, if a client fed event
  was received during the run, a 2 s fed-event grace inside `END_RUN`. The only thing that waits
  for client completion is the SP finalizer.
- A synced CJ learns the run is over in three ways: the `end_run` aux message, a `get_task` reply
  that is the special task `__end_run__` (backstop for a lost message), or an abort from its CP. A
  CJ that never synced learns it from SP `get_clients` (section 4.2).
- While outcomes are pending, the job stays `RUNNING` in the store, keeps its scheduler slot, blocks
  admin shutdown and restart, and its CJs are shielded from heartbeat `ABORT_JOBS`.
- SJ and CJ exit codes are 0 for normal end, abort and in-run fatal error alike. See section 7.
- The CJ fetch loop tests `run_abort_signal` only between iterations, after an uninterruptible
  sleep of the fetch interval (`CR:699-702`). The end-run sequence therefore starts up to 2 s after
  `end_run` arrived, and can run with the SJ already unreachable (observed).
- The `__end_run__` reply exists only until the SJ MainThread's next 3 s tick closes command
  admission and the cell. A CJ still in a task or in its fetch sleep after that gets a cell error
  and depends on SP `train.abort` or `ABORT_JOBS` (code reading).
- On a provisioned site the CP injects a `JobLogStreamer` into every client job. Its `END_RUN`
  handler joins the log stream thread, so CJ `END_RUN` takes 0.5 to 1 s even without application
  handlers (60 s cap). After the CJ exit the CP uploads the job's error log to SP (observed).
- CJ teardown ends by joining its parent-pid monitor (up to 1 s). The monitor calls
  `ClientRunner.abort()` on its way out, so every normally ended CJ logs `Client is stopping ...`
  after `STOPPED`. That is not an abort; an abort from the CP logs `Received command to abort job`.
- With defaults `FINISHED:COMPLETED` is published about 5 to 8 s after the last workflow returns
  (7.0 s observed), all of it fixed sleeps and polls: SJ up to 3 s (main loop) + 3 s (mpm); each CJ
  up to 2 s (fetch sleep) + `END_RUN` handlers + up to 1 s (monitor join) + 3 s (mpm); then one
  finalizer pass and the archive.

## 5. What `RUNNING` hides: the SP completion pipeline

Per job, driven only by the finalizer thread. "SJ gone" means the job id is no longer a key of
`engine.run_processes`; it does not mean the process was confirmed dead.

```mermaid
stateDiagram-v2
    [*] --> TRACKED: start returned, running_jobs set
    TRACKED --> AWAIT_CLIENT_OUTCOMES: SJ gone, clean, clients pending
    TRACKED --> LATCHED_AWAIT_REPORTS: SJ gone, abnormal
    TRACKED --> ARCHIVING: SJ gone, clean, nothing pending
    AWAIT_CLIENT_OUTCOMES --> ARCHIVING: all resolved or 900 s passed
    AWAIT_CLIENT_OUTCOMES --> LATCHED_AWAIT_REPORTS: turned abnormal while waiting
    LATCHED_AWAIT_REPORTS --> ARCHIVING: client resource reports in, or 20 s
    ARCHIVING --> ARCHIVING: save failed, retry up to 60 s
    ARCHIVING --> PUBLISHING: saved, unsupported, or 60 s of failures
    PUBLISHING --> PUBLISHING: set_status failed, retry forever
    PUBLISHING --> [*]: terminal status written, maps cleared, events fired
```

Evidence: `JR:602-743`; constants `JR:81-93`, `JR:146-148`.

- "Abnormal" = `Job.run_aborted` is set, or classification of `exception_run_processes[job]` is not
  `COMPLETED`.
- The verdict is latched (`_FinishedJobState`) when the pipeline leaves `TRACKED` /
  `AWAIT_CLIENT_OUTCOMES`. Until then it is open: an abort, a client failure report (`fail_run`) or
  a lost client can still turn a cleanly finished job into `ABORTED`, `EXECUTION_EXCEPTION` or
  `ABNORMAL`.
- At the latch, if `run_aborted` is false and an exception entry exists, SP sends `train.abort`
  once to the connected clients in that entry's participant list (`JR:776-787`). Entries from the
  SJ report or `wait_for_complete` carry the real participants. An entry created by `fail_run`
  after the SJ was gone has none (`JR:1215-1216`), so nothing is sent and the remaining CJs are
  stopped only by heartbeat `ABORT_JOBS`.
- That latch-time `train.abort` is a blocking request on the finalizer thread (2 s). A CP replies
  only when `abort_app` returns, i.e. once its CJ is released, so with a running CJ the request
  usually runs into its timeout and SP later logs `no waiter for req ... the reply is too late`
  (observed).
- At an abnormal latch the finalizer first drops the job's pending-outcome set (`JR:614-616`). A CP
  outcome report that arrives later is answered OK and logged `Dropped terminal outcome for
  untracked job/client`; its code is ignored. The resource report in the same message is still
  accepted (`FS:1028-1044`), which is what ends `LATCHED_AWAIT_REPORTS` before the 20 s (observed).
- `ARCHIVING` starts by closing resource statistics: the SJ's handoff file is read and one summary
  of the accepted reports is written into the run dir (`JR:659-684`). Then outputs and workspace
  are saved.
- After publishing: `JOB_ABORTED` is fired only for `FINISHED:ABORTED`; `JOB_COMPLETED` is fired
  always. Either one frees the scheduler slot. `JOB_CANCELLED` is never fired.
- The pipeline is one thread doing archive I/O inline, so one slow archive delays every other job.
  The loop has no top-level exception guard (`JR:604-743`); only stats finalization, the workspace
  save, `set_status` and the traffic retirement are wrapped. If the thread dies, no job leaves
  `RUNNING` and no slot is freed, while admission keeps running.

## 6. How the final status is decided

Two inputs, both in SP memory:

| Input | Writers |
| --- | --- |
| `Job.run_aborted` | `stop_run` (admin `abort_job`, client outcome 102, shutdown, CC manager) and `mark_run_aborted` (heartbeat from an SJ that SP does not track). Set after the abort messages were sent, and only if the job is in `running_jobs` (`JR:1187-1200`). |
| `exception_run_processes[job]` | (a) SJ `update_run_status` with `execution_error` true (`FS:665-677`); (b) `wait_for_complete` on a non-zero return code, only if no entry exists yet (`SE:253-268`); (c) `fail_run` from a client outcome or a missing client (`JR:1202-1228`). `fail_run` reuses the exception entry, else the live `run_processes` dict, else a new dict without participants, and merges its code: a recorded 104 is never replaced, 9 never replaces a recorded code, any other code overwrites (`JR:1212-1222`). |

Decision table, first match wins (`JR:644-647`, `JR:745-774`):

| # | Condition | Status |
| --- | --- | --- |
| 1 | `job.run_aborted` | `FINISHED:ABORTED` |
| 2 | no exception entry | `FINISHED:COMPLETED` (also when the SJ never reported anything) |
| 3 | return code 104 (infrastructure error) | `FINISHED:ABNORMAL` |
| 4 | return code 9 (aborted) | `FINISHED:ABORTED` |
| 5 | return code 1, 101, 102 or 103 | `FINISHED:EXECUTION_EXCEPTION` (wins over a clean SJ report) |
| 6 | SJ reported, with `execution_error` | `FINISHED:EXECUTION_EXCEPTION` |
| 7 | SJ reported, no error, other or no code | `FINISHED:COMPLETED` |
| 8 | SJ never reported, return code -9 | `FINISHED:ABNORMAL` (no built-in launcher handle returns -9) |
| 9 | SJ never reported, any other code | `FINISHED:EXECUTION_EXCEPTION` |

The return code in rows 3 to 5 can be a client-reported code, not only the SJ's own.

What a client can do to the verdict (`FS:995-1061`; last row `FS:1194-1202`), only while its name
is still in the pending set:

| CP-reported code | SP action | Result |
| --- | --- | --- |
| 0, 1, 127, other | resolve the slot only | no effect |
| 101, 103 (sent on as 101) | `fail_run`: record the code, drop all pending slots. SJ still in `run_processes`: also `train.abort` to connected participants and `abort` to the SJ. SJ gone: nothing is sent | `FINISHED:EXECUTION_EXCEPTION` |
| 104 | same | `FINISHED:ABNORMAL` |
| 9 | same | `FINISHED:ABORTED` |
| 102 (unsafe component) | `stop_run` | `FINISHED:ABORTED` |
| no report: client dead, quit, or heartbeat no longer lists the job, after a clean SJ exit | `fail_run(104)` | `FINISHED:ABNORMAL` |

The pending set is created before `start_job` is sent, so a client can report while SP is still
starting the job. A 101, 103, 104 or 9 in that window runs `fail_run`, which pops the whole set;
`_start_run` then raises `KeyError` at `JR:520-521` and the job ends `FINISHED:FAILED_TO_RUN`
through W3, not the status in this table. A 102 in that window takes the `stop_run` path: the
aborts are sent, but the job is not tracked yet, so `run_aborted` is not set and the start
continues (code reading).

The code a CP reports is not the raw CJ exit code. The CP rewrites it (`CE:1286-1305`): a plain 1
without an abort request becomes 104 while the CP status is still `STARTING`, 101 while it is
`STARTED`, and stays 1 once the CJ reported `STOPPED`; with an abort request 1 stays 1. A launch
that failed after a handle existed becomes 9 if an abort was requested, else 104. The rewrite runs
only for an exit that is not replaced: a restartable CJ exit (section 8.3) is answered with a new
CJ before any code is derived, and nothing is reported (observed).

## 7. Exit codes and outcome channels

| Process | Exit code 0 | Non-zero | How the parent learns about in-run errors |
| --- | --- | --- | --- |
| SJ | normal end, abort, in-run fatal error | 101/102/103 only when an exception escapes `main` (boot, config, post-run upload); 1 on cell fail-fast or when the startup content check calls `sys.exit(1)`; signal | one fire-and-forget `update_run_status` carrying the sticky `FATAL_SYSTEM_ERROR` flag |
| CJ | normal end, CP abort, fatal error, unhandled loop exception, CP death, "job is gone" after a failed sync | boot errors, sync failure, lost task worker, result upload failure | none; CP derives a code from the exit status plus its own `STATUS` |

- The process and docker launcher handles keep only 0, 1 and 9 and flatten everything else
  (including 101 to 104 and signals) to 1. k8s and slurm preserve 101 to 104.
- `<run_dir>/_process_rc.txt` overrides the handle's code unless the handle says 104. It is written
  only when non-daemon threads survive `main` (`MPM:183-218`) and by one executor backend.
- So the same physical event ends differently per backend. Example: "could not start in time" is
  `EXECUTION_EXCEPTION` on k8s, `ABNORMAL` on slurm, `ABORTED` on docker, impossible on process.

## 8. Per-process state machines

### 8.1 SP: one `run_processes` entry

```mermaid
stateDiagram-v2
    [*] --> LIVE: launcher returned a handle
    LIVE --> REPORTED_OK: update_run_status, no error
    LIVE --> REPORTED_ERROR: update_run_status with error
    LIVE --> FAILED_EXTERNALLY: fail_run from a client outcome
    REPORTED_OK --> FAILED_EXTERNALLY: fail_run
    REPORTED_ERROR --> FAILED_EXTERNALLY: fail_run
    LIVE --> POPPED: handle wait returned or abort cleanup
    REPORTED_OK --> POPPED: handle wait returned or abort cleanup
    REPORTED_ERROR --> POPPED: handle wait returned or abort cleanup
    FAILED_EXTERNALLY --> POPPED: handle wait returned or abort cleanup
    POPPED --> [*]
```

Evidence: insert `SE:373`; report `FS:665-677`; `fail_run` `JR:1202-1228`; pops `SE:268`, `SE:461`.

- Two different threads pop the entry: `wait_for_complete` (after `handle.wait()` plus up to 2 s
  waiting for the report) and the abort cleanup thread (up to 10 s after an abort, after calling
  `terminate()` unconditionally). If the abort thread pops first, the return code is never read.
- The entry and its exception alias are guarded by two different locks (`FederatedServer.lock` in
  the report handler, `ServerEngine.lock` elsewhere) plus unlocked readers.
- `ServerEngine.lock` is held across every SP to SJ request.

### 8.2 SJ: `ServerRunner.status` and what a CJ is told

```mermaid
stateDiagram-v2
    [*] --> init: ServerRunner created
    init --> started: START_RUN fired (unconditional write)
    started --> done: workflows returned, start of the end sequence
    init --> done: abort()
    started --> done: abort()
    done --> started: abort() arrived while still init, then overwritten
    done --> [*]: END_RUN fired, process shuts down
    init --> [*]: run() raised before the status write
```

Evidence: `SR:110`, `SR:221-245`, `SR:799-803`, `FS:1306-1316`.

- `abort()` is three unlocked flag writes (`status = done`, trigger `abort_signal`,
  `turn_to_cold = False`). It does not interrupt `control_flow`, cancel tasks or message clients;
  the workflow must poll the signal. Callers: SP `abort` command, `FATAL_SYSTEM_ERROR` (local
  `system_panic` or a client federation event). Controllers can also trigger the same signal object
  directly.
- If `ServerRunner.run()` raises before `SR:236` (for example while building the client hierarchy)
  the runner stays `init`: no workflow, no end sequence, no `end_run` to clients. `run_engine`
  swallows the exception, nothing sets `FATAL_SYSTEM_ERROR`, and SP sees a clean exit.
- An exception inside a workflow becomes `system_panic`, which sets `FATAL_SYSTEM_ERROR` and calls
  `abort()`. That workflow's teardown (`stop_controller`, `finalize_run`, `END_WORKFLOW`) and the
  end sequence still run; later workflows are skipped (`SR:177-218`, observed).

| SJ phase | `get_task` reply | `submit_update` | `task_check` reply |
| --- | --- | --- | --- |
| SJ booting, client list not synced yet | cell error (token unknown to the SJ) | cell error | cell error (same for `sync_runner`) |
| `init`, or `started` with no open workflow | `__try_again__` | receipt `TASK_CLOSED` | `TASK_UNKNOWN` |
| `started`, workflow open | assignment or `__try_again__` | receipt `RECEIVED` / `RETRY` / `TASK_CLOSED` | `OK` with receipt `RETRY` / `RECEIVED`, else `TASK_UNKNOWN` |
| `done` | `__end_run__` | receipt `TASK_CLOSED` | `TASK_UNKNOWN` |
| peer job id mismatch | `__end_run__` | receipt `TASK_CLOSED` | `TASK_UNKNOWN` |
| command admission closed (shutdown) | `SERVICE_UNAVAILABLE` | same | same |

Evidence: `SR:327-358`, `SR:536-597`, `SR:751-797`, `SC:150-177`, `SC:256-267`; admission gate
`SCA:56-65`, `SCA:132-140`, closed at `RP:178-186`.

### 8.3 CP: two orthogonal variables per run

`ClientStatus` is what the CJ reported. `_RunPhase` is who owns launch, observation and release.

```mermaid
stateDiagram-v2
    [*] --> STARTING: CP registers the run, and at each CJ replacement
    STARTING --> STARTED: CJ notify STARTED or READY
    STARTED --> STARTED: CJ notify READY, restart counter reset
    STARTING --> STOPPED: CJ notify STOPPED
    STARTED --> STOPPED: CJ notify STOPPED
    STARTED --> STARTING: CJ replaced
    STARTING --> [*]: CJ exit before check-in, or launch rollback
    STARTED --> [*]: CJ exit without STOPPED (crash, terminate, exit 101)
    STOPPED --> [*]: CJ exit after STOPPED
```

```mermaid
stateDiagram-v2
    [*] --> LAUNCHING: START_JOB accepted
    LAUNCHING --> MONITORING: launcher returned
    LAUNCHING --> [*]: first launch failed before a handle existed
    LAUNCHING --> CANCELLING: launch failed after a handle existed
    MONITORING --> CANCELLING: monitor thread could not start
    CANCELLING --> RELEASED: settled in time, start caller pops the entry
    CANCELLING --> CLEANUP_PENDING: not settled in time
    MONITORING --> OBSERVATION_PENDING: handle wait or poll raised
    OBSERVATION_PENDING --> MONITORING: retry worked
    OBSERVATION_PENDING --> CLEANUP_PENDING: an abort started a cancel
    MONITORING --> CLEANUP_PENDING: CJ exit seen, cancel still running
    MONITORING --> LAUNCHING: CJ replaced
    LAUNCHING --> RELEASED: replacement launch failed, code 104
    MONITORING --> RELEASED: CJ exit observed, no restart
    CLEANUP_PENDING --> RELEASED: exit observed and cancel done
    RELEASED --> [*]
```

Evidence: phases `CE:84-112`; start `CE:464-610`; rollback `CE:593-598`, `CE:656-703`; monitor
`CE:1167-1368`; restart `CE:1114-1165`; abort `CE:942-1019`; notify `CE:778-790`.

- Release has two commit points. The monitor (`CE:1243-1256`): pop the entry, free resources,
  remove the job cert, send one outcome report to SP, fire `JOB_COMPLETED`. The `start_job` caller
  on a launch rollback (`CE:593-598`, `CE:681-694`): pop the entry and raise; the `start_job` error
  reply frees the resources and no outcome report is sent.
- Completion is decided only by `handle.wait()` on the monitor thread, never by the CJ's `STOPPED`.
  The entry is popped in whatever status it holds at that moment.
- CJ replacement: leaf sites only; raw code in 1, 101, 104; `handle.can_restart()`; no abort
  requested; status not `STOPPED`; fewer than `max_cj_restart_failures` (3) replacements without
  `READY`. SP never restarts an SJ.
- A replacement is immediate and silent (observed: relaunch 5 ms after a `SIGKILL`). It reuses the
  launcher, meta, args, CP listener and run dir. The run entry stays registered, so there is no
  outcome report, the CP heartbeat keeps listing the job, and SP and SJ are not told. The new CJ
  runs the full boot of section 4.2 (`START_RUN` fires again) and gets its predecessor's unanswered
  assignment on its first `get_task` (section 9.2). The only trace is the CP log line
  `restarting CJ (attempt n/3)`.
- `abort_app` (from SP `train.abort` or heartbeat `ABORT_JOBS`) sets the sticky `_abort_requested`,
  then acts by status. `STARTING`: terminate at once, no message. `STARTED`: fire-and-forget `abort`
  to the CJ, wait up to 10 s for the monitor to release, then `terminate()` the handle if the run is
  still registered. `STOPPED` with the entry still registered (CJ in teardown): no message, same
  10 s grace, then `terminate()`.
- The outcome report to SP is single-shot (5 s, no retry) and skipped once CP shutdown began. It
  also carries the site's resource-statistics report for the job (`CE:1306-1325`); SP accepts that
  part before, and independently of, the pending-slot check (`FS:1028-1044`).
- CP shutdown or restart does not look at `JobExecutor.run_processes`: resident CJs are neither
  aborted nor adopted, and ownership is lost with the process. Exception: with
  `execution_lifetime: "task"`, `SYSTEM_END` shuts down the CP task service, which cancels the task
  workers of every job and terminates a CP-managed CJ (`CEN:122-127`).

### 8.4 CJ: main-thread phases and the single stop signal

```mermaid
stateDiagram-v2
    [*] --> BOOT
    BOOT --> STARTED_NOTIFIED: components built, cells up, notify STARTED
    STARTED_NOTIFIED --> SYNCING: ClientRunner.run
    SYNCING --> RUNNING: sync ok, START_RUN fired, notify READY
    SYNCING --> STOPPED_NOTIFIED: sync failed and SP says job is gone
    SYNCING --> TEARDOWN: sync failed otherwise, exit 101
    BOOT --> TEARDOWN: boot exception, exit 101, 102 or 103
    RUNNING --> ENDING: run_abort_signal, or exception in the loop
    ENDING --> STOPPED_NOTIFIED: end-run events done, notify STOPPED
    ENDING --> TEARDOWN: task worker lost, STOPPED skipped, exit 101
    STOPPED_NOTIFIED --> TEARDOWN
    TEARDOWN --> [*]: archive, mpm 3 s sleep, exit
```

Evidence: `WP:50-242`, `CAR:54-103`, `CR:949-1086`, `CR:965-980`, `MPM:94-109`, `MPM:170-218`.

`run_abort_signal` is the only loop control. Writers:

| Writer | Path |
| --- | --- |
| SJ end of run | aux `end_run` handler (`CR:1274-1279`) |
| SJ end of run, backstop | `get_task` reply is `__end_run__` (`CR:736-739`) |
| CP abort (SP `train.abort` from an admin abort, `fail_run` or the finalizer latch; or heartbeat `ABORT_JOBS`) | `client_command` `abort` to `ClientRunner.abort()` (`CR:1232-1247`) |
| CP process gone | parent-pid monitor (1 s) to `ClientRunner.abort()` |
| CJ teardown | the same monitor calls `ClientRunner.abort()` when it is stopped, after `STOPPED`; no effect |
| any component, through the runner | `system_panic` to `FATAL_SYSTEM_ERROR` (`CR:1264-1272`) |
| any component, directly | the signal is a sticky fl_ctx prop (`CR:1083`); one executor backend triggers it itself on a lost result source |
| task data filter | `UnsafeJobError` (`CR:484-496`) |
| sync failure | SP says the job is not registered (`CR:1053-1075`) |

End-run sequence, in `run()`'s finally once sync succeeded (`CR:973-980`, `CR:1178-1230`):
`ABORT_TASK` (only if a task is registered or an abort was requested), `ABOUT_TO_END_RUN`,
`CHECK_END_RUN_READINESS` (max 5 s), `END_RUN` (synchronous, no deadline), then notify `STOPPED`.
It is skipped on both sync-failure paths.

Every writer takes effect late: the loop tests the signal once per iteration, after a plain
`time.sleep` of the fetch interval (`CR:699-702`), so the end-run sequence starts up to 2 s after
the signal. With the 3 s mpm sleep, an idle CJ needs about 6 s to exit after an abort, which leaves
about 4 s of the CP's 10 s grace for the executor and the `END_RUN` handlers (observed).

After sync a CJ has no way to detect a dead SJ: `get_task` failures are retried forever. It then
ends only through its CP (abort) or through CP death.

## 9. Task lifecycle

### 9.1 Server side: `Task`

Tasks are pulled. `broadcast` / `send` / `relay` only append to `WFCommServer._tasks`.

```mermaid
stateDiagram-v2
    [*] --> CREATED: Task constructed
    CREATED --> STANDING: broadcast, send or relay schedules it
    STANDING --> MARKED: completion_status set by a non-monitor writer
    STANDING --> RETIRED: monitor, manager exit condition
    STANDING --> RETIRED: monitor, task timeout
    STANDING --> RETIRED: monitor, all unanswered targets dead
    MARKED --> RETIRED: next monitor tick
    STANDING --> CLEARED: finalize_run, no task_done_cb
    MARKED --> CLEARED: finalize_run, no task_done_cb
    RETIRED --> [*]: task_done_cb ran
    CLEARED --> [*]
```

Evidence: schedule `WF:811-863`; monitor `WF:1355-1478`; finalize `WF:1150-1200`.

Only the `wf_task` monitor thread (0.2 s) retires tasks. Every other writer only assigns
`completion_status` and leaves removal to the next tick. The monitor loop has no exception guard:
if it dies, timeouts and exit conditions are never evaluated again for that workflow (probed).

| `TaskCompletionStatus` | Set when |
| --- | --- |
| `OK` | the task manager's exit condition holds (table below) |
| `TIMEOUT` | `task.timeout` elapsed since `schedule_time`; or sequential relay window ran out |
| `CLIENT_DEAD` | task older than 30 s and every target without a result is disconnected (probed: this also ends `broadcast_forever`) |
| `ERROR` | an application callback raised (`before_task_sent_cb`, `after_task_sent_cb`, `result_received_cb`, `task_done_cb`); broadcast data copy failed; app called `cancel_all_tasks(ERROR)` |
| `CANCELLED` | `cancel_task` default; server task-data filter raised (whole task); `finalize_run` |
| `ABORTED` | `wait_for_task` saw the abort signal |

| Manager | Exit with `OK` when |
| --- | --- |
| broadcast | at least one assignment exists and (results >= number of targets, or `min_responses` reached and `wait_time_after_min_received` elapsed). `min_responses == 0` means all targets |
| broadcast_forever | never |
| send | any assignment has a result |
| sequential relay | the window passed the last target; `OK` if the last assigned client answered, else `TIMEOUT` (probed: `OK` even when later targets never took the task) |
| any-order relay | every target was sent to and every assignment has a result |

`*_and_wait` = schedule + poll `completion_status` / abort signal every 0.2 s. It can return before
`task_done_cb` has run (probed).

### 9.2 Server side: one assignment (`ClientTask`) and the receipt

```mermaid
stateDiagram-v2
    [*] --> ASSIGNED: get_task, manager says SEND
    ASSIGNED --> ASSIGNED: same client asks again, resend
    ASSIGNED --> CLAIMED: submit_update passed checks, receipt RECEIVED
    CLAIMED --> PROCESSED: result filters, result_received_cb, result time set
    ASSIGNED --> HISTORY: task retired
    CLAIMED --> HISTORY: task retired
    PROCESSED --> HISTORY: task retired
    HISTORY --> HISTORY: first late result, delivered as unknown-task result
    HISTORY --> [*]: evicted from history or finalize_run
```

Evidence: `WF:219-408`, `WF:609-809`, `WF:477-515`.

The receipt returned for a submission: `RECEIVED` (server owns the result, also for duplicates),
`TASK_CLOSED` (do not retry), `RETRY`. `RECEIVED` is set before result filters and controller
callbacks run, so it means "server has the bytes", not "accepted".

With two or more standing tasks the resend branch does not stop the scan: a pending resend can be
replaced by a new assignment or registered twice, and a double registration kills the monitor
thread (probed).

A resend hands out the same `ClientTask`: same task id and attempt id, the sent callbacks run
again, and the client is not told it is a resend. It is keyed by client name, so a replacement CJ
(section 8.3) gets its predecessor's unanswered assignment and executes it from the start
(observed).

### 9.3 One pulled task, end to end

```mermaid
sequenceDiagram
    participant EX as Executor (in CJ)
    participant CJ as CJ MainThread
    participant SJ as SJ ServerRunner
    participant WF as WFCommServer and Controller
    CJ->>SJ: get_task
    SJ->>WF: process_task_request (under wf_lock)
    WF->>WF: pick standing task, before and after task_sent_cb
    WF-->>SJ: task data, task id, attempt id
    SJ->>SJ: server task-data filters (outside wf_lock)
    SJ-->>CJ: assignment
    CJ->>CJ: client task-data filters, BEFORE_TASK_EXECUTION
    CJ->>EX: execute with abort signal
    EX-->>CJ: result
    CJ->>CJ: AFTER_TASK_EXECUTION, client result filters
    loop until RECEIVED or TASK_CLOSED, 5 s backoff, unbounded
        CJ->>SJ: task_check
        SJ-->>CJ: RETRY means go ahead
        CJ->>SJ: submit_update
        SJ->>WF: check and claim (wf_lock taken, held until the reply)
        SJ->>SJ: server result filters (under wf_lock)
        SJ->>WF: process_submission, result_received_cb (under wf_lock)
        SJ-->>CJ: receipt
    end
    Note over WF: monitor tick sees exit condition, retires task, runs task_done_cb
    CJ->>CJ: sleep (2 s default), next get_task
```

Evidence: CJ `CR:274-693`, `CR:723-947`; SJ `SR:300-513`, `SR:530-736`, `SC:139-272`.

- One CJ thread does fetch, execute, publish, sleep strictly serially.
- Lock asymmetry: `get_task` holds `wf_lock` only while the assignment is picked. `submit_update`
  holds it for the whole handler, so one slow result filter or `result_received_cb` blocks task
  traffic for every client, plus workflow teardown.
- A timed-out or unclassified `task_check` means "upload anyway".
- A result whose return code is `RUN_MISMATCH`, `TASK_UNKNOWN` or `UNSAFE_JOB` makes the SJ call
  `system_panic`, which aborts the job.
- There is no per-task abort. The per-task signal only mirrors the job-wide `run_abort_signal`. When
  the run is aborting, the `TASK_ABORTED` result is built but not sent, and the `ABORT_TASK` event
  fires afterwards in the end-run sequence.
- In a client hierarchy a parent CJ hands a copy of its own pending assignment to its children and
  issues its own child receipts: a second assignment and receipt implementation beside
  `WFCommServer` (`COM:135-312`, `CR:1092-1172`).

### 9.4 Push-mode tasks

Client-controlled workflows (`WFCommClient`, `TaskController`) send aux `__do_task__`. The receiving
CJ runs the same processing on a cell callback thread and returns the result as the reply. No
`task_check`, no submit, no retry, no receipt.

### 9.5 Task workers

Only when the deployed client app has `execution_lifetime: "task"` (default `"job"`), one switch for
the whole client app. Then every executor is wrapped by a CJ-resident `TaskWorkerExecutor`, and each
task attempt runs in a fresh pod or slurm allocation that executes one assignment and exits.

- The CJ owns the logical attempt (staging, waiting, deadlines, result). A per-job owner thread in
  the CP creates, polls and cancels the physical unit.
- Task input, result, completion and failure records are files in the run dir. Each TW also joins
  the CJ cell as a child: `HELLO` before the executor runs, then one request per metric. The CJ only
  replies; it never sends a request to a TW, so cancelling a TW always means the CP deletes the pod
  or cancels the allocation.
- A lost worker (`TaskExecutionInterrupted`) is not turned into a task result: the CJ runs the
  end-run sequence and exits 101 without notifying `STOPPED`. The CP can then replace the CJ only
  for a k8s or slurm CJ; a process or docker CJ with slurm workers is never replaced.

See `docs/design/task_worker_lifecycle.md`.

## 10. Abort and failure paths

### 10.1 Admin `abort_job`, by window

| Job is | What happens | Reply |
| --- | --- | --- |
| `SUBMITTED`, not claimed (also while the scheduler or deploy works on it), or an orphaned `DISPATCHED` job | `FINISHED:ABORTED` written at once; nothing sent, no event, no cleanup of reservations or deployed apps | ok, aborted before running |
| claimed (from the claim until start finished or failed) | nothing recorded | error "is starting; retry abort" (API retries every 0.5 s for 30 s) |
| `RUNNING`, SJ alive | section 10.2 | ok, abort signal sent |
| `RUNNING`, SJ gone, verdict not latched | nothing sent; `run_aborted` set; becomes `FINISHED:ABORTED` | ok, abort signal sent |
| `RUNNING`, SJ gone, verdict latched | nothing changes; the latched status is published | ok, abort signal sent |
| `FINISHED:*` | nothing | ok, already completed |
| `RUNNING` in the store but unknown to this SP (orphan) | nothing | error, not running |

Evidence: `JC:1451-1502`, `JR:1090-1099`, `JR:1187-1200`.

### 10.2 Admin abort of a running job

```mermaid
sequenceDiagram
    actor Admin
    participant SP
    participant SJ
    participant CP
    participant CJ
    Admin->>SP: abort_job
    SP->>CP: train.abort to connected participants (2 s, replies ignored)
    CP-)CJ: abort (fire-and-forget)
    Note over CP: wait up to 10 s for the CJ to exit, then terminate the handle
    SP->>SJ: abort (1 s request)
    SJ->>SJ: status done, abort_signal triggered
    Note over SJ: workflow sees the signal, end sequence runs, end_run to clients
    Note over SJ: handler returns once the run thread ended (1 s poll, max 30 s)
    SP->>SP: spawn cleanup thread, then set job.run_aborted
    SP-->>Admin: abort signal sent
    Note over SJ: teardown, 3 s mpm sleep, exit 0
    Note over SP: cleanup thread waits up to 10 s, then always terminates the handle
    CP->>SP: outcome report after the CJ exit
    SP->>SP: finalizer, verdict ABORTED, wait up to 20 s for resource reports
    SP->>SP: archive, status FINISHED ABORTED, fire JOB_ABORTED and JOB_COMPLETED
```

Evidence: `JR:535-574`, `SE:406-461`, `SC:98-120`, `SR:799-803`, `CE:942-1085`.

- Clients are told before the SJ. The abort intent is recorded after the messages were sent.
- A CP answers `train.abort` only when `abort_app` returns (CJ released, or 10 s grace and
  `terminate()`). For a running CJ the 2 s request therefore always expires: the SJ is told 2 s
  after the CJs, `abort_job` returns after about 3 s, and SP later logs `no waiter for req ... the
  reply is too late` (observed).
- The SJ `abort` handler polls every 1 s until the run thread has ended (max 30 s). With a workflow
  that honours the signal at once, the reply reaches SP at about 1 s, racing the 1 s request
  timeout; with a slower workflow the request times out. SP continues the same way in both cases.
- If the abort reaches the SJ before `start_run` has created the runner (config build,
  `get_clients` sync), the SJ handler replies at once and does nothing: no `abort_signal`, no end
  sequence, no `end_run`. The SJ keeps booting and is ended only by the cleanup thread's
  `terminate()` after 10 s (`SC:108-120`, `FS:1235-1250`).

### 10.3 Everything that can end a job

| Trigger | Mechanism | Persisted result |
| --- | --- | --- |
| workflows finish | section 4.3 | `FINISHED:COMPLETED` |
| scheduler gives up | W2 | `FINISHED:CAN_NOT_SCHEDULE` |
| exception during deploy or start | W3 | `FINISHED:FAILED_TO_RUN` |
| admin abort before the claim | W4 | `FINISHED:ABORTED` |
| admin abort while running | 10.2 | `FINISHED:ABORTED` |
| admin `delete_job` of a job that is neither `DISPATCHED` nor `RUNNING` | store record deleted, no claim check | record gone |
| workflow exception or `system_panic` in SJ | `FATAL_SYSTEM_ERROR` sticky, `abort()`, `update_run_status` with error | `FINISHED:EXECUTION_EXCEPTION` |
| SJ run ends early without `FATAL_SYSTEM_ERROR`: a controller triggers the run `abort_signal` itself, or an exception escapes `ServerRunner.run` outside the per-workflow handler | later workflows skipped; `update_run_status` without error, exit 0 | `FINISHED:COMPLETED` |
| SJ boot failure | non-zero exit code, recorded by `wait_for_complete` | `FINISHED:EXECUTION_EXCEPTION` |
| SJ crash or kill | non-zero code via the launcher handle. `wait_for_complete` waits its full 2 s for a report that cannot come; SP does not act on the lost SJ connection. Clients first hear of it from the finalizer's `train.abort`, 2 to 3 s after the exit | `EXECUTION_EXCEPTION` (code 1, 101 to 103), `ABNORMAL` (104), `ABORTED` (9) |
| CJ failure reported by its CP (only when the CJ was not replaced, section 8.3) | `fail_run` or `stop_run`, table in section 6 | `EXECUTION_EXCEPTION`, `ABNORMAL` or `ABORTED` |
| client cannot report after a clean SJ exit | `fail_run(104)` | `FINISHED:ABNORMAL` |
| dead clients violate `min_sites` or a required site | SJ monitor calls `system_panic` | `FINISHED:EXECUTION_EXCEPTION` |
| a client result carries `RUN_MISMATCH`, `TASK_UNKNOWN` or `UNSAFE_JOB` | SJ `system_panic` | `FINISHED:EXECUTION_EXCEPTION` |
| heartbeat from an SJ that SP does not track | `abort` to that SJ (no handle, so no `terminate()`); `mark_run_aborted` only if the store says `RUNNING` | nothing after an SP restart (stays `RUNNING`); `FINISHED:ABORTED` only if the job is still tracked and its verdict is not latched |
| CC validation failure on the server | `stop_run` for every job with a live SJ, then in-process `shutdown all` | `FINISHED:ABORTED` if finalized before the finalizer stops, else stays `RUNNING` |
| SP admin shutdown | refused while a tracked job is not aborted; otherwise aborts are re-sent and the finalizer is stopped | an already aborted, not yet published job stays `RUNNING` |
| SP crash | nothing | stays `RUNNING` or `DISPATCHED` |

There are three independent ways the server side tells clients to stop:

- SP `train.abort`: sent by `_stop_run` only while the SJ key is still in `run_processes`; and once
  by the finalizer, after the SJ is gone, when it latches a verdict from an exception entry with
  `run_aborted` unset. That is the first send for SJ-side failures, a second one after a `fail_run`
  that ran while the SJ was alive, and reaches nobody after a `fail_run` that ran after the SJ was
  gone. None after an admin abort.
- SP heartbeat `ABORT_JOBS`: repeated on every heartbeat once the job is out of `server_jobs` (SJ
  key gone and no shielding pending-outcome key). It is the only path that repeats, and the only
  one after an admin abort or after a `fail_run` that arrives once the SJ is gone.
- The SJ's own `end_run`.

## 11. Liveness and reconciliation

| Signal | From to | Period | Receiver timeout | Effect of a miss |
| --- | --- | --- | --- | --- |
| client heartbeat | CP to SP, request and reply | 10 s | 600 s (`heart_beat_timeout`) | SP logs the client out, `notify_dead_client` |
| job heartbeat | CJ to SJ, fire-and-forget | 10 s | none | none; only revives a client on the SJ watch list |
| parent heartbeat | SJ to SP, fire-and-forget | 3 s | none | none; SP uses it only to abort an SJ it does not know |
| parent pid poll | SJ and CJ, local, on `os.getppid()` taken at boot (watches SP/CP only when the job process is their direct child: process launcher) | 1 s | n/a | CJ aborts its run; SJ only stops its main loop and is hard-exited without aborting the workflow or telling clients |
| process exit | SP and CP block in `handle.wait()` | n/a | n/a | the completion paths above |

After the CJ startup sync, neither job process times out on its peer: the SJ never times out a
silent CJ, and a CJ retries `get_task` forever against a silent SJ. An SJ that hangs after the sync
is never detected; one that never answers the sync is found indirectly: the CJ exits 101, on a leaf
site its CP first replaces it (up to 3 times, section 4.2), then the CP reports the failure and
`fail_run` aborts and terminates the SJ.

Connection loss is not a signal either: SP logs the closing of an SJ or CJ connection and does
nothing else; no cell-disconnect callback is registered by SP, SJ or CP (observed).

The client heartbeat is also the job reconciliation channel (`FS:1067-1202`, `COM:686-757`):

```mermaid
flowchart TD
    HB["CP heartbeat lists its jobs<br/>(registered + finalizing)"] --> CMP["SP compares with server_jobs:<br/>run_processes keys, plus jobs with a<br/>pending-outcome key and no exception entry"]
    CMP --> A{"job only<br/>on client?"}
    A -->|yes| AJ["reply header ABORT_JOBS"]
    AJ --> AB["CP heartbeat thread: abort_app<br/>abort to CJ, wait up to 10 s, terminate"]
    CMP --> B{"job only<br/>on server?"}
    B -->|"SJ entry present, this session token<br/>is a participant and listed the job before"| DJ["SP sends handle_dead_job to SJ<br/>on every heartbeat"]
    DJ --> WL["SJ puts client on the watch list<br/>of the open workflow"]
    WL --> G{"any message from<br/>that CJ within 60 s?"}
    G -->|yes| RV["removed from watch list"]
    G -->|no| DC["CLIENT_DISCONNECTED"]
    DC --> P{"policy violated?<br/>all dead, below min_sites,<br/>or required site dead"}
    P -->|yes| PANIC["system_panic<br/>job ends EXECUTION_EXCEPTION"]
    P -->|no| TD["standing task ends CLIENT_DEAD only if<br/>all unanswered targets are dead<br/>and task is older than 30 s"]
    B -->|"SJ gone and this client's<br/>outcome is pending"| MO["resolve the slot<br/>if the SJ exit was clean:<br/>fail_run 104, job ends ABNORMAL"]
```

- The orphan decision (`ABORT_JOBS`) has no grace period and repeats on every heartbeat.
- "Dead client" at SP means session loss: the 600 s timeout or a `quit` message. A killed CP sends
  no `quit`. `notify_dead_client` then feeds the same two server-only boxes, but once.
- Participant and "listed before" are matched by session token, not by name. A CP that is killed
  and re-registers within 600 s gets a new token: its missing jobs are never reported to the SJ and
  `train.abort` skips it. Only the name-keyed pending outcome is still resolved, after the SJ is
  gone. Admin `remove_client` and `disable_client` also drop the token without telling any SJ.
- The watch list belongs to one workflow's `WFCommServer`, and `handle_dead_job` is dropped when no
  workflow is open. The next workflow starts with an empty list. Heartbeat-driven reports repeat
  every 10 s, so it re-learns that client and restarts the 60 s grace. The one-shot
  `notify_dead_client` report is never repeated, so a client lost by timeout or `quit` during one
  workflow, or while none is open, is never dead for a later one (code reading).
- "Alive again" exists at two unrelated levels (SP re-activates a token on its next heartbeat; SJ
  revives on any CJ message) and neither informs the other.

## 12. What PR #5865 changes

Read from the PR head `107d3e03e` (`git diff 49ef9b95c...107d3e03e`). The PR is still being
revised: the previous head (`10884a265`) had no report drain and a stricter shutdown guard.

| Aspect | `main` | PR #5865 |
| --- | --- | --- |
| verdict latched | clean SJ exit: after every pending client outcome resolved, or 900 s. Abnormal exit or abort: first finalizer pass after the SJ record is popped | always on the first finalizer pass after the SJ record is popped |
| who can change the verdict after the SJ finished | any abort (admin, CC, stray SJ heartbeat), client failure report, lost client, until the latch | only those aborts, until the latch |
| client authority closes | at the latch | at the first of: `update_run_status` received, SJ process exit observed, abort accepted, startup failed |
| client lost after a clean SJ exit | job becomes `FINISHED:ABNORMAL` | only its pending slot is resolved |
| what a finished job waits for before archive and publish | clean: client outcomes, up to 900 s. Failed or aborted: client resource reports, up to 20 s | successful: client resource reports, until every expected enabled client has an accepted report, or first completion observation + 60 s. Failed or aborted: nothing; missing reports are marked as gaps |
| CJ protection from heartbeat `ABORT_JOBS` after success | while the pending-outcome key exists (through archive and publish) | while the SJ record exists, then until first completion observation + 60 s; not extended by heartbeats, archive or publish |
| failed or aborted jobs | clients cancelled at once | same |
| store status while finishing | `RUNNING` | `RUNNING` (report drain, archive, publish); after the latch `abort_job` answers `job_finishing` |
| admin abort during finishing | accepted; silently ineffective after the latch | before the latch accepted and effective; after the latch the API retries every 0.5 s for up to 90 s (ok once the status is published), then raises `JobFinishing` (CLI exit code 3) |
| admin shutdown during finishing | refused while any tracked job is not aborted | refused only for tracked jobs that are neither aborted nor latched. A latched job no longer blocks shutdown, which stops the finalizer and can leave that job `RUNNING` |
| abort intent | `Job.run_aborted`, set after the messages; lost if the job is not yet tracked | recorded before any RPC on the job and on the process record (`ABORT_REQUESTED`); a failed start after an accepted abort publishes `FINISHED:ABORTED`, not `FAILED_TO_RUN` |
| order at start | `running_jobs` insert, then `RUNNING` write | `RUNNING` write, then insert |
| locks | `engine.lock` held across SP to SJ requests; report handler under `FederatedServer.lock` | RPC and return-code I/O outside `engine.lock`; report handler under `engine.lock`; order `JobRunner.lock` then `engine.lock` |
| `client_outcome_wait_timeout` | 900 s | ignored with a warning |

Completion pipeline under the PR:

```mermaid
stateDiagram-v2
    [*] --> LIVE: SJ launched
    LIVE --> REPORTED: update_run_status, anchors the completion time
    LIVE --> EXITED: process exit observed, anchors the completion time
    REPORTED --> EXITED: process exit observed
    EXITED --> RECORD_POPPED: return code read, entry popped
    LIVE --> RECORD_POPPED: abort cleanup, forced
    REPORTED --> RECORD_POPPED: abort cleanup, forced
    EXITED --> RECORD_POPPED: abort cleanup, forced
    RECORD_POPPED --> VERDICT_LATCHED: next finalizer pass
    RECORD_POPPED --> [*]: start failed, admission thread writes the status
    VERDICT_LATCHED --> REPORT_DRAIN: COMPLETED and client reports missing
    VERDICT_LATCHED --> STATS_CLOSED: failed, aborted, or nothing missing
    REPORT_DRAIN --> STATS_CLOSED: all reports in, or completion time + 60 s
    STATS_CLOSED --> ARCHIVED: workspace saved, retry up to 60 s
    ARCHIVED --> PUBLISHED: terminal status written
    PUBLISHED --> [*]: maps cleared, slot freed
```

Evidence (PR head): latch and drain `pr-5865:nvflare/private/fed/server/job_runner.py:655-697`;
cleanup deadline `:174-203`; shutdown guard `:205-212` and
`pr-5865:nvflare/private/fed/server/training_cmds.py:204-211`.

The finalizer pass is a 1 s poll, later if another job is archiving or the job is not yet in
`running_jobs`. Other jobs keep completing while one job drains.

Consequences a reader of `main` would not expect:

- A successful job stays `RUNNING` and keeps its slot for at most about 60 s after SP first
  observed SJ completion, plus archive time, instead of up to 900 s. It ends earlier once every
  expected client has reported.
- `FINISHED:COMPLETED` no longer implies that the CJs have exited. When the 60 s window expires
  with a CJ still running, the job is published and that CJ gets heartbeat `ABORT_JOBS` on its next
  heartbeat; its CP waits up to 10 s more, then terminates it. The clock starts at SP's
  observation, not at the CJ's `END_RUN`.
- A client report that arrives after the ledger closed is recorded as a gap and cannot change the
  verdict or the archive.
- `job_finishing` is returned only by `abort_job`. The client-side shutdown helper retries the
  abort for up to 90 s per job, then sends shutdown anyway; the server guard lets it through for
  latched jobs.
- The PR calls the report drain temporary; a follow-up (issue #5925) is meant to store late reports
  independently and remove the drain and the pending-outcome tracking.

## 13. Restart, shutdown and recovery

- There is no server-side recovery of in-flight jobs. All tracking is SP memory, and SP startup only
  looks at `SUBMITTED` jobs. `restore_running_job`, `update_unfinished_jobs`,
  `update_abnormal_finished_jobs` and `pause_server_jobs` have no caller outside unit tests;
  `remove_running_job` is called only by `pause_server_jobs`.
- After an SP restart, client-side cleanup is the heartbeat: the new SP sees jobs it does not know
  and answers `ABORT_JOBS`. A process-launched SJ notices the parent pid is gone and stops, without
  aborting the workflow or sending `end_run`.
- Admin shutdown is refused while a tracked job is not aborted; restart while any job is tracked.
  Both therefore are also refused during the client-outcome wait. When shutdown proceeds,
  `stop_all_runs` sends the aborts and then stops the finalizer, so those jobs stay `RUNNING`.
- HA is vestigial: `HotState` is the only server state and always in service; the session id is the
  constant `NA`; `turn_to_cold=True` is never passed (its only source, `pause_server_jobs`, has no
  caller), so the end sequence never skips `end_run` because of it; snapshot persistence is a no-op
  that is still wired.
- CP side: a restarted CP adopts nothing. The implemented recovery is CP replacing a failed leaf CJ
  (section 8.3), see `docs/design/client_job_recovery.md`.

## 14. Simulator

The simulator reuses `ServerRunner`, controllers, `WFCommServer`, the task commands and
`ClientRunner` task processing unchanged, and replaces everything around them:

- No Admin, job store, scheduler, `JobRunner`, launcher, SP/SJ split, CP/CJ split, client heartbeat,
  job heartbeat, outcome reports or dead-client detection. The job id is the constant
  `simulate_job`.
- One process plays SP + SJ + a CP stub per site. Client work runs in `simulator_worker`
  subprocesses driven over a local `multiprocessing.connection` socket. `threads` sites run
  concurrently; a worker reports to the parent after each turn (`fetch_and_run_one_task`, up to 3
  polls). With fewer threads than sites the worker exits after its turn (`SWAP_OUT`) and the site's
  next turn is a new process: new `ClientRunner`, sync and `START_RUN` again.
- The run ends server-side as in production; only the teardown order differs. A client slot thread
  returns after a site it ran got `__end_run__` / `end_run` from the already finished
  `ServerRunner` and ran its end-run sequence, or once no site is left to run. A failed worker only
  takes its site out of the rotation. When all slot threads returned, the main
  thread calls `abort_run()` on the server unconditionally (a no-op after a normal end) and joins
  the server thread. There is no external abort: a workflow that never ends blocks the run.
- The `RunStatus` values seen through `SimEnv` are synthesized in memory from the exit code.

## 15. Timers

| Timer | Default | Where | Effect |
| --- | --- | --- | --- |
| admission loop | 1 s | `JR:948-955` | one job admitted per pass |
| finalizer loop | 1 s | `JR:604`, `JR:743` | latency of every completion step |
| scheduler slots (`max_jobs`) | 1 in code, 4 provisioned | `SCH:42`, `SCH:368-370` | full: no candidate is looked at |
| schedule backoff | 10 s doubling, cap 600 s; 10 attempts | `SCH:364-430` | then `CAN_NOT_SCHEDULE` |
| `check_resource` / `deploy` / `start_job` | 15 s / 10 s / 20 s | `SE:1106-1203`, `JR:363-368` | request timeouts |
| SJ `get_clients` boot handshake | 1 s retry, 30 s | `SE:924-967` | SJ exits if SP has no record |
| CJ sync with SJ | 0.5 s sleep before each try, 2 s per try, 60 s | `CR:1011-1051` | CJ exits |
| CJ status notify to CP | 5 s per try, 0.5 s between tries, 15 s | `CAR:197-249` | only logged |
| CJ fetch interval | 2 s (server supplied); 0.5 s on error | `CR:695-771` | task latency; also the delay before a CJ acts on a stop signal |
| CJ log-stream drain in `END_RUN` | 0.5 s poll, 60 s cap | `nvflare/app_common/logging/job_log_streamer.py:175-193` | lengthens every CJ end on a provisioned site |
| result publication backoff | 5 s, unbounded | `CR:800-879` | CJ keeps retrying |
| task monitor | 0.2 s | `WF:1355-1367` | task retirement latency |
| dead-client grace / task lead time | 60 s / 30 s | `WF:1333-1353`, `WF:1480-1510` | `CLIENT_DISCONNECTED` / `CLIENT_DEAD` |
| end-run readiness | 5 s (SJ and CJ) | `SR:262-268`, `CR:1205-1220` | then `END_RUN` |
| SJ main loop / parent heartbeat | 3 s | `FS:1256-1275` | delay between workflow end and `update_run_status` |
| mpm exit | 3 s sleep + up to 3 s cleanup | `MPM:94-109`, `MPM:148` | every job process exit |
| SP wait for the SJ report after exit | 2 s | `SE:240-252` | sleep used as synchronization |
| client outcome wait | 900 s | `JR:146-148`, `JR:617-633` | job stays `RUNNING` |
| failed-job report grace | 20 s | `JR:82`, `JR:638-657` | delays archive |
| workspace save retry | 60 s | `JR:685-718` | then publish anyway |
| `train.abort` to CPs | 2 s | `JR:556-574` | replies ignored; the sender blocks until every CP replied (CJ released) or 2 s |
| `abort` to SJ | 1 s request; SJ handler polls every 1 s until the run thread ended, max 30 s | `SE:406-425`, `SC:98-120` | reply at about 1 s if the workflow stops at once, else the request times out |
| SP abort cleanup | 10 s, then `terminate()` always | `SE:437-461` | can erase exit evidence |
| CP abort grace | 10 s, then `terminate()` if still registered | `CE:1053-1085` | CJ killed |
| CP outcome report | 5 s, single attempt | `CE:1326-1356` | lost report can fail the job |
| client heartbeat / timeout | 10 s / 600 s | `COM:686-746`, `FS:293-333` | reconciliation period / dead client |
| API abort retry while starting | 0.5 s for 30 s | `nvflare/fuel/flare_api/flare_api.py:646-657` | then error |

## 16. Why this is hard to follow

Observations from reading the code. They are inputs for a simplification, not a design.

1. One user-visible status, about fifteen in-memory state carriers, no single owner. "Finishing" has
   no status of its own.
2. The outcome has three channels with a precedence rule between them: a fire-and-forget report,
   the exit code as seen through a lossy launcher mapping, and client reports. The exit code is 0
   for almost everything, and several SJ failure paths report clean (section 8.2, 10.3).
3. "The SJ is finished" is encoded as "key absent from a dict", and two threads remove that key.
4. Abort intent on SP is one in-memory flag (`Job.run_aborted`). It exists only once the job is
   tracked, is set after the abort messages are sent, and is not shared with the separate abort
   flags in SJ, CP and CJ.
5. Duplicate paths: three ways a synced CJ learns the run is over; three ways the server side tells
   clients to stop; several places classify a status as terminal with different predicates; two
   task assignment and receipt implementations (SJ and parent CJ).
6. Synchronization by polling and sleeping: 1 s loops, the 2 s wait for the report, the 3 s SJ main
   loop, the 3 s mpm sleep, 10 s grace periods followed by a kill (SP: always, even after a clean
   exit; CP: only if the CJ is still registered). A normal job end costs 5 to 8 s of such waits
   after the last workflow returned.
7. Liveness is one-sided: only the CP to SP heartbeat has a timeout. After sync, SJ and CJ never
   time out on each other, and a hung SJ is never detected.
8. Identity is split: SP job tables are keyed by session token, SJ state and pending outcomes by
   client name, so a CP that re-registers is two different things to the same job.
9. No restart reconciliation, while HA and snapshot code is still wired and executed as no-ops.
10. Threads without an exception guard whose death silently stops a function: `JobRunner.run`
    (scheduling, for the whole SP), `_job_complete_process` (the only finalizer, for the whole SP),
    the `wf_task` monitor (task retirement and timeouts, for that workflow).
11. Locking: two locks guard the same SP tables; `engine.lock` is held across network requests;
    `wf_lock` is held across a whole result submission.
12. Dead or unreachable code in the path: `APPROVED`, `ABANDONED`, `JOB_CANCELLED`,
    `turn_to_cold=True`, snapshot persistence, the restore helpers, `abort_task`, several command
    handlers without sender.

## 17. How this was verified, and what was not

- Derived by reading the source at `49ef9b95c`. Each subsystem was mapped and then re-checked
  against the code by an independent pass. The finished document was then checked claim by claim
  against the code (about 1,300 claims), and the resulting corrections were checked a second time.
  Section 12 was read from the PR diff; its report-drain and shutdown-guard rows were re-read after
  the PR moved to `107d3e03e`.
- Statements marked "(probed)" in section 9 were reproduced with throwaway scripts that drive
  `WFCommServer` and the task managers directly. The scripts are not part of the repository.
- Six scenarios were run in a POC federation at `49ef9b95c` (one server, two clients, process
  launcher, secure mode, localhost): normal end, a 25 s client `END_RUN`, admin abort of a running
  job, `SIGKILL` of the SJ, `SIGKILL` of a CJ, and an exception in the workflow. All six ended with
  the status this document predicts. The merged logs confirmed 99 documented steps and timings and
  corrected 2; statements marked "(observed)" come from those runs.
- Everything else is static reading. Statements marked "(code reading)" are races or orderings that
  were derived but not executed. Not run: non-process launchers (docker, k8s, slurm), client
  hierarchies, task workers, dead-client and heartbeat-timeout paths, abort before start, SP or CP
  restart, and PR #5865.
