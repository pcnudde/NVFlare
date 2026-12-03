# Job and Task Lifecycle: Decision Record

Status: implemented. This record says what was decided about the job and task lifecycle, why, what
was done and what was deliberately left as it was. How the code works is described in
[job_task_lifecycle.md](job_task_lifecycle.md); what users and authors of custom components have to
change is in the migration guide (`docs/migration_guide.rst`, sections "Removed job lifecycle APIs
and settings" and "Job lifecycle behavior changes").

Process names as in the lifecycle document: the **server parent** (the long-lived server process),
the **server job** (the process that runs the server side of one job), the **client parent** (the
long-lived process of a site) and the **client job** (the process that runs one job on one site).

## 1. Starting point

The lifecycle worked in the common case but was hard to reason about at its edges:

- The state of one job in the server parent was spread over about nine maps and flags, written by
  several threads under two locks. "The job is finishing" was not a state of its own.
- The final status was assembled from several channels with a precedence table: the exit code of
  the server job, a status update that was sent without waiting for an answer, a return-code file,
  and the outcome reports of the clients. A lost message or a late client report could change the
  stored outcome, and a completed job could wait up to 900 s for client reports.
- Site liveness was kept twice: by session token in the server parent and by name, separately for
  each workflow, in the server job.
- The job path carried dead code: restore and high-availability remnants, commands that no process
  sent, runtime snapshot wiring, a disabled admin command.
- The end of every job spent several seconds in fixed sleeps and polls.

## 2. The shape that was chosen

1. **One record for each job in the server parent.** It exists from the moment job admission claims
   the job until its final status is stored. One lock; every change goes through one function that
   takes an event and returns a reply and a list of effects. The effects (store writes, messages,
   process kills, job events) are carried out outside the lock. There is no actor thread.
2. **One acknowledged terminal report for each job process.** Each job process has an end cause
   that is set once and exists before its runner does. It reports that cause to its parent and
   repeats the report until it is acknowledged. The exit code is read only to classify a process
   that ended without a report.
3. **Participants by name, one roster for each job in the server job.** The roster is the only place
   where a missing site becomes a site event, a disconnect time for a task, or the end of the job.
4. **One non-blocking stop in the client parent.** `train.abort` and `abort_jobs` of the heartbeat
   reply share one entry; it records the reason and returns. Grace periods and kills are deadlines on
   the monitor thread of the run.
5. **Subtract first.** Dead and duplicate code went before anything was rebuilt.
6. **No fixed sleep where an event exists.** Each remaining fixed delay is a timeout, a deadline or a
   backoff after a failure; section 15 of the lifecycle document lists them.

## 3. Decisions

| # | Decision | Reason | Alternative not taken |
| --- | --- | --- | --- |
| 1 | A job that a server restart leaves unfinished is published `FINISHED:ABANDONED` when no end cause was stored for it, and with its stored end cause otherwise. The starting server does this before it takes any message. | `ABANDONED` exists for exactly this and the CLI shows it; `ABNORMAL` keeps meaning "infrastructure failure seen by a running server". | `FINISHED:ABNORMAL` for every such job; an interim status-only pass at the start of the job runner. |
| 2 | A server job that exits with code 0 without a report ends `FINISHED:ABNORMAL` ("server job exited without reporting its outcome"). | The report is the only source of success. Reading success from an exit code is what let failures be stored as completed. | Keep "exit 0 is completed" until the report existed everywhere. |
| 3 | A non-zero exit after a report keeps the reported outcome, also `COMPLETED`. The exit code and the post-run error are stored with the job (`sj_exit`) and logged. | One authority for the outcome; a failure after the run (for example a result upload) does not decide whether the workflows succeeded. | `FINISHED:EXECUTION_EXCEPTION` for any non-zero exit. |
| 4 | An abort after the server job reported keeps the outcome. The reply says that the job is already ending and with which outcome (`job_finishing`, an OK-class reply), and a server job process that still runs is terminated at once. | The end cause is set once; there is no window in which a stop can relabel a decided job. | Relabel the job `ABORTED` until a later latch; refuse the abort with an error. |
| 5 | A client failure never ends a job in the server parent by itself. The site is lost for the job, and the job roster in the server job applies the site policy (`min_sites`, required sites, all sites lost), at once for a site whose client job ended. A site that rejects the job as unsafe always ends it. | One authority and one policy for every way of losing a site. | One failed client ends the whole job, as before. |
| 6 | At job start, `min_sites` and the required sites are always enforced when a site fails or does not answer `start_job`, with the same rule as at deploy. `strict_start_job_reply_check` is ignored with a warning. | A start that leaves the job below its policy cannot succeed; one rule for deploy and start. | Keep the setting and its lenient default. |
| 7 | The new reports between a job process and its parent ship inside 2.10 without a new protocol marker. A job process sends its package version with its first request, and its parent rejects one whose `major.minor` differs, with a message that names both versions. | 2.10 is not released and an upgrade from 2.9 is already a full outage; a mismatched job image should fail with a clear message, not a timeout. | A protocol marker bump in a later release. |
| 8 | Public names that lost their meaning are removed now and listed in the migration guide: `Job.run_aborted` (and four attributes that were always `None`), the class `RunProcessKey`, `RunStatus.APPROVED`, the mutating dead-client methods of `WFCommSpec` (the queries stay, backed by the roster), obsolete `FLContextKey` and `ConfigVarName` members. | Nothing in FLARE sets or reads them; keeping them would suggest behavior that no longer exists. | Deprecate for one release. |
| 9 | A job process never keeps running a job that its parent no longer owns. There is no adoption after a parent restart: the server parent answers a server job it does not track with a stop, and the client parent stops client jobs that the server does not list. | One owner for each running job; adoption would need state that a restarted parent does not have. | Adopt surviving job processes after a restart. |
| 10 | A server job that hangs while its process lives is not detected. | It would need leases and new expiry paths that can end a healthy job; no such path existed before. | Leases with a time to live on the edges between processes. |
| 11 | The disabled `delete_workspace` admin chain is deleted. | The server never registered the command. | Enable it again. |
| 12 | No stored `phase` key. The phase of a job in the server parent is derived from its stored status, its end cause and its archive progress. | A second stored field would have to be kept consistent with `status`. | A persisted `phase` next to `status`. |
| 13 | After a `COMPLETED` end the client jobs get a fixed grace (`client_end_grace`, 60 s, a server setting) before the heartbeat names them in `abort_jobs` and before the close stops waiting for their resource reports. After any other end the clients are stopped at once. A server job is killed 30 s after a stop (`server_job_stop_timeout`) and 300 s after its own report (`server_job_end_timeout`); a client job that reported its own end is not killed before `client_job_end_timeout` (300 s, a client setting). | The end sequence of a cooperative process (end-run handlers, log and result upload) needs time; a process that does not end must still be stopped. One value for each side, not per job. | A per-job setting; no grace. |

Further rules that follow from these decisions:

- The end cause of a job is stored before any process is told to stop. A stop does not depend on
  the job store being up: the write is tried three times, then the stop goes on with the cause in
  memory and the write is repeated later. The report of a server job is acknowledged only once its
  cause is stored.
- One server process for each workspace and each job store. The server takes both with a file lock
  before it reconciles stored jobs.
- Server-owned job meta keys are no longer accepted from submitted jobs. They are dropped and
  logged, so a downloaded job can be submitted again.
- `JOB_ABORTED` is fired for a job that was never committed `RUNNING` and for one that ends
  `FINISHED:ABORTED`; `JOB_COMPLETED` for every job that was committed `RUNNING`.

## 4. What was done

Server parent:

- One `JobRecord` for each job in a `JobRegistry`, read through `RecordView`; job admission on its
  own thread, one job in each pass (claim, deploy, launch of the server job, start of the clients,
  commit, unwind); a finalizer that sleeps until the next deadline; one close worker that stores the
  resource statistics, archives the workspace with stored progress and publishes the final status.
- Every status write is a compare-and-set (`transition_status`) under one lock of the job manager;
  the scheduler uses it too. `delete_job` refuses a job that is `DISPATCHED` or `RUNNING` under the
  same lock.
- A stop during deploy or start is stored at once and carried out when the step in flight returns.
  The "is starting; retry" reply of `abort_job` and the retry loop of the FLARE API are gone.
- Every admin command has one answer for each phase of a job (abort, delete, shutdown, restart).
  Shutdown and restart are refused while a job runs that was not stopped by request.
- At start the server reconciles every job stored `DISPATCHED` or `RUNNING` before its cell starts.
- Removed: the maps and flags that the record replaces (`running_jobs`, the starting and finished
  job maps, the pending client outcomes and their deadlines, `run_processes`,
  `exception_run_processes`, the per-abort cleanup threads, `JobRunner.lock`), the 900 s client
  outcome wait and the 20 s failed-job grace, the 2 s wait for the report after the exit, the 2 s
  blocking `train.abort`, the 1 s poll of the finalizer. Admission repeats after 1 s only while a
  job waits that the scheduler did not hand out; otherwise it sleeps until it is woken, at most 30 s.
- The sites of a job that have no client job at its commit are marked `disabled` in its resource
  statistics, also when the server job completed during its launch.
- The texts of job process reports, the versions that job processes state and the refusals of a site to
  a deploy, start or resource check request are cut and kept on one line before they are logged or
  stored.

Server job:

- `ProcessEndCause`, set once, exists before the runner; `COMPLETED` is latched when the workflows
  return. Failures at boot, outside a workflow, in the end sequence and `SystemExit` are all
  recorded.
- `ParentLink`: the hello (`get_clients`, with the version), the probe every 3 s (carries the stop
  and the roster) and the terminal report (`update_run_status` as a request, repeated until
  acknowledged). The abort command works before the runner exists.
- `JobRoster`: one roster for the job, fed by the parent and by the requests of the client jobs;
  identity from the authenticated origin of a message.
- Task layer: the completion status of a task is set once; only the monitor retires tasks; a failure
  of one task does not stop the monitor; a relay or a send whose client is lost ends `CLIENT_DEAD`;
  the lead time before `CLIENT_DEAD` is removed.

Client side:

- The client job reports its end (`train.notify_job_status` `STOPPED`) before its end-run events;
  the return-code file `_process_rc.txt` is removed.
- The client parent sends one outcome message for every run (`report_job_failure` on the wire,
  `CellChannelTopic.REPORT_JOB_OUTCOME` in code), early for a failure that no replacement can
  continue and final when the run is released; the server never lets it decide the outcome.
- `start_job` replies once the launch is accepted; the launcher call runs on the monitor thread.
- The stop of the client parent never blocks its heartbeat thread.

Deleted as dead or duplicate code: restore and high-availability remnants (`restore_running_job`,
`update_abnormal_finished_jobs`, `remove_running_job`, `pause_server_jobs`, `turn_to_cold`, the
`HotState` gate, `server_state.py`); commands that no process sent (server job `shutdown`,
`heartbeat` and `server_state` commands; client job `check_status` and `shutdown`; the whole `abort_task` chain); the
runtime snapshot wiring of the job launch; the disabled `delete_workspace` chain; uncalled
`ServerEngine` methods; the duplicate terminal-status predicates (one `is_terminal_job_status`);
the `process_job_failure` alias; the wire command `handle_dead_job` and the dead-client
notifications. Removed public names: `Job.run_aborted`, `dispatcher_id`, `dispatch_time`,
`submit_time`, `run_record`; `RunProcessKey`; `RunStatus.APPROVED`;
`ServerEngineSpec.get_client_name_from_token`; the obsolete settings `strict_start_job_reply_check`,
`client_outcome_wait_timeout` and `sync_client_jobs_require_previous_report` (ignored with a
warning) and `dead_client_check_lead_time`; the pre-release `JobMetaKey.RESOURCE_PARTICIPANTS`.

Kept on purpose: `EventType.JOB_CANCELLED` (handlers outside FLARE name it), `RunStatus.ABANDONED`,
`persist_components` as a method that does nothing, the client `train.delete_run` handler, the
public snapshot API with its provisioning template entry and preflight check.

## 5. What was deliberately not done

- **The normal end is not routed through the parents.** The direct `__end_run__` message of the
  server job to the client jobs and the `__end_run__` task reply stay: they are the fast path, and
  the simulator has no other end signal.
- **Heartbeat `JOB_IDS` / `ABORT_JOBS` stays** as the repeating stop that the server decides. It
  covers a site that missed `train.abort`, a client job that outlives the grace of a completed job,
  and the jobs of a restarted server.
- **No leases, no hung-job detection** (decision 10). A server job that hangs while its process lives
  runs until an admin aborts it.
- **No change to how job-cell traffic is authorized.** The server job still checks the session token
  of each participant. A site that registers again after the hello of the server job is refused for
  the rest of that job.
- **No reliance on a shutdown drain.** The supervisor kills the process about 10 s after the marker
  file; a job that is not published by then is published by the next server start.
- **The server parent does not wait for client jobs** except for the bounded wait for resource
  reports of a completed job.
- **`*_and_wait` without an abort signal is unchanged**, and `wf_lock` is still held for a whole
  result submission.
- **The simulator roster holds no site policy.** A lost simulated client ends only the tasks that wait
  for it; the workflow decides, as before. Enforcing the job's `min_clients` there would fail
  simulator jobs that finish today.
- **A failing `stop_controller` stays logged only.** It does not change the outcome of a job.

Behavior and limits that remain (listed so that nobody mistakes them for defects of this design):

- A job process reads the pid of its parent when its main function starts. A parent that ends in the
  one to three seconds before that is not seen; the job process then ends with its run, or when a
  restarted parent that it reaches answers that it does not track it. The launcher does not pass its
  pid in the environment instead: a launch command that is wrapped so that the job runs on another
  host or in another pid namespace would hand the job a pid that means nothing there, and the job
  would stop at once.

- The state of a site reaches the server job with its next probe: up to one client sweep (5 s) plus
  one probe (3 s) after the site changed.
- `abort_job` waits up to 5 s for the write of the end cause. A job store slower than the command
  timeout of the admin client shows a timeout although the stop was accepted.
- The workspace and job store locks are released only when the process exits; a restart fails while
  the old server process still runs. The job store lock does not cover a volume mounted exactly at a
  job store path that is not the root of the storage, nor folders beside the store; a forked (not
  exec'd) child keeps the locks.
- A stored `DISPATCHED` or `RUNNING` job whose meta names another job id is not looked at when the
  server starts, and `abort_job` by its store name answers with an error and changes nothing. Only a
  damaged job store can hold such a job; it is repaired in the store.
- At server start the job credential stays in the run folder of an unfinished job unless the stored
  exit of its server job was observed; it expires. A server job that outlived the earlier server can
  then connect and is told to stop. A server job container that Docker started with a dynamic
  internal port cannot reach a restarted server and must be removed by hand.
- A job whose claim write raised after it was written ends `FINISHED:ABANDONED` with the reason
  "server restarted while the job was DISPATCHED".
- A failure of the server job before its cell exists cannot be reported; the job gets the text of its
  exit code and the error is in the server job log.
- The reason a site gives for the end of its client job is logged by the server parent and not
  stored with the job.
- A final client report that arrives after the close of a job started is dropped; that site stays
  protected from `abort_jobs` until the client grace is over.
- A site that registers wakes job admission but does not reset the scheduler backoff of a job: a job
  that the scheduler already deferred, for example because not all of its sites were back after a
  server restart, waits out that backoff (10 s, doubling up to 600 s).
- The end of every server run is held up to 2 s by the server event forwarder.
- A job whose reconcile raised (its meta cannot be read on the second read, a claim write that
  failed) is tried again by every admission pass without a backoff. A job whose meta cannot be read
  while the store is listed at server start is skipped with one warning; an `abort_job` or the next
  start gives it its end.
- Reconciles are serialized by one runner-wide lock: a store read that hangs makes the other
  reconciles (an `abort_job` of an untracked job, the admission retries) wait.
- After a hello that failed because the cell of the server job never connected, the report of the
  boot failure can wait up to another 5 s.
- Not done: `admin.check_client_replies` builds its error from the uncut reply body; the simulator
  worker's parent watch kills its process group on a normal end, so its cleanup callbacks are not
  reached; `nvflare/recipe/poc_env.py` lets `JobNotDone` through as raised; the study entries of
  `ERROR_REGISTRY` are read by no code path.
- Only the process launcher runs in the live end-to-end tests; the Docker, Kubernetes and Slurm
  launchers are covered by unit tests with stand-ins.

## 6. Compatibility breaks

Every break is described, with what to do, in the migration guide. By kind:

| Kind | What changed |
| --- | --- |
| Wire | the terminal report of the server job (`update_run_status`) is a request with a reply; the hello and the probe carry the version and the roster; the client job reports `STARTED`, `READY` and `STOPPED` with its version; the outcome message of the client parent (`report_job_failure`) is sent for every run with `outcome`, `reason`, `detail`, `final` and `code`; `handle_dead_job` and the job process commands that no process sent are removed. A job process of another `major.minor` version is rejected. |
| Stored job meta | new keys `end_cause`, `sj_exit` and `archive`; unfinished jobs are published at the first start (`FINISHED:ABANDONED` without a stored cause); server-owned keys are not taken from a submitted `meta.json`; `resource_participants` is no longer written. |
| Public API | removed `Job` attributes, `RunProcessKey`, `RunStatus.APPROVED`, `ServerEngineSpec` and `WFCommSpec` methods, `FLContextKey` and `ConfigVarName` members; added `JobDefManagerSpec.transition_status`, `lock_job_store`, `StorageSpec.lock_path`, `StorageLockHeld`, `TaskLaunchRejected`, `is_terminal_job_status`, `ServerEngineSpec.get_client_disconnect_time` (the `WFCommSpec` and `ControllerSpec` queries of that name remain, answered by the job roster). |
| Events | `JOB_ABORTED` and `JOB_COMPLETED` follow the rule of section 3; job events can fire after `SYSTEM_END`; no job event for a job published at server start; `CLIENT_DISCONNECTED` and `CLIENT_RECONNECTED` come from the job roster and only after `START_RUN`. |
| CLI and FLARE API | `abort_job` answers `job_finishing` for a job that is already ending and no longer asks to retry a starting job; shutdown and restart are refused while a job runs; `nvflare poc stop` reports running jobs. |
| Configuration | new `client_end_grace`, `server_job_stop_timeout`, `server_job_end_timeout` (server) and `client_job_end_timeout` (client); obsolete settings are ignored with a warning; a client failure no longer ends a job that its site policy tolerates. |
| Custom launchers and job stores | the server job no longer takes `--host` and `--port`; `poll()` is called once when `launch_job` returns and must not block; a launcher that waits for its runtime can publish its handle before that wait (`publish_job_handle`), so that a stop reaches the runtime; a custom job manager must implement `transition_status`; a storage must list a missing path as empty and be usable right after its constructor. |
