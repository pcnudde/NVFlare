# Job and Task Lifecycle: Simplification Options (draft)

Status: draft for discussion. Nothing here is implemented. It builds on
[job_task_lifecycle.md](job_task_lifecycle.md) (how it works today, `main` @ `49ef9b95c`) and on
the defects confirmed while writing it.

Four options were designed independently, each from one angle, and each was then reviewed three
times: for new failure modes, for compatibility and rollout, and for whether the end state is
really smaller. Section 2 gives each option with the review result. Section 3 is the recommended
combination. Section 6 lists the decisions that only a maintainer can make.

## 1. What needs simplifying

| Root cause (lifecycle doc, section 16) | Addressed by |
| --- | --- |
| Dead and duplicate code in the job path: HA and snapshot remnants, senderless commands, three terminal-status predicates | Option A |
| About nine SP-side carriers of one job's state, written by five threads under two locks; "finishing" has no state | Option B |
| Three outcome channels with a precedence table; exit code 0 means almost anything; client reports can change a server verdict | Option C |
| Liveness is one-sided; participants are keyed by session token in SP and by name in SJ; dead-client state is per workflow | Option D |
| 5 to 8 s of fixed sleeps and polls at every job end | Options A and C |

Defects referred to below (confirmed, most reproduced with unit-level probes):

| Id | Defect |
| --- | --- |
| A1 | `delete_job` during admission kills the scheduling thread |
| A2 | unlocked job-meta writes can undo an admin abort |
| A3 | abort before start leaves reservations, deployed apps and job certs behind |
| A6 | blocking CJ launch inside the 20 s `start_job` request: site dropped from tracking |
| A7, C6, B5, I7 | job stranded `RUNNING` forever: SP death, abort then shutdown, shutdown during start, CC shutdown |
| B1 | client failure during the start window: `KeyError`, job ends `FAILED_TO_RUN` |
| B2 | client outcome 102 during the start window: abort intent lost |
| C1 | lost client report after a clean SJ exit: `FINISHED:ABNORMAL` (fixed by PR #5865) |
| C2, K5 | abort after the SJ finished relabels the job, or is acknowledged and ignored |
| D1, D2 | `ServerRunner.run` failing outside a workflow is reported clean: `COMPLETED` |
| D3 | abort before the runner exists is acknowledged and ignored |
| D12 | SJ failure report is fire-and-forget |
| E1, E2 | task resend with two standing tasks kills the task monitor |
| E7 | relay or send never gets `CLIENT_DEAD` when the task holder dies |
| F1 | exception escaping the CJ task loop ends as exit 0 |
| F3 | `UnsafeJobError` from a task-data filter never reaches the server |
| F8 | exit 102/103 flattened to a restartable 1 by process and docker launchers |
| F9 | stop signals take effect up to 2 s late in the CJ |
| G8 | CP abort blocks the heartbeat thread |
| H1, H2 | a re-registered CP is invisible to its running job |
| H3 | dead-client state is per workflow and one-shot |
| H7 | dead-client sweep thread dies on any exception |
| I6 | `site_config` lost after an SP restart |

## 2. The options

### Option A: subtract first

Delete what never runs and merge what is duplicated, with no change to cell messages, job meta or
exit codes.

Goes away (each checked for callers, senders, tests, examples):

- Restore and HA remnants: `restore_running_job`, `update_abnormal_finished_jobs`,
  `remove_running_job`, `pause_server_jobs`, `turn_to_cold`, the `HotState` gate,
  `server_state.py` and the state checks in the SJ command path.
- Senderless commands: SJ `shutdown` / `heartbeat` / `server_state`; CJ `check_status` /
  `abort_task` / `shutdown`; the whole `abort_task` chain (its CJ handler calls a method that does
  not exist).
- Runtime snapshot wiring: `persist_components` / `restore_components` calls, the snapshot and
  restored-attempt parameters of the SJ launch.
- The disabled `delete_workspace` admin chain on SP and the uncalled `ServerEngine` methods.
- Duplicates: three terminal-status rules become one predicate; `process_job_failure` alias;
  unused constants.

Rides along: the CJ stops deleting the supervisor's `shutdown.fl` / `restart.fl` markers, the CJ
fetch sleep becomes interruptible (F9), and one SJ main-loop ordering fix found on the way.

Estimated size: about 1,250 production lines, 4 files and 16 named concepts removed, in about 6
small PRs. Breaks: only public names that nothing fires or calls.

Review: scores 4 / 4 / 4. Required corrections:

- Keep `EventType.JOB_CANCELLED` (third-party handlers reference it at construction),
  `RunStatus.ABANDONED` (needed for restart reconciliation) and `persist_components` as a no-op
  (an out-of-package controller in `research/` calls it).
- Keep the client-side `delete_run` handler: option B needs it to clean sites that were deployed
  but never started (A3).
- Leave the public snapshot API, the provisioning template entry and the preflight check to a
  separate cleanup: widest blast radius, no lifecycle value.
- Order: remove the HA remnants before `server_state.py`.

What stays confusing afterwards is exactly the input of the other three options.

### Option B: one job record on the server parent

One record per job, created when admission claims the job, mutated in one place. It replaces
`_starting_jobs`, `running_jobs`, `Job.run_aborted`, `_pending_client_outcomes`,
`_finished_job_states`, `run_processes`, `exception_run_processes`, the per-abort cleanup threads
and the two locks, and also the flags that PR #5865 adds on top of them.

```mermaid
stateDiagram-v2
    [*] --> QUEUED: submit
    QUEUED --> DEPLOYING: claimed by admission
    DEPLOYING --> STARTING: deployed
    STARTING --> RUNNING: SJ and clients started
    DEPLOYING --> ENDING: end cause set
    STARTING --> ENDING: end cause set
    RUNNING --> ENDING: end cause set
    ENDING --> ARCHIVING: SJ exit observed, or kill deadline
    ARCHIVING --> DONE: terminal status published
    QUEUED --> DONE: abort, or cannot schedule
    DONE --> [*]
```

Stored status stays as today: `QUEUED` is `SUBMITTED`, `DEPLOYING` and `STARTING` are
`DISPATCHED`, `RUNNING` / `ENDING` / `ARCHIVING` are `RUNNING`, `DONE` is `FINISHED:*`.

Rules of the target shape:

- `end_cause` is set exactly once (SJ report, stop request with its reason, SJ exit without a
  report) and is recorded, and persisted, before any message is sent.
- One watcher per SJ records the exit. `terminate()` runs after the exit code is read, or at a
  kill deadline, never before.
- The verdict is one function of the record.
- `end_cause`, verdict and archive progress are persisted, so an SP restart resumes archiving or
  marks lost jobs terminal, before admission starts.
- Every admin command has one defined answer per phase. An abort during deploy or start is a
  stored intent, so `abort_before_start` and the API "is starting; retry" loop go away.

First step stands alone and is small: a lock around job-meta writes plus a compare-and-set
`transition_status(expected, new)`. It closes A1 and A2 on today's code.

Closes by construction: A1, A2, A3, A7, B1 to B5, C2, C4 to C7, I7, K5.

Breaks: admin replies change ("is starting; retry" disappears, `job_finishing` appears); new meta
keys (ignored by an older SP); `Job.run_aborted` and five `RunProcessKey` members disappear from
`nvflare/apis`; `engine.job_runner` / `engine.run_processes` are reachable by components (in tree:
the CC manager); the first boot relabels jobs left stuck by an older SP.

Size: the largest item. About 100 white-box tests (about 340 direct references to the old maps
after PR #5865) have to be ported.

Review: scores 4 / 4 / 3. Required corrections:

- One lock and an `apply(event)` that returns effects, not a thread with an inbox and futures: the
  actor form moves the concurrency instead of removing it and makes acknowledgements ambiguous.
- Fire `JOB_*` events and do store writes off the state path: a slow third-party handler must not
  stall every job.
- Persist archive progress: resuming an archive from partly removed sources would overwrite the
  stored workspace.
- Abort during deploy or start: record the cause at once, run the unwind only when the in-flight
  step returns.
- Define "SJ reported but has not exited": an abort then terminates the process and keeps the
  verdict.
- Boot reconciliation must finish before admission and before heartbeat or outcome handlers run,
  and must not archive a run dir whose SJ may still be alive (non-process launchers).
- A shutdown drain cannot be the fix for stranded jobs: the supervisor script kills the process
  about 10 s after the marker file. Boot reconciliation is the mechanism.
- Ship the big step in two: shadow mode (record and verdict fed by the same inputs, old finalizer
  authoritative, mismatches logged), then flip and delete the maps.
- Drop the rename to "supervisor", the three-file split and the scheduler-slot change: no state is
  removed by them.

### Option C: one acknowledged terminal report per job process

Each job process sends its parent exactly one acknowledged terminal report (outcome and reason),
taken from a set-once, process-level end cause that exists before the runner does. The exit code is
read only when no report arrived, and only to tell "infrastructure lost" from "crashed". Client
reports become telemetry: they never gate or change the verdict. Waits become interruptible.

The verdict table shrinks from nine rows to three: recorded stop cause, else the report, else the
crash class.

Goes away: the fire-and-forget `update_run_status` and the 2 s wait for it, `PROCESS_FINISHED` /
`PROCESS_EXE_ERROR`, the pending-outcome set with its 900 s and 20 s waits, the rc file and its
precedence rule, launcher codes as a verdict input.

Closes by construction: B1, C1, C2, D1, D2, D3, D12, F1, F8, G8, K5, and the "exit 0 with no report
is `COMPLETED`" row.

Review: scores 3 / 3 / 3. Required corrections:

- Latch `COMPLETED` when the workflows return. Otherwise a stop during the end sequence turns a
  completed run into `ABORTED`.
- Define "reported but not exited" (same rule as in option B).
- Keep the direct SJ to CJ `end_run` message and the `__end_run__` task reply. Routing the normal
  end through SP and CP adds hops, needs tombstones after the record is gone, and removes the
  simulator's only end signal.
- Keep the existing wire names; change the handling. Then steps up to the client report need no
  protocol cut.
- Do not build a second SP record: use option B's.
- An undelivered report must not turn a completed job into a failure: land after the change that
  moves SP to SJ requests out of `engine.lock` (PR #5865 has it).
- Reporting a stray CJ exception as a failure widens "one client failure ends the job": decide
  that policy first (section 6).
- `Signal.wait` must keep `Signal` serializable; an mpm grace of 0 only after an audit of
  non-daemon threads.
- Normalising launcher codes reverses a tested k8s behaviour (pending timeout is
  `EXECUTION_EXCEPTION` today): decide or drop.

Compatibility: the transport handshake already rejects 2.9 peers and the migration guide makes an
upgrade a full outage, so wire changes that ship inside 2.10 cost nothing extra. After 2.10 is
released, any wire change needs a protocol marker bump and a rebuild of job images. SJ and CJ
images must match their parent's version: add a version advert on the first request so a mismatch
fails with a clear message instead of a timeout.

Size: honest XL if every step is taken. The valuable core is small: the SJ report (SP and SJ only)
and "clients stop gating" (SP only).

### Option D: one participant identity, uniform liveness

One identity for a job participant (site name, job, launch id), leases with a time-to-live on the
SJ to SP, CJ to CP and CJ to SJ edges, and one job-scoped roster in the SJ that is the only place
where "this participant is gone" becomes `CLIENT_DEAD` or a `min_sites` decision. The heartbeat
job reconciliation is removed.

Review: scores 2 / 2 / 2 as a whole; the first two steps were endorsed by all three reviews.

- Steps 1 and 2 are real simplifications with no client wire change: participants keyed by site
  name, the SJ resolves callers by message origin (it no longer receives site session tokens), and
  a job-scoped roster fed by today's signals. They close H1 and H3.
- The leases are a feature, not a simplification: they add four expiry paths that can end a
  healthy job, where none exists today. Deleting heartbeat `ABORT_JOBS` removes the only repeating,
  server-authoritative stop. Join deadlines would have to follow the launcher (k8s pending 120 s,
  slurm 600 s). "A job process never outlives its parent" on k8s is a product decision.
- If hung-SJ detection is wanted: make the existing SJ heartbeat a request with a reply and add an
  SP sweep, observe-only for one release.

## 3. Recommended sequence

The three reviews agree on the shape: subtract, make the outcome trustworthy at its source, then
do the one large rewrite once, on a small base.

| Phase | Content | Wire or stored-format change | Closes |
| --- | --- | --- | --- |
| 0 | PR #5865 lands: behaviour baseline, and it moves SP to SJ requests out of `engine.lock` | none | C1, B2 |
| 1 | Option A (with the corrections). Job-meta lock and compare-and-set status. Interim restart reconciliation: mark jobs left `DISPATCHED` / `RUNNING` by a previous SP as `FINISHED:ABANDONED` as the first statement of `JobRunner.run` | none | A1, A2, F9, A7 (status only) |
| 2 | SJ acknowledged terminal report with a set-once end cause (option C, step 2). Client outcomes stop gating the verdict (SP only). Name-keyed participants and job-scoped roster (option D, steps 1 and 2) | SP to SJ only | D1, D2, D3, D12, B1, H1, H3 |
| 3 | The single SP job record (option B, merged with option C's SP record): lock and `apply`, shadow mode then flip, persisted end cause, verdict and archive progress, boot reconciliation, admission on the record | additive meta keys | A3, A7, B3 to B5, C2, C4 to C7, I7, K5 |
| 4 | Optional, as one protocol revision: CJ terminal report to CP and removal of the rc file; one non-blocking CP stop handler with a reason, shared by `train.abort` and heartbeat `ABORT_JOBS` | CP and CJ wire | F1, F8, G8 |

Why this order:

- Phases 1 and 2 are deletions or SP/SJ-local changes. They remove the pending-outcome machinery
  and most verdict rows before the record of phase 3 is designed, so the record never carries them.
- Phase 3 is the only large rewrite and the only one with a big test port. Doing it after phase 2
  means the verdict logic is written once.
- The heartbeat reconciliation stays as the convergence backstop through every phase.
- Phase 4 is the only part users must plan an upgrade for; doing it once means one outage and one
  job-image rebuild.

Not covered by any option, to be fixed directly: E1, E2, E7 (task layer), F3, A6, H7, I6.

## 4. What not to do

- Route the normal end through SP and CP, or delete the `end_run` message and the `__end_run__`
  reply.
- Remove heartbeat `JOB_IDS` / `ABORT_JOBS` before a replacement has run in production.
- Build the SP record twice (once for option B, once for option C).
- An actor thread with inbox and futures for the SP record.
- A persisted `phase` key that duplicates `status` (open, see section 6).
- Leases on three edges as part of a simplification.
- A change to how job-cell traffic is authorized: separate proposal, security review.
- Removing the public snapshot API inside this effort.

## 5. Size and effect at a glance

| | Option A | Option B | Option C | Option D (steps 1, 2) |
| --- | --- | --- | --- | --- |
| End state smaller? | yes, strictly | fewer carriers and locks, same threads | fewer channels and verdict rows | yes |
| New failure modes | none | stuck states if the rules above are missed | completed job reported failed if the report is lost | none |
| Wire change | none | none | SP to SJ (core); CP and CJ (optional) | SP to SJ payload |
| Tests to port | few | about 100 | about 100 SP plus about 60 CP if taken whole | few; dead-client paths have almost no tests today |
| Size | M | XL | S to M for the core, XL whole | M |

## 6. Decisions needed

1. Jobs lost by an SP restart: `FINISHED:ABANDONED` (enum and CLI mapping exist) or
   `FINISHED:ABNORMAL`? Wire the interim status-only reconciliation in phase 1, or wait for
   phase 3?
2. Exit 0 with no report from the SJ: keep `COMPLETED` until the acknowledged report exists, or
   treat as a failure now?
3. Non-zero SJ exit after a clean report (post-run upload failure): keep `EXECUTION_EXCEPTION`, or
   `COMPLETED` with a recorded post-run error?
4. Abort after the SJ reported a clean end: refuse with `job_finishing` and keep the verdict, or
   relabel until the latch as PR #5865 does?
5. One client failure report ends the whole job today. Keep, or let the `min_sites` / required-site
   policy decide?
6. Start: always enforce `min_sites` and required sites when clients time out on `start_job`, and
   drop `strict_start_job_reply_check`?
7. Protocol revision (phase 4): inside 2.10, or with a marker bump in the next minor? Is "job image
   version equals parent version" already a rule?
8. Public removals: now, or deprecate for one release (`Job.run_aborted`, `RunProcessKey` members,
   the dead-client methods of `WFCommSpec`, `RunStatus.APPROVED`)?
9. Should a job process ever outlive its parent on k8s, docker or slurm (adoption after a restart),
   or never?
10. Hung-SJ detection: wanted at all, and with which time-to-live?
11. `delete_workspace`: delete the disabled command, or re-enable it?
12. Persisted `phase` key next to `status`, or derive the phase from status, end cause and verdict?
13. Client `END_RUN` time limit after a normal end: the 60 s of PR #5865, or a per-job setting?
