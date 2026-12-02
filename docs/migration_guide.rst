.. _migration_guide:

################
Migration Guide
################

This guide covers API and configuration changes when upgrading between FLARE releases.

Upgrading from 2.9 to 2.10
==========================

Copy each existing client kit to a **separate workspace** and start it in a
2.10 environment, keeping the 2.9 client running. Shared workspaces conflict
on PID and shutdown files. No certificate or endpoint changes are needed.
The staged client probes under a distinct name without registering. It waits
for a compatible server, retrying every 60 seconds (configurable via
``client.upgrade_probe_interval``). Stop the process to cancel waiting.

At cutover, finish or abort jobs and issue ``shutdown all`` from the 2.9 admin
console. Exit the old server process, then start 2.10 using its existing kit
and workspace. Upgrade the admin environment and any relays; start upgraded
relays **after the 2.10 server is ready**. A relay handshake identifies the
relay's protocol, not the root server's protocol.

Staged clients join on a subsequent probe; late sites join when installed.
Verify with ``nvflare system version``. Leftover 2.9 peers are rejected before
endpoint attachment and cannot replace a 2.10 connection. This procedure
includes a server outage and does not resume running jobs across the upgrade.

Weights & Biases Backend Approval
---------------------------------

Jobs using ``WandBReceiver`` with a custom ``wandb_args.settings.base_url``
now require receiving-site approval unless the URL matches that site's
``WANDB_BASE_URL``. When that variable is unset, the receiver uses the saved
global W&B host, with the cloud endpoint as the final default. Add trusted URLs
to ``wandb_base_urls`` in the receiving site's canonical ``local/resources.json``
or its default fallback. Apply this at every site
running the receiver, including client-side tracking. Job settings cannot
provide proxy overrides or disable TLS verification. See
:ref:`experiment_tracking_log_writer` for experiment-tracking configuration.

Study Data File Removed
-----------------------

The v1 ``local/study_data.yaml`` and the K8s launcher argument
``study_data_pvc_file_path`` are removed. The Docker, Kubernetes, and Slurm
launchers refuse to launch jobs while ``local/study_data.yaml`` exists, and
``K8sJobLauncher`` no longer accepts ``study_data_pvc_file_path``. Move each
study's datasets into ``local/study_runtime.yaml`` (``format_version: 2``),
delete ``study_data.yaml``, and remove ``study_data_pvc_file_path`` from the
launcher configuration. For example,
``default: {data: {source: nvfldata, mode: ro}}`` becomes::

    format_version: 2
    studies:
      default:
        datasets:
          data: {source: nvfldata, mode: ro}

Process mode never read ``study_data.yaml``.

Two cases need attention before starting 2.10 on an existing kit and workspace:

- **Kits prepared with 2.8 are affected even if no study data was configured.**
  2.8 ``nvflare deploy prepare`` wrote a comment-only ``local/study_data.yaml``
  into every Docker and K8s kit and always set ``study_data_pvc_file_path`` on
  the K8s launcher. Delete the file even if it is comment-only, and remove the
  argument from the launcher configuration. Re-running ``nvflare deploy prepare``
  with 2.10 replaces the launcher argument but leaves the old file in place, so
  the file must still be deleted.
- **A client's** ``study_runtime.yaml`` **is also its study allow-list.** When
  the file lists at least one study, jobs for every unlisted study are rejected
  at the resource check, including ``default`` (jobs submitted without a
  study). List every study the site should run, not only those that had dataset
  mounts; an entry such as ``default: {}`` is enough for a study without
  datasets.

.. _multi_process_executor_migration:

Multi-process Executors Removed
-------------------------------

NVFlare 2.10 removes ``MultiProcessExecutor``, ``PTMultiProcessExecutor`` and their
sub-worker runtime without a prior deprecation release. Update jobs that
import, subclass or configure either executor before upgrading to 2.10.

For PyTorch DDP training, use the job-based Client API with
``launch_external_process=True`` and ``torchrun``. The
:github_nvflare_link:`multi-GPU example <examples/advanced/multi-gpu/pt>` shows how
global rank zero exchanges models with FLARE and how the training script
synchronizes models and shutdown across ranks. Port any custom component setup
or FL event handling that relied on relaying between the parent and workers.

Update any code that uses the removed rank context keys or message protocol.

- ``FLContextKey`` and ``ReservedKey`` lose ``RANK_NUMBER``, ``NUM_OF_PROCESSES``,
  ``FROM_RANK_NUMBER`` and ``EVENT_ORIGIN_SITE``.
- ``CellChannel`` loses ``CLIENT_SUB_WORKER_COMMAND`` and
  ``MULTI_PROCESS_EXECUTOR``.
- ``CellChannelTopic`` loses ``EXECUTE_RESULT`` and ``FIRE_EVENT``.

Removed job lifecycle APIs and settings
---------------------------------------

NVFlare 2.10 removes the job lifecycle APIs, constants and settings listed
below. Update custom components and tools that use any of them. A name has no
replacement unless one is given.

Job process commands that no FLARE process sends are no longer handled. A
request with one of these topics is rejected as an unknown command:

- Server job process (channel ``server_command``): ``shutdown``, ``heartbeat``
  and ``server_state`` are answered with ``INVALID_REQUEST``.
- Client job process (channel ``client_command``): ``check_status``,
  ``abort_task`` and ``shutdown`` are answered with ``INVALID_REQUEST``.
- Client parent process: the ``train.abort_task`` request is answered with an
  error reply.

The admin commands ``check_status``, ``abort``, ``abort_job`` and ``shutdown``,
the heartbeat a server job sends to its parent, and the ``EventType.ABORT_TASK``
event are unchanged.

Constants removed from ``nvflare.apis.fl_constant``:

- ``AdminCommandNames`` loses ``ABORT_TASK`` and ``DELETE_WORKSPACE``.
- ``ServerCommandNames`` loses ``AUX_COMMUNICATE``, ``AUX_SEND`` and
  ``SERVER_STATE``.
- ``ServerCommandKey`` loses ``COMMAND``, ``FL_CONTEXT``, ``TASK_ID``,
  ``AUX_REPLY``, ``COLLECTOR`` and ``TURN_TO_COLD``.
- ``ReservedTopic`` loses ``ABORT_ASK``.
- ``RunProcessKey`` loses ``LISTEN_PORT`` and ``CONNECTION``.
- ``FLContextKey`` loses ``SNAPSHOT``.

The ``delete_workspace`` admin command was disabled: the server never
registered it, so no admin command goes away. Its handler and its entry in
``nvflare.security.security.COMMAND_CATEGORIES`` are removed. An authorization
policy that still names the ``delete_workspace`` right stays valid; no command
checks that right. The ``train.delete_run`` request that a client site handles
is unchanged.

``RunStatus`` (``nvflare.apis.job_def``) loses ``APPROVED``. No FLARE code
set or read this status.

``nvflare.apis.job_def`` gains ``is_terminal_job_status(status)``, the one rule
for "this job has ended": the status starts with ``FINISHED`` or is one of the
legacy names ``ABORTED``, ``ABANDONED`` and ``FAILED``. The server, the FLARE
API and the ``nvflare job`` commands all use it. Two admin commands therefore
answer differently for a job whose stored status is a legacy name (``ABORTED``,
``ABANDONED``, ``FAILED``, ``FINISHED_OK`` or ``FINISHED_EXCEPTION``), which no
current FLARE code writes:

- ``abort_job`` replies that the job is already completed, instead of the
  error that the job is not running.
- ``download_job`` downloads the job, instead of refusing it as not done.

``ServerEngineSpec`` (``nvflare.apis.server_engine_spec``) loses the abstract
method ``get_client_name_from_token``, and ``ServerEngine`` no longer
implements it. No FLARE code called it. Identify a client by its name: call
``get_clients()`` and match on ``Client.name``. An engine class that still
defines the method keeps working.

``CellChannelTopic`` (``nvflare.fuel.f3.cellnet.defs``) loses
``REPORT_JOB_FAILURE``, the 2.9 name of the topic on which a client site
reports the outcome of its job process to the server. Use
``CellChannelTopic.REPORT_JOB_OUTCOME``. The topic value on the wire,
``report_job_failure``, is unchanged.

``JobProcessArgs`` (``nvflare.apis.job_launcher_spec``) loses ``SERVICE_HOST``
and ``SERVICE_PORT``, and the server job entry point
``nvflare.private.fed.app.server.runner_process`` no longer accepts ``--host``
and ``--port``. The server job never used the two values. The job launchers
that ship with FLARE (process, Docker, Kubernetes and Slurm) need no change. A
custom job launcher that builds the server job command from its own list of
``JobProcessArgs`` names must drop the two names and must not pass ``--host``
or ``--port`` to the server job. A launcher that uses ``get_server_job_args()``
or ``generate_server_command()`` from ``nvflare.utils.job_launcher_utils`` is
not affected.

``JobProcessArgs`` also loses ``RESTORE_SNAPSHOT``; no job launcher received an
argument of that name. The server never starts a server job from a component
snapshot, so the ``--set`` options of the server job no longer include
``restore_snapshot`` and ``resource_prior_attempt_incomplete``.

The ``snapshot_every_n_rounds`` argument of ``ScatterAndGather``,
``ScatterAndGatherScaffold`` and ``CyclicController`` is still accepted and is
ignored. It had no effect, because ``persist_components`` of the server engine
does nothing. A job that sets the argument needs no change. The server runner
and these three workflows no longer call ``persist_components``; the method
stays, so a custom workflow that calls it keeps working.

A ``snapshot_persistor`` entry in the server configuration (``fed_server.json``
or ``resources.json``) is still accepted, but the server no longer builds the
component, because nothing saved or loaded a snapshot through it. A server kit
that has the entry needs no change. The server and its job processes no longer
create the snapshot storage folder when they start, and a wrong class path or
argument in the entry is no longer reported. The entry in provisioned server
kits, its relocation by ``nvflare deploy prepare`` and the snapshot storage
check of ``nvflare preflight-check`` are unchanged.

The server code that restored and paused running jobs for a server
switch-over had no caller left and is removed:

- ``DefaultJobScheduler`` loses ``restore_scheduled_job`` and
  ``remove_scheduled_job``.
- The ``abort`` command that the server sends to a server job process no
  longer carries the ``__turn_to_cold__`` header, which was always false.

The server state object always reported the server as in service. It is
removed with its module ``nvflare.private.fed.server.server_state``
(``ServerState``, ``HotState``):

- ``FederatedServer.server_state`` is replaced by the plain attribute
  ``FederatedServer.ssid``, the service session id. Read ``server.ssid``
  instead of ``server.server_state.ssid``.
- ``FederatedServer.authentication_check(request, state_check)`` becomes
  ``authentication_check(request)``; an override, such as the one of
  ``SimulatorServer``, takes the same single argument. A server job still
  rejects a client request whose session id header is missing or different.
- ``ServerStateCheck`` and the ``get_state_check`` method of the ``get_task``
  and ``submit_update`` command processors are removed.
- ``HotState`` is no longer a registered FOBS type. No message carried it.
- ``DEFAULT_SERVICE_SESSION_ID`` moves from the removed module to
  ``nvflare.private.fed.server.fed_server``.

``nvflare.app_common.job_launcher.process_launcher`` loses
``JOB_RETURN_CODE_MAPPING``. Map the exit status of a job process with
``nvflare.apis.job_launcher_spec.normalize_exit_code``, which also keeps the
exit codes 101 to 104 (see :ref:`job_lifecycle_behavior_changes`).

The controller no longer sets the task props ``___done`` (during
``broadcast_and_wait``, ``send_and_wait`` and ``relay_and_wait``),
``__sent_target_count`` and ``__pending_client`` (any-order relay) and
``__pending_client_task`` (sequential relay, always ``None``). They were
internal bookkeeping.

Internal APIs under ``nvflare.private`` that subclasses or custom components
could reach:

- ``ServerRunner.abort`` and ``ServerEngine.abort_app_on_server`` lose the
  ``turn_to_cold`` argument.
- ``JobRunner`` loses ``restore_running_job``, ``update_abnormal_finished_jobs``,
  ``update_unfinished_jobs`` and ``remove_running_job``. ``ServerEngine`` loses
  ``pause_server_jobs``.
- ``ServerEngine.start_app_on_server`` loses the ``snapshot`` and
  ``restored_attempt`` arguments. ``ServerAppRunner.start_server_app`` and
  ``FederatedServer.start_run`` lose the ``snapshot`` argument; a caller that
  passes arguments by position must drop it.
- ``ServerEngine.restore_components`` does nothing. The abstract
  ``ServerEngineSpec.restore_components`` is unchanged.
- ``FederatedServer.__init__``, ``SimulatorServer.__init__`` and
  ``ServerEngine.__init__`` lose the ``snapshot_persistor`` argument, and
  ``FederatedServer._create_server_engine`` takes only ``args``. A caller that
  passes ``shutdown_period`` or ``check_engine_frequency`` to
  ``FederatedServer``, or ``workers`` to ``ServerEngine``, by position must
  drop the argument before it. The ``snapshot_persistor`` attribute of
  ``FederatedServer``, ``ServerEngine``, ``ServerDeployer`` and
  ``FLServerStarterConfiger`` is gone, and ``ServerDeployer.build`` no longer
  reads a ``snapshot_persistor`` key from its build context.
- ``ServerEngine`` and ``ServerEngineInternalSpec`` lose ``delete_job_id``,
  ``abort_app_on_clients``, ``check_app_start_readiness``, ``get_app_data``,
  ``get_staging_path_of_app`` and ``deploy_app_to_server``. ``ServerEngine``
  also loses ``remove_custom_path`` and ``deploy_app``. Nothing called these
  methods. ``JobCommandModule.delete_job_id`` and ``JobRunner._delete_run`` go
  with the ``delete_workspace`` command.
- The server parent process no longer writes ``ServerEngine.engine_info.status``
  when a server job starts, is aborted or exits.
  ``ServerEngine.get_engine_info()`` still derives the status from the server
  jobs that are running; call it instead of reading the attribute.
- ``ClientExecutor.abort_task``, ``ClientEngineInternalSpec.abort_task`` and
  ``AdminCommands.register_command`` are removed. A subclass that still defines
  ``abort_task`` keeps working; nothing calls it. ``JobExecutor`` also loses
  ``_get_job_launcher``, which nothing called.
- ``nvflare.private.defs`` loses ``TrainingTopic.START``, ``ABORT_TASK``,
  ``SET_JOB_ID`` and ``ALLOCATE_RESOURCE``, ``RequestHeader.CONTROL_COMMAND``,
  ``ControlCommandTopic`` and ``ControlCommandName``.
- ``nvflare.private.defs`` loses ``JobFailureMsgKey``, the 2.9 name of
  ``JobOutcomeMsgKey``. Use ``JobOutcomeMsgKey``; its ``JOB_ID``, ``CODE`` and
  ``REASON`` keys have the same values.
- ``FederatedServer.process_job_failure``, the 2.9 name of the handler for a
  client's job outcome report, is removed. The server calls
  ``FederatedServer.process_job_outcome``; a subclass that overrides
  ``process_job_failure`` must override ``process_job_outcome`` instead.
- ``FederatedServer`` loses ``tokens``, ``task_meta_info``, ``reset_tokens`` and
  ``remove_client_data``: the server kept this per-client record up to date and
  never read it. ``BaseServer`` no longer declares the abstract
  ``remove_client_data`` and is no longer an abstract class. A subclass does
  not have to define the method, and nothing calls it when a client is removed.
- ``BaseServer`` loses the attributes ``snapshot_lock``, ``fl_ctx``,
  ``platform`` and ``abort_signal``, and ``FederatedServer`` loses
  ``contributed_clients``, ``round_started``, ``builder``, ``processors`` and
  ``snapshot_location``. Each was assigned once and never read.
- ``BaseServer`` loses the attribute ``executor``. It was always ``None``, and
  ``BaseServer.fl_shutdown`` no longer shuts it down.
- The ``BaseServer.shutdown`` flag is replaced by the event
  ``BaseServer._stop_event``. Code that set the flag to stop the server calls
  ``fl_shutdown()`` or ``FederatedServer.close()``.
- ``BaseServer.logout_client`` no longer notifies the admin server or calls
  ``notify_dead_client`` for a token that has no session. It returns ``None``
  for such a token.
- ``nvflare.private.fed.server.message_send.send_requests`` loses its ``job_id``
  argument.
- ``ServerRunner.__init__`` takes a fourth, required argument ``end_cause``: a
  ``ProcessEndCause`` (``nvflare.private.fed.utils.end_cause``) in which the
  runner records how its run ended. ``FederatedServer`` has one in its
  ``end_cause`` attribute. ``ServerRunner.run`` no longer raises for a run that
  failed, and the ``fl_ctx`` argument of ``ServerRunner.abort`` is optional.
- ``CPTaskService`` (``nvflare.private.fed.task_worker.task_service``, new
  in 2.10) no longer has the class attribute ``closed_unknown_cancel_ok``
  of pre-release versions. Every task service settles a cancel of an unknown
  attempt of a job whose task admission is closed.

.. _job_lifecycle_behavior_changes:

Job lifecycle behavior changes
------------------------------

NVFlare 2.10 changes how the server stores and schedules jobs, how a workflow
hands out and ends its tasks, and how job processes and task workers are
started and stopped. The entries below are grouped by who is affected. Each
one says what changed and, where something has to be done, what to do.

Task workers, with the ``task_execution`` site settings and the task
launchers, the restart of a failed client job, and the ``job.delete`` and
task audit records are new in 2.10. An entry about one of them that says
what was before compares with pre-release 2.10 versions; it matters only to
sites and custom code that ran one.

Operators and site configuration
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- Jobs that are still queued (``SUBMITTED``) when the server is upgraded keep
  the meta they were stored with; this includes clones made by the earlier
  version. The 2.10 server does not validate them again. To have such a job
  validated by 2.10, delete it and submit it again.
- A job id is a UUID that the server generates. A queued job in the job store
  whose id is not such a UUID, or whose stored ``job_id`` differs from the id
  it is stored under, is never scheduled. It ends
  ``FINISHED:CAN_NOT_SCHEDULE`` at the next scheduling scan, with
  ``invalid job id`` in its ``schedule_history``. The server and the client
  sites also refuse to deploy a job with such an id. Submit the job again.
- A queued job whose stored ``schedule_count``, ``last_schedule_time`` or
  ``schedule_history`` is not valid ends ``FINISHED:CAN_NOT_SCHEDULE`` in the
  next scheduling pass, with ``invalid job metadata`` in its
  ``schedule_history``. Submit the job again.
- ``list_jobs``, ``get_study_resources``, ``remove_study`` and the job
  scheduling skip a stored job that was deleted after the listing, whose meta
  cannot be read, or whose store entry name is not a valid job name. Before,
  such a job ended the whole call with an error. The server log has one
  warning for each skipped job. Check it when a job is missing from a
  listing.
- A server run that fails outside a workflow, for example while it starts,
  or in which workflow code raises ``SystemExit`` or ``KeyboardInterrupt``,
  ends ``FINISHED:EXECUTION_EXCEPTION`` (was ``FINISHED:COMPLETED``, or the
  job did not end). The simulator returns 2 for such a run.
- A job in which the task monitor of a workflow fails ends
  ``FINISHED:EXECUTION_EXCEPTION`` (was: the job did not end).
- The server ends a job when a task data filter at a client raises
  ``UnsafeJobError`` (was: that client ended its own run and sent no result).
- On sites that run client jobs as processes or Docker containers, the site
  reports the exit code of a client job (101 to 104) to the server as it is.
  Before, a site that read one of these codes from the exit status of the
  process handled it like exit code 1: the server was told 104 when the
  client job had not checked in yet and 101 otherwise. The server acts on
  the reported code as before, so the final status of such a job can differ.
  A client job that exits with the unsafe component code (102) or the
  configuration error code (103) is not started again by the client job
  restart, which is new in 2.10.
- The client setting ``heart_beat_interval`` is used as given, with a minimum
  of 1 second. Before, the client waited ``2 * int(interval / 2)`` seconds:
  3 acted as 2, and a value below 2 sent heartbeats without a pause. A client
  shutdown ends the wait at once, also the 5 second wait after a failed
  heartbeat. The ``BEFORE_CLIENT_HEARTBEAT`` and ``AFTER_CLIENT_HEARTBEAT``
  events follow the same interval. Check sites that set an odd value or a
  value below 2.
- A client sends its ``site_config`` with every heartbeat, not only when it
  registers. The server reads it only when a heartbeat re-activates a client
  that it has no session for, for example after a server restart, so that
  client keeps its ``site_config``. See :ref:`site_config`.
- The server rejects a heartbeat whose token is registered to another client
  name: the reply is a communication error and no session is refreshed. A
  heartbeat with a token that a newer registration of the same client
  replaced no longer updates the client list of the admin server. Both
  replies still name the jobs that the client must stop, and the client
  stops them, as before.
- The server looks for clients whose heartbeat timed out every 5 seconds, for
  the first time 5 seconds after it starts (was: right after the start).
- ``task_execution.poll_interval`` in the ``local/resources.json`` of a site
  defaults to 0.5 seconds (was 0.05). With the default, the abort signal, the
  worker status, a Slurm completion record and an overrun of
  ``result_wait_timeout`` or ``finalization_timeout`` are noticed up to 0.5
  seconds later than before, and a Kubernetes task settles about 1 second
  later. A value that the site sets is used as given: set ``poll_interval``
  to get a shorter delay.
- A client that owns Kubernetes task worker Pods answers the admin
  ``shutdown`` and ``restart`` commands only after it asked for the deletion
  of the Pods and waited for them, for up to the ``cleanup_timeout`` of the
  task launcher (60 seconds by default; was: at once). A Slurm task site
  waits for the ``task_shutdown_timeout`` of ``ClientSlurmJobLauncher`` when
  its client jobs run in Slurm, for ``task_execution.finalization_timeout``
  when they run as processes or Docker containers, and for the larger of
  the two when it ran both. The admin command can time out before the
  client answers.
- A client job no longer removes the ``shutdown.fl`` and ``restart.fl`` files
  from the workspace of its site when it starts. A stop or restart that is
  requested through these files right before a job starts is no longer lost.

Job submission, admin commands, FLARE API and CLI
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- Server-owned job meta keys are no longer accepted from submitted jobs. The
  server removes them from the ``meta.json`` of a submitted job and logs
  their names. The keys are ``job_id``, ``status``, ``study``,
  ``submitter_name``, ``submitter_org``, ``submitter_role``, ``submit_time``,
  ``submit_time_iso``, ``submit_token``, ``start_time``, ``duration``,
  ``data_storage_format``, ``content_location``, ``result_location``,
  ``approvals``, ``job_deploy_detail``, ``job_clients``, ``schedule_count``,
  ``last_schedule_time``, ``schedule_history``, ``cloned_from`` and
  ``job_outputs_stored``, and any other ``JobMetaKey`` member that is not in
  ``nvflare.apis.job_def.SUBMITTED_JOB_META_KEYS``. Leave them out of
  ``meta.json``. A job definition can set ``name``, ``deploy_map``,
  ``min_clients``, ``mandatory_clients``, ``resource_spec``,
  ``cj_resource_spec``, ``launcher_spec``, ``scope``, ``custom_props``,
  ``stats_pool_config`` and ``edge_method``. Keys that are not ``JobMetaKey``
  members belong to the application and are kept as submitted.
- The server generates the id of every submitted job; a ``job_id`` in
  ``meta.json`` is not used. ``min_clients`` is stored as an integer.
- ``clone_job`` handles a clone as a new submission of the stored job
  definition by the cloning user. The server validates the definition again
  and builds the meta of the clone from it, so the clone has the keys of a
  submitted job, among them ``scope``, ``launcher_spec``,
  ``stats_pool_config``, ``edge_method`` and application keys, and the
  ``custom_props`` of the cloning session. It no longer copies
  ``content_location``, ``result_location`` and ``approvals`` from its
  source. A clone can now be refused: with meta status ``invalid_job_def``
  when the validation, the study enrollment check or a ``SUBMIT_JOB`` handler
  rejects it, and with ``internal_error`` when the stored definition cannot
  be read. For a rejected definition ``Session.clone_job`` raises
  ``InvalidJobDefinition`` and ``nvflare job clone`` reports ``JOB_INVALID``
  with exit code 1.
- ``clone_job`` fires ``EventType.SUBMIT_JOB``, as ``submit_job`` does. A
  component that handles the event, for example to block or to count
  submitted jobs, now also sees clones.
- ``delete_job`` decides on the status that the job has when it is deleted,
  not on the status it had when the command was authorized. A job that became
  ``DISPATCHED`` or ``RUNNING`` in between is kept, with the reply
  ``job_running``. A job that was deleted in between is answered
  ``no such job`` with meta status ``invalid_job_id`` (was
  ``internal_error``) and the audit record ``job.delete.rejected`` with
  reason ``missing_job`` (was ``job.delete.error`` with reason
  ``deletion_failed``).
- ``Session.abort_job`` returns a dict instead of the server message. Its
  keys are ``job_id``, ``result`` (a value of
  ``nvflare.fuel.hci.proto.AbortJobResult``), ``job_status``, ``verdict`` and
  ``message``. ``message`` is the string that was returned before; read it
  where the return value was used as text. ``result``, ``job_status`` and
  ``verdict`` are ``None`` when the server reply does not carry them. A reply
  without a meta status counts as success, as for the other commands (was
  ``InternalError``).
- The admin reply meta status ``job_finishing``
  (``MetaStatusValue.JOB_FINISHING``) is a success status like ``ok``: the
  job is already ending and the command did not change its outcome.
  ``Session`` does not raise for it. ``nvflare.fuel.hci.proto`` also gains
  ``MetaKey.ABORT_RESULT``, ``MetaKey.JOB_STATUS``, ``MetaKey.JOB_VERDICT``
  and ``AbortJobResult`` for the ``abort_job`` reply. An admin client that
  checks the meta status itself must treat ``job_finishing`` as success.
- ``SessionManager.abort_job``, and with it ``Run.abort()`` of a recipe in the
  POC and production environments, prints only the message of the server. It
  no longer announces every abort as successful.

Workflows and controllers
^^^^^^^^^^^^^^^^^^^^^^^^^

- A client that asks for a task while it holds an assignment that it has not
  answered gets that assignment again. It is not offered a later task until
  it answers or the earlier task ends (was: a later task could replace the
  unanswered assignment). ``before_task_sent_cb`` and ``after_task_sent_cb``
  run again for the assignment that is sent again, not for a new assignment
  of the later task.
- A task keeps its first completion status. ``cancel_task`` and
  ``cancel_all_tasks`` do not change a status that is set. An exception that
  ``before_task_sent_cb``, ``after_task_sent_cb`` or ``result_received_cb``
  raises for a task that already has a completion status, for example
  because the callback cancelled its own task, is logged only: the status
  stays and ``task.exception`` is not set (was: ``ERROR`` with the
  exception). An exception from ``task_done_cb`` still ends the task with
  ``ERROR``.
- ``broadcast_and_wait``, ``send_and_wait`` and ``relay_and_wait`` return
  after ``task_done_cb`` has returned (was: as soon as the task had a
  completion status, also while the callback was still running). An abort
  signal still ends the wait at once. ``Task.task_done_cb`` is no longer
  replaced by a wrapper during the call. Do not call one of these methods
  from a task callback: only an abort can end that wait.
- ``broadcast_and_wait``, ``send_and_wait`` and ``relay_and_wait`` that are
  called after the workflow was finalized (``finalize_run``) return at once,
  and the task has no completion status (was: they waited for the abort
  signal). Check ``task.completion_status`` for ``None``.
- An any-order relay (``SendOrder.ANY``) ends ``OK`` when it has one result
  for each occurrence of a target in its target list. Before, a target whose
  result arrived after ``task_result_timeout`` had to take and answer a
  second assignment.
- A task ends ``CLIENT_DEAD`` when every client that it is waiting for is
  lost. The task manager names these clients in the new method
  ``TaskManager.get_blocking_clients(task)``; the default is the targets
  that have not returned a result. A ``send`` or relay that waits for the
  result of a lost client ends ``CLIENT_DEAD`` unless another target can
  take the task over (was: it kept standing while any target without a
  result was alive). A ``send`` or sequential relay whose remaining eligible
  targets are all lost ends ``CLIENT_DEAD``, also while a target that can no
  longer get the task is alive; with ``task_assignment_timeout`` this comes
  before the ``TIMEOUT`` of the relay (was: ``TIMEOUT``, or no end).
  ``broadcast_forever`` no longer ends when one target that never answered
  is lost; it ends ``CLIENT_DEAD`` when all its targets are lost.
- A task that the task monitor of a workflow cannot evaluate ends ``ERROR``.
  The first such failure is a system panic: ``FATAL_SYSTEM_ERROR`` is fired
  and the job ends ``FINISHED:EXECUTION_EXCEPTION``. The monitor keeps
  running and keeps retiring tasks, also after a deployment policy
  violation, where it used to stop. ``check_tasks()`` handles all tasks
  before it raises the first failure. ``finalize_run`` stops the monitor and
  waits for it for up to 5 seconds, also when its cleanup raises, and can be
  called more than once.
- ``ABOUT_TO_END_RUN`` and ``END_RUN`` are also fired in the server job when
  the run fails after ``START_RUN`` was fired, for example while the run
  starts (was: components saw ``START_RUN`` and nothing else).
- A server run that is stopped before it starts fires no ``START_RUN``,
  ``ABOUT_TO_END_RUN`` or ``END_RUN``. The clients are still told to end the
  run.
- After a system panic in a ``START_RUN`` handler of the server job no
  workflow is started, so ``START_WORKFLOW`` and ``END_WORKFLOW`` are not
  fired.
- For a server run that failed, the sticky ``FLContextKey.FATAL_SYSTEM_ERROR``
  is set before ``ABOUT_TO_END_RUN`` and ``END_RUN`` are fired, also when the
  run failed outside a workflow.
- The communicator of a workflow is finalized (``finalize_run``) also when
  ``stop_controller`` of the workflow raises.
- ``ReliableMessage.shutdown()`` can be called before
  ``ReliableMessage.enable()`` (was ``AttributeError``).
- ``nvflare.apis.signal.Signal`` gains ``wait(timeout=None)``. It blocks
  until the signal or one of its parents is triggered, or until the timeout
  expires, and returns whether the signal is triggered. Use it on a plain
  ``Signal`` only: a subclass that derives ``triggered`` from other state is
  checked again only when some signal is triggered or the timeout expires.

Executors, filters and widgets
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- An ``UnsafeJobError`` from a task data filter no longer makes the client
  job end its own run. The client job submits an ``UNSAFE_JOB`` result for
  the task, as it does for an executor and for a task result filter, and the
  server ends the job.
- A task result that the client job cannot send, for example because it
  cannot be serialized, is replaced by an ``EXECUTION_EXCEPTION`` result for
  that task, and the client job goes on (was: the client job ended and the
  server got no result). ``FLContextKey.TASK_RESULT`` then holds the
  replacement, and the task audit log has ``task.publication.error`` for the
  original result and a second ``task.result.prepared``.
- A stop that arrives while a client job syncs with the server job ends the
  client job without run events (``START_RUN`` and ``END_RUN`` are not
  fired) and without the "cannot sync" error. Before, the sync ran to its
  end and the run events were fired. The sync sends its first request at
  once (was: after 0.5 seconds), and an idle client job stops as soon as it
  is told to (was: after the task fetch interval).
- In the simulator, a client whose run was not started ends without a task
  fetch and without ``ABOUT_TO_END_RUN`` and ``END_RUN``.
- A job process answers a federation event with ``SERVICE_UNAVAILABLE`` once
  its run abort signal is set, and after it handled ``END_RUN``. A client job
  also sets the signal at a normal end of its run. The events that are still
  queued are dropped, and the end of the run does not wait for them. Before,
  such an event was answered OK and never fired, and the end of the run
  could wait for the queue for up to ``end_run_readiness_timeout`` (5
  seconds).
- The client parent process fires the federation events that it receives to
  its components (was: they were answered OK and never fired).

Job launchers, job handles and task launchers
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- ``JobHandleSpec.poll()`` now documents its return values:
  ``JobReturnCode.UNKNOWN`` while the run has not ended, then ``SUCCESS``,
  ``ABORTED``, one of the ``ProcessExitCode`` values 101 to 104
  (``EXCEPTION``, ``UNSAFE_COMPONENT``, ``CONFIG_ERROR``,
  ``INFRASTRUCTURE_ERROR``), or ``EXECUTION_ERROR`` for any other end. A
  handle that reads a raw exit status maps it with the new
  ``nvflare.apis.job_launcher_spec.normalize_exit_code()``, which keeps the
  codes in ``PASS_THROUGH_CODES`` (0, 1, 9 and 101 to 104).
  ``JobLauncherSpec.launch_job()`` now documents that a launcher that blocks
  gives its handle to ``publish_job_handle()`` before it blocks, and that
  the returned handle can already be terminal. Check a custom launcher and
  its handle against both.
- ``ProcessHandle`` and ``DockerJobHandle`` return the exit codes 101 to 104
  of a job process as they are (was ``JobReturnCode.EXECUTION_ERROR``, 1).
  Code that compares their ``poll()`` value with 1 must handle these codes
  too.
- ``ProcessJobLauncher`` starts a client job with the environment that the
  client had when it accepted the job, not with its environment at launch
  time. A custom launcher that copies ``os.environ`` for the job process
  should copy ``get_job_parent_environment(fl_ctx)``
  (``nvflare.private.fed.client.task_runtime``) instead, without changing
  the returned mapping.
- ``nvflare.apis.task_launcher_spec`` gains ``TaskLaunchRejected``.
  ``TaskLauncherSpec.launch_task`` raises it when the launch was refused and
  no execution was acquired; there is no handle and nothing to cancel. The
  attempt is settled as never started, the task fails with the reason of the
  refusal and the next task can run. Any other exception still leaves the
  outcome unknown. A custom task launcher should raise ``TaskLaunchRejected``
  for a refusal that it is sure of.
- A Kubernetes task worker Pod create that is answered with 413, 415 or 429
  is a rejected launch (was: an unknown outcome).
- A launcher that gives a client job a task owner in the client parent must
  create the owner with ``add_task_job()``
  (``nvflare.private.fed.client.task_runtime``), as ``ClientK8sJobLauncher``
  and ``ClientSlurmJobLauncher`` do. The owner is then released when the
  client shuts down (``SYSTEM_END``), which now also holds for Kubernetes.
  ``add_task_job()`` raises ``RuntimeError`` once that shutdown has begun.
  ``ClientSlurmJobLauncher`` no longer has the ``_task_service`` attribute and
  no longer shuts its task service down itself.

Engines, job stores and schedulers
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- ``JobDefManagerSpec`` (``nvflare.apis.job_def_manager_spec``) gains the
  abstract method
  ``transition_status(jid, expected, new, fl_ctx, extra_meta=None)``. It
  stores the status ``new`` only when the stored status is one of
  ``expected``, as one step for all writers of the job meta, and returns
  whether it did. A custom job definition manager must implement it.
- ``update_meta``, ``refresh_meta`` and ``delete`` of ``JobDefManagerSpec``
  return ``bool``. They return ``False``, instead of raising, for a job that
  is confirmed missing or is being deleted. ``delete`` gains the argument
  ``unless_status``: a job whose stored status is one of these is kept and
  ``False`` is returned. A custom manager must accept the argument and
  return these values.
- The meta keys ``job_id``, ``status``, ``start_time`` and ``duration`` are
  written only when a job is created or cloned and together with a status
  change. ``update_meta`` raises ``ValueError`` for a meta that has one of
  them, and ``refresh_meta`` skips them. Change the status of a job with
  ``transition_status``.
- ``create`` and ``clone`` of ``JobDefManagerSpec``: a job id in the given
  meta must be a valid job id (``nvflare.apis.job_def.is_valid_job_id``: a
  UUID version 4 in lower case), otherwise ``ValueError`` is raised. Without
  one the manager generates the id.
- A custom job scheduler that sets a job status with
  ``job_manager.set_status`` should use ``transition_status`` with the
  expected status ``SUBMITTED``, as ``DefaultJobScheduler`` now does. A job
  that is aborted or deleted during a scheduling pass then keeps its status.
- ``SimpleJobDefManager.set_approval`` and ``set_results_uri`` return
  ``None`` for a job that does not exist (was ``AttributeError`` and
  ``StorageException``).
- ``get_all_jobs``, ``get_jobs_by_status``, ``get_jobs_waiting_for_review``
  and ``get_jobs_to_schedule`` of ``SimpleJobDefManager`` skip a stored job
  that they cannot read instead of raising, and ``get_jobs_to_schedule``
  returns only jobs that are stored under a valid job id.
- ``nvflare.apis.job_def`` gains ``SUBMITTED_JOB_META_KEYS``, the
  ``JobMetaKey`` members that a submitted job definition can set, and
  ``sanitize_submitted_job_meta(meta)``, which removes the other members
  from a meta.

Messages between FLARE processes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

All processes of a federation run the same 2.10 version, so these changes
need no action in an upgrade. They matter for tools and tests that send or
read these messages.

- Client to server, ``heart_beat``: the payload of every heartbeat carries
  the ``site_config`` of the client. A heartbeat whose token is registered
  to another client name is answered with a communication error. The client
  reads the ``abort_jobs`` header of a reply before its return code.
- Client to server, ``report_job_failure``: the ``code`` from a process or
  Docker site is the exit code of the client job when that is 101 to 104.
- Client job to server job, ``get_task``: a request that reaches a server
  job before its runner exists is answered with the ``__try_again__`` task
  and a wait of 1 second (was: an error reply).
- Client job to server job, ``submit_update``: a client job submits an
  ``UNSAFE_JOB`` result when a task data filter raises ``UnsafeJobError``,
  and an ``EXECUTION_EXCEPTION`` result with the task identity headers of
  the result that it replaces when the result of a task cannot be sent.
- Client job to its parent runner, ``__sync_runner__``: the first request is
  sent at once, and an OK reply that arrives when the sync time is used up
  is accepted.
- Federation events between job processes: an event that arrives after the
  run was aborted, or after ``END_RUN`` was handled, is answered
  ``SERVICE_UNAVAILABLE``.
- Task control between a client job and its client parent: a refused request
  is answered with the body ``{"rejected": true, "reason": ...}``, also when
  the request is not authenticated. A reply without that body still leaves
  the outcome unknown. A cancel of an unknown attempt of a job whose task
  admission is closed is answered as settled by every backend (was: an error
  for Kubernetes).

Upgrading from 2.7.2 to 2.8.0
=============================

Python and Removed Legacy Surfaces
----------------------------------

FLARE 2.8.0 targets Python 3.10 through 3.14. Python 3.9 is no longer listed as
a supported development target.

The deprecated FLAdminAPI surface has been removed. Use the FLARE API, Recipe
API, Client API, and ``nvflare`` CLI workflows for new automation.

HA/Overseer code has also been removed from the 2.8 branch.

Client API Subprocess Timeout Validation
----------------------------------------

Subprocess-mode Client API jobs now validate two large-model safety settings at
job initialization:

- ``download_complete_timeout`` must not be ``None``. The subprocess must stay
  alive after ``send_to_peer()`` ACKs so the server can finish downloading
  tensors from the subprocess ``DownloadService``.
- ``max_resends`` must not be ``None`` when using ``ClientAPILauncherExecutor``.
  Unlimited resends can turn one delayed large-model transfer into an unbounded
  series of replacement download transactions.

If your 2.7.x job explicitly set either value to ``None``, update it before
running on 2.8.0. Recipe-based external-process jobs already serialize the
default ``max_resends=3`` in executor args, so the following setting is only
needed when overriding a previous explicit ``None`` or choosing a different
retry budget:

.. code-block:: python

   recipe.add_client_config({
       "download_complete_timeout": 1800,
       "max_resends": 3,  # finite non-negative integer; 0 disables retries
   })

For large tensor or NumPy payloads, also keep the related streaming timeouts
consistent. If you explicitly raise ``tensor_streaming_per_request_timeout`` or
``np_streaming_per_request_timeout``, set ``PEER_READ_TIMEOUT`` and
``download_complete_timeout`` to values at least as large as the configured
streaming per-request timeout, and keep ``tensor_min_download_timeout`` or
``np_min_download_timeout`` at least as large as the same value.

.. code-block:: python

   recipe.add_client_config({
       "tensor_streaming_per_request_timeout": 600,
       "tensor_min_download_timeout": 600,
       "PEER_READ_TIMEOUT": 600,
       "download_complete_timeout": 1800,
       "max_resends": 3,
   })

Late Retry Handling for Finished Download Refs
----------------------------------------------

FLARE 2.8.0 makes finished ``DownloadService`` refs retry-safe for the same
requester. If a client completed a large download but retries because the final
EOF response was delayed, the server returns the same terminal status instead of
``INVALID_REQUEST`` / ``no ref found``. This is an internal reliability fix and
does not require job-code changes, but it is most effective when the subprocess
timeouts above are configured consistently for very large models.

Upcoming Main-Branch Changes
============================

Job Clone Deprecation
---------------------

The ``nvflare job clone`` command, the legacy interactive Admin CLI
``clone_job`` command, and the Python FLARE API ``clone_job()`` method are
deprecated for NVFlare 2.10.0. They remain functional during the compatibility
period, but cloning copies the stored job artifact without running the
client-side signing path. The clone therefore retains the original
``.__nvfl_sig.json`` signatures and embedded ``.__nvfl_submitter.crt``
certificate, including its signer identity and absolute expiration. Cloning
does not renew or replace the original signing certificate.

To retry or retrigger a job, re-export or reuse the original local job folder
and submit it with current credentials so the artifact is signed with the
current submitter certificate:

.. code-block:: shell

   nvflare job submit -j JOB_FOLDER

If you no longer have the original local job folder, the clone command remains
available during the compatibility period. For a finished job, you can download
the job, reuse the job definition automatically extracted from ``job.zip``, and
submit that folder with current credentials. Downloading currently requires the
job to have finished, so this recovery path does not cover every case supported
by cloning.

Job Templates Removed
---------------------

Job templates are removed. The ``job_templates`` directory is no longer part of
the repository or the installed package, and the following are removed with it:

- ``nvflare job create``
- ``nvflare job list-templates`` (alias ``list_templates``)
- ``nvflare job show-variables`` (alias ``show_variables``)
- ``nvflare config -jt/--job_templates_dir``

Impact:

- Scripts that call these commands now fail with an invalid-command or
  invalid-argument error. ``nvflare job submit`` is unchanged.

Define jobs with the Job Recipe API instead. Use ``nvflare recipe list`` and
``nvflare recipe show <recipe>`` to discover recipes, export the job with
``python job.py --export --export-dir <job_folder>``, and submit it with
``nvflare job submit -j <job_folder>``.

HOCON and OmegaConf Config Support Removed
------------------------------------------

FLARE's generic configuration loader reads only JSON (``.json``, with ``.json.default``
as the fallback). HOCON (``.conf``) and OmegaConf (``.yml``/``.yaml``) job and
site configs are no longer recognized, and ``pyhocon`` is no longer a
dependency. The ``CONFIG`` and ``core_opt`` install extras are removed.
Provisioning, Kubernetes, ``local/study_runtime.yaml``, and integration test
scenario YAML files are not affected; they use separate PyYAML readers.
See :ref:`configurations` for the formats used by each configuration type.

Impact:

- Jobs with HOCON or YAML configs, including stored jobs and jobs submitted by
  older clients, are rejected. Rewrite their ``meta``, ``config_fed_server`` and
  ``config_fed_client`` files as JSON, or re-export them with the Job Recipe API.
- Hand-written ``.conf`` or ``.yml`` site configs are ignored. Provisioned site
  configs are already JSON.
- CLI settings move from ``~/.nvflare/config.conf`` to ``~/.nvflare/config.json``.
  The old file is no longer read; the CLI prints a warning while it exists.
  Re-register startup kits with ``nvflare config add <id> <startup-kit-dir>`` and
  ``nvflare config use <id>``, and set the POC workspace with
  ``nvflare poc config --pw <dir>``.
- ``nvflare job submit`` looks only for ``meta.json`` and ``config_fed_*.json``.

Legacy Client API Stack Removal
-------------------------------

The legacy converter, launcher, agent, exchanger, and pipe APIs have been
removed. This includes ``BaseScriptRunner`` and ``ExternalConfigurator`` in
addition to the legacy executor and pipe classes. Migrate client jobs to
:class:`ClientAPIExecutor<nvflare.app_common.executors.client_api_executor.ClientAPIExecutor>`
using ``in_process``, ``external_process``, or ``attach`` mode.

Recipe-level ``pipe_type`` and ``pipe_root_path`` settings are no longer
accepted. Select transport in site ``comm_config.json`` instead; the F3
``FileDriver`` remains available as scheme ``shared-file`` for an attached
trainer. A launched external-process trainer instead requires a clear TCP
listener bound to loopback. For custom model representation logic,
transform parameters explicitly around ``flare.receive()`` and
``flare.send()`` or use helpers in :mod:`nvflare.client.converter_utils`.

FLARE API Compatibility Note
----------------------------

On the current ``main`` branch, :class:`NoConnection<nvflare.fuel.flare_api.api_spec.NoConnection>`
now subclasses Python's built-in ``ConnectionError`` instead of directly subclassing
``Exception``.

Impact:

- Existing code that catches ``ConnectionError`` will now also catch
  ``NoConnection``.
- Existing code that catches ``NoConnection`` continues to work unchanged.

If your application distinguishes FLARE connection failures from broader OS or
network exceptions, review any broad ``except ConnectionError:`` handlers before
upgrading to the next release built from ``main``.

FLARE API Lifecycle Restriction
-------------------------------

On the current ``main`` branch, :meth:`Session.shutdown<nvflare.fuel.flare_api.api_spec.SessionSpec.shutdown>`
and :meth:`Session.restart<nvflare.fuel.flare_api.api_spec.SessionSpec.restart>`
are now restricted to ``TargetType.SERVER`` only.

Impact:

- Existing callers that pass ``TargetType.ALL`` or ``TargetType.CLIENT`` will now fail.
- Server-scoped lifecycle control continues to work unchanged.
- :meth:`Session.shutdown_system<nvflare.fuel.flare_api.api_spec.SessionSpec.shutdown_system>`
  is unchanged and still supports whole-system shutdown.

For whole local PoC lifecycle control, use the PoC start/stop flow instead of
the general system admin API.

FLARE API Abort of a Starting Job
---------------------------------

On the current ``main`` branch, :meth:`Session.abort_job<nvflare.fuel.flare_api.api_spec.SessionSpec.abort_job>`
retries for up to 30 seconds when the server replies that the job is still
starting ("is starting; retry abort."). Previously this reply raised
``InternalError`` immediately.

Impact:

- Callers no longer need their own retry loop around ``abort_job`` for a job
  that was just submitted. This includes the Recipe ``Run.abort()``, the POC and
  production environments, and the ``nvflare job abort`` command.
- A call can now block for up to 30 seconds before raising if the job is still
  starting, for example while another thread holds the same ``Run`` lock.
- All other errors, including authorization failures, are raised immediately and
  are not retried. Existing handlers for them continue to work unchanged.

CLI Startup Kit Resolution Change
---------------------------------

On the current ``main`` branch, server-connected CLI commands use a shared
active startup kit registry in ``~/.nvflare/config.json``.

Impact:

- Use ``nvflare config add <id> <startup-kit-dir>`` and
  ``nvflare config use <id>`` to register and activate a startup kit.
- ``nvflare config -d/--startup_kit_dir`` remains accepted for compatibility
  with 2.7.x scripts, but is deprecated.
- ``NVFLARE_STARTUP_KIT_DIR`` remains an automation override and takes
  precedence over the active registry entry when set.
- Root ``nvflare config`` continues to manage local settings such as the POC
  workspace. Startup kit paths are managed by the ``nvflare config``
  subcommands.

If you use shell profiles or CI settings that export ``NVFLARE_STARTUP_KIT_DIR``,
review them before upgrading because they override the active registry entry.

CLI Config Flag Compatibility
-----------------------------

On the current ``main`` branch, ``nvflare config`` keeps the 2.7.x POC
workspace flag names.

Impact:

- ``-pw`` and ``--poc_workspace_dir`` remain the supported flags for setting
  the POC workspace.
- The interim development-only ``--poc.workspace`` spelling is not part of the
  public compatibility contract.

If you have older scripts that use ``-pw`` or ``--poc_workspace_dir``, they
continue to work.

Client Disable Semantics
------------------------

``nvflare system remove-client`` is not exposed as a supported public CLI
command. The legacy interactive-console ``remove_client`` command is hidden
from normal help and remains a registry cleanup operation only: it releases
the active token so the client can register again. It does not stop the client
process, revoke credentials, or prevent reconnect.

Use the new durable access-control commands when the intent is to keep a client
out of the federation:

- ``nvflare system disable-client <client> --force`` persists a disabled flag
  in the server workspace, removes any active registry entry, and rejects
  later registration or heartbeat from that client.
- ``nvflare system enable-client <client> --force`` clears the disabled flag so
  the client can rejoin on the next registration or heartbeat.

This is operational disablement, not certificate revocation.

Study Name Validation Relaxation
--------------------------------

On the current ``main`` branch, study names now allow underscores in internal
positions, so names such as ``my_study`` are valid.

Impact:

- ``project.yml`` validation now accepts study names with internal underscores.
- Login and study-scoped authorization paths will accept the same names.

If you maintain external validation or naming policy around study identifiers,
update those checks to match the new rule before upgrading.

Site Log Configuration Restriction
----------------------------------

On the current ``main`` branch, :meth:`Session.configure_site_log<nvflare.fuel.flare_api.api_spec.SessionSpec.configure_site_log>`
and the corresponding ``nvflare system log-config`` path now accept only simple
log levels and built-in log modes.

Impact:

- JSON ``dictConfig`` payloads are no longer accepted for site-wide log changes.
- File-path based logging configs are no longer accepted for site-wide log changes.
- Supported values remain the standard log levels plus built-in modes such as
  ``concise``, ``progress``, ``msg_only``, ``full``, ``verbose``, and ``reload``.

If you previously used advanced JSON/file-based configs with
``configure_site_log``, switch to the supported level/mode values before
upgrading to the next release built from ``main``.
For dict-based or file-path logging, use ``configure_job_log`` on a running job instead.

POC Start Defaults and Repeatable Selection
-------------------------------------------

On the current ``main`` branch, the documented default behavior of
``nvflare poc start`` is clarified to reflect the actual runtime behavior:
the default start set is the server plus client services, not every
participant directory under the workspace.

Impact:

- Running ``nvflare poc start`` with no explicit ``-p`` / ``--service`` starts
  the server and clients.
- Admin consoles are not started unless explicitly selected.
- ``-p`` / ``--service`` and ``-ex`` / ``--exclude`` can be repeated for
  ``poc start`` and ``poc stop``. Earlier versions silently kept only the last
  value when an option was repeated.
- ``poc stop -ex <participant>`` now leaves each excluded participant running;
  earlier versions ignored exclusions on the default coordinated shutdown path.

The default-start behavior is a documentation/help clarification. Preserving
repeated participant options is new CLI behavior on ``main``.

Upgrading from 2.7.0/2.7.1 to 2.7.2
======================================

Recipe API Changes
------------------

**initial_model renamed to model**

The ``initial_model`` parameter in all recipes has been renamed to ``model`` for clarity:

.. code-block:: python

    # Before (2.7.0/2.7.1)
    recipe = FedAvgRecipe(
        ...
        initial_model=SimpleNetwork(),
    )

    # After (2.7.2)
    recipe = FedAvgRecipe(
        ...
        model=SimpleNetwork(),
    )

The ``model`` parameter now also accepts dict-based configuration with optional pretrained checkpoint:

.. code-block:: python

    recipe = FedAvgRecipe(
        ...
        model={"path": "my_module.MyModel", "args": {"hidden_size": 256}},
        initial_ckpt="pretrained.pt",
    )

**PTFedAvgEarlyStopping merged into PTFedAvg**

``PTFedAvgEarlyStopping`` has been merged into ``PTFedAvg`` with InTime aggregation support.
A backward-compatible alias is provided, but new code should use ``PTFedAvg``:

.. code-block:: python

    # Before
    from nvflare.app_opt.pt.fedavg_early_stopping import PTFedAvgEarlyStopping
    controller = PTFedAvgEarlyStopping(...)

    # After
    from nvflare.app_opt.pt.fedavg import PTFedAvg
    controller = PTFedAvg(...)

MONAI Integration
------------------

The separate ``nvflare-monai`` wheel package is deprecated. Use the Client API directly
for MONAI integration. See the updated examples in ``examples/advanced/monai/`` and the
`MONAI Migration Guide <https://github.com/NVIDIA/NVFlare/blob/main/integration/monai/MIGRATION.md>`_.

New Features (No Migration Required)
--------------------------------------

The following 2.7.2 features work automatically with no code changes:

- **TensorDownloader**: Transparent memory optimization for PyTorch model weight transfer.
  See :ref:`tensor_downloader`.
- **Server-side memory cleanup**: Automatic garbage collection and heap trimming.
  See :doc:`/programming_guide/memory_management`.

Backward Compatibility
-----------------------

- **Job Config API**: Existing ``FedJob``-based configurations continue to work alongside the new Recipe API.
- **Config-based Jobs**: JSON/YAML configuration-based jobs continue to work as before.
- **Executor/ModelLearner APIs**: Still functional but no longer the recommended pattern. Use Recipe API + Client API for new projects.

For the full list of changes, see the :doc:`What's New in 2.7.2 </release_notes/flare_272>` release notes.

Upgrading from 2.5/2.6 to 2.7
================================

FLARE 2.7.0 introduced several major changes:

- **Job Recipe API**: A higher-level API for creating FL jobs. See :ref:`job_recipe`.
- **Client API** is now the recommended pattern for all new FL jobs.
- **Hierarchical FL**: New relay-based communication hierarchy for large-scale deployments.
  See :ref:`flare_hierarchical_architecture`.
- **Edge & Mobile**: Federated training on mobile devices (iOS/Android) with ExecuTorch.
  See :ref:`mobile_training`.
- **File Streaming**: Pull-based file download for large model transfers.
  See :ref:`file_streaming`.

For migrating from the older FLAdminAPI to the Client API, see :doc:`Migrating to FLARE API </programming_guide/migrating_to_flare_api>`.

For the full list of 2.7.0 changes, see :doc:`/release_notes/flare_270`.
