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
event are kept.

The server no longer sends the ``handle_dead_job`` command to a server job
process, and a server job answers that command with ``INVALID_REQUEST``. A
server job gets the state of the client sites of its job from its parent, with
the replies to its ``get_clients`` and ``heartbeat`` requests (see
:ref:`job_lifecycle_behavior_changes`). ``ServerEngine.notify_dead_job`` and
the command class ``HandleDeadJobCommand``
(``nvflare.private.fed.server.server_commands``) are removed. The hidden admin
command ``dead``, which sent the command for one client and job, is removed as
well.

Constants removed from ``nvflare.apis.fl_constant``:

- ``AdminCommandNames`` loses ``ABORT_TASK`` and ``DELETE_WORKSPACE``.
- ``ServerCommandNames`` loses ``AUX_COMMUNICATE``, ``AUX_SEND``,
  ``HANDLE_DEAD_JOB`` and ``SERVER_STATE``.
- ``ServerCommandKey`` loses ``COMMAND``, ``FL_CONTEXT``, ``TASK_ID``,
  ``AUX_REPLY``, ``COLLECTOR`` and ``TURN_TO_COLD``. It gains ``ROSTER`` and
  ``CLIENT_TOKENS``, two keys of the reply to the ``get_clients`` request of
  a server job.
- ``ReservedTopic`` loses ``ABORT_ASK``.
- The class ``RunProcessKey`` is removed. Its members were the keys of the
  job tables of the server and client parent processes, which are removed as
  well.
- ``FLContextKey`` loses ``SNAPSHOT``.
- ``FLMetaKey`` loses ``PROCESS_RC_FILE``, the name of the return code file
  ``_process_rc.txt``. No FLARE process writes or reads that file (see
  :ref:`job_lifecycle_behavior_changes`).
- ``ConfigVarName`` loses ``DEAD_CLIENT_CHECK_LEAD_TIME``,
  ``STRICT_START_JOB_REPLY_CHECK``, ``CLIENT_OUTCOME_WAIT_TIMEOUT`` and
  ``SYNC_CLIENT_JOBS_REQUIRE_PREVIOUS_REPORT``. The settings
  ``dead_client_check_lead_time``, ``strict_start_job_reply_check``,
  ``client_outcome_wait_timeout`` and
  ``sync_client_jobs_require_previous_report`` are ignored (see
  :ref:`job_lifecycle_behavior_changes`).

The ``delete_workspace`` admin command was disabled: the server never
registered it, so no admin command goes away. Its handler and its entry in
``nvflare.security.security.COMMAND_CATEGORIES`` are removed. An authorization
policy that still names the ``delete_workspace`` right stays valid; no command
checks that right. The ``train.delete_run`` request that a client site handles
is kept.

``RunStatus`` (``nvflare.apis.job_def``) loses ``APPROVED``. No FLARE code
set or read this status.

``Job`` (``nvflare.apis.job_def``) loses the attributes ``run_aborted``,
``dispatcher_id``, ``dispatch_time``, ``submit_time`` and ``run_record``.
The server set ``run_aborted`` on its own copy of a running job that was
told to stop; the reason a run ended is now stored in the job meta under
``JobMetaKey.END_CAUSE``. The other four were always ``None``; the submit
time of a job is in its meta (``JobMetaKey.SUBMIT_TIME``).

``JobMetaKey`` no longer has the member ``RESOURCE_PARTICIPANTS`` of
pre-release 2.10 versions, and the server no longer writes the
``resource_participants`` key to the job meta. The clients that deployed the
app of a job are stored under ``JobMetaKey.JOB_CLIENTS``.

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

``ServerEngineSpec`` also loses the abstract methods
``sync_clients_from_main_process`` and ``update_job_run_status``, and
``ServerEngine`` no longer implements them. They were steps of the server
job process itself, and nothing calls them. A server job now takes its
participants with ``ServerEngine.set_job_participants(reply)`` from the
reply to its ``get_clients`` request, and the job process reports the end
of its run to its parent itself. An engine class that still defines the two
methods keeps working. The spec gains ``get_client_disconnect_time`` (see
:ref:`job_lifecycle_behavior_changes`).

``WFCommSpec`` (``nvflare.apis.wf_comm_spec``) and ``WFCommServer`` lose
``process_dead_client_report`` and ``client_is_active``, and ``ServerRunner``
loses ``handle_dead_job``. The server job keeps the clients that it has lost
in one place for the whole job instead of one list for each workflow. Read
them with ``get_client_disconnect_time``, which a controller, ``WFCommSpec``
and the server engine have.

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

``MainProcessMonitor.run`` (``nvflare.fuel.f3.mpm``) loses the ``run_dir``
argument, which named the folder of the return code file, and gains
``thread_grace_time``. Its parameters are ``main_func``,
``shutdown_grace_time``, ``cleanup_grace_time`` and ``thread_grace_time``
(was: ``main_func``, ``run_dir``, ``shutdown_grace_time`` and
``cleanup_grace_time``), followed by the keyword arguments of the main
function. A second argument that is passed by position is now
``shutdown_grace_time``. A caller that still passes ``run_dir`` by name hands
it to its main function: a main function that takes no such argument fails
with ``TypeError`` and the process ends with ``ProcessExitCode.EXCEPTION``.
Drop the argument.

The controller no longer sets the task props ``___done`` (during
``broadcast_and_wait``, ``send_and_wait`` and ``relay_and_wait``),
``__sent_target_count`` and ``__pending_client`` (any-order relay) and
``__pending_client_task`` (sequential relay, always ``None``). They were
internal bookkeeping.

Internal APIs under ``nvflare.private`` that subclasses or custom components
could reach:

- ``ServerRunner.abort`` loses the ``turn_to_cold`` argument.
- ``JobRunner`` loses ``restore_running_job``, ``update_abnormal_finished_jobs``,
  ``update_unfinished_jobs`` and ``remove_running_job``. ``ServerEngine`` loses
  ``pause_server_jobs``.
- ``ServerAppRunner.start_server_app`` and ``FederatedServer.start_run`` lose
  the ``snapshot`` argument; a caller that passes arguments by position must
  drop it.
- The server process keeps what it knows about a job that it runs in one
  record for each job (``nvflare.private.fed.server.job_record``), which
  ``JobRunner`` owns. The job tables that the record replaces are removed:
  ``ServerEngine.run_processes`` and ``exception_run_processes``, and
  ``JobRunner.running_jobs``. ``ServerEngine`` and
  ``ServerEngineInternalSpec`` lose ``start_app_on_server``,
  ``abort_app_on_server`` and ``get_job_clients``. ``ServerEngine`` also
  loses ``wait_for_complete``, ``remove_exception_process``,
  ``stop_all_jobs`` and the attribute ``lock``. ``JobRunner`` loses ``run``,
  ``stop``, ``stop_run``, ``fail_run``, ``mark_run_aborted``,
  ``stop_all_runs``, ``abort_client_run``, ``is_client_outcome_pending``,
  ``resolve_client_outcome`` and ``get_client_outcome_jobs``, and the
  attributes ``ask_to_stop``, ``client_outcome_wait_timeout`` and ``lock``.
  The module constant ``WORKSPACE_SAVE_RETRY_GRACE_TIME`` of
  ``nvflare.private.fed.server.job_runner`` is removed. Use these
  ``JobRunner`` methods instead: ``start(fl_ctx)`` starts the threads that
  admit, end and close jobs; ``request_stop(job_id, source, reason, fl_ctx)``
  stops one job and ``stop_all(source, reason, fl_ctx)`` every job, where
  ``source`` is a ``StopSource`` of ``job_record``;
  ``jobs_blocking_shutdown()`` names the jobs that a shutdown has to wait
  for; ``is_server_job_reachable(job_id)`` tells whether a command can be
  sent to the server job of a job; ``unpublished_job_ids()`` names the jobs
  that the server works on. The simulator no longer enters its job in a job
  table of the server engine; ``SimulatorServer.job_started(job_id)`` records
  the job whose server app it runs. A simulator client worker that asks
  whether its server job still exists gets the same answer as before: yes
  from that call until ``stop_training``. ``SimulatorServer`` loses
  ``_process_task_request``, ``_submit_update`` and ``_aux_communicate``,
  which nothing called. ``SimulatorClientRunner.__init__`` takes a seventh,
  required argument ``report_failed_client``, which the runner calls with the
  name of a client whose run failed and the reason.
- ``JobRunner._save_workspace``, ``JobRunner._deploy_job`` and
  ``ServerEngine._start_runner_process`` are replaced by the functions
  ``archive_workspace`` (``nvflare.private.fed.server.job_archive``),
  ``deploy_job`` and ``launch_server_job``
  (``nvflare.private.fed.server.job_admission``). An override of one of these
  methods in a subclass is no longer called.
- ``JobExecutor(client, startup)`` becomes ``JobExecutor(client)``: the
  ``startup`` constructor argument and the ``JobExecutor.startup`` attribute
  are removed. ``FederatedClient.multi_gpu`` is no longer set when a job
  starts, and ``BaseClientDeployer.multi_gpu`` is removed. Nothing read
  them. ``AppConstants.MULTI_GPU`` is unchanged.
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
  ``ServerEngine.get_engine_info()`` derives the status and the job list from
  the jobs that the server works on (see
  :ref:`job_lifecycle_behavior_changes`); call it instead of reading the
  attribute. A server job process and the simulator no longer write the
  status either: there it keeps its initial value ``STOPPED`` (was
  ``STARTED`` while the run was going on). Read
  ``FederatedServer.server_runner`` and ``FederatedServer.end_cause`` in
  those processes.
- ``ClientExecutor.abort_task``, ``ClientEngineInternalSpec.abort_task`` and
  ``AdminCommands.register_command`` are removed. A subclass that still defines
  ``abort_task`` keeps working; nothing calls it. ``JobExecutor`` also loses
  ``_get_job_launcher``, which nothing called.
- ``ClientExecutor.abort_app(job_id)`` is replaced by the abstract
  ``stop_job(job_id, reason)``: it records the stop and returns at once, with
  whether a run is registered. A custom ``ClientExecutor`` must implement it.
  ``abort_app`` of ``ClientEngineInternalSpec``, ``ClientEngine`` and
  ``SimulatorParentClientEngine`` becomes ``stop_job(job_id, reason)`` as
  well. ``JobExecutor.get_status`` and the ``JobExecutor.run_processes`` dict
  are removed; use ``check_status(job_id)`` and ``get_run_processes_keys()``.
- ``notify_job_status`` of ``ClientEngineInternalSpec``, ``ClientEngine`` and
  ``JobExecutor`` takes ``(job_id, job_status, launch_id, version, body)`` and
  returns the answer for the client job (was ``(job_id, job_status)``, without
  a return value). ``ClientAppRunner.notify_job_status`` is removed.
- The client job option ``app_runner_timeout`` (``--set``) and the ``time_out``
  argument of ``ClientAppRunner`` are removed. They had no effect.
- ``FederatedClientBase`` loses the attributes ``client_runner`` and
  ``heartbeat_done``; ``Communicator.heartbeat_done`` stays.
- ``nvflare.private.fed.client.client_executor`` loses
  ``REPORTABLE_JOB_FAILURES``.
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
- ``BaseServer`` loses the attribute ``lock``. Nothing in the server takes
  it any more; a subclass that used it creates its own lock.
- ``nvflare.private.fed.server.admin.check_client_replies`` loses the
  ``strict`` argument and always checks the way ``strict=True`` did: it
  returns the names of the sites that did not answer, and raises for a site
  whose reply is missing from the list, has a return code other than OK or
  has a body that starts with the error prefix (was, without ``strict``: an
  empty list, and only an error-prefix body raised).
- The ``BaseServer.shutdown`` flag is replaced by the event
  ``BaseServer._stop_event``. Code that set the flag to stop the server calls
  ``fl_shutdown()`` or ``FederatedServer.close()``.
- ``BaseServer.notify_dead_client`` and ``FederatedServer.notify_dead_client``
  are removed, and ``BaseServer.logout_client`` no longer calls them. A
  session that ends is seen by the jobs of the client through the client
  sweep of the server (see :ref:`job_lifecycle_behavior_changes`). For a
  token that has no session ``logout_client`` does not notify the admin
  server and returns ``None``.
- ``nvflare.private.fed.server.message_send.send_requests`` loses its ``job_id``
  argument.
- ``ServerRunner.__init__`` takes a fourth, required argument ``end_cause``: a
  ``ProcessEndCause`` (``nvflare.private.fed.utils.end_cause``) in which the
  runner records how its run ended. ``FederatedServer`` has one in its
  ``end_cause`` attribute. ``ServerRunner.run`` no longer raises for a run that
  failed, and the ``fl_ctx`` argument of ``ServerRunner.abort`` is optional.
- ``FederatedServer.abort_run``, ``stop_run_engine_cell`` and
  ``_send_parent_heartbeat``, ``ServerEngine.ask_to_stop`` with the attribute
  ``asked_to_stop``, and ``ServerEngineInternalSpec.ask_to_stop`` are removed.
  To stop the run of a server job process call
  ``FederatedServer.stop_run(outcome, reason, detail)``; it can be called from
  any thread, also before the run starts.
- ``nvflare.private.fed.server.server_commands.AbortCommand`` and
  ``ServerCommandAgent.asked_to_stop`` are removed. ``ServerCommandAgent``
  handles the ``abort`` of a server job itself and answers at once (was: the
  string ``Aborted the run``, after waiting up to 30 seconds for the run to
  stop).
- ``ServerAppRunner`` loses ``sync_up_parents_process`` and
  ``update_job_run_status``. ``SimulatorServerAppRunner`` is removed; use
  ``ServerAppRunner``. ``SimulatorServerEngine`` no longer overrides
  ``sync_clients_from_main_process`` and ``update_job_run_status``.
- ``ServerAppRunner.start_server_app`` raises a failure to its caller and no
  longer sets the sticky ``FLContextKey.FATAL_SYSTEM_ERROR``, logs the failure
  or reports it (was: all three, then raised it again). The caller records it
  with ``FederatedServer.stop_run``.
- ``BaseServer.handlers`` is removed, with the ``handlers`` constructor
  argument of ``BaseServer``, ``FederatedServer`` and ``SimulatorServer``. A
  caller that passes ``handlers``, or a later argument by position, must drop
  it.
- ``CPTaskService`` (``nvflare.private.fed.task_worker.task_service``, new
  in 2.10) no longer has the class attribute ``closed_unknown_cancel_ok``
  of pre-release versions. Every task service settles a cancel of an unknown
  attempt of a job whose task admission is closed.
- ``ResourceStatsCoordinator``
  (``nvflare.private.fed.resource_stats.coordinator``, new in 2.10) no
  longer has ``has_job``, ``has_missing_client_reports`` and the
  ``reset_existing`` argument of ``start_job`` of pre-release versions.
  ``start_job`` for a job that is already registered returns when the client
  names and the run folder are the same, and raises otherwise.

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
- ``list_jobs``, ``get_study_resources`` and the job scheduling leave out a
  stored job that was deleted after the listing, whose meta cannot be read, or
  whose store entry name is not a valid job name. Before, such a job ended
  ``list_jobs`` and the job scheduling with an error. A stored job whose
  meta is empty or is not a dict is left out in the same way (was: an empty meta was skipped without a
  warning; a meta that is not a dict ended the listing with an error). The
  server log has one warning for each job that is left out, ``skipping job
  <id>: its meta cannot be read: ...``. Check it when a job is missing from a
  listing.
- ``remove_study`` refuses with ``STUDY_JOBS_UNREADABLE`` (exit code 1 of
  ``nvflare study remove``) while a stored job cannot be read: its meta is
  unreadable, empty or not a dict, or its store entry name is not a valid job
  name. The message gives the number of these jobs and the hint names up to
  five of them. Repair or delete these jobs in the job store, then retry
  (was: a job with an empty meta was ignored and the study was removed; in
  the other cases the listing failed and the command ended with
  ``INTERNAL_ERROR``, exit code 5).
- A job that is stored as ``DISPATCHED`` or ``RUNNING`` when the server
  starts gets its final status: the outcome that the earlier server process
  had stored for it,
  for example ``FINISHED:ABORTED`` for a job that a shutdown stopped, else
  ``FINISHED:ABANDONED`` (was: the job kept its stored status ``DISPATCHED``
  or ``RUNNING``). Jobs that 2.9 left in these states end
  ``FINISHED:ABANDONED`` at the first start after the upgrade. No job event
  is fired for such a job, and its client sites are told to stop their
  client jobs with their next heartbeat. When the outcome was stored and the
  earlier server process had seen the server job process exit, or had
  already archived the workspace of the job, the server completes the
  archive as for any finished job and stores the outcome once that archive
  is done, shortly after the start; until then the job is shown as
  ``DISPATCHED`` or ``RUNNING``. Every other such job gets its final status
  at the start, before the server accepts a connection, and its run folder
  stays in the server workspace. The job credential in it is
  removed only when the earlier server process had seen the server job
  process exit; else it stays until it expires (``job_cert_valid_days``), so
  that a server job process that outlived the earlier server process can
  connect and is told to stop. The server does not remove such a folder
  later. A stored ``DISPATCHED`` or ``RUNNING`` job whose meta names another
  job id than the one it is stored under is left as it is: the server start
  does not look at it, and ``abort_job`` with the id it is stored under
  answers with an error and changes nothing. Only a damaged job store holds
  such a job; repair it in the job store.
- The server process holds a lock on the file ``server.lock`` in the root of
  its workspace until it exits. A second server process on the same
  workspace does not start: ``another server process is using workspace
  <path>`` (was: a second server process started on the same workspace). On
  a file system without file locks the server logs a warning and starts.
- The server also takes its job store when it starts and holds it until its
  process exits. A second server process that uses the same job store does
  not start: ``another server process is using job store <path>`` (was: both
  servers started and worked on the same stored jobs). The job store of a
  provisioned server, ``/tmp/nvflare/jobs-storage``, is one for each host:
  two servers on one host need ``NVFL_JOB_STORE_ROOT`` or their own
  ``uri_root`` of the job manager. With ``FilesystemStorage`` the lock is a
  file next to the job store folder, ``<job store>.lock``. Server processes
  that share the job store as a volume that is mounted at the job store path
  itself, in two containers or on two hosts, are not kept apart: mount the
  parent folder, or make the mount the ``root_dir`` of the job storage with
  the ``uri_root`` of the job manager at the ``uri_root`` of the storage.
  When the job store cannot be locked, the server logs a warning and starts.
- The server does not start when it cannot list the jobs in its job store.
  A job store path that does not exist yet lists as empty (was: the server
  did not list its job store when it started).
- ``SimpleJobDefManager`` no longer creates a folder for its job store path
  when the server starts (was: it created the folder named by its
  ``uri_root`` argument, ``jobs`` by default, on the local file system, and
  the server did not start when the folder could not be created). The job
  storage creates the folders when the first job is stored. With
  ``FilesystemStorage`` the parent folder and the lock file are created at
  the server start. A job store location that cannot be written shows as
  the warning that the job store cannot be locked and as the failure of the
  first job submission.
- A server run that fails outside a workflow, for example while it starts,
  or in which workflow code raises ``SystemExit`` or ``KeyboardInterrupt``,
  ends ``FINISHED:EXECUTION_EXCEPTION`` (was ``FINISHED:COMPLETED``, or the
  job did not end). The simulator returns 2 for such a run.
- A job in which the task monitor of a workflow fails ends
  ``FINISHED:EXECUTION_EXCEPTION`` (was: the job did not end).
- The server decides once how a job ends, by the first of these: a stop
  request (``abort_job``, a shutdown of the server, a failed confidential
  computing validation), a start that failed, the report of the server job
  on how its run ended, and the exit of the server job process without such
  a report. Nothing changes the final status afterwards. The server stores
  the cause in the job meta (``end_cause``) before it tells any process to
  stop.
- A server job process that exits with code 0 without having reported how
  its run ended ends the job ``FINISHED:ABNORMAL`` (was
  ``FINISHED:COMPLETED``). Without a report, exit code 104 gives
  ``FINISHED:ABNORMAL`` and any other code ``FINISHED:EXECUTION_EXCEPTION``,
  also code 9 of a process that the server did not stop (was
  ``FINISHED:ABORTED``). After a report, the exit code does not change the
  final status (was: a non-zero exit code replaced a reported
  ``COMPLETED``). The job meta has the exit code in ``sj_exit``, with a
  ``post_run_error`` when a failure followed a run that had completed.
- The NVFlare version of a server job must have the same ``major.minor`` as
  the version of the server that starts it; versions without a
  ``major.minor`` lead must be equal. The server rejects a server job of
  another version, or one that does not state its version, and the job ends
  ``FINISHED:FAILED_TO_RUN``. Rebuild the job images of a server that runs
  server jobs in containers when the server is upgraded. A stated version
  that is not a string counts as no version; the rejection names at most
  64 characters of a stated version, on one line.
- The server no longer ends a job because a client site reports that its
  client job failed, crashed or could not be started. It marks the site as
  lost for the job and tells the server job, which applies the site policy
  of the job (``min_clients`` and ``mandatory_clients``). A job that can go
  on without the site goes on and gets the final status of its run. A job
  that cannot ends ``FINISHED:EXECUTION_EXCEPTION`` (was: the job ended
  ``FINISHED:EXECUTION_EXCEPTION`` for a reported exit code 101 or 103,
  ``FINISHED:ABNORMAL`` for 104 and ``FINISHED:ABORTED`` for 9, whatever the
  policy). A site that rejects the job as unsafe always ends the job:
  ``FINISHED:FAILED_TO_RUN`` while the job is being started,
  ``FINISHED:EXECUTION_EXCEPTION`` afterwards (was ``FINISHED:ABORTED``).
  Check jobs that relied on one failing client to end the job: set
  ``min_clients`` or ``mandatory_clients`` accordingly.
- A client site that is lost after the server job reported the end of its
  run does not change the final status (was: a job that had completed ended
  ``FINISHED:ABNORMAL`` when a client site was lost before it had reported
  the end of its client job).
- At the start of a job the server applies the site policy of the job to the
  sites that did not start their client job, as it does to the sites that
  did not deploy the app. An error reply to the start request no longer
  fails the job when the job can run without that site (was: any error
  reply ended the job ``FINISHED:FAILED_TO_RUN``). A site that does not
  answer the start request always counts as not started for the policy
  (was: only with ``strict_start_job_reply_check``, and a required site was
  not checked without it). When the job goes on, that site stays a
  participant: it is reported to the server job as suspected until its
  heartbeat lists the job. A site that lost its session after the job was
  scheduled is a failed site like any other (was: the job ended
  ``FINISHED:FAILED_TO_RUN``). A job none of whose client sites started ends
  ``FINISHED:FAILED_TO_RUN`` (was: its server job ran without clients when
  no site answered the start request).
- The text that a site sends when it refuses to deploy or start a job is
  kept as one line of at most 1024 characters: longer text is cut, and line
  breaks and other control characters become spaces. This holds for the
  server log, for ``job_deploy_detail`` in the job meta and for the detail
  of a lost site in the log of the server job (was: the reply body as sent).
  The same holds for the error that a site returns to a resource check and
  for the text that it gives when it does not have enough resources, in the
  server log and in what the job scheduler receives (was: as sent).
- The settings ``strict_start_job_reply_check``,
  ``client_outcome_wait_timeout`` and
  ``sync_client_jobs_require_previous_report`` are ignored. The server logs
  the warning ``'<name>' is obsolete and ignored: <why>`` when one of them
  is set. Remove them. A site that answered the start request of a job with
  OK and whose heartbeat does not list the job is reported to the server
  job as suspected at once (was, with the default ``true`` of
  ``sync_client_jobs_require_previous_report``: only after an earlier
  heartbeat of the site had listed the job).
- The server learns that a client lost its session (the client quit, its
  heartbeat timed out, or ``remove_client`` released its token) through its
  client sweep, which runs every 5 seconds. The client is then suspected in
  each job that it takes part in, and the server job of such a job learns
  it within about 8 seconds (one sweep of 5 seconds and one request of the
  server job to its parent, which it sends every 3 seconds by default). The
  client is lost for a job when its client job stays silent for the
  ``dead_client_grace_period`` of the job, at least 30 seconds (see
  "Workflows and controllers") (was: the server job was told at once for a
  client that quit or timed out, and not at all for ``remove_client``). A client that registers
  again and whose heartbeat lists the job is no longer suspected.
- ``disable_client`` and ``nvflare system disable-client`` also remove the
  client from the jobs that are running: each of these jobs loses the client
  for good at the next client sweep and goes on or ends by its site policy
  (``min_clients`` and ``mandatory_clients``), and the client is told to
  stop its client jobs with the reply to its next heartbeat (was: the jobs
  that were running were not told). Enabling the client again does not
  bring it back into these jobs. The help text and the confirmation prompt
  of ``nvflare system disable-client`` say so.
- A job whose start fails or is stopped leaves nothing behind. The resource
  reservations of its sites are canceled, the client jobs that were started
  and the server job are stopped, and the job credentials are removed. When
  the server job was launched, the server workspace of the job, with the log
  of the server job, is archived as for any finished job; otherwise its run
  folder is removed (was: the run folder stayed in the server workspace).
  A job whose server job process fails or is lost during the start ends
  ``FINISHED:EXECUTION_EXCEPTION`` or ``FINISHED:ABNORMAL`` without having
  been ``RUNNING``.
- When a job ends, the server asks every site that deployed the app and
  never ran a client job, because the deploy or the start failed or the
  start was never sent, to delete its run folder of the job (was: the
  folder stayed on the site).
- ``DISPATCHED`` is stored when the server takes a job from the queue,
  before the app is deployed (was: after the deploy). A job that ends before
  it is ``RUNNING`` goes from ``DISPATCHED`` to any final status, for
  example ``FINISHED:ABORTED`` when it is aborted while it is deployed (was:
  ``FINISHED:FAILED_TO_RUN`` for a failed start; ``abort_job`` wrote
  ``FINISHED:ABORTED``, which the start in progress could overwrite).
- The server stores the final status of a job that failed or was aborted
  without waiting for its client sites, and stops their client jobs at
  once. For a job whose server job reported ``COMPLETED`` it waits for the
  server job process to exit, and for the last report of each client site
  for at most ``client_end_grace`` seconds after the report of the server
  job (was: up to ``client_outcome_wait_timeout``, 900 seconds by default).
  After that time a site that still runs a client job of the job
  is told to stop it with its next heartbeat. A client job that has reported
  the end of its run is then killed no earlier than ``client_job_end_timeout``
  after its own report. Raise ``client_end_grace`` when client jobs need
  longer to end, for example to upload results.
- A server job process that was told to stop is killed when it has not
  exited after ``server_job_stop_timeout`` seconds (was: after 10 seconds,
  and ``terminate()`` of its job handle was always called). A server job
  process that reported the end of its run has ``server_job_end_timeout``
  seconds to exit, for its ``END_RUN`` handlers and its log and result
  upload (was: no limit). ``abort_job`` ends that wait: the process is
  killed at once. A server process that stops itself sends the stop to its
  server jobs and does not wait for them: it calls ``terminate()`` of a job
  handle only when it is still running at that deadline (was: a stopping
  server called ``terminate()`` of every job handle within about 10
  seconds). A server job that a Docker, Kubernetes or Slurm launcher started
  is therefore not removed by the stopping server. It ends its run when it
  gets the stop; one that outlives the server is told to stop when it
  reaches the server that starts next.
- New server settings ``client_end_grace`` (default 60),
  ``server_job_stop_timeout`` (default 30) and ``server_job_end_timeout``
  (default 300), all in seconds (``ConfigVarName.CLIENT_END_GRACE``,
  ``SERVER_JOB_STOP_TIMEOUT`` and ``SERVER_JOB_END_TIMEOUT``). Set them in
  ``fed_server.json`` or in the ``local/resources.json`` of the server, or
  as ``NVFLARE_CLIENT_END_GRACE``, ``NVFLARE_SERVER_JOB_STOP_TIMEOUT`` and
  ``NVFLARE_SERVER_JOB_END_TIMEOUT`` in the environment of the server. A
  value must not be negative; the server does not start otherwise.
- ``check_status server`` shows the server as ``started``, and lists a job,
  from the moment the server takes the job from the queue until its final
  status is stored: also while the job is deployed and started and while its
  workspace is archived (was: while its server job process ran). The app
  name of a job is ``?`` before its server app is deployed and after its
  run folder was archived.
- The server decides for each site which of the jobs in its heartbeat the
  site must stop. A site keeps a job when the server asked it to start the
  job and has not lost it, and the job has no end cause or completed less
  than ``client_end_grace`` seconds ago. A site that failed to start the
  job, that the server has lost for the job, or that reported the end of
  its client job is told to stop what it still runs of the job (was: every
  site kept a job that the server ran or whose client outcomes it waited
  for).
- The server and its job admission log what they do to a job with plain
  loggers (``nvflare.private.fed.server.job_runner.JobRunner``,
  ``nvflare.private.fed.server.job_admission`` and
  ``nvflare.private.fed.server.job_archive``). The server process no longer
  fires ``WARNING_LOG_AVAILABLE``, ``ERROR_LOG_AVAILABLE`` and
  ``EXCEPTION_LOG_AVAILABLE`` for a job that could not be started, a client
  that did not start, a workspace that could not be archived or a final
  status that could not be stored (was: fired, with the logger
  ``nvflare.private.fed.server.job_runner.JobRunner``).
- When a confidential computing validation fails on the server
  (``CCManager``), every job that the server works on gets the stop cause
  ``confidential computing validation failed``, also a job that is being
  deployed or started, and no further job is taken from the queue. The
  server then shuts the system down, also when a client could not be shut
  down. When the shutdown cannot be scheduled, the server process leaves the
  ``shutdown.fl`` marker and exits with code 1 (was: ``sys.exit(1)``, which
  did not end the server when the validation ran on another thread than
  the main thread).
- The server ends a job when a task data filter at a client raises
  ``UnsafeJobError`` on a task that the server job issued (was: that client
  ended its own run and sent no result). For a task that a client job gets
  from another client job, see the entry under "Executors, filters and
  widgets".
- A client site tells the server how the run of its client job ended, as an
  outcome and a reason. It takes them from the report that the client job
  sends to its client parent when its run ends. The exit code of the client
  job counts only when it ended without that report and the site did not
  stop it: 102 is reported as ``unsafe_job``, 103 as ``config_error``, 104
  and 9 as ``infra_lost`` and any other code, also 0, as ``crashed``. Sites
  that run client jobs as processes or Docker containers read the codes 101
  to 104 from the exit status as they are. Before, the site reported the
  exit code; a site that read 101 to 104 from the exit status handled it
  like exit code 1, and for 1 the server was told 104 when the client job
  had not checked in yet and 101 otherwise. A client job that exits with 0
  without having reported the end of its run counts as failed (was: a
  normal end). What the server does about a site whose client job failed
  is in the entry on the site policy above.
- The client job restart (new in 2.10) starts a new client job only for one
  that ended without a report with exit code 1, 101 or 104, or that reported
  a failed start (``boot_failed``) or a lost task execution
  (``task_interrupted``). A client job that reported any other end, also a
  fatal system error, an unsafe job or a job configuration error, is not
  replaced, whatever its exit code.
- New client site setting ``client_job_end_timeout``
  (``ConfigVarName.CLIENT_JOB_END_TIMEOUT``; seconds, default 300; in the
  ``local/resources.json`` or ``fed_client.json`` of the site, or
  ``NVFLARE_CLIENT_JOB_END_TIMEOUT`` in the environment of the client). When
  the server stops a client job that has already reported the end of its
  run, the client kills it no earlier than this long after that report, so
  that its ``END_RUN`` handlers and its log and result upload can finish
  (was: 10 seconds after the stop request). A client job that has checked
  in and has not reported is killed 10 seconds after the stop request, and
  one that has not checked in at once, as before. The value must be finite
  and not negative; the client does not start otherwise.
- A client records a stop that the server requests for a client job, for
  example for ``abort_job``, and answers it at once. The client job is told
  to stop and is killed when its time is over, so the answer no longer means
  that the client job is gone (was: the answer came when the client job had
  ended or had been killed, up to 10 seconds later).
- ``check_status client`` shows a job as ``cleanup pending (age Ns)`` after
  a stop, and as ``observation pending (age Ns)`` otherwise, while the client
  cannot confirm with its job launcher that the client job is gone (new in
  2.10). The site keeps the resources of the job until then. After a stop
  the state is reached ``job_launch_cleanup_timeout`` seconds (default 10)
  after the first ``terminate()`` of the job handle, also when
  ``terminate()`` returns or raises at once without ending the client job.
- The NVFlare version of a client job must have the same ``major.minor`` as
  the version of the client that starts it; versions without a
  ``major.minor`` lead, such as untagged builds, must be equal. A client job
  of another version, or one that does not state its version, is rejected,
  killed and reported to the server as failed (``version_mismatch``).
  Rebuild the job images of sites that run client jobs in containers when
  the client is upgraded. A stated version that is not a string counts as
  no version; the rejection names at most 64 characters of a stated
  version, on one line.
- A client job ends its run when its client parent answers that it does not
  track it: the client was restarted, or it has started a newer client job
  for the job. A client job tells its parent its status again after every
  reconnection. A client job whose parent process is gone, or does not
  track it, has 10 seconds to end. After that it is forced to exit with
  exit code 101, also when its ``END_RUN`` handlers or its result upload
  have not finished (was: no limit).
- ``notify_cp_retry_timeout`` in the job configuration (default 15 seconds)
  also limits how long a client job waits for the connection to its client
  parent before a status notification, and how long it repeats the report of
  the end of its run (was: that report was sent once).
- ``check_engine_frequency`` in ``fed_server.json`` (default 3 seconds) only
  sets how often a server job asks its parent whether the run should go on.
  A server job notices the end of its run at once (was: up to that many
  seconds later). The first request to the parent is sent that many seconds
  after the run starts (was: at once).
- When the server process that started a server job is gone, the workflow
  gets the abort signal and the run has at most 10 seconds for
  ``ABOUT_TO_END_RUN`` and ``END_RUN`` before the process exits (was: the
  workflow got no abort signal and the process ended about 6 to 10 seconds
  later; a loss of the parent before the run started was ignored).
- Simulator: when the server run has ended before the simulator starts the
  clients, for example because it failed as it started, the clients are not
  started and the simulator returns the status of the server run (was: the
  clients were started for a run that had ended, or the simulator reported
  ``Could not start the Server App.`` and returned 2). A simulator run
  returns up to 3 seconds sooner after its server run ended.
- Simulator: a client whose run ends with a failure (a system panic, or a
  job that it rejects as unsafe) is reported to the server run. An unsafe
  rejection ends the run with return code 2, also when the workflow would
  go on without that client. Tasks that wait for a failed client complete
  without it, and the server run answers a later task request of that
  client with the ``__end_run__`` task and refuses its results (was: the
  server run was not told and could wait forever). The simulator does not
  apply ``min_clients`` or ``mandatory_clients`` to a client that is lost
  during the run: the run fails only for an unsafe rejection, when every
  client is lost, or when the workflow fails.
- The return code of a simulator run whose process was forced to exit is
  the exit code of that process (was: the content of the return code file
  when there was one).
- A job process no longer calls ``stop()`` on its runner when it shuts down
  normally. A client job that ends normally no longer logs
  ``Client is stopping ...`` after its run. When the client parent stops a
  client job, the job log shows the reason of the stop (was:
  ``Received command to abort job``).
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
- ``abort_job`` is answered in every phase of a job, and the answer says
  what was done. The reply meta has ``abort_result``, ``job_status`` (the
  stored status) and ``job_verdict`` (the status that the job has or will
  get), besides ``job_id``:

  - A queued job: ``abort_result`` ``aborted``, message ``Job <id> was
    aborted before it started.`` (was ``Aborted the job <id> before running
    it.``). No job event is fired.
  - A job that is deployed, started or running: ``abort_requested``, message
    ``Abort of job <id> has been requested.`` (was ``Abort signal has been
    sent to the server app.`` for a running job; a job that was being
    deployed or started was set to ``FINISHED:ABORTED`` at once, and what
    was already deployed or started stayed). The stop is stored with the
    job when the command returns; the
    command does not wait for a process. A job that is aborted before it is
    ``RUNNING`` is undone as described under "Operators and site
    configuration".
  - A job that is already ending: meta status and ``abort_result``
    ``job_finishing``. Its outcome is unchanged, also when its server job
    had reported ``COMPLETED`` (was: the job ended ``FINISHED:ABORTED``). A
    server job process that still runs is stopped at once, so server-side
    results that it had not uploaded yet may be missing.
  - A finished job: ``already_finished``, message ``Job <id> already
    finished with status <status>.`` (was ``Job for <id> is already
    completed.``).
  - A job that was deleted after the command was authorized: ``no such
    job`` with meta status ``invalid_job_id``.
  - A job that was stored as ``DISPATCHED`` or ``RUNNING`` when the server
    started gets its final status at that start or, when the server completes
    its archive, once that archive is done (see "Operators and site
    configuration"): ``already_finished``, or ``job_finishing`` until then
    (was: a ``DISPATCHED`` job was set to
    ``FINISHED:ABORTED``; ``internal_error`` for a ``RUNNING`` job).

  The audit record of an abort of a job that is already ending is
  ``job.abort.finishing``, and of an abort of a deleted job
  ``job.abort.rejected`` with reason ``missing_job``.
- ``shutdown`` and ``restart`` are refused with ``job_running`` also while a
  job is being deployed or started (was: such a job did not count, and the
  server stopped with the job left ``DISPATCHED`` or ``RUNNING``). A job
  that ended by itself and is still being closed counts until its final
  status is stored. A job that was stopped by request, for example with
  ``abort_job``, does not count; ``restart`` now follows this rule too
  (was: any job that the server still worked on). The ``info`` of the
  refusal names all jobs that count, separated by ``, `` (was: the first job
  id for ``shutdown``, the message for ``restart``).
- When the server stops, it stores the stop cause ``server shutdown``
  (``FINISHED:ABORTED``) with every job that has no end cause, also with a
  queued job that it took from the queue after the command was accepted,
  and takes no further job from the queue.
- The text of ``JobNotDone`` for a refused ``Session.shutdown`` or
  ``Session.restart`` is ``jobs still running: <job ids>`` (was: ``job <id>
  is still running`` for ``shutdown``; ``job There are still jobs running.
  Please let them finish or abort_job before restart. is still running`` for
  ``restart``). ``Session.delete_job`` and the other calls that the
  server refuses with ``job_running`` raise ``JobNotDone`` with the same
  text.
- ``Session.shutdown_system`` returns once the server accepted the
  shutdown. It no longer checks the server status afterwards (was: it
  raised ``JobNotDone("there are still running jobs")`` unless that status
  was ``stopped``). A refusal raises ``JobNotDone`` with the job ids.
- ``nvflare system shutdown`` and ``nvflare system restart`` report a
  refusal for unfinished jobs with the error code ``JOBS_RUNNING`` and exit
  code 1; the message names the jobs (was: ``CONNECTION_FAILED``, exit code
  2). ``nvflare poc stop``, ``nvflare poc prepare --force`` and ``nvflare
  poc clean --force`` report it in the same way and keep the POC workspace
  (was: ``INTERNAL_ERROR``, exit code 5).
- ``nvflare.tool.api_utils.shutdown_system_by_session``, which ``nvflare poc
  stop`` uses, also aborts jobs that are being started (``DISPATCHED``).
  When the server refuses the shutdown for a job that it just took from the
  queue, the helper lists and aborts the new jobs and sends the shutdown
  again, up to three times in all, before it raises ``JobNotDone`` (was: it
  raised at the first refusal). ``get_running_job_ids`` of that module is
  renamed ``get_active_job_ids``.
- ``configure_job_log`` is refused with ``job_not_running`` for a job that
  is still stored as ``RUNNING`` and whose server job process has ended
  (was: the command was sent and had no effect).
  ``Session.configure_job_log`` then raises ``JobNotRunning``, and
  ``nvflare job log-config`` reports ``JOB_NOT_RUNNING`` with exit code 1.
  ``show_stats``, ``show_errors``, ``reset_errors`` and ``app_command``
  answer for such a job as before.
- ``Session.abort_job`` returns a dict instead of the server message. Its
  keys are ``job_id``, ``result`` (a value of
  ``nvflare.fuel.hci.proto.AbortJobResult``), ``job_status``, ``verdict``,
  ``message`` and ``resent``. ``message`` is the string that was returned
  before; read it where the return value was used as text. ``result``,
  ``job_status`` and ``verdict`` are ``None`` when the server reply does not
  carry them. ``resent`` is ``True`` when the request was sent again because
  the reply to the first one was lost. A reply without a meta status counts
  as success, as for the other commands (was ``InternalError``).
- ``nvflare job abort`` prints ``job_id`` (as the server resolved it),
  ``result``, ``status`` (the stored job status) and ``verdict`` (was:
  ``job_id`` and the constant ``status`` ``ABORTED``). For a job that had
  already finished it reports ``JOB_NOT_RUNNING`` with the job status and
  exits with code 1 (was: ``ABORTED``, exit code 0). It exits with code 0
  when a request that was sent again finds the job ``FINISHED:ABORTED``.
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
  because the callback canceled its own task, is logged only: the status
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
- ``dead_client_check_lead_time`` in the job configuration is ignored. A
  task whose remaining clients are all lost ends ``CLIENT_DEAD`` at the next
  check of the task monitor (was: not before the task was 30 seconds old).
- The server job keeps the clients that it has lost in one place for the
  whole job, not for each workflow. A client that was lost during one
  workflow is still lost in the next, and ``get_client_disconnect_time``
  gives the same answer in every workflow. ``CLIENT_DISCONNECTED`` and
  ``CLIENT_RECONNECTED`` are fired once for each such change of a client in
  the job, also while no workflow is running. Neither event, nor the
  ``FATAL_SYSTEM_ERROR`` of a site policy violation, is fired before
  ``START_RUN``: a client that was lost before the run started is announced
  once the components have handled ``START_RUN``. A run that is stopped
  before it starts fires none of them.
- ``FLContextKey.DISCONNECTED_CLIENT_NAME`` and ``RECONNECTED_CLIENT_NAME``
  are set only in the context of their ``CLIENT_DISCONNECTED`` or
  ``CLIENT_RECONNECTED`` event (were sticky): read them in the event
  handler. Both events are fired on a thread of the server job with a new
  context, so ``CLIENT_RECONNECTED`` has no peer context (was: the context
  of the client request that revived the client).
- When a job loses clients that its site policy needs (``min_clients``,
  ``mandatory_clients``, or every client), the ``FATAL_SYSTEM_ERROR`` event
  text names the violation: ``Aborting job due to deployment policy
  violation: <violation>`` (was: the same text without the violation). The
  event is fired before the ``CLIENT_DISCONNECTED`` of the loss that caused
  it (was: after it). The stop of the run is recorded before either event
  is fired, so a handler can see them while the run is ending.
- ``dead_client_grace_period`` in the job configuration acts as at least 30
  seconds for a client that the server suspects to be lost. This includes
  the 0 that ``fail_fast=True`` of the job API sets (was: the value was
  used as given; with 0 the client was lost at the next check). A client
  whose site reported that its client job ended is lost at once, without
  that period.
- A request from the job process of a suspected client postpones the loss
  of that client by ``dead_client_grace_period``; the suspicion stays until
  the server withdraws it (was: the request took the client off the watch
  list). Every authenticated request counts, also any aux message (was:
  task requests, results, the runner sync, the job heartbeat and the task
  check).
- The server job logs these changes with a plain logger. The
  ``WARNING_LOG_AVAILABLE`` and ``ERROR_LOG_AVAILABLE`` events are no longer
  fired for a dead-client report and for the lines ``All clients are dead``,
  ``Alive clients N < required min`` and ``Required client(s) dead``, so
  ``show_errors`` does not list them. The violation is in the
  ``FATAL_SYSTEM_ERROR`` event text and in the error that the server runner
  logs for that event. The server job logs a loss that its parent states as
  ``site <name> is lost (<reason>)``, followed by ``: <detail>`` when the
  site gave one.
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
  run. When the stop came before the server job got its participants, the
  server job sends nothing to the clients; the server parent process stops
  the client jobs.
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
  job end its own run for a task issued by the server job. The client job
  submits an ``UNSAFE_JOB`` result for the task, as it does for an executor
  and for a task result filter, and the server ends the job.
- On a task that the server job did not issue (a task that another client
  job sends directly, or one that is pulled from a parent client job), an
  ``UnsafeJobError`` from a task data filter, an executor or a task result
  filter ends the run of the client job once the task is answered
  ``UNSAFE_JOB``. ``ABORT_TASK`` is fired with ``RUN_ABORT_REQUESTED`` true,
  the site reports the end with the reason ``unsafe_job`` and the server
  ends the job (was: only a task data filter ended the run, and the server
  was not told; after an executor or a task result filter the run went on).
  A simulated site sends no such report: the simulator tells the server run
  itself (see the simulator entry under "Operators and site
  configuration"). A later direct task to a site that has rejected the job
  is refused and ends its run as well.
- A failure that escapes the task loop of a client job, also ``SystemExit``
  or ``KeyboardInterrupt`` raised by executor code, ends the run as a
  failure of the site. The client job reports it, runs its end sequence and
  exits through its normal path, and it is not started again (was: the
  client job ended without the site being reported as failed, and an exit
  request ended the process without its normal cleanup).
- A system panic in a client job (``system_panic()``, which fires
  ``FATAL_SYSTEM_ERROR``) ends the run as a failure of the site. The client
  job reports it to its client parent, and the site tells the server at once
  that the run failed, with the reason ``fatal_system_error`` (was: the
  client job ended its own run and the site reported a normal end). The
  process still exits with code 0, and the client job is not started again.
  The final status of such a job can differ. Check components that call
  ``system_panic()`` on a client.
- ``sys.exit()`` or ``KeyboardInterrupt`` raised while a client job starts,
  for example in a component constructor, ends the process with exit code
  101 after the normal process cleanup (was: the process left with the code
  given to ``sys.exit``, without that cleanup).
- A client job reports the end of its run to its client parent before its
  ``ABORT_TASK``, ``ABOUT_TO_END_RUN`` and ``END_RUN`` handlers run, and the
  site tells the server about a failed run while the client job process
  still exists. The server can act on the failure while these handlers run;
  they have ``client_job_end_timeout`` to finish.
- On a client site, ``AFTER_JOB_LAUNCH`` is fired on the thread that
  monitors the run of the job (was: on the thread that handled the start
  request). ``JOB_COMPLETED`` is now also fired, without an
  ``AFTER_JOB_LAUNCH`` before it, for a job whose first launch failed after
  the start request was answered. ``JOB_COMPLETED`` follows the report of
  the outcome to the server, which is repeated when the server cannot be
  reached, so it can come up to about 20 seconds later.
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
  fetch and without ``ABOUT_TO_END_RUN`` and ``END_RUN``. What the simulator
  does with a client whose run failed is in the simulator entry under
  "Operators and site configuration".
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
  is a rejected launch (was: an unknown outcome). So is a Slurm task launch
  that is refused before anything was sent: an invalid request, a launcher
  that is shutting down or a closed task proxy.
- A launcher that gives a client job a task owner in the client parent must
  create the owner with ``add_task_job()``
  (``nvflare.private.fed.client.task_runtime``), as ``ClientK8sJobLauncher``
  and ``ClientSlurmJobLauncher`` do. The owner is then released when the
  client shuts down (``SYSTEM_END``), which now also holds for Kubernetes.
  ``add_task_job()`` raises ``RuntimeError`` once that shutdown has begun.
  ``ClientSlurmJobLauncher`` no longer has the ``_task_service`` attribute and
  no longer shuts its task service down itself.
- A client site calls ``launch_job()`` of a job launcher on the thread that
  monitors the run of the job, for the first launch and for every
  replacement (was: on the thread that handled the start request). The
  start request is answered when the launcher has published or returned a
  job handle, or after 10 seconds without one. An error that
  ``launch_job()`` raises before a handle exists still fails the start
  request while the request waits; later it is reported to the server as
  the outcome of the client job (``launch_failed``). A launcher that waits
  for its runtime gives the handle to ``publish_job_handle()`` before it
  waits.
- When ``launch_job()`` of a job launcher raises on a client site, or
  returns no handle, before a job handle was published, the error reply to
  the start request reads ``NVFLARE_ERROR: Start job execution exception:
  RuntimeError: job <job id>: launch failed: <ErrorType>: <text>.`` (was:
  ``... exception: <ErrorType>: <text>.``). With secure logging
  (``NVFLARE_SECURE_LOGGING``) the reply names ``RuntimeError`` instead of
  the exception class of the launcher.
- A client site can call ``terminate()`` of a job handle more than once: it
  repeats the call after the ``poll_interval`` of the handle (10 seconds
  when the handle has none, or when it is not a positive finite number)
  while the runtime has not ended. Make ``terminate()`` safe to repeat. The
  private handle hook ``_terminate_for_heartbeat_cleanup`` is no longer
  called; ``terminate()``
  is the only way a site ends a client job. A Slurm client job that the
  site stops because the server no longer runs its job therefore ends with
  ``JobReturnCode.ABORTED`` (9; was 104).
- A custom job launcher must pass the ``--set`` options of the job command
  (``JobProcessArgs.OPTIONS``) to the client job unchanged. They carry
  ``cj_launch_id``, the id of the launch (new in 2.10). A client job that
  is started without it is not tracked by its client parent and ends its
  run at its first status notification.
- A server job process exits with code 101 when its run failed, and when a
  failure followed a run that had completed (was 0, except for a failure
  while the process started). ``sys.exit()`` or ``KeyboardInterrupt`` raised
  while a server job starts, for example in a component constructor, also
  ends the process with exit code 101 after the normal process cleanup
  (was: the process left with the code given to ``sys.exit``, without that
  cleanup). This also holds before the server object of the process exists,
  for example in a decomposer module of the job or of the site; the job then
  ends ``FINISHED:EXECUTION_EXCEPTION`` (was ``FINISHED:COMPLETED`` for code
  0). The check of the startup content still exits with code 1.
- The server takes the exit code of a server job process from ``poll()`` of
  its job handle, after ``wait()`` returned (was: from the return code file
  in the run folder of the job when there was one). ``poll()`` must return
  ``JobReturnCode.UNKNOWN`` while the run has not ended. The server also
  calls ``poll()`` once when ``launch_job`` returns, before any ``wait()``:
  it must not block. A handle that then reports an ended run, for example
  of a Pod that stayed pending for too long, starts no client job. Unless
  the server job reported ``COMPLETED``, the job ends as for any server job
  that exits during its launch: it is never ``RUNNING`` and fires
  ``JOB_ABORTED`` only (was: the client jobs were started first, and the job
  could become ``RUNNING``).
- A ``poll()`` value of the handle of a server job that is not an integer
  (a ``bool`` is not an integer here) is read as an exit code that is not
  known, and is logged as a warning. When the launch returns, the process
  is then taken for running. After ``wait()`` returned, a job that did not
  report its end ends ``FINISHED:ABNORMAL`` (``server job process was
  lost``), and ``code`` of ``sj_exit`` in the job meta is ``None`` (was: the
  value was compared with the known codes, and any other value of a job
  that had not reported its end gave ``FINISHED:EXECUTION_EXCEPTION``).
  ``JobReturnCode.UNKNOWN`` and ``None`` are read in the same way, without
  a warning.
- A client takes the exit code of a client job process from ``poll()`` of
  its job handle (was: from the return code file when there was one, unless
  ``poll()`` returned 104). No FLARE process, the simulator included, writes
  or reads ``_process_rc.txt``. A component that wrote the file to force an
  exit code must call ``system_panic`` instead.
- The server sets ``FLContextKey.JOB_HANDLE_CALLBACK`` while it launches a
  server job, as a client site does: a launcher that gives its handle to
  ``publish_job_handle()`` before it waits makes the server job known to the
  server while ``launch_job`` still waits. A job launcher that publishes a
  handle must publish one handle for each launch and return that handle from
  ``launch_job``. Otherwise the server fails the launch, as a client site
  does, and calls ``terminate()`` on the handle that was published first.
- The server calls ``terminate()`` of the job handle of a server job at a
  kill deadline (see ``server_job_stop_timeout`` and
  ``server_job_end_timeout`` under "Operators and site configuration"), for
  an ``abort_job`` of a job whose server job has reported the end of its
  run, and once after the exit of a server job process that it stopped by
  request, so that a launcher can release what the launch created (was:
  always 10 seconds after an abort, and not otherwise). It can call
  ``terminate()`` on a handle whose process has already ended. A launcher
  that gave its handle to ``publish_job_handle()`` before it waits can get
  ``terminate()`` on that handle while its ``launch_job`` call still waits,
  when the job was stopped and ``server_job_stop_timeout`` has passed. When
  ``launch_job`` raises after it published a handle, the server calls
  ``terminate()`` on that handle at once; ``wait()`` and ``poll()`` are then
  called on it and the run folder is archived with the job.
- A server job process exits right after its end sequence. It no longer
  stays for up to 6 more seconds (a 3 second loop tick and a 3 second
  shutdown sleep). A custom job launcher must not rely on the process
  outliving its last workflow.
- A client job process exits right after its end sequence (was: after a
  fixed 3 second wait). Non-daemon threads that job components left running
  get 2 seconds to end before a job process is forced to exit (was: forced
  exit at once).
- A job process stops its run when the process that started it exits. A
  custom launcher must keep that process alive for as long as the job
  process, or run the job process in its own pid namespace (parent pid 0,
  as the first process of a container), where the parent is not watched.
  For a server job this now also holds while it boots (was: a parent that
  exited before the run started was not noticed).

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
- ``JobDefManagerSpec.set_status`` is removed; use ``transition_status``
  with the status that the job is expected to have. A job manager that
  implements the spec no longer needs the method. A custom job scheduler
  that sets a job status with ``job_manager.set_status`` must use
  ``transition_status`` with the expected status ``SUBMITTED``, as
  ``DefaultJobScheduler`` now does. A job that is aborted or deleted during
  a scheduling pass then keeps its status.
- The server reads and writes the job store when it starts, before
  ``SYSTEM_BOOTSTRAP`` is fired and before its cell exists. A custom job
  manager or storage must be usable after its constructor.
- ``StorageSpec.list_objects`` must return an empty list for a path that
  does not exist. The server lists its job store when it starts and does
  not start when the listing raises (was: ``FilesystemStorage`` raised
  ``StorageException``; the spec said nothing). ``FilesystemStorage``
  raises ``StorageException`` for a folder that exists and cannot be read
  or listed (was: the ``OSError`` of the listing, for example
  ``PermissionError``). With ``FilesystemStorage``,
  ``StorageStatePersistor.retrieve`` returns an empty ``FLSnapshot`` and
  ``delete`` does nothing for a snapshot folder that does not exist yet
  (was: ``StorageException``).
- ``StorageSpec.lock_path(path)`` and
  ``JobDefManagerSpec.lock_job_store(fl_ctx)`` are new optional methods;
  by default they take no lock and return ``None``. The server calls
  ``lock_job_store`` once when it starts. ``FilesystemStorage`` locks a file
  ``<path>.lock`` next to the path, or the file ``.lock`` in its root folder
  when the path is the root of the storage; ``SimpleJobDefManager`` locks
  its ``uri_root`` in its storage. A lock that another process holds is
  reported with the new exception ``nvflare.apis.storage.StorageLockHeld``.
  A custom storage or job manager that does not implement the methods keeps
  working; nothing then keeps a second server process from the same job
  store.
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
- ``JobMetaKey`` (``nvflare.apis.job_def``) gains ``END_CAUSE``, ``SJ_EXIT``
  and ``ARCHIVE``. The server writes these keys of the job meta:
  ``end_cause`` (``status``, ``reason``, ``source``, ``time``) says how and
  why the job ends, ``sj_exit`` (``code``, ``time``, ``presumed``,
  ``post_run_error``) how the server job process exited, and ``archive``
  (``state``, ``detail``) how far the workspace archive of the job got.
  ``detail`` has the last error when the archive, or the removal of the
  archived run folder, was given up. All three start anew each time the
  server takes the job from the queue. They are not accepted from a
  submitted job.
- ``job_clients``, the clients that deployed the app of a job, is stored in
  the job meta when the app is deployed (was: only sent to the client sites
  with the start request), and a client that does not start the job stays
  in it. ``schedule_count``, ``last_schedule_time`` and ``schedule_history``
  are stored when the server takes the job from the queue (was: after the
  deploy).
- ``job_deploy_detail`` has one line for the server and one for each client
  site of the deploy, among them ``<site>: not registered`` for a site
  that lost its session (was: one line ``invalid_clients: <sites>``). Why a
  job cannot run without the sites that failed is in the ``reason`` of
  ``end_cause`` (was: a last line ``num_ok_sites <n> < required_min_sites
  <m>`` or ``failed to deploy to required client <site>`` in
  ``job_deploy_detail``).
- Job events in the server process. ``JOB_ABORTED`` is now also fired for a
  job that is aborted while it is deployed or started (was: no event). A job
  whose server job process exits without a report, or reports a run that
  failed or was aborted, while the server job is launched or the clients
  are started never becomes ``RUNNING``: it fires ``JOB_ABORTED`` and no
  ``JOB_COMPLETED``, whatever its final status (was: ``JOB_STARTED`` and
  ``JOB_COMPLETED``). A job whose server job reports ``COMPLETED`` in that
  time still becomes ``RUNNING`` and fires ``JOB_STARTED`` and
  ``JOB_COMPLETED``; no client is started for it when the report arrives
  during the launch. ``JOB_STARTED`` is fired after the ``RUNNING`` status
  is stored (was: before). ``JOB_ABORTED`` and ``JOB_COMPLETED`` are fired
  after the final status is stored, on the thread that closes jobs, one job
  after the other
  (was: on the thread that admits jobs for a failed start, else on the
  thread that completes jobs). The events of a job keep their order:
  ``JOB_STARTED``, then ``JOB_ABORTED`` for an aborted job, then
  ``JOB_COMPLETED``. A component that counts running jobs from these
  events, as ``DefaultJobScheduler`` does, needs no change. The server keeps
  closing jobs after ``SYSTEM_END`` until its process exits, so
  ``JOB_ABORTED`` and ``JOB_COMPLETED`` of a job that was stopped before or
  by a shutdown can be fired after ``SYSTEM_END`` (was: no job event after
  it; such a job got no event). A component that handles job events must
  not release at ``SYSTEM_END`` what it needs for them.
- In a server job the ``Client`` objects of ``engine.get_clients()`` are
  built from the client entries of the job (name, FQCN, FQSN, leaf flag and
  site config). They no longer carry the ``org`` property or the last
  connect time of the registration (was: copies of the ``Client`` objects
  of the server). ``ServerEngine.get_participating_clients()`` returns a
  dict by client name in every process, the simulator included (was: by
  session token). In a server job ``FLContextKey.CLIENT_NAME`` of an aux
  request is the participant whose job cell is the origin of the message;
  for any other sender it is the client name header of the request.
- ``ServerEngineSpec`` (``nvflare.apis.server_engine_spec``) gains
  ``get_client_disconnect_time(client_name)``: the time at which a client of
  the running job was lost, ``None`` while it is not lost. The method is not
  abstract and returns ``None`` by default. The ``CLIENT_DEAD`` rule of the
  task monitor and ``get_client_disconnect_time`` of a controller read it,
  so a custom server engine that runs workflows should implement it.

Messages between FLARE processes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

All processes of a federation run the same 2.10 version, so these changes
need no action in an upgrade. They matter for tools and tests that send or
read these messages.

- Client to server, ``heart_beat``: the payload of every heartbeat carries
  the ``site_config`` of the client. A heartbeat whose token is registered
  to another client name is answered with a communication error. The client
  reads the ``abort_jobs`` header of a reply before its return code. An
  ``abort_jobs`` value that is not a list of job ids is ignored with a
  warning (was: the heartbeat was logged as failed and sent again after 5
  seconds). The ``UNAUTHENTICATED`` reply to the heartbeat of a disabled
  client carries the header ``abort_jobs`` with every job id that the client
  listed (was: no such header). The server ignores an entry of the
  ``job_ids`` header that is not a string (was: the heartbeat failed with an
  error when an entry was not hashable).
- Client to server, ``report_job_failure``: the payload carries ``outcome``
  (``completed``, ``aborted`` or ``execution_exception``), ``reason`` (a
  reason code such as ``run_ended``, ``stop_requested``, ``unsafe_job`` or
  ``crashed``; was a text), ``detail`` and ``final``. ``code`` is the exit
  code that the job handle returned for the client job process; it is
  ``None`` in a message that is sent before the process has ended, when no
  process was created, and when the handle returned something that is not
  an integer. The server does not read it. The server takes the message
  from the moment it asked the site to start the job. A failure that is
  final while the client job process still exists is sent at once with
  ``final: false``. The last
  message of a run has ``final: true`` and is sent up to three times when
  the server cannot be reached. A message whose job id is not a string is
  refused with ``INVALID_REQUEST``. The server cuts the job id, the reason
  and the detail of a message to 128, 64 and 1024 characters and replaces
  characters that are not printable by spaces before it logs or keeps them
  (was: logged and kept as sent).
- Server job to its parent, ``heartbeat``: sent as a request (was: without
  a reply), every ``check_engine_frequency`` seconds while the run goes on.
  A ``stop`` in the reply payload tells the server job to stop its run:
  ``stop_requested``, or ``not_tracked`` when the parent does not track the
  job (was: the parent sent an ``abort`` command to such a server job).
  ``detail`` has the text. Only the server job process of the job is
  answered. The request carries the header ``roster_version``, the version
  of the roster that the server job holds. When the parent holds another
  version, the reply payload carries ``roster``: the state of each
  participant (``ok``, ``suspect`` or ``lost``, with a reason and a detail)
  and the site policy of the job. This replaces the ``handle_dead_job``
  command.
- Server job to its parent, ``get_clients``: the request carries the header
  ``nvflare_version``. It is sent once the connection to the parent exists
  and is repeated for up to 30 seconds. A ``stop`` in the reply payload
  means that the run is not started, and an ``INVALID_REQUEST`` reply ends
  the server job: the parent sends it, with the reason as the error, to a
  server job of another version. The parent no longer reads the payload of
  the request. To its server job the parent answers with ``clients`` (a
  list of client entries; was: a dict of ``Client`` objects by session
  token), ``roster`` (as for ``heartbeat``) and ``client_tokens`` (the
  session token of each participant by name: the token of its session, else
  the token it had when the job was deployed to it). An OK reply that has
  neither ``stop`` nor ``clients`` ends the server job as a failed start,
  which it reports to the parent (was: the server job asked again every
  second for up to 30 seconds and then ended with a ``RuntimeError``). To a
  client job, which sends the request when it cannot sync with its server
  job, the parent answers ``clients: {}`` while the
  job has no end cause and ``clients: null`` afterwards (was: while the
  server job process existed).
- Server job to its parent, ``update_run_status``: sent as a request and
  repeated until the parent answers it (was: once, without a reply). The
  payload is the cause that ended the run (``outcome``, ``reason``,
  ``detail``, ``time``) (was: ``execution_error`` only). It is not sent for
  an end that the parent caused itself. The parent reads ``reason`` and
  ``detail`` as one line of at most 1024 characters each (characters that
  are not printable become spaces, a value that is not a string is read as
  empty), so the ``reason`` of ``end_cause`` in the job meta has no line
  break. An ``outcome`` that is not one of the known outcomes gives the
  reason ``invalid outcome '<outcome>' reported`` with at most 64
  characters of the outcome on one line, or ``invalid outcome reported``
  when it is not a string. The parent answers OK when the
  cause is stored with the job, or when it does not track the job, and
  ``SERVICE_UNAVAILABLE`` when it could not store the cause; the reply
  payload can carry ``stop`` and ``detail`` as for ``heartbeat``.
- Server to server job, ``abort``: the request can carry the header
  ``reason``. It is answered at once with the payload
  ``{"outcome": ..., "reason": ...}`` (was: the string ``Aborted the run``,
  when the run had stopped or 30 seconds had passed). An ``abort`` that
  arrives before the run starts is kept, and the run is skipped. The server
  sends it without waiting for the reply.
- Server to client, ``train.abort``: the request carries the header
  ``reason``. The reply is immediate and does not mean that the client job
  has ended; the server does not wait for it.
- Server to client, ``train.start_job``: an OK reply means that the launch
  of the client job is accepted, not that the job launcher has returned. A
  launch that fails afterwards is reported with ``report_job_failure``. A
  request for a job that is still registered on the site is always answered
  with an error (was: ``Client app already started.`` for a client job that
  had checked in).
- Server to client, ``train.start_job`` for a job whose app is not deployed
  on the site: the reply is ``NVFLARE_ERROR: Start job execution exception:
  RuntimeError: Client app does not exist. Please deploy it before starting
  client..`` (was: ``NVFLARE_ERROR: Client app does not exist. Please deploy
  it before starting client.``), and the resources that the site allocated
  for the request are freed (was: they stayed allocated).
- Server to client, ``train.delete_run``: a job id that is not a valid job
  id (``nvflare.apis.job_def.is_valid_job_id``) is answered
  ``NVFLARE_ERROR: invalid job id``. The server sends the request, without
  waiting for the reply, when a job ends, to each site that deployed the
  app and never ran a client job.
- Server to client, ``train.start_job``: when the start fails and the site
  cannot free the resources that it allocated for the request, the reply is
  still the error of the start (was: ``exception_occurred: <error of the
  free>`` with an error return code, which the server took for a start that
  succeeded unless ``strict_start_job_reply_check`` was set). The server
  now reads the return code of every start reply.
- Client parent to client job, ``abort``: the payload is
  ``{"reason": ...}`` (was empty).
- Client job to its client parent, ``train.notify_job_status``: the request
  carries the headers ``cj_launch_id`` and ``nvflare_version``, and for the
  status ``STOPPED`` its body is the cause that ended the run (``outcome``,
  ``reason``, ``detail``). The reply body is ``{"ack": ..., "detail": ...}``
  with ``ack`` one of ``accepted``, ``not_tracked`` and ``rejected``. The
  client job repeats a notification that is not answered, for up to
  ``notify_cp_retry_timeout`` seconds, and sends its last status again after
  a reconnection to the client parent.
- Client job to server job, ``get_task``: a request that reaches a server
  job before its runner exists is answered with the ``__try_again__`` task
  and a wait of 1 second (was: an error reply).
- Client job to server job, ``get_task`` and ``submit_update``: the sender
  is the participant whose job cell (``<client FQCN>.<job id>``) is the
  origin of the message, and the request must carry the token that the
  parent stated for that participant in ``client_tokens``; a request from
  any other origin is answered ``AUTHENTICATION_ERROR`` (was: the sender
  was the participant whose session token the request carried). A
  participant that the parent states as lost gets the ``__end_run__`` task
  for ``get_task`` and ``AUTHENTICATION_ERROR`` for ``submit_update``; its
  aux requests are still served.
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
  still supports whole-system shutdown; see "Job submission, admin commands,
  FLARE API and CLI" under "Job lifecycle behavior changes" for
  how it now reports a refusal for unfinished jobs.

For whole local PoC lifecycle control, use the PoC start/stop flow instead of
the general system admin API.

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
  later registration or heartbeat from that client. It also removes the
  client from the jobs that are running and tells it to stop its client jobs
  (see :ref:`job_lifecycle_behavior_changes`).
- ``nvflare system enable-client <client> --force`` clears the disabled flag so
  the client can rejoin on the next registration or heartbeat. It does not
  bring the client back into the jobs that were running when it was disabled.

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
