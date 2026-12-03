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

"""What a server parent does, at its start, with the jobs that an earlier server parent left unfinished.

A job that is stored as dispatched or running when a server parent starts is tracked by nobody. The tests
store such a job, or let one server parent leave it and start the next one on the same job store and
workspace, and drive the start (``boot``) and the close worker (``run_close``) on their own thread.
"""

import errno
import io
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from zipfile import ZipFile

import pytest

from nvflare.apis.client import ClientDictKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.impl.job_def_manager import SimpleJobDefManager
from nvflare.apis.job_def import JobMetaKey, RunStatus
from nvflare.apis.job_def_manager_spec import JobDefManagerSpec
from nvflare.apis.storage import OUTPUTS, WORKSPACE, StorageException
from nvflare.private.fed.resource_stats.coordinator import RESOURCE_STATS_DIR, RESOURCE_SUMMARY_FILE
from nvflare.private.fed.server.job_admission import PassResult
from nvflare.private.fed.server.job_archive import archive_meta
from nvflare.private.fed.server.job_record import (
    EXIT_NOT_OBSERVED,
    ArchiveState,
    BootKind,
    CauseSource,
    EndCause,
    SJExit,
    StopKind,
    StopResult,
)
from nvflare.private.fed.utils.end_cause import EndReason
from nvflare.private.fed.utils.job_cert_utils import find_job_cert, write_job_cert
from tests.job_lifecycle_test_utils import WORKSPACE_STORED, RunnerRig, job_content, release_workspace
from tests.timing_utils import WAIT_TIMEOUT

# The runner reads a manual clock: a wait that the code under test should not make would never end by itself.
pytestmark = pytest.mark.timeout(3 * WAIT_TIMEOUT)

jr = RunnerRig.runner_module

DISPATCHED = RunStatus.DISPATCHED.value
RUNNING = RunStatus.RUNNING.value
COMPLETED = RunStatus.FINISHED_COMPLETED.value
ABORTED = RunStatus.FINISHED_ABORTED.value
EXECUTION_EXCEPTION = RunStatus.FINISHED_EXECUTION_EXCEPTION.value
ABANDONED = RunStatus.ABANDONED.value

END_CAUSE = JobMetaKey.END_CAUSE.value
SJ_EXIT = JobMetaKey.SJ_EXIT.value
ARCHIVE = JobMetaKey.ARCHIVE.value

EXIT_SEEN = SJExit(code=0, time=1.0).to_meta(None)
EXIT_PRESUMED = SJExit(code=None, time=1.0, presumed=True).to_meta(None)

CREDENTIAL = (b"cert", b"key")
STAYS_FOR_SERVER_JOB = "is kept as it is: a server job process that still runs is told to stop when it connects"


@pytest.fixture
def start_server(tmp_path, monkeypatch):
    """Starts a server parent on the job store and workspace of the test, once the one before it has ended."""
    rigs = []

    def start(**settings):
        if rigs:
            rigs[-1].close()
        rigs.append(RunnerRig(tmp_path, monkeypatch, **settings))
        return rigs[-1]

    yield start
    for rig in rigs:
        rig.close()


@pytest.fixture
def rig(start_server):
    return start_server()


def _fail(error):
    def fail(*args, **kwargs):
        raise error

    return fail


def _verdict(rig, status=RunStatus.FINISHED_EXECUTION_EXCEPTION):
    """The end cause that a server parent stored for a job whose server job process reported its outcome."""
    return EndCause(status, "runner_failed: workflow failed", CauseSource.SJ_REPORT, rig.wall() - 60.0)


def _abandoned(rig, left_as):
    return {
        "status": ABANDONED,
        "reason": f"server restarted while the job was {left_as}",
        "source": CauseSource.BOOT.value,
        "time": rig.wall(),
    }


def _leave_run_folder(rig, job_id):
    """The run folder of a job as its job processes leave it, with the credential of the job."""
    run_dir = Path(rig.run_dir(job_id))
    run_dir.mkdir(parents=True)
    (run_dir / "log.txt").write_text("log")
    write_job_cert(str(run_dir), *CREDENTIAL)
    return run_dir


def _credential(run_dir):
    """The credential of a job in its run folder, as (certificate, key); None when the folder holds none."""
    found = find_job_cert(str(run_dir))
    return tuple(Path(path).read_bytes() for path in found) if found else None


def _archived(rig, job_id, component=WORKSPACE):
    """The paths in an archive that the job store holds of the job."""
    with ZipFile(io.BytesIO(rig.store.get_storage_component(job_id, component, FLContext()))) as archive:
        return sorted(name for name in archive.namelist() if not name.endswith("/"))


def _stored_archives(rig, job_id):
    return rig.timeline.kinds(job_id=job_id).count(WORKSPACE_STORED)


@dataclass(frozen=True)
class Left:
    """The meta that an earlier server parent left with a job, and what a starting one does with the job."""

    name: str
    archive: Optional[dict]  # the stored archive entry; None when the job has none
    cause: str  # "stored", "none" or "unusable"
    sj_exit: Optional[dict]
    does: BootKind
    archive_after: Optional[dict] = None  # the archive entry afterwards, when it is not the one that was left
    keeps_credential: bool = True  # whether a run folder that is left still holds the credential of the job

    def meta(self, rig):
        meta = {SJ_EXIT: self.sj_exit}
        if self.archive is not None:
            meta[ARCHIVE] = self.archive
        if self.cause == "stored":
            meta.update(_verdict(rig).to_meta())
        elif self.cause == "unusable":
            meta[END_CAUSE] = {**_verdict(rig).to_meta()[END_CAUSE], "status": RUNNING}
        return meta


def _archive(state, detail=""):
    return archive_meta(state, detail)[ARCHIVE]


LEFT = [
    Left("never claimed by a server that stores the archive state", None, "stored", EXIT_SEEN, BootKind.ABANDON),
    Left("unknown archive state", {"state": "half", "detail": ""}, "stored", EXIT_SEEN, BootKind.ABANDON),
    Left("no end cause", _archive(ArchiveState.NONE), "none", EXIT_SEEN, BootKind.ABANDON),
    Left("unusable end cause", _archive(ArchiveState.STORED), "unusable", EXIT_SEEN, BootKind.ABANDON),
    Left("claimed and nothing more", _archive(ArchiveState.NONE), "none", None, BootKind.ABANDON),
    Left("archive stored", _archive(ArchiveState.STORED), "stored", None, BootKind.RESUME, _archive(ArchiveState.DONE)),
    Left("archive done", _archive(ArchiveState.DONE), "stored", None, BootKind.RESUME),
    Left(
        "archive skipped",
        _archive(ArchiveState.SKIPPED, "no folder"),
        "stored",
        EXIT_SEEN,
        BootKind.PUBLISH,
        keeps_credential=False,
    ),
    Left(
        "archive failed",
        _archive(ArchiveState.FAILED, "store down"),
        "stored",
        EXIT_SEEN,
        BootKind.PUBLISH,
        keeps_credential=False,
    ),
    Left(
        "archive skipped, exit of the server job presumed",
        _archive(ArchiveState.SKIPPED, "exit not confirmed"),
        "stored",
        EXIT_PRESUMED,
        BootKind.PUBLISH,
    ),
    Left("archive failed, no exit of the server job", _archive(ArchiveState.FAILED), "stored", None, BootKind.PUBLISH),
    Left(
        "exit of the server job seen",
        _archive(ArchiveState.NONE),
        "stored",
        EXIT_SEEN,
        BootKind.RESUME,
        _archive(ArchiveState.DONE),
    ),
    Left(
        "exit of the server job not seen",
        _archive(ArchiveState.NONE),
        "stored",
        None,
        BootKind.PUBLISH,
        _archive(ArchiveState.SKIPPED, EXIT_NOT_OBSERVED),
    ),
    Left(
        "exit of the server job presumed",
        _archive(ArchiveState.NONE),
        "stored",
        EXIT_PRESUMED,
        BootKind.PUBLISH,
        _archive(ArchiveState.SKIPPED, EXIT_NOT_OBSERVED),
    ),
]


@pytest.mark.parametrize("left_as", [RUNNING, DISPATCHED])
@pytest.mark.parametrize("left", LEFT, ids=lambda left: left.name)
def test_boot_reconciliation_publishes_orphans(rig, left, left_as):
    job_id = rig.store.add(RunStatus(left_as), **left.meta(rig))
    run_dir = _leave_run_folder(rig, job_id)

    rig.boot()

    if left.does is BootKind.RESUME:
        # The job is taken over to be closed, and the close worker does the rest.
        assert rig.status(job_id) == left_as
        assert rig.view(job_id).boot and rig.view(job_id).end_cause == _verdict(rig)
        assert rig.run_close() == 1
        assert not run_dir.exists()
        assert _stored_archives(rig, job_id) == (1 if left.archive["state"] == ArchiveState.NONE.value else 0)
    else:
        # The run folder is left as it is. Its credential goes only when a server that owned the job saw its
        # server job process exit: a process that still runs needs it to reach this server.
        assert (run_dir / "log.txt").read_text() == "log"
        assert _credential(run_dir) == (CREDENTIAL if left.keeps_credential else None)
        assert _stored_archives(rig, job_id) == 0
    assert rig.run_close() == 0 and rig.registry.views() == []

    stored = rig.meta(job_id)
    if left.does is BootKind.ABANDON:
        assert rig.history(job_id) == [left_as, ABANDONED]
        assert stored[END_CAUSE] == _abandoned(rig, left_as)
    else:
        assert rig.history(job_id) == [left_as, EXECUTION_EXCEPTION]
        assert stored[END_CAUSE] == _verdict(rig).to_meta()[END_CAUSE]
    assert stored.get(ARCHIVE) == (left.archive_after or left.archive)
    assert stored[SJ_EXIT] == left.sj_exit
    # No component of this server saw the job start, and no site of this server takes part in it.
    assert rig.events.fired == [] and rig.transport.sent() == []
    # A server job process that the earlier server left is told to stop when it is heard from.
    assert rig.sj_probe(job_id).stop == EndReason.NOT_TRACKED


def test_boot_leaves_every_other_job_as_it_is(rig):
    queued = rig.store.add(RunStatus.SUBMITTED)
    finished = rig.store.add(RunStatus.FINISHED_COMPLETED)

    rig.boot()

    assert rig.history(queued) == [RunStatus.SUBMITTED.value] and rig.history(finished) == [COMPLETED]
    assert rig.registry.views() == []
    job_id = rig.run_job()
    assert rig.status(job_id) == RUNNING


def test_boot_logs_what_became_of_each_job(rig, caplog):
    abandoned = rig.store.add(RunStatus.RUNNING)
    published = rig.store.add(RunStatus.RUNNING, **_verdict(rig).to_meta(), **archive_meta(ArchiveState.NONE))
    resumed = rig.store.add(RunStatus.DISPATCHED, **_verdict(rig).to_meta(), **archive_meta(ArchiveState.STORED))
    exited = rig.store.add(
        RunStatus.RUNNING, **_verdict(rig).to_meta(), **archive_meta(ArchiveState.FAILED), **{SJ_EXIT: EXIT_SEEN}
    )

    with caplog.at_level(logging.INFO):
        rig.boot()

    untracked = "and not tracked by this server"
    assert (
        f"job {abandoned}: stored as RUNNING {untracked}: published as FINISHED:ABANDONED (no usable end cause); "
        f"its run folder {rig.run_dir(abandoned)} {STAYS_FOR_SERVER_JOB}"
    ) in caplog.messages
    assert (
        f"job {published}: stored as RUNNING {untracked}: published as FINISHED:EXECUTION_EXCEPTION "
        f"(its stored end cause); its run folder {rig.run_dir(published)} {STAYS_FOR_SERVER_JOB}"
    ) in caplog.messages
    assert (
        f"job {exited}: stored as RUNNING {untracked}: published as FINISHED:EXECUTION_EXCEPTION "
        f"(its stored end cause); its run folder {rig.run_dir(exited)} is kept without the job credential"
    ) in caplog.messages
    assert (
        f"job {resumed}: stored as DISPATCHED {untracked}: closing it as FINISHED:EXECUTION_EXCEPTION, "
        "its stored end cause"
    ) in caplog.messages


def test_boot_ignores_per_run_keys_without_claim_marker(rig):
    # The job carries an outcome and a stored archive, but not the archive state that every claim writes: no
    # server parent of this kind owned the job, so nothing in its meta decides what becomes of it.
    cause = _verdict(rig, RunStatus.FINISHED_COMPLETED)
    job_id = rig.store.add(RunStatus.RUNNING, **cause.to_meta(), **{SJ_EXIT: EXIT_SEEN})
    run_dir = _leave_run_folder(rig, job_id)

    rig.boot()

    assert rig.history(job_id) == [RUNNING, ABANDONED]
    assert rig.meta(job_id)[END_CAUSE] == _abandoned(rig, RUNNING)
    assert (run_dir / "log.txt").exists() and _stored_archives(rig, job_id) == 0
    assert _credential(run_dir) == CREDENTIAL
    assert rig.registry.views() == []


def test_boot_only_sets_the_status_of_a_job_with_an_id_that_no_job_of_this_server_can_have(rig):
    # Not an id that this server generates.
    job_id = "job-1"
    left = {JobMetaKey.JOB_ID.value: job_id, JobMetaKey.STATUS.value: RUNNING}
    left.update(_verdict(rig).to_meta(), **archive_meta(ArchiveState.NONE), **{SJ_EXIT: EXIT_SEEN})
    rig.store.storage.create_object(rig.store.job_uri(job_id), b"", left)
    run_dir = _leave_run_folder(rig, job_id)

    rig.boot()

    assert rig.history(job_id) == [RUNNING, ABANDONED]
    assert rig.meta(job_id)[END_CAUSE] == _abandoned(rig, RUNNING)
    # Only the status is set.
    assert rig.registry.views() == [] and rig.run_close() == 0
    assert (run_dir / "log.txt").exists() and _credential(run_dir) == CREDENTIAL
    assert _stored_archives(rig, job_id) == 0


def test_boot_skips_archive_when_exit_was_not_observed(rig):
    # The server job process may still write its run folder: a docker bind mount, a shared file system.
    cause = _verdict(rig, RunStatus.FINISHED_COMPLETED)
    job_id = rig.store.add(RunStatus.RUNNING, **cause.to_meta(), **archive_meta(ArchiveState.NONE))
    run_dir = _leave_run_folder(rig, job_id)

    rig.boot()

    assert rig.history(job_id) == [RUNNING, COMPLETED]
    assert rig.meta(job_id)[ARCHIVE] == {"state": "skipped", "detail": EXIT_NOT_OBSERVED}
    assert (run_dir / "log.txt").read_text() == "log" and _credential(run_dir) == CREDENTIAL
    assert _stored_archives(rig, job_id) == 0 and rig.run_close() == 0
    assert rig.registry.views() == []


def test_abort_then_shutdown_is_published_at_boot(start_server):
    first = start_server()
    first.boot()
    job_id = first.run_job()
    assert first.stop(job_id) == StopResult(StopKind.STOP_ACCEPTED, RUNNING, ABORTED)
    stop_cause = first.meta(job_id)[END_CAUSE]
    # The job was stopped by request, so the server may shut down before the server job process has ended.
    assert first.runner.jobs_blocking_shutdown() == []
    first.stop_all()
    assert first.status(job_id) == RUNNING

    second = start_server()
    second.boot()

    # Before the first admission pass, and before the server can be reached, the job has the outcome of the abort.
    assert second.history(job_id) == [ABORTED]
    assert second.meta(job_id)[END_CAUSE] == stop_cause
    assert second.meta(job_id)[ARCHIVE] == {"state": "skipped", "detail": EXIT_NOT_OBSERVED}
    assert second.registry.views() == []
    assert second.stop(job_id) == StopResult(StopKind.ALREADY_FINISHED, ABORTED, ABORTED)
    # The job processes that the earlier server started are told to stop when they are heard from. The server
    # job process reaches this server with the credential of the job.
    assert _credential(second.run_dir(job_id)) == CREDENTIAL
    assert second.heartbeat("site-1", [job_id]) == [job_id]
    assert second.sj_probe(job_id).stop == EndReason.NOT_TRACKED
    assert second.events.fired == []


def _complete(rig, job_id):
    """The run of the job completes: the server job reports and exits, every site sends its final report."""
    rig.sj_report(job_id)
    for site in rig.sites:
        rig.client_report(site, job_id)
    rig.sj_exit(job_id, 0)


def test_resume_after_stored_never_rearchives(start_server, monkeypatch):
    first = start_server()
    first.boot()
    job_id = first.run_job()
    _complete(first, job_id)
    with monkeypatch.context() as patch:
        # The server process ends when the workspace is in the job store and its folders are still on disk.
        patch.setattr(jr, "remove_archive_sources", _fail(OSError("disk busy")))
        assert first.run_close() == 1
    assert first.status(job_id) == RUNNING and os.path.isdir(first.run_dir(job_id))
    assert first.meta(job_id)[ARCHIVE] == {"state": "stored", "detail": ""}
    assert _stored_archives(first, job_id) == 1
    stored_workspace = _archived(first, job_id)

    second = start_server()
    second.boot()
    assert second.status(job_id) == RUNNING and second.view(job_id).boot
    assert second.run_close() == 1

    assert second.history(job_id) == [COMPLETED]
    assert second.meta(job_id)[ARCHIVE] == {"state": "done", "detail": ""}
    assert _stored_archives(second, job_id) == 0 and _archived(second, job_id) == stored_workspace
    assert not os.path.exists(second.run_dir(job_id))
    assert second.registry.views() == [] and second.events.fired == []


def test_boot_resumed_archive_has_no_resource_statistics(start_server, monkeypatch):
    first = start_server()
    first.boot()
    job_id = first.run_job()
    first.sj_report(job_id)
    first.client_report("site-1", job_id)
    first.sj_exit(job_id, 0)
    # The server process ends while it waits for the report of the other site.
    assert first.run_close() == 0 and first.status(job_id) == RUNNING
    run_dir = Path(first.run_dir(job_id))
    (run_dir / "log.txt").write_text("log")
    assert (run_dir / RESOURCE_STATS_DIR).is_dir()
    (run_dir / RESOURCE_STATS_DIR / RESOURCE_SUMMARY_FILE).write_text("{}")

    second = start_server()
    second.boot()
    finalized = []
    monkeypatch.setattr(second.runner.resource_stats, "finalize_job", finalized.append)
    assert second.run_close() == 1

    # The reports that the earlier server accepted are gone with it: what is left of them is not archived.
    assert second.history(job_id) == [COMPLETED]
    assert _stored_archives(second, job_id) == 1
    assert _archived(second, job_id) == ["log.txt"]
    assert finalized == []
    assert not os.path.exists(second.run_dir(job_id))


def test_archive_resume_uses_persisted_site_names(rig):
    app = {"app/config/config_fed_server.json": "{}"}
    job_id = rig.store.add(
        RunStatus.RUNNING,
        content=job_content(app),
        **{
            JobMetaKey.JOB_FOLDER_NAME.value: "job",
            JobMetaKey.DEPLOY_MAP.value: {"app": ["server", "site-1"]},
            JobMetaKey.JOB_CLIENTS.value: [{ClientDictKey.NAME: "site-1"}],
            SJ_EXIT: EXIT_SEEN,
        },
        **_verdict(rig, RunStatus.FINISHED_COMPLETED).to_meta(),
        **archive_meta(ArchiveState.NONE),
    )
    run_dir = Path(rig.run_dir(job_id))
    (run_dir / "app_server" / "config").mkdir(parents=True)
    (run_dir / "app_server" / "config" / "config_fed_server.json").write_text("{}")
    (run_dir / "app_server" / "model.pt").write_bytes(b"model")
    (run_dir / "site-1").mkdir()
    (run_dir / "site-1" / "log.txt").write_text("log that the site streamed to the server")

    rig.boot()
    # The record of a job that was taken over knows no site: the clients of the job are those stored with it.
    assert rig.view(job_id).participants == frozenset()
    assert rig.run_close() == 1

    assert rig.history(job_id) == [RUNNING, COMPLETED]
    assert rig.meta(job_id)[JobMetaKey.JOB_OUTPUTS_STORED.value] is True
    # The log of the site is not an output of the job: it stays in the workspace archive.
    assert _archived(rig, job_id, OUTPUTS) == ["app_server/model.pt"]
    assert _archived(rig, job_id) == ["app_server/config/config_fed_server.json", "site-1/log.txt"]


# Jobs that could not be handled at the start, and jobs found later


def _fail_meta_read(rig, monkeypatch, job_id, after=0):
    """Makes the job store fail one read of the meta of the job, as an error of its file system does.

    The read that fails is the one that follows ``after`` more reads of that meta.
    """
    uri, get_meta, reads = rig.store.job_uri(job_id), rig.store.storage.get_meta, []

    def read(uri_read):
        if uri_read == uri:
            reads.append(uri_read)
            if len(reads) == after + 1:
                raise StorageException("failed to read content: OSError: [Errno 5] Input/output error")
        return get_meta(uri_read)

    monkeypatch.setattr(rig.store.storage, "get_meta", read)


def test_unreconciled_job_is_retried_by_admission(rig, monkeypatch, caplog):
    unread, other = rig.store.add(RunStatus.RUNNING), rig.store.add(RunStatus.DISPATCHED)
    # The job store lists the job and then cannot read it.
    _fail_meta_read(rig, monkeypatch, unread, after=1)

    rig.boot()

    # The job that could not be read does not keep the server from starting, nor the other job from its end.
    assert rig.history(unread) == [RUNNING] and rig.history(other) == [DISPATCHED, ABANDONED]
    assert (
        f"job {unread}: cannot reconcile the job, will try again: RuntimeError: the job is stored but cannot be read"
    ) in caplog.text

    # Every admission pass tries again, also one that can admit nothing: no site is connected to a new server.
    for site in rig.sites:
        rig.logout(site)
    assert rig.admit() is PassResult.IDLE
    assert rig.status(unread) == ABANDONED
    assert rig.meta(unread)[END_CAUSE]["source"] == CauseSource.BOOT.value


def test_noted_job_that_cannot_be_read_stays_noted_and_one_that_is_not_stored_does_not(rig, monkeypatch, caplog):
    unread, not_stored = rig.store.add(RunStatus.DISPATCHED), "00000000-0000-4000-8000-000000000000"
    for job_id in (unread, not_stored):
        rig.runner.note_unreconciled(job_id)
    _fail_meta_read(rig, monkeypatch, unread)

    rig.admit()

    assert rig.history(unread) == [DISPATCHED]
    assert caplog.text.count("cannot reconcile the job, will try again") == 1
    rig.admit()
    assert rig.history(unread) == [DISPATCHED, ABANDONED]
    # Neither job is looked at again.
    rig.store.fail_next("get_job", OSError("store down"), times=2)
    rig.admit()
    assert caplog.text.count("cannot reconcile the job, will try again") == 1


def test_job_that_cannot_be_reconciled_is_tried_by_every_admission_pass_until_it_is(rig, caplog):
    job_id = rig.store.add(RunStatus.RUNNING)
    rig.store.fail_next("get_job", OSError("store down"), times=3)
    rig.stop_all()

    rig.boot()
    for _ in range(2):
        rig.admit()
        assert rig.status(job_id) == RUNNING
    rig.admit()

    # Also a server that takes no job any more gives the job its end.
    assert rig.history(job_id) == [RUNNING, ABANDONED]
    # A job that got its end is not looked at again.
    rig.store.fail_next("get_job", OSError("store gone"))
    rig.admit()
    assert _reconcile_failures(caplog, job_id) == ["OSError: store down"]


def _reconcile_failures(caplog, job_id):
    """What the error records about a job that could not be reconciled give as the error, in their order."""
    said = f"job {job_id}: cannot reconcile the job, will try again: "
    errors = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]
    return [error.removeprefix(said) for error in errors if error.startswith(said)]


def _error_records(caplog):
    return [record for record in caplog.records if record.levelno >= logging.ERROR]


def test_job_that_cannot_be_reconciled_the_same_way_in_every_pass_is_logged_once(rig, caplog):
    job_id = rig.store.add(RunStatus.RUNNING)
    rig.store.fail_next("get_job", OSError("store down"), times=4)
    caplog.set_level(logging.DEBUG)

    rig.boot()
    logged_at_boot = len(_error_records(caplog))
    for _ in range(3):
        rig.admit()

    assert rig.status(job_id) == RUNNING
    assert _reconcile_failures(caplog, job_id) == ["OSError: store down"]
    # A pass that fails as the one before it adds no error record, neither of the error nor of its traceback.
    assert len(_error_records(caplog)) == logged_at_boot
    assert caplog.messages.count(f"job {job_id}: still cannot reconcile the job: OSError: store down") == 3

    with caplog.at_level(logging.INFO):
        rig.admit()
    assert rig.history(job_id) == [RUNNING, ABANDONED]
    assert (
        f"job {job_id}: stored as RUNNING and not tracked by this server: published as FINISHED:ABANDONED "
        f"(no usable end cause); its run folder {rig.run_dir(job_id)} {STAYS_FOR_SERVER_JOB}"
    ) in caplog.messages


def test_job_that_cannot_be_reconciled_is_logged_again_when_the_error_changes(rig, caplog):
    job_id = rig.store.add(RunStatus.RUNNING)
    rig.store.fail_next("get_job", OSError("store down"), times=2)
    rig.store.fail_next("get_job", OSError("store full"), times=2)
    rig.store.fail_next("get_job", OSError("store down"), times=2)

    rig.boot()
    rig.admit()
    assert _reconcile_failures(caplog, job_id) == ["OSError: store down"]
    for _ in range(2):
        rig.admit()
    assert _reconcile_failures(caplog, job_id) == ["OSError: store down", "OSError: store full"]
    # Only the last error is remembered: one that comes back is logged as a new one.
    for _ in range(2):
        rig.admit()
    assert _reconcile_failures(caplog, job_id) == ["OSError: store down", "OSError: store full", "OSError: store down"]

    rig.admit()
    assert rig.history(job_id) == [RUNNING, ABANDONED]
    # A job that fails again after it was settled starts anew.
    rig.runner.note_unreconciled(job_id)
    rig.store.fail_next("get_job", OSError("store down"))
    rig.admit()
    assert _reconcile_failures(caplog, job_id)[3:] == ["OSError: store down"]


@pytest.mark.parametrize(
    "left",
    [left for left in LEFT if left.name in ("archive stored", "exit of the server job seen", "no end cause")],
    ids=lambda left: left.name,
)
def test_job_whose_stored_meta_names_another_job_is_not_reconciled(rig, caplog, left):
    stored_as, named = "00000000-0000-4000-8000-000000000001", "00000000-0000-4000-8000-000000000002"
    meta = {**left.meta(rig), JobMetaKey.JOB_ID.value: named, JobMetaKey.STATUS.value: RUNNING}
    rig.store.storage.create_object(rig.store.job_uri(stored_as), b"", meta)
    run_dirs = [_leave_run_folder(rig, job_id) for job_id in (stored_as, named)]

    # The server start looks at a job under the id that its meta names, and so not at this one. Job admission
    # notes a job under the id that it is stored under.
    rig.boot()
    rig.runner.note_unreconciled(stored_as)
    for _ in range(3):
        rig.admit()

    # The job is tracked under neither id, and nothing of either is closed, written or removed.
    assert rig.registry.views() == [] and rig.run_close() == 0
    assert rig.history(stored_as) == [RUNNING] and rig.meta(stored_as) == meta
    assert [_credential(run_dir) for run_dir in run_dirs] == [CREDENTIAL, CREDENTIAL]
    assert _reconcile_failures(caplog, stored_as) == ["RuntimeError: the stored job names another job id"]


def test_job_that_is_claimed_while_it_is_looked_at_is_left_to_its_claim(rig, monkeypatch):
    job_id = rig.submit()
    rig.runner.note_unreconciled(job_id)
    get_job, passes = rig.store._manager.get_job, []

    def claim_then_read(jid, fl_ctx):
        if not passes:
            passes.append(None)
            with monkeypatch.context() as patch:
                # One caller at a time looks at the jobs that are not tracked, and one does: this pass only claims.
                patch.setattr(rig.runner, "retry_unreconciled", lambda fl_ctx: None)
                passes[0] = rig.admit()
        return get_job(jid, fl_ctx)

    monkeypatch.setattr(rig.store._manager, "get_job", claim_then_read)
    with rig.engine.new_context() as fl_ctx:
        rig.runner.retry_unreconciled(fl_ctx)

    # The job was not tracked when it was looked up and is stored as running when its status is read.
    assert passes == [PassResult.ADMITTED]
    assert rig.history(job_id) == [RunStatus.SUBMITTED.value, DISPATCHED, RUNNING]
    assert not rig.view(job_id).boot


def test_boot_fails_when_the_job_store_cannot_list_its_jobs(rig):
    rig.store.fail_next("get_jobs_by_status", OSError("store down"))

    with pytest.raises(OSError, match="store down"):
        rig.boot()


# The server workspace


def test_boot_takes_the_workspace_until_the_server_process_ends(rig):
    rig.boot()
    # A job process that outlives the server process does not hold the workspace in its place.
    assert not os.get_inheritable(rig.runner._workspace_lock.fileno())
    orphan = rig.store.add(RunStatus.RUNNING)
    second = jr.JobRunner(rig.args.workspace)
    try:
        with rig.engine.new_context() as fl_ctx:
            with pytest.raises(RuntimeError, match=f"another server process is using workspace {rig.args.workspace}"):
                second.reconcile_at_boot(fl_ctx)
            # A process that is not the server of the workspace changes no stored job.
            assert rig.status(orphan) == RUNNING

            release_workspace(rig.runner)
            second.reconcile_at_boot(fl_ctx)
        assert rig.status(orphan) == ABANDONED
    finally:
        release_workspace(second)


def test_boot_goes_on_without_a_lock_on_a_file_system_that_cannot_lock(rig, monkeypatch, caplog):
    orphan = rig.store.add(RunStatus.RUNNING)
    monkeypatch.setattr(jr.fcntl, "flock", _fail(OSError(errno.ENOLCK, "No locks available")))

    rig.boot()

    assert caplog.text.count(f"cannot lock workspace {rig.args.workspace}: OSError") == 1
    assert caplog.text.count("cannot lock the job store: ") == 1
    assert rig.status(orphan) == ABANDONED


# The job store


@pytest.fixture
def start_server_on_job_store(tmp_path, monkeypatch):
    """Starts a server parent with a workspace, a job manager and a storage of its own on the one job store of the test.

    The module seams of a rig are those of the rig that was made last: a server that was started before another
    one keeps the jobs that it tracks and admits no more.
    """
    job_store = tmp_path / "jobs-storage"
    job_store.mkdir()
    rigs = []

    def start(name):
        home = tmp_path / name
        home.mkdir()
        os.symlink(job_store, home / "store")
        rigs.append(RunnerRig(home, monkeypatch))
        return rigs[-1]

    yield start
    for rig in rigs:
        rig.close()


def test_boot_takes_the_job_store_until_the_server_process_ends(start_server_on_job_store):
    first = start_server_on_job_store("first")
    first.boot()
    job_id = first.run_job()
    second = start_server_on_job_store("second")
    assert second.args.workspace != first.args.workspace
    job_store = re.escape(os.path.realpath(first.store.uri_root))

    with pytest.raises(RuntimeError, match=f"another server process is using job store {job_store}$"):
        second.boot()
    # A process that is not the server of the job store changes no job of the server that is.
    assert second.status(job_id) == RUNNING
    assert not first.view(job_id).published
    # A job process that outlives the server process does not hold the job store in its place.
    assert not os.get_inheritable(first.runner._job_store_lock.fileno())

    # The process that was refused ends with its workspace, then the server of the job store ends.
    release_workspace(second.runner)
    release_workspace(first.runner)
    second.boot()
    assert second.status(job_id) == ABANDONED


def test_boot_goes_on_with_a_job_manager_that_takes_no_lock(rig, monkeypatch, caplog):
    monkeypatch.setattr(SimpleJobDefManager, "lock_job_store", JobDefManagerSpec.lock_job_store)
    orphan = rig.store.add(RunStatus.RUNNING)

    rig.boot()

    assert rig.runner._job_store_lock is None
    assert "job store" not in "".join(r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING)
    assert rig.status(orphan) == ABANDONED
