# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.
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

import datetime
import io
import logging
import os
import shutil
import tempfile
import threading
import unittest
import zipfile
from unittest import mock

import pytest

from nvflare.apis.fl_context import FLContext
from nvflare.apis.impl.job_def_manager import SimpleJobDefManager
from nvflare.apis.job_def import JobDataKey, JobMetaKey, RunStatus, is_valid_job_id, job_from_meta, new_job_id
from nvflare.apis.job_def_manager_spec import JobDefManagerSpec
from nvflare.apis.storage import META, OUTPUTS, WORKSPACE, StorageException, StorageLockHeld, StorageSpec
from nvflare.app_common.storages.filesystem_storage import FilesystemStorage
from nvflare.fuel.utils import fobs
from nvflare.fuel.utils.zip_utils import zip_directory_to_bytes
from nvflare.private.fed.server.job_meta_validator import JobMetaValidator
from tests.timing_utils import WAIT_TIMEOUT, ObservedLock, ThreadGroup, wait_for

# Watchdog for a manager that never releases its lock; no test comes near it.
pytestmark = pytest.mark.timeout(60)

JOB_ID = JobMetaKey.JOB_ID.value
STATUS = JobMetaKey.STATUS.value
STORAGE_FORMAT = JobMetaKey.DATA_STORAGE_FORMAT.value
START_TIME = JobMetaKey.START_TIME.value
DURATION = JobMetaKey.DURATION.value
SCHEDULE_COUNT = JobMetaKey.SCHEDULE_COUNT.value
SCHEDULE_HISTORY = JobMetaKey.SCHEDULE_HISTORY.value
DEPLOY_DETAIL = JobMetaKey.JOB_DEPLOY_DETAIL.value
ACTIVE = (RunStatus.DISPATCHED, RunStatus.RUNNING)


class TestJobManager(unittest.TestCase):
    def setUp(self) -> None:
        dir_path = os.path.dirname(os.path.realpath(__file__))
        self.uri_root = tempfile.mkdtemp()
        self.data_folder = os.path.join(dir_path, "../../data/jobs")
        self.job_manager = SimpleJobDefManager(uri_root=self.uri_root)
        self.fl_ctx = FLContext()

    def tearDown(self) -> None:
        shutil.rmtree(self.uri_root)

    def test_create_job(self):
        with mock.patch("nvflare.apis.impl.job_def_manager.SimpleJobDefManager._get_job_store") as mock_store:
            mock_store.return_value = FilesystemStorage()

            data, meta = self._create_job()
            content = self.job_manager.get_content(meta, self.fl_ctx)
            assert content == data

    def test_authoritative_job_presence(self):
        with mock.patch.object(self.job_manager, "_get_job_store", return_value=FilesystemStorage()):
            _, meta = self._create_job()
            job_id = meta[JobMetaKey.JOB_ID.value]
            assert self.job_manager.job_exists(job_id, self.fl_ctx) is True
            self.job_manager.delete(job_id, self.fl_ctx)
            assert self.job_manager.job_exists(job_id, self.fl_ctx) is False

    def test_job_presence_propagates_storage_permission_failure(self):
        with mock.patch.object(self.job_manager, "_get_job_store", return_value=FilesystemStorage()):
            _, meta = self._create_job()
            with mock.patch("nvflare.app_common.storages.filesystem_storage.os.stat", side_effect=PermissionError):
                with self.assertRaises(PermissionError):
                    self.job_manager.job_exists(meta[JobMetaKey.JOB_ID.value], self.fl_ctx)

    def test_get_app_rejects_escaping_job_folder_name(self):
        with mock.patch("nvflare.apis.impl.job_def_manager.SimpleJobDefManager._get_job_store") as mock_store:
            mock_store.return_value = FilesystemStorage()

            _, meta = self._create_job()
            meta[JobMetaKey.JOB_FOLDER_NAME.value] = "../../outside"
            with self.assertRaisesRegex(ValueError, "job folder.*escapes"):
                self.job_manager.get_app(job_from_meta(meta), "sag", self.fl_ctx)

    def _create_job(self):
        data = zip_directory_to_bytes(self.data_folder, "valid_job")
        folder_name = "valid_job"
        job_validator = JobMetaValidator()
        valid, error, meta = job_validator.validate(folder_name, data)
        meta = self.job_manager.create(meta, data, self.fl_ctx)
        return data, meta

    def test_save_workspace(self):
        with mock.patch("nvflare.apis.impl.job_def_manager.SimpleJobDefManager._get_job_store") as mock_store:
            mock_store.return_value = FilesystemStorage()

            data, meta = self._create_job()
            job_id = meta.get(JobMetaKey.JOB_ID)
            self.job_manager.save_workspace(job_id, data, self.fl_ctx)
            result = self.job_manager.get_storage_component(job_id, WORKSPACE, self.fl_ctx)
            assert result == data

    def test_save_job_outputs_stores_the_outputs_folder_as_its_own_archive(self):
        with mock.patch("nvflare.apis.impl.job_def_manager.SimpleJobDefManager._get_job_store") as mock_store:
            mock_store.return_value = FilesystemStorage()

            data, meta = self._create_job()
            job_id = meta.get(JobMetaKey.JOB_ID)
            staging = os.path.join(self.uri_root, "staging")
            os.makedirs(os.path.join(staging, "app_server"))
            with open(os.path.join(staging, "app_server", "FL_global_model.pt"), "wb") as f:
                f.write(b"model")

            assert self.job_manager.save_job_outputs(job_id, [staging], self.fl_ctx)

            archive = self.job_manager.get_storage_component(job_id, OUTPUTS, self.fl_ctx)
            with zipfile.ZipFile(io.BytesIO(archive)) as z:
                assert [n for n in z.namelist() if not n.endswith("/")] == ["app_server/FL_global_model.pt"]

    def test_outputs_is_a_valid_storage_component(self):
        assert StorageSpec.is_valid_component(OUTPUTS)

    def test_create_rejects_traversing_job_id(self):
        with mock.patch("nvflare.apis.impl.job_def_manager.SimpleJobDefManager._get_job_store") as mock_store:
            mock_store.return_value = FilesystemStorage()

            meta = {JobMetaKey.JOB_ID.value: "../outside"}
            with self.assertRaises(ValueError):
                self.job_manager.create(meta, b"data", self.fl_ctx)

    def test_create_does_not_overwrite_existing_job_id(self):
        with mock.patch("nvflare.apis.impl.job_def_manager.SimpleJobDefManager._get_job_store") as mock_store:
            mock_store.return_value = FilesystemStorage()

            data, meta = self._create_job()
            with self.assertRaises(StorageException):
                self.job_manager.create(dict(meta), b"replacement", self.fl_ctx)

            content = self.job_manager.get_content(meta, self.fl_ctx)
            assert content == data

    def test_transition_to_running_records_canonical_start_time(self):
        store = mock.MagicMock()
        store.get_meta.return_value = {STATUS: RunStatus.DISPATCHED.value}

        with mock.patch.object(self.job_manager, "_get_job_store", return_value=store):
            assert self.job_manager.transition_status("job-1", RunStatus.DISPATCHED, RunStatus.RUNNING, self.fl_ctx)

        meta = store.update_meta.call_args.kwargs["meta"]
        start_time = datetime.datetime.fromisoformat(meta[START_TIME])
        assert start_time.tzinfo is not None
        assert start_time.utcoffset() == datetime.timedelta(0)

    def test_transition_to_abnormal_records_duration_from_canonical_start(self):
        store = mock.MagicMock()
        end_time = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
        start_time = end_time - datetime.timedelta(seconds=1)
        store.get_meta.return_value = {STATUS: RunStatus.RUNNING.value, START_TIME: start_time.isoformat()}

        with (
            mock.patch.object(self.job_manager, "_get_job_store", return_value=store),
            mock.patch("nvflare.apis.impl.job_def_manager.datetime") as clock,
        ):
            clock.datetime.fromisoformat.side_effect = datetime.datetime.fromisoformat
            # Honor tz like the real clock so naive/aware mixing still raises.
            clock.datetime.now.side_effect = lambda tz=None: (
                end_time.astimezone(tz) if tz else end_time.replace(tzinfo=None)
            )
            clock.timezone.utc = datetime.timezone.utc
            assert self.job_manager.transition_status(
                "job-1", RunStatus.RUNNING, RunStatus.FINISHED_ABNORMAL, self.fl_ctx
            )

        meta = store.update_meta.call_args.kwargs["meta"]
        duration = datetime.timedelta(seconds=float(meta[DURATION].split(":")[-1]))
        assert duration == datetime.timedelta(seconds=1)

    def test_transition_to_abnormal_records_duration(self):
        store = mock.MagicMock()
        start_time = datetime.datetime.now() - datetime.timedelta(seconds=1)
        store.get_meta.return_value = {STATUS: RunStatus.RUNNING.value, START_TIME: str(start_time)}

        with mock.patch.object(self.job_manager, "_get_job_store", return_value=store):
            assert self.job_manager.transition_status(
                "job-1", RunStatus.RUNNING, RunStatus.FINISHED_ABNORMAL, self.fl_ctx
            )

        meta = store.update_meta.call_args.kwargs["meta"]
        assert meta[STATUS] == RunStatus.FINISHED_ABNORMAL.value
        assert DURATION in meta

    def test_transition_to_abnormal_without_start_time(self):
        store = mock.MagicMock()
        store.get_meta.return_value = {STATUS: RunStatus.RUNNING.value}

        with mock.patch.object(self.job_manager, "_get_job_store", return_value=store):
            assert self.job_manager.transition_status(
                "job-1", RunStatus.RUNNING, RunStatus.FINISHED_ABNORMAL, self.fl_ctx
            )

        meta = store.update_meta.call_args.kwargs["meta"]
        assert meta == {STATUS: RunStatus.FINISHED_ABNORMAL.value}


class _StorageLosingAJobAfterListing(FilesystemStorage):
    """Removes one job between the listing and the read of its meta, as a concurrent delete does."""

    def __init__(self):
        super().__init__()
        self.lost_uri = None
        self.listed = []

    def list_objects(self, path: str, without_tag=None):
        self.listed = super().list_objects(path, without_tag)
        if self.lost_uri in self.listed:
            self.delete_object(self.lost_uri)
        return self.listed


class _StorageLosingAJobAfterItsMetaIsRead(FilesystemStorage):
    """Removes one job right after its meta was read, as a concurrent delete does."""

    def __init__(self):
        super().__init__()
        self.lost_uri = None

    def get_meta(self, uri: str):
        meta = super().get_meta(uri)
        if uri == self.lost_uri:
            self.delete_object(uri)
        return meta


class _StorageHoldingRemovals(FilesystemStorage):
    """Holds every object removal at its start until the test releases it."""

    def __init__(self):
        super().__init__()
        self.removing = threading.Event()
        self.release = threading.Event()

    def delete_object(self, uri: str):
        self.removing.set()
        if not self.release.wait(WAIT_TIMEOUT):
            raise AssertionError("the removal was never released")
        return super().delete_object(uri)


class _StorageHoldingTheFirstMetaWrite(FilesystemStorage):
    """Holds the first meta write at its start until the test releases it; later writes are not held."""

    def __init__(self):
        super().__init__()
        self.writing = threading.Event()
        self.release = threading.Event()
        self._first_write = threading.Lock()

    def update_meta(self, uri: str, meta: dict, replace: bool):
        if self._first_write.acquire(blocking=False):
            self.writing.set()
            if not self.release.wait(WAIT_TIMEOUT):
                raise AssertionError("the meta write was never released")
        return super().update_meta(uri, meta, replace)


class _StorageWithoutPresenceCheck(FilesystemStorage):
    """A storage provider that cannot tell whether an object exists."""

    def object_exists(self, uri: str) -> bool:
        return StorageSpec.object_exists(self, uri)


class _StorageRefusingMetaUpdates(FilesystemStorage):
    """Fails every meta update of the jobs named in ``refused_uris``."""

    def __init__(self):
        super().__init__()
        self.refused_uris = set()

    def update_meta(self, uri: str, meta: dict, replace: bool):
        if uri in self.refused_uris:
            raise StorageException(f"cannot update the meta of {uri}")
        return super().update_meta(uri, meta, replace)


def _manager_on(storage, tmp_path, monkeypatch):
    monkeypatch.delenv("NVFL_JOB_STORE_ROOT", raising=False)
    manager = SimpleJobDefManager(uri_root=str(tmp_path / "jobs"))
    monkeypatch.setattr(manager, "_get_job_store", lambda fl_ctx: storage)
    return manager


@pytest.fixture
def fl_ctx():
    return FLContext()


@pytest.fixture
def manager(tmp_path, monkeypatch):
    return _manager_on(FilesystemStorage(), tmp_path, monkeypatch)


def _new_job(manager, fl_ctx):
    return manager.create({}, b"job content", fl_ctx)[JobMetaKey.JOB_ID.value]


def _stored_meta(manager, job_id, fl_ctx):
    return manager.get_job(job_id, fl_ctx).meta


def _race(*calls):
    """Run the calls on threads that are released together; returns their results in the order of the calls."""
    start = threading.Barrier(len(calls))
    results = [None] * len(calls)

    def run(position, call):
        start.wait(WAIT_TIMEOUT)
        results[position] = call()

    with ThreadGroup() as workers:
        for position, call in enumerate(calls):
            workers.start(run, position, call)
    return results


def test_job_store_root_of_the_environment_can_be_listed_before_a_job_is_stored(tmp_path, monkeypatch, fl_ctx):
    monkeypatch.setenv("NVFL_JOB_STORE_ROOT", str(tmp_path / "store" / "jobs"))
    manager = SimpleJobDefManager(uri_root=str(tmp_path / "configured"))
    monkeypatch.setattr(manager, "_get_job_store", lambda fl_ctx: FilesystemStorage())

    assert manager.get_all_jobs(fl_ctx) == []
    job_id = _new_job(manager, fl_ctx)
    assert manager.job_uri(job_id) == str(tmp_path / "store" / "jobs" / job_id)
    assert [job.job_id for job in manager.get_all_jobs(fl_ctx)] == [job_id]


@pytest.mark.parametrize("named_by", ["default", "argument", "environment"])
def test_job_store_is_kept_only_where_its_storage_keeps_it(named_by, tmp_path, monkeypatch, fl_ctx):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NVFL_JOB_STORE_ROOT", raising=False)
    named = tmp_path / "named" / "jobs"
    if named_by == "environment":
        monkeypatch.setenv("NVFL_JOB_STORE_ROOT", str(named))
    manager = SimpleJobDefManager(uri_root=str(named)) if named_by == "argument" else SimpleJobDefManager()
    # The storage keeps its objects below its own root: the job store path names no folder of the host.
    storage = FilesystemStorage(root_dir=str(tmp_path / "store"))
    monkeypatch.setattr(manager, "_get_job_store", lambda fl_ctx: storage)

    with manager.lock_job_store(fl_ctx):
        assert manager.get_all_jobs(fl_ctx) == []
        job_id = _new_job(manager, fl_ctx)
        assert [job.job_id for job in manager.get_all_jobs(fl_ctx)] == [job_id]

    assert os.listdir(tmp_path) == ["store"]
    assert [stored.name for stored in (tmp_path / "store").rglob(job_id)] == [job_id]


def test_job_store_is_locked_for_one_manager_at_a_time(tmp_path, monkeypatch, fl_ctx):
    # Two server processes, each with a manager and a storage of its own, are configured with one job store.
    first = _manager_on(FilesystemStorage(), tmp_path, monkeypatch)
    second = _manager_on(FilesystemStorage(), tmp_path, monkeypatch)
    job_id = _new_job(first, fl_ctx)

    held = first.lock_job_store(fl_ctx)
    try:
        with pytest.raises(StorageLockHeld) as refused:
            second.lock_job_store(fl_ctx)
        assert refused.value.path == os.path.realpath(first.uri_root)
    finally:
        held.close()
    second.lock_job_store(fl_ctx).close()

    # The lock is no job, and it is not kept where the jobs are.
    assert [job.job_id for job in second.get_all_jobs(fl_ctx)] == [job_id]
    assert os.listdir(first.uri_root) == [job_id]


def test_job_store_that_is_the_root_of_its_storage_is_locked_in_that_root(tmp_path, monkeypatch, fl_ctx):
    root = tmp_path / "mount" / "store"

    def manager_on_root():
        storage = FilesystemStorage(root_dir=str(root), uri_root=str(tmp_path / "jobs"))
        return _manager_on(storage, tmp_path, monkeypatch)

    first, second = manager_on_root(), manager_on_root()
    job_id = _new_job(first, fl_ctx)

    with first.lock_job_store(fl_ctx):
        with pytest.raises(StorageLockHeld):
            second.lock_job_store(fl_ctx)
        # The root is the one folder that the two processes share: the lock is in it, and it is no job.
        assert os.listdir(tmp_path / "mount") == ["store"]
        assert [job.job_id for job in second.get_all_jobs(fl_ctx)] == [job_id]


def test_job_store_is_locked_before_a_job_is_stored(tmp_path, monkeypatch, fl_ctx):
    storage = FilesystemStorage(root_dir=str(tmp_path / "store"))
    manager = _manager_on(storage, tmp_path, monkeypatch)
    # The storage keeps its objects below its own root, where no job has created the jobs path.
    assert list((tmp_path / "store").iterdir()) == []

    with manager.lock_job_store(fl_ctx):
        assert manager.get_all_jobs(fl_ctx) == []
        job_id = _new_job(manager, fl_ctx)
        assert [job.job_id for job in manager.get_all_jobs(fl_ctx)] == [job_id]


def test_job_store_is_not_locked_by_a_storage_that_takes_no_lock(tmp_path, monkeypatch, fl_ctx):
    class StorageWithoutLock(FilesystemStorage):
        lock_path = StorageSpec.lock_path

    manager = _manager_on(StorageWithoutLock(), tmp_path, monkeypatch)

    assert manager.lock_job_store(fl_ctx) is None
    assert JobDefManagerSpec.lock_job_store(manager, fl_ctx) is None


def test_scan_skips_job_deleted_after_listing(tmp_path, monkeypatch, fl_ctx):
    storage = _StorageLosingAJobAfterListing()
    manager = _manager_on(storage, tmp_path, monkeypatch)
    kept = sorted(_new_job(manager, fl_ctx) for _ in range(2))
    storage.lost_uri = manager.job_uri(_new_job(manager, fl_ctx))

    scheduled = manager.get_jobs_to_schedule(fl_ctx)

    assert storage.lost_uri in storage.listed
    assert sorted(job.job_id for job in scheduled) == kept


def test_scan_skips_unreadable_meta(manager, fl_ctx, caplog):
    kept = sorted(_new_job(manager, fl_ctx) for _ in range(2))
    unreadable = _new_job(manager, fl_ctx)
    with open(os.path.join(manager.job_uri(unreadable), META), "w") as f:
        f.write("{not json")

    with caplog.at_level(logging.WARNING):
        scans = [manager.get_jobs_to_schedule(fl_ctx), manager.get_all_jobs(fl_ctx)]

    assert [sorted(job.job_id for job in jobs) for jobs in scans] == [kept, kept]
    assert len([record for record in caplog.records if unreadable in record.getMessage()]) == 1


@pytest.mark.parametrize("stored_meta", ["{not json", "{}", "null", "[1]", "5"])
def test_scan_all_jobs_names_the_stored_jobs_whose_meta_cannot_be_read(manager, fl_ctx, caplog, stored_meta):
    kept = sorted(_new_job(manager, fl_ctx) for _ in range(2))
    unreadable = sorted(_new_job(manager, fl_ctx) for _ in range(2))
    for job_id in unreadable:
        with open(os.path.join(manager.job_uri(job_id), META), "w") as f:
            f.write(stored_meta)

    with caplog.at_level(logging.WARNING):
        jobs, unreadable_job_ids = manager.scan_all_jobs(fl_ctx)
        listed = manager.get_all_jobs(fl_ctx)

    assert sorted(job.job_id for job in jobs) == kept
    assert sorted(unreadable_job_ids) == unreadable
    assert sorted(job.job_id for job in listed) == kept
    for job_id in unreadable:
        assert len([record for record in caplog.records if job_id in record.getMessage()]) == 1


def test_scan_all_jobs_does_not_name_a_job_deleted_after_the_listing(tmp_path, monkeypatch, fl_ctx):
    storage = _StorageLosingAJobAfterListing()
    manager = _manager_on(storage, tmp_path, monkeypatch)
    kept = _new_job(manager, fl_ctx)
    storage.lost_uri = manager.job_uri(_new_job(manager, fl_ctx))

    jobs, unreadable_job_ids = manager.scan_all_jobs(fl_ctx)

    assert storage.lost_uri in storage.listed
    assert [job.job_id for job in jobs] == [kept]
    assert unreadable_job_ids == []


def test_scan_all_jobs_names_a_job_left_out_when_the_store_cannot_tell_whether_it_exists(tmp_path, monkeypatch, fl_ctx):
    storage = _StorageLosingAJobAfterListing()
    monkeypatch.setattr(storage, "object_exists", lambda uri: StorageSpec.object_exists(storage, uri))
    manager = _manager_on(storage, tmp_path, monkeypatch)
    kept, lost = _new_job(manager, fl_ctx), _new_job(manager, fl_ctx)
    storage.lost_uri = manager.job_uri(lost)

    jobs, unreadable_job_ids = manager.scan_all_jobs(fl_ctx)

    assert [job.job_id for job in jobs] == [kept]
    assert unreadable_job_ids == [lost]


def test_scan_survives_a_job_deleted_before_it_is_tagged(tmp_path, monkeypatch, fl_ctx):
    storage = _StorageLosingAJobAfterItsMetaIsRead()
    manager = _manager_on(storage, tmp_path, monkeypatch)
    queued = _new_job(manager, fl_ctx)
    finished = _new_job(manager, fl_ctx)
    assert manager.transition_status(finished, RunStatus.SUBMITTED, RunStatus.FINISHED_ABORTED, fl_ctx)
    storage.lost_uri = manager.job_uri(finished)

    scheduled = manager.get_jobs_to_schedule(fl_ctx)

    assert [job.job_id for job in scheduled] == [queued]
    assert not os.path.exists(storage.lost_uri)


def test_scan_does_not_tag_a_job_that_is_being_deleted(tmp_path, monkeypatch, fl_ctx):
    storage = _StorageHoldingRemovals()
    manager = _manager_on(storage, tmp_path, monkeypatch)
    finished = _new_job(manager, fl_ctx)
    assert manager.transition_status(finished, RunStatus.SUBMITTED, RunStatus.FINISHED_ABORTED, fl_ctx)
    files_before_removal = sorted(os.listdir(manager.job_uri(finished)))

    with ThreadGroup(storage.release) as workers:
        workers.start(manager.delete, finished, fl_ctx)
        assert storage.removing.wait(WAIT_TIMEOUT)
        assert manager.get_jobs_to_schedule(fl_ctx) == []
        assert sorted(os.listdir(manager.job_uri(finished))) == files_before_removal
        storage.release.set()

    assert not os.path.exists(manager.job_uri(finished))


def test_delete_and_claim_have_one_winner(manager, fl_ctx):
    def delete():
        return manager.delete(job_id, fl_ctx, unless_status=ACTIVE)

    def claim():
        return manager.transition_status(job_id, RunStatus.SUBMITTED, RunStatus.DISPATCHED, fl_ctx)

    for round_number in range(200):
        job_id = _new_job(manager, fl_ctx)

        # The call that reaches the start line last runs first, so each side gets the head start in turn.
        if round_number % 2:
            deleted, claimed = _race(delete, claim)
        else:
            claimed, deleted = _race(claim, delete)

        assert (deleted, claimed) in ((True, False), (False, True))
        if claimed:
            assert _stored_meta(manager, job_id, fl_ctx)[STATUS] == RunStatus.DISPATCHED.value
        else:
            assert not os.path.exists(manager.job_uri(job_id))


def test_delete_is_refused_for_a_status_the_caller_excludes(manager, fl_ctx):
    job_id = _new_job(manager, fl_ctx)
    assert manager.transition_status(job_id, RunStatus.SUBMITTED, RunStatus.DISPATCHED, fl_ctx)

    assert manager.delete(job_id, fl_ctx, unless_status=ACTIVE) is False
    assert _stored_meta(manager, job_id, fl_ctx)[STATUS] == RunStatus.DISPATCHED.value

    assert manager.transition_status(job_id, ACTIVE, RunStatus.FINISHED_ABORTED, fl_ctx)
    assert manager.delete(job_id, fl_ctx, unless_status=ACTIVE) is True
    assert manager.get_job(job_id, fl_ctx) is None
    assert manager.delete(job_id, fl_ctx) is False


def test_transition_status_of_a_missing_job_returns_false(manager, fl_ctx):
    never_stored = new_job_id()
    deleted = _new_job(manager, fl_ctx)
    assert manager.delete(deleted, fl_ctx) is True

    for job_id in (never_stored, deleted):
        assert manager.transition_status(job_id, RunStatus.SUBMITTED, RunStatus.DISPATCHED, fl_ctx) is False
        assert not os.path.exists(manager.job_uri(job_id))


def test_update_meta_false_for_missing_job(manager, fl_ctx):
    job_id = _new_job(manager, fl_ctx)
    job = manager.get_job(job_id, fl_ctx)
    assert manager.delete(job_id, fl_ctx) is True

    assert manager.update_meta(job_id, {SCHEDULE_COUNT: 1}, fl_ctx) is False
    assert manager.refresh_meta(job, [SCHEDULE_COUNT], fl_ctx) is False
    assert manager.refresh_meta(job, None, fl_ctx) is False
    assert not os.path.exists(manager.job_uri(job_id))


def test_delete_does_not_hold_the_meta_lock_during_removal(tmp_path, monkeypatch, fl_ctx):
    storage = _StorageHoldingRemovals()
    manager = _manager_on(storage, tmp_path, monkeypatch)
    lock = manager._meta_lock = ObservedLock(manager._meta_lock)
    removed, other = _new_job(manager, fl_ctx), _new_job(manager, fl_ctx)
    results = {}

    def delete():
        results["deleted"] = manager.delete(removed, fl_ctx)

    def claim_other():
        results["other_claimed"] = manager.transition_status(other, RunStatus.SUBMITTED, RunStatus.DISPATCHED, fl_ctx)

    with ThreadGroup(storage.release) as workers:
        workers.start(delete)
        assert storage.removing.wait(WAIT_TIMEOUT)
        workers.start(claim_other)
        wait_for(lambda: "other_claimed" in results or lock.blocked.is_set())
        assert not lock.blocked.is_set(), "a write of another job waited for the removal"
        assert results["other_claimed"] is True

        assert manager.transition_status(removed, RunStatus.SUBMITTED, RunStatus.DISPATCHED, fl_ctx) is False
        assert manager.update_meta(removed, {SCHEDULE_COUNT: 1}, fl_ctx) is False
        assert manager.delete(removed, fl_ctx) is False
        storage.release.set()

    assert results["deleted"] is True
    assert manager.get_job(removed, fl_ctx) is None
    assert _stored_meta(manager, other, fl_ctx)[STATUS] == RunStatus.DISPATCHED.value


@pytest.mark.parametrize(
    "meta_keys", [[SCHEDULE_COUNT], [SCHEDULE_COUNT, STATUS], None], ids=["schedule_keys", "status_key", "all_keys"]
)
def test_meta_refresh_cannot_undo_a_status_transition(manager, fl_ctx, meta_keys):
    job_id = _new_job(manager, fl_ctx)
    stale_job = manager.get_job(job_id, fl_ctx)
    assert manager.transition_status(job_id, RunStatus.SUBMITTED, RunStatus.FINISHED_ABORTED, fl_ctx)
    stale_job.meta[SCHEDULE_COUNT] = 3

    refreshed = manager.refresh_meta(stale_job, meta_keys, fl_ctx)

    stored = _stored_meta(manager, job_id, fl_ctx)
    assert stale_job.meta[STATUS] == RunStatus.SUBMITTED.value
    assert stored[STATUS] == RunStatus.FINISHED_ABORTED.value
    assert stored[SCHEDULE_COUNT] == 3
    assert refreshed is True


def test_transition_status_is_compare_and_set(manager, fl_ctx):
    job_id = _new_job(manager, fl_ctx)
    submitted = _stored_meta(manager, job_id, fl_ctx)

    refused = manager.transition_status(
        job_id, RunStatus.DISPATCHED, RunStatus.RUNNING, fl_ctx, extra_meta={DEPLOY_DETAIL: ["site-1: OK"]}
    )
    assert refused is False
    assert _stored_meta(manager, job_id, fl_ctx) == submitted

    claimed = manager.transition_status(
        job_id, RunStatus.SUBMITTED, RunStatus.DISPATCHED, fl_ctx, extra_meta={SCHEDULE_COUNT: 2, DEPLOY_DETAIL: None}
    )
    assert claimed is True
    assert _stored_meta(manager, job_id, fl_ctx) == {
        **submitted,
        STATUS: RunStatus.DISPATCHED.value,
        SCHEDULE_COUNT: 2,
        DEPLOY_DETAIL: None,
    }

    assert manager.transition_status(job_id, ACTIVE, RunStatus.FINISHED_ABORTED, fl_ctx) is True
    assert _stored_meta(manager, job_id, fl_ctx)[STATUS] == RunStatus.FINISHED_ABORTED.value

    assert manager.transition_status(job_id, ACTIVE, RunStatus.FINISHED_COMPLETED, fl_ctx) is False
    assert _stored_meta(manager, job_id, fl_ctx)[STATUS] == RunStatus.FINISHED_ABORTED.value


@pytest.mark.parametrize(
    "expected, new, extra_meta",
    [
        (RunStatus.DISPATCHED, RunStatus.SUBMITTED, None),
        (RunStatus.FINISHED_ABORTED, RunStatus.FINISHED_COMPLETED, None),
        ((RunStatus.RUNNING, RunStatus.FINISHED_ABNORMAL), RunStatus.FINISHED_COMPLETED, None),
        (RunStatus.SUBMITTED, "NOT_A_STATUS", None),
        (RunStatus.SUBMITTED, RunStatus.DISPATCHED, {STATUS: RunStatus.RUNNING.value}),
        (RunStatus.SUBMITTED, RunStatus.DISPATCHED, {START_TIME: "2026-01-01T00:00:00+00:00"}),
    ],
    ids=["back_to_submitted", "from_terminal", "from_any_terminal", "unknown_status", "status_key", "start_time_key"],
)
def test_transition_status_rejects_invalid_arguments(manager, fl_ctx, expected, new, extra_meta):
    job_id = _new_job(manager, fl_ctx)
    submitted = _stored_meta(manager, job_id, fl_ctx)

    with pytest.raises(ValueError):
        manager.transition_status(job_id, expected, new, fl_ctx, extra_meta=extra_meta)

    assert _stored_meta(manager, job_id, fl_ctx) == submitted


@pytest.mark.parametrize(
    "key", [JobMetaKey.JOB_ID, JobMetaKey.STATUS, JobMetaKey.START_TIME, JobMetaKey.DURATION], ids=lambda key: key.value
)
def test_update_meta_rejects_status_owned_keys(manager, fl_ctx, key):
    job_id = _new_job(manager, fl_ctx)
    submitted = _stored_meta(manager, job_id, fl_ctx)

    for spelling in (key, key.value):
        with pytest.raises(ValueError):
            manager.update_meta(job_id, {SCHEDULE_COUNT: 1, spelling: RunStatus.RUNNING.value}, fl_ctx)

    assert _stored_meta(manager, job_id, fl_ctx) == submitted


def test_status_transition_waits_for_a_meta_write_in_flight(tmp_path, monkeypatch, fl_ctx):
    storage = _StorageHoldingTheFirstMetaWrite()
    manager = _manager_on(storage, tmp_path, monkeypatch)
    job_id = _new_job(manager, fl_ctx)
    lock = manager._meta_lock = ObservedLock(manager._meta_lock)
    results = {}

    def store_deploy_detail():
        results["deploy_stored"] = manager.update_meta(job_id, {DEPLOY_DETAIL: ["site-1: OK"]}, fl_ctx)

    def claim():
        results["claimed"] = manager.transition_status(
            job_id, RunStatus.SUBMITTED, RunStatus.DISPATCHED, fl_ctx, extra_meta={SCHEDULE_COUNT: 1}
        )

    with ThreadGroup(storage.release) as workers:
        workers.start(store_deploy_detail)
        assert storage.writing.wait(WAIT_TIMEOUT)
        workers.start(claim)
        wait_for(lambda: "claimed" in results or lock.blocked.is_set())
        # A transition that went ahead read the meta that the write in flight is about to replace.
        assert lock.blocked.is_set() and results == {}, "a status transition did not wait for the meta write"
        storage.release.set()

    assert results == {"deploy_stored": True, "claimed": True}
    stored = _stored_meta(manager, job_id, fl_ctx)
    assert stored[DEPLOY_DETAIL] == ["site-1: OK"]
    assert stored[STATUS] == RunStatus.DISPATCHED.value
    assert stored[SCHEDULE_COUNT] == 1


def test_concurrent_meta_writers_lose_nothing(manager, fl_ctx):
    for _ in range(100):
        job_id = _new_job(manager, fl_ctx)

        deploy_stored, history_stored, claimed = _race(
            lambda: manager.update_meta(job_id, {DEPLOY_DETAIL: ["site-1: OK"]}, fl_ctx),
            lambda: manager.update_meta(job_id, {SCHEDULE_HISTORY: ["scheduled"]}, fl_ctx),
            lambda: manager.transition_status(
                job_id, RunStatus.SUBMITTED, RunStatus.DISPATCHED, fl_ctx, extra_meta={SCHEDULE_COUNT: 1}
            ),
        )

        assert (deploy_stored, history_stored, claimed) == (True, True, True)
        stored = _stored_meta(manager, job_id, fl_ctx)
        assert stored[DEPLOY_DETAIL] == ["site-1: OK"]
        assert stored[SCHEDULE_HISTORY] == ["scheduled"]
        assert stored[SCHEDULE_COUNT] == 1
        assert stored[STATUS] == RunStatus.DISPATCHED.value


def test_running_write_cannot_follow_terminal_status(manager, fl_ctx):
    job_id = _new_job(manager, fl_ctx)
    assert manager.transition_status(job_id, RunStatus.SUBMITTED, RunStatus.DISPATCHED, fl_ctx)
    assert manager.transition_status(job_id, ACTIVE, RunStatus.FINISHED_EXECUTION_EXCEPTION, fl_ctx)
    finished = _stored_meta(manager, job_id, fl_ctx)
    assert finished[STATUS] == RunStatus.FINISHED_EXECUTION_EXCEPTION.value

    assert manager.transition_status(job_id, RunStatus.DISPATCHED, RunStatus.RUNNING, fl_ctx) is False

    assert _stored_meta(manager, job_id, fl_ctx) == finished


def test_approvals_and_result_location_are_merged_into_the_stored_meta(manager, fl_ctx):
    job_id = _new_job(manager, fl_ctx)

    manager.set_approval(job_id, "reviewer-1", True, "fine", fl_ctx)
    manager.set_approval(job_id, "reviewer-2", False, "not yet", fl_ctx)
    job = manager.set_results_uri(job_id, "/results/job", fl_ctx)

    assert job.meta[JobMetaKey.APPROVALS.value] == {"reviewer-1": [True, "fine"], "reviewer-2": [False, "not yet"]}
    assert job.meta[JobMetaKey.RESULT_LOCATION.value] == "/results/job"
    assert job.meta[STATUS] == RunStatus.SUBMITTED.value
    assert manager.set_approval(new_job_id(), "reviewer-1", True, "fine", fl_ctx) is None
    assert manager.set_results_uri(new_job_id(), "/results/job", fl_ctx) is None


def test_unconfirmed_missing_job_raises(tmp_path, monkeypatch, fl_ctx):
    manager = _manager_on(_StorageWithoutPresenceCheck(), tmp_path, monkeypatch)
    job_id = new_job_id()

    with pytest.raises(StorageException):
        manager.transition_status(job_id, RunStatus.SUBMITTED, RunStatus.DISPATCHED, fl_ctx)
    with pytest.raises(StorageException):
        manager.update_meta(job_id, {SCHEDULE_COUNT: 1}, fl_ctx)
    with pytest.raises(StorageException):
        manager.delete(job_id, fl_ctx)


def test_running_start_time_is_utc_aware(manager, fl_ctx):
    job_id = _new_job(manager, fl_ctx)
    assert manager.transition_status(job_id, RunStatus.SUBMITTED, RunStatus.DISPATCHED, fl_ctx)
    assert _stored_meta(manager, job_id, fl_ctx)[START_TIME] == ""

    assert manager.transition_status(job_id, RunStatus.DISPATCHED, RunStatus.RUNNING, fl_ctx)

    start_time = datetime.datetime.fromisoformat(_stored_meta(manager, job_id, fl_ctx)[START_TIME])
    assert start_time.utcoffset() == datetime.timedelta(0)


def test_abandoned_has_no_duration(manager, fl_ctx):
    abandoned, aborted = _new_job(manager, fl_ctx), _new_job(manager, fl_ctx)
    for job_id in (abandoned, aborted):
        assert manager.transition_status(job_id, RunStatus.SUBMITTED, RunStatus.DISPATCHED, fl_ctx)
        assert manager.transition_status(job_id, RunStatus.DISPATCHED, RunStatus.RUNNING, fl_ctx)
    unset_duration = _stored_meta(manager, abandoned, fl_ctx)[DURATION]

    assert manager.transition_status(abandoned, ACTIVE, RunStatus.ABANDONED, fl_ctx)
    assert manager.transition_status(aborted, ACTIVE, RunStatus.FINISHED_ABORTED, fl_ctx)

    assert _stored_meta(manager, abandoned, fl_ctx)[STATUS] == RunStatus.ABANDONED.value
    assert _stored_meta(manager, abandoned, fl_ctx)[DURATION] == unset_duration
    assert _stored_meta(manager, aborted, fl_ctx)[DURATION] != unset_duration


@pytest.mark.parametrize("job_id", ["job-1", "simulate_job", "C2564481-536A-4548-8DFA-CF183A3652A1", 7])
def test_create_requires_uuid_job_id(manager, fl_ctx, job_id):
    source = _new_job(manager, fl_ctx)

    with pytest.raises(ValueError):
        manager.create({JOB_ID: job_id}, b"job content", fl_ctx)
    with pytest.raises(ValueError):
        manager.clone(source, {JOB_ID: job_id}, fl_ctx)

    assert [job.job_id for job in manager.get_all_jobs(fl_ctx)] == [source]


def test_create_and_clone_store_a_given_uuid_job_id_and_generate_a_missing_one(manager, fl_ctx):
    given, given_for_clone = new_job_id(), new_job_id()

    created = manager.create({JOB_ID: given}, b"job content", fl_ctx)[JOB_ID]
    generated = manager.create({}, b"job content", fl_ctx)[JOB_ID]
    cloned = manager.clone(given, {JOB_ID: given_for_clone}, fl_ctx)[JOB_ID]
    generated_for_clone = manager.clone(given, {}, fl_ctx)[JOB_ID]

    assert (created, cloned) == (given, given_for_clone)
    assert is_valid_job_id(generated) and is_valid_job_id(generated_for_clone)
    assert len({given, given_for_clone, generated, generated_for_clone}) == 4
    for job_id in (given, given_for_clone, generated, generated_for_clone):
        stored = _stored_meta(manager, job_id, fl_ctx)
        assert stored[JOB_ID] == job_id
        assert stored[STATUS] == RunStatus.SUBMITTED.value


def test_clone_stores_the_content_format_of_its_source(tmp_path, monkeypatch, fl_ctx):
    storage = FilesystemStorage()
    manager = _manager_on(storage, tmp_path, monkeypatch)
    current = _new_job(manager, fl_ctx)
    legacy = new_job_id()
    storage.create_object(
        manager.job_uri(legacy),
        fobs.dumps({JobDataKey.JOB_DATA.value: b"job content"}),
        {JOB_ID: legacy, STATUS: RunStatus.FINISHED_COMPLETED.value},
    )

    current_clone = manager.clone(current, {STORAGE_FORMAT: "not a format"}, fl_ctx)
    legacy_clone = manager.clone(legacy, {STORAGE_FORMAT: 2}, fl_ctx)

    assert current_clone[STORAGE_FORMAT] == _stored_meta(manager, current, fl_ctx)[STORAGE_FORMAT]
    assert STORAGE_FORMAT not in legacy_clone
    for clone in (current_clone, legacy_clone):
        assert _stored_meta(manager, clone[JOB_ID], fl_ctx) == clone
        assert manager.get_content(clone, fl_ctx) == b"job content"


def test_stored_job_with_invalid_id_is_never_scheduled(tmp_path, monkeypatch, fl_ctx, caplog):
    storage = FilesystemStorage()
    manager = _manager_on(storage, tmp_path, monkeypatch)
    valid = _new_job(manager, fl_ctx)
    invalid = "job-1"
    storage.create_object(
        manager.job_uri(invalid), b"job content", {JOB_ID: invalid, STATUS: RunStatus.SUBMITTED.value}
    )

    with caplog.at_level(logging.WARNING):
        scans = [manager.get_jobs_to_schedule(fl_ctx) for _ in range(3)]

    assert [[job.job_id for job in jobs] for jobs in scans] == [[valid]] * 3
    stored = _stored_meta(manager, invalid, fl_ctx)
    assert stored[STATUS] == RunStatus.FINISHED_CANT_SCHEDULE.value
    [history] = stored[SCHEDULE_HISTORY]
    assert history.endswith(": invalid job id")
    assert len([record for record in caplog.records if invalid in record.getMessage()]) == 1
    assert _stored_meta(manager, valid, fl_ctx)[STATUS] == RunStatus.SUBMITTED.value


def test_scheduling_goes_on_when_a_job_with_an_invalid_id_cannot_be_ended(tmp_path, monkeypatch, fl_ctx, caplog):
    storage = _StorageRefusingMetaUpdates()
    manager = _manager_on(storage, tmp_path, monkeypatch)
    valid = _new_job(manager, fl_ctx)
    invalid = "job-1"
    storage.create_object(
        manager.job_uri(invalid), b"job content", {JOB_ID: invalid, STATUS: RunStatus.SUBMITTED.value}
    )
    storage.refused_uris.add(manager.job_uri(invalid))

    with caplog.at_level(logging.WARNING):
        scans = [manager.get_jobs_to_schedule(fl_ctx) for _ in range(3)]

    assert [[job.job_id for job in jobs] for jobs in scans] == [[valid]] * 3
    assert _stored_meta(manager, invalid, fl_ctx)[STATUS] == RunStatus.SUBMITTED.value
    assert len([record for record in caplog.records if invalid in record.getMessage()]) == 1


def test_stored_job_whose_meta_names_another_id_is_never_scheduled(tmp_path, monkeypatch, fl_ctx):
    storage = FilesystemStorage()
    manager = _manager_on(storage, tmp_path, monkeypatch)
    valid, mismatched = _new_job(manager, fl_ctx), new_job_id()
    storage.create_object(
        manager.job_uri(mismatched), b"job content", {JOB_ID: "job-1", STATUS: RunStatus.SUBMITTED.value}
    )

    scheduled = manager.get_jobs_to_schedule(fl_ctx)

    assert [job.job_id for job in scheduled] == [valid]
    assert storage.get_meta(manager.job_uri(mismatched))[STATUS] == RunStatus.FINISHED_CANT_SCHEDULE.value
