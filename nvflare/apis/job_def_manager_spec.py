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

from abc import ABC, abstractmethod
from collections.abc import Collection
from typing import Any

from nvflare.apis.fl_component import FLComponent
from nvflare.apis.fl_context import FLContext
from nvflare.apis.job_def import Job, RunStatus, SubmitRecordState


class JobDefManagerSpec(FLComponent, ABC):
    """Job Definition Management API."""

    def job_exists(self, jid: str, fl_ctx: FLContext) -> bool:
        """Return authoritative job presence for interrupted log deletion.

        Custom managers may implement this optional method using a storage
        provider's authoritative presence check. Return a bool only when the
        result is certain; propagate storage errors. Until implemented,
        deletion recovery keeps staged logs and the intent marker for review.
        """
        raise NotImplementedError("authoritative job presence is not supported by this JobDefManager")

    def lock_job_store(self, fl_ctx: FLContext):
        """Takes the job store for the calling process alone.

        The server calls it once when it starts, before it reads or changes a stored job: a server changes
        the jobs that it finds unfinished, so two live server processes must not work on one job store.
        Optional. A manager that does not implement it takes no lock.

        Args:
            fl_ctx (FLContext): FLContext information

        Returns:
            the lock: the job store is given up when the ``close()`` of the lock is called and when the
            process ends. None when the manager takes no lock.

        Raises:
            StorageLockHeld: another process has the job store
            StorageException: the job store cannot be locked
        """
        return None

    @abstractmethod
    def create(self, meta: dict, uploaded_content: str | bytes, fl_ctx: FLContext) -> dict[str, Any]:
        """Create a new job permanently.

        The caller must have validated the content already and created initial meta. Receives bytes of uploaded folder,
        uploading to permanent store, create unique Job ID (jid) and return meta.

        Args:
            meta: caller-provided meta info. A job ID in it becomes the ID of the new job and must be a valid
                job ID (see ``nvflare.apis.job_def.is_valid_job_id``); without one a new job ID is created.
            uploaded_content: data of the job definition: data bytes or file name that contains the data bytes
            fl_ctx (FLContext): FLContext information

        Returns:
            A dict containing meta info. Additional meta info are added, especially
            a unique Job ID (jid) which has been created.

        Raises:
            ValueError: if the meta has a job ID that is not a valid job ID
        """
        pass

    def get_job_content_hash(self, uploaded_content: str | bytes) -> str:
        """Compute the canonical content hash for uploaded job content.

        The hash is based on sorted real job file paths and bytes, excluding volatile
        submit signing artifacts. It is stable across repeated signed uploads of the
        same job content.
        """
        raise NotImplementedError("job content hashing is not supported by this JobDefManager")

    def get_submit_record(self, study: str, submitter, submit_token: str, fl_ctx: FLContext) -> dict | None:
        """Get the persistent submit-token record for the scoped submit token."""
        raise NotImplementedError("submit-token records are not supported by this JobDefManager")

    @staticmethod
    def new_submit_record(
        study: str,
        submitter,
        submit_token: str,
        job_content_hash: str,
        job_name: str = "",
        job_folder_name: str = "",
        job_id: str = None,
        state: str = SubmitRecordState.CREATING.value,
    ) -> dict:
        """Build a submit-token record with a pre-generated job_id for reservation before job creation."""
        raise NotImplementedError("submit-token records are not supported by this JobDefManager")

    def create_submit_record(self, record: dict, fl_ctx: FLContext) -> bool:
        """Create a persistent submit-token record with no-overwrite semantics.

        Returns True when the record is created, False when a record already exists
        for the same study, submitter, and submit token.
        """
        raise NotImplementedError("submit-token records are not supported by this JobDefManager")

    def update_submit_record(self, record: dict, fl_ctx: FLContext) -> dict:
        """Replace the persistent submit-token record with updated metadata."""
        raise NotImplementedError("submit-token records are not supported by this JobDefManager")

    def mark_submit_records_job_deleted(self, job_id: str, deleted_by, fl_ctx: FLContext) -> list[dict]:
        """Mark submit-token records that reference a deleted job.

        Custom job managers that do not maintain submit-token records can keep the
        default no-op behavior for compatibility.
        """
        return []

    def get_job_by_submit_token(self, study: str, submitter, submit_token: str, fl_ctx: FLContext) -> Job | None:
        """Resolve a submit-token record to its referenced Job, if both exist."""
        raise NotImplementedError("submit-token records are not supported by this JobDefManager")

    @abstractmethod
    def clone(self, from_jid: str, meta: dict, fl_ctx: FLContext) -> dict[str, Any]:
        """Create a new job by cloning an existing job.

        Args:
            from_jid: the job to be cloned
            meta: meta info for the new job. A job ID in it becomes the ID of the new job and must be a valid
                job ID (see ``nvflare.apis.job_def.is_valid_job_id``); without one a new job ID is created.
            fl_ctx: FLContext info

        Returns:
            A dict containing meta info. Additional meta info are added, especially
            a unique Job ID (jid) which has been created.

        Raises:
            ValueError: if the meta has a job ID that is not a valid job ID
        """
        pass

    @abstractmethod
    def get_job(self, jid: str, fl_ctx: FLContext) -> Job:
        """Gets the Job object through the job ID.

        Args:
            jid (str): Job ID
            fl_ctx (FLContext): FLContext information

        Returns:
            A Job object
        """
        pass

    @abstractmethod
    def get_app(self, job: Job, app_name: str, fl_ctx: FLContext) -> bytes:
        """Get the contents of the specified app in bytes.

        Args:
            job: Job object
            app_name: name of the app to get
            fl_ctx (FLContext): FLContext information

        Returns:
            Content of the specified app in bytes
        """
        pass

    @abstractmethod
    def get_content(self, meta: dict, fl_ctx: FLContext) -> bytes | None:
        """Gets the entire uploaded content for a Job.

        Args:
            meta (dict): the meta info of the job
            fl_ctx (FLContext): FLContext information

        Returns:
            Uploaded content of the job in bytes
        """
        pass

    @abstractmethod
    def update_meta(self, jid: str, meta: dict, fl_ctx: FLContext) -> bool:
        """Merge ``meta`` into the stored meta of an existing Job.

        The keys that are written together with the job status (``job_id``, ``status``, ``start_time``,
        ``duration``) cannot be updated this way; see ``transition_status``.

        Args:
            jid (str): Job ID
            meta: dictionary of metadata for the job
            fl_ctx (FLContext): FLContext information

        Returns: True when the meta is stored; False when the job is confirmed missing or is being deleted

        Raises:
            ValueError: if ``meta`` has a key that is written together with the job status
            StorageException: if the store fails or cannot tell whether the job exists
        """
        pass

    @abstractmethod
    def refresh_meta(self, job: Job, meta_keys: list, fl_ctx: FLContext) -> bool:
        """Save the values that the job object has for the specified meta keys into the job store.

        The keys that are written together with the job status are skipped, so a job object that was read
        before a status change cannot undo that change.

        Args:
            job: job object
            meta_keys: meta keys to save; all keys of the job's meta when empty
            fl_ctx: FLContext

        Returns: True when the meta is stored; False when the job is confirmed missing or is being deleted
        """
        pass

    @abstractmethod
    def set_client_data(self, jid: str, data: bytes | str, client_name: str, data_type: str, fl_ctx: FLContext):
        """Save the provided data content for the specified job, client name and data type.

        Args:
            jid (str): Job ID
            data: data content, either as bytes or a string representing the file name that contains the data
            client_name (str): client name
            data_type (str): data type
            fl_ctx (FLContext): FLContext information

        """
        pass

    @abstractmethod
    def get_client_data(self, jid: str, client_name: str, data_type: str, fl_ctx: FLContext) -> bytes | None:
        """Get data content for the specified job, client name and data type.

        Args:
            jid (str): Job ID
            client_name (str): client name
            data_type (str): data type
            fl_ctx (FLContext): FLContext information

        Returns:
            data content

        """
        pass

    @abstractmethod
    def list_components(self, jid: str, fl_ctx: FLContext) -> list[str]:
        """Get list of all the components for the specified job.

        Args:
            jid (str): Job ID
            fl_ctx (FLContext): FLContext information

        Returns:
            list of components

        """
        pass

    @abstractmethod
    def transition_status(
        self,
        jid: str,
        expected: RunStatus | Collection[RunStatus],
        new: RunStatus,
        fl_ctx: FLContext,
        extra_meta: dict | None = None,
    ) -> bool:
        """Set the stored status of a Job to ``new`` only if it is one of ``expected``.

        The comparison and the write are one atomic step for all writers of the job's meta. The start time is
        stored with ``RUNNING``, and the duration with a finished status of a job that has a start time
        (except ``ABANDONED``, whose end time is unknown).

        Args:
            jid (str): Job ID
            expected: the status, or the statuses, the job must be in; never a finished status
            new (RunStatus): status to set; never ``SUBMITTED``
            fl_ctx (FLContext): FLContext information
            extra_meta: other meta to store in the same write; a value of None is stored as null

        Returns: True when the status is stored; False when nothing is stored because the stored status is not
            one of ``expected``, or the job is confirmed missing or is being deleted

        Raises:
            ValueError: if ``new`` is ``SUBMITTED``, ``expected`` has a finished status, or ``extra_meta`` has a
                key that is written together with the job status
            StorageException: if the store fails or cannot tell whether the job exists
        """
        pass

    @abstractmethod
    def get_jobs_to_schedule(self, fl_ctx: FLContext) -> list[Job]:
        """Get job candidates for scheduling.

        Args:
            fl_ctx: FL context

        Returns: list of jobs for scheduling

        """
        pass

    @abstractmethod
    def get_all_jobs(self, fl_ctx: FLContext) -> list[Job]:
        """Gets all Jobs in the system.

        Args:
            fl_ctx (FLContext): FLContext information

        Returns:
            A list of all jobs
        """
        pass

    @abstractmethod
    def get_jobs_by_status(self, run_status: RunStatus | list[RunStatus], fl_ctx: FLContext) -> list[Job]:
        """Gets Jobs of a specified status.

        Args:
            run_status: status to filter for: a single or a list of status values
            fl_ctx (FLContext): FLContext information

        Returns:
            A list of Jobs of the specified status
        """
        pass

    @abstractmethod
    def get_jobs_waiting_for_review(self, reviewer_name: str, fl_ctx: FLContext) -> list[Job]:
        """Gets Jobs waiting for review for the specified user.

        Args:
            reviewer_name (str): reviewer name
            fl_ctx (FLContext): FLContext information

        Returns:
            A list of Jobs waiting for review for the specified user.
        """
        pass

    @abstractmethod
    def set_approval(
        self, jid: str, reviewer_name: str, approved: bool, note: str, fl_ctx: FLContext
    ) -> dict[str, Any]:
        """Sets the approval for the specified user for a certain Job.

        Args:
            jid (str): job id
            reviewer_name (str): reviewer name
            approved (bool): whether job is approved
            note (str): any note message
            fl_ctx (FLContext): FLContext information

        Returns:
            A dictionary of Job metadata.
        """
        pass

    @abstractmethod
    def delete(self, jid: str, fl_ctx: FLContext, unless_status: Collection[RunStatus] = ()) -> bool:
        """Deletes the specified Job unless its stored status is one of ``unless_status``.

        The decision is atomic with ``transition_status``: once a deletion is decided, no status write of
        that job succeeds.

        Args:
            jid (str): Job ID
            fl_ctx (FLContext): FLContext information
            unless_status: statuses in which the job is kept

        Returns: True when the job is deleted; False when it is kept because of its status, is being deleted
            by another caller, or is confirmed missing
        """
        pass

    def save_job_outputs(self, jid: str, data: list[str], fl_ctx: FLContext) -> str | None:
        """Save the job's outputs to the job storage, as their own archive.

        The outputs are the files the job produced. The server names them in folders of hard links, which this
        method archives; the rest of the workspace is then saved with ``save_workspace`` without them, so each file
        is stored once. The folders hold links to the job's files: an implementation reads them and must not move or
        delete their contents. A full download sends both archives; an outputs-only download sends this one.
        Optional: an implementation that does not save it returns None, and the server then keeps the files in the
        workspace archive.

        Args:
            jid (str): Job ID
            data: folders whose files make up the archive, each at its path relative to the folder
            fl_ctx (FLContext): FLContext information

        Returns: location where the archive is saved at, or None when it is not saved
        """
        return None

    @abstractmethod
    def save_workspace(self, jid: str, data: bytes | str | list[str], fl_ctx: FLContext) -> str:
        """Save the job workspace to the job storage.

        Args:
            jid (str): Job ID
            data: Job workspace data; or name of data file; or list of file/dir names
            fl_ctx (FLContext): FLContext information

        Returns: location where the workspace is saved at

        """
        pass

    @abstractmethod
    def get_storage_component(self, jid: str, component: str, fl_ctx: FLContext):
        """Get the workspace data from the job storage.

        Args:
            jid (str): Job ID
            component: storage component name
            fl_ctx (FLContext): FLContext information

        """
        pass

    @abstractmethod
    def get_storage_for_download(
        self, jid: str, download_dir: str, component: str, download_file: str, fl_ctx: FLContext
    ):
        """Get the workspace data from the job storage.

        Args:
            jid (str): Job ID
            download_dir: download folder
            component: storage component name
            download_file: download file name
            fl_ctx (FLContext): FLContext information

        """
        pass
