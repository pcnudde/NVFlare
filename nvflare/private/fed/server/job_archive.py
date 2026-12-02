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

"""The workspace archive of a finished job, with its progress recorded in the job meta.

A job's workspace is archived in two steps. ``archive_workspace`` stores the job's folders in the job store and
records that in the job meta (``archive``: ``stored``). ``remove_archive_sources`` then removes the folders. Both
steps derive the folders from the job id, so a step that is repeated, by a retry or by another server process, works
on the same folders, and a job whose meta says ``stored`` is only cleaned up, never archived again from folders that
an earlier attempt may have partly removed.
"""

import io
import logging
import os
import posixpath
import shutil
import zipfile
from enum import Enum
from typing import Collection, Dict, List, Mapping, Set, Tuple

from nvflare.apis.client import ClientDictKey
from nvflare.apis.fl_constant import SiteType, WorkspaceConstants
from nvflare.apis.fl_context import FLContext
from nvflare.apis.job_def import ALL_SITES, Job, JobMetaKey
from nvflare.apis.job_def_manager_spec import JobDefManagerSpec
from nvflare.apis.workspace import Workspace
from nvflare.private.fed.server.job_outputs import link_job_outputs
from nvflare.private.fed.utils.fed_utils import extract_participants
from nvflare.private.fed.utils.job_cert_utils import remove_job_cert
from nvflare.security.logging import secure_format_exception

logger = logging.getLogger(__name__)


class ArchiveState(str, Enum):
    NONE = "none"
    STORED = "stored"  # the workspace is in the job store; its sources may still be on disk
    DONE = "done"
    SKIPPED = "skipped"
    FAILED = "failed"


def archive_meta(state: ArchiveState, detail: str = "") -> dict:
    """The job meta entry that records how far the workspace archive of a job got."""
    return {JobMetaKey.ARCHIVE.value: {"state": state.value, "detail": detail}}


def job_client_names(job_meta: Mapping) -> Set[str]:
    """The names of the clients that a job meta lists as the job's clients."""
    clients = job_meta.get(JobMetaKey.JOB_CLIENTS)
    if not isinstance(clients, list):
        return set()
    return {
        c.get(ClientDictKey.NAME) for c in clients if isinstance(c, dict) and isinstance(c.get(ClientDictKey.NAME), str)
    }


def _job_dirs(workspace: Workspace, job_id: str) -> List[str]:
    """The run, result, log and audit folder of the job, each path once."""
    return list(dict.fromkeys(workspace.get_job_archive_dirs(job_id)))


def _is_archive_source(path: str) -> bool:
    return os.path.isdir(path) and not os.path.islink(path)


def archive_source_dirs(workspace: Workspace, job_id: str) -> List[str]:
    """The folders of the job that are on disk now. A symbolic link is never one of them."""
    return [path for path in _job_dirs(workspace, job_id) if _is_archive_source(path)]


def archive_workspace(
    job_manager: JobDefManagerSpec, workspace: Workspace, job_id: str, client_names: Collection[str], fl_ctx: FLContext
) -> ArchiveState:
    """Stores the folders of a finished job in the job store and records it in the job meta.

    The folders are left on disk; ``remove_archive_sources`` removes them.

    Args:
        job_manager: the job store
        workspace: the server workspace
        job_id: the job
        client_names: the job's clients, whose streamed logs the server keeps in ``<client>/`` folders. When empty,
            the clients listed in the stored job meta are used.
        fl_ctx: FLContext

    Returns:
        ``ArchiveState.STORED``, or ``ArchiveState.SKIPPED`` when the job has no folder on disk.
    """
    job_dirs = _job_dirs(workspace, job_id)
    run_dir = job_dirs[0]
    # the archive is served by download_job; the job credential is dead and must not be in it
    if _is_archive_source(run_dir):
        remove_job_cert(run_dir)

    sources = []
    for path in job_dirs:
        if _is_archive_source(path):
            sources.append(path)
        else:
            logger.warning(f"Skipping unavailable workspace archive source for job {job_id}: {path}")
    if not sources:
        logger.warning(f"No workspace archive sources are available for finished job {job_id}")
        return ArchiveState.SKIPPED

    # the job's outputs are stored apart from the rest, so each file is stored once
    split = _save_job_outputs(job_manager, job_id, sources, client_names, fl_ctx)
    try:
        location = job_manager.save_workspace(job_id, split.rest_dirs if split else sources, fl_ctx)
    finally:
        if split:
            _remove_links(split, job_id)
    if job_manager.update_meta(job_id, archive_meta(ArchiveState.STORED), fl_ctx) is False:
        raise RuntimeError(f"cannot record the workspace archive of job {job_id}: the job is no longer stored")
    logger.debug(f"Workspace {sources} saved to {location}")
    return ArchiveState.STORED


def remove_archive_sources(workspace: Workspace, job_id: str) -> None:
    """Removes the folders of a job whose workspace archive is stored. A folder that is already gone is fine."""
    for path in archive_source_dirs(workspace, job_id):
        try:
            shutil.rmtree(path)
        except FileNotFoundError:
            logger.warning(f"Workspace archive source disappeared before cleanup for job {job_id}: {path}")


def _save_job_outputs(job_manager, job_id: str, ws_dirs: list, client_names: Collection[str], fl_ctx: FLContext):
    """Store the job's outputs as their own archive, and return the split for the workspace archive.

    The outputs and the rest of the workspace are named by folders of hard links beside the workspace folders,
    so each file is stored once and the workspace folders are never changed. The outputs are linked and stored
    first; the rest is then linked from a fresh walk, so a file created or replaced meanwhile is archived as it
    is. The job's meta records that the outputs are stored apart (``job_outputs_stored``), which downloads rely
    on. A retry rebuilds the links from the same files; a crash leaves only extra links behind.

    The outputs are the files the job produced: everything but the unchanged files of the server app deployed
    with it, its job files, and the server's logs and system files.

    Returns:
        The split, whose rest folders the workspace archive is built from; or None, in which case the workspace
        folders are archived whole.
    """
    if getattr(type(job_manager), "save_job_outputs", None) is JobDefManagerSpec.save_job_outputs:
        return None  # the job store does not store outputs apart
    split = None
    job = None
    recorded = False  # whether the record may have been set, even if setting it raised
    try:
        job = job_manager.get_job(job_id, fl_ctx)
        if not job:
            # its deployed app is unknown: store the workspace whole, and clear a record an earlier attempt may
            # have left
            logger.debug(f"Job {job_id} cannot be read; storing its workspace whole")
        else:
            split = link_job_outputs(
                ws_dirs, _deployed_files(job, fl_ctx), set(client_names) or job_client_names(job.meta)
            )
            if not split:
                logger.info(f"The outputs of job {job_id} are kept in its workspace archive")
            elif not job_manager.save_job_outputs(job_id, split.output_dirs, fl_ctx):
                logger.info(f"The job store did not save the outputs of job {job_id} apart")
            else:
                split.link_rest()
                # downloads rely on this record, not on listing components, to know the workspace lacks them
                recorded = True
                job_manager.update_meta(job_id, {JobMetaKey.JOB_OUTPUTS_STORED.value: True}, fl_ctx)
                logger.debug(f"{len(split.found)} outputs of job {job_id} saved")
                return split
    except Exception as e:
        logger.warning(f"Cannot save the outputs of job {job_id}: {secure_format_exception(e)}")
    if split:
        _remove_links(split, job_id)
    _clear_job_outputs_stored(job_manager, job, job_id, fl_ctx, recorded)
    return None


def _deployed_files(job: Job, fl_ctx: FLContext) -> Dict[str, Tuple[int, int]]:
    """Run-folder path -> (size, CRC-32) of each file deployed with the job's server app, read from the stored job.

    Raises when the app cannot be read: without this list, the job's own files would count as its outputs.
    """
    app_folder = WorkspaceConstants.APP_PREFIX + SiteType.SERVER
    for app_name, participants in job.get_deployment().items():
        sites = extract_participants(participants)
        if SiteType.SERVER in sites or any(s.upper() == ALL_SITES for s in sites):
            with zipfile.ZipFile(io.BytesIO(job.get_application(app_name, fl_ctx))) as z:
                return {
                    posixpath.join(app_folder, info.filename): (info.file_size, info.CRC)
                    for info in z.infolist()
                    if not info.is_dir()
                }
    return {}


def _clear_job_outputs_stored(job_manager, job, job_id: str, fl_ctx: FLContext, recorded: bool = False):
    # an earlier attempt stored outputs apart, or this one may have recorded it before failing; this attempt
    # archives the workspace whole, so downloads must not use that outputs archive. When the job could not be
    # read, clear it anyway.
    if not recorded and job is not None and job.meta.get(JobMetaKey.JOB_OUTPUTS_STORED.value) is not True:
        return
    # Not caught: if the record cannot be cleared, the archival fails and is retried, rather than leave an older
    # outputs archive authoritative over this whole workspace.
    job_manager.update_meta(job_id, {JobMetaKey.JOB_OUTPUTS_STORED.value: False}, fl_ctx)


def _remove_links(split, job_id: str):
    failed = split.remove()
    if failed:
        logger.warning(f"Cannot remove output link folders of job {job_id}: {failed}")
