# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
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
from typing import Optional

from nvflare.apis.client_engine_spec import ClientEngineSpec


class ClientEngineInternalSpec(ClientEngineSpec, ABC):
    """The ClientEngineInternalSpec defines the ClientEngine APIs running in the parent process."""

    @abstractmethod
    def get_engine_status(self):
        pass

    @abstractmethod
    def get_client_name(self) -> str:
        """Get the ClientEngine client_name.

        Returns: the client_name

        """
        pass

    @abstractmethod
    def deploy_app(self, app_name: str, job_id: str, job_meta: dict, client_name: str, app_data) -> str:
        """Deploy the app to specified run.

        Args:
            app_name: FL_app name
            job_id: job that the app is to be deployed to
            job_meta: meta data of the job that the app belongs to
            client_name: name of the client
            app_data: zip data of the app

        Returns:
            A error message if any; empty str is okay.
        """
        pass

    @abstractmethod
    def start_app(
        self,
        job_id: str,
        job_meta: dict,
        allocated_resource: Optional[dict] = None,
        token: Optional[str] = None,
        resource_manager=None,
    ) -> str:
        """Starts the app for the specified run.

        Args:
            job_id: job_id
            job_meta: job metadata
            allocated_resource: allocated resource
            token: token
            resource_manager: resource manager

        Returns:
            A string message: the launch of the client job is accepted, and the run owns the allocation.

        Raises:
            Exception: the app was not started. No run is registered and the caller keeps the allocation.
        """
        pass

    @abstractmethod
    def notify_job_status(self, job_id: str, job_status, launch_id, version, body) -> dict:
        """Takes a status notification of a client job process.

        Args:
            job_id: job_id
            job_status: the ClientStatus that the job process announces: STARTED, READY, or STOPPED for the
                terminal report of its run
            launch_id: the id of the launch that the job process was started with
            version: the version that the job process runs, None when it stated none
            body: for STOPPED the cause that ended the run (outcome, reason, detail); else not used

        Returns: the answer to the job process: JobStatusReplyKey.ACK with a JobStatusAck, and
            JobStatusReplyKey.DETAIL with the text that explains it

        """
        pass

    @abstractmethod
    def stop_job(self, job_id: str, reason: str) -> str:
        """Tells the client job of the specified run to end, and returns at once.

        Args:
            job_id: job_id
            reason: why the run has to end

        Returns:
            A string message.
        """
        pass

    @abstractmethod
    def delete_run(self, job_id: str) -> str:
        """Deletes the specified run.

        Args:
            job_id: job_id

        Returns:
            A string message.
        """
        pass

    @abstractmethod
    def shutdown(self) -> str:
        """Shuts down the FL client.

        Returns:
            A string message.
        """
        pass

    @abstractmethod
    def restart(self) -> str:
        """Restarts the FL client.

        Returns:
            A string message.
        """
        pass

    @abstractmethod
    def get_all_job_ids(self) -> []:
        """Get all the client job_id.

        Returns: list of all the job_id

        """
        pass
