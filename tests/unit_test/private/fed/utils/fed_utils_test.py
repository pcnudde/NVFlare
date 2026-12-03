# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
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
import os
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from nvflare.apis.app_validation import AppValidationKey
from nvflare.apis.fl_constant import ConfigVarName
from nvflare.apis.workspace import Workspace
from nvflare.fuel.sec.security_content_service import LoadResult, SecurityContentService
from nvflare.fuel.utils import fobs
from nvflare.fuel.utils.fobs import Decomposer
from nvflare.fuel.utils.fobs.datum import DatumManager
from nvflare.fuel.utils.fobs.fobs import register_custom_folder
from nvflare.private.fed.utils import fed_utils
from nvflare.private.fed.utils.fed_utils import (
    create_job_processing_context_properties,
    custom_fobs_initialize,
    extract_participants,
    job_process_version_error,
    security_init_for_job,
    wait_for_cell_connection,
)
from nvflare.private.fed.utils.job_cert_utils import JobCertError


class ExampleTestClass:
    def __init__(self, number):
        self.number = number


class ExampleTestClassDecomposer(Decomposer):
    def __init__(self):
        super().__init__()
        self.type = ExampleTestClass.__name__

    def __eq__(self, other):
        return hasattr(other, "type") and self.type == other.type

    def supported_type(self):
        return ExampleTestClass

    def decompose(self, target: ExampleTestClass, manager: DatumManager = None) -> Any:
        return target.number

    def recompose(self, data: Any, manager: DatumManager = None) -> ExampleTestClass:
        return ExampleTestClass(data)


class TestFedUtils:
    def test_custom_fobs_initialize(self):
        pwd = os.path.dirname(os.path.realpath(__file__))
        register_custom_folder(pwd)
        decomposer = ExampleTestClassDecomposer()
        decomposers = fobs.fobs._decomposers
        assert decomposer in list(decomposers.values())

    def test_extract_participants(self):
        participants = ["site-1", "site-2"]
        results = extract_participants(participants)
        expected = ["site-1", "site-2"]
        assert results == expected

        participants = ["@ALL"]
        results = extract_participants(participants)
        expected = ["@ALL"]
        assert results == expected

    def test_extract_participants_with_image(self):
        participants = [
            "site-1",
            "site-2",
            {"sites": ["site-3", "site-4"], "image": "image1"},
            {"sites": ["site-5"], "image": "image2"},
        ]
        results = extract_participants(participants)
        expected = ["site-1", "site-2", "site-3", "site-4", "site-5"]
        assert results == expected

    def test_create_job_processing_context_properties_rejects_non_dict_job_meta(self):
        workspace = MagicMock()

        with patch("nvflare.private.fed.utils.fed_utils.get_job_meta_from_workspace", return_value=[]):
            with pytest.raises(RuntimeError, match="job_meta must be dict"):
                create_job_processing_context_properties(workspace, "job-1")

    @staticmethod
    def _make_workspace():
        workspace = MagicMock()
        workspace.get_client_custom_dir.return_value = os.path.join("site", "custom")
        workspace.get_app_custom_dir.return_value = os.path.join("job", "custom")
        workspace.get_app_config_dir.return_value = os.path.join("job", "config")
        return workspace

    @patch("nvflare.private.fed.utils.fed_utils.register_custom_folder")
    @patch("nvflare.private.fed.utils.fed_utils.get_job_meta_from_workspace")
    @patch("nvflare.private.fed.utils.fed_utils.os.path.exists", return_value=True)
    def test_job_config_decomposers_are_ignored(self, mock_exists, mock_get_meta, mock_register):
        # even for a BYOC job, decomposers are only loaded from the job custom dir, never from config
        mock_get_meta.return_value = {AppValidationKey.BYOC: True}
        workspace = self._make_workspace()

        custom_fobs_initialize(workspace, job_id="job-1")

        registered_dirs = [call.args[0] for call in mock_register.call_args_list]
        config_decomposer_dir = os.path.join("job", "config", ConfigVarName.DECOMPOSER_MODULE)
        custom_decomposer_dir = os.path.join("job", "custom", ConfigVarName.DECOMPOSER_MODULE)

        # config-shipped decomposers must never be loaded (FLARE-2977)
        assert config_decomposer_dir not in registered_dirs
        # decomposers shipped under the job custom dir are loaded for a BYOC job
        assert custom_decomposer_dir in registered_dirs

    @patch("nvflare.private.fed.utils.fed_utils.register_custom_folder")
    @patch("nvflare.private.fed.utils.fed_utils.get_job_meta_from_workspace")
    @patch("nvflare.private.fed.utils.fed_utils.os.path.exists", return_value=True)
    def test_job_custom_decomposers_ignored_when_not_byoc(self, mock_exists, mock_get_meta, mock_register):
        # job meta without the BYOC flag => job is not allowed to bring custom code
        mock_get_meta.return_value = {}
        workspace = self._make_workspace()

        custom_fobs_initialize(workspace, job_id="job-1")

        registered_dirs = [call.args[0] for call in mock_register.call_args_list]
        custom_decomposer_dir = os.path.join("job", "custom", ConfigVarName.DECOMPOSER_MODULE)
        site_decomposer_dir = os.path.join("site", "custom", ConfigVarName.DECOMPOSER_MODULE)

        # the job's custom/nvflare_decomposers must be ignored for a non-BYOC job
        assert custom_decomposer_dir not in registered_dirs
        # site decomposers are installed by the admin and must still be loaded
        assert site_decomposer_dir in registered_dirs

    @patch("nvflare.private.fed.utils.fed_utils.register_custom_folder")
    @patch("nvflare.private.fed.utils.fed_utils.get_job_meta_from_workspace")
    @patch("nvflare.private.fed.utils.fed_utils.os.path.exists", return_value=True)
    def test_job_decomposers_ignored_when_meta_unavailable(self, mock_exists, mock_get_meta, mock_register):
        # if the job meta cannot be read, default to not loading the job decomposers
        mock_get_meta.side_effect = FileNotFoundError("missing job meta")
        workspace = self._make_workspace()

        custom_fobs_initialize(workspace, job_id="job-1")

        registered_dirs = [call.args[0] for call in mock_register.call_args_list]
        custom_decomposer_dir = os.path.join("job", "custom", ConfigVarName.DECOMPOSER_MODULE)

        assert custom_decomposer_dir not in registered_dirs


def test_security_init_for_job_refuses_secure_job_without_credential(tmp_path):
    (tmp_path / "startup").mkdir()
    (tmp_path / "local").mkdir()
    workspace = Workspace(str(tmp_path), site_name="site-1")

    with pytest.raises(JobCertError, match="no job credential"):
        security_init_for_job(True, workspace, "client", "job-1")


def test_check_secure_content_can_skip_site_private_key(monkeypatch):
    config = {"client": {"ssl_cert": "client.crt", "ssl_private_key": "client.key", "ssl_root_cert": "rootCA.pem"}}

    def load_content(cls, name):
        return b"", LoadResult.NO_SUCH_CONTENT if name == "client.key" else LoadResult.OK

    monkeypatch.setattr(SecurityContentService, "load_json", classmethod(lambda cls, name: (config, LoadResult.OK)))
    monkeypatch.setattr(SecurityContentService, "load_content", classmethod(load_content))
    monkeypatch.setattr(SecurityContentService, "check_json_files", classmethod(lambda cls, patterns: []))
    monkeypatch.setattr(SecurityContentService, "security_content_manager", SimpleNamespace(signature={}))

    assert fed_utils._check_secure_content("client") == ["client.key"]
    assert fed_utils._check_secure_content("client", check_private_key=False) == []


class _Cell:
    """A cell whose connections are made by the test; it notes the order in which it is used."""

    def __init__(self, connected_cells=()):
        self.core_cell = self
        self.connected_cells = set(connected_cells)
        self.calls = []
        self.on_check = None
        self._connected_cb = None

    def set_cell_connected_cb(self, cb, *args, **kwargs):
        self.calls.append("register")
        self._connected_cb = cb

    def is_cell_connected(self, target_fqcn):
        self.calls.append("check")
        connected = target_fqcn in self.connected_cells
        if self.on_check is not None:
            hook, self.on_check = self.on_check, None
            hook()
        return connected

    def connect(self, fqcn):
        self.connected_cells.add(fqcn)
        if self._connected_cb is not None:
            self._connected_cb(SimpleNamespace(get_fqcn=lambda: fqcn))


class _Wake(threading.Event):
    """The event that ends the connection wait; a wait for it is noted instead of being spent."""

    def __init__(self):
        super().__init__()
        self.waits = []

    def wait(self, timeout=None):
        self.waits.append(timeout)
        return self.is_set()


def test_wait_for_cell_connection_returns_at_once_when_connected():
    cell, wake = _Cell(connected_cells=["server"]), _Wake()

    assert wait_for_cell_connection(cell, "server", 30.0, wake) is True

    assert cell.calls == ["register", "check"], "the callback must be registered before the connection is checked"
    assert wake.waits == []
    assert wait_for_cell_connection(_Cell(connected_cells=["server"]), "server", 30.0) is True


def test_wait_for_cell_connection_sees_a_connection_made_right_after_the_check():
    cell, wake = _Cell(), _Wake()
    cell.on_check = lambda: cell.connect("server")

    assert wait_for_cell_connection(cell, "server", 30.0, wake) is True

    assert wake.is_set(), "a connection made between the check and the wait must end the wait"
    assert wake.waits == [30.0]


def test_wait_for_cell_connection_ignores_other_cells_and_times_out():
    cell, wake = _Cell(), _Wake()
    cell.on_check = lambda: cell.connect("site-1")

    assert wait_for_cell_connection(cell, "server", 30.0, wake) is False

    assert not wake.is_set(), "the connection of another cell ended the wait"
    assert wake.waits == [30.0]
    assert cell.calls == ["register", "check", "check"]


def test_wait_for_cell_connection_waits_on_the_event_of_the_caller():
    cell, wake = _Cell(), _Wake()
    cell.on_check = wake.set

    assert wait_for_cell_connection(cell, "server", 30.0, wake) is False

    assert wake.waits == [30.0], "the caller cannot end a wait that is not on its event"
    assert cell.calls == ["register", "check", "check"]


@pytest.mark.parametrize(
    "parent_version, child_version, compatible",
    [
        ("2.10.0", "2.10.0", True),
        ("2.10.0", "2.10.1rc3", True),
        ("2.10.0", "2.10.0+12.gabc1234", True),
        ("2.10.0", "2.9.5", False),
        ("2.10.0", "3.10.0", False),
        ("2.10.0", "2.100.0", False),
        ("2.10.0", "2", False),
        ("0+untagged.1.gabc1234", "0+untagged.1.gabc1234", True),
        ("0+untagged.1.gabc1234", "0+untagged.2.gdef5678", False),
        ("2.10.0", "", False),
    ],
)
def test_job_process_version_error(parent_version, child_version, compatible):
    error = job_process_version_error(parent_version, child_version)

    if compatible:
        assert error is None
    else:
        assert error == (
            f"job process version {child_version} does not match parent version {parent_version}; "
            "rebuild the job image"
        )


def test_job_process_version_error_when_the_job_process_states_no_version():
    error = job_process_version_error("2.10.0", None)

    assert "did not state its version" in error
    assert "2.10.0" in error


@pytest.mark.parametrize("child_version", [123, b"2.8.0", ["2.8.0"]])
def test_job_process_version_that_is_no_text_is_read_as_no_version(child_version):
    assert job_process_version_error("2.8.0", child_version) == job_process_version_error("2.8.0", None)


def test_job_process_version_error_quotes_the_stated_version_as_one_bounded_line():
    error = job_process_version_error("2.8.0", "9.9.9\nFORGED log line\n" + "A" * 200000)

    assert error.startswith("job process version 9.9.9 FORGED log line AAA")
    assert "\n" not in error
    assert len(error) < 200
