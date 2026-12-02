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

from unittest.mock import Mock

import pytest

from nvflare.private.fed.app import utils


@pytest.mark.parametrize("version_info", [(3, 10, 0), (3, 13, 0), (3, 14, 0)])
def test_version_check_accepts_supported_python_versions(monkeypatch, version_info):
    monkeypatch.setattr(utils.sys, "version_info", version_info)

    utils.version_check()


@pytest.mark.parametrize(
    "version_info, expected_message",
    [
        (
            (3, 9, 18),
            f"Python versions {utils._format_python_version(utils._HIGHEST_UNSUPPORTED_PYTHON_VERSION)} "
            "and below are not supported",
        ),
        (
            (3, 15, 0),
            f"Python versions {utils._format_python_version(utils._LOWEST_UNSUPPORTED_PYTHON_VERSION)} "
            "and above are not yet supported",
        ),
    ],
)
def test_version_check_rejects_unsupported_python_versions(monkeypatch, version_info, expected_message):
    monkeypatch.setattr(utils.sys, "version_info", version_info)

    with pytest.raises(RuntimeError, match=expected_message):
        utils.version_check()


class _StopEvent:
    """A stop event that is set after the given number of waits, without waiting for real."""

    def __init__(self, waits_until_set):
        self.waits_until_set = waits_until_set
        self.waits = 0

    def wait(self, timeout):
        self.waits += 1
        return self.waits > self.waits_until_set


def test_parent_monitor_stops_the_runner_once_when_the_parent_is_gone(monkeypatch):
    parent_alive = iter([True, False])
    monkeypatch.setattr(utils.psutil, "pid_exists", lambda pid: next(parent_alive))
    runner = Mock()
    stop_event = _StopEvent(waits_until_set=10)

    utils.monitor_parent_process(runner, 4711, stop_event)

    runner.stop.assert_called_once_with()
    assert stop_event.waits == 2, "the monitor kept watching after it reported the loss of the parent"


def test_parent_monitor_does_not_watch_a_parent_outside_its_pid_namespace(monkeypatch):
    # The first process of a container has parent pid 0, which Linux does not list as a process.
    monkeypatch.setattr(utils.psutil, "pid_exists", lambda pid: False)
    runner = Mock()
    stop_event = _StopEvent(waits_until_set=10)

    utils.monitor_parent_process(runner, 0, stop_event)

    runner.stop.assert_not_called()
    assert stop_event.waits == 0, "the monitor kept watching a parent that it cannot see"


def test_parent_monitor_ends_with_the_process_without_stopping_the_runner(monkeypatch):
    monkeypatch.setattr(utils.psutil, "pid_exists", lambda pid: True)
    runner = Mock()
    stop_event = _StopEvent(waits_until_set=2)

    utils.monitor_parent_process(runner, 4711, stop_event)

    runner.stop.assert_not_called()
    assert stop_event.waits == 3
