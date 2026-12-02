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

from unittest.mock import MagicMock

import pytest

from nvflare.apis.fl_constant import FLContextKey
from nvflare.apis.fl_context import FLContext
from nvflare.private.fed.client.admin_commands import AbortCommand


@pytest.mark.parametrize(
    "request_data, expected_reason",
    [
        ({"reason": "job aborted by admin@nvidia.com"}, "job aborted by admin@nvidia.com"),
        ({}, "aborted by client parent"),
        ({"reason": ""}, "aborted by client parent"),
        ({"reason": 7}, "aborted by client parent"),
        (None, "aborted by client parent"),
    ],
    ids=["reason", "no_reason", "empty_reason", "reason_is_not_text", "no_payload"],
)
def test_abort_command_stops_the_runner_with_the_reason_of_the_parent(request_data, expected_reason):
    runner = MagicMock()
    fl_ctx = FLContext()
    fl_ctx.set_prop(FLContextKey.RUNNER, runner, private=True, sticky=False)

    AbortCommand().process(request_data, fl_ctx)

    runner.abort.assert_called_once_with(msg=expected_reason)
