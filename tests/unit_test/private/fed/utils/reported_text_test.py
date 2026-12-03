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

import pytest

from nvflare.private.fed.utils.reported_text import reported_text


@pytest.mark.parametrize(
    "value, max_length, expected",
    [
        ("no gpu", 64, "no gpu"),
        ("", 64, ""),
        ("x" * 100, 64, "x" * 64),
        ("first\r\nsecond\tthird\x00\x1b[31m", 64, "first  second third  [31m"),
        ("first second\u0085third", 64, "first second third"),
        ("größe 尺寸", 64, "größe 尺寸"),
        # The bound counts the characters of the text as it was sent.
        ("ab\ncd", 3, "ab "),
        (None, 64, ""),
        (b"no gpu", 64, ""),
        (["no gpu"], 64, ""),
        (7, 64, ""),
    ],
)
def test_reported_text_is_one_printable_line_of_bounded_length(value, max_length, expected):
    text = reported_text(value, max_length)

    assert text == expected
    assert text.isprintable() and len(text) <= max_length
