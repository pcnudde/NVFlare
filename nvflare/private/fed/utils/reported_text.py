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

"""Text that another site sent, as the server logs and keeps it."""


def reported_text(value, max_length: int) -> str:
    """Returns a text field of a message from a client site as one line of at most ``max_length`` characters.

    A value that is no text reads as empty. A character that is not printable (a line break or another control
    character) becomes a space, so the text cannot start a line of its own in a log.
    """
    if not isinstance(value, str):
        return ""
    return "".join(char if char.isprintable() else " " for char in value[:max_length])
