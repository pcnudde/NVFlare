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

"""A real server job process whose parent process is a stand-in.

The stand-in is a process of its own (``python -m tests.server_job_process_test_utils <scenario file>``): it is
the parent that the job process watches, and a test can kill it. It owns the root cell that the job process
connects to, launches the job process, answers its requests as the scenario says, and writes everything that it
sees to a file, one JSON object per line. The job runs one workflow, ``ScriptedController``.
"""

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import AdminCommandNames, ServerCommandKey, ServerCommandNames
from nvflare.apis.fl_context import FLContext
from nvflare.apis.impl.controller import Controller
from nvflare.apis.shareable import Shareable
from nvflare.apis.signal import Signal
from nvflare.fuel.f3.cellnet.cell import Cell
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, ReturnCode
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.f3.cellnet.utils import make_reply
from nvflare.fuel.utils.network_utils import get_open_ports
from nvflare.private.defs import CellChannel, CellMessageHeaderKeys, JobProcessReplyKey, new_cell_message
from nvflare.private.fed.resource_stats.handoff import LAUNCH_GENERATION_OPTION
from nvflare.private.fed.server.job_roster import RosterKey
from nvflare.private.fed.utils.end_cause import EndReason
from nvflare.private.fed.utils.fed_utils import fobs_initialize
from tests.process_test_utils import OwnedProcesses
from tests.timing_utils import PROCESS_STARTUP_TIMEOUT, wait_for

JOB_ID = "server-job-process-test"
JOB_FQCN = FQCN.join([FQCN.ROOT_SERVER, JOB_ID])
ABORT_REASON = "abort requested by the test"
HELLO_STOP_DETAIL = "stopped by the test before the run"
PANIC_TEXT = "scripted workflow failure"
BUILD_ERROR_TEXT = "scripted workflow cannot be built"

# How often the job process asks its parent whether it still owns the job (``check_engine_frequency``).
PROBE_PERIOD = 0.5
# Bounds the life of the job process when a scenario does not end by itself. It is not a product deadline.
JOB_PROCESS_WATCHDOG = 120.0

_EVENTS_FILE = "parent_events.jsonl"
_JOB_OUTPUT_FILE = "job_process_output.txt"
_CONTROLLER_STARTED = "controller_started"
_END_RUN_BLOCKED = "end_run_blocked"
_EXIT_POLL_INTERVAL = 0.01


class ScriptedController(Controller):
    """A workflow that returns at once, waits for the abort of the run, or fails the run.

    It can also keep the end of the run from completing, which leaves the run thread of the job process blocked,
    and fail or exit the interpreter with code 0 when the job process builds it.
    """

    RETURN = "return"
    WAIT_FOR_ABORT = "wait_for_abort"
    PANIC = "panic"
    EXIT_WHEN_BUILT = "exit_when_built"
    FAIL_WHEN_BUILT = "fail_when_built"

    def __init__(self, mode: str, marker_dir: str, block_end_run: bool = False):
        if mode == self.EXIT_WHEN_BUILT:
            sys.exit(0)
        if mode == self.FAIL_WHEN_BUILT:
            raise ValueError(BUILD_ERROR_TEXT)
        super().__init__()
        self._mode = mode
        self._marker_dir = Path(marker_dir)
        self._block_end_run = block_end_run

    def start_controller(self, fl_ctx: FLContext):
        pass

    def control_flow(self, abort_signal: Signal, fl_ctx: FLContext):
        (self._marker_dir / _CONTROLLER_STARTED).touch()
        if self._mode == self.PANIC:
            self.system_panic(PANIC_TEXT, fl_ctx)
        elif self._mode == self.WAIT_FOR_ABORT:
            abort_signal.wait(JOB_PROCESS_WATCHDOG)

    def stop_controller(self, fl_ctx: FLContext):
        pass

    def process_result_of_unknown_task(self, client, task_name, client_task_id, result, fl_ctx):
        pass

    def handle_event(self, event_type: str, fl_ctx: FLContext):
        super().handle_event(event_type, fl_ctx)
        if event_type == EventType.END_RUN and self._block_end_run:
            (self._marker_dir / _END_RUN_BLOCKED).touch()
            threading.Event().wait()


def build_server_workspace(root: Path, controller_mode: str, block_end_run: bool = False) -> Path:
    """Creates a server workspace without credentials that holds the deployed app of one job.

    Returns: the workspace folder
    """
    workspace = root / "server"
    (workspace / "startup").mkdir(parents=True)
    (workspace / "local").mkdir()
    (workspace / "startup" / "fed_server.json").write_text(
        json.dumps(
            {
                "format_version": 2,
                "servers": [
                    {
                        "name": "server_job_process_test",
                        "service": {"target": "localhost:0", "scheme": "tcp"},
                        "check_engine_frequency": PROBE_PERIOD,
                    }
                ],
            }
        )
    )
    (workspace / "local" / "resources.json").write_text(
        json.dumps({"format_version": 2, "class_allow_list": ["nvflare.", f"{__name__}."], "servers": [{}]})
    )
    (workspace / "local" / "log_config.json").write_text(
        json.dumps(
            {
                "version": 1,
                "disable_existing_loggers": False,
                "formatters": {"plain": {"format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"}},
                "handlers": {"console": {"class": "logging.StreamHandler", "formatter": "plain"}},
                "root": {"level": "INFO", "handlers": ["console"]},
            }
        )
    )

    app_config = workspace / JOB_ID / "app_server" / "config"
    app_config.mkdir(parents=True)
    (workspace / JOB_ID / "meta.json").write_text(json.dumps({"name": JOB_ID, "job_id": JOB_ID}))
    (app_config / "config_fed_server.json").write_text(
        json.dumps(
            {
                "format_version": 2,
                "workflows": [
                    {
                        "id": "scripted",
                        "path": f"{ScriptedController.__module__}.{ScriptedController.__name__}",
                        "args": {
                            "mode": controller_mode,
                            "marker_dir": str(workspace),
                            "block_end_run": block_end_run,
                        },
                    }
                ],
            }
        )
    )
    return workspace


def start_parent(owner: OwnedProcesses, workspace: Path, hello: str = "participants", abort_run: bool = False):
    """Starts the stand-in for the parent process, which launches the job process.

    Args:
        owner: the owner of the processes of the test
        workspace: the folder made by ``build_server_workspace``
        hello: what the parent answers to the hello of the job process: "participants" or "stop"
        abort_run: whether the parent aborts the run once the workflow has started

    Returns: the process of the stand-in
    """
    repo = Path(__file__).resolve().parents[1]
    scenario = workspace / "scenario.json"
    scenario.write_text(json.dumps({"workspace": str(workspace), "hello": hello, "abort_run": abort_run}))
    output = open(workspace / "parent_output.txt", "w")
    try:
        return owner.start(
            [sys.executable, "-m", "tests.server_job_process_test_utils", str(scenario)],
            cwd=repo,
            env={**os.environ, "PYTHONPATH": str(repo)},
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    finally:
        output.close()


def parent_events(workspace: Path, name: str = None) -> list:
    """Returns what the parent stand-in has seen so far, optionally only the events of one name."""
    path = workspace / _EVENTS_FILE
    if not path.exists():
        return []
    events = [json.loads(line) for line in path.read_text().splitlines() if line.endswith("}")]
    return [event for event in events if name is None or event["event"] == name]


def wait_or_explain(workspace: Path, predicate, expected: str, timeout: float):
    """Waits for the predicate; a failure carries the events and the output of both processes at that time."""
    try:
        return wait_for(predicate, timeout=timeout)
    except AssertionError as error:
        raise AssertionError(f"{expected}: {error}\n{process_output(workspace)}") from None


def wait_for_parent_event(
    parent, workspace: Path, name: str, timeout: float = JOB_PROCESS_WATCHDOG + PROCESS_STARTUP_TIMEOUT
) -> dict:
    """Waits until the parent stand-in has seen the event; fails at once when the stand-in ended without it.

    The default bound is longer than the watchdog of the stand-in, so that a job process that does not end
    shows as a "watchdog" event and not as a timeout here.
    """

    def seen():
        ended = parent.poll() is not None
        events = parent_events(workspace, name)
        if not events and ended:
            raise AssertionError("the parent stand-in ended")
        return events[0] if events else None

    return wait_or_explain(workspace, seen, f"the parent did not see '{name}'", timeout)


def wait_for_end_run_blocked(workspace: Path):
    wait_or_explain(
        workspace, (workspace / _END_RUN_BLOCKED).exists, "the end of the run was not reached", JOB_PROCESS_WATCHDOG
    )


def controller_started(workspace: Path) -> bool:
    return (workspace / _CONTROLLER_STARTED).exists()


def job_process_output(workspace: Path) -> str:
    path = workspace / _JOB_OUTPUT_FILE
    return path.read_text(errors="replace") if path.exists() else ""


def process_output(workspace: Path) -> str:
    """Returns what the test needs to explain a failure: the events and the output of both processes."""
    parent = workspace / "parent_output.txt"
    return (
        f"parent events: {parent_events(workspace)}\n"
        f"parent output (tail):\n{parent.read_text(errors='replace')[-5000:] if parent.exists() else ''}\n"
        f"job process output (tail):\n{job_process_output(workspace)[-20000:]}"
    )


class _EventLog:
    """Appends events to the file that the test reads; a line is complete once it is in the file."""

    def __init__(self, path: Path):
        self._path = path
        self._lock = threading.Lock()

    def write(self, event: str, **fields):
        line = json.dumps({"event": event, **fields}, default=str)
        with self._lock, open(self._path, "a") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())


class _ParentStandIn:
    """The root cell that a server job process connects to, with the answers of one scenario."""

    def __init__(self, scenario: dict):
        self._scenario = scenario
        self._workspace = Path(scenario["workspace"])
        self._events = _EventLog(self._workspace / _EVENTS_FILE)
        self._cell = Cell(
            fqcn=FQCN.ROOT_SERVER,
            root_url=f"tcp://localhost:{get_open_ports(1)[0]}",
            secure=False,
            credentials={},
            create_internal_listener=True,
            parent_url=None,
        )
        self._cell.register_request_cb(channel=CellChannel.SERVER_PARENT_LISTENER, topic="*", cb=self._answer)

    def _answer(self, request):
        topic = request.get_header(MessageHeaderKey.TOPIC)
        job_id = request.get_header(CellMessageHeaderKeys.JOB_ID)
        self._events.write(
            topic,
            origin=request.get_header(MessageHeaderKey.ORIGIN),
            job_id=job_id,
            nvflare_version=request.get_header(CellMessageHeaderKeys.NVFLARE_VERSION),
            payload=request.payload,
        )
        if topic != ServerCommandNames.GET_CLIENTS:
            return make_reply(ReturnCode.OK, "", None)
        if self._scenario["hello"] == "stop":
            answer = {JobProcessReplyKey.STOP: EndReason.STOP_REQUESTED, JobProcessReplyKey.DETAIL: HELLO_STOP_DETAIL}
        else:
            answer = {
                ServerCommandKey.JOB_ID: job_id,
                ServerCommandKey.CLIENTS: [],
                ServerCommandKey.ROSTER: {
                    RosterKey.VERSION: 0,
                    RosterKey.SITES: {},
                    RosterKey.MIN_SITES: None,
                    RosterKey.REQUIRED_SITES: [],
                },
                ServerCommandKey.CLIENT_TOKENS: {},
            }
        return make_reply(ReturnCode.OK, "", answer)

    def _abort_run(self):
        data = Shareable()
        data.set_header(ServerCommandKey.REASON, ABORT_REASON)
        reply = self._cell.send_request(
            target=JOB_FQCN,
            channel=CellChannel.SERVER_COMMAND,
            topic=AdminCommandNames.ABORT,
            request=new_cell_message({}, data),
            timeout=PROCESS_STARTUP_TIMEOUT,
        )
        self._events.write(
            "abort_reply", return_code=reply.get_header(MessageHeaderKey.RETURN_CODE), payload=reply.payload
        )

    def run(self):
        fobs_initialize()
        self._cell.start()
        workspace = self._workspace
        command = [
            sys.executable,
            "-m",
            "nvflare.private.fed.app.server.runner_process",
            "-m",
            str(workspace),
            "-s",
            "fed_server.json",
            "-r",
            str(workspace / JOB_ID / "app_server"),
            "-n",
            JOB_ID,
            "-ts",
            "signature",
            "-u",
            str(self._cell.get_root_url_for_child()),
            "--ssid",
            "session",
            "-p",
            str(self._cell.get_internal_listener_url()),
            "--set",
            "secure_train=false",
            "config_folder=config",
            f"{LAUNCH_GENERATION_OPTION}={uuid.uuid4().hex}",
        ]
        with open(workspace / _JOB_OUTPUT_FILE, "w") as output:
            job_process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
        self._events.write("launched", pid=job_process.pid)

        core_cell = self._cell.core_cell
        deadline = time.monotonic() + JOB_PROCESS_WATCHDOG
        abort_owed = self._scenario["abort_run"]
        connected = False
        disconnected_at = None
        while job_process.poll() is None:
            now = time.monotonic()
            if now >= deadline:
                self._events.write("watchdog")
                job_process.kill()
                break
            if core_cell.is_cell_connected(JOB_FQCN):
                connected = True
            elif connected and disconnected_at is None:
                disconnected_at = now
            if abort_owed and controller_started(workspace):
                abort_owed = False
                self._abort_run()
            time.sleep(_EXIT_POLL_INTERVAL)

        code = job_process.wait()
        exited_at = time.monotonic()
        if connected and disconnected_at is None:
            # The job process was gone before the stop of its cell could be seen here.
            disconnected_at = exited_at
        self._events.write(
            "exit",
            code=code,
            seconds_after_cell_stop=None if disconnected_at is None else exited_at - disconnected_at,
        )
        self._cell.stop()


if __name__ == "__main__":
    _ParentStandIn(json.loads(Path(sys.argv[1]).read_text())).run()
    # Threads of the cell must not keep the stand-in alive: its work is done.
    os._exit(0)
