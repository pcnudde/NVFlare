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

import json
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

from nvflare.apis.fl_context import FLContext
from nvflare.apis.job_def import RunStatus
from nvflare.fuel.flare_api.api_spec import AuthenticationError, JobNotFound
from nvflare.fuel.flare_api.flare_api import Session
from nvflare.fuel.hci.client.api_status import APIStatus
from nvflare.fuel.hci.conn import Connection
from nvflare.fuel.hci.proto import AbortJobResult
from nvflare.fuel.hci.server.constants import ConnProps
from nvflare.fuel.sec.audit import Auditor, AuditService
from nvflare.private.fed.server.job_cmds import JobCommandModule
from nvflare.private.fed.server.job_record import StopKind, StopResult
from nvflare.tool import cli_output
from tests.job_lifecycle_test_utils import RIG_WATCHDOG, RunnerRig
from tests.timing_utils import isolate_time

JOB_ID = "abcdef12-1234-4678-9234-567812345678"
RUNNING = RunStatus.RUNNING.value
COMPLETED = RunStatus.FINISHED_COMPLETED.value
ABORTED = RunStatus.FINISHED_ABORTED.value


def _abort_result(job_id="abc123", result=AbortJobResult.ABORT_REQUESTED, job_status=RUNNING, verdict=ABORTED):
    """What ``Session.abort_job`` returns."""
    return {"job_id": job_id, "result": result, "job_status": job_status, "verdict": verdict, "message": "done"}


def _server_reply(engine, job_id, command=JobCommandModule.abort_job):
    """What the server's command answers for the job, as the admin client hands it to the session."""
    conn = Connection(app_ctx=engine, props={JobCommandModule.JOB_ID: job_id, ConnProps.USER_NAME: "admin@example.org"})
    command(JobCommandModule(), conn, ["abort_job", job_id])
    return {"status": APIStatus.SUCCESS, "meta": json.loads(conn.close())["meta"]}


def _session_that_gets(reply):
    """A real session whose transport answers every command with ``reply``."""
    session = Session.__new__(Session)
    session.username = "admin@example.org"
    session.api = Mock(closed=False)
    session.api.do_command.return_value = reply
    return session


def _session_that_loses_the_first_reply(engine, job_id, monkeypatch):
    """A real session on a server that handles every request; the answer to the first request does not arrive."""
    session = _session_that_gets(None)
    handled = []

    def request(command, props=None):
        handled.append(_server_reply(engine, job_id))
        if len(handled) == 1:
            return {"status": APIStatus.ERROR_SERVER_CONNECTION, "details": "Server did not respond"}
        return handled[-1]

    session.api.do_command.side_effect = request
    isolate_time(monkeypatch, "nvflare.fuel.flare_api.flare_api").sleep = Mock()
    return session


def _abort_from_the_command_line(session, typed_job_id, capsys):
    """Runs ``nvflare job abort <typed_job_id> --force`` on the session; returns the JSON envelope it prints."""
    from nvflare.tool.job.job_cli import cmd_job_abort

    args = MagicMock(job_id=typed_job_id, force=True)
    exit_code = 0
    with patch("nvflare.tool.job.job_cli._get_session", return_value=session):
        try:
            cmd_job_abort(args)
        except SystemExit as e:
            exit_code = e.code
    [line] = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    envelope = json.loads(line)
    assert envelope["exit_code"] == exit_code
    return envelope


def _outcome(envelope):
    """How the command ended, for an envelope that reports an error."""
    return {key: envelope.get(key) for key in ("status", "exit_code", "error_code", "message")}


@pytest.fixture
def server_audit(tmp_path, monkeypatch):
    auditor = Auditor(str(tmp_path / "audit.jsonl"))
    monkeypatch.setattr(AuditService, "the_auditor", auditor)
    yield
    auditor.close()


@pytest.fixture
def server(tmp_path, monkeypatch, server_audit):
    """A server parent with its real job runner and job store; no job process and no site is started."""
    rig = RunnerRig(tmp_path / "server", monkeypatch)
    yield rig
    rig.close()


class TestJobAbort:
    """Tests for nvflare job abort command."""

    @pytest.fixture(autouse=True)
    def agent_mode(self, monkeypatch):
        monkeypatch.setattr(cli_output, "_output_format", "json")

    def _make_args(self, job_id="abc123", output="json", force=False):
        args = MagicMock()
        args.job_id = job_id
        args.output = output
        args.force = force
        return args

    def test_abort_with_force_no_prompt(self, capsys):
        """--force skips confirmation prompt; stdout is one JSON line with what the server did."""
        from nvflare.tool.job.job_cli import cmd_job_abort

        args = self._make_args(force=True)
        mock_sess = MagicMock()
        mock_sess.abort_job.return_value = _abort_result()

        with patch("nvflare.tool.job.job_cli._get_session", return_value=mock_sess):
            with patch("sys.stdin") as mock_stdin:
                cmd_job_abort(args)
                # readline must not be called when --force is set
                mock_stdin.readline.assert_not_called()

        captured = capsys.readouterr()
        # stdout: exactly one JSON line
        stdout_lines = [ln for ln in captured.out.splitlines() if ln.strip()]
        assert len(stdout_lines) == 1
        data = json.loads(stdout_lines[0])
        assert data["status"] == "ok"
        assert data["exit_code"] == 0
        assert data["data"] == {
            "job_id": "abc123",
            "result": "abort_requested",
            "status": "RUNNING",
            "verdict": "FINISHED:ABORTED",
        }
        # no JSON on stderr
        assert not captured.err.strip().startswith("{")

    def test_abort_non_interactive_without_force_exits_4(self):
        """Non-interactive without --force exits 4."""
        from nvflare.tool.job.job_cli import cmd_job_abort

        args = self._make_args(force=False)

        with patch("sys.stdin") as mock_stdin:
            mock_stdin.isatty.return_value = False
            with pytest.raises(SystemExit) as exc_info:
                cmd_job_abort(args)
        assert exc_info.value.code == 4

    def test_abort_non_interactive_still_exits_when_output_error_is_mocked(self):
        from nvflare.tool.job.job_cli import cmd_job_abort

        args = self._make_args(force=False)

        with patch("sys.stdin") as mock_stdin:
            mock_stdin.isatty.return_value = False
            with patch("nvflare.tool.cli_output.output_error") as mocked_output_error:
                with patch("nvflare.tool.cli_output.prompt_yn") as mocked_prompt:
                    with pytest.raises(SystemExit) as exc_info:
                        cmd_job_abort(args)

        assert exc_info.value.code == 4
        mocked_output_error.assert_called_once()
        mocked_prompt.assert_not_called()

    def test_abort_interactive_user_confirms(self, capsys):
        """Interactive mode: user says Y → abort proceeds; stdout is one JSON line."""
        from nvflare.tool.job.job_cli import cmd_job_abort

        args = self._make_args(force=False)
        mock_sess = MagicMock()
        mock_sess.abort_job.return_value = _abort_result()

        with patch("sys.stdin") as mock_stdin:
            mock_stdin.isatty.return_value = True
            mock_stdin.readline.return_value = "Y\n"
            with patch("nvflare.tool.job.job_cli._get_session", return_value=mock_sess):
                cmd_job_abort(args)

        captured = capsys.readouterr()
        # stdout: exactly one JSON line
        stdout_lines = [ln for ln in captured.out.splitlines() if ln.strip()]
        assert len(stdout_lines) == 1
        data = json.loads(stdout_lines[0])
        assert data["status"] == "ok"
        assert data["exit_code"] == 0

    def test_abort_interactive_user_cancels(self, capsys):
        """Interactive mode: user says N → abort cancelled; nothing on stdout; prompt on stderr."""
        from nvflare.tool.job.job_cli import cmd_job_abort

        args = self._make_args(force=False)

        with patch("sys.stdin") as mock_stdin:
            mock_stdin.isatty.return_value = True
            mock_stdin.readline.return_value = "N\n"
            cmd_job_abort(args)

        captured = capsys.readouterr()
        # stdout must be empty — no JSON envelope emitted when user cancels
        assert captured.out.strip() == ""
        # prompt and cancellation message go to stderr
        assert "Abort job" in captured.err
        assert "Aborted" in captured.err

    def test_abort_prompt_is_on_stderr_not_stdout(self, capsys):
        """Prompt text must appear on stderr, not stdout."""
        from nvflare.tool.job.job_cli import cmd_job_abort

        args = self._make_args(job_id="job999", force=False)

        with patch("sys.stdin") as mock_stdin:
            mock_stdin.isatty.return_value = True
            mock_stdin.readline.return_value = "N\n"
            cmd_job_abort(args)

        captured = capsys.readouterr()
        assert "job999" in captured.err
        assert "job999" not in captured.out

    def test_abort_job_not_found_exits_1(self, capsys):
        """JOB_NOT_FOUND exits with code 1."""
        from nvflare.tool.job.job_cli import cmd_job_abort

        args = self._make_args(force=True)
        mock_sess = MagicMock()
        mock_sess.abort_job.side_effect = JobNotFound("job not found")

        with patch("nvflare.tool.job.job_cli._get_session", return_value=mock_sess):
            with pytest.raises(SystemExit) as exc_info:
                cmd_job_abort(args)
        assert exc_info.value.code == 1
        envelope = json.loads(capsys.readouterr().out)
        assert envelope["error_code"] == "JOB_NOT_FOUND"
        assert "searched study 'default'" in envelope["message"]
        assert "nvflare job list --study <study_name>" in envelope["hint"]

    def test_abort_job_not_running_exits_1(self, capsys):
        """JOB_NOT_RUNNING exits with code 1 when the job had already finished."""
        from nvflare.tool.job.job_cli import cmd_job_abort

        args = self._make_args(force=True)
        mock_sess = MagicMock()
        mock_sess.abort_job.return_value = _abort_result(
            result=AbortJobResult.ALREADY_FINISHED, job_status=COMPLETED, verdict=COMPLETED
        )

        with patch("nvflare.tool.job.job_cli._get_session", return_value=mock_sess):
            with pytest.raises(SystemExit) as exc_info:
                cmd_job_abort(args)
        assert exc_info.value.code == 1
        envelope = json.loads(capsys.readouterr().out)
        assert envelope["error_code"] == "JOB_NOT_RUNNING"
        assert envelope["message"] == "Job 'abc123' is not currently running. — job status is FINISHED:COMPLETED"

    @pytest.mark.parametrize(
        "stop_result, expected",
        [
            pytest.param(
                StopResult(StopKind.ALREADY_FINISHED, COMPLETED, COMPLETED),
                {
                    "status": "error",
                    "exit_code": 1,
                    "error_code": "JOB_NOT_RUNNING",
                    "message": f"Job '{JOB_ID}' is not currently running. — job status is FINISHED:COMPLETED",
                },
                id="finished",
            ),
            pytest.param(
                StopResult(StopKind.ALREADY_ENDING, RUNNING, COMPLETED),
                {
                    "status": "ok",
                    "exit_code": 0,
                    "data": {
                        "job_id": JOB_ID,
                        "result": "job_finishing",
                        "status": "RUNNING",
                        "verdict": "FINISHED:COMPLETED",
                    },
                },
                id="finishing",
            ),
            pytest.param(
                StopResult(StopKind.STOP_ACCEPTED, RUNNING, ABORTED),
                {
                    "status": "ok",
                    "exit_code": 0,
                    "data": {
                        "job_id": JOB_ID,
                        "result": "abort_requested",
                        "status": "RUNNING",
                        "verdict": "FINISHED:ABORTED",
                    },
                },
                id="stopping",
            ),
        ],
    )
    def test_abort_prints_the_status_the_server_reported(self, capsys, server_audit, stop_result, expected):
        # The real command handler of the server answers a stop request that ended as given; the real
        # session reads that answer.
        engine = SimpleNamespace(job_runner=Mock(), new_context=FLContext)
        engine.job_runner.request_stop.return_value = stop_result
        session = _session_that_gets(_server_reply(engine, JOB_ID))

        envelope = _abort_from_the_command_line(session, JOB_ID.upper(), capsys)

        # The job is named by the id the server resolved, with the status it has there and the one it will get.
        assert {key: envelope.get(key) for key in expected} == expected
        session.api.do_command.assert_called_once_with(f"abort_job {JOB_ID.upper()}", props=None)

    @RIG_WATCHDOG
    def test_abort_of_an_untracked_job_exits_1(self, capsys, server):
        # The job is stored as finished and the server parent has no record of it, as after a server restart.
        job_id = server.store.add(RunStatus.FINISHED_EXECUTION_EXCEPTION)
        assert server.registry.views() == []
        session = _session_that_gets(_server_reply(server.engine, job_id))

        envelope = _abort_from_the_command_line(session, job_id, capsys)

        assert _outcome(envelope) == {
            "status": "error",
            "exit_code": 1,
            "error_code": "JOB_NOT_RUNNING",
            "message": f"Job '{job_id}' is not currently running. — job status is FINISHED:EXECUTION_EXCEPTION",
        }
        assert server.status(job_id) == RunStatus.FINISHED_EXECUTION_EXCEPTION.value

    @RIG_WATCHDOG
    def test_abort_whose_first_reply_was_lost_exits_0(self, capsys, server, monkeypatch):
        job_id = server.submit()
        session = _session_that_loses_the_first_reply(server.engine, job_id, monkeypatch)

        envelope = _abort_from_the_command_line(session, job_id, capsys)

        # The request that is sent again finds the job that the first request aborted.
        assert session.api.do_command.call_count == 2
        assert server.status(job_id) == ABORTED
        assert {key: envelope.get(key) for key in ("status", "exit_code", "data")} == {
            "status": "ok",
            "exit_code": 0,
            "data": {"job_id": job_id, "result": "already_finished", "status": ABORTED, "verdict": ABORTED},
        }

    @RIG_WATCHDOG
    def test_abort_sent_again_for_a_job_that_was_not_aborted_exits_1(self, capsys, server, monkeypatch):
        job_id = server.store.add(RunStatus.FINISHED_COMPLETED)
        session = _session_that_loses_the_first_reply(server.engine, job_id, monkeypatch)

        envelope = _abort_from_the_command_line(session, job_id, capsys)

        assert session.api.do_command.call_count == 2
        assert _outcome(envelope) == {
            "status": "error",
            "exit_code": 1,
            "error_code": "JOB_NOT_RUNNING",
            "message": f"Job '{job_id}' is not currently running. — job status is FINISHED:COMPLETED",
        }

    @RIG_WATCHDOG
    @pytest.mark.parametrize(
        "command",
        [
            pytest.param(JobCommandModule.authorize_job_id, id="not_stored"),
            pytest.param(JobCommandModule.abort_job, id="deleted_after_authorization"),
        ],
    )
    def test_abort_unknown_job_reply_unchanged(self, capsys, server, command):
        job_id = str(uuid.uuid4())
        reply = _server_reply(server.engine, job_id, command)
        assert reply["meta"] == {"status": "invalid_job_id", "info": job_id}

        envelope = _abort_from_the_command_line(_session_that_gets(reply), job_id, capsys)

        assert _outcome(envelope) == {
            "status": "error",
            "exit_code": 1,
            "error_code": "JOB_NOT_FOUND",
            "message": f"Job '{job_id}' does not exist. — searched study 'default'",
        }

    def test_abort_authentication_error_propagates(self):
        from nvflare.tool.job.job_cli import cmd_job_abort

        args = self._make_args(force=True)
        mock_sess = MagicMock()
        mock_sess.abort_job.side_effect = AuthenticationError("bad cert")

        with patch("nvflare.tool.job.job_cli._get_session", return_value=mock_sess):
            with pytest.raises(AuthenticationError):
                cmd_job_abort(args)

    def test_abort_parser_force_flag(self):
        """abort parser should have --force flag."""
        import argparse

        from nvflare.tool.job.job_cli import def_job_cli_parser, job_sub_cmd_parser

        root = argparse.ArgumentParser()
        subs = root.add_subparsers()
        def_job_cli_parser(subs)

        parser = job_sub_cmd_parser["abort"]
        assert parser is not None
        args = parser.parse_args(["job123", "--force"])
        assert args.force is True
        assert args.job_id == "job123"
