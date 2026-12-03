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

"""A running job across a server shutdown, a server kill and a client parent kill, in a provisioned federation."""

import importlib
import os
import socket
import subprocess
import sys
import time
from contextlib import ExitStack, closing, suppress
from pathlib import Path

import psutil
import pytest
import yaml

from nvflare.apis.job_def import JobMetaKey
from nvflare.fuel.flare_api.api_spec import JobNotFound, TargetType
from nvflare.fuel.flare_api.flare_api import Session
from nvflare.fuel.hci.proto import AbortJobResult
from nvflare.job_config.api import FedJob
from nvflare.recipe import PocEnv
from nvflare.tool.poc.poc_commands import POC_SERVICE_CONSOLE_LOG, get_prod_dir
from tests.process_test_utils import process_running, wait_for_processes

ADMIN = "super@test.org"
SERVER = "localhost"
SITES = ("site-1", "site-2")

# Longer than any test: only a stop, the loss of the server or a violated site policy ends such a job.
ENDLESS = dict(rounds=1000, task_seconds=3.0)

START_TIMEOUT = 60.0
STOP_TIMEOUT = 60.0
# A client job ends by itself within about ten seconds of the loss of its parent; the job it ran goes on for a minute.
ORPHAN_TIMEOUT = 30.0


def _wait_for(read, timeout, what, interval=0.2):
    deadline = time.monotonic() + timeout
    while True:
        value = read()
        if value:
            return value
        if time.monotonic() >= deadline:
            pytest.fail(f"{what} not seen within {timeout:.0f} seconds")
        time.sleep(interval)


def _wait_for_status(session, job_id, expected, timeout):
    def reached():
        status = session.get_job_meta(job_id)[JobMetaKey.STATUS.value]
        assert status == expected or not status.startswith("FINISHED:"), f"job {job_id} ended as {status}"
        return status == expected

    _wait_for(reached, timeout, f"status {expected} of job {job_id}")


def _processes(marker):
    """The running processes whose command line names the marker: a job id or a workspace folder."""
    return [
        process
        for process in psutil.process_iter(["cmdline"])
        if marker in " ".join(process.info["cmdline"] or []) and process_running(process)
    ]


def _end_processes(marker, grace=15.0):
    """Lets a stop that is under way finish, then kills what is left."""
    wait_for_processes(_processes(marker), grace)
    deadline = time.monotonic() + grace
    while leftovers := _processes(marker):
        assert time.monotonic() < deadline, f"processes survived a kill: {leftovers}"
        for process in leftovers:
            with suppress(psutil.NoSuchProcess):
                process.kill()
        wait_for_processes(leftovers, 1.0)


class Federation:
    """A provisioned server and two sites, each a process that its start script restarts when it dies."""

    def __init__(self, env, jobs, prod_dir, job_root):
        self.env = env
        self.jobs = jobs
        self.prod_dir = prod_dir
        self.job_root = job_root

    def job(self, name, rounds=1, task_seconds=0.5):
        job = FedJob(name=name, min_clients=len(SITES))
        job.to(self.jobs.RoundController(rounds=rounds, task_seconds=task_seconds), "server")
        job.to_clients(self.jobs.HoldExecutor(), tasks=[self.jobs.TASK_NAME])
        return job

    def start(self, job):
        """Starts the federation and submits its first job."""
        return self.env.deploy(job)

    def submit(self, session, job):
        job.export_job(str(self.job_root))
        return session.submit_job(str(self.job_root / job.name))

    def session(self, timeout=60.0):
        """Opens an admin session, trying again while the server does not accept one."""
        deadline = time.monotonic() + timeout
        while True:
            session = Session(ADMIN, str(self.prod_dir / ADMIN))
            try:
                session.try_connect(10.0)
                return session
            except BaseException as error:
                # A session that is left open keeps the test process alive, also after a test timeout or an interrupt.
                with suppress(Exception):
                    session.close()
                if not isinstance(error, Exception) or time.monotonic() >= deadline:
                    raise
            time.sleep(0.5)

    def wait_for_tasks(self, job_id):
        """Waits until every site has started a task of the job: its executor marks the run folder then."""
        markers = [self.prod_dir / site / job_id / self.jobs.TASK_STARTED for site in SITES]
        _wait_for(lambda: all(m.exists() for m in markers), START_TIMEOUT, f"a task of job {job_id} at every site")

    def process(self, participant, pid_file="pid.fl"):
        """The running process that a pid file of the participant names: its parent process by default."""
        folder = self.prod_dir / participant
        try:
            process = psutil.Process(int((folder / pid_file).read_text()))
            started_for_participant = str(folder) in " ".join(process.cmdline())
        except (OSError, ValueError, psutil.Error):
            return None
        return process if started_for_participant and process_running(process) else None

    def supervisor(self, participant):
        return self.process(participant, "daemon_pid.fl")

    def job_processes(self, job_id, participant):
        folder = str(self.prod_dir / participant)
        return [process for process in _processes(job_id) if folder in " ".join(process.info["cmdline"])]

    def start_server(self):
        server = self.prod_dir / SERVER
        with open(server / POC_SERVICE_CONSOLE_LOG, "a") as console:
            subprocess.run(
                [str(server / "startup" / "start.sh")], stdout=console, stderr=subprocess.STDOUT, check=True, timeout=30
            )


@pytest.fixture
def federation(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(repo / "tests/integration_test/data/job_lifecycle"))
    jobs = importlib.import_module("lifecycle_job")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(repo), os.environ.get("PYTHONPATH", ""))))
    monkeypatch.setenv("PATH", os.pathsep.join((str(Path(sys.executable).parent), os.environ["PATH"])))
    monkeypatch.delenv("NVFLARE_HOME", raising=False)
    poc_module = importlib.import_module("nvflare.recipe.poc_env")
    monkeypatch.setattr(poc_module, "get_poc_workspace", lambda: str(tmp_path / "poc"))

    project = yaml.safe_load((repo / "tests/integration_test/data/projects/client_api.yml").read_text())
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.socket()) for _ in range(2)]
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        server = next(p for p in project["participants"] if p["type"] == "server")
        server["fed_learn_port"], server["admin_port"] = [s.getsockname()[1] for s in sockets]
    project_path = tmp_path / "project.yml"
    project_path.write_text(yaml.safe_dump(project))
    env = PocEnv(num_clients=len(SITES), username=ADMIN, project_conf_path=str(project_path))
    prod_dir = Path(get_prod_dir(env.poc_workspace, project["name"]))
    try:
        yield Federation(env, jobs, prod_dir, tmp_path / "jobs")
    finally:
        try:
            env.stop(clean_up=False)
        finally:
            _end_processes(env.poc_workspace)


@pytest.mark.timeout(240)
def test_abort_then_server_restart_keeps_the_aborted_verdict(federation):
    job_id = federation.start(federation.job("abort_then_restart", **ENDLESS))
    server, supervisor = federation.process(SERVER), federation.supervisor(SERVER)
    assert server and supervisor
    with closing(federation.session()) as session:
        _wait_for_status(session, job_id, "RUNNING", START_TIMEOUT)
        federation.wait_for_tasks(job_id)
        assert session.abort_job(job_id)["result"] == AbortJobResult.ABORT_REQUESTED
        # A server alone refuses to shut down while clients are registered; "all" stops the clients first.
        session.shutdown(TargetType.ALL, wait=False)
    _, running = wait_for_processes([server, supervisor], STOP_TIMEOUT)
    assert not running, "the server did not shut down"

    federation.start_server()
    with closing(federation.session()) as session:
        meta = session.get_job_meta(job_id)
        assert meta[JobMetaKey.STATUS.value] == "FINISHED:ABORTED"
        # The abort and its cause are read back from the job store after the restart. Whether the job was published
        # before the server exited or when it started again depends on timing, and neither is required here.
        cause = meta[JobMetaKey.END_CAUSE.value]
        assert cause["source"] == "admin_abort"
        assert cause["reason"].startswith("aborted by")
        assert session.abort_job(job_id)["result"] == AbortJobResult.ALREADY_FINISHED
        session.delete_job(job_id)
        with pytest.raises(JobNotFound):
            session.get_job_meta(job_id)


@pytest.mark.timeout(240)
def test_server_kill_abandons_the_running_job_and_clients_stop(federation):
    job_id = federation.start(federation.job("server_kill", **ENDLESS))
    with closing(federation.session()) as session:
        _wait_for_status(session, job_id, "RUNNING", START_TIMEOUT)
    federation.wait_for_tasks(job_id)
    assert all(federation.job_processes(job_id, participant) for participant in (SERVER, *SITES))

    server = federation.process(SERVER)
    server.kill()
    _, running = wait_for_processes([server], STOP_TIMEOUT)
    assert not running

    with closing(federation.session()) as session:
        _wait_for_status(session, job_id, "FINISHED:ABANDONED", START_TIMEOUT)
        _wait_for(lambda: not _processes(job_id), 60.0, f"the end of every process of job {job_id}")
        _wait_for(
            lambda: {client.name for client in session.get_system_info().client_info} == set(SITES),
            START_TIMEOUT,
            "both sites registered with the new server",
        )
        next_job_id = federation.submit(session, federation.job("after_server_restart"))
        _wait_for_status(session, next_job_id, "FINISHED:COMPLETED", 90.0)


@pytest.mark.timeout(240)
def test_client_parent_restart_is_seen_by_the_running_job(federation):
    job_id = federation.start(federation.job("client_parent_restart", **ENDLESS))
    with closing(federation.session()) as session:
        _wait_for_status(session, job_id, "RUNNING", START_TIMEOUT)
        federation.wait_for_tasks(job_id)
        assert federation.job_processes(job_id, "site-1")

        client_parent = federation.process("site-1")
        client_parent.kill()
        deadline = time.monotonic() + 150.0
        _wait_for(
            lambda: not federation.job_processes(job_id, "site-1"),
            ORPHAN_TIMEOUT,
            "the end of the client job of site-1 after the loss of its parent",
        )

        def restarted():
            replacement = federation.process("site-1")
            return replacement is not None and replacement != client_parent

        _wait_for(restarted, deadline - time.monotonic(), "a new client parent of site-1")
        # The job needs both sites.
        _wait_for_status(session, job_id, "FINISHED:EXECUTION_EXCEPTION", deadline - time.monotonic())
