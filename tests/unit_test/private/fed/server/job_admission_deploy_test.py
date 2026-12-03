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

"""Unit tests for job_admission.deploy_job() — focusing on timeout/failure classification.

Whether a job can run without the sites that failed is decided by its job record, not by deploy_job().

The test infrastructure stubs out all engine/fl_ctx interaction so that only
deploy_job()'s own logic is exercised."""

import os
from unittest.mock import MagicMock, patch

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import serialization
from cryptography.x509.oid import NameOID

from nvflare.apis.client import Client
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey, SecureTrainConst, SiteType
from nvflare.apis.job_def import Job
from nvflare.apis.workspace import Workspace
from nvflare.fuel.sec.cert_uri import CELL_URI_KIND, cert_uri_values, job_ca_marker_uri
from nvflare.lighter.constants import ProvFileName
from nvflare.lighter.utils import Identity, generate_cert, generate_keys, serialize_cert, serialize_pri_key
from nvflare.private.admin_defs import Message, MsgHeader, ReturnCode
from nvflare.private.defs import RequestHeader
from nvflare.private.fed.server.job_admission import deploy_job
from nvflare.private.fed.server.job_record import (
    Claimed,
    Deploy,
    Deployed,
    JobRecord,
    JobRegistry,
    LaunchSJ,
    LifecycleConfig,
    Site,
    SJLaunched,
    StartClients,
)
from nvflare.private.fed.server.job_roster import check_site_policy
from nvflare.private.fed.utils.end_cause import ProcessEndCause
from nvflare.private.fed.utils.job_cert_utils import (
    JOB_CERT_VALID_DAYS,
    get_cert_job_id,
    job_cell_scopes,
    job_cert_paths,
    read_job_cert,
    unpack_job_cert_header,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

JOB_ID = "7c9e6679-7425-40de-944b-e07fc1f90ae7"
_ADMISSION = "nvflare.private.fed.server.job_admission"


def _ok_reply():
    """Simulate a successful deployment ACK."""
    msg = Message(topic="reply", body="ok")
    msg.set_header(MsgHeader.RETURN_CODE, ReturnCode.OK)
    return msg


def _error_reply(body="deploy failed"):
    """Simulate an explicit error ACK."""
    msg = Message(topic="reply", body=body)
    msg.set_header(MsgHeader.RETURN_CODE, ReturnCode.ERROR)
    return msg


def _deploy(job, sites, fl_ctx, workspace_root="/tmp", fire_event=None):
    return deploy_job(
        job,
        sites,
        fl_ctx,
        workspace_root=workspace_root,
        job_cert_valid_days=JOB_CERT_VALID_DAYS,
        fire_event=fire_event or MagicMock(),
    )


def _build_fl_ctx(token_to_reply: dict, job_id=JOB_ID, min_sites=None, required_sites=None):
    """Build a minimal fl_ctx / engine mock for deploy_job().

    Args:
        token_to_reply: mapping of client_token -> Message|None
                        None simulates a deployment timeout for that client.
        min_sites: job.min_sites value
        required_sites: job.required_sites list (or None)

    Returns:
        (fl_ctx, engine, job, client_sites)
    """
    # Build client objects matching token_to_reply keys
    client_objects = []
    sites = {}
    for i, token in enumerate(token_to_reply):
        client_name = f"site-{i + 1}"
        c = MagicMock(spec=Client)
        c.token = token
        c.name = client_name
        c.get_fqcn.return_value = client_name
        client_objects.append(c)
        sites[client_name] = MagicMock()

    # Engine
    engine = MagicMock()
    engine.validate_targets.return_value = (client_objects, [])
    engine.get_clients.return_value = client_objects

    # AdminServer
    admin_server = MagicMock()
    admin_server.timeout = 10.0
    admin_server.send_requests_and_get_reply_dict.return_value = token_to_reply
    engine.server.admin_server = admin_server

    # fl_ctx
    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value = engine
    fl_ctx.get_peer_context.return_value = None
    deploy_detail = []
    fl_ctx.get_prop.return_value = deploy_detail
    fl_ctx.set_prop.side_effect = lambda key, val: deploy_detail.__class__  # no-op for other props

    # Job
    job = MagicMock(spec=Job)
    job.job_id = job_id
    job.meta = {}
    job.min_sites = min_sites
    job.required_sites = required_sites or []

    # Simulate a single app deployment to all client sites
    deployment = {"app": list(sites.keys())}
    job.get_deployment.return_value = deployment
    job.get_application.return_value = b"app_data"

    return fl_ctx, engine, job, sites


def test_secure_deploy_fails_without_job_ca(tmp_path):
    fl_ctx, engine, job, sites = _build_fl_ctx({"tok-1": _ok_reply()})
    (tmp_path / "startup").mkdir()
    (tmp_path / "local").mkdir()
    deploy_detail = fl_ctx.get_prop.return_value
    fl_ctx.get_prop.side_effect = lambda key, default=None: True if key == FLContextKey.SECURE_MODE else deploy_detail

    with pytest.raises(RuntimeError, match="no job CA"):
        _deploy(job, sites, fl_ctx, workspace_root=str(tmp_path))

    engine.server.admin_server.send_requests_and_get_reply_dict.assert_not_called()


def _write_server_kit_with_job_ca(startup):
    root_key, root_pub = generate_keys()
    root_cert = generate_cert(Identity("rootCA"), Identity("rootCA"), root_key, root_pub, ca=True)
    server_key, server_pub = generate_keys()
    server_cert = generate_cert(Identity("server-cn"), Identity("rootCA"), root_key, server_pub)
    job_ca_key, job_ca_pub = generate_keys()
    job_ca_cert = generate_cert(
        Identity("job_ca"),
        Identity("rootCA"),
        root_key,
        job_ca_pub,
        ca=True,
        ca_path_length=0,
        uri_names=[job_ca_marker_uri()],
    )
    (startup / "rootCA.pem").write_bytes(serialize_cert(root_cert))
    (startup / "server.crt").write_bytes(serialize_cert(server_cert))
    (startup / "server.key").write_bytes(serialize_pri_key(server_key))
    (startup / ProvFileName.JOB_CA_CERT).write_bytes(serialize_cert(job_ca_cert))
    (startup / ProvFileName.JOB_CA_KEY).write_bytes(serialize_pri_key(job_ca_key))


def _common_name(cert):
    return cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)[0].value


def test_secure_deploy_issues_server_and_client_job_credentials(tmp_path):
    startup = tmp_path / "startup"
    startup.mkdir()
    (tmp_path / "local").mkdir()
    _write_server_kit_with_job_ca(startup)
    fl_ctx, engine, job, sites = _build_fl_ctx({"tok-1": _ok_reply()})
    job.get_deployment.return_value = {"app": [SiteType.SERVER, "site-1"]}
    props = {
        FLContextKey.SECURE_MODE: True,
        FLContextKey.SERVER_CONFIG: [{SecureTrainConst.SSL_CERT: str(startup / "server.crt")}],
    }
    fl_ctx.get_prop.side_effect = lambda key, default=None: props.get(key, default)
    fl_ctx.set_prop.side_effect = lambda key, val, **kw: props.__setitem__(key, val)
    deploy_requests = []
    fire_event = MagicMock()

    def make_deploy_message(*_args, **_kwargs):
        request = Message(topic="deploy", body=b"app")
        deploy_requests.append(request)
        return request

    with (
        patch(f"{_ADMISSION}._make_deploy_message", side_effect=make_deploy_message),
        patch(f"{_ADMISSION}.AppDeployer") as deployer_cls,
        patch(f"{_ADMISSION}.require_signed_jobs", return_value=False),
    ):
        deployer_cls.return_value.deploy.return_value = ""
        ok, failed, clients = _deploy(job, sites, fl_ctx, workspace_root=str(tmp_path), fire_event=fire_event)

    assert (ok, failed) == ({"site-1"}, {})
    assert clients == engine.validate_targets.return_value[0]
    # Whether the job is deployed is known only once the site policy is checked: the caller says so.
    assert [call.args for call in fire_event.call_args_list] == [
        (EventType.DEPLOY_JOB_TO_SERVER, fl_ctx),
        (EventType.DEPLOY_JOB_TO_CLIENT, fl_ctx),
    ]
    assert "server: OK" in props[FLContextKey.JOB_DEPLOY_DETAIL]

    run_dir = Workspace(root_dir=str(tmp_path), site_name=SiteType.SERVER).get_run_dir(JOB_ID)
    sj_cert_pem, sj_key_pem = read_job_cert(run_dir)
    sj_cert = x509.load_pem_x509_certificate(sj_cert_pem)
    assert _common_name(sj_cert) == "server-cn"
    assert get_cert_job_id(sj_cert) == JOB_ID
    assert cert_uri_values(sj_cert, CELL_URI_KIND) == job_cell_scopes(SiteType.SERVER, JOB_ID)
    assert sj_cert_pem.count(b"BEGIN CERTIFICATE") == 2  # leaf + job CA, chains to the root
    assert oct(os.stat(job_cert_paths(run_dir)[1]).st_mode & 0o777) == "0o600"
    assert serialization.load_pem_private_key(sj_key_pem, None).public_key() == sj_cert.public_key()

    [deploy_request] = deploy_requests
    cj_cert_pem, cj_key_pem = unpack_job_cert_header(deploy_request.get_header(RequestHeader.JOB_CERT))
    cj_cert = x509.load_pem_x509_certificate(cj_cert_pem)
    assert _common_name(cj_cert) == "site-1"
    assert get_cert_job_id(cj_cert) == JOB_ID
    assert cert_uri_values(cj_cert, CELL_URI_KIND) == job_cell_scopes("site-1", JOB_ID)
    assert cj_cert.issuer == x509.load_pem_x509_certificate((startup / ProvFileName.JOB_CA_CERT).read_bytes()).subject
    assert cj_cert.public_key() != sj_cert.public_key()
    assert serialization.load_pem_private_key(cj_key_pem, None).public_key() == cj_cert.public_key()
    engine.server.admin_server.send_requests_and_get_reply_dict.assert_called_once()


@pytest.mark.parametrize("job_id", ["job-1", "simulate_job", JOB_ID.upper()])
def test_server_deploy_requires_uuid_job_id(tmp_path, job_id):
    for folder in ("startup", "local", job_id):
        (tmp_path / folder).mkdir()
    (tmp_path / job_id / "fl_app.txt").write_text("app")
    fl_ctx, engine, job, sites = _build_fl_ctx({"tok-1": _ok_reply()}, job_id=job_id)
    job.get_deployment.return_value = {"app": [SiteType.SERVER, "site-1"]}
    props = {}
    fl_ctx.get_prop.side_effect = lambda key, default=None: props.get(key, default)
    fl_ctx.set_prop.side_effect = lambda key, val, **kw: props.__setitem__(key, val)

    with (
        patch("nvflare.private.fed.utils.app_deployer.PrivacyService.is_scope_allowed", return_value=True),
        patch("nvflare.private.fed.utils.app_deployer.unzip_all_from_bytes"),
        patch("nvflare.private.fed.utils.app_deployer.AppAuthzService.validate_app", return_value=("", {})),
        patch("nvflare.private.fed.utils.app_deployer.AppAuthzService.authorize_app_info", return_value=(True, "")),
        patch(f"{_ADMISSION}.require_signed_jobs", return_value=False),
        patch(f"{_ADMISSION}._make_deploy_message", return_value=MagicMock()),
        pytest.raises(RuntimeError, match="invalid job id"),
    ):
        _deploy(job, sites, fl_ctx, workspace_root=str(tmp_path))

    assert props[FLContextKey.JOB_DEPLOY_DETAIL] == ["server: invalid job id"]
    assert [str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*") if path.is_file()] == [
        os.path.join(job_id, "fl_app.txt")
    ]
    assert (tmp_path / job_id / "fl_app.txt").read_text() == "app"
    engine.server.admin_server.send_requests_and_get_reply_dict.assert_not_called()


# ---------------------------------------------------------------------------
# Deployment timeout classified as failure
# ---------------------------------------------------------------------------


def _run_deploy(job, sites, fl_ctx):
    """Run deploy_job with the standard set of external dependencies patched out."""
    with (
        patch(f"{_ADMISSION}._make_deploy_message", return_value=MagicMock()),
        patch(f"{_ADMISSION}.Workspace"),
        patch(f"{_ADMISSION}.AppDeployer"),
        patch(f"{_ADMISSION}.verify_folder_signature", return_value=True),
    ):
        return _deploy(job, sites, fl_ctx)


class TestDeployJobTimeoutClassification:
    def test_timeout_reply_counted_as_failed_client(self):
        """A client that returns None (timeout) must appear in the failed sites."""
        token_to_reply = {"token-1": _ok_reply(), "token-2": None}
        fl_ctx, engine, job, sites = _build_fl_ctx(token_to_reply, min_sites=1)

        ok, failed, _ = _run_deploy(job, sites, fl_ctx)

        assert ok == {"site-1"}
        assert failed == {"site-2": "no reply (deployment timeout)"}

    def test_ok_reply_not_in_failed_clients(self):
        """A client that returns OK must not appear in the failed sites."""
        token_to_reply = {"token-1": _ok_reply()}
        fl_ctx, engine, job, sites = _build_fl_ctx(token_to_reply, min_sites=1)

        ok, failed, clients = _run_deploy(job, sites, fl_ctx)

        assert (ok, failed) == ({"site-1"}, {})
        assert [client.name for client in clients] == ["site-1"]

    @pytest.mark.parametrize("body, text", [("disk full", "disk full"), ("", f"return code {ReturnCode.ERROR}")])
    def test_explicit_error_reply_counted_as_failed_client(self, body, text):
        """An explicit error reply (non-OK return code) must appear in the failed sites, with what it says."""
        token_to_reply = {"token-1": _ok_reply(), "token-2": _error_reply(body)}
        fl_ctx, engine, job, sites = _build_fl_ctx(token_to_reply, min_sites=1)

        ok, failed, _ = _run_deploy(job, sites, fl_ctx)

        assert ok == {"site-1"}
        assert failed == {"site-2": text}

    @pytest.mark.parametrize("stated_in, prefix", [("body", ""), ("return_code", "return code ")])
    def test_huge_multi_line_refusal_is_one_bounded_line_of_the_failed_sites_and_the_deploy_detail(
        self, stated_in, prefix
    ):
        """What a site sends with its refusal is cut and flattened before it is returned and kept for the job meta."""
        # 200 kB over three lines, the second of which reads like a line of the server log.
        forged = "2026-01-01 00:00:00,000 - JobRunner - INFO - job x: finished"
        text = f"disk full\r\n{forged}\n" + "A" * 200_000
        refusal = _error_reply(text if stated_in == "body" else None)
        if stated_in == "return_code":
            refusal.set_header(MsgHeader.RETURN_CODE, text)
        fl_ctx, engine, job, sites = _build_fl_ctx({"token-1": _ok_reply(), "token-2": refusal}, min_sites=1)
        captured = {}
        fl_ctx.set_prop.side_effect = lambda key, val, **kw: captured.__setitem__(key, val)

        ok, failed, _ = _run_deploy(job, sites, fl_ctx)

        assert (ok, set(failed)) == ({"site-1"}, {"site-2"})
        kept = failed["site-2"]
        assert len(kept) == ProcessEndCause.MAX_DETAIL and kept.isprintable()
        assert kept.startswith(f"{prefix}disk full  {forged} AAAA")
        assert captured[FLContextKey.JOB_DEPLOY_DETAIL] == ["site-1: OK", f"site-2: {kept}"]

    def test_timeout_recorded_in_deploy_detail(self):
        """Timed-out clients must produce a 'deployment timeout' entry, not 'unknown'."""
        token_to_reply = {"token-1": None}
        fl_ctx, engine, job, sites = _build_fl_ctx(token_to_reply, min_sites=0)

        # Capture the deploy_detail list set on fl_ctx
        captured = {}

        def capture_set_prop(key, val, **kw):
            captured[key] = val

        fl_ctx.set_prop.side_effect = capture_set_prop

        _run_deploy(job, sites, fl_ctx)

        detail = captured.get(FLContextKey.JOB_DEPLOY_DETAIL, [])
        assert any(
            "deployment timeout" in entry for entry in detail
        ), f"Expected 'deployment timeout' in deploy_detail but got: {detail}"
        assert not any("unknown" in entry for entry in detail), f"Old 'unknown' label should not appear; got: {detail}"

    def test_mixed_outcomes_all_correctly_classified(self):
        """OK + error + timeout in one batch: only error and timeout end up in the failed sites."""
        token_to_reply = {
            "token-1": _ok_reply(),
            "token-2": _error_reply("out of memory"),
            "token-3": None,  # timeout
        }
        fl_ctx, engine, job, sites = _build_fl_ctx(token_to_reply, min_sites=1)
        captured = {}
        fl_ctx.set_prop.side_effect = lambda key, val, **kw: captured.__setitem__(key, val)

        ok, failed, clients = _run_deploy(job, sites, fl_ctx)

        assert ok == {"site-1"}
        assert failed == {"site-2": "out of memory", "site-3": "no reply (deployment timeout)"}
        # Every client that was asked is returned, also one that failed.
        assert [client.name for client in clients] == ["site-1", "site-2", "site-3"]
        assert captured[FLContextKey.JOB_DEPLOY_DETAIL] == [
            "site-1: OK",
            "site-2: out of memory",
            "site-3: no reply (deployment timeout)",
        ]

    def test_site_without_reply_entry_counts_as_timed_out(self):
        """A client that the admin server returns nothing for did not deploy."""
        fl_ctx, engine, job, sites = _build_fl_ctx({"token-1": _ok_reply(), "token-2": _ok_reply()})
        engine.server.admin_server.send_requests_and_get_reply_dict.return_value = {"token-1": _ok_reply()}

        ok, failed, _ = _run_deploy(job, sites, fl_ctx)

        assert ok == {"site-1"}
        assert failed == {"site-2": "no reply (deployment timeout)"}

    def test_site_that_is_no_longer_registered_is_a_failed_site(self):
        """A site that lost its session after the job was scheduled fails like any other site."""
        fl_ctx, engine, job, sites = _build_fl_ctx({"token-1": _ok_reply(), "token-2": _ok_reply()})
        registered = engine.validate_targets.return_value[0][:1]
        engine.validate_targets.return_value = (registered, ["site-2"])
        engine.server.admin_server.send_requests_and_get_reply_dict.return_value = {"token-1": _ok_reply()}
        captured = {}
        fl_ctx.set_prop.side_effect = lambda key, val, **kw: captured.__setitem__(key, val)

        ok, failed, clients = _run_deploy(job, sites, fl_ctx)

        assert ok == {"site-1"}
        assert failed == {"site-2": "the client is not registered"}
        assert clients == registered
        assert captured[FLContextKey.JOB_DEPLOY_DETAIL] == ["site-2: not registered", "site-1: OK"]
        [requests] = engine.server.admin_server.send_requests_and_get_reply_dict.call_args.args
        assert set(requests) == {"token-1"}


# ---------------------------------------------------------------------------
# The site policy is not judged by deploy_job
# ---------------------------------------------------------------------------


class TestDeployJobLeavesTheSitePolicyToTheJobRecord:
    def test_timeout_within_min_sites_is_returned_as_a_failed_site(self):
        """One timeout but two OK; min_sites=2."""
        token_to_reply = {
            "token-1": _ok_reply(),
            "token-2": None,
            "token-3": _ok_reply(),
        }
        fl_ctx, engine, job, sites = _build_fl_ctx(token_to_reply, min_sites=2)

        ok, failed, _ = _run_deploy(job, sites, fl_ctx)

        assert ok == {"site-1", "site-3"}
        assert set(failed) == {"site-2"}

    @pytest.mark.parametrize(
        "token_to_reply, required_sites, expected_failed",
        [
            ({"token-1": None, "token-2": None}, None, {"site-1", "site-2"}),
            ({"token-1": _ok_reply(), "token-2": None, "token-3": _error_reply("refused")}, None, {"site-2", "site-3"}),
            ({"token-1": None, "token-2": _ok_reply(), "token-3": _ok_reply()}, ["site-1"], {"site-1"}),
        ],
        ids=["none_ok", "below_min_sites", "required_site"],
    )
    def test_failures_that_break_the_site_policy_are_returned_and_not_raised(
        self, token_to_reply, required_sites, expected_failed
    ):
        fl_ctx, engine, job, sites = _build_fl_ctx(token_to_reply, min_sites=2, required_sites=required_sites)

        ok, failed, _ = _run_deploy(job, sites, fl_ctx)

        assert set(failed) == expected_failed
        assert ok == set(sites) - expected_failed
        # The same failures end the start of the job once its record has them.
        assert check_site_policy(sorted(ok), sorted(failed), job.min_sites, job.required_sites)


# ---------------------------------------------------------------------------
# From the deploy to the start of the client jobs
# ---------------------------------------------------------------------------


def test_deploy_timeout_excluded_from_start_run():
    """A client that timed out at deployment is not asked to start the job."""
    fl_ctx, engine, job, sites = _build_fl_ctx({"token-1": _ok_reply(), "token-2": None}, min_sites=1)
    for client in engine.validate_targets.return_value[0]:
        client.to_dict.return_value = {"name": client.name}

    ok, failed, clients = _run_deploy(job, sites, fl_ctx)

    registry = JobRegistry(LifecycleConfig())
    assert registry.begin_claim(JobRecord(job=job, sites={name: Site(name, sites[name]) for name in sites}))
    assert isinstance(registry.apply(JOB_ID, Claimed(True)).reply, Deploy)
    launch = registry.apply(JOB_ID, Deployed(frozenset(ok), failed, clients)).reply
    start = registry.apply(JOB_ID, SJLaunched(MagicMock(), "launch-1", None, False)).reply

    # The reservation of the site that did not deploy is given back before the server job is launched.
    assert launch == LaunchSJ(cancel=("site-2",))
    assert start == StartClients(sites=("site-1",))
