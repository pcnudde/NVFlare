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

import logging
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nvflare.apis.client import Client
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey, ServerCommandKey
from nvflare.apis.fl_context import FLContextManager
from nvflare.apis.impl.wf_comm_server import WFCommServer
from nvflare.apis.shareable import Shareable
from nvflare.private.fed.server.job_roster import (
    MAX_DETAIL_LENGTH,
    SUSPECT_MIN_GRACE,
    JobRoster,
    Liveness,
    RosterKey,
    RosterReason,
    SiteStatus,
    check_site_policy,
    clear_suspicion,
    client_dicts,
    lose_site,
    roster_if_stale,
    roster_snapshot,
    site_liveness,
    suspect_site,
)
from nvflare.private.fed.server.server_commands import HandleDeadJobCommand
from nvflare.private.fed.server.server_engine import ServerEngine
from nvflare.private.fed.server.server_runner import ServerRunner
from nvflare.private.fed.utils.end_cause import ProcessEndCause
from tests.timing_utils import WAIT_TIMEOUT, CheckedThread, ManualClock, ThreadGroup, join_thread

JOB_ID = "job-1"
ROSTER_LOGGER = "nvflare.private.fed.server.job_roster.JobRoster"
GRACE = 60.0
EPOCH = 1_700_000_000.0  # keeps disconnect times apart from the readings of the grace clock

DISCONNECTED = EventType.CLIENT_DISCONNECTED
RECONNECTED = EventType.CLIENT_RECONNECTED


def _fatal(violation):
    return EventType.FATAL_SYSTEM_ERROR, "Aborting job due to deployment policy violation: " + violation


def _ok():
    return {RosterKey.STATE: Liveness.OK, RosterKey.REASON: "", RosterKey.DETAIL: ""}


def _suspect(reason=RosterReason.NO_SESSION):
    return {RosterKey.STATE: Liveness.SUSPECT, RosterKey.REASON: reason, RosterKey.DETAIL: ""}


def _lost(reason=RosterReason.CJ_ENDED, detail=""):
    return {RosterKey.STATE: Liveness.LOST, RosterKey.REASON: reason, RosterKey.DETAIL: detail}


def _roster(version, sites, min_sites=1, required_sites=()):
    return {
        RosterKey.VERSION: version,
        RosterKey.MIN_SITES: min_sites,
        RosterKey.REQUIRED_SITES: list(required_sites),
        RosterKey.SITES: sites,
    }


def _clients(*names):
    return [Client(name, f"token-of-{name}") for name in names]


class _Harness:
    """A JobRoster on a manual clock, without its thread, that records what it asks of the server job."""

    def __init__(
        self,
        sites=("site-1", "site-2"),
        grace=GRACE,
        min_sites=1,
        required_sites=(),
        on_violation=None,
        fire_event=None,
    ):
        self.clock = ManualClock()
        self.violations = []
        self.events = []
        self.min_sites = min_sites
        self.required_sites = required_sites
        self.roster = JobRoster(
            JOB_ID,
            _clients(*sites),
            grace=grace,
            on_violation=on_violation or self.violations.append,
            fire_event=fire_event or (lambda event_type, arg: self.events.append((event_type, arg))),
            clock=self.clock.monotonic,
            wall=self.wall,
        )

    def wall(self):
        return EPOCH + self.clock.time()

    def update(self, sites, version=None):
        version = self.roster.version + 1 if version is None else version
        return self.roster.apply_update(_roster(version, sites, self.min_sites, self.required_sites))

    def advance(self, seconds):
        self.clock.advance(seconds)
        self.roster.poll()


def _close_and_join(roster):
    roster.close()
    join_thread(roster._thread)


def _roster_log(caplog):
    return [(record.levelno, record.getMessage()) for record in caplog.records if record.name == ROSTER_LOGGER]


@pytest.mark.parametrize(
    "usable, lost, min_sites, required_sites, violation",
    [
        (["site-1", "site-2"], [], 3, ["site-3"], None),
        ([], [], 1, [], None),
        ([], ["site-2", "site-1"], 0, [], "all sites lost: ['site-1', 'site-2']"),
        (["site-2"], ["site-1"], 2, [], "1 usable site(s) < min_sites 2; lost: ['site-1']"),
        (["site-2"], ["site-1"], 1, [], None),
        (["site-2"], ["site-1"], 1, ["site-1"], "required site(s) lost: ['site-1']"),
        (["site-2"], ["site-1"], 1, ["site-2"], None),
        (
            ["site-2", "site-3"],
            ["site-4", "site-1"],
            2,
            ["site-1", "site-4"],
            "required site(s) lost: ['site-1', 'site-4']",
        ),
        (["site-2"], ["site-1"], None, None, None),
    ],
    ids=[
        "nothing_lost",
        "no_client_sites",
        "all_lost",
        "below_min_sites",
        "non_required_site_lost",
        "required_site_lost",
        "other_site_required",
        "required_sites_lost_above_min_sites",
        "no_policy_values",
    ],
)
def test_site_policy(usable, lost, min_sites, required_sites, violation):
    assert check_site_policy(usable, lost, min_sites, required_sites) == violation


def _site(name, participant=True, detail=""):
    return SimpleNamespace(
        name=name, client={"name": name} if participant else None, suspect="", lost="", detail=detail
    )


def _record(*sites, admission=None, min_sites=1, required_sites=()):
    return SimpleNamespace(
        sites={site.name: site for site in sites},
        roster_version=0,
        admission=admission,
        job=SimpleNamespace(min_sites=min_sites, required_sites=list(required_sites)),
    )


def test_suspicion_is_raised_once_and_withdrawn_once():
    site = _site("site-1")
    record = _record(site)

    assert suspect_site(record, site, RosterReason.NO_SESSION) is True
    assert (site_liveness(site), record.roster_version) == ((Liveness.SUSPECT, RosterReason.NO_SESSION, ""), 1)

    assert suspect_site(record, site, RosterReason.JOB_NOT_LISTED) is False
    assert (site_liveness(site), record.roster_version) == ((Liveness.SUSPECT, RosterReason.NO_SESSION, ""), 1)

    assert clear_suspicion(record, site) is True
    assert (site_liveness(site), record.roster_version) == ((Liveness.OK, "", ""), 2)

    assert clear_suspicion(record, site) is False
    assert record.roster_version == 2


def test_loss_is_final_and_replaces_the_suspicion():
    site = _site("site-1", detail="execution_exception: out of memory")
    record = _record(site)
    suspect_site(record, site, RosterReason.JOB_NOT_LISTED)

    assert lose_site(record, site, RosterReason.CJ_ENDED) is True
    lost = (Liveness.LOST, RosterReason.CJ_ENDED, "execution_exception: out of memory")
    assert (site_liveness(site), site.suspect, record.roster_version) == (lost, "", 2)

    assert lose_site(record, site, RosterReason.CLIENT_DISABLED) is False
    assert suspect_site(record, site, RosterReason.NO_SESSION) is False
    assert clear_suspicion(record, site) is False
    assert (site_liveness(site), site.suspect, record.roster_version) == (lost, "", 2)


def test_detail_of_a_lost_site_is_cut_on_the_wire():
    site = _site("site-1", detail="x" * (MAX_DETAIL_LENGTH + 100))
    lose_site(_record(site), site, RosterReason.UNSAFE_JOB)

    assert site_liveness(site) == (Liveness.LOST, RosterReason.UNSAFE_JOB, "x" * MAX_DETAIL_LENGTH)


def test_roster_snapshot_lists_every_participant_with_its_state():
    ok, suspected, lost = _site("site-1"), _site("site-2"), _site("site-3", detail="aborted: stopped by the site")
    record = _record(ok, suspected, lost, _site("site-4", participant=False), min_sites=2, required_sites=["site-1"])
    suspect_site(record, suspected, RosterReason.JOB_NOT_LISTED)
    lose_site(record, lost, RosterReason.CJ_ENDED)

    assert client_dicts(record) == [{"name": "site-1"}, {"name": "site-2"}, {"name": "site-3"}]
    assert roster_snapshot(record) == _roster(
        2,
        {
            "site-1": _ok(),
            "site-2": _suspect(RosterReason.JOB_NOT_LISTED),
            "site-3": _lost(RosterReason.CJ_ENDED, "aborted: stopped by the site"),
        },
        min_sites=2,
        required_sites=["site-1"],
    )


def test_roster_shows_no_loss_until_the_start_step_is_over():
    """A loss during the start step must reach the server job only after the start policy has judged it."""
    failed = _site("site-2")
    record = _record(_site("site-1"), failed, admission="start_clients")
    lose_site(record, failed, RosterReason.START_FAILED)

    all_ok = _roster(0, {"site-1": _ok(), "site-2": _ok()})
    assert roster_snapshot(record) == all_ok
    assert roster_if_stale(record, 0) is None
    assert roster_if_stale(record, -1) == all_ok

    record.admission = None
    with_loss = _roster(1, {"site-1": _ok(), "site-2": _lost(RosterReason.START_FAILED)})
    assert roster_if_stale(record, 0) == with_loss
    assert roster_if_stale(record, 1) is None


def test_roster_without_update_holds_every_site_active():
    h = _Harness()
    h.roster.touch("site-1")
    h.roster.touch("site-9")
    h.advance(10 * GRACE)

    assert h.roster.version == -1
    assert [h.roster.status(site) for site in ("site-1", "site-2", "site-9")] == [
        SiteStatus.ACTIVE,
        SiteStatus.ACTIVE,
        None,
    ]
    assert [h.roster.serves(site) for site in ("site-1", "site-2", "site-9")] == [True, True, False]
    assert [h.roster.get_disconnect_time(site) for site in ("site-1", "site-2", "site-9")] == [None, None, None]
    assert (h.events, h.violations, h.roster.violation) == ([], [], None)


def test_client_of_origin_is_the_job_cell_of_a_participant():
    direct, relayed = _clients("site-1", "site-2")
    relayed.set_fqcn("relay-1.site-2")
    roster = JobRoster(
        JOB_ID, [direct, relayed], grace=GRACE, on_violation=lambda text: None, fire_event=lambda event_type, arg: None
    )

    assert roster.client_of_origin(f"site-1.{JOB_ID}") is direct
    assert roster.client_of_origin(f"relay-1.site-2.{JOB_ID}") is relayed
    for origin in ("site-1", f"site-2.{JOB_ID}", "site-1.job-2", f"site-9.{JOB_ID}"):
        assert roster.client_of_origin(origin) is None


def test_suspected_site_is_lost_when_the_grace_ends():
    h = _Harness()

    assert h.update({"site-1": _suspect()}) is True
    h.advance(GRACE - 1)
    assert (h.roster.status("site-1"), h.roster.get_disconnect_time("site-1")) == (SiteStatus.SUSPECT, None)
    assert h.events == []

    h.advance(1)
    lost_at = h.wall()
    h.advance(GRACE)
    assert (h.roster.status("site-1"), h.roster.get_disconnect_time("site-1")) == (SiteStatus.LOST, lost_at)
    assert h.roster.serves("site-1") is True
    assert h.roster.status("site-2") == SiteStatus.ACTIVE
    assert (h.events, h.violations) == ([(DISCONNECTED, "site-1")], [])


def test_suspicion_withdrawn_in_time_leaves_no_trace():
    h = _Harness()
    h.update({"site-1": _suspect()})
    h.advance(GRACE - 1)

    h.update({"site-1": _ok()})
    h.advance(GRACE)

    assert (h.roster.status("site-1"), h.roster.get_disconnect_time("site-1")) == (SiteStatus.ACTIVE, None)
    assert h.events == []


def test_sp_ok_revives_site_lost_by_grace():
    """A site whose job process never talks to the server job comes back when the server parent says ok."""
    h = _Harness()
    h.update({"site-1": _suspect(RosterReason.JOB_NOT_LISTED)})
    h.advance(GRACE)
    assert h.roster.status("site-1") == SiteStatus.LOST

    h.update({"site-1": _ok()})
    h.advance(GRACE)

    assert (h.roster.status("site-1"), h.roster.get_disconnect_time("site-1")) == (SiteStatus.ACTIVE, None)
    assert h.events == [(DISCONNECTED, "site-1"), (RECONNECTED, "site-1")]


def test_site_lost_for_good_never_comes_back(caplog):
    h = _Harness()
    h.update({"site-1": _lost()})
    lost_at = h.wall()
    assert (h.roster.status("site-1"), h.roster.get_disconnect_time("site-1")) == (SiteStatus.LOST, lost_at)
    assert h.roster.serves("site-1") is False

    h.roster.touch("site-1")
    with caplog.at_level(logging.WARNING, logger=ROSTER_LOGGER):
        assert h.update({"site-1": _ok()}) is True
    h.update({"site-1": _lost(RosterReason.CLIENT_DISABLED)})
    h.advance(GRACE)

    assert [message for _, message in _roster_log(caplog) if "ignored roster entry 'ok' of site site-1" in message]
    assert (h.roster.status("site-1"), h.roster.get_disconnect_time("site-1")) == (SiteStatus.LOST, lost_at)
    assert h.roster.serves("site-1") is False
    assert h.events == [(DISCONNECTED, "site-1")]


def test_final_loss_of_a_site_lost_by_grace_keeps_its_disconnect_time():
    h = _Harness()
    h.update({"site-1": _suspect()})
    h.advance(GRACE)
    lost_at = h.wall()

    h.clock.advance(5)
    h.update({"site-1": _lost()})
    h.roster.touch("site-1")
    h.advance(GRACE)

    assert (h.roster.status("site-1"), h.roster.get_disconnect_time("site-1")) == (SiteStatus.LOST, lost_at)
    assert h.roster.serves("site-1") is False
    assert h.events == [(DISCONNECTED, "site-1")]


def test_request_revives_site_lost_by_grace_until_it_is_silent_again():
    h = _Harness()
    h.update({"site-1": _suspect()})
    h.advance(GRACE)

    h.roster.touch("site-1")
    assert (h.roster.status("site-1"), h.roster.get_disconnect_time("site-1")) == (SiteStatus.SUSPECT, None)
    h.advance(GRACE - 1)
    assert h.roster.status("site-1") == SiteStatus.SUSPECT
    assert h.events == [(DISCONNECTED, "site-1"), (RECONNECTED, "site-1")]

    h.advance(1)
    assert (h.roster.status("site-1"), h.roster.get_disconnect_time("site-1")) == (SiteStatus.LOST, h.wall())
    assert h.events == [(DISCONNECTED, "site-1"), (RECONNECTED, "site-1"), (DISCONNECTED, "site-1")]


def test_request_postpones_the_loss_but_keeps_the_suspicion():
    """Only the server parent withdraws a suspicion: a last message of a dying job process must not."""
    h = _Harness()
    h.update({"site-1": _suspect()})
    h.advance(GRACE - 1)

    h.roster.touch("site-1")
    h.advance(GRACE - 1)
    assert (h.roster.status("site-1"), h.events) == (SiteStatus.SUSPECT, [])

    h.advance(1)
    assert (h.roster.status("site-1"), h.events) == (SiteStatus.LOST, [(DISCONNECTED, "site-1")])


def test_each_state_change_is_logged_once(caplog):
    h = _Harness()

    with caplog.at_level(logging.INFO, logger=ROSTER_LOGGER):
        caplog.clear()
        h.update({"site-1": _suspect()})
        h.update({"site-1": _suspect(RosterReason.JOB_NOT_LISTED), "site-2": _ok()})
        h.advance(GRACE)
        h.advance(GRACE)
        h.roster.touch("site-1")
        h.roster.touch("site-1")
        h.update({"site-1": _ok()})
        h.update({"site-2": _lost()})

    levels, messages = zip(*_roster_log(caplog))
    assert levels == (logging.INFO,) * 5
    assert [message.split(":")[0].split(" (")[0] for message in messages] == [
        "site site-1 is suspect",
        "site site-1 is lost",
        "site site-1 is back",
        "site site-1 is ok",
        "site site-2 is lost",
    ]


def test_unknown_site_in_update_is_ignored(caplog):
    h = _Harness()

    with caplog.at_level(logging.WARNING, logger=ROSTER_LOGGER):
        assert h.update({"site-9": _lost(), "site-2": _suspect()}) is True

    assert [message for _, message in _roster_log(caplog) if "ignored roster entry of site site-9" in message]
    assert (h.roster.status("site-9"), h.roster.status("site-2")) == (None, SiteStatus.SUSPECT)
    assert (h.events, h.violations) == ([], [])


def test_update_is_applied_only_when_newer():
    h = _Harness()

    assert h.update({"site-1": _ok(), "site-2": _ok()}, version=0) is True
    assert h.update({"site-1": _suspect()}, version=2) is True
    assert h.update({"site-1": _lost()}, version=2) is False
    assert h.update({"site-1": _ok()}, version=1) is False
    assert (h.roster.version, h.roster.status("site-1")) == (2, SiteStatus.SUSPECT)

    assert h.update({"site-2": _suspect()}, version=3) is True
    assert (h.roster.version, h.roster.status("site-1"), h.roster.status("site-2")) == (
        3,
        SiteStatus.SUSPECT,
        SiteStatus.SUSPECT,
    )


@pytest.mark.parametrize(
    "damage, error",
    [
        (lambda roster: roster.pop(RosterKey.VERSION), KeyError),
        (lambda roster: roster.update({RosterKey.VERSION: "1"}), ValueError),
        (lambda roster: roster.pop(RosterKey.MIN_SITES), KeyError),
        (lambda roster: roster.pop(RosterKey.REQUIRED_SITES), KeyError),
        (lambda roster: roster.pop(RosterKey.SITES), KeyError),
        (lambda roster: roster.update({RosterKey.SITES: ["site-1"]}), ValueError),
        (lambda roster: roster[RosterKey.SITES].update({"site-2": "lost"}), ValueError),
        (lambda roster: roster[RosterKey.SITES]["site-2"].pop(RosterKey.STATE), KeyError),
        (lambda roster: roster[RosterKey.SITES]["site-2"].update({RosterKey.STATE: "dead"}), ValueError),
    ],
    ids=[
        "no_version",
        "version_not_int",
        "no_min_sites",
        "no_required_sites",
        "no_sites",
        "sites_not_dict",
        "site_entry_not_dict",
        "no_state",
        "unknown_state",
    ],
)
def test_malformed_roster_raises_and_changes_nothing(damage, error):
    h = _Harness()
    roster = _roster(1, {"site-1": _lost(), "site-2": _suspect()}, min_sites=2)
    damage(roster)

    with pytest.raises(error):
        h.roster.apply_update(roster)

    h.advance(GRACE)
    assert (h.roster.version, h.roster.status("site-1"), h.roster.status("site-2")) == (
        -1,
        SiteStatus.ACTIVE,
        SiteStatus.ACTIVE,
    )
    assert (h.events, h.violations) == ([], [])


@pytest.mark.parametrize(
    "lost, min_sites, required_sites, violation",
    [
        ({"site-3": _lost()}, 2, [], None),
        ({"site-3": _lost()}, 3, [], "2 usable site(s) < min_sites 3; lost: ['site-3']"),
        ({"site-3": _lost()}, 1, ["site-3"], "required site(s) lost: ['site-3']"),
        (
            {"site-1": _lost(), "site-2": _lost(RosterReason.START_FAILED), "site-3": _lost()},
            0,
            [],
            "all sites lost: ['site-1', 'site-2', 'site-3']",
        ),
        (
            {"site-3": _lost(RosterReason.UNSAFE_JOB, "component X is not authorized")},
            1,
            [],
            "site site-3 rejected the job as unsafe: component X is not authorized",
        ),
    ],
    ids=["tolerated", "below_min_sites", "required_site", "all_lost", "unsafe_job"],
)
def test_cj_ended_is_lost_at_once_and_policy_decides(lost, min_sites, required_sites, violation):
    h = _Harness(sites=("site-1", "site-2", "site-3"), min_sites=min_sites, required_sites=required_sites)

    h.update(lost)

    assert (h.roster.status("site-3"), h.roster.get_disconnect_time("site-3")) == (SiteStatus.LOST, h.wall())
    assert h.violations == ([violation] if violation else [])
    assert h.roster.violation == violation
    h.roster.poll()
    assert h.events == ([_fatal(violation)] if violation else []) + [(DISCONNECTED, site) for site in lost]


def test_loss_by_grace_is_judged_with_the_policy_of_the_last_roster():
    h = _Harness(min_sites=1)
    h.update({"site-1": _suspect()})
    h.min_sites = 2
    h.update({})
    h.advance(GRACE - 1)
    assert h.violations == []

    h.advance(1)

    violation = "1 usable site(s) < min_sites 2; lost: ['site-1']"
    assert h.violations == [violation]
    assert h.events == [_fatal(violation), (DISCONNECTED, "site-1")]


def test_unsafe_rejection_of_a_site_lost_by_grace_still_ends_the_job():
    h = _Harness(sites=("site-1", "site-2", "site-3"))
    h.update({"site-1": _suspect()})
    h.advance(GRACE)
    assert h.violations == []

    h.update({"site-1": _lost(RosterReason.UNSAFE_JOB, "unsigned custom code")})
    h.roster.poll()

    violation = "site site-1 rejected the job as unsafe: unsigned custom code"
    assert h.violations == [violation]
    assert h.events == [(DISCONNECTED, "site-1"), _fatal(violation)]


def test_only_the_first_violation_is_reported():
    h = _Harness(sites=("site-1", "site-2", "site-3"), min_sites=3)
    h.update({"site-1": _lost()})
    first = "2 usable site(s) < min_sites 3; lost: ['site-1']"

    h.update({"site-2": _suspect()})
    h.advance(GRACE)
    h.update({"site-3": _lost(RosterReason.UNSAFE_JOB)})
    h.roster.poll()

    assert (h.violations, h.roster.violation) == ([first], first)
    assert h.events == [_fatal(first), (DISCONNECTED, "site-1"), (DISCONNECTED, "site-2"), (DISCONNECTED, "site-3")]


def test_remove_client_is_not_a_loss_with_fail_fast():
    """A fail-fast job (configured grace 0, every site required) survives a transient lack of a session."""
    configured_grace = 0.0
    h = _Harness(grace=max(configured_grace, SUSPECT_MIN_GRACE), min_sites=2)

    h.update({"site-1": _suspect(RosterReason.NO_SESSION)})
    h.advance(13.0)
    assert (h.roster.status("site-1"), h.roster.get_disconnect_time("site-1")) == (SiteStatus.SUSPECT, None)
    h.update({"site-1": _ok()})
    h.advance(SUSPECT_MIN_GRACE)

    assert (h.roster.status("site-1"), h.roster.get_disconnect_time("site-1")) == (SiteStatus.ACTIVE, None)
    assert (h.events, h.violations, h.roster.violation) == ([], [], None)


def test_closed_roster_ignores_updates(caplog):
    """Sites that go away while the job ends are not losses; what happened before is still reported."""
    h = _Harness(sites=("site-1", "site-2", "site-3"), min_sites=2)
    h.update({"site-1": _suspect(), "site-3": _lost()})

    h.roster.close()
    with caplog.at_level(logging.INFO, logger=ROSTER_LOGGER):
        caplog.clear()
        assert h.update({"site-1": _ok(), "site-2": _lost(), "site-9": _lost()}) is False
        h.roster.touch("site-1")
        h.advance(GRACE)

    assert _roster_log(caplog) == []
    assert [h.roster.status(site) for site in ("site-1", "site-2", "site-3")] == [
        SiteStatus.SUSPECT,
        SiteStatus.ACTIVE,
        SiteStatus.LOST,
    ]
    assert (h.roster.get_disconnect_time("site-1"), h.roster.get_disconnect_time("site-2")) == (None, None)
    assert (h.roster.version, h.violations, h.roster.violation) == (0, [], None)
    assert h.events == [(DISCONNECTED, "site-3")]


@pytest.mark.parametrize(
    "is_lost",
    [
        lambda roster: roster.get_disconnect_time("site-1") is not None,
        lambda roster: roster.status("site-1") == SiteStatus.LOST,
    ],
    ids=["get_disconnect_time", "status"],
)
def test_query_expires_due_site_without_the_thread(is_lost):
    """A task monitor must see the end of a grace, and the job must stop, while the roster thread is busy."""
    h = _Harness(min_sites=2)
    h.update({"site-1": _suspect()})
    h.clock.advance(GRACE - 1)
    assert not is_lost(h.roster)
    h.clock.advance(1)
    lost_at = h.wall()

    assert is_lost(h.roster)

    violation = "1 usable site(s) < min_sites 2; lost: ['site-1']"
    assert (h.violations, h.events) == ([violation], [])
    h.clock.advance(5)
    assert h.roster.get_disconnect_time("site-1") == lost_at
    h.roster.poll()
    assert (h.violations, h.events) == ([violation], [_fatal(violation), (DISCONNECTED, "site-1")])


def test_violation_does_not_wait_for_event_handlers():
    """The job is stopped by the thread that detects the violation, also while an event handler hangs."""
    in_handler, release = threading.Event(), threading.Event()
    fired, violations = [], []

    def fire_event(event_type, arg):
        fired.append((event_type, arg))
        in_handler.set()
        release.wait()

    def on_violation(text):
        violations.append(text)
        roster.close()

    roster = JobRoster(
        JOB_ID, _clients("site-1", "site-2", "site-3"), grace=GRACE, on_violation=on_violation, fire_event=fire_event
    )
    roster.apply_update(_roster(1, {"site-1": _lost()}, min_sites=2))
    violation = "1 usable site(s) < min_sites 2; lost: ['site-1', 'site-2']"
    roster.start()
    try:
        assert in_handler.wait(WAIT_TIMEOUT), "the roster thread did not fire the first event"

        roster.apply_update(_roster(2, {"site-2": _lost()}, min_sites=2))

        assert violations == [violation]
        assert fired == [(DISCONNECTED, "site-1")]
    finally:
        release.set()
        _close_and_join(roster)
    assert fired == [(DISCONNECTED, "site-1"), _fatal(violation), (DISCONNECTED, "site-2")]


class _WakeupClock(ManualClock):
    """Counts the readings of the roster thread, which takes one, under the roster lock, whenever it wakes up."""

    def __init__(self):
        super().__init__()
        self._wakeups = threading.Semaphore(0)

    def monotonic(self):
        if threading.current_thread().name == "job_roster":
            self._wakeups.release()
        return self.time()

    def roster_thread_woke_up(self):
        return self._wakeups.acquire(timeout=WAIT_TIMEOUT)


def test_idle_roster_thread_fires_the_events_of_a_violation_after_the_stop_request():
    """The stop request must be the first to say why the job ends, also when it closes the roster on its way."""
    clock = _WakeupClock()
    order, woke = [], []

    def on_violation(text):
        woke.append(clock.roster_thread_woke_up())  # for the loss
        roster.close()
        woke.append(clock.roster_thread_woke_up())  # for the close: what it fires too early is fired by now
        order.append("on_violation")

    roster = JobRoster(
        JOB_ID,
        _clients("site-1", "site-2"),
        grace=GRACE,
        on_violation=on_violation,
        fire_event=lambda event_type, arg: order.append(event_type),
        clock=clock.monotonic,
    )
    roster.start()
    try:
        assert clock.roster_thread_woke_up(), "the roster thread did not start"
        roster.apply_update(_roster(1, {"site-1": _lost()}, min_sites=2))
    finally:
        _close_and_join(roster)

    assert woke == [True, True]
    assert order == ["on_violation", EventType.FATAL_SYSTEM_ERROR, DISCONNECTED]


def test_grace_that_ends_during_the_stop_request_is_logged(caplog):
    """The roster thread holds the events back, not the record of a loss it finds in the meantime."""
    clock = _WakeupClock()
    fired, woke = [], []

    def on_violation(text):
        woke.append(clock.roster_thread_woke_up())

    roster = JobRoster(
        JOB_ID,
        _clients("site-1", "site-2", "site-3"),
        grace=GRACE,
        on_violation=on_violation,
        fire_event=lambda event_type, arg: fired.append((event_type, arg)),
        clock=clock.monotonic,
    )
    roster.apply_update(_roster(1, {"site-2": _suspect()}, min_sites=3))
    roster.start()
    with caplog.at_level(logging.INFO, logger=ROSTER_LOGGER):
        try:
            assert clock.roster_thread_woke_up(), "the roster thread did not start"
            clock.advance(GRACE)
            roster.apply_update(_roster(2, {"site-1": _lost()}, min_sites=3))
        finally:
            _close_and_join(roster)

    violation = "2 usable site(s) < min_sites 3; lost: ['site-1']"
    assert woke == [True]
    assert [message for _, message in _roster_log(caplog) if message.startswith("site site-2 is lost")]
    assert fired == [_fatal(violation), (DISCONNECTED, "site-1"), (DISCONNECTED, "site-2")]


def test_poll_holds_the_events_of_a_violation_until_the_stop_request_returned():
    in_stop_request, release = threading.Event(), threading.Event()

    def on_violation(text):
        in_stop_request.set()
        release.wait()
        h.violations.append(text)

    h = _Harness(min_sites=2, on_violation=on_violation)
    with ThreadGroup(release) as workers:
        workers.start(h.update, {"site-1": _lost()})
        assert in_stop_request.wait(WAIT_TIMEOUT), "the violation was not reported"
        h.roster.poll()
        assert h.events == []

    h.roster.poll()
    violation = "1 usable site(s) < min_sites 2; lost: ['site-1']"
    assert (h.violations, h.events) == ([violation], [_fatal(violation), (DISCONNECTED, "site-1")])


def test_event_handler_may_wait_for_roster_calls_of_another_thread():
    """Events are fired without the roster lock: a handler that needs the roster elsewhere must not hang."""
    fired, answers, workers = [], [], []

    def use_roster():
        h.roster.touch("site-2")
        answers.append((h.roster.status("site-2"), h.roster.get_disconnect_time("site-1")))

    def fire_event(event_type, arg):
        worker = CheckedThread(target=use_roster)
        workers.append(worker)
        worker.start()
        worker.join(WAIT_TIMEOUT)
        fired.append((event_type, arg, "worker hangs" if worker.is_alive() else "worker done"))

    h = _Harness(sites=("site-1", "site-2", "site-3"), fire_event=fire_event)
    h.update({"site-1": _lost(), "site-2": _suspect()})
    lost_at = h.wall()
    try:
        h.roster.poll()
    finally:
        for worker in workers:
            join_thread(worker)

    assert fired == [(DISCONNECTED, "site-1", "worker done")]
    assert answers == [(SiteStatus.SUSPECT, lost_at)]


def test_failing_handlers_are_contained():
    """Neither a failing event handler nor a failing stop request may cost a later event or a query answer."""
    fired, violations = [], []

    def fire_event(event_type, arg):
        fired.append((event_type, arg))
        raise RuntimeError("handler failed")

    def on_violation(text):
        violations.append(text)
        raise RuntimeError("stop failed")

    h = _Harness(min_sites=2, on_violation=on_violation, fire_event=fire_event)
    h.update({"site-1": _suspect()})
    h.clock.advance(GRACE)

    assert h.roster.get_disconnect_time("site-1") == h.wall()
    h.roster.poll()

    violation = "1 usable site(s) < min_sites 2; lost: ['site-1']"
    assert (violations, h.roster.violation) == ([violation], violation)
    assert fired == [_fatal(violation), (DISCONNECTED, "site-1")]


def _server_job_engine(roster):
    """The engine of a server job process that holds the roster of its job."""
    engine = ServerEngine(server=MagicMock(), args=SimpleNamespace(set=[]), client_manager=MagicMock())
    engine.run_manager = MagicMock()
    engine.job_roster = roster
    return engine


def _workflow(engine, workflow_id):
    communicator = WFCommServer()
    communicator._engine = engine
    return SimpleNamespace(id=workflow_id, controller=SimpleNamespace(communicator=communicator))


def _report_from_parent(engine, runner, site, reason):
    """Hands the server job the report of its parent about one site, as the command agent does."""
    fl_ctx = FLContextManager(engine=engine, identity_name="server", job_id=JOB_ID).new_context()
    fl_ctx.set_prop(FLContextKey.RUNNER, runner, private=True, sticky=False)
    report = Shareable()
    report.set_header(ServerCommandKey.FL_CLIENT, site)
    report.set_header(ServerCommandKey.REASON, reason)
    HandleDeadJobCommand().process(report, fl_ctx)


@pytest.mark.parametrize("reported", ["during_the_first_workflow", "between_workflows"])
def test_roster_state_survives_workflow_change(reported):
    """A site that the server parent reports once stays lost for every workflow that the job runs afterwards."""
    h = _Harness()
    engine = _server_job_engine(h.roster)
    runner = ServerRunner(config=MagicMock(), job_id=JOB_ID, engine=engine, end_cause=ProcessEndCause())
    first, second = _workflow(engine, "first"), _workflow(engine, "second")

    runner.current_wf = first if reported == "during_the_first_workflow" else None
    _report_from_parent(engine, runner, "site-1", "client dead")
    h.advance(GRACE)
    lost_at = h.wall()
    runner.current_wf = second
    h.advance(GRACE)

    for workflow in (second, first):
        communicator = workflow.controller.communicator
        assert communicator.get_client_disconnect_time("site-1") == lost_at, workflow.id
        assert communicator.get_client_disconnect_time("site-2") is None, workflow.id
    assert h.events == [(DISCONNECTED, "site-1")]


def test_previous_workflow_cannot_abort_next():
    """A communicator holds no lost-site state: one whose workflow is over cannot end the job for a site that is back."""
    h = _Harness(min_sites=2)
    engine = _server_job_engine(h.roster)
    previous, current = (_workflow(engine, name).controller.communicator for name in ("previous", "current"))
    h.update({"site-1": _suspect()})
    h.advance(GRACE - 1)

    h.update({"site-1": _ok()})
    h.advance(GRACE)
    for communicator in (previous, current):
        communicator.check_tasks()

    assert [wf.get_client_disconnect_time("site-1") for wf in (previous, current)] == [None, None]
    assert (h.events, h.violations) == ([], [])
    engine.server.stop_run.assert_not_called()
    engine.run_manager.fire_event.assert_not_called()


@pytest.mark.parametrize(
    "reason, violation",
    [
        (RosterReason.CJ_ENDED, None),
        (RosterReason.UNSAFE_JOB, "site site-1 rejected the job as unsafe: "),
        (RosterReason.START_FAILED, None),
        (RosterReason.CLIENT_DISABLED, None),
    ],
)
def test_report_suspect_with_a_final_reason_is_a_loss_at_once(reason, violation):
    h = _Harness(sites=("site-1", "site-2", "site-3"))
    h.update({})

    h.roster.report_suspect("site-1", reason)

    assert (h.roster.status("site-1"), h.roster.get_disconnect_time("site-1")) == (SiteStatus.LOST, h.wall())
    assert h.roster.serves("site-1") is False
    assert h.violations == ([violation] if violation else [])
    h.roster.touch("site-1")
    h.advance(GRACE)
    assert h.roster.status("site-1") == SiteStatus.LOST
    assert h.events == ([_fatal(violation)] if violation else []) + [(DISCONNECTED, "site-1")]


def test_report_suspect_with_a_final_reason_is_judged_by_the_site_policy():
    h = _Harness(min_sites=2)
    h.update({})

    h.roster.report_suspect("site-2", RosterReason.CJ_ENDED)
    h.roster.poll()

    violation = "1 usable site(s) < min_sites 2; lost: ['site-2']"
    assert (h.violations, h.events) == ([violation], [_fatal(violation), (DISCONNECTED, "site-2")])


@pytest.mark.parametrize("reason", ["missing job on client", "client dead", RosterReason.JOB_NOT_LISTED])
def test_report_suspect_with_any_other_reason_is_a_suspicion_with_the_grace(reason):
    h = _Harness(min_sites=2)
    h.update({})

    h.roster.report_suspect("site-1", reason)
    h.advance(GRACE - 1)
    assert (h.roster.status("site-1"), h.roster.serves("site-1")) == (SiteStatus.SUSPECT, True)
    assert (h.events, h.violations) == ([], [])

    h.advance(1)
    violation = "1 usable site(s) < min_sites 2; lost: ['site-1']"
    assert h.roster.status("site-1") == SiteStatus.LOST
    assert (h.violations, h.events) == ([violation], [_fatal(violation), (DISCONNECTED, "site-1")])


def test_report_suspect_is_idempotent(caplog):
    """The server parent repeats its report with every heartbeat of the site: only the first one counts."""
    h = _Harness(sites=("site-1", "site-2", "site-3"))
    h.update({})

    with caplog.at_level(logging.INFO, logger=ROSTER_LOGGER):
        caplog.clear()
        h.roster.report_suspect("site-1", "missing job on client")
        h.advance(GRACE - 1)
        h.roster.report_suspect("site-1", "missing job on client")
        h.roster.report_suspect("site-1", "client dead")
        h.advance(1)
        lost_by_grace_at = h.wall()
        h.roster.report_suspect("site-1", "missing job on client")

        h.roster.report_suspect("site-2", RosterReason.CJ_ENDED)
        lost_at = h.wall()
        h.clock.advance(5)
        h.roster.report_suspect("site-2", RosterReason.CJ_ENDED)
        h.roster.report_suspect("site-2", RosterReason.CLIENT_DISABLED)
        h.roster.report_suspect("site-2", "missing job on client")
        h.advance(GRACE)

    assert [message.split(" (")[0].split(":")[0] for _, message in _roster_log(caplog)] == [
        "site site-1 is suspect",
        "site site-1 is lost",
        "site site-2 is lost",
    ]
    assert (h.roster.get_disconnect_time("site-1"), h.roster.get_disconnect_time("site-2")) == (
        lost_by_grace_at,
        lost_at,
    )
    assert h.roster.version == 0
    assert (h.events, h.violations) == ([(DISCONNECTED, "site-1"), (DISCONNECTED, "site-2")], [])


def test_report_suspect_of_a_site_that_takes_no_part_changes_nothing():
    h = _Harness()

    h.roster.report_suspect("site-9", RosterReason.CJ_ENDED)
    h.roster.report_suspect("site-9", "client dead")
    h.advance(GRACE)

    assert h.roster.status("site-9") is None
    assert (h.events, h.violations) == ([], [])


def test_closed_roster_ignores_reports():
    h = _Harness(min_sites=2)
    h.update({})
    h.roster.close()

    h.roster.report_suspect("site-1", RosterReason.CJ_ENDED)
    h.roster.report_suspect("site-2", "client dead")
    h.advance(GRACE)

    assert [h.roster.status(site) for site in ("site-1", "site-2")] == [SiteStatus.ACTIVE, SiteStatus.ACTIVE]
    assert (h.events, h.violations) == ([], [])


def test_roster_started_after_close_fires_the_queued_events_and_ends():
    h = _Harness()
    h.update({"site-1": _lost()})
    h.roster.close()

    h.roster.start()
    join_thread(h.roster._thread)

    assert h.events == [(DISCONNECTED, "site-1")]


def test_roster_thread_loses_a_silent_suspect_and_ends_on_close():
    """Smoke test of the real thread and clock: it wakes up for a grace that starts while it waits."""
    disconnected = threading.Event()
    fired, violations = [], []

    def fire_event(event_type, arg):
        fired.append((event_type, arg))
        disconnected.set()

    roster = JobRoster(
        JOB_ID, _clients("site-1", "site-2"), grace=0.05, on_violation=violations.append, fire_event=fire_event
    )
    roster.start()
    try:
        roster.apply_update(_roster(1, {"site-1": _suspect()}))
        assert disconnected.wait(WAIT_TIMEOUT), "the roster thread did not end the grace"
        assert (fired, violations) == ([(DISCONNECTED, "site-1")], [])
        assert roster.status("site-1") == SiteStatus.LOST
    finally:
        _close_and_join(roster)
