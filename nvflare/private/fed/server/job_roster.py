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

"""The sites that take part in a job, and which of them are gone.

The server parent process states what it knows about every participant of a job (``Liveness``) and
passes that state to the server job process as a versioned roster dict. The server job process keeps
it in one ``JobRoster`` for the whole job and adds the one thing only it can see: whether the site's
job process still sends requests. The roster is the only place where a missing site becomes an event,
a disconnect time or the end of the job.
"""

import logging
import threading
import time
from typing import Callable, Dict, Iterable, List, NamedTuple, Optional, Tuple

from nvflare.apis.client import Client
from nvflare.apis.event_type import EventType
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.utils.log_utils import get_obj_logger
from nvflare.security.logging import secure_format_exception, secure_log_traceback

# Seconds. The shortest grace of a suspicion: one can be wrong for about a client heartbeat period (10 by default).
SUSPECT_MIN_GRACE = 30.0
MAX_DETAIL_LENGTH = 512


class Liveness:
    """What the server parent states about a participant."""

    OK = "ok"
    SUSPECT = "suspect"
    LOST = "lost"  # final: a lost site never comes back into the job


class RosterReason:
    # suspicions
    NO_SESSION = "no_session"  # the site has no registered session
    JOB_NOT_LISTED = "job_not_listed"  # the site's heartbeat does not list the job
    START_NO_REPLY = "start_no_reply"  # no reply to the start request, tolerated by the site policy

    # final losses
    CJ_ENDED = "cj_ended"  # the site reported that its job process ended and will not be replaced
    UNSAFE_JOB = "unsafe_job"  # the site rejected the job as unsafe
    START_FAILED = "start_failed"  # error reply to the start request, tolerated by the site policy
    CLIENT_DISABLED = "client_disabled"

    LOST_REASONS = frozenset((CJ_ENDED, UNSAFE_JOB, START_FAILED, CLIENT_DISABLED))


class RosterKey:
    VERSION = "version"
    SITES = "sites"
    MIN_SITES = "min_sites"
    REQUIRED_SITES = "required_sites"
    STATE = "state"
    REASON = "reason"
    DETAIL = "detail"


class SiteStatus:
    """How the server job sees a participant."""

    ACTIVE = "active"
    SUSPECT = "suspect"
    LOST = "lost"


def check_site_policy(usable, lost, min_sites, required_sites) -> Optional[str]:
    """Decides whether a job can go on without the sites it has lost.

    Args:
        usable: names of the participants that can still work
        lost: names of the participants that are gone
        min_sites: minimum number of usable sites the job needs; not enforced when falsy
        required_sites: names of the sites the job cannot run without

    Returns: the violation text, or None when the job can go on
    """
    if not lost:
        return None
    if not usable:
        return f"all sites lost: {sorted(lost)}"
    if min_sites and len(usable) < min_sites:
        return f"{len(usable)} usable site(s) < min_sites {min_sites}; lost: {sorted(lost)}"
    missing = sorted(set(lost) & set(required_sites or ()))
    if missing:
        return f"required site(s) lost: {missing}"
    return None


# The functions below keep the liveness columns of the server parent's job record. They are pure and
# duck-typed, so that the record module can import this one. A site entry has "name", "detail", "client"
# (the client dict of a participant, None for a site that takes no part in the job), "suspect" and "lost"
# (a RosterReason, "" when not set). A record has "sites" (name to site entry), "roster_version",
# "admission" (None once the job's start step is over) and "job" ("min_sites", "required_sites").
# suspect_site, clear_suspicion and lose_site are the only writers of "suspect" and "lost"; each returns
# whether it changed the site, and a change advances "roster_version".


def site_liveness(site) -> Tuple[str, str, str]:
    """Returns the (state, reason, detail) of a site as the roster dict carries them."""
    if site.lost:
        return Liveness.LOST, site.lost, site.detail[:MAX_DETAIL_LENGTH]
    if site.suspect:
        return Liveness.SUSPECT, site.suspect, ""
    return Liveness.OK, "", ""


def suspect_site(record, site, reason: str) -> bool:
    if site.lost or site.suspect:
        return False
    site.suspect = reason
    record.roster_version += 1
    return True


def clear_suspicion(record, site) -> bool:
    if site.lost or not site.suspect:
        return False
    site.suspect = ""
    record.roster_version += 1
    return True


def lose_site(record, site, reason: str) -> bool:
    if site.lost:
        return False
    site.lost = reason
    site.suspect = ""
    record.roster_version += 1
    return True


def client_dicts(record) -> List[dict]:
    return [site.client for site in record.sites.values() if site.client is not None]


def _start_is_over(record) -> bool:
    # Until then a missing site is judged by the start policy of the server parent alone; the server job sees none.
    return record.admission is None


def _wire_version(record) -> int:
    return record.roster_version if _start_is_over(record) else 0


def _site_entry(state: str, reason: str = "", detail: str = "") -> dict:
    return {RosterKey.STATE: state, RosterKey.REASON: reason, RosterKey.DETAIL: detail}


def roster_snapshot(record) -> dict:
    """Returns the roster dict of a job: every participant, lost ones included.

    Until the job's start step is over, every participant is shown as ok with version 0.
    """
    started = _start_is_over(record)
    return {
        RosterKey.VERSION: _wire_version(record),
        RosterKey.MIN_SITES: record.job.min_sites,
        RosterKey.REQUIRED_SITES: list(record.job.required_sites or ()),
        RosterKey.SITES: {
            site.name: _site_entry(*site_liveness(site)) if started else _site_entry(Liveness.OK)
            for site in record.sites.values()
            if site.client is not None
        },
    }


def roster_if_stale(record, sj_version: int) -> Optional[dict]:
    """Returns the roster dict when the server job holds another version than the one it would get now."""
    return roster_snapshot(record) if _wire_version(record) != sj_version else None


class _Site(NamedTuple):
    """One participant in the server job. Replaced as a whole, so that it can be read without the roster lock."""

    sp_state: str = Liveness.OK
    reason: str = ""
    detail: str = ""
    deadline: Optional[float] = None  # clock time at which the suspicion becomes a loss
    lost_at: Optional[float] = None  # epoch seconds; set exactly while the site is lost

    @property
    def status(self) -> str:
        if self.lost_at is not None:
            return SiteStatus.LOST
        return SiteStatus.SUSPECT if self.sp_state == Liveness.SUSPECT else SiteStatus.ACTIVE


class _Update(NamedTuple):
    version: int
    min_sites: Optional[int]
    required_sites: Tuple[str, ...]
    sites: Dict[str, Tuple[str, str, str]]


def _parse_roster(roster: dict) -> _Update:
    version = roster[RosterKey.VERSION]
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError(f"roster version must be int but got {type(version)}")
    entries = roster[RosterKey.SITES]
    if not isinstance(entries, dict):
        raise ValueError(f"roster sites must be dict but got {type(entries)}")
    sites = {}
    for name, entry in entries.items():
        if not isinstance(entry, dict):
            raise ValueError(f"roster entry of site {name} must be dict but got {type(entry)}")
        state = entry[RosterKey.STATE]
        if state not in (Liveness.OK, Liveness.SUSPECT, Liveness.LOST):
            raise ValueError(f"roster entry of site {name} has invalid state '{state}'")
        sites[name] = (state, entry.get(RosterKey.REASON, ""), entry.get(RosterKey.DETAIL, ""))
    return _Update(version, roster[RosterKey.MIN_SITES], tuple(roster[RosterKey.REQUIRED_SITES] or ()), sites)


_Event = Tuple[str, str]
_VIOLATION_EVENT_TEXT = "Aborting job due to deployment policy violation: "


class _Step:
    """What one state step, taken under the roster lock, entails."""

    def __init__(self):
        self.events: List[_Event] = []  # for the roster thread to fire, in this order
        self.site_lost = False
        # for the stepping thread, once it has released the lock
        self.violation: Optional[str] = None
        self.log_records: List[Tuple[int, str]] = []

    def log(self, level: int, text: str) -> None:
        self.log_records.append((level, text))


class JobRoster:
    def __init__(
        self,
        job_id: str,
        clients: Iterable[Client],
        *,
        grace: float,
        on_violation: Callable[[str], None],
        fire_event: Callable[[str, str], None],
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ):
        """The participants of one job in the server job process.

        A site that the server parent suspects is lost once no request from its job process has arrived
        for the grace period; a site that the server parent states as lost is lost at once and for good.
        Every loss is judged by the site policy.

        Args:
            job_id: the job
            clients: the participants
            grace: seconds a suspected site may stay silent before it is lost
            on_violation: called with the violation text by the thread that detects the first violation
                of the site policy, before any event of that loss is fired. Must not block: no event is
                fired until it returns.
            fire_event: called with (event type, argument) on the roster thread: the site name for
                CLIENT_DISCONNECTED and CLIENT_RECONNECTED, the error text for FATAL_SYSTEM_ERROR
            clock: monotonic time source of the grace deadlines
            wall: time source of the disconnect times
        """
        clients = list(clients)
        self.version = -1  # version of the last applied roster dict
        self.violation: Optional[str] = None  # set once

        self._grace = grace
        self._on_violation = on_violation
        self._fire_event = fire_event
        self._clock = clock
        self._wall = wall
        self._logger = get_obj_logger(self)

        self._clients_by_origin = {FQCN.join([c.get_fqcn(), job_id]): c for c in clients}
        self._sites: Dict[str, _Site] = {c.name: _Site() for c in clients}
        self._min_sites: Optional[int] = None
        self._required_sites: Tuple[str, ...] = ()

        # Guards every state step. Nothing is called while it is held.
        self._cond = threading.Condition()
        self._events: List[_Event] = []
        self._reporting_violation = False  # from the step that finds the violation until on_violation returned
        self._closed = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Starts the thread that turns expired suspicions into losses and fires the events."""
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="job_roster", daemon=True)
            self._thread.start()

    def close(self) -> None:
        """Freezes the roster: the job is ending, so a site that goes away from now on is not a loss.

        Events that are already queued are still fired.
        """
        with self._cond:
            self._closed = True
            self._cond.notify()

    def poll(self, now: Optional[float] = None) -> None:
        """Does on the calling thread what the roster thread does when it wakes up."""
        with self._cond:
            _, step = self._expire(self._clock() if now is None else now)
            events = self._take_events(step)
        self._settle(step)
        self._deliver(events)

    def apply_update(self, roster: dict) -> bool:
        """Takes over the state the server parent holds.

        Args:
            roster: the roster dict. A site that it does not list keeps its state.

        Returns: whether the roster was applied, which it is only when it is newer than the one held

        Raises: KeyError or ValueError for a malformed roster
        """
        update = _parse_roster(roster)
        step = _Step()
        with self._cond:
            if self._closed or update.version <= self.version:
                return False
            now = self._clock()
            for name, (sp_state, reason, detail) in update.sites.items():
                self._set_sp_state(name, sp_state, reason, detail, now, step)
            self.version = update.version
            self._min_sites = update.min_sites
            self._required_sites = update.required_sites
            self._commit(step)
        self._settle(step)
        return True

    def report_suspect(self, site: str, reason: str) -> None:
        """Takes over what the server parent reports about one site.

        A reason in ``RosterReason.LOST_REASONS`` says that the site is lost for good; any other reason is a
        suspicion. A report that states nothing new about the site changes nothing: the server parent may
        repeat it.
        """
        sp_state = Liveness.LOST if reason in RosterReason.LOST_REASONS else Liveness.SUSPECT
        step = _Step()
        with self._cond:
            state = self._sites.get(site)
            if self._closed or (state is not None and state.sp_state in (sp_state, Liveness.LOST)):
                return
            self._set_sp_state(site, sp_state, reason, "", self._clock(), step)
            self._commit(step)
        self._settle(step)

    def touch(self, site: str) -> None:
        """Notes that a request from the site's job process arrived.

        It postpones the loss of a suspected site and brings back a site that was lost because it was silent.
        The suspicion itself stays until the server parent withdraws it.
        """
        state = self._sites.get(site)
        if state is None or state.sp_state != Liveness.SUSPECT or self._closed:
            return
        step = _Step()
        with self._cond:
            state = self._sites[site]
            if self._closed or state.sp_state != Liveness.SUSPECT:
                return
            self._sites[site] = state._replace(deadline=self._clock() + self._grace, lost_at=None)
            if state.lost_at is not None:
                step.events.append((EventType.CLIENT_RECONNECTED, site))
                step.log(logging.INFO, f"site {site} is back: its job process sent a request")
                self._commit(step)
        self._settle(step)

    def client_of_origin(self, origin: str) -> Optional[Client]:
        """Returns the participant whose job cell has this FQCN."""
        return self._clients_by_origin.get(origin)

    def serves(self, site: str) -> bool:
        """Returns whether the site may still get tasks and submit results."""
        state = self._sites.get(site)
        return state is not None and state.sp_state != Liveness.LOST

    def status(self, site: str) -> Optional[str]:
        """Returns the SiteStatus of a participant; None for any other name."""
        state = self._state_of(site)
        return state.status if state else None

    def get_disconnect_time(self, site: str) -> Optional[float]:
        """Returns the time (epoch seconds) at which the site was lost; None while it is not lost."""
        state = self._state_of(site)
        return state.lost_at if state else None

    def _state_of(self, site: str) -> Optional[_Site]:
        state = self._sites.get(site)
        if state is None or state.deadline is None or self._closed or self._clock() < state.deadline:
            return state
        # The grace is over and the roster thread has not acted on it: it may be busy in an event handler.
        with self._cond:
            _, step = self._expire(self._clock())
        self._settle(step)
        return self._sites[site]

    def _run(self) -> None:
        while True:
            with self._cond:
                while True:
                    timeout, step = self._expire(self._clock())
                    events = self._take_events(step)
                    done = self._closed and not self._reporting_violation
                    if events or done or step.log_records:
                        break
                    self._cond.wait(timeout)
            self._settle(step)
            self._deliver(events)
            if done:
                return

    def _set_sp_state(self, name: str, sp_state: str, reason: str, detail: str, now: float, step: _Step) -> None:
        """Takes over what the server parent states about one site. The roster lock is held."""
        state = self._sites.get(name)
        if state is None:
            step.log(logging.WARNING, f"ignored roster entry of site {name}: not a participant of this job")
            return
        if sp_state == state.sp_state:
            return
        if state.sp_state == Liveness.LOST:
            step.log(logging.WARNING, f"ignored roster entry '{sp_state}' of site {name}: the site is lost")
            return
        if sp_state == Liveness.LOST:
            if state.lost_at is None:
                step.events.append((EventType.CLIENT_DISCONNECTED, name))
            lost_at = self._wall() if state.lost_at is None else state.lost_at
            self._sites[name] = _Site(Liveness.LOST, reason, detail, lost_at=lost_at)
            step.site_lost = True
            step.log(logging.INFO, f"site {name} is lost ({reason})")
        elif sp_state == Liveness.SUSPECT:
            self._sites[name] = _Site(Liveness.SUSPECT, reason, deadline=now + self._grace)
            step.log(logging.INFO, f"site {name} is suspect ({reason}): lost after {self._grace} s of silence")
        else:
            if state.lost_at is not None:
                step.events.append((EventType.CLIENT_RECONNECTED, name))
            self._sites[name] = _Site()
            step.log(logging.INFO, f"site {name} is ok")

    def _expire(self, now: float) -> Tuple[Optional[float], _Step]:
        """Loses every suspected site whose grace is over. The roster lock is held.

        Returns: (seconds until the next grace ends or None, the step for the calling thread to settle)
        """
        step = _Step()
        if self._closed:
            return None, step
        next_deadline = None
        for name, state in list(self._sites.items()):
            if state.deadline is None:
                continue
            if now >= state.deadline:
                self._sites[name] = state._replace(deadline=None, lost_at=self._wall())
                step.events.append((EventType.CLIENT_DISCONNECTED, name))
                step.site_lost = True
                step.log(logging.INFO, f"site {name} is lost: suspect ({state.reason}) and silent for {self._grace} s")
            elif next_deadline is None or state.deadline < next_deadline:
                next_deadline = state.deadline
        if step.site_lost:
            self._commit(step)
        return (None if next_deadline is None else next_deadline - now), step

    def _commit(self, step: _Step) -> None:
        """Judges the losses of a step and hands its events to the roster thread. The roster lock is held."""
        if step.site_lost and self.violation is None:
            self.violation = step.violation = self._policy_violation()
            if step.violation:
                self._reporting_violation = True
                # ahead of the CLIENT_DISCONNECTED of the loss that caused it
                self._events.append((EventType.FATAL_SYSTEM_ERROR, _VIOLATION_EVENT_TEXT + step.violation))
        self._events.extend(step.events)
        self._cond.notify()

    def _policy_violation(self) -> Optional[str]:
        for name, state in self._sites.items():
            if state.sp_state == Liveness.LOST and state.reason == RosterReason.UNSAFE_JOB:
                return f"site {name} rejected the job as unsafe: {state.detail}"
        usable = [name for name, state in self._sites.items() if state.lost_at is None]
        lost = [name for name, state in self._sites.items() if state.lost_at is not None]
        return check_site_policy(usable, lost, self._min_sites, self._required_sites)

    def _take_events(self, step: _Step) -> List[_Event]:
        """Returns the events that the thread that took the step is to fire once it has settled it.

        The roster lock is held. While another thread reports a violation there are none: they wait
        for its on_violation.
        """
        if self._reporting_violation and not step.violation:
            return []
        events, self._events = self._events, []
        return events

    def _settle(self, step: _Step) -> None:
        for level, text in step.log_records:
            self._logger.log(level, text)
        if step.violation:
            try:
                self._on_violation(step.violation)
            except Exception as e:
                self._logger.error(
                    f"failed to act on site policy violation ({step.violation}): {secure_format_exception(e)}"
                )
                secure_log_traceback(self._logger)
            finally:
                with self._cond:
                    self._reporting_violation = False
                    self._cond.notify()

    def _deliver(self, events: List[_Event]) -> None:
        for event_type, arg in events:
            try:
                self._fire_event(event_type, arg)
            except Exception as e:
                self._logger.error(f"failed to fire {event_type} ({arg}): {secure_format_exception(e)}")
                secure_log_traceback(self._logger)
