"""
Model leases (P2.7): the table the scheduler owns

A lease on model M keeps M from being evicted, and stops any load that would
evict it, while the lease is live. The table only holds the leases and their
lifecycle; what conflicts with what is the scheduler's planner
(Scheduler.lease_conflicts), and the scheduler is the only writer.

- The id is a bearer secret (secrets.token_urlsafe): only the id renews,
  polls or releases a lease, and listings never show it.
- Liveness is a TTL on the scheduler's clock. A lease past expires_at is not
  honored whether or not the sweep has marked it yet (live() reads the clock),
  so an expired lease can never pin a model. A request carrying the lease's
  X-Router-Lease header keeps it alive for as long as it is in flight (active),
  so a generation longer than the TTL does not outlive its own lease.
- States: queued and granted are live; expired, revoked and released are
  terminal. A terminal lease is kept TERMINAL_RETAIN_S, so its holder's next
  poll or renew reads why it ended, then dropped (unknown ids answer 404).
- In memory only: a router restart forgets every lease.
"""

from __future__ import annotations

import asyncio
import secrets
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

DEFAULT_TTL_S = 120.0
MIN_TTL_S = 1.0
MAX_TTL_S = 86400.0
TERMINAL_RETAIN_S = 300.0 # how long an ended lease still answers its holder before its id is forgotten
MAX_WAIT_S = 120.0 # the longest long-poll GET /router/leases/{id}?wait= holds


class LeaseState(str, Enum):
    QUEUED   = "queued"   # waiting in the FIFO lease queue for its conflicts to go
    GRANTED  = "granted"  # pins its model
    EXPIRED  = "expired"  # not renewed (granted) or not polled or renewed (queued) within its TTL
    REVOKED  = "revoked"  # ended by the operator: a forced load or unload, a config reload, a stop
    RELEASED = "released" # ended by its holder (DELETE)


LIVE = frozenset({LeaseState.QUEUED, LeaseState.GRANTED})


class RevokedBy(str, Enum):
    """
    What revoked a lease, for the holder to act on (reason is the prose)

    force: an operator's forced load or unload wanted the GPU (back off);
    reload: a config reload of its model, or its model removed (take it again);
    stop: /router/stop or a shutdown (acquire again, as after a restart's 404);
    conflict: a [router] edit made it conflict with an earlier grant (queue again).
    """
    FORCE    = "force"
    RELOAD   = "reload"
    STOP     = "stop"
    CONFLICT = "conflict"


@dataclass(eq=False)
class Lease:
    """
    One lease and its lifecycle, in the scheduler's clock

    last_used is the last request that carried the lease's X-Router-Lease
    header (idle_s counts from it; renewing is not using). blocked_by is, for a
    queued lease, the models whose leases hold it in the queue at the last sweep,
    and protected_by the protected models its load would evict (P2.9).
    active counts the requests carrying its header that are in flight;
    load_pending is set from a grant with load until that load settles.
    """
    id: str
    model: str
    holder: str
    ttl_s: float
    load: bool
    seq: int # FIFO order
    created: float
    expires_at: float
    last_used: float
    state: LeaseState = LeaseState.QUEUED
    granted_at: float | None = None
    ended_at: float | None = None
    reason: str | None = None # why a revoked lease was revoked
    revoked_by: RevokedBy | None = None # the same, as a code the holder can switch on
    blocked_by: frozenset[str] = frozenset()
    protected_by: frozenset[str] = frozenset() # P2.9: for a queued lease with load, the protected models its load waits on
    active: int = 0
    load_pending: bool = False
    key: str | None = None # the name of the router API key that took it (P2.8-3), beside the client's holder

    def live(self, now: float) -> bool:
        """Queued or granted, and inside its TTL or with a request of its own in flight (whatever the sweep has marked)."""
        return self.state in LIVE and (self.active > 0 or self.expires_at > now)

    def view_state(self, now: float) -> LeaseState:
        """The state as the clock has it: a live state past its TTL reads expired before the sweep marks it."""
        return self.state if self.state not in LIVE or self.live(now) else LeaseState.EXPIRED

    def renew(self, now: float) -> None:
        self.expires_at = now + self.ttl_s

    def age_s(self, now: float) -> float:
        """Since it was granted, or since it was asked for while it queues."""
        return now - (self.granted_at if self.granted_at is not None else self.created)


class LeaseTable:
    """
    Every lease the router knows, by id, plus a change signal for the long-polls

    changed is replaced on every transition (the old one set), so a waiter
    takes the current event, re-checks its lease, and waits on that event.
    """

    def __init__(self) -> None:
        self.by_id: dict[str, Lease] = {}
        self._seq = 0
        self.changed = asyncio.Event()

    def bump(self) -> None:
        """Wakes every long-poll; each re-reads its own lease."""
        old, self.changed = self.changed, asyncio.Event()
        old.set()

    def new(self, model: str, holder: str, ttl_s: float, load: bool, now: float, key: str | None = None) -> Lease:
        self._seq += 1
        lease = Lease(id=secrets.token_urlsafe(24), model=model, holder=holder, ttl_s=ttl_s, load=load,
                      seq=self._seq, created=now, key=key, expires_at=now + ttl_s, last_used=now)
        self.by_id[lease.id] = lease
        return lease

    def get(self, lease_id: str) -> Lease | None:
        return self.by_id.get(lease_id)

    def granted(self, now: float) -> list[Lease]:
        return sorted((l for l in self.by_id.values() if l.state is LeaseState.GRANTED and l.live(now)),
                      key=lambda l: l.seq)

    def queued(self, now: float) -> list[Lease]:
        """The live queue, first in first."""
        return sorted((l for l in self.by_id.values() if l.state is LeaseState.QUEUED and l.live(now)),
                      key=lambda l: l.seq)

    def live(self, now: float) -> list[Lease]:
        return sorted((l for l in self.by_id.values() if l.live(now)), key=lambda l: l.seq)

    def pinned(self, now: float) -> frozenset[str]:
        """The models live granted leases pin: the planner's hard input."""
        return frozenset(l.model for l in self.granted(now))

    def end(self, lease: Lease, state: LeaseState, now: float, reason: str | None = None,
            revoked_by: RevokedBy | None = None) -> None:
        assert (state is LeaseState.REVOKED) == (revoked_by is not None), "a revoke, and only a revoke, says what did it"
        lease.state = state
        lease.ended_at = now
        lease.reason = reason
        lease.revoked_by = revoked_by
        lease.blocked_by = frozenset()
        lease.protected_by = frozenset()
        self.bump()

    def expire(self, now: float) -> list[Lease]:
        """Marks every live lease past its TTL expired; the ones it marked."""
        gone = [l for l in self.by_id.values() if l.state in LIVE and not l.live(now)]
        for lease in gone:
            self.end(lease, LeaseState.EXPIRED, now)
        return gone

    def prune(self, now: float) -> None:
        """Forgets the leases that ended more than TERMINAL_RETAIN_S ago."""
        for lease_id in [i for i, l in self.by_id.items()
                         if l.ended_at is not None and now - l.ended_at >= TERMINAL_RETAIN_S]:
            del self.by_id[lease_id]

    def on(self, models: Iterable[str], now: float) -> list[Lease]:
        """The live leases on any of models."""
        wanted = set(models)
        return [l for l in self.live(now) if l.model in wanted]

    def next_deadline(self) -> float | None:
        """The earliest moment the sweep has something to do: an expiry or a prune."""
        times = [l.expires_at for l in self.by_id.values() if l.state in LIVE and not l.active]
        times += [l.ended_at + TERMINAL_RETAIN_S for l in self.by_id.values() if l.ended_at is not None]
        return min(times) if times else None

    def clear(self) -> None:
        self.by_id.clear()
        self.bump()
