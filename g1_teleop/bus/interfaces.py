"""Reference bus interface (latest-state overwrite, 重构方案 §1.1).

ReferencePublisher.publish(ref) -> RobotReference: stamps t_host_publish_s = host_now_s() (unless the caller passes
    an explicit host time for deterministic tests) and overwrites the single slot; returns the stamped copy.
ReferenceSubscriber.latest() -> RobotReference | None: newest COMPLETE sample (never torn, never queued), or None if
    nothing was published yet. Staleness is judged by the consumer: age = host_now_s() - ref.t_host_publish_s.
Exactly one publisher per bus name; a second publisher must fail loudly instead of taking over (a lesson from the
g1_imitation live runs, where a second writer deleted the first one's segment).
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..contracts.messages import RobotReference


@runtime_checkable
class ReferencePublisher(Protocol):
    def publish(self, ref: RobotReference, *, t_host_s: float | None = None) -> RobotReference: ...

    def close(self) -> None: ...


@runtime_checkable
class ReferenceSubscriber(Protocol):
    def latest(self) -> RobotReference | None: ...

    def close(self) -> None: ...
