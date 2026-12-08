"""Bus endpoint URI / name resolver for shared-memory (default) and UDP (opt-in wireless/LAN) transports.

Plain bus names (`"default"`, `"g1_teleop_reference"`, `"my_bus"`) always resolve to `ShmReferencePublisher` /
`ShmReferenceSubscriber`, preserving 100% compatibility with the single-host pipeline.

Explicit UDP endpoints use `udp://` URIs:
  - Publisher (`run_vision --bus ...` / `replay_bus --bus ...`):
      `udp://<robot_ip>[:<port>][/<bus_name>]`           (e.g. `udp://192.168.123.161:28765`)
  - Subscriber (`run_robot --bus ...` / `onboard_bench --udp-sub ...`):
      `udp://[<bind_ip>][:<port>][/<bus_name>][?time_mode=clock_mapper|arrival|same_host]`
      (e.g. `udp://0.0.0.0:28765` or `udp://:28765/g1_teleop_reference`)
"""
from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import parse_qs, urlsplit

from .interfaces import ReferencePublisher, ReferenceSubscriber
from .shm_seqlock import ShmReferencePublisher, ShmReferenceSubscriber, load_bus_config, validate_bus_name
from .udp_bus import (
    DEFAULT_ROBAN_UDP_PORT,
    DEFAULT_UDP_PORT,
    TIME_MODES,
    UDP_PAYLOAD_TYPES,
    UdpReferencePublisher,
    UdpReferenceSubscriber,
)

__all__ = [
    "BusEndpointSpec",
    "is_udp_bus_spec",
    "open_reference_publisher",
    "open_reference_subscriber",
    "parse_bus_spec",
]


@dataclass(frozen=True)
class BusEndpointSpec:
    kind: str                     # "none" | "shm" | "udp"
    name: str | None = None
    host: str | None = None
    port: int | None = None
    time_mode: str | None = None


def is_udp_bus_spec(spec: str | None) -> bool:
    return isinstance(spec, str) and spec.strip().lower().startswith("udp://")


def parse_bus_spec(
    spec: str | None,
    *,
    role: str = "subscriber",
    default_name: str | None = None,
    default_port: int | None = None,
    bus_cfg: dict | None = None,
) -> BusEndpointSpec:
    """Parse a CLI `--bus` string into a normalized `BusEndpointSpec` (`role` = `'publisher'` or `'subscriber'`)."""
    if role not in ("publisher", "subscriber"):
        raise ValueError(f"role must be 'publisher' or 'subscriber', got {role!r}")
    cfg = load_bus_config() if bus_cfg is None else bus_cfg
    fallback_name = validate_bus_name(default_name or cfg["default_bus_name"])

    if spec is None:
        return BusEndpointSpec(kind="shm", name=fallback_name)
    raw = str(spec).strip()
    if not raw or raw == "default":
        return BusEndpointSpec(kind="shm", name=fallback_name)
    if raw.lower() == "none":
        return BusEndpointSpec(kind="none", name=None)

    if raw.lower().startswith("shm://"):
        body = raw[6:].strip("/")
        name = fallback_name if not body or body == "default" else validate_bus_name(body)
        return BusEndpointSpec(kind="shm", name=name)

    if raw.lower().startswith("udp://"):
        ucfg = cfg.get("udp") or {}
        parts = urlsplit(raw)
        netloc = parts.netloc
        # Handle `udp://:28765` where urlsplit sets hostname=None and port=28765
        if ":" in netloc:
            host_part, port_part = netloc.rsplit(":", 1)
            host_part = host_part.strip("[] ")
            if not port_part.isdigit():
                raise ValueError(f"Invalid UDP port in bus spec {raw!r}")
            port = int(port_part)
        else:
            host_part = netloc.strip("[] ")
            fallback_port = int(ucfg.get("default_port", DEFAULT_UDP_PORT)) if default_port is None else int(default_port)
            port = fallback_port

        if role == "publisher":
            if not host_part:
                raise ValueError(f"UDP publisher bus spec {raw!r} requires a destination host (e.g. udp://192.168.123.161:28765)")
            if not (1 <= port <= 65535):
                raise ValueError(f"UDP publisher port must be in 1..65535, got {port}")
            host = host_part
        else:
            if not (0 <= port <= 65535):
                raise ValueError(f"UDP subscriber port must be in 0..65535, got {port}")
            host = host_part or str(ucfg.get("bind_host", "0.0.0.0"))

        path_name = parts.path.strip("/")
        if "/" in path_name:
            raise ValueError(f"UDP bus path in {raw!r} may contain at most one segment '/<bus_name>'")
        name = fallback_name if not path_name or path_name == "default" else validate_bus_name(path_name)

        qs = parse_qs(parts.query, keep_blank_values=False)
        unknown_q = set(qs) - {"time_mode"}
        if unknown_q:
            raise ValueError(f"Unknown query option(s) {sorted(unknown_q)} in UDP bus spec {raw!r}")
        tmode = qs["time_mode"][-1] if "time_mode" in qs else None
        if tmode is not None and tmode not in TIME_MODES:
            raise ValueError(f"time_mode in {raw!r} must be one of {TIME_MODES}, got {tmode!r}")

        return BusEndpointSpec(kind="udp", name=name, host=host, port=port, time_mode=tmode)

    if "://" in raw:
        raise ValueError(f"Unsupported bus scheme in {raw!r}; expected a bus name, 'none', 'shm://...' or 'udp://...'")

    return BusEndpointSpec(kind="shm", name=validate_bus_name(raw))


def _default_udp_port_for_payload(payload: str, bus_cfg: dict | None = None) -> int | None:
    if payload == "roban_s17":
        cfg = load_bus_config() if bus_cfg is None else bus_cfg
        return int((cfg.get("udp") or {}).get("roban_udp_port", DEFAULT_ROBAN_UDP_PORT))
    return None


def open_reference_publisher(
    spec: str | None,
    *,
    default_name: str | None = None,
    bus_cfg: dict | None = None,
    payload: str = "robot",
) -> ReferencePublisher | None:
    """Open a `ShmReferencePublisher` or `UdpReferencePublisher` for `spec` (`None` if `'none'`). payload 'smpl'
    (SmplReference) exists on the shared-memory bus only (ValueError for UDP)."""
    ep = parse_bus_spec(
        spec,
        role="publisher",
        default_name=default_name,
        default_port=_default_udp_port_for_payload(payload, bus_cfg),
        bus_cfg=bus_cfg,
    )
    if ep.kind == "none":
        return None
    if ep.kind == "shm":
        return ShmReferencePublisher(ep.name, payload=payload)
    if payload not in UDP_PAYLOAD_TYPES:
        raise ValueError(f"bus payload {payload!r} is only implemented on the shared-memory bus, not {ep.kind!r}")
    if ep.kind == "udp":
        assert ep.host is not None
        return UdpReferencePublisher(ep.name, host=ep.host, port=ep.port, payload=payload)
    raise ValueError(f"Unhandled bus kind {ep.kind!r}")


def open_reference_subscriber(
    spec: str | None,
    *,
    default_name: str | None = None,
    validate: bool = True,
    bus_cfg: dict | None = None,
    payload: str = "robot",
) -> ReferenceSubscriber | None:
    """Open a `ShmReferenceSubscriber` or `UdpReferenceSubscriber` for `spec` (`None` if `'none'`). payload 'smpl'
    (SmplReference) exists on the shared-memory bus only (ValueError for UDP)."""
    ep = parse_bus_spec(
        spec,
        role="subscriber",
        default_name=default_name,
        default_port=_default_udp_port_for_payload(payload, bus_cfg),
        bus_cfg=bus_cfg,
    )
    if ep.kind == "none":
        return None
    if ep.kind == "shm":
        return ShmReferenceSubscriber(ep.name, validate=validate, payload=payload)
    if payload not in UDP_PAYLOAD_TYPES:
        raise ValueError(f"bus payload {payload!r} is only implemented on the shared-memory bus, not {ep.kind!r}")
    if ep.kind == "udp":
        return UdpReferenceSubscriber(
            ep.name, bind_host=ep.host, port=ep.port, time_mode=ep.time_mode, validate=validate, payload=payload
        )
    raise ValueError(f"Unhandled bus kind {ep.kind!r}")
