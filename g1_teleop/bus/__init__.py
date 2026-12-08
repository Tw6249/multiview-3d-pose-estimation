"""bus: latest-state-overwrite transport of RobotReference between processes (重构方案 §1.1 / §5.2): shared-memory
seqlock by default, optional Redis and cross-host UDP adapters. Never queues: a reader always gets the newest complete sample."""

from .endpoint import (BusEndpointSpec, is_udp_bus_spec, open_reference_publisher,  # noqa: F401,E402
                       open_reference_subscriber, parse_bus_spec)
from .shm_seqlock import (BusError, BusLayoutError, PublisherExistsError, ShmReferencePublisher,  # noqa: F401,E402
                          ShmReferenceSubscriber, reference_is_fresh, suggested_stale_threshold_s)
from .udp_bus import UdpReferencePublisher, UdpReferenceSubscriber  # noqa: F401,E402
