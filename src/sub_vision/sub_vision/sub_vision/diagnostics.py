from __future__ import annotations

import math
import time
from collections.abc import Sequence

import numpy as np
from diagnostic_msgs.msg import DiagnosticStatus
from diagnostic_updater import DiagnosticStatusWrapper

from sub_vision.camera import MAX_CLOCK_ERROR, Camera
from sub_vision.models import Network
from sub_vision.perception import WRONG_MAP, Perception, PropEstimate

SILENT_AFTER = 1.0  # [s]
BLIND_AFTER = 5.0  # [s]

OK, WARN, ERROR = DiagnosticStatus.OK, DiagnosticStatus.WARN, DiagnosticStatus.ERROR


def of_camera(camera: Camera, stat: DiagnosticStatusWrapper) -> None:
    now = time.monotonic()
    silent = now - camera.last_received
    blind = now - max(camera.last_attended, camera.appeared)
    if silent > SILENT_AFTER:
        stat.summary(ERROR, "no images" if math.isinf(silent) else f"silent for {silent:.0f} s")
    elif abs(camera.clock_error) > MAX_CLOCK_ERROR:
        stat.summary(ERROR, f"its clock is {camera.clock_error:+.1f} s off: restart its driver")
    elif blind > BLIND_AFTER:
        why = camera.why or "too slow"
        stat.summary(ERROR, f"no frame processed for {blind:.0f} s: {why}")
    elif camera.problem:
        stat.summary(WARN, camera.problem)
    else:
        stat.summary(OK, camera.why or "looking")
    stat.add("received", str(camera.received))
    stat.add("processed", str(camera.processed))
    for reason, count in dict(camera.dropped).items():  # a copy, as the worker adds to it
        stat.add(f"dropped: {reason}", str(count))
    if ages := list(camera.ages):
        stat.add("frame_age_p95_ms", f"{np.percentile(ages, 95) * 1e3:.0f}")


def of_network(network: Network, stat: DiagnosticStatusWrapper) -> None:
    if network.error:
        stat.summary(ERROR, f"failing: {network.error}")
    elif network.degraded:
        stat.summary(ERROR, f"on the CPU (a reboot may bring the GPU back): {network.problem}")
    elif network.problem:
        stat.summary(WARN, network.problem)
    else:
        stat.summary(OK, network.provider)
    p50, p95 = np.percentile(list(network.seconds), (50, 95)) * 1e3
    stat.add("provider", network.provider)
    stat.add("p50_ms", f"{p50:.1f}")
    stat.add("p95_ms", f"{p95:.1f}")
    stat.add("failures", str(network.failures))


def of_networks(
    networks: Sequence[Network], missing: Sequence[str], stat: DiagnosticStatusWrapper
) -> None:
    if missing:
        stat.summary(ERROR, f"missing {', '.join(missing)}: pixi run fetch-weights")
    else:
        stat.summary(OK, f"{len(networks)} networks")


def of_props(
    props: Sequence[PropEstimate], perception: Perception, stat: DiagnosticStatusWrapper
) -> None:
    seen = [prop for prop in props if prop.times_seen]
    stat.summary(OK, f"{len(seen)} seen, {len(props) - len(seen)} from the course map")
    if perception.map_refuted:
        stat.summary(WARN, WRONG_MAP)
    for prop in seen:
        stat.add(prop.name, str(prop.times_seen))
    for reason, count in dict(perception.skipped).items():
        stat.add(f"skipped: {reason}", str(count))
