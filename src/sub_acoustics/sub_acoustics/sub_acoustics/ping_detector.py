"""Listens for our pinger: hydrophones/samples in, acoustics/ping out. A board that works out the
bearings itself publishes acoustics/ping in its place."""

from __future__ import annotations

import traceback
from collections.abc import Mapping
from typing import Any

import numpy as np
from diagnostic_msgs.msg import DiagnosticStatus
from diagnostic_updater import DiagnosticStatusWrapper, Updater
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.parameter import Parameter

from sub_acoustics import ros
from sub_acoustics.array import SOUND_SPEED, Array
from sub_acoustics.calibration import load_offsets
from sub_acoustics.detector import HALF_WIDTH, MIN_FIT, Detector, Ping, Tone, decibels
from sub_acoustics_interfaces.msg import HydrophoneBlock
from sub_acoustics_interfaces.msg import Ping as PingMessage
from sub_description.node import spin

# All can be set while it runs, which starts the detector again
PARAMETERS = {
    "frequency": Parameter.Type.DOUBLE,  # [Hz] of our pinger, announced at the venue
    "period": 2.0,  # [s] between its pings
    "section_frequencies": [25000.0, 30000.0, 35000.0, 40000.0],  # [Hz] everyone's
    "positions": Parameter.Type.DOUBLE_ARRAY,  # x, y, z [m] of each channel's hydrophone
    "sound_speed": SOUND_SPEED,  # [m/s]
    "calibration": "",  # the file `calibrate` writes
}

SILENCE = 1.0  # [s] without samples: their driver is dead
MISSED = 5  # periods without a ping before saying so
AGREEING = 0.95  # the fit of clear pings; with two neighbouring channels swapped it is under 0.9


class PingDetector(Node):
    def __init__(self):
        super().__init__("ping_detector")
        for name, default in PARAMETERS.items():
            self.declare_parameter(name, default)
        self._detector, self._calibrated = self._configured({})
        self.add_on_set_parameters_callback(self._on_parameters)

        self._ping_pub = self.create_publisher(PingMessage, "acoustics/ping", 10)
        # For bags: 16 kB of samples around each ping, where hydrophones/samples has 1.6 MB/s
        self._samples_pub = self.create_publisher(HydrophoneBlock, "acoustics/ping_samples", 10)
        self.create_subscription(HydrophoneBlock, "hydrophones/samples", self._on_block, 10)

        self._pings = 0
        self._ping: Ping | None = None
        self._last_block = -np.inf  # [s]
        self._listening_since = self._now()
        self._fault = ""  # of the newest block
        self._reported = (0, 0)  # clipped samples and gaps

        self._diagnostics = Updater(self, period=2.0)
        self._diagnostics.setHardwareID("hydrophones")
        self._diagnostics.add("detector", self._diagnose)

    def _configured(self, changed: Mapping[str, Any]) -> tuple[Detector, bool]:
        """A detector for the parameters with those ``changed``, and whether it is calibrated.
        Raises ValueError naming what is wrong."""
        values = {name: self.get_parameter_or(name).value for name in PARAMETERS} | changed
        if values["frequency"] is None:
            raise ValueError("frequency is not set: our pinger's [Hz], announced at the venue")
        if not values["positions"] or len(values["positions"]) % 3:
            raise ValueError("positions must be x, y, z [m] for each channel's hydrophone")
        positions = np.reshape(values["positions"], (-1, 3))
        offsets = None
        if values["calibration"]:
            offsets = load_offsets(values["calibration"], values["frequency"], len(positions))
        detector = Detector(
            Array(positions, offsets, values["sound_speed"]),
            values["frequency"],
            values["period"],
            values["section_frequencies"],
            calibrated=offsets is not None,
        )
        return detector, offsets is not None

    def _on_parameters(self, parameters: list[Parameter]) -> SetParametersResult:
        changed = {p.name: p.value for p in parameters if p.name in PARAMETERS}
        if changed:
            try:
                self._detector, self._calibrated = self._configured(changed)
            except ValueError as e:
                return SetParametersResult(successful=False, reason=str(e))
            self._ping, self._listening_since, self._reported = None, self._now(), (0, 0)
        return SetParametersResult(successful=True)

    def _on_block(self, message: HydrophoneBlock) -> None:
        self._last_block = self._now()
        self._fault = ""
        frame = message.header.frame_id
        try:
            for ping in self._detector.push(ros.block(message)):
                self._ping_pub.publish(ros.ping_message(ping, frame))
                self._samples_pub.publish(ros.block_message(ping.samples, frame))
                if ping.fit >= MIN_FIT:
                    self._ping = ping
                    self._pings += 1
        except ValueError as e:
            self._fault = str(e)
        except Exception:
            self._fault = "cannot work on the samples: see the log"
            self.get_logger().error(
                f"dropped a block:\n{traceback.format_exc()}", throttle_duration_sec=5.0
            )

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _why_no_ping(self, tones: list[Tone]) -> tuple[bytes, str]:
        detector = self._detector
        if detector.silent:
            return DiagnosticStatus.ERROR, "the hydrophones' samples are all the same"
        ours = f"{detector.frequency / 1e3:.1f} kHz"
        if detector.refused:
            return DiagnosticStatus.WARN, f"{ours} heard but not used: {detector.refused}"
        others = (t for t in tones if abs(t.frequency - detector.frequency) > HALF_WIDTH)
        hearing = ", ".join(f"{t.frequency / 1e3:.1f} kHz at {t.snr:.0f} dB" for t in others)
        return DiagnosticStatus.WARN, f"{ours} not heard; hearing {hearing or 'nothing'}"

    def _diagnose(self, stat: DiagnosticStatusWrapper) -> DiagnosticStatusWrapper:
        detector, ping, now = self._detector, self._ping, self._now()
        ours = f"{detector.frequency / 1e3:.1f} kHz"
        tones = detector.tones()
        stat.summary(DiagnosticStatus.OK, f"{ours} at {ping.snr:.0f} dB" if ping else ours)
        if now - self._last_block > SILENCE:
            stat.mergeSummary(DiagnosticStatus.ERROR, "no samples from the hydrophones")
        elif self._fault:
            stat.mergeSummary(DiagnosticStatus.ERROR, self._fault)
        elif now - (ping.stamp if ping else self._listening_since) > MISSED * detector.period:
            stat.mergeSummary(*self._why_no_ping(tones))
        broken = np.flatnonzero(~detector.live)
        if len(broken):
            enough = len(detector.live) - len(broken) >= 3
            stat.mergeSummary(
                DiagnosticStatus.WARN if enough else DiagnosticStatus.ERROR,
                f"hydrophone {', '.join(map(str, broken))} dead or noisy"
                + ("" if enough else ": too few left"),
            )
        if len(detector.fits) >= 3 and (fit := np.median(detector.fits)) < AGREEING:
            stat.mergeSummary(
                DiagnosticStatus.WARN,
                f"the channels disagree (fit {fit:.2f}): swapped, inverted or not calibrated",
            )
        clipped, gaps = int(detector.clipped.sum()), detector.gaps
        if clipped > self._reported[0]:
            stat.mergeSummary(DiagnosticStatus.WARN, "clipping: less gain")
        if gaps > self._reported[1]:
            stat.mergeSummary(DiagnosticStatus.WARN, "samples were lost")
        self._reported = (clipped, gaps)
        if not self._calibrated:
            stat.mergeSummary(DiagnosticStatus.WARN, f"not calibrated at {ours}")

        stat.add("pings", str(self._pings))
        if ping is not None:
            azimuth = np.degrees(np.arctan2(ping.direction[1], ping.direction[0]))
            stat.add("last_ping_age_s", f"{now - ping.stamp:.1f}")
            stat.add("azimuth_in_array_deg", f"{azimuth:.0f}")
            stat.add("fit", f"{ping.fit:.2f}")
        heard = (f"{t.frequency / 1e3:.1f} kHz {t.snr:.0f} dB {t.period:.2f} s" for t in tones)
        stat.add("tones", "; ".join(heard))
        stat.add("not_used", "; ".join(f"{n} {why}" for why, n in detector.rejected.items()))
        stat.add("levels_db", " ".join(f"{decibels(level):.0f}" for level in detector.levels))
        stat.add("clipped", " ".join(map(str, detector.clipped)))
        stat.add("lost_samples", f"{detector.lost} in {gaps} gaps")
        return stat


def main(args=None):
    spin(PingDetector, args)


if __name__ == "__main__":
    main()
