"""UDP receiver for the Ears app.

Ears sends one JSON object per motion sample to 127.0.0.1:9109. Timestamps:
  t  = CoreMotion sample timestamp (seconds of system uptime)
  tu = host uptime when the handler ran
Python's time.monotonic() reads the same clock on macOS, so event times recorded
here line up with motion timestamps directly.

Usage (check the live stream and measure the real sample rate):
    .venv/bin/python -m speller.stream --seconds 10
"""
from __future__ import annotations

import argparse
import collections
import json
import socket
import threading
import time

import numpy as np

CHANNELS = ["ax", "ay", "az", "rx", "ry", "rz", "pitch", "roll", "yaw", "qx", "qy", "qz", "qw"]
PORT = 9109


class MotionStream:
    """Background UDP listener keeping a ring buffer of recent samples."""

    def __init__(self, port: int = PORT, maxlen: int = 50 * 600):
        self.port = port
        self.t = collections.deque(maxlen=maxlen)
        self.x = collections.deque(maxlen=maxlen)
        self.events: list[tuple[str, float]] = []
        self.loc = "unknown"
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(("127.0.0.1", port))
        self._sock.settimeout(0.2)
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "MotionStream":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1)
        self._sock.close()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                data, _ = self._sock.recvfrom(4096)
            except socket.timeout:
                continue
            try:
                msg = json.loads(data)
            except json.JSONDecodeError:
                continue
            with self._lock:
                if "event" in msg:
                    self.events.append((msg["event"], msg["tu"]))
                    continue
                self.t.append(msg["t"])
                self.x.append([msg[c] for c in CHANNELS])
                self.loc = msg.get("loc", "unknown")

    def window(self, t0: float, t1: float) -> tuple[np.ndarray, np.ndarray]:
        """Samples with t0 <= t < t1 as (times[n], values[n, len(CHANNELS)])."""
        with self._lock:
            t = np.fromiter(self.t, float, len(self.t))
            x = np.array(self.x, float).reshape(len(t), len(CHANNELS))
        mask = (t >= t0) & (t < t1)
        return t[mask], x[mask]

    def latest_time(self) -> float | None:
        with self._lock:
            return self.t[-1] if self.t else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=10)
    args = ap.parse_args()
    s = MotionStream().start()
    print(f"Listening on UDP {PORT} for {args.seconds:.0f} s ...")
    start = time.monotonic()
    time.sleep(args.seconds)
    t, x = s.window(start - 1, time.monotonic() + 1)
    s.stop()
    if len(t) < 2:
        print("No samples received. Is the panel open, and are your AirPods in and set as the sound output?")
        return
    dt = np.diff(t)
    lag = time.monotonic() - t[-1]
    print(f"samples: {len(t)}  sensor: {s.loc}")
    print(f"rate: {1/np.median(dt):.1f} Hz (median dt {np.median(dt)*1000:.1f} ms, "
          f"p95 dt {np.percentile(dt,95)*1000:.1f} ms, max gap {dt.max()*1000:.0f} ms)")
    print(f"clock check: now - last sample t = {lag*1000:.0f} ms (should be small)")
    rot = np.linalg.norm(x[:, 3:6], axis=1)
    print(f"|rotation rate| rad/s: median {np.median(rot):.3f}, max {rot.max():.3f}")
    print(f"events: {s.events}")


if __name__ == "__main__":
    main()
