"""Python -> panel link. Python is the source of truth; the panel only renders.

State messages go to UDP 9110 as JSON; key presses come back on UDP 9111.
"""
from __future__ import annotations

import json
import socket

import numpy as np

PANEL_PORT, KEYS_PORT = 9110, 9111


class PanelLink:
    def __init__(self):
        self._out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._in = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self._in.bind(("127.0.0.1", KEYS_PORT))
        except OSError:
            raise SystemExit("Another Silent Speller is already running (port %d is busy). "
                             "Close it first, or run:  pkill -f 'speller\\.(app|setup)'" % KEYS_PORT)
        self._in.setblocking(False)

    def _send(self, obj: dict) -> None:
        self._out.sendto(json.dumps(obj).encode(), ("127.0.0.1", PANEL_PORT))

    def state(self, text: str, post: np.ndarray, lit: np.ndarray | None = None, phase: str = "idle",
              window_t0: float | None = None, window_dur: float | None = None,
              instruction: str = "", status: str | None = None, status_kind: str | None = None,
              stats: dict | None = None, label: str | None = None, **extra) -> dict:
        msg = dict(type="state", text=text, post=[float(p) for p in post],
                   lit=[bool(b) for b in (lit if lit is not None else np.zeros(28, bool))],
                   phase=phase, window_t0=window_t0, window_dur=window_dur, instruction=instruction,
                   status=status, status_kind=status_kind, stats=stats, label=label, **extra)
        self._send(msg)
        return msg

    def event(self, name: str, symbol: int | None = None, char: str | None = None) -> None:
        self._send(dict(type="event", name=name, symbol=symbol, char=char))

    def keys(self) -> list[str]:
        out = []
        while True:
            try:
                data, _ = self._in.recvfrom(1024)
            except BlockingIOError:
                return out
            try:
                out.append(json.loads(data)["key"])
            except (json.JSONDecodeError, KeyError):
                pass
