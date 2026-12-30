"""In-memory API latency and prediction call tracking."""

from __future__ import annotations

from collections import deque
from threading import Lock
from typing import Any


class LatencyMonitor:
    def __init__(self, max_events: int = 500) -> None:
        self._events: deque[dict[str, Any]] = deque(maxlen=max_events)
        self._lock = Lock()

    def record(self, endpoint: str, latency_ms: float, tools_called: list[str] | None = None) -> None:
        with self._lock:
            self._events.append({
                "endpoint": endpoint,
                "latency_ms": round(float(latency_ms), 2),
                "tools_called": list(tools_called or []),
            })

    def summary(self) -> dict[str, Any]:
        with self._lock:
            events = list(self._events)
        if not events:
            return {"requests_logged": 0, "avg_latency_ms": 0.0, "p95_latency_ms": 0.0, "tool_usage": {}}
        latencies = sorted(e["latency_ms"] for e in events)
        p95_idx = min(len(latencies) - 1, int(0.95 * len(latencies)))
        tool_counts: dict[str, int] = {}
        for e in events:
            for t in e["tools_called"]:
                tool_counts[t] = tool_counts.get(t, 0) + 1
        return {
            "requests_logged": len(events),
            "avg_latency_ms": round(sum(latencies) / len(latencies), 2),
            "p95_latency_ms": round(latencies[p95_idx], 2),
            "tool_usage": tool_counts,
        }


latency_monitor = LatencyMonitor()
