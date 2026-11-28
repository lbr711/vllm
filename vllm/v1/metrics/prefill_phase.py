# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request-phase interval coverage, not device execution utilization."""

import math
import threading
import time
from collections.abc import Callable

from prometheus_client import REGISTRY, CollectorRegistry, Gauge


class PrefillPhaseCoverage:
    """Sweep ordered request events without storing a growing time axis.

    The active request set is the prefix sum of start (+1) and end (-1)
    events. Time contributes once whenever that prefix sum is positive.
    The caller serializes access and supplies monotonic timestamps.
    """

    def __init__(self, window_seconds: float, start_time: float):
        if not math.isfinite(window_seconds) or window_seconds <= 0:
            raise ValueError("window_seconds must be finite and positive")
        if not math.isfinite(start_time) or start_time + window_seconds <= start_time:
            raise ValueError("window_seconds must advance the monotonic clock")
        self.window_seconds = window_seconds
        self.window_start = start_time
        self.last_timestamp = start_time
        self.active_requests: set[str] = set()
        self.covered_seconds = 0.0
        self.latest_utilization: float | None = None

    def advance(self, timestamp: float) -> float | None:
        """Close complete windows, retaining activity across their boundaries."""
        if not math.isfinite(timestamp) or timestamp < self.last_timestamp:
            raise ValueError("timestamps must be finite and nondecreasing")
        while timestamp >= self.window_start + self.window_seconds:
            window_end = self.window_start + self.window_seconds
            if self.active_requests:
                self.covered_seconds += window_end - self.last_timestamp
            self.latest_utilization = self.covered_seconds / self.window_seconds
            self.covered_seconds = 0.0
            self.window_start = window_end
            self.last_timestamp = window_end
        if self.active_requests:
            self.covered_seconds += timestamp - self.last_timestamp
        self.last_timestamp = timestamp
        return self.latest_utilization

    def start_request(self, request_id: str, timestamp: float) -> None:
        self.advance(timestamp)
        self.active_requests.add(request_id)

    def end_request(self, request_id: str, timestamp: float) -> None:
        self.advance(timestamp)
        self.active_requests.discard(request_id)


class PrefillPhaseMetrics:
    """Publish completed fixed windows independently of engine output traffic.

    Lifecycle hooks perform an O(1) update in the usual case. One CPU thread
    closes windows even during a long prefill or an idle engine. No device
    synchronization, request log, or per-token instrumentation is involved.
    """

    def __init__(
        self,
        window_seconds: float,
        model_name: str,
        engine_index: int,
        *,
        registry: CollectorRegistry = REGISTRY,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._clock = clock
        self._coverage = PrefillPhaseCoverage(window_seconds, clock())
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._registry = registry
        self._metric = Gauge(
            "vllm:prefill_phase_utilization",
            "Fraction of the last completed window with at least one request "
            "between first scheduling and first token or termination. Includes "
            "in-phase waits; not device execution utilization.",
            labelnames=["model_name", "engine"],
            multiprocess_mode="livemostrecent",
            registry=registry,
        )
        self._gauge = self._metric.labels(model_name, str(engine_index))
        self._thread = threading.Thread(
            target=self._run, name="prefill-phase-metrics", daemon=True
        )
        self._thread.start()

    def start_request(self, request_id: str) -> None:
        with self._lock:
            if request_id not in self._coverage.active_requests:
                self._coverage.start_request(request_id, self._clock())

    def end_request(self, request_id: str) -> None:
        with self._lock:
            if request_id in self._coverage.active_requests:
                self._coverage.end_request(request_id, self._clock())

    def publish(self) -> float | None:
        with self._lock:
            utilization = self._coverage.advance(self._clock())
            if utilization is not None:
                self._gauge.set(utilization)
            return utilization

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self.publish()
            with self._lock:
                next_boundary = (
                    self._coverage.window_start + self._coverage.window_seconds
                )
            if self._stop_event.wait(max(0.0, next_boundary - self._clock())):
                return

    def shutdown(self) -> None:
        self._stop_event.set()
        self._thread.join()
        self._gauge.set(0.0)
        self._registry.unregister(self._metric)
