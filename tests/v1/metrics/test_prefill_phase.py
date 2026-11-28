# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import math
import os
import random
import subprocess
import sys
import time

import pytest
from prometheus_client import CollectorRegistry

from vllm.v1.metrics.prefill_phase import PrefillPhaseCoverage, PrefillPhaseMetrics


def test_overlap_is_counted_once_and_idle_windows_are_zero():
    coverage = PrefillPhaseCoverage(3.0, 0.0)
    coverage.start_request("short", 0.0)
    coverage.start_request("long", 0.4)
    coverage.end_request("short", 0.6)
    coverage.end_request("long", 1.0)
    coverage.start_request("later", 1.5)
    coverage.end_request("later", 2.0)
    assert coverage.advance(3.0) == pytest.approx(0.5)
    assert coverage.advance(6.0) == 0.0
    assert not coverage.active_requests


def test_chunked_request_covers_waits_and_is_not_restarted():
    coverage = PrefillPhaseCoverage(3.0, 0.0)
    coverage.start_request("long", 2.5)
    assert coverage.advance(3.0) == pytest.approx(0.5 / 3.0)
    coverage.start_request("long", 3.2)
    assert coverage.advance(6.0) == 1.0
    coverage.end_request("long", 6.4)
    assert coverage.advance(9.0) == pytest.approx(0.4 / 3.0)


def test_cancel_and_duplicate_end_do_not_leave_phantom_activity():
    coverage = PrefillPhaseCoverage(1.0, 0.0)
    coverage.end_request("never-scheduled", 0.1)
    coverage.start_request("cancelled", 0.2)
    coverage.end_request("cancelled", 0.6)
    coverage.end_request("cancelled", 0.8)
    assert coverage.advance(1.0) == pytest.approx(0.4)
    assert coverage.advance(1000.0) == 0.0
    assert not coverage.active_requests


@pytest.mark.parametrize("window_seconds", [0, -1, math.inf, math.nan])
def test_invalid_windows_are_rejected(window_seconds):
    with pytest.raises(ValueError, match="finite and positive"):
        PrefillPhaseCoverage(window_seconds, 0.0)


def test_out_of_order_events_are_rejected():
    coverage = PrefillPhaseCoverage(3.0, 0.0)
    coverage.start_request("request", 1.0)
    with pytest.raises(ValueError, match="nondecreasing"):
        coverage.end_request("request", 0.5)


@pytest.mark.parametrize("window_seconds", [0.5, 1.0, 3.0, 7.0])
def test_window_results_match_independent_interval_union(window_seconds):
    random_generator = random.Random(42)
    intervals = []
    events = []
    for request_index in range(50):
        start = random_generator.uniform(0, 30)
        end = start + random_generator.uniform(0, 2)
        intervals.append((start, end))
        events.extend([(start, 1, str(request_index)), (end, -1, str(request_index))])
    window_count = math.ceil(35 / window_seconds)
    for index in range(1, window_count + 1):
        events.append((index * window_seconds, 0, ""))
    coverage = PrefillPhaseCoverage(window_seconds, 0.0)
    for timestamp, change, request_id in sorted(events):
        if change == 1:
            coverage.start_request(request_id, timestamp)
        elif change == -1:
            coverage.end_request(request_id, timestamp)
        else:
            window_start = timestamp - window_seconds
            clipped = sorted(
                (max(start, window_start), min(end, timestamp))
                for start, end in intervals
                if start < timestamp and end > window_start
            )
            total = 0.0
            previous_end = window_start
            for start, end in clipped:
                total += max(0.0, end - max(start, previous_end))
                previous_end = max(previous_end, end)
            assert coverage.advance(timestamp) == pytest.approx(total / window_seconds)


def test_exported_gauge_uses_completed_window_and_engine_labels():
    registry = CollectorRegistry()
    now = [0.0]
    metrics = PrefillPhaseMetrics(
        3.0, "model", 7, registry=registry, clock=lambda: now[0]
    )
    try:
        now[0] = 1.0
        metrics.start_request("request")
        now[0] = 2.0
        metrics.end_request("request")
        now[0] = 3.0
        assert metrics.publish() == pytest.approx(1 / 3)
        assert registry.get_sample_value(
            "vllm:prefill_phase_utilization", {"model_name": "model", "engine": "7"}
        ) == pytest.approx(1 / 3)
    finally:
        metrics.shutdown()
    assert not metrics._thread.is_alive()


def test_sampler_publishes_without_request_completion_or_new_outputs():
    registry = CollectorRegistry()
    metrics = PrefillPhaseMetrics(0.02, "model", 0, registry=registry)
    try:
        metrics.start_request("long-request")
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            value = registry.get_sample_value(
                "vllm:prefill_phase_utilization", {"model_name": "model", "engine": "0"}
            )
            if value == pytest.approx(1.0):
                break
            time.sleep(0.01)
        else:
            pytest.fail("sampler did not publish an ongoing prefill")
        metrics.end_request("long-request")
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            value = registry.get_sample_value(
                "vllm:prefill_phase_utilization", {"model_name": "model", "engine": "0"}
            )
            if value == 0.0:
                break
            time.sleep(0.01)
        else:
            pytest.fail("sampler did not publish an idle window")
    finally:
        metrics.shutdown()


def test_multiprocess_scrape_reads_engine_process_gauge(tmp_path):
    script = """
import json
from prometheus_client import CollectorRegistry, multiprocess
from vllm.v1.metrics.prefill_phase import PrefillPhaseMetrics
now = [0.0]
metrics = PrefillPhaseMetrics(3, 'model', 4, clock=lambda: now[0])
try:
    metrics.start_request('request')
    now[0] = 1.5
    metrics.end_request('request')
    now[0] = 3
    metrics.publish()
    scrape_registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(scrape_registry)
    print(json.dumps(scrape_registry.get_sample_value(
        'vllm:prefill_phase_utilization', {'model_name': 'model', 'engine': '4'})))
finally:
    metrics.shutdown()
"""
    environment = dict(os.environ, PROMETHEUS_MULTIPROC_DIR=str(tmp_path))
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=environment,
        text=True,
        capture_output=True,
        check=True,
        timeout=60,
    )
    assert json.loads(result.stdout.strip().splitlines()[-1]) == 0.5


def test_cli_configuration_reaches_observability_config(monkeypatch):
    from vllm.engine.arg_utils import EngineArgs
    from vllm.platforms import current_platform
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    monkeypatch.setattr(current_platform, "device_type", "cpu")
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    arguments = parser.parse_args(["--prefill-phase-metrics-interval", "3"])
    config = EngineArgs.from_cli_args(arguments).create_observability_config()
    assert config.prefill_phase_metrics_interval == 3.0


@pytest.mark.parametrize("interval", [-1, math.inf, math.nan])
def test_configuration_rejects_invalid_intervals(interval):
    from pydantic import ValidationError

    from vllm.config.observability import ObservabilityConfig

    with pytest.raises(ValidationError):
        ObservabilityConfig(prefill_phase_metrics_interval=interval)
