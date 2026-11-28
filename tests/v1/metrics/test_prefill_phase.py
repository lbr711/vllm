# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import math
import random
import time

import pytest
from prometheus_client import CollectorRegistry, Gauge, generate_latest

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


def test_sampler_publishes_each_completed_window_once():
    now = [0.0]
    published = []
    metrics = PrefillPhaseMetrics(3.0, clock=lambda: now[0])
    metrics.set_publisher(published.append)
    try:
        now[0] = 1.0
        metrics.start_request("request")
        now[0] = 2.0
        metrics.end_request("request")
        now[0] = 3.0
        assert metrics.publish() == pytest.approx(1 / 3)
        metrics.publish()
        assert published == pytest.approx([1 / 3])
        now[0] = 6.0
        metrics.publish()
        assert published == pytest.approx([1 / 3, 0])
    finally:
        metrics.shutdown()
    assert not metrics._thread.is_alive()


def test_sampler_publishes_without_request_completion_or_new_outputs():
    published = []
    metrics = PrefillPhaseMetrics(0.02)
    metrics.set_publisher(published.append)
    try:
        metrics.start_request("long-request")
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if published and published[-1] == pytest.approx(1.0):
                break
            time.sleep(0.01)
        else:
            pytest.fail("sampler did not publish an ongoing prefill")
        metrics.end_request("long-request")
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if published and published[-1] == 0.0:
                break
            time.sleep(0.01)
        else:
            pytest.fail("sampler did not publish an idle window")
    finally:
        metrics.shutdown()


def test_dp_client_export_does_not_require_shared_prometheus_directory(monkeypatch):
    from queue import Queue
    from types import SimpleNamespace

    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.engine.core import EngineCoreProc
    from vllm.v1.metrics.loggers import PrometheusStatLogger, StatLoggerManager
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    output_queue = Queue()
    engine = SimpleNamespace(output_queue=output_queue)
    EngineCoreProc._publish_prefill_phase(engine, 0.5, client_count=2)
    for client_index in range(2):
        destination, output = output_queue.get_nowait()
        assert destination == client_index
        output.engine_index = 7  # process_output_sockets supplies this rank
        received = MsgpackDecoder(EngineCoreOutputs).decode(
            MsgpackEncoder().encode(output)
        )
        registry = CollectorRegistry()
        gauge = Gauge(
            "vllm:prefill_phase_utilization",
            "coverage",
            ["model_name", "engine"],
            registry=registry,
        )
        logger = PrometheusStatLogger.__new__(PrometheusStatLogger)
        logger.gauge_prefill_phase = {7: gauge.labels("model", "7")}
        manager = StatLoggerManager.__new__(StatLoggerManager)
        manager.stat_loggers = [logger]
        manager.record_prefill_phase(
            received.prefill_phase_utilization, received.engine_index
        )
        assert (
            registry.get_sample_value(
                "vllm:prefill_phase_utilization", {"model_name": "model", "engine": "7"}
            )
            == 0.5
        )
        assert b'engine="7"' in generate_latest(registry)
        assert received.scheduler_stats is None
        assert not received.outputs
    assert output_queue.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize("utilization", [0.0, 0.5])
async def test_async_dp_client_forwards_metric_only_packets(utilization):
    from types import SimpleNamespace

    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.engine.core_client import AsyncMPClient
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

    incoming = asyncio.Queue()

    class OutputSocket:
        async def recv_multipart(self, copy):
            return await incoming.get()

    class Client:
        pass

    client = Client()
    client.decoder = MsgpackDecoder(EngineCoreOutputs)
    client.utility_results = {}
    client.outputs_queue = asyncio.Queue()
    client.resources = SimpleNamespace(
        output_queue_task=None,
        output_socket=OutputSocket(),
        validate_alive=lambda frames: None,
    )
    AsyncMPClient._ensure_output_queue_task(client)
    try:
        incoming.put_nowait(
            MsgpackEncoder().encode(
                EngineCoreOutputs(engine_index=7, prefill_phase_utilization=utilization)
            )
        )
        received = await asyncio.wait_for(client.outputs_queue.get(), timeout=2)
        assert received.prefill_phase_utilization == utilization
        assert received.engine_index == 7
    finally:
        client.resources.output_queue_task.cancel()
        await client.resources.output_queue_task


@pytest.mark.asyncio
async def test_api_handler_exports_metric_packet_without_touching_request_stats():
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.engine.async_llm import AsyncLLM

    incoming = asyncio.Queue()
    logger = MagicMock()
    exported = asyncio.Event()
    logger.record_prefill_phase.side_effect = lambda value, rank: exported.set()
    output_processor = MagicMock()
    frontend = SimpleNamespace(
        engine_core=SimpleNamespace(get_output_async=incoming.get),
        output_processor=output_processor,
        log_stats=True,
        logger_manager=logger,
        renderer=SimpleNamespace(mm_processor_cache=None),
        output_handler=None,
    )
    AsyncLLM._run_output_handler(frontend)
    try:
        incoming.put_nowait(
            EngineCoreOutputs(engine_index=7, prefill_phase_utilization=0.0)
        )
        await asyncio.wait_for(exported.wait(), timeout=2)
        logger.record_prefill_phase.assert_called_once_with(0.0, 7)
        logger.record.assert_not_called()
        output_processor.update_scheduler_stats.assert_not_called()
    finally:
        frontend.output_handler.cancel()
        with pytest.raises(asyncio.CancelledError):
            await frontend.output_handler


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
