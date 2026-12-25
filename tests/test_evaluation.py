from __future__ import annotations

from itertools import count
from types import SimpleNamespace

import numpy as np
import pytest

from waste_detection.evaluation.accuracy import AccuracyResult, accuracy_from_metrics
from waste_detection.evaluation.efficiency import count_parameters, measure_latency, percentile


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile([5], 95) == 5
    with pytest.raises(ValueError):
        percentile([], 50)


def test_measure_latency_uses_injected_clock_and_skips_warmup():
    ticks = count(start=0, step=0.010)  # every clock() call advances 10 ms
    calls = []

    stats = measure_latency(lambda: calls.append(1), warmup=3, runs=5, clock=lambda: next(ticks))

    assert len(calls) == 8
    assert stats.mean_ms == pytest.approx(10.0)
    assert stats.std_ms == pytest.approx(0.0, abs=1e-9)
    assert stats.fps == pytest.approx(100.0)


def test_measure_latency_requires_runs():
    with pytest.raises(ValueError):
        measure_latency(lambda: None, warmup=0, runs=0)


def test_count_parameters():
    module = SimpleNamespace(parameters=lambda: [SimpleNamespace(numel=lambda: 12), SimpleNamespace(numel=lambda: 5)])

    assert count_parameters(module) == 17


def test_accuracy_from_ultralytics_metrics():
    box = SimpleNamespace(
        map50=0.6,
        map=0.4,
        mp=0.7,
        mr=0.5,
        maps=np.array([0.3, 0.4, 0.5]),
        ap_class_index=np.array([0, 2]),
    )
    metrics = SimpleNamespace(box=box, names={0: "Bottle", 1: "Can", 2: "Other"})

    result = accuracy_from_metrics(metrics)

    assert result.map50_95 == pytest.approx(0.4)
    assert result.per_class_map50_95 == {"Bottle": pytest.approx(0.3), "Other": pytest.approx(0.5)}
    assert result.f1 == pytest.approx(2 * 0.7 * 0.5 / 1.2)


def test_f1_zero_when_no_predictions():
    assert AccuracyResult(0, 0, 0, 0, {}).f1 == 0.0
