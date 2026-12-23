import numpy as np
import pytest

from biosignal_prep import (
    classify_signal_quality,
    compute_bpm,
    compute_hrv_metrics,
    detect_peaks,
    generate_ppg_signal,
    moving_average,
    remove_artifacts,
    remove_baseline,
)


def test_generate_ppg_signal_reproducible():
    s1 = generate_ppg_signal(duration_sec=5.0, sampling_rate=100.0, seed=7)
    s2 = generate_ppg_signal(duration_sec=5.0, sampling_rate=100.0, seed=7)
    assert len(s1) == 500
    assert np.allclose(s1, s2)


def test_remove_baseline_centers_signal():
    signal = np.array([10.0, 12.0, 14.0])
    centered = remove_baseline(signal)
    assert np.isclose(np.mean(centered), 0.0)


def test_remove_artifacts_replaces_spikes():
    signal = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 50.0])
    cleaned = remove_artifacts(signal, threshold=2.0)
    assert cleaned[-1] == pytest.approx(1.0)


def test_moving_average_values():
    signal = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    smoothed = moving_average(signal, window_size=3)
    assert np.allclose(smoothed, [2.0, 3.0, 4.0])


def test_moving_average_window_too_large():
    signal = np.array([1.0, 2.0])
    with pytest.raises(ValueError):
        moving_average(signal, window_size=5)


def test_end_to_end_bpm_and_hrv():
    raw = generate_ppg_signal(
        duration_sec=10.0,
        sampling_rate=100.0,
        heart_rate_bpm=75.0,
        noise_std=0.02,
        num_artifacts=2,
        seed=42,
    )
    cleaned = moving_average(remove_artifacts(remove_baseline(raw)), window_size=5)
    peaks = detect_peaks(cleaned, min_distance=40)
    bpm = compute_bpm(peaks, sampling_rate=100.0)
    hrv = compute_hrv_metrics(peaks, sampling_rate=100.0)

    assert 70.0 <= bpm <= 80.0
    assert hrv["sdnn"] >= 0.0
    assert hrv["rmssd"] >= 0.0


def test_classify_signal_quality():
    signal = np.ones(100)
    assert classify_signal_quality(signal, 100.0, 72.0, 12.0, 0.02, 45.0) == "good"
    assert classify_signal_quality(signal, 100.0, 72.0, 3.0, 0.02, 45.0) == "acceptable"
    assert classify_signal_quality(np.array([]), 100.0, 72.0, 12.0, 0.0, 45.0) == "poor"


def test_remove_artifacts_constant_signal():
    signal = np.array([2.0, 2.0, 2.0, 2.0])
    cleaned = remove_artifacts(signal)
    assert np.allclose(cleaned, signal)


def test_moving_average_non_positive_window():
    signal = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        moving_average(signal, window_size=0)


def test_detect_peaks_short_signal():
    peaks = detect_peaks(np.array([1.0, 2.0]))
    assert len(peaks) == 0


def test_compute_bpm_insufficient_peaks():
    with pytest.raises(ValueError):
        compute_bpm(np.array([10]), sampling_rate=100.0)


def test_compute_hrv_insufficient_peaks():
    hrv = compute_hrv_metrics(np.array([10, 50]), sampling_rate=100.0)
    assert hrv == {"sdnn": 0.0, "rmssd": 0.0}