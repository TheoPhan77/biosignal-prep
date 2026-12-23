import numpy as np


def detect_peaks(signal: np.ndarray, min_distance: int = 30) -> np.ndarray:
    """Detect local maxima above an adaptive amplitude threshold."""
    if len(signal) < 3:
        return np.array([], dtype=int)

    threshold = float(np.mean(signal) + 0.5 * np.std(signal))
    peaks: list[int] = []

    for i in range(1, len(signal) - 1):
        if signal[i] > threshold and signal[i] > signal[i - 1] and signal[i] >= signal[i + 1]:
            if not peaks or (i - peaks[-1]) >= min_distance:
                peaks.append(i)

    return np.array(peaks, dtype=int)


def compute_bpm(peaks: np.ndarray, sampling_rate: float) -> float:
    """Compute average heart rate in beats per minute from peak indices."""
    if len(peaks) < 2:
        return None
    intervals_sec = np.diff(peaks) / sampling_rate
    return float(60.0 / np.mean(intervals_sec))


def compute_hrv_metrics(peaks: np.ndarray, sampling_rate: float) -> dict[str, float]:
    """Compute SDNN and RMSSD (in milliseconds) from detected peaks."""
    if len(peaks) < 3:
        return {"sdnn": 0.0, "rmssd": 0.0}

    rr_ms = (np.diff(peaks) / sampling_rate) * 1000.0
    sdnn = float(np.std(rr_ms))
    rmssd = float(np.sqrt(np.mean(np.diff(rr_ms) ** 2)))
    return {"sdnn": sdnn, "rmssd": rmssd}


def classify_signal_quality(
    signal: np.ndarray,
    sampling_rate: float,
    bpm: float,
    snr: float,
    artifact_ratio: float,
    sdnn: float,
) -> str:
    """Classify physiological signal quality into 'good', 'acceptable', or 'poor'."""
    if len(signal) == 0:
        return "poor"
    if np.isnan(signal).any() or np.isinf(signal).any():
        return "poor"
    if sampling_rate <= 0:
        return "poor"
    if bpm < 40:
        return "poor"
    elif bpm > 180:
        return "poor"
    if snr < 0:
        return "poor"
    elif snr < 5:
        return "acceptable"
    if artifact_ratio > 0.3:
        return "poor"
    elif artifact_ratio > 0.1:
        return "acceptable"
    if sdnn < 10 or sdnn > 200:
        return "acceptable"
    return "good"