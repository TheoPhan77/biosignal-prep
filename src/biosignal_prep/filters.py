import numpy as np


def remove_baseline(signal: np.ndarray) -> np.ndarray:
    """Center the signal around zero by subtracting its mean."""
    return signal - np.mean(signal)


def remove_artifacts(signal: np.ndarray, threshold: float = 3.0) -> np.ndarray:
    """Replace extreme spikes exceeding threshold * std from the median."""
    cleaned = signal.copy()
    median = float(np.median(cleaned))
    std = float(np.std(cleaned))
    if std == 0.0:
        return cleaned

    mask = np.abs(cleaned - median) > threshold * std
    cleaned[mask] = median
    return cleaned


def moving_average(signal: np.ndarray, window_size: int = 5) -> np.ndarray:
    """Smooth the signal using a moving average filter."""
    assert window_size > 0, "window_size must be positive"
    if window_size > len(signal):
        raise ValueError("window_size cannot exceed signal length")

    # Naive Python loop (v1 - will be vectorized in v2)
    smoothed = []
    for i in range(len(signal) - window_size + 1):
        window_sum = 0.0
        for j in range(window_size):
            window_sum += float(signal[i + j])
        smoothed.append(window_sum / window_size)

    return np.array(smoothed, dtype=float)