import numpy as np


def generate_ppg_signal(
    duration_sec: float = 10.0,
    sampling_rate: float = 100.0,
    heart_rate_bpm: float = 72.0,
    noise_std: float = 0.05,
    num_artifacts: int = 3,
    seed: int = 42,
) -> np.ndarray:
    """Generate a synthetic PPG-like pulse signal with noise, drift, and artifacts."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration_sec, 1.0 / sampling_rate)
    freq = heart_rate_bpm / 60.0

    pulse = np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(4 * np.pi * freq * t)
    baseline_drift = 0.2 * np.sin(2 * np.pi * 0.1 * t)
    noise = rng.normal(0.0, noise_std, size=len(t))

    signal = pulse + baseline_drift + noise

    if num_artifacts > 0 and len(signal) > num_artifacts:
        artifact_indices = rng.integers(0, len(signal), size=num_artifacts)
        signal[artifact_indices] += 8.0

    return signal