from biosignal_prep import generate_ppg_signal, moving_average


def test_benchmark_moving_average(benchmark):
    signal = generate_ppg_signal(duration_sec=200.0, sampling_rate=100.0, seed=42)
    result = benchmark(moving_average, signal, 25)
    assert len(result) == len(signal) - 24