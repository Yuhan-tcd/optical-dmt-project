"""Energy recomputation, timing and paired speed-up statistics."""

import gc
import math
import statistics
import time

import numpy as np


def energy_used(g, bits, gap):
    """Total energy sum_i (gap / g_i)(2**b_i - 1), recomputed from the formula."""
    return math.fsum((gap / np.asarray(g) * (2.0 ** bits - 1.0)).tolist())


def median_time(function, args, repeats, warmup):
    """Median wall-clock time in seconds of function(*args).

    Runs `warmup` untimed calls first. Garbage collection is paused during the
    timed calls, as in Python's timeit, so it does not land in one method only.
    """
    for _ in range(warmup):
        function(*args)
    times = []
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(repeats):
            start = time.perf_counter()
            function(*args)
            times.append(time.perf_counter() - start)
    finally:
        if gc_was_enabled:
            gc.enable()
    return statistics.median(times)


def paired_speedup(baseline_times, method_times, resamples, seed):
    """Geometric-mean speed-up baseline/method with a 95% bootstrap CI.

    Both inputs have one median time per case, in the same case order. Whole
    cases are resampled with replacement, so each baseline/method pair stays
    together. Returns (geometric mean, CI low, CI high).
    """
    log_ratio = np.log(np.asarray(baseline_times) / np.asarray(method_times))
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, log_ratio.size, size=(resamples, log_ratio.size))
    means = log_ratio[picks].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return math.exp(log_ratio.mean()), math.exp(low), math.exp(high)
