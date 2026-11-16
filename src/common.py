"""Input checks, initial state and result type shared by both allocators."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass
class AllocationResult:
    """Output of one allocation run.

    bits: integer bits per tone, shape (N,).
    remaining_energy: unused part of the energy budget.
    total_bits: sum of bits.
    stop_reason: "all_capped" or "budget_exhausted".
    """

    bits: np.ndarray
    remaining_energy: float
    total_bits: int
    stop_reason: str


def initialize(g, energy_budget, gap, bmax):
    """Check inputs and return the zero-bit starting state.

    g: positive gains, shape (N,). The caller's array is copied, not changed.
    Returns bits (N,) of zeros, next-bit costs gap / g (N,), the budget and
    the bit cap.
    """
    gains = np.array(g, dtype=float)
    if gains.ndim != 1 or gains.size == 0:
        raise ValueError("g must be a nonempty one-dimensional array.")
    if not np.all(np.isfinite(gains)) or np.any(gains <= 0):
        raise ValueError("Every g value must be finite and positive.")
    budget = float(energy_budget)
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("energy_budget must be finite and nonnegative.")
    if not (np.isfinite(gap) and gap >= 1):
        raise ValueError("gap must be finite and at least 1.")
    if not isinstance(bmax, Integral) or bmax < 0:
        raise ValueError("bmax must be a nonnegative integer.")

    bits = np.zeros(gains.size, dtype=np.int64)
    costs = gap / gains
    return bits, costs, budget, int(bmax)
