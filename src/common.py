"""Shared inputs and outputs for both allocators. (公共检查与初始化)

Read the short algorithm loops first; these checks serve both methods.
"""

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np


@dataclass
class AllocationResult:
    """Return the allocation, unused budget, bit count and stopping reason."""

    bits: np.ndarray          # Integer bits per tone. (各子载波比特数)
    remaining_energy: float   # Unused electrical-symbol energy. (剩余能量)
    total_bits: int           # Sum of the allocated bits. (总比特数)
    stop_reason: str          # All capped, or next bit unaffordable. (停止原因)


def real_scalar(value, name):
    """Read one finite real number; reject strings, arrays and bools. (标量)"""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real numeric scalar.")
    try:
        number = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{name} must fit in a finite float64.") from error
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite.")
    return number


def validate_inputs(g, energy_budget, gap, bmax):
    """Copy positive gains (N,) and check the budget, gap and bit cap. (输入)"""
    if np.ma.isMaskedArray(g):
        raise ValueError("Masked gain arrays are unsupported; supply a complete g vector.")
    raw = np.asarray(g)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError("g must be a nonempty one-dimensional array.")
    if raw.dtype.kind not in "iuf":
        raise ValueError("g must contain real numeric values, not bools or strings.")
    # Copy so neither algorithm can change the caller's input. (独立存储)
    with np.errstate(over="ignore", under="ignore"):
        gains = np.array(raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(gains)) or np.any(gains <= 0):
        raise ValueError("Every g value must be finite and strictly positive.")
    budget = real_scalar(energy_budget, "energy_budget")
    gap_value = real_scalar(gap, "gap")
    if budget < 0:
        raise ValueError("energy_budget must be nonnegative.")
    if gap_value < 1:
        raise ValueError("gap must be at least 1.")
    if isinstance(bmax, (bool, np.bool_)) or not isinstance(bmax, Integral):
        raise ValueError("bmax must be a nonnegative integer, not a bool.")
    cap = int(bmax)
    if not 0 <= cap <= np.iinfo(np.int64).max:
        raise ValueError("bmax must be between 0 and the int64 maximum.")
    return gains, budget, gap_value, cap


def initialize(g, energy_budget, gap, bmax):
    """Start with zero bits and next-bit costs Gamma/g. (公共初始状态)"""
    gains, budget, gap_value, cap = validate_inputs(g, energy_budget, gap, bmax)
    bits = np.zeros(gains.size, dtype=np.int64)
    # Infinite costs are unaffordable; keep the caller's NumPy settings.
    with np.errstate(over="ignore", under="ignore"):
        costs = gap_value / gains
    return bits, costs, budget, cap


def same_result(left, right):
    """Compare all four fields, including exact remaining float bits. (一致性)"""
    return (np.array_equal(left.bits, right.bits)
            and left.remaining_energy.hex() == right.remaining_energy.hex()
            and left.total_bits == right.total_bits
            and left.stop_reason == right.stop_reason)
