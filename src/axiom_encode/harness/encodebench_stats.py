"""Small exact statistics for EncodeBench reports (no third-party code).

* ``wilson_interval``: 95% Wilson score interval for one proportion.
* ``newcombe_paired_interval``: Newcombe (1998) method 10 interval for the
  difference of two paired proportions, with the continuity-corrected phi.
* ``mcnemar_exact_p``: two-sided exact McNemar p on the discordant pairs.
* ``sign_test_p``: two-sided exact sign test.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Z95 = 1.959963984540054


def wilson_interval(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n <= 0:
        raise ValueError("wilson_interval needs n > 0")
    if not 0 <= successes <= n:
        raise ValueError("successes must lie in [0, n]")
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def binomial_two_sided_p(k: int, n: int) -> float:
    """Exact two-sided p for k successes of n at p = 0.5."""
    if n == 0:
        return 1.0
    low = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(low + 1)) / 2**n
    return min(1.0, 2 * tail)


def mcnemar_exact_p(fixed: int, broken: int) -> float:
    return binomial_two_sided_p(fixed, fixed + broken)


def sign_test_p(wins: int, losses: int) -> float:
    return binomial_two_sided_p(wins, wins + losses)


@dataclass(frozen=True)
class PairedCounts:
    """Paired outcomes: treatment (B) against baseline (A)."""

    both_pass: int
    fixed: int  # A fail, B pass
    broken: int  # A pass, B fail
    both_fail: int

    @property
    def n(self) -> int:
        return self.both_pass + self.fixed + self.broken + self.both_fail

    @property
    def baseline_pass(self) -> int:
        return self.both_pass + self.broken

    @property
    def treatment_pass(self) -> int:
        return self.both_pass + self.fixed

    @property
    def difference(self) -> float:
        return (self.fixed - self.broken) / self.n


def newcombe_paired_interval(
    counts: PairedCounts, z: float = Z95
) -> tuple[float, float]:
    """95% interval for (treatment pass rate - baseline pass rate)."""
    n = counts.n
    if n <= 0:
        raise ValueError("paired interval needs n > 0")
    a, b, c, d = counts.both_pass, counts.fixed, counts.broken, counts.both_fail
    p_t = (a + b) / n
    p_b = (a + c) / n
    l_t, u_t = wilson_interval(a + b, n, z)
    l_b, u_b = wilson_interval(a + c, n, z)
    # phi between the two arms' outcomes; table rows = treatment pass/fail,
    # columns = baseline pass/fail: [[a, b], [c, d]].
    marginal = (a + b) * (c + d) * (a + c) * (b + d)
    if marginal == 0:
        phi = 0.0
    else:
        cross = a * d - b * c
        if cross > 0:
            cross = max(cross - n / 2, 0.0)
        phi = cross / math.sqrt(marginal)
    delta = p_t - p_b
    dl = math.sqrt(
        max(
            0.0,
            (p_t - l_t) ** 2 - 2 * phi * (p_t - l_t) * (u_b - p_b) + (u_b - p_b) ** 2,
        )
    )
    du = math.sqrt(
        max(
            0.0,
            (u_t - p_t) ** 2 - 2 * phi * (u_t - p_t) * (p_b - l_b) + (p_b - l_b) ** 2,
        )
    )
    return max(-1.0, delta - dl), min(1.0, delta + du)
