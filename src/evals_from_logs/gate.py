"""Compare two versions on the same cases and decide whether the new one may ship."""

import math
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Report:
    blocked: bool
    regressions: tuple[str, ...]
    fixes: tuple[str, ...]
    p_value: float


def sign_test(regressions: int, fixes: int) -> float:
    """Chance of at least this many regressions if the two versions were equally good.

    Only cases where the versions disagree say anything. If they were equally good, each of
    those n = regressions + fixes cases would be a fair coin. Return P(X >= regressions)
    for X ~ Binomial(n, 0.5). With n = 0 there is no evidence, so return 1.0.

    Examples: (5, 0) gives 1/32, and (3, 3) gives 42/64.
    """
    n = regressions + fixes
    return sum(math.comb(n, k) for k in range(regressions, n + 1)) / 2**n


def compare(
    baseline: Mapping[str, bool], candidate: Mapping[str, bool], max_p: float = 0.05
) -> Report:
    """Block the candidate when its regressions are more than luck would explain."""
    if baseline.keys() != candidate.keys():
        raise ValueError("both versions must be scored on the same cases")
    regressions = tuple(case for case in baseline if baseline[case] and not candidate[case])
    fixes = tuple(case for case in baseline if candidate[case] and not baseline[case])
    p_value = sign_test(len(regressions), len(fixes))
    return Report(p_value <= max_p, regressions, fixes, p_value)
