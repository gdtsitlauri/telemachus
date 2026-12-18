"""Proposition 2 (lower bound): how far is Theorem B from the best possible finite-horizon guarantee?

Lower bound. In a world where every non-fallback action fails, the best any online rule can do is to use the fallback
on every episode, so the realised failure count is Binomial(N, p0) with N = nK. By Slud's inequality (needs
p0 <= 1/4 and N p0 <= k <= N), any rule whose realised failure rate is <= alpha with probability >= 1 - delta in
every world needs
    alpha >= p0 + z_{1-delta} * sqrt(p0 (1 - p0) / N) - 1/N.
(The -1/N term comes from k = floor(alpha N) + 1; versions of this script before 2026-12-18 omitted it, which moved
the bound up by 1/N, e.g. 8.41% instead of 8.40% at K = 1200.)
Upper bound. Theorem B is feasible for every alpha >= alpha_B, where alpha_B = min over alpha* of its bound.
Theorem D (docs/shield_theorem.md) is compared in analysis/shield_feasibility.py.

This script computes both for the multi-agent study (alpha 0.10, delta 0.10, p0 0.08, n 6, K 1200, eta 0.5,
s_f - s_1 = theta_nominal = 0.45), checks the lower bound with the exact binomial tail, and sweeps K.
Output: results/theorem_b_optimality.json
"""
import json
import math
import os

import numpy as np
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def theorem_b_bound(alpha_star, p0, n, K, eta, gap, delta):
    v = p0 * (1 - p0)
    g = alpha_star - p0
    u = 2 * g / (v / n + 2 * g / 3)
    return alpha_star + gap / (eta * K) + 1 / K + math.log(K / delta) / (u * K)


def alpha_b(p0, n, K, eta, gap, delta):
    grid = p0 + np.geomspace(1e-6, 0.5, 20000)
    vals = [theorem_b_bound(a, p0, n, K, eta, gap, delta) for a in grid]
    i = int(np.argmin(vals))
    return float(vals[i]), float(grid[i])


def alpha_lower(p0, n, K, delta):
    N = n * K
    return p0 + stats.norm.ppf(1 - delta) * math.sqrt(p0 * (1 - p0) / N) - 1 / N


def exact_exceed(p0, n, K, alpha):
    """P(realised rate > alpha) for the always-fallback rule (the best possible in the adversarial world)."""
    N = n * K
    return float(stats.binom.sf(math.floor(alpha * N), N, p0))


def main():
    p0, n, K, eta, gap, delta, alpha = 0.08, 6, 1200, 0.5, 0.45, 0.10, 0.10
    aB, astar = alpha_b(p0, n, K, eta, gap, delta)
    aL = alpha_lower(p0, n, K, delta)
    out = {
        "setting": {"p0": p0, "n": n, "K": K, "eta": eta, "s_f_minus_s_1": gap, "delta": delta, "alpha_study": alpha},
        "lower_bound_alpha": aL,
        "theorem_b_min_alpha": aB,
        "theorem_b_argmin_alpha_star": astar,
        "gap_ratio_(alphaB-p0)/(alphaL-p0)": (aB - p0) / (aL - p0),
        "exact_P(rate>alpha_L)_always_fallback": exact_exceed(p0, n, K, aL),
        "sweep_K": [],
    }
    for k in (100, 300, 1000, 1200, 3000, 10000, 30000, 100000):
        b, _ = alpha_b(p0, n, k, eta, gap, delta)
        lo = alpha_lower(p0, n, k, delta)
        out["sweep_K"].append({"K": k, "alpha_lower": lo, "alpha_theorem_b": b, "ratio_of_gaps": (b - p0) / (lo - p0)})
    path = os.path.join(ROOT, "results", "theorem_b_optimality.json")
    json.dump(out, open(path, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
