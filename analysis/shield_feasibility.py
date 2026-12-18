"""Theorem D (error-budget shield) versus Theorem B and the Proposition 2 lower bound.

For each setting it reports the smallest alpha that each result can certify:
  lower bound   p0 + z_{1-delta} sqrt(p0 (1 - p0) / N) - 1/N     (Proposition 2, no rule can do better)
  Theorem D     Chernoff level q*: KL(q* || p0) = log(1/delta) / N  (optimal lambda in the shield)
  Theorem B     min over alpha* of its bound (depends on n, K, eta, s_f - s_1)
Output: results/shield_feasibility.json
"""
import json
import math
import os

import numpy as np
from scipy import optimize, stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def kl(q, p):
    return q * math.log(q / p) + (1 - q) * math.log((1 - q) / (1 - p))


def shield_alpha(p0, N, delta):
    """Smallest alpha with beta(N) <= alpha N for the best lambda: the Chernoff level q*."""
    target = math.log(1 / delta) / N
    return optimize.brentq(lambda q: kl(q, p0) - target, p0 + 1e-12, 1 - 1e-12)


def shield_lambda(p0, N, delta):
    """lambda minimising beta(N)/N (used by the shield in the experiments)."""
    L = math.log(1 / delta)
    f = lambda lam: (N * math.log(1 - p0 + p0 * math.exp(lam)) + L) / (lam * N)
    r = optimize.minimize_scalar(f, bounds=(1e-6, 50), method="bounded")
    return float(r.x), float(r.fun)


def theorem_b_alpha(p0, n, K, eta, gap, delta):
    v = p0 * (1 - p0)
    best = math.inf
    for a in p0 + np.geomspace(1e-6, 0.5, 20000):
        g = a - p0
        u = 2 * g / (v / n + 2 * g / 3)
        best = min(best, a + gap / (eta * K) + 1 / K + math.log(K / delta) / (u * K))
    return best


def lower_alpha(p0, N, delta):
    return p0 + stats.norm.ppf(1 - delta) * math.sqrt(p0 * (1 - p0) / N) - 1 / N


def row(name, p0, n, K, eta, gap, delta):
    N = n * K
    lo, d, b = lower_alpha(p0, N, delta), shield_alpha(p0, N, delta), theorem_b_alpha(p0, n, K, eta, gap, delta)
    return {"setting": name, "p0": p0, "n": n, "K": K, "N": N, "delta": delta,
            "lower_bound_alpha": lo, "theorem_d_alpha": d, "theorem_b_alpha": b,
            "gap_ratio_D": (d - p0) / (lo - p0), "gap_ratio_B": (b - p0) / (lo - p0)}


def main():
    rows = []
    for K in (100, 1000, 1200, 10000, 100000):
        rows.append(row(f"multi-agent, K={K}", 0.08, 6, K, 0.5, 0.45, 0.10))
    # language shift study (protocol results/7_shield_language_shift/protocol.json): N = 2000, n = 10
    rows.append(row("language, n=10, K=200", 0.061, 10, 200, 0.25, 0.40, 0.10))
    lam, val = shield_lambda(0.061, 2000, 0.10)
    out = {"rows": rows, "language_shield_lambda": lam, "language_shield_alpha_check": val}
    path = os.path.join(ROOT, "results", "shield_feasibility.json")
    json.dump(out, open(path, "w"), indent=2)
    for r in rows:
        print(f"{r['setting']:24s} N={r['N']:6d}  lower {r['lower_bound_alpha']:.4f}  D {r['theorem_d_alpha']:.4f}"
              f"  B {r['theorem_b_alpha']:.4f}  gap ratio D {r['gap_ratio_D']:.2f}  B {r['gap_ratio_B']:.2f}")
    print("language shield lambda", round(lam, 4), "beta(N)/N", round(val, 5))


if __name__ == "__main__":
    main()
