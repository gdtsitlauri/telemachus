# A finite-horizon guarantee for online risk control with a safe fallback

Learn-then-Test certifies a gate threshold when deployment is exchangeable with calibration. Under deployment
shift we update the threshold online from observed failures (adaptive / conformal-decision style). That update
controls the *long-run average* failure rate, but with a finite deployment the realised rate overshoots alpha in
many runs (multi-agent study: 4/19 seeds <= alpha). Here we make the online rule **finite-horizon and
high-probability** (or deterministic) by targeting a slightly lower level alpha* that is computed in advance,
and by never clipping the control on its safe side, which lets it run into a **safe fallback**.

## Setting

Deployment proceeds in chunks k = 1..K of n episodes. The gate has a scalar control `s_k`. Larger `s` is safer
(more help, larger safety margin, more deferral). `c_k` in [0, 1] is the observed failure rate of chunk k. There
is no assumption on how the world changes between chunks: arbitrary, even adaptive, shift.

Online rule, with clipping only on the unsafe side:

    s_{k+1} = max(s_min, s_k + eta * (c_k - alpha*))

**Fallback assumption F(p0).** There is a level `s_f` such that whenever `s_k >= s_f`, the deployed policy is a
fallback whose per-episode failure probability, conditional on the past, is at most `p0 < alpha*`. Episodes
within a chunk are conditionally independent given the past.

- Multi-agent team: s = -theta for the learned help gate. For s >= 0 (theta <= 0) every agent asks the expert at
  every step ("full help"). Expert help still fails through actuator slips, so p0 > 0.
- Navigation: s >= s_f hands the whole episode to a human (deferral) before any motion, so p0 = 0 exactly.

## Lemma 1 (accounting identity)

For every K, `sum_{k<=K} (c_k - alpha*) <= (s_{K+1} - s_1) / eta`.

*Proof.* `s_{k+1} = s_k + eta (c_k - alpha*) + r_k`, where `r_k >= 0` when the max is active and 0 otherwise.
Summing gives `eta * sum (c_k - alpha*) = s_{K+1} - s_1 - sum r_k <= s_{K+1} - s_1`. QED.

So the realised failure rate can exceed alpha* only through an excursion of `s` to high values. It remains to
bound how far `s` can climb.

## Theorem A (zero-risk fallback, deterministic)

Under F(0), for every sequence of worlds and every K:

    (1/K) sum_{k<=K} c_k  <=  alpha* + (s_f - s_1 + eta (1 - alpha*)) / (eta K).

*Proof.* While `s_k < s_f`, a single step raises `s` by at most `eta (1 - alpha*)`, so `s` can enter the fallback
region at a value of at most `s_f + eta (1 - alpha*)`. Inside the region `c_k = 0`, so `s` decreases. Hence
`s_{K+1} <= s_f + eta (1 - alpha*)`, and Lemma 1 gives the bound. QED.

Choosing `alpha* = alpha - (s_f - s_1 + eta) / (eta K)` makes the realised failure rate at most alpha in
**every** deployment of length K, with probability one, for any shift.

## Theorem B (bounded-risk fallback, high probability)

Under F(p0), let `v = p0 (1 - p0)`, `g = alpha* - p0 > 0` and `u = 2g / (v/n + 2g/3)`. With probability at least
1 - delta, simultaneously for all K' <= K:

    (1/K') sum_{k<=K'} c_k  <=  alpha* + (s_f - s_1) / (eta K') + 1/K' + log(K/delta) / (u K').

*Proof.* An excursion is a maximal run of chunks with `s_k >= s_f`. It begins at a value of at most
`s_f + eta (1 - alpha*) <= s_f + eta`. During an excursion the increment is
`X_k = eta (c_k - alpha*) = -eta g_k + eta Y_k`, where `g_k = alpha* - E[c_k | past] >= g`,
`Y_k = c_k - E[c_k | past]`, `|Y_k| <= 1` and `Var(Y_k | past) <= v / n`. The variance bound uses conditional
independence and `p(1 - p) <= p0(1 - p0)` for `p <= p0 <= 1/2`.

Bernstein's moment bound gives, for `0 < lambda eta < 3`:

    E[exp(lambda X_k) | past] <= exp(-lambda eta g + (lambda eta)^2 (v/n) / (2 (1 - lambda eta / 3))).

With `lambda eta = u` the exponent is exactly zero. So `exp(lambda (s_k - s_start))`, stopped at the end of the
excursion, is a non-negative supermartingale. By Ville's inequality the excursion rises more than x above its
start with probability at most `exp(-u x / eta)`.

There are at most K excursions. A union bound with `x = (eta / u) log(K / delta)` shows that, with probability at
least 1 - delta, `s_k <= s_f + eta + (eta / u) log(K / delta)` for all k <= K + 1. Lemma 1 then gives the bound.
QED.

Theorem A is the special case p0 = 0, because with `c_k = 0` no rise above the entry point is possible. In
Theorem B, alpha* is computed **before** deployment as the largest value with
`alpha* + (s_f - s_1)/(eta K) + 1/K + log(K/delta)/(u K) <= alpha` (u depends on alpha*). This needs only alpha,
delta, n, K, eta, the starting control s_1 (the Learn-then-Test certificate) and the declared fallback risk p0.

## Proposition 2 (lower bound for any online rule)

How much slack between alpha and the fallback risk p0 is unavoidable? Let F(p0) hold with p0 <= 1/4, and write
`N = nK` and `v = p0(1 - p0)`.

**Claim.** For every online rule, there is a world satisfying F(p0) in which the realised failure rate exceeds
alpha with probability greater than delta whenever

    alpha  <  p0 + z_{1-delta} * sqrt(v / N) - 1/N,

where z is the standard normal quantile.

*Proof.* In the adversarial world, every non-fallback episode fails, and every fallback episode fails independently
with probability exactly p0. Each episode then fails with probability at least p0, whatever the rule does, so the
failure count stochastically dominates X ~ Binomial(N, p0). Slud's inequality (Slud 1977) gives
`P(X >= k) >= 1 - Phi((k - N p0) / sqrt(N v))`. It requires p0 <= 1/4 and N p0 <= k <= N. With
`k = floor(alpha N) + 1`, the right-hand side exceeds delta under the stated condition. QED.

**Comparison with Theorem B.** The lower bound requires a gap `alpha - p0 >= z_{1-delta} sqrt(v / N)` (minus 1/N).
Theorem B certifies a larger gap. In the multi-agent study the smallest alpha it certifies is 9.80%, against a lower
bound of 8.40%. Measured from p0 = 8%, Theorem B's gap is about 4.6 times the lower bound's gap. The difference
comes from the union bound over excursions (the log(K/delta) term) and the O(1/K) control terms. Theorem D
(`docs/shield_theorem.md`) removes most of this gap: 1.76 times instead of 4.6.

Numerically (`analysis/theorem_b_optimality.py`, `results/theorem_b_optimality.json`; Theorem D column from
`analysis/shield_feasibility.py`, `results/shield_feasibility.json`), in the multi-agent setting
(p0 = 0.08, n = 6, eta = 0.5, s_f - s_1 = 0.45, delta = 0.10):

| K | best possible alpha (lower bound) | smallest alpha Theorem B certifies | smallest alpha Theorem D certifies | ratio of gaps, B | ratio of gaps, D |
|---|---|---|---|---|---|
| 100 | 0.0925 | 0.1632 | 0.1048 | 6.6 | 2.0 |
| 1,000 | 0.0843 | 0.1000 | 0.0876 | 4.6 | 1.8 |
| 1,200 (study) | 0.0840 | 0.0980 | 0.0869 | 4.6 | 1.8 |
| 10,000 | 0.0814 | 0.0859 | 0.0824 | 4.2 | 1.7 |
| 100,000 | 0.0804 | 0.0819 | 0.0808 | 4.3 | 1.7 |

- The exact binomial tail of the always-fallback rule in the adversarial world confirms the lower bound: it
  exceeds alpha_L with probability 0.108 (> delta = 0.10).
- The study's alpha = 0.10 was close to Theorem B's feasibility edge (0.098) at K = 1,200.
- Correction (2026-12-18): earlier versions of this table omitted the -1/N term of the bound (stated above) and
  used a simulation; the lower bound was therefore 1/N too high (8.41% instead of 8.40% at K = 1,200, ratio 4.4
  instead of 4.6). No guarantee or experiment is affected.

## Corollary C (learning while guaranteed)

Theorems A and B place no condition on the policy used while `s_k < s_f`. It may be any predictable policy, that
is, any function of the past, including an agent that keeps learning during deployment: retraining its gate or
its policy on what it has observed. So the finite-horizon guarantee holds unchanged for a continually learning
agent, provided only that the fallback satisfies F(p0) and that alpha* is fixed before deployment from s_1. Learning
can change cost (help used), never the guarantee. The multi-agent check is in `results/4_multiagent_online_shift/learning`
and `tables/RESULTS.md`, section 9.

## What is and is not claimed

- The guarantee is about the **realised** failure rate of the deployment that actually happens, under arbitrary
  shift. The price is the slack terms: the target alpha* is below alpha, and more help or deferral is used.
- It relies on the fallback assumption. For deferral (navigation) it holds by construction. For expert help
  (multi-agent) it is an assumption about the expert's own failure rate under the shift; we declare p0 in
  advance and report the measured full-help failure per seed as a check.
- **Prior work (checked 2026-10-04).** Theorem A is essentially Theorem 1 of Conformal Decision Theory
  (Lekeufack, Angelopoulos, Bajcsy, Jordan, Malik, ICRA 2024, arXiv:2310.05921). There the update
  `lambda_{t+1} = lambda_t + eta (eps - l_t)` gives `R_t <= eps + (lambda_1 - lambda_safe)/(eta t) + K/t` for any
  data sequence, when a "safe" parameter region **deterministically** bounds the loss. Our Theorem A is that result
  with a K = 1 fallback (human handover) and eps set to alpha* in advance. Related: ACI (Gibbs & Candes 2021),
  rolling risk control (Feldman et al. 2023), conformal PID (Angelopoulos et al. 2023).
- **What Theorem B adds.** Here the fallback's risk is bounded only in conditional probability (`p0 > 0`, e.g.
  expert help that still fails through actuator noise). CDT's deterministic safety assumption does not cover this.
  We replace it with a Bernstein/Ville excursion bound and obtain a finite-horizon guarantee that holds with
  probability `1 - delta`. We found no prior statement of this, but the search was not exhaustive. Present it as
  a modest extension of CDT, not as a new framework.
- A close empirical neighbour of finding 2 ("when does a learned gate pay off") is Gaus, Charaja, Haeufle,
  "Confidence-Gated Robot Autonomy: When Does Uncertainty Actually Help?" (arXiv:2605.18045, May 2026). On three
  activity-recognition benchmarks, they report that uncertainty ranks errors reliably only above a
  dataset-dependent competence threshold. They have no formal guarantees, no learned gate and no shift
  adaptation. Our VLM 256M vs 500M result agrees with their competence-regime finding and must cite it.
