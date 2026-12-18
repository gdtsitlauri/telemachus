# Theorem D: an error-budget shield with a stochastic fallback

Added 2026-12-18. Extends `docs/online_guarantee.md` (Theorems A, B, Proposition 2, Corollary C).

## Setting

A deployment has N episodes t = 1, ..., N. Before episode t a *shield* chooses a mode M_t in {agent, fallback} as a
function of the past only. In agent mode any controller runs the agent (an online threshold rule, a static
certificate, a policy that keeps learning). In fallback mode the fallback policy runs. Z_t in {0, 1} marks a failure.

**Assumption F(p0)** (the same as for Theorem B). Whenever M_t = fallback, P(Z_t = 1 | past) <= p0.
Nothing is assumed about agent episodes: the world may shift arbitrarily, even adaptively.

Notation: A_t = number of failures in agent-mode episodes up to t; T_t = number of fallback-mode episodes up to t.
Fix lambda > 0 before deployment and let

    psi(lambda) = log(1 - p0 + p0 e^lambda),     beta(m) = (m psi(lambda) + log(1/delta)) / lambda.

**Shield.** Agent mode is allowed in episode t only if

    A_{t-1} + 1 + beta(T_{t-1} + N - t) <= alpha N;

otherwise the episode runs in fallback mode. (The controller may also choose the fallback on its own.)

## Theorem D

Under F(p0), if beta(N) <= alpha N, then for every controller and every sequence of worlds,

    P( (1/N) sum_t Z_t > alpha ) <= delta.

**Proof.** Let S_m be the number of failures among the first m fallback-mode episodes. For a fallback episode,
E[exp(lambda Z) | past] = 1 - p + p e^lambda <= exp(psi(lambda)), since p <= p0 and lambda > 0. Hence
W_m = exp(lambda S_m - m psi(lambda)) is a non-negative supermartingale with W_0 = 1, and by Ville's inequality the
event E = {S_m < beta(m) for every m} has probability at least 1 - delta. On E:
- if no episode ran in agent mode, the total is S_N < beta(N) <= alpha N;
- otherwise let t* be the last agent-mode episode. All later episodes are fallback, so the number of fallback
  episodes is M = T_{t*-1} + N - t* and the total is A_{t*} + S_M < A_{t*-1} + 1 + beta(M) <= alpha N, by the
  shield condition at t*.

## Corollary D1 (delayed feedback)

Let the outcome of an episode become known only after a delay (any delays: unbounded, random or even
outcome-dependent). Write G_{t-1} for the known agent-mode failures before t and U_{t-1} for the agent-mode episodes
before t whose outcome is not yet known. Use the shield

    G_{t-1} + U_{t-1} + 1 + beta(T_{t-1} + N - t) <= alpha N.

With F(p0) stated with respect to the full past (including outcomes not yet revealed), if beta(N) <= alpha N, the
guarantee of Theorem D holds for every controller that uses only revealed information.

**Proof.** The mode is still a function of the past, so W_m and the event E are unchanged. At the last agent-mode
episode t*, every earlier agent-mode episode is either known or pending, so A_{t*} <= G_{t*-1} + U_{t*-1} + 1; the
rest is the proof of Theorem D.

Delay costs fallback use, not the guarantee. Leaving out U (a "naive" shield) loses the guarantee: in the language
study it held only 66/200 deployments at a delay of 500 questions (`tables/RESULTS.md`, section 12).

## Remarks

1. **No condition on the controller.** The guarantee holds for any controller, so Corollary C (learning during
   deployment) holds unchanged. No alpha*, step size, chunking or initial certificate enters the guarantee.
2. **Near-optimal feasibility.** Choosing lambda to minimise beta(N)/N gives the Chernoff level q* with
   KL(q* || p0) = log(1/delta)/N. Theorem D therefore certifies every alpha >= q*. By Proposition 2 no rule can
   certify alpha < p0 + z_{1-delta} sqrt(p0(1-p0)/N) - 1/N. Asymptotically the slack of Theorem D is
   sqrt(2 log(1/delta)) / z_{1-delta} = 1.67 times the unavoidable slack (delta = 0.1), and it does not grow with
   the number of chunks. Theorem B pays an extra log(K/delta) union bound and O(1/K) terms (4.6 times in the
   multi-agent study).
3. **Unknown fallback risk.** Under arbitrary shift the fallback's risk cannot be learned from the past: an
   adversary can make the fallback fail later. If the fallback is *stationary* (failures i.i.d. with an unknown
   p, unaffected by the shift), p0 can be replaced, at each decision, by the running minimum pbar of an upper
   confidence sequence for p that is valid for all fallback episodes simultaneously with probability 1 - delta/2
   (e.g. a KL bound with a union over m), and beta uses log(2/delta). The supermartingale is then defined with the
   true p; beta is increasing in p0 and p <= pbar at every decision, so the proof goes through on the intersection
   of the two events. The running minimum is needed so that the bound the shield relies on never increases later.
   This variant is
   stated for completeness and not used in the experiments, because there the fallback is affected by the shift.
4. **Related mechanism.** Conservative bandits (Wu et al., ICML 2016) also keep a cumulative constraint by
   falling back to a baseline when a budget check fails. There the environment is stationary and the constraint is
   on expected reward. Here the constraint is on the realised failure count of every deployment under arbitrary
   shift, and the fallback itself fails with probability up to p0.

Script: `analysis/shield_feasibility.py` (feasibility versus Theorem B and Proposition 2) and
`code/telemachus/analysis/shield_language_shift.py` (experiments: `eval`, `posthoc`, `confirm`, `delay`).
