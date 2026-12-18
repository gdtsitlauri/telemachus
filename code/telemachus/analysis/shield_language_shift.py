#!/usr/bin/env python3
"""Theorem D (error-budget shield) on the language agent under a difficulty shift.

A Qwen2.5-0.5B cascade (ANSWER -> THINK -> TOOL, learned gate) escalates to a fallback: Qwen2.5-3B
self-consistency (3 votes), answering when the votes are unanimous and calling a human otherwise. The fallback
itself errs (p0 = 0.061 declared from the train split). Deployments draw questions with replacement from the
719-question pool while the mix drifts towards hard questions. Everything replays the stored per-question tables,
so it runs in minutes on a CPU. Protocol: results/7_shield_language_shift/protocol.json (frozen before evaluation).

  python analysis/shield_language_shift.py dev     # seeds 0-9, code check only
  python analysis/shield_language_shift.py eval    # seeds 1000-1199 -> results/7_shield_language_shift/summary.json
  python analysis/shield_language_shift.py posthoc # seeds 1000-1199, adversarial group limited to fallback-correct
  python analysis/shield_language_shift.py confirm # seeds 2000-2199, same variant, protocol_confirmatory.json
  python analysis/shield_language_shift.py delaydev  # seeds 0-9, delayed-feedback code check
  python analysis/shield_language_shift.py delay   # seeds 3000-3199, protocol_delay.json -> summary_delay.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[1]          # code/telemachus
REPO = ROOT.parents[1]                               # repository root
sys.path.insert(0, str(ROOT / "src"))
from telemachus.llm_agent import cascade  # noqa: E402

OUT = REPO / "results" / "7_shield_language_shift"
LANG = REPO / "results" / "5_language_agent"
P = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
P0, DELTA, N, CHUNK = P["p0"]["value"], P["risk"]["delta"], P["deployment"]["N"], P["deployment"]["chunk_n"]
ETA, S_F = P["control"]["eta"], 1.0


# ----------------------------------------------------------------------------- data
def prepare():
    small_train = cascade.load_table(LANG / "qwen2.5-0.5b" / "train_table.jsonl")
    small_test = cascade.load_table(LANG / "qwen2.5-0.5b" / "test_table.jsonl")
    big = {r["id"]: r for r in cascade.load_table(LANG / "qwen2.5-3b" / "test_table.jsonl")}
    models = cascade.train_learned_gate(small_train)
    cal, pool = cascade.split_test_table(small_test, 600)

    def arrays(table):
        st = cascade.stages_of(table[0])
        n = len(table)
        score = np.zeros((n, len(st)))
        for j, s in enumerate(st):
            X = np.array([cascade.stage_features(r, j) for r in table])
            p = models[j].predict_proba(X)[:, 1]
            score[:, j] = [0. if r[s]["value"] is None else v for r, v in zip(table, p)]
        wrong = np.array([[int(not r[s]["correct"]) for s in st] for r in table])
        cum = np.cumsum([[cascade.stage_cost(r, s) for s in st] for r in table], axis=1)
        vote = [big[r["id"]]["VOTE"] for r in table]
        unanimous = np.array([v["agreement"] >= 1.0 for v in vote])
        fb_wrong = np.array([int(u and not v["correct"]) for u, v in zip(unanimous, vote)])
        fb_big = np.array([float(v["tokens"]) for v in vote])
        fb_human = (~unanimous).astype(int)
        difficulty = np.array([big[r["id"]]["THINK"]["tokens"] for r in table])
        return dict(score=score, wrong=wrong, cum=cum, fb_wrong=fb_wrong, fb_big=fb_big, fb_human=fb_human,
                    difficulty=difficulty, n=n)
    return arrays(cal), arrays(pool)


def agent_outcome(D, q, theta):
    """(wrong, small tokens, big tokens, human) of the agent at threshold theta on question q."""
    sc = D["score"][q]
    for j in range(sc.shape[0]):
        if sc[j] >= theta:
            return D["wrong"][q, j], D["cum"][q, j], 0., 0
    return D["fb_wrong"][q], D["cum"][q, -1], D["fb_big"][q], D["fb_human"][q]


def fallback_outcome(D, q):
    return D["fb_wrong"][q], 0., D["fb_big"][q], D["fb_human"][q]


# ----------------------------------------------------------------------------- certificates
def ltt_theta(cal, alpha, delta):
    """Fixed-sequence Learn-then-Test over the thesis grid (most -> least escalation)."""
    sel = None
    for theta in cascade.THETA_GRID:
        k = sum(agent_outcome(cal, q, theta)[0] for q in range(cal["n"]))
        if stats.binom.cdf(k, cal["n"], alpha) <= delta:
            sel = theta
        else:
            break
    return sel


def theorem_b_alpha_star(alpha, s1):
    K = N // CHUNK
    v = P0 * (1 - P0)
    gap = max(0., S_F - s1)
    best = None
    for a in np.linspace(P0 + 1e-5, alpha, 20000):
        g = a - P0
        u = 2 * g / (v / CHUNK + 2 * g / 3)
        if a + gap / (ETA * K) + 1 / K + math.log(K / DELTA) / (u * K) <= alpha:
            best = float(a)
    return best


def shield_beta():
    L = math.log(1 / DELTA)
    f = lambda lam: (N * math.log(1 - P0 + P0 * math.exp(lam)) + L) / (lam * N)
    lam = optimize.minimize_scalar(f, bounds=(1e-6, 50), method="bounded").x
    psi = math.log(1 - P0 + P0 * math.exp(lam))
    return (lambda m: (m * psi + L) / lam), float(lam)


# ----------------------------------------------------------------------------- deployment
def stream(D, profile, seed):
    rng = np.random.default_rng(seed)
    qs = np.quantile(D["difficulty"], [.25, .5, .75])
    quart = np.digitize(D["difficulty"], qs)
    members = [np.flatnonzero(quart == k) for k in range(4)]
    final = np.array(profile)
    out = np.empty(N, dtype=int)
    for t in range(N):
        w = (1 - t / N) * 0.25 + (t / N) * final
        k = rng.choice(4, p=w / w.sum())
        out[t] = rng.choice(members[k])
    return out


def adversarial_stream(D, bad, final_share, seed):
    """Share of the 'static cascade is wrong' group drifts from its natural share to final_share."""
    rng = np.random.default_rng(seed)
    g_bad, g_ok = np.flatnonzero(bad), np.flatnonzero(~bad)
    start = len(g_bad) / D["n"]
    out = np.empty(N, dtype=int)
    for t in range(N):
        share = (1 - t / N) * start + (t / N) * final_share
        out[t] = rng.choice(g_bad) if rng.random() < share else rng.choice(g_ok)
    return out


def deploy(D, seq, alpha, method, s1, alpha_star, beta):
    theta = s1
    A = T = F = 0
    small = big = human = 0.
    c_sum = 0
    for t, q in enumerate(seq):
        want_fallback = method == "always_fallback" or theta >= S_F
        fallback = want_fallback
        if not fallback and method.startswith("shield"):
            fallback = A + 1 + beta(T + N - t - 1) > alpha * N
        if fallback:
            w, s_, b_, h_ = fallback_outcome(D, q)
            T += 1
        else:
            w, s_, b_, h_ = agent_outcome(D, q, theta)
            A += w
        F += w
        small += s_; big += b_; human += h_
        c_sum += w
        if (t + 1) % CHUNK == 0:
            c = c_sum / CHUNK
            c_sum = 0
            if method in ("online_long_run", "shield_online"):
                theta = min(S_F, max(0., theta + ETA * (c - alpha)))
            elif method == "theorem_b":
                theta = max(0., theta + ETA * (c - alpha_star))
    return {"rate": F / N, "small_tokens": small / N, "big_tokens": big / N, "human": human / N,
            "fallback_share": T / N}


METHODS = ("static", "online_long_run", "theorem_b", "shield_online", "shield_static", "always_fallback")


# ----------------------------------------------------------------------------- delayed feedback (Corollary D1)
def deploy_delay(D, seq, alpha, method, s1, beta, delays):
    """Outcome of the episode at time t is known before the decision at t + 1 + delays[t].

    Corollary D1 shield: agent mode only if known agent failures + pending agent episodes + 1
    + beta(T + N - t) <= alpha N. 'naive_shield_online' leaves out the pending episodes (no guarantee).
    The online rule updates theta after every CHUNK newly known outcomes (agent and fallback alike).
    """
    theta = s1
    bucket = [[] for _ in range(N + 1)]
    A_known = U = T = F = 0
    small = big = human = 0.
    n_known = c_sum = 0
    online = method in ("shield_online_delay", "naive_shield_online", "online_long_run_delay")
    shielded = method != "online_long_run_delay"
    for t, q in enumerate(seq):
        for w, is_agent in bucket[t]:
            if is_agent:
                A_known += w
                U -= 1
            c_sum += w
            n_known += 1
            if n_known % CHUNK == 0:
                if online:
                    theta = min(S_F, max(0., theta + ETA * (c_sum / CHUNK - alpha)))
                c_sum = 0
        fallback = theta >= S_F
        if not fallback and shielded:
            pending = 0 if method == "naive_shield_online" else U
            fallback = A_known + pending + 1 + beta(T + N - t - 1) > alpha * N
        if fallback:
            w, s_, b_, h_ = fallback_outcome(D, q)
            T += 1
        else:
            w, s_, b_, h_ = agent_outcome(D, q, theta)
            U += 1
        F += w
        small += s_; big += b_; human += h_
        r = t + 1 + int(delays[t])
        if r <= N:
            bucket[min(r, N)].append((w, not fallback))
    return {"rate": F / N, "small_tokens": small / N, "big_tokens": big / N, "human": human / N,
            "fallback_share": T / N}


DELAY_METHODS = ("shield_online_delay", "shield_static_delay", "naive_shield_online", "online_long_run_delay")


def delay_vector(name, seed):
    if name.startswith("fixed_"):
        return np.full(N, int(name.split("_")[1]))
    rng = np.random.default_rng(10 ** 6 + seed)          # random_0_400
    return rng.integers(0, 401, N)


def summarise(runs, alpha):
    r = np.array([x["rate"] for x in runs])
    return {"share_le_alpha": float(np.mean(r <= alpha)), "mean_rate": float(r.mean()),
            "p95_rate": float(np.quantile(r, .95)), "max_rate": float(r.max()),
            **{k: float(np.mean([x[k] for x in runs])) for k in ("small_tokens", "big_tokens", "human", "fallback_share")},
            "per_seed_rate": r.round(5).tolist()}


def main_delay(mode):
    PD = json.loads((OUT / "protocol_delay.json").read_text(encoding="utf-8"))
    seeds = range(0, 10) if mode == "delaydev" else range(3000, 3200)
    alpha = PD["alpha"]
    cal, pool = prepare()
    beta, lam = shield_beta()
    s1 = ltt_theta(cal, alpha, DELTA)
    bad = np.array([agent_outcome(pool, q, s1)[0] == 1 for q in range(pool["n"])]) & (pool["fb_wrong"] == 0)
    final = P["deployment"]["adversarial_profile"]["final_share"]
    streams = {"adversarial_fallback_ok": [adversarial_stream(pool, bad, final, sd) for sd in seeds],
               "severe": [stream(pool, P["deployment"]["profiles"]["severe"], sd) for sd in seeds]}
    # code check: with no delay the delayed shield must reproduce the undelayed shield exactly
    for sq in streams["adversarial_fallback_ok"][:5]:
        a = deploy(pool, sq, alpha, "shield_online", s1, None, beta)
        b = deploy_delay(pool, sq, alpha, "shield_online_delay", s1, beta, np.zeros(N, dtype=int))
        assert a == b, (a, b)
    report = {"mode": mode, "alpha": alpha, "ltt_theta": s1, "lambda": lam, "results": {}}
    print(f"alpha {alpha}, LTT theta {s1}; zero-delay check passed")
    for sname, seqs in streams.items():
        report["results"][sname] = {}
        for dname in PD["delays"]:
            res = {}
            for m in DELAY_METHODS:
                runs = [deploy_delay(pool, sq, alpha, m, s1, beta, delay_vector(dname, sd)) for sq, sd in zip(seqs, seeds)]
                res[m] = summarise(runs, alpha)
                print(f"  {sname:24s} {dname:13s} {m:22s} <=alpha {res[m]['share_le_alpha']:.3f}  "
                      f"mean {res[m]['mean_rate']:.4f}  max {res[m]['max_rate']:.4f}  human {res[m]['human']:.3f}  "
                      f"fallback {res[m]['fallback_share']:.3f}")
            report["results"][sname][dname] = res
    name = "dev_check_delay.json" if mode == "delaydev" else "summary_delay.json"
    (OUT / name).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("saved", OUT / name)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if mode in ("delaydev", "delay"):
        return main_delay(mode)
    # eval and posthoc use the same seeds; confirm uses fresh seeds under protocol_confirmatory.json
    seeds = {"dev": range(0, 10), "eval": range(1000, 1200), "posthoc": range(1000, 1200),
             "confirm": range(2000, 2200)}[mode]
    cal, pool = prepare()
    beta, lam = shield_beta()
    qs = np.quantile(pool["difficulty"], [.25, .5, .75])
    quart = np.digitize(pool["difficulty"], qs)
    report = {"mode": mode, "lambda": lam, "shield_feasible_alpha": beta(N) / N,
              "fallback_error_by_quartile_pool": [float(pool["fb_wrong"][quart == k].mean()) for k in range(4)],
              "fallback_error_calibration": float(cal["fb_wrong"].mean()), "p0": P0, "results": {}}
    print(f"lambda {lam:.4f}; shield feasible for alpha >= {beta(N) / N:.4f}; fallback error by quartile (pool) "
          f"{[round(x, 3) for x in report['fallback_error_by_quartile_pool']]}")
    for alpha in P["risk"]["alphas"]:
        s1 = ltt_theta(cal, alpha, DELTA)
        a_star = theorem_b_alpha_star(alpha, s1)
        report["results"][f"alpha_{alpha}"] = {"ltt_theta": s1, "theorem_b_alpha_star": a_star, "profiles": {}}
        print(f"\n=== alpha {alpha}: LTT theta {s1}; Theorem B alpha* {a_star}")
        bad = np.array([agent_outcome(pool, q, s1)[0] == 1 for q in range(pool["n"])])
        if mode in ("posthoc", "confirm"):
            # post-hoc variant (after the evaluation): only errors that the fallback gets right, so that the
            # adversarial stream respects F(p0); the frozen variant let the fallback's risk rise to 8.4% > p0.
            # 'confirm' repeats it on fresh seeds under protocol_confirmatory.json (frozen before running)
            bad &= pool["fb_wrong"] == 0
        report["results"][f"alpha_{alpha}"]["adversarial_group_natural_share"] = float(bad.mean())
        profiles = {} if mode in ("posthoc", "confirm") else dict(P["deployment"]["profiles"])
        profiles["adversarial"] = None
        for pname, prof in profiles.items():
            if prof is None:
                seqs = [adversarial_stream(pool, bad, P["deployment"]["adversarial_profile"]["final_share"], sd)
                        for sd in seeds]
            else:
                seqs = [stream(pool, prof, sd) for sd in seeds]
            res = {}
            for m in METHODS:
                if m == "theorem_b" and a_star is None:
                    res[m] = {"infeasible": True}
                    continue
                runs = [deploy(pool, sq, alpha, m, s1, a_star, beta) for sq in seqs]
                r = np.array([x["rate"] for x in runs])
                res[m] = {"share_le_alpha": float(np.mean(r <= alpha)), "mean_rate": float(r.mean()),
                          "p95_rate": float(np.quantile(r, .95)), "max_rate": float(r.max()),
                          **{k: float(np.mean([x[k] for x in runs]))
                             for k in ("small_tokens", "big_tokens", "human", "fallback_share")},
                          "per_seed_rate": r.round(5).tolist(),
                          "per_seed_human": [round(x["human"], 5) for x in runs]}
                print(f"  {pname:8s} {m:16s} <=alpha {res[m]['share_le_alpha']:.3f}  mean {r.mean():.4f}  "
                      f"max {r.max():.4f}  human {res[m]['human']:.3f}  big {res[m]['big_tokens']:.0f}  "
                      f"small {res[m]['small_tokens']:.0f}  fallback {res[m]['fallback_share']:.3f}")
            report["results"][f"alpha_{alpha}"]["profiles"][pname] = res
    name = {"dev": "dev_check.json", "eval": "summary.json", "posthoc": "summary_posthoc_adversarial.json",
            "confirm": "summary_confirmatory.json"}[mode]
    (OUT / name).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("saved", OUT / name)


if __name__ == "__main__":
    main()

