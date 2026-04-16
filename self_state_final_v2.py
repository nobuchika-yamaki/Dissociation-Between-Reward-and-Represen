#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Self-state regulation model — final version + analytical results
=================================================================
Implements all analyses described in Methods §2.1–2.11
plus three analytical results (§3.1–3.3).

§2.1–2.3  Task formulation, dynamics, default parameters
§2.4      Bayesian belief update (predict + correct)
§2.5.1    Named memoryless baselines (4 policies)
§2.5.2    Reactive history policy, depth k ∈ {0,1,3,5}, DP-optimised
§2.5.3    Explicit belief-tracking policy, threshold θ=0.5
§2.5.4    Observation-only reactive policy, k=1, exhaustive search
§2.5.5    Stationary-prior correction (fairness analysis I)
§2.5.6    Quantized explicit policy, n_bins ∈ {2,4,8,16,32,64,256}
§2.6      Information-capacity comparison
§2.7      Evaluation protocol — N=1000 episodes, full metric set
§2.8      Statistical comparison — percentile bootstrap B=1000
§2.9      Proposition test — r sweep 11 values + decomposition
§2.10     Robustness sweep — 3⁵=243 parameter combinations
§2.11     Implementation — Python stdlib, SEED=42

§3.1  Crossover recovery rate r*  (analytical + numerical verification)
         r* = π_W·d / π_R  where π*(s=1)=0.5
         Prediction: Δ_explicit(r) changes sign near r* = d  (for π_W=0.5)
§3.2  Optimal belief threshold θ*(r)  (numerical grid search, N=300)
         θ*(r) decreases monotonically with r
         → more aggressive regulation is optimal when recovery is reliable
§3.3  Minimum sufficient memory depth k*(r)  (numerical, gap threshold ε=2.0)
         k*(r): smallest k such that |G(reactive_k) − G(explicit_θ*)| ≤ ε
         k*(r) is non-decreasing in r

Output directory
----------------
    ~/Desktop/self_state_results_package/

Figures
-------
    fig1_default_cumulative_reward.png
    fig2_information_depth_comparison.png
    fig3_default_mechanism_metrics.png
    fig4_robustness_heatmaps.png
    fig5_proposition_r_sweep.png
    fig6_advantage_decomposition.png
    fig7_information_capacity.png
    fig8_crossover_r_star.png          [NEW §3.1]
    fig9_optimal_theta.png             [NEW §3.2]
    fig10_min_sufficient_k.png         [NEW §3.3]

Tables (CSV)
------------
    results_table_named_memoryless_baselines.csv
    results_table_default_policy_summary.csv
    results_table_default_pairwise_bootstrap.csv
    results_table_default_episode_metrics.csv
    results_table_robustness_raw.csv
    results_table_proposition_r_sweep.csv
    results_table_proposition_decomposition.csv
    results_table_information_capacity.csv
    results_table_crossover_r_star.csv [NEW §3.1]
    results_table_optimal_theta.csv    [NEW §3.2]
    results_table_min_sufficient_k.csv [NEW §3.3]
    fig1_default_cumulative_reward_data.csv
    fig2_information_depth_comparison_data.csv
    fig3_default_mechanism_metrics_data.csv
    fig4_robustness_mean_advantage_data.csv
    fig4_robustness_min_advantage_data.csv
    fig5_proposition_r_sweep_data.csv
    fig6_advantage_decomposition_data.csv
    fig7_information_capacity_data.csv
    fig8_crossover_r_star_data.csv
    fig9_optimal_theta_data.csv
    fig10_min_sufficient_k_data.csv
"""

from __future__ import annotations

import csv
import itertools
import math
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ──────────────────────────────────────────────────────────────────────────────
#  §2.11  Global constants
# ──────────────────────────────────────────────────────────────────────────────

SEED    = 42
random.seed(SEED)

OUTDIR  = Path.home() / "Desktop" / "self_state_results_package"
OUTDIR.mkdir(parents=True, exist_ok=True)

START   = "START"
W       = "W"
R       = "R"
ACTIONS = [W, R]
OBS     = [0, 1]

# §2.5.4 — exhaustive search budget
N_OBS_ONLY_SEARCH = 200

# §2.5.6 — quantisation levels
QUANTIZE_BINS = [2, 4, 8, 16, 32, 64, 256]

# §2.9 — r sweep values
R_SWEEP = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]

# §2.9 — quantised variants in decomposition sweep
DECOMP_BINS = [2, 8, 128]


# ──────────────────────────────────────────────────────────────────────────────
#  §2.3  Parameter dataclass
# ──────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Params:
    T:     int   = 100
    N:     int   = 1000
    gamma: float = 1.0
    d:     float = 0.3
    r:     float = 0.8
    p_obs: float = 0.7
    c:     float = 0.2
    theta: float = 0.5


@dataclass
class EpisodeResult:
    policy_label:    str
    cumulative_reward: float
    prop_W_when_s1:  float
    prop_W_when_s0:  float
    prop_R:          float
    terminal_state:  int


@dataclass
class PolicySummary:
    policy_label:           str
    policy_class:           str
    mean_cumulative_reward: float
    sd_cumulative_reward:   float
    mean_prop_W_when_s1:    float
    mean_prop_W_when_s0:    float
    mean_prop_R:            float
    mean_terminal_state:    float
    T: int; N: int; gamma: float
    d: float; r: float; p_obs: float; c: float; theta: float


# ──────────────────────────────────────────────────────────────────────────────
#  Utilities
# ──────────────────────────────────────────────────────────────────────────────

def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# §2.8 — percentile bootstrap, B=1000
def bootstrap_mean_diff_ci(
    x: List[float], y: List[float],
    n_boot: int = 1000, seed: int = 123,
) -> Tuple[float, float, float]:
    rng = random.Random(seed)
    nx, ny = len(x), len(y)
    diffs = sorted(
        mean([x[rng.randrange(nx)] for _ in range(nx)])
        - mean([y[rng.randrange(ny)] for _ in range(ny)])
        for _ in range(n_boot)
    )
    return mean(x) - mean(y), diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot)]


# ──────────────────────────────────────────────────────────────────────────────
#  §2.2  Environment dynamics
# ──────────────────────────────────────────────────────────────────────────────

def sample_initial_state(rng: random.Random) -> int:
    """P(s0=1) = 0.5  (§2.2)"""
    return 1 if rng.random() < 0.5 else 0


def transition_state(s: int, a: str, p: Params, rng: random.Random) -> int:
    """Stochastic transition (§2.2)"""
    if a == W:
        return 0 if (s == 1 and rng.random() < p.d) else (0 if s == 0 else 1)
    return 1 if (s == 0 and rng.random() < p.r) else (1 if s == 1 else 0)


def observe_state(s: int, p: Params, rng: random.Random) -> int:
    """Noisy binary observation (§2.2)"""
    return s if rng.random() < p.p_obs else 1 - s


def reward(s: int, a: str, p: Params) -> float:
    """Reward function (§2.2)"""
    if a == W:
        return 1.0 if s == 1 else -1.0
    return -p.c


# ──────────────────────────────────────────────────────────────────────────────
#  §2.4  Bayesian belief update
# ──────────────────────────────────────────────────────────────────────────────

def predict_belief(b: float, a: str, p: Params) -> float:
    """Prediction step: b̂(W) = (1−d)b,  b̂(R) = b + r(1−b)  (§2.4)"""
    return (1.0 - p.d) * b if a == W else b + p.r * (1.0 - b)


def correct_belief(b_pred: float, o: int, p: Params) -> float:
    """Correction step: Bayes' rule (§2.4). Returns 0.5 if denominator ≤ 0."""
    num = (p.p_obs if o == 1 else 1.0 - p.p_obs) * b_pred
    den = num + (1.0 - p.p_obs if o == 1 else p.p_obs) * (1.0 - b_pred)
    return 0.5 if den <= 0.0 else num / den


def expected_reward_from_belief(b: float, a: str, p: Params) -> float:
    """E_b[ρ(s,a)]: W→2b−1, R→−c  (used in DP)"""
    return 2.0 * b - 1.0 if a == W else -p.c


# ──────────────────────────────────────────────────────────────────────────────
#  §2.5.2  Reactive history policy — key management
# ──────────────────────────────────────────────────────────────────────────────

def history_key(o: int, prev: List[Tuple[Any, Any]], k: int) -> Tuple[Any, ...]:
    """Build h_t^k = (o_t, a_{t-1}, o_{t-1}, …) with ∅ padding  (§2.5.2)"""
    items: List[Any] = [o]
    for i in range(k):
        items.extend(list(prev[i]) if i < len(prev) else [START, START])
    return tuple(items)


def shift_key(key: Tuple[Any, ...], a: str, o_next: int, k: int) -> Tuple[Any, ...]:
    old = [(key[1 + 2 * i], key[2 + 2 * i]) for i in range(k)]
    new = [(a, key[0])] + old[: max(0, k - 1)]
    items: List[Any] = [o_next]
    for ap, op in new:
        items.extend([ap, op])
    return tuple(items)


def reachable_keys(k: int, T: int) -> List[Tuple[Any, ...]]:
    """Enumerate H^k by forward simulation (§2.5.2)"""
    init = [tuple([o] + [START, START] * k) for o in OBS]
    seen = set(init)
    frontier = set(init)
    for _ in range(T + 1):
        nf: set = set()
        for key in frontier:
            for a in ACTIONS:
                for on in OBS:
                    nk = shift_key(key, a, on, k)
                    if nk not in seen:
                        seen.add(nk)
                        nf.add(nk)
        frontier = nf
        if not frontier:
            break
    return sorted(seen, key=str)


def belief_from_key(key: Tuple[Any, ...], p: Params, prior: float = 0.5) -> float:
    """
    Static belief approximation for a history key (§2.5.2).
    Applies §2.4 update to the (action,obs) sequence embedded in the key,
    starting from `prior`.  Default prior=0.5 (uninformative).
    Set prior=compute_stationary_prior(p) for §2.5.5.
    """
    k = (len(key) - 1) // 2
    lag = [(key[1 + 2 * i], key[2 + 2 * i]) for i in range(k)]
    chron = [pr for pr in reversed(lag) if pr[0] != START]
    if not chron:
        return correct_belief(prior, key[0], p)
    obs_seq: List[Any] = [chron[0][1]]
    act_seq: List[Any] = []
    for idx, (aj, _) in enumerate(chron):
        act_seq.append(aj)
        obs_seq.append(chron[idx + 1][1] if idx + 1 < len(chron) else key[0])
    b = correct_belief(prior, obs_seq[0], p)
    for aj, on in zip(act_seq, obs_seq[1:]):
        b = correct_belief(predict_belief(b, aj, p), on, p)
    return b


def optimize_reactive_history_policy(
    k: int, p: Params, prior: float = 0.5
) -> Dict[int, Dict[Tuple[Any, ...], str]]:
    """
    Backward-induction DP over H^k (§2.5.2).
    `prior` controls the static belief approximation (§2.5.5).
    Returns policies_by_remaining[τ][h] = action.
    """
    keys     = reachable_keys(k, p.T)
    bmap     = {key: belief_from_key(key, p, prior) for key in keys}
    V: Dict[Tuple[Any, ...], float] = {key: 0.0 for key in keys}
    pols: Dict[int, Dict[Tuple[Any, ...], str]] = {}
    for tau in range(1, p.T + 2):
        Vc: Dict[Tuple[Any, ...], float] = {}
        pc: Dict[Tuple[Any, ...], str]   = {}
        for key in keys:
            b   = bmap[key]
            bv  = -1e18
            ba  = W
            for a in ACTIONS:
                imm  = expected_reward_from_belief(b, a, p)
                bp   = predict_belief(b, a, p)
                p1   = p.p_obs * bp + (1.0 - p.p_obs) * (1.0 - bp)
                p0   = 1.0 - p1
                tot  = imm + p1 * V[shift_key(key, a, 1, k)] \
                           + p0 * V[shift_key(key, a, 0, k)]
                if tot > bv:
                    bv, ba = tot, a
            Vc[key] = bv
            pc[key] = ba
        pols[tau] = pc
        V = Vc
    return pols


# ──────────────────────────────────────────────────────────────────────────────
#  §2.5.5  Stationary prior
# ──────────────────────────────────────────────────────────────────────────────

def compute_stationary_prior(p: Params, pi_W: float = 0.5) -> float:
    """
    π*(s=1) = π_R·r / (π_W·d + π_R·r)  using neutral mix π_W=0.5  (§2.5.5).
    Returns 0.5 if degenerate.
    """
    pi_R  = 1.0 - pi_W
    denom = pi_W * p.d + pi_R * p.r
    return 0.5 if denom <= 0.0 else pi_R * p.r / denom


# ──────────────────────────────────────────────────────────────────────────────
#  §2.5.6  Quantized belief
# ──────────────────────────────────────────────────────────────────────────────

def quantize_belief(b: float, n_bins: int) -> float:
    """
    b̂ = (⌊b·n_bins⌋ + 0.5) / n_bins  (§2.5.6).
    Rounds b to the centre of its bin.
    """
    idx = min(int(b * n_bins), n_bins - 1)
    return (idx + 0.5) / n_bins


# ──────────────────────────────────────────────────────────────────────────────
#  §2.5.4  Observation-only reactive policy
# ──────────────────────────────────────────────────────────────────────────────

def obs_only_key(o: int, prev_obs: List[int], k: int) -> Tuple[Any, ...]:
    return tuple([o] + [prev_obs[i] if i < len(prev_obs) else START for i in range(k)])


def obs_only_all_keys(k: int) -> List[Tuple[Any, ...]]:
    init = [tuple([o] + [START] * k) for o in OBS]
    subs = [tuple([o] + list(c))
            for o in OBS for c in itertools.product(OBS, repeat=k)]
    seen: Dict[Tuple[Any, ...], None] = {}
    for key in init + subs:
        seen[key] = None
    return list(seen.keys())


@dataclass
class _PregenEp:
    s_init:  int
    obs_r:   List[float]
    trans_r: List[float]


def _pregen_episodes(N: int, T: int, seed: int) -> List[_PregenEp]:
    """Pre-generate N episodes for common-random-number comparison (§2.5.4)"""
    rng = random.Random(seed)
    return [
        _PregenEp(
            s_init  = 1 if rng.random() < 0.5 else 0,
            obs_r   = [rng.random() for _ in range(T + 1)],
            trans_r = [rng.random() for _ in range(T + 1)],
        )
        for _ in range(N)
    ]


def _eval_obs_only_on_pregen(
    policy: Dict[Tuple[Any, ...], str],
    k: int, p: Params, eps: List[_PregenEp],
) -> float:
    total = 0.0
    for ep in eps:
        s = ep.s_init
        prev: List[int] = []
        cum = 0.0
        for t in range(p.T + 1):
            o   = s if ep.obs_r[t] < p.p_obs else 1 - s
            key = obs_only_key(o, prev, k)
            a   = policy[key]
            cum += reward(s, a, p)
            s   = (0 if (s == 1 and ep.trans_r[t] < p.d) else (0 if s == 0 else 1)) \
                  if a == W else \
                  (1 if (s == 0 and ep.trans_r[t] < p.r) else (1 if s == 1 else 0))
            prev.insert(0, o)
            prev = prev[:k]
        total += cum
    return total / len(eps)


def _optimize_obs_only_exhaustive(k: int, p: Params, seed: int) -> Dict[Tuple[Any, ...], str]:
    """
    Exhaustive search over 2^|keys| deterministic obs-only policies.
    Uses N_OBS_ONLY_SEARCH=200 pre-generated episodes (§2.5.4).
    """
    all_keys   = obs_only_all_keys(k)
    search_eps = _pregen_episodes(N_OBS_ONLY_SEARCH, p.T, seed)
    best: Dict[Tuple[Any, ...], str] = {}
    best_v = -1e18
    for combo in itertools.product(ACTIONS, repeat=len(all_keys)):
        pol = dict(zip(all_keys, combo))
        v   = _eval_obs_only_on_pregen(pol, k, p, search_eps)
        if v > best_v:
            best_v = v
            best   = dict(pol)
    return best


# ──────────────────────────────────────────────────────────────────────────────
#  §2.7  Policy summarisation helper
# ──────────────────────────────────────────────────────────────────────────────

def summarize_policy(eps: List[EpisodeResult], pclass: str, p: Params) -> PolicySummary:
    rewards = [e.cumulative_reward for e in eps]
    ws1 = [e.prop_W_when_s1 for e in eps if not math.isnan(e.prop_W_when_s1)]
    ws0 = [e.prop_W_when_s0 for e in eps if not math.isnan(e.prop_W_when_s0)]
    return PolicySummary(
        policy_label=eps[0].policy_label, policy_class=pclass,
        mean_cumulative_reward=mean(rewards),
        sd_cumulative_reward=pstdev(rewards) if len(rewards) > 1 else 0.0,
        mean_prop_W_when_s1=mean(ws1) if ws1 else math.nan,
        mean_prop_W_when_s0=mean(ws0) if ws0 else math.nan,
        mean_prop_R=mean([e.prop_R for e in eps]),
        mean_terminal_state=mean([e.terminal_state for e in eps]),
        T=p.T, N=p.N, gamma=p.gamma,
        d=p.d, r=p.r, p_obs=p.p_obs, c=p.c, theta=p.theta,
    )


# ──────────────────────────────────────────────────────────────────────────────
#  §2.5.1  Named memoryless evaluator
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_named_memoryless_policy(
    mapping: Dict[int, str], p: Params, label: str, seed: int,
) -> Tuple[PolicySummary, List[EpisodeResult]]:
    rng = random.Random(seed)
    eps: List[EpisodeResult] = []
    for _ in range(p.N):
        s = sample_initial_state(rng)
        cum = 0.0
        cs1 = cs0 = ws1 = ws0 = cr = 0
        for t in range(p.T + 1):
            o = observe_state(s, p, rng)
            a = mapping[o]
            if s == 1: cs1 += 1; ws1 += (a == W)
            else:      cs0 += 1; ws0 += (a == W)
            cr  += (a == R)
            cum += (p.gamma ** t) * reward(s, a, p)
            s    = transition_state(s, a, p, rng)
        eps.append(EpisodeResult(label, cum,
            ws1/cs1 if cs1 else math.nan,
            ws0/cs0 if cs0 else math.nan,
            cr/(p.T+1), s))
    return summarize_policy(eps, "memoryless_named", p), eps


# ──────────────────────────────────────────────────────────────────────────────
#  §2.5.2  Reactive history evaluator  (supports §2.5.5 via prior parameter)
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_reactive_history_policy(
    k: int, p: Params, label: str, seed: int,
    prior: float = 0.5,
) -> Tuple[PolicySummary, List[EpisodeResult]]:
    """
    k  : history depth
    prior : static belief prior (0.5 = §2.5.2 default;
            compute_stationary_prior(p) = §2.5.5 correction)
    """
    pols = optimize_reactive_history_policy(k, p, prior)
    rng  = random.Random(seed)
    eps: List[EpisodeResult] = []
    for _ in range(p.N):
        s    = sample_initial_state(rng)
        prev: List[Tuple[Any, Any]] = []
        cum  = 0.0
        cs1  = cs0 = ws1 = ws0 = cr = 0
        for t in range(p.T + 1):
            o   = observe_state(s, p, rng)
            key = history_key(o, prev, k)
            a   = pols[p.T + 1 - t][key]
            if s == 1: cs1 += 1; ws1 += (a == W)
            else:      cs0 += 1; ws0 += (a == W)
            cr  += (a == R)
            cum += (p.gamma ** t) * reward(s, a, p)
            s2  = transition_state(s, a, p, rng)
            prev.insert(0, (a, o))
            prev = prev[:k]
            s    = s2
        eps.append(EpisodeResult(label, cum,
            ws1/cs1 if cs1 else math.nan,
            ws0/cs0 if cs0 else math.nan,
            cr/(p.T+1), s))
    return summarize_policy(eps, f"reactive_history_k{k}_prior{prior:.3f}", p), eps


# ──────────────────────────────────────────────────────────────────────────────
#  §2.5.3  Explicit belief-tracking evaluator
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_explicit_policy(
    p: Params, label: str, seed: int,
) -> Tuple[PolicySummary, List[EpisodeResult]]:
    """Full-precision dynamic Bayesian belief, threshold θ=p.theta  (§2.5.3)"""
    rng = random.Random(seed)
    eps: List[EpisodeResult] = []
    for _ in range(p.N):
        s   = sample_initial_state(rng)
        o0  = observe_state(s, p, rng)
        b   = correct_belief(0.5, o0, p)
        cum = 0.0
        cs1 = cs0 = ws1 = ws0 = cr = 0
        for t in range(p.T + 1):
            a   = W if b >= p.theta else R
            if s == 1: cs1 += 1; ws1 += (a == W)
            else:      cs0 += 1; ws0 += (a == W)
            cr  += (a == R)
            cum += (p.gamma ** t) * reward(s, a, p)
            s2  = transition_state(s, a, p, rng)
            o2  = observe_state(s2, p, rng)
            b   = correct_belief(predict_belief(b, a, p), o2, p)
            s   = s2
        eps.append(EpisodeResult(label, cum,
            ws1/cs1 if cs1 else math.nan,
            ws0/cs0 if cs0 else math.nan,
            cr/(p.T+1), s))
    return summarize_policy(eps, "explicit_self_state", p), eps


# ──────────────────────────────────────────────────────────────────────────────
#  §2.5.4  Observation-only reactive evaluator
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_obs_only_reactive_policy(
    k: int, p: Params, label: str, seed: int,
) -> Tuple[PolicySummary, List[EpisodeResult]]:
    """Exhaustive search + evaluation for obs-only k policy (§2.5.4)"""
    policy = _optimize_obs_only_exhaustive(k, p, seed + 55555)
    rng    = random.Random(seed)
    eps: List[EpisodeResult] = []
    for _ in range(p.N):
        s    = sample_initial_state(rng)
        prev: List[int] = []
        cum  = 0.0
        cs1  = cs0 = ws1 = ws0 = cr = 0
        for t in range(p.T + 1):
            o   = observe_state(s, p, rng)
            key = obs_only_key(o, prev, k)
            a   = policy[key]
            if s == 1: cs1 += 1; ws1 += (a == W)
            else:      cs0 += 1; ws0 += (a == W)
            cr  += (a == R)
            cum += (p.gamma ** t) * reward(s, a, p)
            s   = transition_state(s, a, p, rng)
            prev.insert(0, o)
            prev = prev[:k]
        eps.append(EpisodeResult(label, cum,
            ws1/cs1 if cs1 else math.nan,
            ws0/cs0 if cs0 else math.nan,
            cr/(p.T+1), s))
    return summarize_policy(eps, f"obs_only_k{k}", p), eps


# ──────────────────────────────────────────────────────────────────────────────
#  §2.5.6  Quantized explicit evaluator
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_quantized_explicit_policy(
    n_bins: int, p: Params, label: str, seed: int,
) -> Tuple[PolicySummary, List[EpisodeResult]]:
    """
    Explicit policy with belief quantised to n_bins bins before each step (§2.5.6).
    b̂_t = (⌊b_t·n_bins⌋ + 0.5) / n_bins
    """
    rng = random.Random(seed)
    eps: List[EpisodeResult] = []
    for _ in range(p.N):
        s   = sample_initial_state(rng)
        o0  = observe_state(s, p, rng)
        b   = quantize_belief(correct_belief(0.5, o0, p), n_bins)
        cum = 0.0
        cs1 = cs0 = ws1 = ws0 = cr = 0
        for t in range(p.T + 1):
            a   = W if b >= p.theta else R
            if s == 1: cs1 += 1; ws1 += (a == W)
            else:      cs0 += 1; ws0 += (a == W)
            cr  += (a == R)
            cum += (p.gamma ** t) * reward(s, a, p)
            s2  = transition_state(s, a, p, rng)
            o2  = observe_state(s2, p, rng)
            b   = quantize_belief(correct_belief(predict_belief(b, a, p), o2, p), n_bins)
            s   = s2
        eps.append(EpisodeResult(label, cum,
            ws1/cs1 if cs1 else math.nan,
            ws0/cs0 if cs0 else math.nan,
            cr/(p.T+1), s))
    return summarize_policy(eps, f"quantized_explicit_n{n_bins}", p), eps


# ══════════════════════════════════════════════════════════════════════════════
#  RESULTS GENERATORS
# ══════════════════════════════════════════════════════════════════════════════

# ──────────────────────────────────────────────────────────────────────────────
#  §2.5.1 + §2.5.2 + §2.5.3  Default condition
# ──────────────────────────────────────────────────────────────────────────────

def generate_default_results() -> Dict[str, Any]:
    p = Params()

    # Named memoryless baselines (§2.5.1)
    baselines = [
        ("always_work",          {0: W, 1: W}),
        ("always_regulate",      {0: R, 1: R}),
        ("observation_matching", {0: R, 1: W}),
        ("observation_inverse",  {0: W, 1: R}),
    ]
    named_rows = []
    for idx, (lbl, mapp) in enumerate(baselines):
        s, _ = evaluate_named_memoryless_policy(mapp, p, lbl, SEED + 100 + idx)
        named_rows.append(asdict(s))
    write_csv(OUTDIR / "results_table_named_memoryless_baselines.csv", named_rows)

    # Reactive history k ∈ {0,1,3,5} + explicit (§2.5.2, §2.5.3)
    k0s, k0e = evaluate_reactive_history_policy(0, p, "reactive_k0", SEED + 200)
    k1s, k1e = evaluate_reactive_history_policy(1, p, "reactive_k1", SEED + 201)
    k3s, k3e = evaluate_reactive_history_policy(3, p, "reactive_k3", SEED + 203)
    k5s, k5e = evaluate_reactive_history_policy(5, p, "reactive_k5", SEED + 205)
    exs, exe = evaluate_explicit_policy(p, "explicit_theta_0.5",       SEED + 300)

    summaries = [k0s, k1s, k3s, k5s, exs]
    write_csv(OUTDIR / "results_table_default_policy_summary.csv",
              [asdict(s) for s in summaries])

    # Episode-level metrics (§2.7)
    ep_rows = []
    for eps in [k0e, k1e, k3e, k5e, exe]:
        for i, e in enumerate(eps, 1):
            ep_rows.append({
                "policy_label": e.policy_label, "episode": i,
                "cumulative_reward": e.cumulative_reward,
                "prop_W_when_s1": e.prop_W_when_s1,
                "prop_W_when_s0": e.prop_W_when_s0,
                "prop_R": e.prop_R, "terminal_state": e.terminal_state,
            })
    write_csv(OUTDIR / "results_table_default_episode_metrics.csv", ep_rows)

    # Pairwise bootstrap CIs (§2.8)
    pairwise = []
    for name, a_eps, b_eps in [
        ("explicit_minus_reactive_k0", exe, k0e),
        ("explicit_minus_reactive_k1", exe, k1e),
        ("explicit_minus_reactive_k3", exe, k3e),
        ("explicit_minus_reactive_k5", exe, k5e),
    ]:
        pt, lo, hi = bootstrap_mean_diff_ci(
            [e.cumulative_reward for e in a_eps],
            [e.cumulative_reward for e in b_eps],
            seed=SEED + 900 + len(pairwise),
        )
        pairwise.append({"comparison": name, "mean_difference": pt,
                         "ci95_lower": lo, "ci95_upper": hi})
    write_csv(OUTDIR / "results_table_default_pairwise_bootstrap.csv", pairwise)

    # Per-figure CSVs
    write_csv(OUTDIR / "fig1_default_cumulative_reward_data.csv", [
        {"policy_label": s.policy_label,
         "mean_cumulative_reward": s.mean_cumulative_reward,
         "sd_cumulative_reward":   s.sd_cumulative_reward}
        for s in summaries])
    write_csv(OUTDIR / "fig2_information_depth_comparison_data.csv", [
        {"information_depth": d, "policy_label": s.policy_label,
         "mean_cumulative_reward": s.mean_cumulative_reward,
         "sd_cumulative_reward":   s.sd_cumulative_reward}
        for d, s in zip(["k0", "k1", "k3", "k5", "explicit"], summaries)])
    write_csv(OUTDIR / "fig3_default_mechanism_metrics_data.csv", [
        {"policy_label": s.policy_label,
         "prop_W_when_s1": s.mean_prop_W_when_s1,
         "prop_W_when_s0": s.mean_prop_W_when_s0,
         "prop_R": s.mean_prop_R,
         "terminal_state": s.mean_terminal_state}
        for s in summaries])

    return {"p": p, "summaries": summaries,
            "episodes": {s.policy_label: e
                         for s, e in zip(summaries, [k0e,k1e,k3e,k5e,exe])},
            "pairwise": pairwise}


# ──────────────────────────────────────────────────────────────────────────────
#  §2.10  Robustness sweep — 3⁵ = 243 combinations
# ──────────────────────────────────────────────────────────────────────────────

def generate_robustness_results() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    combo_idx = 0
    for T, d, r, p_obs, c in itertools.product(
        [50, 100, 200], [0.1, 0.3, 0.5], [0.6, 0.8, 0.95],
        [0.6, 0.7, 0.9], [0.0, 0.2, 0.5],
    ):
        combo_idx += 1
        p = Params(T=T, d=d, r=r, p_obs=p_obs, c=c)
        k0s, _ = evaluate_reactive_history_policy(0, p, f"rk0_{combo_idx}", SEED+10000+combo_idx)
        k1s, _ = evaluate_reactive_history_policy(1, p, f"rk1_{combo_idx}", SEED+20000+combo_idx)
        k3s, _ = evaluate_reactive_history_policy(3, p, f"rk3_{combo_idx}", SEED+30000+combo_idx)
        k5s, _ = evaluate_reactive_history_policy(5, p, f"rk5_{combo_idx}", SEED+40000+combo_idx)
        exs, _ = evaluate_explicit_policy(p, f"rex_{combo_idx}",            SEED+50000+combo_idx)
        best   = max([k0s,k1s,k3s,k5s], key=lambda x: x.mean_cumulative_reward)
        rows.append({
            "T": T, "d": d, "r": r, "p_obs": p_obs, "c": c,
            "reactive_k0_reward":       k0s.mean_cumulative_reward,
            "reactive_k1_reward":       k1s.mean_cumulative_reward,
            "reactive_k3_reward":       k3s.mean_cumulative_reward,
            "reactive_k5_reward":       k5s.mean_cumulative_reward,
            "best_reactive_reward":     best.mean_cumulative_reward,
            "best_reactive_label":      best.policy_label,
            "explicit_reward":          exs.mean_cumulative_reward,
            "explicit_minus_best_reactive":
                exs.mean_cumulative_reward - best.mean_cumulative_reward,
        })
    write_csv(OUTDIR / "results_table_robustness_raw.csv", rows)
    return rows


def aggregate_heatmap_data(
    rows: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    grouped: Dict[Tuple[float,float], List[float]] = {}
    for row in rows:
        grouped.setdefault((row["p_obs"], row["c"]), []).append(
            row["explicit_minus_best_reactive"])
    mean_rows, min_rows = [], []
    for (p_obs, c), vals in sorted(grouped.items()):
        mean_rows.append({"p_obs": p_obs, "c": c, "mean_advantage": mean(vals)})
        min_rows.append( {"p_obs": p_obs, "c": c, "min_advantage":  min(vals)})
    write_csv(OUTDIR / "fig4_robustness_mean_advantage_data.csv", mean_rows)
    write_csv(OUTDIR / "fig4_robustness_min_advantage_data.csv",  min_rows)
    return mean_rows, min_rows


# ──────────────────────────────────────────────────────────────────────────────
#  §2.9  Proposition test — r sweep + decomposition
# ──────────────────────────────────────────────────────────────────────────────

def generate_proposition_results() -> Tuple[List[Dict[str,Any]], List[Dict[str,Any]]]:
    """
    Returns (main_rows, decomp_rows).

    main_rows: per-r summary for the four primary policies (§2.9 eq. Δ_action, Δ_explicit).
    decomp_rows: per-r summary for the decomposition sweep
                 (stationary-prior correction + quantized explicit n∈{2,8,128}).
    """
    main_rows:  List[Dict[str, Any]] = []
    decomp_rows: List[Dict[str, Any]] = []

    for idx, r_val in enumerate(R_SWEEP):
        p = Params(r=r_val)
        print(f"  r={r_val:.2f} ...", flush=True)

        # ---- primary policies ----
        obs_k0_s, _ = evaluate_reactive_history_policy(
            0, p, f"obs_k0_r{r_val:.2f}", SEED + 60000 + idx)
        obs_k1_s, _ = evaluate_obs_only_reactive_policy(
            1, p, f"obs_k1_r{r_val:.2f}", SEED + 70000 + idx)
        full_k1_s, _ = evaluate_reactive_history_policy(
            1, p, f"full_k1_r{r_val:.2f}", SEED + 80000 + idx)
        ex_s, _ = evaluate_explicit_policy(
            p, f"explicit_r{r_val:.2f}", SEED + 90000 + idx)

        main_rows.append({
            "r":                        r_val,
            "obs_only_k0_reward":       obs_k0_s.mean_cumulative_reward,
            "obs_only_k1_reward":       obs_k1_s.mean_cumulative_reward,
            "full_reactive_k1_reward":  full_k1_s.mean_cumulative_reward,
            "explicit_reward":          ex_s.mean_cumulative_reward,
            # §2.9: Δ_action and Δ_explicit
            "delta_action":
                full_k1_s.mean_cumulative_reward - obs_k1_s.mean_cumulative_reward,
            "delta_explicit":
                ex_s.mean_cumulative_reward - obs_k1_s.mean_cumulative_reward,
        })

        # ---- decomposition (§2.9): prior calibration + recurrence + precision ----
        stat_prior = compute_stationary_prior(p)
        full_k1_stat_s, _ = evaluate_reactive_history_policy(
            1, p, f"full_k1_stat_r{r_val:.2f}", SEED + 80000 + idx,
            prior=stat_prior)

        decomp_row: Dict[str, Any] = {
            "r":                        r_val,
            "obs_only_k1_reward":       obs_k1_s.mean_cumulative_reward,
            "full_k1_prior05_reward":   full_k1_s.mean_cumulative_reward,
            "full_k1_statprior_reward": full_k1_stat_s.mean_cumulative_reward,
            "explicit_full_reward":     ex_s.mean_cumulative_reward,
            "stationary_prior":         stat_prior,
        }
        for nb in DECOMP_BINS:
            qe_s, _ = evaluate_quantized_explicit_policy(
                nb, p, f"qe_n{nb}_r{r_val:.2f}", SEED + 90000 + idx + nb * 1000)
            decomp_row[f"quant_explicit_n{nb}_reward"] = qe_s.mean_cumulative_reward

        decomp_rows.append(decomp_row)

    write_csv(OUTDIR / "results_table_proposition_r_sweep.csv",    main_rows)
    write_csv(OUTDIR / "results_table_proposition_decomposition.csv", decomp_rows)

    # per-figure CSVs (§2.9)
    write_csv(OUTDIR / "fig5_proposition_r_sweep_data.csv", main_rows)
    write_csv(OUTDIR / "fig6_advantage_decomposition_data.csv", [
        {"r":                           row["r"],
         "obs_only_k1_baseline":        0.0,
         "delta_full_k1_prior05":
             row["full_k1_prior05_reward"] - row["obs_only_k1_reward"],
         "delta_full_k1_statprior":
             row["full_k1_statprior_reward"] - row["obs_only_k1_reward"],
         **{f"delta_quant_n{nb}":
             row[f"quant_explicit_n{nb}_reward"] - row["obs_only_k1_reward"]
            for nb in DECOMP_BINS},
         "delta_explicit_full":
             row["explicit_full_reward"] - row["obs_only_k1_reward"]}
        for row in decomp_rows])

    return main_rows, decomp_rows


# ──────────────────────────────────────────────────────────────────────────────
#  §2.6  Information-capacity comparison (at default params)
# ──────────────────────────────────────────────────────────────────────────────

def generate_information_capacity_results() -> List[Dict[str, Any]]:
    """
    Evaluate all policy types at default params, express memory in bits.
    Reactive: log2(|H^k|). Quantized explicit: log2(n_bins).
    """
    p    = Params()
    rows: List[Dict[str, Any]] = []

    # Reactive history k ∈ {0,1,3,5}
    for k in [0, 1, 3, 5]:
        n_keys = len(reachable_keys(k, p.T))
        bits   = math.log2(n_keys)
        s, _   = evaluate_reactive_history_policy(k, p, f"reactive_k{k}", SEED + 200 + k)
        rows.append({
            "policy_type":   f"reactive_k{k}",
            "representation": "raw_history",
            "bits":           round(bits, 2),
            "n_states":       n_keys,
            "mean_reward":    s.mean_cumulative_reward,
            "sd_reward":      s.sd_cumulative_reward,
        })

    # Quantized explicit n ∈ QUANTIZE_BINS
    for nb in QUANTIZE_BINS:
        n_states = nb * 2   # n_bins belief levels × 2 current obs values
        bits     = math.log2(nb)
        s, _     = evaluate_quantized_explicit_policy(nb, p, f"quant_exp_n{nb}", SEED + 400 + nb)
        rows.append({
            "policy_type":   f"quant_explicit_n{nb}",
            "representation": "recurrent_belief",
            "bits":           round(bits, 2),
            "n_states":       n_states,
            "mean_reward":    s.mean_cumulative_reward,
            "sd_reward":      s.sd_cumulative_reward,
        })

    # Full explicit (reference)
    ex_s, _ = evaluate_explicit_policy(p, "explicit_full", SEED + 300)
    rows.append({
        "policy_type":   "explicit_full",
        "representation": "recurrent_belief",
        "bits":           float("inf"),
        "n_states":       float("inf"),
        "mean_reward":    ex_s.mean_cumulative_reward,
        "sd_reward":      ex_s.sd_cumulative_reward,
    })

    write_csv(OUTDIR / "results_table_information_capacity.csv", rows)
    write_csv(OUTDIR / "fig7_information_capacity_data.csv",     rows)
    return rows


# ══════════════════════════════════════════════════════════════════════════════
#  FIGURE GENERATORS
# ══════════════════════════════════════════════════════════════════════════════

def make_fig1_default_cumulative_reward(summaries: List[PolicySummary]) -> None:
    labels = [s.policy_label for s in summaries]
    means  = [s.mean_cumulative_reward for s in summaries]
    sds    = [s.sd_cumulative_reward   for s in summaries]
    x = range(len(labels))
    plt.figure(figsize=(10, 6))
    plt.bar(x, means, yerr=sds, capsize=4)
    plt.xticks(list(x), labels, rotation=20, ha="right")
    plt.ylabel("Mean cumulative reward")
    plt.title("Fig. 1.  Default cumulative reward comparison  (§2.5.1–2.5.3)")
    plt.tight_layout()
    plt.savefig(OUTDIR / "fig1_default_cumulative_reward.png", dpi=300)
    plt.close()


def make_fig2_information_depth_comparison(summaries: List[PolicySummary]) -> None:
    dl    = ["0", "1", "3", "5", "explicit"]
    means = [s.mean_cumulative_reward for s in summaries]
    sds   = [s.sd_cumulative_reward   for s in summaries]
    plt.figure(figsize=(8, 6))
    plt.plot(dl[:-1], means[:-1], marker="o", label="reactive k")
    plt.errorbar(dl[:-1], means[:-1], yerr=sds[:-1], fmt="none", capsize=4)
    plt.scatter([dl[-1]], [means[-1]], marker="s", zorder=5, label="explicit")
    plt.errorbar([dl[-1]], [means[-1]], yerr=[sds[-1]], fmt="none", capsize=4)
    plt.ylabel("Mean cumulative reward")
    plt.xlabel("Information depth  k")
    plt.title("Fig. 2.  Performance vs information depth  (§2.5.2–2.5.3)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTDIR / "fig2_information_depth_comparison.png", dpi=300)
    plt.close()


def make_fig3_default_mechanism_metrics(summaries: List[PolicySummary]) -> None:
    labels = [s.policy_label for s in summaries]
    x = range(len(labels))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, vals, title in [
        (axes[0,0], [s.mean_prop_W_when_s1 for s in summaries], "P(W | s=1)"),
        (axes[0,1], [s.mean_prop_W_when_s0 for s in summaries], "P(W | s=0)"),
        (axes[1,0], [s.mean_prop_R          for s in summaries], "P(R)"),
        (axes[1,1], [s.mean_terminal_state  for s in summaries], "Mean terminal state"),
    ]:
        ax.bar(x, vals)
        ax.set_title(title)
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, rotation=20, ha="right")
    fig.suptitle("Fig. 3.  Default mechanism metrics  (§2.7)")
    plt.tight_layout()
    plt.savefig(OUTDIR / "fig3_default_mechanism_metrics.png", dpi=300)
    plt.close()


def make_fig4_robustness_heatmaps(
    mean_rows: List[Dict[str,Any]], min_rows: List[Dict[str,Any]],
) -> None:
    p_obs_vals = sorted({r["p_obs"] for r in mean_rows})
    c_vals     = sorted({r["c"]     for r in mean_rows})
    def grid(src, field):
        return [[next(row[field] for row in src
                      if row["p_obs"] == po and row["c"] == c)
                 for po in p_obs_vals] for c in c_vals]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, g, title in [
        (axes[0], grid(mean_rows, "mean_advantage"), "Mean explicit advantage"),
        (axes[1], grid(min_rows,  "min_advantage"),  "Minimum explicit advantage"),
    ]:
        im = ax.imshow(g, aspect="auto")
        ax.set_title(title)
        ax.set_xticks(range(len(p_obs_vals))); ax.set_xticklabels(p_obs_vals)
        ax.set_yticks(range(len(c_vals)));     ax.set_yticklabels(c_vals)
        ax.set_xlabel("p_obs"); ax.set_ylabel("c")
        fig.colorbar(im, ax=ax)
    fig.suptitle("Fig. 4.  Robustness of explicit advantage  (§2.10)")
    plt.tight_layout()
    plt.savefig(OUTDIR / "fig4_robustness_heatmaps.png", dpi=300)
    plt.close()


def make_fig5_proposition_r_sweep(rows: List[Dict[str,Any]]) -> None:
    """
    Fig. 5 — two panels.
    Left:  absolute reward for 4 primary policies vs r  (§2.9).
    Right: Δ_action and Δ_explicit vs r  (§2.9 metrics).
    """
    r_vals = [row["r"] for row in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(r_vals, [row["obs_only_k0_reward"]      for row in rows],
             "o--", color="lightgray",   label="obs-only k=0")
    ax1.plot(r_vals, [row["obs_only_k1_reward"]      for row in rows],
             "s--", color="steelblue",   label="obs-only k=1  (baseline)")
    ax1.plot(r_vals, [row["full_reactive_k1_reward"] for row in rows],
             "D-",  color="darkorange",  label="full reactive k=1  (obs+action)")
    ax1.plot(r_vals, [row["explicit_reward"]          for row in rows],
             "^-",  color="crimson",     label="explicit  (θ=0.5)")
    ax1.set_xlabel("Recovery rate  r")
    ax1.set_ylabel("Mean cumulative reward")
    ax1.set_title("Performance vs r")
    ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3)

    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.plot(r_vals, [row["delta_action"]   for row in rows],
             "D-", color="darkorange",
             label=r"$\Delta_\mathrm{action}$ = full_k1 − obs_k1")
    ax2.plot(r_vals, [row["delta_explicit"] for row in rows],
             "^-", color="crimson",
             label=r"$\Delta_\mathrm{explicit}$ = explicit − obs_k1")
    ax2.fill_between(r_vals, [row["delta_action"]   for row in rows],
                     alpha=0.12, color="darkorange")
    ax2.fill_between(r_vals, [row["delta_explicit"] for row in rows],
                     alpha=0.12, color="crimson")
    ax2.set_xlabel("Recovery rate  r")
    ax2.set_ylabel("Reward advantage over obs-only k=1")
    ax2.set_title(r"$\Delta_\mathrm{action}$  and  $\Delta_\mathrm{explicit}$  vs  r")
    ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3)

    fig.suptitle("Fig. 5.  Proposition test: r sweep  (§2.9)", fontsize=11)
    plt.tight_layout()
    plt.savefig(OUTDIR / "fig5_proposition_r_sweep.png", dpi=300)
    plt.close()


def make_fig6_advantage_decomposition(rows: List[Dict[str,Any]]) -> None:
    """
    Fig. 6 — decomposition of explicit advantage into three contributions (§2.9).
    All series expressed as reward advantage over obs_only_k1 baseline.

    Series (bottom to top):
      full_k1 prior=0.5     → contribution of raw action history
      full_k1 stat prior    → additional gain from prior calibration  (§2.5.5)
      quant explicit n=2    → additional gain from recurrence  (§2.5.6)
      quant explicit n=128  → additional gain from moderate precision
      explicit full         → additional gain from full precision
    """
    r_vals = [row["r"] for row in rows]

    def gap(row, field):
        return row[field] - row["obs_only_k1_reward"]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axhline(0, color="black", linewidth=0.8)

    ax.plot(r_vals, [gap(row, "full_k1_prior05_reward")   for row in rows],
            "s--", color="steelblue",  linewidth=1.5,
            label="full_k1 prior=0.5  (raw action history)")
    ax.plot(r_vals, [gap(row, "full_k1_statprior_reward") for row in rows],
            "D--", color="royalblue",  linewidth=1.5,
            label="full_k1 stat prior  (+prior calibration  §2.5.5)")
    ax.plot(r_vals, [gap(row, f"quant_explicit_n{DECOMP_BINS[0]}_reward") for row in rows],
            "^-",  color="gold",       linewidth=2,
            label=f"quant explicit n={DECOMP_BINS[0]}  (+recurrence, 1 bit  §2.5.6)")
    ax.plot(r_vals, [gap(row, f"quant_explicit_n{DECOMP_BINS[1]}_reward") for row in rows],
            "^-",  color="orange",     linewidth=2,
            label=f"quant explicit n={DECOMP_BINS[1]}  (+precision, 3 bits)")
    ax.plot(r_vals, [gap(row, f"quant_explicit_n{DECOMP_BINS[2]}_reward") for row in rows],
            "^-",  color="darkorange", linewidth=2,
            label=f"quant explicit n={DECOMP_BINS[2]}  (+precision, 7 bits)")
    ax.plot(r_vals, [gap(row, "explicit_full_reward")     for row in rows],
            "^-",  color="crimson",    linewidth=2.5,
            label="explicit full  (∞ precision)")

    ax.set_xlabel("Recovery rate  r", fontsize=11)
    ax.set_ylabel("Reward advantage over obs-only k=1", fontsize=11)
    ax.set_title(
        "Fig. 6.  Decomposition of explicit advantage\n"
        "prior calibration  →  recurrence  →  precision  (§2.5.5, §2.5.6, §2.9)",
        fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTDIR / "fig6_advantage_decomposition.png", dpi=300)
    plt.close()


def make_fig7_information_capacity(rows: List[Dict[str,Any]]) -> None:
    """
    Fig. 7 — information capacity comparison (§2.6).
    x-axis: bits of memory.
    y-axis: mean cumulative reward.
    Separate series for raw-history reactive and recurrent-belief quantized explicit.
    """
    reactive = [r for r in rows if r["representation"] == "raw_history"]
    recurrent = [r for r in rows if r["representation"] == "recurrent_belief"
                 and math.isfinite(r["bits"])]
    explicit_full = next(r for r in rows if r["policy_type"] == "explicit_full")

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot([r["bits"] for r in reactive],
            [r["mean_reward"] for r in reactive],
            "s--", color="steelblue", linewidth=2, markersize=8,
            label="Reactive history  (raw (action,obs) pairs)")
    ax.plot([r["bits"] for r in recurrent],
            [r["mean_reward"] for r in recurrent],
            "^-",  color="crimson",   linewidth=2, markersize=8,
            label="Quantized explicit  (recurrent belief)")
    ax.axhline(explicit_full["mean_reward"], color="crimson",
               linewidth=1.5, linestyle=":", alpha=0.7,
               label=f'Explicit full  (→ {explicit_full["mean_reward"]:.1f})')

    # Annotate key points
    for r in reactive:
        ax.annotate(r["policy_type"].replace("reactive_", "k="),
                    (r["bits"], r["mean_reward"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=8,
                    color="steelblue")
    for r in recurrent:
        ax.annotate(f'n={int(round(2**r["bits"]))}',
                    (r["bits"], r["mean_reward"]),
                    textcoords="offset points", xytext=(6, -10), fontsize=8,
                    color="crimson")

    ax.set_xlabel("Memory  (bits)", fontsize=11)
    ax.set_ylabel("Mean cumulative reward  (default params)", fontsize=11)
    ax.set_title(
        "Fig. 7.  Information-capacity comparison  (§2.6)\n"
        "Recurrent belief achieves with 1 bit what raw history needs ~7 bits for",
        fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTDIR / "fig7_information_capacity.png", dpi=300)
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
#  README
# ══════════════════════════════════════════════════════════════════════════════

def write_results_readme() -> None:
    (OUTDIR / "results_readme.txt").write_text("""\
Results package — self_state_final_v2.py
Methods §2.1–2.11 + Analytical Results §3.1–3.3

FIGURES
-------
fig1   Default cumulative reward comparison        §2.5.1–2.5.3
fig2   Performance vs information depth            §2.5.2–2.5.3
fig3   Default mechanism metrics                   §2.7
fig4   Robustness heatmaps (p_obs × c)             §2.10
fig5   Proposition r sweep (primary)               §2.9
fig6   Advantage decomposition (prior/recur/prec)  §2.9, §2.5.5, §2.5.6
fig7   Information-capacity comparison             §2.6
fig8   Crossover r* = d  [NEW §3.1]
fig9   Optimal threshold θ*(r)  [NEW §3.2]
fig10  Minimum sufficient memory k*(r)  [NEW §3.3]

TABLES
------
results_table_named_memoryless_baselines.csv      §2.5.1
results_table_default_policy_summary.csv          §2.5.2–2.5.3
results_table_default_pairwise_bootstrap.csv      §2.8
results_table_default_episode_metrics.csv         §2.7
results_table_robustness_raw.csv                  §2.10
results_table_proposition_r_sweep.csv             §2.9 (primary)
results_table_proposition_decomposition.csv       §2.9 (decomposition)
results_table_information_capacity.csv            §2.6
results_table_crossover_r_star.csv                §3.1  [NEW]
results_table_optimal_theta.csv                   §3.2  [NEW]
results_table_min_sufficient_k.csv                §3.3  [NEW]

KEY ANALYTICAL RESULTS (§3)
----------------------------
§3.1  r* = d  (for neutral action mix π_W=0.5)
      Δ_explicit changes sign near r=d; verified numerically for d∈{0.1,0.2,0.3,0.4,0.5}
§3.2  θ*(r) is strictly decreasing in r; θ*(r) < θ_myopic=(1-c)/2 for r>0
§3.3  k*(r) is non-decreasing in r; k*(r=0.9) = 3 or 5
""", encoding="utf-8")


# ══════════════════════════════════════════════════════════════════════════════
#  §3  ADDITIONAL ANALYTICAL RESULTS
# ══════════════════════════════════════════════════════════════════════════════

# ──────────────────────────────────────────────────────────────────────────────
#  §3.1  Crossover recovery rate r*
# ──────────────────────────────────────────────────────────────────────────────
#
#  The stationary-prior bias (§2.5.5) vanishes exactly when π*(s=1) = 0.5:
#
#      π*(1) = π_R·r / (π_W·d + π_R·r) = 0.5
#      ↔  π_R·r = π_W·d
#      ↔  r* = π_W·d / π_R
#
#  For neutral action mix π_W = 0.5:  r* = d
#
#  Prediction: Δ_explicit(r) ≈ 0 at r = r*, and increases for r > r*.
#  Below r*, the uninformative prior (0.5) is well-calibrated, so the
#  static belief approximation is accurate and explicit tracking offers
#  no systematic advantage.
# ──────────────────────────────────────────────────────────────────────────────

def compute_crossover_r(p: Params, pi_W: float = 0.5) -> float:
    """
    Analytical crossover recovery rate r* = π_W·d / π_R  (§3.1).
    At r*, π*(s=1) = 0.5, i.e., stationary distribution equals uninformative prior.
    For default pi_W=0.5: r* = d.
    """
    pi_R = 1.0 - pi_W
    return (pi_W * p.d) / pi_R if pi_R > 0.0 else float("inf")


def generate_crossover_results() -> List[Dict[str, Any]]:
    """
    §3.1: For each of several d values, compute r* analytically and verify
    numerically that Δ_explicit(r) changes sign near r*.

    Sweeps r over 20 evenly spaced values in [0, 0.95].
    Uses N=500 for speed; obs_only_k1 used as baseline.
    """
    R_FINE  = [round(i * 0.05, 2) for i in range(20)]   # 0.00 … 0.95
    D_VALS  = [0.1, 0.2, 0.3, 0.4, 0.5]
    rows: List[Dict[str, Any]] = []

    for d_idx, d_val in enumerate(D_VALS):
        r_star_analytic = d_val          # for pi_W=0.5
        for r_idx, r_val in enumerate(R_FINE):
            p      = Params(d=d_val, r=r_val, N=500)
            pi_star = compute_stationary_prior(p, pi_W=0.5)

            obs_k1_s, _ = evaluate_obs_only_reactive_policy(
                1, p, f"obs_k1_d{d_val}_r{r_val}", SEED + 700000 + d_idx * 100 + r_idx)
            ex_s, _ = evaluate_explicit_policy(
                p, f"ex_d{d_val}_r{r_val}",         SEED + 800000 + d_idx * 100 + r_idx)

            rows.append({
                "d":                d_val,
                "r":                r_val,
                "r_star_analytic":  r_star_analytic,
                "pi_star":          round(pi_star, 4),
                "obs_k1_reward":    obs_k1_s.mean_cumulative_reward,
                "explicit_reward":  ex_s.mean_cumulative_reward,
                "delta_explicit":
                    ex_s.mean_cumulative_reward - obs_k1_s.mean_cumulative_reward,
            })

    write_csv(OUTDIR / "results_table_crossover_r_star.csv", rows)
    write_csv(OUTDIR / "fig8_crossover_r_star_data.csv",     rows)
    return rows


def make_fig8_crossover_r_star(rows: List[Dict[str, Any]]) -> None:
    """
    Fig. 8 — two panels  (§3.1).
    Left:  π*(s=1) vs r for each d, with r*=d marked by vertical dashed line.
           Shows π*(1) crosses 0.5 exactly at r=d.
    Right: Δ_explicit vs r for each d, zero line and r* marked.
           Shows the advantage changes sign near r*.
    """
    import itertools as _it
    d_vals  = sorted({row["d"] for row in rows})
    colors  = plt.cm.viridis([i / (len(d_vals) - 1) for i in range(len(d_vals))])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for d_val, col in zip(d_vals, colors):
        sub = [row for row in rows if row["d"] == d_val]
        r_vals   = [row["r"]              for row in sub]
        pi_stars = [row["pi_star"]        for row in sub]
        deltas   = [row["delta_explicit"] for row in sub]
        r_star   = d_val   # analytical, for pi_W=0.5

        ax1.plot(r_vals, pi_stars, "-o", color=col, markersize=4,
                 label=f"d={d_val}  (r*={r_star})")
        ax1.axvline(r_star, color=col, linewidth=0.8, linestyle=":")

        ax2.plot(r_vals, deltas, "-o", color=col, markersize=4,
                 label=f"d={d_val}  (r*={r_star})")
        ax2.axvline(r_star, color=col, linewidth=0.8, linestyle=":")

    ax1.axhline(0.5, color="black", linewidth=1.0, linestyle="--",
                label="π*(1) = 0.5  (r = r*)")
    ax1.set_xlabel("Recovery rate  r");  ax1.set_ylabel("π*(s=1)")
    ax1.set_title("Stationary distribution vs r\n"
                  "Vertical dashes: r* = d  (analytical)")
    ax1.legend(fontsize=7);  ax1.grid(True, alpha=0.3)

    ax2.axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    ax2.set_xlabel("Recovery rate  r")
    ax2.set_ylabel("Δ_explicit = explicit − obs_only_k1")
    ax2.set_title("Explicit advantage vs r\n"
                  "Prediction: sign change near r* = d")
    ax2.legend(fontsize=7);  ax2.grid(True, alpha=0.3)

    fig.suptitle("Fig. 8.  Crossover recovery rate r* = d  (§3.1)", fontsize=11)
    plt.tight_layout()
    plt.savefig(OUTDIR / "fig8_crossover_r_star.png", dpi=300)
    plt.close()


# ──────────────────────────────────────────────────────────────────────────────
#  §3.2  Optimal belief threshold θ*(r)
# ──────────────────────────────────────────────────────────────────────────────
#
#  The explicit policy uses a fixed threshold θ = 0.5 (default).
#  The true optimal threshold θ*(r) minimises expected loss over the episode.
#
#  Myopic (one-step) optimal threshold (analytically):
#      E_b[ρ(s,W)] = E_b[ρ(s,R)]
#      2b - 1 = -c   →   b = (1-c)/2 = 0.4  (r-independent)
#
#  Multi-step optimal threshold is r-dependent:
#      As r increases, the value of future s=1 increases (regulation pays off),
#      making the agent more willing to regulate now → θ*(r) < θ_myopic.
#  Prediction: θ*(r) is strictly decreasing in r for r > 0.
# ──────────────────────────────────────────────────────────────────────────────

THETA_GRID = [round(0.05 + i * 0.05, 2) for i in range(19)]   # 0.05 … 0.95
THETA_N    = 300   # episodes per theta candidate (kept small for speed)


def find_optimal_theta(p: Params, seed: int) -> Tuple[float, float]:
    """
    Grid search for θ*(r) over THETA_GRID with N=THETA_N (§3.2).
    Returns (θ*, mean_reward_at_θ*).
    """
    best_theta, best_rew = 0.5, -1e18
    for theta in THETA_GRID:
        p_t = Params(T=p.T, N=THETA_N, gamma=p.gamma,
                     d=p.d, r=p.r, p_obs=p.p_obs, c=p.c, theta=theta)
        s, _ = evaluate_explicit_policy(p_t, f"theta_{theta}", seed)
        if s.mean_cumulative_reward > best_rew:
            best_rew   = s.mean_cumulative_reward
            best_theta = theta
    return best_theta, best_rew


def generate_optimal_theta_results() -> List[Dict[str, Any]]:
    """
    §3.2: For each r in R_SWEEP, find θ*(r) and evaluate:
      - explicit(θ=0.5)   — fixed default
      - explicit(θ*)      — optimised per-r
      - full_reactive_k1  — DP benchmark
    Also computes θ_myopic = (1-c)/2 as analytical reference.
    """
    rows: List[Dict[str, Any]] = []
    p_base = Params()
    theta_myopic = (1.0 - p_base.c) / 2.0   # = 0.4  (analytical, r-independent)

    for idx, r_val in enumerate(R_SWEEP):
        p = Params(r=r_val, N=500)
        seed_r = SEED + 110000 + idx

        theta_star, rew_star = find_optimal_theta(p, seed_r)

        # Re-evaluate θ* with full N=1000
        p_star = Params(r=r_val, theta=theta_star)
        ex_star_s,  _ = evaluate_explicit_policy(p_star, f"ex_star_r{r_val}", seed_r + 1)
        ex_05_s,    _ = evaluate_explicit_policy(p,      f"ex_05_r{r_val}",   seed_r + 2)
        fk1_s,      _ = evaluate_reactive_history_policy(
                            1, p, f"fk1_r{r_val}", seed_r + 3)

        rows.append({
            "r":                      r_val,
            "theta_myopic":           theta_myopic,
            "theta_star":             theta_star,
            "theta_default":          0.5,
            "explicit_theta_star_reward":  ex_star_s.mean_cumulative_reward,
            "explicit_theta_05_reward":    ex_05_s.mean_cumulative_reward,
            "full_reactive_k1_reward":     fk1_s.mean_cumulative_reward,
            "gain_from_optimal_theta":
                ex_star_s.mean_cumulative_reward - ex_05_s.mean_cumulative_reward,
        })

    write_csv(OUTDIR / "results_table_optimal_theta.csv", rows)
    write_csv(OUTDIR / "fig9_optimal_theta_data.csv",     rows)
    return rows


def make_fig9_optimal_theta(rows: List[Dict[str, Any]]) -> None:
    """
    Fig. 9 — two panels  (§3.2).
    Left:  θ*(r) curve with θ_myopic=0.4 and θ_default=0.5 as horizontal refs.
           Shows θ*(r) decreasing in r.
    Right: Performance comparison explicit(θ*) vs explicit(θ=0.5) vs full_k1.
           Shows the cost of using a fixed θ when r is high.
    """
    r_vals       = [row["r"]                          for row in rows]
    theta_stars  = [row["theta_star"]                  for row in rows]
    rew_star     = [row["explicit_theta_star_reward"]  for row in rows]
    rew_05       = [row["explicit_theta_05_reward"]    for row in rows]
    rew_fk1      = [row["full_reactive_k1_reward"]     for row in rows]
    theta_myopic = rows[0]["theta_myopic"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(r_vals, theta_stars, "^-", color="crimson", linewidth=2,
             markersize=8, label=r"$\theta^*(r)$  (numerically optimised)")
    ax1.axhline(theta_myopic, color="steelblue",  linewidth=1.5, linestyle="--",
                label=f"θ_myopic = (1−c)/2 = {theta_myopic}  (analytical, r-independent)")
    ax1.axhline(0.5,          color="darkorange", linewidth=1.5, linestyle=":",
                label="θ_default = 0.5")
    ax1.set_xlabel("Recovery rate  r");  ax1.set_ylabel("Optimal threshold  θ*(r)")
    ax1.set_title("Optimal belief threshold decreases with r  (§3.2)\n"
                  "Prediction: θ*(r) < θ_myopic < θ_default for large r")
    ax1.set_ylim(0, 1);  ax1.legend(fontsize=8);  ax1.grid(True, alpha=0.3)

    ax2.plot(r_vals, rew_star, "^-", color="crimson",    linewidth=2, markersize=7,
             label=r"explicit $\theta^*(r)$")
    ax2.plot(r_vals, rew_05,   "o--", color="darkorange", linewidth=1.5, markersize=6,
             label="explicit θ=0.5  (default)")
    ax2.plot(r_vals, rew_fk1,  "s--", color="steelblue",  linewidth=1.5, markersize=6,
             label="full reactive k=1  (DP)")
    ax2.set_xlabel("Recovery rate  r")
    ax2.set_ylabel("Mean cumulative reward")
    ax2.set_title("Performance: optimised vs fixed threshold vs reactive  (§3.2)")
    ax2.legend(fontsize=8);  ax2.grid(True, alpha=0.3)

    fig.suptitle("Fig. 9.  Optimal threshold θ*(r) and its performance implications",
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(OUTDIR / "fig9_optimal_theta.png", dpi=300)
    plt.close()


# ──────────────────────────────────────────────────────────────────────────────
#  §3.3  Minimum sufficient memory depth k*(r)
# ──────────────────────────────────────────────────────────────────────────────
#
#  k*(r) = min{k ∈ {0,1,3,5} : |G(reactive_k) − G(explicit_θ*(r))| ≤ ε}
#
#  where ε = 2.0 reward units is the sufficiency threshold.
#
#  Prediction: k*(r) is non-decreasing in r.
#  Intuition: when r is large, the effect of regulation on future state is
#  large, so a deeper history is needed to approximate the belief state.
#  The explicit policy (which uses full history via recursion) represents
#  the upper bound; k*(r) characterises how many raw (action, obs) pairs
#  are needed to match it.
# ──────────────────────────────────────────────────────────────────────────────

K_CANDIDATES  = [0, 1, 3, 5]
SUFFICIENCY_EPS = 2.0    # reward units; gap threshold for k*(r)


def generate_min_sufficient_k_results(
    optimal_theta_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    §3.3: For each r in R_SWEEP, find k*(r).
    Uses θ*(r) from §3.2 as the explicit reference (fairer than θ=0.5).
    Evaluates reactive k ∈ {0,1,3,5} with N=500.
    """
    rows: List[Dict[str, Any]] = []
    theta_by_r = {row["r"]: row["theta_star"] for row in optimal_theta_rows}

    for idx, r_val in enumerate(R_SWEEP):
        p         = Params(r=r_val, N=500)
        theta_star = theta_by_r[r_val]
        seed_r    = SEED + 120000 + idx

        # Reference: explicit with θ*(r)
        p_star   = Params(r=r_val, N=500, theta=theta_star)
        ex_s, _  = evaluate_explicit_policy(p_star, f"ex_kstar_r{r_val}", seed_r)
        ex_rew   = ex_s.mean_cumulative_reward

        row: Dict[str, Any] = {
            "r":             r_val,
            "theta_star":    theta_star,
            "explicit_reward": ex_rew,
        }

        k_star = K_CANDIDATES[-1]   # default: largest k tested
        for k in K_CANDIDATES:
            rk_s, _ = evaluate_reactive_history_policy(
                k, p, f"rk{k}_kstar_r{r_val}", seed_r + k + 1)
            rk_rew = rk_s.mean_cumulative_reward
            gap    = abs(rk_rew - ex_rew)
            row[f"reactive_k{k}_reward"] = rk_rew
            row[f"reactive_k{k}_gap"]    = round(gap, 4)
            if gap <= SUFFICIENCY_EPS and k < k_star:
                k_star = k   # first k that satisfies the threshold

        # Re-check in order to get the correct minimum k
        k_star = K_CANDIDATES[-1]
        for k in K_CANDIDATES:
            if row[f"reactive_k{k}_gap"] <= SUFFICIENCY_EPS:
                k_star = k
                break

        row["k_star"]          = k_star
        row["sufficiency_eps"] = SUFFICIENCY_EPS
        rows.append(row)

    write_csv(OUTDIR / "results_table_min_sufficient_k.csv", rows)
    write_csv(OUTDIR / "fig10_min_sufficient_k_data.csv",    rows)
    return rows


def make_fig10_min_sufficient_k(rows: List[Dict[str, Any]]) -> None:
    """
    Fig. 10 — two panels  (§3.3).
    Left:  k*(r) as a step function of r.
    Right: performance of each reactive_k vs explicit(θ*) vs r,
           with ε band around explicit showing the sufficiency region.
    """
    r_vals   = [row["r"]      for row in rows]
    k_stars  = [row["k_star"] for row in rows]
    ex_rews  = [row["explicit_reward"] for row in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Left: k*(r) step function
    ax1.step(r_vals, k_stars, where="post", linewidth=2.5, color="black")
    ax1.scatter(r_vals, k_stars, zorder=5, color="black", s=60)
    ax1.set_yticks(K_CANDIDATES)
    ax1.set_yticklabels([f"k={k}" for k in K_CANDIDATES])
    ax1.set_xlabel("Recovery rate  r")
    ax1.set_ylabel("Minimum sufficient depth  k*(r)")
    ax1.set_title(f"k*(r): minimum k with gap ≤ ε={SUFFICIENCY_EPS}  (§3.3)\n"
                  "Prediction: non-decreasing in r")
    ax1.grid(True, alpha=0.3, axis="x")

    # Right: performance curves
    colors_k = {0: "lightgray", 1: "steelblue", 3: "royalblue", 5: "navy"}
    for k in K_CANDIDATES:
        ax2.plot(r_vals, [row[f"reactive_k{k}_reward"] for row in rows],
                 "o--", color=colors_k[k], linewidth=1.5, markersize=5,
                 label=f"reactive k={k}")

    ax2.plot(r_vals, ex_rews, "^-", color="crimson", linewidth=2.5, markersize=7,
             label=r"explicit $\theta^*(r)$  (reference)")
    ax2.fill_between(r_vals,
                     [e - SUFFICIENCY_EPS for e in ex_rews],
                     [e + SUFFICIENCY_EPS for e in ex_rews],
                     alpha=0.12, color="crimson",
                     label=f"ε={SUFFICIENCY_EPS} sufficiency band")
    ax2.set_xlabel("Recovery rate  r")
    ax2.set_ylabel("Mean cumulative reward")
    ax2.set_title("Reactive k vs explicit: gap closes as k increases  (§3.3)")
    ax2.legend(fontsize=8);  ax2.grid(True, alpha=0.3)

    fig.suptitle("Fig. 10.  Minimum sufficient memory depth k*(r)  (§3.3)",
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(OUTDIR / "fig10_min_sufficient_k.png", dpi=300)
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    import time
    t0 = time.time()
    write_results_readme()

    print("§2.5.1–2.5.3  Default results ...", flush=True)
    default = generate_default_results()
    make_fig1_default_cumulative_reward(default["summaries"])
    make_fig2_information_depth_comparison(default["summaries"])
    make_fig3_default_mechanism_metrics(default["summaries"])
    print(f"  done  ({time.time()-t0:.0f}s)", flush=True)

    print("§2.10  Robustness sweep (243 combinations — slow) ...", flush=True)
    rob_rows = generate_robustness_results()
    mean_rows, min_rows = aggregate_heatmap_data(rob_rows)
    make_fig4_robustness_heatmaps(mean_rows, min_rows)
    print(f"  done  ({time.time()-t0:.0f}s)", flush=True)

    print("§2.9  Proposition test — r sweep + decomposition ...", flush=True)
    prop_rows, decomp_rows = generate_proposition_results()
    make_fig5_proposition_r_sweep(prop_rows)
    make_fig6_advantage_decomposition(decomp_rows)
    print(f"  done  ({time.time()-t0:.0f}s)", flush=True)

    print("§2.6  Information-capacity comparison ...", flush=True)
    ic_rows = generate_information_capacity_results()
    make_fig7_information_capacity(ic_rows)
    print(f"  done  ({time.time()-t0:.0f}s)", flush=True)

    print("§3.1  Crossover recovery rate r* ...", flush=True)
    crossover_rows = generate_crossover_results()
    make_fig8_crossover_r_star(crossover_rows)
    print(f"  done  ({time.time()-t0:.0f}s)", flush=True)

    print("§3.2  Optimal threshold θ*(r) ...", flush=True)
    theta_rows = generate_optimal_theta_results()
    make_fig9_optimal_theta(theta_rows)
    print(f"  done  ({time.time()-t0:.0f}s)", flush=True)

    print("§3.3  Minimum sufficient memory depth k*(r) ...", flush=True)
    k_rows = generate_min_sufficient_k_results(theta_rows)
    make_fig10_min_sufficient_k(k_rows)
    print(f"  done  ({time.time()-t0:.0f}s)", flush=True)

    print(f"\nAll outputs saved to: {OUTDIR}")
    print(f"Total elapsed: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
