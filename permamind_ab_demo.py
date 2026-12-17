#!/usr/bin/env python3
"""
PermaMind - Reproducible Trajectory Divergence Benchmark
Pure standard library. Zero LLM calls.

Conditions
  A_STATELESS    : state resets every turn (no persistence, no commits)
  B_STORAGE_ONLY : state persists across turns, writes disabled (sanity check)
  C_PERMAMIND    : persistence + experience-dependent writes, with a
                   simulated process reset (dump -> wipe -> reload) at RESET_STEP
  C_NO_RESET     : identical to C but never reset (control for the reset)

Usage
  python permamind_ab_demo.py
"""

import json
import math
import os
import random
from typing import Any, Dict, List, Tuple


# ============================================================
# 1. Engine helpers (unchanged from the original harness)
# ============================================================
MAX_DELTA = 0.05
ENERGY_BASE = 0.01
ENERGY_K = 1.0
EMA_ALPHA = 0.2
WINDOW = 10


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, float(x)))


def clamp01(x):
    return clamp(x, 0.0, 1.0)


def shannon_entropy(values):
    if not values:
        return 0.0
    bins = [0] * 5
    for v in values:
        i = min(4, int(clamp(v, 0.0, 0.999) * 5))
        bins[i] += 1
    total = sum(bins)
    ent = 0.0
    for c in bins:
        if c > 0:
            p = c / total
            ent -= p * math.log(p, 2)
    return clamp(ent / math.log(5, 2))


def stability_from_series(series):
    if len(series) < 3:
        return 0.5
    mean = sum(series) / len(series)
    var = sum((x - mean) ** 2 for x in series) / len(series)
    return clamp(1.0 - min(1.0, math.sqrt(var)))


def compute_uci_t(gaps, energy_costs, deltas, accuracy_history=None):
    sigma_h = stability_from_series(gaps)
    V = stability_from_series(energy_costs)
    entropy = shannon_entropy([abs(d) for d in deltas])
    e_norm = clamp(1.0 - min(1.0, sum(energy_costs) / len(energy_costs))) if energy_costs else 1.0
    A = 0.0
    if accuracy_history:
        recent_acc = accuracy_history[-10:]
        avg_acc = sum(recent_acc) / len(recent_acc)
        A = clamp((avg_acc - 50.0) / 50.0, 0.0, 1.0)
    if len(gaps) > 1:
        mean_gap = sum(gaps) / len(gaps)
        variance = sum((g - mean_gap) ** 2 for g in gaps) / len(gaps)
        omega = clamp(1.0 - variance, 0.0, 1.0)
    else:
        omega = 0.5
    return clamp(0.25 * sigma_h + 0.20 * V + 0.15 * entropy + 0.15 * omega + 0.10 * e_norm + 0.15 * A)


def determine_regime(reality_vec, gap=None):
    delta = float(reality_vec[2]) if len(reality_vec) >= 3 else 0.0
    if gap is not None and float(gap) > 0.65:
        return "noisy"
    if delta < 0.15:
        return "stable"
    if delta > 0.55:
        return "noisy"
    return "drift"


def update_trait_with_regulation(current_value, delta, regulatory_traits, baseline=0.5):
    regulated_delta = delta * float(regulatory_traits.get("plasticity", 0.4))
    if regulated_delta < 0:
        regulated_delta *= (1.0 - float(regulatory_traits.get("resilience", 0.6)))
    homeostatic_pull = float(regulatory_traits.get("homeostasis", 0.3)) * (baseline - current_value)
    if float(regulatory_traits.get("agency", 0.5)) > 0.7 and regulated_delta > 0:
        regulated_delta *= 1.5
    return clamp01(current_value + regulated_delta + homeostatic_pull)


def update_directional_model(learned_cycles, cycle_length, position, reality, base_prediction, beta=0.12):
    key = f"cycle_{int(cycle_length)}"
    model = learned_cycles.get(key) or {"cycle_length": int(cycle_length), "ema_err": {}, "counts": {}, "confidence": 0.0}
    pos = int(position) % int(cycle_length)
    prev = model["ema_err"].get(str(pos)) or [0.0, 0.0, 0.0]
    err = [float(reality[i]) - float(base_prediction[i]) for i in range(3)]
    model["ema_err"][str(pos)] = [(1 - beta) * float(prev[i]) + beta * err[i] for i in range(3)]
    model["counts"][str(pos)] = int(model["counts"].get(str(pos), 0)) + 1
    covered = sum(1 for _, n in model["counts"].items() if int(n) >= 3)
    total = sum(int(n) for n in model["counts"].values())
    model["confidence"] = float(clamp01(0.2 + 0.8 * (covered / float(cycle_length))) * clamp01(0.2 + 0.8 * min(1.0, total / 80.0)))
    learned_cycles[key] = model
    return learned_cycles


def predict_with_meta_knowledge(learned_cycles, challenge_num, base_prediction):
    if not learned_cycles:
        return base_prediction
    best = max(learned_cycles.values(), key=lambda m: float(m.get("confidence", 0.0)))
    conf = float(best.get("confidence", 0.0))
    if conf < 0.25:
        return base_prediction
    acc = clamp(float(best.get("accuracy_rate", best.get("ema_accuracy", 0.5)) or 0.5))
    blend = conf * (0.2 + 0.8 * acc)
    if blend < 0.20:
        return base_prediction
    cycle_length = int(best.get("cycle_length", 0) or 0)
    pos = int(challenge_num) % cycle_length
    err = best.get("ema_err", {}).get(str(pos))
    if not (isinstance(err, list) and len(err) == 3):
        return base_prediction
    alpha = min(0.45, 0.10 + 0.45 * blend)
    return [clamp01(base_prediction[i] + alpha * float(err[i])) for i in range(3)]


# ============================================================
# 2. Agent state and one engine step
# ============================================================
def make_initial_state() -> Dict[str, Any]:
    return {
        "phi": 0.05,
        "traits": {"curiosity": 0.50, "stability": 0.50, "vigilance": 0.50},
        "regulatory_traits": {
            "resilience": 0.6,
            "plasticity": 0.4,
            "homeostasis": 0.3,
            "agency": 0.5,
            "meta_awareness": 0.1,
        },
        "learned_cycles": {},
        "challenge_count": 0,
        "gaps": [],
        "energy": [],
        "deltas": [],
        "accuracy_history": [],
        "last_goal": "stabilize",
        "last_strategy": "init",
        "writes_committed": 0,
    }


def step_engine(state: Dict[str, Any], reality: List[float], allow_writes: bool) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run one turn of the engine. Returns (new_state, record)."""
    s = json.loads(json.dumps(state))  # isolate mutation
    traits = s["traits"]
    reg = s["regulatory_traits"]
    learned_cycles = s["learned_cycles"]
    cc = s["challenge_count"]

    base = [clamp01(traits["curiosity"]), clamp01(traits["stability"]), clamp01(traits["vigilance"])]
    regime = determine_regime(reality)
    prediction_meta = predict_with_meta_knowledge(learned_cycles, cc, base)
    used_meta = (prediction_meta != base)
    prediction = prediction_meta

    gap = math.sqrt(sum((r - p) ** 2 for r, p in zip(reality, prediction)) / 3.0)
    gap_base = math.sqrt(sum((r - b) ** 2 for r, b in zip(reality, base)) / 3.0)
    current_accuracy = round(max(0.0, min(100.0, (1.0 - gap) * 100.0)), 1)
    energy_cost = ENERGY_BASE + ENERGY_K * (gap ** 2)
    raw_error = [r - b for r, b in zip(reality, base)]
    delta_norm = math.sqrt(sum(e ** 2 for e in raw_error) / 3.0)

    gaps = (s["gaps"] + [gap])[-30:]
    energy = (s["energy"] + [energy_cost])[-30:]
    deltas = (s["deltas"] + [delta_norm])[-30:]
    acc_hist = (s["accuracy_history"] + [current_accuracy])[-50:]

    ci_tau = compute_uci_t(gaps, energy, deltas, acc_hist)
    phi_before = s["phi"]
    phi = ci_tau
    bandwidth = 0.5 + (ci_tau * 0.3)
    base_lr = 0.08
    if regime == "noisy":
        base_lr *= 0.70
        bandwidth *= 0.85
    elif regime == "stable":
        base_lr *= 1.05

    frozen = gap > bandwidth
    effective_lr = 0.0 if frozen else clamp(base_lr * (0.3 + 0.7 * ci_tau), 0.0, base_lr)

    committed = False
    if allow_writes and effective_lr > 0:
        traits["curiosity"] = update_trait_with_regulation(traits["curiosity"], raw_error[0] * effective_lr, reg)
        traits["stability"] = update_trait_with_regulation(traits["stability"], raw_error[1] * effective_lr, reg)
        traits["vigilance"] = update_trait_with_regulation(traits["vigilance"], raw_error[2] * effective_lr, reg)
        learned_cycles = update_directional_model(learned_cycles, 20, cc, reality, base, beta=0.12)
        s["gaps"] = gaps
        s["energy"] = energy
        s["deltas"] = deltas
        s["accuracy_history"] = acc_hist
        s["phi"] = phi
        s["challenge_count"] = cc + 1
        s["writes_committed"] += 1
        committed = True

    record = {
        "step": cc,
        "regime": regime,
        "gap": round(gap, 4),
        "gap_base": round(gap_base, 4),
        "accuracy": current_accuracy,
        "phi": round(phi, 4),
        "phi_before": round(phi_before, 4),
        "used_meta": used_meta,
        "frozen": frozen,
        "effective_lr": round(effective_lr, 4),
        "committed": committed,
        "writes_committed": s["writes_committed"],
        "traits": {k: round(v, 4) for k, v in traits.items()},
        "prediction": [round(p, 4) for p in prediction],
    }
    return s, record


# ============================================================
# 3. Deterministic reality stream (shared by every condition)
# ============================================================
def generate_reality_sequence(n_steps: int = 80, seed: int = 42) -> List[List[float]]:
    """Cyclic stream with a 20-step period plus small seeded noise."""
    rng = random.Random(seed)
    seq = []
    for t in range(n_steps):
        phase = (t % 20) / 20.0
        r0 = clamp01(0.50 + 0.35 * math.sin(2 * math.pi * phase) + rng.uniform(-0.02, 0.02))
        r1 = clamp01(0.50 + 0.30 * math.cos(2 * math.pi * phase) + rng.uniform(-0.02, 0.02))
        r2 = clamp01(0.20 + 0.55 * abs(math.sin(math.pi * phase)) + rng.uniform(-0.02, 0.02))
        seq.append([round(r0, 4), round(r1, 4), round(r2, 4)])
    return seq


# ============================================================
# 4. Helpers
# ============================================================
def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def trait_l2(t1, t2):
    return math.sqrt(sum((t1[k] - t2[k]) ** 2 for k in ("curiosity", "stability", "vigilance")))


def hard_reset(state: Dict[str, Any], path: str) -> Dict[str, Any]:
    """Simulate a process restart: dump to disk, wipe memory, reload from disk."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f)
    state = None
    with open(path, "r", encoding="utf-8") as f:
        state = json.load(f)
    if os.path.exists(path):
        os.remove(path)
    return state


def summarize(hist, hist_A, reset_step):
    post = hist[reset_step:]
    return {
        "mean_gap_all": round(mean([r["gap"] for r in hist]), 4),
        "mean_gap_post_reset": round(mean([r["gap"] for r in post]), 4),
        "mean_acc_post_reset": round(mean([r["accuracy"] for r in post]), 2),
        "final_phi": hist[-1]["phi"],
        "meta_used_turns": sum(1 for r in hist if r["used_meta"]),
        "frozen_turns": sum(1 for r in hist if r["frozen"]),
        "writes_committed": hist[-1]["writes_committed"],
        "final_traits": hist[-1]["traits"],
        "trait_divergence_from_A": round(trait_l2(hist[-1]["traits"], hist_A[-1]["traits"]), 4),
    }


def run_main(reality_seq, reset_step, persist_file):
    initial = make_initial_state()
    hist = {"A_STATELESS": [], "B_STORAGE_ONLY": [], "C_PERMAMIND": [], "C_NO_RESET": []}
    state_B = json.loads(json.dumps(initial))
    state_C = json.loads(json.dumps(initial))
    state_N = json.loads(json.dumps(initial))

    for t, reality in enumerate(reality_seq):
        _, rec = step_engine(initial, reality, allow_writes=False)
        hist["A_STATELESS"].append(rec)

        state_B, rec = step_engine(state_B, reality, allow_writes=False)
        hist["B_STORAGE_ONLY"].append(rec)

        if t == reset_step:
            state_C = hard_reset(state_C, persist_file)
        state_C, rec = step_engine(state_C, reality, allow_writes=True)
        hist["C_PERMAMIND"].append(rec)

        state_N, rec = step_engine(state_N, reality, allow_writes=True)
        hist["C_NO_RESET"].append(rec)
    return hist


def main():
    N_STEPS = 80
    RESET_STEP = 40
    PERSIST_FILE = "permamind_demo_state_C.json"
    OUTPUT_FILE = "ab_divergence_results.json"

    reality_seq = generate_reality_sequence(N_STEPS, seed=42)
    hist = run_main(reality_seq, RESET_STEP, PERSIST_FILE)
    if os.path.exists(PERSIST_FILE):
        os.remove(PERSIST_FILE)

    summary = {k: summarize(v, hist["A_STATELESS"], RESET_STEP) for k, v in hist.items()}

    # Does the reset change anything? Compare C against C_NO_RESET step by step.
    identical = all(
        c["gap"] == n["gap"] and c["phi"] == n["phi"] and c["traits"] == n["traits"]
        for c, n in zip(hist["C_PERMAMIND"], hist["C_NO_RESET"])
    )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {"n_steps": N_STEPS, "reset_step": RESET_STEP, "seed": 42},
                "summary": summary,
                "reset_changes_nothing": identical,
                "A": hist["A_STATELESS"],
                "B": hist["B_STORAGE_ONLY"],
                "C": hist["C_PERMAMIND"],
                "C_NO_RESET": hist["C_NO_RESET"],
            },
            f,
            indent=2,
        )

    print("\n=== PermaMind Trajectory Divergence Benchmark ===")
    print(f"Steps: {N_STEPS} | Reset (Cond C): step {RESET_STEP} | LLM calls: 0\n")
    print(f"{'Condition':<16} {'Writes':>7} {'MetaTurns':>10} {'Gap(post)':>10} {'Acc(post)':>10} {'Div vs A':>10}")
    print("-" * 68)
    for k, s in summary.items():
        print(f"{k:<16} {s['writes_committed']:>7} {s['meta_used_turns']:>10} "
              f"{s['mean_gap_post_reset']:>10.4f} {s['mean_acc_post_reset']:>9.2f}% "
              f"{s['trait_divergence_from_A']:>10.4f}")
    print(f"\nC vs C_NO_RESET trajectories identical: {identical}")
    print(f"Full trace written to: {OUTPUT_FILE}\n")


if __name__ == "__main__":
    main()
