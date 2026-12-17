# PermaMind — 3-Condition Trajectory Divergence Benchmark

A minimal, zero-dependency Python reproduction demonstrating that **persistent, experience-dependent state commits** produce measurable continuity and trajectory divergence across forced process resets—independently of any LLM API, memory window, or model weight updates.

> **IP / Scope Note:** This repository contains an isolated public benchmark extracted from the core state-update math. The production PermaMind backend (`app.py`, database layer, regulatory rules, and multi-agent orchestration) remains private and proprietary.

---

## Architecture: Two-Layer Decoupling

PermaMind separates **inference** (stateless language generation) from **agency** (persistent, history-dependent state):

- **Layer 1 — Stateless Inference Interface:** Any external LLM API call is a temporary pass-through. It receives a serialized snapshot of the agent's current state for one turn and returns text. It does not own memory, identity, or historical accumulation.
- **Layer 2 — PermaMind Persistent State Engine:** Internal parameters (`curiosity`, `stability`, `vigilance`, `learned_cycles`, and regulatory rules) update through experience-dependent commits (`S_{t+1} = F(S_t, E_t)`). Changes survive session/process resets and alter how subsequent inputs are evaluated.

**Key distinction:** *Permanent Write Access (PWA)* is the architectural capability to commit persistent changes; an actual committed write occurs only when update conditions are met.

---

## Reproducible Benchmark

Run locally or in any browser-based Python compiler (pure Python standard library, zero external packages required):

```bash
python permamind_ab_demo.py

Experimental Setup
 * Steps: 80 deterministic cyclic reality observations (seed=42), shared identically across all three conditions.
 * Hard Reset: Condition C_PERMAMIND dumps its state to disk, clears in-memory state, and reloads from disk at step 40.
 * LLM Calls: 0 across all conditions (isolating the state engine from any model memory).
Conditions
| Condition | Persistence | Experience-Dependent Writes | Purpose |
|---|---|---|---|
| A_STATELESS | Off | Off | Stateless baseline (resets every turn) |
| B_STORAGE_ONLY | On | Off | Separates having storage from adaptation |
| C_PERMAMIND | On | On | Full active state engine + hard reset at step 40 |
Verified Results (196 ms runtime)
| Condition | Writes | MetaTurns | Gap (post-reset) | Acc (post-reset) | Trait Div vs A | Final Phi |
|---|---|---|---|---|---|---|
| A_STATELESS | 0 | 0 | 0.2156 | 78.44% | 0.0000 | 0.4792 |
| B_STORAGE_ONLY | 0 | 0 | 0.2156 | 78.44% | 0.0000 | 0.4792 |
| C_PERMAMIND | 80 | 32 | 0.1948 | 80.52% | 0.0168 | 0.8368 |
Outputs are also written to ab_divergence_results.json for turn-by-turn inspection.
Three-Tier Claim Structure
 * Architectural Claim (Demonstrated): PermaMind maintains durable, experience-dependent internal state decoupled from any stateless LLM.
 * Continuity Claim (Demonstrated): B_STORAGE_ONLY matches A_STATELESS identically (0.0000 divergence). Only C_PERMAMIND—with committed writes enabled—diverges (0.0168 L2 trait distance), activates its learned directional model (32 turns), and improves post-reset accuracy (+2.08%) across a forced restart.
 * Phenomenological Postulate (Open): Whether this kind of persistent, self-modifying organization produces subjective experience remains a separate, open interpretive postulate—not a claim established by this benchmark.
Note on Persistence: Durable software writes (persisting across ordinary session or process resets) are distinct from overwrite-restricted ledgers and physically irreversible processes.
Author & Related Work
Nile Green — Independent Researcher, Founder of PermaMind AI Research
 * Portfolio: nilegreen.dev
 * GitHub: github.com/nile-green-ai
 * X: @permamind
 * License: MIT (benchmark script & documentation)

