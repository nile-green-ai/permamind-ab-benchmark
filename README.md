# PermaMind — Trajectory Divergence Benchmark

A small, zero-dependency Python benchmark. It tests one thing: does a state engine whose parameters update from experience behave differently from the same engine with updates switched off, and does that learned state survive a restart?

No LLM is involved. Everything runs on the Python standard library.

## Why this matters

Most "AI memory" works by pasting old text back into the prompt. The model itself never changes. PermaMind separates the two jobs:

- **Layer 1: stateless inference.** An LLM call is a pass-through. It receives a snapshot of the agent's state for one turn and returns text. It owns no memory or identity.
- **Layer 2: persistent state engine.** Parameters (`curiosity`, `stability`, `vigilance`, learned cycles, regulatory rules) update through experience, `S_{t+1} = F(S_t, E_t)`, and are stored outside the model.

This repo tests Layer 2 on its own. It shows that adaptation can live in the state, not in a model or a context window.

*Permanent Write Access (PWA)* means the architecture is able to commit changes. An actual write happens only when the update conditions are met.

> **Scope:** this is an isolated public benchmark of the core state-update math. The production PermaMind backend is private.

## Run it

```bash
python permamind_ab_demo.py

Runs in about a fifth of a second. Results are also saved to ab_divergence_results.json for step-by-step inspection.
Setup
100 deterministic steps, identical across every condition, including:
 * Hard reset: dump-and-reload at step 40 (C_PERMAMIND only)
 * Regime shift: period changes from p17 to p11 at step 50
 * Outliers: injected at steps 35, 36, 37
| Condition | Persistence | Writes | Purpose |
|---|---|---|---|
| A_STATELESS | Off | Off | Baseline: state resets every turn |
| B_STORAGE_ONLY | On | Off | Sanity check: storage without adaptation |
| C_PERMAMIND | On | On | Full engine, with a dump-and-reload reset at step 40 |
| C_NO_RESET | On | On | Control: same as C, never reset |
Results (v4)
Gap and accuracy are averaged over post-reset steps.
| Condition | Writes | Frozen | Meta | Gap (post) | Acc (post) | Div vs A |
|---|---|---|---|---|---|---|
| A_STATELESS | 0 | 3 | 0 | 0.2160 | 78.40% | 0.0000 |
| B_STORAGE_ONLY | 0 | 3 | 0 | 0.2160 | 78.40% | 0.0000 |
| C_PERMAMIND | 97 | 3 | 1 | 0.2143 | 78.56% | 0.0101 |
| C_NO_RESET | 97 | 3 | 1 | 0.2143 | 78.56% | 0.0101 |
 * C vs C_NO_RESET trajectories identical: True
 * Final detected period (Cond C): 11
 * B internal-state divergence vs A: phi_div=0.3420, self_div=0.9106
What this shows
 * Writes produce measurable divergence: With writes enabled, C_PERMAMIND logs 97 committed writes, diverges from the baseline (0.0101), slightly improves post-reset gap (0.2160 → 0.2143) and accuracy (78.40% → 78.56%), and begins activating its learned model (1 meta turn).
 * The freeze gate works: All 3 outlier steps (35, 36, 37) triggered the freeze gate across every condition, exercising the "no write" path (97 writes out of 100 steps).
 * Period tracking adapts to regime shifts: After shifting from p17 to p11 at step 50, C recovered the exact new period (11).
 * Storage without writes ≠ behavioral adaptation: B_STORAGE_ONLY drifted internally from A (phi_div=0.3420, self_div=0.9106), yet with writes disabled, its behavioral trajectory stayed identical to A_STATELESS (0.0000 divergence).
 * Reset invariance holds: Reloading state from disk at step 40 makes no difference to the trajectory (C and C_NO_RESET match identically).
 * Zero LLM dependency: None of this depends on an LLM, a context window, or weight updates.
What this does not show
 * A vs. B behavioral outputs are identical by construction. Both disable writes, so B is a sanity check on storage vs. adaptation, not a standalone finding.
 * The reset is a weak test. The engine already copies its state through JSON on every step, so a disk reload adds almost nothing. A stronger test would restart a separate OS process.
 * No LLM is attached. Whether this state layer changes an LLM's behavior is a separate experiment. The ThermoMind SDK demos test memory recall with an LLM attached. That is a different claim from this benchmark's adaptation result.
 * Subjective experience is not addressed. That is an open question this benchmark cannot speak to.
Output file
ab_divergence_results.json holds the configuration, per-condition summaries, and the full step-by-step trace for A, B, C, and C_NO_RESET.
Author
Nile Green, independent researcher, founder of PermaMind AI Research
 * Portfolio: nilegreen.dev
 * GitHub: github.com/nile-green-ai
 * X: @permamind
License
MIT (code and documentation). See LICENSE.
