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
```

Runs in about a fifth of a second. Results are also saved to `ab_divergence_results.json` for step-by-step inspection.

## Setup

80 deterministic steps (seed 42), identical across every condition. The input repeats a 20-step pattern with small noise.

| Condition | Persistence | Writes | Purpose |
|---|---|---|---|
| A_STATELESS | Off | Off | Baseline: state resets every turn |
| B_STORAGE_ONLY | On | Off | Sanity check: storage without adaptation |
| C_PERMAMIND | On | On | Full engine, with a dump-and-reload reset at step 40 |
| C_NO_RESET | On | On | Control: same as C, never reset |

## Results

Gap and accuracy are averaged over steps 40–79.

| Condition | Writes | Meta turns | Gap | Accuracy | Trait divergence vs A |
|---|---|---|---|---|---|
| A_STATELESS | 0 | 0 | 0.2156 | 78.44% | 0.0000 |
| B_STORAGE_ONLY | 0 | 0 | 0.2156 | 78.44% | 0.0000 |
| C_PERMAMIND | 80 | 32 | 0.1948 | 80.52% | 0.0168 |
| C_NO_RESET | 80 | 32 | 0.1948 | 80.52% | 0.0168 |

The script also prints `C vs C_NO_RESET trajectories identical: True`.

## What this shows

- With writes enabled, the engine's predictions improve (gap 0.2156 → 0.1948, accuracy up 2.08 points) and its traits drift away from the baseline.
- The learned model begins influencing predictions (32 meta turns). With writes off it never does.
- Reloading state from disk at step 40 makes no difference to the trajectory. C and C_NO_RESET match at every step.
- None of this depends on an LLM, a context window, or weight updates.

## What this does not show

- **A vs. B is identical by construction.** Both disable writes, so B is a sanity check, not a finding.
- **The reset is a weak test.** The engine already copies its state through JSON on every step, so a disk reload adds almost nothing. A stronger test would restart a separate OS process.
- **The task contains the answer.** The input has a 20-step period and the learner is hardcoded to `cycle_length=20`. It is not discovering the structure.
- **The "no write" path never fires.** All 80 steps committed. I tried bursts of extreme outliers and none exceeded the engine's freeze threshold on this stream, so the case where input produces no state change is not exercised here.
- **No LLM is attached.** Whether this state layer changes an LLM's behavior is a separate experiment. The [ThermoMind SDK demos](https://github.com/nile-green-ai/thermomind-continuity) test memory recall with an LLM attached. That is a different claim from this benchmark's adaptation result.
- **Subjective experience is not addressed.** That is an open question this benchmark cannot speak to.

## Output file

`ab_divergence_results.json` holds the configuration, per-condition summaries, and the full step-by-step trace for A, B, C, and C_NO_RESET.

## Author

Nile Green, independent researcher, founder of PermaMind AI Research

- Portfolio: nilegreen.dev
- GitHub: github.com/nile-green-ai
- X: @permamind

## License

MIT (code and documentation). See `LICENSE`.
