## Architecture: Two-Layer Decoupling

PermaMind separates **inference** (stateless language generation) from **agency** (persistent, history-dependent state).

- **Layer 1 — Stateless Inference Interface:** Any external LLM API call is a temporary pass-through. It receives a serialized snapshot of the agent's current state for one turn and returns text. It does not own memory, identity, or historical accumulation.
- **Layer 2 — PermaMind Persistent State Engine:** Internal parameters (`curiosity`, `stability`, `vigilance`, `learned_cycles`, and regulatory rules) update through experience-dependent commits (`S_{t+1} = F(S_t, E_t)`). Changes survive session/process resets and alter how subsequent inputs are evaluated.

## Reproducible Benchmark: 3-Condition Trajectory Divergence

Run `python permamind_ab_demo.py` (pure Python standard library, zero external dependencies). All three conditions share the exact same initial state and deterministic 80-step cyclic `reality` sequence (`seed=42`). Condition C undergoes a simulated hard process reset (dump to disk → wipe memory → reload from disk) at step 40.

| Condition | Writes | MetaTurns | Gap (post-reset) | Acc (post-reset) | Trait Div vs A | Final Phi |
|---|---:|---:|---:|---:|---:|---:|
| `A_STATELESS` | 0 | 0 | 0.2156 | 78.44% | 0.0000 | 0.4792 |
| `B_STORAGE_ONLY` | 0 | 0 | 0.2156 | 78.44% | 0.0000 | 0.4792 |
| `C_PERMAMIND` | **80** | **32** | **0.1948** | **80.52%** | **0.0168** | **0.8368** |

**What this demonstrates:**
1. **Persistence ≠ Adaptation:** `B_STORAGE_ONLY` matches `A_STATELESS` identically (`0.0000` divergence). Storage alone changes nothing without committed updates.
2. **Continuity Across Resets:** `C_PERMAMIND` retains its committed writes and learned directional model across the forced process restart at step 40, improving post-reset accuracy (`+2.08%`) and reducing gap (`-0.0208`) with zero LLM calls.
3. **Scope:** This experiment establishes the architectural and continuity claims computationally. Whether this organization produces subjective experience remains a separate, open interpretive postulate.
