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
