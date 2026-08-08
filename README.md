# Exotic QAOA: The Soft-Penalty Trap

Accessible, but not tutorial-bland: **equal-cardinality MaxCut** (graph bisection) and why naive constrained QAOA struggles.

## The problem

Industrial optimization almost always has **constraints**. Vanilla QAOA does not.

A common fix is a **soft penalty**:

\[
H = H_{\mathrm{cut}} + \lambda\,(W - k)^2
\]

Raise \(\lambda\) → more feasible samples, but the objective landscape warps and cut quality drops. That tension is the “penalty trap.”

A more exotic (still readable) alternative: put the constraint in the **mixer** — prepare a Hamming-weight-\(k\) subspace and use a **ring XY mixer** (`XX+YY`), which preserves cardinality.

## What this repo compares

| Method | Idea | What usually happens |
|--------|------|----------------------|
| Vanilla X-QAOA | Ignore constraint | Good cuts, often **infeasible** |
| Soft-penalty X-QAOA | Add \(\lambda(W-k)^2\) | Feasibility ↑, quality ↓ as \(\lambda\) grows |
| XY-mixer QAOA | Hard constraint in circuit | Always feasible; different circuit cost |

Instance: 6-node irregular graph, target weight \(k=3\), QAOA depth \(p=2\).

Exact reference: unconstrained optimum cut \(=8\) (often infeasible); best
feasible cut \(=7\); feasible cuts range \(4\)–\(7\).

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_demo.py
```

Results land in `results/penalty_trap.json`.

## Typical outcome (this instance)

- Vanilla / weak‑λ penalties: substantial **infeasible mass**; mediocre feasible cuts.
- Stronger λ: can help objective *sometimes*, but feasibility is **not guaranteed** and the landscape is λ‑dependent (fragile).
- XY‑mixer: **feasibility = 1** by construction, competitive approximation to the constrained optimum.

That fragility under soft constraints is the “problem” — and the motivation for constraint‑aware QAOA.

## License

MIT
