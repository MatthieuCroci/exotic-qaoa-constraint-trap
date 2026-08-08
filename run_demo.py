#!/usr/bin/env python3
"""
Exotic-but-accessible QAOA demo: the soft-penalty trap.

Problem
-------
Equal-cardinality MaxCut (graph bisection): maximize cut *and* keep
Hamming weight = n/2. Industrial problems almost always have constraints;
vanilla QAOA does not.

Three approaches compared
-------------------------
1) Vanilla QAOA (X-mixer)          — ignores the constraint
2) Soft-penalty QAOA (X-mixer)     — H = H_obj + λ (W - k)^2
3) XY-mixer QAOA in weight subspace — constraint hard-wired into the circuit

The interesting failure mode: for soft penalties, raising λ improves
feasibility but degrades cut quality (and the landscape gets nasty).
That tension is exactly why constraint-aware mixers / FlexQAOA-style
ideas exist.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from src.metrics import evaluate_distribution
from src.problems import (
    brute_force_optima,
    cardinality_penalty_hamiltonian,
    cut_hamiltonian,
    toy_bisection,
)
from src.qaoa import bind, build_qaoa_x, build_qaoa_xy, expectation, sample_probs


def optimize_qaoa(qc, gammas, betas, hamiltonian, seed: int = 0, restarts: int = 10):
    p = len(gammas)
    rng = np.random.default_rng(seed)
    best_x, best_val = None, np.inf
    for _ in range(restarts):
        x0 = rng.uniform(0, 2 * np.pi, size=2 * p)

        def cost(x):
            circ = bind(qc, gammas, betas, x)
            return expectation(circ, hamiltonian)

        res = minimize(cost, x0, method="COBYLA", options={"maxiter": 200})
        if res.fun < best_val:
            best_val, best_x = float(res.fun), res.x
    return best_x, best_val


def main() -> None:
    inst = toy_bisection()
    optima = brute_force_optima(inst)
    print("=== Instance ===")
    print(f"{inst.name}: n={inst.n}, edges={inst.m}, target weight k={inst.target_weight}")
    print(f"Best unconstrained cut: {optima['best_unconstrained_cut']}")
    print(f"Best constrained cut:   {optima['best_constrained_cut']}")
    print(f"Unconstrained optima often infeasible? {optima['unconstrained_often_infeasible']}")
    print(f"Example unconstrained optima: {optima['unconstrained_examples']}")
    print(f"Example constrained optima:   {optima['constrained_examples']}")

    h_obj = cut_hamiltonian(inst.n, inst.edges)
    h_pen = cardinality_penalty_hamiltonian(inst.n, inst.target_weight)
    p = 2

    rows = []

    # 1) Vanilla X-mixer, no penalty
    qc, gammas, betas = build_qaoa_x(inst.n, inst.edges, p)
    x, _ = optimize_qaoa(qc, gammas, betas, h_obj, seed=1)
    probs = sample_probs(bind(qc, gammas, betas, x))
    stats = evaluate_distribution(
        probs, inst.edges, inst.target_weight, optima["best_constrained_cut"]
    )
    row = {"method": "vanilla_x_qaoa", "lambda": 0.0, **stats}
    rows.append(row)
    print("\n=== Vanilla X-QAOA (no constraint) ===")
    print(json.dumps(row, indent=2))

    # 2) Soft-penalty sweep — the trap
    print("\n=== Soft-penalty X-QAOA (the trap) ===")
    for lam in [0.5, 2.0, 8.0, 20.0]:
        h = (h_obj + lam * h_pen).simplify()
        qc, gammas, betas = build_qaoa_x(inst.n, inst.edges, p)
        x, _ = optimize_qaoa(qc, gammas, betas, h, seed=2 + int(lam))
        probs = sample_probs(bind(qc, gammas, betas, x))
        stats = evaluate_distribution(
            probs, inst.edges, inst.target_weight, optima["best_constrained_cut"]
        )
        row = {"method": "soft_penalty_x_qaoa", "lambda": lam, **stats}
        rows.append(row)
        print(
            f"λ={lam:5.1f}  feas={stats['feasibility']:.3f}  "
            f"E[cut|feas]={stats['conditional_cut_if_feasible']:.3f}  "
            f"approx={stats['approx_ratio_vs_constrained_opt']:.3f}"
        )

    # 3) XY-mixer in weight subspace
    qc, gammas, betas = build_qaoa_xy(inst.n, inst.edges, p, inst.target_weight)
    x, _ = optimize_qaoa(qc, gammas, betas, h_obj, seed=7)
    probs = sample_probs(bind(qc, gammas, betas, x))
    stats = evaluate_distribution(
        probs, inst.edges, inst.target_weight, optima["best_constrained_cut"]
    )
    row = {"method": "xy_mixer_qaoa", "lambda": None, **stats}
    rows.append(row)
    print("\n=== XY-mixer QAOA (hard constraint in circuit) ===")
    print(json.dumps(row, indent=2))

    out = Path("results")
    out.mkdir(exist_ok=True)
    payload = {"instance": inst.name, "optima": optima, "results": rows}
    (out / "penalty_trap.json").write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {out / 'penalty_trap.json'}")
    print(
        "\nTakeaway: soft penalties force a trade-off (feasibility ↑, cut quality ↓). "
        "Constraint-aware mixers avoid that trap — at the cost of a harder circuit."
    )


if __name__ == "__main__":
    main()
