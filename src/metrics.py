"""Metrics for constrained QAOA demos."""

from __future__ import annotations

from src.problems import cut_of_bitlist


def evaluate_distribution(
    probs: dict[str, float],
    edges: list[tuple[int, int]],
    target_weight: int,
    best_constrained_cut: int,
) -> dict:
    feas = 0.0
    exp_cut = 0.0
    exp_cut_feas = 0.0
    for s, pr in probs.items():
        bits = [int(c) for c in s]
        cut = cut_of_bitlist(bits, edges)
        w = sum(bits)
        exp_cut += pr * cut
        if w == target_weight:
            feas += pr
            exp_cut_feas += pr * cut

    approx = exp_cut_feas / best_constrained_cut if best_constrained_cut else float("nan")
    return {
        "feasibility": feas,
        "expected_cut_all": exp_cut,
        "expected_cut_feasible_mass": exp_cut_feas,
        "conditional_cut_if_feasible": (exp_cut_feas / feas) if feas > 1e-12 else float("nan"),
        "approx_ratio_vs_constrained_opt": approx,
    }
