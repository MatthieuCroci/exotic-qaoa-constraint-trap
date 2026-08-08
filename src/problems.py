"""Small equal-cardinality MaxCut instances (graph bisection)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit.quantum_info import SparsePauliOp


@dataclass(frozen=True)
class GraphInstance:
    name: str
    n: int
    edges: list[tuple[int, int]]
    target_weight: int  # Hamming weight constraint

    @property
    def m(self) -> int:
        return len(self.edges)


def toy_bisection() -> GraphInstance:
    """6-node irregular graph where the constraint bites.

    Exact numbers (brute force):
      - best unconstrained cut = 8 (often weight ≠ 3)
      - best constrained cut (k=3) = 7
      - feasible cuts range from 4 to 7 — so optimization *inside*
        the feasible set still matters (soft penalties can land on mediocre feasibles).
    """
    edges = [
        (0, 1),
        (0, 3),
        (0, 5),
        (1, 2),
        (1, 4),
        (1, 5),
        (2, 3),
        (2, 4),
        (3, 4),
        (3, 5),
    ]
    return GraphInstance(name="irregular6", n=6, edges=edges, target_weight=3)


def cut_value(bitstring: str, edges: list[tuple[int, int]]) -> int:
    """bitstring is little-endian qiskit style: qubit 0 is rightmost char."""
    bits = [int(b) for b in bitstring[::-1]]
    return sum(1 for i, j in edges if bits[i] != bits[j])


def hamming_weight(bitstring: str) -> int:
    return sum(int(b) for b in bitstring)


def cut_hamiltonian(n: int, edges: list[tuple[int, int]]) -> SparsePauliOp:
    """Maximize cut ≡ minimize H_C = Σ_{(i,j)} (Z_i Z_j - I)/2
    (up to irrelevant global shift). We use H_obj = Σ Z_i Z_j so that
    minimizing <H_obj> maximizes the cut.
    """
    terms: dict[str, float] = {}
    for i, j in edges:
        label = ["I"] * n
        label[i] = "Z"
        label[j] = "Z"
        key = "".join(label)
        terms[key] = terms.get(key, 0.0) + 1.0
    return SparsePauliOp.from_list(list(terms.items()))


def cardinality_penalty_hamiltonian(n: int, target: int) -> SparsePauliOp:
    """Soft constraint: (Σ_i (1-Z_i)/2 - target)^2 expanded in Paulis.

    Let W = Σ_i (I - Z_i)/2. Penalize (W - k)^2.
    """
    # W = n/2 * I - 1/2 Σ Z_i
    # (W - k)^2 = W^2 - 2k W + k^2
    # W^2 = Σ_i (I-Z_i)^2 / 4 + cross terms
    # (I-Z)^2 = 2I - 2Z on single qubit (since Z^2=I)
    # Actually (I - Z_i)/2 is a projector; expand carefully.

    coeffs: dict[str, complex] = {}

    def add(label: str, c: float) -> None:
        coeffs[label] = coeffs.get(label, 0.0) + c

    identity = "I" * n
    # W = sum_i (I - Z_i)/2
    # Expand (W - k)^2 = sum_i sum_j <e_i, e_j> where e_i = (I-Z_i)/2
    # Diagonal i=j: e_i^2 = e_i = (I-Z_i)/2
    # Off diag i<j: 2 e_i e_j = 2*(I-Z_i)(I-Z_j)/4 = (I - Z_i - Z_j + Z_i Z_j)/2

    k = target
    # From sum_i e_i:
    for i in range(n):
        add(identity, 0.5)
        lab = ["I"] * n
        lab[i] = "Z"
        add("".join(lab), -0.5)

    # Better: build W as SparsePauliOp then square numerically via composition.
    w_terms = [(identity, n / 2.0)]
    for i in range(n):
        lab = ["I"] * n
        lab[i] = "Z"
        w_terms.append(("".join(lab), -0.5))
    W = SparsePauliOp.from_list(w_terms)
    Wmk = (W - SparsePauliOp.from_list([(identity, float(k))])).simplify()
    return (Wmk @ Wmk).simplify()


def brute_force_optima(inst: GraphInstance) -> dict:
    """Exact reference: best cut with / without cardinality constraint."""
    n = inst.n
    best_unconst = -1
    best_const = -1
    unconst_examples = []
    const_examples = []
    for x in range(2**n):
        bits = format(x, f"0{n}b")
        # our cut_value expects qiskit little-endian string; use reverse of big-endian
        bs = bits[::-1]  # store as qiskit: qubit0 rightmost = last char of bits? 
        # Define consistently: bitstring[i] is qubit i as '0'/'1' string of length n left=qubit0
        bit_list = [(x >> i) & 1 for i in range(n)]
        s = "".join(str(b) for b in bit_list)  # index 0 = qubit 0
        # cut_value above assumed qiskit reverse — redefine local
        cut = sum(1 for i, j in inst.edges if bit_list[i] != bit_list[j])
        w = sum(bit_list)
        if cut > best_unconst:
            best_unconst = cut
            unconst_examples = [s]
        elif cut == best_unconst:
            unconst_examples.append(s)
        if w == inst.target_weight:
            if cut > best_const:
                best_const = cut
                const_examples = [s]
            elif cut == best_const:
                const_examples.append(s)
    return {
        "best_unconstrained_cut": best_unconst,
        "best_constrained_cut": best_const,
        "unconstrained_examples": unconst_examples[:4],
        "constrained_examples": const_examples[:4],
        "unconstrained_often_infeasible": any(
            sum(int(c) for c in s) != inst.target_weight for s in unconst_examples
        ),
    }


def cut_of_bitlist(bit_list: list[int], edges: list[tuple[int, int]]) -> int:
    return sum(1 for i, j in edges if bit_list[i] != bit_list[j])
