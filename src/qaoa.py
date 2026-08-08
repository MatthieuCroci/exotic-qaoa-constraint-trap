"""QAOA circuits: vanilla X-mixer vs ring XY-mixer (cardinality-preserving)."""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp, Statevector


def cost_layer(qc: QuantumCircuit, gamma, edges: list[tuple[int, int]]) -> None:
    for i, j in edges:
        qc.cx(i, j)
        qc.rz(2 * gamma, j)
        qc.cx(i, j)


def x_mixer(qc: QuantumCircuit, beta) -> None:
    for q in range(qc.num_qubits):
        qc.rx(2 * beta, q)


def apply_xx_yy(qc: QuantumCircuit, i: int, j: int, beta) -> None:
    """Apply exp(-i β (X_i X_j + Y_i Y_j)). Preserves Hamming weight."""
    qc.rxx(2 * beta, i, j)
    qc.ryy(2 * beta, i, j)


def prepare_weight_subspace(qc: QuantumCircuit, k: int) -> None:
    """Uniform superposition over computational basis states of Hamming weight k."""
    n = qc.num_qubits
    amps = np.zeros(2**n, dtype=complex)
    for x in range(2**n):
        if bin(x).count("1") == k:
            amps[x] = 1.0
    amps /= np.linalg.norm(amps)
    qc.initialize(amps, range(n))


def build_qaoa_x(
    n: int,
    edges: list[tuple[int, int]],
    p: int,
) -> tuple[QuantumCircuit, ParameterVector, ParameterVector]:
    gammas = ParameterVector("γ", p)
    betas = ParameterVector("β", p)
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.h(q)
    for layer in range(p):
        cost_layer(qc, gammas[layer], edges)
        x_mixer(qc, betas[layer])
    return qc, gammas, betas


def build_qaoa_xy(
    n: int,
    edges: list[tuple[int, int]],
    p: int,
    k: int,
) -> tuple[QuantumCircuit, ParameterVector, ParameterVector]:
    gammas = ParameterVector("γ", p)
    betas = ParameterVector("β", p)
    qc = QuantumCircuit(n)
    prepare_weight_subspace(qc, k)
    for layer in range(p):
        cost_layer(qc, gammas[layer], edges)
        for i in range(n):
            apply_xx_yy(qc, i, (i + 1) % n, betas[layer])
    return qc, gammas, betas


def bind(qc: QuantumCircuit, gammas: ParameterVector, betas: ParameterVector, params: np.ndarray):
    p = len(gammas)
    mapping = {gammas[i]: float(params[i]) for i in range(p)}
    mapping.update({betas[i]: float(params[p + i]) for i in range(p)})
    return qc.assign_parameters(mapping)


def expectation(qc: QuantumCircuit, h: SparsePauliOp) -> float:
    sv = Statevector.from_instruction(qc)
    return float(np.real(sv.expectation_value(h)))


def sample_probs(qc: QuantumCircuit) -> dict[str, float]:
    """Probabilities with qubit 0 as leftmost character."""
    sv = Statevector.from_instruction(qc)
    probs = sv.probabilities_dict()
    out: dict[str, float] = {}
    for key, pr in probs.items():
        if pr < 1e-12:
            continue
        left = key[::-1]
        out[left] = out.get(left, 0.0) + float(pr)
    return out
