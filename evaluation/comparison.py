from __future__ import annotations


def timing_summary(quantum_seconds: float, circuit_depth: int, shots: int | None) -> dict:
    return {
        "Quantum kernel runtime (s)": round(quantum_seconds, 4),
        "Circuit depth": circuit_depth,
        "Measurement shots": "Exact state" if shots is None else shots,
    }
