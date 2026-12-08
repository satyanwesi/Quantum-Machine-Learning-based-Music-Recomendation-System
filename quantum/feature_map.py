import pennylane as qml
import numpy as np


def feature_map(features: np.ndarray, scaling: float = np.pi, entangle: bool = True):
    features = np.asarray(features, dtype=float).reshape(-1)
    if features.size != 4:
        raise ValueError("The initial quantum feature map requires exactly 4 features.")
    if not np.all(np.isfinite(features)):
        raise ValueError("Quantum features must be finite numbers.")
    for i, value in enumerate(features):
        qml.RY(scaling * float(value), wires=i)
        qml.RZ(scaling * float(value) / 2.0, wires=i)
    if entangle:
        for i in range(3):
            qml.CNOT(wires=[i, i + 1])


def circuit_description(features: np.ndarray | None = None) -> str:
    values = None
    if features is not None:
        values = np.asarray(features, dtype=float).reshape(-1)
        if values.size != 4:
            raise ValueError("The initial quantum feature map requires exactly 4 features.")

    qubits = []
    for i in range(4):
        if values is None:
            angle = "pi*x" + str(i)
            phase = "pi*x" + str(i) + "/2"
        else:
            angle = f"{np.pi * values[i]:.3f}"
            phase = f"{np.pi * values[i] / 2:.3f}"
        qubits.append(f"RY({angle}) RZ({phase}) -> qubit {i}")

    lines = [
        "|0000>",
        *qubits,
        "CNOT(0,1) - CNOT(1,2) - CNOT(2,3)",
    ]
    return "\n".join(lines)
