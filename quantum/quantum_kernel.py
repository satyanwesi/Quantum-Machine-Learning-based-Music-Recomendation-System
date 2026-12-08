import time
import numpy as np
import pennylane as qml
from quantum.feature_map import feature_map


class QuantumFidelityKernel:
    def __init__(self, qubits: int = 4, shots: int | None = None):
        if qubits != 4:
            raise ValueError("This prototype feature map uses 4 qubits.")
        self.qubits = qubits
        self.shots = shots
        self.backend = "default.qubit"
        self.device = qml.device(self.backend, wires=qubits, shots=shots)

    def fidelity(self, a: np.ndarray, b: np.ndarray) -> float:
        a = np.asarray(a, dtype=float).reshape(-1)
        b = np.asarray(b, dtype=float).reshape(-1)
        if a.size != self.qubits or b.size != self.qubits:
            raise ValueError(f"Fidelity inputs must contain exactly {self.qubits} features.")
        if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
            raise ValueError("Fidelity inputs must be finite numbers.")

        @qml.qnode(self.device)
        def circuit():
            feature_map(a)
            qml.adjoint(feature_map)(b, entangle=True)
            return qml.probs(wires=range(self.qubits))

        probabilities = circuit()
        return float(np.clip(probabilities[0], 0.0, 1.0))

    def matrix(self, features: np.ndarray) -> tuple[np.ndarray, float]:
        features = np.asarray(features, dtype=float)
        start = time.perf_counter()
        matrix = np.zeros((len(features), len(features)), dtype=float)
        for i in range(len(features)):
            matrix[i, i] = 1.0
            for j in range(i):
                value = self.fidelity(features[i], features[j])
                matrix[i, j] = value
                matrix[j, i] = value
        elapsed = time.perf_counter() - start
        return matrix, elapsed
