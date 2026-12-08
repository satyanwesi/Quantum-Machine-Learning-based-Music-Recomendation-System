import numpy as np


def top_k(scores: np.ndarray, k: int = 10) -> list[int]:
    order = np.argsort(-scores)
    order = [int(index) for index in order if np.isfinite(scores[index])]
    return order[:k]
