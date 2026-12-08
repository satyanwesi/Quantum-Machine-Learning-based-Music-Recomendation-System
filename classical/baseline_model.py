import numpy as np
from sklearn.metrics.pairwise import rbf_kernel


def rbf_similarity(features: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    return rbf_kernel(features, gamma=gamma)
