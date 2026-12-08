import numpy as np
from sklearn.metrics.pairwise import rbf_kernel


def compute_rbf_matrix(features: np.ndarray, gamma: float = 1.0, reference: np.ndarray | None = None) -> np.ndarray:
    if reference is None:
        return rbf_kernel(features, gamma=gamma)
    return rbf_kernel(features, reference, gamma=gamma)
