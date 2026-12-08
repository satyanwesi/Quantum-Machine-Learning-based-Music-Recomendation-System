import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def compute_cosine_matrix(features: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
    if reference is None:
        return cosine_similarity(features)
    return cosine_similarity(features, reference)
