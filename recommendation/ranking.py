import numpy as np


def weighted_scores(matrix: np.ndarray, liked_indices: list[int], exclude_indices: list[int] | None = None) -> np.ndarray:
    if not liked_indices:
        return np.zeros(matrix.shape[0])
    scores = matrix[:, liked_indices].mean(axis=1)
    scores = scores.astype(float)
    for index in exclude_indices or []:
        scores[index] = -np.inf
    return scores


def external_profile_scores(
    catalog_features: np.ndarray,
    profile_vector: np.ndarray,
    similarity_matrix,
    exclude_indices: list[int] | None = None,
) -> np.ndarray:
    profile_vector = np.asarray(profile_vector, dtype=float).reshape(1, -1)
    similarities = np.asarray(similarity_matrix(catalog_features, reference=profile_vector)).reshape(-1)
    scores = similarities.astype(float)
    for index in exclude_indices or []:
        scores[index] = -np.inf
    return scores
