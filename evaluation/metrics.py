import numpy as np


def precision_at_k(recommended: list[int], relevant: set[int], k: int = 10) -> float:
    selected = recommended[:k]
    return sum(index in relevant for index in selected) / max(k, 1)


def recall_at_k(recommended: list[int], relevant: set[int], k: int = 10) -> float:
    selected = recommended[:k]
    if not relevant:
        return 0.0
    return sum(index in relevant for index in selected) / len(relevant)


def ndcg_at_k(recommended: list[int], relevant: set[int], k: int = 10) -> float:
    dcg = sum(
        1.0 / np.log2(rank + 2)
        for rank, index in enumerate(recommended[:k])
        if index in relevant
    )
    ideal_count = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(rank + 2) for rank in range(ideal_count))
    return float(dcg / idcg) if idcg else 0.0


def catalog_coverage(recommendations: list[list[int]], catalog_size: int) -> float:
    recommended = {index for ranking in recommendations for index in ranking}
    return len(recommended) / max(catalog_size, 1)


def intra_list_diversity(ranking: list[int], features: np.ndarray) -> float:
    if len(ranking) < 2:
        return 0.0
    distances = []
    vectors = features[np.asarray(ranking)]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    normalized = vectors / np.maximum(norms, 1e-12)
    for i in range(len(normalized)):
        for j in range(i):
            distances.append(float(1 - np.dot(normalized[i], normalized[j])))
    return float(np.mean(distances)) if distances else 0.0
