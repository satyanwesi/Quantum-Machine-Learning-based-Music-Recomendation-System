import numpy as np


def save_kernel_matrix(matrix: np.ndarray, path: str) -> None:
    np.save(path, matrix)


def load_kernel_matrix(path: str) -> np.ndarray:
    return np.load(path)
