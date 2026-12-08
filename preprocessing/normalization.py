import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def fit_normalize(features: pd.DataFrame) -> tuple[pd.DataFrame, MinMaxScaler]:
    scaler = MinMaxScaler(feature_range=(0, 1))
    values = scaler.fit_transform(features)
    return pd.DataFrame(values, index=features.index, columns=features.columns), scaler


def normalize_with_scaler(features: dict, columns: list[str], scaler) -> np.ndarray:
    row = np.array([[features[column] for column in columns]], dtype=float)
    if not np.all(np.isfinite(row)):
        raise ValueError("All audio features must be finite numbers.")
    normalized = scaler.transform(row)[0]
    return np.clip(normalized, 0.0, 1.0)
