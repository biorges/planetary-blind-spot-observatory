"""NDVI with explicit arithmetic safeguards."""
import numpy as np


def ndvi(red: np.ndarray, nir: np.ndarray, epsilon: float = 1e-9) -> np.ndarray:
    """(nir - red) / (nir + red + epsilon), float32.

    epsilon prevents division by zero on spectrally flat pixels; its effect on
    valid vegetated/soil pixels is negligible (denominator >> 1e-9).
    """
    r = red.astype("float32")
    n = nir.astype("float32")
    return (n - r) / (n + r + epsilon)
