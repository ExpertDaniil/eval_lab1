"""Целевая функция и границы для варианта 13."""

import numpy as np

DIM = 6
LOW, HIGH = -100.0, 100.0


def salomon(x):
    """Значение для одной точки или для каждой строки массива точек."""
    x = np.asarray(x, dtype=float)
    if x.ndim not in (1, 2) or x.shape[-1] != DIM:
        raise ValueError(f"Точка должна содержать {DIM} координат")
    r = np.linalg.norm(x, axis=-1)
    return 1 - np.cos(2 * np.pi * r) + 0.1 * r
