"""Операторы вещественного генетического алгоритма."""

import numpy as np

from .salomon import LOW, HIGH


def select_parents(rng, population, values, tournament_size):
    """Для каждого потомка проводим два турнира с возвращением."""
    n = len(population)
    candidates = rng.integers(0, n, size=(2, n, tournament_size))
    # Сначала находим позицию победителя в турнире, затем его номер в популяции.
    positions = values[candidates].argmin(axis=2, keepdims=True)
    winners = np.take_along_axis(candidates, positions, axis=2)[:, :, 0]
    return population[winners]


def crossover(rng, a, b):
    """Один случайный вес на пару родителей, общий для всех её координат."""
    weight = rng.random((len(a), 1))
    return weight * a + (1 - weight) * b


def mutate(rng, children, probability, sigma):
    mask = rng.random(children.shape) < probability
    noise = rng.normal(0, sigma, size=children.shape)
    return np.clip(children + mask * noise, LOW, HIGH)


def preserve_elite(population, values, children, scores):
    """Сохраняем лидера без дополнительного вычисления целевой функции."""
    best = values.argmin()
    worst = scores.argmax()
    if values[best] < scores[worst]:
        children[worst] = population[best]
        scores[worst] = values[best]
