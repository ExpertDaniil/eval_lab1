"""Генетический алгоритм и случайный поиск с общим бюджетом."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from .operators import crossover, mutate, preserve_elite, select_parents
from .salomon import DIM, LOW, HIGH, salomon


@dataclass(frozen=True)
class Config:
    population_size: int
    generations: int  # включая начальную популяцию
    tournament_size: int
    mutation_probability: float
    sigma_start: float
    sigma_end: float
    first_seed: int
    runs: int

    def __post_init__(self):
        integers = (self.population_size, self.generations, self.tournament_size,
                    self.first_seed, self.runs)
        if any(type(x) is not int for x in integers):
            raise ValueError("Размеры, номера и число запусков должны быть целыми")
        if self.population_size < 30 or self.generations < 3:
            raise ValueError("Нужно минимум 30 особей и 3 поколения для сравнения")
        if not 1 <= self.tournament_size <= self.population_size:
            raise ValueError("Проверьте размер турнира")
        if not 0 <= self.mutation_probability <= 1:
            raise ValueError("Вероятность мутации должна быть в [0, 1]")
        if not 0 < self.sigma_end <= self.sigma_start or not isfinite(self.sigma_start):
            raise ValueError("Нужно 0 < sigma_end ≤ sigma_start < ∞")
        if self.first_seed < 0 or self.runs < 1:
            raise ValueError("Нужны неотрицательный seed и хотя бы один запуск")

    @property
    def budget(self):
        return self.population_size * self.generations


def mutation_scale(cfg, generation, decay):
    """Для поколений 1 ... G−1 уменьшаем σ по геометрической прогрессии."""
    if not decay:
        return cfg.sigma_start
    progress = (generation - 1) / (cfg.generations - 2)
    return cfg.sigma_start * (cfg.sigma_end / cfg.sigma_start) ** progress


def run_ga(cfg, seed, decay=False):
    rng = np.random.default_rng(seed)
    pop = rng.uniform(LOW, HIGH, (cfg.population_size, DIM))
    values = salomon(pop)
    history = [values.min()]

    for generation in range(1, cfg.generations):
        a, b = select_parents(rng, pop, values, cfg.tournament_size)
        children = crossover(rng, a, b)
        sigma = mutation_scale(cfg, generation, decay)
        children = mutate(rng, children, cfg.mutation_probability, sigma)
        scores = salomon(children)
        preserve_elite(pop, values, children, scores)
        pop, values = children, scores
        history.append(values.min())

    return np.array(history), pop[values.argmin()].copy()


def run_random(cfg, seed):
    """Группируем независимые точки в блоки для сравнения по числу оценок."""
    rng = np.random.default_rng(seed)
    points = rng.uniform(LOW, HIGH, (cfg.budget, DIM))
    values = salomon(points)
    block_minima = values.reshape(cfg.generations, cfg.population_size).min(axis=1)
    return np.minimum.accumulate(block_minima), points[values.argmin()].copy()
