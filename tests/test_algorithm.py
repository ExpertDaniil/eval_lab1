"""Проверки операторов, бюджета, воспроизводимости и сохранения результатов."""

import csv
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src.experiments import run_series, save_results, summary
from src.genetic_algorithm import Config, mutation_scale, run_ga, run_random
from src.operators import crossover, mutate, preserve_elite, select_parents
from src.salomon import DIM, LOW, HIGH, salomon

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = Config(**json.loads((ROOT / "config.json").read_text(encoding="utf-8")))
SHORT = replace(DEFAULT, generations=8, runs=2)


class FunctionTests(unittest.TestCase):
    def test_known_values(self):
        points = np.zeros((3, DIM))
        points[:, 0] = [0, 0.5, 1]
        np.testing.assert_allclose(salomon(points), [0, 2.05, 0.1])
        self.assertAlmostEqual(salomon([3, -4, 0, 0, 0, 0]), 0.5)

    def test_wrong_dimension(self):
        with self.assertRaises(ValueError):
            salomon(np.zeros(5))


class OperatorTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def test_tournament_minimizes(self):
        pop = np.arange(30).reshape(5, 6)
        values = np.array([4, 1, 7, 0, 2])
        candidates = np.random.default_rng(42).integers(0, 5, size=(2, 5, 3))
        parents = select_parents(self.rng, pop, values, 3)
        for group, tournaments in zip(parents, candidates):
            for parent, contest in zip(group, tournaments):
                expected = min(contest, key=lambda i: values[i])
                np.testing.assert_array_equal(parent, pop[expected])

    def test_crossover_stays_on_segment(self):
        a = np.full((30, DIM), LOW)
        b = np.full_like(a, HIGH)
        child = crossover(self.rng, a, b)
        self.assertTrue(np.all((child >= a) & (child <= b)))
        self.assertTrue(np.all(child == child[:, :1]))

    def test_mutation_and_bounds(self):
        x = np.zeros((30, DIM))
        np.testing.assert_array_equal(mutate(self.rng, x, 0, 1), x)
        y = mutate(self.rng, x, 1, 1000)
        self.assertEqual(y.min(), LOW)
        self.assertEqual(y.max(), HIGH)

    def test_elitism_keeps_point_and_score(self):
        pop = np.array([[0.] * DIM, [1.] * DIM])
        children = np.array([[2.] * DIM, [3.] * DIM])
        scores = salomon(children)
        preserve_elite(pop, salomon(pop), children, scores)
        self.assertEqual(scores.min(), 0)
        np.testing.assert_allclose(scores, salomon(children))

    def test_schedule_endpoints(self):
        self.assertEqual(mutation_scale(SHORT, 1, True), SHORT.sigma_start)
        self.assertAlmostEqual(mutation_scale(SHORT, 7, True), SHORT.sigma_end)
        self.assertEqual(mutation_scale(SHORT, 7, False), SHORT.sigma_start)


class ExperimentTests(unittest.TestCase):
    def test_budget_and_history(self):
        for method, args in [(run_ga, (False,)), (run_ga, (True,)), (run_random, ())]:
            with patch("src.genetic_algorithm.salomon", wraps=salomon) as evaluate:
                history, point = method(SHORT, 7, *args)
                count = sum(len(call.args[0]) for call in evaluate.call_args_list)
            self.assertEqual(count, SHORT.budget)
            self.assertEqual(len(history), SHORT.generations)
            self.assertTrue(np.all(np.diff(history) <= 0))
            self.assertAlmostEqual(history[-1], salomon(point))
            self.assertTrue(np.all((LOW <= point) & (point <= HIGH)))

    def test_seed(self):
        first, _ = run_ga(SHORT, 1)
        repeat, _ = run_ga(SHORT, 1)
        other, _ = run_ga(SHORT, 2)
        np.testing.assert_array_equal(first, repeat)
        self.assertNotEqual(first[0], other[0])

    def test_csv_and_shared_start(self):
        histories, rows = run_series(SHORT)
        for h in histories.values():
            np.testing.assert_array_equal(h[:, 0], histories["random"][:, 0])
        with TemporaryDirectory() as folder:
            out = Path(folder)
            save_results(out, SHORT, histories, rows)
            with (out / "results.csv").open(encoding="utf-8") as file:
                data = list(csv.DictReader(file))
            self.assertEqual(len(data), 3 * SHORT.runs)
            for row in data:
                point = [float(row[f"x{i+1}"]) for i in range(DIM)]
                self.assertAlmostEqual(salomon(point), float(row["best_value"]))

    def test_statistics(self):
        np.testing.assert_allclose(summary(np.array([[3, 1], [4, 3], [3, 2]])),
                                   [1, 2, 2, 1, 3])
        self.assertIsNone(summary(np.array([[1.0]]))[3])

    def test_invalid_inputs(self):
        for invalid in [dict(runs=0), dict(population_size=29),
                        dict(mutation_probability=1.1), dict(sigma_end=-1)]:
            with self.assertRaises(ValueError):
                replace(SHORT, **invalid)


if __name__ == "__main__":
    unittest.main()
