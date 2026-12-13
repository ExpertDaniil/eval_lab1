"""Серии запусков и CSV с результатами."""

import csv
from dataclasses import asdict
import json

import numpy as np

from .genetic_algorithm import run_ga, run_random
from .salomon import DIM

LABELS = {
    "random": "Случайный поиск",
    "fixed": "ГА, постоянный шаг",
    "decay": "ГА, убывающий шаг",
}


def run_series(cfg):
    """Между методами seed совпадают, внутри каждой серии они различны."""
    histories = {}
    rows = []
    for mode in LABELS:
        trajectories = []
        for seed in range(cfg.first_seed, cfg.first_seed + cfg.runs):
            if mode == "random":
                history, point = run_random(cfg, seed)
            else:
                history, point = run_ga(cfg, seed, decay=(mode == "decay"))
            trajectories.append(history)
            rows.append([mode, seed, cfg.budget, history[-1], np.linalg.norm(point), *point])
        histories[mode] = np.array(trajectories)
    return histories, rows


def summary(series):
    final = series[:, -1]
    std = final.std(ddof=1) if len(final) > 1 else None
    return [final.min(), final.mean(), np.median(final), std, final.max()]


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def save_results(out, cfg, histories, rows):
    out.mkdir(parents=True, exist_ok=True)
    (out / "parameters.json").write_text(
        json.dumps(asdict(cfg), indent=2) + "\n", encoding="utf-8"
    )
    coords = [f"x{i+1}" for i in range(DIM)]
    write_csv(out / "results.csv",
              ["method", "seed", "evaluations", "best_value", "radius", *coords], rows)
    write_csv(out / "summary.csv",
              ["method", "min", "mean", "median", "sample_std", "max"],
              ([mode, *summary(h)] for mode, h in histories.items()))
    curves = []
    for mode, h in histories.items():
        for g, values in enumerate(h.T):
            curves.append([mode, g, (g + 1) * cfg.population_size,
                           values.min(), values.mean(), values.max()])
    write_csv(out / "convergence.csv",
              ["method", "generation", "evaluations", "min", "mean", "max"], curves)
