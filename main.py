"""Запуск сравнения двух вариантов ГА со случайным поиском."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from src.experiments import LABELS, run_series, save_results, summary
from src.genetic_algorithm import Config
from src.visualization import plot_convergence, plot_landscape


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Путь к JSON с параметрами")
    parser.add_argument("--seed", type=int, help="Первый seed серии")
    parser.add_argument("--runs", type=int, help="Число запусков на метод")
    parser.add_argument("--out", type=Path, help="Папка для таблиц и графиков")
    args = parser.parse_args()
    config_path = args.config or Path(__file__).with_name("config.json")
    cfg = Config(**json.loads(config_path.read_text(encoding="utf-8")))
    if args.seed is not None:
        cfg = replace(cfg, first_seed=args.seed)
    if args.runs is not None:
        cfg = replace(cfg, runs=args.runs)
    # Пробный запуск не должен случайно затереть результаты для отчёта.
    custom = any(x is not None for x in (args.config, args.seed, args.runs))
    out = args.out or Path("scratch" if custom else "results")
    histories, rows = run_series(cfg)
    save_results(out, cfg, histories, rows)
    plot_convergence(histories, out)
    plot_landscape(out)
    print(f"На метод выполнено запусков — {cfg.runs}. Оценок за запуск — {cfg.budget}.")
    for mode, h in histories.items():
        best, mean, median, std, worst = summary(h)
        deviation = f"{std:.8f}" if std is not None else "—"
        print(f"{LABELS[mode]} | минимум {best:.8f} | среднее {mean:.8f} | "
              f"медиана {median:.8f} | выборочное СКО {deviation} | максимум {worst:.8f}")
    print(f"Результаты записаны в {out.resolve()}")


if __name__ == "__main__":
    main()
