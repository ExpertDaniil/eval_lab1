"""Графики для отчёта. Работают в том числе без графического интерфейса."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .experiments import LABELS
from .salomon import DIM, salomon

COLORS = {"random": "#536782", "fixed": "#007964", "decay": "#C55616"}


def plot_convergence(histories, out):
    fig, ax = plt.subplots(figsize=(9, 4.7), layout="constrained")
    for mode, h in histories.items():
        generations = np.arange(h.shape[1])
        color = COLORS[mode]
        ax.fill_between(generations, h.min(axis=0), h.max(axis=0), color=color, alpha=0.13)
        ax.plot(generations, h.mean(axis=0), lw=2.2, color=color, label=LABELS[mode])
    if all(np.all(h > 0) for h in histories.values()):
        ax.set_yscale("log")
    ax.set_xlabel("Поколение или номер блока случайного поиска")
    ax.set_ylabel("Лучшее значение функции")
    ax.set_title("Линия показывает среднее по запускам, полоса — диапазон от минимума до максимума",
                 fontsize=11, pad=12)
    ax.legend(frameon=False)
    ax.grid(alpha=0.18)
    fig.savefig(out / "convergence.png", dpi=125)
    plt.close(fig)


def plot_landscape(out):
    x = np.zeros((1201, DIM))
    x[:, 0] = np.linspace(0, 3.2, len(x))
    fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
    ax.plot(x[:, 0], salomon(x), color="#365583", lw=2)
    ax.scatter(0, 0, color=COLORS["fixed"], zorder=3, label="Глобальный минимум")
    ax.scatter(1, 0.1, color=COLORS["decay"], zorder=3, label="Точка вблизи локального минимума")
    ax.set(xlabel="Расстояние до начала координат r", ylabel="Значение функции")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False, ncol=2)
    ax.grid(alpha=0.18)
    fig.savefig(out / "salomon.png", dpi=125)
    plt.close(fig)
