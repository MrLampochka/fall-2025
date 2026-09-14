"""Графики для лабораторной №1."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "assets"
ASSETS.mkdir(exist_ok=True)


def margins_figure(M: np.ndarray, title: str, filename: str) -> None:
    """Ранжирование объектов по отступу + гистограмма отступов."""
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    order = np.sort(M)
    x = np.arange(order.size)

    ax[0].plot(x, order, color="tab:blue", label="$M_i$ (отсортированы)")
    ax[0].fill_between(x, order, 0, where=order < 0, color="tab:red", alpha=0.3,
                       label="$M_i<0$: ошибки/шум")
    ax[0].fill_between(x, order, 0, where=order >= 0, color="tab:green", alpha=0.2,
                       label="$M_i\\geq 0$: верные")
    ax[0].axhline(0, color="k", ls="--", lw=1)
    ax[0].axhline(1, color="gray", ls=":", lw=1, label="$M=1$ (граница полосы)")
    ax[0].set(xlabel="номер объекта после сортировки", ylabel="отступ $M_i$",
              title="Ранжирование по отступу")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)

    ax[1].hist(M, bins=60, color="tab:blue", alpha=0.8, label="$M_i$")
    ax[1].axvline(0, color="k", ls="--", lw=1, label="$M=0$")
    ax[1].axvline(1, color="gray", ls=":", lw=1, label="$M=1$")
    ax[1].set(xlabel="отступ $M_i$", ylabel="количество объектов",
              title="Распределение отступов")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(ASSETS / filename, dpi=140)
    plt.close(fig)


def q_curves_figure(runs: dict, title: str, filename: str) -> None:
    """Кривые рекуррентной оценки Q(t) для всех стратегий."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name, (steps, q) in runs.items():
        ax.plot(steps, q, label=name, lw=1.4)
    ax.set(xlabel="итерация $t$", ylabel="$Q_t$ (рекуррентная оценка риска)",
           yscale="log", title=title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / filename, dpi=140)
    plt.close(fig)


def strategies_figure(rows: list, filename: str) -> None:
    """Столбчатая диаграмма качества по стратегиям обучения."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    pos = np.arange(len(rows))
    ax.bar(pos - 0.2, [r[2] for r in rows], width=0.4, label="validation accuracy")
    ax.bar(pos + 0.2, [r[3] for r in rows], width=0.4, label="test accuracy")
    ax.set_xticks(pos)
    ax.set_xticklabels([r[0] for r in rows], rotation=25, ha="right", fontsize=8)
    ax.set(ylabel="доля верных ответов", ylim=(0.35, 0.70),
           title="Сравнение стратегий обучения")
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ASSETS / filename, dpi=140)
    plt.close(fig)


def l2_figure(lambdas, accs, norms, filename: str) -> None:
    """Качество и норма весов в зависимости от коэффициента регуляризации."""
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    xs = np.arange(len(lambdas))
    ax1.plot(xs, accs, "o-", color="tab:blue", label="validation accuracy")
    ax1.set_xticks(xs, [str(l) for l in lambdas])
    ax1.set(xlabel="коэффициент регуляризации $\\lambda$", ylabel="accuracy",
            title="L2-регуляризация: качество и норма весов")
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(xs, norms, "s--", color="tab:red", label="$\\|W\\|$")
    ax2.set(ylabel="норма весов $\\|W\\|$", yscale="log")

    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=9)
    fig.tight_layout()
    fig.savefig(ASSETS / filename, dpi=140)
    plt.close(fig)


def confusion_figure(matrices: list, titles: list, class_names, filename: str) -> None:
    """Матрицы ошибок моей реализации и эталона."""
    K = len(class_names)
    fig, axes = plt.subplots(1, len(matrices), figsize=(5.5 * len(matrices), 5.0))
    for ax, cm, ttl in zip(np.atleast_1d(axes), matrices, titles):
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(K), class_names)
        ax.set_yticks(range(K), class_names)
        ax.set(xlabel="предсказанный класс", ylabel="истинный класс", title=ttl)
        for i in range(K):
            for j in range(K):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle("Матрицы ошибок на тестовой выборке")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(ASSETS / filename, dpi=140)
    plt.close(fig)
