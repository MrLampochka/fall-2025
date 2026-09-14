"""Графики для лабораторной №3."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "assets"
ASSETS.mkdir(exist_ok=True)


def decision_axes(ax, model, X, y, title: str) -> None:
    """Разделяющая поверхность, полоса и опорные векторы на одной оси."""
    pad = 0.6
    gx = np.linspace(X[:, 0].min() - pad, X[:, 0].max() + pad, 320)
    gy = np.linspace(X[:, 1].min() - pad, X[:, 1].max() + pad, 320)
    GX, GY = np.meshgrid(gx, gy)
    Z = model.decision_function(np.c_[GX.ravel(), GY.ravel()]).reshape(GX.shape)

    ax.contourf(GX, GY, Z, levels=[-1e9, 0, 1e9], colors=["#dbe9f6", "#fde5d3"], alpha=0.9)
    ax.contour(GX, GY, Z, levels=[-1.0, 0.0, 1.0], colors="k",
               linestyles=["--", "-", "--"], linewidths=[1, 1.8, 1])

    ax.scatter(X[y < 0, 0], X[y < 0, 1], c="tab:blue", s=26, marker="o", label="класс $-1$")
    ax.scatter(X[y > 0, 0], X[y > 0, 1], c="tab:orange", s=26, marker="s", label="класс $+1$")
    ax.scatter(X[model.support_, 0], X[model.support_, 1], s=140, facecolors="none",
               edgecolors="k", linewidths=1.4, label="опорные векторы")
    ax.set(xlabel="$x_1$", ylabel="$x_2$")
    ax.set_title(title, fontsize=10)


def linear_svm_figure(mine, ref, X, y, filename: str) -> None:
    """Моя реализация против sklearn на линейно разделимой выборке."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    decision_axes(axes[0], mine, X, y,
                  f"Моя реализация (двойственная задача)\n"
                  f"$2/\\|w\\|$ = {mine.margin_width():.3f}, "
                  f"опорных векторов: {mine.support_.size}")
    decision_axes(axes[1], ref, X, y,
                  f"Эталон sklearn.svm.SVC\n"
                  f"$2/\\|w\\|$ = {2 / np.linalg.norm(ref.coef_[0]):.3f}, "
                  f"опорных векторов: {ref.support_.size}")
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Линейный SVM: разделяющая гиперплоскость и полоса")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(ASSETS / filename, dpi=140)
    plt.close(fig)


def lambdas_figure(lam_mine, lam_ref, filename: str) -> None:
    """Двойственные переменные: ненулевые только у опорных векторов."""
    fig, ax = plt.subplots(figsize=(9, 4))
    idx = np.arange(lam_mine.size)
    ax.stem(idx, lam_mine, linefmt="tab:blue", markerfmt="o", basefmt=" ",
            label="мои $\\lambda_i$")
    ax.plot(idx, lam_ref, "x", color="tab:red", ms=9, label="$\\lambda_i$ sklearn")
    ax.set(xlabel="номер объекта $i$", ylabel="$\\lambda_i$",
           title="Двойственные переменные: ненулевые только у опорных векторов")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ASSETS / filename, dpi=140)
    plt.close(fig)


def grid_figure(cells, nrows: int, ncols: int, figsize, suptitle: str,
                filename: str) -> None:
    """Сетка графиков решающих поверхностей: cells = [(model, X, y, title), ...]."""
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    for ax, (model, X, y, title) in zip(np.ravel(axes), cells):
        decision_axes(ax, model, X, y, title)
    np.ravel(axes)[0].legend(fontsize=8, loc="upper right")
    fig.suptitle(suptitle)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(ASSETS / filename, dpi=140)
    plt.close(fig)


def c_tradeoff_figure(Cs, n_sv, widths, filename: str) -> None:
    """Ширина полосы и число опорных векторов в зависимости от C."""
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.semilogx(Cs, n_sv, "o-", color="tab:blue", label="число опорных векторов")
    ax1.set(xlabel="$C$", ylabel="опорных векторов")
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.semilogx(Cs, widths, "s--", color="tab:red", label="ширина полосы $2/\\|w\\|$")
    ax2.set_ylabel("ширина полосы", color="tab:red")

    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=9)
    ax1.set_title("Компромисс между шириной полосы и числом нарушителей")
    fig.tight_layout()
    fig.savefig(ASSETS / filename, dpi=140)
    plt.close(fig)


def reference_figure(rows, lam_mine, lam_ref, filename: str) -> None:
    """Качество по ядрам и совпадение двойственных переменных."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    pos = np.arange(len(rows))
    axes[0].bar(pos - 0.2, [r[1] for r in rows], width=0.4, label="моя реализация")
    axes[0].bar(pos + 0.2, [r[2] for r in rows], width=0.4, label="sklearn SVC")
    axes[0].set_xticks(pos, [r[0] for r in rows], fontsize=9)
    axes[0].set(ylim=(0.9, 1.0), ylabel="test accuracy", title="Качество на breast_cancer")
    axes[0].grid(alpha=0.3, axis="y")
    axes[0].legend()

    axes[1].scatter(lam_ref, lam_mine, s=22, alpha=0.7)
    lim = max(lam_ref.max(), lam_mine.max()) * 1.05
    axes[1].plot([0, lim], [0, lim], "k--", lw=1, label="$y = x$")
    axes[1].set(xlabel="$\\lambda_i$, sklearn", ylabel="$\\lambda_i$, моя реализация",
                title="Совпадение двойственных переменных (линейное ядро)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.suptitle("Сравнение с эталонной реализацией")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(ASSETS / filename, dpi=140)
    plt.close(fig)
