"""Графики для лабораторной №4."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "assets"
ASSETS.mkdir(exist_ok=True)


def _scree_axes(ax_var, ax_cum, pca, title: str, eff: int) -> None:
    lam = pca.explained_variance_ratio_
    ax_var.bar(np.arange(1, lam.size + 1), lam, color="tab:blue",
               label="доля дисперсии $\\lambda_j/\\sum\\lambda$")
    ax_var.axhline(1.0 / lam.size, color="tab:red", ls="--", lw=1,
                   label="уровень Кайзера $1/d$")
    ax_var.set(xlabel="номер главной компоненты $j$", ylabel="доля объяснённой дисперсии")
    ax_var.set_title(f"Каменистая осыпь: {title}", fontsize=10)
    ax_var.legend(fontsize=8)
    ax_var.grid(alpha=0.3, axis="y")

    E = pca.relative_error()
    ax_cum.semilogy(np.arange(E.size), np.maximum(E, 1e-17), "o-", ms=4,
                    label="$E_m$ — доля потерянной дисперсии")
    ax_cum.axhline(0.05, color="tab:red", ls="--", lw=1, label="порог 5%")
    ax_cum.axvline(eff, color="tab:green", ls=":", lw=1.5, label=f"$m^* = {eff}$")
    ax_cum.set(xlabel="число оставленных компонент $m$", ylabel="$E_m$")
    ax_cum.set_title(f"Критерий $E_m$: {title}", fontsize=10)
    ax_cum.legend(fontsize=8)
    ax_cum.grid(alpha=0.3)


def scree_figure(entries, filename: str) -> None:
    """entries = [(pca, title, eff_dim), ...] -- по строке на датасет."""
    fig, axes = plt.subplots(len(entries), 2, figsize=(13, 4.5 * len(entries)))
    axes = np.atleast_2d(axes)
    for row, (pca, title, eff) in zip(axes, entries):
        _scree_axes(row[0], row[1], pca, title, eff)
    fig.suptitle("Спектр главных компонент и определение эффективной размерности")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(ASSETS / filename, dpi=140)
    plt.close(fig)


def equivalence_figure(pca, ref, Xtr, filename: str) -> None:
    """Сверка с эталонной реализацией: числа, компоненты, проекции."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    idx = np.arange(1, pca.singular_values_.size + 1)
    axes[0].plot(idx, pca.singular_values_, "o-", label="моя реализация (SVD)")
    axes[0].plot(idx, ref.singular_values_, "x--", ms=10, label="sklearn PCA")
    axes[0].set(xlabel="номер компоненты", ylabel="сингулярное число $s_j$",
                title="Сингулярные числа")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    im = axes[1].imshow(np.abs(pca.components_ - ref.components_), cmap="viridis")
    axes[1].set(xlabel="признак", ylabel="главная компонента",
                title="$|V_{моё} - V_{sklearn}|$ (всё равно нулю)")
    fig.colorbar(im, ax=axes[1], shrink=0.85)

    G_ref, G_mine = ref.transform(Xtr), pca.transform(Xtr)
    for j, label in [(0, "1-я компонента"), (1, "2-я компонента")]:
        axes[2].scatter(G_ref[:, j], G_mine[:, j], s=14, alpha=0.6, label=label)
    lo, hi = G_ref[:, :2].min(), G_ref[:, :2].max()
    axes[2].plot([lo, hi], [lo, hi], "k--", lw=1, label="$y = x$")
    axes[2].set(xlabel="проекция, sklearn", ylabel="проекция, моя реализация",
                title="Совпадение проекций")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    fig.suptitle("Эквивалентность собственной реализации PCA и эталонной")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(ASSETS / filename, dpi=140)
    plt.close(fig)


def regression_axes(axes, name: str, ms, rmse_te, norms, best_m, m_criterion,
                    ols_rmse, taus, ridge_te, dofs, best_tau) -> None:
    """Две панели для одного датасета: PCR и гребневая регрессия."""
    ax = axes[0]
    ax.plot(ms, rmse_te, "s-", ms=4, color="tab:blue", label="RMSE на тесте")
    ax.axhline(ols_rmse, color="k", ls="--", lw=1, label="МНК по всем признакам")
    ax.axvline(best_m, color="tab:green", ls=":", label=f"лучшее $m = {best_m}$")
    ax.axvline(m_criterion, color="tab:purple", ls="-.", lw=1.2,
               label=f"$m^*$ по критерию $E_m$ = {m_criterion}")
    ax.set(xlabel="число главных компонент $m$", ylabel="RMSE")
    ax.set_title(f"PCR: {name}", fontsize=10)
    ax2 = ax.twinx()
    ax2.plot(ms, norms, color="tab:red", ls="-.", lw=1.2, label="$\\|w\\|$")
    ax2.set_ylabel("$\\|w\\|$", color="tab:red")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.semilogx(taus, ridge_te, color="tab:blue", label="RMSE на тесте")
    ax.axvline(best_tau, color="tab:green", ls=":", label=f"$\\tau^* = {best_tau:.3g}$")
    ax.set(xlabel="параметр регуляризации $\\tau$", ylabel="RMSE")
    ax.set_title(f"Гребневая регрессия через SVD: {name}", fontsize=10)
    ax2 = ax.twinx()
    ax2.semilogx(taus, dofs, color="tab:red", ls="--", label="$df(\\tau)$")
    ax2.set_ylabel("эффективное число параметров", color="tab:red")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8)
    ax.grid(alpha=0.3)


def new_regression_figure(nrows: int):
    """Заготовка фигуры под regression_axes (по строке на датасет)."""
    fig, axes = plt.subplots(nrows, 2, figsize=(13, 4.5 * nrows))
    return fig, np.atleast_2d(axes)


def save_regression_figure(fig, filename: str) -> None:
    fig.suptitle("SVD в задаче линейной регрессии: PCR и гребневая регрессия")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(ASSETS / filename, dpi=140)
    plt.close(fig)


def projection_figure(pca, Xtr, ytr, feature_names, filename: str) -> None:
    """Проекция на 2 компоненты + вклад признаков в первые 4 компоненты."""
    G2 = pca.transform(Xtr, n_components=2)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sc = axes[0].scatter(G2[:, 0], G2[:, 1], c=ytr, cmap="viridis", s=26)
    axes[0].set(xlabel=f"ГК 1 ({pca.explained_variance_ratio_[0]:.1%} дисперсии)",
                ylabel=f"ГК 2 ({pca.explained_variance_ratio_[1]:.1%} дисперсии)",
                title="Проекция выборки на две главные компоненты")
    fig.colorbar(sc, ax=axes[0], label="целевая переменная")
    axes[0].grid(alpha=0.3)

    im = axes[1].imshow(pca.components_[:4], cmap="coolwarm", vmin=-0.7, vmax=0.7,
                        aspect="auto")
    axes[1].set_xticks(range(len(feature_names)), feature_names, rotation=45)
    axes[1].set_yticks(range(4), [f"ГК {i + 1}" for i in range(4)])
    axes[1].set_title("Вклад исходных признаков в главные компоненты")
    for i in range(4):
        for j in range(len(feature_names)):
            axes[1].text(j, i, f"{pca.components_[i, j]:.2f}", ha="center", va="center",
                         fontsize=7)
    fig.colorbar(im, ax=axes[1], shrink=0.85)

    fig.suptitle("Интерпретация главных компонент (diabetes)")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(ASSETS / filename, dpi=140)
    plt.close(fig)
