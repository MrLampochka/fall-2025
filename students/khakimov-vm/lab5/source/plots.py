"""Графики для лабораторной №5."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

ASSETS = Path(__file__).resolve().parents[1] / "assets"
ASSETS.mkdir(exist_ok=True)


def convergence_figure(newton, irls, gd, filename: str) -> None:
    """Скорость сходимости и норма градиента по итерациям."""
    q_star = min(newton.history_.loss[-1], gd.history_.loss[-1])
    gap = lambda h: np.maximum(np.array(h.loss) - q_star, 1e-16)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].semilogy(gap(newton.history_), "o-", label="Ньютон-Рафсон")
    axes[0].semilogy(gap(irls.history_), "x--", ms=9, label="IRLS")
    axes[0].semilogy(gap(gd.history_), label="градиентный спуск")
    axes[0].set(xlim=(0, 60), xlabel="номер итерации", ylabel="$Q(w_k) - Q^*$",
                title="Скорость сходимости")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    for hist, style, label in [(newton.history_, "o-", "Ньютон-Рафсон"),
                               (irls.history_, "x--", "IRLS")]:
        axes[1].semilogy(np.arange(1, len(hist.grad_norm) + 1), hist.grad_norm,
                         style, ms=9 if "x" in style else 6, label=label)
    axes[1].set(xlabel="номер итерации", ylabel="$\\|\\nabla Q(w_k)\\|$",
                title="Квадратичная сходимость метода Ньютона")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle("Сходимость итерационного процесса")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(ASSETS / filename, dpi=140)
    plt.close(fig)


def equivalence_figure(w_mine, w_ref, p_mine, p_ref, yte, auc_mine, auc_ref,
                       filename: str) -> None:
    """Веса, вероятности и ROC-кривые: моя реализация против sklearn."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    axes[0].scatter(w_ref, w_mine, s=30, alpha=0.75)
    lim = [min(w_ref.min(), w_mine.min()) - 0.2, max(w_ref.max(), w_mine.max()) + 0.2]
    axes[0].plot(lim, lim, "k--", lw=1, label="$y = x$")
    axes[0].set(xlabel="$w_j$, sklearn", ylabel="$w_j$, моя реализация",
                title="Веса модели")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].scatter(p_ref, p_mine, s=18, alpha=0.6)
    axes[1].plot([0, 1], [0, 1], "k--", lw=1, label="$y = x$")
    axes[1].set(xlabel="$P(y=1|x)$, sklearn", ylabel="$P(y=1|x)$, моя реализация",
                title="Предсказанные вероятности (test)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fpr_m, tpr_m, _ = roc_curve(yte, p_mine)
    fpr_r, tpr_r, _ = roc_curve(yte, p_ref)
    axes[2].plot(fpr_m, tpr_m, lw=2, label=f"моя, AUC = {auc_mine:.4f}")
    axes[2].plot(fpr_r, tpr_r, "--", lw=2, label=f"sklearn, AUC = {auc_ref:.4f}")
    axes[2].plot([0, 1], [0, 1], "k:", lw=1, label="случайный классификатор")
    axes[2].set(xlabel="FPR", ylabel="TPR", title="ROC-кривая")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    fig.suptitle("Эквивалентность с эталонной реализацией")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(ASSETS / filename, dpi=140)
    plt.close(fig)


def irls_weights_figure(margins, weights, filename: str) -> None:
    """Веса IRLS в зависимости от отступа + сигмоида и её производная."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    axes[0].scatter(margins, weights, s=18, alpha=0.6)
    axes[0].axhline(0.25, color="tab:red", ls="--", lw=1, label="максимум $r_i = 1/4$")
    axes[0].axvline(0, color="k", lw=1)
    axes[0].set(xlabel="отступ $M_i = y_i \\langle w, x_i \\rangle$",
                ylabel="вес объекта $r_i = p_i(1 - p_i)$",
                title="Веса IRLS: наибольший вклад у пограничных объектов")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    ps = np.linspace(0.001, 0.999, 400)
    z = np.log(ps / (1 - ps))
    axes[1].plot(z, ps, label="$\\sigma(z)$")
    axes[1].plot(z, 4 * ps * (1 - ps), "--",
                 label="$4\\,\\sigma(z)(1-\\sigma(z))$ (вес IRLS)")
    axes[1].set(xlabel="$z = \\langle w, x \\rangle$", ylabel="значение",
                title="Сигмоида и порождаемые ею веса")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle("Интерпретация IRLS как взвешенного метода наименьших квадратов")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(ASSETS / filename, dpi=140)
    plt.close(fig)


def probability_map_figure(model, X2, ytr, xlabel, ylabel, class_names,
                           filename: str) -> None:
    """Карта вероятностей и разделяющая линия P = 0.5 на двух признаках."""
    gx = np.linspace(X2[:, 0].min() - 0.5, X2[:, 0].max() + 0.5, 300)
    gy = np.linspace(X2[:, 1].min() - 0.5, X2[:, 1].max() + 0.5, 300)
    GX, GY = np.meshgrid(gx, gy)
    P = model.predict_proba(np.c_[GX.ravel(), GY.ravel()]).reshape(GX.shape)

    fig, ax = plt.subplots(figsize=(8, 6))
    cs = ax.contourf(GX, GY, P, levels=np.linspace(0, 1, 21), cmap="RdBu", alpha=0.85)
    ax.contour(GX, GY, P, levels=[0.5], colors="k", linewidths=2)
    for c, color in [(0, "darkred"), (1, "royalblue")]:
        ax.scatter(X2[ytr == c, 0], X2[ytr == c, 1], c=color, s=20, edgecolors="k",
                   linewidths=0.3, label=class_names[c])
    fig.colorbar(cs, ax=ax, label="$P(y = 1 \\,|\\, x)$")
    ax.set(xlabel=xlabel, ylabel=ylabel,
           title="Логистическая регрессия: вероятности и разделяющая линия $P = 0.5$")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ASSETS / filename, dpi=140)
    plt.close(fig)
