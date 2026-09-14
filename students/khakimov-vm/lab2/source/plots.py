"""Графики для лабораторной №2."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from knn import ParzenKNN

ASSETS = Path(__file__).resolve().parents[1] / "assets"
ASSETS.mkdir(exist_ok=True)


def loo_figure(ks, risks: dict, risks_sk: dict, k_star: int, filename: str) -> None:
    """LOO-риск в зависимости от k для всех ядер и эталона."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, r in risks.items():
        ax.plot(ks, r, marker="o", ms=3.5, label=f"Парзен, ядро {name}")
    styles = [dict(color="black", ls="--", marker="s"),
              dict(color="gray", ls=":", marker="^")]
    for (name, r), style in zip(risks_sk.items(), styles):
        ax.plot(ks, r, ms=3.5, label=name, **style)
    ax.axvline(k_star, color="tab:red", lw=1, alpha=0.6)
    ax.annotate(f"$k^*={k_star}$", (k_star, ax.get_ylim()[1] * 0.9), color="tab:red")
    ax.set(xlabel="число соседей $k$", ylabel="LOO эмпирический риск",
           title="Скользящий контроль: эмпирический риск в зависимости от $k$")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / filename, dpi=140)
    plt.close(fig)


def scaling_figure(ks, risk_scaled, risk_raw, filename: str) -> None:
    """Влияние нормировки признаков."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(ks, risk_scaled, marker="o", ms=4, label="со стандартизацией")
    ax.plot(ks, risk_raw, marker="s", ms=4, color="tab:red", label="без стандартизации")
    ax.set(xlabel="число соседей $k$", ylabel="LOO эмпирический риск",
           title="Влияние нормировки признаков на метрический классификатор")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ASSETS / filename, dpi=140)
    plt.close(fig)


def margins_figure(all_margins: np.ndarray, filename: str) -> None:
    """Отступы объектов: шумовые / пограничные / эталонные."""
    ms = np.sort(all_margins)
    colors = np.where(ms < 0, "tab:red", np.where(ms < 0.5, "tab:orange", "tab:green"))

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(np.arange(ms.size), ms, color=colors, width=1.0)
    ax.axhline(0, color="k", lw=1)
    ax.set(xlabel="номер объекта после сортировки по отступу", ylabel="отступ $M(x_i)$",
           title="Отступы объектов обучающей выборки (LOO)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c)
               for c in ["tab:red", "tab:orange", "tab:green"]]
    ax.legend(handles, ["шумовые $M<0$", "пограничные $0\\leq M<0.5$",
                        "эталонные $M\\geq 0.5$"])
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(ASSETS / filename, dpi=140)
    plt.close(fig)


def prototypes_figure(Z, ytr, protos: list, titles: list, class_names, k_star: int,
                      kernel: str, filename: str) -> None:
    """Эталоны и разделяющие области в проекции на 2 главные компоненты."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    for ax, idx, ttl in zip(axes, protos, titles):
        model = ParzenKNN(k=max(1, min(k_star, len(idx) // 3)), kernel=kernel)
        model.fit(Z[idx], ytr[idx])

        pad = 0.6
        gx = np.linspace(Z[:, 0].min() - pad, Z[:, 0].max() + pad, 220)
        gy = np.linspace(Z[:, 1].min() - pad, Z[:, 1].max() + pad, 220)
        GX, GY = np.meshgrid(gx, gy)
        zz = model.predict(np.c_[GX.ravel(), GY.ravel()]).reshape(GX.shape)
        ax.contourf(GX, GY, zz, levels=[-0.5, 0.5, 1.5, 2.5],
                    colors=["#c6dbef", "#fdd0a2", "#c7e9c0"])

        for c, marker in zip(np.unique(ytr), ["o", "s", "^"]):
            sel = ytr == c
            ax.scatter(Z[sel, 0], Z[sel, 1], s=22, alpha=0.45, marker=marker,
                       label=f"класс {class_names[c]}")
        ax.scatter(Z[idx, 0], Z[idx, 1], s=120, facecolors="none", edgecolors="black",
                   linewidths=1.6, label="эталоны")
        ax.set(xlabel="главная компонента 1", ylabel="главная компонента 2", title=ttl)
        ax.legend(fontsize=8, loc="best")

    fig.suptitle("Отбор эталонов и разделяющие области "
                 "(проекция на 2 главные компоненты)")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(ASSETS / filename, dpi=140)
    plt.close(fig)


def compression_figure(sizes, accs, full_acc, full_size, cnn_point, filename: str) -> None:
    """Компромисс «число эталонов -- качество»."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(sizes, accs, "o-", label="Парзен KNN на эталонах STOLP")
    ax.axhline(full_acc, color="tab:red", ls="--",
               label=f"вся выборка ({full_size} объектов)")
    ax.scatter(*cnn_point, marker="s", s=70, color="tab:green", label="CNN", zorder=5)
    ax.set(xlabel="число эталонов в обучающей выборке", ylabel="test accuracy",
           title="Компромисс «размер выборки — качество» при отборе эталонов")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(ASSETS / filename, dpi=140)
    plt.close(fig)


def confusion_figure(matrices, titles, class_names, filename: str) -> None:
    """Матрицы ошибок."""
    n = len(class_names)
    fig, axes = plt.subplots(1, len(matrices), figsize=(4.7 * len(matrices), 4.4))
    for ax, cm, ttl in zip(axes, matrices, titles):
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(n), class_names)
        ax.set_yticks(range(n), class_names)
        ax.set(xlabel="предсказанный класс", ylabel="истинный класс")
        ax.set_title(ttl, fontsize=10)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle("Матрицы ошибок на тестовой выборке")
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(ASSETS / filename, dpi=140)
    plt.close(fig)
