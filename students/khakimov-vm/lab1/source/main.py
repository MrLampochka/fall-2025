"""Лабораторная работа №1: линейная классификация. Сценарий эксперимента.

Запуск: python main.py
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import confusion_matrix, f1_score

import plots
from data import add_bias, load_body_performance, standardize, stratified_split
from linear_classifier import (
    TrainConfig, accuracy, check_gradient, empirical_risk, init_correlation,
    init_random, margin_profile, margins, predict, train_multistart, train_sgd,
)

BASE = dict(iters=60_000, lr=3e-4, momentum=0.5, lambda_l2=1e-4,
            forget=1e-3, loss="squared_hinge", refresh_every=500, seed=42)


def main() -> None:
    t0 = time.time()
    print("=== Лабораторная работа №1. Линейная классификация ===\n")

    # --- данные -----------------------------------------------------------
    X, y, class_names, feature_names = load_body_performance()
    print(f"Датасет: {X.shape[0]} объектов, {X.shape[1]} признаков, классы: {class_names}")
    print(f"Признаки: {', '.join(feature_names)}")
    print("Баланс классов:", dict(zip(class_names, np.bincount(y).tolist())), "\n")

    Xtr, ytr, Xva, yva, Xte, yte = stratified_split(X, y, seed=42)
    Xtr, Xva, Xte = standardize(Xtr, Xva, Xte)
    Xtr, Xva, Xte = add_bias(Xtr), add_bias(Xva), add_bias(Xte)
    K = len(class_names)
    print(f"train/val/test = {len(ytr)}/{len(yva)}/{len(yte)}\n")

    # --- п.2: отступы до обучения ----------------------------------------
    W_rand = init_random(Xtr.shape[1], K, np.random.default_rng(0))
    W_corr = init_correlation(Xtr, ytr, K)
    plots.margins_figure(margins(Xtr, ytr, W_rand),
                         "Отступы до обучения (случайная инициализация)",
                         "01_margins_initial_random.png")
    plots.margins_figure(margins(Xtr, ytr, W_corr),
                         "Отступы до обучения (инициализация через корреляцию)",
                         "02_margins_initial_corr.png")
    print("Начальное качество (train accuracy):")
    print(f"  случайная инициализация : {accuracy(ytr, predict(Xtr, W_rand)):.4f}")
    print(f"  корреляционная          : {accuracy(ytr, predict(Xtr, W_corr)):.4f}")

    # --- п.3: проверка градиента -----------------------------------------
    err = check_gradient(Xtr[7], int(ytr[7]), W_rand.copy())
    print(f"\nПроверка градиента конечными разностями: "
          f"max|аналит. - числ.| = {err:.2e}\n")

    # --- п.9: варианты обучения ------------------------------------------
    experiments: dict[str, np.ndarray] = {}
    curves: dict[str, tuple] = {}

    def run(label: str, curve_label: str, **overrides):
        W0 = overrides.pop("W0", None)
        res = train_sgd(Xtr, ytr, TrainConfig(**{**BASE, **overrides}), W0=W0)
        experiments[label] = res.W
        curves[curve_label] = (res.steps, res.Q_hist)
        return res

    run("корреляционная инициализация", "корр. инициализация", W0=W_corr)

    res_multi, start_accs = train_multistart(Xtr, ytr, Xva, yva,
                                             TrainConfig(**BASE), n_starts=5)
    experiments["случайная + мультистарт"] = res_multi.W
    curves["мультистарт (лучший запуск)"] = (res_multi.steps, res_multi.Q_hist)
    print("Мультистарт, val accuracy по запускам:",
          ", ".join(f"{a:.4f}" for a in start_accs), "\n")

    run("случайное предъявление", "случайное предъявление", sampling="random")
    run("предъявление по |M|", "предъявление по $|M|$", sampling="margin")
    run("предъявление худших по M", "худшие по $M$", sampling="worst")
    run("без инерции (mu=0)", "без инерции $\\mu=0$", momentum=0.0)
    run("скорейший спуск ($h^*$)", "скорейший спуск $h^*$",
        steepest=True, momentum=0.0)
    run("скорейший спуск ($0.25h^*$)", "скорейший спуск $0.25h^*$",
        steepest=True, steepest_scale=0.25, momentum=0.0)

    plots.q_curves_figure(curves, "Рекуррентная оценка функционала качества $Q_t$",
                          "03_Q_curves.png")

    # --- п.10: оценка качества -------------------------------------------
    print(f"{'вариант':<32}{'train':>8}{'val':>8}{'test':>8}{'F1 (macro)':>12}{'||W||':>9}")
    rows = []
    for name, W in experiments.items():
        acc = [accuracy(t, predict(A, W)) for A, t in ((Xtr, ytr), (Xva, yva), (Xte, yte))]
        f1 = f1_score(yte, predict(Xte, W), average="macro")
        rows.append((name, *acc, f1, float(np.linalg.norm(W))))
        print(f"{name:<32}{acc[0]:>8.4f}{acc[1]:>8.4f}{acc[2]:>8.4f}"
              f"{f1:>12.4f}{np.linalg.norm(W):>9.3f}")
    plots.strategies_figure(rows, "04_strategies.png")

    # --- п.6: влияние L2 --------------------------------------------------
    lambdas = [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    l2_acc, l2_norm = [], []
    print("\nВлияние L2-регуляризации:")
    for lam in lambdas:
        r = train_sgd(Xtr, ytr, TrainConfig(**{**BASE, "lambda_l2": lam, "iters": 30_000}))
        a_tr, a_va = accuracy(ytr, predict(Xtr, r.W)), accuracy(yva, predict(Xva, r.W))
        l2_acc.append(a_va)
        l2_norm.append(float(np.linalg.norm(r.W)))
        print(f"  lambda={lam:<8g} val acc={a_va:.4f}  (train-val)={a_tr - a_va:+.4f}  "
              f"||W||={l2_norm[-1]:.3f}")
    plots.l2_figure(lambdas, l2_acc, l2_norm, "05_l2_regularization.png")

    # --- п.11: сравнение с эталоном --------------------------------------
    best_name, W_best = max(experiments.items(),
                            key=lambda kv: accuracy(yva, predict(Xva, kv[1])))
    print(f"\nЛучший вариант по валидации: {best_name}")
    plots.margins_figure(margins(Xte, yte, W_best),
                         f"Отступы после обучения, test ({best_name})",
                         "06_margins_final.png")
    print("Профиль отступов на тесте:",
          {k: round(v, 4) for k, v in margin_profile(Xte, yte, W_best).items()})
    print(f"Эмпирический риск на тесте: {empirical_risk(Xte, yte, W_best):.4f}")

    ref = SGDClassifier(loss="squared_hinge", penalty="l2", alpha=1e-4,
                        learning_rate="optimal", max_iter=5000, tol=1e-4,
                        random_state=42).fit(Xtr[:, :-1], ytr)
    ref_pred = ref.predict(Xte[:, :-1])
    print("\n--- Сравнение с эталоном sklearn.SGDClassifier ---")
    print(f"  моя реализация : accuracy = {accuracy(yte, predict(Xte, W_best)):.4f}, "
          f"macro-F1 = {f1_score(yte, predict(Xte, W_best), average='macro'):.4f}")
    print(f"  sklearn        : accuracy = {accuracy(yte, ref_pred):.4f}, "
          f"macro-F1 = {f1_score(yte, ref_pred, average='macro'):.4f}")

    plots.confusion_figure(
        [confusion_matrix(yte, predict(Xte, W_best)), confusion_matrix(yte, ref_pred)],
        ["Моя реализация", "sklearn SGDClassifier"], class_names, "07_confusion.png")

    print(f"\nГрафики сохранены в {plots.ASSETS}")
    print(f"Время работы: {time.time() - t0:.1f} c")


if __name__ == "__main__":
    main()
