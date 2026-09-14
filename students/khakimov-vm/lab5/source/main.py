"""Лабораторная работа №5: логистическая регрессия. Сценарий эксперимента.

Запуск: python main.py
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

import plots
from logreg import LogisticRegressionGD, LogisticRegressionNewton, log_loss, sigmoid

LAM = 1.0


def check_derivatives(X, t, lam: float):
    """Численная проверка градиента и гессиана центральными разностями."""
    Xd = np.hstack([X, np.ones((len(X), 1))])
    d = Xd.shape[1]
    mask = np.ones(d)
    mask[-1] = 0.0
    w = 0.1 * np.random.default_rng(0).normal(size=d)

    p = sigmoid(Xd @ w)
    grad = Xd.T @ (p - t) + lam * (w * mask)
    H = Xd.T @ (Xd * (p * (1 - p))[:, None]) + lam * np.diag(mask)

    eps = 1e-6
    num_grad, num_hess = np.zeros(d), np.zeros((d, d))
    for j in range(d):
        e = np.zeros(d)
        e[j] = eps
        num_grad[j] = (log_loss(Xd, t, w + e, lam, mask)
                       - log_loss(Xd, t, w - e, lam, mask)) / (2 * eps)
        gp = Xd.T @ (sigmoid(Xd @ (w + e)) - t) + lam * ((w + e) * mask)
        gm = Xd.T @ (sigmoid(Xd @ (w - e)) - t) + lam * ((w - e) * mask)
        num_hess[:, j] = (gp - gm) / (2 * eps)
    return float(np.abs(num_grad - grad).max()), float(np.abs(num_hess - H).max())


def main() -> None:
    t0 = time.time()
    print("=== Лабораторная работа №5. Логистическая регрессия ===\n")

    # --- данные -----------------------------------------------------------
    data = load_breast_cancer()
    X, y = data.data, data.target
    print(f"Датасет: breast_cancer ({X.shape[0]} объектов, {X.shape[1]} признаков), "
          f"классы: {list(data.target_names)}")
    print(f"Баланс классов: {np.bincount(y).tolist()}")

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    print(f"train/test = {len(ytr)}/{len(yte)}, признаки стандартизованы\n")

    g_err, h_err = check_derivatives(Xtr, ytr.astype(float), LAM)
    print("Проверка производных конечными разностями:")
    print(f"  max|градиент аналит. - числ.| = {g_err:.2e}")
    print(f"  max|гессиан  аналит. - числ.| = {h_err:.2e}\n")

    # --- п.2: Ньютон-Рафсон и IRLS ---------------------------------------
    print("--- Метод Ньютона-Рафсона ---")
    newton = LogisticRegressionNewton(lam=LAM, method="newton").fit(Xtr, ytr, verbose=True)
    print("\n--- IRLS (взвешенный МНК с рабочим откликом) ---")
    irls = LogisticRegressionNewton(lam=LAM, method="irls").fit(Xtr, ytr, verbose=True)

    print("\nЭквивалентность двух записей одного и того же шага:")
    print(f"  max|w_Ньютон - w_IRLS| = {np.abs(newton.w_ - irls.w_).max():.3e}")
    print(f"  число итераций: Ньютон {newton.n_iter_}, IRLS {irls.n_iter_}")

    gd = LogisticRegressionGD(lam=LAM, lr=0.001, max_iter=5000).fit(Xtr, ytr)
    print(f"  градиентный спуск: 5000 итераций, Q = {gd.history_.loss[-1]:.6f} "
          f"(Ньютон: {newton.history_.loss[-1]:.6f})")
    plots.convergence_figure(newton, irls, gd, "01_convergence.png")

    # --- п.3: сравнение с эталоном ---------------------------------------
    # sklearn минимизирует 0.5||w||^2 + C * sum log-loss  =>  C = 1/lambda
    print("\n--- Сравнение с sklearn.linear_model.LogisticRegression ---")
    ref = LogisticRegression(C=1.0 / LAM, penalty="l2", solver="lbfgs",
                             max_iter=10000, tol=1e-12).fit(Xtr, ytr)
    p_mine, p_ref = newton.predict_proba(Xte), ref.predict_proba(Xte)[:, 1]

    print(f"  max|w_мой - w_sklearn|         = {np.abs(newton.coef_ - ref.coef_[0]).max():.3e}")
    print(f"  |b_мой - b_sklearn|            = "
          f"{abs(newton.intercept_ - ref.intercept_[0]):.3e}")
    print(f"  max|P_мой(y=1|x) - P_sklearn|  = {np.abs(p_mine - p_ref).max():.3e}")
    print(f"  совпадение предсказаний        = "
          f"{np.mean(newton.predict(Xte) == ref.predict(Xte)):.4f}")

    Xd = np.hstack([Xtr, np.ones((len(ytr), 1))])
    mask = np.ones(Xd.shape[1])
    mask[-1] = 0.0
    q_mine = log_loss(Xd, ytr.astype(float), newton.w_, LAM, mask)
    q_ref = log_loss(Xd, ytr.astype(float), np.append(ref.coef_[0], ref.intercept_[0]),
                     LAM, mask)
    print(f"  значение функционала: мой {q_mine:.10f}, sklearn {q_ref:.10f} "
          f"(разность {q_mine - q_ref:+.2e})")

    auc_mine, auc_ref = roc_auc_score(yte, p_mine), roc_auc_score(yte, p_ref)
    print(f"\n  {'реализация':<22}{'test accuracy':>15}{'ROC-AUC':>10}{'итераций':>11}")
    for label, pred, proba, iters in [
        ("моя (Ньютон)", newton.predict(Xte), p_mine, newton.n_iter_),
        ("моя (IRLS)", irls.predict(Xte), irls.predict_proba(Xte), irls.n_iter_),
        ("sklearn (lbfgs)", ref.predict(Xte), p_ref, ref.n_iter_[0]),
    ]:
        print(f"  {label:<22}{accuracy_score(yte, pred):>15.4f}"
              f"{roc_auc_score(yte, proba):>10.4f}{iters:>11}")

    plots.equivalence_figure(newton.coef_, ref.coef_[0], p_mine, p_ref, yte,
                             auc_mine, auc_ref, "02_equivalence.png")
    plots.irls_weights_figure((2 * ytr - 1) * newton.decision_function(Xtr),
                              newton.irls_weights_, "03_irls_weights.png")

    # --- влияние регуляризации + визуализация -----------------------------
    print("\n--- Влияние коэффициента регуляризации ---")
    print(f"  {'lambda':>8}{'итераций':>10}{'train acc':>12}{'test acc':>11}{'||w||':>9}")
    for lm in [1e-4, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]:
        m = LogisticRegressionNewton(lam=lm).fit(Xtr, ytr)
        print(f"  {lm:>8g}{m.n_iter_:>10}{accuracy_score(ytr, m.predict(Xtr)):>12.4f}"
              f"{accuracy_score(yte, m.predict(Xte)):>11.4f}"
              f"{np.linalg.norm(m.coef_):>9.3f}")

    f1, f2 = 0, 3
    X2 = Xtr[:, [f1, f2]]
    model2d = LogisticRegressionNewton(lam=LAM).fit(X2, ytr)
    plots.probability_map_figure(model2d, X2, ytr,
                                 f"{data.feature_names[f1]} (стандартизован)",
                                 f"{data.feature_names[f2]} (стандартизован)",
                                 data.target_names, "04_probability_map.png")

    print(f"\nГрафики сохранены в {plots.ASSETS}")
    print(f"Время работы: {time.time() - t0:.1f} c")


if __name__ == "__main__":
    main()
