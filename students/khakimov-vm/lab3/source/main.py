"""Лабораторная работа №3: метод опорных векторов. Сценарий эксперимента.

Запуск: python main.py
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.datasets import load_breast_cancer, make_blobs, make_circles, make_moons
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

import plots
from svm import KernelSVM


def to_pm1(y):
    """Метки {0, 1} -> {-1, +1}."""
    return np.where(y == 0, -1.0, 1.0)


def linear_case() -> None:
    """п.2, 4, 5: линейно разделимая выборка, сверка решения с эталоном."""
    print("--- Линейно разделимая выборка (make_blobs, 80 объектов) ---")
    X, y0 = make_blobs(n_samples=80, centers=2, cluster_std=1.1, random_state=3)
    y = to_pm1(y0)

    mine = KernelSVM(C=1.0, kernel="linear").fit(X, y, verbose=True)
    ref = SVC(C=1.0, kernel="linear").fit(X, y)

    print(f"  мой w = {np.round(mine.w_, 6)}, b = {mine.b_:.6f}")
    print(f"  sklearn w = {np.round(ref.coef_[0], 6)}, b = {-ref.intercept_[0]:.6f}")
    print(f"  ||w_мой - w_sklearn|| = {np.linalg.norm(mine.w_ - ref.coef_[0]):.2e}")
    print(f"  |b_мой - b_sklearn|   = {abs(mine.b_ + ref.intercept_[0]):.2e}")
    print(f"  опорных векторов: мой {mine.support_.size}, sklearn {ref.support_.size}")
    print(f"  ширина полосы 2/||w||: {mine.margin_width():.4f}")
    print(f"  максимальное нарушение ККТ: {mine.kkt_violation(X, y):.2e}")
    print(f"  accuracy: мой {np.mean(mine.predict(X) == y):.4f}, "
          f"sklearn {ref.score(X, y):.4f}\n")

    plots.linear_svm_figure(mine, ref, X, y, "01_linear_svm.png")
    lam_ref = np.zeros(len(y))
    lam_ref[ref.support_] = np.abs(ref.dual_coef_[0])
    plots.lambdas_figure(mine.lambda_, lam_ref, "02_lambdas.png")


def kernel_trick_case():
    """п.3: одна и та же двойственная задача с разными ядрами."""
    print("--- Трюк с ядром (make_moons, make_circles) ---")
    Xm, ym0 = make_moons(n_samples=200, noise=0.22, random_state=0)
    Xc, yc0 = make_circles(n_samples=200, noise=0.10, factor=0.45, random_state=0)
    datasets = [(Xm, to_pm1(ym0), "make_moons"), (Xc, to_pm1(yc0), "make_circles")]
    setups = [("линейное ядро", dict(kernel="linear")),
              ("полиномиальное, $d=3$", dict(kernel="poly", degree=3, gamma=1.0, coef0=1.0)),
              ("гауссово (RBF), $\\gamma=1$", dict(kernel="rbf", gamma=1.0))]

    cells = []
    for X, y, dname in datasets:
        for label, params in setups:
            model = KernelSVM(C=1.0, **params).fit(X, y)
            acc = float(np.mean(model.predict(X) == y))
            cells.append((model, X, y, f"{dname}: {label}\naccuracy = {acc:.3f}, "
                                       f"опорных векторов: {model.support_.size}"))
            print(f"  {dname:<13} {label:<26} accuracy = {acc:.4f}, "
                  f"опорных векторов {model.support_.size}")
    plots.grid_figure(cells, 2, 3, (15, 9),
                      "Трюк с ядром: одна и та же двойственная задача, разные ядра",
                      "03_kernel_trick.png")
    print()
    return Xm, datasets[0][1]


def c_effect_case(X, y) -> None:
    """Влияние C на ширину полосы и число опорных векторов."""
    print("--- Влияние параметра C (make_moons, RBF) ---")
    cells = []
    for C in [0.01, 0.1, 1.0, 100.0]:
        model = KernelSVM(C=C, kernel="rbf", gamma=1.0).fit(X, y)
        cells.append((model, X, y, f"$C = {C}$\nопорных векторов: {model.support_.size}, "
                                   f"accuracy = {np.mean(model.predict(X) == y):.3f}"))
    plots.grid_figure(cells, 1, 4, (18, 4.6),
                      "Влияние параметра $C$ на разделяющую поверхность (RBF-ядро)",
                      "04_C_effect.png")

    Cs = [0.01, 0.1, 1.0, 10.0, 100.0]
    n_sv, widths = [], []
    for C in Cs:
        model = KernelSVM(C=C, kernel="rbf", gamma=1.0).fit(X, y)
        n_sv.append(model.support_.size)
        widths.append(model.margin_width())
        print(f"  C = {C:<7} опорных векторов {n_sv[-1]:>4}, 2/||w|| = {widths[-1]:.4f}, "
              f"accuracy = {np.mean(model.predict(X) == y):.4f}")
    plots.c_tradeoff_figure(Cs, n_sv, widths, "05_C_tradeoff.png")
    print()


def reference_case() -> None:
    """п.6: сравнение с эталоном на реальном датасете."""
    print("--- Реальный датасет: breast_cancer ---")
    data = load_breast_cancer()
    Xtr, Xte, ytr, yte = train_test_split(data.data, to_pm1(data.target),
                                          train_size=300, test_size=200,
                                          random_state=42, stratify=data.target)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    print(f"  обучающая выборка {Xtr.shape}, тестовая {Xte.shape}")

    setups = [("линейное", dict(kernel="linear")),
              ("полиномиальное $d=3$", dict(kernel="poly", degree=3, gamma=0.05, coef0=1.0)),
              ("RBF $\\gamma=0.03$", dict(kernel="rbf", gamma=0.03))]

    rows, models = [], {}
    print(f"\n  {'ядро':<22}{'моя acc':>10}{'sklearn acc':>13}{'мои SV':>9}"
          f"{'sklearn SV':>12}{'t, c':>7}")
    for name, params in setups:
        t = time.perf_counter()
        m = KernelSVM(C=1.0, **params).fit(Xtr, ytr)
        dt = time.perf_counter() - t
        s = SVC(C=1.0, **params).fit(Xtr, ytr)
        acc_m, acc_s = float(np.mean(m.predict(Xte) == yte)), float(s.score(Xte, yte))
        rows.append((name, acc_m, acc_s, m.kkt_violation(Xtr, ytr)))
        models[name] = (m, s)
        print(f"  {name:<22}{acc_m:>10.4f}{acc_s:>13.4f}{m.support_.size:>9}"
              f"{s.support_.size:>12}{dt:>7.2f}")

    print("\n  Нарушение условий ККТ (точность решения двойственной задачи):")
    for name, _, _, kkt in rows:
        print(f"    {name:<22} {kkt:.2e}")

    m_lin, s_lin = models["линейное"]
    lam_sk = np.zeros(len(ytr))
    lam_sk[s_lin.support_] = np.abs(s_lin.dual_coef_[0])
    plots.reference_figure(rows, m_lin.lambda_, lam_sk, "06_reference_comparison.png")

    print(f"\n  Корреляция моих lambda и lambda sklearn: "
          f"{np.corrcoef(lam_sk, m_lin.lambda_)[0, 1]:.6f}")
    print(f"  max|lambda_мой - lambda_sklearn| = {np.abs(lam_sk - m_lin.lambda_).max():.2e}")
    print(f"  Совпадение предсказаний с sklearn на тесте: "
          f"{np.mean(m_lin.predict(Xte) == s_lin.predict(Xte)):.4f}")


def main() -> None:
    t0 = time.time()
    print("=== Лабораторная работа №3. Метод опорных векторов ===\n")
    linear_case()
    Xm, ym = kernel_trick_case()
    c_effect_case(Xm, ym)
    reference_case()
    print(f"\nГрафики сохранены в {plots.ASSETS}")
    print(f"Время работы: {time.time() - t0:.1f} c")


if __name__ == "__main__":
    main()
