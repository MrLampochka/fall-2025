"""Лабораторная работа №4: PCA через SVD. Сценарий эксперимента.

Запуск: python main.py
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

import plots
from data import center, make_collinear_regression, standardize
from pca import PCA_SVD, effective_dof, pcr_weights, ridge_via_svd, rmse

CRITERION = "E_m <= 0.05 (95% дисперсии)"


def describe_dims(name: str, pca: PCA_SVD) -> dict[str, int]:
    """Эффективная размерность по четырём критериям."""
    dims = {CRITERION: pca.effective_dim(0.05),
            "E_m <= 0.10 (90% дисперсии)": pca.effective_dim(0.10),
            "критерий Кайзера": pca.kaiser_dim(),
            "сломанная трость": pca.broken_stick_dim()}
    print(f"\n  Эффективная размерность ({name}, всего "
          f"{pca.explained_variance_.size} признаков):")
    for k, v in dims.items():
        print(f"    {k:<30} m = {v}")
    return dims


def regression_study(name, pca, Xtr, ytr, Xte, yte, axes, m_criterion: int) -> None:
    """PCR и гребневая регрессия через SVD для одной выборки."""
    ms = np.arange(1, Xtr.shape[1] + 1)
    rmse_te, norms = [], []
    for m in ms:
        w, _ = pcr_weights(pca, Xtr, ytr, m)
        G = np.hstack([pca.transform(Xte, n_components=m), np.ones((len(yte), 1))])
        rmse_te.append(rmse(yte, G @ w))
        norms.append(float(np.linalg.norm(w)))
    best_m = int(ms[int(np.argmin(rmse_te))])

    Xtr_b = np.hstack([Xtr, np.ones((len(ytr), 1))])
    Xte_b = np.hstack([Xte, np.ones((len(yte), 1))])
    taus = np.logspace(-4, 4, 60)
    ridge_te = [rmse(yte, Xte_b @ ridge_via_svd(Xtr_b, ytr, t)) for t in taus]
    dofs = [effective_dof(Xtr_b, t) for t in taus]
    best_tau = float(taus[int(np.argmin(ridge_te))])
    w_ols = ridge_via_svd(Xtr_b, ytr, 0.0)
    ols_rmse = rmse(yte, Xte_b @ w_ols)

    print(f"\n  [{name}]")
    print(f"    МНК (все {Xtr.shape[1]} признаков): RMSE test = {ols_rmse:.3f}, "
          f"||w|| = {np.linalg.norm(w_ols):.2f}")
    print(f"    PCR, лучшее m = {best_m}: RMSE test = {min(rmse_te):.3f}, "
          f"||w|| = {norms[best_m - 1]:.2f}")
    print(f"    PCR, m = {m_criterion} (по критерию E_m): "
          f"RMSE test = {rmse_te[m_criterion - 1]:.3f}, ||w|| = {norms[m_criterion - 1]:.2f}")
    print(f"    гребневая, лучшее tau = {best_tau:.4g}: RMSE test = {min(ridge_te):.3f}, "
          f"df(tau) = {dofs[int(np.argmin(ridge_te))]:.2f}")

    plots.regression_axes(axes, name, ms, rmse_te, norms, best_m, m_criterion,
                          ols_rmse, taus, ridge_te, dofs, best_tau)


def main() -> None:
    t0 = time.time()
    print("=== Лабораторная работа №4. PCA через сингулярное разложение ===\n")

    # --- данные -----------------------------------------------------------
    data = load_diabetes()
    print(f"Основной датасет: diabetes ({data.data.shape[0]} объектов, "
          f"{data.data.shape[1]} признаков) — регрессия.")
    print(f"Признаки: {', '.join(data.feature_names)}")
    Xtr, Xte, ytr, yte = train_test_split(data.data, data.target, test_size=0.3,
                                          random_state=42)
    Xtr, Xte = standardize(Xtr, Xte)
    print(f"train/test = {len(ytr)}/{len(yte)}, "
          f"число обусловленности: {np.linalg.cond(Xtr):.2f}")

    Xs, ys = make_collinear_regression(n=120, d=30, rank=5)
    Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(Xs, ys, test_size=0.4, random_state=42)
    Xs_tr, Xs_te = center(Xs_tr, Xs_te)
    print(f"\nКонтрольный датасет: 30 признаков из 5 латентных факторов "
          f"(истинная размерность = 5).")
    print(f"train/test = {len(ys_tr)}/{len(ys_te)}, "
          f"число обусловленности: {np.linalg.cond(Xs_tr):.4g}")

    # --- п.2-3: PCA и эффективная размерность ----------------------------
    pca, pca_s = PCA_SVD().fit(Xtr), PCA_SVD().fit(Xs_tr)
    print("\nСингулярные числа (diabetes):", np.round(pca.singular_values_, 3))
    print("Доли дисперсии:              ", np.round(pca.explained_variance_ratio_, 4))
    print("Накопленные доли:            ",
          np.round(np.cumsum(pca.explained_variance_ratio_), 4))
    print("\nДоли дисперсии (контрольный, первые 8):",
          np.round(pca_s.explained_variance_ratio_[:8], 6))

    dims = describe_dims("diabetes", pca)
    dims_s = describe_dims("контрольный, истинная размерность = 5", pca_s)
    plots.scree_figure([(pca, "diabetes", dims[CRITERION]),
                        (pca_s, "контрольный (истинный ранг 5)", dims_s[CRITERION])],
                       "01_scree.png")

    # --- п.4: эквивалентность с эталоном ---------------------------------
    print("\n--- Эквивалентность с sklearn.decomposition.PCA ---")
    ref = SklearnPCA(n_components=Xtr.shape[1], svd_solver="full").fit(Xtr)
    diffs = {
        "сингулярные числа": np.abs(pca.singular_values_ - ref.singular_values_).max(),
        "объяснённая дисперсия": np.abs(pca.explained_variance_ - ref.explained_variance_).max(),
        "доли дисперсии": np.abs(pca.explained_variance_ratio_
                                 - ref.explained_variance_ratio_).max(),
        "матрица компонент V": np.abs(pca.components_ - ref.components_).max(),
        "проекции train": np.abs(pca.transform(Xtr) - ref.transform(Xtr)).max(),
        "проекции test": np.abs(pca.transform(Xte) - ref.transform(Xte)).max(),
    }
    for k, v in diffs.items():
        print(f"  max|моё - sklearn| ({k:<22}) = {v:.3e}")

    G = pca.transform(Xtr)
    cov = np.cov(G.T)
    d = Xtr.shape[1]
    print(f"  ортонормированность V:  max|V V^T - I| = "
          f"{np.abs(pca.components_ @ pca.components_.T - np.eye(d)).max():.3e}")
    print(f"  некоррелированность компонент: max|cov(G) вне диагонали| = "
          f"{np.abs(cov - np.diag(np.diag(cov))).max():.3e}")
    print(f"  точность восстановления: max|X - X_rec| = "
          f"{np.abs(pca.inverse_transform(G) - Xtr).max():.3e}")
    plots.equivalence_figure(pca, ref, Xtr, "02_equivalence.png")

    # --- п.5: применение к регрессии -------------------------------------
    print("\n--- Регрессия: PCR и гребневая регрессия через SVD ---")
    fig, axes = plots.new_regression_figure(2)
    regression_study("diabetes", pca, Xtr, ytr, Xte, yte, axes[0], dims[CRITERION])
    regression_study("контрольный (ранг 5)", pca_s, Xs_tr, ys_tr, Xs_te, ys_te,
                     axes[1], dims_s[CRITERION])
    plots.save_regression_figure(fig, "03_regression.png")

    w_svd = ridge_via_svd(Xtr, ytr - ytr.mean(), 10.0)
    ref_ridge = Ridge(alpha=10.0, fit_intercept=False).fit(Xtr, ytr - ytr.mean())
    print("\n  Сверка гребневой регрессии с sklearn.linear_model.Ridge:")
    print(f"    max|w_SVD - w_sklearn| = {np.abs(w_svd - ref_ridge.coef_).max():.3e}")

    plots.projection_figure(pca, Xtr, ytr, data.feature_names, "04_projection.png")
    print(f"\nГрафики сохранены в {plots.ASSETS}")
    print(f"Время работы: {time.time() - t0:.1f} c")


if __name__ == "__main__":
    main()
