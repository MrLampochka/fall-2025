"""PCA через сингулярное разложение и регрессия на его основе.

Здесь только алгоритм. Данные -- data.py, графики -- plots.py,
сценарий -- main.py.

Связь: F = U S V^T  =>  F^T F = V S^2 V^T, то есть V -- главные компоненты,
lambda_j = s_j^2 / (n - 1) -- дисперсии вдоль них, G = F V = U S -- проекции.
"""

from __future__ import annotations

import numpy as np


def svd_flip(U: np.ndarray, Vt: np.ndarray):
    """Фиксация знака компонент (как в sklearn): max по модулю элемент строки V^T > 0."""
    idx = np.argmax(np.abs(Vt), axis=1)
    signs = np.sign(Vt[np.arange(Vt.shape[0]), idx])
    return U * signs[None, :], Vt * signs[:, None]


class PCA_SVD:
    """Метод главных компонент через SVD центрированной матрицы."""

    def __init__(self, n_components: int | None = None) -> None:
        self.n_components = n_components

    def fit(self, X) -> "PCA_SVD":
        X = np.asarray(X, float)
        n, d = X.shape
        self.mean_ = X.mean(axis=0)               # центрирование обязательно
        U, S, Vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        U, Vt = svd_flip(U, Vt)

        self.U_, self.S_ = U, S
        self.singular_values_ = S
        self.components_ = Vt                     # строки -- главные компоненты
        self.explained_variance_ = S**2 / (n - 1)
        self.explained_variance_ratio_ = (self.explained_variance_
                                          / self.explained_variance_.sum())
        self.n_components_ = d if self.n_components is None else self.n_components
        return self

    def transform(self, X, n_components: int | None = None) -> np.ndarray:
        """G = (X - mean) V_m."""
        m = n_components or self.n_components_
        return (np.asarray(X, float) - self.mean_) @ self.components_[:m].T

    def inverse_transform(self, G: np.ndarray) -> np.ndarray:
        """X ~ G V_m^T + mean."""
        return G @ self.components_[: G.shape[1]] + self.mean_

    # -- критерии эффективной размерности ---------------------------------
    def relative_error(self) -> np.ndarray:
        """E_m = (sum_{j>m} lambda_j) / (sum_j lambda_j) для m = 0..d."""
        lam = self.explained_variance_
        tail = np.concatenate([lam[::-1].cumsum()[::-1], [0.0]])
        return tail / lam.sum()

    def effective_dim(self, eps: float = 0.05) -> int:
        """Минимальное m, при котором теряется не более eps дисперсии."""
        return int(np.argmax(self.relative_error()[1:] <= eps) + 1)

    def kaiser_dim(self) -> int:
        """Критерий Кайзера: дисперсия компоненты выше средней."""
        lam = self.explained_variance_
        return int((lam > lam.mean()).sum())

    def broken_stick_dim(self) -> int:
        """Критерий сломанной трости: сравнение со случайным дроблением отрезка."""
        d = self.explained_variance_.size
        expected = np.array([np.sum(1.0 / np.arange(j, d + 1)) / d for j in range(1, d + 1)])
        keep = self.explained_variance_ratio_ > expected
        return d if keep.all() else int(np.argmin(keep))


# --------------------------------------------------------------------------
# Регрессия через SVD
# --------------------------------------------------------------------------


def ridge_via_svd(X, y, tau: float) -> np.ndarray:
    """w(tau) = V diag( s_j / (s_j^2 + tau) ) U^T y.  tau = 0 -- обычный МНК."""
    U, S, Vt = np.linalg.svd(np.asarray(X, float), full_matrices=False)
    return Vt.T @ ((S / (S**2 + tau)) * (U.T @ y))


def effective_dof(X, tau: float) -> float:
    """df(tau) = sum_j s_j^2 / (s_j^2 + tau)."""
    S = np.linalg.svd(np.asarray(X, float), compute_uv=False)
    return float(np.sum(S**2 / (S**2 + tau)))


def pcr_weights(pca: PCA_SVD, X, y, m: int):
    """Регрессия на m главных компонентах: -> веса, RMSE на обучении."""
    G = np.hstack([pca.transform(X, n_components=m), np.ones((len(y), 1))])
    w, *_ = np.linalg.lstsq(G, y, rcond=None)
    return w, float(np.sqrt(np.mean((G @ w - y) ** 2)))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))
