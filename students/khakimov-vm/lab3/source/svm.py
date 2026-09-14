"""SVM с мягким зазором: решение двойственной задачи по лямбда.

Здесь только алгоритм. Графики -- plots.py, сценарий -- main.py.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def linear_kernel():
    """K(x, z) = <x, z>."""
    return lambda A, B: A @ B.T


def polynomial_kernel(degree: int = 3, gamma: float = 1.0, coef0: float = 1.0):
    """K(x, z) = (gamma <x, z> + coef0)^degree."""
    return lambda A, B: (gamma * (A @ B.T) + coef0) ** degree


def rbf_kernel(gamma: float = 1.0):
    """K(x, z) = exp(-gamma ||x - z||^2)."""

    def k(A, B):
        sq = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2.0 * A @ B.T
        return np.exp(-gamma * np.maximum(sq, 0.0))

    return k


KERNELS = {"linear": linear_kernel, "poly": polynomial_kernel, "rbf": rbf_kernel}


class KernelSVM:
    """Двойственная задача:  1/2 l^T Q l - 1^T l -> min,  0 <= l <= C,  l^T y = 0.

    Q_ij = y_i y_j K(x_i, x_j). Решается scipy.optimize.minimize (SLSQP)
    с аналитическим градиентом Ql - 1.
    """

    def __init__(self, C: float = 1.0, kernel: str = "linear", tol: float = 1e-6,
                 **kernel_params):
        self.C, self.kernel_name, self.tol = C, kernel, tol
        self.kernel = KERNELS[kernel](**kernel_params)

    def fit(self, X, y, verbose: bool = False) -> "KernelSVM":
        """y в {-1, +1}."""
        X, y = np.asarray(X, float), np.asarray(y, float)
        n = len(y)
        Q = np.outer(y, y) * self.kernel(X, X)

        res = minimize(
            fun=lambda l: 0.5 * l @ Q @ l - l.sum(),
            x0=np.zeros(n),
            jac=lambda l: Q @ l - 1.0,
            bounds=[(0.0, self.C)] * n,
            constraints=[{"type": "eq",
                          "fun": lambda l: float(l @ y),
                          "jac": lambda l: y}],
            method="SLSQP",
            options={"maxiter": 500, "ftol": 1e-9},
        )
        lam = np.clip(res.x, 0.0, self.C)

        self.opt_result_ = res
        self.lambda_ = lam
        self.dual_objective_ = float(lam.sum() - 0.5 * lam @ Q @ lam)

        sv = lam > self.tol                       # опорные векторы
        self.support_ = np.where(sv)[0]
        self.X_sv_, self.y_sv_, self.lambda_sv_ = X[sv], y[sv], lam[sv]

        # b усредняется по граничным опорным векторам (0 < lambda < C),
        # для которых y_i (<w, x_i> - b) = 1
        on_margin = sv & (lam < self.C - self.tol)
        idx = np.where(on_margin)[0] if on_margin.any() else self.support_
        raw = (self.lambda_sv_ * self.y_sv_) @ self.kernel(self.X_sv_, X[idx])
        self.b_ = float(np.mean(raw - y[idx]))

        self.w_ = ((self.lambda_sv_ * self.y_sv_) @ self.X_sv_
                   if self.kernel_name == "linear" else None)

        if verbose:
            print(f"    SLSQP: {res.message}, итераций {res.nit}, "
                  f"L(lambda) = {self.dual_objective_:.4f}, "
                  f"опорных векторов {self.support_.size}/{n}")
        return self

    def decision_function(self, X) -> np.ndarray:
        """a(x) = sum_i lambda_i y_i K(x_i, x) - b."""
        K = self.kernel(self.X_sv_, np.asarray(X, float))
        return (self.lambda_sv_ * self.y_sv_) @ K - self.b_

    def predict(self, X) -> np.ndarray:
        return np.sign(self.decision_function(X))

    def margin_width(self) -> float:
        """Ширина полосы 2/||w||; норма считается через ядро."""
        a = self.lambda_sv_ * self.y_sv_
        return float(2.0 / np.sqrt(max(a @ self.kernel(self.X_sv_, self.X_sv_) @ a, 1e-12)))

    def kkt_violation(self, X, y) -> float:
        """Максимальное нарушение условий ККТ.

        lambda = 0 -> M >= 1;  0 < lambda < C -> M = 1;  lambda = C -> M <= 1.
        """
        M = y * self.decision_function(X)
        lam = self.lambda_
        v = np.zeros_like(lam)
        free = lam <= self.tol
        edge = (lam > self.tol) & (lam < self.C - self.tol)
        bound = lam >= self.C - self.tol
        v[free] = np.maximum(0.0, 1.0 - M[free])
        v[edge] = np.abs(M[edge] - 1.0)
        v[bound] = np.maximum(0.0, M[bound] - 1.0)
        return float(v.max()) if v.size else 0.0
