"""Логистическая регрессия: метод Ньютона-Рафсона и IRLS.

Здесь только алгоритм. Графики -- plots.py, сценарий -- main.py.

Q(w) = sum_i log(1 + exp(-M_i)) + (lambda/2)||w||^2,   M_i = y_i <w, x_i>
grad = X^T (p - t) + lambda w,   H = X^T R X + lambda I,   R = diag(p(1-p))
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Численно устойчивая логистическая функция."""
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def log_loss(X, t, w, lam: float, penalty_mask) -> float:
    """Q(w); записано через logaddexp, чтобы не переполняться при больших |<w,x>|."""
    z = X @ w
    return float((np.logaddexp(0.0, z) - t * z).sum()
                 + 0.5 * lam * np.sum((w * penalty_mask) ** 2))


@dataclass
class FitHistory:
    loss: list[float] = field(default_factory=list)
    grad_norm: list[float] = field(default_factory=list)
    step_norm: list[float] = field(default_factory=list)


class LogisticRegressionNewton:
    """Обучение методом Ньютона-Рафсона (method="newton") или IRLS (method="irls").

    Это две алгебраически тождественные записи одного и того же шага:
        newton: w <- w - H^{-1} grad
        irls:   w <- (X^T R X + lam I)^{-1} X^T R z,   z = X w + R^{-1}(t - p)
    """

    def __init__(self, lam: float = 1.0, method: str = "newton", fit_intercept: bool = True,
                 max_iter: int = 100, tol: float = 1e-10):
        if method not in ("newton", "irls"):
            raise ValueError("method must be 'newton' or 'irls'")
        self.lam, self.method, self.fit_intercept = lam, method, fit_intercept
        self.max_iter, self.tol = max_iter, tol

    def _design(self, X) -> np.ndarray:
        X = np.asarray(X, float)
        return np.hstack([X, np.ones((len(X), 1))]) if self.fit_intercept else X

    def fit(self, X, y, verbose: bool = False) -> "LogisticRegressionNewton":
        """y задаётся в {0, 1} либо в {-1, +1}."""
        Xd = self._design(X)
        t = (np.asarray(y, float) > 0).astype(float)
        d = Xd.shape[1]

        mask = np.ones(d)                      # свободный член не регуляризуем
        if self.fit_intercept:
            mask[-1] = 0.0
        L = self.lam * np.diag(mask)

        w = np.zeros(d)
        self.history_ = FitHistory(loss=[log_loss(Xd, t, w, self.lam, mask)])

        for it in range(self.max_iter):
            p = sigmoid(Xd @ w)
            r = np.clip(p * (1.0 - p), 1e-10, None)      # веса IRLS
            grad = Xd.T @ (p - t) + L @ w
            H = Xd.T @ (Xd * r[:, None]) + L

            if self.method == "newton":
                delta = np.linalg.solve(H, grad)
                w_new = w - delta
            else:
                z = Xd @ w + (t - p) / r                 # рабочий отклик
                w_new = np.linalg.solve(H, Xd.T @ (r * z))
                delta = w - w_new

            # демпфирование, если функционал не убывает (почти разделимые выборки)
            step, loss_new = 1.0, log_loss(Xd, t, w_new, self.lam, mask)
            while loss_new > self.history_.loss[-1] + 1e-12 and step > 1e-4:
                step *= 0.5
                w_new = w - step * delta
                loss_new = log_loss(Xd, t, w_new, self.lam, mask)

            shift = float(np.linalg.norm(w_new - w))
            w = w_new
            self.history_.loss.append(loss_new)
            self.history_.grad_norm.append(float(np.linalg.norm(grad)))
            self.history_.step_norm.append(shift)
            if verbose:
                print(f"    итерация {it + 1:>2}: Q = {loss_new:.10f}, "
                      f"||grad|| = {self.history_.grad_norm[-1]:.3e}, ||dw|| = {shift:.3e}")
            if shift < self.tol:
                break

        self.n_iter_ = len(self.history_.step_norm)
        self.w_ = w
        self.coef_ = w[:-1] if self.fit_intercept else w
        self.intercept_ = float(w[-1]) if self.fit_intercept else 0.0
        p = sigmoid(Xd @ w)
        self.irls_weights_ = p * (1.0 - p)
        return self

    def decision_function(self, X) -> np.ndarray:
        return self._design(X) @ self.w_

    def predict_proba(self, X) -> np.ndarray:
        return sigmoid(self.decision_function(X))

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)


class LogisticRegressionGD:
    """Та же модель на обычном градиентном спуске -- только для сравнения скорости."""

    def __init__(self, lam: float = 1.0, lr: float = 0.01, max_iter: int = 5000,
                 fit_intercept: bool = True):
        self.lam, self.lr, self.max_iter, self.fit_intercept = lam, lr, max_iter, fit_intercept

    def _design(self, X) -> np.ndarray:
        X = np.asarray(X, float)
        return np.hstack([X, np.ones((len(X), 1))]) if self.fit_intercept else X

    def fit(self, X, y) -> "LogisticRegressionGD":
        Xd = self._design(X)
        t = (np.asarray(y, float) > 0).astype(float)
        mask = np.ones(Xd.shape[1])
        if self.fit_intercept:
            mask[-1] = 0.0

        w = np.zeros(Xd.shape[1])
        self.history_ = FitHistory(loss=[log_loss(Xd, t, w, self.lam, mask)])
        for _ in range(self.max_iter):
            grad = Xd.T @ (sigmoid(Xd @ w) - t) + self.lam * (w * mask)
            w = w - self.lr * grad
            self.history_.loss.append(log_loss(Xd, t, w, self.lam, mask))
            self.history_.grad_norm.append(float(np.linalg.norm(grad)))

        self.w_ = w
        self.coef_ = w[:-1] if self.fit_intercept else w
        self.intercept_ = float(w[-1]) if self.fit_intercept else 0.0
        return self

    def predict_proba(self, X) -> np.ndarray:
        return sigmoid(self._design(X) @ self.w_)

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)
