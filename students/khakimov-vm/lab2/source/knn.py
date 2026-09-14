"""KNN с окном Парзена переменной ширины, LOO, отбор эталонов.

Здесь только алгоритм. Графики -- plots.py, сценарий -- main.py.
"""

from __future__ import annotations

import numpy as np

KERNELS = {
    "gaussian": lambda u: np.exp(-0.5 * u**2),
    "epanechnikov": lambda u: np.maximum(0.0, 0.75 * (1.0 - u**2)),
    "triangular": lambda u: np.maximum(0.0, 1.0 - np.abs(u)),
    "rectangular": lambda u: (np.abs(u) <= 1.0).astype(float),
}


def pairwise_distances(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Матрица евклидовых расстояний (len(A), len(B))."""
    sq = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2.0 * A @ B.T
    return np.sqrt(np.maximum(sq, 0.0))


class ParzenKNN:
    """Gamma_c(x) = sum_{i in kNN, y_i = c} K(rho(x, x_i) / h(x)),  h(x) = rho(x, x_(k+1))."""

    def __init__(self, k: int = 5, kernel: str = "gaussian") -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k, self.kernel_name, self.kernel = k, kernel, KERNELS[kernel]

    def fit(self, X, y) -> "ParzenKNN":
        self.X_, self.y_ = np.asarray(X, float), np.asarray(y)
        self.classes_ = np.unique(self.y_)
        return self

    def _scores(self, D: np.ndarray) -> np.ndarray:
        """Веса классов по готовой матрице расстояний до обучающих объектов."""
        n_query, n_train = D.shape
        k = min(self.k, n_train - 1) if n_train > 1 else 1
        order = np.argsort(D, axis=1, kind="stable")
        rows = np.arange(n_query)[:, None]

        neigh = order[:, :k]
        h = D[rows, order[:, [min(k, n_train - 1)]]]   # расстояние до (k+1)-го соседа
        w = self.kernel(D[rows, neigh] / np.where(h <= 1e-12, 1e-12, h))

        labels = self.y_[neigh]
        return np.stack([np.where(labels == c, w, 0.0).sum(1) for c in self.classes_], axis=1)

    def decision_scores(self, X) -> np.ndarray:
        return self._scores(pairwise_distances(np.asarray(X, float), self.X_))

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.decision_scores(X), axis=1)]

    def margins(self, X, y) -> np.ndarray:
        """M(x) = Gamma_y(x) - max_{c != y} Gamma_c(x)."""
        return _margins_from_scores(self.decision_scores(X), y, self.classes_)


def _margins_from_scores(scores: np.ndarray, y, classes) -> np.ndarray:
    idx = np.searchsorted(classes, y)
    rows = np.arange(len(y))
    own = scores[rows, idx]
    rival = scores.copy()
    rival[rows, idx] = -np.inf
    return own - rival.max(axis=1)


def loo_distances(X: np.ndarray) -> np.ndarray:
    """Матрица расстояний с +inf на диагонали: объект не является своим соседом."""
    D = pairwise_distances(X, X)
    np.fill_diagonal(D, np.inf)
    return D


def _loo_scores(X, y, k: int, kernel: str, D: np.ndarray | None = None):
    """Оценки классов в режиме LOO."""
    model = ParzenKNN(k=k, kernel=kernel)
    model.X_, model.y_, model.classes_ = X, y, np.unique(y)
    return model._scores(loo_distances(X) if D is None else D), model.classes_


def loo_risk_curve(X, y, ks: list[int], kernel: str = "gaussian") -> np.ndarray:
    """LOO-риск для набора значений k.

    Матрица расстояний считается один раз на все k, поэтому полный скользящий
    контроль стоит O(n^2 log n), а не n отдельных обучений.
    """
    X = np.asarray(X, float)
    D = loo_distances(X)
    risks = []
    for k in ks:
        scores, classes = _loo_scores(X, y, k, kernel, D=D)
        risks.append(float(np.mean(classes[np.argmax(scores, axis=1)] != y)))
    return np.array(risks)


def stolp(X, y, k: int = 5, kernel: str = "gaussian", delta: float = 0.0,
          max_errors: int = 0):
    """Отбор эталонов STOLP.

    -> индексы эталонов, LOO-отступы всех объектов, порядок добавления эталонов.
    """
    X, y = np.asarray(X, float), np.asarray(y)
    scores, classes = _loo_scores(X, y, k, kernel)
    all_margins = _margins_from_scores(scores, y, classes)

    kept = np.where(all_margins >= delta)[0]          # выбросы M < delta отброшены
    omega = []
    for c in classes:                                 # по одному эталону на класс:
        pool = kept[y[kept] == c]                     # объект с наибольшим отступом
        omega.append(int(pool[np.argmax(all_margins[pool])]))

    while len(omega) < len(kept):
        model = ParzenKNN(k=min(k, len(omega)), kernel=kernel).fit(X[omega], y[omega])
        # ошибка -- именно неверный ответ: при ничьей отступ равен нулю
        errors = np.where(model.predict(X[kept]) != y[kept])[0]
        if errors.size <= max_errors:
            break
        m = model.margins(X[kept], y[kept])
        worst = int(kept[errors[np.argmin(m[errors])]])
        if worst in omega:
            break
        omega.append(worst)

    return np.array(sorted(omega)), all_margins, list(omega)


def condensed_nearest_neighbor(X, y, seed: int = 0) -> np.ndarray:
    """CNN (Hart): жадное сжатие выборки по правилу 1-NN."""
    X, y = np.asarray(X, float), np.asarray(y)
    rng = np.random.default_rng(seed)
    omega = [int(np.where(y == c)[0][0]) for c in np.unique(y)]

    changed = True
    while changed:
        changed = False
        for i in map(int, rng.permutation(len(X))):
            if i in omega:
                continue
            d = np.linalg.norm(X[omega] - X[i], axis=1)
            if y[omega][int(np.argmin(d))] != y[i]:
                omega.append(i)
                changed = True
    return np.array(sorted(omega))
