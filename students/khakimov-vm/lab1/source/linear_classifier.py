"""Линейный классификатор: отступы, потери, SGD с инерцией.

Здесь только алгоритм. Данные -- data.py, графики -- plots.py,
сценарий эксперимента -- main.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------
# Отступы и функция потерь
# --------------------------------------------------------------------------


def margins(X: np.ndarray, y: np.ndarray, W: np.ndarray) -> np.ndarray:
    """M_i = <w_{y_i}, x_i> - max_{k != y_i} <w_k, x_i>."""
    S = X @ W
    rows = np.arange(len(y))
    rival = S.copy()
    rival[rows, y] = -np.inf
    return S[rows, y] - rival.max(axis=1)


def loss_from_margin(M, kind: str = "squared_hinge"):
    """quadratic: (1-M)^2;  squared_hinge: max(0, 1-M)^2."""
    t = 1.0 - np.asarray(M, dtype=float)
    return np.maximum(t, 0.0) ** 2 if kind == "squared_hinge" else t**2


def empirical_risk(X, y, W, kind: str = "squared_hinge") -> float:
    return float(loss_from_margin(margins(X, y, W), kind).mean())


def loss_grad_single(x, y_true: int, W, kind="squared_hinge", lambda_l2=0.0):
    """Потеря, отступ и градиент на одном объекте.

    dL/dW[:, y] = L'(M) x,  dL/dW[:, k*] = -L'(M) x,  L'(M) = -2(1-M).
    Плюс lambda*W от регуляризатора (строка смещения не штрафуется).
    """
    s = x @ W
    rival = s.copy()
    rival[y_true] = -np.inf
    k = int(rival.argmax())
    M = float(s[y_true] - s[k])

    t = 1.0 - M
    if kind == "squared_hinge":
        t = max(0.0, t)

    grad = lambda_l2 * W
    grad[-1] = 0.0
    grad[:, y_true] += -2.0 * t * x
    grad[:, k] += 2.0 * t * x
    return t * t, M, grad


def steepest_step(x: np.ndarray) -> float:
    """Оптимальный шаг для квадратичной потери: h* = 1/(4||x||^2)."""
    return 1.0 / (4.0 * float(x @ x) + 1e-12)


# --------------------------------------------------------------------------
# Инициализация весов
# --------------------------------------------------------------------------


def init_correlation(X, y, n_classes: int) -> np.ndarray:
    """w_jk = <t_k, f_j> / <f_j, f_j>, где t_k = +-1 разметка класса k."""
    W = np.zeros((X.shape[1], n_classes))
    denom = np.einsum("ij,ij->j", X, X) + 1e-12
    for k in range(n_classes):
        W[:, k] = (X.T @ np.where(y == k, 1.0, -1.0)) / denom
    return W


def init_random(d: int, n_classes: int, rng: np.random.Generator) -> np.ndarray:
    """w ~ U(-1/2d, 1/2d)."""
    lim = 1.0 / (2.0 * d)
    return rng.uniform(-lim, lim, size=(d, n_classes))


# --------------------------------------------------------------------------
# Обучение
# --------------------------------------------------------------------------


@dataclass
class TrainConfig:
    iters: int = 60_000
    lr: float = 3e-4
    momentum: float = 0.5          # коэффициент инерции
    lambda_l2: float = 1e-4
    forget: float = 1e-3           # темп забывания в рекуррентной оценке Q
    loss: str = "squared_hinge"
    sampling: str = "random"       # random | margin | worst
    steepest: bool = False         # шаг h* вместо постоянного
    steepest_scale: float = 1.0    # демпфирование: h = scale * h*
    refresh_every: int = 500       # период пересчёта кэша отступов
    seed: int = 42
    log_every: int = 200


@dataclass
class TrainResult:
    W: np.ndarray
    Q_hist: list[float] = field(default_factory=list)
    M_hist: list[float] = field(default_factory=list)
    steps: list[int] = field(default_factory=list)


def _sample_index(rng, sampling: str, cached: np.ndarray) -> int:
    """random -- равномерно; margin -- p ~ 1/(|M|+eps); worst -- из 128 худших."""
    n = cached.size
    if sampling == "random":
        return int(rng.integers(n))
    if sampling == "margin":
        p = 1.0 / (np.abs(cached) + 1e-2)
        return int(rng.choice(n, p=p / p.sum()))
    if sampling == "worst":
        k = min(128, n)
        return int(rng.choice(np.argpartition(cached, k - 1)[:k]))
    raise ValueError(f"unknown sampling: {sampling}")


def train_sgd(X, y, cfg: TrainConfig, W0=None) -> TrainResult:
    """SGD с инерцией: v <- mu*v - h*grad;  W <- W + v.

    Качество отслеживается рекуррентно: Q <- lam*L_i + (1-lam)*Q.
    """
    rng = np.random.default_rng(cfg.seed)
    n, d = X.shape
    n_classes = int(y.max()) + 1

    W = init_random(d, n_classes, rng) if W0 is None else W0.copy()
    V = np.zeros_like(W)

    warm = rng.choice(n, size=min(256, n), replace=False)
    Q = float(loss_from_margin(margins(X[warm], y[warm], W), cfg.loss).mean())

    res = TrainResult(W=W, Q_hist=[Q], steps=[0])
    cached = margins(X, y, W)

    for t in range(1, cfg.iters + 1):
        if cfg.sampling != "random" and t % cfg.refresh_every == 1:
            cached = margins(X, y, W)

        i = _sample_index(rng, cfg.sampling, cached)
        loss_i, M_i, grad_i = loss_grad_single(
            X[i], int(y[i]), W, kind=cfg.loss, lambda_l2=cfg.lambda_l2
        )

        h = cfg.steepest_scale * steepest_step(X[i]) if cfg.steepest else cfg.lr
        V = cfg.momentum * V - h * grad_i
        W += V

        Q = cfg.forget * loss_i + (1.0 - cfg.forget) * Q
        if t % cfg.log_every == 0:
            res.Q_hist.append(Q)
            res.M_hist.append(M_i)
            res.steps.append(t)
        if not np.isfinite(W).all():
            raise FloatingPointError(f"расходимость на итерации {t}")

    res.W = W
    return res


def train_multistart(X, y, X_val, y_val, cfg: TrainConfig, n_starts: int = 5):
    """Несколько случайных инициализаций, лучшая по валидации."""
    best, best_acc, accs = None, -1.0, []
    for s in range(n_starts):
        res = train_sgd(X, y, TrainConfig(**{**cfg.__dict__, "seed": cfg.seed + 100 * s}))
        acc = accuracy(y_val, predict(X_val, res.W))
        accs.append(acc)
        if acc > best_acc:
            best_acc, best = acc, res
    return best, accs


# --------------------------------------------------------------------------
# Предсказание, метрики, проверка градиента
# --------------------------------------------------------------------------


def predict(X, W) -> np.ndarray:
    return np.argmax(X @ W, axis=1)


def accuracy(y_true, y_pred) -> float:
    return float(np.mean(y_true == y_pred))


def margin_profile(X, y, W) -> dict[str, float]:
    """Доли шумовых, пограничных и надёжных объектов."""
    M = margins(X, y, W)
    return {
        "P(M<0) шумовые/ошибки": float((M < 0).mean()),
        "P(0<=M<1) пограничные": float(((M >= 0) & (M < 1)).mean()),
        "P(M>=1) надёжные": float((M >= 1).mean()),
        "M_min": float(M.min()),
        "M_mean": float(M.mean()),
        "M_max": float(M.max()),
    }


def check_gradient(x, y_true, W, kind="quadratic", lambda_l2=1e-3, eps=1e-6) -> float:
    """Сверка аналитического градиента с центральной конечной разностью."""
    _, _, grad = loss_grad_single(x, y_true, W, kind=kind, lambda_l2=lambda_l2)

    def Q(Wm):
        M = margins(x[None, :], np.array([y_true]), Wm)[0]
        return float(loss_from_margin(M, kind)) + lambda_l2 / 2 * float((Wm[:-1] ** 2).sum())

    num = np.zeros_like(W)
    for a in range(W.shape[0]):
        for b in range(W.shape[1]):
            Wp, Wm = W.copy(), W.copy()
            Wp[a, b] += eps
            Wm[a, b] -= eps
            num[a, b] = (Q(Wp) - Q(Wm)) / (2 * eps)
    return float(np.abs(num - grad).max())
