"""Данные для лабораторной №4."""

from __future__ import annotations

import numpy as np


def make_collinear_regression(n=120, d=30, rank=5, eps=0.02, noise=1.0, seed=42):
    """Выборка с заранее известной эффективной размерностью.

    X = Z A + eps*шум, где Z -- n x rank латентных факторов, A -- rank x d матрица
    смешивания. Матрица объектов почти вырождена: эффективный ранг равен rank,
    остальные d - rank направлений содержат только шум. Целевая переменная
    зависит только от латентных факторов, поэтому истинный ответ известен точно.
    """
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, rank))
    A = rng.normal(size=(rank, d))
    X = Z @ A + eps * rng.normal(size=(n, d))
    y = Z @ (3.0 * rng.normal(size=rank)) + noise * rng.normal(size=n)
    return X, y


def standardize(train, *others):
    """Z-нормировка по статистикам обучающей выборки."""
    mu, sd = train.mean(axis=0), train.std(axis=0)
    sd[sd == 0] = 1.0
    return [(a - mu) / sd for a in (train, *others)]


def center(train, *others):
    """Только центрирование (масштабы признаков сохраняются)."""
    mu = train.mean(axis=0)
    return [a - mu for a in (train, *others)]
