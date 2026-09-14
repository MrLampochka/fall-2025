"""Загрузка и предобработка датасета Body Performance (Kaggle).

13393 объекта, 11 признаков, 4 класса физической подготовки A/B/C/D.
Скачивается через kagglehub во время выполнения, в репозитории не хранится.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATASET = "kukuroo3/body-performance-data"
TARGET = "class"


def load_body_performance():
    """-> X, y (0..K-1), имена классов, имена признаков."""
    import kagglehub

    csv = next(iter(sorted(Path(kagglehub.dataset_download(DATASET)).rglob("*.csv"))))
    df = pd.read_csv(csv)

    labels = df[TARGET].astype(str).to_numpy()
    class_names = sorted(pd.unique(labels).tolist())
    y = np.searchsorted(np.array(class_names), labels).astype(int)

    features = df.drop(columns=[TARGET]).copy()
    features["gender"] = (features["gender"].astype(str).str.upper() == "M").astype(float)
    return features.astype(float).to_numpy(), y, class_names, features.columns.tolist()


def stratified_split(X, y, sizes=(0.6, 0.2, 0.2), seed=42):
    """Стратифицированное разбиение на train/val/test."""
    rng = np.random.default_rng(seed)
    groups: list[list[np.ndarray]] = [[], [], []]
    for c in np.unique(y):
        pool = np.where(y == c)[0]
        rng.shuffle(pool)
        n_tr = int(round(sizes[0] * len(pool)))
        n_va = int(round(sizes[1] * len(pool)))
        groups[0].append(pool[:n_tr])
        groups[1].append(pool[n_tr : n_tr + n_va])
        groups[2].append(pool[n_tr + n_va :])

    parts = []
    for group in groups:
        ids = np.concatenate(group)
        rng.shuffle(ids)
        parts += [X[ids], y[ids]]
    return tuple(parts)


def standardize(train, *others):
    """Z-нормировка по статистикам обучающей выборки."""
    mu, sd = train.mean(axis=0), train.std(axis=0)
    sd[sd == 0] = 1.0
    return [(a - mu) / sd for a in (train, *others)]


def add_bias(X):
    """Константный признак для свободного члена."""
    return np.hstack([X, np.ones((X.shape[0], 1))])
