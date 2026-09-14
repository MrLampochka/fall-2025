"""Лабораторная работа №2: метрическая классификация. Сценарий эксперимента.

Запуск: python main.py
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

import plots
from knn import KERNELS, ParzenKNN, condensed_nearest_neighbor, loo_risk_curve, stolp

KS = list(range(1, 31))
# при равном LOO-риске предпочитаем гладкое ядро: прямоугольное вырождается
# в обычное голосование большинства и даёт много ничьих
KERNEL_PRIORITY = {"epanechnikov": 0, "triangular": 1, "gaussian": 2, "rectangular": 3}


def standardize(train, *others):
    mu, sd = train.mean(axis=0), train.std(axis=0)
    sd[sd == 0] = 1.0
    return [(a - mu) / sd for a in (train, *others)]


def loo_risk_sklearn(X, y, ks, weights: str) -> np.ndarray:
    """LOO-риск эталонной реализации (честный полный перебор объектов)."""
    risks = []
    for k in ks:
        errors = 0
        for i in range(len(y)):
            mask = np.ones(len(y), dtype=bool)
            mask[i] = False
            model = KNeighborsClassifier(n_neighbors=k, weights=weights).fit(X[mask], y[mask])
            errors += int(model.predict(X[i : i + 1])[0] != y[i])
        risks.append(errors / len(y))
    return np.array(risks)


def main() -> None:
    t0 = time.time()
    print("=== Лабораторная работа №2. Метрическая классификация ===\n")

    # --- данные -----------------------------------------------------------
    data = load_wine()
    X, y = data.data, data.target
    names = list(data.target_names)
    print(f"Датасет: Wine ({X.shape[0]} объектов, {X.shape[1]} признаков, "
          f"{len(names)} класса: {names})")
    print("Баланс классов:", np.bincount(y).tolist())
    print("Разброс масштабов признаков (min/max std):",
          f"{X.std(0).min():.3f} / {X.std(0).max():.1f}\n")

    Xtr_raw, Xte_raw, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42,
                                                  stratify=y)
    Xtr, Xte = standardize(Xtr_raw, Xte_raw)

    # --- п.3-4: подбор k скользящим контролем -----------------------------
    risks = {kernel: loo_risk_curve(Xtr, ytr, KS, kernel=kernel) for kernel in KERNELS}
    risks_sk = {"sklearn KNN (uniform)": loo_risk_sklearn(Xtr, ytr, KS, "uniform"),
                "sklearn KNN (distance)": loo_risk_sklearn(Xtr, ytr, KS, "distance")}

    print("Подбор k по LOO (на обучающей выборке):")
    best = {}
    for name, r in [*risks.items(), *risks_sk.items()]:
        best[name] = (KS[int(np.argmin(r))], float(r.min()))
        print(f"  {name:<24} k* = {best[name][0]:<3} LOO-риск = {r.min():.4f}")

    kernel = min(risks, key=lambda kk: (round(risks[kk].min(), 6), KERNEL_PRIORITY[kk]))
    k_star = KS[int(np.argmin(risks[kernel]))]
    print(f"\nВыбрано: ядро {kernel}, k* = {k_star}\n")
    plots.loo_figure(KS, risks, risks_sk, k_star, "01_loo_kernels.png")

    # обоснование нормировки
    risks_raw = loo_risk_curve(Xtr_raw, ytr, KS, kernel=kernel)
    plots.scaling_figure(KS, risks[kernel], risks_raw, "02_scaling_effect.png")
    print(f"LOO-риск без стандартизации: {risks_raw.min():.4f} "
          f"(k = {KS[int(np.argmin(risks_raw))]}), со стандартизацией: "
          f"{risks[kernel].min():.4f}\n")

    # --- п.6-7: отбор эталонов -------------------------------------------
    proto_stolp, all_margins, stolp_order = stolp(Xtr, ytr, k=k_star, kernel=kernel)
    proto_cnn = condensed_nearest_neighbor(Xtr, ytr)
    for label, idx in [("STOLP", proto_stolp), ("CNN  ", proto_cnn)]:
        print(f"{label}: отобрано {len(idx)} эталонов из {len(ytr)} "
              f"({len(idx) / len(ytr):.1%})")
    print(f"Выбросов (M < 0) в обучающей выборке: {(all_margins < 0).sum()}\n")

    plots.margins_figure(all_margins, "03_margins.png")
    Z = PCA(n_components=2, random_state=42).fit_transform(Xtr)
    plots.prototypes_figure(Z, ytr, [proto_stolp, proto_cnn],
                            [f"STOLP: {len(proto_stolp)} эталонов",
                             f"CNN: {len(proto_cnn)} эталонов"],
                            names, k_star, kernel, "04_prototypes.png")

    # --- п.5, 8: сравнение качества --------------------------------------
    n_classes = len(np.unique(ytr))

    def k_for_prototypes(n_proto: int) -> int:
        """На |Omega| эталонах k = k* вырождает ответ в мажоритарный класс."""
        return max(1, min(k_star, n_proto // n_classes))

    def parzen(idx=None):
        if idx is None:
            return ParzenKNN(k=k_star, kernel=kernel).fit(Xtr, ytr), len(ytr)
        model = ParzenKNN(k=k_for_prototypes(len(idx)), kernel=kernel)
        return model.fit(Xtr[idx], ytr[idx]), len(idx)

    models = {
        "Парзен KNN (вся выборка)": parzen(),
        "Парзен KNN + STOLP": parzen(proto_stolp),
        "Парзен KNN + CNN": parzen(proto_cnn),
        "sklearn KNN (uniform)": (
            KNeighborsClassifier(n_neighbors=best["sklearn KNN (uniform)"][0])
            .fit(Xtr, ytr), len(ytr)),
        "sklearn KNN (distance)": (
            KNeighborsClassifier(n_neighbors=best["sklearn KNN (distance)"][0],
                                 weights="distance").fit(Xtr, ytr), len(ytr)),
    }

    print(f"{'модель':<28}{'|обуч. выборка|':>16}{'test acc':>10}{'macro-F1':>10}{'t, мс':>9}")
    results = {}
    for name, (model, size) in models.items():
        t = time.perf_counter()
        pred = model.predict(Xte)
        dt = (time.perf_counter() - t) * 1000
        acc = float(np.mean(pred == yte))
        results[name] = (acc, pred)
        print(f"{name:<28}{size:>16}{acc:>10.4f}"
              f"{f1_score(yte, pred, average='macro'):>10.4f}{dt:>9.2f}")

    # кривая сжатия: эталоны добавляются по одному, меряем качество на префиксах
    sizes, accs = [], []
    for m_size in range(n_classes, len(stolp_order) + 1):
        model, _ = parzen(np.array(stolp_order[:m_size]))
        sizes.append(m_size)
        accs.append(float(np.mean(model.predict(Xte) == yte)))
    plots.compression_figure(sizes, accs, results["Парзен KNN (вся выборка)"][0],
                             len(ytr), (len(proto_cnn), results["Парзен KNN + CNN"][0]),
                             "05_compression.png")
    print("\nКривая сжатия STOLP (число эталонов -> test accuracy):")
    for s, a in zip(sizes, accs):
        print(f"  {s:>3} эталонов -> {a:.4f}")

    shown = ["Парзен KNN (вся выборка)", "Парзен KNN + STOLP", "sklearn KNN (uniform)"]
    plots.confusion_figure([confusion_matrix(yte, results[n][1]) for n in shown],
                           shown, names, "06_confusion.png")

    print(f"\nГрафики сохранены в {plots.ASSETS}")
    print(f"Время работы: {time.time() - t0:.1f} c")


if __name__ == "__main__":
    main()
