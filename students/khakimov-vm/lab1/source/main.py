import kagglehub
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier


def scores_and_margins(X: np.ndarray, y: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Линейные скоры и отступы для многоклассовой линейной модели.

    scores[i, k] = <x_i, w_k>
    margin[i] = scores[i, y_i] - max_{k != y_i} scores[i, k]
    """
    scores = X @ W  # (n, K)

    n = y.shape[0]
    true_scores = scores[np.arange(n), y]
    tmp = scores.copy()
    tmp[np.arange(n), y] = -np.inf
    max_other = tmp.max(axis=1)
    margins = true_scores - max_other
    return scores, margins

def get_margins(X: np.ndarray, y: np.ndarray, W: np.ndarray) -> np.ndarray:
    _, margins = scores_and_margins(X, y, W)
    return margins


# 1) График Q(t)
def Q_plot(Q_hist, save_path=None, show=True):
    plt.figure(figsize=(8, 4))
    plt.plot(Q_hist, label="Q(t)")
    plt.title("Рекуррентная оценка качества Q(t)")
    plt.xlabel("итерация t")
    plt.ylabel("Q")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close()

# 1) График M(t)
def M_plot(M_hist, save_path=None, show=True):
    plt.figure(figsize=(8, 4))
    plt.plot(M_hist, label="M(t)")
    plt.title("Отступ M(t) для выбранного объекта на каждой итерации")
    plt.xlabel("итерация t")
    plt.ylabel("M")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close()

# 2) Гистограмма margins
def margins_histogram(margins, save_path=None, show=True):
    plt.figure(figsize=(8, 4))
    plt.hist(margins, bins=50, alpha=0.8, label="M_i")
    plt.axvline(0, color="k", linestyle="--", label="M=0")
    plt.axvline(1, color="gray", linestyle="--", label="M=1")
    plt.title("Распределение отступов M_i")
    plt.xlabel("margin M_i")
    plt.ylabel("count")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close()

# 3) Ранжирование margins
def margins_ranking(margins, save_path=None, show=True):
    m_sorted = np.sort(margins)
    plt.figure(figsize=(10, 4))
    plt.plot(np.arange(len(m_sorted)), m_sorted, label="M_i (sorted)")
    plt.axhline(0, color="k", linestyle="--", label="M=0")
    plt.axhline(1, color="gray", linestyle="--", label="M=1")
    plt.title("Ранжирование объектов по отступу M_i")
    plt.xlabel("i (после сортировки)")
    plt.ylabel("margin M_i")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close()

def evaluate(Xte: np.ndarray, yte: np.ndarray, W: np.ndarray):
    # scores и предсказания
    scores, margins = scores_and_margins(Xte, yte, W)
    y_pred: np.ndarray = scores.argmax(axis=1)
    acc = (y_pred == yte).mean()

    # доли
    p_err = (margins < 0).mean()
    p_border = ((margins >= 0) & (margins < 1)).mean()
    p_reliable = (margins >= 1).mean()

    print(f"accuracy = {acc:.4f}")
    print(f"errors   P(M<0)     = {p_err:.4f}")
    print(f"border   P(0<=M<1)  = {p_border:.4f}")
    print(f"reliable P(M>=1)    = {p_reliable:.4f}")
    print(f"margin min/mean/max = {margins.min():.3f} / {margins.mean():.3f} / {margins.max():.3f}")
    
def add_bias(X):
    # Добавляем фиктивный признак для свободного члена (bias)
    return np.hstack([-np.ones((X.shape[0], 1)), X])

def square_hinge_loss(x: np.ndarray, y_true: int, W: np.ndarray):
    """
    Loss: Q(M) = (1 - M)^2

    x: (d,)
    y_true: int
    W: (d, K)
    return: loss (float), margin (float), grad (d, K)
    """
    scores = x @ W  # (K,)

    scores_z = scores.copy()
    scores_z[y_true] = -np.inf

    j = int(scores_z.argmax())

    margin = float(scores[y_true] - scores[j])
    t = max(0.0, 1.0 - margin)  # (1 - M)
    loss = t * t

    grad = np.zeros_like(W)
    if t > 0.0:
        grad[:, y_true] = (-2.0 * t) * x  # толкаем истинный класс вверх
        grad[:, j] = (+2.0 * t) * x  # толкаем конкурента вниз
    return loss, margin, grad

def margin_grad_square_hinge_loss(x: np.ndarray, y_true: int, W: np.ndarray, lambda_l2: float = 0.0):
    """
    Линейные скоры: g(x) = x @ W
    Margin: M = g_y - max_{j!=y} g_j  (берём конкурента j*)

    L2: + (lambda_l2/2) * ||W||^2  => в градиенте + lambda_l2 * W

    x: (d,)
    y_true: int
    W: (d, K)
    lambda_l2: float
    return: loss (float), margin (float), grad (d, K)
    """
    scores = x @ W  # (K,)
    scores_z = scores.copy()
    scores_z[y_true] = -np.inf

    j = int(scores_z.argmax())

    margin = float(scores[y_true] - scores[j])
    t = max(0.0, 1.0 - margin)  # (1 - M)
    loss = t * t

    grad = lambda_l2 * W  # L2-часть градиента
    grad[:, y_true] += (-2.0 * t) * x  # толкаем истинный класс вверх
    grad[:, j] += (+2.0 * t) * x  # толкаем конкурента вниз
    return loss, margin, grad

# 1. выбрать датасет для классификации, например на kaggle;
def load_df_from_kaggle(path: str) -> pd.DataFrame:
    """
    Загрузка датасета из Kaggle.
    """
    dataset_dir = Path(kagglehub.dataset_download(path))
    csv_files = list(dataset_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"Не найдено ни одного .csv в датасете: {dataset_dir}")

    df = pd.read_csv(csv_files[0])
    return df

def choose_index_by_margin(rng, margins, mode="worst", pool=128):
    # случайный обьект
    n = len(margins)
    if mode == "random":
        return int(rng.integers(n))

    bad = np.where(margins < 1.0)[0]
    if len(bad) == 0:
        return int(rng.integers(n))

    # выбрать среди худших обьектов
    k = min(pool, len(bad))
    if mode == "worst":
        cands = bad[np.argpartition(margins[bad], k - 1)[:k]]
        return int(rng.choice(cands))

    # выбрать среди худших по абсолютному отступу
    if mode == "abs":
        abs_bad = np.abs(margins[bad])
        cands = bad[np.argpartition(abs_bad, k - 1)[:k]]
        return int(rng.choice(cands))
    raise ValueError(f"Unknown sample mode: {mode}")

def init_weights_correlation(Xtr, ytr, K, scale=0.01):
    """
    инициализация весов на основе корреляции признаков с классами
    """
    d = Xtr.shape[1]
    W = np.zeros((d, K), dtype=float)
    X_no_bias = Xtr[:, 1:]
    for k in range(K):
        pos = ytr == k
        if not np.any(pos) or np.all(pos):
            continue
        W[1:, k] = X_no_bias[pos].mean(axis=0) - X_no_bias[~pos].mean(axis=0)
    norm = float(np.linalg.norm(W))
    if norm > 0.0:
        W *= scale / norm
    return W

def objective_full(X, y, W, lambda_l2):
    """
    функция потерь
    """
    margins = get_margins(X, y, W)
    loss = float(np.mean(np.maximum(0.0, 1.0 - margins) ** 2))
    reg = 0.5 * lambda_l2 * float(np.sum(W * W))
    return loss + reg

def grad_full(X, y, W, lambda_l2):
    """ градиент функции потерь по всем данным"""
    n, d = X.shape
    G = np.zeros_like(W)
    for i in range(n):
        _, _, gi = margin_grad_square_hinge_loss(X[i], int(y[i]), W, lambda_l2=0.0)
        G += gi
    G /= n
    G += lambda_l2 * W
    return G

def SGD(
    Xtr, ytr, W0, iters, lambda_l2, h, mu, lam, refresh_every, max_grad_norm, sample_mode,
    Xval=None, yval=None, control_every=2000, tau_up=1.2, tau_down=0.95,
    lambda_min=1e-8, lambda_max=1e-2
):
    """ стохастический градиентный спуск с моментумом и рекуррентной оценкой качества Q(t)"""
    eps = 1e-12
    rng = np.random.default_rng(42)
    n_tr, d = Xtr.shape
    W = W0.copy()
    V = np.zeros_like(W)
    margins = get_margins(Xtr, ytr, W)
    Q = float(np.mean(np.maximum(0.0, 1.0 - margins) ** 2))
    Q_hist = [Q]
    M_hist = []
    prev_q_val = None

    for t in range(iters):
        if t % refresh_every == 0:
            margins = get_margins(Xtr, ytr, W)

        i = choose_index_by_margin(rng, margins, mode=sample_mode)
        loss_i, margin_i, grad_i = margin_grad_square_hinge_loss(Xtr[i], int(ytr[i]), W, lambda_l2=lambda_l2)

        grad_norm = float(np.linalg.norm(grad_i))
        if not np.isfinite(grad_norm):
            print(f"Non-finite grad norm at iter {t}; stopping.")
            break
        if grad_norm > max_grad_norm:
            grad_i = grad_i * (max_grad_norm / (grad_norm + eps))

        V = mu * V - h * grad_i
        W = W + V
        if not np.all(np.isfinite(W)):
            print(f"Non-finite W at iter {t}; try smaller h or larger lambda_l2.")
            break

        Q = lam * loss_i + (1.0 - lam) * Q
        Q_hist.append(Q)
        M_hist.append(margin_i)

        # скользящий контроль качества на валидации для адаптации lambda_l2
        if Xval is not None and yval is not None and (t + 1) % control_every == 0:
            q_val = objective_full(Xval, yval, W, lambda_l2)
            if prev_q_val is not None:
                if q_val > prev_q_val:
                    lambda_l2 = min(lambda_max, lambda_l2 * tau_up)
                else:
                    lambda_l2 = max(lambda_min, lambda_l2 * tau_down)
            prev_q_val = q_val

    return W, Q_hist, M_hist

def steepest_descent(Xtr, ytr, W0, iters, lambda_l2, h):
    W = W0.copy()
    Q_hist = [objective_full(Xtr, ytr, W, lambda_l2)]
    for _ in range(iters):
        G = grad_full(Xtr, ytr, W, lambda_l2)
        g2 = float(np.sum(G * G))
        if g2 <= 0.0 or not np.isfinite(g2):
            break

        W_new = W - h * G
        if not np.all(np.isfinite(W_new)):
            break
        W = W_new
        Q_hist.append(objective_full(Xtr, ytr, W, lambda_l2))
    return W, Q_hist

def run_multistart(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xval: np.ndarray,
    yval: np.ndarray,
    K: int,
    d: int,
    n_starts: int,
    init_mode: str,
    trainer_fn: Callable[[np.ndarray], tuple[np.ndarray, list[float], list[float]]],
) -> tuple[np.ndarray, float, tuple[list[float], list[float]]]:
    rng = np.random.default_rng(42)
    best_W: np.ndarray | None = None
    best_acc = float("-inf")
    best_hist: tuple[list[float], list[float]] | None = None

    starts = 1 if init_mode == "corr" else n_starts
    if starts <= 0:
        raise ValueError("n_starts must be >= 1")
    for _ in range(starts):
        if init_mode == "corr":
            W0 = init_weights_correlation(Xtr, ytr, K, scale=0.01)
        else:
            W0 = rng.normal(scale=0.01, size=(d, K))

        W, hist1, hist2 = trainer_fn(W0)
        val_scores = Xval @ W
        val_pred = val_scores.argmax(axis=1)
        val_acc = float((val_pred == yval).mean())
        if val_acc > best_acc:
            best_acc = val_acc
            best_W = W
            best_hist = (hist1, hist2)
    if best_W is None or best_hist is None:
        raise RuntimeError("Multistart training produced no result.")
    return best_W, best_acc, best_hist

def sklearn_baseline(Xtr_raw, ytr, Xte_raw, yte):
    clf = SGDClassifier(loss="squared_hinge", penalty="l2", alpha=1e-4, max_iter=2000, tol=1e-4, random_state=42)
    clf.fit(Xtr_raw, ytr)
    acc = float(clf.score(Xte_raw, yte))
    print(f"[sklearn baseline] SGDClassifier(squared_hinge) acc = {acc:.4f}")

def main():
    rng = np.random.default_rng(42)
    df = load_df_from_kaggle("taweilo/iris-dataset-elarged-with-smote")

    # preprocessing
    class_name = "label"
    X = df.drop(columns=[class_name]).copy()
    # X["gender"] = (X["gender"].astype(str) == "M").astype(float)
    y_raw = df[class_name].astype(str)
    classes = np.sort(y_raw.unique())
    y = pd.Categorical(y_raw, categories=classes).codes.astype(int)

    X_raw = X.astype(float).to_numpy()
    Xtr_val_raw, Xte_raw, ytr_val, yte = train_test_split(X_raw, y, test_size=0.2, random_state=42, stratify=y)
    Xtr_raw, Xval_raw, ytr, yval = train_test_split(Xtr_val_raw, ytr_val, test_size=0.2, random_state=42, stratify=ytr_val)

    # добавляем свободный член (bias)
    scaler = StandardScaler()
    Xtr = add_bias(scaler.fit_transform(Xtr_raw))
    Xval = add_bias(scaler.transform(Xval_raw))
    Xte = add_bias(scaler.transform(Xte_raw))
    n_tr, d = Xtr.shape # строки / признаки обучающей выборки

    K = len(classes)
    W = rng.normal(scale=0.01, size=(d, K))
    margins = get_margins(Xtr, ytr, W)


    # оценка и графики начальных отступов
    assets_dir = Path(__file__).resolve().parents[1] / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    show_figs = False

    margins_histogram(margins, save_path=assets_dir / "01_margins_hist_initial.png", show=show_figs)
    margins_ranking(margins, save_path=assets_dir / "02_margins_rank_initial.png", show=show_figs)
    evaluate(Xtr, ytr, W)

    # гиперпараметры для обучения
    optimizer_mode = "sgd"   # 'sgd' | 'fast'
    init_mode = "corr"       # 'random' | 'corr'
    sample_mode = "abs"      # 'random' | 'worst' | 'abs'
    n_starts = 5

    # основной блок гиперпараметров
    iters = 100_000         # итераций обучения
    lambda_l2 = 1e-5        # L2-регуляризация
    h = 3e-5                # шаг
    mu = 0.8                # инерция (моментум)
    lam = 1e-3              # коэффициент забывания для Q(t) (EMA по loss_i)
    refresh_every = 500     # как часто пересчитывать margins по всей выборке
    max_grad_norm = 100.0   # клиппинг нормы градиента (стабилизация)
    control_every = 2000    # как часто мерить качество на Xval для адаптации lambda_l2
    tau_up = 1.2
    tau_down = 0.95
    lambda_min = 1e-8
    lambda_max = 1e-2


    def trainer(W0):
        if optimizer_mode == "fast":
            Wf, Qf = steepest_descent(Xtr, ytr, W0, iters=300, lambda_l2=lambda_l2, h=1e-2)
            return Wf, Qf, []
        else:
            return SGD(
                Xtr=Xtr,
                ytr=ytr,
                W0=W0,
                iters=iters,
                lambda_l2=lambda_l2,
                h=h,
                mu=mu,
                lam=lam,
                refresh_every=refresh_every,
                max_grad_norm=max_grad_norm,
                sample_mode=sample_mode,
                Xval=Xval, yval=yval,
                control_every=control_every,
                tau_up=tau_up, tau_down=tau_down,
                lambda_min=lambda_min, lambda_max=lambda_max
            )

    W_best, val_acc, best_hist = run_multistart(
        Xtr, ytr, Xval, yval, K, d, n_starts, init_mode, trainer
    )
    print(f"\n== BEST MODEL (by val acc) ==\nval_acc = {val_acc:.4f}")
    evaluate(Xte, yte, W_best)
    sklearn_baseline(Xtr_raw, ytr, Xte_raw, yte)

    if best_hist is not None:
        Q_plot(best_hist[0], save_path=assets_dir / "03_Q_t.png", show=show_figs)
        if len(best_hist[1]) > 0:
            M_plot(best_hist[1], save_path=assets_dir / "04_M_t.png", show=show_figs)

    margins = get_margins(Xtr, ytr, W_best)
    margins_ranking(margins, save_path=assets_dir / "05_margins_rank_final.png", show=show_figs)
    margins_histogram(margins, save_path=assets_dir / "06_margins_hist_final.png", show=show_figs)

if __name__ == '__main__':
    main()
from typing import Callable
