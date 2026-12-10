from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def gini(y_true, y_score) -> float:
    """Gini = 2 * AUC - 1"""
    return 2 * roc_auc_score(y_true, y_score) - 1


def ks(y_true, y_score) -> float:
    """Статистика Колмогорова-Смирнова: максимальный разрыв между
    кумулятивными распределениями скоров 'хороших' и 'плохих'."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index по скорам.

    expected — скоры на обучении (эталонное распределение),
    actual   — скоры на новых данных (holdout / прод).
    PSI < 0.1 — стабильна, 0.1-0.25 — умеренный сдвиг, > 0.25 — модель дрейфует.
    """
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    # pd.cut -> Categorical.value_counts(normalize) не работает в старом pandas; оборачиваем в Series
    cats_e = pd.cut(expected, edges, include_lowest=True)
    cats_a = pd.cut(actual, edges, include_lowest=True)
    e = pd.Series(cats_e).value_counts(normalize=True, sort=False)
    a = pd.Series(cats_a).value_counts(normalize=True, sort=False)
    e, a = e + 1e-6, a + 1e-6
    return float(np.sum((a - e) * np.log(a / e)))


def best_threshold_f1(y_true, y_score) -> tuple[float, float]:
    """Порог, максимизирующий F1. В проде порог выбирают по матрице
    стоимости ошибок банка (цена пропущенного дефолта vs упущенная сделка)."""
    prec, rec, thr = precision_recall_curve(y_true, y_score)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    i = int(np.nanargmax(f1[:-1]))
    return float(thr[i]), float(f1[i])


def best_threshold_cost(y_true, y_score, cost_fn: float = 10.0, cost_fp: float = 1.0) -> tuple[float, float]:
    """Порог, минимизирующий ожидаемые потери банка.

    cost_fn — потери от пропущенного дефолта (выдали кредит -> не вернули),
    cost_fp — потери от ложного отказа (упущенная сделка, маржа).
    Возвращает (порог, суммарная стоимость при этом пороге).
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)                     # дефолты выше порога
    fp = np.cumsum(1 - y_sorted)                 # отказы хорошим выше порога
    fn = y_true.sum() - tp
    costs = cost_fn * fn + cost_fp * fp
    # порог между i-м и (i+1)-м скором; добавляем тривиальный вариант "всё одобрить"
    costs = np.append(costs, cost_fn * y_true.sum())
    thr = np.append(y_score[order], 1.0 + 1e-9)
    i = int(np.argmin(costs))
    return float(thr[i]), float(costs[i])


def brier_score(y_true, y_score) -> float:
    """Brier score: MSE вероятностей. Чем меньше, тем лучше откалибрована модель."""
    return float(np.mean((np.asarray(y_score) - np.asarray(y_true)) ** 2))


def ece(y_true, y_score, n_bins: int = 10) -> float:
    """Expected Calibration Error: средневзвешенный |средний скор - доля дефолтов|
    по бинам скора. ECE ~ 0 означает, что P(дефолт) можно читать буквально."""
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(y_score, edges[1:-1], right=True), 0, n_bins - 1)
    total = len(y_score)
    err = 0.0
    for b in range(n_bins):
        mask = idx == b
        if not mask.any():
            continue
        err += mask.sum() / total * abs(y_score[mask].mean() - y_true[mask].mean())
    return float(err)


def bootstrap_auc_ci(y_true, y_score, n_iter: int = 1000, alpha: float = 0.05,
                     seed: int = 42) -> tuple[float, float]:
    """95% доверительный интервал ROC-AUC на holdout через бутстреп."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)
    scores = []
    for _ in range(n_iter):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(roc_auc_score(y_true[idx], y_score[idx]))
    lo = float(np.quantile(scores, alpha / 2))
    hi = float(np.quantile(scores, 1 - alpha / 2))
    return lo, hi


def full_report(y_true, y_score) -> dict:
    thr, f1 = best_threshold_f1(y_true, y_score)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "gini": round(gini(y_true, y_score), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_score)), 4),
        "ks": round(ks(y_true, y_score), 4),
        "best_threshold_f1": round(thr, 4),
        "f1_at_threshold": round(f1, 4),
    }


def save_plots(y_true, y_score, prefix: str = "reports/model") -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))  # noqa: RUF059

    fpr, tpr, _ = roc_curve(y_true, y_score)
    axes[0].plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_true, y_score):.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set(title="ROC-кривая", xlabel="FPR", ylabel="TPR")
    axes[0].legend()

    prec, rec, _ = precision_recall_curve(y_true, y_score)
    axes[1].plot(rec, prec, label=f"PR-AUC = {average_precision_score(y_true, y_score):.3f}")
    axes[1].set(title="Precision-Recall", xlabel="Recall", ylabel="Precision")
    axes[1].legend()

    axes[2].hist(y_score[y_true == 0], bins=50, alpha=0.6, label="Не дефолт", density=True)
    axes[2].hist(y_score[y_true == 1], bins=50, alpha=0.6, label="Дефолт", density=True)
    axes[2].set(title="Распределение скоров", xlabel="P(дефолт)")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(f"{prefix}_curves.png", dpi=150)
    plt.close()


def save_calibration_plot(curves: dict[str, tuple], path: str, n_bins: int = 10) -> None:
    """Reliability diagram: калибровочные кривые нескольких моделей на одном графике.

    curves — {имя модели: (y_true, y_score)}.
    Идеальная калибровка — диагональ; чем ближе к ней кривая, тем честнее вероятности.
    """
    from sklearn.calibration import calibration_curve

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Идеальная калибровка")
    for name, (y_true, y_score) in curves.items():
        prob_true, prob_pred = calibration_curve(y_true, y_score, n_bins=n_bins, strategy="quantile")
        ax.plot(prob_pred, prob_true, marker="o", ms=3, label=name)
    ax.set(title="Калибровка вероятностей", xlabel="Предсказанная P(дефолт)", ylabel="Фактическая доля дефолтов")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()