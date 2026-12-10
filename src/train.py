from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from catboost import CatBoostClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import evaluate as ev
from src.features import build_dataset, prepare_catboost_matrix, select_features
from src.woe import WOETransformer

SEED = 42
N_SPLITS = 5
CALIB_SIZE = 0.15  # доля train, отводимая под калибровку вероятностей
# Бизнес-допущение для cost-based порога: пропущенный дефолт дороже
# ложного отказа в 10 раз (потери от невозврата vs упущенная маржа).
COST_FN = 10.0
COST_FP = 1.0

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def make_logreg_pipeline() -> Pipeline:
    return Pipeline([
        ("woe", WOETransformer(n_bins=10)),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced", random_state=SEED))
    ])


def make_catboost(cat_cols: list[str]) -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=800,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=5,
        auto_class_weights="Balanced",
        cat_features=cat_cols,
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
    )


def cross_validate(model_fn, X, y, cat_cols=None):
    """Ручная CV: нужен контроль fit-параметров CatBoost (cat_features)."""
    skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED)
    scores = []
    for tr_idx, va_idx in skf.split(X, y):
        Xtr, Xva = X.iloc[tr_idx], X.iloc[va_idx]
        ytr, yva = y.iloc[tr_idx].reset_index(drop=True), y.iloc[va_idx].reset_index(drop=True)
        model = model_fn()
        model.fit(Xtr, ytr)
        proba = model.predict_proba(Xva)[:, 1]
        scores.append(roc_auc_score(yva, proba))
    return scores


def calibrate(base_model, X_calib, y_calib):
    """Isotonic-калибровка вероятностей на отдельной калибровочной выборке.

    Калбиратор учится только на X_calib — base_model при этом заморожен,
    поэтому holdout остаётся чистой оценкой качества.
    """
    cal = CalibratedClassifierCV(FrozenEstimator(base_model), method="isotonic")
    return cal.fit(X_calib, y_calib)


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    print("1/6 Загрузка и подготовка данных...")
    df = build_dataset()
    X, y, cat_cols = select_features(df)
    y = y.reset_index(drop=True)
    print(f"   Признаков: {X.shape[1]}, наблюдений: {len(X)}")

    X_train, X_ho, y_train, y_ho = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    y_train, y_ho = y_train.reset_index(drop=True), y_ho.reset_index(drop=True)

    # Отрезаем калибровочную выборку из train: holdout не должен участвовать
    # ни в обучении, ни в калибровке, иначе его метрики будут оптимистичными.
    X_fit, X_calib, y_fit, y_calib = train_test_split(
        X_train, y_train, test_size=CALIB_SIZE, stratify=y_train, random_state=SEED
    )
    y_fit, y_calib = y_fit.reset_index(drop=True), y_calib.reset_index(drop=True)

    print("2/6 Кросс-валидация логистической регрессии (WOE)...")
    lr_scores = cross_validate(make_logreg_pipeline, X_train, y_train)
    print(f"   ROC-AUC CV: {np.mean(lr_scores):.4f} ± {np.std(lr_scores):.4f}")

    print("3/6 Кросс-валидация CatBoost...")
    X_train_cb = prepare_catboost_matrix(X_train, cat_cols)
    X_ho_cb = prepare_catboost_matrix(X_ho, cat_cols)
    cb_scores = cross_validate(
        lambda: make_catboost(cat_cols), X_train_cb, y_train, cat_cols
    )
    print(f"   ROC-AUC CV: {np.mean(cb_scores):.4f} ± {np.std(cb_scores):.4f}")

    print("4/6 Финальное обучение, калибровка и оценка на holdout...")
    # AUC инвариантен к монотонным преобразованиям скора, поэтому CV гоняем
    # на некалиброванных моделях; калибровка влияет на Brier/ECE и порог.
    lr_base = make_logreg_pipeline().fit(X_fit, y_fit)
    cb_base = make_catboost(cat_cols).fit(
        prepare_catboost_matrix(X_fit, cat_cols), y_fit
    )
    lr = calibrate(lr_base, X_calib, y_calib)
    cb = calibrate(cb_base, prepare_catboost_matrix(X_calib, cat_cols), y_calib)

    lr_proba = lr.predict_proba(X_ho)[:, 1]
    cb_proba = cb.predict_proba(X_ho_cb)[:, 1]
    lr_train_proba = lr.predict_proba(X_train)[:, 1]
    cb_train_proba = cb.predict_proba(X_train_cb)[:, 1]

    def model_metrics(cv_scores, y_true, proba, train_proba) -> dict:
        thr_cost, cost = ev.best_threshold_cost(y_true, proba, COST_FN, COST_FP)
        auc_lo, auc_hi = ev.bootstrap_auc_ci(y_true, proba)
        return {
            "cv_roc_auc_mean": round(float(np.mean(cv_scores)), 4),
            **ev.full_report(y_true, proba),
            "roc_auc_ci95": [round(auc_lo, 4), round(auc_hi, 4)],
            "brier": round(ev.brier_score(y_true, proba), 4),
            "ece": round(ev.ece(y_true, proba), 4),
            "best_threshold_cost": round(thr_cost, 4),
            "cost_at_threshold": round(cost, 1),
            "psi_holdout_vs_train": round(ev.psi(train_proba, proba), 4),
        }

    metrics = {
        "logreg_woe": model_metrics(lr_scores, y_ho, lr_proba, lr_train_proba),
        "catboost": model_metrics(cb_scores, y_ho, cb_proba, cb_train_proba),
    }
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    # Выбираем лучшую модель по ROC-AUC на holdout
    if metrics["catboost"]["roc_auc"] >= metrics["logreg_woe"]["roc_auc"]:
        best_name, best_model, best_proba = "catboost", cb, cb_proba
    else:
        best_name, best_model, best_proba = "logreg_woe", lr, lr_proba
    print(f"   Лучшая модель: {best_name}")

    ev.save_plots(y_ho, best_proba, prefix=str(REPORTS_DIR / best_name))
    ev.save_calibration_plot(
        {"logreg_woe (isotonic)": (y_ho, lr_proba), "catboost (isotonic)": (y_ho, cb_proba)},
        str(REPORTS_DIR / "calibration.png"),
    )
    metrics["best_model"] = best_name
    metrics["cost_assumptions"] = {"cost_fn": COST_FN, "cost_fp": COST_FP}
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    # В прод отдаём калиброванную модель: API должен возвращать честную вероятность
    joblib.dump(best_model, MODELS_DIR / "model.joblib")
    with open(MODELS_DIR / "feature_list.json", "w", encoding="utf-8") as f:
        json.dump(list(X.columns), f, ensure_ascii=False)

    print("5/6 SHAP-интерпретация...")
    if best_name == "catboost":
        # SHAP считаем по базовому CatBoost: калибровочная обёртка —
        # монотонная поправка, порядок фичей и направление вкладов не меняет
        explainer = shap.TreeExplainer(cb_base)
        sample = X_ho_cb.sample(min(2000, len(X_ho_cb)), random_state=SEED)
        shap_values = explainer.shap_values(sample)
        plt.figure()
        shap.summary_plot(shap_values, sample, show=False)
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "shap_summary.png", dpi=150)
        plt.close()
    else:
        # Для логрега — важность через |коэффициент| * std признака (std из scaler)
        coefs = np.abs(lr_base.named_steps["clf"].coef_[0]) * lr_base.named_steps["scaler"].scale_
        imp = pd.Series(coefs, index=X_ho.columns).sort_values().tail(15)
        imp.plot.barh(figsize=(8, 6), color="#3b82f6")
        plt.title("Топ-15 признаков (|β| в стандартизованном пространстве)")
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "logreg_importance.png", dpi=150)
        plt.close()

    print("Готово. Артефакты: models/, reports/")


if __name__ == "__main__":
    main()