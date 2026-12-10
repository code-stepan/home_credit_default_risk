"""Тесты калибровки, cost-based порога, Brier/ECE и бутстрепа."""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from src.evaluate import best_threshold_cost, bootstrap_auc_ci, brier_score, ece
from src.train import calibrate, make_logreg_pipeline


def test_best_threshold_cost_zero_on_perfect_separation():
    y = np.array([0] * 50 + [1] * 50)
    s = np.concatenate([np.full(50, 0.1), np.full(50, 0.9)])
    thr, cost = best_threshold_cost(y, s, cost_fn=10, cost_fp=1)
    assert cost == pytest.approx(0.0)
    assert 0.1 <= thr <= 0.9


def test_higher_cost_fn_lowers_threshold():
    """Чем дороже пропущенный дефолт, тем раньше модель должна отказывать."""
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, 600)
    s = np.clip(y + rng.normal(0, 0.4, 600), 0, 1)
    thr_fn_heavy, _ = best_threshold_cost(y, s, cost_fn=20, cost_fp=1)
    thr_fp_heavy, _ = best_threshold_cost(y, s, cost_fn=1, cost_fp=20)
    assert thr_fn_heavy <= thr_fp_heavy


def test_brier_score_known_values():
    y = np.array([0, 1, 1, 0])
    s = np.array([0.0, 1.0, 0.5, 0.5])
    assert brier_score(y, s) == pytest.approx((0 + 0 + 0.25 + 0.25) / 4)


def test_ece_zero_for_perfect_predictions():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.0, 0.0, 1.0, 1.0])
    assert ece(y, s) == pytest.approx(0.0)


def test_ece_positive_for_overconfident_model():
    rng = np.random.default_rng(11)
    y = rng.integers(0, 2, 1000)
    s = np.full(1000, 0.99)  # всегда уверен в дефолте, но дефолтов ~50%
    assert ece(y, s) > 0.4


def test_bootstrap_ci_covers_point_estimate():
    rng = np.random.default_rng(13)
    y = rng.integers(0, 2, 500)
    s = np.clip(y + rng.normal(0, 0.3, 500), 0, 1)
    from sklearn.metrics import roc_auc_score

    auc = roc_auc_score(y, s)
    lo, hi = bootstrap_auc_ci(y, s, n_iter=200)
    assert lo < auc < hi
    assert 0 <= lo <= hi <= 1


def test_calibrate_keeps_base_model_frozen_and_produces_valid_probas():
    X, y = make_classification(
        n_samples=400, n_features=8, weights=[0.8], random_state=0
    )
    X = pd.DataFrame(X, columns=[f"f{i}" for i in range(8)])
    base = make_logreg_pipeline().fit(X, y)
    proba_before = base.predict_proba(X)[:, 1].copy()

    cal = calibrate(base, X[:200], pd.Series(y[:200]))
    proba = cal.predict_proba(X[200:])[:, 1]

    assert np.isfinite(proba).all()
    assert ((proba >= 0) & (proba <= 1)).all()
    # калибровка не должна менять базовую модель
    np.testing.assert_allclose(base.predict_proba(X)[:, 1], proba_before)
