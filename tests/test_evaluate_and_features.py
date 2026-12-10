"""Тесты метрик: Gini, KS, PSI, подбор порога."""
import numpy as np
import pandas as pd
import pytest

from src.evaluate import best_threshold_f1, gini, ks, psi
from src.features import (
    add_ratio_features,
    build_bureau_features,
    clean_application,
    select_features,
)

# ---------- evaluate ----------

def test_gini_is_2auc_minus_1():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    assert gini(y, s) == pytest.approx(1.0)


def test_gini_of_random_scores_near_zero():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    s = rng.random(500)
    assert abs(gini(y, s)) < 0.15


def test_ks_perfect_separation_is_one():
    y = np.array([0] * 50 + [1] * 50)
    s = np.concatenate([np.zeros(50), np.ones(50)])
    assert ks(y, s) == pytest.approx(1.0)


def test_ks_of_shuffled_scores_is_small():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    s = rng.random(400)
    assert ks(y, s) < 0.2


def test_psi_identical_distributions_near_zero():
    s = np.linspace(0, 1, 1000)
    assert psi(s, s) < 0.01


def test_psi_detects_drift():
    rng = np.random.default_rng(2)
    expected = rng.normal(0, 1, 5000)
    actual = rng.normal(3, 1, 5000)  # сильный сдвиг
    assert psi(expected, actual) > 0.25


def test_best_threshold_f1_returns_reasonable_pair():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 300)
    s = np.clip(y + rng.normal(0, 0.3, 300), 0, 1)
    thr, f1 = best_threshold_f1(y, s)
    assert 0 <= thr <= 1
    assert 0 <= f1 <= 1


# ---------- features ----------

def test_clean_application_handles_anomaly_and_xna():
    df = pd.DataFrame({
        "DAYS_EMPLOYED": [-1000, 365243, 365243],
        "CODE_GENDER": ["M", "XNA", "F"],
    })
    out = clean_application(df)
    assert out["EMPLOYED_ANOMALY"].tolist() == [0, 1, 1]
    assert out.loc[1, "DAYS_EMPLOYED"] != 365243
    assert pd.isna(out.loc[1, "DAYS_EMPLOYED"])
    assert (out["CODE_GENDER"] == "XNA").sum() == 0


def test_clean_application_does_not_mutate_input():
    df = pd.DataFrame({"DAYS_EMPLOYED": [365243], "CODE_GENDER": ["XNA"]})
    clean_application(df)
    assert df.loc[0, "DAYS_EMPLOYED"] == 365243
    assert df.loc[0, "CODE_GENDER"] == "XNA"


def test_add_ratio_features_values():
    df = pd.DataFrame({
        "AMT_CREDIT": [200_000],
        "AMT_INCOME_TOTAL": [100_000],
        "AMT_ANNUITY": [10_000],
        "DAYS_BIRTH": [-7300],
        "DAYS_EMPLOYED": [-3650],
        "CNT_FAM_MEMBERS": [2],
    })
    out = add_ratio_features(df)
    assert out.loc[0, "CREDIT_TO_INCOME"] == pytest.approx(2.0)
    assert out.loc[0, "ANNUITY_TO_INCOME"] == pytest.approx(0.1)
    assert out.loc[0, "CREDIT_TO_ANNUITY"] == pytest.approx(20.0)
    assert out.loc[0, "AGE_YEARS"] == pytest.approx(7300 / 365.25)
    assert out.loc[0, "EMPLOYED_TO_AGE"] == pytest.approx(3650 / 7300)
    assert out.loc[0, "INCOME_PER_FAM_MEMBER"] == pytest.approx(50_000)


def test_add_ratio_features_zero_family_members_gives_nan():
    df = pd.DataFrame({
        "AMT_CREDIT": [1.0], "AMT_INCOME_TOTAL": [1.0], "AMT_ANNUITY": [1.0],
        "DAYS_BIRTH": [-1], "DAYS_EMPLOYED": [-1], "CNT_FAM_MEMBERS": [0],
    })
    out = add_ratio_features(df)
    assert pd.isna(out.loc[0, "INCOME_PER_FAM_MEMBER"])


def test_build_bureau_features_aggregates():
    bureau = pd.DataFrame({
        "SK_ID_CURR": [1, 1, 1, 2],
        "SK_ID_BUREAU": [11, 12, 13, 21],
        "CREDIT_ACTIVE": ["Active", "Closed", "Active", "Closed"],
        "DAYS_CREDIT": [-100, -200, -300, -400],
        "CREDIT_DAY_OVERDUE": [0, 5, 0, 0],
        "AMT_CREDIT_SUM_DEBT": [100.0, 50.0, 0.0, 0.0],
        "AMT_CREDIT_SUM": [200.0, 100.0, 0.0, 300.0],
    })
    out = build_bureau_features(bureau)
    row1 = out[out["SK_ID_CURR"] == 1].iloc[0]
    row2 = out[out["SK_ID_CURR"] == 2].iloc[0]
    assert row1["BUREAU_LOAN_COUNT"] == 3
    assert row1["BUREAU_ACTIVE_COUNT"] == 2
    assert row1["BUREAU_OVERDUE_MAX"] == 5
    assert row1["BUREAU_OVERDUE_LOANS"] == 1
    assert row1["BUREAU_DEBT_TO_CREDIT"] == pytest.approx(150 / 300)
    assert row2["BUREAU_DEBT_TO_CREDIT"] == 0.0


def test_select_features_drops_target_id_and_high_missing():
    df = pd.DataFrame({
        "SK_ID_CURR": [1, 2, 3],
        "TARGET": [0, 1, 0],
        "GOOD": [1.0, 2.0, 3.0],
        "EMPTY": [np.nan, np.nan, np.nan],
    })
    X, y, cat_cols = select_features(df, max_missing_share=0.6)
    assert "SK_ID_CURR" not in X.columns
    assert "TARGET" not in X.columns
    assert "EMPTY" not in X.columns
    assert "GOOD" in X.columns
    assert y.tolist() == [0, 1, 0]
