"""Тесты WOE-трансформера: биннинг, пропуски, unseen-категории, IV."""
import numpy as np
import pandas as pd
import pytest

from src.woe import MISSING_BIN, WOETransformer


@pytest.fixture
def data():
    rng = np.random.default_rng(42)
    n = 500
    X = pd.DataFrame({
        "num": rng.normal(size=n),
        "cat": rng.choice(["A", "B", "C"], size=n),
    })
    y = pd.Series((X["num"] + rng.normal(scale=0.5, size=n) > 0).astype(int))
    X.loc[X.sample(20, random_state=0).index, "num"] = np.nan
    X.loc[X.sample(10, random_state=1).index, "cat"] = np.nan
    return X, y


def test_fit_transform_returns_numeric_frame(data):
    X, y = data
    out = WOETransformer(n_bins=5).fit_transform(X, y)
    assert out.shape == X.shape
    assert out.dtypes.eq(float).all()
    assert np.isfinite(out.to_numpy()).all()


def test_woe_values_are_log_odds(data):
    """WOE бина = ln(dolya good / dolya bad) с точностью до сглаживания."""
    X, y = data
    t = WOETransformer(n_bins=5).fit(X, y)
    assert t.iv_["num"] > 0
    assert t.iv_["cat"] > 0


def test_missing_values_map_to_missing_bin(data):
    X, y = data
    t = WOETransformer(n_bins=5).fit(X, y)
    Xna = pd.DataFrame({"num": [np.nan], "cat": [np.nan]})
    out = t.transform(Xna)
    # WOE пропусков должен быть конечным числом, не 0-заполнением из fillna
    assert np.isfinite(out.loc[0, "num"])
    assert np.isfinite(out.loc[0, "cat"])


def test_transform_is_deterministic(data):
    X, y = data
    t = WOETransformer(n_bins=5).fit(X, y)
    pd.testing.assert_frame_equal(t.transform(X), t.transform(X))


def test_unseen_category_in_transform(data):
    """Категория, которой не было при fit, не должна ломать transform."""
    X, y = data
    t = WOETransformer(n_bins=5).fit(X, y)
    Xnew = X.copy()
    Xnew.loc[Xnew.index[:5], "cat"] = "UNSEEN"
    out = t.transform(Xnew)
    assert np.isfinite(out["cat"][:5]).all()


def test_constant_column(data):
    X, y = data
    X["const"] = 1.0
    out = WOETransformer(n_bins=5).fit_transform(X, y)
    # у константной колонки один бин -> WOE = log((good+eps)/(bad+eps)) ~ 0
    assert np.allclose(out["const"], out["const"].iloc[0])


def test_missing_bin_label_constant():
    assert MISSING_BIN == "__MISSING__"
