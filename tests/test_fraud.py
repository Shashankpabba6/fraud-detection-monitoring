import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from fraud import features as F
from fraud import simulate
from fraud.monitoring import psi, psi_categorical
from fraud.train import budget_metrics, gbm, labelled_as_of


@pytest.fixture(scope="module")
def tx():
    return simulate.simulate(n_cards=1500, n_merchants=400, seed=5)


@pytest.fixture(scope="module")
def feats(tx):
    return F.build(tx)


def test_velocity_matches_brute_force(feats):
    for pattern in ("card_testing", "legit"):
        card = feats[feats.pattern == pattern].card_id.iloc[0]
        d = feats[feats.card_id == card].sort_values("ts")
        for col, window in [("tx_count_1h", "1h"), ("tx_count_24h", "24h")]:
            brute = [int(((d.ts < t) & (d.ts >= t - pd.Timedelta(window))).sum()) for t in d.ts]
            assert d[col].astype(int).tolist() == brute


def test_current_transaction_not_in_its_own_window(feats):
    # a card's first transaction has seen nothing
    first = feats.sort_values("ts").groupby("card_id").head(1)
    assert (first.tx_count_24h == 0).all() and (first.amount_sum_24h == 0).all()


def test_merchant_risk_only_uses_arrived_labels(tx):
    df = tx.sort_values(["card_id", "ts"]).reset_index(drop=True)
    base = F.merchant_risk(df)
    # pretend every chargeback arrives a year later: nothing is known yet -> prior everywhere
    late = df.assign(label_available_at=df.label_available_at + pd.Timedelta(days=365))
    assert np.allclose(F.merchant_risk(late), 0.003)
    assert base.max() > 0.003  # with real timing, some merchants have learned risk


def test_labelled_as_of(tx):
    cut = pd.Timestamp("2026-03-01")
    lab = labelled_as_of(tx, cut)
    assert (lab.label_available_at <= cut).all()
    # nothing from the last 20 days before the cutoff can be labelled yet
    assert (lab.ts < cut - pd.Timedelta(days=20)).all()


def test_psi():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 20000), rng.normal(0, 1, 20000)
    assert psi(a, b) < 0.01
    assert psi(a, rng.normal(1, 1, 20000)) > 0.25
    s = pd.Series(["a"] * 80 + ["b"] * 20)
    assert psi_categorical(s, s) == pytest.approx(0)
    assert psi_categorical(s, pd.Series(["a"] * 20 + ["b"] * 80)) > 0.5


def test_budget_metrics():
    m = budget_metrics([1, 0, 1, 0], [0.9, 0.8, 0.1, 0.0], [100, 5, 300, 5], threshold=0.5)
    assert m == {"alert_rate": 0.5, "precision": 0.5, "recall": 0.5, "amount_recall": 0.25}


def test_model_learns_known_patterns(feats):
    train = feats[feats.ts < "2026-03-15"]
    test = feats[(feats.ts >= "2026-03-15") & (feats.ts < "2026-05-01")]
    m = gbm().fit(train[F.FEATURES], train.is_fraud)
    p = m.predict_proba(test[F.FEATURES])[:, 1]
    assert average_precision_score(test.is_fraud, p) > 0.6
