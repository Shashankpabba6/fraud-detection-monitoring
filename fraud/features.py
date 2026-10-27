"""Point-in-time features: everything about a transaction is computed only from what was
known *before* it happened. Velocity windows are left-closed (the current transaction is not
in its own window), and merchant risk uses only chargebacks that had already arrived."""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL = ["merchant_category"]
NUMERIC = [
    "log_amount", "amount_vs_card_median", "tx_count_1h", "tx_count_24h", "amount_sum_24h",
    "small_tx_count_1h", "secs_since_prev", "new_device", "device_cards_24h", "foreign", "online",
    "hour", "merchant_fraud_rate",
]
FEATURES = NUMERIC + CATEGORICAL


def _rolling(df: pd.DataFrame, window: str, col: str, how: str) -> np.ndarray:
    """df must be sorted by (card_id, ts). The result comes back in that same row order
    (indexed by (card_id, ts), *not* the original index - so don't sort_index() it)."""
    r = df.groupby("card_id", sort=False).rolling(window, on="ts", closed="left")[col]
    return getattr(r, how)().fillna(0).to_numpy()


def merchant_risk(df: pd.DataFrame, prior_weight: float = 200.0) -> np.ndarray:
    """Smoothed merchant fraud rate using only labels available before each transaction."""
    labels = df[["merchant_id", "label_available_at", "is_fraud"]].sort_values("label_available_at")
    labels["known_fraud"] = labels.groupby("merchant_id")["is_fraud"].cumsum()
    labels["known_total"] = labels.groupby("merchant_id").cumcount() + 1
    q = df[["merchant_id", "ts"]].reset_index().sort_values("ts")
    m = pd.merge_asof(q, labels[["merchant_id", "label_available_at", "known_fraud", "known_total"]],
                      left_on="ts", right_on="label_available_at", by="merchant_id",
                      allow_exact_matches=False, direction="backward")
    m = m.set_index("index").sort_index()
    prior = 0.003
    fraud = m["known_fraud"].fillna(0).to_numpy()
    total = m["known_total"].fillna(0).to_numpy()
    return (fraud + prior * prior_weight) / (total + prior_weight)


def build(tx: pd.DataFrame) -> pd.DataFrame:
    df = tx.sort_values(["card_id", "ts"]).reset_index(drop=True)
    df["one"] = 1.0
    df["small"] = (df["amount"] < 50).astype(float)
    g = df.groupby("card_id", sort=False)

    out = pd.DataFrame(index=df.index)
    out["tx_count_1h"] = _rolling(df, "1h", "one", "sum")
    out["tx_count_24h"] = _rolling(df, "24h", "one", "sum")
    out["amount_sum_24h"] = _rolling(df, "24h", "amount", "sum")
    out["small_tx_count_1h"] = _rolling(df, "1h", "small", "sum")
    out["secs_since_prev"] = (df["ts"] - g["ts"].shift(1)).dt.total_seconds().fillna(30 * 86400)
    med = g["amount"].transform(lambda s: s.shift(1).expanding(min_periods=1).median())
    out["amount_vs_card_median"] = (df["amount"] / med).fillna(1.0)
    # (no "transactions seen so far" feature: it only grows with time since the data starts,
    #  so it's non-stationary and showed up as steadily rising score drift in monitoring)
    # first time this card is seen on this device (a card's very first transaction doesn't count)
    out["new_device"] = (~df.duplicated(["card_id", "device_id"])).astype(int) * (g.cumcount() > 0)
    out["foreign"] = (df["country"] != df["home_country"]).astype(int)
    out["online"] = df["online"].astype(int)
    out["hour"] = df["ts"].dt.hour
    out["log_amount"] = np.log1p(df["amount"])
    out["merchant_fraud_rate"] = merchant_risk(df)

    # how many distinct cards a device touched in the last 24h (bots test many cards) -
    # approximated by transactions per device in the window, computed point-in-time
    d = df.sort_values(["device_id", "ts"])
    dev = d.groupby("device_id", sort=False).rolling("24h", on="ts", closed="left")["one"].sum()
    out.loc[d.index, "device_cards_24h"] = dev.fillna(0).to_numpy()   # same row order as d

    keep = ["tx_id", "ts", "card_id", "merchant_id", "amount", "merchant_category", "is_fraud", "pattern",
            "label_available_at"]
    res = pd.concat([df[keep], out], axis=1).sort_values("ts").reset_index(drop=True)
    res["merchant_category"] = res["merchant_category"].astype("category")
    return res
