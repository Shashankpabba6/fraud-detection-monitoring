"""Card transactions, Jan-Jun 2026, with three fraud patterns and a fourth that appears in May.

* account takeover - new device, unusual country, amount far above the card's normal spend
* card testing     - bursts of tiny charges at one online merchant, then a big one
* compromised merchant - cards used at a breached merchant get defrauded 1-3 weeks later
* (from 2026-05-01) digital goods fraud - mid-size gift-card / game-credit purchases on the
  card's *usual* device, a pattern the original model has never seen -> drift

Chargebacks (the labels) arrive 20-60 days after the transaction, like in real life.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

START, END = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-07-01")
NEW_PATTERN_FROM = pd.Timestamp("2026-05-01")
CATEGORIES = ["grocery", "fuel", "restaurants", "electronics", "travel", "fashion", "online_services", "digital_goods"]
CAT_P = [0.25, 0.14, 0.18, 0.06, 0.05, 0.10, 0.17, 0.05]
CAT_AMT = {"grocery": 1400, "fuel": 1800, "restaurants": 900, "electronics": 9000, "travel": 7000,
           "fashion": 2500, "online_services": 600, "digital_goods": 800}


def simulate(n_cards: int = 6000, n_merchants: int = 1200, seed: int = 13) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    secs = int((END - START).total_seconds())

    merchants = pd.DataFrame({
        "merchant_id": np.arange(n_merchants),
        "merchant_category": rng.choice(CATEGORIES, n_merchants, p=CAT_P),
        "online": rng.random(n_merchants) < 0.35,
    })
    by_cat = {c: merchants.merchant_id[merchants.merchant_category == c].to_numpy() for c in CATEGORIES}
    compromised = rng.choice(by_cat["restaurants"], 4, replace=False)

    cards = pd.DataFrame({
        "card_id": np.arange(n_cards),
        "home_country": rng.choice(["IN", "AE", "SG", "GB", "US"], n_cards, p=[0.82, 0.06, 0.04, 0.04, 0.04]),
        "spend_level": rng.lognormal(0, 0.6, n_cards),
        "rate_per_day": rng.gamma(2.0, 0.23, n_cards),
        "device": [f"dev_{i}" for i in range(n_cards)],
    })

    rows = []
    # --- legit traffic -------------------------------------------------------------------
    n_per = rng.poisson(cards.rate_per_day * (END - START).days)
    card_idx = np.repeat(cards.index.to_numpy(), n_per)
    n = len(card_idx)
    cat = rng.choice(CATEGORIES, n, p=CAT_P)
    merch = np.array([rng.choice(by_cat[c]) for c in cat])
    hour_p = np.array([1, 1, 1, 1, 1, 2, 3, 5, 7, 8, 8, 9, 10, 9, 8, 8, 8, 9, 10, 10, 9, 7, 4, 2], float)
    ts = START + pd.to_timedelta(rng.integers(0, secs // 86400, n), unit="D") + \
        pd.to_timedelta(rng.choice(24, n, p=hour_p / hour_p.sum()), unit="h") + \
        pd.to_timedelta(rng.integers(0, 3600, n), unit="s")
    amt = np.array([CAT_AMT[c] for c in cat]) * cards.spend_level.to_numpy()[card_idx] * rng.lognormal(0, 0.55, n)
    travel = rng.random(n) < 0.015
    legit = pd.DataFrame({
        "card_id": card_idx, "ts": ts, "merchant_id": merch, "amount": amt.round(2),
        "country": np.where(travel, rng.choice(["AE", "SG", "GB", "US", "TH"], n), cards.home_country.to_numpy()[card_idx]),
        "device_id": np.where(rng.random(n) < 0.03, [f"newdev_{i}" for i in rng.integers(1e9, size=n)],
                              cards.device.to_numpy()[card_idx]),
        "is_fraud": 0, "pattern": "legit",
    })
    rows.append(legit)

    # visits to compromised merchants -> those cards are defrauded later
    breached = legit[legit.merchant_id.isin(compromised) & (legit.ts < END - pd.Timedelta(days=21))]
    victims = breached.drop_duplicates("card_id").sample(frac=0.35, random_state=1)

    fraud = []

    def add(card, t, merchant, amount, country, device, pattern):
        fraud.append((card, t, merchant, round(float(amount), 2), country, device, 1, pattern))

    # --- account takeover ------------------------------------------------------------------
    for c in rng.choice(n_cards, 90, replace=False):
        t = START + pd.Timedelta(seconds=int(rng.integers(0, secs - 86400)))
        dev = f"ato_{rng.integers(1e9)}"
        country = rng.choice(["NG", "RU", "BR", "US", "GB"])
        for k in range(int(rng.integers(1, 4))):
            cat_ = rng.choice(["electronics", "travel", "fashion"])
            add(c, t + pd.Timedelta(minutes=int(20 * k + rng.integers(0, 20))), rng.choice(by_cat[cat_]),
                CAT_AMT[cat_] * rng.uniform(3, 9), country, dev, "account_takeover")

    # --- card testing ------------------------------------------------------------------------
    online = merchants.merchant_id[merchants.online].to_numpy()
    for c in rng.choice(n_cards, 70, replace=False):
        t = START + pd.Timedelta(seconds=int(rng.integers(0, secs - 86400)))
        m = rng.choice(online)
        dev = f"bot_{rng.integers(1e9)}"
        for k in range(int(rng.integers(4, 12))):
            add(c, t + pd.Timedelta(seconds=int(30 * k + rng.integers(0, 30))), m, rng.uniform(1, 20),
                cards.home_country[c], dev, "card_testing")
        add(c, t + pd.Timedelta(minutes=int(rng.integers(10, 90))), rng.choice(by_cat["electronics"]),
            rng.uniform(15000, 60000), cards.home_country[c], dev, "card_testing")

    # --- compromised merchant ---------------------------------------------------------------
    for v in victims.itertuples():
        t = v.ts + pd.Timedelta(days=int(rng.integers(7, 21)), hours=int(rng.integers(0, 24)))
        if t >= END:
            continue
        cat_ = rng.choice(["electronics", "fashion", "travel"])
        add(v.card_id, t, rng.choice(by_cat[cat_]), CAT_AMT[cat_] * rng.uniform(1.5, 5),
            rng.choice(["IN", "US"]), f"cm_{rng.integers(1e9)}", "compromised_merchant")

    # --- NEW in May: digital goods on the victim's own device ---------------------------------
    new_secs = int((END - NEW_PATTERN_FROM).total_seconds())
    for c in rng.choice(n_cards, 110, replace=False):
        t = NEW_PATTERN_FROM + pd.Timedelta(seconds=int(rng.integers(0, new_secs - 7200)))
        for k in range(int(rng.integers(2, 5))):
            add(c, t + pd.Timedelta(minutes=int(8 * k + rng.integers(0, 8))), rng.choice(by_cat["digital_goods"]),
                rng.uniform(2500, 6000), cards.home_country[c], cards.device[c], "digital_goods_new")

    rows.append(pd.DataFrame(fraud, columns=["card_id", "ts", "merchant_id", "amount", "country", "device_id",
                                             "is_fraud", "pattern"]))
    tx = pd.concat(rows, ignore_index=True).sort_values("ts").reset_index(drop=True)
    tx = tx.merge(merchants, on="merchant_id", how="left")
    tx = tx.merge(cards[["card_id", "home_country"]], on="card_id", how="left")
    tx.insert(0, "tx_id", np.arange(1, len(tx) + 1))
    # chargebacks arrive 20-60 days later; legit transactions are "confirmed" after 60 days
    tx["label_available_at"] = tx["ts"] + pd.to_timedelta(np.where(tx.is_fraud == 1, rng.integers(20, 61, len(tx)), 60), unit="D")
    return tx


def load(path: Path = Path("data/transactions.parquet")) -> pd.DataFrame:
    if path.exists():
        return pd.read_parquet(path)
    tx = simulate()
    path.parent.mkdir(parents=True, exist_ok=True)
    tx.to_parquet(path, index=False)
    return tx


if __name__ == "__main__":
    t = load()
    print(f"{len(t):,} transactions, fraud rate {t.is_fraud.mean():.3%}")
    print(t.groupby("pattern").agg(n=("tx_id", "size"), amount=("amount", "sum")).round(0))
