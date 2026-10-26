"""Train, pick an alert threshold, monitor weekly, and retrain when performance decays.

Timeline (all point-in-time):
  train       Jan 01 - Feb 14     labels as known on Apr 30 (chargebacks take 20-60 days)
  validation  Feb 15 - Feb 28     model selection + threshold for the alert budget
  production  Mar 01 - Jun 30     weekly monitoring
  retrain     Jun 01              using only labels that had arrived by Jun 01
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler  # noqa: E402

from . import features as F  # noqa: E402
from . import simulate  # noqa: E402
from .monitoring import psi, psi_categorical  # noqa: E402

log = logging.getLogger("fraud")
ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "reports" / "figures"
ALERT_BUDGET = 0.005          # analysts can review 0.5% of transactions
SEED = 7
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 9.5})


def labelled_as_of(df: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Rows whose outcome was known by `as_of`: fraud once the chargeback arrived, legit after
    the 60-day window closed. Everything else is unlabelled and can't be trained on."""
    return df[df["label_available_at"] <= as_of]


def gbm() -> Pipeline:
    pre = ColumnTransformer([("num", "passthrough", F.NUMERIC),
                             ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), F.CATEGORICAL)])
    clf = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=500, max_leaf_nodes=31, min_samples_leaf=40,
                                         l2_regularization=1.0, categorical_features=[len(F.NUMERIC)],
                                         early_stopping=True, validation_fraction=0.15, n_iter_no_change=40,
                                         random_state=SEED)
    return Pipeline([("pre", pre), ("clf", clf)])


def logistic() -> Pipeline:
    pre = ColumnTransformer([("num", StandardScaler(), F.NUMERIC),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), F.CATEGORICAL)])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=3000, C=0.3))])


def budget_metrics(y, score, amount, threshold) -> dict:
    y, amount = np.asarray(y), np.asarray(amount)
    alert = np.asarray(score) >= threshold
    tp = (alert & (y == 1)).sum()
    return {
        "alert_rate": float(alert.mean()),
        "precision": float(tp / max(alert.sum(), 1)),
        "recall": float(tp / max(y.sum(), 1)),
        "amount_recall": float(amount[alert & (y == 1)].sum() / max(amount[y == 1].sum(), 1)),
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    FIG.mkdir(parents=True, exist_ok=True)
    df = F.build(simulate.load(ROOT / "data" / "transactions.parquet"))
    ts = df["ts"]

    train = labelled_as_of(df[ts < "2026-02-15"], pd.Timestamp("2026-04-30"))
    valid = df[(ts >= "2026-02-15") & (ts < "2026-03-01")]
    prod = df[ts >= "2026-03-01"].copy()
    log.info("train %d (fraud %d), valid %d (fraud %d), prod %d", len(train), train.is_fraud.sum(),
             len(valid), valid.is_fraud.sum(), len(prod))

    models = {"logistic": logistic(), "gbm": gbm()}
    val_scores, comparison = {}, {}
    for name, m in models.items():
        m.fit(train[F.FEATURES], train["is_fraud"])
        p = m.predict_proba(valid[F.FEATURES])[:, 1]
        val_scores[name] = p
        thr = np.quantile(p, 1 - ALERT_BUDGET)
        comparison[name] = {"pr_auc": float(average_precision_score(valid.is_fraud, p)),
                            "roc_auc": float(roc_auc_score(valid.is_fraud, p)),
                            **budget_metrics(valid.is_fraud, p, valid.amount, thr)}
        log.info("%-8s valid PR-AUC %.3f  recall@0.5%% %.2f  $recall %.2f", name, comparison[name]["pr_auc"],
                 comparison[name]["recall"], comparison[name]["amount_recall"])

    model = models["gbm"]
    threshold = float(np.quantile(val_scores["gbm"], 1 - ALERT_BUDGET))

    # ---- production: weekly monitoring -----------------------------------------------------
    prod["score"] = model.predict_proba(prod[F.FEATURES])[:, 1]
    prod["week"] = prod["ts"].dt.to_period("W").dt.start_time
    ref = valid.assign(score=val_scores["gbm"])
    weekly = []
    for wk, g in prod.groupby("week"):
        row = {"week": wk, "transactions": len(g), "fraud": int(g.is_fraud.sum()),
               "psi_score": psi(ref.score, g.score), "psi_amount": psi(ref.log_amount, g.log_amount),
               "psi_category": psi_categorical(ref.merchant_category, g.merchant_category),
               **budget_metrics(g.is_fraud, g.score, g.amount, threshold)}
        # what the team could actually see that week: labels only for older transactions
        row["labels_known_share"] = float((g.label_available_at <= wk + pd.Timedelta(days=7)).mean())
        weekly.append(row)
    weekly = pd.DataFrame(weekly)

    # ---- what the team could actually see: recall measured from chargebacks received so far --
    observed = []
    for report in pd.date_range("2026-03-16", "2026-06-29", freq="W-MON"):
        known = prod[(prod.ts >= report - pd.Timedelta(days=28)) & (prod.ts < report) &
                     (prod.is_fraud == 1) & (prod.label_available_at <= report)]
        if len(known) >= 10:
            observed.append({"report_date": report, "known_frauds": len(known),
                             "observed_recall": float((known.score >= threshold).mean())})
    observed = pd.DataFrame(observed)
    first_alarm = observed[observed.observed_recall < 0.8].report_date.min()
    log.info("observed recall first drops below 80%% on %s (new pattern started 2026-05-01)",
             None if pd.isna(first_alarm) else first_alarm.date())

    # ---- retrain on Jun 1 with labels known by then -----------------------------------------
    retrain_at = pd.Timestamp("2026-06-01")
    train2 = labelled_as_of(df[ts < retrain_at], retrain_at)
    model2 = gbm().fit(train2[F.FEATURES], train2["is_fraud"])
    june = prod[prod.ts >= retrain_at].copy()
    june["score_v2"] = model2.predict_proba(june[F.FEATURES])[:, 1]
    # keep the same alert budget: threshold from v2 scores on the last 2 weeks before retrain
    recent = df[(ts >= retrain_at - pd.Timedelta(days=14)) & (ts < retrain_at)]
    thr2 = float(np.quantile(model2.predict_proba(recent[F.FEATURES])[:, 1], 1 - ALERT_BUDGET))
    june_v1 = budget_metrics(june.is_fraud, june.score, june.amount, threshold)
    june_v2 = budget_metrics(june.is_fraud, june.score_v2, june.amount, thr2)
    by_pattern = (june[june.is_fraud == 1].groupby("pattern")
                  .apply(lambda g: pd.Series({"v1_recall": float((g.score >= threshold).mean()),
                                              "v2_recall": float((g.score_v2 >= thr2).mean()), "n": len(g)}),
                         include_groups=False))
    log.info("June: v1 recall %.2f -> v2 recall %.2f (same %.1f%% alert budget)",
             june_v1["recall"], june_v2["recall"], ALERT_BUDGET * 100)

    # ---- importance (permutation on the validation set) ---------------------------------------
    from sklearn.inspection import permutation_importance

    pi = permutation_importance(model, valid[F.FEATURES], valid["is_fraud"], scoring="average_precision",
                                n_repeats=5, random_state=SEED, n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=F.FEATURES).sort_values()

    _plots(weekly, imp, by_pattern, comparison, observed)
    report = {
        "alert_budget": ALERT_BUDGET,
        "rows": {"train": len(train), "valid": len(valid), "prod": len(prod), "retrain": len(train2)},
        "validation": comparison,
        "weekly": weekly.assign(week=weekly.week.dt.date.astype(str)).round(4).to_dict(orient="records"),
        "observed_recall": observed.assign(report_date=observed.report_date.dt.date.astype(str)).round(4).to_dict(orient="records"),
        "first_detectable": None if pd.isna(first_alarm) else str(first_alarm.date()),
        "june_v1": june_v1, "june_v2": june_v2,
        "june_recall_by_pattern": by_pattern.round(3).reset_index().to_dict(orient="records"),
        "importance": imp.sort_values(ascending=False).round(4).to_dict(),
    }
    (ROOT / "reports" / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print(weekly[["week", "fraud", "recall", "amount_recall", "precision", "psi_score", "psi_category"]]
          .round(3).to_string(index=False))
    print(by_pattern.round(2).to_string())
    return report


def _plots(weekly, imp, by_pattern, comparison, observed):
    w = weekly
    import matplotlib.dates as mdates

    fig, ax = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    ax[0].plot(w.week, w.recall * 100, marker="o", ms=3, label="recall (fraud caught)", color="#4c72b0")
    ax[0].plot(w.week, w.amount_recall * 100, marker="o", ms=3, label="₹ recall", color="#dd8452")
    ax[0].plot(observed.report_date, observed.observed_recall * 100, color="#555", ls="--", lw=1.2,
               label="recall as measurable then (trailing 4 wks, chargebacks received so far)")
    ax[0].axvline(pd.Timestamp("2026-05-01"), color="#c44e52", ls="--", lw=0.8)
    ax[0].text(pd.Timestamp("2026-05-02"), 8, "new fraud pattern starts", color="#c44e52", fontsize=8)
    ax[0].axvline(pd.Timestamp("2026-06-01"), color="#2e8b57", ls="--", lw=0.8)
    ax[0].text(pd.Timestamp("2026-06-02"), 8, "retrain (v2)", color="#2e8b57", fontsize=8)
    ax[0].set(ylabel="%", title="v1 model at a 0.5% alert budget: true weekly recall vs what the team could see", ylim=(0, 105))
    ax[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=3, frameon=False)
    ax[1].plot(w.week, w.psi_score, label="PSI: model score", color="#4c72b0")
    ax[1].plot(w.week, w.psi_amount, label="PSI: amount", color="#999")
    ax[1].plot(w.week, w.psi_category, label="PSI: merchant category", color="#dd8452")
    ax[1].axhline(0.1, color="k", ls=":", lw=0.8)
    ax[1].text(w.week.iloc[0], 0.105, "watch (0.1)", fontsize=8)
    ax[1].set(ylabel="PSI", title="Input drift stays green: the new fraud is too small a slice to move distributions")
    ax[1].legend(fontsize=8, loc="center right")
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.tight_layout(h_pad=3.5); fig.savefig(FIG / "weekly_monitoring.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.barh(imp.index, imp.values, color="#4c72b0")
    ax.set(title="Permutation importance (validation PR-AUC drop)")
    fig.tight_layout(); fig.savefig(FIG / "importance.png"); plt.close(fig)

    bp = by_pattern.sort_values("v1_recall")
    fig, ax = plt.subplots(figsize=(7, 3))
    y = np.arange(len(bp))
    ax.barh(y - 0.2, bp.v1_recall * 100, 0.4, label="v1 (trained on Jan-Feb)", color="#bbb")
    ax.barh(y + 0.2, bp.v2_recall * 100, 0.4, label="v2 (retrained Jun 1)", color="#2e8b57")
    ax.set_yticks(y, bp.index)
    ax.set(xlabel="recall in June (%)", title="Recall by fraud pattern, June")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "recall_by_pattern.png"); plt.close(fig)


if __name__ == "__main__":
    main()
