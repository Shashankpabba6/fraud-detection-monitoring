# Fraud Detection + Model Monitoring

Card-fraud detection on ~500k transactions, built around the parts that usually get skipped:
**point-in-time features**, **delayed labels** (chargebacks arrive 20–60 days late), evaluation against a
fixed **analyst alert budget**, and **what monitoring can and can't catch** when fraudsters change tactics.

## Headline results

| | |
|---|---|
| Validation (Feb 15–28), GBM | PR-AUC **0.947**, catches **98.6%** of fraud (**99.6% of fraud ₹**) while flagging only **0.5%** of transactions |
| Logistic-regression baseline | PR-AUC 0.808, 90% recall at the same budget |
| New fraud pattern from May 1 | v1 recall on it: **1%**. Overall weekly recall falls from ~100% to ~40–58% |
| Input-drift monitoring (PSI) | **stayed green throughout** (score PSI ≈ 0.001) |
| When the drop became *measurable* | **June 1**, a month after it started, because that's when enough chargebacks had arrived |
| Retrain on June 1 (labels known by then) | June recall 51% → **63%**, precision 39% → **78%**, at a smaller alert rate |

![monitoring](reports/figures/weekly_monitoring.png)

## The simulated world

`fraud/simulate.py` generates 6,000 cards and 1,200 merchants for Jan–Jun 2026, with 0.30% fraud across four patterns:

| pattern | signature |
|---|---|
| account takeover | new device, foreign country, 3–9× the card's normal spend |
| card testing | bursts of ₹1–20 charges at one online merchant from a bot device, then a big purchase |
| compromised merchant | cards that visited one of 4 breached restaurants get hit 1–3 weeks later |
| **digital goods (new, from May 1)** | ₹2.5–6k gift-card / game-credit purchases on the card's **own device**, at home |

## Features (point-in-time)

Every feature uses only information from *before* the transaction:

- **velocity:** card transaction count and amount in the last 1h / 24h, small-ticket count in 1h, seconds since previous.
  Windows are left-closed, so a transaction never counts itself. A test checks them against brute force.
- **behavioural:** amount ÷ the card's running median, new device for this card, foreign country, device activity in 24h
- **merchant risk:** smoothed fraud rate from **chargebacks that had already arrived**. Plain target encoding
  would leak labels that didn't exist yet. A test pushes every chargeback a year later and checks that
  the feature collapses to the prior.

One feature was removed after monitoring flagged it. "Transactions seen so far for this card" grows with
time since the data starts, so it's non-stationary. It made score PSI climb steadily through March and April
with no change in fraud at all.

![importance](reports/figures/importance.png)

## Training with delayed labels

```
train       Jan 01 – Feb 14   only rows whose outcome was known by Apr 30
validation  Feb 15 – Feb 28   model choice + alert threshold (top 0.5% of scores)
production  Mar 01 – Jun 30   weekly monitoring
retrain     Jun 01            only labels that had arrived by Jun 01
```

Evaluation uses an **alert budget** rather than a probability cutoff, because a fraud team can review a fixed
number of cases a day. The real question is how much fraud the top 0.5% contains.

## What monitoring caught, and what it didn't

- **PSI on score, amount and merchant category stayed below 0.01.** 175 new fraud transactions among ~80k a
  month don't move any distribution. Input-drift dashboards would have reported "all good".
- **True recall collapsed in the first week of May**, but recall *as the team could measure it* (trailing 4 weeks,
  using only chargebacks received so far) stayed at 100% until **June 1**, a month-long blind spot.
- **Retraining on June 1 helped only partly:** the new pattern goes from 1% to 31% recall, because only the
  earliest May chargebacks had arrived. Compromised-merchant recall also dipped (94% → 82%) on fewer
  recent examples.

![by pattern](reports/figures/recall_by_pattern.png)

**Takeaways.** For fraud, label-free drift metrics are necessary but nowhere near sufficient. The things that
shorten the blind spot are faster feedback signals, such as customer dispute calls and analyst-confirmed alerts
(days, not weeks), plus a small random sample of below-threshold transactions sent for review, so missed fraud
shows up before the chargebacks do.

## Running it

```bash
make run    # docker: simulate -> features -> train/compare -> weekly monitoring -> retrain -> reports/
make test
```

Locally: `pip install -r requirements.txt && python -m fraud.train` (about a minute).
Outputs: `reports/report.json` (all metrics, weekly table, observed recall, per-pattern recall) and `reports/figures/`.

## Tests

- velocity features equal a brute-force count, and a card's first transaction sees an empty window
- merchant risk only uses chargebacks that had arrived (delayed-label leak test)
- `labelled_as_of` never includes rows from the last 20 days before the cutoff
- PSI: ~0 for identical distributions, > 0.25 for a 1σ shift, plus the categorical PSI
- alert-budget metrics on a hand-computed case
- end to end: the GBM learns the known patterns (PR-AUC > 0.6 on a small simulation)

## Layout

```
fraud/
  simulate.py     transactions + 4 fraud patterns + chargeback delays
  features.py     point-in-time velocity / behavioural / merchant-risk features
  monitoring.py   PSI (numeric + categorical)
  train.py        training, alert budget, weekly monitoring, observed recall, retrain, figures
```
