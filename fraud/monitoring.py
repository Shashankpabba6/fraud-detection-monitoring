"""Population Stability Index + helpers for weekly monitoring."""
from __future__ import annotations

import numpy as np
import pandas as pd


def psi(reference, current, bins: int = 10, eps: float = 1e-4) -> float:
    """PSI with quantile bins from the reference. Rule of thumb: <0.1 stable, 0.1-0.25 watch, >0.25 shifted."""
    ref, cur = np.asarray(reference, float), np.asarray(current, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (near-)constant feature: compare share of the dominant value instead
        v = np.median(ref)
        p, q = np.array([np.mean(ref == v), np.mean(ref != v)]), np.array([np.mean(cur == v), np.mean(cur != v)])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        p = np.histogram(ref, edges)[0] / len(ref)
        q = np.histogram(cur, edges)[0] / len(cur)
    p, q = np.clip(p, eps, None), np.clip(q, eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def psi_categorical(reference: pd.Series, current: pd.Series, eps: float = 1e-4) -> float:
    cats = sorted(set(reference.astype(str)) | set(current.astype(str)))
    p = reference.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    q = current.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    p, q = np.clip(p, eps, None), np.clip(q, eps, None)
    return float(np.sum((q - p) * np.log(q / p)))
