"""Statistical helpers shared by MRI and aerial experiments."""

import numpy as np
import pandas as pd


def cluster_bootstrap_ci(values, clusters, n_boot=2000, seed=0):
    """Return a percentile CI after resampling subjects or scenes as clusters."""
    if len(values) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    groups = [g.values for _, g in pd.Series(values.values, index=clusters.values).groupby(level=0)]
    means = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean()
             for _ in range(n_boot)]
    return np.percentile(means, [2.5, 97.5])


def holm(pvals):
    """Adjust p-values with the Holm step-down procedure."""
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj
