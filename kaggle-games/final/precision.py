"""Align log1p results to the training precision of histogram split points."""

import numpy as np


def training_bins(bundle):
    """Read only fitted model parameters. No test rows or saved outputs are used."""
    if "_log_bins" not in bundle:
        estimators = list(bundle["trees"].values())
        for member, replacements, *_ in bundle["members"]:
            for group in (member["interest_models"], *replacements.values()):
                estimators.extend(spec["estimator"] for spec in group.values())
        # scikit-learn 1.8.0 stores the histogram boundaries in the fitted mapper.
        bins = [b for e in estimators for b in e._bin_mapper.bin_thresholds_ if b.size]
        bundle["_log_bins"] = np.unique(np.concatenate(bins))
    return bundle["_log_bins"]


def aligned_log1p(values, bins=None):
    """Preserve equality at a split when libm differs by one or two float64 steps."""
    logged = np.log1p(values)
    if bins is None:
        return logged
    x = logged.to_numpy()
    pos = np.searchsorted(bins, x)
    left = bins[np.maximum(pos - 1, 0)]
    right = bins[np.minimum(pos, len(bins) - 1)]
    nearest = np.where(abs(x - left) < abs(x - right), left, right)
    return logged.mask(abs(x - nearest) <= 2 * np.spacing(x), nearest)
