"""
PhishFusion — the fusion decision layer.

Channel B : URL / link detector   (github.com/segals/phishing-url-detector)
Channel A : email content / NLP   (github.com/LiaBerco/EmailPhishingDetection)

Both detectors emit a calibrated P(phishing) in [0, 1] under the SAME cost model
(a miss costs 5x a false alarm; threshold 0.5; seed 42).  Because they read *different*
inputs (the link vs. the text) their errors are largely independent, so a score-level
layer that combines the two probabilities catches cases either channel alone would miss.

This module holds both generations of that layer:

  v1  — fixed rules (mean / max / noisy-OR / weighted) and `StackedFusion`, a logistic
        regression over the two RAW scores, thresholded at a blind 0.5.

  v2  — `FusionV2`, which adds four research-grounded upgrades:
        (1) PER-CHANNEL CALIBRATION.  The content project reports its probabilities
            "collapse out-of-distribution" and the URL channel is a coin-flip on novel
            domains.  Miscalibrated inputs poison any score combiner, so each channel is
            isotonically calibrated on validation BEFORE fusing (Zadrozny & Elkan 2002).
        (2) CONFIDENCE / DISAGREEMENT META-FEATURES.  Stacking works best when the
            meta-model sees the base models' *confidence* and *agreement*, not just their
            point scores (Wolpert 1992; Ting & Witten 1999).
        (3) COST-OPTIMAL THRESHOLD.  Both projects declare the same asymmetric cost
            (FN = 5x FP); a blind 0.5 ignores it.  We minimise expected cost on
            validation instead (Elkan 2001).
        (4) MISSING-CHANNEL FALLBACK + SELECTIVE PREDICTION.  Real inboxes contain mail
            with no URL; and near-threshold mail can be deferred to a human review queue
            (El-Yaniv & Wiener 2010).

Neither original project is modified — this layer only consumes their exported
probabilities.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

C_FP, C_FN = 1.0, 5.0                 # shared cost model (both projects: FN = 5x FP)


# ===========================================================================
#  v1 — fixed combination rules
# ===========================================================================
def fuse_mean(p_url, p_content):
    """Soft-vote: the average of the two channel probabilities."""
    return 0.5 * (np.asarray(p_url) + np.asarray(p_content))


def fuse_max(p_url, p_content):
    """Optimistic OR at the score level: trust whichever channel is most alarmed."""
    return np.maximum(np.asarray(p_url), np.asarray(p_content))


def fuse_noisy_or(p_url, p_content):
    """Probabilistic OR: P(phish) = 1 - P(both channels say benign).

    Treats the channels as conditionally independent evidence — the natural choice
    when their inputs are disjoint (link vs. text)."""
    p_url = np.asarray(p_url)
    p_content = np.asarray(p_content)
    return 1.0 - (1.0 - p_url) * (1.0 - p_content)


def fuse_weighted(p_url, p_content, w_url: float = 0.5):
    """Weighted soft-vote; w_url is the weight on the URL channel."""
    return w_url * np.asarray(p_url) + (1.0 - w_url) * np.asarray(p_content)


class StackedFusion:
    """v1 decision model: logistic regression over the two RAW channel scores.

    Fit on a held-out validation split of (p_url, p_content) -> label, so it learns the
    best boundary in the 2-D score space instead of using a fixed rule.  Three parameters
    (two weights + bias), so it stays interpretable and cannot overfit two inputs.
    """

    def __init__(self, C: float = 1.0, seed: int = 42):
        self.clf = LogisticRegression(C=C, random_state=seed)

    def fit(self, p_url, p_content, y) -> "StackedFusion":
        X = np.column_stack([np.asarray(p_url), np.asarray(p_content)])
        self.clf.fit(X, np.asarray(y))
        return self

    def predict_proba(self, p_url, p_content):
        X = np.column_stack([np.asarray(p_url), np.asarray(p_content)])
        return self.clf.predict_proba(X)[:, 1]

    @property
    def coef(self) -> dict:
        w = self.clf.coef_.ravel()
        return {"w_url": float(w[0]), "w_content": float(w[1]),
                "bias": float(self.clf.intercept_[0])}


FIXED_RULES = {
    "mean": fuse_mean,
    "max": fuse_max,
    "noisy_or": fuse_noisy_or,
    "weighted_0.5": lambda u, c: fuse_weighted(u, c, 0.5),
}


# ===========================================================================
#  Cost helpers (shared by v2 and the evaluation)
# ===========================================================================
#: default sweep used whenever a threshold has to be chosen (ascending)
DEFAULT_THRESHOLD_GRID = np.unique(np.concatenate(
    [[0.0, 1.0], np.round(np.linspace(0.01, 0.99, 99), 4)]))


def expected_cost(y, yhat, c_fp: float = C_FP, c_fn: float = C_FN) -> float:
    """Total asymmetric misclassification cost of a single set of predictions."""
    y = np.asarray(y).astype(bool)
    yhat = np.asarray(yhat).astype(bool)
    fp = int(np.count_nonzero(yhat & ~y))
    fn = int(np.count_nonzero(~yhat & y))
    return c_fp * fp + c_fn * fn


def cost_curve(y, p, thresholds, c_fp: float = C_FP, c_fn: float = C_FN) -> np.ndarray:
    """Expected cost at *every* threshold at once.

    Sorts the scores once and reads each threshold off the cumulative class counts, so
    the whole sweep is O(n log n + m log n) with no per-threshold rescan and no
    n-by-m intermediate."""
    y = np.asarray(y).astype(bool)
    p = np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    p_sorted, y_sorted = p[order], y[order]
    # cum_pos[k] / cum_neg[k] = positives / negatives among the k lowest-scoring samples
    cum_pos = np.concatenate([[0], np.cumsum(y_sorted)])
    cum_neg = np.concatenate([[0], np.cumsum(~y_sorted)])
    below = np.searchsorted(p_sorted, np.asarray(thresholds, float), side="left")
    fn = cum_pos[below]                      # positives scoring below t -> missed
    fp = cum_neg[-1] - cum_neg[below]        # negatives scoring at/above t -> false alarm
    return c_fp * fp + c_fn * fn


def best_cost_threshold(y, p, c_fp: float = C_FP, c_fn: float = C_FN, grid=None):
    """Threshold on score p that minimises expected cost on (y, p)."""
    grid = DEFAULT_THRESHOLD_GRID if grid is None else np.asarray(grid)
    costs = cost_curve(y, p, grid, c_fp, c_fn)
    best = int(np.argmin(costs))          # grid is ascending, so ties take the lowest t
    return float(grid[best]), float(costs[best])


# ===========================================================================
#  v2 — calibrated, confidence-aware, cost-thresholded fusion
# ===========================================================================
def _meta(p_url, p_content):
    """Confidence / agreement meta-features for the stacker."""
    p_url = np.asarray(p_url, float)
    p_content = np.asarray(p_content, float)
    return np.column_stack([
        p_url, p_content,
        p_url * p_content,                 # agreement (both high)
        np.abs(p_url - p_content),         # disagreement
        np.maximum(p_url, p_content),      # optimistic OR
        np.minimum(p_url, p_content),      # cautious AND
    ])


META_NAMES = ["p_url", "p_content", "agree", "disagree", "max", "min"]


class FusionV2:
    """Calibrated, confidence-aware, cost-thresholded fusion decision model."""

    def __init__(self, seed: int = 42, c_fp: float = C_FP, c_fn: float = C_FN):
        self.seed = seed
        self.c_fp, self.c_fn = c_fp, c_fn
        self.cal_url = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self.cal_content = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self.meta = LogisticRegression(C=1.0, random_state=seed, max_iter=1000)
        self.t_url = 0.5          # single-channel thresholds for the missing-channel path
        self.t_content = 0.5
        self.threshold = 0.5      # fused cost-optimal threshold

    def _cal(self, p_url, p_content):
        return (self.cal_url.transform(np.asarray(p_url, float)),
                self.cal_content.transform(np.asarray(p_content, float)))

    def fit(self, p_url, p_content, y) -> "FusionV2":
        y = np.asarray(y)
        self.cal_url.fit(np.asarray(p_url, float), y)
        self.cal_content.fit(np.asarray(p_content, float), y)
        cu, cc = self._cal(p_url, p_content)
        self.meta.fit(_meta(cu, cc), y)
        fused = self.meta.predict_proba(_meta(cu, cc))[:, 1]
        self.threshold, _ = best_cost_threshold(y, fused, self.c_fp, self.c_fn)
        self.t_url, _ = best_cost_threshold(y, cu, self.c_fp, self.c_fn)
        self.t_content, _ = best_cost_threshold(y, cc, self.c_fp, self.c_fn)
        return self

    def predict_proba(self, p_url, p_content):
        cu, cc = self._cal(p_url, p_content)
        return self.meta.predict_proba(_meta(cu, cc))[:, 1]

    def predict(self, p_url, p_content):
        return (self.predict_proba(p_url, p_content) >= self.threshold).astype(int)

    def predict_missing(self, p_url, p_content, has_url):
        """Decision when some samples lack a URL channel.

        Both present -> full fused decision at the cost-optimal threshold.
        URL missing   -> calibrated content-only decision at its own cost-optimal
                         threshold, instead of imputing a misleading neutral 0.5."""
        has_url = np.asarray(has_url, bool)
        p_url = np.asarray(p_url)
        p_content = np.asarray(p_content)
        out = np.zeros(len(has_url), dtype=int)
        if has_url.any():
            out[has_url] = self.predict(p_url[has_url], p_content[has_url])
        if (~has_url).any():
            cc = self.cal_content.transform(p_content[~has_url].astype(float))
            out[~has_url] = (cc >= self.t_content).astype(int)
        return out

    def confidence(self, p_url, p_content):
        """Distance of the fused probability from the threshold (for abstention)."""
        return np.abs(self.predict_proba(p_url, p_content) - self.threshold)

    @property
    def coef(self) -> dict:
        return dict(zip(META_NAMES, np.round(self.meta.coef_.ravel(), 3)))
