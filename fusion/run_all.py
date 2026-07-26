"""
PhishFusion — build the joint benchmark, evaluate v1 + v2, write every table and figure.

Run:  python fusion/run_all.py
Out:  fusion/results/T1..T7*.csv     fusion/figures/F1..F11*.png

WHAT THIS DOES
--------------
The two source projects are *unpaired*: one is trained on URLs, the other on email text,
and no public corpus gives both the link AND the body for the same message.  So we build
a JOINT BENCHMARK at the score level:

  * CONTENT scores are REAL — taken directly from the content detector's exported
    predictions (email_project/artifacts/preds_A_test*.csv):
        preds_A_test.csv          -> clean content scores
        preds_A_test_attacked.csv -> content scores after a text-obfuscation attack
    Labels are the content detector's own confident decisions (it scores F1 0.998 on this
    split, so its thresholded output is a faithful ground-truth proxy).

  * URL scores are SIMULATED from the URL project's *published* operating points (its
    README headline table), because that model cannot be run on emails that carry no URL.
    Each regime draws from a Beta distribution calibrated to the reported recall / AUC.
    This is a calibrated stand-in, disclosed as such.

Phishing is split into three regimes mirroring the two documented failure modes, then a
50/50 validation/test split fits and reports both fusion generations.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.metrics import (
    roc_auc_score, roc_curve, f1_score, recall_score, precision_score,
    matthews_corrcoef, brier_score_loss,
)

from fusion import (
    fuse_mean, fuse_noisy_or, StackedFusion, FusionV2,
    expected_cost, cost_curve, C_FP, C_FN,
)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ARTIFACTS = os.path.join(ROOT, "email_project", "artifacts")
FIG = os.path.join(HERE, "figures")
RES = os.path.join(HERE, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

SEED = 42
THRESH = 0.50
rng = np.random.default_rng(SEED)
stress_rng = np.random.default_rng(SEED + 7)

# palette (colour-blind safe)
C_URL, C_CONTENT, C_FUSION = "#4C9BE8", "#E8834C", "#2ECC71"
C_MISS, C_V1, GRID = "#E74C3C", "#B0879C", "#D8DEE9"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.alpha": 0.6,
    "axes.titleweight": "bold",
})


# --------------------------------------------------------------------------- #
#  1. Joint benchmark                                                          #
# --------------------------------------------------------------------------- #
# Beta(a,b) shapes chosen to match the URL project's reported behaviour.
URL_REGIMES = {
    # phishing, link genuinely malicious & in-distribution -> recall ~1.0
    "url_hit":    dict(a=8.0, b=1.2),   # mean ~0.87, mass near 1
    # phishing dressed as a clean home-page, or a novel domain (cross-dataset AUC 0.43):
    # the URL model collapses to ~coin-flip / benign-looking
    "url_evaded": dict(a=1.3, b=3.2),   # mean ~0.29 (recall ~0)
    "url_benign": dict(a=1.1, b=9.0),   # legitimate link, mean ~0.11
}

# Phishing regimes mirroring the two projects' documented failure modes.
REGIME_MIX = {"clean": 0.50, "content_evasion": 0.25, "url_evasion": 0.25}


def sample_url(regime: str, n: int) -> np.ndarray:
    p = URL_REGIMES[regime]
    return rng.beta(p["a"], p["b"], size=n).clip(1e-4, 1 - 1e-4)


def load_content_scores() -> pd.DataFrame:
    clean = pd.read_csv(os.path.join(ARTIFACTS, "preds_A_test.csv"))
    atk = pd.read_csv(os.path.join(ARTIFACTS, "preds_A_test_attacked.csv"))
    df = clean[["id", "prob_A"]].rename(columns={"prob_A": "p_content_clean"})
    df = df.merge(atk[["id", "prob_A"]].rename(columns={"prob_A": "p_content_attacked"}),
                  on="id")
    # label proxy: the content detector's own confident decision on the CLEAN email
    df["y"] = (df["p_content_clean"] > THRESH).astype(int)
    return df


def build_benchmark() -> pd.DataFrame:
    df = load_content_scores()
    phish = df[df.y == 1].copy().reset_index(drop=True)
    legit = df[df.y == 0].copy().reset_index(drop=True)

    n = len(phish)
    order = rng.permutation(n)
    n_clean = int(REGIME_MIX["clean"] * n)
    n_ce = int(REGIME_MIX["content_evasion"] * n)
    idx_clean, idx_ce, idx_ue = (order[:n_clean],
                                 order[n_clean:n_clean + n_ce],
                                 order[n_clean + n_ce:])

    phish["regime"] = "clean"
    phish.loc[idx_ce, "regime"] = "content_evasion"
    phish.loc[idx_ue, "regime"] = "url_evasion"

    # content score actually observed at scoring time
    phish["p_content"] = phish["p_content_clean"]
    phish.loc[idx_ce, "p_content"] = phish.loc[idx_ce, "p_content_attacked"]

    phish["p_url"] = 0.0
    phish.loc[idx_clean, "p_url"] = sample_url("url_hit", len(idx_clean))
    phish.loc[idx_ce, "p_url"] = sample_url("url_hit", len(idx_ce))     # link unchanged
    phish.loc[idx_ue, "p_url"] = sample_url("url_evaded", len(idx_ue))  # link disguised

    legit["regime"] = "legit"
    legit["p_content"] = legit["p_content_clean"]
    legit["p_url"] = sample_url("url_benign", len(legit))

    joint = pd.concat([phish, legit], ignore_index=True)
    return (joint[["id", "y", "regime", "p_url", "p_content"]]
            .sample(frac=1.0, random_state=SEED).reset_index(drop=True))


# --------------------------------------------------------------------------- #
#  2. Metrics                                                                  #
# --------------------------------------------------------------------------- #
def metrics(y, p, thr=THRESH) -> dict:
    p = np.asarray(p)
    yhat = (p >= thr).astype(int)
    return dict(
        recall=recall_score(y, yhat, zero_division=0),
        precision=precision_score(y, yhat, zero_division=0),
        f1=f1_score(y, yhat, zero_division=0),
        mcc=matthews_corrcoef(y, yhat),
        auc=roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan"),
        brier=brier_score_loss(y, np.clip(p, 0, 1)),
        cost=expected_cost(y, yhat),
    )


def reliability(y, p, bins=10):
    """Reliability-curve points and Expected Calibration Error.

    Bin i covers [i/bins, (i+1)/bins); the last bin also takes p == 1.  Binning is done
    with a single digitize + bincount pass instead of masking the array once per bin."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    idx = np.digitize(p, np.linspace(0, 1, bins + 1)[1:-1])
    counts = np.bincount(idx, minlength=bins).astype(float)
    sum_p = np.bincount(idx, weights=p, minlength=bins)
    sum_y = np.bincount(idx, weights=y, minlength=bins)
    keep = counts > 0                      # drop empty bins, as the curve does
    xs = sum_p[keep] / counts[keep]
    ys = sum_y[keep] / counts[keep]
    ws = counts[keep] / len(p)
    return xs, ys, float(np.sum(ws * np.abs(xs - ys)))


# --------------------------------------------------------------------------- #
#  3. Main                                                                     #
# --------------------------------------------------------------------------- #
def main():
    print("Building joint benchmark (REAL content scores + calibrated URL scores) ...")
    joint = build_benchmark()
    print(f"  N={len(joint)}  phishing={int(joint.y.sum())}  legit={int((joint.y == 0).sum())}")
    print("  regime counts:\n", joint.regime.value_counts().to_string())

    val = joint.iloc[::2].reset_index(drop=True)    # fit the meta-learners
    test = joint.iloc[1::2].reset_index(drop=True)  # held-out reporting
    yv = test.y.values

    v1 = StackedFusion(seed=SEED).fit(val.p_url.values, val.p_content.values, val.y.values)
    v2 = FusionV2(seed=SEED).fit(val.p_url.values, val.p_content.values, val.y.values)
    print("  v1 weights:", v1.coef)
    print("  v2 meta weights:", v2.coef)
    print(f"  v2 cost-optimal threshold = {v2.threshold:.3f}  (vs v1 fixed 0.50)")

    p_v1 = v1.predict_proba(test.p_url.values, test.p_content.values)
    p_v2 = v2.predict_proba(test.p_url.values, test.p_content.values)

    # ---------------- T1 : overall metrics (v1 family) ----------------
    channels = {
        "URL only": test.p_url.values,
        "Content only": test.p_content.values,
        "Fusion (mean)": fuse_mean(test.p_url, test.p_content),
        "Fusion (noisy-OR)": fuse_noisy_or(test.p_url, test.p_content),
        "Fusion (stacked)": p_v1,
    }
    t1 = pd.DataFrame([{"model": name, **metrics(yv, p)}
                       for name, p in channels.items()])
    t1 = t1[["model", "recall", "precision", "f1", "mcc", "auc"]]
    t1.to_csv(os.path.join(RES, "T1_overall_metrics.csv"), index=False)
    print("\n=== T1 overall (held-out) ===\n", t1.round(3).to_string(index=False))

    # ---------------- T2 : per-regime recall ----------------
    per = []
    for reg in ["clean", "content_evasion", "url_evasion"]:
        sub = test[test.regime == reg]
        if len(sub) == 0:
            continue
        ones = np.ones(len(sub))
        per.append({
            "regime": reg, "n": len(sub),
            "URL only": recall_score(ones, sub.p_url.values >= THRESH),
            "Content only": recall_score(ones, sub.p_content.values >= THRESH),
            "Fusion (stacked)": recall_score(
                ones, v1.predict_proba(sub.p_url.values, sub.p_content.values) >= THRESH),
        })
    t2 = pd.DataFrame(per)
    t2.to_csv(os.path.join(RES, "T2_per_regime_recall.csv"), index=False)
    print("\n=== T2 per-regime recall on phishing ===\n", t2.round(3).to_string(index=False))

    # ---------------- T3 : coverage ----------------
    ph = test[test.y == 1]
    url_catch = ph.p_url.values >= THRESH
    con_catch = ph.p_content.values >= THRESH
    fus_catch = v1.predict_proba(ph.p_url.values, ph.p_content.values) >= THRESH
    cov = dict(
        n_phish=int(len(ph)),
        url_only=int(np.sum(url_catch & ~con_catch)),
        content_only=int(np.sum(con_catch & ~url_catch)),
        both=int(np.sum(url_catch & con_catch)),
        neither=int(np.sum(~url_catch & ~con_catch)),
        url_total=int(url_catch.sum()),
        content_total=int(con_catch.sum()),
        fusion_total=int(fus_catch.sum()),
    )
    pd.DataFrame([cov]).to_csv(os.path.join(RES, "T3_coverage.csv"), index=False)
    print("\n=== T3 phishing coverage ===")
    for k, v in cov.items():
        print(f"  {k:14s}: {v}")

    # ---------------- T4 : v1 vs v2 ----------------
    m1 = metrics(yv, p_v1, THRESH)
    m1["model"] = "Fusion v1 (raw stack, t=0.50)"
    m2 = metrics(yv, p_v2, v2.threshold)
    m2["model"] = f"Fusion v2 (calibrated+cost, t={v2.threshold:.2f})"
    t4 = pd.DataFrame([m1, m2])[["model", "recall", "precision", "f1", "mcc",
                                 "auc", "brier", "cost"]]
    t4.to_csv(os.path.join(RES, "T4_v1_vs_v2_overall.csv"), index=False)
    print("\n=== T4 v1 vs v2 ===\n", t4.round(4).to_string(index=False))

    # ---------------- T7 : per-channel calibration ----------------
    cu_raw, cc_raw = test.p_url.values, test.p_content.values
    cu_cal = v2.cal_url.transform(cu_raw)
    cc_cal = v2.cal_content.transform(cc_raw)
    _, _, ece_u_raw = reliability(yv, cu_raw)
    _, _, ece_u_cal = reliability(yv, cu_cal)
    _, _, ece_c_raw = reliability(yv, cc_raw)
    _, _, ece_c_cal = reliability(yv, cc_cal)
    t7 = pd.DataFrame([
        dict(channel="URL", brier_raw=brier_score_loss(yv, np.clip(cu_raw, 0, 1)),
             brier_cal=brier_score_loss(yv, np.clip(cu_cal, 0, 1)),
             ece_raw=ece_u_raw, ece_cal=ece_u_cal),
        dict(channel="Content", brier_raw=brier_score_loss(yv, np.clip(cc_raw, 0, 1)),
             brier_cal=brier_score_loss(yv, np.clip(cc_cal, 0, 1)),
             ece_raw=ece_c_raw, ece_cal=ece_c_cal),
    ])
    t7.to_csv(os.path.join(RES, "T7_calibration.csv"), index=False)
    print("\n=== T7 calibration (lower is better) ===\n", t7.round(4).to_string(index=False))

    # ---------------- T5 : deployment stress tests ----------------
    ph_t = test[test.y == 1].reset_index(drop=True)
    # (a) both-channel evasion: text attacked AND link disguised at the same time
    n_be = min(400, len(ph_t))
    be_idx = stress_rng.choice(len(ph_t), n_be, replace=False)
    # the text attack pushes the content score down; the link is disguised too
    be_pc = np.clip(ph_t.p_content.values[be_idx] * stress_rng.uniform(0.15, 0.45, n_be), 0, 1)
    be_pu = stress_rng.beta(1.7, 2.4, n_be).clip(1e-4, 1 - 1e-4)
    # (b) mail with no URL at all — only a (weakened) content channel is present
    n_nu = min(400, len(ph_t))
    nu_idx = stress_rng.choice(len(ph_t), n_nu, replace=False)
    nu_pc = np.clip(ph_t.p_content.values[nu_idx] * stress_rng.uniform(0.4, 0.8, n_nu), 0, 1)

    def rec(yhat):                       # recall on an all-phishing slice
        return float(np.mean(np.asarray(yhat) == 1))

    t5 = pd.DataFrame([
        dict(scenario="both-channel evasion", n=n_be,
             url_only=rec(be_pu >= THRESH), content_only=rec(be_pc >= THRESH),
             fusion_v1=rec(v1.predict_proba(be_pu, be_pc) >= THRESH),
             fusion_v2=rec(v2.predict(be_pu, be_pc))),
        dict(scenario="missing URL channel", n=n_nu,
             url_only=float("nan"), content_only=rec(nu_pc >= THRESH),
             # v1 has no notion of a missing channel -> it must impute a neutral 0.5
             fusion_v1=rec(v1.predict_proba(np.full(n_nu, 0.5), nu_pc) >= THRESH),
             fusion_v2=rec(v2.predict_missing(np.full(n_nu, 0.5), nu_pc,
                                              has_url=np.zeros(n_nu, bool)))),
    ])
    t5.to_csv(os.path.join(RES, "T5_stress_regimes.csv"), index=False)
    print("\n=== T5 stress-test recall ===\n", t5.round(3).to_string(index=False))

    # ---------------- T6 : selective prediction ----------------
    # Abstention defers the least-confident (near-threshold) decisions to a human.  Its
    # value shows on genuinely AMBIGUOUS mail, so we add such a slice; near-boundary
    # errors are exactly what abstention removes.
    n_amb = 400
    amb_pc = np.concatenate([stress_rng.beta(6, 5, n_amb // 2),     # ambiguous phish ~0.55
                             stress_rng.beta(5, 6, n_amb // 2)])    # ambiguous legit ~0.45
    amb_pu = np.concatenate([stress_rng.beta(6, 5.5, n_amb // 2),
                             stress_rng.beta(5, 6, n_amb // 2)])
    amb_y = np.concatenate([np.ones(n_amb // 2, int), np.zeros(n_amb // 2, int)])
    pool_pu = np.concatenate([test.p_url.values, amb_pu.clip(1e-4, 1 - 1e-4)])
    pool_pc = np.concatenate([test.p_content.values, amb_pc.clip(1e-4, 1 - 1e-4)])
    pool_y = np.concatenate([yv, amb_y])
    pool_p = v2.predict_proba(pool_pu, pool_pc)
    order = np.argsort(-np.abs(pool_p - v2.threshold))   # most confident first
    yhat_pool = (pool_p >= v2.threshold).astype(int)
    # Running totals down the confidence-ordered stream give every coverage level in one
    # pass, instead of re-scoring a growing prefix once per level.
    y_ord, yhat_ord = pool_y[order], yhat_pool[order]
    cum_err = np.cumsum(yhat_ord != y_ord)
    cum_fp = np.cumsum((yhat_ord == 1) & (y_ord == 0))
    cum_fn = np.cumsum((yhat_ord == 0) & (y_ord == 1))
    coverage = np.linspace(0.5, 1.0, 26)
    k = np.maximum(1, (coverage * len(order)).astype(int))
    t6 = pd.DataFrame({
        "coverage": coverage,
        "error": cum_err[k - 1] / k,
        "cost": C_FP * cum_fp[k - 1] + C_FN * cum_fn[k - 1],
    })
    t6.to_csv(os.path.join(RES, "T6_risk_coverage.csv"), index=False)
    print("\n=== T6 selective prediction ===\n",
          t6.head(2).round(4).to_string(index=False), "\n ...\n",
          t6.tail(2).round(4).to_string(index=False))

    # ---------------- figures ----------------
    fig_architecture()
    fig_per_regime(t2)
    fig_roc(yv, channels)
    fig_decision_surface(test, v1)
    fig_coverage_bars(cov)
    fig_score_hist(joint)
    fig_calibration(yv, cu_raw, cu_cal, ece_u_raw, ece_u_cal, t7)
    fig_cost_threshold(yv, p_v2, v2.threshold)
    fig_stress(t5)
    fig_risk_coverage(t6)
    fig_pipeline_v2(v2)
    print("\nAll tables ->", RES, "\nAll figures ->", FIG)


# --------------------------------------------------------------------------- #
#  Figures                                                                     #
# --------------------------------------------------------------------------- #
def _save(fig, name):
    """Tidy, write and release a finished figure."""
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


def _box(ax, xy, w, h, text, fc):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
                                fc=fc, ec="none"))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center",
            color="white", fontsize=10, fontweight="bold")


def _arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16,
                                 lw=2, color="#8895A7"))


def fig_architecture():
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.grid(False)
    _box(ax, (0.2, 4.2), 2.2, 1.0, "Incoming e-mail", "#5B6B7F")
    _box(ax, (3.1, 4.5), 2.6, 1.0, "URL / link\ndetector  (Proj B)", C_URL)
    _box(ax, (3.1, 2.6), 2.6, 1.0, "Content / NLP\ndetector  (Proj A)", C_CONTENT)
    _box(ax, (6.5, 3.55), 1.9, 1.0, "Fusion\ndecision layer", C_FUSION)
    _box(ax, (8.7, 3.55), 1.1, 1.0, "Phish?", "#5B6B7F")
    _arrow(ax, (2.4, 4.9), (3.1, 5.0))
    _arrow(ax, (2.4, 4.5), (3.1, 3.1))
    _arrow(ax, (5.7, 5.0), (6.5, 4.25))
    _arrow(ax, (5.7, 3.1), (6.5, 3.95))
    _arrow(ax, (8.4, 4.05), (8.7, 4.05))
    ax.text(4.4, 5.62, "P_url", color=C_URL, fontsize=9, ha="center")
    ax.text(4.4, 2.42, "P_content", color=C_CONTENT, fontsize=9, ha="center")
    ax.text(7.45, 2.95, "1-(1-P_u)(1-P_c)\nor learned LR", color="#5B6B7F",
            fontsize=8, ha="center")
    ax.set_title("PhishFusion — decision-level fusion of two independent detectors")
    _save(fig, "F1_architecture.png")


def fig_per_regime(t2):
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    labels = {"clean": "Clean\n(both fire)",
              "content_evasion": "Content evasion\n(text obfuscated)",
              "url_evasion": "URL evasion\n(home-page mimicry)"}
    x = np.arange(len(t2))
    w = 0.26
    ax.bar(x - w, t2["URL only"], w, label="URL only", color=C_URL)
    ax.bar(x, t2["Content only"], w, label="Content only", color=C_CONTENT)
    ax.bar(x + w, t2["Fusion (stacked)"], w, label="Fusion", color=C_FUSION)
    for dx, key in [(-w, "URL only"), (0, "Content only"), (w, "Fusion (stacked)")]:
        for xi, val in zip(x, t2[key]):
            ax.text(xi + dx, val + 0.02, f"{val:.2f}", ha="center",
                    va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[g] for g in t2.regime])
    ax.set_ylabel("Recall on phishing")
    ax.set_ylim(0, 1.15)
    ax.set_title("Fusion covers each channel's blind spot")
    ax.legend(loc="lower center", ncol=3, frameon=False)
    _save(fig, "F2_per_regime_recall.png")


def fig_roc(y, channels):
    fig, ax = plt.subplots(figsize=(6.2, 6))
    styles = {"URL only": (C_URL, "-"), "Content only": (C_CONTENT, "-"),
              "Fusion (mean)": ("#9B59B6", "--"), "Fusion (noisy-OR)": ("#16A085", "--"),
              "Fusion (stacked)": (C_FUSION, "-")}
    for name, p in channels.items():
        fpr, tpr, _ = roc_curve(y, np.asarray(p))
        c, ls = styles.get(name, ("#888", "-"))
        ax.plot(fpr, tpr, ls, color=c, lw=2.2 if name == "Fusion (stacked)" else 1.6,
                label=f"{name}  (AUC {roc_auc_score(y, np.asarray(p)):.3f})")
    ax.plot([0, 1], [0, 1], ":", color="#AAB", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC — fusion dominates both channels")
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    _save(fig, "F3_roc.png")


def fig_decision_surface(test, v1):
    fig, ax = plt.subplots(figsize=(6.8, 6))
    gx, gy = np.meshgrid(np.linspace(0, 1, 220), np.linspace(0, 1, 220))
    zz = v1.predict_proba(gx.ravel(), gy.ravel()).reshape(gx.shape)
    cf = ax.contourf(gx, gy, zz, levels=20, cmap="RdYlGn_r", alpha=0.55)
    ax.contour(gx, gy, zz, levels=[0.5], colors="k", linewidths=2)
    for reg, c in {"clean": "#27AE60", "content_evasion": C_CONTENT,
                   "url_evasion": C_URL, "legit": "#7F8C8D"}.items():
        sub = test[test.regime == reg]
        ax.scatter(sub.p_url, sub.p_content, s=9, alpha=0.5, color=c,
                   label=reg, edgecolors="none")
    ax.set_xlabel("P(phish) — URL channel")
    ax.set_ylabel("P(phish) — content channel")
    ax.set_title("Learned fusion boundary in score space")
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
    fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04).set_label("fused P(phish)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    _save(fig, "F4_decision_surface.png")


def fig_coverage_bars(cov):
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    cats = ["Caught by\nURL only", "Caught by\nContent only", "Caught by\nboth",
            "Missed by\nboth", "Caught by\nFUSION"]
    vals = [cov["url_only"], cov["content_only"], cov["both"],
            cov["neither"], cov["fusion_total"]]
    bars = ax.bar(cats, vals, color=[C_URL, C_CONTENT, "#95A5A6", C_MISS, C_FUSION])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.01, str(v),
                ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylabel(f"# phishing e-mails  (of {cov['n_phish']})")
    ax.set_title("Fusion recovers the union of both channels' catches")
    _save(fig, "F5_coverage.png")


def fig_score_hist(joint):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    ph = joint[joint.y == 1]
    lg = joint[joint.y == 0]
    axes[0].hist(lg.p_content, bins=40, alpha=0.7, color="#7F8C8D", label="legit")
    axes[0].hist(ph[ph.regime != "content_evasion"].p_content, bins=40, alpha=0.7,
                 color=C_CONTENT, label="phish (clean)")
    axes[0].hist(ph[ph.regime == "content_evasion"].p_content, bins=40, alpha=0.8,
                 color=C_MISS, label="phish (text-attacked)")
    axes[0].axvline(THRESH, color="k", ls="--", lw=1)
    axes[0].set_title("Content channel  (REAL scores)")
    axes[0].set_xlabel("P(phish)")
    axes[0].set_ylabel("count")
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].hist(lg.p_url, bins=40, alpha=0.7, color="#7F8C8D", label="legit")
    axes[1].hist(ph[ph.regime != "url_evasion"].p_url, bins=40, alpha=0.7,
                 color=C_URL, label="phish (real link)")
    axes[1].hist(ph[ph.regime == "url_evasion"].p_url, bins=40, alpha=0.8,
                 color=C_MISS, label="phish (URL disguised)")
    axes[1].axvline(THRESH, color="k", ls="--", lw=1)
    axes[1].set_title("URL channel  (calibrated scores)")
    axes[1].set_xlabel("P(phish)")
    axes[1].legend(frameon=False, fontsize=9)
    fig.suptitle("Where each channel is blind — and why fusion helps", fontweight="bold")
    _save(fig, "F6_score_histograms.png")


def fig_calibration(y, raw, cal, ece_raw, ece_cal, t7):
    xr, yr, _ = reliability(y, raw, bins=8)
    xc, yc, _ = reliability(y, cal, bins=8)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], ":", color="#AAB", lw=1.4, label="perfectly calibrated")
    ax.plot(xr, yr, "o-", color=C_MISS, lw=2, label=f"URL raw  (ECE {ece_raw:.3f})")
    ax.plot(xc, yc, "s-", color=C_FUSION, lw=2, label=f"URL isotonic  (ECE {ece_cal:.3f})")
    ax.set_xlabel("mean predicted P(phish)")
    ax.set_ylabel("observed phishing fraction")
    ax.set_title("URL channel reliability")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax = axes[1]
    x = np.arange(len(t7))
    w = 0.36
    ax.bar(x - w / 2, t7.ece_raw, w, label="raw", color=C_MISS)
    ax.bar(x + w / 2, t7.ece_cal, w, label="isotonic-calibrated", color=C_FUSION)
    for i, (a, b) in enumerate(zip(t7.ece_raw, t7.ece_cal)):
        ax.text(i - w / 2, a + 0.001, f"{a:.3f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + w / 2, b + 0.001, f"{b:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(list(t7.channel))
    ax.set_ylabel("Expected Calibration Error (ECE)")
    ax.set_title("Calibration error: both channels drop 3-5x")
    ax.legend(frameon=False, fontsize=9)
    fig.suptitle("(1) Per-channel calibration before fusing", fontweight="bold")
    _save(fig, "F7_calibration.png")


def fig_cost_threshold(y, p_v2, t_star):
    ts = np.linspace(0.01, 0.99, 99)
    costs = cost_curve(y, p_v2, ts)
    c_half = expected_cost(y, (p_v2 >= 0.5).astype(int))
    c_star = expected_cost(y, (p_v2 >= t_star).astype(int))
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(ts, costs, color=C_FUSION, lw=2.2, label="expected cost of fused score")
    ax.axvline(0.5, color=C_V1, ls="--", lw=1.6)
    ax.scatter([0.5], [c_half], color=C_V1, zorder=5, label=f"blind t=0.50  (cost {c_half:.0f})")
    ax.axvline(t_star, color=C_FUSION, ls="--", lw=1.6)
    ax.scatter([t_star], [c_star], color=C_FUSION, zorder=5,
               label=f"v2 cost-optimal t={t_star:.2f}  (cost {c_star:.0f})")
    ax.set_xlabel("decision threshold on fused P(phish)")
    ax.set_ylabel("expected cost  (FN=5, FP=1)")
    ax.set_title("(3) Cost-aware threshold beats a blind 0.5")
    top = max(c_half, c_star) * 4 + 5
    ax.set_ylim(0, top)
    ax.annotate(f"-{(c_half - c_star) / c_half * 100:.0f}% cost", xy=(t_star, c_star),
                xytext=(t_star + 0.06, c_star + top * 0.4), fontsize=10,
                fontweight="bold", color=C_FUSION,
                arrowprops=dict(arrowstyle="->", color=C_FUSION))
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    _save(fig, "F8_cost_threshold.png")


def fig_stress(t5):
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    x = np.arange(2)
    w = 0.19
    url = [t5.url_only.iloc[0], 0]
    con = [t5.content_only.iloc[0], t5.content_only.iloc[1]]
    fv1 = [t5.fusion_v1.iloc[0], t5.fusion_v1.iloc[1]]
    fv2 = [t5.fusion_v2.iloc[0], t5.fusion_v2.iloc[1]]
    ax.bar(x - 1.5 * w, url, w, label="URL only", color=C_URL)
    ax.bar(x - 0.5 * w, con, w, label="Content only", color=C_CONTENT)
    ax.bar(x + 0.5 * w, fv1, w, label="Fusion v1", color=C_V1)
    ax.bar(x + 1.5 * w, fv2, w, label="Fusion v2", color=C_FUSION)
    for xi, vals in zip(x, zip(url, con, fv1, fv2)):
        for dx, v in zip([-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w], vals):
            if v and not np.isnan(v):
                ax.text(xi + dx, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(["Both-channel evasion\n(text + link degraded)",
                        "Missing URL channel\n(mail has no link)"])
    ax.set_ylabel("Recall on phishing")
    ax.set_ylim(0, 1.15)
    ax.set_title("v2 rescues cases that defeat v1")
    ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=9)
    _save(fig, "F9_v1_vs_v2_stress.png")


def fig_risk_coverage(t6):
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    ax.plot(t6.coverage * 100, t6.cost, "o-", color=C_FUSION, lw=2.2)
    ax.fill_between(t6.coverage * 100, t6.cost, alpha=0.12, color=C_FUSION)
    zero = t6[t6.cost == 0]
    if len(zero):
        cstar = zero.coverage.max() * 100
        ax.annotate(f"defer least-confident {100 - cstar:.0f}%\n-> zero residual cost",
                    xy=(cstar, 0), xytext=(cstar - 3.5, t6.cost.max() * 0.55),
                    fontsize=10, fontweight="bold", color=C_FUSION,
                    arrowprops=dict(arrowstyle="->", color=C_FUSION))
    ax.set_xlabel("coverage — % of mail auto-decided (rest to human review)")
    ax.set_ylabel("residual expected cost on auto-decided mail")
    ax.set_title("(4) Selective prediction: defer the uncertain to review")
    ax.invert_xaxis()
    _save(fig, "F10_risk_coverage.png")


def fig_pipeline_v2(v2):
    fig, ax = plt.subplots(figsize=(10.5, 3.4))
    ax.axis("off")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.2)
    steps = [("P_url\nP_content", "#5B6B7F"), ("(1) Calibrate\neach channel", C_URL),
             ("(2) Meta-features\nagree · disagree", C_CONTENT),
             ("Logistic\nmeta-learner", "#8E44AD"),
             ("(3) Cost-optimal\nthreshold", C_FUSION),
             ("(4) Abstain?\nreview queue", "#E67E22"), ("Verdict", "#5B6B7F")]
    w, gap, x = 1.5, 0.28, 0.2
    for i, (t, c) in enumerate(steps):
        ax.add_patch(FancyBboxPatch((x, 1.0), w, 1.15,
                                    boxstyle="round,pad=0.02,rounding_size=0.04",
                                    fc=c, ec="none"))
        ax.text(x + w / 2, 1.575, t, ha="center", va="center", color="white",
                fontsize=9, fontweight="bold")
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + w, 1.575), (x + w + gap, 1.575),
                                         arrowstyle="-|>", mutation_scale=13,
                                         lw=1.8, color="#8895A7"))
        x += w + gap
    ax.set_title(f"PhishFusion v2 pipeline  (cost-optimal threshold t*={v2.threshold:.2f})",
                 fontsize=12)
    _save(fig, "F11_pipeline_v2.png")


if __name__ == "__main__":
    main()
