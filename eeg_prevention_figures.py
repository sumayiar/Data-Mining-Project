"""
Prevention-aligned figures for the progress report.
Run AFTER eeg_dementia_final.py and eeg_agents.py (needs subject_decisions.csv and features.npz in --out).

    python eeg_prevention_figures.py --root /path/to/ds004504-download --out results

Figures (all saved in --out):
  fig_prev_early_detection.png   does the system flag patients with MILD impairment (the prevention window)?
  fig_prev_coverage_accuracy.png accuracy vs. fraction of cases the system is willing to decide
  fig_prev_discrim_calib.png     ROC curves (with bootstrap AUC CIs) and calibration of p(dementia)
  fig_prev_theta_alpha_mmse.png  interpretable marker: theta/alpha ratio vs cognitive score in patients
  prevention_strata.csv          numbers behind the first figure
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import roc_curve, roc_auc_score

BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
COL = {"C": "tab:green", "F": "tab:orange", "A": "tab:red"}


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def boot_ci(y, s, n=1000, seed=0):
    rng, v = np.random.default_rng(seed), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            v.append(roc_auc_score(y[i], s[i]))
    return np.percentile(v, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)

    part = pd.read_csv(Path(a.root) / "participants.tsv", sep="\t")
    d = pd.read_csv(out / "subject_decisions.csv").merge(part[["participant_id", "MMSE"]], on="participant_id")
    z = np.load(out / "features.npz", allow_pickle=True)
    assert list(z["ids"]) == list(part.participant_id), "features.npz is from a different participant list"
    X = z["X"].reshape(len(part), -1, len(BANDS))
    dem = (d.true_group != "C").values

    # 1. early detection
    pat = d[dem].copy()
    pat["stratum"] = pd.cut(pat.MMSE, [-1, 17, 23, 30], labels=["MMSE <=17\n(moderate)", "18-23\n(mild)", "24-30\n(very mild)"])
    rows = []
    for s, g in pat.groupby("stratum", observed=True):
        k = int((~g.decision.isin(["control-pattern", "indeterminate"])).sum())
        lo, hi = wilson(k, len(g))
        rows.append(dict(group=str(s).replace("\n", " "), n=len(g), flagged=k, rate=k / len(g), lo=lo, hi=hi))
    ctl = d[~dem]
    k = int((ctl.decision == "control-pattern").sum())
    lo, hi = wilson(k, len(ctl))
    rows.append(dict(group="Controls: correctly cleared", n=len(ctl), flagged=k, rate=k / len(ctl), lo=lo, hi=hi))
    st = pd.DataFrame(rows)
    st.to_csv(out / "prevention_strata.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    cols = ["tab:red"] * (len(st) - 1) + ["tab:green"]
    ax.bar(range(len(st)), st.rate, color=cols, alpha=0.8,
           yerr=[st.rate - st.lo, st.hi - st.rate], capsize=4)
    ax.set_xticks(range(len(st)), [f"{g}\n(n={n})" for g, n in zip(st.group.str.replace(" ", "\n", 1), st.n)], fontsize=8)
    ax.set_ylim(0, 1.05); ax.set_ylabel("fraction (95% Wilson CI)")
    ax.set_title("Does the EEG screen catch milder impairment?\n(patients: flagged as dementia-pattern)", fontsize=9)
    plt.tight_layout(); plt.savefig(out / "fig_prev_early_detection.png", dpi=200); plt.close()

    # 2. coverage vs accuracy
    ts = np.arange(0.5, 0.91, 0.05)
    cov, acc = [], []
    for t in ts:
        m = (d.p_dementia >= t) | (d.p_dementia <= 1 - t)
        cov.append(m.mean())
        acc.append(((d.p_dementia >= 0.5).values == dem)[m.values].mean() if m.any() else np.nan)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(ts, acc, "o-", label="accuracy on decided cases"); ax.plot(ts, cov, "s--", label="coverage (cases decided)")
    ax.axvline(0.65, c="k", lw=0.8, ls=":"); ax.text(0.655, 0.05, "pipeline\nthreshold", fontsize=7)
    ax.set_xlabel("confidence threshold"); ax.set_ylim(0, 1.05); ax.legend(fontsize=8)
    ax.set_title("Abstaining when unsure: accuracy vs coverage (dementia vs control)", fontsize=9)
    plt.tight_layout(); plt.savefig(out / "fig_prev_coverage_accuracy.png", dpi=200); plt.close()

    # 3. ROC + calibration
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    y1, s1 = dem.astype(int), d.p_dementia.values
    m2 = dem
    y2, s2 = (d.true_group[m2] == "A").astype(int).values, d.p_AD_given_dementia[m2].values
    for yy, ss, lab in [(y1, s1, "dementia vs control"), (y2, s2, "AD vs FTD (patients only)")]:
        fpr, tpr, _ = roc_curve(yy, ss)
        lo, hi = boot_ci(yy, ss)
        axs[0].plot(fpr, tpr, label=f"{lab}: AUC {roc_auc_score(yy, ss):.2f} [{lo:.2f}, {hi:.2f}]")
    axs[0].plot([0, 1], [0, 1], "k--", lw=0.8); axs[0].set_xlabel("false positive rate"); axs[0].set_ylabel("true positive rate")
    axs[0].legend(fontsize=7, loc="lower right"); axs[0].set_title("Out-of-fold discrimination", fontsize=9)
    q = pd.qcut(d.p_dementia, 5, duplicates="drop")
    cal = pd.DataFrame(dict(p=d.p_dementia, y=dem, q=q)).groupby("q", observed=True).agg(p=("p", "mean"), y=("y", "mean"))
    axs[1].plot(cal.p, cal.y, "o-"); axs[1].plot([0, 1], [0, 1], "k--", lw=0.8)
    axs[1].set_xlabel("mean predicted p(dementia)"); axs[1].set_ylabel("observed fraction with dementia")
    axs[1].set_title("Calibration (5 quantile bins)", fontsize=9)
    plt.tight_layout(); plt.savefig(out / "fig_prev_discrim_calib.png", dpi=200); plt.close()

    # 4. theta/alpha ratio vs MMSE
    ratio = X[:, :, 1].mean(1) / X[:, :, 2].mean(1)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for g in "FA":
        m = (d.true_group == g).values
        ax.scatter(d.MMSE[m], ratio[m], c=COL[g], s=22, label={"A": "AD", "F": "FTD"}[g])
    rho, p = spearmanr(d.MMSE[dem], ratio[dem])
    ax.set_xlabel("MMSE (lower = more impaired)"); ax.set_ylabel("theta / alpha relative power")
    ax.set_title(f"Slowing marker vs cognition, patients only: Spearman {rho:.2f} (p={p:.3f})", fontsize=9)
    ax.legend(fontsize=8); plt.tight_layout(); plt.savefig(out / "fig_prev_theta_alpha_mmse.png", dpi=200); plt.close()

    print(st.round(3).to_string(index=False))
    print(f"theta/alpha vs MMSE in patients: rho={rho:.2f}, p={p:.3f}")
    print("saved fig_prev_*.png and prevention_strata.csv in", out)


if __name__ == "__main__":
    main()
