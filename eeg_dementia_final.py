"""
Resting-state EEG: Alzheimer's, Frontotemporal dementia, Control
Dataset: OpenNeuro ds004504

Usage:
    python eeg_dementia_final.py --root /path/to/ds004504-download [--out results] [--synthetic]

Outputs (in --out):
    features.npz ->          cached band-power features (delete to recompute)
    table1_demographics.csv
    band_power_by_group.csv
    cv_results.csv           balanced acc / macro-F1 / ROC-AUC (mean, sd over repeats) + permutation p
    confusion_*.csv          summed confusion matrices over repeats
    mmse_regression.csv
    brain_age.csv, brain_age_gap_by_group.csv
    band_importance.csv, channel_importance.csv
    fig_band_power.png, fig_confusion_3class.png, fig_brain_age_gap.png
"""
import argparse, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch
from scipy.stats import kruskal, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import StratifiedKFold, KFold, LeaveOneOut, cross_val_predict
from sklearn.metrics import (balanced_accuracy_score, f1_score, roc_auc_score, confusion_matrix, r2_score, mean_absolute_error)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 25), "gamma": (25, 45)}
EPOCH_S = 4
FS = 500

def band_features(data, fs):
    n = int(EPOCH_S * fs)
    features = []
    for i in range(data.shape[1] // n):
        f, p = welch(data[:, i * n:(i + 1) * n], fs=fs, nperseg=n // 2, axis=-1)
        tot = p[:, (f >= 0.5) & (f <= 45)].sum(axis=1)
        row = [p[:, (f >= lo) & (f < hi)].sum(axis=1) / tot for lo, hi in BANDS.values()]
        features.append(np.stack(row, axis=1).ravel())
    return np.mean(features, axis=0)


def load_features(root, synthetic, cache):
    part = pd.read_csv(Path(root) / "participants.tsv", sep="\t")
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["ids"]) == list(part.participant_id):
            print("loaded all of the cached features")
            return part, z["X"], list(z["ch"])
    X, ch = [], [f"Ch{i}" for i in range(19)]
    rng = np.random.default_rng(0)

    for _, r in part.iterrows():
        if synthetic:
            t = np.arange(FS * 40) / FS
            amp = {"C": 3.0, "F": 2.0, "A": 1.2}[r.Group]  # abbreviated the group names for clarity
            sig = rng.normal(size=(19, t.size)) + amp * np.sin(2 * np.pi * 10 * t)
            X.append(band_features(sig, FS))
        else:
            import mne
            f = Path(root) / "derivatives" / r.participant_id / "eeg" / f"{r.participant_id}_task-eyesclosed_eeg.set"
            raw = mne.io.read_raw_eeglab(f, preload=True, verbose="ERROR")
            ch = raw.ch_names
            X.append(band_features(raw.get_data(), raw.info["sfreq"]))
            print("loaded", r.participant_id, flush=True)
    X = np.array(X)
    np.savez(cache, X=X, ids=np.array(part.participant_id), ch=np.array(ch))
    return part, X, ch


# classification
def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1, class_weight="balanced"))


def rf():
    return RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=0)


def cv_scores(make_model, X, y, n_repeats=10):
    classes = np.unique(y)
    bal, f1, auc = [], [], []
    cm = np.zeros((len(classes), len(classes)), int)
    for rep in range(n_repeats):
        cv = StratifiedKFold(5, shuffle=True, random_state=rep)
        proba = cross_val_predict(make_model(), X, y, cv=cv, method="predict_proba")
        pred = classes[proba.argmax(1)]
        bal.append(balanced_accuracy_score(y, pred))
        f1.append(f1_score(y, pred, average="macro"))
        auc.append(roc_auc_score(y, proba[:, 1]) if len(classes) == 2
                   else roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=classes))
        cm += confusion_matrix(y, pred, labels=classes)
    res = dict(bal_acc=np.mean(bal), bal_acc_sd=np.std(bal), macro_f1=np.mean(f1), auc=np.mean(auc), auc_sd=np.std(auc))
    return res, pd.DataFrame(cm, index=classes, columns=classes)


def perm_p(make_model, X, y, n_perm=100, seed=0):
    """Permutation p-value for balanced accuracy (one 5-fold CV per permutation)."""
    rng = np.random.default_rng(seed)

    def score(yy):
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        return balanced_accuracy_score(yy, cross_val_predict(make_model(), X, yy, cv=cv))
    obs = score(y)
    null = np.array([score(rng.permutation(y)) for _ in range(n_perm)])
    return (1 + (null >= obs).sum()) / (n_perm + 1)


# regression
def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 30)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--perms", type=int, default=100)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    t0 = time.time()

    part, X, ch = load_features(a.root, a.synthetic, out / "features.npz")
    y = np.array(part.Group.astype(str).tolist())
    age = np.array(part.Age.tolist(), dtype=float)
    mmse = np.array(part.MMSE.tolist(), dtype=float)
    sex = np.array((part.Gender.astype(str) == "M").astype(int).tolist())
    print("features", X.shape, dict(zip(*np.unique(y, return_counts=True))))

    # Table 1: demographics
    t1 = part.groupby("Group").agg(n=("participant_id", "count"), age_mean=("Age", "mean"), age_sd=("Age", "std"),
                                   pct_male=("Gender", lambda s: 100 * (s == "M").mean()),
                                   mmse_mean=("MMSE", "mean"), mmse_sd=("MMSE", "std")).round(2)
    t1.to_csv(out / "table1_demographics.csv")
    p_age = kruskal(*[age[y == g] for g in np.unique(y)]).pvalue
    print("\nTable 1\n", t1.to_string(), f"\nAge differs across groups? Kruskal p = {p_age:.3f}")

    # band power by group (channel-averaged)
    B = X.reshape(len(y), len(ch), len(BANDS)).mean(axis=1)
    bdf = pd.DataFrame(B, columns=list(BANDS)); bdf["Group"] = y
    summ = bdf.groupby("Group").agg(["mean", "std"]).round(4)
    summ.to_csv(out / "band_power_by_group.csv")
    kw = {b: kruskal(*[bdf.loc[bdf.Group == g, b] for g in np.unique(y)]).pvalue for b in BANDS}
    print("\nBand power group differences (Kruskal p):", {k: round(v, 4) for k, v in kw.items()})
    fig, axs = plt.subplots(1, 5, figsize=(14, 3))
    for ax, b in zip(axs, BANDS):
        ax.boxplot([bdf.loc[bdf.Group == g, b] for g in "CFA"], tick_labels=["CN", "FTD", "AD"])
        ax.set_title(f"{b} (p={kw[b]:.3g})"); ax.set_ylabel("relative power" if b == "delta" else "")
    plt.tight_layout(); plt.savefig(out / "fig_band_power.png", dpi=200); plt.close()

    # classification
    demo = np.c_[age, sex]
    tasks = {"3-class A/F/C": np.ones(len(y), bool), "A vs C": np.isin(y, ["A", "C"]),
             "F vs C": np.isin(y, ["F", "C"]), "A vs F": np.isin(y, ["A", "F"])}
    rows = []
    for tname, m in tasks.items():
        for mname, mk, feats in [("EEG LogReg", lr, X), ("EEG RandForest", rf, X), ("Age+sex only (baseline)", lr, demo)]:
            res, cm = cv_scores(mk, feats[m], y[m], a.repeats)
            p = perm_p(mk, feats[m], y[m], a.perms) if mname == "EEG LogReg" else np.nan
            rows.append(dict(task=tname, model=mname, n=int(m.sum()), perm_p=p, **res))
            if mname == "EEG LogReg":
                cm.to_csv(out / f"confusion_{tname.replace(' ', '_').replace('/', '')}.csv")
                if tname.startswith("3-class"):
                    fig, ax = plt.subplots(figsize=(3.6, 3.4))
                    ax.imshow(cm.values, cmap="Blues")
                    for i in range(3):
                        for j in range(3):
                            ax.text(j, i, cm.values[i, j], ha="center", va="center")
                    ax.set_xticks(range(3), cm.columns); ax.set_yticks(range(3), cm.index)
                    ax.set_xlabel("predicted"); ax.set_ylabel("true")
                    ax.set_title(f"3-class (summed over {a.repeats} repeats)", fontsize=8)
                    plt.tight_layout(); plt.savefig(out / "fig_confusion_3class.png", dpi=200); plt.close()
    cvr = pd.DataFrame(rows).round(3)
    cvr.to_csv(out / "cv_results.csv", index=False)
    print("\nClassification\n", cvr.to_string(index=False))

    # MMSE regression (cognitive severity)
    pred = cross_val_predict(ridge(), X, mmse, cv=KFold(5, shuffle=True, random_state=0))
    mm = dict(r2=r2_score(mmse, pred), mae=mean_absolute_error(mmse, pred), spearman=spearmanr(mmse, pred)[0])
    pd.DataFrame([mm]).round(3).to_csv(out / "mmse_regression.csv", index=False)
    print("\nMMSE regression:", {k: round(v, 3) for k, v in mm.items()})

    # Brain age
    c = y == "C"
    pa = np.zeros(len(y))
    pa[c] = cross_val_predict(ridge(), X[c], age[c], cv=LeaveOneOut())
    pa[~c] = ridge().fit(X[c], age[c]).predict(X[~c])
    gap = pa - age
    ba = pd.DataFrame(dict(participant_id=part.participant_id, Group=y, age=age, pred_age=pa.round(1), gap=gap.round(1)))
    ba.to_csv(out / "brain_age.csv", index=False)
    gsum = ba.groupby("Group").gap.agg(["mean", "std"]).round(2)
    gsum.to_csv(out / "brain_age_gap_by_group.csv")
    print("\nBrain-age gap by group (years)\n", gsum.to_string(),
          f"\nKruskal p = {kruskal(*[gap[y == g] for g in np.unique(y)]).pvalue:.3f}")
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.4))
    for g, col in zip("CFA", ["tab:green", "tab:orange", "tab:red"]):
        axs[0].scatter(age[y == g], pa[y == g], c=col, label=g, s=18)
    axs[0].plot([40, 90], [40, 90], "k--", lw=0.8); axs[0].set_xlabel("age"); axs[0].set_ylabel("EEG-predicted age"); axs[0].legend()
    axs[1].boxplot([gap[y == g] for g in "CFA"], tick_labels=["CN", "FTD", "AD"]); axs[1].axhline(0, c="k", lw=0.8)
    axs[1].set_ylabel("brain-age gap (yrs)")
    plt.tight_layout(); plt.savefig(out / "fig_brain_age_gap.png", dpi=200); plt.close()

    # importance
    imp = rf().fit(X, y).feature_importances_.reshape(len(ch), len(BANDS))
    pd.Series(imp.sum(0), index=list(BANDS)).round(3).to_csv(out / "band_importance.csv")
    pd.Series(imp.sum(1), index=ch).sort_values(ascending=False).round(3).to_csv(out / "channel_importance.csv")
    print("\nImportance by band:\n", pd.Series(imp.sum(0), index=list(BANDS)).round(3).to_string())
    print(f"\nDone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()