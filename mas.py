"""
Multi-Agent System (MAS) for EEG-based dementia screening  -  follows Figure 1
===============================================================================
Research question: How can AI + neuroscience identify, predict, and potentially
slow cognitive decline / accelerated brain aging in psychiatric disorders?

Flow:
  Feature agents (shared blackboard): band power, wPLI connectivity, graph locality
  1. ScreeningAgent     dementia vs healthy, band-power logistic regression (= BASELINE)
        healthy ----------------------------------------> 5. ReportAgent
        dementia flagged (ONLY these continue)
  2. DifferentialAgent  AD vs FTD, band power + connectivity + locality
  3. ReflectionAgent    checks confidence + specialist agreement
        confident --------------------------------------> 5. ReportAgent
        uncertain --------------------------------------> 4. Clinician review
  5. ReportAgent        label + the features behind the decision
  6. PreventionAgent    Lancet-2024 modifiable-risk measures (+ escalation if uncertain/high risk)

Evaluation is SUBJECT-LEVEL (one feature vector per person): no epoch leakage.

Run:  python mas.py --demo                  (synthetic data, tests the pipeline)
      python mas.py --bids /path/to/ds004504
"""
import argparse
import contextlib
import io
import time
import numpy as np
from scipy import stats
from scipy.signal import welch
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CHANNELS = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz", "C4",
            "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]
REGIONS = {
    "frontal":   ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8"],
    "central":   ["C3", "Cz", "C4"],
    "temporal":  ["T3", "T4", "T5", "T6"],
    "parietal":  ["P3", "Pz", "P4"],
    "occipital": ["O1", "O2"],
}
REGION_NAMES = list(REGIONS)
REGION_IDX = {r: [CHANNELS.index(c) for c in chs] for r, chs in REGIONS.items()}
CH_REGION = np.array([next(i for i, r in enumerate(REGION_NAMES) if c in REGIONS[r])
                      for c in CHANNELS])
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
EDGE_KEEP = 0.30   # proportional threshold: keep strongest 30% of edges (comparable across subjects)

class BandPowerAgent:
    name = "bandpower"

    def run(self, epochs, fs):
        f, psd = welch(epochs, fs=fs, nperseg=int(2 * fs), axis=-1)   # (E, C, F)
        psd = psd.mean(0)
        tot = psd[:, (f >= 1) & (f <= 45)].sum(-1, keepdims=True)
        feats = [psd[:, (f >= lo) & (f < hi)].sum(-1) / tot[:, 0] for lo, hi in BANDS.values()]
        return np.concatenate(feats)                                   # 19 ch x 5 bands


class ConnectivityAgent:
    """Weighted phase-lag index: ignores zero-lag coupling, so it is robust to
    volume conduction (the main confound in scalp-EEG connectivity)."""
    name = "connectivity"

    def run(self, epochs, fs):
        T = epochs.shape[-1]
        X = np.fft.rfft(epochs * np.hanning(T), axis=-1)
        freqs = np.fft.rfftfreq(T, 1 / fs)
        mats = {}
        for b, (lo, hi) in BANDS.items():
            Xb = X[..., (freqs >= lo) & (freqs < hi)]                  # (E, C, f)
            im = (Xb[:, :, None, :] * np.conj(Xb[:, None, :, :])).imag
            w = np.abs(im.mean((0, 3))) / (np.abs(im).mean((0, 3)) + 1e-12)
            np.fill_diagonal(w, 0)
            mats[b] = w
        return mats

    @staticmethod
    def region_features(mats):
        """Region x region mean connectivity (15 pairs x 5 bands) - keeps dimension low."""
        out = []
        for b in BANDS:
            W = mats[b]
            for i in range(len(REGION_NAMES)):
                for j in range(i, len(REGION_NAMES)):
                    block = W[np.ix_(REGION_IDX[REGION_NAMES[i]], REGION_IDX[REGION_NAMES[j]])]
                    if i == j:
                        block = block[np.triu_indices_from(block, 1)]
                    out.append(block.mean() if block.size else 0.0)
        return np.array(out)


class LocalityAgent:
    """Graph mining on the connectivity graph.
    - weighted clustering coefficient (Onnela): how densely a node's neighbours
      are connected to each other == LOCALITY
    - node strength: total connectivity of a node
    - locality index: within-region / between-region connectivity
    AD is expected to disrupt posterior (temporo-parietal) locality; FTD frontal."""
    name = "locality"

    @staticmethod
    def threshold(W, keep=EDGE_KEEP):
        iu = np.triu_indices_from(W, 1)
        cut = np.quantile(W[iu], 1 - keep)
        A = np.where(W >= cut, W, 0.0)
        np.fill_diagonal(A, 0)
        return A

    @staticmethod
    def clustering(A):
        if A.max() == 0:
            return np.zeros(len(A))
        Ah = A / A.max()
        k = (A > 0).sum(1)
        cube = np.diag(np.linalg.matrix_power(np.cbrt(Ah), 3))
        return np.where(k > 1, cube / np.maximum(k * (k - 1), 1), 0.0)

    def run(self, mats):
        feats = []
        for b in BANDS:
            W = mats[b]
            A = self.threshold(W)
            C, S = self.clustering(A), A.sum(1)
            for r in REGION_NAMES:                                     # region-level (5+5)
                feats += [C[REGION_IDX[r]].mean(), S[REGION_IDX[r]].mean()]
            same = CH_REGION[:, None] == CH_REGION[None, :]
            off = ~np.eye(len(W), dtype=bool)
            feats.append(W[same & off].mean() / (W[~same].mean() + 1e-12))   # locality index
            feats.append(C.mean())                                           # global clustering
        return np.array(feats)


FEATURE_AGENTS = {"bandpower": BandPowerAgent(), "connectivity": ConnectivityAgent(),
                  "locality": LocalityAgent()}


def extract_subject(epochs, fs):
    """Blackboard: every agent writes its output here, downstream agents read it."""
    bb = {"bandpower": FEATURE_AGENTS["bandpower"].run(epochs, fs)}
    mats = FEATURE_AGENTS["connectivity"].run(epochs, fs)
    bb["connectivity"] = ConnectivityAgent.region_features(mats)
    bb["locality"] = FEATURE_AGENTS["locality"].run(mats)
    return bb


def build_matrix(subjects, fs):
    rows = [extract_subject(e, fs) for e in subjects]
    groups, X, start = {}, [], 0
    for g in FEATURE_AGENTS:
        block = np.vstack([r[g] for r in rows])
        groups[g] = list(range(start, start + block.shape[1]))
        start += block.shape[1]
        X.append(block)
    return np.hstack(X), groups

def specialist(cols, C=0.1):
    return Pipeline([("sel", ColumnTransformer([("s", "passthrough", cols)])),
                     ("sc", StandardScaler()),
                     ("lr", LogisticRegression(C=C, class_weight="balanced", max_iter=2000))])


def build_coordinator(groups, use=("bandpower", "connectivity", "locality")):
    ests = [(g, specialist(groups[g])) for g in use]
    return StackingClassifier(ests, final_estimator=LogisticRegression(C=1.0, class_weight="balanced"),
                              cv=5, stack_method="predict_proba", passthrough=False)
MEASURES = {
    "hypertension":      ("Blood pressure", "Check BP regularly; treat to clinician-set targets (midlife control matters most)."),
    "high_ldl":          ("LDL cholesterol", "Get a lipid panel; manage with diet and, if indicated, statin therapy."),
    "diabetes":          ("Blood sugar", "Screen HbA1c; manage glucose with diet, activity, and medication as prescribed."),
    "obesity":           ("Weight", "Pursue gradual, sustainable weight reduction with clinician or dietitian support."),
    "physical_inactivity": ("Physical activity", "Build toward >=150 min/week moderate aerobic activity plus strength work."),
    "smoking":           ("Smoking", "Quit; use cessation support (counselling, NRT/prescription aids). Benefit begins after quitting."),
    "alcohol":           ("Alcohol", "Reduce to low-risk levels; avoid heavy drinking."),
    "hearing_loss":      ("Hearing", "Get audiology testing; fit and consistently use hearing aids if indicated."),
    "vision_loss":       ("Vision", "Regular eye exams; treat cataract and other correctable vision loss."),
    "depression":        ("Depression", "Seek evaluation and treatment (therapy and/or medication); untreated depression is a risk factor."),
    "social_isolation":  ("Social contact", "Schedule regular social and group activities; address loneliness actively."),
    "tbi":               ("Head injury", "Use helmets/seatbelts, fall-proof the home; get evaluated after any head injury."),
    "air_pollution":     ("Air quality", "Reduce exposure (HEPA filtration, avoid high-traffic routes, check AQI)."),
    "low_education":     ("Cognitive reserve", "Lifelong learning, new skills, language learning, cognitively demanding hobbies."),
}

class PreventionAgent:
    """Turns the MAS output + a risk-factor profile into a prioritised action plan.
    It NEVER diagnoses. High EEG-model risk triggers clinical referral, not reassurance."""

    def __init__(self, refer_threshold=0.5):
        self.refer_threshold = refer_threshold

    def plan(self, p_pathology, profile, symptoms_reported=False):
        out = {"escalation": [], "modifiable_measures": [], "general": []}
        if p_pathology >= self.refer_threshold or symptoms_reported:
            out["escalation"] = [
                "Refer for formal clinical evaluation (cognitive testing such as MoCA/MMSE, "
                "neurological exam, structural MRI, and fluid/imaging biomarkers where appropriate).",
                "Review medications and reversible contributors (B12, thyroid, sleep apnea, depression, delirium).",
                "Early diagnosis opens access to symptomatic treatment, anti-amyloid eligibility "
                "screening for AD where appropriate, and care planning.",
                "Note: this EEG screen is a research tool and is not diagnostic.",
            ]
        if not profile:
            out["modifiable_measures"] = [
                "General (population-level, NOT personalised - this dataset has no lifestyle data): the 2024 Lancet "
                "Commission lists 14 modifiable risk factors: " + ", ".join(a for a, _ in MEASURES.values()) + "."]
        for k, present in (profile or {}).items():
            if present and k in MEASURES:
                area, action = MEASURES[k]
                out["modifiable_measures"].append(f"[{area}] {action}")
        out["general"] = [
            "Multidomain lifestyle programmes (diet, exercise, cognitive training, vascular risk monitoring; "
            "e.g. the FINGER trial) improved cognition in at-risk older adults.",
            "Prioritise sleep (7-9 h) and treat sleep disorders.",
            "Re-screen periodically; track change over time rather than a single reading.",
        ]
        return out

def make_synthetic(seed=0, fs=250, n_epochs=24, counts=(("CN", 29), ("AD", 36), ("FTD", 23)), effect=1.0):
    """Toy EEG with the *qualitative* patterns in the literature (AD: posterior alpha loss,
    delta/theta up, reduced posterior coupling; FTD: frontal slowing). For pipeline
    testing ONLY - numbers from this are not scientific results."""
    g = lambda m: 1 + effect * (m - 1)   # effect<1 shrinks class differences (harder)
    rng = np.random.default_rng(seed)
    T = fs * 4
    t = np.arange(T) / fs
    phase_lag = rng.uniform(0.3, 1.3, len(CHANNELS))           # fixed per-channel lag
    band_f = {b: (lo + 0.5, hi - 0.5) for b, (lo, hi) in BANDS.items()}
    subjects, labels, ages, mmses = [], [], [], []
    for lab, n in counts:
        for _ in range(n):
            amp = {b: np.ones(len(CHANNELS)) for b in BANDS}
            coup = {b: np.full(len(CHANNELS), 0.5) for b in BANDS}
            post = np.isin(CH_REGION, [REGION_NAMES.index(r) for r in ("parietal", "occipital", "temporal")])
            front = CH_REGION == 0
            sev = rng.uniform(0, 1) if lab != "CN" else 0.0          # latent severity (demo only)
            gs = lambda m: 1 + effect * (0.5 + sev) * (m - 1)
            if lab == "AD":
                amp["alpha"][post] *= gs(0.55); amp["theta"] *= gs(1.5); amp["delta"] *= gs(1.4)
                coup["alpha"][post] *= gs(0.5)
            if lab == "FTD":
                amp["theta"][front] *= gs(1.6); amp["delta"][front] *= gs(1.4); amp["alpha"][front] *= gs(0.8)
                coup["beta"][front] *= gs(0.6)
            ages.append(rng.normal(68, 8))
            mmses.append(float(np.clip(rng.normal(29, 1.0), 0, 30)) if lab == "CN"
                         else float(np.clip(28 - 14 * sev + rng.normal(0, 2), 0, 30)))
            sub_gain = rng.lognormal(0, 0.25)
            E = np.zeros((n_epochs, len(CHANNELS), T))
            for e in range(n_epochs):
                for b, (flo, fhi) in band_f.items():
                    f_src = rng.uniform(flo, fhi, len(REGION_NAMES))
                    th_src = rng.uniform(0, 2 * np.pi, len(REGION_NAMES))
                    for c in range(len(CHANNELS)):
                        r = CH_REGION[c]
                        shared = np.sin(2 * np.pi * f_src[r] * t + th_src[r] + phase_lag[c])
                        own = np.sin(2 * np.pi * rng.uniform(flo, fhi) * t + rng.uniform(0, 6.28))
                        k = coup[b][c]
                        E[e, c] += amp[b][c] * sub_gain * (k * shared + np.sqrt(1 - k ** 2) * own) / (1 + 0.15 * (b == "gamma") * 4)
                E[e] += rng.normal(0, 1.0, (len(CHANNELS), T))
            subjects.append(E)
            labels.append(lab)
    return subjects, np.array(labels), fs, {"age": np.array(ages), "mmse": np.array(mmses)}


def load_bids_ds004504(root, epoch_s=4.0):
    """Loader for the OpenNeuro ds004504 layout (36 AD / 23 FTD / 29 CN, 19 channels).
    Adjust paths if your dataset differs. Requires `pip install mne`."""
    import glob, os
    import mne, pandas as pd
    part = pd.read_csv(os.path.join(root, "participants.tsv"), sep="\t")
    gmap = {"A": "AD", "F": "FTD", "C": "CN"}
    subjects, labels, fs, ages, mmses = [], [], None, [], []
    for _, row in part.iterrows():
        pat = os.path.join(root, "derivatives", row.participant_id, "eeg", "*.set")
        files = glob.glob(pat)
        if not files:
            continue
        raw = mne.io.read_raw_eeglab(files[0], preload=True, verbose=False)
        raw.rename_channels(lambda n: n.capitalize() if n[:2].lower() != "fp" else "Fp" + n[2:])
        raw.pick(CHANNELS)
        ep = mne.make_fixed_length_epochs(raw, duration=epoch_s, preload=True, verbose=False)
        subjects.append(ep.get_data())
        labels.append(gmap[row.Group])
        ages.append(float(row.Age))
        mmses.append(float(row.MMSE))
        fs = raw.info["sfreq"]
    return subjects, np.array(labels), fs, {"age": np.array(ages), "mmse": np.array(mmses)}

def feature_names():
    names = [f"{b}_power_{c}" for b in BANDS for c in CHANNELS]
    for b in BANDS:
        for i in range(len(REGION_NAMES)):
            for j in range(i, len(REGION_NAMES)):
                names.append(f"{b}_wPLI_{REGION_NAMES[i]}-{REGION_NAMES[j]}")
    for b in BANDS:
        for r in REGION_NAMES:
            names += [f"{b}_clustering_{r}", f"{b}_strength_{r}"]
        names += [f"{b}_locality_index", f"{b}_clustering_global"]
    return names


def top_features(pipe, x, names, k=5):
    z = pipe.named_steps["sc"].transform(pipe.named_steps["sel"].transform(x.reshape(1, -1)))[0]
    contrib = pipe.named_steps["lr"].coef_[0] * z
    cols = pipe.named_steps["sel"].transformers_[0][2]
    order = np.argsort(-np.abs(contrib))[:k]
    return [(names[cols[i]], round(float(contrib[i]), 2)) for i in order]


class ScreeningAgent:
    def __init__(self, groups, threshold=0.5):
        self.groups, self.threshold = groups, threshold

    def fit(self, X, labels):
        self.model = specialist(self.groups["bandpower"]).fit(X, (labels != "CN").astype(int))
        return self

    def p_dementia(self, x):
        return float(self.model.predict_proba(x.reshape(1, -1))[0, 1])


class DifferentialAgent:
    def __init__(self, groups):
        self.groups = groups

    def fit(self, X, labels):
        m = np.isin(labels, ["AD", "FTD"])
        self.model = build_coordinator(self.groups).fit(X[m], (labels[m] == "AD").astype(int))
        return self

    def predict(self, x):
        x = x.reshape(1, -1)
        votes = {n: float(e.predict_proba(x)[0, 1]) for n, e in self.model.named_estimators_.items()}
        return float(self.model.predict_proba(x)[0, 1]), votes


class ReflectionAgent:
    def __init__(self, margin=0.15, min_agree=2):
        self.margin, self.min_agree = margin, min_agree

    def check(self, p_ad, votes):
        reasons = []
        if abs(p_ad - 0.5) < self.margin:
            reasons.append(f"low confidence (P(AD)={p_ad:.2f})")
        final_ad = p_ad >= 0.5
        agree = sum((v >= 0.5) == final_ad for v in votes.values())
        if agree < self.min_agree:
            reasons.append(f"only {agree}/{len(votes)} specialists agree with the label")
        return len(reasons) == 0, reasons


class ReportAgent:
    def __init__(self, names):
        self.names = names

    def write(self, label, confidence, route, reasons, feats, votes=None):
        return {"label": label, "confidence": round(confidence, 3), "route": route,
                "uncertainty_reasons": reasons, "top_features": feats, "specialist_votes": votes}


class MASPipeline:
    def __init__(self, groups, margin=0.15, min_agree=2):
        self.groups, self.names = groups, feature_names()
        self.screen, self.diff = ScreeningAgent(groups), DifferentialAgent(groups)
        self.reflect, self.report, self.prevent = ReflectionAgent(margin, min_agree), ReportAgent(self.names), PreventionAgent()

    def fit(self, X, labels):
        self.screen.fit(X, labels)
        self.diff.fit(X, labels)
        return self

    def run(self, x, profile=None):
        p_dem = self.screen.p_dementia(x)
        if p_dem < self.screen.threshold:                      
            rep = self.report.write("CN", 1 - p_dem, "auto", [], top_features(self.screen.model, x, self.names))
            rep["stage"] = "screening"
        else:                                                  
            p_ad, votes = self.diff.predict(x)
            label = "AD" if p_ad >= 0.5 else "FTD"
            ok, reasons = self.reflect.check(p_ad, votes)
            lead = max(votes, key=lambda n: abs(votes[n] - 0.5))
            feats = top_features(self.diff.model.named_estimators_[lead], x, self.names)
            rep = self.report.write(label, max(p_ad, 1 - p_ad), "auto" if ok else "clinician_review",
                                    reasons, feats, votes)
            rep["stage"] = "differential"
        rep["p_dementia"] = round(p_dem, 3)
        rep["prevention"] = self.prevent.plan(p_dem, profile or {}, symptoms_reported=rep["route"] == "clinician_review")
        return rep


def evaluate_pipeline(X, labels, groups, margin=0.15, min_agree=2):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
    out = {k: [] for k in ["screen_sens", "screen_spec", "refer_rate", "diff_bacc_all", "diff_acc_all", "diff_acc_conf",
                           "e2e_answered", "e2e_strict", "coverage", "baseline_3class"]}
    for tr, te in cv.split(X, labels):
        pipe = MASPipeline(groups, margin, min_agree).fit(X[tr], labels[tr])
        base = Pipeline([("sel", ColumnTransformer([("s", "passthrough", groups["bandpower"])])),
                         ("sc", StandardScaler()),
                         ("lr", LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))]).fit(X[tr], labels[tr])
        res = [pipe.run(X[i]) for i in te]
        y = labels[te]
        pred = np.array([r["label"] for r in res])
        auto = np.array([r["route"] == "auto" for r in res])
        flagged = np.array([r["stage"] == "differential" for r in res])
        dem = y != "CN"
        out["screen_sens"].append(flagged[dem].mean())
        out["screen_spec"].append((~flagged)[~dem].mean())
        fl_dem = flagged & dem
        out["refer_rate"].append((~auto[flagged]).mean() if flagged.any() else np.nan)
        out["diff_bacc_all"].append(balanced_accuracy_score(y[fl_dem], pred[fl_dem]) if fl_dem.sum() > 1 and len(set(y[fl_dem])) > 1 else np.nan)
        out["diff_acc_all"].append((pred[fl_dem] == y[fl_dem]).mean() if fl_dem.any() else np.nan)
        c = fl_dem & auto
        out["diff_acc_conf"].append((pred[c] == y[c]).mean() if c.any() else np.nan)
        out["e2e_answered"].append((pred[auto] == y[auto]).mean() if auto.any() else np.nan)
        out["e2e_strict"].append(((pred == y) & auto).mean())     
        out["coverage"].append(auto.mean())
        out["baseline_3class"].append((base.predict(X[te]) == y).mean())
    print(f"\n=== End-to-end MAS following Figure 1 (n={len(labels)}, "
          f"{dict(zip(*np.unique(labels, return_counts=True)))}) ===")
    desc = {
        "screen_sens": "Screening sensitivity (dementia flagged)",
        "screen_spec": "Screening specificity (healthy cleared)",
        "refer_rate": "Reflection: share of flagged sent to clinician",
        "diff_bacc_all": "Differential AD-vs-FTD BALANCED acc (chance=0.50)",
        "diff_acc_all": "Differential AD-vs-FTD plain acc, flagged dementia, ALL",
        "diff_acc_conf": "Differential AD-vs-FTD acc, CONFIDENT only",
        "e2e_answered": "3-class accuracy on auto-answered cases",
        "coverage": "Coverage (fraction auto-answered)",
        "e2e_strict": "3-class accuracy, referral counted as miss",
        "baseline_3class": "BASELINE flat band-power LR, 3-class acc",
    }
    for k, d in desc.items():
        v = np.array(out[k], dtype=float)
        print(f"{d:52s} {np.nanmean(v):.3f} ±{np.nanstd(v):.3f}")
    print("Reading guide: if diff_acc_conf > diff_acc_all, the Reflection agent is adding value.")
    return out


def show_report(title, rep):
    print(f"\n--- {title} ---")
    print(f"Decision: {rep['label']}  (confidence {rep['confidence']}, P(dementia)={rep['p_dementia']}, "
          f"decided at {rep['stage']}) -> {rep['route'].upper()}")
    if rep["uncertainty_reasons"]:
        print("Uncertain because:", "; ".join(rep["uncertainty_reasons"]))
    if rep["specialist_votes"]:
        print("Specialist P(AD):", {k: round(v, 2) for k, v in rep["specialist_votes"].items()})
    print("Top features:", rep["top_features"])
    for sec in ("escalation", "modifiable_measures"):
        for it in rep["prevention"][sec]:
            print(f"  [{sec}] {it}")

def _dem(X, labels):
    m = np.isin(labels, ["AD", "FTD"])
    return X[m], (labels[m] == "AD").astype(int), m


def _bandpower_cols(bands):
    names, idx = list(BANDS), []
    for b in bands:
        i = names.index(b)
        idx += list(range(i * len(CHANNELS), (i + 1) * len(CHANNELS)))
    return idx


def _nm(v):
    v = np.array(v, dtype=float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def permutation_test(X, labels, groups, n_perm=200, seed=0):
    Xd, y, _ = _dem(X, labels)

    def score(yv):
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=0)
        r = cross_validate(build_coordinator(groups), Xd, yv, cv=cv, scoring="balanced_accuracy", n_jobs=-1)
        return r["test_score"].mean()

    obs = score(y)
    rng = np.random.default_rng(seed)
    null = np.array([score(rng.permutation(y)) for _ in range(n_perm)])
    p_above = (1 + (null >= obs).sum()) / (n_perm + 1)
    p_below = (1 + (null <= obs).sum()) / (n_perm + 1)
    print(f"\n=== Permutation test: Differential agent, AD vs FTD (n={len(y)}, {n_perm} shuffles) ===")
    print(f"Observed balanced accuracy      {obs:.3f}")
    print(f"Shuffled-label null             {null.mean():.3f} ±{null.std():.3f}  (95th percentile {np.quantile(null, 0.95):.3f})")
    print(f"p(null >= observed), i.e. 'better than chance'   {p_above:.3f}")
    print(f"p(null <= observed), i.e. 'worse than chance'    {p_below:.3f}")
    print("Reading guide: p(better than chance) < 0.05 means real signal. A high value means this agent's")
    print("score is indistinguishable from guessing. A low 'worse than chance' p-value is usually a")
    print("small-sample cross-validation artifact, not evidence the features are informative in reverse.")
    return obs, null


def ablation(X, labels, groups):
    Xd, y, _ = _dem(X, labels)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
    variants = {
        "Band power only": specialist(groups["bandpower"]),
        "Connectivity only": specialist(groups["connectivity"]),
        "Locality (graph) only": specialist(groups["locality"]),
        "Theta + alpha power only (midterm bands)": specialist(_bandpower_cols(["theta", "alpha"])),
        "Flat logistic, all features": specialist(sum(groups.values(), [])),
        "MAS Differential (stacked)": build_coordinator(groups),
    }
    print(f"\n=== Feature ablation: AD vs FTD (n={len(y)}: {np.bincount(y)[1]} AD, {np.bincount(y)[0]} FTD; chance = 0.50) ===")
    rows = {}
    for name, m in variants.items():
        s = cross_validate(m, Xd, y, cv=cv, scoring=["balanced_accuracy", "roc_auc"], n_jobs=-1)
        rows[name] = s
        b, a = s["test_balanced_accuracy"], s["test_roc_auc"]
        print(f"{name:42s} balanced acc {b.mean():.3f} ±{b.std():.3f} | AUC {a.mean():.3f} ±{a.std():.3f}")
    print("Reading guide: compare each row to 0.50 and to its own ± spread. If graph/connectivity rows are")
    print("not above band power, graph mining did not help on this dataset.")
    return rows


def _partial_spearman(x, y, z):
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))

    def resid(a, b):
        A = np.c_[np.ones_like(b), b]
        return a - A @ np.linalg.lstsq(A, a, rcond=None)[0]

    ex, ey = resid(rx, rz), resid(ry, rz)
    r = np.corrcoef(ex, ey)[0, 1]
    n = len(x)
    t = r * np.sqrt((n - 3) / (1 - r ** 2))
    return r, 2 * stats.t.sf(abs(t), n - 3)


def _holm(ps):
    ps = np.array(ps)
    order, m, adj, run = np.argsort(ps), len(ps), np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def mmse_analysis(X, labels, groups, meta):
    mmse, age = np.asarray(meta["mmse"], float), np.asarray(meta["age"], float)
    names = feature_names()
    theta, alpha = X[:, _bandpower_cols(["theta"])].mean(1), X[:, _bandpower_cols(["alpha"])].mean(1)
    feats = {"global theta power": theta, "global alpha power": alpha,
             "theta/alpha ratio": theta / alpha,
             "alpha global clustering (graph)": X[:, names.index("alpha_clustering_global")]}
    rows = []
    for gname, mask in {"AD": labels == "AD", "FTD": labels == "FTD", "AD+FTD": np.isin(labels, ["AD", "FTD"])}.items():
        ok = mask & np.isfinite(mmse) & np.isfinite(age)
        for fname, f in feats.items():
            rho, _ = stats.spearmanr(f[ok], mmse[ok])
            rp, pp = _partial_spearman(f[ok], mmse[ok], age[ok])
            rows.append((gname, fname, int(ok.sum()), rho, rp, pp))
    adj = _holm([r[5] for r in rows])
    print(f"\n=== EEG vs MMSE within patients only ({len(rows)} pre-specified tests, Holm-corrected) ===")
    print(f"{'group':8s}{'EEG feature':34s}{'n':>4s}{'rho':>8s}{'rho|age':>9s}{'p':>8s}{'p (Holm)':>10s}")
    for r, a in zip(rows, adj):
        print(f"{r[0]:8s}{r[1]:34s}{r[2]:4d}{r[3]:8.2f}{r[4]:9.2f}{r[5]:8.3f}{a:10.3f}")
    print("rho|age = partial Spearman controlling for age. Look at Holm-corrected p, not raw p.")
    print("Only the patient groups are used; including controls would just reflect that controls score ~30.")
    print("Association only: it does not show EEG can predict future decline.")


def reflection_sweep(X, labels, groups):
    print("\n=== Reflection threshold sweep (margin = min |P(AD)-0.5| to count as confident) ===")
    print(f"{'margin':>7s}{'referred':>10s}{'acc (all flagged)':>19s}{'acc (confident)':>17s}{'coverage':>10s}")
    for margin in (0.0, 0.05, 0.10, 0.15):
        with contextlib.redirect_stdout(io.StringIO()):
            out = evaluate_pipeline(X, labels, groups, margin=margin)
        print(f"{margin:7.2f}{_nm(out['refer_rate']):10.2f}{_nm(out['diff_acc_all']):19.3f}"
              f"{_nm(out['diff_acc_conf']):17.3f}{_nm(out['coverage']):10.2f}")
    print("margin 0.00 = confidence rule off (only the specialist-agreement check). 'nan' = no confident cases.")


def run_followups(X, labels, groups, meta, n_perm):
    t = time.time()
    ablation(X, labels, groups)
    permutation_test(X, labels, groups, n_perm=n_perm)
    mmse_analysis(X, labels, groups, meta)
    reflection_sweep(X, labels, groups)
    print(f"\nFollow-up analyses took {time.time() - t:.0f} s")

def main():
    from sklearn.model_selection import train_test_split
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="synthetic data (pipeline test only)")
    ap.add_argument("--effect", type=float, default=0.35, help="demo only: 1.0 = easy, lower = harder")
    ap.add_argument("--bids", type=str, help="path to ds004504-style dataset")
    ap.add_argument("--margin", type=float, default=0.15, help="Reflection: min |P-0.5| to be confident")
    ap.add_argument("--perms", type=int, default=200, help="number of label shuffles for the permutation test")
    ap.add_argument("--skip-followups", action="store_true", help="skip permutation/ablation/MMSE/sweep analyses")
    a = ap.parse_args()
    subjects, labels, fs, meta = (load_bids_ds004504(a.bids) if a.bids and not a.demo
                            else make_synthetic(effect=a.effect))
    t0 = time.time()
    X, groups = build_matrix(subjects, fs)
    t_feat = time.time() - t0
    print("feature groups:", {g: len(c) for g, c in groups.items()})
    print(f"Feature extraction: {t_feat:.1f} s total, {t_feat / len(subjects):.2f} s per subject")

    t1 = time.time()
    evaluate_pipeline(X, labels, groups, margin=a.margin)
    print(f"Cross-validated evaluation (25 folds, all agents): {time.time() - t1:.1f} s")

    tr, te = train_test_split(np.arange(len(labels)), test_size=0.25, stratify=labels, random_state=1)
    pipe = MASPipeline(groups, margin=a.margin).fit(X[tr], labels[tr])
    for cls in ["CN", "AD", "FTD"]:
        i = next(j for j in te if labels[j] == cls)
        t2 = time.time()
        rep_ = pipe.run(X[i], None)
        show_report(f"Held-out subject, true label = {cls}", rep_)
        print(f"(inference time for this subject: {time.time() - t2:.2f} s)")

    if not a.skip_followups:
        run_followups(X, labels, groups, meta, a.perms)


if __name__ == "__main__":
    main()