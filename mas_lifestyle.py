"""
Multi-Agent System for dementia PREVENTION from lifestyle + health factors
===========================================================================
Research question: Which modifiable lifestyle/health factors drive an older adult's
risk of cognitive impairment/dementia, and what prevention measures would help most?

Data: any tabular cohort with one row per person (e.g. HRS, ELSA, SHARE, NHATS, NACC).
Predictors come from a BASELINE wave, the outcome from a LATER wave, restricted to
people cognitively normal at baseline. (Otherwise reverse causation: early dementia
makes people inactive, depressed and socially withdrawn, so those factors look "causal".)

Flow (same shape as your Figure 1):
  1. BaselineAgent       age + sex only. The bar every lifestyle model must beat.
  2. Domain specialists  vascular/metabolic, behavioral, psychosocial, sensory,
                         reserve/injury (each + age/sex)  -> risk probability
  3. NonlinearAgent      gradient boosting; independent second opinion
  4. CoordinatorAgent    stacks the specialists into one calibrated risk
  5. ReflectionAgent     uncertain if linear vs nonlinear disagree OR too much missing data
        confident -> ReportAgent                 uncertain -> clinician review
  6. ReportAgent         risk, tier, domain votes, top modifiable drivers
  6b. AttributionAgent   one adjusted logistic model used for the what-if effects
  7. PreventionAgent     "what-if" counterfactuals ranked by predicted risk reduction,
                         mapped to Lancet-2024 prevention measures

IMPORTANT: counterfactuals are model-implied ASSOCIATIONS, not proven causal effects.
Treat them as a prioritisation aid, not a promise.

Run:  python mas_lifestyle.py --demo
      python mas_lifestyle.py --write-template mapping.json   (then edit it)
      python mas_lifestyle.py --csv mydata.csv --map mapping.json
"""
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

COVARIATES = ["age", "sex_female"]
DOMAINS = {
    "vascular_metabolic": ["hypertension", "diabetes", "bmi", "high_ldl"],
    "behavioral": ["physical_activity_min_wk", "smoking_current", "smoking_former",
                   "alcohol_units_wk", "sleep_hours"],
    "psychosocial": ["depression_score", "social_contact_days_wk"],
    "sensory": ["hearing_loss", "vision_loss"],
    "reserve_injury": ["education_years", "tbi"],
}
LIFESTYLE = [c for cols in DOMAINS.values() for c in cols]
ALL_FEATURES = COVARIATES + LIFESTYLE
DEPRESSION_CUTOFF = 3   # e.g. CES-D 8-item: >=3 = elevated symptoms. Change for your scale.

TARGETS = {
    "hypertension":        dict(label="Control blood pressure", applies=lambda d: d.hypertension == 1,
                                changes={"hypertension": 0.0}),
    "diabetes":            dict(label="Prevent/control diabetes", applies=lambda d: d.diabetes == 1,
                                changes={"diabetes": 0.0}),
    "obesity":             dict(label="Reduce weight (BMI>=30 -> 27.5)", applies=lambda d: d.bmi >= 30,
                                changes={"bmi": 27.5}),
    "high_ldl":            dict(label="Lower LDL cholesterol", applies=lambda d: d.high_ldl == 1,
                                changes={"high_ldl": 0.0}),
    "physical_inactivity": dict(label="Reach 150 min/week activity", applies=lambda d: d.physical_activity_min_wk < 150,
                                changes={"physical_activity_min_wk": 150.0}),
    "smoking":             dict(label="Quit smoking", applies=lambda d: d.smoking_current == 1,
                                changes={"smoking_current": 0.0, "smoking_former": 1.0}),
    "alcohol":             dict(label="Limit alcohol to <=14 units/week", applies=lambda d: d.alcohol_units_wk > 14,
                                changes={"alcohol_units_wk": 14.0}),
    "sleep":               dict(label="Fix short sleep (<6h -> 7h) [emerging evidence]", applies=lambda d: d.sleep_hours < 6,
                                changes={"sleep_hours": 7.0}),
    "depression":          dict(label="Treat depressive symptoms", applies=lambda d: d.depression_score >= DEPRESSION_CUTOFF,
                                changes={"depression_score": DEPRESSION_CUTOFF - 1.0}),
    "social_isolation":    dict(label="Increase social contact (>=3 days/week)", applies=lambda d: d.social_contact_days_wk < 3,
                                changes={"social_contact_days_wk": 3.0}),
    "hearing_loss":        dict(label="Correct hearing loss (hearing aids)", applies=lambda d: d.hearing_loss == 1,
                                changes={"hearing_loss": 0.0}),
    "vision_loss":         dict(label="Correct vision loss (e.g. cataract)", applies=lambda d: d.vision_loss == 1,
                                changes={"vision_loss": 0.0}),
}

# Lancet Commission 2024: 14 modifiable factors linked to ~45% of dementia worldwide
# (education, hearing loss, high LDL, depression, TBI, physical inactivity, diabetes,
# smoking, hypertension, obesity, alcohol, social isolation, air pollution, vision loss).
MEASURES = {
    "hypertension":        "Check BP regularly; treat to clinician-set targets (midlife control matters most).",
    "diabetes":            "Screen HbA1c; manage glucose with diet, activity and medication as prescribed.",
    "obesity":             "Gradual, sustainable weight reduction with clinician/dietitian support.",
    "high_ldl":            "Get a lipid panel; manage with diet and, if indicated, statin therapy.",
    "physical_inactivity": "Build toward >=150 min/week moderate aerobic activity plus strength work.",
    "smoking":             "Quit with support (counselling, NRT/prescription aids); benefit begins after quitting.",
    "alcohol":             "Reduce to low-risk levels; avoid heavy drinking.",
    "sleep":               "7-9 h target; screen for sleep apnea/insomnia (evidence emerging, not in the Lancet 14).",
    "depression":          "Seek evaluation and treatment (therapy and/or medication).",
    "social_isolation":    "Schedule regular social/group activities; address loneliness actively.",
    "hearing_loss":        "Audiology testing; fit and consistently use hearing aids if indicated.",
    "vision_loss":         "Regular eye exams; treat cataract and other correctable vision loss.",
}
GENERAL = [
    "Protect your head: helmets, seatbelts, fall-proofing the home (TBI is a risk factor you can still prevent).",
    "Keep learning and cognitively engaged (reading, languages, new skills): builds cognitive reserve.",
    "Reduce exposure to air pollution where possible (HEPA filtration, check AQI).",
    "Multidomain programmes (diet, exercise, cognitive training, vascular monitoring; e.g. the FINGER trial) "
    "improved cognition in at-risk older adults.",
]


def apply_target(X, key):
    t = TARGETS[key]
    m = t["applies"](X).fillna(False).astype(bool)
    X2 = X.copy()
    for col, val in t["changes"].items():
        X2.loc[m, col] = val
    return X2


def apply_all(X):
    for k in TARGETS:
        X = apply_target(X, k)
    return X

def add_derived(X):
    # sleep is U-shaped (too little AND too much); activity effects are log-shaped
    X = X.copy()
    X["sleep_dev"] = (X["sleep_hours"] - 7).abs()
    X["activity_log"] = np.log1p(X["physical_activity_min_wk"])
    return X


def _expand(cols):
    out = []
    for c in cols:
        if c == "physical_activity_min_wk":
            out.append("activity_log")
        elif c == "sleep_hours":
            out += ["sleep_hours", "sleep_dev"]
        else:
            out.append(c)
    return out


def specialist(cols, C=0.3):
    return Pipeline([("fe", FunctionTransformer(add_derived, validate=False)),
                     ("sel", ColumnTransformer([("s", "passthrough", _expand(cols))])),
                     ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                     ("sc", StandardScaler()),
                     ("lr", LogisticRegression(C=C, max_iter=3000))])


def build_coordinator():
    ests = [("demographic", specialist(COVARIATES))]
    ests += [(d, specialist(COVARIATES + cols)) for d, cols in DOMAINS.items()]
    return StackingClassifier(ests, final_estimator=LogisticRegression(C=1.0, max_iter=3000),
                              cv=5, stack_method="predict_proba")


def build_nonlinear():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                          l2_regularization=1.0, min_samples_leaf=40, random_state=0)


class MASPipeline:
    def __init__(self, margin=0.10, max_missing=0.30):
        self.margin, self.max_missing = margin, max_missing

    def fit(self, X, y):
        X = X[ALL_FEATURES]
        self.base = specialist(COVARIATES).fit(X, y)
        self.coord = build_coordinator().fit(X, y)
        # AttributionAgent: ONE adjusted, lightly-regularised logistic model. Used for what-if
        # effects because stacked members that all contain age blur small lifestyle effects.
        self.attr = specialist(ALL_FEATURES, C=1.0).fit(X, y)
        self.nonlin = build_nonlinear().fit(X, y)
        p_train = self.coord.predict_proba(X)[:, 1]
        self.q75, self.q90 = np.quantile(p_train, [0.75, 0.90])   # tier cut-points
        return self

    def score(self, X):
        X = X[ALL_FEATURES]
        p = self.coord.predict_proba(X)[:, 1]
        pn = self.nonlin.predict_proba(X)[:, 1]
        miss = X[LIFESTYLE].isna().mean(axis=1).values
        disagree = np.abs(p - pn) > self.margin
        return {"p": p, "p_nonlin": pn, "missing": miss, "disagree": disagree,
                "flagged": disagree | (miss > self.max_missing),
                "tier": np.where(p >= self.q90, 2, np.where(p >= self.q75, 1, 0))}

    def run(self, row, symptoms_reported=False):
        row = row[ALL_FEATURES]
        s = self.score(row)
        p, tier = float(s["p"][0]), ["low", "elevated", "high"][int(s["tier"][0])]
        reasons = []
        if s["disagree"][0]:
            reasons.append(f"linear and nonlinear models disagree ({p:.2f} vs {s['p_nonlin'][0]:.2f})")
        if s["missing"][0] > self.max_missing:
            reasons.append(f"{s['missing'][0]:.0%} of lifestyle inputs missing")
        votes = {n: float(e.predict_proba(row)[0, 1]) for n, e in self.coord.named_estimators_.items()}
        drivers = []
        pa = float(self.attr.predict_proba(row)[0, 1])
        for k, t in TARGETS.items():
            if bool(t["applies"](row).fillna(False).iloc[0]):
                p1 = float(self.attr.predict_proba(apply_target(row, k))[0, 1])
                drivers.append({"factor": k, "label": t["label"], "risk_reduction": pa - p1})
        drivers.sort(key=lambda d: -d["risk_reduction"])
        p_all = float(self.attr.predict_proba(apply_all(row))[0, 1])
        rep = {"risk": round(p, 3), "tier": tier, "domain_votes": {k: round(v, 3) for k, v in votes.items()},
               "route": "clinician_review" if reasons else "auto", "uncertainty_reasons": reasons,
               "drivers": drivers, "combined_reduction": pa - p_all}
        rep["plan"] = PreventionAgent().plan(rep, symptoms_reported)
        return rep


class PreventionAgent:
    def plan(self, rep, symptoms_reported=False):
        out = {"escalation": [], "priorities": [], "general": GENERAL}
        if rep["tier"] == "high" or rep["route"] == "clinician_review" or symptoms_reported:
            out["escalation"] = [
                "Discuss with a clinician: baseline cognitive screening (e.g. MoCA), review of vascular risk, "
                "hearing/vision, mood, sleep, and medications.",
                "This is a risk estimate from population data, not a diagnosis.",
            ]
        for d in rep["drivers"][:5]:
            rr = d["risk_reduction"] * 100
            eff = (f"model-implied risk drop ~{rr:.1f} percentage points" if rr >= 0.05
                   else "no clear effect in this model, but guideline-recommended")
            out["priorities"].append(f"{d['label']}: {eff}. {MEASURES[d['factor']]}")
        return out

def make_synthetic(n=6000, seed=0, prevalence=0.14):
    """Synthetic older-adult cohort with Lancet-style effects. PIPELINE TEST ONLY.
    Returns observed df (with missing values), outcome y, and truth(df) for validating
    the what-if effects against the known generating model."""
    rng = np.random.default_rng(seed)
    sig = lambda z: 1 / (1 + np.exp(-z))
    age = np.clip(rng.normal(69, 8, n), 50, 95)
    fem = rng.binomial(1, 0.56, n).astype(float)
    edu = np.clip(np.round(rng.normal(13, 3, n)), 0, 20)
    ez, az = (edu - 13) / 3, (age - 69)
    htn = rng.binomial(1, sig(-0.2 + 0.04 * az - 0.15 * ez)).astype(float)
    dm = rng.binomial(1, sig(-1.9 + 0.02 * az - 0.2 * ez)).astype(float)
    bmi = np.clip(rng.normal(28 + 0.5 * dm - 0.4 * ez, 5), 16, 50)
    ldl = rng.binomial(1, 0.28, n).astype(float)
    sc = rng.binomial(1, sig(-2.0 - 0.4 * ez - 0.03 * az)).astype(float)
    sf = (rng.binomial(1, sig(-0.4 + 0.03 * az)) * (1 - sc)).astype(float)
    alc = rng.gamma(1.0, 5.0, n) * (rng.random(n) < 0.6)
    act = np.clip(rng.lognormal(np.log(120) + 0.15 * ez - 0.015 * az, 0.9), 0, 900)
    slp = np.clip(rng.normal(7, 1.2, n), 3, 12)
    dep = np.clip(rng.poisson(np.clip(1.3 + 0.1 * az / 8 - 0.1 * ez, 0.2, None)), 0, 8).astype(float)
    soc = np.clip(np.round(rng.normal(3.5 - 0.02 * az + 0.2 * ez, 1.8)), 0, 7)
    hear = rng.binomial(1, sig(-2.3 + 0.07 * az)).astype(float)
    vis = rng.binomial(1, sig(-2.6 + 0.05 * az)).astype(float)
    tbi = rng.binomial(1, 0.10, n).astype(float)
    full = pd.DataFrame(dict(age=age, sex_female=fem, hypertension=htn, diabetes=dm, bmi=bmi, high_ldl=ldl,
                             physical_activity_min_wk=act, smoking_current=sc, smoking_former=sf,
                             alcohol_units_wk=alc, sleep_hours=slp, depression_score=dep,
                             social_contact_days_wk=soc, hearing_loss=hear, vision_loss=vis,
                             education_years=edu, tbi=tbi))
    frailty = rng.normal(0, 0.6, n)

    def logit(d, b0):
        return (b0 + 0.11 * (d.age - 70) + 0.1 * d.sex_female - 0.05 * (d.education_years - 13)
                + 0.25 * d.hypertension + 0.30 * d.diabetes + 0.03 * (d.bmi - 27) + 0.15 * d.high_ldl
                + 0.50 * d.smoking_current + 0.15 * d.smoking_former
                + 0.015 * np.maximum(d.alcohol_units_wk - 14, 0)
                - 0.0012 * np.minimum(d.physical_activity_min_wk, 300) + 0.12 * np.abs(d.sleep_hours - 7.5)
                + 0.12 * d.depression_score - 0.10 * d.social_contact_days_wk
                + 0.30 * d.hearing_loss + 0.20 * d.vision_loss + 0.30 * d.tbi + frailty)

    lo, hi = -10.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sig(logit(full, mid)).mean() < prevalence else (lo, mid)
    b0 = (lo + hi) / 2
    truth = lambda d: sig(logit(d, b0))
    y = rng.binomial(1, truth(full)).astype(int)

    obs = full.copy()
    for c in ["bmi", "physical_activity_min_wk", "depression_score", "social_contact_days_wk", "sleep_hours"]:
        obs.loc[rng.random(n) < 0.04, c] = np.nan
    for i in np.where(rng.random(n) < 0.04)[0]:                       # a few people with lots missing
        obs.loc[i, rng.choice(LIFESTYLE, 6, replace=False)] = np.nan
    return obs, y, full, truth


TEMPLATE = {
    "_help": "Map each standard name to the column in YOUR csv (or null if you don't have it). "
             "Binary factors must be 0/1. smoking_current / smoking_former must be 0/1 (derive them first). "
             "Use BASELINE-wave predictors and a LATER-wave outcome, one row per person, "
             "people cognitively normal at baseline only.",
    "columns": {c: None for c in ALL_FEATURES},
    "outcome": {"column": None, "positive_values": [1],
                "_help": "values meaning impairment/dementia at follow-up, e.g. Langa-Weir classes"},
}


def load_tabular(csv_path, mapping):
    raw = pd.read_csv(csv_path)
    X = pd.DataFrame(index=raw.index)
    for std in ALL_FEATURES:
        src = mapping["columns"].get(std)
        X[std] = pd.to_numeric(raw[src], errors="coerce") if src else np.nan
    if X["age"].isna().all():
        raise ValueError("'age' is required in the mapping.")
    oc = mapping["outcome"]
    keep = raw[oc["column"]].notna()
    y = raw.loc[keep, oc["column"]].isin(oc["positive_values"]).astype(int).values
    X = X.loc[keep].reset_index(drop=True)
    print("Loaded", len(X), "people; outcome rate", round(y.mean(), 3))
    print("Missing share by column:\n", X.isna().mean().round(2).to_string())
    return X, y

def cal_slope(y, p):
    z = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))).reshape(-1, 1)
    return float(LogisticRegression(C=1e6, max_iter=1000).fit(z, y).coef_[0, 0])


def auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan


def evaluate(X, y, margin, max_missing):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0)
    names = ["Baseline: age + sex only", "Flat logistic, all features",
             "Nonlinear agent (GBM)", "MAS coordinator (stacked)"]
    res = {n: {"auc": [], "brier": []} for n in names}
    n = len(y)
    pooled = {k: np.full(n, np.nan) for k in ["p", "flag", "tier"]}
    for k, (tr, te) in enumerate(cv.split(X, y)):
        pipe = MASPipeline(margin, max_missing).fit(X.iloc[tr], y[tr])
        flat = specialist(ALL_FEATURES).fit(X.iloc[tr][ALL_FEATURES], y[tr])
        Xte = X.iloc[te][ALL_FEATURES]
        s = pipe.score(Xte)
        preds = [pipe.base.predict_proba(Xte)[:, 1], flat.predict_proba(Xte)[:, 1], s["p_nonlin"], s["p"]]
        for nm, p in zip(names, preds):
            res[nm]["auc"].append(auc(y[te], p))
            res[nm]["brier"].append(brier_score_loss(y[te], p))
        if k < 5:                                   # first repeat = every person scored once, out-of-fold
            pooled["p"][te], pooled["flag"][te], pooled["tier"][te] = s["p"], s["flagged"], s["tier"]
    print(f"\n=== Out-of-fold performance (n={n}, outcome rate {y.mean():.3f}, 5-fold x 3 repeats) ===")
    base_auc = np.mean(res[names[0]]["auc"])
    for nm in names:
        a, b = np.array(res[nm]["auc"]), np.array(res[nm]["brier"])
        print(f"{nm:32s} AUC {a.mean():.3f} ±{a.std():.3f} | Brier {b.mean():.4f} ±{b.std():.4f}"
              f" | dAUC vs baseline {a.mean() - base_auc:+.3f}")
    print("If dAUC is small/within the ± spread, lifestyle features add little beyond age + sex.")

    p, flag, tier = pooled["p"], pooled["flag"].astype(bool), pooled["tier"]
    print(f"\n--- Calibration & reflection (pooled out-of-fold) ---")
    print(f"Calibration slope {cal_slope(y, p):.2f} (1.0 ideal; <1 = overconfident)")
    print(f"Reflection flagged {flag.mean():.1%} for clinician review; "
          f"AUC confident {auc(y[~flag], p[~flag]):.3f} vs flagged {auc(y[flag], p[flag]):.3f}")
    print("Observed outcome rate by predicted tier (should rise low < elevated < high):")
    for t, nm in enumerate(["low", "elevated", "high"]):
        m = tier == t
        print(f"   {nm:9s} n={m.sum():5d}  observed rate {y[m].mean():.3f}  mean predicted {p[m].mean():.3f}")
    print("Subgroup audit (AUC; look for gaps):")
    age, fem = X["age"].values, X["sex_female"].values
    groups = {"women": fem == 1, "men": fem == 0, "age <65": age < 65,
              "age 65-74": (age >= 65) & (age < 75), "age 75+": age >= 75}
    for g, m in groups.items():
        if m.sum() > 50:
            print(f"   {g:10s} n={m.sum():5d}  AUC {auc(y[m], p[m]):.3f}")


def population_effects(model, X, truth_fn=None, full=None):
    Xf = X[ALL_FEATURES]
    p0 = model.attr.predict_proba(Xf)[:, 1]
    rows = []
    for k, t in TARGETS.items():
        m = t["applies"](Xf).fillna(False).astype(bool).values
        d = p0 - model.attr.predict_proba(apply_target(Xf, k))[:, 1]
        true = None
        if truth_fn is not None:
            true = float((truth_fn(full) - truth_fn(apply_target(full, k))).mean())
        rows.append((k, m.mean(), d.mean(), true))
    p_all = model.attr.predict_proba(apply_all(Xf))[:, 1]
    print("\n=== Model-implied population effect of each prevention target ===")
    print("(average predicted risk reduction if everyone with the factor got the healthier value;")
    print(" ASSOCIATIONAL, not causal. Combined effects are not simply additive.)")
    hdr = f"{'target':22s}{'% affected':>11s}{'pop. risk drop (pp)':>21s}" + (f"{'TRUE (synthetic)':>18s}" if truth_fn else "")
    print(hdr)
    for k, share, d, true in sorted(rows, key=lambda r: -r[2]):
        line = f"{k:22s}{share:11.1%}{d*100:21.2f}" + (f"{true*100:18.2f}" if true is not None else "")
        print(line)
    print(f"{'ALL targets combined':22s}{'':11s}{(p0 - p_all).mean()*100:21.2f}")
    if truth_fn is not None:
        est = [r[2] for r in rows]
        tru = [r[3] for r in rows]
        rho = pd.Series(est).corr(pd.Series(tru), method="spearman")
        print(f"Rank agreement with truth (Spearman): {rho:.2f}")


def show_report(title, rep):
    print(f"\n--- {title} ---")
    print(f"Predicted risk {rep['risk']:.1%} (tier: {rep['tier']}) -> route: {rep['route'].upper()}")
    if rep["uncertainty_reasons"]:
        print("Uncertain because:", "; ".join(rep["uncertainty_reasons"]))
    print("Domain specialist risks:", rep["domain_votes"])
    print(f"If ALL listed targets were met: risk drops ~{rep['combined_reduction']*100:.1f} pp (model-implied)")
    for sec in ("escalation", "priorities"):
        for it in rep["plan"][sec]:
            print(f"  [{sec}] {it}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="synthetic data (pipeline test only)")
    ap.add_argument("--csv", type=str)
    ap.add_argument("--map", type=str, help="mapping JSON (see --write-template)")
    ap.add_argument("--write-template", type=str, help="write a mapping template JSON and exit")
    ap.add_argument("--margin", type=float, default=0.10, help="Reflection: max |linear - nonlinear| risk gap")
    ap.add_argument("--max-missing", type=float, default=0.30, help="Reflection: max share of missing lifestyle inputs")
    a = ap.parse_args()
    if a.write_template:
        json.dump(TEMPLATE, open(a.write_template, "w"), indent=2)
        print("Wrote", a.write_template, "- fill in your column names.")
        return
    truth_fn = full = None
    if a.csv and a.map and not a.demo:
        X, y = load_tabular(a.csv, json.load(open(a.map)))
    else:
        X, y, full, truth_fn = make_synthetic()
        print("DEMO: synthetic data, results are NOT scientific findings.")
    evaluate(X, y, a.margin, a.max_missing)

    pipe = MASPipeline(a.margin, a.max_missing).fit(X, y)
    population_effects(pipe, X, truth_fn, full)

    s = pipe.score(X)
    picks = {"highest-risk person": int(np.argmax(s["p"])),
             "a typical low-risk person": int(np.argsort(s["p"])[len(X) // 5]),
             "a flagged/uncertain person": int(np.argmax(s["flagged"])) if s["flagged"].any() else None}
    for title, i in picks.items():
        if i is not None:
            show_report(title + " (in-sample, illustrative)", pipe.run(X.iloc[[i]]))


if __name__ == "__main__":
    main()
