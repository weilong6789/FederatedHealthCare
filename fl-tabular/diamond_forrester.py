"""Diamond-Forrester baseline: a fixed clinical table, no training at all.

    python diamond_forrester.py --data ~/FLamby/flamby/datasets/fed_heart_disease/dataset_creation_scripts/heart_disease_dataset
    # writes results/diamond_forrester.md

Diamond & Forrester (NEJM 1979) give the probability of coronary artery
disease from age decade, sex and chest pain type. The UCI heart disease
features include all three (columns age, sex, cp), so the table can be
scored on FLamby's test patients directly. Nothing is learned, so there is
nothing to federate: it is the "hard-coded rule" reference point.

Also reported: a logistic regression on the same three inputs (age, sex,
cp one-hot), fit on all training patients, to separate "the table's numbers
don't fit this population" from "three features aren't enough".

Reads the raw UCI files and redoes FLamby's split (drop columns 10-12, drop
rows with missing values, 66/34 split per hospital, random_state 43,
stratified), so test patient k at hospital c is the same patient as in
results/predictions.csv. Only needs pandas and scikit-learn.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

R = Path("results")
CENTERS = ["cleveland", "hungarian", "switzerland", "va"]
HOSP = ["Cleveland", "Hungary", "Switzerland", "Long Beach VA"]
CP = {1: "typical angina", 2: "atypical angina", 3: "non-anginal pain", 4: "asymptomatic"}

# Diamond & Forrester 1979, probability of CAD (%), (men, women).
# Rows: age 30-39, 40-49, 50-59, 60-69. Ages outside 30-69 use the nearest row.
DF_TABLE = {
    1: [(69.7, 25.8), (87.3, 55.2), (92.0, 79.4), (94.3, 90.6)],  # typical angina
    2: [(21.8, 4.2), (46.1, 13.3), (58.9, 32.4), (67.1, 54.4)],   # atypical angina
    3: [(5.2, 0.8), (14.1, 2.8), (21.5, 8.4), (28.1, 18.6)],      # non-anginal pain
    4: [(1.9, 0.3), (5.5, 1.0), (9.7, 3.2), (12.3, 7.5)],         # asymptomatic
}


def diamond_forrester(age, sex, cp):
    row = int(np.clip((age - 30) // 10, 0, 3))
    men, women = DF_TABLE[int(cp)][row]
    return (men if sex == 1 else women) / 100


def load(data_dir):
    """Per-hospital train and test frames with raw age, sex, cp and the label,
    in the same patient order as FLamby's FedHeartDisease."""
    out = {}
    for c, name in enumerate(CENTERS):
        df = pd.read_csv(Path(data_dir) / f"processed.{name}.data", header=None)
        df = df.replace("?", np.nan).drop([10, 11, 12], axis=1).dropna(axis=0)
        df = df.apply(pd.to_numeric).reset_index(drop=True)
        y = (df[13] != 0).astype(int)
        strat = y if y.nunique() > 1 and (y.value_counts() > 2).all() else None
        _, test_idx = train_test_split(np.arange(len(df)), test_size=1 - 0.66, train_size=0.66,
                                       random_state=43, shuffle=True, stratify=strat)
        is_test = np.isin(np.arange(len(df)), test_idx)
        f = pd.DataFrame({"client": c, "age": df[0], "sex": df[1], "cp": df[2].astype(int), "label": y})
        out[c] = (f[~is_test].reset_index(drop=True), f[is_test].reset_index(drop=True))
    return out


def scores(y, p):
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= 0.5).astype(int)
    return {"accuracy": (pred == y).mean(),
            "balanced_accuracy": balanced_accuracy_score(y, pred) if len(set(y)) == 2 else np.nan,
            "auc": roc_auc_score(y, p) if len(set(y)) == 2 else np.nan}


def design(f):
    return np.column_stack([f.age, f.sex] + [(f.cp == k).astype(float) for k in (2, 3, 4)])


def scaling_check(data_dir):
    """sklearn logistic regression (fit to convergence) on all training patients,
    with FLamby's per-hospital z-scoring vs one global scaling."""
    from sklearn.preprocessing import StandardScaler
    fr = []
    for c, name in enumerate(CENTERS):
        df = pd.read_csv(Path(data_dir) / f"processed.{name}.data", header=None)
        df = df.replace("?", np.nan).drop([10, 11, 12], axis=1).dropna(axis=0)
        df = df.apply(pd.to_numeric).reset_index(drop=True)
        y = (df[13] != 0).astype(int)
        strat = y if y.nunique() > 1 and (y.value_counts() > 2).all() else None
        _, te = train_test_split(np.arange(len(df)), test_size=1 - 0.66, train_size=0.66,
                                 random_state=43, shuffle=True, stratify=strat)
        df["test"], df["c"], df["y"] = np.isin(np.arange(len(df)), te), c, y
        fr.append(df)
    a = pd.concat(fr, ignore_index=True)
    X = pd.get_dummies(a[list(range(10))], columns=[2, 6], drop_first=True).astype(float)
    X.columns = X.columns.astype(str)
    per_site = X.copy()
    for c in range(4):
        m, tr = a.c == c, (a.c == c) & ~a.test
        per_site[m] = (X[m] - X[tr].mean()) / (X[tr].std(ddof=0) + 1e-9)
    glob = pd.DataFrame(StandardScaler().fit(X[~a.test]).transform(X), columns=X.columns)
    three = ["0", "1", "2_2.0", "2_3.0", "2_4.0"]  # age, sex, cp one-hot
    tr = ~a.test.to_numpy()
    md = ["\n## Scaling check (sklearn logistic regression, all training patients)\n",
          "FLamby z-scores each hospital with its own training mean and std. "
          "That removes site-level differences in age and cholesterol, which track each "
          "site's disease rate (Switzerland's cholesterol is recorded as 0 for every patient, "
          "and its patients are 98% sick).\n",
          "| features | scaling | accuracy | AUC |", "|---|---|---|---|"]
    for feats, fname in [(list(X.columns), "13 features"), (three, "age, sex, cp")]:
        for XX, sname in [(per_site, "per hospital (FLamby)"), (glob, "global")]:
            p = LogisticRegression(max_iter=5000).fit(XX[feats].values[tr], a.y[tr]) \
                .predict_proba(XX[feats].values[~tr])[:, 1]
            yt = a.y[~tr]
            md.append(f"| {fname} | {sname} | {((p >= .5) == yt).mean():.3f} | {roc_auc_score(yt, p):.3f} |")
    md.append("\nMean age / cholesterol / disease rate by hospital: " + "; ".join(
        f"{HOSP[c]} {g[0].mean():.0f} / {g[4].mean():.0f} / {g.y.mean():.2f}" for c, g in a.groupby("c")) + ".")

    # which features carry the signal: each one alone, and the full model without it
    names = {0: "age", 1: "sex", 2: "chest pain type", 3: "resting blood pressure",
             4: "cholesterol", 5: "fasting blood sugar > 120", 6: "resting ECG",
             7: "max heart rate", 8: "exercise-induced angina", 9: "ST depression on exercise"}
    groups = {}
    for col in X.columns:
        groups.setdefault(names[int(col.split("_")[0])], []).append(col)

    def auc(XX, cols):
        p = LogisticRegression(max_iter=5000).fit(XX[cols].values[tr], a.y[tr]) \
            .predict_proba(XX[cols].values[~tr])[:, 1]
        return roc_auc_score(a.y[~tr], p)

    res = {}
    for XX, sname in [(per_site, "per"), (glob, "glob")]:
        full = auc(XX, list(X.columns))
        for g, cols in groups.items():
            rest = [c for c in X.columns if c not in cols]
            res.setdefault(g, {})[sname] = (auc(XX, cols), full - auc(XX, rest))
    md += ["\n## Which features carry the signal (sklearn logistic regression, test AUC)\n",
           "\"Alone\" is a model on that feature only. \"Lost when removed\" is the full 13-feature "
           "model's AUC minus the AUC without that feature. With 254 test patients, differences "
           "of about 0.02 are within noise.\n",
           "| feature | alone, per-hospital scaling | alone, global scaling | "
           "lost when removed, per-hospital | lost when removed, global |",
           "|---|---|---|---|---|"]
    for g in sorted(res, key=lambda g: -res[g]["per"][0]):
        r = res[g]
        md.append(f"| {g} | {r['per'][0]:.3f} | {r['glob'][0]:.3f} | "
                  f"{r['per'][1]:+.3f} | {r['glob'][1]:+.3f} |")
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with processed.<center>.data")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()

    data = load(args.data)
    train = pd.concat([data[c][0] for c in range(4)], ignore_index=True)
    test = pd.concat([data[c][1] for c in range(4)], ignore_index=True)
    test["patient"] = test.groupby("client").cumcount()
    test["df"] = [diamond_forrester(a, s, c) for a, s, c in zip(test.age, test.sex, test.cp)]
    lr = LogisticRegression(max_iter=1000).fit(design(train), train.label)
    test["refit"] = lr.predict_proba(design(test))[:, 1]

    # learned models: per-patient probabilities from results/predictions.csv
    pr = pd.read_csv(R / "predictions.csv")
    chk = pr[(pr.method == "pooled") & (pr.seed == 0)].merge(test, on=["client", "patient"])
    assert len(chk) == len(test) and (chk.label_x == chk.label_y).all(), \
        "test patients don't line up with predictions.csv"
    learned = {m: {s: g.sort_values(["client", "patient"]).prob.to_numpy()
                   for s, g in pr[pr.method == m].groupby("seed")}
               for m in ["local", "pooled", "fedavg"]}
    test = test.sort_values(["client", "patient"]).reset_index(drop=True)

    rows = {"Diamond-Forrester (fixed table)": lambda idx: [test.df.to_numpy()[idx]],
            "age+sex+cp logistic (all training patients, unscaled)": lambda idx: [test.refit.to_numpy()[idx]]}
    for m in ["local", "pooled", "fedavg"]:
        rows[f"{m} (13 features, mean of 5 seeds)"] = (lambda m: lambda idx: [p[idx] for p in learned[m].values()])(m)

    def score_row(fn, idx):
        y = test.label.to_numpy()[idx]
        s = [scores(y, p) for p in fn(idx)]
        return {k: np.nanmean([d[k] for d in s]) for k in s[0]}

    md = ["# Diamond-Forrester baseline on Fed-Heart-Disease\n",
          "Generated by `diamond_forrester.py`. Same 254 test patients as every other result. "
          "Threshold 0.5 for accuracy and balanced accuracy.\n"]
    md.append("## All 254 test patients\n")
    md.append("| method | accuracy | balanced accuracy | AUC |\n|---|---|---|---|")
    all_idx = np.arange(len(test))
    for name, fn in rows.items():
        s = score_row(fn, all_idx)
        md.append(f"| {name} | {s['accuracy']:.3f} | {s['balanced_accuracy']:.3f} | {s['auc']:.3f} |")

    md.append(f"\nPaired bootstrap over test patients ({args.boot} resamples, 95% interval). "
              "An interval that includes 0 means no clear difference.\n")
    md.append("| comparison | accuracy | balanced accuracy | AUC |\n|---|---|---|---|")
    pooled = rows["pooled (13 features, mean of 5 seeds)"]
    for label, a_fn, b_fn in [
            ("pooled minus Diamond-Forrester", pooled, rows["Diamond-Forrester (fixed table)"]),
            ("age+sex+cp logistic minus pooled",
             rows["age+sex+cp logistic (all training patients, unscaled)"], pooled)]:
        rng = np.random.default_rng(0)
        keys = ["accuracy", "balanced_accuracy", "auc"]
        point = {k: score_row(a_fn, all_idx)[k] - score_row(b_fn, all_idx)[k] for k in keys}
        diffs = {k: [] for k in keys}
        for _ in range(args.boot):
            idx = rng.integers(0, len(test), len(test))
            a, b = score_row(a_fn, idx), score_row(b_fn, idx)
            for k in keys:
                diffs[k].append(a[k] - b[k])
        cells = []
        for k in keys:
            lo, hi = np.nanpercentile(diffs[k], [2.5, 97.5])
            cells.append(f"{point[k]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        md.append(f"| {label} | " + " | ".join(cells) + " |")

    md.append("\n## Per hospital (accuracy / balanced accuracy / AUC)\n")
    md.append("| method | " + " | ".join(HOSP) + " |\n|---|" + "---|" * 4)
    for name, fn in rows.items():
        cells = []
        for c in range(4):
            s = score_row(fn, np.where(test.client == c)[0])
            cells.append(" / ".join("n/a" if np.isnan(s[k]) else f"{s[k]:.2f}"
                                    for k in ["accuracy", "balanced_accuracy", "auc"]))
        md.append(f"| {name} | " + " | ".join(cells) + " |")

    md.append("\n## Disease rate by chest pain type (all 740 patients)\n")
    md.append("Diamond-Forrester ranks the types typical > atypical > non-anginal > asymptomatic. "
              "In this dataset the order is different.\n")
    allp = pd.concat([train, test[train.columns]], ignore_index=True)
    md.append("| chest pain type | patients | share with disease | mean Diamond-Forrester probability |")
    md.append("|---|---|---|---|")
    allp["df"] = [diamond_forrester(a, s, c) for a, s, c in zip(allp.age, allp.sex, allp.cp)]
    for k, g in allp.groupby("cp"):
        md.append(f"| {CP[k]} | {len(g)} | {g.label.mean():.2f} | {g.df.mean():.2f} |")

    # always-wrong patients from the 2440-step K sweep (pooled), if available
    bs = R / "budget_sweep_predictions.csv"
    if bs.exists():
        b = pd.read_csv(bs)
        b = b[(b.budget == b.budget.max()) & (b.method == "pooled")]
        b["wrong"] = (b.prob >= 0.5).astype(int) != b.label
        aw = b.groupby("patient").wrong.all()
        aw = aw[aw].index.to_numpy()  # patient index over all 254, hospital order
        dfw = ((test.df >= 0.5).astype(int) != test.label).to_numpy()
        md.append(f"\n## Pooled's always-wrong patients\n")
        md.append(f"Of the {len(aw)} patients pooled misclassifies in every seed (2440-step budget), "
                  f"Diamond-Forrester gets {int((~dfw[aw]).sum())} right. "
                  f"By true label: {int((test.label.to_numpy()[aw] == 1).sum())} sick, "
                  f"{int((test.label.to_numpy()[aw] == 0).sum())} healthy. "
                  "Chest pain type among them: "
                  + ", ".join(f"{CP[k]} {v}" for k, v in
                              pd.Series(test.cp.to_numpy()[aw]).value_counts().sort_index().items()) + ".")

    md += scaling_check(args.data)
    (R / "diamond_forrester.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
