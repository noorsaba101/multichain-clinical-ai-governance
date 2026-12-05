"""Build visit features and train three classifiers on one patient split."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from .symptoms import ROOT, VOCABULARY, SymptomMatcher


CLASSES = ("influenza", "other_acute_respiratory_infection", "other_billed_condition")
ABSTAIN = "abstain"
KEYS = ["subject_id", "stay_id"]
MODEL_DIR = ROOT / "models/ed22_balanced"


def find_ed(root):
    for folder in (root, root / "ed", root / "mimic-iv-ed-2.2/ed"):
        if all((folder / f"{name}.csv.gz").is_file() for name in ("edstays", "triage", "diagnosis")):
            return folder
    raise ValueError("Cannot find edstays, triage, and diagnosis gzip tables under --ed-root.")


def load_visits(root):
    ed = find_ed(root)
    stays = pd.read_csv(ed / "edstays.csv.gz", usecols=KEYS)
    triage = pd.read_csv(ed / "triage.csv.gz", usecols=KEYS + ["chiefcomplaint"], keep_default_na=False)
    dx = pd.read_csv(ed / "diagnosis.csv.gz", usecols=KEYS + ["seq_num", "icd_code", "icd_version"],
                     dtype={"icd_code": str})
    triage = triage[triage.chiefcomplaint.str.strip().ne("")]
    first = dx[dx.seq_num.eq(1) & dx.icd_code.notna() & dx.icd_version.isin([9, 10])]
    visits = stays.merge(triage, on=KEYS, validate="one_to_one").merge(first, on=KEYS, validate="one_to_one")
    return visits.sort_values(KEYS, ignore_index=True), len(stays), stays.subject_id.nunique()


def compute_labels(visits):
    code = visits.icd_code.str.strip().str.upper().str[:3]
    v9, v10 = visits.icd_version.eq(9), visits.icd_version.eq(10)
    flu = (v10 & code.isin(["J09", "J10", "J11"])) | (v9 & code.isin(["487", "488"]))
    resp = ((v10 & (code.between("J00", "J06") | code.between("J12", "J18") | code.between("J20", "J22")))
            | (v9 & (code.between("460", "466") | code.between("480", "486"))))
    return np.select([flu, resp], list(CLASSES[:2]), default=CLASSES[2])


def visit_features(complaints, matcher):
    codes, unique = pd.factorize(complaints.str.casefold(), sort=False)
    xa = np.zeros((len(unique), len(matcher.ids)), dtype=np.uint8)
    for index, text in enumerate(unique):
        xa[index, matcher.active_indices(text)] = 1
    return xa[codes]


def group_split(labels, groups, seed):
    split = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train, test = next(split.split(labels, labels, groups))
    if set(groups[train]) & set(groups[test]):
        raise RuntimeError("Patient overlap between train and test")
    return train, test


def equal_class_sample(indices, labels, target, seed, *, oversample=False):
    """Sample within the supplied partition, retaining all rare visits when repeating them."""
    rng = np.random.default_rng(seed)
    result = []
    for label in CLASSES:
        available = indices[labels[indices] == label]
        if not len(available) or target < 1:
            raise ValueError("All classes need at least one eligible visit for sampling.")
        if len(available) < target:
            if not oversample:
                raise ValueError("Cannot fill an equal-count sample without replacement.")
            result.extend(available)
            result.extend(rng.choice(available, target - len(available), replace=True))
        else:
            result.extend(rng.choice(available, target, replace=False))
    return np.array(sorted(result), dtype=int)


def vote(predictions):
    counts = Counter(predictions)
    total = sum(counts.values())
    label, count = counts.most_common(1)[0]
    return label if count > total / 2 else ABSTAIN


def scores(y, prediction, equal_holdout):
    report = classification_report(y, prediction, labels=list(CLASSES), output_dict=True, zero_division=0)
    prediction = np.asarray(prediction)
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "equal_holdout_accuracy": float(accuracy_score(y[equal_holdout], prediction[equal_holdout])),
        "balanced_accuracy": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "prediction_coverage": float(np.mean(prediction != ABSTAIN)),
        "by_class": {label: report[label] for label in CLASSES},
        "confusion_matrix_labels": [*CLASSES, ABSTAIN],
        "confusion_matrix": confusion_matrix(y, prediction, labels=[*CLASSES, ABSTAIN]).tolist(),
    }


def support(labels, groups, indices):
    result = {}
    for label in CLASSES:
        relevant = indices[labels[indices] == label]
        result[label] = {"visits": len(relevant), "patients": int(len(np.unique(groups[relevant])))}
    return result


def write_csv(path, x, ids, groups, labels, split, eligible, train_repeats, equal_holdout):
    # Export sequential group IDs instead of source IDs. The feature file remains local.
    groups, _ = pd.factorize(groups, sort=False)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        for first in range(0, len(x), 10000):
            w = slice(first, first + 10000)
            frame = pd.DataFrame(x[w], columns=ids)
            for name, values in [("equal_holdout", equal_holdout), ("train_repeats", train_repeats),
                                 ("eligible_for_model", eligible), ("split", split),
                                 ("label", labels), ("patient_group", groups)]:
                frame.insert(0, name, values[w])
            frame.to_csv(handle, index=False, header=first == 0)


def train_models(ed_root, out, vocabulary, cap, seed, export_csv):
    visits, n_stays, n_patients = load_visits(ed_root)
    labels, groups = compute_labels(visits), visits.subject_id.to_numpy()
    matcher = SymptomMatcher(vocabulary)
    print(f"Linked {len(visits):,} visits. Encoding symptom features.", flush=True)
    x = visit_features(visits.chiefcomplaint, matcher)
    train, test = group_split(labels, groups, seed)
    covered_train = train[x[train].any(axis=1)]
    train_counts = sorted(np.count_nonzero(labels[covered_train] == label) for label in CLASSES)
    fit_per_class = min(train_counts[len(CLASSES) // 2], cap)
    fit = equal_class_sample(covered_train, labels, fit_per_class, seed, oversample=True)
    active = np.flatnonzero(x[fit].any(axis=0))
    covered_test = test[x[np.ix_(test, active)].any(axis=1)]
    summary = {name: support(labels, groups, ids) for name, ids in [
        ("all_linked", np.arange(len(labels))), ("train_fitted", fit), ("train_unique_visits", np.unique(fit)),
        ("test_all", test), ("test_covered", covered_test),
    ]}
    if min(summary[split][label]["patients"] for split in ("train_fitted", "test_covered")
           for label in CLASSES) < 10:
        raise ValueError("The split needs at least ten distinct patients per label on both sides.")
    print(f"Fitting on {len(fit):,} visits. Holdout with usable features: {len(covered_test):,}.", flush=True)
    y, y_test = labels[fit], labels[covered_test]
    test_per_class = min(np.count_nonzero(y_test == label) for label in CLASSES)
    equal_holdout = equal_class_sample(np.arange(len(y_test)), y_test, test_per_class, seed + 1)
    summary["test_equal_counts"] = support(labels, groups, covered_test[equal_holdout])
    x_train, x_test = x[np.ix_(fit, active)], x[np.ix_(covered_test, active)]
    models = {
        "random_forest": RandomForestClassifier(n_estimators=100, max_depth=13, min_samples_leaf=6,
                                                 n_jobs=4, random_state=seed),
        "svm": LinearSVC(C=.10, dual=False, random_state=seed),
        "gradient_boosting": HistGradientBoostingClassifier(max_iter=75, max_leaf_nodes=15,
            min_samples_leaf=25, l2_regularization=1., early_stopping=False, random_state=seed),
    }
    predictions = {}
    report = {}
    with threadpool_limits(limits=4):
        for name, model in models.items():
            print(f"Fitting {name}", flush=True)
            model.fit(x_train, y)
            predictions[name] = model.predict(x_test)
            report[name] = scores(y_test, predictions[name], equal_holdout)
    report["ensemble"] = scores(y_test, [vote(items) for items in zip(*predictions.values())], equal_holdout)
    majority = Counter(labels[covered_train]).most_common(1)[0][0]
    report["majority_baseline"] = scores(y_test, [majority] * len(y_test), equal_holdout)
    metrics = {
        "ed_visits": int(n_stays), "ed_patients": int(n_patients),
        "linked_visits": len(visits), "linked_patients": int(len(np.unique(groups))),
        "seed": seed, "training_cap_per_label": cap, "patient_overlap": 0,
        "resampled_training_visits_per_class": int(fit_per_class),
        "equal_holdout_visits_per_class": int(test_per_class), "equal_holdout_seed": seed + 1,
        "train_patients": int(len(np.unique(groups[train]))), "test_patients": int(len(np.unique(groups[test]))),
        "features_configured": len(matcher.ids), "features_active_in_fit": len(active),
        "split_support": summary, "test_symptom_coverage": len(covered_test) / len(test), "models": report,
    }
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": models, "feature_ids": matcher.ids, "active_indices": active,
                 "vocabulary_sha256": hashlib.sha256(Path(vocabulary).read_bytes()).hexdigest(),
                 "sklearn_version": sklearn.__version__}, out / "classifiers.joblib", compress=3)
    if export_csv:
        split = np.full(len(labels), "train", dtype="<U12")
        split[fit], split[test] = "train_fit", "test"
        eligible = np.zeros(len(labels), dtype=bool)
        eligible[covered_train], eligible[covered_test] = True, True
        equal_holdout_mask = np.zeros(len(labels), dtype=bool)
        equal_holdout_mask[covered_test[equal_holdout]] = True
        print("Writing the local compressed feature CSV.", flush=True)
        write_csv(out / "features.csv.gz", x, matcher.ids, groups, labels, split, eligible,
                  np.bincount(fit, minlength=len(labels)), equal_holdout_mask)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ed-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--vocabulary", type=Path, default=VOCABULARY)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--training-cap", type=int, default=12000, help="Ceiling for the balanced count per class")
    parser.add_argument("--skip-csv", action="store_true")
    args = parser.parse_args()
    if args.training_cap < 10:
        parser.error("--training-cap must be at least 10")
    result = train_models(args.ed_root, args.out_dir, args.vocabulary, args.training_cap, args.seed, not args.skip_csv)
    print(json.dumps({model: {k: v[k] for k in ("equal_holdout_accuracy", "balanced_accuracy", "macro_f1")}
                      for model, v in result["models"].items()}, indent=2))


if __name__ == "__main__":
    main()
