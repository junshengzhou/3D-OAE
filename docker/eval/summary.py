"""Recompute every score from the saved predictions, compare with the paper, print the result.

usage: summary.py <out>      (reads <out>/{cls,svm,seg}/seed*/, writes <out>/summary.json)
Only NumPy and scikit-learn are used here, none of the authors' code.
"""
import glob
import json
import os
import sys
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVC

LIMITS = {"cls": (93.4, 0.5), "svm": (92.3, 0.5), "seg": (85.7, 0.3)}
CATEGORIES = [("Airplane", 4, 83.4), ("Bag", 2, 85.0), ("Cap", 2, 83.8), ("Car", 4, 79.3), ("Chair", 4, 80.1),
              ("Earphone", 3, 80.1), ("Guitar", 3, 91.9), ("Knife", 2, 87.2), ("Lamp", 4, 82.5), ("Laptop", 2, 95.3),
              ("Motorbike", 6, 76.0), ("Mug", 2, 95.1), ("Pistol", 3, 85.6), ("Rocket", 3, 63.5),
              ("Skateboard", 3, 80.5), ("Table", 3, 83.6)]
OFFSETS = np.cumsum([0] + [c[1] for c in CATEGORIES])


def runs(out, mode):
    return sorted(glob.glob(os.path.join(out, mode, "seed*", mode + ".npz")))


def seed_of(path):
    return os.path.basename(os.path.dirname(path))


def score_cls(path):
    data = np.load(path)
    labels = data["labels"]
    accuracy = [float(100 * np.mean(pass_logits.argmax(1) == labels)) for pass_logits in data["logits"]]
    row = {"shapes": len(labels), "plain": accuracy[0], "correct": int((data["logits"][0].argmax(1) == labels).sum()),
           "votes_1_to_9": accuracy[1:], "best_of_votes": max(accuracy[1:])}
    print("[demo] cls %s: %d shapes, plain %.2f, votes 1..9 %s, best %.2f" % (
        seed_of(path), len(labels), accuracy[0], " ".join("%.2f" % a for a in accuracy[1:]), max(accuracy[1:])))
    if "single" in data:
        # The training code of the authors votes 10 times: mean and spread over disjoint groups of 10.
        single = data["single"]
        groups = [single[i:i + 10].mean(0) for i in range(0, len(single) - 9, 10)]
        row["ten_votes"] = [float(100 * np.mean(g.argmax(1) == labels)) for g in groups]
        row["all_votes"] = float(100 * np.mean(single.mean(0).argmax(1) == labels))
        print("[demo] cls %s: groups of 10 votes %s, all %d votes %.2f" % (
            seed_of(path), " ".join("%.2f" % a for a in row["ten_votes"]), len(single), row["all_votes"]))
    return row, accuracy[0]


def fit_svm(data, random_state):
    model = LinearSVC(random_state=random_state).fit(data["train_x"], data["train_y"])
    return float(100 * np.mean(model.predict(data["test_x"]) == data["test_y"]))


def score_svm(path):
    data = dict(np.load(path))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        scores = [fit_svm(data, state) for state in range(3)]
    row = {"train": len(data["train_y"]), "test": len(data["test_y"]), "scores": scores}
    print("[demo] svm %s: fitted on %d, tested on %d shapes, accuracy %s" % (
        seed_of(path), row["train"], row["test"], " ".join("%.2f" % s for s in scores)))
    return row, float(np.mean(scores))


def shape_iou(pred, truth, parts, absent_counts_one):
    values = []
    for part in parts:
        in_truth, in_pred = truth == part, pred == part
        if in_truth.any() or (absent_counts_one and in_pred.any()):
            values.append(np.sum(in_truth & in_pred) / np.sum(in_truth | in_pred))
        elif absent_counts_one:
            values.append(1.0)
    return np.mean(values)


def score_seg(path):
    data = np.load(path)
    authors, standard = [], []
    for pred, truth, category in zip(data["pred"], data["truth"], data["category"]):
        parts = range(OFFSETS[category], OFFSETS[category + 1])
        if truth.min() < parts[0] or truth.max() > parts[-1]:
            raise RuntimeError("labels outside the category")
        authors.append(shape_iou(pred, truth, parts, False))
        standard.append(shape_iou(pred, truth, parts, True))
    category = data["category"]
    row = {"shapes": len(category)}
    for name, values in (("authors_definition", np.array(authors)), ("standard_definition", np.array(standard))):
        per_class = [float(100 * values[category == c].mean()) for c in range(16)]
        row[name] = {"instance_miou": float(100 * values.mean()), "class_miou": float(np.mean(per_class)),
                     "per_class": {c[0]: round(v, 2) for c, v in zip(CATEGORIES, per_class)}}
    lower = np.array([OFFSETS[c] for c in category])[:, None]
    upper = np.array([OFFSETS[c + 1] for c in category])[:, None]
    row["points_outside_category_percent"] = float(100 * np.mean((data["pred"] < lower) | (data["pred"] >= upper)))
    row["point_accuracy"] = float(100 * np.mean(data["pred"] == data["truth"]))
    print("[demo] seg %s: %d shapes, instance mIoU %.2f, class mIoU %.2f (authors' IoU); %.2f, %.2f (standard IoU)" % (
        seed_of(path), row["shapes"], row["authors_definition"]["instance_miou"],
        row["authors_definition"]["class_miou"], row["standard_definition"]["instance_miou"],
        row["standard_definition"]["class_miou"]))
    return row, row["authors_definition"]["instance_miou"]


def main():
    out = sys.argv[1]
    report, verdicts = {}, []
    for mode, score in (("cls", score_cls), ("svm", score_svm), ("seg", score_seg)):
        rows, values = {}, []
        for path in runs(out, mode):
            rows[seed_of(path)], value = score(path)
            values.append(value)
        paper, tolerance = LIMITS[mode]
        ok = bool(values) and bool(abs(np.mean(values) - paper) <= tolerance)
        verdicts.append(ok)
        report[mode] = {"paper": paper, "tolerance": tolerance, "mean": float(np.mean(values)) if values else None,
                        "min_max": [min(values), max(values)] if values else None, "pass": ok, "runs": rows}
        if values:
            print("[demo] %s: mean %.2f (min %.2f, max %.2f, %d runs), paper %.1f, limit +-%.1f: %s" % (
                mode, np.mean(values), min(values), max(values), len(values), paper, tolerance, "ok" if ok else "FAIL"))
        else:
            print("[demo] %s: not run" % mode)
    with open(os.path.join(out, "summary.json"), "w") as handle:
        json.dump(report, handle, indent=1)
    print("[demo] RESULT: " + ("PASS" if all(verdicts) else "FAIL"))
    return 0 if all(verdicts) else 1


if __name__ == "__main__":
    sys.exit(main())
