#!/usr/bin/env python3
"""Verify cohort membership, patient isolation, bag coverage, and predictions."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def verify(root):
    reports = read_csv(root / "reports.csv")
    images = read_csv(root / "images.csv")
    splits = json.loads((root / "splits.json").read_text())
    inventory = {row["report"]: (row["patient"], row["grade"]) for row in reports}
    assert len(reports) == len(inventory)
    images_per_report = Counter(row["report"] for row in images)
    assert {row["report"]: int(row["images"]) for row in reports} == images_per_report
    patients = np.array([row["patient"] for row in reports])
    all_reports = set(range(len(reports)))
    outer_by_report = {}
    seen = set()
    for outer, split in enumerate(splits):
        test = set(split["test"])
        calibration = set(split["calibration"])
        assert not seen & test
        seen.update(test)
        outer_by_report.update({reports[i]["report"]: outer for i in test})
        for member in split["members"]:
            groups = (test, calibration, set(member["train"]), set(member["validation"]))
            assert sum(map(len, groups)) == len(all_reports)
            assert set.union(*groups) == all_reports
            patient_groups = [{patients[i] for i in group} for group in groups]
            assert sum(map(len, patient_groups)) == len(set.union(*patient_groups))
            assert all({reports[i]["grade"] for i in group} == set("12345") for group in groups)
    assert seen == all_reports

    predictions = read_csv(root / "predictions.csv")
    assert len(predictions) == len(inventory)
    assert {r["report"]: (r["patient"], r["grade"]) for r in predictions} == inventory
    assert all(int(r["outer"]) == outer_by_report[r["report"]] for r in predictions)
    probabilities = np.array([[float(r[f"p{g}"]) for g in range(1, 6)] for r in predictions])
    assert np.isfinite(probabilities).all() and (probabilities >= 0).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(probabilities.argmax(axis=1) + 1, [int(r["pred"]) for r in predictions])

    total_patches = 0
    for i, report in enumerate(reports):
        with np.load(root / "bags" / f"{i:05d}.npz") as bag:
            x, counts = bag["x"], bag["counts"]
            assert x.shape == (int(counts.sum()), 450)
            assert np.isfinite(x).all()
            assert len(counts) == images_per_report[report["report"]] and (counts > 0).all()
            assert len(x) <= 256
            total_patches += len(x)
    recorded = read_csv(root / "feature_provenance.csv")
    assert len(recorded) == len(images) and sum(int(row["patches"]) for row in recorded) == total_patches
    assert {row["key"] for row in images} == {row["image_key"] for row in recorded}
    print(f"Verified {len(images)} images, {len(reports)} reports and {total_patches} patches across {len(splits)} folds.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    verify(parser.parse_args().input_dir)
