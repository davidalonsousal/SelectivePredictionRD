#!/usr/bin/env python3
"""Evaluate a disagreement cutoff chosen on calibration reports only."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

P1_CODE = Path(__file__).resolve().parents[1] / "p1"
if P1_CODE.is_dir():
    sys.path.insert(0, str(P1_CODE))

from cohort import load_reports, save_csv, save_json
from model import MIL, class_probs, predict

TARGET = .8


def calibration_scores(root, group, indices, fold, device):
    expected = []
    for member in range(5):
        state = torch.load(root / "models" / f"outer{fold}_member{member}.pt",
                           map_location="cpu", weights_only=True)
        net = MIL().to(device)
        net.load_state_dict(state["best"])
        z = predict(net, indices, root, device, state["batch"])
        temperature = float(group[0][f"model{member}_temp"])
        assert all(float(row[f"model{member}_temp"]) == temperature for row in group)
        thresholds = net.thresholds.cpu().numpy()
        assert thresholds.tolist() == json.loads(group[0][f"model{member}_thresholds"])
        p = class_probs(z / temperature, thresholds / temperature, np)
        expected.append(p @ np.arange(1, 6))
    return np.std(expected, axis=0)


def evaluate_cutoff(calibration, scores, loss):
    """Choose the first excluded rank, using a strict inequality at ties."""
    keep_target = math.ceil(TARGET * len(calibration))
    cutoff = float(np.partition(calibration, keep_target)[keep_target])
    retained = scores < cutoff
    kept = int(retained.sum())
    return {
        "threshold": cutoff, "calibration_reports": len(calibration),
        "calibration_retained": int((calibration < cutoff).sum()),
        "test_reports": len(scores), "test_retained": kept,
        "coverage": kept / len(scores),
        "mae": float(loss[retained].mean()) if kept else None,
        "absolute_error_sum": int(loss[retained].sum()),
        "random_mae_at_same_fold_coverage": float(loss.mean()),
    }, retained


def main(root, output, device):
    if output == root or root in output.parents:
        raise ValueError("Write this analysis separately from the frozen run")
    torch.set_num_threads(4)
    reports = load_reports(root)
    splits = json.loads((root / "splits.json").read_text())
    with (root / "predictions.csv").open(newline="", encoding="utf-8") as file:
        lookup = {row["report"]: row for row in csv.DictReader(file)}
    assert len(lookup) == len(reports)
    rows = []
    for fold, split in enumerate(splits):
        group = [lookup[reports[i]["report"]] for i in split["test"]]
        assert all(int(row["outer"]) == fold for row in group)
        assert not {reports[i]["patient"] for i in split["calibration"]} & {r["patient"] for r in group}
        cal = calibration_scores(root, group, split["calibration"], fold, device)
        scores = np.array([float(row["disagreement"]) for row in group])
        errors = np.array([abs(int(row["grade"]) - int(row["pred"])) for row in group])
        row, kept = evaluate_cutoff(cal, scores, errors)

        # A check against the original calibration ECDF encoded in the frozen
        # 50/50 score. No test label enters either retention decision.
        fits = np.sort([-float(reports[i]["fit_median"]) for i in split["calibration"]])
        fit_rank = np.searchsorted(fits, [-float(r["fit_median"]) for r in group], side="right") / len(fits)
        original_count = len(cal) * (2 * np.array([float(r["blend"]) for r in group]) - fit_rank)
        rounded = np.rint(original_count)
        np.testing.assert_allclose(original_count, rounded, rtol=0, atol=1e-8)
        np.testing.assert_array_equal(kept, rounded <= math.ceil(TARGET * len(cal)))
        rows.append({"fold": fold + 1, **row})
        print(f"Fold {fold + 1}: {row['test_retained']}/{row['test_reports']} retained", flush=True)
    total = sum(row["test_reports"] for row in rows)
    retained = sum(row["test_retained"] for row in rows)
    save_csv(output / "per_fold.csv", rows)
    save_json(output / "summary.json", {
        "target_calibration_coverage": TARGET, "test_reports": total, "test_retained": retained,
        "coverage": retained / total, "mae": sum(row["absolute_error_sum"] for row in rows) / retained,
        "matched_random_mae": sum(row["random_mae_at_same_fold_coverage"] * row["test_retained"]
                                  for row in rows) / retained, "folds": rows,
        "retention_verified_against_frozen_calibration_ranks": True,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    main(args.input_dir.resolve(), args.output_dir.resolve(), torch.device(args.device))
