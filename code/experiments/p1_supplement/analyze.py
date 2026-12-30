#!/usr/bin/env python3
"""Reproduce P1 y calcula los agregados post hoc de la revisión v8."""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import expit
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

ORIGINAL_CODE = Path(__file__).resolve().parents[1] / "p1"
if ORIGINAL_CODE.is_dir():
    sys.path.insert(0, str(ORIGINAL_CODE))

from cohort import save_csv, save_json
from evaluate import COVERAGES, evaluate, random_mae, selection

GRADES = np.arange(5)
WEIGHTS = ("100/0", "75/25", "50/50", "25/75", "0/100")
FILES = ("predictions.csv", "reports.csv", "splits.json", "risk_coverage.csv",
         "coverage_by_grade.csv", "contrasts.json")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def probabilities(z, thresholds):
    cumulative = expit(thresholds - z[:, None])
    return np.column_stack((cumulative[:, 0], np.diff(cumulative, axis=1), 1 - cumulative[:, -1]))


def member_probabilities(group):
    before, after = [], []
    for member in range(5):
        prefix = f"model{member}"
        thresholds = np.array(json.loads(group[0][f"{prefix}_thresholds"]), dtype=np.float32)
        temperature = float(group[0][f"{prefix}_temp"])
        z = np.array([float(row[f"{prefix}_logit"]) for row in group])
        assert all(float(row[f"{prefix}_temp"]) == temperature
                   and json.loads(row[f"{prefix}_thresholds"]) == thresholds.tolist() for row in group)
        assert np.isfinite(temperature) and temperature > 0
        before.append(probabilities(z, thresholds))
        after.append(probabilities(z / temperature, thresholds / temperature))
        saved = np.array([[float(row[f"{prefix}_p{g}"]) for g in range(1, 6)] for row in group])
        np.testing.assert_allclose(after[-1], saved, rtol=0, atol=1e-12)
    return np.mean(before, axis=0), np.mean(after, axis=0)


def reconstruct(rows, reports, splits, fold, scores):
    before = np.empty((len(rows), len(GRADES)))
    after = np.empty_like(before)
    combos = {weight: np.empty(len(rows)) for weight in ("75/25", "25/75")}
    for part, split in enumerate(splits):
        indices = np.flatnonzero(fold == part)
        group = [rows[i] for i in indices]
        assert {row["report"] for row in group} == {reports[i]["report"] for i in split["test"]}
        assert not {row["patient"] for row in group} & {reports[i]["patient"] for i in split["calibration"]}
        before[indices], after[indices] = member_probabilities(group)

        calibration = split["calibration"]
        fit_sorted = np.sort([-float(reports[i]["fit_median"]) for i in calibration])
        count_fit = np.searchsorted(fit_sorted, scores["FIT"][indices], side="right")
        u_fit = count_fit / len(fit_sorted)
        blend = scores["combinada"][indices]
        count_d = len(calibration) * (2 * blend - u_fit)
        recovered = np.rint(count_d).astype(int)
        np.testing.assert_allclose(count_d, recovered, rtol=0, atol=1e-8)
        u_d = recovered / len(calibration)
        assert np.all((0 <= recovered) & (recovered <= len(calibration)))
        assert np.all(np.diff(recovered[np.argsort(scores["desacuerdo"][indices])]) >= 0)
        np.testing.assert_array_equal((u_d + u_fit) / 2, blend)
        # Los denominadores coinciden en esta cohorte. Los numeradores
        # conservan los empates exactos de las dos nuevas mezclas.
        combos["75/25"][indices] = 3 * recovered + count_fit
        combos["25/75"][indices] = recovered + 3 * count_fit
    for p in (before, after):
        assert np.isfinite(p).all() and (p >= 0).all()
        np.testing.assert_allclose(p.sum(axis=1), 1, rtol=0, atol=1e-12)
    return before, after, combos


def calibration_summary(p, y):
    pred = p.argmax(axis=1)
    confidence = p[np.arange(len(y)), pred]
    correct = pred == y
    cells = np.minimum((confidence * 10).astype(int), 9)
    bins = []
    for cell in range(10):
        selected = cells == cell
        count = int(selected.sum())
        bins.append({
            "lower": cell / 10, "upper": (cell + 1) / 10, "reports": count,
            "confidence": float(confidence[selected].mean()) if count else None,
            "accuracy": float(correct[selected].mean()) if count else None,
        })
    return {
        "ece": sum(b["reports"] * abs(b["accuracy"] - b["confidence"]) for b in bins if b["reports"]) / len(y),
        "brier": float(np.square(p - np.eye(len(GRADES))[y]).sum(axis=1).mean()),
        "nll": float(-np.log(p[np.arange(len(y)), y].clip(1e-12)).mean()),
        "accuracy": float(correct.mean()),
        "bins": bins,
    }


def classification(y, pred, indices, eligible):
    reference, predicted = y[indices], pred[indices]
    errors = abs(predicted - reference)
    matrix = confusion_matrix(reference, predicted, labels=GRADES)
    grade_totals = matrix.sum(axis=1)
    eligible_totals = np.bincount(y[eligible], minlength=len(GRADES))
    rates = np.divide(matrix, grade_totals[:, None],
                      out=np.zeros_like(matrix, dtype=float), where=grade_totals[:, None] > 0)
    tp, fn = int(matrix[2:, 2:].sum()), int(matrix[2:, :2].sum())
    tn, fp = int(matrix[:2, :2].sum()), int(matrix[:2, 2:].sum())
    return {
        "retained": len(indices),
        "abstained": len(eligible) - len(indices),
        "mae": float(errors.mean()),
        "qwk": float(cohen_kappa_score(reference, predicted, labels=GRADES, weights="quadratic")),
        "f1_macro": float(f1_score(reference, predicted, labels=GRADES, average="macro", zero_division=0)),
        "accuracy": float((reference == predicted).mean()),
        "reference_counts": grade_totals.tolist(),
        "abstained_by_reference": (eligible_totals - grade_totals).tolist(),
        "predicted_counts": matrix.sum(axis=0).tolist(),
        "mae_by_reference": [float(errors[reference == g].mean()) if grade_totals[g] else None for g in GRADES],
        "matrix": matrix.tolist(),
        "matrix_row_proportions": [row.tolist() if count else [None] * len(GRADES)
                                   for row, count in zip(rates, grade_totals, strict=True)],
        "g3_threshold": {"tp": tp, "fn": fn, "tn": tn, "fp": fp,
                         "sensitivity": tp / (tp + fn) if tp + fn else None,
                         "specificity": tn / (tn + fp) if tn + fp else None},
    }


def verify_original(input_dir, output_dir):
    # La ejecución original escribe en su directorio de trabajo. Se repite en
    # un temporal que solo enlaza la entrada y se elimina al terminar.
    with TemporaryDirectory(prefix="replay_", dir=output_dir) as work:
        work = Path(work)
        (work / "predictions.csv").symlink_to(input_dir / "predictions.csv")
        evaluate(work)
        for name in ("risk_coverage.csv", "coverage_by_grade.csv", "contrasts.json"):
            assert (work / name).read_bytes() == (input_dir / name).read_bytes(), name


def run(input_dir, output_dir):
    if output_dir == input_dir or input_dir in output_dir.parents:
        raise ValueError("El análisis adicional requiere una salida separada de la ejecución congelada")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = sorted(read_csv(input_dir / "predictions.csv"), key=lambda row: row["report"])
    reports = read_csv(input_dir / "reports.csv")
    splits = json.loads((input_dir / "splits.json").read_text())
    inputs = {name: hashlib.sha256((input_dir / name).read_bytes()).hexdigest() for name in FILES}
    pred_reference = {r["report"]: (r["grade"], r["patient"], r["fit_median"]) for r in rows}
    reference = {r["report"]: (r["grade"], r["patient"], r["fit_median"]) for r in reports}
    assert len(pred_reference) == len(reference) == len(rows) == len(reports) and pred_reference == reference
    y = np.array([int(row["grade"]) - 1 for row in rows])
    pred = np.array([int(row["pred"]) - 1 for row in rows])
    fold = np.array([int(row["outer"]) for row in rows])
    assert np.array_equal(np.unique(fold), np.arange(len(splits)))
    assert len({(row["patient"], row["outer"]) for row in rows}) == len({row["patient"] for row in rows})
    loss = abs(pred - y)
    indices = np.arange(len(rows))
    fields = {"desacuerdo": "disagreement", "confianza": "confidence_uncertainty",
              "entropia": "entropy", "FIT": "fit_median", "combinada": "blend"}
    scores = {name: np.array([float(row[field]) for row in rows]) for name, field in fields.items()}
    scores["FIT"] *= -1
    assert all(np.isfinite(s).all() for s in scores.values())
    before, after, combos = reconstruct(rows, reports, splits, fold, scores)
    saved = np.array([[float(row[f"p{g}"]) for g in range(1, 6)] for row in rows])
    np.testing.assert_allclose(after, saved, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(saved.argmax(axis=1), pred)
    all_rules = {name: selection(indices, fold, .8, score) for name, score in scores.items()}
    class_metrics = {"completa": classification(y, pred, indices, indices)}
    class_metrics.update({name: classification(y, pred, kept, indices) for name, kept in all_rules.items()})
    class_metrics["constante_g1"] = classification(y, np.zeros_like(y), indices, indices)
    combos.update({"100/0": scores["desacuerdo"], "50/50": scores["combinada"], "0/100": scores["FIT"]})
    weight_grid = {}
    for weight in WEIGHTS:
        kept = selection(indices, fold, .8, combos[weight])
        weight_grid[weight] = classification(y, pred, kept, indices)
    for weight, key in (("100/0", "desacuerdo"), ("50/50", "combinada"), ("0/100", "FIT")):
        assert weight_grid[weight] == class_metrics[key]

    original = {(row["rule"], float(row["target_coverage"])): row
                for row in read_csv(input_dir / "risk_coverage.csv") if row["cohort"] == "completa"}
    by_grade = {(r["rule"], r["status"], int(r["grade"])): int(r["reports"])
                for r in read_csv(input_dir / "coverage_by_grade.csv")
                if r["cohort"] == "completa" and float(r["target_coverage"]) == .8}
    for name in scores:
        for status, field in (("retained", "reference_counts"), ("abstained", "abstained_by_reference")):
            assert class_metrics[name][field] == [by_grade[name, status, g] for g in range(1, 6)]
    curves = []
    for step in range(1, 101):
        coverage = step / 100
        baseline = random_mae(loss, indices, fold, coverage)
        for name, score in scores.items():
            kept = selection(indices, fold, coverage, score)
            mae = float(loss[kept].mean())
            if coverage in COVERAGES:
                old = original[name, coverage]
                assert len(kept) == int(old["retained_reports"])
                assert math.isclose(mae, float(old["mae"]), abs_tol=1e-12)
                assert math.isclose(baseline, float(old["random_mae_expected"]), abs_tol=1e-12)
            curves.append({"rule": name, "target_coverage": coverage, "coverage": len(kept) / len(rows),
                           "retained": len(kept), "mae": mae, "random_mae_expected": baseline})
    aurc = {name: sum(row["mae"] for row in curves if row["rule"] == name) / 100 for name in scores}
    aurc["azar"] = sum(row["random_mae_expected"] for row in curves if row["rule"] == "desacuerdo") / 100
    after_summary = calibration_summary(saved, y)
    for key in ("ece", "brier"):
        assert math.isclose(after_summary[key], float(original["desacuerdo", 1.][key]), abs_tol=1e-12)
    verify_original(input_dir, output_dir)
    assert inputs == {name: hashlib.sha256((input_dir / name).read_bytes()).hexdigest() for name in FILES}
    save_csv(output_dir / "risk_coverage_1pct.csv", curves)
    save_json(output_dir / "aggregates.json", {
        "reports": len(rows), "folds": len(splits), "target_coverage": .8,
        "calibration": {"before": calibration_summary(before, y), "after": after_summary,
                        "changed_predicted_grade": int((before.argmax(axis=1) != pred).sum())},
        "classification": class_metrics, "weights_disagreement_fit": weight_grid, "aurc_grid_1pct": aurc,
        "verification": {"original_outputs_reproduced_byte_for_byte": True, "input_sha256": inputs},
    })
    print(f"Auditoría completada para {len(rows)} informes. Agregados en {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.input_dir.resolve(), args.output_dir.resolve())
