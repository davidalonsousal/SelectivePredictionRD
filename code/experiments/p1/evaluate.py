"""Evaluación de predicción selectiva sobre las salidas externas de P1."""
import csv
import warnings

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score

from cohort import SEED, save_csv, save_json

COVERAGES = (1., .9, .8, .7)


def metrics(y, pred, p, idx):
    a, b, q = y[idx], pred[idx], p[idx]
    loss = np.abs(a - b)
    confidence = q[np.arange(len(b)), b]
    ece = 0.
    for cell in range(10):
        selected = np.minimum((confidence * 10).astype(int), 9) == cell
        if selected.any():
            ece += selected.mean() * abs((a[selected] == b[selected]).mean() - confidence[selected].mean())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        qwk = cohen_kappa_score(a, b, labels=list(range(5)), weights="quadratic")
    return {"mae": float(loss.mean()), "qwk": float(qwk) if np.isfinite(qwk) else None,
            "f1_weighted": float(f1_score(a, b, average="weighted", zero_division=0)),
            "accuracy": float((loss == 0).mean()), "error_two_or_more": float((loss >= 2).mean()),
            "brier": float(np.square(q - np.eye(5)[a]).sum(axis=1).mean()), "ece": float(ece)}


def selection(indices, fold, coverage, scores):
    kept = []
    for part in np.unique(fold[indices]):
        group = indices[fold[indices] == part]
        # Los índices ya están ordenados por identificador estable de informe.
        n = max(1, int(np.ceil(coverage * len(group))))
        order = np.lexsort((group, scores[group]))
        kept.extend(group[order[:n]])
    return np.array(kept, dtype=int)


def random_mae(loss, indices, fold, coverage):
    # Esperanza exacta del promedio en muestras uniformes del mismo tamaño por externa.
    totals, count = 0., 0
    for part in np.unique(fold[indices]):
        group = indices[fold[indices] == part]
        n = max(1, int(np.ceil(coverage * len(group))))
        totals += n * loss[group].mean()
        count += n
    return totals / count


def evaluate(output, repetitions=1000):
    with (output / "predictions.csv").open(newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["report"])
    y = np.array([int(r["grade"]) - 1 for r in rows])
    pred = np.array([int(r["pred"]) - 1 for r in rows])
    p = np.array([[float(r[f"p{k}"]) for k in range(1, 6)] for r in rows])
    fold = np.array([int(r["outer"]) for r in rows])
    patients = np.array([r["patient"] for r in rows])
    loss = np.abs(y - pred)
    def field(name):
        return np.array([float(r[name]) if r[name] else np.nan for r in rows])
    scores = {"desacuerdo": field("disagreement"), "confianza": field("confidence_uncertainty"),
              "entropia": field("entropy"), "FIT": -field("fit_median"), "combinada": field("blend")}
    subsets = {"completa": np.arange(len(y)), "FIT_comun": np.flatnonzero(np.isfinite(scores["combinada"]))}
    curves, retained, deltas = [], [], []
    for subset_name, indices in subsets.items():
        if not len(indices):
            continue
        for coverage in COVERAGES:
            for name, score in scores.items():
                if not np.isfinite(score[indices]).all():
                    continue
                keep = selection(indices, fold, coverage, score)
                base = random_mae(loss, indices, fold, coverage)
                curves.append({"cohort": subset_name, "rule": name, "target_coverage": coverage,
                               "coverage": len(keep) / len(indices), "eligible_reports": len(indices),
                               "retained_reports": len(keep), "retained_patients": len(set(patients[keep])),
                               "random_mae_expected": base, **metrics(y, pred, p, keep)})
                excluded = np.setdiff1d(indices, keep)
                for status, ids in (("retained", keep), ("abstained", excluded)):
                    for g in range(5):
                        ix = ids[y[ids] == g]
                        retained.append({"cohort": subset_name, "rule": name, "target_coverage": coverage,
                                         "status": status, "grade": g+1, "reports": len(ix),
                                         "patients": len(set(patients[ix])),
                                         "mae": float(loss[ix].mean()) if len(ix) else None})
    rng = np.random.default_rng(SEED)
    for subset_name, rule, control in (("completa", "desacuerdo", "azar"),
                                       ("FIT_comun", "combinada", "desacuerdo")):
        indices = subsets[subset_name]
        if not len(indices):
            continue
        patient_blocks = {}
        for i in indices:
            patient_blocks.setdefault((fold[i], patients[i]), []).append(i)
        by_fold = [[ids for (f, _), ids in patient_blocks.items() if f == part]
                   for part in np.unique(fold[indices])]
        def contrast(ids):
            keep = selection(ids, fold, .8, scores[rule])
            base = (random_mae(loss, ids, fold, .8) if control == "azar"
                    else loss[selection(ids, fold, .8, scores[control])].mean())
            return loss[keep].mean() - base
        observed = contrast(indices)
        draws = []
        for _ in range(repetitions):
            draw = [blocks[i] for blocks in by_fold for i in rng.integers(len(blocks), size=len(blocks))]
            draws.append(contrast(np.concatenate(draw)))
        random_draws = []
        if control == "azar":
            groups = [indices[fold[indices] == f] for f in np.unique(fold[indices])]
            for _ in range(repetitions):
                pick = np.concatenate([rng.choice(ids, int(np.ceil(.8 * len(ids))), replace=False) for ids in groups])
                random_draws.append(float(loss[pick].mean()))
        deltas.append({"cohort": subset_name, "rule": rule, "control": control, "coverage": .8,
                       "contrast_mae": float(observed), "bootstrap_ci_95": np.quantile(draws, [.025, .975]).tolist(),
                       "random_control_distribution_95": np.quantile(random_draws, [.025, .975]).tolist() if random_draws else None,
                       "repetitions": repetitions})
    save_csv(output / "risk_coverage.csv", curves)
    save_csv(output / "coverage_by_grade.csv", retained)
    save_json(output / "contrasts.json", deltas)
