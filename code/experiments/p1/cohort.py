"""Inventario y particiones agrupadas del experimento P1."""
import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import h5py
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = Path(os.environ.get("P1_SOURCE_ROOT", ROOT / "inputs")).resolve()
OUTPUT = Path(os.environ.get("P1_OUTPUT_ROOT", ROOT / "work" / "p1_selective")).resolve()
PATCHES_FILE = Path(os.environ.get("P1_PATCHES_FILE", ROOT / "code/vendor/patches.py")).resolve()
ARCH = "vit_small_patch16_dinov3.lvd1689m"
SEED = 8051


def atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def save_json(path, data):
    atomic(path, lambda p: p.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n"))


def save_csv(path, rows):
    if not rows:
        raise ValueError(f"No hay filas para {path.name}")
    def write(p):
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    atomic(path, write)


def source_paths():
    data = SOURCE / "data"
    return (data / "processed/master_annotations.csv",
            data / "embeddings/dinov3-small_features.h5",
            Path(os.environ.get("P1_RAW_ROOT", data / "raw/resolucion/todo/RD")).resolve())


def image_path(raw, logical):
    path = Path(logical)
    if path.parts[:2] != ("resolucion", "RD") or len(path.parts) != 3:
        raise ValueError(f"Referencia fuera del inventario RD: {logical}")
    return raw / path.name if raw.name == "RD" else raw / path


def cached(h5, key):
    if key not in h5 or key + "_grid" not in h5:
        return False
    emb, grid = h5[key], h5[key + "_grid"]
    return (len(emb.shape) == 2 and emb.shape[0] > 0 and emb.shape[1] == 384
            and grid.shape == (emb.shape[0], 2)
            and min(grid.attrs.get("n_rows", 0), grid.attrs.get("n_cols", 0)) > 0)


def inventory(output):
    csv_path, h5_path, raw = source_paths()
    before = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    images, original_images, report_images, input_paths = [], [], defaultdict(list), set()
    with (output / "input_audit/source_images.csv").open(newline="", encoding="utf-8") as f:
        checked = {r["ruta_csv"]: r for r in csv.DictReader(f)}
    with csv_path.open(newline="", encoding="utf-8-sig") as f, h5py.File(h5_path, "r") as h:
        expected = {"PATCH_SIZE": 224, "STRIDE": 112, "DINO_MODEL_NAME": ARCH}
        if json.loads(h.attrs["_config_"]) != expected:
            raise ValueError("Configuración HDF5 ajena al extractor y rejilla del protocolo")
        for r in csv.DictReader(f, delimiter=";"):
            path = Path(r["ruta"])
            if path.is_absolute() or ".." in path.parts or path in input_paths or path.parts[0] != "resolucion":
                raise ValueError("Ruta no original o duplicada en la tabla de entrada")
            input_paths.add(path)
            report, patient, grade = r["informe"].strip(), r["paciente"].strip(), int(r["severidad"])
            if not report or not patient or grade not in range(1, 6):
                raise ValueError("Informe, paciente o grado no válido")
            key = hashlib.md5(path.as_posix().encode()).hexdigest()
            fit = float(r["validez_fit"]) if r["validez_fit"].strip() else None
            if fit is not None and (not math.isfinite(fit) or not 0 <= fit <= 1):
                raise ValueError("FIT fuera de [0,1]")
            physical = image_path(raw, path)
            audit = checked[path.as_posix()]
            if str(physical) != audit["origen"]:
                raise ValueError("La ruta física no coincide con la auditoría")
            if physical.is_file():
                stat = physical.stat()
                if (str(stat.st_size), str(stat.st_mtime_ns)) != (audit["bytes"], audit["mtime_ns"]):
                    raise ValueError(f"La imagen cambió desde la auditoría: {key}")
            elif audit["lectura"] != "missing":
                raise ValueError(f"La imagen dejó de estar disponible: {key}")
            available_cache = cached(h, key)
            compatible_grid = False
            if available_cache and audit["width"] and audit["height"]:
                attrs = h[key + "_grid"].attrs
                expected_grid = tuple(math.ceil((int(audit[k]) - 224) / 112) + 1
                                      for k in ("height", "width"))
                compatible_grid = (int(attrs["n_rows"]), int(attrs["n_cols"])) == expected_grid
            image = {
                "report": report, "patient": patient, "grade": grade, "ruta": path.as_posix(),
                "tipo": r["tipo"], "subtipo": r["subtipo"], "laterality": r["lateralidad_original"],
                "fit_original": fit, "fit_observed": int(fit is not None and r["tipo"] == "fondo_ojo"),
                "key": key, "cache_entry": int(available_cache), "cached": int(compatible_grid),
                "pixels": int(audit["lectura"] == "ok"),
            }
            original_images.append(image)
            if r["tipo"] == "descarte":
                continue
            if r["tipo"] != "fondo_ojo" or fit is None:
                raise ValueError("Tipo de captura desconocido o FIT ausente en fondo de ojo")
            images.append(image)
            report_images[report].append(image)
    if before != hashlib.sha256(csv_path.read_bytes()).hexdigest():
        raise RuntimeError("La tabla original cambió durante la lectura")
    reports = []
    for report, rows in sorted(report_images.items()):
        identity = {(r["patient"], r["grade"]) for r in rows}
        if len(identity) != 1:
            raise ValueError("Identidad o grado inconsistente dentro de un informe")
        patient, grade = identity.pop()
        scores = [r["fit_original"] for r in rows if r["fit_observed"]]
        reports.append({"report": report, "patient": patient, "grade": grade, "images": len(rows),
                        "fit_count": len(scores), "fit_median": median(scores) if scores else None})
    patient_grades = defaultdict(set)
    for r in reports:
        patient_grades[r["patient"]].add(r["grade"])
    coverage = Counter((r["tipo"], r["pixels"], r["cached"]) for r in images)
    summary = {"source_csv": str(csv_path), "sha256_csv": before, "source_h5": str(h5_path),
               "raw_root": str(raw), "original_rows": len(original_images),
               "original_reports": len({r["report"] for r in original_images}),
               "original_patients": len({r["patient"] for r in original_images}),
               "excluded_nonfundus": len(original_images) - len(images),
               "image_rows": len(images), "reports": len(reports),
               "patients": len(patient_grades), "mixed_grade_patients": sum(len(x) > 1 for x in patient_grades.values()),
               "grade_reports": dict(sorted(Counter(r["grade"] for r in reports).items())),
               "reports_without_observed_fit": sum(r["fit_count"] == 0 for r in reports),
               "images_without_pixels_or_valid_cache": sum(not (r["pixels"] or r["cached"]) for r in images),
               "images_without_decodable_pixels": sum(not r["pixels"] for r in images),
               "images_with_cache_only": sum(not r["pixels"] and r["cached"] for r in images),
               "cache_grid_mismatch": sum(r["cache_entry"] and r["pixels"] and not r["cached"] for r in images),
               "fundus_below_fit_030": sum(r["fit_original"] < .30 for r in images),
               "images_to_extract": sum(not r["cached"] for r in images),
               "availability": [{"tipo": t, "pixels": p, "cached": c, "images": n}
                                for (t, p, c), n in sorted(coverage.items())]}
    save_csv(output / "images.csv", images)
    save_csv(output / "input_audit/original_inventory.csv", original_images)
    save_csv(output / "reports.csv", reports)
    save_json(output / "cohort.json", summary)
    return summary, reports


def splits(reports, output, outer_count=5, members=5):
    y = np.array([r["grade"] for r in reports])
    groups = np.array([r["patient"] for r in reports])
    x = np.zeros(len(y))
    def candidates(indices, count, seed):
        splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
        for left, right in splitter.split(x[indices], y[indices], groups[indices]):
            yield indices[left], indices[right]

    def assert_partition(sets, universe):
        total, patients = set(), set()
        for ids in sets:
            keys = set(groups[ids])
            if patients & keys or set(y[ids]) != set(range(1, 6)):
                raise ValueError("Cruce de pacientes o cobertura incompleta de grados")
            total.update(ids)
            patients.update(keys)
        if total != set(universe):
            raise ValueError("Partición incompleta")

    all_ids = np.arange(len(y))
    result, audit, test_counts = [], [], Counter()
    for outer, (development, test) in enumerate(candidates(all_ids, outer_count, SEED)):
        base, calibration = next(candidates(development, 5, SEED + 100 + outer))
        assert_partition((base, calibration, test), all_ids)
        test_counts.update(test.tolist())
        member_splits = []
        for member, (train, validation) in enumerate(candidates(base, members, SEED + 200 + outer)):
            assert_partition((train, validation, calibration, test), all_ids)
            member_splits.append({"train": train.tolist(), "validation": validation.tolist()})
            for role, ids in (("train", train), ("validation", validation), ("calibration", calibration), ("test", test)):
                for grade in range(1, 6):
                    selected = ids[y[ids] == grade]
                    audit.append({"outer": outer, "member": member, "role": role, "grade": grade,
                                  "reports": len(selected), "patients": len(set(groups[selected]))})
        result.append({"test": test.tolist(), "calibration": calibration.tolist(), "members": member_splits})
    if test_counts != Counter({i: 1 for i in all_ids.tolist()}):
        raise ValueError("Cada informe debe recibir una sola predicción externa")
    save_csv(output / "split_balance.csv", audit)
    save_json(output / "splits.json", result)


def load_reports(output):
    with (output / "reports.csv").open(newline="") as f:
        return list(csv.DictReader(f))
