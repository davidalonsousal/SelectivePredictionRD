#!/usr/bin/env python3
"""Exercise the local pipeline on deterministic, entirely artificial inputs."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

ROOT = Path(__file__).resolve().parents[1]
P1 = ROOT / "code/experiments/p1"
CHECKS = ROOT / "code/experiments/p1_supplement"
sys.path[:0] = [str(P1), str(CHECKS)]


def write_fixture(source, arch):
    data = source / "data"
    raw = data / "raw/resolucion/todo/RD"
    raw.mkdir(parents=True)
    processed = data / "processed"
    processed.mkdir()
    embeddings = data / "embeddings"
    embeddings.mkdir()
    rng = np.random.default_rng(8051)
    rows = []
    with h5py.File(embeddings / "dinov3-small_features.h5", "w") as h:
        h.attrs["_config_"] = json.dumps({"PATCH_SIZE": 224, "STRIDE": 112, "DINO_MODEL_NAME": arch})
        for i in range(300):
            grade = i % 5 + 1
            for side in ("D", "I") if i % 7 == 0 else ("D",):
                name = f"synthetic_image_{i:03d}_{side}.png"
                logical = f"resolucion/RD/{name}"
                image = Image.new("RGB", (336, 336))
                ImageDraw.Draw(image).ellipse((12, 12, 323, 323), fill=(170, 125, 60))
                image.save(raw / name)
                key = hashlib.md5(logical.encode()).hexdigest()
                vectors = rng.normal(0, .4, (4, 384)).astype(np.float32)
                vectors[:, :8] += grade / 3
                h[key] = vectors
                grid = h.create_dataset(key + "_grid", data=np.array([[0, 0], [1, 0], [0, 1], [1, 1]]))
                grid.attrs.update(n_rows=2, n_cols=2)
                rows.append(dict(ruta=logical, informe=f"synthetic_report_{i:03d}",
                                 paciente=f"synthetic_patient_{100 if i == 101 else i:03d}", severidad=grade, tipo="fondo_ojo",
                                 subtipo="mosaico" if side == "I" else "retina", lateralidad_original=side,
                                 validez_fit=f"{rng.uniform(.2, .95):.6f}"))
    excluded = {**rows[0], "ruta": "resolucion/RD/synthetic_excluded.png", "tipo": "descarte", "validez_fit": ""}
    Image.new("RGB", (30, 30)).save(raw / "synthetic_excluded.png")
    with (processed / "master_annotations.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows([*rows, excluded])
    augmented = data / "augmented"
    augmented.mkdir()
    name = "synthetic_image_000_D_aug1.png"
    with Image.open(raw / "synthetic_image_000_D.png") as original:
        ImageOps.mirror(original).save(augmented / name)
    (processed / "augmented_annotations.csv").write_text(
        "ruta;informe;paciente;severidad;lateralidad_original;aug_flip;lateralidad_efectiva\n"
        f"augmented/{name};synthetic_report_000;synthetic_patient_000;1;D;true;I\n",
        encoding="utf-8",
    )
    return raw


def run(work):
    if work.exists() and any(work.iterdir()):
        raise ValueError(f"Choose an empty demonstration directory: {work}")
    inputs = work / "inputs"
    outputs = work / "p1_selective"
    os.environ.update(P1_SOURCE_ROOT=str(inputs), P1_OUTPUT_ROOT=str(outputs), P1_DEVICE="cpu")
    os.environ.pop("P1_RAW_ROOT", None)
    from analyze import run as supplementary_analysis
    from audit_inputs import audit
    from calibration_threshold import main as calibrated_threshold
    from cohort import ARCH, inventory, load_reports, splits
    from evaluate import evaluate
    from features import bags, patch_module
    from model import run_models
    from verify_run import verify

    raw = write_fixture(inputs, ARCH)
    sample = raw / "synthetic_image_000_D.png"
    patches, _, _, _ = patch_module(raw).extract_and_preprocess_patches_tensor(str(sample))
    assert len(patches) and tuple(patches.shape[-2:]) == (224, 224)
    audit(outputs)
    summary, reports = inventory(outputs)
    assert summary["reports"] == 300 and summary["excluded_nonfundus"] == 1
    splits(reports, outputs)
    reports = load_reports(outputs)
    run_splits = json.loads((outputs / "splits.json").read_text())
    bags(outputs, reports, preferred="cpu")
    run_models(outputs, reports, run_splits, epochs=1)
    evaluate(outputs)
    supplementary_analysis(outputs, work / "p1_supplement")
    calibrated_threshold(outputs, work / "p1_calibration_threshold", torch.device("cpu"))
    verify(outputs)
    print(f"Synthetic pipeline verified at {work}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=ROOT / "work" / "demo")
    args = parser.parse_args()
    run(args.work_dir.resolve())
