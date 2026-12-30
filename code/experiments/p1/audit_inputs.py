"""Cotejo por ruta del CSV, decodificación y procedencia de aumentaciones."""
import csv
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageChops

from cohort import SOURCE, save_csv, save_json, source_paths, image_path


def audit(output):
    dest = output / "input_audit"
    csv_path, _, root = source_paths()
    data = SOURCE / "data"
    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    originals = {Path(r["ruta"]).stem: r for r in rows}

    def inspect(row):
        logical = row["ruta"]
        path = image_path(root, logical)
        old = data / "raw" / logical
        out = {"ruta_csv": logical, "origen": str(path), "tipo": row["tipo"],
               "fit": row["validez_fit"], "lectura": "missing", "width": None, "height": None,
               "format": "", "bytes": None, "mtime_ns": None, "comparacion": "sin_copia_previa",
               "error": ""}
        if not path.is_file():
            return out
        stat = path.stat()
        out.update(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
        try:
            with Image.open(path) as img:
                out.update(width=img.width, height=img.height, format=img.format)
                img.load()
                out["lectura"] = "ok"
                if old.is_file() and old.resolve() != path.resolve():
                    try:
                        with Image.open(old) as previous:
                            if img.size != previous.size:
                                out["comparacion"] = "dimensiones_distintas"
                            else:
                                diff = ImageChops.difference(img.convert("RGB"), previous.convert("RGB"))
                                out["comparacion"] = "pixeles_distintos" if diff.getbbox() else "RGB_identico"
                    except (OSError, ValueError):
                        out["comparacion"] = "copia_previa_no_decodificable"
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            out.update(lectura="unreadable", error=type(exc).__name__)
        return out

    records = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, record in enumerate(pool.map(inspect, rows, buffersize=32), 1):
            records.append(record)
            if i % 2000 == 0:
                print(f"Imágenes comprobadas: {i}/{len(rows)}", flush=True)
    save_csv(dest / "source_images.csv", records)
    read_status = {r["ruta_csv"]: r["lectura"] for r in records}
    eligible = [r for r in rows if r["tipo"] == "fondo_ojo"]
    target_paths = {image_path(root, r["ruta"]).name for r in rows}
    expected_dir = image_path(root, rows[0]["ruta"]).parent
    unlisted = sum(p.is_file() and p.name not in target_paths for p in expected_dir.iterdir())
    with (data / "processed/augmented_annotations.csv").open(newline="", encoding="utf-8-sig") as f:
        augmentations = list(csv.DictReader(f, delimiter=";"))
    distribution, counts, inconsistencies = Counter(), Counter(), Counter()
    for row in augmentations:
        path = Path(row["ruta"])
        original_name = re.sub(r"_aug\d+$", "", path.stem)
        original = originals.get(original_name)
        if original is None:
            inconsistencies["sin_original"] += 1
            continue
        distribution[original_name] += 1
        counts["archivos_ok"] += (data / path).is_file()
        counts["FIT_inferior_a_030"] += float(original["validez_fit"]) < .30
        inconsistencies["identidad"] += any(row[k] != original[k] for k in ("paciente", "informe", "severidad"))
        side = row["lateralidad_original"]
        flip = row["aug_flip"].strip().lower() in {"true", "1"}
        expected = {"D": "I", "I": "D"}.get(side, side) if flip else side
        inconsistencies["lateralidad"] += row["lateralidad_efectiva"] != expected
    geometry = Counter((r["width"], r["height"]) for r in records if r["lectura"] == "ok" and r["tipo"] == "fondo_ojo")
    amount = Counter((r["tipo"], r["lectura"]) for r in records)
    summary = {"root": str(root), "rows": len(rows), "unlisted_files": unlisted,
               "decoded": [{"type": t, "status": s, "count": n} for (t, s), n in sorted(amount.items())],
               "fundus_reports": len({r["informe"] for r in eligible}),
               "fundus_patients": len({r["paciente"] for r in eligible}),
               "max_edge": max(max(w, h) for w, h in geometry),
               "min_long_edge": min(max(w, h) for w, h in geometry),
               "long_edge_1000": sum(n for (w, h), n in geometry.items() if max(w, h) == 1000),
               "most_common_dimensions": [[w, h, n] for (w, h), n in geometry.most_common(15)],
               "comparison_with_previous": dict(Counter(r["comparacion"] for r in records)),
               "fundus_missing_or_unreadable": sum(read_status[r["ruta"]] != "ok" for r in eligible),
               "augmentation": {"rows": len(augmentations), "originals": len(distribution),
                                "counts": dict(counts), "copies_per_original": dict(Counter(distribution.values())),
                                "inconsistencies": dict(inconsistencies), "used_in_primary": False}}
    save_json(dest / "summary.json", summary)
    return summary
