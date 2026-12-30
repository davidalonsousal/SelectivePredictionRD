"""Supervisor local de P1. No escribe en el proyecto de procedencia."""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNTIME = Path(os.environ.get("P1_RUNTIME_DIR", ROOT / "work" / "p1_runtime")).resolve()
RUNTIME.mkdir(parents=True, exist_ok=True)
os.environ.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
                  XDG_CACHE_HOME=str(RUNTIME / "cache"), CUDA_CACHE_PATH=str(RUNTIME / "cuda"),
                  TMPDIR=str(RUNTIME), OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="8",
                  MKL_NUM_THREADS="8", PYTORCH_ALLOC_CONF="expandable_segments:True")
sys.dont_write_bytecode = True

from cohort import OUTPUT, PATCHES_FILE, inventory, load_reports, save_json, source_paths, splits


def status(stage, state, **details):
    save_json(OUTPUT / "status.json", {"stage": stage, "state": state,
              "timestamp": datetime.now(timezone.utc).isoformat(), **details})
    print(f"{stage} {state} {details}", flush=True)


def prepare(wait_hours, audit_only):
    started = time.monotonic()
    recheck = False
    while True:
        # Permite informar de la ruta montada durante la espera.
        raw_file = OUTPUT / "raw_root.txt"
        if raw_file.is_file():
            path = raw_file.read_text().strip()
            if path:
                os.environ["P1_RAW_ROOT"] = path
        from audit_inputs import audit
        audit_path = OUTPUT / "input_audit/summary.json"
        previous = json.loads(audit_path.read_text()) if audit_path.is_file() else {}
        if (audit_only or recheck or previous.get("root") != str(source_paths()[2])):
            status("input_audit", "running")
            audit(OUTPUT)
        summary, reports = inventory(OUTPUT)
        if not (OUTPUT / "frozen_run.json").exists():
            splits(reports, OUTPUT)
        missing = summary["images_without_pixels_or_valid_cache"]
        details = {"missing_images": missing, "reports": len(reports), "raw_root": summary["raw_root"],
                   "cache_only": summary["images_with_cache_only"],
                   "to_extract": summary["images_to_extract"]}
        if audit_only:
            status("inventory", "audit_complete", **details)
            return False
        if not missing:
            status("inventory", "ready", **details)
            return True
        status("inventory", "waiting_for_source" if wait_hours else "blocked", **details)
        remaining = wait_hours * 3600 - (time.monotonic() - started)
        if remaining <= 0:
            status("inventory", "blocked", **details)
            return False
        time.sleep(min(600, remaining))
        recheck = True


def freeze():
    def sha(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    from features import MODEL_FILE
    csv_path, h5_path, raw = source_paths()
    h5_stat = h5_path.stat()
    weights = Path(os.environ.get("P1_DINO_WEIGHTS", MODEL_FILE))
    cohort = json.loads((OUTPUT / "cohort.json").read_text())
    if not weights.is_file() and cohort["images_to_extract"]:
        raise FileNotFoundError(f"DINOv3 weights are required for uncached images: {weights}")
    spec = {"label_sha256": sha(csv_path), "hdf5_size": h5_stat.st_size,
            "hdf5_mtime_ns": h5_stat.st_mtime_ns, "raw_root": str(raw),
            "weights_sha256": sha(weights) if weights.is_file() else None,
            "input_audit_sha256": sha(OUTPUT / "input_audit/source_images.csv"),
            "images_sha256": sha(OUTPUT / "images.csv"), "splits_sha256": sha(OUTPUT / "splits.json"),
            "source": {p.name: sha(p) for p in list(HERE.glob("*.py")) + [PATCHES_FILE]}}
    path = OUTPUT / "frozen_run.json"
    if path.exists() and json.loads(path.read_text()) != spec:
        raise RuntimeError("Entradas o código cambiados desde el inicio. Conservar la corrida y revisar la trazabilidad")
    save_json(path, spec)


def worker(stage):
    reports = load_reports(OUTPUT)
    if stage == "features":
        from features import bags
        bags(OUTPUT, reports, preferred=os.environ.get("P1_DEVICE", "auto"))
    elif stage == "models":
        from model import run_models
        run_models(OUTPUT, reports, json.loads((OUTPUT / "splits.json").read_text()))
    elif stage == "evaluation":
        from evaluate import evaluate
        evaluate(OUTPUT)


def supervise(args):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not prepare(args.wait_hours, args.audit_only):
            return 0 if args.audit_only else 2
        freeze()
        for stage, artifact in (("features", "feature_provenance.csv"), ("models", "predictions.csv"),
                                ("evaluation", "contrasts.json")):
            if (OUTPUT / artifact).is_file():
                continue
            for attempt in range(1, 4):
                status(stage, "running", attempt=attempt)
                env = os.environ.copy()
                if attempt > 1:
                    env["P1_DEVICE"] = "cpu"
                with (OUTPUT / f"{stage}.log").open("a") as log:
                    process = subprocess.Popen([sys.executable, "-B", __file__, "--worker", stage],
                                               env=env, stdout=log, stderr=subprocess.STDOUT)
                    observed = os.fstat(log.fileno()).st_size
                    last_change = time.monotonic()
                    try:
                        while process.poll() is None:
                            try:
                                process.wait(timeout=30)
                            except subprocess.TimeoutExpired:
                                size = os.fstat(log.fileno()).st_size
                                if size != observed:
                                    observed, last_change = size, time.monotonic()
                                if time.monotonic() - last_change > 7200:
                                    print("Etapa detenida tras dos horas sin progreso en el registro", file=log, flush=True)
                                    process.terminate()
                                    try:
                                        process.wait(timeout=15)
                                    except subprocess.TimeoutExpired:
                                        process.kill()
                                        process.wait()
                    finally:
                        if process.poll() is None:
                            process.terminate()
                if process.returncode == 0 and (OUTPUT / artifact).is_file():
                    break
                status(stage, "retrying" if attempt < 3 else "failed", exit_code=process.returncode)
                if attempt == 3:
                    return 1
                time.sleep(20 * attempt)
        status("evaluation", "complete")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--wait-hours", type=float, default=0)
    parser.add_argument("--worker", choices=("features", "models", "evaluation"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return 0
    try:
        return supervise(args)
    except BlockingIOError:
        print("Ya existe un supervisor activo", file=sys.stderr)
        return 3
    except Exception as exc:
        status("supervisor", "failed", error=str(exc))
        raise


if __name__ == "__main__":
    sys.exit(main())
