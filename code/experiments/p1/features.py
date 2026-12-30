"""Construye bolsas locales, conservando al menos un parche por imagen."""
import csv
import hashlib
import importlib.util
import os
import shutil
import sys
import types
from itertools import groupby
from pathlib import Path

import h5py
import numpy as np

from cohort import ARCH, PATCHES_FILE, ROOT, SEED, atomic, image_path, save_csv, source_paths

CAP = 256
WIDTH = 450
MODEL_FILE = ROOT / "inputs/weights/dinov3-small.safetensors"


def patch_module(raw_root):
    # Cargar únicamente las funciones de píxeles. La configuración original
    # también define rutas de escritura que este experimento no necesita.
    config = types.ModuleType("src.config")
    config.RAW_DATA_DIR, config.PATCH_SIZE, config.STRIDE = raw_root, 224, 112
    config.MAX_PATCHES_DYNAMIC, config.SEED, config.MASK_OVERLAP_THRESHOLD = CAP, SEED, 0.30
    sys.modules["src"] = types.ModuleType("src")
    sys.modules["src.config"] = config
    spec = importlib.util.spec_from_file_location("p1_original_patches", PATCHES_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Extractor:
    def __init__(self, raw, device):
        import timm
        import torch
        from safetensors.torch import load_file
        self.torch, self.device = torch, device
        self.preprocess = patch_module(raw)
        weight_file = Path(os.environ.get("P1_DINO_WEIGHTS", MODEL_FILE))
        self.net = timm.create_model(ARCH, pretrained=False, num_classes=0)
        weights = load_file(str(weight_file))
        weights.pop("head.weight", None)
        weights.pop("head.bias", None)
        self.net.load_state_dict(weights, strict=True)
        self.net.eval().to(device)
        self.mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
        self.std = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]
        self.chunk = 8 if device.type == "cuda" else 4

    def image(self, path):
        from PIL import Image, ImageOps
        torch = self.torch
        patches, _, coords, dims = self.preprocess.extract_and_preprocess_patches_tensor(str(path))
        fallback = not len(patches)
        if fallback:
            with Image.open(path) as original:
                thumbnail = ImageOps.pad(original.convert("RGB"), (224, 224), color=(124, 116, 104))
                patches = torch.from_numpy(np.array(thumbnail)).permute(2, 0, 1)[None]
            coords, dims = [(0, 0)], (1, 1)
        results, offset = [], 0
        with torch.inference_mode():
            while offset < len(patches):
                try:
                    batch = patches[offset:offset + self.chunk].to(self.device, dtype=torch.float32)
                    vec = self.net((batch / 255 - self.mean) / self.std).cpu().numpy()
                except torch.cuda.OutOfMemoryError:
                    if self.chunk == 1:
                        raise
                    self.chunk //= 2
                    torch.cuda.empty_cache()
                    continue
                results.append(vec)
                offset += len(vec)
        return np.concatenate(results), np.asarray(coords), dims, fallback


def encode(emb, coords, dims, row):
    angles = np.arange(0, 32, 2) / 32
    positions = []
    for axis in (0, 1):
        theta = coords[:, axis, None] / dims[axis] * np.pi / (10000 ** angles)
        positions.append(np.stack([np.sin(theta), np.cos(theta)], axis=-1).reshape(len(emb), 32))
    laterality = row["laterality"].upper()
    right = laterality == "D" if laterality in ("D", "I") else "_D_" in row["ruta"]
    flags = np.broadcast_to([float(not right), float(row["subtipo"] != "retina")], (len(emb), 2))
    return np.concatenate([emb, *positions, flags], axis=1)


def choose(device, preferred):
    import torch
    # Entrenamiento cabe en CPU con el extractor congelado. En GPU su carga
    # es secuencial y el tamaño de lote viene acotado por la configuración.
    return torch.device("cuda" if preferred == "auto" and torch.cuda.is_available() else device)


def bags(output, reports, image_rows=None, preferred="auto"):
    import torch
    torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
    _, h5_path, raw = source_paths()
    if image_rows is None:
        with (output / "images.csv").open(newline="") as f:
            image_rows = list(csv.DictReader(f))
    image_rows = sorted(image_rows, key=lambda x: (x["report"], x["ruta"]))
    grouped = {k: list(v) for k, v in groupby(image_rows, key=lambda x: x["report"])}
    for rows in grouped.values():
        if len(rows) > CAP:
            raise ValueError("Un informe tiene más imágenes que el límite de parches")
    bag_dir = output / "bags"
    bag_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(bag_dir).free
    remaining = sum(not (bag_dir / f"{i:05d}.npz").is_file() for i in range(len(reports)))
    if free < remaining * CAP * WIDTH * 2 + 2 * 1024**3:
        raise RuntimeError("Espacio insuficiente para las bolsas aún pendientes")
    feature_rows, extractor = [], None
    with h5py.File(h5_path, "r") as h:
        for i, report in enumerate(reports):
            file = bag_dir / f"{i:05d}.npz"
            rows = grouped[report["report"]]
            if not file.is_file():
                vectors, origins, indices = [], [], []
                rng = np.random.default_rng(SEED + i)
                for j, r in enumerate(rows):
                    key = r["key"]
                    if int(r["cached"]):
                        grid = h[key + "_grid"]
                        emb, coords = h[key][:], grid[:]
                        dims = (int(grid.attrs["n_rows"]), int(grid.attrs["n_cols"]))
                        origin = "hdf5_frozen" if int(r["pixels"]) else "hdf5_original_unreadable"
                    else:
                        if extractor is None:
                            device = choose("cpu", preferred)
                            print(f"Extracción DINOv3 en {device} con PyTorch {torch.__version__}", flush=True)
                            extractor = Extractor(raw, device)
                        emb, coords, dims, fallback = extractor.image(image_path(raw, r["ruta"]))
                        origin = "pixels_full_image" if fallback else "pixels_patches"
                    block = encode(emb, coords, dims, r)
                    if not len(block) or not np.isfinite(block).all():
                        raise ValueError(f"Representación inválida para imagen {key}")
                    vectors.append(block)
                    indices.extend([j] * len(block))
                    origins.append(origin)
                x = np.concatenate(vectors)
                # Reservar una plaza para cada imagen y repartir el resto
                # mediante muestreo uniforme sin reemplazo.
                reserved, start = [], 0
                for block in vectors:
                    reserved.append(start + rng.integers(len(block)))
                    start += len(block)
                pool = np.setdiff1d(np.arange(len(x)), reserved, assume_unique=True)
                keep = np.r_[reserved, rng.permutation(pool)[:CAP - len(reserved)]]
                counts = np.bincount(np.asarray(indices)[keep], minlength=len(rows))
                def write(p):
                    with p.open("wb") as f:
                        np.savez(f, x=x[keep].astype(np.float16), origins=np.asarray(origins), counts=counts)
                atomic(file, write)
            with np.load(file) as saved:
                counts, origins = saved["counts"], saved["origins"]
                if len(counts) != len(rows) or min(counts) < 1:
                    raise ValueError("Bolsa incompleta o archivo intermedio incompatible")
                for r, count, origin in zip(rows, counts, origins, strict=True):
                    feature_rows.append({"image_key": r["key"], "origin": str(origin), "patches": int(count)})
            if (i + 1) % 100 == 0:
                print(f"Bolsas verificadas: {i + 1}/{len(reports)}", flush=True)
    save_csv(output / "feature_provenance.csv", feature_rows)
