# Report-level selective prediction of diabetic retinopathy severity

This repository contains the Python pipeline for data preparation, training, calibration, and selective prediction. The prediction unit is the clinical report. All reports from each patient stay together across training, validation, calibration, and outer test partitions. The demonstration generates entirely fictitious identifiers, images, grades, and feature vectors locally.

## Code and workflow

| Stage | Source | Purpose |
| --- | --- | --- |
| Input audit and cohort | [audit_inputs.py](code/experiments/p1/audit_inputs.py), [cohort.py](code/experiments/p1/cohort.py) | Check file availability, PNG decoding, dimensions, prior-copy agreement, and augmentation provenance. Link images to reports, carry original grades and FIT scores forward, and create patient-grouped splits. |
| Patches and MIL bags | [patches.py](code/vendor/patches.py), [features.py](code/experiments/p1/features.py) | Reuse the version of the retinal masking and patch extraction helper used by P1. Validate frozen DINOv3 features and extract them for uncached images. Add positions, eye laterality, image type, and at least one patch per image to each bag. |
| Model fitting and calibration | [model.py](code/experiments/p1/model.py) | Fit the five gated-attention MIL members in each outer fold, choose epochs using inner validation, fit each temperature on the calibration split, and store out-of-fold predictions. |
| Selective prediction | [evaluate.py](code/experiments/p1/evaluate.py) | Compare rankings at matched coverage, compute grade-specific retention, and estimate the two MAE contrasts with patient-grouped bootstrap intervals. |
| Reanalysis and audit | [analyze.py](code/experiments/p1_supplement/analyze.py), [calibration_threshold.py](code/experiments/p1_supplement/calibration_threshold.py), [verify_run.py](code/experiments/p1_supplement/verify_run.py) | Replay the frozen evaluation, reconstruct calibration and weighting analyses, apply calibration-only disagreement cutoffs, and verify cohort, patient isolation, bags, and predictions. |
| Supervision | [run.py](code/experiments/p1/run.py), [p1_monitor.py](code/experiments/p1_monitor.py) | Execute and resume the stages, preserve input fingerprints, and inspect local progress. |

The pipeline imports report grades, the fundus/non-fundus inventory, and FIT measurements from the annotated source inventory. The original classification of images and FIT scoring preceded this experiment. P1 checks and consumes those results. The historical augmentations are audited for provenance, while the primary models use the original captures.

## Synthetic demonstration

Use Python 3.14. A CPU environment is sufficient. Install a PyTorch build suitable for your platform and then run the following from the repository root.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B examples/demo.py
```

The demo writes a synthetic inventory, generated geometric PNGs and a mock feature cache under `work/demo/`. It verifies masking and patch extraction on a geometric image, runs the source audit, constructs patient-grouped folds, builds bags, trains 25 models for one epoch each, calibrates, calculates selective prediction and bootstrap results, and runs both supplementary analyses. The five grades are synthetic and the outputs are useful as a pipeline check. The demo supplies cached mock embeddings to the MIL experiment and needs neither DINOv3 weights nor a download. Use `--work-dir work/demo-2` for another run.

The [demonstration script](examples/demo.py) generates example annotation and report CSVs. The repository excludes local inputs and generated outputs through [.gitignore](.gitignore).

## Running with authorized inputs

Point `P1_SOURCE_ROOT` to an authorized input directory that contains the structure below. The default is `inputs/`. The report and patient identifiers must be consistently pseudonymized across rows.

```text
data/
  processed/master_annotations.csv
  processed/augmented_annotations.csv
  embeddings/dinov3-small_features.h5
  raw/resolucion/todo/RD/
```

The master annotation CSV uses semicolons and has the fields `ruta`, `informe`, `paciente`, `severidad`, `tipo`, `subtipo`, `lateralidad_original`, and `validez_fit`. A row describes one capture and its enclosing report. `tipo` is `fondo_ojo` or `descarte`. `subtipo` distinguishes `retina` from `mosaico`. `validez_fit` is required for retained images. The augmentation CSV also uses semicolons, with the fields `ruta`, `informe`, `paciente`, `severidad`, `lateralidad_original`, `aug_flip`, and `lateralidad_efectiva`. Supply a header-only file when there are no historical variants. The HDF5 cache uses a key computed from each logical image path and a companion `_grid` dataset. The demonstration shows both datasets and the configuration attribute.

Set `P1_RAW_ROOT` for an alternative folder of original captures and `P1_OUTPUT_ROOT` to choose a new results directory. To extract uncached DINOv3 features, install `requirements-dinov3.txt` and set `P1_DINO_WEIGHTS` to the authorized ViT-S/16 weights file. The default is `inputs/weights/dinov3-small.safetensors`. The library stack used for the article was Python 3.14.4, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, h5py 3.16.0, PyTorch 2.12.1, timm 1.0.31, and OpenCV 5.1.0.95. The test target was the results of the frozen run, so exact numerical comparisons depend on the input versions and software environment.

```bash
export P1_SOURCE_ROOT=/path/to/authorized-inputs
export P1_OUTPUT_ROOT="$PWD/work/p1_selective"
python -B code/experiments/p1/run.py --audit-only
python -B code/experiments/p1/run.py
python -B code/experiments/p1_monitor.py
python -B code/experiments/p1_supplement/verify_run.py --input-dir "$P1_OUTPUT_ROOT"
python -B code/experiments/p1_supplement/analyze.py --input-dir "$P1_OUTPUT_ROOT" --output-dir work/p1_supplement
python -B code/experiments/p1_supplement/calibration_threshold.py --input-dir "$P1_OUTPUT_ROOT" --output-dir work/p1_calibration_threshold
```

The second supplementary command reconstructs disagreement on the calibration reports with the saved models and temperatures. It sets the cutoff without accessing evaluation labels and checks the retained evaluation reports against the original calibration ranks. Outputs are pooled and per-fold aggregates. The replay in `analyze.py` compares the original risk–coverage, grade retention, and contrast files byte for byte.

The workflow creates `work/` on first use to store intermediate files, results, model checkpoints, and logs.
