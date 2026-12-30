"""Muestra el progreso de P1 y el uso de GPU sin modificar la ejecución."""
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(os.environ.get("P1_OUTPUT_ROOT", ROOT / "work" / "p1_selective")).resolve()
EPOCH = re.compile(r"Externa (\d+) modelo (\d+) época (\d+)/(\d+) NLL=")


def lines(name):
    path = OUTPUT / name
    return path.read_text(errors="replace").splitlines() if path.is_file() else []


def main():
    if not (OUTPUT / "status.json").is_file():
        print("P1 todavía no ha publicado un estado.")
        return
    state = json.loads((OUTPUT / "status.json").read_text())
    plan = json.loads((OUTPUT / "splits.json").read_text())
    total_models = sum(len(fold["members"]) for fold in plan)
    training = lines("models.log")
    saved_folds = {int(path.stem.removeprefix("outer"))
                   for path in (OUTPUT / "predictions").glob("outer[0-9]*.csv")}
    epochs = {}
    for line in training:
        match = EPOCH.search(line)
        if match:
            fold, member, epoch, limit = map(int, match.groups())
            epochs[fold, member] = epoch, limit
    latest = max(epochs, default=None)
    complete = sum(len(plan[fold]["members"]) for fold in saved_folds)
    if latest is not None and latest[0] not in saved_folds:
        complete += latest[1] + int(epochs[latest][0] == epochs[latest][1])
    print(f"Etapa {state['stage']} · estado {state['state']} · intento {state.get('attempt', '—')}")
    bags = (sum(len(fold["test"]) for fold in plan) if (OUTPUT / "feature_provenance.csv").exists()
            else sum(1 for _ in (OUTPUT / "bags").glob("*.npz")))
    print(f"Bolsas guardadas: {bags:,}")
    print(f"Modelos completados como mínimo: {complete}/{total_models} ({complete / total_models:.0%})")
    print(f"Particiones con predicciones guardadas: {len(saved_folds)}/{len(plan)}")
    print(f"Evaluación final: {'guardada' if (OUTPUT / 'contrasts.json').is_file() else 'pendiente'}")
    if latest is not None:
        epoch, limit = epochs[latest]
        print(f"Última época guardada: partición {latest[0] + 1}, modelo {latest[1] + 1}, época {epoch}/{limit}")
    stage_lines = lines(f"{state['stage']}.log")
    print("\nÚltimas líneas del registro de etapa")
    print("\n".join(stage_lines[-5:] or lines("supervisor.log")[-5:]))
    if "error" in state or "exit_code" in state:
        print(state.get("error", f"Código de salida: {state.get('exit_code')}"))
    print("\nGPU (modelo, uso, memoria usada, memoria total, temperatura)")
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=5,
        )
        print((result.stdout or result.stderr).strip())
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"No se pudo consultar la GPU: {exc}")


if __name__ == "__main__":
    main()
