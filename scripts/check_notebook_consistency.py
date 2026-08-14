"""Comprueba que las metricas clave calculadas por el notebook
(notebooks/01_exploracion_xapi.ipynb, volcadas en outputs/notebook_summary.json
al ejecutarlo) coinciden con las que produce el pipeline principal
(src/xapi_report.py + scripts/evaluate_session_model.py + tests/fidelity_fixtures.py)
al recalcularlas de forma independiente.

No compara texto ni formato: compara valores numericos y estructuras de
datos (dict/list de numeros), con una tolerancia minima para redondeos de
punto flotante.

Requiere que el notebook ya se haya ejecutado (para generar
outputs/notebook_summary.json). Para regenerarlo:
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.kernel_name=python3 \
        notebooks/01_exploracion_xapi.ipynb

Uso:
    python scripts/check_notebook_consistency.py
Codigo de salida distinto de 0 si alguna metrica clave diverge.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.xapi_report import (  # noqa: E402
    build_attempts,
    build_per_level,
    build_sessions,
    build_student_summary,
    build_support_prediction_model,
    build_support_signal_dataset,
    load_xapi_jsonl,
    prepare_events,
)
from scripts.evaluate_session_model import (  # noqa: E402
    DEFAULT_DATA_PATH,
    N_BOOT,
    N_PERMUTATIONS,
    SEED,
    run_session_model_pipeline,
)
from tests.fidelity_fixtures import FIXTURES, METRICS, evaluate_fixtures  # noqa: E402

NOTEBOOK_SUMMARY_PATH = REPO_ROOT / "outputs" / "notebook_summary.json"
FLOAT_TOLERANCE = 1e-6


def _compute_reference_summary(data_path: Path = DEFAULT_DATA_PATH) -> dict[str, Any]:
    """Recalcula, de forma independiente del notebook, las mismas metricas
    clave que este vuelca en outputs/notebook_summary.json."""
    df_raw = load_xapi_jsonl(data_path)
    df = prepare_events(df_raw)
    attempts, df_levels = build_attempts(df)
    sessions = build_sessions(df)
    per_level = build_per_level(attempts, df_levels)
    resumen_alumno = build_student_summary(per_level)

    session_model_result, _ = run_session_model_pipeline(
        data_path=data_path, seed=SEED, n_boot=N_BOOT, n_permutations=N_PERMUTATIONS
    )

    support_dataset = build_support_signal_dataset(resumen_alumno)
    support_model = build_support_prediction_model(support_dataset, seed=SEED)

    fidelity_evaluation = evaluate_fixtures(FIXTURES, METRICS)

    return {
        "num_alumnos": int(resumen_alumno.shape[0]),
        "num_intentos": int(attempts.shape[0]),
        "num_sesiones": int(sessions.shape[0]),
        "session_model": {
            "numero_alumnos": session_model_result.get("numero_alumnos"),
            "numero_sesiones": session_model_result.get("numero_sesiones"),
            "semilla": session_model_result.get("semilla"),
            "modelos": {
                modelo["modelo"]: {
                    "accuracy": modelo["metricas"]["accuracy"],
                    "accuracy_ci": [modelo["ic_accuracy"]["ci_low"], modelo["ic_accuracy"]["ci_high"]],
                    "f1": modelo["metricas"]["f1"],
                    "p_valor_permutacion": (modelo.get("permutacion") or {}).get("p_valor"),
                }
                for modelo in session_model_result.get("modelos", [])
                if modelo.get("estado") == "evaluado"
            },
        },
        "support_model_fidelidad_cruzada_arbol": (
            support_model["fidelidad_cruzada"]["arbol de decision"]
            if support_model.get("fidelidad_cruzada")
            else None
        ),
        "fidelity_checker": {
            "precision": fidelity_evaluation["precision"],
            "recall": fidelity_evaluation["recall"],
            "f1": fidelity_evaluation["f1"],
            "confusion": fidelity_evaluation["confusion"],
        },
    }


def _values_match(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= FLOAT_TOLERANCE
    if a is None or b is None:
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return False  # los dicts se comparan clave a clave en compare_summaries
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_values_match(x, y) for x, y in zip(a, b))
    return a == b


def compare_summaries(
    notebook_summary: dict[str, Any], reference_summary: dict[str, Any], path: str = ""
) -> list[str]:
    """Compara recursivamente dos estructuras dict/list/numero y devuelve la
    lista de discrepancias encontradas (vacia si coinciden)."""
    mismatches: list[str] = []

    if isinstance(reference_summary, dict):
        if not isinstance(notebook_summary, dict):
            return [f"{path}: se esperaba un dict, el notebook tiene {type(notebook_summary).__name__}"]
        all_keys = set(reference_summary) | set(notebook_summary)
        for key in sorted(all_keys):
            sub_path = f"{path}.{key}" if path else key
            if key not in notebook_summary:
                mismatches.append(f"{sub_path}: ausente en el notebook")
                continue
            if key not in reference_summary:
                mismatches.append(f"{sub_path}: ausente en el pipeline de referencia")
                continue
            mismatches.extend(
                compare_summaries(notebook_summary[key], reference_summary[key], sub_path)
            )
        return mismatches

    if not _values_match(notebook_summary, reference_summary):
        mismatches.append(f"{path}: notebook={notebook_summary!r} vs pipeline={reference_summary!r}")
    return mismatches


def main() -> int:
    if not NOTEBOOK_SUMMARY_PATH.exists():
        print(
            f"No se ha encontrado {NOTEBOOK_SUMMARY_PATH}. Ejecuta primero el notebook "
            "(jupyter nbconvert --to notebook --execute --inplace "
            "notebooks/01_exploracion_xapi.ipynb) para generarlo."
        )
        return 2

    notebook_summary = json.loads(NOTEBOOK_SUMMARY_PATH.read_text(encoding="utf-8"))
    reference_summary = _compute_reference_summary()

    mismatches = compare_summaries(notebook_summary, reference_summary)

    if mismatches:
        print(f"DIVERGENCIAS ENCONTRADAS ({len(mismatches)}):")
        for mismatch in mismatches:
            print(f"  - {mismatch}")
        return 1

    print("Consistencia OK: el notebook y el pipeline principal coinciden en todas las metricas comparadas.")
    print(f"Claves comparadas: {sorted(reference_summary.keys())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
