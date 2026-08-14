"""Genera la tabla de evaluacion del modelo experimental de sesiones frente a
sus baselines (DummyClassifier de clase mayoritaria y estratificado),
incluyendo metricas out-of-fold, intervalos de confianza bootstrap (por
alumno) y el p-valor del test de permutacion.

Con el numero de sesiones disponible en data/raw/traces.json, este resultado
es exploratorio (ver el campo "motivo" en la salida): no se afirma
significancia estadistica ni capacidad de generalizacion.

La logica de calculo (`run_session_model_pipeline`) esta separada de la
escritura de archivos para poder importarla desde otros sitios (por ejemplo
el notebook de analisis) sin duplicarla.

Uso:
    python scripts/evaluate_session_model.py [ruta_al_archivo_de_trazas]
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from src.config import DEFAULT_CONFIG  # noqa: E402
from src.evaluation import metrics_table_rows  # noqa: E402
from src.xapi_report import (  # noqa: E402
    assign_attempts_to_sessions,
    build_attempts,
    build_session_prediction_model,
    build_session_progress,
    build_session_signal_dataset,
    build_sessions,
    load_xapi_jsonl,
    prepare_events,
)

# Reexportados desde src/config.py::DEFAULT_CONFIG (fuente unica de verdad,
# compartida con app.py, run_pipeline.py y el notebook), con estos mismos
# nombres para no romper los sitios que ya los importan de este modulo
# (p.ej. scripts/check_notebook_consistency.py).
DEFAULT_DATA_PATH = DEFAULT_CONFIG.input_path
OUTPUT_DIR = DEFAULT_CONFIG.output_dir
SEED = DEFAULT_CONFIG.seed
N_BOOT = DEFAULT_CONFIG.n_bootstrap
N_PERMUTATIONS = DEFAULT_CONFIG.n_permutations


def run_session_model_pipeline(
    data_path: Path | str = DEFAULT_DATA_PATH,
    seed: int = SEED,
    n_boot: int = N_BOOT,
    n_permutations: int = N_PERMUTATIONS,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Ejecuta el pipeline completo (carga -> intentos -> sesiones -> modelo
    experimental de sesiones) y devuelve el resultado crudo de
    `build_session_prediction_model` junto con la tabla comparativa aplanada.

    Pura funcion de calculo: no escribe nada en disco. La usan tanto
    `main()` (modo script, con seed/n_boot/n_permutations por defecto fijos
    para que coincidan con los que usa la app) como el notebook de analisis.
    """
    df_raw = load_xapi_jsonl(data_path)
    df = prepare_events(df_raw)
    attempts, _ = build_attempts(df)
    sessions = build_sessions(df)
    attempts_with_sessions = assign_attempts_to_sessions(attempts, sessions)
    session_progress = build_session_progress(attempts_with_sessions)
    session_dataset = build_session_signal_dataset(session_progress)

    result = build_session_prediction_model(
        session_dataset, seed=seed, n_boot=n_boot, n_permutations=n_permutations
    )

    if result is None or result["estado"] != "entrenado":
        return result, pd.DataFrame()

    modelos_con_contexto = []
    for modelo in result["modelos"]:
        enriched = dict(modelo)
        enriched["n_alumnos"] = result["numero_alumnos"]
        enriched["n_sesiones"] = result["numero_sesiones"]
        enriched["semilla"] = result["semilla"]
        modelos_con_contexto.append(enriched)

    tabla = metrics_table_rows(modelos_con_contexto)
    return result, tabla


def _dataframe_to_markdown_table(df: pd.DataFrame) -> str:
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    separator = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in df.itertuples(index=False)
    ]
    return "\n".join([header, separator, *rows])


def write_session_model_artifacts(
    result: dict[str, Any],
    tabla: pd.DataFrame,
    data_path: Path,
    output_dir: Path = OUTPUT_DIR,
    n_boot: int = N_BOOT,
    n_permutations: int = N_PERMUTATIONS,
) -> dict[str, Path]:
    """Escribe evaluacion_modelo_sesion.{csv,md,json} en `output_dir`.

    Separado de `main()` para que `run_pipeline.py` pueda reutilizarlo sin
    duplicar la logica de escritura ni volver a invocar el script como
    subproceso.
    """
    output_dir.mkdir(exist_ok=True)
    csv_path = output_dir / "evaluacion_modelo_sesion.csv"
    tabla.to_csv(csv_path, index=False)

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    data_path = Path(data_path)
    md_lines = [
        "# Evaluacion del modelo experimental de sesiones frente a baselines",
        "",
        f"Generado: {stamp}",
        f"Origen de datos: `{data_path.relative_to(REPO_ROOT) if data_path.is_relative_to(REPO_ROOT) else data_path}`",
        "",
        f"- Alumnos: {result['numero_alumnos']}",
        f"- Sesiones: {result['numero_sesiones']}",
        f"- Semilla: {result['semilla']}",
        f"- Repeticiones bootstrap (IC95%): {n_boot}",
        f"- Permutaciones (test de significancia): {n_permutations}",
        "",
        result["motivo"],
        "",
        "## Tabla comparativa",
        "",
        _dataframe_to_markdown_table(tabla),
        "",
        "## Lectura de la tabla",
        "",
        "- `accuracy_ci_low` / `accuracy_ci_high` y `f1_ci_low` / `f1_ci_high`: "
        "intervalo de confianza al 95% por bootstrap, remuestreando alumnos "
        "completos (no sesiones sueltas).",
        "- `p_valor_permutacion`: proporcion de permutaciones nulas que igualan "
        "o superan la metrica observada (solo se calcula para arbol de "
        "decision y regresion logistica, no para los baselines).",
        "- `fiable`: en falso cuando alguna clase tiene menos de 2 ejemplos en "
        "la evaluacion out-of-fold; en ese caso la metrica es exploratoria.",
        "- Si un modelo no supera claramente a los baselines (accuracy/F1 "
        "dentro del intervalo de confianza del baseline, o p-valor alto), no "
        "hay evidencia de que aporte señal por encima del azar con esta "
        "muestra.",
        "",
    ]
    md_path = output_dir / "evaluacion_modelo_sesion.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    raw_json_path = output_dir / "evaluacion_modelo_sesion.json"
    raw_json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    return {"csv": csv_path, "md": md_path, "json": raw_json_path}


def main() -> None:
    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATA_PATH
    if not data_path.exists():
        raise SystemExit(
            f"No se ha encontrado el archivo de trazas: {data_path}. "
            "Indica una ruta valida como argumento."
        )

    result, tabla = run_session_model_pipeline(data_path)

    if result is None or result["estado"] != "entrenado":
        motivo = result["motivo"] if result else "sin datos suficientes"
        print(f"No se ha podido entrenar el modelo experimental de sesiones: {motivo}")
        return

    paths = write_session_model_artifacts(result, tabla, data_path)

    print(tabla.to_string(index=False))
    print()
    for label, path in paths.items():
        print(f"Guardado ({label}): {path}")


if __name__ == "__main__":
    main()
