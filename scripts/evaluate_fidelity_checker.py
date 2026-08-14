"""Evalua el detector heuristico de fidelidad numerica del LLM
(check_llm_report_fidelity, en src/xapi_report.py) sobre un conjunto de
prueba SINTETICO y escrito a mano (tests/fidelity_fixtures.py).

Esto NO es una validacion externa ni humana: son 9 textos de ejemplo
disenados para cubrir casos claros (cifra correcta, cifra claramente
inventada) y casos limite pensados a proposito para documentar los puntos
ciegos conocidos del detector (numeros pequeños sin porcentaje, coincidencias
numericas sin contexto, omisiones y contradicciones sin cifras). El objetivo
es que el resultado sea reproducible y quede documentado, no maquillar el
rendimiento del detector.

Uso:
    python scripts/evaluate_fidelity_checker.py
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from src.config import DEFAULT_CONFIG  # noqa: E402
from tests.fidelity_fixtures import FIXTURES, METRICS, evaluate_fixtures  # noqa: E402

OUTPUT_DIR = DEFAULT_CONFIG.output_dir


def _dataframe_to_markdown_table(df: pd.DataFrame) -> str:
    """Tabla markdown minima, sin depender de la libreria opcional tabulate."""
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    separator = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in df.itertuples(index=False)
    ]
    return "\n".join([header, separator, *rows])


def write_fidelity_checker_artifacts(
    result: dict, output_dir: Path = OUTPUT_DIR
) -> dict[str, Path]:
    """Escribe evaluacion_fidelity_checker.{csv,md} en `output_dir`.

    Separado de `main()` para que `run_pipeline.py` pueda reutilizarlo sin
    duplicar la logica de escritura.
    """
    confusion = result["confusion"]
    output_dir.mkdir(exist_ok=True)
    detalle_df = pd.DataFrame(result["detalle"])
    csv_path = output_dir / "evaluacion_fidelity_checker.csv"
    detalle_df.to_csv(csv_path, index=False)

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    md_lines = [
        "# Evaluacion del detector de fidelidad numerica del LLM",
        "",
        f"Generado: {stamp}",
        "",
        "Conjunto de prueba SINTETICO, escrito a mano (`tests/fidelity_fixtures.py`), "
        "no proviene de datos reales de alumnado ni de evaluacion humana. "
        f"Numero de textos de ejemplo: {len(FIXTURES)}.",
        "",
        "## Resultado agregado (a nivel de numero individual)",
        "",
        f"- Verdaderos positivos (cifra inventada, marcada correctamente): {confusion['tp']}",
        f"- Falsos positivos (cifra real, marcada por error): {confusion['fp']}",
        f"- Falsos negativos (cifra inventada, no detectada): {confusion['fn']}",
        f"- Verdaderos negativos (cifra real, no marcada): {confusion['tn']}",
        f"- Precision: {result['precision']}",
        f"- Recall: {result['recall']}",
        f"- F1: {result['f1']}",
        "",
        "Con solo 9 textos de ejemplo estos numeros son indicativos, no una "
        "validacion estadistica: no se afirma significancia con una muestra "
        "de este tamano.",
        "",
        "## Limitaciones documentadas (falsos negativos esperados por diseño)",
        "",
    ]
    for caso in result["falsos_negativos"]:
        fixture = next(f for f in FIXTURES if f["nombre"] == caso["fixture"])
        md_lines.append(f"- **{caso['fixture']}** (numero {caso['numero']}): {fixture.get('nota_limitacion', '')}")

    md_lines.extend(
        [
            "",
            "## Otras limitaciones no capturadas por la matriz de confusion",
            "",
            "Estos fixtures no contienen ningun numero, asi que el detector (que solo "
            "compara cifras) no puede evaluarlos aunque el contenido sea enganoso:",
            "",
        ]
    )
    for fixture in FIXTURES:
        if fixture.get("limitacion_esperada") and not fixture["numeros_inventados"]:
            md_lines.append(f"- **{fixture['nombre']}**: {fixture.get('nota_limitacion', '')}")

    md_lines.extend(
        [
            "",
            "## Detalle completo",
            "",
            _dataframe_to_markdown_table(detalle_df),
            "",
        ]
    )

    md_path = output_dir / "evaluacion_fidelity_checker.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    return {"csv": csv_path, "md": md_path}


def main() -> None:
    result = evaluate_fixtures(FIXTURES, METRICS)
    confusion = result["confusion"]

    print(f"Fixtures evaluados: {len(FIXTURES)}")
    print(f"Confusion (a nivel de numero individual): {confusion}")
    print(f"Precision: {result['precision']}  Recall: {result['recall']}  F1: {result['f1']}")
    print()
    print("Falsos negativos (numeros inventados que el detector NO marco):")
    for caso in result["falsos_negativos"]:
        print(f"  - fixture={caso['fixture']} numero={caso['numero']}")
    print("Falsos positivos (numeros reales marcados como no verificados):")
    for caso in result["falsos_positivos"]:
        print(f"  - fixture={caso['fixture']} numero={caso['numero']}")

    paths = write_fidelity_checker_artifacts(result)

    print()
    for label, path in paths.items():
        print(f"Guardado ({label}): {path}")


if __name__ == "__main__":
    main()
