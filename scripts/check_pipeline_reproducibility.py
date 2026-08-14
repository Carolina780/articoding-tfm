"""Comprobacion automatica de reproducibilidad del pipeline (fase P1.3).

Dos comprobaciones:

1. Misma semilla, dos ejecuciones: los hashes de los artefactos numericos
   principales (agregaciones, señal de apoyo, arbol sustituto, modelo de
   sesion -metricas y matriz de confusion out-of-fold-, asignaciones de
   clustering, resultados de sensibilidad de pesos/umbral, matriz de
   coasignacion, evaluacion del detector de fidelidad) deben coincidir
   exactamente.

2. Aislamiento de semilla: con dos semillas distintas, los componentes que
   NO dependen de ningun proceso aleatorio (agregaciones, señal de apoyo,
   sensibilidad del umbral, evaluacion del detector de fidelidad) deben
   seguir coincidiendo; los componentes con aleatoriedad (arbol sustituto,
   modelo de sesion, clustering, sensibilidad de pesos/clustering) pueden
   cambiar (no se exige que cambien, solo se permite y se informa).

No compara PNG/HTML/PDF ni texto generado por LLM (ver README: la
redaccion del LLM no se considera parte de la reproducibilidad numerica).
Usa siempre --skip-llm para no depender de que Ollama este disponible ni
introducir su variabilidad en la comprobacion.

Por defecto usa repeticiones reducidas (equivalentes a --fast en
run_pipeline.py) porque la propiedad que se comprueba (coincidencia exacta)
no depende de cuantas repeticiones se usen; con --full se ejecuta con los
parametros oficiales (mucho mas lento: 4 ejecuciones completas del pipeline).

Uso:
    python scripts/check_pipeline_reproducibility.py
    python scripts/check_pipeline_reproducibility.py --full
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import DEFAULT_CONFIG, FAST_CONFIG, PipelineConfig  # noqa: E402

import run_pipeline  # noqa: E402

# Artefactos que NO dependen de ningun proceso aleatorio: deben coincidir
# incluso al cambiar la semilla.
SEED_INDEPENDENT_KEYS = [
    "resumen_alumno",
    "senal_apoyo",
    "sensibilidad_umbral",
    "fidelity_checker",
    "navegacion_desviaciones",
]

# Artefactos con algun componente aleatorio (KMeans, arboles, bootstrap,
# permutaciones, Monte Carlo): pueden cambiar al cambiar la semilla, no se
# exige que lo hagan.
SEED_DEPENDENT_KEYS = [
    "arbol_sustituto",
    "modelo_sesion",
    "clustering_asignacion",
    "sensibilidad_pesos",
    "clustering_coasignacion",
]


def _run(config: PipelineConfig, output_dir: Path) -> dict[str, Any]:
    cfg = config.with_overrides(output_dir=output_dir)
    return run_pipeline.run_full_pipeline(cfg, skip_llm=True, skip_sensitivity=False)


def check_same_seed_reproducibility(base_config: PipelineConfig, tmp_root: Path) -> list[str]:
    result_a = _run(base_config, tmp_root / "misma_semilla_a")
    result_b = _run(base_config, tmp_root / "misma_semilla_b")
    hashes_a = result_a["numeric_hashes"]
    hashes_b = result_b["numeric_hashes"]

    mismatches = []
    for key in sorted(set(hashes_a) | set(hashes_b)):
        if hashes_a.get(key) != hashes_b.get(key):
            mismatches.append(
                f"{key}: difiere entre dos ejecuciones con la MISMA semilla "
                f"({hashes_a.get(key)} != {hashes_b.get(key)})"
            )
    return mismatches


def check_seed_isolation(base_config: PipelineConfig, tmp_root: Path) -> tuple[list[str], dict, dict]:
    config_a = base_config.with_overrides(seed=base_config.seed)
    config_b = base_config.with_overrides(seed=base_config.seed + 1)
    result_a = _run(config_a, tmp_root / "semilla_a")
    result_b = _run(config_b, tmp_root / "semilla_b")
    hashes_a = result_a["numeric_hashes"]
    hashes_b = result_b["numeric_hashes"]

    mismatches = []
    for key in SEED_INDEPENDENT_KEYS:
        if hashes_a.get(key) != hashes_b.get(key):
            mismatches.append(
                f"{key}: cambia al cambiar la semilla, pero es un componente "
                "que NO deberia depender de ella"
            )
    return mismatches, hashes_a, hashes_b


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Usa los parametros oficiales (DEFAULT_CONFIG) en vez de la version reducida. Mucho mas lento (4 ejecuciones completas).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    base_config = DEFAULT_CONFIG if args.full else FAST_CONFIG

    tmp_dir = tempfile.mkdtemp(prefix="repro_check_")
    tmp_root = Path(tmp_dir)
    try:
        print("1) Comprobando reproducibilidad con la misma semilla (dos ejecuciones completas)...")
        mismatches_same = check_same_seed_reproducibility(base_config, tmp_root)

        print("2) Comprobando aislamiento de semilla (componentes que no deberian depender de ella)...")
        mismatches_seed, hashes_a, hashes_b = check_seed_isolation(base_config, tmp_root)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print()
    if mismatches_same:
        print(f"FALLO en reproducibilidad con misma semilla ({len(mismatches_same)} divergencias):")
        for mismatch in mismatches_same:
            print(f"  - {mismatch}")
    else:
        print("OK: misma semilla -> resultados identicos en todos los artefactos numericos comparados.")

    print()
    if mismatches_seed:
        print(f"FALLO en aislamiento de semilla ({len(mismatches_seed)} divergencias):")
        for mismatch in mismatches_seed:
            print(f"  - {mismatch}")
    else:
        print("OK: los componentes sin aleatoriedad no cambian al cambiar la semilla.")

    print()
    print("Componentes con aleatoriedad (informativo, pueden coincidir o no entre semillas):")
    for key in SEED_DEPENDENT_KEYS:
        estado = "igual" if hashes_a.get(key) == hashes_b.get(key) else "distinto"
        print(f"  - {key}: {estado}")

    ok = not mismatches_same and not mismatches_seed
    print()
    print("RESULTADO: OK" if ok else "RESULTADO: FALLO")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
