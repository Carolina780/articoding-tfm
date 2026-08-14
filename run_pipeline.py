#!/usr/bin/env python
"""Punto de entrada unico y reproducible del pipeline (fase P1.3).

Ejecuta, en orden, todas las etapas deterministicas del proyecto (carga y
validación de datos, reconstruccion de intentos/sesiones, agregaciones y
desviaciones de navegacion respecto al currículo esperado, sistema de
calidad y señal de apoyo, arbol sustituto, modelo experimental de sesión
con LOSO/baselines/bootstrap/permutaciones, clustering, análisis de
sensibilidad y robustez, evaluación del detector de fidelidad del LLM), y
escribe los artefactos principales en `--output-dir` (por defecto
`outputs/`), junto con un informe de entorno y un manifiesto de la
ejecucion.

No inicia la app de Streamlit. No requiere Ollama: si no esta disponible (o
se pasa --skip-llm), el informe con IA se omite y se usa el informe
calculado con reglas, sin que la ejecucion falle.

Uso:
    python run_pipeline.py                        # pipeline completo (parametros oficiales)
    python run_pipeline.py --fast                  # comprobacion rapida (menos repeticiones)
    python run_pipeline.py --skip-llm              # sin intentar usar Ollama
    python run_pipeline.py --input otra_ruta.json --output-dir otra_carpeta
    python run_pipeline.py --seed 7 --n-bootstrap 500 --n-permutations 200

Tambien puede invocarse como `python -m scripts.run_pipeline` gracias al
modulo puente `scripts/run_pipeline.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import DEFAULT_CONFIG, FAST_CONFIG, PipelineConfig  # noqa: E402
from src.environment import (  # noqa: E402
    get_ollama_environment_info,
    get_python_environment_info,
    hash_dataframe,
    hash_file,
    hash_json_value,
)
from src.sensitivity import (  # noqa: E402
    run_clustering_robustness_analysis,
    run_threshold_sensitivity_analysis,
    run_weight_sensitivity_analysis,
)
from src.technical_report import build_technical_report_markdown, read_artifact_text  # noqa: E402
from src.xapi_report import (  # noqa: E402
    OllamaGenerateError,
    assemble_global_report_markdown,
    assign_attempts_to_sessions,
    build_attempts,
    build_block_summary,
    build_global_metrics,
    build_level_summary,
    build_navigation_deviation_analysis,
    build_non_consecutive_transition_audit,
    build_per_level,
    build_prompt_recomendaciones_clase,
    build_quality_by_block,
    build_quality_summary,
    build_session_progress,
    build_sessions,
    build_student_clustering,
    build_student_summary,
    build_support_ahp_weights,
    build_support_prediction_model,
    build_support_signal_dataset,
    check_llm_report_fidelity,
    generate_with_ollama,
    load_xapi_jsonl,
    markdown_to_html,
    markdown_to_pdf_bytes,
    prepare_events,
    render_deterministic_markdown,
    render_specific_global_recommendations_markdown,
    sanitize_llm_recommendations,
    validate_xapi_dataframe,
)

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from evaluate_fidelity_checker import write_fidelity_checker_artifacts  # noqa: E402
from evaluate_session_model import run_session_model_pipeline, write_session_model_artifacts  # noqa: E402
from run_sensitivity_analysis import (  # noqa: E402
    write_clustering_artifacts,
    write_combined_summary,
    write_threshold_sensitivity_artifacts,
    write_weight_sensitivity_artifacts,
)
from tests.fidelity_fixtures import FIXTURES, METRICS as FIDELITY_METRICS, evaluate_fixtures  # noqa: E402

PIPELINE_STAGES = [
    "carga_validacion",
    "reconstruccion_intentos_sesiones",
    "agregaciones",
    "calidad_senal_apoyo",
    "arbol_sustituto",
    "modelo_sesion",
    "clustering",
    "sensibilidad_robustez",
    "evaluacion_fidelidad_llm",
    "artefactos_principales",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline reproducible de extremo a extremo del proyecto.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", default=str(DEFAULT_CONFIG.input_path), help="Ruta al archivo de trazas xAPI (JSON Lines).")
    parser.add_argument("--output-dir", default=str(DEFAULT_CONFIG.output_dir), help="Carpeta donde escribir los artefactos.")
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG.seed, help="Semilla global.")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Usa repeticiones reducidas (bootstrap/permutaciones/Monte Carlo/clustering) "
        "para una comprobacion rapida. NO reproduce las cifras oficiales de outputs/.",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="No intenta generar texto con Ollama aunque este disponible; usa siempre el informe calculado con reglas.",
    )
    parser.add_argument("--n-bootstrap", type=int, default=None, help="Repeticiones de bootstrap del modelo de sesión (por defecto, el valor de la configuración elegida).")
    parser.add_argument("--n-permutations", type=int, default=None, help="Permutaciones del test de significancia del modelo de sesión.")
    parser.add_argument("--n-monte-carlo", type=int, default=None, help="Muestras Monte Carlo de sensibilidad de pesos.")
    parser.add_argument(
        "--skip-sensitivity",
        action="store_true",
        help="Omite el análisis de sensibilidad y robustez (util para una comprobacion todavia más rapida).",
    )
    return parser.parse_args(argv)


def build_config_from_args(args: argparse.Namespace) -> PipelineConfig:
    base = FAST_CONFIG if args.fast else DEFAULT_CONFIG
    overrides: dict[str, Any] = {
        "seed": args.seed,
        "input_path": Path(args.input),
        "output_dir": Path(args.output_dir),
    }
    if args.n_bootstrap is not None:
        overrides["n_bootstrap"] = args.n_bootstrap
    if args.n_permutations is not None:
        overrides["n_permutations"] = args.n_permutations
    if args.n_monte_carlo is not None:
        overrides["n_monte_carlo"] = args.n_monte_carlo
    return base.with_overrides(**overrides)


def _log(message: str) -> None:
    print(f"[run_pipeline] {message}")


def run_full_pipeline(
    config: PipelineConfig,
    skip_llm: bool = False,
    skip_sensitivity: bool = False,
) -> dict[str, Any]:
    """Ejecuta todas las etapas del pipeline y escribe los artefactos.

    Devuelve un diccionario con contadores, rutas de artefactos y estado,
    que `main()` usa para construir el manifiesto. Es la funcion que
    reutiliza `scripts/check_pipeline_reproducibility.py` para ejecutar el
    pipeline dos veces en el mismo proceso y comparar resultados.
    """
    config.output_dir.mkdir(parents=True, exist_ok=True)
    stages_completed: list[str] = []
    artifacts: dict[str, str] = {}
    numeric_hashes: dict[str, str] = {}
    llm_used = False
    llm_message = None

    # 1. Carga y validación --------------------------------------------------
    _log("1/10 Carga y validación de datos xAPI")
    df_raw = load_xapi_jsonl(config.input_path)
    validate_xapi_dataframe(df_raw)
    stages_completed.append("carga_validacion")

    # 2. Reconstruccion de intentos y sesiones -------------------------------
    _log("2/10 Reconstruccion de intentos y sesiones")
    df = prepare_events(df_raw)
    attempts, df_levels = build_attempts(df)
    sessions = build_sessions(df)
    attempts_with_sessions = assign_attempts_to_sessions(attempts, sessions)
    session_progress = build_session_progress(attempts_with_sessions)
    stages_completed.append("reconstruccion_intentos_sesiones")

    # 3. Agregaciones principales --------------------------------------------
    _log("3/10 Agregaciones por alumno, nivel y bloque")
    per_level = build_per_level(attempts, df_levels)
    resumen_alumno = build_student_summary(per_level)
    resumen_nivel = build_level_summary(per_level)
    resumen_bloque = build_block_summary(per_level)
    stages_completed.append("agregaciones")
    numeric_hashes["resumen_alumno"] = hash_dataframe(resumen_alumno)

    navigation_analysis = build_navigation_deviation_analysis(attempts)
    navigation_analysis["transiciones"].to_csv(config.output_dir / "navegacion_transiciones.csv", index=False)
    navigation_analysis["resumen_alumno"].to_csv(config.output_dir / "navegacion_resumen_alumno.csv", index=False)
    navigation_analysis["niveles_omitidos"].to_csv(config.output_dir / "navegacion_niveles_omitidos.csv", index=False)
    artifacts["navegacion_transiciones_csv"] = str(config.output_dir / "navegacion_transiciones.csv")
    artifacts["navegacion_resumen_alumno_csv"] = str(config.output_dir / "navegacion_resumen_alumno.csv")
    artifacts["navegacion_niveles_omitidos_csv"] = str(config.output_dir / "navegacion_niveles_omitidos.csv")
    numeric_hashes["navegacion_desviaciones"] = hash_dataframe(navigation_analysis["transiciones"])

    # Auditoria tecnica de las transiciones observadas hacia un nivel
    # posterior no consecutivo ("salto_adelante"): NO concluye que el alumno
    # se haya saltado niveles, solo reune los datos disponibles (sesion,
    # marcas de tiempo, niveles intermedios) para la revisión tecnica (ver
    # `build_non_consecutive_transition_audit`). Se guarda como artefacto
    # tecnico, no se muestra en el localhost del docente.
    non_consecutive_audit = build_non_consecutive_transition_audit(attempts_with_sessions)
    non_consecutive_audit.to_csv(
        config.output_dir / "navegacion_auditoria_transiciones_no_consecutivas.csv", index=False
    )
    artifacts["navegacion_auditoria_transiciones_no_consecutivas_csv"] = str(
        config.output_dir / "navegacion_auditoria_transiciones_no_consecutivas.csv"
    )

    # 4. Sistema de calidad y señal de apoyo ---------------------------------
    _log("4/10 Sistema de calidad y señal de apoyo (AHP)")
    quality = build_quality_summary(attempts, df_levels)
    quality_by_block = build_quality_by_block(attempts)
    support_dataset = build_support_signal_dataset(resumen_alumno)
    support_ahp = build_support_ahp_weights()
    stages_completed.append("calidad_senal_apoyo")
    numeric_hashes["senal_apoyo"] = hash_dataframe(support_dataset)

    # 5. Arbol sustituto de la regla ------------------------------------------
    _log("5/10 Arbol sustituto (destilacion) de la señal de apoyo")
    support_model = build_support_prediction_model(support_dataset, seed=config.seed)
    stages_completed.append("arbol_sustituto")
    numeric_hashes["arbol_sustituto"] = hash_json_value(support_model)

    # 6. Modelo experimental de sesión (LOSO + baselines + bootstrap + permutaciones)
    _log("6/10 Modelo experimental de sesión (Leave-One-Student-Out)")
    session_model_result, session_model_table = run_session_model_pipeline(
        data_path=config.input_path,
        seed=config.seed,
        n_boot=config.n_bootstrap,
        n_permutations=config.n_permutations,
    )
    if session_model_result is not None and session_model_result.get("estado") == "entrenado":
        paths = write_session_model_artifacts(
            session_model_result,
            session_model_table,
            config.input_path,
            output_dir=config.output_dir,
            n_boot=config.n_bootstrap,
            n_permutations=config.n_permutations,
        )
        artifacts.update({f"modelo_sesion_{k}": str(v) for k, v in paths.items()})
        numeric_hashes["modelo_sesion"] = hash_json_value(session_model_result)
    stages_completed.append("modelo_sesion")

    # 7. Clustering -----------------------------------------------------------
    _log("7/10 Clustering exploratorio de alumnos")
    student_clustering = build_student_clustering(resumen_alumno, random_state=config.seed)
    stages_completed.append("clustering")
    if student_clustering is not None:
        numeric_hashes["clustering_asignacion"] = hash_dataframe(student_clustering["resultado_clustering"])

    # 8. Sensibilidad y robustez -----------------------------------------------
    if not skip_sensitivity:
        _log("8/10 Análisis de sensibilidad y robustez")
        weight_result = run_weight_sensitivity_analysis(
            resumen_alumno,
            deltas=config.weight_deltas,
            n_monte_carlo=config.n_monte_carlo,
            concentration=config.mc_concentration,
            seed=config.seed,
        )
        threshold_result = run_threshold_sensitivity_analysis(
            resumen_alumno, low=config.threshold_low, high=config.threshold_high
        )
        clustering_robustness = run_clustering_robustness_analysis(
            resumen_alumno,
            seed=config.seed,
            n_perturbations=config.n_clustering_perturbations,
            n_seeds=config.n_clustering_seeds,
            noise_sd=config.clustering_noise_sd,
        )
        write_weight_sensitivity_artifacts(weight_result, output_dir=config.output_dir)
        write_threshold_sensitivity_artifacts(threshold_result, output_dir=config.output_dir)
        write_clustering_artifacts(clustering_robustness, output_dir=config.output_dir)
        write_combined_summary(
            weight_result, threshold_result, clustering_robustness, resumen_alumno,
            output_dir=config.output_dir,
        )
        numeric_hashes["sensibilidad_pesos"] = hash_json_value(
            weight_result["grid"].to_dict(orient="records")
        )
        numeric_hashes["sensibilidad_umbral"] = hash_json_value(
            threshold_result["grid"].to_dict(orient="records")
        )
        numeric_hashes["clustering_coasignacion"] = hash_dataframe(clustering_robustness["coasignacion"])
        stages_completed.append("sensibilidad_robustez")
    else:
        _log("8/10 Análisis de sensibilidad y robustez OMITIDO (--skip-sensitivity)")

    # 9. Evaluación del detector heuristico de fidelidad del LLM ---------------
    _log("9/10 Evaluación del detector de fidelidad numerica del LLM")
    fidelity_evaluation = evaluate_fixtures(FIXTURES, FIDELITY_METRICS)
    write_fidelity_checker_artifacts(fidelity_evaluation, output_dir=config.output_dir)
    stages_completed.append("evaluacion_fidelidad_llm")
    numeric_hashes["fidelity_checker"] = hash_json_value(fidelity_evaluation["confusion"])

    # 10. Artefactos principales (informe global determinista + opcional LLM) --
    _log("10/10 Generación de los artefactos principales")
    global_metrics = build_global_metrics(
        resumen_alumno=resumen_alumno,
        resumen_nivel=resumen_nivel,
        resumen_bloque=resumen_bloque,
        quality=quality,
        attempts=attempts,
        sessions=sessions,
        session_progress=session_progress,
        quality_by_block=quality_by_block,
    )
    deterministic_markdown = render_deterministic_markdown(global_metrics)
    (config.output_dir / "informe_global_clase.md").write_text(deterministic_markdown, encoding="utf-8")
    (config.output_dir / "informe_global_clase.html").write_text(
        markdown_to_html(deterministic_markdown, title="Informe global de clase"), encoding="utf-8"
    )
    artifacts["informe_global_md"] = str(config.output_dir / "informe_global_clase.md")
    artifacts["informe_global_html"] = str(config.output_dir / "informe_global_clase.html")

    ollama_info = get_ollama_environment_info(base_url=config.ollama_base_url, model=config.ollama_model)
    if not skip_llm and ollama_info["disponible"]:
        try:
            raw_recommendations = generate_with_ollama(
                build_prompt_recomendaciones_clase(global_metrics),
                model=config.ollama_model,
                temperature=config.ollama_temperature,
                num_predict=config.ollama_num_predict,
                seed=config.ollama_seed,
                timeout=config.ollama_timeout,
            )
            recommendations_body = sanitize_llm_recommendations(raw_recommendations)
            fidelity_of_report = check_llm_report_fidelity(recommendations_body, global_metrics)
            recommendations_markdown = (
                "## Recomendaciones generadas mediante IA local (Ollama)\n\n" + recommendations_body
            )
            llm_markdown = assemble_global_report_markdown(global_metrics, recommendations_markdown)
            (config.output_dir / "informe_global_clase_llm.md").write_text(llm_markdown, encoding="utf-8")
            artifacts["informe_global_llm_md"] = str(config.output_dir / "informe_global_clase_llm.md")
            llm_used = True
            llm_message = (
                f"Generado con Ollama ({config.ollama_model}); verificacion de fidelidad numerica de las "
                f"recomendaciones: {fidelity_of_report['pct_verificado']}% de las cifras detectadas "
                "coinciden con las métricas. Las métricas de cada seccion son siempre las deterministas; "
                "Ollama solo redacta las recomendaciones."
            )
        except OllamaGenerateError as exc:
            llm_message = f"Ollama disponible pero la generación fallo, se usa el informe determinista: {exc}"
    elif skip_llm:
        llm_message = "Omitido explicitamente con --skip-llm; se usa el informe determinista."
    else:
        llm_message = "Ollama no disponible en este entorno; se usa el informe determinista."
    stages_completed.append("artefactos_principales")

    periodo_inicio = None
    periodo_fin = None
    if "timestamp" in df.columns and df["timestamp"].notna().any():
        periodo_inicio = df["timestamp"].min().isoformat()
        periodo_fin = df["timestamp"].max().isoformat()

    return {
        "config": config,
        "stages_completed": stages_completed,
        "artifacts": artifacts,
        "numeric_hashes": numeric_hashes,
        "student_clustering": student_clustering,
        "periodo_inicio": periodo_inicio,
        "periodo_fin": periodo_fin,
        "counts": {
            "num_alumnos": int(resumen_alumno.shape[0]),
            "num_intentos": int(attempts.shape[0]),
            "num_sesiones": int(sessions.shape[0]),
            "num_niveles": int(resumen_nivel.shape[0]),
        },
        "ollama": {"info": ollama_info, "usado": llm_used, "mensaje": llm_message},
        "resultados_clave": {
            "modelo_sesion": (
                {
                    modelo["modelo"]: modelo["metricas"]["accuracy"]
                    for modelo in session_model_result.get("modelos", [])
                    if modelo.get("estado") == "evaluado"
                }
                if session_model_result and session_model_result.get("estado") == "entrenado"
                else None
            ),
            "clustering_k": student_clustering["numero_clusters_modelo"] if student_clustering else None,
            "fidelity_checker_f1": fidelity_evaluation["f1"],
        },
    }


def write_technical_report(output_dir: Path, result: dict[str, Any], manifest: dict[str, Any]) -> dict[str, str]:
    """Genera el informe técnico consolidado (Markdown, HTML y PDF) para los tutores.

    Lee los artefactos que las etapas anteriores ya escribieron en
    `output_dir` (no recalcula clustering, sensibilidad, modelo de sesión
    ni la evaluación del detector de fidelidad) y los combina con los
    contadores/periodo de esta misma ejecución. No se enlaza de forma
    destacada desde la interfaz docente: es un artefacto técnico aparte.
    """
    counts = result.get("counts") or {}
    markdown = build_technical_report_markdown(
        generated_at=manifest["fecha_hora_utc"],
        num_alumnos=counts.get("num_alumnos", 0),
        num_sesiones=counts.get("num_sesiones", 0),
        num_intentos=counts.get("num_intentos", 0),
        num_niveles=counts.get("num_niveles", 0),
        periodo_inicio=result.get("periodo_inicio"),
        periodo_fin=result.get("periodo_fin"),
        student_clustering=result.get("student_clustering"),
        clustering_robustez_md=read_artifact_text(output_dir / "clustering_robustez.md"),
        sensibilidad_pesos_md=read_artifact_text(output_dir / "sensibilidad_pesos.md"),
        sensibilidad_umbral_md=read_artifact_text(output_dir / "sensibilidad_umbral.md"),
        modelo_sesion_md=read_artifact_text(output_dir / "evaluacion_modelo_sesion.md"),
        fidelity_checker_md=read_artifact_text(output_dir / "evaluacion_fidelity_checker.md"),
        manifest=manifest,
        num_tests=None,
        platform_info=manifest.get("entorno", {}).get("sistema_operativo"),
        artifact_table=[
            ("informe_global_clase.md/.html/.pdf", "Informe docente global (determinista + recomendaciones IA)", "informe_global_clase.*"),
            ("informe_individual_<alumno>.pdf", "Informe docente individual por alumno: NO lo genera este pipeline CLI; se guarda aqui solo si se genera y se guarda desde Streamlit (unicamente el PDF)", "informe_individual_*.pdf"),
            ("clustering_robustez.md", "Robustez del clustering (semillas, perturbaciones, LOSO, PCA)", "clustering_robustez.md"),
            ("clustering_asignaciones.csv", "Asignación de cluster por alumno (identificador pseudonimizado)", "clustering_asignaciones.csv"),
            ("clustering_coasignacion.csv/.png", "Matriz de coasignación entre alumnos", "clustering_coasignacion.*"),
            ("sensibilidad_pesos.md", "Sensibilidad de la señal de apoyo a los pesos AHP (grid + Monte Carlo)", "sensibilidad_pesos.md"),
            ("sensibilidad_umbral.md", "Sensibilidad de la señal de apoyo al umbral operativo", "sensibilidad_umbral.md"),
            ("evaluacion_modelo_sesion.md/.csv/.json", "Modelo experimental de sesión (LOSO, baselines, bootstrap, permutaciones)", "evaluacion_modelo_sesion.*"),
            ("evaluacion_fidelity_checker.md/.csv", "Evaluación sintética del detector de fidelidad numérica del LLM", "evaluacion_fidelity_checker.*"),
            ("navegacion_transiciones.csv", "Transiciones observadas frente al orden de referencia del currículo", "navegacion_transiciones.csv"),
            (
                "navegacion_auditoria_transiciones_no_consecutivas.csv",
                "Auditoría técnica de las transiciones hacia un nivel posterior no consecutivo (sesión, marcas de tiempo, niveles intermedios; no concluye una causa)",
                "navegacion_auditoria_transiciones_no_consecutivas.csv",
            ),
            ("run_manifest.json", "Manifiesto de la ejecución (semilla, versiones, hashes, artefactos)", "run_manifest.json"),
            ("environment_info.json", "Información de entorno de ejecución (Python, paquetes, Ollama)", "environment_info.json"),
        ],
    )
    md_path = output_dir / "informe_tecnico_analisis.md"
    html_path = output_dir / "informe_tecnico_analisis.html"
    pdf_path = output_dir / "informe_tecnico_analisis.pdf"
    md_path.write_text(markdown, encoding="utf-8")
    html_path.write_text(markdown_to_html(markdown, title="Informe técnico de análisis"), encoding="utf-8")
    pdf_path.write_bytes(markdown_to_pdf_bytes(markdown, title="Informe técnico de análisis"))
    _log(f"Informe técnico consolidado: {md_path}, {html_path}, {pdf_path}")
    return {"md": str(md_path), "html": str(html_path), "pdf": str(pdf_path)}


def build_manifest(result: dict[str, Any], started_at: float, status: str, error: str | None = None) -> dict[str, Any]:
    config: PipelineConfig = result["config"]
    duration_s = round(time.time() - started_at, 2)
    return {
        "fecha_hora_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "estado": status,
        "error": error,
        "duracion_segundos": duration_s,
        "entrada": {
            "archivo": str(config.input_path),
            "hash_sha256": hash_file(config.input_path) if config.input_path.exists() else None,
        },
        "parametros": {
            "seed": config.seed,
            "n_bootstrap": config.n_bootstrap,
            "n_permutations": config.n_permutations,
            "n_monte_carlo": config.n_monte_carlo,
            "mc_concentration": config.mc_concentration,
            "weight_deltas": list(config.weight_deltas),
            "threshold_low": config.threshold_low,
            "threshold_high": config.threshold_high,
            "n_clustering_perturbations": config.n_clustering_perturbations,
            "n_clustering_seeds": config.n_clustering_seeds,
            "clustering_noise_sd": config.clustering_noise_sd,
            "ollama_model": config.ollama_model,
            "ollama_temperature": config.ollama_temperature,
        },
        "entorno": get_python_environment_info(),
        "conteos": result.get("counts"),
        "etapas_completadas": result.get("stages_completed"),
        "etapas_totales": PIPELINE_STAGES,
        "artefactos_generados": result.get("artifacts"),
        "hashes_artefactos_numericos": result.get("numeric_hashes"),
        "ollama": result.get("ollama"),
        "resultados_clave": result.get("resultados_clave"),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = build_config_from_args(args)
    started_at = time.time()

    _log(f"Configuración: seed={config.seed} fast={args.fast} skip_llm={args.skip_llm} entrada={config.input_path}")

    try:
        result = run_full_pipeline(config, skip_llm=args.skip_llm, skip_sensitivity=args.skip_sensitivity)
        status = "ok"
        error = None
    except Exception as exc:  # noqa: BLE001 - se documenta en el manifiesto y se relanza
        status = "error"
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        result = {
            "config": config,
            "stages_completed": [],
            "artifacts": {},
            "numeric_hashes": {},
            "counts": None,
            "ollama": None,
            "resultados_clave": None,
        }
        manifest = build_manifest(result, started_at, status, error)
        config.output_dir.mkdir(parents=True, exist_ok=True)
        (config.output_dir / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        _log(f"ERROR: {error}")
        return 1

    manifest = build_manifest(result, started_at, status, error)
    manifest_path = config.output_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    environment_path = config.output_dir / "environment_info.json"
    environment_path.write_text(
        json.dumps(manifest["entorno"] | {"ollama": result["ollama"]["info"]}, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    write_technical_report(config.output_dir, result, manifest)

    _log(f"Completado en {manifest['duracion_segundos']}s. Manifiesto: {manifest_path}")
    _log(f"Ollama: {result['ollama']['mensaje']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
