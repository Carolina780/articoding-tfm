from __future__ import annotations

import argparse

from src.config import DEFAULT_CONFIG
from src.xapi_report import (
    OllamaGenerateError,
    assemble_global_report_markdown,
    assemble_individual_report_markdown,
    assign_attempts_to_sessions,
    build_attempts,
    build_global_report,
    build_individual_metrics,
    build_per_level,
    build_prompt_recomendaciones_alumno,
    build_prompt_recomendaciones_clase,
    build_session_progress,
    build_sessions,
    build_student_clustering,
    build_student_summary,
    check_llm_report_fidelity,
    generate_with_ollama,
    load_xapi_jsonl,
    prepare_events,
    render_deterministic_individual_markdown,
    sanitize_llm_recommendations,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Previsualiza informes Articoding xAPI por terminal."
    )
    parser.add_argument("--data", default=str(DEFAULT_CONFIG.input_path))
    parser.add_argument("--type", choices=["global", "individual"], default="individual")
    parser.add_argument("--student", help="Código del alumno para informes individuales.")
    parser.add_argument("--ai", action="store_true", help="Usa Ollama.")
    parser.add_argument("--model", default=DEFAULT_CONFIG.ollama_model, help="Modelo de Ollama.")
    parser.add_argument("--list-students", action="store_true")
    return parser.parse_args()


def build_individual_context(df_raw, student_id: str) -> tuple[dict, object, object]:
    df = prepare_events(df_raw)
    attempts, df_levels = build_attempts(df)
    sessions = build_sessions(df)
    attempts_with_sessions = assign_attempts_to_sessions(attempts, sessions)
    session_progress = build_session_progress(attempts_with_sessions)
    per_level = build_per_level(attempts, df_levels)
    resumen_alumno = build_student_summary(per_level)
    student_clustering = build_student_clustering(resumen_alumno)
    metrics = build_individual_metrics(
        student_id=student_id,
        resumen_alumno=resumen_alumno,
        per_level=per_level,
        attempts=attempts,
        df_levels=df_levels,
        session_progress=session_progress,
        student_clustering=student_clustering,
    )
    return (
        metrics,
        resumen_alumno[resumen_alumno["student_id"].eq(student_id)].copy(),
        per_level[per_level["student_id"].eq(student_id)].copy(),
    )


def render_global(df_raw, model: str, use_ai: bool) -> tuple[str, str]:
    report = build_global_report(df_raw, generate_pdf=False)
    if not use_ai:
        return "Informe generado sin Ollama.", report.markdown

    try:
        raw_recommendations = generate_with_ollama(
            build_prompt_recomendaciones_clase(report.metrics),
            model=model,
            timeout=(10, 240),
            num_predict=450,
        )
    except OllamaGenerateError as exc:
        return f"Ollama fallo; usando informe calculado. Detalle: {exc}", report.markdown

    recommendations_body = sanitize_llm_recommendations(raw_recommendations)
    fidelity = check_llm_report_fidelity(recommendations_body, report.metrics)
    recommendations_markdown = (
        "## Recomendaciones generadas mediante IA local (Ollama)\n\n" + recommendations_body
    )
    markdown = assemble_global_report_markdown(report.metrics, recommendations_markdown)
    message = f"Informe generado con Ollama (verificacion de cifras: {fidelity['pct_verificado']}%)."
    return message, markdown


def render_individual(df_raw, student_id: str, model: str, use_ai: bool) -> tuple[str, str]:
    metrics, _, _ = build_individual_context(df_raw, student_id)
    if not use_ai:
        return "Informe generado sin Ollama.", render_deterministic_individual_markdown(metrics)

    try:
        raw_recommendations = generate_with_ollama(
            build_prompt_recomendaciones_alumno(metrics),
            model=model,
            timeout=(10, 240),
            num_predict=450,
        )
    except OllamaGenerateError as exc:
        return (
            f"Ollama fallo; usando informe calculado. Detalle: {exc}",
            render_deterministic_individual_markdown(metrics),
        )

    recommendations_body = sanitize_llm_recommendations(raw_recommendations)
    fidelity = check_llm_report_fidelity(recommendations_body, metrics)
    recommendations_markdown = (
        "## Recomendaciones generadas mediante IA local (Ollama)\n\n" + recommendations_body
    )
    markdown = assemble_individual_report_markdown(metrics, recommendations_markdown)
    message = f"Informe generado con Ollama (verificacion de cifras: {fidelity['pct_verificado']}%)."
    return message, markdown


def main() -> None:
    args = parse_args()
    df_raw = load_xapi_jsonl(args.data)
    global_report = build_global_report(df_raw, generate_pdf=False)
    student_ids = global_report.resumen_alumno["student_id"].astype(str).tolist()

    if args.list_students:
        print("\n".join(student_ids))
        return

    if args.type == "global":
        message, markdown = render_global(df_raw, args.model, args.ai)
    else:
        student_id = args.student or student_ids[0]
        message, markdown = render_individual(df_raw, student_id, args.model, args.ai)

    print(message)
    print()
    print(markdown)


if __name__ == "__main__":
    main()
