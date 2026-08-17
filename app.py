from __future__ import annotations

import time
from contextlib import contextmanager
from html import escape
from io import BytesIO
from datetime import date, datetime
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.xapi_report import (
    IndividualReport,
    OllamaConnectionError,
    OllamaGenerateError,
    OllamaTimeoutError,
    RecommendationCandidate,
    _format_es_decimal,
    _render_candidate_fallback_sentence,
    assemble_global_report_markdown,
    assemble_individual_report_markdown,
    assign_attempts_to_sessions,
    build_global_metrics,
    build_global_report,
    build_individual_metrics,
    build_prompt_recomendacion_reescritura,
    build_prompt_recomendaciones_alumno,
    build_prompt_recomendaciones_clase,
    build_support_ahp_weights,
    build_block_summary,
    build_level_summary,
    build_per_level,
    build_session_progress,
    build_sessions,
    build_attempts,
    build_student_clustering,
    build_student_summary,
    check_llm_report_fidelity,
    contains_disallowed_quantitative_figures,
    contains_unjustified_clustering_reference,
    extract_rewrite_recomendacion,
    find_linguistic_violations,
    find_rewrite_violations,
    find_semantic_structure_violations,
    generate_with_ollama,
    global_report_to_pdf_bytes,
    individual_report_to_pdf_bytes,
    insert_generation_status_message,
    load_xapi_jsonl,
    markdown_to_html,
    prepare_events,
    qualitative_support_reasons,
    recommendation_origin_message,
    render_deterministic_individual_markdown,
    render_deterministic_markdown,
    render_global_progress_observed_section,
    render_global_summary_section,
    render_individual_summary_section,
    sanitize_llm_recommendations,
    _RECOMENDACION_JSON_SCHEMA,
)
from src.teacher_evidence import (
    _FAILED_RETRY_LIMITATION,
    _IMPROVEMENT_INTENT_LIMITATION,
    _NO_CHANGE_LIMITATION,
    build_teacher_evidence,
    get_student_evidence,
)
from src.teacher_evidence_selection import (
    MAX_LEVELS_TO_REVIEW as MAX_INDIVIDUAL_LEVELS_TO_REVIEW,
    MAX_PROCESS_EVIDENCES,
    MAX_PROGRESS_OBSERVED,
)
from src.group_teacher_evidence import (
    MAX_CATEGORIES_TO_REVIEW,
    MAX_GROUP_PATTERNS,
    MAX_LEVELS_TO_REVIEW as MAX_GROUP_LEVELS_TO_REVIEW,
)
from src.teacher_recommendations import (
    MAX_GROUP_RECOMMENDATIONS,
    MAX_INDIVIDUAL_RECOMMENDATIONS,
    format_limitation_sentence,
)
from src.config import DEFAULT_CONFIG
from src.ollama_runtime import (
    OllamaRuntimeConfig,
    available_ram_gb,
    get_ollama_runtime_config,
    is_local_ollama_host,
)


# Rutas centralizadas en src/config.py (DEFAULT_CONFIG), para que app.py, los
# scripts de scripts/ y el notebook usen los mismos valores por defecto. La
# configuracion de Ollama (modelo, servidor, umbral de memoria, keep_alive)
# se resuelve en tiempo de ejecucion mediante `get_ollama_runtime_config`
# (ver `src/ollama_runtime.py`), para que las variables de entorno
# OLLAMA_MODEL/OLLAMA_BASE_URL/OLLAMA_MIN_AVAILABLE_RAM_GB/OLLAMA_KEEP_ALIVE
# tengan efecto sin modificar el codigo.
DATA_PATH = DEFAULT_CONFIG.input_path
OUTPUTS_DIR = DEFAULT_CONFIG.output_dir


st.set_page_config(
    page_title="Informes Articoding xAPI",
    layout="wide",
)


@contextmanager
def _generation_guard(flag_name: str):
    """Bloquea el botón correspondiente durante una generación real y libera

    siempre la bandera de `session_state.en_curso` al terminar, tanto si el
    bloque termina bien como si lanza una excepción (incluida una
    interrupción de Streamlit al iniciarse una nueva ejecución del script:
    `finally` se ejecuta igualmente). Antes, cada botón repetía su propio
    `try/finally` alrededor de la bandera; centralizarlo aquí evita que un
    tercer botón se añada algún día sin ese `finally` y quede bloqueado de
    forma permanente hasta recargar la página.
    """
    st.session_state.en_curso[flag_name] = True
    try:
        yield
    finally:
        st.session_state.en_curso[flag_name] = False


def main() -> None:
    st.title("Informes Articoding xAPI")

    # Configuracion de Ollama resuelta en cada ejecucion del script (Streamlit
    # vuelve a ejecutar `main()` en cada interaccion): un cambio en las
    # variables de entorno OLLAMA_* se recoge sin reiniciar la aplicacion.
    runtime_config = get_ollama_runtime_config()

    with st.sidebar:
        st.header("Datos")
        uploaded_file = st.file_uploader(
            "Subir archivo de datos xAPI",
            type=["json", "jsonl"],
            help="Puedes arrastrar aqui un archivo .json/.jsonl desde tu ordenador o pulsar Browse files para buscarlo.",
        )
        use_default = st.checkbox(
            "Usar el archivo del proyecto: data/raw/traces.json",
            value=uploaded_file is None and DATA_PATH.exists(),
            disabled=uploaded_file is not None,
        )

        st.header("Informe")
        fecha_informe = st.date_input(
            "Fecha del informe",
            value=date.today(),
            help=(
                "Fecha que se mostrará en la cabecera del informe y se usará en el nombre del "
                "PDF. Puedes cambiarla; la fecha elegida queda asociada al informe en el momento "
                "de generarlo, incluso si el PDF se crea más tarde."
            ),
        )

        st.header("Texto del informe")
        use_ai_text = st.checkbox(
            "Usar un modelo de lenguaje para redactar las recomendaciones",
            value=False,
            help=(
                "Se utilizará el modelo disponible en el servidor Ollama configurado. Si no está "
                "disponible o alguna respuesta no supera la validación, se utilizará el método de "
                "respaldo basado en métricas."
            ),
        )
        st.caption(
            "Modo recomendado: informe calculado. Activa esta opción solo si quieres "
            "que un modelo de lenguaje reescriba parte del texto."
        )

        st.header("Señal de apoyo")
        st.caption(
            "Combina varios indicadores del alumno (progreso, intentos, fluidez, niveles "
            "pendientes) mediante pesos configurables, para orientar qué casos conviene revisar "
            "antes. Es una orientación, no un diagnóstico."
        )
        ahp_weights_info = build_support_ahp_weights()
        support_weight_mode = st.radio(
            "Ponderación de criterios",
            ["Pesos AHP recomendados", "Personalizar pesos docentes"],
            help=(
                "Los pesos AHP usan una matriz de comparación por pares ya calculada. "
                "La personalización permite ajustar la importancia relativa con sliders; los "
                "cuatro pesos se normalizan siempre en conjunto (nunca por separado)."
            ),
            key="support_weight_mode",
        )
        custom_support_weights = None
        if support_weight_mode == "Personalizar pesos docentes":
            st.caption(
                "Ajusta la importancia relativa de cada indicador. Los cuatro valores se "
                "normalizan siempre en conjunto: lo que importa es la proporción entre ellos, no "
                "cada número por separado como si fuera un límite independiente."
            )
            raw_weights = {
                "bajo_progreso": st.slider(
                    "Progreso por debajo de la media",
                    min_value=0,
                    max_value=100,
                    value=36,
                    step=1,
                    key="w_bajo_progreso",
                ),
                "muchos_intentos": st.slider(
                    "Más intentos que la mediana",
                    min_value=0,
                    max_value=100,
                    value=33,
                    step=1,
                    key="w_muchos_intentos",
                ),
                "baja_fluidez": st.slider(
                    "Menos niveles al primer intento",
                    min_value=0,
                    max_value=100,
                    value=19,
                    step=1,
                    key="w_baja_fluidez",
                ),
                "tiene_pendientes": st.slider(
                    "Niveles pendientes",
                    min_value=0,
                    max_value=100,
                    value=12,
                    step=1,
                    key="w_tiene_pendientes",
                ),
            }
            total_raw = sum(raw_weights.values())
            if total_raw == 0:
                st.warning("Asigna al menos un peso mayor que 0 para personalizar la señal.")
            else:
                custom_support_weights = raw_weights
                normalizados = " · ".join(
                    f"{ahp_weights_info['etiquetas'][criterio]} {round(100 * valor / total_raw)}%"
                    for criterio, valor in raw_weights.items()
                )
                st.caption(f"Pesos normalizados: {normalizados}.")
        else:
            actuales = " · ".join(
                f"{ahp_weights_info['etiquetas'][criterio]} {round(100 * peso)}%"
                for criterio, peso in ahp_weights_info["pesos"].items()
            )
            st.caption(f"Pesos actuales (AHP): {actuales}.")

        # Barrido de usabilidad (sección 3): el detalle técnico completo
        # (matriz de comparación, ratio de consistencia) se movió al cuerpo
        # principal, sección "Detalle técnico" al final de la página
        # (ver más abajo, tras el bloque de informes individuales), cerrado
        # por defecto: la barra lateral conserva solo el resumen compacto
        # de arriba.

        st.header("Salida")
        save_outputs = st.checkbox("Guardar copia en outputs/", value=True)
        generate_pdf = st.checkbox(
            "Generar también el PDF al crear el informe",
            value=False,
            help=(
                "Desactivarlo reduce el tiempo inicial de generación. Podrás crear el PDF más "
                "tarde con el botón «Generar PDF de este informe», a partir del informe ya "
                "generado y sin volver a generar las recomendaciones con Ollama."
            ),
        )

    if uploaded_file is None and not use_default:
        st.info("Sube un archivo .json/.jsonl o marca la opcion para usar el archivo local del proyecto.")
        return

    # Barrido de usabilidad (secciones 1 y 2): qué dataset está activo ahora
    # mismo no quedaba visible en ningún sitio del cuerpo principal. Se lee
    # una copia en memoria del archivo subido (`BytesIO(uploaded_file.getvalue())`)
    # para no consumir el cursor del `UploadedFile` original, que se vuelve a
    # leer más abajo (`load_uploaded_or_default`) al generar un informe real:
    # un `UploadedFile` es un flujo de un solo uso, y ambas lecturas ocurren
    # en la misma ejecución del script cuando se pulsa un botón. No se
    # guarda ninguna copia del archivo más allá de esta ejecución (nada
    # nuevo persiste tras un refresh: sigue siendo el comportamiento propio
    # de Streamlit).
    # No se usa `return` si falla esta lectura: es solo una vista previa
    # (banner + selector de alumno). Antes, un fallo al generar un informe
    # concreto solo mostraba un error junto al botón pulsado y el resto de
    # la página seguía usable (cada botón tiene su propio try/except más
    # abajo); esta vista previa debe degradarse igual, sin cortar toda la
    # página, para no romper esa misma resiliencia.
    dataset_label = uploaded_file.name if uploaded_file is not None else DATA_PATH.name
    alumnos_detectados: list[str] = []
    try:
        dataset_source = BytesIO(uploaded_file.getvalue()) if uploaded_file is not None else DATA_PATH
        df_dataset_preview = load_xapi_jsonl(dataset_source)
        alumnos_detectados = sorted(prepare_events(df_dataset_preview)["student_id"].astype(str).unique().tolist())
        st.info(
            f"**Datos activos:** {dataset_label} · {_format_es_int(len(alumnos_detectados))} alumnos · "
            f"{_format_es_int(len(df_dataset_preview))} statements"
        )

        # Si el dataset activo cambia (otro archivo, u otro contenido con el
        # mismo nombre), se limpian los informes generados con el dataset
        # anterior: de lo contrario quedaría un informe antiguo mostrado
        # debajo de un banner de "Datos activos" ya actualizado.
        active_dataset_key = (
            dataset_label,
            uploaded_file.size if uploaded_file is not None else None,
            len(df_dataset_preview),
            tuple(alumnos_detectados),
        )
        previous_dataset_key = st.session_state.get("active_dataset_key")
        if _dataset_key_changed(previous_dataset_key, active_dataset_key):
            for key in ("global_report", "individual_report", "all_individual_reports"):
                st.session_state.pop(key, None)
        st.session_state["active_dataset_key"] = active_dataset_key
    except Exception as exc:
        st.warning(
            f"No se ha podido leer «{dataset_label}» todavía: {exc}. Puedes intentar generar un "
            "informe de todos modos; si el archivo no es válido, el error se mostrará ahí."
        )

    # Protección frente a pulsaciones repetidas: mientras una generación está en
    # curso, el botón correspondiente se deshabilita (ver `disabled=` más abajo) y,
    # aunque un clic llegara a colarse antes de que se repinte, esta bandera de
    # `session_state` impide una segunda llamada real a Ollama para el mismo botón.
    # Los informes generados tambien se guardan en `session_state` para que no
    # desaparezcan de la pantalla si el usuario interactua con otro control (p.ej.
    # una casilla) y Streamlit vuelve a ejecutar el script sin que se haya pulsado
    # de nuevo el botón: sin esto, un rerender cualquiera "olvidaba" el resultado.
    if "en_curso" not in st.session_state:
        st.session_state.en_curso = {"global": False, "individual": False, "todos": False}

    global_spinner_msg = (
        "Generando recomendaciones con un modelo de lenguaje; puede tardar varios minutos "
        "(incluye un reintento automático si la primera respuesta no es válida). No cierres "
        "ni recargues la página: el proceso sigue activo."
        if use_ai_text
        else "Calculando métricas e informe..."
    )

    st.subheader("Informe global de clase")
    generar_global = st.button(
        "Generar informe global",
        type="primary",
        disabled=st.session_state.en_curso["global"],
        key="btn_generar_global",
    )
    if generar_global and not st.session_state.en_curso["global"]:
        with _generation_guard("global"):
            with st.spinner(global_spinner_msg):
                try:
                    df_raw = load_uploaded_or_default(uploaded_file, use_default)
                    report = create_global_report(
                        df_raw,
                        model=runtime_config.model,
                        use_ai_text=use_ai_text,
                        generate_pdf=generate_pdf,
                        support_weights=custom_support_weights,
                        support_weight_mode=(
                            "personalizado"
                            if support_weight_mode == "Personalizar pesos docentes"
                            else "ahp"
                        ),
                        runtime_config=runtime_config,
                        fecha=fecha_informe,
                    )
                    if save_outputs and report.pdf:
                        save_report_files(
                            report.pdf,
                            filename_base="informe_global_clase",
                            title="Informe global de clase",
                        )
                except Exception as exc:
                    st.error(f"No se ha podido generar el informe: {exc}")
                    report = None

            if report is not None:
                st.session_state["global_report"] = report

    if st.session_state.get("global_report") is not None:
        show_global_report(st.session_state["global_report"])

    st.divider()
    st.subheader("Informe individual de alumno")
    # Barrido de usabilidad (sección 2): selector buscable a partir de los
    # alumnos detectados en el dataset activo (`alumnos_detectados`, calculado
    # más arriba junto al banner de "Datos activos"), en vez de escribir el
    # código a mano. `st.selectbox` ya es buscable por teclado en Streamlit.
    # Se mantiene un campo manual como alternativa secundaria (colapsado),
    # por si el identificador exacto no aparece en la lista detectada.
    selected_student_id = st.selectbox(
        "Seleccionar alumno",
        options=alumnos_detectados,
        index=None,
        placeholder="Elige un alumno del dataset activo...",
        help="Alumnos detectados en el dataset activo (actor.account.name dentro de las trazas xAPI).",
    )
    with st.expander("Introducir el identificador manualmente (alternativa)"):
        manual_student_id = st.text_input(
            "Nombre o código del alumno",
            placeholder="Ejemplo: alumno_01",
            help="Usa esto solo si el identificador que buscas no aparece en el selector de arriba.",
        )
    student_id = selected_student_id or manual_student_id.strip()

    individual_spinner_msg = (
        "Generando recomendaciones con un modelo de lenguaje; puede tardar varios minutos "
        "(incluye un reintento automático si la primera respuesta no es válida). No cierres "
        "ni recargues la página: el proceso sigue activo."
        if use_ai_text
        else "Calculando métricas e informe individual..."
    )

    generar_individual = st.button(
        "Generar informe individual",
        disabled=st.session_state.en_curso["individual"],
        key="btn_generar_individual",
    )
    if generar_individual and not st.session_state.en_curso["individual"]:
        if not student_id.strip():
            # No se usa `return` aquí: cortaría el resto de la página (el
            # botón "Generar todos los informes individuales", las
            # descargas y cualquier informe global ya generado) solo porque
            # este campo estaba vacío.
            st.warning("Selecciona un alumno de la lista, o escribe su identificador manualmente.")
        else:
            with _generation_guard("individual"):
                with st.spinner(individual_spinner_msg):
                    try:
                        df_raw = load_uploaded_or_default(uploaded_file, use_default)
                        report = create_individual_report(
                            df_raw,
                            student_id=student_id.strip(),
                            model=runtime_config.model,
                            use_ai_text=use_ai_text,
                            generate_pdf=generate_pdf,
                            support_weights=custom_support_weights,
                            runtime_config=runtime_config,
                            fecha=fecha_informe,
                        )
                        if save_outputs and report.pdf:
                            save_report_files(
                                report.pdf,
                                filename_base=f"informe_individual_{safe_filename(student_id)}",
                                title=f"Informe individual {student_id}",
                            )
                    except Exception as exc:
                        st.error(f"No se ha podido generar el informe individual: {exc}")
                        report = None

                if report is not None:
                    st.session_state["individual_report"] = report

    displayed_report = st.session_state.get("individual_report")
    if displayed_report is not None:
        shown_student_id = displayed_report.metrics.get("student_id")
        if student_id.strip() and student_id.strip() != shown_student_id:
            st.info(
                f"Se muestra el informe ya generado para «{shown_student_id}». Pulsa «Generar "
                f"informe individual» para actualizarlo a «{student_id.strip()}»."
            )
        show_individual_report(displayed_report)

    generar_todos = st.button(
        "Generar todos los informes individuales",
        disabled=st.session_state.en_curso["todos"],
        key="btn_generar_todos",
    )
    if generar_todos and not st.session_state.en_curso["todos"]:
        with _generation_guard("todos"):
            todos_spinner_msg = (
                "Generando todos los informes individuales con un modelo de lenguaje; con varios "
                "alumnos puede tardar bastantes minutos (un reintento automático por alumno como "
                "máximo). No cierres ni recargues la página."
                if use_ai_text
                else "Generando informes individuales..."
            )
            with st.spinner(todos_spinner_msg):
                try:
                    df_raw = load_uploaded_or_default(uploaded_file, use_default)
                    reports = create_all_individual_reports(
                        df_raw,
                        model=runtime_config.model,
                        use_ai_text=use_ai_text,
                        generate_pdf=generate_pdf,
                        support_weights=custom_support_weights,
                        runtime_config=runtime_config,
                        fecha=fecha_informe,
                    )
                    if save_outputs and generate_pdf:
                        for report in reports:
                            save_report_files(
                                report.pdf,
                                filename_base=f"informe_individual_{safe_filename(report.metrics['student_id'])}",
                                title=f"Informe individual {report.metrics['student_id']}",
                            )
                except Exception as exc:
                    st.error(f"No se han podido generar todos los informes individuales: {exc}")
                    reports = None

            if reports is not None:
                st.session_state["all_individual_reports"] = reports

    all_reports = st.session_state.get("all_individual_reports")
    if all_reports is not None:
        st.success(f"Se han generado {len(all_reports)} informes individuales.")
        if not all(report.pdf for report in all_reports):
            if st.button("Generar PDF de todos los informes", key="pdf_todos"):
                with st.spinner("Generando PDF de cada informe..."):
                    try:
                        for report in all_reports:
                            if not report.pdf:
                                report.pdf = individual_report_to_pdf_bytes(report)
                    except Exception as exc:
                        st.error(f"No se han podido generar todos los PDF: {exc}")
        if all(report.pdf for report in all_reports):
            zip_data = build_individual_reports_zip(all_reports)
            st.download_button(
                "Descargar todos en ZIP",
                data=zip_data,
                file_name="informes_individuales.zip",
                mime="application/zip",
            )

    st.divider()
    with st.expander("Detalle técnico"):
        st.markdown("##### Detalle técnico de la señal de apoyo")
        st.caption(
            "Los pesos AHP se calculan a partir de una matriz de comparación por pares "
            "(método del autovector principal) y se validan con su ratio de consistencia."
        )
        st.dataframe(pd.DataFrame(ahp_weights_info["matriz_comparacion"]), use_container_width=True)
        st.caption(
            f"Ratio de consistencia: {ahp_weights_info['ratio_consistencia']} "
            f"({'consistente' if ahp_weights_info['consistente'] else 'requiere revisión'}, "
            "umbral habitual 0,10)."
        )


def _format_es_int(value: int) -> str:
    """Miles con punto (convención española para el cuerpo de texto), p.ej. 16.121."""
    return f"{int(value):,}".replace(",", ".")


def _dataset_key_changed(previous_key: tuple | None, current_key: tuple) -> bool:
    """True si el dataset activo cambió respecto a la ejecución anterior (sección 1).

    `previous_key is None` es la primera carga (nada que limpiar todavía),
    no un cambio: separada de `main()` para poder probar esta decisión sin
    tener que simular una subida de archivo con `AppTest` (Streamlit no lo
    permite todavía).
    """
    return previous_key is not None and previous_key != current_key


def load_uploaded_or_default(uploaded_file, use_default: bool):
    if uploaded_file is not None:
        return load_xapi_jsonl(uploaded_file)
    if use_default:
        return load_xapi_jsonl(DATA_PATH)
    raise ValueError("No hay archivo de datos seleccionado.")


def _finalize_global_report(base_report, generate_pdf: bool):
    """Inserta el aviso de estado de la generación junto a las recomendaciones
    (nunca por encima del resumen global) y recalcula Markdown/HTML/PDF a
    partir de esa unica version final del texto (ver
    `insert_generation_status_message`), para que los cuatro formatos
    (Streamlit, Markdown, HTML, PDF) muestren siempre el mismo aviso en el
    mismo sitio.
    """
    base_report.markdown = insert_generation_status_message(
        base_report.markdown, base_report.generation_message
    )
    base_report.html = markdown_to_html(base_report.markdown, title="Informe global de clase")
    base_report.pdf = global_report_to_pdf_bytes(base_report) if generate_pdf else b""
    return base_report


def _pdf_download_section(report, build_pdf, file_name: str, key: str) -> None:
    """Boton de descarga de PDF bajo demanda, sin repetir la generación con IA.

    Revisión manual del localhost (sección 17): antes, si no se activaba
    «Generar PDF» ANTES de crear el informe, la única salida era un aviso
    para activar la casilla y volver a generar desde cero (repitiendo la
    llamada a Ollama). Ahora, si el informe ya existe pero no tiene PDF, se
    ofrece un botón que ensambla el PDF a partir del informe YA generado
    (`build_pdf` es `global_report_to_pdf_bytes`/`individual_report_to_pdf_bytes`,
    puramente deterministas: no llaman a Ollama). El PDF se guarda en el
    propio objeto `report` (que vive en `st.session_state`), así que no se
    regenera en clics posteriores.
    """
    if not report.pdf:
        if not st.button("Generar PDF de este informe", key=key):
            return
        with st.spinner("Generando PDF..."):
            try:
                report.pdf = build_pdf(report)
            except Exception as exc:
                st.error(f"No se ha podido generar el PDF: {exc}")
                return
    st.download_button("Descargar PDF", data=report.pdf, file_name=file_name, mime="application/pdf")


def _rejection_reasons(body: str, metrics: dict) -> list[str]:
    """Lista de motivos por los que una respuesta de recomendaciones no es válida (vacía si lo es).

    Todas las comprobaciones son búsquedas deterministas (no una validación
    semántica completa): menciones de clustering/perfiles no justificadas
    por la evidencia (`contains_unjustified_clustering_reference`), cualquier
    cifra cuantitativa no permitida (`contains_disallowed_quantitative_figures`;
    ya excluye numeración de listas y dígitos de identificadores de nivel),
    fidelidad estructural nivel/bloque/alumno/evidencia
    (`find_semantic_structure_violations`) y formato/calidad lingüística
    mínima (`find_linguistic_violations`: conteo de recomendaciones, verbo
    en infinitivo, oración completa, errores de redacción ya observados).
    Se devuelven TODOS los motivos detectados (no solo el primero), para que
    el reintento pueda pedirle a Ollama que corrija cada uno explícitamente
    (ver `_generate_recommendations_with_retry`). La evidencia adjunta cifras
    verificadas a algunas entidades (ver `_format_cifras_line` en
    src/xapi_report.py): solo esas cifras, para esas entidades, están
    permitidas; cualquier otra cifra, o una cifra verificada citada para una
    entidad distinta, se rechaza sin excepciones.
    """
    reasons: list[str] = []
    if contains_unjustified_clustering_reference(body):
        reasons.append("menciona clustering o perfiles no justificados por la evidencia")
    if contains_disallowed_quantitative_figures(body, metrics):
        reasons.append("contiene cifras no verificadas o no permitidas")
    for incidencia in find_semantic_structure_violations(body, metrics):
        reasons.append(incidencia["detalle"])
    candidates = metrics.get("recommendation_candidates")
    expected_count = len(candidates) if candidates is not None else None
    for incidencia in find_linguistic_violations(body, expected_count=expected_count):
        reasons.append(incidencia["detalle"])
    return reasons


def _generate_recommendations_with_retry(
    prompt_builder,
    metrics: dict,
    model: str,
    timeout: tuple[int, int],
    num_predict: int,
    keep_alive: int | str = 0,
) -> tuple[str | None, dict]:
    """Obtiene recomendaciones válidas de Ollama con UN ÚNICO reintento controlado.

    Flujo conjunto (todas las recomendaciones en una sola llamada): se
    conserva por compatibilidad y por sus tests, pero la generación en
    producción usa el flujo independiente por candidato más abajo
    (`_generate_recommendation_for_candidate`), que aísla el fallo de un
    candidato sin descartar las recomendaciones válidas de los demás.

    `prompt_builder(metrics, retry_reasons=None)` construye el prompt (ver
    `build_prompt_recomendaciones_clase`/`build_prompt_recomendaciones_alumno`).
    Si la primera respuesta incumple alguna regla, se descarta sin
    mostrarla, y se hace una segunda llamada con la LISTA CONCRETA de
    incumplimientos detectados, pidiéndole a Ollama que redacte de nuevo
    TODAS las recomendaciones (nunca se reescribe el texto con Python: si el
    segundo intento es válido, su prosa es la que se muestra tal cual). Si
    la segunda respuesta también incumple, no hay más reintentos: se
    devuelve None para que el llamador use el respaldo determinista.

    Devuelve (cuerpo_saneado_o_None, registro_interno). El registro interno
    guarda, para cada intento, el texto saneado y la lista de infracciones
    detectadas, además del resultado final y el motivo del fallback; es para
    uso interno, tests y evaluación de adherencia del modelo (tasas de
    aceptación en primer/segundo intento y de fallback): la interfaz docente
    nunca lo muestra.
    """
    log: dict = {
        "aceptado_intento_1": False,
        "aceptado_intento_2": False,
        "fallback": False,
        "motivo_rechazo": None,
        "intento_1_texto": None,
        "intento_1_infracciones": [],
        "intento_2_texto": None,
        "intento_2_infracciones": [],
    }
    if not metrics.get("recommendation_candidates"):
        # Sin candidatos seleccionados de forma determinista no hay nada
        # accionable que pedirle a Ollama: se va directo al respaldo
        # determinista en lugar de generar un prompt con 0 candidatos.
        log["fallback"] = True
        log["motivo_rechazo"] = "sin_candidatos: la selección determinista no encontró candidatos accionables"
        return None, log
    try:
        raw1 = generate_with_ollama(
            prompt_builder(metrics), model=model, timeout=timeout, num_predict=num_predict, keep_alive=keep_alive,
        )
    except OllamaGenerateError as exc:
        log["fallback"] = True
        log["motivo_rechazo"] = f"error_ollama_intento_1: {exc}"
        return None, log

    body1 = sanitize_llm_recommendations(raw1)
    log["intento_1_texto"] = body1
    infracciones1 = _rejection_reasons(body1, metrics)
    log["intento_1_infracciones"] = infracciones1
    if not infracciones1:
        log["aceptado_intento_1"] = True
        return body1, log

    log["motivo_rechazo"] = "; ".join(infracciones1)
    try:
        raw2 = generate_with_ollama(
            prompt_builder(metrics, retry_reasons=infracciones1),
            model=model,
            timeout=timeout,
            num_predict=num_predict,
            keep_alive=keep_alive,
        )
    except OllamaGenerateError as exc:
        log["fallback"] = True
        log["motivo_rechazo"] = f"{log['motivo_rechazo']}; error_ollama_intento_2: {exc}"
        return None, log

    body2 = sanitize_llm_recommendations(raw2)
    log["intento_2_texto"] = body2
    infracciones2 = _rejection_reasons(body2, metrics)
    log["intento_2_infracciones"] = infracciones2
    if not infracciones2:
        log["aceptado_intento_2"] = True
        return body2, log

    log["fallback"] = True
    log["motivo_rechazo"] = (
        f"intento_1: {'; '.join(infracciones1)}; intento_2: {'; '.join(infracciones2)}"
    )
    return None, log


# ============================================================================
# Generación independiente por candidato: una llamada a Ollama por cada
# `RecommendationCandidate`, con su propia validación, reintento y respaldo.
# Un fallo aislado en un candidato no descarta las recomendaciones válidas de
# los demás ni sustituye el informe entero por el respaldo determinista.
# ============================================================================

_PER_CANDIDATE_NUM_PREDICT = 220
_REWRITE_NUM_CTX = 4096
_MAX_REWRITE_ATTEMPTS = 3


def _generate_recommendation_for_candidate(
    candidate: RecommendationCandidate,
    model: str,
    timeout: tuple[int, int],
    runtime_config: OllamaRuntimeConfig | None = None,
    other_entities: set[str] | None = None,
) -> tuple[str, dict]:
    """Genera UNA recomendación para UN candidato mediante reescritura controlada.

    El sistema construye primero el borrador determinista seguro
    (`_render_candidate_fallback_sentence`), y pide a Ollama que lo
    reformule por completo en JSON estructurado
    (`build_prompt_recomendacion_reescritura`), con los hechos obligatorios
    del candidato presentados aparte como inalterables. La recomendación
    final mostrada es SIEMPRE la respuesta íntegra de Ollama cuando se
    acepta: esta función nunca reescribe, recorta ni ensambla fragmentos
    del texto devuelto por el modelo, solo lo sanea de formato Markdown
    (`sanitize_llm_recommendations`) y lo valida (`find_rewrite_violations`,
    que reutiliza sin cambios todas las comprobaciones existentes y añade
    la preservación estricta de los hechos del borrador). Hasta
    `_MAX_REWRITE_ATTEMPTS` intentos totales (el inicial más dos
    correctivos); cada reintento indica solo las infracciones concretas del
    intento anterior. Si los tres fallan, se usa el propio borrador
    determinista como respaldo de ese candidato.

    La memoria disponible solo se comprueba cuando `runtime_config.base_url`
    apunta a esta misma máquina (`is_local_ollama_host`): si el servidor es
    remoto, la RAM de este portátil no debe bloquear la llamada. Cuando la
    comprobación aplica y la memoria disponible baja del umbral configurado,
    se usa directamente el respaldo sin intentar cargar el modelo (no se
    hace una llamada de prueba para "ver cuánta memoria queda después").

    Cada llamada real a Ollama envía `runtime_config.keep_alive` (por
    defecto 0: el modelo se descarga justo después). El motivo exacto de un
    posible respaldo se registra en `log["motivo_fallback"]`
    (`insufficient_local_memory`, `connection_error`, `timeout`,
    `validation_rejected` o `unexpected_error`), para uso interno y para
    elegir el mensaje docente correcto; nunca se muestra tal cual en la
    interfaz.
    """
    runtime_config = runtime_config or get_ollama_runtime_config()
    draft = _render_candidate_fallback_sentence(candidate)
    log: dict = {
        "candidate_id": candidate.candidate_id,
        "entidad": candidate.entidad,
        "modelo": model,
        "procedencia": None,
        "motivo_fallback": None,
        "tiempo": 0.0,
    }
    for intento_num in range(1, _MAX_REWRITE_ATTEMPTS + 1):
        log[f"intento_{intento_num}_texto"] = None
        log[f"intento_{intento_num}_infracciones"] = []
    t0 = time.time()

    generate_url = f"{runtime_config.base_url}/api/generate"
    check_local_memory = is_local_ollama_host(runtime_config.base_url)

    def _local_memory_is_insufficient() -> bool:
        if not check_local_memory:
            return False
        available = available_ram_gb()
        return available is not None and available < runtime_config.min_available_ram_gb

    if _local_memory_is_insufficient():
        log["procedencia"] = "fallback"
        log["motivo_fallback"] = "insufficient_local_memory"
        log["tiempo"] = time.time() - t0
        return draft, log

    motivo_actual: str | None = None
    retry_reasons: list[str] | None = None

    for intento_num in range(1, _MAX_REWRITE_ATTEMPTS + 1):
        if intento_num > 1 and _local_memory_is_insufficient():
            motivo_actual = "insufficient_local_memory"
            break

        raw = None
        try:
            raw = generate_with_ollama(
                build_prompt_recomendacion_reescritura(candidate, draft, retry_reasons=retry_reasons),
                model=model, url=generate_url, timeout=timeout,
                num_predict=_PER_CANDIDATE_NUM_PREDICT, keep_alive=runtime_config.keep_alive,
                response_format=_RECOMENDACION_JSON_SCHEMA, num_ctx=_REWRITE_NUM_CTX,
            )
        except OllamaTimeoutError:
            motivo_actual = "timeout"
            break
        except OllamaConnectionError:
            motivo_actual = "connection_error"
            break
        except OllamaGenerateError:
            motivo_actual = "unexpected_error"
            break

        texto, json_error = extract_rewrite_recomendacion(raw)
        if json_error:
            log[f"intento_{intento_num}_infracciones"] = [json_error]
            retry_reasons = [json_error]
            motivo_actual = "validation_rejected"
            continue

        texto = sanitize_llm_recommendations(texto).strip()
        log[f"intento_{intento_num}_texto"] = texto
        infracciones = find_rewrite_violations(texto, candidate, draft, other_entities=other_entities)
        detalles = [item["detalle"] for item in infracciones]
        log[f"intento_{intento_num}_infracciones"] = detalles
        if not infracciones:
            log["procedencia"] = f"ollama_intento_{intento_num}"
            log["tiempo"] = time.time() - t0
            return texto, log
        retry_reasons = detalles
        motivo_actual = "validation_rejected"

    log["procedencia"] = "fallback"
    log["motivo_fallback"] = motivo_actual or "validation_rejected"
    log["tiempo"] = time.time() - t0
    return draft, log


def _generate_recommendations_per_candidate(
    candidates: list[RecommendationCandidate],
    model: str,
    timeout: tuple[int, int],
    runtime_config: OllamaRuntimeConfig | None = None,
) -> tuple[list[str], list[dict]]:
    """Genera una recomendación por cada candidato, en su mismo orden

    (secciones 1 y 5): el orden del resultado es SIEMPRE el orden de
    `candidates`, sin depender de cuántos intentos necesitó cada uno.
    """
    runtime_config = runtime_config or get_ollama_runtime_config()
    all_entities = {(c.identificador_tecnico or c.entidad) for c in candidates}
    texts: list[str] = []
    logs: list[dict] = []
    seen_texts: set[str] = set()
    for candidate in candidates:
        clave = candidate.identificador_tecnico or candidate.entidad
        other_entities = all_entities - {clave}
        texto, log = _generate_recommendation_for_candidate(
            candidate, model=model, timeout=timeout, runtime_config=runtime_config, other_entities=other_entities
        )
        # Protección contra duplicados (última red de seguridad): si el
        # texto final coincide EXACTAMENTE con uno ya aceptado (candidatos
        # ya deduplicados en `select_*_recommendation_candidates`, pero dos
        # candidatos distintos podrían, en teoría, producir la misma frase),
        # el hueco NO se deja vacío: se rellena con el borrador determinista
        # propio de este mismo candidato (`_render_candidate_fallback_sentence`,
        # construido a partir de sus propios hechos: entidad/evidencia/acción),
        # que es prácticamente imposible que coincida con el de otro
        # candidato. Así el informe conserva el número de recomendaciones
        # solicitado en vez de reducirlo, sin mostrar nunca LLM y respaldo a
        # la vez para el mismo candidato (sigue siendo un único texto final).
        if texto in seen_texts:
            texto = _render_candidate_fallback_sentence(candidate)
            if texto in seen_texts:
                # Caso extremo: ni siquiera el borrador propio es único (dos
                # candidatos con hechos idénticos). Sin una alternativa
                # determinista distinta disponible, se omite esta única
                # recomendación en vez de repetir un texto ya mostrado.
                continue
            log = dict(log, procedencia="fallback", motivo_fallback="duplicate_text_replaced_with_fallback")
        seen_texts.add(texto)
        texts.append(texto)
        logs.append(log)
    return texts, logs


# Mensajes docentes sobre el origen de las recomendaciones (generalizado a
# cualquier modelo de lenguaje, no solo Ollama): tres estados exactos
# ("llm", "fallback", "mixed"; ver `recommendation_origin_state` en
# src/xapi_report.py, única fuente de verdad de los tres textos exactos).
# No se diferencia el motivo técnico exacto del respaldo (memoria, conexión,
# timeout, validación, error inesperado, o que directamente no se intentó
# usar un modelo). Ese detalle técnico se sigue registrando en
# `log["motivo_fallback"]` de cada candidato (uso interno, tests, informe
# técnico), pero nunca se muestra al profesorado: ni aquí ni en el PDF (ver
# `_pdf_origin_note` en src/xapi_report.py). El informe docente tampoco
# menciona el proveedor, el modelo concreto, la URL, ni si el servidor es
# local o remoto: eso solo aparece en el apartado técnico.
_FALLBACK_MESSAGE = recommendation_origin_message(True, False, False)
_LLM_MESSAGE = recommendation_origin_message(True, True, False)
_MIXED_MESSAGE = recommendation_origin_message(True, True, True)


def _recommendations_heading(runtime_config: OllamaRuntimeConfig) -> str:
    """Título de la sección de recomendaciones para el informe.

    Genérico para cualquier modelo de lenguaje configurado: nunca menciona
    el proveedor concreto (Ollama u otro), el modelo, ni si el servidor es
    local o remoto. El estado (llm/fallback/mixed) se comunica aparte, junto
    a las recomendaciones (ver `_generation_message_for`), no en este título.
    """
    return "## Recomendaciones"


def _generation_message_for(logs: list[dict]) -> tuple[str, bool, bool]:
    """Mensaje docente, `llm_used` y `partial_fallback` a partir de los logs por candidato.

    Nunca se afirma que las recomendaciones vienen de un modelo de lenguaje
    si ningún candidato obtuvo realmente una respuesta válida
    (`llm_used=False`). Un único mensaje discreto por estado (llm/fallback/
    mixed): no distingue el motivo técnico exacto del respaldo, el
    proveedor, ni si el servidor configurado es local o remoto.
    """
    used_llm = any((log["procedencia"] or "").startswith("ollama_intento_") for log in logs)
    used_fallback = any(log["procedencia"] == "fallback" for log in logs)

    message = recommendation_origin_message(True, used_llm, used_llm and used_fallback)
    return message, used_llm, used_llm and used_fallback


def create_global_report(
    df_raw,
    model: str,
    use_ai_text: bool = False,
    generate_pdf: bool = False,
    support_weights: dict[str, float] | None = None,
    support_weight_mode: str = "ahp",
    runtime_config: OllamaRuntimeConfig | None = None,
    fecha: date | None = None,
):
    # Evidencias docentes contextualizadas a nivel de grupo (fase 7): se
    # calculan una única vez aquí (todos los alumnos, sin filtrar) y se pasan
    # como datos ya construidos a `build_global_report` — `src/xapi_report.py`
    # no puede importar `src/teacher_evidence.py` directamente (dependencia
    # circular: `teacher_evidence.py` depende, a través de
    # `solution_diff.py`, del propio `xapi_report.py`). `prepare_events` es
    # barato (solo orden/tipos), así que volver a llamarlo dentro de
    # `build_global_report` no es un problema de rendimiento real.
    group_evidence = build_teacher_evidence(prepare_events(df_raw))
    base_report = build_global_report(
        df_raw,
        generate_pdf=generate_pdf,
        support_weights=support_weights,
        support_weight_mode=support_weight_mode,
        group_evidence=group_evidence,
    )
    # La fecha queda asociada al informe en el momento de generarlo (sección
    # 1): si el PDF se crea despues bajo demanda (`_pdf_download_section`),
    # lee `report.fecha` directamente del objeto ya guardado en
    # `st.session_state`, nunca la fecha "de hoy" en ese momento posterior.
    base_report.fecha = fecha or date.today()
    if not use_ai_text:
        base_report.llm_used = False
        base_report.ai_attempted = False
        base_report.generation_message = _FALLBACK_MESSAGE
        return _finalize_global_report(base_report, generate_pdf)

    base_report.ai_attempted = True
    runtime_config = runtime_config or get_ollama_runtime_config()

    candidates = base_report.metrics.get("recommendation_candidates") or []
    if not candidates:
        # Sin candidatos accionables no hay nada que pedirle a un modelo de
        # lenguaje: va directo al respaldo determinista, sin generar un
        # prompt vacío.
        base_report.markdown = render_deterministic_markdown(base_report.metrics)
        base_report.llm_used = False
        base_report.partial_fallback = False
        base_report.generation_message = _FALLBACK_MESSAGE
        base_report.recommendation_attempt_log = {"candidatos": [], "motivo": "sin_candidatos"}
        return _finalize_global_report(base_report, generate_pdf)

    texts, logs = _generate_recommendations_per_candidate(
        candidates,
        model=model,
        # Con clases más grandes, la evidencia global tarda más en generarse:
        # se amplía el timeout solo para el informe global.
        timeout=(10, 400),
        runtime_config=runtime_config,
    )
    base_report.recommendation_attempt_log = {"candidatos": logs}

    message, llm_used, partial_fallback = _generation_message_for(logs)

    if not llm_used:
        base_report.markdown = render_deterministic_markdown(base_report.metrics)
        base_report.llm_used = False
        base_report.partial_fallback = False
        base_report.generation_message = message
        return _finalize_global_report(base_report, generate_pdf)

    # Ensamblaje: una lista numerada uniforme, en el orden original de los
    # candidatos, sin mostrar de qué candidato falló y cuál no. Un fallo
    # aislado en un candidato ya no sustituye el informe entero.
    body = "\n".join(f"{index}. {texto}" for index, texto in enumerate(texts, start=1))

    # Verificador numérico como red de seguridad (no se relaja).
    base_report.fidelity_check = check_llm_report_fidelity(body, base_report.metrics)
    recommendations_markdown = _recommendations_heading(runtime_config) + "\n\n" + body
    base_report.markdown = assemble_global_report_markdown(base_report.metrics, recommendations_markdown)
    base_report.llm_used = True
    base_report.partial_fallback = partial_fallback
    base_report.generation_message = message
    return _finalize_global_report(base_report, generate_pdf)


def create_individual_report(
    df_raw,
    student_id: str,
    model: str,
    use_ai_text: bool = False,
    generate_pdf: bool = False,
    support_weights: dict[str, float] | None = None,
    runtime_config: OllamaRuntimeConfig | None = None,
    fecha: date | None = None,
) -> IndividualReport:
    df = prepare_events(df_raw)
    attempts, df_levels = build_attempts(df)
    sessions = build_sessions(df)
    attempts_with_sessions = assign_attempts_to_sessions(attempts, sessions)
    session_progress = build_session_progress(attempts_with_sessions)
    per_level = build_per_level(attempts, df_levels)
    resumen_alumno = build_student_summary(per_level)
    student_clustering = build_student_clustering(resumen_alumno)
    # Evidencias docentes contextualizadas (fase 6): se calculan UNA vez para
    # todos los alumnos (`build_teacher_evidence` ya reutiliza
    # `diff_consecutive_attempts`/`find_post_success_retries`, sin volver a
    # parsear XML ni reconstruir intentos con otro criterio) y aquí solo se
    # filtra al alumno concreto.
    teacher_evidence_df = build_teacher_evidence(df)
    student_evidence = get_student_evidence(student_id, teacher_evidence_df)
    metrics = build_individual_metrics(
        student_id=student_id,
        resumen_alumno=resumen_alumno,
        per_level=per_level,
        attempts=attempts,
        df_levels=df_levels,
        session_progress=session_progress,
        student_clustering=student_clustering,
        support_weights=support_weights,
        student_evidence=student_evidence,
    )
    resumen_nivel = per_level[per_level["student_id"].eq(student_id)].copy()
    return create_individual_report_from_metrics(
        metrics=metrics,
        resumen_alumno=resumen_alumno[resumen_alumno["student_id"].eq(student_id)].copy(),
        resumen_nivel=resumen_nivel,
        model=model,
        use_ai_text=use_ai_text,
        generate_pdf=generate_pdf,
        runtime_config=runtime_config,
        fecha=fecha,
    )


def create_individual_report_from_metrics(
    metrics: dict,
    resumen_alumno: pd.DataFrame,
    resumen_nivel: pd.DataFrame,
    model: str,
    use_ai_text: bool = False,
    generate_pdf: bool = False,
    runtime_config: OllamaRuntimeConfig | None = None,
    fecha: date | None = None,
) -> IndividualReport:
    fidelity_check = None
    partial_fallback = False
    attempt_log = None
    ai_attempted = use_ai_text
    if not use_ai_text:
        report_markdown = render_deterministic_individual_markdown(metrics)
        llm_used = False
        generation_message = _FALLBACK_MESSAGE
    else:
        runtime_config = runtime_config or get_ollama_runtime_config()
        candidates = metrics.get("recommendation_candidates") or []
        if not candidates:
            report_markdown = render_deterministic_individual_markdown(metrics)
            llm_used = False
            generation_message = _FALLBACK_MESSAGE
            attempt_log = {"candidatos": [], "motivo": "sin_candidatos"}
        else:
            texts, logs = _generate_recommendations_per_candidate(
                candidates, model=model, timeout=(10, 240), runtime_config=runtime_config,
            )
            attempt_log = {"candidatos": logs}
            message, llm_used, partial_fallback = _generation_message_for(logs)
            generation_message = message

            if not llm_used:
                report_markdown = render_deterministic_individual_markdown(metrics)
            else:
                body = "\n".join(f"{index}. {texto}" for index, texto in enumerate(texts, start=1))
                # Verificador numérico como red de seguridad (no se relaja).
                fidelity_check = check_llm_report_fidelity(body, metrics)
                recommendations_markdown = _recommendations_heading(runtime_config) + "\n\n" + body
                report_markdown = assemble_individual_report_markdown(metrics, recommendations_markdown)

    # El aviso de estado de la generación se inserta junto a las
    # recomendaciones y antes de la nota metodológica (nunca por encima del
    # resumen individual), igual que en el informe global (ver
    # `insert_generation_status_message` y `_finalize_global_report`).
    report_markdown = insert_generation_status_message(report_markdown, generation_message)
    html = markdown_to_html(report_markdown, title=f"Informe individual {metrics['student_id']}")
    report = IndividualReport(
        markdown=report_markdown,
        html=html,
        pdf=b"",
        resumen_alumno=resumen_alumno,
        resumen_nivel=resumen_nivel,
        metrics=metrics,
        fidelity_check=fidelity_check,
        llm_used=llm_used,
        ai_attempted=ai_attempted,
        generation_message=generation_message,
        partial_fallback=partial_fallback,
        recommendation_attempt_log=attempt_log,
        fecha=fecha or date.today(),
    )
    report.pdf = individual_report_to_pdf_bytes(report) if generate_pdf else b""
    return report


def create_all_individual_reports(
    df_raw,
    model: str,
    use_ai_text: bool = False,
    generate_pdf: bool = False,
    support_weights: dict[str, float] | None = None,
    runtime_config: OllamaRuntimeConfig | None = None,
    fecha: date | None = None,
) -> list[IndividualReport]:
    df = prepare_events(df_raw)
    attempts, df_levels = build_attempts(df)
    sessions = build_sessions(df)
    attempts_with_sessions = assign_attempts_to_sessions(attempts, sessions)
    session_progress = build_session_progress(attempts_with_sessions)
    per_level = build_per_level(attempts, df_levels)
    resumen_alumno = build_student_summary(per_level)
    student_clustering = build_student_clustering(resumen_alumno)
    # Igual que en `create_individual_report`: se calcula UNA sola vez para
    # todos los alumnos, no dentro del bucle (evita repetir
    # `diff_consecutive_attempts`/`find_post_success_retries` por alumno).
    teacher_evidence_df = build_teacher_evidence(df)
    reports = []
    for student_id in resumen_alumno["student_id"].astype(str).tolist():
        student_evidence = get_student_evidence(student_id, teacher_evidence_df)
        metrics = build_individual_metrics(
            student_id=student_id,
            resumen_alumno=resumen_alumno,
            per_level=per_level,
            attempts=attempts,
            df_levels=df_levels,
            session_progress=session_progress,
            student_clustering=student_clustering,
            support_weights=support_weights,
            student_evidence=student_evidence,
        )
        reports.append(
            create_individual_report_from_metrics(
                metrics=metrics,
                resumen_alumno=resumen_alumno[
                    resumen_alumno["student_id"].eq(student_id)
                ].copy(),
                resumen_nivel=per_level[per_level["student_id"].eq(student_id)].copy(),
                model=model,
                use_ai_text=use_ai_text,
                generate_pdf=generate_pdf,
                runtime_config=runtime_config,
                fecha=fecha,
            )
        )
    return reports


def generation_status_level(report) -> str:
    """Nivel de aviso ("success"/"warning"/"info") para el mensaje de generación del informe.

    "warning" se usa cuando el informe se redacto con IA pero se aplico un
    fallback parcial en al menos una seccion (interpretacion omitida o
    descartada por contradecir los datos): el informe sigue considerandose
    generado con IA, pero no debe mostrarse como un exito sin matices.
    "success" es solo para IA sin incidencias; "info" para modo determinista
    o fallback completo (llm_used=False).
    """
    if not report.llm_used:
        return "info"
    return "warning" if report.partial_fallback else "success"


_GLOBAL_KPI_CARDS_STYLE = """
<style>
.kpi-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    margin: 10px 0 22px;
}
.kpi-card {
    flex: 1 1 calc(25% - 9px);
    min-width: 140px;
    box-sizing: border-box;
    background: rgba(127, 127, 127, 0.08);
    border: 1px solid rgba(127, 127, 127, 0.25);
    border-radius: 8px;
    padding: 14px 8px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    gap: 6px;
}
.kpi-value {
    font-size: 1.5rem;
    font-weight: 700;
    line-height: 1.2;
}
.kpi-label {
    font-size: 0.82rem;
    opacity: 0.75;
    line-height: 1.3;
}
@media (max-width: 700px) {
    .kpi-card { flex: 1 1 calc(50% - 6px); }
}
</style>
"""


def _render_global_kpi_cards(metrics: dict) -> None:
    """Tarjetas de indicadores de la vista global, en HTML/CSS propio.

    `st.metric` no permite controlar el ajuste de la etiqueta en dos
    líneas, el centrado, el espaciado ni el comportamiento responsive
    (cuatro tarjetas cuando hay espacio, dos por fila en pantallas
    estrechas): con las etiquetas más largas, su texto se salía del
    recuadro y se solapaba con la tarjeta siguiente. Esta cuadrícula usa
    flexbox con `flex-wrap`, así que nunca desborda su tarjeta y se
    reorganiza sola según el ancho disponible.
    """
    intentos_mediana = metrics.get("intentos_por_nivel_mediana")
    pct_3_estrellas = metrics.get("pct_3_estrellas")
    cards = [
        (f"{_format_es_decimal(metrics['pct_superados_medio'])} %", "Niveles superados", "Media del grupo"),
        (f"{_format_es_decimal(metrics['pct_a_la_primera_medio'])} %", "Superado al primer intento", ""),
        (
            _format_es_decimal(intentos_mediana) if intentos_mediana is not None else "no disponible",
            "Mediana de intentos",
            "por nivel",
        ),
        (
            f"{_format_es_decimal(pct_3_estrellas)} %" if pct_3_estrellas is not None else "no disponible",
            "Niveles superados",
            "con 3 estrellas",
        ),
    ]
    cards_html = "".join(
        f'<div class="kpi-card"><div class="kpi-value">{escape(str(value))}</div>'
        f'<div class="kpi-label">{escape(label1)}'
        f'{f"<br>{escape(label2)}" if label2 else ""}</div></div>'
        for value, label1, label2 in cards
    )
    st.markdown(f"{_GLOBAL_KPI_CARDS_STYLE}<div class=\"kpi-grid\">{cards_html}</div>", unsafe_allow_html=True)


_TEACHER_INSIGHTS_STYLE = """
<style>
.reco-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 12px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-bottom: 6px;
}
.reco-badge-high { background: #fde2e1; color: #8a1f1f; }
.reco-badge-medium { background: #fef3c7; color: #8a5a00; }
.reco-badge-low { background: #e0edff; color: #1d4ed8; }
.reco-badge-informational { background: #e3f5e6; color: #1f7a34; }
.reco-card {
    border: 1px solid rgba(127, 127, 127, 0.25);
    border-radius: 8px;
    padding: 10px 14px;
    margin-bottom: 10px;
}
.reco-card-title { font-weight: 600; margin-bottom: 2px; }
.reco-card-basis { opacity: 0.85; font-size: 0.92rem; }
.reco-card-action { font-weight: 600; margin-top: 6px; }
.reco-card-limitation { opacity: 0.7; font-size: 0.82rem; margin-top: 4px; }
</style>
"""

# Etiquetas en lenguaje docente para la prioridad de una recomendación
# (fase 8: `high`/`medium`/`low`/`informational`, nunca una puntuación
# numérica). Mismo vocabulario que la tabla de priorización del informe
# ("Priorizar revisión"/"Sin prioridad destacada", ver
# `render_global_priority_section`), adaptado a una etiqueta corta de una
# sola recomendación en vez de a un alumno completo.
_PRIORITY_LABELS = {
    "high": "Revisión prioritaria",
    "medium": "Revisión sugerida",
    "low": "Prioridad baja",
    "informational": "Informativo",
}
_PRIORITY_CSS_CLASS = {
    "high": "reco-badge-high",
    "medium": "reco-badge-medium",
    "low": "reco-badge-low",
    "informational": "reco-badge-informational",
}


def _priority_badge_html(priority: str | None) -> str:
    label = _PRIORITY_LABELS.get(priority or "", priority or "Informativo")
    css_class = _PRIORITY_CSS_CLASS.get(priority or "", "reco-badge-informational")
    return f'<span class="reco-badge {css_class}">{escape(label)}</span>'


def _strip_markdown_heading(section_markdown: str) -> str:
    """Quita la primera línea "## Título" de una sección ya renderizada.

    Reutiliza el texto exacto que ya generan las fases 6/7 (nunca lo
    reescribe): la vista compacta solo cambia el encabezado (usa
    `st.markdown("##### ...")` con su propio estilo) y conserva el cuerpo
    del párrafo tal cual.
    """
    _, _, body = section_markdown.partition("\n\n")
    return body.strip() or section_markdown


# Microcorrección de presentación (sección 1): frase docente breve por
# `evidence_type`, para la vista compacta de Streamlit. Sustituye el uso
# anterior de `observed_facts[0]` (technical: "Intento 1 (fallo) -> intento
# 2 (fallo)." o "Comparación de solución (intento 2 frente al primer éxito,
# intento 1).") y de `limitations` crudo (podía traer frases internas del
# pipeline, p. ej. "no se comparan pasos ni estrellas de forma
# significativa (siguen mostrándose si la traza los trajera, pero no se
# esperan)"). No es un dato nuevo: describe el mismo `evidence_type` que ya
# clasifica la fila (fase 5, `src/teacher_evidence.py`), solo con una
# redacción pensada para lectura directa. El texto técnico íntegro
# (`teacher_facing_text`, sin cambios) sigue disponible en el expander
# "Detalle de las evidencias".
_EVIDENCE_TYPE_SHORT_SENTENCES = {
    "pre_first_success_change": "Se registró un cambio en la solución justo antes de superar el nivel.",
    "pre_first_success_no_change": "La solución se repitió sin cambios en los intentos previos a superar el nivel.",
    "repeated_solution_no_change": "La solución se repitió sin cambios entre dos intentos fallidos.",
    "post_success_retry_improvement": "Se registró una mejora medible en un intento posterior al primer éxito.",
    "post_success_retry_same_result": "Se registró un reintento posterior al primer éxito con el mismo resultado.",
    "post_success_retry_failed": "Se registró un intento posterior al primer éxito que no tuvo éxito.",
    "post_success_retry_regression": (
        "Se registró un reintento posterior al primer éxito con un resultado inferior al del primer éxito."
    ),
    "post_success_solution_change": "La solución cambió en un intento posterior al primer éxito.",
}

# `comparison_unavailable` cubre dos situaciones distintas (fase 5): una
# transición sin solución interpretable en alguno de los dos intentos
# comparados (`transition_type` en `source_fields`, ver
# `_transition_evidence_row`), o un reintento posterior al éxito sin
# solución interpretable (`retry_attempt_idx` en `source_fields`, ver
# `_post_success_result_row`). El propio dato ya distingue cuál es cuál;
# aquí solo se elige la frase adecuada para cada caso.
_COMPARISON_UNAVAILABLE_TRANSITION_SENTENCE = (
    "No fue posible comparar el código entre los dos intentos porque las soluciones necesarias "
    "no estaban disponibles o no eran interpretables."
)
_COMPARISON_UNAVAILABLE_RETRY_SENTENCE = (
    "Se registró un reintento posterior al primer éxito, pero no fue posible comparar su "
    "solución con la del primer éxito."
)

# Misma correspondencia tipo -> limitación específica que ya usa
# `_transition_evidence_row`/`_post_success_result_row` en
# `src/teacher_evidence.py` (constantes reutilizadas, no reescritas), para
# NO mostrar aquí el aviso pedagógico genérico del catálogo ("El objetivo
# documentado corresponde al nivel de categoría...", casi siempre más largo
# y menos específico que estas). Los tipos que no aparecen aquí no tienen
# una limitación específica en el dato original: la vista compacta se
# queda solo con el hecho observable para esos casos.
_EVIDENCE_TYPE_SPECIFIC_LIMITATION = {
    "pre_first_success_no_change": _NO_CHANGE_LIMITATION,
    "repeated_solution_no_change": _NO_CHANGE_LIMITATION,
    "post_success_retry_improvement": _IMPROVEMENT_INTENT_LIMITATION,
    "post_success_retry_failed": _FAILED_RETRY_LIMITATION,
}


def _short_evidence_summary(evidencia: dict) -> tuple[str, str]:
    """(título, resumen breve) de una evidencia para la vista docente compacta

    de Streamlit (sección 7): nombre del nivel, categoría, y un único hecho
    observable en lenguaje docente (`_EVIDENCE_TYPE_SHORT_SENTENCES`, más la
    limitación específica del tipo cuando existe una). El texto íntegro
    (`teacher_facing_text`, sin cambios) sigue disponible en el expander
    "Detalle de las evidencias": esta función no modifica la evidencia
    almacenada, solo elige qué mostrar en la vista principal.
    """
    titulo = evidencia.get("level_title") or evidencia.get("level_id") or ""
    categoria = evidencia.get("category_name")
    if categoria:
        titulo = f"{titulo} — {categoria}"

    evidence_type = evidencia.get("evidence_type")
    if evidence_type == "comparison_unavailable":
        source_fields = evidencia.get("source_fields") or []
        if "retry_attempt_idx" in source_fields:
            resumen = _COMPARISON_UNAVAILABLE_RETRY_SENTENCE
        else:
            resumen = _COMPARISON_UNAVAILABLE_TRANSITION_SENTENCE
    else:
        hecho = _EVIDENCE_TYPE_SHORT_SENTENCES.get(evidence_type, "")
        limitacion = _EVIDENCE_TYPE_SPECIFIC_LIMITATION.get(evidence_type, "")
        resumen = " ".join(p for p in (hecho, limitacion) if p)
    return titulo, resumen


_HOW_TO_INTERPRET_RECOMMENDATIONS = (
    "Estas recomendaciones se basan en comportamientos observables en las trazas y no "
    "constituyen un diagnóstico del aprendizaje. Requieren revisión docente."
)


def _render_recommendation_cards(
    recommendations: list[dict] | None, max_items: int, empty_message: str
) -> None:
    """Tarjetas compactas de recomendaciones docentes (fase 8: `teacher_recommendations`).

    Usa directamente los campos ya calculados (`priority`, `observed_basis`,
    `suggested_action`, `limitations`) sin recalcular ni reescribir el
    texto docente: la acción se resalta en negrita para que destaque sobre
    el hecho observado, tal como pide la revisión visual de esta fase.

    Barrido de usabilidad (sección 10): la advertencia general ("no puede
    concluirse de las trazas...") se repetía, casi idéntica, en cada
    tarjeta. Aquí se muestra por tarjeta solo la limitación más específica
    (la más breve, igual que `_join_text` en `teacher_recommendations.py`);
    la advertencia general se movió a una única nota al final del bloque
    (`_HOW_TO_INTERPRET_RECOMMENDATIONS`), no se elimina, solo se deja de
    repetir en cada tarjeta.
    """
    if not recommendations:
        st.info(empty_message)
        return
    st.markdown(_TEACHER_INSIGHTS_STYLE, unsafe_allow_html=True)
    for rec in recommendations[:max_items]:
        badge = _priority_badge_html(rec.get("priority"))
        titulo = rec.get("level_title") or rec.get("level_id") or rec.get("category_name") or "Grupo"
        basis = escape(rec.get("observed_basis") or "")
        action = escape(rec.get("suggested_action") or "")
        limitations = rec.get("limitations") or []
        limitation_html = (
            f'<div class="reco-card-limitation">{escape(format_limitation_sentence(min(limitations, key=len)))}</div>'
            if limitations
            else ""
        )
        st.markdown(
            f'<div class="reco-card">{badge}'
            f'<div class="reco-card-title">{escape(str(titulo))}</div>'
            f'<div class="reco-card-basis">{basis}</div>'
            f'<div class="reco-card-action">&rarr; {action}</div>'
            f"{limitation_html}</div>",
            unsafe_allow_html=True,
        )
    st.caption(f"**Cómo interpretar estas recomendaciones:** {_HOW_TO_INTERPRET_RECOMMENDATIONS}")


def show_individual_teacher_insights(report) -> None:
    """Vista compacta docente (fase 9): resumen, niveles para revisar,

    evidencias, progreso y recomendaciones, reutilizando sin recalcular los
    mismos campos ya construidos en `metrics` (fases 6-8) y ya usados por
    `report.markdown`/PDF/HTML. El informe completo (idéntico en contenido)
    sigue disponible íntegro en un expander más abajo: esta vista no
    sustituye al informe, lo resume para una lectura más rápida.
    """
    metrics = report.metrics

    resumen_text, resumen_ok = render_individual_summary_section(metrics)
    if resumen_ok:
        st.markdown(_strip_markdown_heading(resumen_text))

    col_niveles, col_evidencias = st.columns(2)
    with col_niveles:
        st.markdown("##### Niveles para revisar")
        niveles = metrics.get("niveles_para_revisar") or []
        if not niveles:
            st.caption("No se han identificado niveles que destaquen con los criterios actuales.")
        else:
            for nivel in niveles[:MAX_INDIVIDUAL_LEVELS_TO_REVIEW]:
                titulo = nivel.get("level_title") or nivel.get("level_id")
                st.markdown(f"- **{titulo}** ({nivel.get('category_name')}): {nivel.get('reason')}")

    with col_evidencias:
        st.markdown("##### Evidencias del proceso")
        evidencias = (metrics.get("evidencias_del_proceso") or [])[:MAX_PROCESS_EVIDENCES]
        if not evidencias:
            st.caption("No hay evidencias suficientes con los datos disponibles para este alumno.")
        else:
            for evidencia in evidencias:
                titulo, resumen = _short_evidence_summary(evidencia)
                st.markdown(f"- **{titulo}**{f': {resumen}' if resumen else ''}")
            with st.expander("Detalle de las evidencias"):
                for evidencia in evidencias:
                    st.markdown(f"- {evidencia.get('teacher_facing_text') or ''}")

    st.markdown("##### Progreso observado")
    progreso = metrics.get("progreso_observado") or []
    # Solo la mejora medible real (reducción de pasos, más estrellas, un
    # criterio de estrella ganado) se presenta como progreso; un cambio de
    # solución posterior al éxito sin mejora medible se muestra aparte,
    # igual que en el PDF/Markdown (ver
    # `render_individual_progress_observed_section` en src/xapi_report.py).
    mejoras = [r for r in progreso if r.get("evidence_type") == "post_success_retry_improvement"][:MAX_PROGRESS_OBSERVED]
    cambios = [r for r in progreso if r.get("evidence_type") != "post_success_retry_improvement"][:MAX_PROGRESS_OBSERVED]
    if not mejoras:
        st.caption("No se han registrado mejoras verificables adicionales con los datos disponibles.")
    else:
        for item in mejoras:
            st.markdown(f"- {item.get('teacher_facing_text') or ''}")
    if cambios:
        st.markdown("##### Cambios posteriores al éxito")
        for item in cambios:
            st.markdown(f"- {item.get('teacher_facing_text') or ''}")

    st.markdown("##### Recomendaciones docentes")
    _render_recommendation_cards(
        metrics.get("teacher_recommendations"),
        MAX_INDIVIDUAL_RECOMMENDATIONS,
        "No se dispone de evidencias suficientes para proponer una acción específica. "
        "Puede revisarse el recorrido general y observar al alumno en futuros intentos.",
    )


def show_global_teacher_insights(report) -> None:
    """Vista compacta docente (fase 9) del informe global: mismo principio

    que `show_individual_teacher_insights`, reutilizando `metrics` (fase 7:
    categorías/niveles/patrones/progreso del grupo; fase 8: recomendaciones
    grupales) sin recalcular nada.
    """
    metrics = report.metrics

    resumen_text, resumen_ok = render_global_summary_section(metrics)
    if resumen_ok:
        st.markdown(_strip_markdown_heading(resumen_text))

    total_alumnos = metrics.get("num_alumnos", 0)
    st.markdown("##### Categorías y niveles para revisar")
    categorias = (metrics.get("categorias_para_revisar") or [])[:MAX_CATEGORIES_TO_REVIEW]
    niveles = (metrics.get("niveles_para_revisar_evidencia") or [])[:MAX_GROUP_LEVELS_TO_REVIEW]
    if not categorias and not niveles:
        st.caption("No se han identificado categorías o niveles que destaquen con los criterios actuales.")
    else:
        # Barrido de usabilidad (sección 14): la redacción anterior
        # terminaba en un paréntesis técnico con las etiquetas de criterio
        # pegadas ("... 12 eventos (criterio1; criterio2)"), muy parecido a
        # una salida de pipeline. Aquí se mantienen las mismas cifras, pero
        # el patrón observado pasa a su propia frase ("Patrón observado:
        # ..."), sin paréntesis técnicos de cierre. El PDF conserva el
        # formato más denso (`render_global_categories_levels_section` en
        # src/xapi_report.py, sin tocar).
        col_cat, col_niv = st.columns(2)
        with col_cat:
            st.caption("Categorías")
            if not categorias:
                st.caption("Ninguna con los criterios actuales.")
            for cat in categorias:
                criterios = "; ".join(cat.get("criteria_labels")[:2]) if cat.get("criteria_labels") else ""
                patron = f" Patrón observado: {criterios}." if criterios else ""
                st.markdown(
                    f"- **{cat.get('category_name')}** — {cat.get('num_students')} de {total_alumnos} "
                    f"alumnos, {cat.get('num_events')} eventos.{patron}"
                )
        with col_niv:
            st.caption("Niveles")
            if not niveles:
                st.caption("Ninguno con los criterios actuales.")
            for nivel in niveles:
                criterios = "; ".join(nivel.get("criteria_labels")[:2]) if nivel.get("criteria_labels") else ""
                patron = f" Patrón observado: {criterios}." if criterios else ""
                st.markdown(
                    f"- **{nivel.get('level_id')}** ({nivel.get('category_name')}) — "
                    f"{nivel.get('num_students')} de {total_alumnos} alumnos, {nivel.get('num_events')} "
                    f"eventos.{patron}"
                )

    st.markdown("##### Patrones del proceso")
    patrones = metrics.get("patrones_grupales") or []
    if not patrones:
        st.caption("No se han identificado patrones compartidos por varios alumnos con los datos disponibles.")
    else:
        for patron in patrones[:MAX_GROUP_PATTERNS]:
            ejemplos = ", ".join(patron.get("example_levels") or []) or "sin ejemplos disponibles"
            st.markdown(
                f"- **{patron.get('label')}** ({patron.get('num_students')} alumnos, "
                f"{patron.get('num_levels')} niveles, {patron.get('num_events')} eventos; "
                f"ejemplos: {ejemplos}): {patron.get('interpretation')}"
            )

    progreso_text, progreso_ok = render_global_progress_observed_section(metrics)
    st.markdown("##### Progreso observado")
    if progreso_ok:
        st.markdown(_strip_markdown_heading(progreso_text))
    else:
        st.caption("No se han registrado mejoras verificables agregadas con los datos disponibles.")

    st.markdown("##### Recomendaciones grupales")
    _render_recommendation_cards(
        metrics.get("teacher_recommendations"),
        MAX_GROUP_RECOMMENDATIONS,
        "No se dispone de evidencias suficientes en al menos 2 alumnos para proponer una acción "
        "grupal específica. Puede revisarse el recorrido general del grupo.",
    )


def show_global_report(report) -> None:
    """Muestra el informe global.

    El aviso de estado de la generación con IA (verificado / requiere
    revisión / recomendación de respaldo) ya viene insertado dentro de
    `report.markdown`, justo después de las recomendaciones y antes de la
    nota metodológica (ver `insert_generation_status_message` y
    `_finalize_global_report`), asi que aparece con `st.markdown(report.markdown)`
    más abajo y nunca por encima del resumen.
    """
    metrics = report.metrics

    col1, col2 = st.columns(2)
    col1.metric(
        "Alumnos analizados",
        metrics["num_alumnos"],
        help="Número de alumnos con actividad registrada en los datos cargados actualmente.",
    )
    col2.metric(
        "Niveles con actividad registrada",
        metrics["niveles_unicos"],
        help="Número de niveles distintos con al menos un intento registrado por algún alumno.",
    )

    _render_global_kpi_cards(metrics)

    st.subheader("Informe global")
    show_global_teacher_insights(report)
    show_fidelity_section(report)
    show_navigation_patterns_section(report)
    show_quality_signals(metrics)
    show_global_charts(report)

    _pdf_download_section(
        report, global_report_to_pdf_bytes, global_pdf_filename(report.fecha), key="pdf_global"
    )

    with st.expander("Ver informe completo (mismo contenido que el PDF/Markdown descargable)"):
        st.markdown(report.markdown)

    with st.expander("Ver tablas de métricas"):
        st.write("Resumen por alumno")
        st.dataframe(report.resumen_alumno, use_container_width=True)
        st.write("Resumen por nivel")
        st.dataframe(report.resumen_nivel, use_container_width=True)
        st.write("Resumen por bloque")
        st.dataframe(report.resumen_bloque, use_container_width=True)


def show_fidelity_section(report) -> None:
    """Aviso breve, en lenguaje docente, sobre el origen de las recomendaciones.

    Vista docente simplificada: sin cifras detectadas/verificadas,
    legibilidad ni explicación técnica del verificador, que quedan
    documentadas en el informe técnico (`check_llm_report_fidelity`,
    `estimate_readability`). Si el profesor no activó el modelo de lenguaje
    (`report.ai_attempted` es `False`), no hay nada que avisar aquí.

    `report.generation_message` ya contiene el texto exacto para el estado
    actual (llm/fallback/mixed: ver `recommendation_origin_state` en
    src/xapi_report.py), genérico para cualquier modelo de lenguaje
    configurado: nunca menciona el proveedor, el modelo concreto, la URL, ni
    "modo sin IA". Nunca se muestran aquí cifras de memoria, nombres de
    variables, prompts ni infracciones: esos datos quedan solo en
    `report.recommendation_attempt_log`, de uso interno.
    """
    if not report.ai_attempted:
        return  # modo determinista: no se intentó usar un modelo de lenguaje

    st.caption(report.generation_message)
    if report.llm_used:
        st.caption("Deben revisarse antes de utilizarlas.")


_NAVIGATION_TIPO_LABELS = {
    "progresion_normal": "Avances al siguiente nivel",
    "salto_adelante": "Avances a un nivel posterior no consecutivo",
    "retroceso": "Vueltas a un nivel anterior",
    "desconocido": "Sin clasificar",
}

_NON_CONSECUTIVE_TRANSITIONS_NOTE = (
    "Avanzar a un nivel posterior no consecutivo no significa necesariamente que se hayan "
    "omitido niveles. Puede ocurrir cuando el alumno retoma un nivel que ya había alcanzado o "
    "desbloqueado. Estas transiciones se han revisado de forma individual antes de interpretarlas."
)

_RETROCESO_REVISITA_OVERLAP_NOTE = (
    "Una vuelta a un nivel anterior también puede ser una revisita si el alumno ya había "
    "intentado ese nivel anteriormente."
)


_NAVIGATION_INTRO_TEXT = (
    "Este apartado resume cómo se desplaza el alumnado entre los niveles. Describe el recorrido "
    "observado y no identifica por sí solo una dificultad de aprendizaje."
)

# Columnas priorizadas en la vista docente principal (sección 8, revisión
# manual): en este orden. El resto de columnas (avances no consecutivos,
# conteos brutos, sin clasificar...) se mueven al detalle técnico.
_NAVIGATION_COMPACT_COLUMN_MAP = {
    "student_id": "Alumno",
    "reintentos_por_nivel_intentado": "Reintentos inmediatos por nivel intentado",
    "num_repeticiones": "Revisitas",
    "pct_retroceso_count": "Vueltas a niveles anteriores",
    "num_niveles_omitidos": "Niveles del recorrido aún no intentados",
}

_NAVIGATION_COMPACT_TABLE_HELP = {
    "Alumno": "Identificador pseudonimizado de origen.",
    "Reintentos inmediatos por nivel intentado": (
        "Reintentos inmediatos (mismo nivel, justo después del intento anterior) dividido entre "
        "el número de niveles intentados por el alumno: permite comparar alumnos con distinta "
        "cantidad de actividad."
    ),
    "Revisitas": "Número de transiciones hacia un nivel que el alumno ya había intentado antes.",
    "Vueltas a niveles anteriores": (
        "Número de transiciones hacia un nivel de posición anterior en el orden de referencia."
    ),
    "Niveles del recorrido aún no intentados": (
        "Indica niveles del recorrido de referencia que todavía no tienen intentos registrados "
        "para ese alumno. No implica necesariamente que se hayan omitido; puede que el alumno "
        "aún no los haya alcanzado."
    ),
}


def show_navigation_patterns_section(report) -> None:
    """Cómo recorre el alumnado los niveles (sección 11, barrido de usabilidad).

    Antes todo el apartado (incluidos los indicadores agregados) vivía
    dentro de un único expander colapsado, así que había que hacer clic
    para verlos. Ahora los indicadores agregados y la tabla compacta por
    alumno quedan visibles directamente en el cuerpo principal; solo la
    tabla completa por alumno y el resto de detalle técnico se mantienen en
    "Detalle técnico de navegación", cerrado por defecto (ya existía).
    """
    navigation = getattr(report, "navigation_analysis", None) or {}
    streaks = getattr(report, "retry_streaks", None)

    st.markdown("##### Cómo recorre el alumnado los niveles")
    st.caption(_NAVIGATION_INTRO_TEXT)

    resumen_global = navigation.get("resumen_global") or {}
    resumen_alumno = navigation.get("resumen_alumno")
    top_desviaciones = navigation.get("top_desviaciones")

    if not resumen_global:
        st.info("No hay suficientes transiciones entre niveles para este análisis.")
    else:
        grupo_reintentos_por_nivel = None
        if resumen_alumno is not None and not resumen_alumno.empty:
            total_transiciones_alumno = resumen_alumno["num_transiciones"].sum()
            if total_transiciones_alumno:
                grupo_reintentos_por_nivel = round(
                    float(resumen_alumno["num_reintentos_consecutivos"].sum() / total_transiciones_alumno), 2
                )

        # Sección 9 (revisión manual): frase interpretativa breve y prudente,
        # construida dinámicamente a partir del propio dato (nunca fija);
        # no interpreta revisitas/vueltas/saltos/reintentos como
        # dificultad, fracaso, omisión o falta de comprensión.
        st.caption(
            f"El recorrido observado fue mayoritariamente secuencial: el "
            f"{_format_es_decimal(resumen_global['pct_progresion_normal'])} % de las transiciones "
            "avanzó al nivel siguiente."
        )

        col1, col2, col3, col4 = st.columns(4)
        col1.metric(_NAVIGATION_TIPO_LABELS["progresion_normal"], f"{_format_es_decimal(resumen_global['pct_progresion_normal'])} %")
        col2.metric(_NAVIGATION_TIPO_LABELS["retroceso"], f"{_format_es_decimal(resumen_global['pct_retroceso'])} %")
        col3.metric(
            "Revisitas a niveles ya trabajados",
            f"{_format_es_decimal(resumen_global['pct_repeticion'])} %",
            help="Porcentaje de transiciones hacia un nivel ya intentado antes por ese alumno.",
        )
        col4.metric(
            "Reintentos inmediatos por nivel intentado",
            "no disponible" if grupo_reintentos_por_nivel is None else _format_es_decimal(grupo_reintentos_por_nivel),
            help=(
                "Reintentos inmediatos (mismo nivel, justo después del intento anterior) "
                "divididos entre las transiciones totales del grupo."
            ),
        )
        if resumen_global.get("pct_retroceso_y_revisita", 0) > 0:
            st.caption(_RETROCESO_REVISITA_OVERLAP_NOTE)

        st.write("Por alumno")
        compact_table = resumen_alumno.copy()
        compact_table["pct_retroceso_count"] = (
            compact_table["pct_retroceso"] / 100 * compact_table["num_transiciones"]
        ).round().astype(int)
        compact_table["reintentos_por_nivel_intentado"] = (
            compact_table["num_reintentos_consecutivos"]
            / compact_table["num_transiciones"].replace(0, pd.NA)
        ).round(2)
        visible_columns = [c for c in _NAVIGATION_COMPACT_COLUMN_MAP if c in compact_table.columns]
        st.dataframe(
            compact_table[visible_columns].rename(columns=_NAVIGATION_COMPACT_COLUMN_MAP),
            use_container_width=True,
            hide_index=True,
            column_config={
                label: st.column_config.Column(help=_NAVIGATION_COMPACT_TABLE_HELP[label])
                for label in _NAVIGATION_COMPACT_COLUMN_MAP.values()
                if label in _NAVIGATION_COMPACT_TABLE_HELP
            },
        )

        frequent_routes = (
            top_desviaciones[top_desviaciones["veces"] > 1] if top_desviaciones is not None else None
        )
        if frequent_routes is not None and not frequent_routes.empty:
            st.write("Rutas repetidas más frecuentes (no consecutivas o vueltas atrás)")
            st.dataframe(
                frequent_routes.assign(
                    tipo=lambda d: d["tipo"].map(_NAVIGATION_TIPO_LABELS).fillna(d["tipo"])
                ).rename(
                    columns={
                        "nivel_origen": "desde",
                        "nivel_destino": "hacia",
                        "tipo": "tipo de transición",
                        "veces": "veces observado",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

        with st.expander("Detalle técnico de navegación"):
            st.metric(_NAVIGATION_TIPO_LABELS["salto_adelante"], f"{_format_es_decimal(resumen_global['pct_salto_adelante'])} %")
            if resumen_global.get("pct_desconocido", 0) > 0:
                st.metric(_NAVIGATION_TIPO_LABELS["desconocido"], f"{_format_es_decimal(resumen_global['pct_desconocido'])} %")
            if resumen_global.get("pct_salto_adelante", 0) > 0:
                st.caption(_NON_CONSECUTIVE_TRANSITIONS_NOTE)
            st.caption(
                f"{resumen_global.get('total_reintentos_consecutivos', 0)} reintentos inmediatos y "
                f"{resumen_global['total_transiciones']} transiciones hacia un nivel distinto, en total "
                "para todo el grupo (cifras agregadas, no un número de alumnos ni de niveles)."
            )

            column_map = {
                "student_id": "Alumno",
                "num_transiciones": "Transiciones registradas",
                "pct_progresion_normal": "Avance consecutivo (%)",
                "pct_salto_adelante": "Avances a un nivel posterior no consecutivo (%)",
                "pct_retroceso": "Vueltas a niveles anteriores (%)",
                "num_reintentos_consecutivos": "Reintentos inmediatos",
                "num_repeticiones": "Revisitas",
                "num_niveles_omitidos": "Niveles sin intentos registrados",
                "pct_niveles_omitidos": "Niveles sin intentos registrados (%)",
            }
            full_table = resumen_alumno.copy()
            if "pct_desconocido" in full_table.columns and full_table["pct_desconocido"].any():
                column_map["pct_desconocido"] = "Sin clasificar (%)"
            full_visible_columns = [c for c in column_map if c in full_table.columns]
            st.write("Por alumno (todas las columnas)")
            st.dataframe(
                full_table[full_visible_columns].rename(columns=column_map),
                use_container_width=True,
                hide_index=True,
            )

            st.write("Todas las rutas desde → hacia (desviaciones respecto al orden de referencia)")
            if top_desviaciones is None or top_desviaciones.empty:
                st.info("No se han observado este tipo de transiciones entre los niveles analizados.")
            else:
                st.dataframe(
                    top_desviaciones.assign(
                        tipo=lambda d: d["tipo"].map(_NAVIGATION_TIPO_LABELS).fillna(d["tipo"])
                    ).rename(
                        columns={
                            "nivel_origen": "desde",
                            "nivel_destino": "hacia",
                            "tipo": "tipo de transición",
                            "veces": "veces observado",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

    st.write("Rachas más largas de intentos fallidos consecutivos")
    if streaks is None or streaks.empty:
        st.info("No hay suficientes intentos para calcular rachas de reintento.")
    else:
        streaks_column_map = {
            "student_id": "Alumno",
            "level_name": "Nivel",
            "num_intentos": "Intentos realizados",
            "racha_maxima_fallos": "Máximo de fallos consecutivos",
            "superado": "Finalmente superado",
        }
        streaks_display = streaks.assign(superado=streaks["superado"].map({True: "Sí", False: "No"}))
        top5_streaks = streaks_display.sort_values("racha_maxima_fallos", ascending=False).head(5)
        st.dataframe(
            top5_streaks.rename(columns=streaks_column_map),
            use_container_width=True,
            hide_index=True,
        )
        if len(streaks_display) > 5:
            with st.expander(f"Ver las {len(streaks_display)} rachas completas"):
                st.dataframe(
                    streaks_display.sort_values("racha_maxima_fallos", ascending=False).rename(
                        columns=streaks_column_map
                    ),
                    use_container_width=True,
                    hide_index=True,
                )


def show_individual_report(report: IndividualReport) -> None:
    """Muestra el informe individual.

    Igual que en `show_global_report`, el aviso de estado de la generación
    con IA ya viene insertado dentro de `report.markdown` junto a las
    recomendaciones, asi que no se repite aqui por encima del resumen.
    """
    metrics = report.metrics

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Alumno", metrics["student_id"], help="Identificador pseudonimizado de origen.")
    col2.metric(
        "Niveles intentados",
        metrics["niveles_intentados"],
        help="Número de niveles distintos con al menos un intento registrado de este alumno.",
    )
    col3.metric(
        "Porcentaje de niveles superados",
        f"{metrics['pct_superados']}%",
        help="Niveles superados / niveles intentados por este alumno.",
    )
    col4.metric(
        "Intentos por nivel",
        metrics["intentos_por_nivel"],
        help="Intentos totales del alumno dividido entre sus niveles intentados (media individual).",
    )

    col5, col6 = st.columns(2)
    col5.metric("Sesiones", metrics["sesiones_detectadas"])
    col6.metric(
        "Niveles superados con 3 estrellas",
        f"{metrics['pct_3_estrellas']}%" if metrics["pct_3_estrellas"] is not None else "no disponible",
        help="Porcentaje de intentos superados con calidad registrada que obtienen las 3 estrellas.",
    )

    st.subheader("Informe individual")
    show_individual_teacher_insights(report)
    show_fidelity_section(report)
    show_individual_quality_signals(metrics)
    show_individual_charts(report)

    safe_student_id = safe_filename(metrics["student_id"])
    _pdf_download_section(
        report,
        individual_report_to_pdf_bytes,
        individual_pdf_filename(metrics["student_id"], report.fecha),
        key=f"pdf_individual_{safe_student_id}",
    )

    with st.expander("Ver informe completo (mismo contenido que el PDF/Markdown descargable)"):
        st.markdown(report.markdown)

    with st.expander("Ver métricas del alumno"):
        st.write("Resumen del alumno")
        st.dataframe(report.resumen_alumno, use_container_width=True)
        st.write("Resumen por nivel")
        st.dataframe(report.resumen_nivel, use_container_width=True)


def describe_ranked_chart(chart_data: pd.DataFrame, label_col: str, value_col: str, unit: str) -> str:
    """"Lectura del gráfico": describe el valor más alto y más bajo del MISMO

    DataFrame que alimenta el grafico (sin IA, sin causas, sin diagnostico).
    Sustituye a la antigua interpretacion de graficos con Ollama (retirada
    por completo, ver revision manual del localhost): esta lectura es
    puramente determinista, se recalcula con los datos de cada informe y no
    repite la tabla completa, solo sus dos extremos.
    """
    if chart_data.empty:
        return "No hay datos suficientes para describir este grafico."
    ordered = chart_data.sort_values(value_col, ascending=False)
    top = ordered.iloc[0]
    bottom = ordered.iloc[-1]
    if len(ordered) == 1:
        return f"{top[label_col]}: {top[value_col]} {unit}."
    return (
        f"Valor más alto: {top[label_col]} ({top[value_col]} {unit}). "
        f"Valor más bajo: {bottom[label_col]} ({bottom[value_col]} {unit})."
    )


def show_global_charts(report) -> None:
    """Gráficos del informe global (sección 12, barrido de usabilidad).

    Las cuatro gráficas originales se mantienen (ningún dato ni tabla
    subyacente se elimina), pero solo dos describen comportamiento del
    grupo y quedan en el cuerpo principal ("Niveles con más intentos",
    "Porcentaje de niveles superados por alumno"). Las otras dos se mueven
    a "Información complementaria" (cerrada por defecto): "Distribución de
    niveles por bloque" describe la estructura del juego, no el
    comportamiento del grupo, y "Tasa de éxito por bloque" está
    prácticamente saturada (93,75%-100% con los datos originales), sin
    aportar una diferenciación real entre bloques.
    """
    st.subheader("Gráficos globales")

    resumen_alumno = report.resumen_alumno.copy()
    resumen_nivel = report.resumen_nivel.copy()
    resumen_bloque = report.resumen_bloque.copy()

    col1, col2 = st.columns(2)
    with col1:
        chart_data = (
            resumen_nivel[["level_name", "intentos_mediana"]]
            .sort_values("intentos_mediana", ascending=False)
            .head(10)
        )
        plot_data = chart_data.sort_values("intentos_mediana", ascending=True)
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        ax.barh(plot_data["level_name"], plot_data["intentos_mediana"], color="#a65f3f")
        ax.set_xlabel("Mediana de intentos")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        show_chart_with_table(
            "Niveles con más intentos",
            fig,
            chart_data,
            reading=describe_ranked_chart(chart_data, "level_name", "intentos_mediana", "intentos (mediana)"),
        )

    with col2:
        chart_data = (
            resumen_alumno[["student_id", "pct_superados"]]
            .sort_values("pct_superados", ascending=False)
        )
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        ax.bar(chart_data["student_id"], chart_data["pct_superados"], color="#2f6f73")
        ax.set_ylim(0, 100)
        ax.set_ylabel("% superados")
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        show_chart_with_table(
            "Porcentaje de niveles superados por alumno",
            fig,
            chart_data,
            reading=describe_ranked_chart(chart_data, "student_id", "pct_superados", "% superados"),
        )

    with st.expander("Información complementaria"):
        col3, col4 = st.columns(2)
        with col3:
            chart_data = (
                resumen_bloque[["bloque", "niveles"]]
                .sort_values("niveles", ascending=False)
            )
            fig = build_pie_figure(chart_data, labels_col="bloque", values_col="niveles")
            show_chart_with_table(
                "Distribución de niveles por bloque",
                fig,
                chart_data,
                reading=describe_ranked_chart(chart_data, "bloque", "niveles", "niveles"),
            )

        with col4:
            chart_data = (
                resumen_bloque[["bloque", "tasa_exito_pct"]]
                .sort_values("tasa_exito_pct", ascending=False)
            )
            fig, ax = plt.subplots(figsize=(6.2, 3.8))
            ax.plot(chart_data["bloque"], chart_data["tasa_exito_pct"], marker="o", color="#2f6f73")
            ax.set_ylim(0, 105)
            ax.set_ylabel("% exito")
            ax.tick_params(axis="x", rotation=35)
            ax.grid(axis="y", alpha=0.25)
            fig.tight_layout()
            show_chart_with_table(
                "Tasa de exito por bloque",
                fig,
                chart_data,
                reading=describe_ranked_chart(chart_data, "bloque", "tasa_exito_pct", "% exito"),
            )


_QUALITY_BLOCK_COLUMN_MAP = {
    "bloque": "Bloque",
    "niveles_con_estrellas": "Niveles con calidad registrada",
    "estrellas_media_bloque": "Media de estrellas",
    "pct_3_estrellas_bloque": "Niveles con 3 estrellas (%)",
}


def _quality_block_table(rows: list[dict]) -> pd.DataFrame:
    """Tabla docente de calidad por bloque: sin `pasos_mediana_bloque` (no

    interviene en la clasificación, ver `build_quality_block_signals`) ni
    nombres técnicos de columna.
    """
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    visible = [c for c in _QUALITY_BLOCK_COLUMN_MAP if c in table.columns]
    return table[visible].rename(columns=_QUALITY_BLOCK_COLUMN_MAP)


def show_quality_signals(metrics: dict) -> None:
    col1, col2 = st.columns(2)

    with col1:
        st.write("Bloques con mejor calidad de solución")
        best = _quality_block_table(metrics["bloques_mejor_calidad"])
        if best.empty:
            st.info("No hay suficientes datos de calidad para mostrar bloques destacados.")
        else:
            st.dataframe(best, use_container_width=True, hide_index=True)

    with col2:
        st.write("Bloques con peor calidad de solución")
        worst = _quality_block_table(metrics["bloques_peor_calidad"])
        if worst.empty:
            st.info("No hay suficientes datos de calidad para mostrar bloques destacados.")
        else:
            st.dataframe(worst, use_container_width=True, hide_index=True)


def show_individual_quality_signals(metrics: dict) -> None:
    col1, col2 = st.columns(2)

    with col1:
        st.write("Bloque con mejor calidad de solución")
        best = _quality_block_table(metrics["bloque_mejor_calidad"])
        if best.empty:
            st.info("No hay suficientes datos de calidad por bloque.")
        else:
            st.dataframe(best, use_container_width=True, hide_index=True)

    with col2:
        st.write("Bloque con peor calidad de solución")
        worst = _quality_block_table(metrics["bloque_peor_calidad"])
        if worst.empty:
            st.info("No hay suficientes datos de calidad por bloque.")
        else:
            st.dataframe(worst, use_container_width=True, hide_index=True)


def show_individual_charts(report: IndividualReport) -> None:
    st.subheader("Gráficos del alumno")

    resumen_nivel = report.resumen_nivel.copy()
    if resumen_nivel.empty:
        st.info("No hay suficientes datos para mostrar gráficos individuales.")
        return

    resumen_nivel["estado"] = resumen_nivel["superado"].map(
        {True: "Superado", False: "No superado"}
    )
    status_counts = resumen_nivel["estado"].value_counts().rename_axis("estado").reset_index(name="niveles")

    # Barrido de usabilidad (sección 13): con el alumno al 100% de niveles
    # superados el donut solo repetía, en forma de gráfico, lo que el KPI
    # superior ya muestra (sin aportar información nueva); se muestra solo
    # cuando hay algún nivel no superado.
    hay_no_superados = bool((resumen_nivel["superado"] == False).any())  # noqa: E712

    col1, col2 = st.columns(2) if hay_no_superados else (st.container(), None)
    with col1:
        full_table = (
            resumen_nivel[["level_name", "num_intentos"]]
            .sort_values("num_intentos", ascending=False)
        )
        chart_data = full_table.head(15)
        plot_data = chart_data.sort_values("num_intentos", ascending=True)
        fig_height = max(4.2, 0.34 * len(plot_data))
        fig, ax = plt.subplots(figsize=(6.4, fig_height))
        ax.barh(plot_data["level_name"], plot_data["num_intentos"], color="#a65f3f")
        ax.set_xlabel("Número de intentos")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        show_chart_with_table(
            "Niveles con más intentos",
            fig,
            full_table,
            reading=describe_ranked_chart(full_table, "level_name", "num_intentos", "intentos"),
        )

    if hay_no_superados:
        with col2:
            fig = build_pie_figure(status_counts, labels_col="estado", values_col="niveles")
            show_chart_with_table(
                "Niveles superados y no superados",
                fig,
                status_counts,
                reading=describe_ranked_chart(status_counts, "estado", "niveles", "niveles"),
            )

    # Barrido de usabilidad (sección 13): dos gráficas grandes para
    # diferencias a menudo pequeñas se sustituyen por una tabla compacta
    # (mismo dato, menos peso visual). Los valores siguen siendo los mismos
    # ya calculados en `metrics`/`resumen_alumno`, sin recalcular nada.
    st.write("Comparación con la media de la clase")
    metrics = report.metrics
    alumno = report.resumen_alumno.iloc[0]
    st.dataframe(
        _individual_vs_class_table(metrics, alumno),
        use_container_width=True,
        hide_index=True,
    )


def build_pie_figure(data: pd.DataFrame, labels_col: str, values_col: str):
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    values = data[values_col]
    labels = data[labels_col]
    _, _, autotexts = ax.pie(
        values,
        labels=labels,
        autopct="%1.1f%%",
        pctdistance=0.77,
        startangle=90,
        wedgeprops={"width": 0.45, "edgecolor": "white"},
    )
    for text in autotexts:
        text.set_ha("center")
        text.set_va("center")
    ax.axis("equal")
    fig.tight_layout()
    return fig


def _individual_vs_class_table(metrics: dict, alumno: pd.Series) -> pd.DataFrame:
    """Tabla compacta "Comparación con la media de la clase" (sección 13):

    mismos tres indicadores que antes mostraban dos gráficas de barras
    (Alumno vs Media clase), en formato de tabla para reducir el peso
    visual de diferencias a menudo pequeñas. No recalcula ningún valor.
    """
    filas = [
        ("Niveles superados", metrics["pct_superados"], metrics["media_clase_pct_superados"], "%"),
        (
            "Superado al primer intento",
            float(alumno["pct_superados_a_la_primera"]),
            metrics["media_clase_pct_a_la_primera"],
            "%",
        ),
        ("Intentos por nivel", metrics["intentos_por_nivel"], metrics["media_clase_intentos_por_nivel"], ""),
    ]
    filas_tabla = []
    for indicador, valor_alumno, valor_clase, unidad in filas:
        diferencia = valor_alumno - valor_clase
        signo = "+" if diferencia >= 0 else ""
        unidad_diferencia = " pp" if unidad == "%" else ""
        filas_tabla.append(
            {
                "Indicador": indicador,
                "Alumno": f"{_format_es_decimal(valor_alumno)}{unidad}",
                "Clase": f"{_format_es_decimal(valor_clase)}{unidad}",
                "Diferencia": f"{signo}{_format_es_decimal(diferencia)}{unidad_diferencia}",
            }
        )
    return pd.DataFrame(filas_tabla)


def show_chart_with_table(title: str, fig, table: pd.DataFrame, reading: str | None = None) -> None:
    st.write(title)
    tab_chart, tab_table = st.tabs(["Grafico", "Tabla"])
    with tab_chart:
        st.pyplot(fig, clear_figure=True)
    with tab_table:
        st.dataframe(table, use_container_width=True, hide_index=True)
    if reading:
        st.caption(f"Lectura del gráfico: {reading}")


def build_individual_reports_zip(reports: list[IndividualReport]) -> bytes:
    buffer = BytesIO()
    with ZipFile(buffer, "w") as zip_file:
        for report in reports:
            file_name = individual_pdf_filename(report.metrics["student_id"], report.fecha)
            zip_file.writestr(file_name, report.pdf)
    return buffer.getvalue()


def save_report_files(
    pdf: bytes,
    filename_base: str,
    title: str,
) -> None:
    OUTPUTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (OUTPUTS_DIR / f"{filename_base}.pdf").write_bytes(pdf)
    (OUTPUTS_DIR / f"{filename_base}_{stamp}.pdf").write_bytes(pdf)


def safe_filename(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value)
    return cleaned.strip("_") or "alumno"


def _report_date_suffix(fecha: date | None) -> str:
    """Sufijo DDMMAA para el nombre del PDF (sección 1): usa la fecha ya

    asociada al informe (`report.fecha`, fijada en el momento de generarlo),
    nunca la fecha "de hoy" en el momento de la descarga o de crear el PDF
    bajo demanda. Si por algún motivo el informe no tiene fecha asociada
    (p.ej. un objeto construido fuera de `create_global_report`/
    `create_individual_report_from_metrics`), se usa la fecha actual como
    último recurso.
    """
    return (fecha or date.today()).strftime("%d%m%y")


def global_pdf_filename(fecha: date | None) -> str:
    return f"informe_global_clase_{_report_date_suffix(fecha)}.pdf"


def individual_pdf_filename(student_id: str, fecha: date | None) -> str:
    return f"informe_individual_{safe_filename(student_id)}_{_report_date_suffix(fecha)}.pdf"


if __name__ == "__main__":
    main()
