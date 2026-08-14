"""Tests de la generación de PDF tras la revisión manual del localhost (sección 16).

Cubren: traducción de columnas técnicas a español, Sí/No en vez de
True/False, la tabla de comparación con la clase (que sustituye al gráfico
de barras que mezclaba porcentajes con intentos por nivel en el mismo eje),
y que no queden páginas de figuras a medio llenar ni encabezados huérfanos
al final de una página.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import app
from src.xapi_report import (
    _dataframe_table_figure,
    _extract_recommendations_from_markdown,
    _figures_on_pdf_pages,
    _format_table_cell,
    _individual_comparison_dataframe,
    _markdown_to_pdf_pages,
    _pdf_line_step,
    _PdfFlow,
    _PDF_COLUMN_LABELS,
    build_global_report_pdf_pages,
    build_individual_report_pdf_pages,
)

from .conftest import events_df, level_event, t

INIT = "http://adlnet.gov/expapi/verbs/initialized"
COMPLETED = "http://adlnet.gov/expapi/verbs/completed"


def _synthetic_traces(num_students: int = 6) -> pd.DataFrame:
    levels = ["basic_operators_1", "basic_operators_2"]
    events = []
    minute = 0
    for i in range(num_students):
        student = f"alumno_{i}"
        for level in levels:
            events.append(level_event(student, level, INIT, t(minute)))
            events.append(level_event(student, level, COMPLETED, t(minute + 1), success=True))
            minute += 2
    return events_df(events)


def _heavy_individual_traces() -> pd.DataFrame:
    """Un alumno con un perfil de actividad denso (a semejanza del caso real

    que motivó este test): 6 niveles, cada uno superado tras varios
    intentos fallidos, de modo que `niveles_a_revisar` llega a su tope de 5
    filas y `select_individual_recommendation_candidates` encuentra
    suficientes niveles "superado tras varios intentos" para completar las
    3 recomendaciones (rama de "consolidación" en
    `select_individual_recommendation_candidates`). Un segundo alumno,
    simple, aporta la referencia de clase que necesita la tabla de
    comparación.
    """
    events = []
    minute = 0
    intentos_por_nivel = [12, 9, 6, 6, 5, 4]
    for i, num_intentos in enumerate(intentos_por_nivel):
        level = f"nivel_{i}"
        for attempt in range(num_intentos - 1):
            events.append(level_event("alumno_denso", level, INIT, t(minute)))
            events.append(level_event("alumno_denso", level, COMPLETED, t(minute + 1), success=False))
            minute += 2
        events.append(level_event("alumno_denso", level, INIT, t(minute)))
        events.append(level_event("alumno_denso", level, COMPLETED, t(minute + 1), success=True))
        minute += 2
    for level in ("nivel_0", "nivel_1"):
        events.append(level_event("alumno_referencia", level, INIT, t(minute)))
        events.append(level_event("alumno_referencia", level, COMPLETED, t(minute + 1), success=True))
        minute += 2
    return events_df(events)


# --- _format_table_cell: Sí/No, coma decimal (seccion 16) ---


def test_format_table_cell_renders_booleans_as_si_no_not_true_false():
    assert _format_table_cell(True) == "Sí"
    assert _format_table_cell(False) == "No"
    assert _format_table_cell(np.bool_(True)) == "Sí"
    assert _format_table_cell(np.bool_(False)) == "No"


def test_format_table_cell_uses_spanish_decimal_comma():
    assert _format_table_cell(2.3) == "2,3"
    assert _format_table_cell(np.float64(1.5)) == "1,5"
    assert "." not in _format_table_cell(2.3)


# --- _dataframe_table_figure: columnas traducidas (seccion 16) ---


def test_dataframe_table_figure_translates_technical_column_names():
    df = pd.DataFrame(
        [{"student_id": "alumno_1", "num_intentos": 6, "superado": True, "a_la_primera": False}]
    )
    fig = _dataframe_table_figure(
        "Tabla", df, ["student_id", "num_intentos", "superado", "a_la_primera"], 10, plt
    )
    assert fig is not None
    table = fig.axes[0].tables[0]
    header_texts = [table[0, col].get_text().get_text() for col in range(4)]
    assert header_texts == [
        _PDF_COLUMN_LABELS["student_id"],
        _PDF_COLUMN_LABELS["num_intentos"],
        _PDF_COLUMN_LABELS["superado"],
        _PDF_COLUMN_LABELS["a_la_primera"],
    ]
    assert "Alumno" in header_texts
    assert "Número de intentos" in header_texts
    assert "Superado al primer intento" in header_texts
    # La fila de datos usa Sí/No, no True/False.
    row_texts = [table[1, col].get_text().get_text() for col in range(4)]
    assert "Sí" in row_texts
    assert "No" in row_texts
    assert "True" not in row_texts
    assert "False" not in row_texts


# --- Comparación con la clase: tabla en vez del gráfico de escalas mezcladas ---


def test_individual_comparison_dataframe_matches_streamlit_table_logic():
    metrics = {
        "pct_superados": 83.3,
        "media_clase_pct_superados": 70.0,
        "pct_superados_a_la_primera": 70.0,
        "media_clase_pct_a_la_primera": 55.0,
        "intentos_por_nivel": 2.0,
        "media_clase_intentos_por_nivel": 1.9,
    }
    df = _individual_comparison_dataframe(metrics)
    assert list(df.columns) == ["Indicador", "Alumno", "Clase", "Comparación"]
    assert list(df["Indicador"]) == ["Niveles superados", "Superados al primer intento", "Intentos por nivel"]
    fila_intentos = df[df["Indicador"] == "Intentos por nivel"].iloc[0]
    assert fila_intentos["Alumno"] == "2"
    assert fila_intentos["Clase"] == "1,9"
    assert fila_intentos["Comparación"] == "Similar"


def test_individual_pdf_pages_include_comparison_table_not_mixed_scale_chart():
    """Revision manual (seccion 16): el PDF individual no incluye el gráfico de

    barras que mezclaba porcentajes (~100) con intentos por nivel (~1-2) en el
    mismo eje; en su lugar usa una tabla ("Comparación descriptiva con la
    clase" como título) igual que la vista Streamlit.
    """
    df_raw = _synthetic_traces(6)
    report = app.create_individual_report(
        df_raw, student_id="alumno_0", model="fake", use_ai_text=False, generate_pdf=False
    )
    pages = build_individual_report_pdf_pages(report)
    assert pages, "Se esperaban páginas para el PDF individual"

    # `add_table` (PDF v2) dibuja el título con `fig.text`, no `ax.set_title`.
    all_texts = [t.get_text() for fig in pages for t in fig.texts]
    assert "Comparación descriptiva con la clase" in all_texts
    assert not any(ax.get_legend() is not None for fig in pages for ax in fig.axes)
    assert "Tabla resumen del alumno" not in all_texts
    for page in pages:
        plt.close(page)


# --- PDF v2 (secciones 10-12): flujo continuo sin texto cortado, sin
# encabezados huérfanos ---


def _all_page_texts(fig) -> list[str]:
    return [t.get_text() for t in fig.texts]


def test_build_global_report_pdf_pages_has_no_fixed_page_count():
    """El número de páginas ya no es fijo (revisión de tutores: se retiraron

    las 3 gráficas que duplicaban las tablas de "Análisis por bloques",
    "Resumen por alumno" y "Niveles con mayor mediana de intentos" —esta
    última sustituida en la fase 7 por "Categorías y niveles para revisar"—,
    que obligaban cada una a su propia página; ahora todas esas secciones
    fluyen juntas y se compactan solas). Para una clase pequeña sin
    evidencia docente destacable deben caber: resumen ejecutivo, revisión
    docente y las secciones de tablas/evidencias consolidadas, sin páginas
    de sobra.
    """
    df_raw = _synthetic_traces(6)
    report = app.create_global_report(df_raw, model="fake", use_ai_text=False, generate_pdf=False)
    pages = build_global_report_pdf_pages(report)
    try:
        assert len(pages) == 3
        all_texts = [text for page in pages for text in _all_page_texts(page)]
        for titulo_grafica in (
            "Tasa de éxito por bloque",
            "Porcentaje de niveles superados por alumno",
            "10 niveles con mayor mediana de intentos",
        ):
            assert titulo_grafica not in all_texts, (
                f"La gráfica «{titulo_grafica}» debía eliminarse (duplicaba la tabla)"
            )
        for seccion in (
            "Análisis por bloques", "Resumen por alumno", "Categorías y niveles para revisar",
            "Patrones del proceso", "Progreso observado", "Ejemplos representativos", "Limitaciones",
        ):
            assert seccion in all_texts
        for tabla in ("Resumen por bloque", "Tabla resumen por alumno"):
            assert tabla in all_texts
    finally:
        for page in pages:
            plt.close(page)


def _table_rows_and_headers_on_page(page, header_col_count):
    tables = [ax.tables[0] for ax in page.axes if ax.tables]
    if not tables:
        return 0, None
    table = tables[0]
    rows_here = max(row for row, _col in table.get_celld())
    headers = [table[0, col].get_text().get_text() for col in range(header_col_count)]
    return rows_here, headers


def _find_table_by_first_header(page, first_header_text, second_header_text=None):
    """Localiza, entre las posibles varias tablas de una página (las

    secciones "Análisis por bloques" / "Resumen por alumno" / "Niveles
    para revisar" ahora pueden compartir página en el flujo consolidado),
    la que tiene `first_header_text` en su primera columna de cabecera.
    `second_header_text` desambigua entre dos tablas que comparten la
    primera columna (p.ej. tanto la tabla de priorización como la de
    resumen por alumno empiezan por "Alumno").
    """
    for ax in page.axes:
        for table in ax.tables:
            if table[0, 0].get_text().get_text() != first_header_text:
                continue
            if second_header_text is not None and table[0, 1].get_text().get_text() != second_header_text:
                continue
            return table
    return None


def test_global_report_reuses_leftover_space_on_page_one_instead_of_a_near_empty_last_page():
    """"Análisis por bloques" (primera sección del flujo consolidado) debe

    arrancar en el hueco libre que deja la página 1 (resumen ejecutivo +
    hallazgos + índice no llenan la página) en vez de forzar siempre una
    página nueva: al retirar las 3 gráficas, el contenido restante es más
    corto y, si cada sección sigue arrancando en una página en blanco, la
    nota metodológica final puede quedar sola en una última página casi
    vacía. Reutilizar ese hueco evita ese caso para una clase de tamaño
    normal (revisión de tutores: "evitar huecos grandes o páginas casi
    vacías tras eliminar las gráficas").
    """
    df_raw = _synthetic_traces(6)
    report = app.create_global_report(df_raw, model="fake", use_ai_text=False, generate_pdf=False)
    pages = build_global_report_pdf_pages(report)
    try:
        page1_texts = _all_page_texts(pages[0])
        assert "Hallazgos principales" in page1_texts
        assert "Análisis por bloques" in page1_texts, (
            "«Análisis por bloques» debería compartir la página 1 con el resumen ejecutivo, "
            "aprovechando su hueco libre, en vez de arrancar siempre en una página nueva"
        )

        # La última página no debe contener SOLO la nota metodológica: debe
        # compartir página con contenido sustancial (una tabla), no quedar
        # casi vacía.
        last_page = pages[-1]
        assert any(ax.tables for ax in last_page.axes), (
            "La última página no debería contener solo la nota metodológica final"
        )
    finally:
        for page in pages:
            plt.close(page)


def test_global_priority_table_paginates_for_a_large_class_without_truncating_students():
    """Con muchos alumnos, la tabla de priorización (página 2) no debe

    desbordar una sola página: debe continuar en página(s) siguientes,
    repitiendo la cabecera de columnas y con el título "— continuación",
    sin dejar ningún alumno fuera (nunca truncar).
    """
    df_raw = _synthetic_traces(40)
    report = app.create_global_report(df_raw, model="fake", use_ai_text=False, generate_pdf=False)
    pages = build_global_report_pdf_pages(report)
    try:
        assert len(pages) > 3, "40 alumnos no deberían caber en la estructura de 3 páginas sin paginar"

        priority_pages = [
            page for page in pages
            if any("Priorización para la revisión docente" in text for text in _all_page_texts(page))
        ]
        assert len(priority_pages) >= 2

        total_rows = 0
        for page in priority_pages:
            rows_here, headers = _table_rows_and_headers_on_page(page, 3)
            assert headers == ["Alumno", "Prioridad", "Motivos principales"], (
                "La cabecera de columnas debe repetirse en cada página de continuación"
            )
            total_rows += rows_here
        assert total_rows == 40, "Ningún alumno debe quedar fuera de la tabla de priorización"

        continuation_texts = [
            text for page in priority_pages for text in _all_page_texts(page)
            if "Priorización para la revisión docente — continuación" in text
        ]
        assert continuation_texts, 'Se esperaba el título "— continuación" en las páginas siguientes'

        # Cabecera/pie/fecha/numeración correctos en TODAS las páginas, incluidas las nuevas.
        for page in pages:
            texts = _all_page_texts(page)
            assert any(text.startswith("Página ") and " de " in text for text in texts)
        page_numbers = [
            text for page in pages for text in _all_page_texts(page) if text.startswith("Página ")
        ]
        assert page_numbers == [f"Página {i} de {len(pages)}" for i in range(1, len(pages) + 1)]
    finally:
        for page in pages:
            plt.close(page)


def test_global_student_summary_table_paginates_for_a_large_class_without_truncating_students():
    """Con muchos alumnos, la tabla resumen por alumno no debe desbordar una

    sola página: debe continuar en página(s) siguientes, repitiendo la
    cabecera de columnas, con el título "— continuación", y sin dejar
    ningún alumno fuera. Desde que "Análisis por bloques"/"Resumen por
    alumno"/"Categorías y niveles para revisar" fluyen en un único
    `_PdfFlow` (ya no una página fija cada una), una misma página puede
    contener el final de una sección y el arranque de la siguiente, así que
    la tabla se localiza por su cabecera ("Alumno" en la primera columna),
    no por ser la primera tabla de la página.
    """
    df_raw = _synthetic_traces(40)
    report = app.create_global_report(df_raw, model="fake", use_ai_text=False, generate_pdf=False)
    pages = build_global_report_pdf_pages(report)
    try:
        summary_pages = [
            page for page in pages
            if _find_table_by_first_header(page, "Alumno", "Niveles intentados") is not None
        ]
        assert len(summary_pages) >= 2

        total_rows = 0
        for page in summary_pages:
            table = _find_table_by_first_header(page, "Alumno", "Niveles intentados")
            total_rows += max(row for row, _col in table.get_celld())
        assert total_rows == 40, "Ningún alumno debe quedar fuera de la tabla resumen"

        assert any(
            "Tabla resumen por alumno — continuación" in text
            for page in summary_pages for text in _all_page_texts(page)
        )

        # "Categorías y niveles para revisar" debe seguir existiendo DESPUÉS
        # de las páginas de continuación, no perderse.
        assert any(
            "Categorías y niveles para revisar" in text for page in pages for text in _all_page_texts(page)
        )
    finally:
        for page in pages:
            plt.close(page)


def test_paginated_table_never_splits_a_row_across_pages():
    """Cada fila (envuelta en varias líneas si es larga) debe aparecer

    completa en una sola página: nunca la mitad de una fila en una página y
    el resto en la siguiente.
    """
    df = pd.DataFrame(
        [{"Alumno": f"alumno_{i}", "Prioridad": "Sin prioridad destacada", "Motivos principales": "motivo breve"} for i in range(80)]
    )
    flow = _PdfFlow("Informe global de clase", None)
    flow._start_page()
    flow.add_paginated_table(
        df, list(df.columns), title="Prueba", continuation_title="Prueba — continuación",
        col_widths=[0.11, 0.24, 0.65],
    )
    all_student_ids = set()
    for page in flow.pages:
        tables = [ax.tables[0] for ax in page.axes if ax.tables]
        if not tables:
            continue
        table = tables[0]
        n_rows = max(row for row, _col in table.get_celld())
        for row in range(1, n_rows + 1):
            all_student_ids.add(table[row, 0].get_text().get_text())
    assert all_student_ids == {f"alumno_{i}" for i in range(80)}
    for page in flow.pages:
        plt.close(page)


def test_add_table_wraps_long_cell_text_instead_of_overflowing():
    """Una celda con texto largo (p.ej. "Motivos principales" en la tabla de

    priorización) debe ajustarse con saltos de línea dentro de la celda, no
    desbordar el borde de la tabla (bug detectado en revisión visual: cadenas
    largas se recortaban a mitad de palabra en el borde derecho de la tabla).
    """
    long_motivo = (
        "porcentaje de niveles superados inferior a la media del grupo "
        "(95,65 % frente al 97,91 %); más intentos por nivel de lo habitual; "
        "menor fluidez al primer intento; 1 nivel intentado sin superar"
    )
    df = pd.DataFrame(
        [{"Alumno": "alu_b", "Prioridad": "Priorizar revisión", "Motivos principales": long_motivo}]
    )
    flow = _PdfFlow("Informe global de clase", None)
    flow._start_page()
    flow.add_table(df, list(df.columns), max_rows=1, col_widths=[0.11, 0.24, 0.65])
    table = next(ax.tables[0] for ax in flow._fig.axes if ax.tables)
    body_cell = table[1, 2]
    text = body_cell.get_text().get_text()
    assert "\n" in text, "El texto largo debe ajustarse con saltos de línea, no desbordar la celda"
    assert all(len(line) <= 70 for line in text.split("\n"))
    for page in flow.pages:
        plt.close(page)


def test_individual_niveles_para_revisar_is_a_short_curated_list():
    """El informe individual ya no incluye el desglose completo de todos los

    niveles intentados (revisión de tutores): tampoco la selección nueva
    basada en evidencias, "Niveles para revisar" (fase 6,
    `metrics["niveles_para_revisar"]"), que está acotada a un máximo de 3
    (`teacher_evidence_selection.MAX_LEVELS_TO_REVIEW`). Con un alumno de
    40 niveles intentados, el informe debe seguir mostrando como mucho esa
    selección curada — no los 40.
    """
    student = "alumno_0"
    events = []
    minute = 0
    for i in range(40):
        level = f"custom_level_{i}"
        events.append(level_event(student, level, INIT, t(minute)))
        events.append(level_event(student, level, COMPLETED, t(minute + 1), success=True))
        minute += 2
    df_raw = events_df(events)

    report = app.create_individual_report(
        df_raw, student_id=student, model="fake", use_ai_text=False, generate_pdf=False
    )
    assert len(report.metrics["niveles_a_revisar"]) <= 5
    assert len(report.metrics["niveles_para_revisar"]) <= 3

    pages = build_individual_report_pdf_pages(report)
    try:
        all_texts = [text for page in pages for text in _all_page_texts(page)]
        assert "Niveles para revisar" in all_texts
        assert "Detalle complementario" not in all_texts
        # Ninguna tabla del informe (comparación con la clase incluida) puede
        # llegar a 40 filas: la selección curada nunca vuelca todos los niveles.
        for page in pages:
            for ax in page.axes:
                for table in ax.tables:
                    total_data_rows = max(row for row, _col in table.get_celld())
                    assert total_data_rows < 40
    finally:
        for page in pages:
            plt.close(page)


def test_individual_report_pdf_pages_never_orphan_heading_from_its_table():
    """"Niveles que conviene revisar" (u otro título seguido de tabla) nunca

    debe quedar solo al final de una página con su tabla en la página
    siguiente (bug detectado en revisión visual).
    """
    df_raw = _synthetic_traces(6)
    report = app.create_individual_report(
        df_raw, student_id="alumno_0", model="fake", use_ai_text=False, generate_pdf=False
    )
    pages = build_individual_report_pdf_pages(report)
    try:
        for page in pages:
            texts = _all_page_texts(page)
            if "Niveles que conviene revisar" in texts:
                assert page.axes and any(ax.tables for ax in page.axes), (
                    "«Niveles que conviene revisar» quedó huérfano: su tabla no está en la misma página"
                )
    finally:
        for page in pages:
            plt.close(page)


# --- _figures_on_pdf_pages: sin páginas de figuras a medio llenar ---


def test_figures_on_pdf_pages_gives_lone_odd_figure_a_full_slot():
    figures = []
    for _ in range(3):
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        figures.append(fig)

    pages = _figures_on_pdf_pages(figures, plt)
    assert len(pages) == 2
    assert len(pages[0].axes) == 2
    assert len(pages[1].axes) == 1
    # La figura suelta usa un hueco que arranca cerca del borde inferior de la
    # página (como el hueco casi completo), no el hueco superior de la pareja
    # (que empieza a media altura, y = 0.54, dejando la mitad inferior en
    # blanco). `imshow` ajusta la posición final al aspect ratio de la
    # imagen, así que se comprueba el borde inferior, no la altura exacta.
    lone_slot = pages[1].axes[0].get_position()
    assert lone_slot.y0 < 0.3
    for page in pages:
        plt.close(page)


# --- _markdown_to_pdf_pages: sin encabezados huérfanos al final de página ---


def test_markdown_to_pdf_pages_keeps_heading_with_its_first_line():
    """Un encabezado ("## .../"### ...") nunca debe quedar como última línea de

    una página salvo que sea también la última línea de todo el documento
    (es decir, que no tuviera ninguna línea de cuerpo detrás que "arrastrar").
    """
    # Nº de líneas "p" que llenan casi toda la página (presupuesto 0.84, cada
    # línea "p" cuesta _pdf_line_step("p")): deja justo hueco para el
    # encabezado "## Sección final" pero NO para su primera línea de cuerpo,
    # que es exactamente el caso que el guardado contra huérfanos protege.
    budget = 0.84 - _pdf_line_step("h1")
    num_filler = int(budget // _pdf_line_step("p")) - 1
    filler_lines = "\n\n".join(f"Línea de relleno número {i}." for i in range(num_filler))
    markdown = f"# Título\n\n{filler_lines}\n\n## Sección final\n\nCuerpo de la sección final."
    pages = _markdown_to_pdf_pages(markdown, "Título")
    assert len(pages) >= 2

    all_lines = [line for page in pages for line in page]
    for page_index, page in enumerate(pages):
        if not page:
            continue
        last_kind, last_text = page[-1]
        if last_kind in ("h2", "h3"):
            assert (last_kind, last_text) == all_lines[-1], (
                f"Encabezado huérfano al final de la página {page_index}: {last_text!r}"
            )


# --- Revisión de tutores: ocultar "Perfil de aprendizaje", el desglose completo
# de niveles y las 3 gráficas que duplicaban tablas, en el PDF ---


def test_individual_pdf_never_mentions_perfil_de_aprendizaje():
    """El PDF individual no debe mostrar la etiqueta "Perfil de aprendizaje" ni

    ninguno de sus valores posibles (`classify_learning_profile`): el cálculo
    se conserva en `metrics["perfil_aprendizaje"]" para uso interno, pero deja
    de mostrarse en el informe (revisión de tutores).
    """
    df_raw = _synthetic_traces(6)
    report = app.create_individual_report(
        df_raw, student_id="alumno_0", model="fake", use_ai_text=False, generate_pdf=False
    )
    assert report.metrics.get("perfil_aprendizaje"), "La métrica interna debe seguir calculándose"

    pages = build_individual_report_pdf_pages(report)
    try:
        all_texts = [text for page in pages for text in _all_page_texts(page)]
        joined = " ".join(all_texts)
        assert "Perfil de aprendizaje" not in joined
        for valor_posible in (
            "perfil que puede necesitar apoyo", "perfil eficiente", "perfil persistente", "perfil estable",
        ):
            assert valor_posible not in joined.lower()
    finally:
        for page in pages:
            plt.close(page)


def test_individual_pdf_contains_all_required_sections():
    """El PDF individual debe conservar: resumen del alumno, comparación

    descriptiva con la clase, recomendaciones y "Niveles para revisar"
    (fase 6: selección basada en evidencias, sustituye a la antigua
    "Niveles que conviene revisar" por número de intentos).
    """
    df_raw = _synthetic_traces(6)
    report = app.create_individual_report(
        df_raw, student_id="alumno_0", model="fake", use_ai_text=False, generate_pdf=False
    )
    pages = build_individual_report_pdf_pages(report)
    try:
        all_texts = [text for page in pages for text in _all_page_texts(page)]
        assert "Resumen del alumno" in all_texts
        assert "Comparación descriptiva con la clase" in all_texts
        assert "Recomendaciones" in all_texts
        assert "Niveles para revisar" in all_texts
    finally:
        for page in pages:
            plt.close(page)


def test_individual_pdf_fits_a_dense_report_in_one_or_two_pages_without_stranding_the_note():
    """Regresión (con el criterio de longitud vigente: "no fuerces una sola

    página, evita crecer innecesariamente, 1-2 páginas está bien"): un
    alumno con actividad densa (tabla de comparación + 3 recomendaciones +
    niveles/evidencias/progreso de la fase 6) debe caber en 1-2 páginas,
    con la nota metodológica completa y sin quedar sola en una página casi
    vacía (bug original detectado en revisión visual: una página 2 con
    ÚNICAMENTE la nota de privacidad).
    """
    df_raw = _heavy_individual_traces()
    report = app.create_individual_report(
        df_raw, student_id="alumno_denso", model="fake", use_ai_text=False, generate_pdf=False
    )
    # Confirma que el escenario sintético reproduce el perfil denso real:
    # tabla de niveles a su tope (5 filas) y las 3 recomendaciones posibles.
    assert len(report.metrics["niveles_a_revisar"]) == 5
    recomendaciones = _extract_recommendations_from_markdown(report.markdown)
    assert len(recomendaciones) == 3

    pages = build_individual_report_pdf_pages(report)
    try:
        assert len(pages) <= 2, "Un informe individual denso como este debe caber en 1-2 páginas"

        all_texts = [text for page in pages for text in _all_page_texts(page)]
        joined = " ".join(all_texts)
        assert "Nota metodológica y de privacidad" in joined
        assert "todas las recomendaciones requieren revisión docente" in joined.lower(), (
            "La nota de privacidad debe aparecer completa, no cortada"
        )

        note_page = next(
            page for page in pages
            if any(
                "Nota metodológica" in t.get_text() or "recomendaciones requieren revisión docente" in t.get_text()
                for t in page.texts
            )
        )
        if len(pages) == 2 and note_page is pages[-1]:
            # El bug original: una segunda página con SOLO la nota. Con más
            # de 2-3 líneas de texto propio en esa página, no es ese caso.
            own_lines = [
                t for t in note_page.texts
                if t.get_text().strip() and t not in (
                    line for line in note_page.texts
                    if line.get_text() in (report.metrics.get("student_id", ""),)
                )
            ]
            assert len(own_lines) > 3, "La nota no debe quedar sola en una página casi vacía"

        # La nota no debe desbordar el área de contenido de su página (nunca
        # debe solaparse con el pie): sus propias líneas, no el pie de
        # página en sí (que vive deliberadamente más abajo, fuera del área
        # de contenido, y no debe confundirse con un desbordamiento).
        note_lines = [
            t for t in note_page.texts
            if "Nota metodológica" in t.get_text() or "recomendaciones requieren revisión docente" in t.get_text()
        ]
        assert note_lines
        last_note_y = min(t.get_position()[1] for t in note_lines)
        assert last_note_y >= 0.055, "La nota no debe invadir el margen inferior de la página"
    finally:
        for page in pages:
            plt.close(page)


def test_global_pdf_does_not_generate_the_three_removed_charts():
    """Ninguna de las 3 gráficas retiradas (duplicaban su tabla) debe aparecer

    en ningún eje del PDF global, sea cual sea el tamaño de la clase.
    """
    df_raw = _synthetic_traces(12)
    report = app.create_global_report(df_raw, model="fake", use_ai_text=False, generate_pdf=False)
    pages = build_global_report_pdf_pages(report)
    try:
        chart_titles = {ax.get_title() for page in pages for ax in page.axes if ax.get_title()}
        for titulo_grafica in (
            "Tasa de éxito por bloque",
            "Porcentaje de niveles superados por alumno",
            "10 niveles con mayor mediana de intentos",
        ):
            assert titulo_grafica not in chart_titles
    finally:
        for page in pages:
            plt.close(page)


def test_global_pdf_still_contains_required_sections_and_tables():
    """El PDF global debe seguir incluyendo recomendaciones, priorización

    docente, las tablas resumidas por bloque y alumno, y las nuevas
    secciones de evidencias docentes de la fase 7 (categorías/niveles,
    patrones, progreso observado, ejemplos)."""
    df_raw = _synthetic_traces(6)
    report = app.create_global_report(df_raw, model="fake", use_ai_text=False, generate_pdf=False)
    pages = build_global_report_pdf_pages(report)
    try:
        all_texts = [text for page in pages for text in _all_page_texts(page)]
        assert "Revisión docente" in all_texts
        assert "Recomendaciones" in all_texts
        assert "Priorización para la revisión docente" in all_texts
        assert "Análisis por bloques" in all_texts
        assert "Resumen por bloque" in all_texts
        assert "Resumen por alumno" in all_texts
        assert "Tabla resumen por alumno" in all_texts
        assert "Categorías y niveles para revisar" in all_texts
        assert "Patrones del proceso" in all_texts
        assert "Progreso observado" in all_texts
        assert "Ejemplos representativos" in all_texts
    finally:
        for page in pages:
            plt.close(page)
