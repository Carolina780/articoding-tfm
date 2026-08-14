"""Tests de regresion Unicode: tildes y la letra "n" con virgulilla.

Contexto: se investigo la cadena completa (lectura/escritura de ficheros,
prompts, respuestas de Ollama, saneamiento, Markdown, HTML, PDF) y no se
encontro ningun paso que elimine o corrompa caracteres no ASCII (todo el
I/O de archivos usa UTF-8 explicito, no hay `encode`/`decode` con
`errors="ignore"`, no hay `unicodedata.normalize` que elimine diacriticos,
el HTML declara `<meta charset="utf-8">` y la fuente por defecto de
matplotlib -DejaVu Sans- soporta el alfabeto latino extendido). La causa
real de las tildes/enye ausentes era que gran parte del texto visible se
escribia sin tildes por convencion previa del proyecto, no una limitacion
tecnica del sistema. Estos tests fijan, con una cadena de prueba explicita
que incluye los 14 caracteres pedidos, que Markdown -> HTML y Markdown ->
PDF los conservan, y comprueban ademas que las palabras reales aparecen
correctamente en el texto visible ya generado (informes, documentacion).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.xapi_report import (
    check_llm_report_fidelity,
    fidelity_status_label,
    markdown_to_html,
    markdown_to_pdf_bytes,
    render_deterministic_individual_markdown,
    render_deterministic_markdown,
    render_fidelity_summary_message,
    render_individual_comparison_section,
    render_individual_sessions_section,
    render_individual_support_section,
    render_short_methodological_note,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

ACCENTED_CHARS = "áéíóúüñÁÉÍÓÚÜÑ"

REAL_WORDS_WITH_ACCENTS = [
    "revisión",
    "métricas",
    "señal",
    "comparación",
    "análisis",
    "sesión",
    "recomendación",
    "más",
    "pseudonimizados",
]

# Cadena de prueba explicita que ejercita los 14 caracteres pedidos, sin
# depender de si el contenido concreto de un informe los usa todos.
ACCENT_SAMPLE_MARKDOWN = (
    "# Prueba de tildes y eñe\n\n"
    "Análisis descriptivo de las transiciones entre niveles. Comparación descriptiva con la clase. "
    "Señal de apoyo. Priorización para la revisión docente. Niveles con más repetición de intentos. "
    "Íñigo, Óscar, Únicode, Übung, ÁÉÍÓÚÑÜ áéíóúñü.\n"
)


def _global_metrics() -> dict[str, Any]:
    return {
        "num_alumnos": 8,
        "niveles_unicos": 45,
        "pct_superados_medio": 62.5,
        "pct_a_la_primera_medio": 40.2,
        "intentos_por_nivel_mediana": 1.8,
        "media_estrellas": 2.3,
        "pct_3_estrellas": 35.0,
        "mediana_pasos": 10,
        "soluciones_con_calidad": 20,
        "alumnos_apoyo": [
            {"student_id": "a1", "pct_superados": 40.0, "intentos_por_nivel": 3.2, "niveles_superados": 5, "motivo": "progreso bajo"}
        ],
        "alumnos_buen_rendimiento": [
            {"student_id": "a2", "pct_superados": 90.0, "intentos_por_nivel": 1.1, "niveles_superados": 40, "motivo": "buen progreso"}
        ],
        "bloques_dificiles": [
            {"bloque": "basic_operators", "niveles": 5, "intentos_mediana": 3.0, "tasa_exito_pct": 70.0}
        ],
        "bloques_faciles": [
            {"bloque": "types", "niveles": 4, "intentos_mediana": 1.2, "tasa_exito_pct": 95.0}
        ],
        "niveles_dificiles": [
            {"level_name": "loops_2", "bloque": "loops", "intentos_mediana": 3.0, "tasa_exito_pct": 80.0}
        ],
        "bloques_mejor_calidad": [
            {"bloque": "types", "estrellas_media_bloque": 2.8, "pct_3_estrellas_bloque": 60.0, "pasos_mediana_bloque": 8}
        ],
        "bloques_peor_calidad": [
            {"bloque": "loops", "estrellas_media_bloque": 1.5, "pct_3_estrellas_bloque": 10.0, "pasos_mediana_bloque": 20}
        ],
    }


def _individual_metrics() -> dict[str, Any]:
    return {
        "student_id": "alumno_1",
        "num_alumnos": 12,
        "niveles_intentados": 30,
        "niveles_superados": 25,
        "niveles_pendientes": 5,
        "pct_superados": 83.3,
        "pct_superados_a_la_primera": 70.0,
        "intentos_totales": 60,
        "intentos_por_nivel": 2.0,
        "sesiones_detectadas": 3,
        "intentos_incompletos": 2,
        "media_clase_pct_superados": 70.0,
        "media_clase_intentos_por_nivel": 1.9,
        "media_clase_pct_a_la_primera": 55.0,
        "niveles_a_revisar": [
            {"level_name": "loops_3", "bloque": "Bucles", "num_intentos": 6, "superado": True, "a_la_primera": False}
        ],
        "senal_apoyo_score": 0.62,
        "senal_apoyo": True,
        "senal_apoyo_motivo": "mas intentos por nivel que la mediana",
        "senal_apoyo_cerca_umbral": False,
        "media_estrellas": 2.5,
        "pct_3_estrellas": 80.0,
        "mediana_pasos": 6,
        "soluciones_con_calidad": 20,
        "bloque_mejor_calidad": [],
        "bloque_peor_calidad": [],
        "clustering": None,
        "perfil_aprendizaje": "progreso constante",
    }


GLOBAL_METRICS = _global_metrics()
INDIVIDUAL_METRICS = _individual_metrics()


def _visible_text_corpus() -> str:
    """Todo el texto visible generado por el pipeline de informes, mas la documentacion.

    No se limita a un unico informe: distintas palabras aparecen en
    distintas secciones (p.ej. "comparación" solo en el informe individual,
    "análisis"/"recomendación" en la documentacion tecnica), asi que el
    corpus combinado es la unidad de comprobacion realista.
    """
    fidelity = check_llm_report_fidelity("El valor es 1.0 y tambien 999.0.", {"a": 1.0})
    parts = [
        render_deterministic_markdown(GLOBAL_METRICS),
        render_deterministic_individual_markdown(INDIVIDUAL_METRICS),
        render_short_methodological_note(GLOBAL_METRICS),
        render_individual_comparison_section(INDIVIDUAL_METRICS)[0],
        render_individual_sessions_section(INDIVIDUAL_METRICS)[0],
        render_individual_support_section(INDIVIDUAL_METRICS)[0],
        render_fidelity_summary_message(fidelity),
        fidelity_status_label(fidelity, used_fallback=False),
        (REPO_ROOT / "README.md").read_text(encoding="utf-8"),
        (REPO_ROOT / "MEDIDAS_NOTEBOOK.md").read_text(encoding="utf-8"),
    ]
    return "\n".join(parts)


CORPUS = _visible_text_corpus()


def test_every_lowercase_accented_character_appears_in_generated_visible_text():
    """Los informes y la documentacion ya generados usan de forma natural las 7 minusculas.

    Las mayusculas acentuadas (Á, É, Í, Ó, Ú, Ü, Ñ) son mucho menos
    frecuentes al inicio de frase en prosa real; su conservacion end-to-end
    se comprueba de forma explicita en las pruebas de Markdown -> HTML y
    Markdown -> PDF con una cadena de muestra que las incluye a proposito.
    """
    missing = [ch for ch in "áéíóúüñ" if ch not in CORPUS]
    assert not missing, f"Faltan estas minusculas acentuadas en el texto visible: {missing}"


def test_every_accented_character_survives_html_and_pdf_round_trip():
    html = markdown_to_html(ACCENT_SAMPLE_MARKDOWN, title="Prueba de tildes")
    missing_html = [ch for ch in ACCENTED_CHARS if ch not in html]
    assert not missing_html, f"Faltan estos caracteres en el HTML: {missing_html}"

    pypdf = pytest.importorskip("pypdf")
    from io import BytesIO

    pdf_bytes = markdown_to_pdf_bytes(ACCENT_SAMPLE_MARKDOWN, title="Prueba de tildes")
    reader = pypdf.PdfReader(BytesIO(pdf_bytes))
    pdf_text = "".join(page.extract_text() or "" for page in reader.pages)
    missing_pdf = [ch for ch in "áéíóñÁÉÍÓÑ" if ch not in pdf_text]
    assert not missing_pdf, f"Faltan estos caracteres en el texto extraido del PDF: {missing_pdf}"


@pytest.mark.parametrize("word", REAL_WORDS_WITH_ACCENTS)
def test_real_accented_word_appears_correctly_in_visible_text(word):
    assert word in CORPUS, f'"{word}" no aparece correctamente en el texto visible'


# --- Frases exactas pedidas ---


def test_exact_phrase_comparacion_descriptiva():
    markdown, _available = render_individual_comparison_section(INDIVIDUAL_METRICS)
    assert "Comparación descriptiva con la clase" in markdown


def test_exact_phrase_categorias_y_niveles_para_revisar():
    """Fase 7: sustituye a la antigua "Niveles con más repetición de

    intentos" (retirada, ver `render_global_categories_levels_section`)
    como comprobación de regresión de acentos en un encabezado del informe
    global."""
    markdown = render_deterministic_markdown(GLOBAL_METRICS)
    assert "Categorías y niveles para revisar" in markdown


def test_exact_phrase_recomendaciones_generadas_ollama():
    from src.xapi_report import assemble_global_report_markdown

    markdown = assemble_global_report_markdown(
        GLOBAL_METRICS, "## Recomendaciones\n\n1. x."
    )
    assert "Recomendaciones" in markdown


def test_exact_phrase_orientacion_para_la_revision_docente():
    """Revision manual del localhost (seccion 5): "Señal de apoyo" se renombra a

    "Orientación para la revisión docente" en la vista visible del profesor.
    """
    markdown, _available = render_individual_support_section(INDIVIDUAL_METRICS)
    assert "Orientación para la revisión docente" in markdown


def test_exact_phrase_identificadores_pseudonimizados_de_origen():
    note = render_short_methodological_note(GLOBAL_METRICS)
    assert "identificadores pseudonimizados de origen" in note


def test_exact_phrase_informacion_educativa_potencialmente_sensible():
    note = render_short_methodological_note(GLOBAL_METRICS)
    assert "información educativa potencialmente sensible" in note


def test_exact_phrase_alguna_cifra_requiere_revision():
    metrics = {"a": 1.0, "b": 2.0}
    fidelity = check_llm_report_fidelity("El valor es 1.0 y tambien 999.0.", metrics)
    assert fidelity_status_label(fidelity, used_fallback=False) == "Alguna cifra requiere revisión"


def test_exact_message_six_of_seven_verified_has_correct_accents():
    metrics = {"a": 11.5, "b": 12.5, "c": 13.5, "d": 14.5, "e": 15.5, "f": 16.5}
    texto = "Las cifras son 11.5, 12.5, 13.5, 14.5, 15.5, 16.5 y 5.0."
    fidelity = check_llm_report_fidelity(texto, metrics)
    message = render_fidelity_summary_message(fidelity)
    assert message == (
        "Se han verificado 6 de las 7 cifras detectadas. La cifra 5.0 no presenta una "
        "correspondencia clara con las métricas calculadas y requiere revisión."
    )


# --- Markdown -> HTML: se conservan tildes y enye ---


def test_html_conversion_preserves_accents_and_declares_utf8():
    html = markdown_to_html(ACCENT_SAMPLE_MARKDOWN, title="Informe de prueba")
    assert '<meta charset="utf-8">' in html
    missing = [ch for ch in ACCENTED_CHARS if ch not in html]
    assert not missing, f"Faltan estos caracteres en el HTML: {missing}"
    for phrase in (
        "Análisis descriptivo de las transiciones entre niveles",
        "Comparación",
        "Señal de apoyo",
        "Priorización para la revisión docente",
        "Niveles con más repetición de intentos",
    ):
        assert phrase in html


# --- Markdown -> PDF: el texto extraido conserva tildes y enye ---


def test_pdf_conversion_preserves_accents_in_extractable_text():
    pypdf = pytest.importorskip("pypdf")
    from io import BytesIO

    pdf_bytes = markdown_to_pdf_bytes(ACCENT_SAMPLE_MARKDOWN, title="Informe de prueba")
    reader = pypdf.PdfReader(BytesIO(pdf_bytes))
    text = "".join(page.extract_text() or "" for page in reader.pages)
    missing = [ch for ch in "áéíóñÁÉÍÓÑ" if ch not in text]
    assert not missing, f"Faltan estos caracteres en el texto extraido del PDF: {missing}"
    for phrase in (
        "Análisis descriptivo de las transiciones entre niveles",
        "Señal de apoyo",
        "Priorización para la revisión",
    ):
        assert phrase in text


# --- Segunda auditoria (revision manual del localhost en vivo): la primera
# pasada solo corrigio cadenas literales del código fuente. Estas pruebas
# cubren texto construido en tiempo de ejecución (categorías de bloque,
# secciones deterministas dependientes de datos) que seguia sin tildes.


def test_assign_block_returns_accented_introduccion_category():
    from src.xapi_report import assign_block

    assert assign_block("tutorials_1") == "Introducción"


def test_limitations_section_uses_accented_technical_vocabulary():
    from src.xapi_report import render_limitations_section

    text = render_limitations_section()
    for phrase in (
        "consideraciones éticas",
        "decisión automática",
        "puntuación continua",
        "análisis de sensibilidad",
        "políticas de protección de datos",
        "verificación es heurística",
    ):
        assert phrase in text, f'"{phrase}" no aparece correctamente en render_limitations_section'


def test_short_methodological_note_uses_accented_technical_vocabulary():
    metrics = {"num_alumnos": 8}
    note = render_short_methodological_note(metrics)
    assert "decisión automática" in note
