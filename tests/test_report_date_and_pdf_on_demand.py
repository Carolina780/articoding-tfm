"""Tests de la revisión manual (secciones 1, 2 y 6): fecha del informe,

nombre de los PDF, generación bajo demanda sin repetir la llamada al modelo
de lenguaje, y los tres estados del origen de las recomendaciones
(llm/fallback/mixed), genéricos para cualquier proveedor.
"""

from __future__ import annotations

import json
from datetime import date
from unittest import mock

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import pandas as pd

import app
from src.xapi_report import (
    _pdf_origin_note,
    global_report_to_pdf_bytes,
    individual_report_to_pdf_bytes,
    recommendation_origin_message,
    recommendation_origin_state,
)

from .conftest import events_df, level_event, t

INIT = "http://adlnet.gov/expapi/verbs/initialized"
COMPLETED = "http://adlnet.gov/expapi/verbs/completed"


def _as_json(texto: str) -> str:
    return json.dumps({"recomendacion": texto})


def _synthetic_traces(num_students: int = 6, repeat_first_level: bool = False) -> pd.DataFrame:
    """Con `repeat_first_level=True`, todos los alumnos fallan una vez el

    primer nivel antes de superarlo: esto da exactamente un candidato de
    recomendación (necesario para que haya algo que pedirle a Ollama; con
    todos los niveles superados al primer intento no se propone ningún
    candidato, y estos tests de "no volver a llamar a Ollama" necesitan que
    sí se haya llamado al menos una vez la primera vez).
    """
    levels = ["basic_operators_1", "basic_operators_2"]
    events = []
    minute = 0
    for i in range(num_students):
        student = f"alumno_{i}"
        for idx, level in enumerate(levels):
            if repeat_first_level and idx == 0:
                events.append(level_event(student, level, INIT, t(minute)))
                events.append(level_event(student, level, COMPLETED, t(minute + 1), success=False))
                minute += 2
            events.append(level_event(student, level, INIT, t(minute)))
            events.append(level_event(student, level, COMPLETED, t(minute + 1), success=True))
            minute += 2
    return events_df(events)


# --- Sección 1: fecha del informe y nombre del PDF ---


def test_global_pdf_filename_matches_expected_format():
    assert app.global_pdf_filename(date(2026, 4, 22)) == "informe_global_clase_220426.pdf"


def test_individual_pdf_filename_matches_expected_format():
    assert app.individual_pdf_filename("alu_b", date(2026, 4, 22)) == "informe_individual_alu_b_220426.pdf"


def test_individual_pdf_filename_sanitizes_identifier():
    assert app.individual_pdf_filename("al/um no*1", date(2026, 4, 22)) == "informe_individual_al_um_no_1_220426.pdf"


def test_pdf_filenames_never_hardcode_a_date():
    """El sufijo depende siempre de `fecha`; dos fechas distintas producen dos

    nombres distintos, y ninguna función tiene una fecha fija de por medio.
    """
    assert app.global_pdf_filename(date(2026, 1, 1)) != app.global_pdf_filename(date(2026, 12, 31))
    assert app.global_pdf_filename(date(2026, 1, 1)) == "informe_global_clase_010126.pdf"


def test_create_global_report_stores_the_chosen_date():
    df_raw = _synthetic_traces(6)
    report = app.create_global_report(
        df_raw, model="fake", use_ai_text=False, generate_pdf=False, fecha=date(2026, 4, 22)
    )
    assert report.fecha == date(2026, 4, 22)


def test_create_individual_report_stores_the_chosen_date():
    df_raw = _synthetic_traces(6)
    report = app.create_individual_report(
        df_raw, student_id="alumno_0", model="fake", use_ai_text=False, generate_pdf=False, fecha=date(2026, 4, 22),
    )
    assert report.fecha == date(2026, 4, 22)


def test_global_pdf_header_shows_the_report_date_not_todays_date():
    """La fecha ya asociada al informe se conserva aunque el PDF se cree

    después (generación bajo demanda): la cabecera del PDF nunca debe usar
    la fecha "de hoy" del momento de la descarga.
    """
    df_raw = _synthetic_traces(6)
    report = app.create_global_report(
        df_raw, model="fake", use_ai_text=False, generate_pdf=False, fecha=date(2020, 1, 15),
    )
    assert report.fecha == date(2020, 1, 15)
    assert app.global_pdf_filename(report.fecha) == "informe_global_clase_150120.pdf"

    from src.xapi_report import build_global_report_pdf_pages

    pages = build_global_report_pdf_pages(report)
    try:
        header_texts = [t.get_text() for t in pages[0].texts]
        assert any("Fecha del informe: 15/01/2020" in text for text in header_texts)
        today_str = date.today().strftime("%d/%m/%Y")
        if today_str != "15/01/2020":
            assert not any(today_str in text for text in header_texts)
    finally:
        for page in pages:
            plt.close(page)


# --- Sección 2: generación de PDF bajo demanda, sin volver a llamar a Ollama ---


def test_on_demand_pdf_generation_never_calls_ollama_again():
    df_raw = _synthetic_traces(6, repeat_first_level=True)
    call_count = {"n": 0}

    def fake_generate(prompt: str, model: str = "x", **kwargs) -> str:
        call_count["n"] += 1
        return _as_json(
            "Resolver el nivel basic_operators_1 en clase paso a paso, dado que presenta una mediana "
            "de 2 intentos frente a la mediana del grupo de 1,5 intentos, con el fin de comprobar si "
            "el grupo reduce el número de intentos en niveles similares posteriores."
        )

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate), mock.patch(
        "app.available_ram_gb", return_value=64.0
    ):
        report = app.create_global_report(
            df_raw, model="fake", use_ai_text=True, generate_pdf=False, fecha=date(2026, 4, 22),
        )

    assert report.pdf == b""
    calls_after_report = call_count["n"]
    assert calls_after_report > 0, "El informe debía haber llamado a Ollama al menos una vez"

    markdown_before = report.markdown
    pdf_bytes = global_report_to_pdf_bytes(report)

    assert call_count["n"] == calls_after_report, "El PDF bajo demanda no debe volver a llamar a Ollama"
    assert report.markdown == markdown_before, "Las recomendaciones ya aceptadas deben conservarse"
    assert report.fecha == date(2026, 4, 22), "La fecha elegida debe conservarse al crear el PDF más tarde"
    assert pdf_bytes


def test_on_demand_individual_pdf_generation_never_calls_ollama_again():
    df_raw = _synthetic_traces(6, repeat_first_level=True)
    call_count = {"n": 0}

    def fake_generate(prompt: str, model: str = "x", **kwargs) -> str:
        call_count["n"] += 1
        return _as_json(
            "Revisar con alumno_0 el nivel basic_operators_1, superado tras 2 intentos, comparando "
            "el primer intento con la solución final, con el fin de comprobar qué cambio permitió "
            "alcanzar la solución."
        )

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate), mock.patch(
        "app.available_ram_gb", return_value=64.0
    ):
        report = app.create_individual_report(
            df_raw, student_id="alumno_0", model="fake", use_ai_text=True, generate_pdf=False,
            fecha=date(2026, 4, 22),
        )

    calls_after_report = call_count["n"]
    assert calls_after_report > 0

    pdf_bytes = individual_report_to_pdf_bytes(report)

    assert call_count["n"] == calls_after_report
    assert report.fecha == date(2026, 4, 22)
    assert pdf_bytes


# --- Sección 6: origen de las recomendaciones (Ollama / respaldo), sin

# tecnicismos ni "IA local" fija ---


# --- Estados llm / fallback / mixed (generalización del origen: sección 2) ---


def test_recommendation_origin_state_fallback_when_ai_not_attempted():
    assert recommendation_origin_state(ai_attempted=False, llm_used=False, partial_fallback=False) == "fallback"


def test_recommendation_origin_state_fallback_when_llm_attempted_but_unused():
    assert recommendation_origin_state(ai_attempted=True, llm_used=False, partial_fallback=False) == "fallback"


def test_recommendation_origin_state_llm_when_fully_accepted():
    assert recommendation_origin_state(ai_attempted=True, llm_used=True, partial_fallback=False) == "llm"


def test_recommendation_origin_state_mixed_when_partially_accepted():
    assert recommendation_origin_state(ai_attempted=True, llm_used=True, partial_fallback=True) == "mixed"


def test_recommendation_origin_message_matches_exact_specified_texts():
    assert recommendation_origin_message(True, True, False) == (
        "Recomendaciones redactadas con un modelo de lenguaje a partir de las evidencias y "
        "resultados observables del informe, y sometidas a validación automática."
    )
    assert recommendation_origin_message(True, False, False) == (
        "Recomendaciones generadas automáticamente a partir de las evidencias y resultados "
        "observables del informe."
    )
    assert recommendation_origin_message(False, False, False) == (
        "Recomendaciones generadas automáticamente a partir de las evidencias y resultados "
        "observables del informe."
    )
    assert recommendation_origin_message(True, True, True) == (
        "Algunas recomendaciones fueron redactadas con un modelo de lenguaje y otras se "
        "generaron mediante el método de respaldo basado en métricas."
    )


def test_pdf_origin_note_matches_recommendation_origin_message():
    for ai_attempted, llm_used, partial_fallback in (
        (False, False, False), (True, True, False), (True, False, False), (True, True, True),
    ):
        assert _pdf_origin_note(ai_attempted, llm_used, partial_fallback) == recommendation_origin_message(
            ai_attempted, llm_used, partial_fallback
        )


def test_origin_texts_never_mention_ollama_provider_url_or_no_ai_mode():
    """No aparece "Ollama", "modo sin IA", proveedor, modelo concreto ni URL

    en ninguno de los tres estados (sección 2: generalización del origen).
    """
    for ai_attempted, llm_used, partial_fallback in (
        (False, False, False), (True, True, False), (True, False, False), (True, True, True),
    ):
        note = _pdf_origin_note(ai_attempted, llm_used, partial_fallback)
        message = recommendation_origin_message(ai_attempted, llm_used, partial_fallback)
        for text in (note, message):
            lowered = text.lower()
            for forbidden in (
                "ollama", "modo sin ia", "ram", "memoria", "conexión", "timeout",
                "localhost", "http", "puerto", "llama3", "qwen",
            ):
                assert forbidden not in lowered, f'"{forbidden}" no debería aparecer en: {text!r}'


def test_recommendations_heading_never_mentions_provider_regardless_of_host():
    """El título de la sección de recomendaciones es genérico para cualquier

    modelo de lenguaje configurado, tanto si el servidor es local como si
    es remoto (sección 2: "los informes deben funcionar tanto con Ollama
    como con cualquier otro LLM").
    """
    from src.ollama_runtime import OllamaRuntimeConfig

    for base_url in ("http://localhost:11434", "http://otro-equipo-remoto.example:11434"):
        config = OllamaRuntimeConfig(
            model="llama3:latest", base_url=base_url, min_available_ram_gb=6.0, keep_alive=0,
        )
        heading = app._recommendations_heading(config)
        assert heading == "## Recomendaciones"
        assert "local" not in heading.lower()
        assert "Ollama" not in heading
