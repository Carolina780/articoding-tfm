"""Tests de integracion de app.py tras retirar las interpretaciones del LLM.

Contexto (revision final del localhost y de los informes): Ollama ya solo
redacta la seccion de recomendaciones; el resto del informe es siempre
determinista. Estos tests comprueban con Ollama simulado (unittest.mock)
que:
- el fallback determinista (sin IA, Ollama caido, o verificacion fallida)
  sigue funcionando;
- una respuesta con encabezados extra ("Recomendaciones", "Nota final",
  "Perfil comparativo", "Calidad de soluciones") no produce secciones
  duplicadas en el informe final;
- la verificacion numerica solo marca "exito" con el 100% de las cifras
  verificadas, y "aviso" en cuanto falta alguna;
- el numero de alumnos y el resto de metricas se recalculan dinamicamente
  al cambiar el tamano de la muestra, sin depender de un valor fijo;
- no aparece clustering en el informe individual.
"""

from __future__ import annotations

import json
from unittest import mock

import pandas as pd
import pytest

import app


def _as_json(texto: str) -> str:
    """Envuelve un texto en el JSON `{"recomendacion": "..."}` que espera

    la reescritura controlada (`extract_rewrite_recomendacion`): desde la
    integración de esta estrategia, la respuesta cruda de Ollama simulada
    en los tests debe ser JSON, igual que en producción.
    """
    return json.dumps({"recomendacion": texto})

from .conftest import events_df, level_event, t

INIT = "http://adlnet.gov/expapi/verbs/initialized"
COMPLETED = "http://adlnet.gov/expapi/verbs/completed"


def _synthetic_traces(
    num_students: int, levels: list[str] | None = None, repeat_first_level: bool = True
) -> pd.DataFrame:
    """`num_students` alumnos con actividad en los mismos niveles (mismo bloque).

    Con `num_students >= 5` se supera el umbral que usa `build_global_metrics`
    para incluir un nivel en "niveles con mas repeticion de intentos"; con
    menos de 5 alumnos ese listado queda vacio (filtro de muestra minima).

    `repeat_first_level` (corrección definitiva, P6): TODOS los alumnos
    fallan una vez el primer nivel antes de superarlo (repetición uniforme,
    sin variar entre alumnos), mientras que el resto de niveles se superan al
    primer intento. Esto da, de forma predecible, EXACTAMENTE un candidato
    de recomendación (`select_global_recommendation_candidates`): el primer
    nivel, con una mediana de intentos por encima de la referencia del
    grupo. Necesario porque con `repeat_first_level=False` (el
    comportamiento original: todos superan todo al primer intento) no hay
    ninguna diferencia real frente a la referencia y la selección
    determinista de candidatos, correctamente, no propone ninguno — así que
    ya no hay nada que pedirle a Ollama.
    """
    levels = levels or ["basic_operators_1", "basic_operators_2"]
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


@pytest.fixture
def df_raw() -> pd.DataFrame:
    return _synthetic_traces(6)


@pytest.fixture(autouse=True)
def _sufficient_local_memory():
    """Evita que estos tests dependan de la RAM real disponible en la máquina

    que los ejecuta: la comprobación de memoria (`app.available_ram_gb`) se
    fija a un valor alto salvo que un test concreto la sobrescriba
    explícitamente para probar el propio comportamiento de respaldo por
    memoria (ver `tests/test_ollama_runtime_config.py`).
    """
    with mock.patch("app.available_ram_gb", return_value=64.0):
        yield



# Con `df_raw` (corrección definitiva, P6), la selección determinista de
# candidatos genera EXACTAMENTE un candidato: el nivel basic_operators_1
# (repetición por encima de la referencia del grupo, ver `_synthetic_traces`).
# Con la generación INDEPENDIENTE por candidato (tercera ronda de P6), cada
# candidato recibe su propia llamada y su propia respuesta de Ollama SIN
# numeración propia (una única recomendación por llamada); el numerado final
# que ve el docente lo añade `app.py` al ensamblar el informe.
def _fake_recommendations(prompt: str, model: str = "x", **kwargs) -> str:
    return _as_json(
        "Revisar el nivel basic_operators_1 en clase paso a paso, dado que presenta una "
        "mediana de 2 intentos frente a la mediana del grupo de 1,5 intentos, con el fin de "
        "comprobar si el grupo reduce el número de intentos en niveles similares posteriores."
    )


def _fake_recommendations_with_extra_headings(prompt: str, model: str = "x", **kwargs) -> str:
    # Encabezados sobrantes SIN mencion a clustering (ver test aparte para esa
    # comprobacion): esto aisla la prueba de saneamiento de encabezados de la
    # prueba de deteccion de referencias no justificadas a clustering. La
    # recomendación queda como una única línea limpia tras el saneamiento (el
    # validador rechaza saltos de línea internos), así que aquí no se añade
    # párrafo de cuerpo bajo los encabezados sobrantes, solo las propias
    # líneas de encabezado que deben desaparecer.
    return _as_json(
        "## Perfil comparativo de referencia\n\n"
        "## Recomendaciones\n\n"
        "Revisar el nivel basic_operators_1 en clase paso a paso, dado que presenta una "
        "mediana de 2 intentos frente a la mediana del grupo de 1,5 intentos, con el fin de "
        "comprobar si el grupo reduce el número de intentos en niveles similares "
        "posteriores.\n\n"
        "## Calidad de soluciones\n\n"
        "## Nota final"
    )


def _fake_recommendations_with_unjustified_clustering_mention(prompt: str, model: str = "x", **kwargs) -> str:
    return _as_json("1. El alumno encaja en un patron de progreso. 2. Revisar el bloque X.")


# --- Sin IA: modo determinista, terminologia correcta ---


def test_global_report_without_ai_uses_intentos_por_nivel_terminology(df_raw):
    report = app.create_global_report(df_raw, model="fake", use_ai_text=False, generate_pdf=False)
    assert report.llm_used is False
    assert "intentos por nivel" in report.markdown
    assert "Esfuerzo" not in report.markdown
    assert "Intensidad de intentos" not in report.markdown
    assert "Interpretacion generada" not in report.markdown
    assert "Interpretación generada" not in report.markdown


# --- Con IA, sin incidencias: exito ---


def test_global_report_with_clean_recommendations_is_success(df_raw):
    with mock.patch("app.generate_with_ollama", side_effect=_fake_recommendations):
        report = app.create_global_report(df_raw, model="fake", use_ai_text=True, generate_pdf=False)

    assert report.llm_used is True
    assert report.partial_fallback is False
    assert app.generation_status_level(report) == "success"
    assert report.generation_message == app._LLM_MESSAGE
    assert "## Recomendaciones" in report.markdown
    assert "intentos por nivel" in report.markdown
    assert "Esfuerzo" not in report.markdown


def test_accepted_recommendation_preserves_ollama_prose_verbatim_no_python_template(df_raw):
    """Confirma que Python NO sustituye el texto aceptado por una plantilla.

    El cuerpo exacto que devuelve Ollama (sin las cabeceras/numeración que
    `sanitize_llm_recommendations` recorta) debe aparecer literal en el
    Markdown final: ni una palabra reescrita, ni reordenada.
    """
    raw_text = (
        "Revisar el nivel basic_operators_1 en clase paso a paso, dado que presenta una "
        "mediana de 2 intentos frente a la mediana del grupo de 1,5 intentos, con el fin de "
        "comprobar si el grupo reduce el número de intentos en niveles similares posteriores."
    )

    def fake_generate(prompt: str, model: str = "x", **kwargs) -> str:
        return _as_json(raw_text)

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate):
        report = app.create_global_report(df_raw, model="fake", use_ai_text=True, generate_pdf=False)

    assert report.llm_used is True
    assert raw_text in report.markdown
    log = report.recommendation_attempt_log
    assert log["candidatos"][0]["intento_1_texto"] == raw_text


# --- Encabezados extra de Ollama: se descartan, sin duplicados ---


def test_global_report_strips_extra_headings_and_avoids_duplicate_sections(df_raw):
    with mock.patch("app.generate_with_ollama", side_effect=_fake_recommendations_with_extra_headings):
        report = app.create_global_report(df_raw, model="fake", use_ai_text=True, generate_pdf=False)

    assert report.markdown.count("## Calidad de soluciones") == 1
    assert report.markdown.count("## Recomendaciones") == 1
    assert "Perfil comparativo de referencia" not in report.markdown
    assert "## Nota final" not in report.markdown


def test_individual_report_strips_extra_headings_and_avoids_duplicate_sections(df_raw):
    global_report = app.build_global_report(df_raw, generate_pdf=False)
    student_id = global_report.resumen_alumno["student_id"].astype(str).iloc[0]

    # El candidato individual (consolidación) tiene su propia acción/finalidad,
    # distinta de la del candidato global: se define aquí una respuesta con
    # encabezados sobrantes propia para este caso, en vez de reutilizar
    # `_fake_recommendations_with_extra_headings` (pensada para el candidato
    # global).
    def fake_generate(prompt: str, model: str = "x", **kwargs) -> str:
        return _as_json(
            "## Perfil comparativo de referencia\n\n"
            "## Recomendaciones\n\n"
            f"Revisar con {student_id} el nivel basic_operators_1, superado tras 2 intentos, "
            "comparando el primer intento con la solución final, con el fin de comprobar qué "
            "cambio permitió alcanzar la solución.\n\n"
            "## Calidad de soluciones\n\n"
            "## Nota final"
        )

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate):
        report = app.create_individual_report(
            df_raw, student_id=student_id, model="fake", use_ai_text=True, generate_pdf=False
        )

    # Fase 6: "Calidad de soluciones" ya no es un encabezado propio del
    # informe individual (se fusionó dentro de "Resumen del recorrido"), así
    # que el duplicado inyectado por el LLM se elimina sin dejar ninguno.
    assert report.markdown.count("## Calidad de soluciones") == 0
    assert report.markdown.count("## Resumen del recorrido") == 1
    assert report.markdown.count("## Recomendaciones") == 1
    assert "Perfil comparativo de referencia" not in report.markdown
    assert "## Nota final" not in report.markdown
    for forbidden in ("cluster", "Cluster", "silhouette"):
        assert forbidden not in report.markdown


# --- Evidencia cualitativa: rechazo de cifras cuantitativas, reintento unico, fallback ---


def test_global_report_rejects_quantitative_figures_and_falls_back_after_both_attempts_invalid(df_raw):
    """Con evidencia cualitativa, CUALQUIER cifra cuantitativa se rechaza (no solo las

    "sin correspondencia"): si las dos respuestas de Ollama incumplen, se usa el
    respaldo determinista y se registra internamente el motivo del rechazo.
    """

    def fake_generate(prompt: str, model: str = "x", **kwargs) -> str:
        return _as_json(
            "Resolver el nivel basic_operators_1 en clase paso a paso, comparando dos soluciones "
            "reales para identificar en qué se diferencian, con el fin de comprobar si el grupo "
            "reduce el número de intentos en niveles similares posteriores, tras una mejora del 12,5%."
        )

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate):
        report = app.create_global_report(df_raw, model="fake", use_ai_text=True, generate_pdf=False)

    assert report.llm_used is False
    assert report.partial_fallback is False
    assert report.generation_message == app._FALLBACK_MESSAGE
    candidato_log = report.recommendation_attempt_log["candidatos"][0]
    assert candidato_log["procedencia"] == "fallback"
    assert any("no pertenece a este candidato" in detalle for detalle in candidato_log["intento_1_infracciones"])
    assert any("no pertenece a este candidato" in detalle for detalle in candidato_log["intento_2_infracciones"])


def test_global_report_accepts_second_attempt_after_first_invalid(df_raw):
    """Si la primera respuesta incumple pero la segunda (tras el prompt más estricto) es

    válida, se acepta el segundo intento: no hay más de un reintento y no se descarta
    una respuesta válida solo porque la primera fallara.
    """
    responses = iter(
        [
            _as_json("El progreso del grupo es del 87%."),
            _as_json(
                "Revisar el nivel basic_operators_1 (bloque Operadores), comparando dos soluciones "
                "reales para identificar en qué se diferencian, dado que presenta una mediana de "
                "2 intentos frente a la mediana del grupo de 1,5 intentos, con el fin de comprobar "
                "si el grupo reduce el número de intentos en niveles similares posteriores."
            ),
        ]
    )

    def fake_generate(prompt: str, model: str = "x", **kwargs) -> str:
        return next(responses)

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate):
        report = app.create_global_report(df_raw, model="fake", use_ai_text=True, generate_pdf=False)

    assert report.llm_used is True
    assert report.generation_message == app._LLM_MESSAGE
    assert "## Recomendaciones" in report.markdown
    candidato_log = report.recommendation_attempt_log["candidatos"][0]
    assert candidato_log["procedencia"] == "ollama_intento_2"


def test_global_report_retry_prompt_informs_ollama_of_the_rejection_reason(df_raw):
    """El segundo intento debe usar un prompt distinto (más estricto) que informe del motivo."""
    prompts_seen: list[str] = []

    def fake_generate(prompt: str, model: str = "x", **kwargs) -> str:
        prompts_seen.append(prompt)
        if len(prompts_seen) == 1:
            return _as_json("El progreso del grupo es del 87%.")
        return _as_json(
            "Revisar el nivel basic_operators_1 en clase paso a paso, dado que presenta una "
            "mediana de 2 intentos frente a la mediana del grupo de 1,5 intentos, con el fin de "
            "comprobar si el grupo reduce el número de intentos en niveles similares posteriores."
        )

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate):
        app.create_global_report(df_raw, model="fake", use_ai_text=True, generate_pdf=False)

    assert len(prompts_seen) == 2
    assert prompts_seen[0] != prompts_seen[1]
    assert "ATENCIÓN" in prompts_seen[1]
    assert "no pertenece a este candidato" in prompts_seen[1]


def test_global_report_does_not_call_ollama_a_third_time(df_raw):
    """Nunca más de tres llamadas a Ollama (el intento inicial y dos reintentos correctivos),

    aunque todas las respuestas sean inválidas.
    """
    call_count = {"n": 0}

    def fake_generate(prompt: str, model: str = "x", **kwargs) -> str:
        call_count["n"] += 1
        return _as_json("1. Cifra inventada: 999.9%.")

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate):
        app.create_global_report(df_raw, model="fake", use_ai_text=True, generate_pdf=False)

    assert call_count["n"] == 3


# --- Verificacion estructural nivel/bloque: reintento y fallback ---


def test_global_report_accepts_second_attempt_after_first_misattributes_level_to_wrong_block(df_raw):
    """Si la primera respuesta atribuye basic_operators_1 a "bucles" se rechaza; si la

    segunda (tras el prompt corregido) asocia el nivel a su bloque documentado, se
    acepta ese segundo intento en vez de recurrir al respaldo determinista.
    """
    responses = iter(
        [
            _as_json("Revisar basic_operators_1 para reforzar los conceptos de bucles."),
            _as_json(
                "Revisar el nivel basic_operators_1 (bloque Operadores), comparando dos soluciones "
                "reales para identificar en qué se diferencian, dado que presenta una mediana de "
                "2 intentos frente a la mediana del grupo de 1,5 intentos, con el fin de comprobar "
                "si el grupo reduce el número de intentos en niveles similares posteriores."
            ),
        ]
    )

    def fake_generate(prompt: str, model: str = "x", **kwargs) -> str:
        return next(responses)

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate):
        report = app.create_global_report(df_raw, model="fake", use_ai_text=True, generate_pdf=False)

    assert report.llm_used is True
    assert "## Recomendaciones" in report.markdown
    candidato_log = report.recommendation_attempt_log["candidatos"][0]
    assert candidato_log["procedencia"] == "ollama_intento_2"


def test_global_report_falls_back_when_both_attempts_misattribute_level_to_wrong_block(df_raw):
    """Si las dos respuestas asocian basic_operators_2 a un bloque distinto del suyo

    (Operadores), se descartan ambas y se usa el respaldo determinista, registrando
    internamente el motivo del rechazo (sin mostrarlo al docente).
    """

    def fake_generate(prompt: str, model: str = "x", **kwargs) -> str:
        return _as_json("Trabajar en el nivel basic_operators_1 porque el alumno confunde los condicionales.")

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate):
        report = app.create_global_report(df_raw, model="fake", use_ai_text=True, generate_pdf=False)

    assert report.llm_used is False
    assert report.generation_message == app._FALLBACK_MESSAGE
    candidato_log = report.recommendation_attempt_log["candidatos"][0]
    assert candidato_log["procedencia"] == "fallback"
    assert any("bloque distinto" in detalle for detalle in candidato_log["intento_1_infracciones"])
    assert "condicionales" not in report.markdown.lower()


def test_global_report_still_rejects_quantitative_figures_when_block_association_is_correct(df_raw):
    """La verificacion de cifras cuantitativas sigue activa junto a la nueva verificacion

    estructural: una respuesta con la asociacion nivel/bloque correcta pero con una
    cifra inventada debe seguir rechazandose por ese motivo.
    """

    def fake_generate(prompt: str, model: str = "x", **kwargs) -> str:
        return _as_json("Revisar el nivel basic_operators_1 (bloque Operadores): mejora un 12,5% adicional.")

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate):
        report = app.create_global_report(df_raw, model="fake", use_ai_text=True, generate_pdf=False)

    assert report.llm_used is False
    candidato_log = report.recommendation_attempt_log["candidatos"][0]
    assert any("no pertenece a este candidato" in detalle for detalle in candidato_log["intento_1_infracciones"])


def test_generation_status_message_appears_after_recommendations_not_above_summary(df_raw):
    """El aviso de estado de la generación debe ir junto a las recomendaciones.

    Revision manual del localhost: antes se mostraba con `st.warning(...)`
    por encima del resumen global. Ahora debe estar dentro del propio
    Markdown ensamblado, despues de la seccion de recomendaciones y antes
    de la nota metodologica, nunca antes de "## Resumen del grupo".
    """
    with mock.patch("app.generate_with_ollama", side_effect=_fake_recommendations):
        report = app.create_global_report(df_raw, model="fake", use_ai_text=True, generate_pdf=False)

    markdown = report.markdown
    pos_progreso = markdown.index("## Resumen del grupo")
    pos_recomendaciones = markdown.index("## Recomendaciones")
    pos_estado = markdown.index("Estado de la generación con IA:")
    pos_nota = markdown.index("## Nota metodológica")

    assert pos_progreso < pos_recomendaciones < pos_estado < pos_nota
    assert app._LLM_MESSAGE in markdown[pos_estado:pos_nota]
    assert report.html.count("Estado de la generación con IA") == 1


def test_generation_status_message_appears_after_recommendations_on_fallback_too(df_raw):
    """El aviso tambien debe ir junto a las recomendaciones (deterministas) en caso de respaldo."""

    def fake_generate(prompt: str, model: str = "x", **kwargs) -> str:
        return "1. Cifra inventada: 42.5%."

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate):
        report = app.create_global_report(df_raw, model="fake", use_ai_text=True, generate_pdf=False)

    markdown = report.markdown
    pos_progreso = markdown.index("## Resumen del grupo")
    pos_recomendaciones = markdown.index("## Recomendaciones")
    pos_estado = markdown.index("Estado de la generación con IA:")
    pos_nota = markdown.index("## Nota metodológica")

    assert pos_progreso < pos_recomendaciones < pos_estado < pos_nota
    assert app._FALLBACK_MESSAGE in markdown[pos_estado:pos_nota]


def test_generation_status_message_present_in_individual_report_after_recommendations(df_raw):
    global_report = app.build_global_report(df_raw, generate_pdf=False)
    student_id = global_report.resumen_alumno["student_id"].astype(str).iloc[0]

    def fake_generate(prompt: str, model: str = "x", **kwargs) -> str:
        return _as_json(
            f"Revisar con {student_id} el nivel basic_operators_1, superado tras 2 intentos, "
            "comparando el primer intento con la solución final, con el fin de comprobar qué "
            "cambio permitió alcanzar la solución."
        )

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate):
        report = app.create_individual_report(
            df_raw, student_id=student_id, model="fake", use_ai_text=True, generate_pdf=False
        )

    markdown = report.markdown
    pos_resumen = markdown.index("## Resumen del recorrido")
    pos_recomendaciones = markdown.index("## Recomendaciones")
    pos_estado = markdown.index("Estado de la generación con IA:")
    assert pos_resumen < pos_recomendaciones < pos_estado


def test_global_report_never_shows_success_with_disallowed_figures(df_raw):
    """Caso central del bug reportado: no debe existir un mensaje de exito con cifras invalidas."""

    def fake_generate(prompt: str, model: str = "x", **kwargs) -> str:
        return "1. El bloque registra una mediana de 3.2 intentos por nivel. 2. Cifra inventada: 489.3."

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate):
        report = app.create_global_report(df_raw, model="fake", use_ai_text=True, generate_pdf=False)

    assert report.llm_used is False
    assert app.generation_status_level(report) != "success"


# --- Fallback determinista: Ollama caido, o verificacion fallida (alerta_alta) ---


def test_global_report_falls_back_when_ollama_unavailable(df_raw):
    from src.xapi_report import OllamaGenerateError

    with mock.patch("app.generate_with_ollama", side_effect=OllamaGenerateError("no disponible")):
        report = app.create_global_report(df_raw, model="fake", use_ai_text=True, generate_pdf=False)

    assert report.llm_used is False
    assert "## Recomendaciones" in report.markdown


def test_global_report_falls_back_to_deterministic_recommendations_on_heavy_hallucination(df_raw):
    def fake_generate(prompt: str, model: str = "x", **kwargs) -> str:
        return "1. Cifra 9001. 2. Cifra 9002. 3. Cifra 9003."

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate):
        report = app.create_global_report(df_raw, model="fake", use_ai_text=True, generate_pdf=False)

    assert report.llm_used is False
    assert report.partial_fallback is False
    assert report.generation_message == app._FALLBACK_MESSAGE


def test_individual_report_falls_back_when_ollama_unavailable(df_raw):
    from src.xapi_report import OllamaGenerateError

    global_report = app.build_global_report(df_raw, generate_pdf=False)
    student_id = global_report.resumen_alumno["student_id"].astype(str).iloc[0]

    with mock.patch("app.generate_with_ollama", side_effect=OllamaGenerateError("no disponible")):
        report = app.create_individual_report(
            df_raw, student_id=student_id, model="fake", use_ai_text=True, generate_pdf=False
        )

    assert report.llm_used is False


# --- Referencias no justificadas a clustering: activan el fallback determinista ---


def test_global_report_falls_back_when_recommendations_mention_unjustified_clustering(df_raw):
    with mock.patch(
        "app.generate_with_ollama", side_effect=_fake_recommendations_with_unjustified_clustering_mention
    ):
        report = app.create_global_report(df_raw, model="fake", use_ai_text=True, generate_pdf=False)

    assert report.llm_used is False
    assert report.partial_fallback is False
    assert report.generation_message == app._FALLBACK_MESSAGE
    assert "encaja en un patron" not in report.markdown


def test_individual_report_falls_back_when_recommendations_mention_unjustified_clustering(df_raw):
    global_report = app.build_global_report(df_raw, generate_pdf=False)
    student_id = global_report.resumen_alumno["student_id"].astype(str).iloc[0]

    with mock.patch(
        "app.generate_with_ollama", side_effect=_fake_recommendations_with_unjustified_clustering_mention
    ):
        report = app.create_individual_report(
            df_raw, student_id=student_id, model="fake", use_ai_text=True, generate_pdf=False
        )

    assert report.llm_used is False
    assert report.partial_fallback is False
    assert report.generation_message == app._FALLBACK_MESSAGE
    assert "encaja en un patron" not in report.markdown


# --- Cifras cuantitativas (del resumen o de un nivel/bloque concreto): ambas se rechazan ---


def test_global_report_falls_back_when_recommendations_repeat_summary_figures(df_raw):
    base_report = app.build_global_report(df_raw, generate_pdf=False)
    real_value = base_report.metrics["pct_superados_medio"]

    def fake_generate(prompt: str, model: str = "x", **kwargs) -> str:
        return f"1. El progreso medio del grupo es del {real_value}%, sigue asi."

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate):
        report = app.create_global_report(df_raw, model="fake", use_ai_text=True, generate_pdf=False)

    assert report.llm_used is False
    assert report.partial_fallback is False
    assert report.generation_message == app._FALLBACK_MESSAGE


def test_global_report_rejects_level_specific_quantitative_figures_too(df_raw):
    """Con evidencia cualitativa, una cifra de nivel/bloque concreto TAMBIEN se rechaza:

    ya no hay evidencia numerica legitima de ningun tipo que Ollama pueda citar
    (revision de julio de 2026: antes se permitian cifras de nivel/bloque).
    """

    def fake_generate(prompt: str, model: str = "x", **kwargs) -> str:
        return "1. Revisar el nivel basic_operators_2, que registra 37 intentos entre los alumnos."

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate):
        report = app.create_global_report(df_raw, model="fake", use_ai_text=True, generate_pdf=False)

    assert report.llm_used is False
    assert report.generation_message == app._FALLBACK_MESSAGE


def test_global_report_accepts_level_identifiers_with_digits_but_no_separate_figure(df_raw):
    """Los digitos de un identificador de nivel (basic_operators_1) SI se conservan:

    no son una cifra cuantitativa, y no cuentan como una cifra ajena al
    candidato. Mencionando solo el nivel seleccionado como candidato
    (`df_raw` solo genera un candidato accionable, basic_operators_1) y las
    cifras exactas de su evidencia, la recomendacion se acepta.
    """

    def fake_generate(prompt: str, model: str = "x", **kwargs) -> str:
        return _as_json(
            "Revisar el nivel basic_operators_1 con los alumnos priorizados, comparando dos "
            "soluciones reales para identificar en qué se diferencian, dado que presenta una "
            "mediana de 2 intentos frente a la mediana del grupo de 1,5 intentos, con el fin de "
            "comprobar si el grupo reduce el número de intentos en niveles similares posteriores."
        )

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate):
        report = app.create_global_report(df_raw, model="fake", use_ai_text=True, generate_pdf=False)

    assert report.llm_used is True
    assert "## Recomendaciones" in report.markdown
    assert "basic_operators_1" in report.markdown


def test_individual_report_falls_back_when_recommendations_repeat_summary_figures(df_raw):
    global_report = app.build_global_report(df_raw, generate_pdf=False)
    student_id = global_report.resumen_alumno["student_id"].astype(str).iloc[0]
    deterministic_report = app.create_individual_report(
        df_raw, student_id=student_id, model="fake", use_ai_text=False, generate_pdf=False
    )
    real_value = deterministic_report.metrics["pct_superados"]

    def fake_generate(prompt: str, model: str = "x", **kwargs) -> str:
        return f"1. El alumno tiene un {real_value}% de niveles superados, sigue asi."

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate):
        report = app.create_individual_report(
            df_raw, student_id=student_id, model="fake", use_ai_text=True, generate_pdf=False
        )

    assert report.llm_used is False
    assert report.generation_message == app._FALLBACK_MESSAGE


# --- Conjunto de datos dinamico ---


def test_global_report_recomputes_dynamically_with_more_students():
    small = _synthetic_traces(3)
    large = _synthetic_traces(10)

    report_small = app.create_global_report(small, model="fake", use_ai_text=False, generate_pdf=False)
    report_large = app.create_global_report(large, model="fake", use_ai_text=False, generate_pdf=False)

    assert report_small.metrics["num_alumnos"] == 3
    assert report_large.metrics["num_alumnos"] == 10
    assert "grupo analizado incluye 3 alumnos" in report_small.markdown
    assert "grupo analizado incluye 10 alumnos" in report_large.markdown

    # Con menos de 5 alumnos por nivel, "niveles con mas repeticion" queda vacio por el filtro de muestra minima.
    assert report_small.metrics["niveles_dificiles"] == []
    # Con 10 alumnos se supera el umbral y el nivel aparece.
    assert report_large.metrics["niveles_dificiles"] != []


def test_individual_report_does_not_depend_on_hardcoded_student_ids():
    for num_students in (4, 7):
        df = _synthetic_traces(num_students)
        global_report = app.build_global_report(df, generate_pdf=False)
        student_ids = global_report.resumen_alumno["student_id"].astype(str).tolist()
        assert len(student_ids) == num_students
        # Cualquier alumno presente en la muestra debe poder generar su informe.
        report = app.create_individual_report(
            df, student_id=student_ids[0], model="fake", use_ai_text=False, generate_pdf=False
        )
        assert report.metrics["student_id"] == student_ids[0]
        assert report.metrics["num_alumnos"] == num_students


# --- "Niveles sin intentos registrados" calculado de extremo a extremo (no solo con metrics sinteticas) ---


def test_niveles_sin_intentos_registrados_computed_end_to_end_from_real_attempts():
    """Un alumno que no ha intentado todos los niveles del currículo observado en el

    dataset debe mostrar niveles_sin_intentos_registrados > 0, calculado a partir de
    infer_curriculum_order sobre las trazas reales, no de un valor fijo.
    """
    events = []
    # alumno_0 intenta los dos niveles del bloque (currículo completo observado).
    for level in ("basic_operators_1", "basic_operators_2"):
        events.append(level_event("alumno_0", level, INIT, t(0)))
        events.append(level_event("alumno_0", level, COMPLETED, t(1), success=True))
    # alumno_1 solo intenta el primero: basic_operators_2 queda sin ningun intento.
    events.append(level_event("alumno_1", "basic_operators_1", INIT, t(10)))
    events.append(level_event("alumno_1", "basic_operators_1", COMPLETED, t(11), success=True))
    df_raw = events_df(events)

    report_0 = app.create_individual_report(df_raw, student_id="alumno_0", model="fake", use_ai_text=False, generate_pdf=False)
    report_1 = app.create_individual_report(df_raw, student_id="alumno_1", model="fake", use_ai_text=False, generate_pdf=False)

    assert report_0.metrics["niveles_sin_intentos_registrados"] == 0
    assert report_1.metrics["niveles_sin_intentos_registrados"] == 1
    assert report_1.metrics["niveles_pendientes"] == 0
    assert "El alumno ha superado todos los niveles que ha intentado." in report_1.markdown
    assert "Hay 1 niveles de referencia sin ningún intento registrado" in report_1.markdown
    assert "currículo" not in report_1.markdown.lower()


# --- Identificadores pseudonimizados ---


def test_technical_limitations_mention_pseudonymized_identifiers(df_raw):
    from src.xapi_report import render_limitations_section

    text = render_limitations_section()
    assert "identificadores pseudonimizados de origen" in text
    assert "no dispone de la tabla de correspondencia" in text
    assert "menores" not in text.lower()


def test_short_note_mentions_pseudonymized_identifiers_and_dynamic_count(df_raw):
    report = app.create_global_report(df_raw, model="fake", use_ai_text=False, generate_pdf=False)
    assert "identificadores pseudonimizados de origen" in report.markdown
    assert "información educativa potencialmente sensible" in report.markdown


# --- Exportaciones sin duplicados ---


def test_markdown_html_and_pdf_exports_have_no_duplicate_recommendations(df_raw):
    with mock.patch("app.generate_with_ollama", side_effect=_fake_recommendations_with_extra_headings):
        report = app.create_global_report(df_raw, model="fake", use_ai_text=True, generate_pdf=True)

    assert report.markdown.count("## Recomendaciones") == 1
    # El aviso de estado ("Recomendaciones redactadas con un modelo de lenguaje...")
    # tambien empieza con esa palabra, asi que se busca el encabezado HTML
    # exacto para no confundir la seccion con el aviso que va justo despues
    # (ver insert_generation_status_message).
    assert report.html.count("<h2>Recomendaciones</h2>") == 1
    assert len(report.pdf) > 0


# --- Estado success/warning/info ---


def test_generation_status_level_is_info_when_ai_not_used():
    class FakeReport:
        llm_used = False
        partial_fallback = False

    assert app.generation_status_level(FakeReport()) == "info"


# --- Priorizacion: una unica tabla, sin la vieja duplicacion show_student_signals ---


def test_show_student_signals_no_longer_exists_and_priority_table_appears_once(df_raw):
    """Revision manual del localhost (seccion 3): la tabla de priorizacion aparecia

    duplicada porque `show_student_signals` (una funcion de app.py, con
    `st.dataframe`) volvia a mostrar, con formato distinto, los mismos datos
    que ya incluye `render_global_priority_section` embebida en
    `report.markdown`. Se retira `show_student_signals` por completo: la
    unica tabla de priorizacion visible es la de `report.markdown`.
    """
    assert not hasattr(app, "show_student_signals")

    report = app.build_global_report(df_raw, generate_pdf=False)
    assert report.markdown.count("## Priorización para la revisión docente") == 1


# --- Analisis tecnicos retirados del localhost docente ---


def test_technical_ui_functions_are_not_defined_in_app():
    """Clustering detallado, sensibilidad, Monte Carlo y precision/recall no deben

    aparecer en el localhost docente, ni siquiera dentro de un expander: las
    funciones de Streamlit que los mostraban se han retirado por completo
    (el analisis subyacente sigue en src/xapi_report.py y src/sensitivity.py,
    reutilizable por el informe tecnico separado).
    """
    removed_functions = (
        "show_clustering_section",
        "show_sensitivity_section",
        "show_support_prediction_section",
        "show_session_prediction_section",
        "show_fidelity_table",
        "show_global_chart_interpretation_tool",
        "build_global_chart_interpretation_prompt",
    )
    for name in removed_functions:
        assert not hasattr(app, name), f"{name} deberia haberse retirado del localhost docente"


# --- "Lectura del grafico" determinista, sin IA, en vez de la interpretacion con Ollama ---


def test_describe_ranked_chart_reports_highest_and_lowest_values():
    chart_data = pd.DataFrame(
        {"bloque": ["loops", "types", "variables"], "niveles": [10, 4, 7]}
    )
    reading = app.describe_ranked_chart(chart_data, "bloque", "niveles", "niveles")
    assert "loops (10 niveles)" in reading
    assert "types (4 niveles)" in reading


def test_describe_ranked_chart_handles_empty_data():
    reading = app.describe_ranked_chart(pd.DataFrame(columns=["a", "b"]), "a", "b", "unidades")
    assert "No hay datos suficientes" in reading


def test_describe_ranked_chart_updates_when_underlying_data_changes():
    original = pd.DataFrame({"bloque": ["loops", "types"], "niveles": [10, 4]})
    changed = pd.DataFrame({"bloque": ["loops", "types"], "niveles": [2, 9]})
    reading_original = app.describe_ranked_chart(original, "bloque", "niveles", "niveles")
    reading_changed = app.describe_ranked_chart(changed, "bloque", "niveles", "niveles")
    assert reading_original != reading_changed
    assert "types (9 niveles)" in reading_changed


def test_fidelity_expander_only_shows_the_five_allowed_fields(df_raw):
    """El expander de control tecnico no debe mencionar precision/recall/F1/rutas/scripts."""
    import inspect

    source = inspect.getsource(app.show_fidelity_section)
    forbidden_terms = ("precision", "recall", "f1", "scripts/", "outputs/", "evaluacion_fidelity_checker")
    lowered = source.lower()
    for term in forbidden_terms:
        assert term not in lowered, f'"{term}" no deberia aparecer en show_fidelity_section'


# --- Analisis descriptivo de las transiciones: terminologia verificada ---


def test_navigation_section_uses_new_title_and_labels():
    """Revision manual (seccion 7): el titulo tecnico "Analisis descriptivo de

    las transiciones entre niveles" se sustituye por uno comprensible para
    el profesorado, con una frase introductoria que deja claro que describe
    el recorrido observado sin identificar por si sola una dificultad.
    """
    import inspect

    source = inspect.getsource(app.show_navigation_patterns_section)
    assert '"Cómo recorre el alumnado los niveles"' in source
    assert "Análisis descriptivo de las transiciones entre niveles" not in source
    assert "Patrones de navegacion" not in source
    assert "_NAVIGATION_INTRO_TEXT" in source
    assert "no identifica por sí solo una dificultad de aprendizaje" in app._NAVIGATION_INTRO_TEXT
    forbidden = (
        "progresion normal",
        "desviaciones más",
        "niveles omitidos\"",
        "currículo no intentado",
        "\"saltos",
    )
    lowered = source.lower()
    for term in forbidden:
        assert term.lower() not in lowered, f'"{term}" no deberia aparecer en show_navigation_patterns_section'


def test_non_consecutive_transitions_note_clarifies_it_is_not_a_skip():
    """Revision manual del localhost (seccion 6): el aviso visible debe usar el texto

    exacto acordado, sin mencionar el nombre literal de la funcion tecnica
    (`build_non_consecutive_transition_audit`).
    """
    assert app._NAVIGATION_TIPO_LABELS["salto_adelante"] == "Avances a un nivel posterior no consecutivo"
    note = app._NON_CONSECUTIVE_TRANSITIONS_NOTE
    assert "no significa necesariamente que se hayan" in note
    assert "omitido niveles" in note
    assert "ya había alcanzado o desbloqueado" in note
    assert "build_non_consecutive_transition_audit" not in note
    assert "revisado de forma individual antes de interpretarlas" in note


def test_navigation_student_table_column_labels_match_verified_calculations():
    """Revision manual del localhost (secciones 7-8): la tabla docente por alumno se

    simplifica a columnas comprensibles para un profesor sin conocimientos
    tecnicos (`_NAVIGATION_COMPACT_COLUMN_MAP`), en el orden Alumno,
    Reintentos inmediatos por nivel intentado, Revisitas, Vueltas a niveles
    anteriores, Niveles del recorrido aún no intentados (antes "Niveles de
    referencia sin intentos", renombrado para no sugerir una omisión). La
    tabla completa (nombres tecnicos, todas las columnas) queda en un
    expander de detalle tecnico, no en la vista principal.
    """
    expected_labels = [
        "Alumno",
        "Reintentos inmediatos por nivel intentado",
        "Revisitas",
        "Vueltas a niveles anteriores",
        "Niveles del recorrido aún no intentados",
    ]
    assert list(app._NAVIGATION_COMPACT_COLUMN_MAP.values()) == expected_labels
    assert "Niveles de referencia sin intentos" not in app._NAVIGATION_COMPACT_COLUMN_MAP.values()

    import inspect

    source = inspect.getsource(app.show_navigation_patterns_section)
    assert '"Detalle técnico de navegación"' in source


def test_show_global_report_calls_info_when_fallback_after_both_attempts_invalid(df_raw):
    """Con el reintento único, un informe con IA aceptada nunca queda "a medias":

    o se acepta por completo (success) o se usa el respaldo determinista (info).
    El estado "warning" (fallback parcial) ya no es alcanzable para las
    recomendaciones, porque una respuesta aceptada nunca contiene cifras.
    """

    def fake_generate(prompt: str, model: str = "x", **kwargs) -> str:
        return "1. Cifra inventada: 489.3."

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate):
        report = app.create_global_report(df_raw, model="fake", use_ai_text=True, generate_pdf=False)

    assert app.generation_status_level(report) == "info"
    assert report.partial_fallback is False


def test_show_global_report_calls_success_when_no_fallback(df_raw):
    with mock.patch("app.generate_with_ollama", side_effect=_fake_recommendations):
        report = app.create_global_report(df_raw, model="fake", use_ai_text=True, generate_pdf=False)

    assert app.generation_status_level(report) == "success"


# --- Sliders de pesos docentes: regenerar tras cambiar pesos, sin recargar (seccion 4) ---
#
# Nota de alcance: un AppTest de Streamlit de extremo a extremo (clic real en
# "Generar informe global", cambio de sliders, clic de nuevo) se probó con
# datos reales (data/raw/traces.json) y se descartó: supera el timeout de
# `AppTest.run()` incluso a 60s por el coste de la generación completa
# (clustering, sensibilidad, etc.) sobre el dataset completo, y esta versión
# de Streamlit no permite simular una subida de archivo para usar un dataset
# sintético pequeño en su lugar. La usabilidad del botón/`session_state`
# (reactivación tras la generación, sin bloqueo cruzado entre los tres
# botones) ya se verificó por revisión de código: los tres usan el mismo
# patrón `st.session_state.en_curso[...] = True` / `try` / `finally: ... =
# False` (ver `main()`), así que el botón se reactiva tanto si la generación
# termina bien como si lanza una excepción. Lo que se comprueba aquí, a
# nivel funcional, es la parte que de verdad depende de los pesos: que
# generar el informe dos veces seguidas con pesos distintos (equivalente a
# "cambiar los sliders y volver a generar sin refrescar") no arrastra ningún
# resultado del primer cálculo.


def test_support_signal_changes_ranking_when_weights_change_without_stale_state():
    """Regresion (seccion 4): la señal de apoyo (la misma que alimenta la tabla de

    priorización que muestra el botón "Generar informe global") depende de
    verdad de los pesos, y dos llamadas consecutivas con pesos distintos no
    comparten ningún estado oculto: alumno_1 es malo solo en "intentos por
    nivel" (por encima de la mediana) y alumno_3 es malo en progreso/fluidez/
    pendientes; unos pesos u otros pesos distintos deben invertir cuál de
    los dos queda priorizado (umbral 0.50), sin necesidad de recargar nada
    entre una llamada y la siguiente.
    """
    from src.xapi_report import build_support_signal_dataset

    resumen_alumno = pd.DataFrame(
        [
            {
                "student_id": "alumno_1",
                "pct_superados": 90.0,
                "pct_superados_a_la_primera": 90.0,
                "intentos_por_nivel": 5.0,
                "niveles_intentados": 10,
                "niveles_superados": 9,
            },
            {
                "student_id": "alumno_2",
                "pct_superados": 95.0,
                "pct_superados_a_la_primera": 95.0,
                "intentos_por_nivel": 1.0,
                "niveles_intentados": 10,
                "niveles_superados": 10,
            },
            {
                "student_id": "alumno_3",
                "pct_superados": 50.0,
                "pct_superados_a_la_primera": 50.0,
                "intentos_por_nivel": 1.0,
                "niveles_intentados": 10,
                "niveles_superados": 5,
            },
            {
                "student_id": "alumno_4",
                "pct_superados": 95.0,
                "pct_superados_a_la_primera": 95.0,
                "intentos_por_nivel": 1.0,
                "niveles_intentados": 10,
                "niveles_superados": 10,
            },
        ]
    )

    weights_progreso = {"bajo_progreso": 0.7, "muchos_intentos": 0.1, "baja_fluidez": 0.1, "tiene_pendientes": 0.1}
    weights_intentos = {"bajo_progreso": 0.1, "muchos_intentos": 0.7, "baja_fluidez": 0.1, "tiene_pendientes": 0.1}

    dataset_a = build_support_signal_dataset(resumen_alumno, weights=weights_progreso).set_index("student_id")
    dataset_b = build_support_signal_dataset(resumen_alumno, weights=weights_intentos).set_index("student_id")

    assert dataset_a.loc["alumno_1", "senal_apoyo_score"] != dataset_b.loc["alumno_1", "senal_apoyo_score"]
    assert dataset_a.loc["alumno_3", "senal_apoyo_score"] != dataset_b.loc["alumno_3", "senal_apoyo_score"]
    # Con pesos centrados en el progreso, alumno_3 (progreso bajo) queda priorizado
    # y alumno_1 (solo intentos altos) no; con pesos centrados en los intentos, se invierte.
    assert bool(dataset_a.loc["alumno_3", "senal_apoyo"]) is True
    assert bool(dataset_a.loc["alumno_1", "senal_apoyo"]) is False
    assert bool(dataset_b.loc["alumno_1", "senal_apoyo"]) is True
    assert bool(dataset_b.loc["alumno_3", "senal_apoyo"]) is False


def test_main_button_handlers_reset_en_curso_flag_in_a_finally_block():
    """Revision de codigo (seccion 4, actualizado en la fase 9): el flag que

    deshabilita cada boton mientras la generación está en curso debe
    limpiarse pase lo que pase (éxito, excepción o fallback), para que el
    botón vuelva a estar disponible sin recargar la página. Antes los tres
    botones repetían su propio `try/finally` alrededor de la bandera; la
    fase 9 lo centralizó en el gestor de contexto `_generation_guard` (ver
    `app.py`) para que un futuro cuarto botón no pueda añadirse sin ese
    `finally`. Se comprueba: (1) que `_generation_guard` limpia la bandera
    dentro de un bloque `finally`, y (2) que los tres botones de `main()`
    usan ese gestor de contexto, en vez de reescribir la protección cada
    uno por su cuenta.
    """
    import inspect
    import re

    guard_source = inspect.getsource(app._generation_guard)
    assert re.search(r"finally:\s*\n\s*st\.session_state\.en_curso\[flag_name\] = False", guard_source), (
        "_generation_guard no limpia la bandera dentro de un bloque finally"
    )

    main_source = inspect.getsource(app.main)
    for key in ("global", "individual", "todos"):
        assert f'_generation_guard("{key}")' in main_source, f'"{key}" no usa _generation_guard'


# --- Generalización del origen: "Ollama"/"modo sin IA" nunca en el informe docente ---


def test_llm_state_report_never_mentions_ollama_or_provider(df_raw):
    with mock.patch("app.generate_with_ollama", side_effect=_fake_recommendations):
        report = app.create_global_report(df_raw, model="fake", use_ai_text=True, generate_pdf=True)

    assert report.llm_used is True
    assert report.partial_fallback is False
    for text in (report.markdown, report.html):
        lowered = text.lower()
        for forbidden in ("ollama", "modo sin ia", "localhost", "11434"):
            assert forbidden not in lowered, f'"{forbidden}" no debería aparecer en el informe docente'


def test_fallback_state_report_never_mentions_ollama_or_no_ai_mode(df_raw):
    from src.xapi_report import OllamaGenerateError

    with mock.patch("app.generate_with_ollama", side_effect=OllamaGenerateError("no disponible")):
        report = app.create_global_report(df_raw, model="fake", use_ai_text=True, generate_pdf=True)

    assert report.llm_used is False
    for text in (report.markdown, report.html):
        lowered = text.lower()
        for forbidden in ("ollama", "modo sin ia", "localhost", "11434"):
            assert forbidden not in lowered, f'"{forbidden}" no debería aparecer en el informe docente'


def test_deterministic_only_mode_report_never_says_modo_sin_ia(df_raw):
    """`use_ai_text=False` (el profesor no activó el modelo de lenguaje) usa

    el mismo mensaje "fallback" genérico que un respaldo tras un fallo: la
    frase "sin IA local" (previa a la generalización del origen) ya no debe
    aparecer en ningún formato del informe.
    """
    report = app.create_global_report(df_raw, model="fake", use_ai_text=False, generate_pdf=True)

    assert report.ai_attempted is False
    assert report.generation_message == app._FALLBACK_MESSAGE
    for text in (report.markdown, report.html):
        assert "sin ia local" not in text.lower()
        assert "ollama" not in text.lower()


def test_individual_report_llm_and_fallback_states_never_mention_ollama(df_raw):
    from src.xapi_report import OllamaGenerateError

    global_report = app.build_global_report(df_raw, generate_pdf=False)
    student_id = global_report.resumen_alumno["student_id"].astype(str).iloc[0]

    def fake_generate(prompt: str, model: str = "x", **kwargs) -> str:
        return _as_json(
            f"Revisar con {student_id} el nivel basic_operators_1, superado tras 2 intentos, "
            "comparando el primer intento con la solución final, con el fin de comprobar qué "
            "cambio permitió alcanzar la solución."
        )

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate):
        llm_report = app.create_individual_report(
            df_raw, student_id=student_id, model="fake", use_ai_text=True, generate_pdf=True,
        )
    assert llm_report.llm_used is True
    for text in (llm_report.markdown, llm_report.html):
        assert "ollama" not in text.lower()

    with mock.patch("app.generate_with_ollama", side_effect=OllamaGenerateError("no disponible")):
        fallback_report = app.create_individual_report(
            df_raw, student_id=student_id, model="fake", use_ai_text=True, generate_pdf=True,
        )
    assert fallback_report.llm_used is False
    for text in (fallback_report.markdown, fallback_report.html):
        assert "ollama" not in text.lower()
        assert "modo sin ia" not in text.lower()


def test_mixed_state_report_is_honest_and_never_mentions_ollama(df_raw):
    """Con un candidato aceptado mediante el modelo de lenguaje y otro que cae

    a respaldo, el estado es "mixed": el informe debe reflejarlo con
    honestidad (nunca como si todo viniera del modelo) y sin mencionar
    Ollama en ningún formato.
    """
    from src.xapi_report import RecommendationCandidate

    def _candidate(entidad: str) -> RecommendationCandidate:
        return RecommendationCandidate(
            candidate_id=f"nivel:{entidad}",
            alcance="nivel",
            entidad=entidad,
            identificador_tecnico=entidad,
            estado=None,
            evidencia_principal="mediana de 2 intentos entre los alumnos que lo intentaron",
            referencia_comparacion="mediana del grupo: 1,5 intentos",
            motivo_seleccion="repetición de intentos por encima de la referencia del grupo",
            clasificacion="revisión prioritaria",
            acciones_permitidas=("resolver el nivel en clase paso a paso",),
            finalidad_observable="comprobar si el grupo reduce el número de intentos en niveles similares posteriores",
            inferencias_prohibidas=("afirmar una causa concreta",),
            valor_numerico=2.0,
            bloque="Operadores",
            alumno=None,
        )

    good_candidate = _candidate("basic_operators_1")
    bad_candidate = _candidate("basic_operators_9")

    def fake_generate(prompt: str, model: str = "x", **kwargs) -> str:
        if "basic_operators_1" in prompt:
            return _as_json(
                "Resolver el nivel basic_operators_1 en clase paso a paso, dado que presenta una "
                "mediana de 2 intentos frente a la mediana del grupo de 1,5 intentos, con el fin de "
                "comprobar si el grupo reduce el número de intentos en niveles similares posteriores."
            )
        return _as_json("Texto que nunca menciona la entidad correcta ni una acción concreta.")

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate):
        texts, logs = app._generate_recommendations_per_candidate(
            [good_candidate, bad_candidate], model="fake", timeout=(10, 30),
        )

    message, llm_used, partial_fallback = app._generation_message_for(logs)
    assert llm_used is True
    assert partial_fallback is True
    assert message == app._MIXED_MESSAGE
    assert "modelo de lenguaje" in message
    assert "respaldo" in message
    assert "ollama" not in message.lower()

    body = "\n".join(f"{index}. {texto}" for index, texto in enumerate(texts, start=1))
    recommendations_markdown = app._recommendations_heading(app.get_ollama_runtime_config()) + "\n\n" + body
    assert "ollama" not in recommendations_markdown.lower()


# --- Revisión de tutores: ocultar "Perfil de aprendizaje" y el desglose completo
# de niveles en el informe individual, en todos los formatos ---


def test_individual_report_never_mentions_perfil_de_aprendizaje_in_markdown_or_html(df_raw):
    report = app.create_individual_report(
        df_raw, student_id="alumno_0", model="fake", use_ai_text=False, generate_pdf=False
    )
    for text in (report.markdown, report.html):
        assert "Perfil de aprendizaje" not in text
        for valor_posible in (
            "perfil que puede necesitar apoyo", "perfil eficiente", "perfil persistente", "perfil estable",
        ):
            assert valor_posible not in text.lower()


def test_individual_report_contains_required_sections_in_markdown_and_html(df_raw):
    """El informe individual debe conservar, en Markdown y HTML: resumen del

    recorrido, comparación con la clase, recomendaciones y "Niveles para
    revisar" (fase 6: selección por evidencias, título fijo — ver
    `render_individual_levels_to_review_section`)."""
    report = app.create_individual_report(
        df_raw, student_id="alumno_0", model="fake", use_ai_text=False, generate_pdf=False
    )
    for text in (report.markdown, report.html):
        assert "Resumen del recorrido" in text
        assert "Comparación descriptiva con la clase" in text
        assert "Recomendaciones" in text
        assert "Niveles para revisar" in text


# --- Revisión de tutores: retirar del PDF global las 3 gráficas que duplicaban
# tablas, sin perder recomendaciones/priorización/tablas resumidas ---


def test_global_report_still_contains_required_sections_in_markdown_and_html(df_raw):
    report = app.create_global_report(df_raw, model="fake", use_ai_text=False, generate_pdf=False)
    for text in (report.markdown, report.html):
        assert "Recomendaciones" in text
        assert "Priorización para la revisión docente" in text
