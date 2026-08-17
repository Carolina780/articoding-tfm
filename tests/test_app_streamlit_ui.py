"""Fase 9: integración y auditoría en Streamlit de evidencias y recomendaciones.

Cubre el flujo real de `app.py` desde la perspectiva del profesor: carga de
datos, vista global/individual compactas (evidencias, niveles a revisar,
progreso, recomendaciones), consistencia con el informe, el estado de
generación de los tres botones principales (`en_curso`) y ausencia de
lenguaje prohibido. Usa `streamlit.testing.v1.AppTest`, la herramienta
oficial de Streamlit para probar una app sin navegador real.

No recalcula evidencias ni recomendaciones con lógica propia: los tests que
necesitan un informe real generan uno con el pipeline existente
(`app.create_individual_report`/`create_global_report`) y solo comprueban
cómo se presenta ese mismo resultado en la interfaz.
"""

from __future__ import annotations

import inspect
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

import app
import src.xapi_report as xapi_report
from src.teacher_recommendations import (
    MAX_GROUP_RECOMMENDATIONS,
    MAX_INDIVIDUAL_RECOMMENDATIONS,
    RECOMMENDATION_FORBIDDEN_VOCABULARY,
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
from .conftest import requires_private_traces, skip_if_no_private_traces
from src.teacher_evidence import build_teacher_evidence

APP_PATH = str((__import__("pathlib").Path(__file__).resolve().parent.parent / "app.py"))

# Alumno real (data/raw/traces.json) con varias evidencias/recomendaciones,
# reutilizado en varios tests para no repetir la generación completa.
STUDENT_WITH_EVIDENCE = "alu_h"

# Alumno real con al menos un nivel no superado (95,65% de niveles
# superados, verificado con los datos reales): usado en las pruebas de la
# sección 13 que necesitan un caso SIN el 100%.
STUDENT_WITH_PENDING_LEVELS = "alu_b"


def _state(at: AppTest, key: str):
    return at.session_state[key] if key in at.session_state else None


def _button(at: AppTest, label_substring: str):
    matches = [b for b in at.button if label_substring in b.label]
    assert matches, f"No se encontró un botón con «{label_substring}» entre {[b.label for b in at.button]}"
    return matches[0]


def _all_markdown_text(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown if m.value)


def _fresh_app() -> AppTest:
    # `create_global_report` incluye un test de permutación con validación
    # LOSO (`build_session_prediction_model`, 500 permutaciones) cuyo coste
    # es prácticamente fijo por ejecución (~110-300s, ver la validación de
    # la fase 10 con las trazas adicionales) y no depende solo del número
    # de alumnos. 180s bastaba con la máquina descargada pero no deja
    # margen bajo carga: 600s da margen real sin ocultar un cuelgue
    # genuino (que seguiría fallando mucho antes de ese límite).
    at = AppTest.from_file(APP_PATH, default_timeout=600)
    at.run()
    assert not at.exception
    return at


@pytest.fixture(scope="module")
def at_global() -> AppTest:
    """App con un informe global ya generado (datos reales, sin IA): reutilizado

    por todos los tests de solo lectura sobre la vista global, para no repetir
    el pipeline completo (8 alumnos) en cada test."""
    skip_if_no_private_traces()
    at = _fresh_app()
    _button(at, "Generar informe global").click().run()
    assert not at.exception
    assert _state(at, "global_report") is not None
    return at


@pytest.fixture(scope="module")
def at_individual() -> AppTest:
    """App con un informe individual ya generado para STUDENT_WITH_EVIDENCE."""
    skip_if_no_private_traces()
    at = _fresh_app()
    at.text_input[0].set_value(STUDENT_WITH_EVIDENCE).run()
    _button(at, "Generar informe individual").click().run()
    assert not at.exception
    assert _state(at, "individual_report") is not None
    return at


def _empty_evidence_metrics() -> dict:
    """`metrics` mínimo pero estructuralmente real, sin evidencias/recomendaciones.

    Mismos campos que usa `render_individual_summary_section`/
    `show_individual_teacher_insights`; no reconstruye ninguna evidencia, solo
    fuerza el caso "sin datos" para probar los mensajes de la interfaz.
    """
    return {
        "student_id": "alumno_sin_evidencias",
        "niveles_intentados": 0,
        "niveles_superados": 0,
        "pct_superados": 0,
        "niveles_pendientes": 0,
        "niveles_sin_intentos_registrados": 0,
        "niveles_para_revisar": [],
        "evidencias_del_proceso": [],
        "progreso_observado": [],
        "teacher_recommendations": [],
    }


def _empty_group_metrics() -> dict:
    return {
        "num_alumnos": 0,
        "niveles_unicos": 0,
        "pct_superados_medio": 0,
        "pct_a_la_primera_medio": 0,
        "categorias_para_revisar": [],
        "niveles_para_revisar_evidencia": [],
        "patrones_grupales": [],
        "progreso_grupal": {},
        "teacher_recommendations": [],
    }


class _FakeReport:
    def __init__(self, metrics: dict):
        self.metrics = metrics


def _run_individual_insights(metrics: dict) -> AppTest:
    def _script(metrics):
        import app as _app

        class _R:
            pass

        report = _R()
        report.metrics = metrics
        _app.show_individual_teacher_insights(report)

    at = AppTest.from_function(_script, default_timeout=60, kwargs={"metrics": metrics})
    at.run()
    assert not at.exception
    return at


def _run_global_insights(metrics: dict) -> AppTest:
    def _script(metrics):
        import app as _app

        class _R:
            pass

        report = _R()
        report.metrics = metrics
        _app.show_global_teacher_insights(report)

    at = AppTest.from_function(_script, default_timeout=60, kwargs={"metrics": metrics})
    at.run()
    assert not at.exception
    return at


# --- 1. Aplicación sin datos --------------------------------------------


def test_app_without_data_shows_info_and_no_report():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    checkbox_default = [c for c in at.sidebar.checkbox if "archivo del proyecto" in c.label][0]
    checkbox_default.set_value(False).run()
    assert not at.exception
    infos = [i.value for i in at.info]
    assert any("Sube un archivo" in text for text in infos)
    assert _state(at, "global_report") is None


# --- 2. Carga correcta de datos ------------------------------------------


@requires_private_traces
def test_app_loads_default_data_without_errors():
    at = _fresh_app()
    use_default = [c for c in at.sidebar.checkbox if "archivo del proyecto" in c.label][0]
    assert use_default.value is True
    assert _button(at, "Generar informe global") is not None
    assert _button(at, "Generar informe individual") is not None


# --- 3. Vista individual con evidencias -----------------------------------


def test_individual_view_with_evidence_shows_all_compact_sections(at_individual):
    text = _all_markdown_text(at_individual)
    for heading in (
        "Niveles para revisar",
        "Evidencias del proceso",
        "Progreso observado",
        "Recomendaciones docentes",
    ):
        assert heading in text
    metrics = _state(at_individual, "individual_report").metrics
    assert metrics["niveles_para_revisar"]
    assert metrics["evidencias_del_proceso"]


# --- 4. Vista individual sin evidencias -----------------------------------


def test_individual_view_without_evidence_shows_clear_empty_messages():
    at = _run_individual_insights(_empty_evidence_metrics())
    infos = [i.value for i in at.info]
    captions = [c.value for c in at.caption]
    assert any("No se dispone de evidencias suficientes" in text for text in infos)
    assert any("No se han identificado niveles" in text for text in captions)
    assert any("No hay evidencias suficientes" in text for text in captions)
    assert any("No se han registrado mejoras verificables" in text for text in captions)


# --- 5. Vista global con patrones -----------------------------------------


def test_global_view_shows_patterns_when_available(at_global):
    text = _all_markdown_text(at_global)
    assert "Patrones del proceso" in text
    metrics = _state(at_global, "global_report").metrics
    assert metrics["patrones_grupales"]


# --- 6. Recomendaciones individuales --------------------------------------


def test_individual_recommendations_rendered_with_priority_and_action(at_individual):
    metrics = _state(at_individual, "individual_report").metrics
    recs = metrics["teacher_recommendations"]
    assert recs
    text = _all_markdown_text(at_individual)
    for rec in recs[:MAX_INDIVIDUAL_RECOMMENDATIONS]:
        assert rec["suggested_action"] in text


# --- 7. Recomendaciones grupales ------------------------------------------


def test_group_recommendations_rendered_with_priority_and_action(at_global):
    metrics = _state(at_global, "global_report").metrics
    recs = metrics["teacher_recommendations"]
    assert recs
    text = _all_markdown_text(at_global)
    for rec in recs[:MAX_GROUP_RECOMMENDATIONS]:
        assert rec["suggested_action"] in text


# --- 8. Consistencia con el contenido de los informes ---------------------


def test_individual_compact_view_matches_report_markdown_content(at_individual):
    report = _state(at_individual, "individual_report")
    metrics = report.metrics
    for rec in metrics["teacher_recommendations"][:MAX_INDIVIDUAL_RECOMMENDATIONS]:
        assert rec["suggested_action"] in report.markdown
    for nivel in metrics["niveles_para_revisar"][:MAX_INDIVIDUAL_LEVELS_TO_REVIEW]:
        assert nivel["reason"] in report.markdown


def test_global_compact_view_matches_report_markdown_numerators(at_global):
    report = _state(at_global, "global_report")
    metrics = report.metrics
    total = metrics["num_alumnos"]
    for cat in metrics["categorias_para_revisar"][:MAX_CATEGORIES_TO_REVIEW]:
        assert f"{cat['num_students']} de {total}" in report.markdown
        assert f"{cat['num_students']} de {total}" in _all_markdown_text(at_global)


# --- 9. Máximos de elementos respetados -----------------------------------


def test_individual_max_counts_respected(at_individual):
    metrics = _state(at_individual, "individual_report").metrics
    assert len(metrics["teacher_recommendations"]) <= MAX_INDIVIDUAL_RECOMMENDATIONS
    assert len(metrics["niveles_para_revisar"]) <= MAX_INDIVIDUAL_LEVELS_TO_REVIEW
    assert len(metrics["evidencias_del_proceso"]) <= MAX_PROCESS_EVIDENCES
    assert len(metrics["progreso_observado"]) <= MAX_PROGRESS_OBSERVED


def test_global_max_counts_respected(at_global):
    metrics = _state(at_global, "global_report").metrics
    assert len(metrics["teacher_recommendations"]) <= MAX_GROUP_RECOMMENDATIONS
    assert len(metrics["categorias_para_revisar"]) <= MAX_CATEGORIES_TO_REVIEW
    assert len(metrics["niveles_para_revisar_evidencia"]) <= MAX_GROUP_LEVELS_TO_REVIEW
    assert len(metrics["patrones_grupales"]) <= MAX_GROUP_PATTERNS


def test_recommendation_cards_never_render_more_than_the_max_even_with_more_data():
    oversized = [
        {
            "recommendation_id": f"r{i}",
            "priority": "low",
            "level_id": f"nivel_{i}",
            "level_title": None,
            "category_name": None,
            "observed_basis": f"hecho {i}",
            "suggested_action": f"accion {i}",
            "limitations": [],
        }
        for i in range(10)
    ]
    at = _run_individual_insights({**_empty_evidence_metrics(), "teacher_recommendations": oversized})
    text = _all_markdown_text(at)
    for i in range(MAX_INDIVIDUAL_RECOMMENDATIONS):
        assert f"accion {i}" in text
    for i in range(MAX_INDIVIDUAL_RECOMMENDATIONS, 10):
        assert f"accion {i}" not in text


# --- 10. Ausencia de "Perfil de aprendizaje" ------------------------------


def test_no_learning_profile_wording_anywhere(at_global, at_individual):
    for at in (at_global, at_individual):
        text = _all_markdown_text(at)
        assert "Perfil de aprendizaje" not in text
        assert "perfil de aprendizaje" not in text.lower()


# --- 11. Cambio de sliders sin bloquear el botón global -------------------


@requires_private_traces
def test_moving_sliders_after_generation_never_disables_the_button():
    at = _fresh_app()
    at.sidebar.radio[0].set_value("Personalizar pesos docentes").run()
    _button(at, "Generar informe global").click().run()
    assert not _button(at, "Generar informe global").disabled
    for value in (10, 90, 0, 50):
        at.sidebar.slider[0].set_value(value).run()
        assert not at.exception
        assert not _button(at, "Generar informe global").disabled
        assert _state(at, "en_curso")["global"] is False


# --- 12. Botón deshabilitado durante una generación real -------------------


@requires_private_traces
def test_button_is_disabled_while_generation_actually_runs():
    observed = {}

    original = xapi_report.build_global_report

    def spy(*args, **kwargs):
        # Se ejecuta DENTRO del bloque protegido por `_generation_guard`:
        # en ese momento la bandera debe estar en True.
        at_ref = observed.get("at")
        if at_ref is not None:
            observed["flag_during_generation"] = at_ref.session_state["en_curso"]["global"]
        return original(*args, **kwargs)

    at = _fresh_app()
    observed["at"] = at
    with patch.object(xapi_report, "build_global_report", side_effect=spy):
        _button(at, "Generar informe global").click().run()
    assert not at.exception
    assert observed.get("flag_during_generation") is True
    assert _state(at, "en_curso")["global"] is False


# --- 13. Flag limpiado después de éxito -----------------------------------


@requires_private_traces
def test_flag_cleared_after_successful_generation():
    at = _fresh_app()
    _button(at, "Generar informe global").click().run()
    assert _state(at, "en_curso") == {"global": False, "individual": False, "todos": False}
    assert _state(at, "global_report") is not None


# --- 14. Flag limpiado después de excepción -------------------------------


@requires_private_traces
def test_flag_cleared_after_exception_and_error_message_shown():
    at = _fresh_app()
    with patch.object(xapi_report, "load_xapi_jsonl", side_effect=RuntimeError("fallo simulado")):
        _button(at, "Generar informe global").click().run()
    assert not at.exception
    assert _state(at, "en_curso")["global"] is False
    assert not _button(at, "Generar informe global").disabled
    errors = [e.value for e in at.error]
    assert any("No se ha podido generar el informe" in text for text in errors)
    # Y una generación real inmediatamente después funciona sin recargar la página.
    _button(at, "Generar informe global").click().run()
    assert not at.exception
    assert _state(at, "global_report") is not None


# --- 15. Imposibilidad de generación simultánea ---------------------------


@requires_private_traces
def test_generation_is_not_re_entered_while_flag_is_true():
    at = _fresh_app()
    at.session_state["en_curso"] = {"global": True, "individual": False, "todos": False}
    at.run()
    assert _button(at, "Generar informe global").disabled is True
    with patch.object(xapi_report, "build_global_report") as mocked:
        # Un clic sobre un botón deshabilitado no debería ni registrarse, pero
        # además el `if ... and not en_curso[...]:` es una segunda barrera:
        # forzamos el flag activo y confirmamos que no se genera nada.
        at.run()
        mocked.assert_not_called()


# --- 16. Cambio de alumno sin reutilizar datos obsoletos -------------------


def test_changing_student_id_warns_about_stale_report(at_individual):
    # `at_individual` ya tiene un informe para STUDENT_WITH_EVIDENCE; cambiar
    # el campo de texto sin volver a pulsar "Generar" debe avisar de que el
    # informe mostrado no es el del alumno actualmente escrito.
    at_individual.text_input[0].set_value("otro_alumno_distinto").run()
    infos = [i.value for i in at_individual.info]
    assert any("otro_alumno_distinto" in text and STUDENT_WITH_EVIDENCE in text for text in infos)
    # Y se sigue mostrando el informe anterior (no desaparece ni se corrompe).
    assert _state(at_individual, "individual_report").metrics["student_id"] == STUDENT_WITH_EVIDENCE
    # Se deja el campo como estaba para no afectar a otros tests que reusan el fixture.
    at_individual.text_input[0].set_value(STUDENT_WITH_EVIDENCE).run()


# --- 17. Descargas actualizadas -------------------------------------------


def test_pdf_on_demand_updates_report_object(at_individual):
    report = _state(at_individual, "individual_report")
    if not report.pdf:
        pdf_btn = [b for b in at_individual.button if "Generar PDF de este informe" in b.label]
        assert pdf_btn
        pdf_btn[0].click().run()
    report_after = _state(at_individual, "individual_report")
    assert report_after.pdf
    assert isinstance(report_after.pdf, (bytes, bytearray))


# --- 18. Mensaje de comparación no disponible -----------------------------


def test_comparison_unavailable_message_is_shown_when_relevant(at_individual):
    metrics = _state(at_individual, "individual_report").metrics
    has_comparison_unavailable = any(
        "no se dispone de una solución comparable" in (n.get("reason") or "").lower()
        for n in metrics["niveles_para_revisar"]
    )
    if has_comparison_unavailable:
        text = _all_markdown_text(at_individual)
        assert "solución comparable" in text.lower()


# --- 19. Pesos mostrados normalizados -------------------------------------


def test_weights_are_shown_as_normalized_percentages():
    at = _fresh_app()
    at.sidebar.radio[0].set_value("Personalizar pesos docentes").run()
    captions = [c.value for c in at.sidebar.caption]
    assert any("normalizan siempre en conjunto" in text for text in captions)
    at.sidebar.slider[0].set_value(80).run()
    captions_after = [c.value for c in at.sidebar.caption]
    normalized_captions = [c for c in captions_after if c.startswith("Pesos normalizados:")]
    assert normalized_captions
    assert "%" in normalized_captions[0]
    assert "36" not in normalized_captions[0] or "80" in normalized_captions[0]


def test_ahp_weights_shown_as_percentages_summing_to_around_100():
    at = _fresh_app()
    captions = [c.value for c in at.sidebar.caption]
    ahp_caption = [c for c in captions if c.startswith("Pesos actuales (AHP):")]
    assert ahp_caption
    percentages = [int(chunk.strip().split(" ")[-1].rstrip("%.")) for chunk in ahp_caption[0].split("·")]
    assert 95 <= sum(percentages) <= 105


# --- 20. Presets de pesos existentes --------------------------------------


def test_existing_weight_presets_are_ahp_and_custom_only():
    at = _fresh_app()
    radio = at.sidebar.radio[0]
    assert set(radio.options) == {"Pesos AHP recomendados", "Personalizar pesos docentes"}
    at.sidebar.radio[0].set_value("Personalizar pesos docentes").run()
    slider_defaults = [s.value for s in at.sidebar.slider]
    assert slider_defaults == [36, 33, 19, 12]


# --- 21. Ausencia de lenguaje causal o psicológico ------------------------


def test_no_forbidden_vocabulary_in_compact_views(at_global, at_individual):
    for at in (at_global, at_individual):
        text = _all_markdown_text(at).lower()
        for phrase in RECOMMENDATION_FORBIDDEN_VOCABULARY:
            assert phrase.lower() not in text, f"Vocabulario prohibido encontrado: {phrase!r}"


# --- 22. No se modifica el cálculo AHP ------------------------------------


def test_ahp_weight_calculation_untouched():
    weights = app.build_support_ahp_weights()
    # Valores derivados de la matriz de comparación por pares fijada en
    # `src/xapi_report.py`; si esta prueba falla, algo cambió el cálculo AHP.
    assert weights["pesos"]["bajo_progreso"] == pytest.approx(0.360, abs=0.005)
    assert weights["pesos"]["muchos_intentos"] == pytest.approx(0.330, abs=0.005)
    assert weights["pesos"]["baja_fluidez"] == pytest.approx(0.190, abs=0.005)
    assert weights["pesos"]["tiene_pendientes"] == pytest.approx(0.120, abs=0.005)
    assert weights["consistente"] is True


# --- 23. No se modifica clustering ----------------------------------------


def test_clustering_pipeline_still_wired_unchanged():
    source = inspect.getsource(app.create_individual_report)
    assert "build_student_clustering" in source
    # Las funciones nuevas de esta fase no calculan ni mencionan clustering.
    for fn in (app.show_individual_teacher_insights, app.show_global_teacher_insights, app._render_recommendation_cards):
        assert "cluster" not in inspect.getsource(fn).lower()


# --- 24. No se utiliza el LLM para generar las nuevas evidencias ----------


def test_new_compact_views_never_call_the_llm():
    for fn in (
        app.show_individual_teacher_insights,
        app.show_global_teacher_insights,
        app._render_recommendation_cards,
        app._priority_badge_html,
        app._generation_guard,
    ):
        source = inspect.getsource(fn).lower()
        for forbidden in ("ollama", "generate_with", "_generate_recommendation", "llm"):
            assert forbidden not in source, f"{fn.__name__} referencia {forbidden!r}"


# --- 25. La suite completa sigue pasando ----------------------------------
# (verificado ejecutando toda la suite tras estos cambios; no es un test
# unitario en sí, ver informe final de la fase.)


# --- 26-30. Barrido final de usabilidad y presentación ---------------------


def test_dataset_key_changed_detects_new_dataset_but_not_first_load():
    """La primera carga (`previous_key=None`) no debe limpiar nada: no hay

    ningún informe anterior que limpiar todavía, y tratarlo como "cambio"
    borraría un informe recién generado en la misma ejecución."""
    key_a = ("traces.json", 12345, 100, ("alu_a", "alu_b"))
    key_b = ("otro.jsonl", 999, 40, ("alu_c",))
    assert app._dataset_key_changed(None, key_a) is False
    assert app._dataset_key_changed(key_a, key_a) is False
    assert app._dataset_key_changed(key_a, key_b) is True


@requires_private_traces
def test_active_dataset_banner_shows_file_students_and_statement_counts():
    """Sección 1: el banner "Datos activos" debe reflejar el dataset

    realmente activo (archivo, alumnos detectados, statements cargados),
    con las mismas cifras que el resto del informe global calcula para el
    mismo archivo por defecto."""
    at = _fresh_app()
    text = _all_markdown_text(at) + "\n".join(i.value for i in at.info)
    assert "Datos activos" in text
    assert app.DATA_PATH.name in text

    df_raw = xapi_report.load_xapi_jsonl(app.DATA_PATH)
    n_events = len(df_raw)
    n_students = xapi_report.prepare_events(df_raw)["student_id"].astype(str).nunique()
    assert app._format_es_int(n_events) in text
    assert app._format_es_int(n_students) in text


@requires_private_traces
def test_student_selector_offers_students_detected_in_active_dataset():
    """Sección 2: el selector debe ofrecer, como opciones, exactamente los

    alumnos detectados en el dataset activo (no un campo de texto libre sin
    validar)."""
    at = _fresh_app()
    assert len(at.selectbox) >= 1
    selector = at.selectbox[0]
    assert selector.label == "Seleccionar alumno"

    df_raw = xapi_report.load_xapi_jsonl(app.DATA_PATH)
    alumnos_esperados = sorted(xapi_report.prepare_events(df_raw)["student_id"].astype(str).unique().tolist())
    assert list(selector.options) == alumnos_esperados


@requires_private_traces
def test_selecting_student_from_dropdown_generates_the_right_report():
    """El selector (control principal, sección 2) debe bastar por sí solo

    para generar el informe individual correcto, sin usar el campo manual
    de repaldo."""
    at = _fresh_app()
    at.selectbox[0].select(STUDENT_WITH_EVIDENCE).run()
    _button(at, "Generar informe individual").click().run()
    assert not at.exception
    report = _state(at, "individual_report")
    assert report is not None
    assert report.metrics["student_id"] == STUDENT_WITH_EVIDENCE


def test_no_donut_chart_when_student_has_no_pending_levels(at_individual):
    """Sección 13: STUDENT_WITH_EVIDENCE tiene el 100% de niveles superados

    (verificado con los datos reales): el donut "Niveles superados y no
    superados" no aporta nada sobre el KPI ya mostrado y no debe
    renderizarse."""
    metrics = _state(at_individual, "individual_report").metrics
    assert metrics["pct_superados"] == 100.0
    assert "Niveles superados y no superados" not in _all_markdown_text(at_individual)


@requires_private_traces
def test_donut_chart_shown_when_student_has_pending_levels():
    """Complementaria al test anterior: con niveles pendientes, el gráfico

    de superados/no superados sí aporta información y debe seguir
    mostrándose."""
    at = _fresh_app()
    at.selectbox[0].select(STUDENT_WITH_PENDING_LEVELS).run()
    _button(at, "Generar informe individual").click().run()
    assert not at.exception
    metrics = _state(at, "individual_report").metrics
    assert metrics["pct_superados"] < 100.0
    assert "Niveles superados y no superados" in _all_markdown_text(at)


@requires_private_traces
def test_no_raw_solution_diff_fragment_in_recommendation_text():
    """Sección 8 (bloqueante): el fragmento crudo de `src/solution_diff.py`

    ("solución del intento de origen no disponible o no interpretable", en
    minúscula y sin punto final) no debe aparecer suelto en ninguna
    recomendación: debe llegar ya integrado como "Limitación: Solución...
    interpretable." (ver `_as_sentence` en `src/teacher_evidence.py` y
    `_join_text` en `src/teacher_recommendations.py`)."""
    df_raw = xapi_report.load_xapi_jsonl(app.DATA_PATH)
    offenders = []
    for student_id in xapi_report.prepare_events(df_raw)["student_id"].astype(str).unique().tolist():
        report = app.create_individual_report(
            df_raw, student_id=student_id, model="fake", use_ai_text=False, generate_pdf=False
        )
        for rec in report.metrics.get("teacher_recommendations") or []:
            texto = rec.get("teacher_facing_text") or ""
            if "no disponible o no interpretable" in texto and "Limitación:" not in texto:
                offenders.append((student_id, texto))
    assert not offenders, f"fragmentos crudos sin integrar: {offenders}"


@requires_private_traces
def test_post_success_solution_change_is_not_shown_as_progress():
    """Sección 5: un cambio de solución posterior al éxito sin mejora medible

    (`post_success_solution_change`) debe aparecer bajo "Cambios posteriores
    al éxito", nunca bajo "Progreso observado" (que se reserva para
    `post_success_retry_improvement`, la única mejora medible real)."""
    df_raw = xapi_report.load_xapi_jsonl(app.DATA_PATH)
    df = xapi_report.prepare_events(df_raw)
    teacher_evidence_df = build_teacher_evidence(df)
    solution_change_rows = teacher_evidence_df[
        teacher_evidence_df["evidence_type"] == "post_success_solution_change"
    ]
    assert not solution_change_rows.empty, "el dataset real ya no tiene ningún post_success_solution_change"
    student_id = str(solution_change_rows.iloc[0]["student_id"])

    report = app.create_individual_report(
        df_raw, student_id=student_id, model="fake", use_ai_text=False, generate_pdf=False
    )
    change_rows_shown = [
        r for r in report.metrics.get("progreso_observado") or []
        if r.get("evidence_type") == "post_success_solution_change"
    ]
    assert change_rows_shown, f"{student_id} debería tener un post_success_solution_change en progreso_observado"
    assert "## Cambios posteriores al éxito" in report.markdown
    progreso_section = report.markdown.split("## Progreso observado", 1)[1].split("##", 1)[0]
    cambios_section = report.markdown.split("## Cambios posteriores al éxito", 1)[1]
    for row in change_rows_shown:
        texto = row.get("teacher_facing_text") or ""
        assert texto not in progreso_section
        assert texto in cambios_section
