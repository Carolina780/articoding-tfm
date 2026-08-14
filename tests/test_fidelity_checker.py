from __future__ import annotations

from src.xapi_report import _extract_numeric_tokens, check_llm_report_fidelity, estimate_readability
from tests.fidelity_fixtures import METRICS, evaluate_fixtures


# --- Origen documentado del falso positivo "5.0" (revision manual del localhost):
# numeracion de listas Markdown que Ollama puede devolver y que
# `sanitize_llm_recommendations` no retira (solo quita encabezados). El
# extractor debe ignorar esos numeros de forma general, por posicion en el
# texto, no mediante una excepcion especifica para el valor "5".


def test_numbered_list_markers_are_not_treated_as_quantitative_claims():
    texto = (
        "1. Reforzar el bloque de bucles.\n"
        "2. Repasar operadores basicos.\n"
        "3. Proponer un reto de ampliacion.\n"
        "4. Revisar el nivel loops_2 en clase.\n"
        "5. Hacer seguimiento individual la proxima semana."
    )
    assert _extract_numeric_tokens(texto) == []
    result = check_llm_report_fidelity(texto, METRICS)
    assert result["numeros_detectados"] == 0
    assert result["todas_verificadas"] is True


def test_numbered_list_marker_with_parenthesis_is_also_ignored():
    texto = "5) Hacer seguimiento individual de los alumnos con senal de apoyo."
    assert _extract_numeric_tokens(texto) == []


def test_level_identifiers_with_embedded_digits_are_not_treated_as_numbers():
    """Los digitos de identificadores como basic_operators_5 no son cifras cuantitativas."""
    texto = (
        "Revisar en clase los niveles basic_operators_2, basic_operators_4 y "
        "basic_operators_5, que registran mas intentos de los habituales."
    )
    assert _extract_numeric_tokens(texto) == []


def test_pseudonymized_codes_without_digits_do_not_confuse_the_extractor():
    texto = "Hacer seguimiento individual a alu_d, alu_a y alu_h."
    assert _extract_numeric_tokens(texto) == []


def test_real_percentage_and_mean_numbers_are_still_detected_and_grounded():
    texto = (
        f"El progreso medio es del {METRICS['pct_superados_medio']}% de niveles "
        f"superados, con un {METRICS['pct_a_la_primera_medio']}% resuelto a la primera."
    )
    result = check_llm_report_fidelity(texto, METRICS)
    assert result["numeros_detectados"] == 2
    assert result["todas_verificadas"] is True


def test_genuinely_introduced_number_after_a_numbered_list_is_still_flagged():
    """Una cifra realmente inventada por el modelo, aunque venga tras una lista numerada, se marca."""
    texto = (
        "1. Reforzar bucles.\n"
        "2. Repasar operadores basicos.\n"
        "El grupo ha mejorado un 789% este mes."
    )
    result = check_llm_report_fidelity(texto, METRICS)
    assert result["numeros_detectados"] == 1
    assert result["numeros_no_verificados"] == [789.0]
    assert result["todas_verificadas"] is False


def test_number_mid_sentence_starting_like_a_list_marker_is_still_detected():
    """Un numero real en mitad de frase (no numeracion de lista) se sigue detectando."""
    texto = "El grupo ha registrado 789 intentos totales este trimestre."
    assert _extract_numeric_tokens(texto) == [789.0]


def test_fidelity_checker_never_flags_correct_numbers_in_fixture_set():
    """Sobre el conjunto de fixtures actual, el detector no genera falsos positivos.

    Con una muestra de 9 textos esto no prueba precision perfecta en general,
    pero protege contra una regresion que empiece a marcar cifras correctas.
    """
    result = evaluate_fixtures()
    assert result["confusion"]["fp"] == 0
    assert result["precision"] == 1.0


def test_fidelity_checker_catches_clearly_invented_numbers():
    result = evaluate_fixtures()
    catches = {
        (caso["fixture"], caso["numero"])
        for caso in result["detalle"]
        if caso["resultado"] == "TP"
    }
    assert ("cifra_claramente_inventada", 137.0) in catches
    assert ("cifra_contradictoria", 91.0) in catches


def test_fidelity_checker_known_blind_spots_stay_documented():
    """Estos dos casos son limitaciones conocidas y aceptadas del detector
    (numeros <=3 sin porcentaje, y coincidencias numericas sin contexto). Si
    este test empieza a fallar porque el detector SI los detecta, hay que
    actualizar tests/fidelity_fixtures.py y la documentacion, no "arreglarlo"
    en silencio.
    """
    result = evaluate_fixtures()
    misses = {
        (caso["fixture"], caso["numero"])
        for caso in result["detalle"]
        if caso["resultado"] == "FN"
    }
    assert ("cifra_pequena_inventada_no_detectada", 2.0) in misses
    assert ("cifra_inventada_que_coincide_con_otra_metrica_real", 8.0) in misses


def test_fidelity_checker_recall_is_moderate_not_perfect():
    """Documenta el rendimiento medido, no uno aspiracional: en el conjunto de
    fixtures actual el recall es 0.5. Esta prueba falla si el recall se
    degrada por debajo de ese nivel medido.
    """
    result = evaluate_fixtures()
    assert result["recall"] is not None
    assert result["recall"] >= 0.5


def test_check_llm_report_fidelity_flags_high_alert_with_many_bad_numbers():
    texto = (
        "El grupo tiene un 999% de aprobados y un 888% de sobresalientes, "
        "ademas del 777% de asistencia perfecta."
    )
    result = check_llm_report_fidelity(texto, METRICS)
    assert result["alerta_alta"] is True
    assert result["numeros_no_verificados"]


def test_check_llm_report_fidelity_no_alert_with_grounded_numbers():
    texto = f"El progreso medio del grupo es del {METRICS['pct_superados_medio']}% de niveles superados."
    result = check_llm_report_fidelity(texto, METRICS)
    assert result["alerta_alta"] is False
    assert result["alerta_media"] is False
    assert result["pct_verificado"] == 100.0


def test_check_llm_report_fidelity_handles_text_without_numbers():
    result = check_llm_report_fidelity("Texto sin ninguna cifra.", METRICS)
    assert result["numeros_detectados"] == 0
    assert result["alerta_alta"] is False
    assert result["alerta_media"] is False


def test_estimate_readability_returns_none_for_empty_text():
    result = estimate_readability("")
    assert result["puntuacion"] is None


def test_estimate_readability_returns_bounded_score_for_normal_text():
    result = estimate_readability(
        "Este informe resume el progreso del grupo. Se han superado la mayoria "
        "de los niveles trabajados durante el curso."
    )
    assert result["puntuacion"] is not None
    assert 0.0 <= result["puntuacion"] <= 100.0
