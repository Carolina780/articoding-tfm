from __future__ import annotations

import pytest

from src.xapi_report import build_support_ahp_weights, normalize_support_weights


def test_ahp_weights_sum_to_one():
    result = build_support_ahp_weights()
    total = sum(result["pesos"].values())
    assert total == pytest.approx(1.0, abs=1e-6)


def test_ahp_weights_are_all_positive_and_ordered_by_stated_priority():
    """La matriz de comparacion por pares codifica bajo_progreso > muchos_intentos
    > baja_fluidez > tiene_pendientes; el vector de pesos resultante debe
    conservar ese orden.
    """
    result = build_support_ahp_weights()
    pesos = result["pesos"]
    assert all(peso > 0 for peso in pesos.values())
    assert pesos["bajo_progreso"] >= pesos["muchos_intentos"] >= pesos["baja_fluidez"] >= pesos["tiene_pendientes"]


def test_ahp_consistency_ratio_is_below_the_usual_acceptance_threshold():
    """Un ratio de consistencia por debajo de 0.10 es el umbral habitual (Saaty)
    para aceptar una matriz de comparacion por pares como razonablemente
    consistente. Se comprueba tanto el valor como el flag calculado.
    """
    result = build_support_ahp_weights()
    assert result["ratio_consistencia"] < 0.10
    assert result["consistente"] is True


def test_ahp_comparison_matrix_has_ones_on_the_diagonal():
    result = build_support_ahp_weights()
    criteria = result["criterios"]
    labels = result["etiquetas"]
    for criterion in criteria:
        row = next(r for r in result["matriz_comparacion"] if r["criterio"] == labels[criterion])
        assert row[labels[criterion]] == 1.0


def test_normalize_support_weights_defaults_to_ahp_when_none():
    ahp_weights = build_support_ahp_weights()["pesos"]
    assert normalize_support_weights(None) == ahp_weights


def test_normalize_support_weights_defaults_to_ahp_when_all_zero():
    ahp_weights = build_support_ahp_weights()["pesos"]
    all_zero = {criterion: 0.0 for criterion in ahp_weights}
    assert normalize_support_weights(all_zero) == ahp_weights


def test_normalize_support_weights_normalizes_custom_weights_to_sum_one():
    custom = {"bajo_progreso": 1, "muchos_intentos": 1, "baja_fluidez": 1, "tiene_pendientes": 1}
    normalized = normalize_support_weights(custom)
    assert sum(normalized.values()) == pytest.approx(1.0, abs=1e-6)
    # con pesos iguales de entrada, la normalizacion debe repartir a partes iguales
    assert normalized["bajo_progreso"] == pytest.approx(0.25, abs=1e-3)
    assert normalized["tiene_pendientes"] == pytest.approx(0.25, abs=1e-3)


def test_normalize_support_weights_ignores_negative_values():
    custom = {"bajo_progreso": -5, "muchos_intentos": 1, "baja_fluidez": 1, "tiene_pendientes": 1}
    normalized = normalize_support_weights(custom)
    assert normalized["bajo_progreso"] == 0.0
    # suma aproximada a 1: cada peso se redondea a 3 decimales por separado,
    # asi que el redondeo acumulado puede desviar la suma unas milesimas.
    assert sum(normalized.values()) == pytest.approx(1.0, abs=1e-2)
