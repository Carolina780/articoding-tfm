from __future__ import annotations

import math

from src.xapi_report import build_attempts, build_quality_summary, prepare_events

from .conftest import events_df, level_event, t


def test_star_calculation_all_three_criteria_true_gives_three_stars(verbs):
    events = [
        level_event("s1", "loops_1", verbs["init"], t(0)),
        level_event(
            "s1", "loops_1", verbs["completed"], t(1), success=True,
            extensions={"minimum_steps": True, "special_block": True, "no_hanging_code": True, "steps": 3},
        ),
    ]
    attempts, _ = build_attempts(prepare_events(events_df(events)))
    assert attempts.iloc[0]["num_estrellas"] == 3


def test_star_calculation_one_criterion_true_gives_one_star(verbs):
    events = [
        level_event("s1", "loops_1", verbs["init"], t(0)),
        level_event(
            "s1", "loops_1", verbs["completed"], t(1), success=True,
            extensions={"minimum_steps": False, "special_block": False, "no_hanging_code": True, "steps": 12},
        ),
    ]
    attempts, _ = build_attempts(prepare_events(events_df(events)))
    assert attempts.iloc[0]["num_estrellas"] == 1


def test_star_calculation_missing_extensions_is_nan_not_zero(verbs):
    """Sin datos de calidad en el evento (sin 'extensions'), num_estrellas debe
    quedar como NaN, no como 0: son casos distintos (falta de dato vs. cero
    estrellas) y build_quality_summary los trata de forma diferente.
    """
    events = [
        level_event("s1", "loops_1", verbs["init"], t(0)),
        level_event("s1", "loops_1", verbs["completed"], t(1), success=True),
    ]
    attempts, _ = build_attempts(prepare_events(events_df(events)))
    assert math.isnan(attempts.iloc[0]["num_estrellas"])


def test_build_quality_summary_only_counts_successful_attempts_with_star_data(verbs):
    events = [
        # exito con datos de calidad -> cuenta (3 estrellas)
        level_event("s1", "loops_1", verbs["init"], t(0)),
        level_event(
            "s1", "loops_1", verbs["completed"], t(1), success=True,
            extensions={"minimum_steps": True, "special_block": True, "no_hanging_code": True, "steps": 4},
        ),
        # exito con datos de calidad -> cuenta (1 estrella)
        level_event("s1", "loops_2", verbs["init"], t(2)),
        level_event(
            "s1", "loops_2", verbs["completed"], t(3), success=True,
            extensions={"minimum_steps": False, "special_block": False, "no_hanging_code": True, "steps": 20},
        ),
        # fallo -> no cuenta aunque tenga datos de calidad
        level_event("s1", "loops_3", verbs["init"], t(4)),
        level_event(
            "s1", "loops_3", verbs["completed"], t(5), success=False,
            extensions={"minimum_steps": True, "special_block": True, "no_hanging_code": True, "steps": 3},
        ),
        # exito sin datos de calidad -> no cuenta
        level_event("s1", "loops_4", verbs["init"], t(6)),
        level_event("s1", "loops_4", verbs["completed"], t(7), success=True),
    ]
    attempts, df_levels = build_attempts(prepare_events(events_df(events)))
    quality = build_quality_summary(attempts, df_levels)

    assert quality["soluciones_con_calidad"] == 2
    assert quality["media_estrellas"] == 2.0  # (3 + 1) / 2
    assert quality["pct_3_estrellas"] == 50.0  # 1 de 2
    assert quality["mediana_pasos"] == 12.0  # mediana de [4, 20]


def test_build_quality_summary_returns_none_when_no_successful_attempts(verbs):
    events = [
        level_event("s1", "loops_1", verbs["init"], t(0)),
        level_event("s1", "loops_1", verbs["completed"], t(1), success=False),
    ]
    attempts, df_levels = build_attempts(prepare_events(events_df(events)))
    quality = build_quality_summary(attempts, df_levels)

    assert quality["media_estrellas"] is None
    assert quality["pct_3_estrellas"] is None
    assert quality["mediana_pasos"] is None
    assert quality["soluciones_con_calidad"] == 0
