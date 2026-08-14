from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.xapi_report import (
    _run_session_loso,
    _session_fold_threshold,
    build_session_prediction_model,
)

FEATURES = ["niveles_sesion", "intentos_por_nivel_sesion", "estrellas_media_sesion"]


def _make_session_dataset() -> pd.DataFrame:
    # 4 alumnos con 2 sesiones cada uno: dos con tasa_exito_sesion alta
    # (s1, s3) y dos con tasa_exito_sesion baja (s2, s4), a proposito bien
    # separadas para que el umbral por pliegue sea facil de verificar a mano.
    return pd.DataFrame(
        {
            "student_id": ["s1", "s1", "s2", "s2", "s3", "s3", "s4", "s4"],
            "session_idx": [1, 2, 1, 2, 1, 2, 1, 2],
            "niveles_sesion": [5, 6, 4, 5, 7, 6, 3, 4],
            "intentos_por_nivel_sesion": [1.2, 1.4, 2.0, 1.8, 1.1, 1.3, 2.5, 2.2],
            "estrellas_media_sesion": [2.5, 2.6, 2.0, 2.1, 2.9, 2.8, 1.8, 1.9],
            "tasa_exito_sesion": [95.0, 90.0, 60.0, 65.0, 100.0, 98.0, 50.0, 55.0],
        }
    )


def test_session_fold_threshold_is_plain_median():
    train = pd.Series([10.0, 20.0, 30.0])
    assert _session_fold_threshold(train) == 20.0


def test_session_loso_threshold_ignores_held_out_student_own_data():
    """El umbral usado para evaluar a un alumno no debe depender de sus propios datos."""
    dataset_a = _make_session_dataset()
    dataset_b = dataset_a.copy()
    dataset_b.loc[dataset_b["student_id"] == "s1", "tasa_exito_sesion"] = [10.0, 5.0]

    groups = dataset_a["student_id"]
    X_a = dataset_a[FEATURES].astype(float)
    X_b = dataset_b[FEATURES].astype(float)

    result_a = _run_session_loso(
        X_a, dataset_a["tasa_exito_sesion"], groups, lambda: LogisticRegression(max_iter=1000)
    )
    result_b = _run_session_loso(
        X_b, dataset_b["tasa_exito_sesion"], groups, lambda: LogisticRegression(max_iter=1000)
    )

    # Cambiar los datos propios de s1 no debe alterar el umbral con el que se
    # evalua a s1 (se calcula solo con s2, s3 y s4).
    assert result_a["umbrales_por_pliegue"]["s1"] == result_b["umbrales_por_pliegue"]["s1"]

    # En cambio, el umbral usado para evaluar a otro alumno (s2) si debe
    # cambiar, porque los datos de s1 SI forman parte del entrenamiento de s2.
    assert result_a["umbrales_por_pliegue"]["s2"] != result_b["umbrales_por_pliegue"]["s2"]


def test_session_loso_star_imputation_uses_only_training_data():
    """La imputacion de estrellas_media_sesion en cada pliegue no debe usar
    ni el valor del alumno de test ni ningun estadistico calculado con el.
    Se comprueba capturando el X_train que realmente recibe el modelo.
    """
    dataset = _make_session_dataset()
    dataset.loc[dataset["student_id"] == "s2", "estrellas_media_sesion"] = pd.NA
    X = dataset[FEATURES].astype(float)
    groups = dataset["student_id"]
    s2_index = set(dataset[dataset["student_id"] == "s2"].index)

    captured_train_sets: dict[frozenset, pd.DataFrame] = {}

    def factory():
        model = LogisticRegression(max_iter=1000)
        original_fit = model.fit

        def fit_and_capture(X_train, y_train):
            captured_train_sets[frozenset(X_train.index)] = X_train.copy()
            return original_fit(X_train, y_train)

        model.fit = fit_and_capture
        return model

    result = _run_session_loso(X, dataset["tasa_exito_sesion"], groups, factory)
    assert result["n_pliegues_evaluados"] == 4  # un pliegue por alumno

    # Localizamos el X_train del pliegue que deja fuera a s2 (el unico
    # conjunto de entrenamiento que no incluye ninguna fila de s2).
    matching = [
        train_set for index_set, train_set in captured_train_sets.items()
        if index_set.isdisjoint(s2_index)
    ]
    assert len(matching) == 1
    seen_train = matching[0]

    # El entrenamiento del pliegue que evalua a s2 no debe contener NaN (la
    # imputacion ya se aplico antes del fit). El valor exacto de imputacion
    # se confirma en el test siguiente.
    assert seen_train["estrellas_media_sesion"].isna().sum() == 0


def test_session_loso_star_imputation_value_is_train_only_median():
    dataset = _make_session_dataset()
    dataset.loc[dataset["student_id"] == "s2", "estrellas_media_sesion"] = pd.NA
    X = dataset[FEATURES].astype(float)
    groups = dataset["student_id"]

    captured_test_sets: dict[str, pd.DataFrame] = {}

    def factory():
        model = LogisticRegression(max_iter=1000)
        original_predict = model.predict

        def predict_and_capture(X_test):
            captured_test_sets[frozenset(X_test.index)] = X_test.copy()
            return original_predict(X_test)

        model.predict = predict_and_capture
        return model

    _run_session_loso(X, dataset["tasa_exito_sesion"], groups, factory)

    s2_index = frozenset(dataset[dataset["student_id"] == "s2"].index)
    seen_test = captured_test_sets[s2_index]
    expected_median = float(
        dataset.loc[dataset["student_id"] != "s2", "estrellas_media_sesion"].median()
    )
    assert (seen_test["estrellas_media_sesion"] == expected_median).all()


def test_build_session_prediction_model_includes_majority_and_stratified_baselines():
    dataset = _make_session_dataset()
    result = build_session_prediction_model(dataset, seed=42, n_boot=200, n_permutations=100)
    assert result["estado"] == "entrenado"
    model_names = {m["modelo"] for m in result["modelos"]}
    assert "baseline clase mayoritaria" in model_names
    assert "baseline estratificado" in model_names
    assert "arbol de decision" in model_names
    assert "regresion logistica" in model_names


def test_build_session_prediction_model_reports_confidence_intervals_and_permutation():
    dataset = _make_session_dataset()
    result = build_session_prediction_model(dataset, seed=42, n_boot=200, n_permutations=100)
    tree_result = next(m for m in result["modelos"] if m["modelo"] == "arbol de decision")
    assert tree_result["estado"] == "evaluado"
    assert tree_result["ic_accuracy"]["ci_low"] is not None
    assert tree_result["ic_accuracy"]["ci_low"] <= tree_result["metricas"]["accuracy"] <= tree_result["ic_accuracy"]["ci_high"]
    assert tree_result["permutacion"]["p_valor"] is not None
    assert 0.0 < tree_result["permutacion"]["p_valor"] <= 1.0


def test_build_session_prediction_model_reproducible_with_fixed_seed():
    dataset = _make_session_dataset()
    result_1 = build_session_prediction_model(dataset, seed=123, n_boot=150, n_permutations=80)
    result_2 = build_session_prediction_model(dataset, seed=123, n_boot=150, n_permutations=80)
    assert result_1 == result_2


def test_build_session_prediction_model_returns_none_shaped_result_when_too_small():
    tiny_dataset = _make_session_dataset().iloc[:2]
    result = build_session_prediction_model(tiny_dataset)
    assert result["estado"] == "no entrenado"
