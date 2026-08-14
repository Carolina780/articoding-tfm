from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.sensitivity import (
    SUPPORT_CRITERIA,
    build_weight_grid,
    clustering_pca_variance_ratio,
    clustering_variable_correlation,
    coassignment_matrix,
    compare_with_hierarchical,
    equal_support_weights,
    evaluate_weight_configurations,
    individual_cluster_stability,
    monte_carlo_weight_samples,
    perturb_single_weight,
    run_clustering_robustness_analysis,
    run_loso_clustering,
    run_monte_carlo_weight_sensitivity,
    run_perturbation_sensitivity,
    run_seed_sensitivity,
    run_threshold_sensitivity_analysis,
    run_weight_sensitivity_analysis,
    score_students,
    score_with_ahp_baseline,
    threshold_breakpoints,
    threshold_grid_summary,
    threshold_stability_intervals,
)
from src.xapi_report import build_support_ahp_weights, build_student_clustering


def _synthetic_resumen_alumno() -> pd.DataFrame:
    # 8 alumnos con dos grupos claramente separados: a-d con progreso alto y
    # pocos intentos, e-h con progreso bajo y muchos intentos. Pensado para
    # que el clustering en 2 grupos sea inequivoco (util para testear ARI=1).
    return pd.DataFrame(
        {
            "student_id": ["a", "b", "c", "d", "e", "f", "g", "h"],
            "niveles_intentados": [20] * 8,
            "niveles_superados": [20, 19, 20, 18, 8, 7, 9, 6],
            "intentos_totales": [22, 21, 23, 20, 40, 42, 38, 44],
            "niveles_superados_a_la_primera": [18, 17, 19, 16, 4, 3, 5, 2],
            "pct_superados": [100.0, 95.0, 100.0, 90.0, 40.0, 35.0, 45.0, 30.0],
            "pct_superados_a_la_primera": [90.0, 85.0, 95.0, 80.0, 20.0, 15.0, 25.0, 10.0],
            "intentos_por_nivel": [1.1, 1.05, 1.15, 1.0, 2.0, 2.1, 1.9, 2.2],
        }
    )


@pytest.fixture
def resumen_alumno() -> pd.DataFrame:
    return _synthetic_resumen_alumno()


# ---------------------------------------------------------------------------
# Pesos
# ---------------------------------------------------------------------------


def test_equal_support_weights_sum_to_one_and_are_uniform():
    weights = equal_support_weights()
    assert set(weights) == set(SUPPORT_CRITERIA)
    assert sum(weights.values()) == pytest.approx(1.0)
    assert len(set(weights.values())) == 1


def test_perturb_single_weight_renormalizes_to_one():
    base = build_support_ahp_weights()["pesos"]
    perturbed = perturb_single_weight(base, "bajo_progreso", 0.20)
    assert sum(perturbed.values()) == pytest.approx(1.0)
    assert perturbed["bajo_progreso"] > base["bajo_progreso"]


def test_perturb_single_weight_negative_delta_decreases_weight():
    base = build_support_ahp_weights()["pesos"]
    perturbed = perturb_single_weight(base, "bajo_progreso", -0.20)
    assert perturbed["bajo_progreso"] < base["bajo_progreso"]
    assert sum(perturbed.values()) == pytest.approx(1.0)


def test_perturb_single_weight_unknown_criterion_raises():
    base = build_support_ahp_weights()["pesos"]
    with pytest.raises(ValueError):
        perturb_single_weight(base, "criterio_inexistente", 0.10)


def test_build_weight_grid_has_expected_number_of_configurations():
    deltas = (-0.20, -0.10, 0.10, 0.20)
    grid = build_weight_grid(deltas=deltas)
    # 1 base + 1 pesos iguales + 4 criterios * 4 deltas
    assert len(grid) == 2 + len(SUPPORT_CRITERIA) * len(deltas)
    nombres = [c["nombre"] for c in grid]
    assert "AHP (base)" in nombres
    assert "Pesos iguales" in nombres


def test_evaluate_weight_configurations_baseline_against_itself_has_no_changes(resumen_alumno):
    base_weights = build_support_ahp_weights()["pesos"]
    grid = [{"nombre": "AHP (base)", "tipo": "base", "criterio_perturbado": None, "delta": None, "pesos": base_weights}]
    result = evaluate_weight_configurations(resumen_alumno, grid, base_weights=base_weights)
    fila = result["resumen"].iloc[0]
    assert fila["alumnos_que_cambian_clasificacion"] == 0
    assert fila["correlacion_spearman_vs_ahp"] == pytest.approx(1.0)


def test_evaluate_weight_configurations_equal_weights_can_change_classification(resumen_alumno):
    base_weights = build_support_ahp_weights()["pesos"]
    grid = [{"nombre": "Pesos iguales", "tipo": "referencia", "criterio_perturbado": None, "delta": None, "pesos": equal_support_weights()}]
    result = evaluate_weight_configurations(resumen_alumno, grid, base_weights=base_weights)
    fila = result["resumen"].iloc[0]
    assert 0 <= fila["alumnos_que_cambian_clasificacion"] <= resumen_alumno.shape[0]
    assert -1.0 <= fila["correlacion_spearman_vs_ahp"] <= 1.0


def test_monte_carlo_weight_samples_are_valid_probability_vectors():
    samples = monte_carlo_weight_samples(n_samples=100, seed=1)
    assert len(samples) == 100
    for sample in samples:
        assert set(sample) == set(SUPPORT_CRITERIA)
        assert all(value >= 0 for value in sample.values())
        assert sum(sample.values()) == pytest.approx(1.0)


def test_monte_carlo_weight_samples_reproducible_with_fixed_seed():
    samples_a = monte_carlo_weight_samples(n_samples=50, seed=7)
    samples_b = monte_carlo_weight_samples(n_samples=50, seed=7)
    assert samples_a == samples_b


def test_monte_carlo_weight_samples_higher_concentration_reduces_spread():
    tight = monte_carlo_weight_samples(n_samples=500, concentration=200.0, seed=3)
    loose = monte_carlo_weight_samples(n_samples=500, concentration=5.0, seed=3)
    tight_std = np.std([s["bajo_progreso"] for s in tight])
    loose_std = np.std([s["bajo_progreso"] for s in loose])
    assert tight_std < loose_std


def test_run_monte_carlo_weight_sensitivity_frequencies_are_bounded(resumen_alumno):
    result = run_monte_carlo_weight_sensitivity(resumen_alumno, n_samples=200, seed=42)
    resumen = result["resumen_por_alumno"]
    assert resumen["frecuencia_senal_apoyo"].between(0, 1).all()
    assert set(resumen["student_id"]) == set(resumen_alumno["student_id"])
    assert set(resumen["categoria_estabilidad"]).issubset({"estable", "mayormente_estable", "sensible_a_los_pesos"})


def test_run_monte_carlo_weight_sensitivity_reproducible_with_fixed_seed(resumen_alumno):
    result_a = run_monte_carlo_weight_sensitivity(resumen_alumno, n_samples=100, seed=99)
    result_b = run_monte_carlo_weight_sensitivity(resumen_alumno, n_samples=100, seed=99)
    pd.testing.assert_frame_equal(result_a["resumen_por_alumno"], result_b["resumen_por_alumno"])


def test_run_weight_sensitivity_analysis_end_to_end(resumen_alumno):
    result = run_weight_sensitivity_analysis(resumen_alumno, n_monte_carlo=100)
    assert not result["grid"].empty
    assert not result["monte_carlo"]["resumen_por_alumno"].empty
    baseline_row = result["grid"][result["grid"]["configuracion"] == "AHP (base)"].iloc[0]
    assert baseline_row["alumnos_que_cambian_clasificacion"] == 0


# ---------------------------------------------------------------------------
# Umbral
# ---------------------------------------------------------------------------


def test_threshold_grid_summary_is_monotonic_non_increasing(resumen_alumno):
    scored = score_with_ahp_baseline(resumen_alumno)
    grid = threshold_grid_summary(scored)
    assert (grid["n_con_senal"].diff().dropna() <= 0).all()


def test_threshold_breakpoints_equal_students_own_scores(resumen_alumno):
    scored = score_with_ahp_baseline(resumen_alumno)
    breakpoints = threshold_breakpoints(scored)
    merged = breakpoints.merge(scored, on="student_id")
    assert (merged["umbral_de_cambio"] == merged["senal_apoyo_score"]).all()


def test_threshold_stability_intervals_cover_the_full_range(resumen_alumno):
    scored = score_with_ahp_baseline(resumen_alumno)
    intervals = threshold_stability_intervals(scored, low=0.30, high=0.70)
    assert intervals["umbral_desde"].iloc[0] == pytest.approx(0.30)
    assert intervals["umbral_hasta"].iloc[-1] == pytest.approx(0.70)
    # cada intervalo debe encajar exactamente con el siguiente (sin huecos)
    for previous_end, next_start in zip(intervals["umbral_hasta"], intervals["umbral_desde"].iloc[1:]):
        assert previous_end == pytest.approx(next_start)


def test_threshold_stability_intervals_n_con_senal_is_non_increasing(resumen_alumno):
    scored = score_with_ahp_baseline(resumen_alumno)
    intervals = threshold_stability_intervals(scored, low=0.30, high=0.70)
    assert (intervals["n_con_senal"].diff().dropna() <= 0).all()


def test_run_threshold_sensitivity_analysis_end_to_end(resumen_alumno):
    result = run_threshold_sensitivity_analysis(resumen_alumno)
    assert not result["grid"].empty
    assert not result["breakpoints"].empty
    assert not result["intervalos_estables"].empty


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------


def test_clustering_variable_correlation_diagonal_is_one(resumen_alumno):
    corr = clustering_variable_correlation(resumen_alumno)
    assert np.allclose(np.diag(corr.values), 1.0)
    assert corr.shape == (3, 3)
    pd.testing.assert_frame_equal(corr, corr.T)


def test_clustering_pca_variance_ratio_sums_to_one(resumen_alumno):
    pca = clustering_pca_variance_ratio(resumen_alumno)
    assert pca["varianza_explicada_acumulada"].iloc[-1] == pytest.approx(1.0, abs=1e-6)
    assert (pca["varianza_explicada"] >= 0).all()


def test_run_seed_sensitivity_is_reproducible(resumen_alumno):
    result_a = run_seed_sensitivity(resumen_alumno, seeds=range(0, 5))
    result_b = run_seed_sensitivity(resumen_alumno, seeds=range(0, 5))
    pd.testing.assert_frame_equal(result_a["resumen"], result_b["resumen"])


def test_run_seed_sensitivity_stable_k_on_well_separated_data(resumen_alumno):
    result = run_seed_sensitivity(resumen_alumno, seeds=range(0, 10))
    evaluados = result["resumen"][result["resumen"]["estado"] == "evaluado"]
    assert evaluados["k_elegido"].nunique() == 1


def test_run_perturbation_sensitivity_reproducible_with_fixed_seed(resumen_alumno):
    result_a = run_perturbation_sensitivity(resumen_alumno, n_repeats=20, seed=5)
    result_b = run_perturbation_sensitivity(resumen_alumno, n_repeats=20, seed=5)
    pd.testing.assert_frame_equal(result_a["resumen"], result_b["resumen"])


def test_run_loso_clustering_preserves_structure_on_well_separated_data(resumen_alumno):
    result = run_loso_clustering(resumen_alumno)
    evaluados = result["resumen"][result["resumen"]["estado"] == "evaluado"]
    # Con dos grupos muy separados, excluir a un alumno no deberia cambiar
    # como se agrupa el resto: ARI deberia mantenerse en 1 casi siempre.
    assert (evaluados["ari_vs_base_resto_alumnos"] >= 0.5).mean() >= 0.75


def test_coassignment_matrix_diagonal_is_one_and_symmetric():
    a = pd.Series({"x": 0, "y": 0, "z": 1})
    b = pd.Series({"x": 1, "y": 0, "z": 0})
    matrix = coassignment_matrix([a, b])
    assert np.allclose(np.diag(matrix.values), 1.0)
    pd.testing.assert_frame_equal(matrix, matrix.T)


def test_coassignment_matrix_handles_missing_students_across_repetitions():
    # simula una repeticion LOSO en la que falta "z"
    a = pd.Series({"x": 0, "y": 0, "z": 1})
    b = pd.Series({"x": 1, "y": 0})
    matrix = coassignment_matrix([a, b])
    assert matrix.loc["x", "y"] == 0.5  # juntos en b, separados en a
    assert matrix.loc["x", "z"] == 0.0  # solo coinciden en 1 repeticion (a), y ahi estan separados


def test_individual_cluster_stability_matches_manual_expectation():
    baseline = {
        "resultado_clustering": pd.DataFrame(
            {"student_id": ["x", "y", "z"], "cluster": [0, 0, 1]}
        )
    }
    coassignment = pd.DataFrame(
        {"x": [1.0, 0.8, 0.0], "y": [0.8, 1.0, 0.0], "z": [0.0, 0.0, 1.0]},
        index=["x", "y", "z"],
    )
    result = individual_cluster_stability(baseline, coassignment).set_index("student_id")
    assert result.loc["x", "estabilidad_individual"] == pytest.approx(0.8)
    assert result.loc["y", "estabilidad_individual"] == pytest.approx(0.8)
    assert result.loc["z", "companeros_cluster_base"] == "(cluster de 1 alumno)"


def test_compare_with_hierarchical_agrees_with_kmeans_on_well_separated_data(resumen_alumno):
    baseline = build_student_clustering(resumen_alumno)
    result = compare_with_hierarchical(resumen_alumno, k=baseline["numero_clusters_modelo"])
    assert result["ari"] is not None
    assert result["ari"] >= 0.5


def test_run_clustering_robustness_analysis_end_to_end_small(resumen_alumno):
    result = run_clustering_robustness_analysis(
        resumen_alumno, n_perturbations=10, n_seeds=5
    )
    assert result["baseline"] is not None
    assert not result["coasignacion"].empty
    assert not result["estabilidad_individual"].empty
    assert not result["distribucion_k"].empty
    assert "silhouette_caveat" in result
