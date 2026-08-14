from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from src.evaluation import (
    bootstrap_ci_by_group,
    classification_metrics,
    permutation_pvalue,
)


def test_classification_metrics_perfect_prediction():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 0, 1, 1]
    result = classification_metrics(y_true, y_pred)
    assert result["accuracy"] == 1.0
    assert result["balanced_accuracy"] == 1.0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1"] == 1.0


def test_classification_metrics_flags_unreliable_when_class_scarce():
    # solo un positivo: no debe presentarse como fiable
    y_true = [0, 0, 0, 1]
    y_pred = [0, 0, 0, 1]
    result = classification_metrics(y_true, y_pred)
    assert result["fiable"] is False
    assert "no" in result["motivo_fiabilidad"].lower() or "menos de" in result["motivo_fiabilidad"]


def test_classification_metrics_reliable_with_enough_examples():
    y_true = [0, 0, 1, 1, 0, 1]
    y_pred = [0, 1, 1, 1, 0, 0]
    result = classification_metrics(y_true, y_pred)
    assert result["fiable"] is True


def test_bootstrap_ci_contains_point_estimate():
    y_true = np.array([0, 0, 1, 1, 0, 1, 1, 0])
    y_pred = np.array([0, 1, 1, 1, 0, 0, 1, 0])
    groups = np.array(["a", "a", "b", "b", "c", "c", "d", "d"])
    result = bootstrap_ci_by_group(
        y_true, y_pred, groups, accuracy_score, n_boot=500, seed=42
    )
    assert result["ci_low"] is not None
    assert result["ci_low"] <= result["punto"] <= result["ci_high"]
    assert result["n_boot_validas"] > 0


def test_bootstrap_ci_by_group_is_deterministic_with_fixed_seed():
    y_true = np.array([0, 0, 1, 1, 0, 1, 1, 0])
    y_pred = np.array([0, 1, 1, 1, 0, 0, 1, 0])
    groups = np.array(["a", "a", "b", "b", "c", "c", "d", "d"])
    result_1 = bootstrap_ci_by_group(y_true, y_pred, groups, accuracy_score, n_boot=300, seed=7)
    result_2 = bootstrap_ci_by_group(y_true, y_pred, groups, accuracy_score, n_boot=300, seed=7)
    assert result_1 == result_2


def test_bootstrap_ci_handles_too_few_groups_gracefully():
    # con un unico grupo no se puede remuestrear variabilidad entre grupos
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 1])
    groups = np.array(["a", "a", "a", "a"])
    result = bootstrap_ci_by_group(y_true, y_pred, groups, accuracy_score, n_boot=200, seed=1)
    # con un solo grupo, todo remuestreo bootstrap reproduce el mismo conjunto:
    # no debe fallar, y el intervalo puede colapsar a un unico valor.
    assert result["punto"] is not None


def test_permutation_pvalue_high_when_observed_is_typical():
    rng = np.random.default_rng(0)
    null_distribution = rng.normal(loc=0.5, scale=0.05, size=1000)
    result = permutation_pvalue(observed=0.5, null_distribution=null_distribution, alternative="greater")
    assert 0.0 < result["p_valor"] <= 1.0
    assert result["p_valor"] > 0.2


def test_permutation_pvalue_low_when_observed_is_extreme():
    rng = np.random.default_rng(0)
    null_distribution = rng.normal(loc=0.5, scale=0.05, size=1000)
    result = permutation_pvalue(observed=0.95, null_distribution=null_distribution, alternative="greater")
    assert result["p_valor"] < 0.05


def test_permutation_pvalue_never_exactly_zero():
    # la correccion +1 evita p-valores de 0 exacto con permutaciones finitas
    null_distribution = np.zeros(50)
    result = permutation_pvalue(observed=1.0, null_distribution=null_distribution, alternative="greater")
    assert result["p_valor"] == round(1 / 51, 4)
    assert result["p_valor"] > 0.0


def test_permutation_pvalue_empty_distribution_returns_none():
    result = permutation_pvalue(observed=0.9, null_distribution=[], alternative="greater")
    assert result["p_valor"] is None


def test_f1_metric_used_directly_as_metric_fn():
    y_true = np.array([1, 1, 0, 0, 1])
    y_pred = np.array([1, 0, 0, 0, 1])
    groups = np.array(["a", "b", "a", "b", "c"])
    result = bootstrap_ci_by_group(
        y_true, y_pred, groups, lambda t, p: f1_score(t, p, zero_division=0), n_boot=300, seed=3
    )
    assert result["ci_low"] is not None
