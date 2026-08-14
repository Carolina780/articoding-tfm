from __future__ import annotations

import dataclasses

import pytest

from src.config import DEFAULT_CONFIG, FAST_CONFIG, PipelineConfig


def test_default_config_matches_canonical_official_values():
    """Regresion: estos son los valores que ya se usaban repartidos entre
    scripts/app/notebook y que producen las cifras "oficiales" documentadas
    en outputs/. Si este test falla, un cambio ha alterado esos valores por
    accidente.
    """
    assert DEFAULT_CONFIG.seed == 42
    assert DEFAULT_CONFIG.n_bootstrap == 2000
    assert DEFAULT_CONFIG.n_permutations == 500
    assert DEFAULT_CONFIG.n_monte_carlo == 2000
    assert DEFAULT_CONFIG.mc_concentration == 50.0
    assert DEFAULT_CONFIG.weight_deltas == (-0.20, -0.10, 0.10, 0.20)
    assert DEFAULT_CONFIG.threshold_low == 0.30
    assert DEFAULT_CONFIG.threshold_high == 0.70
    assert DEFAULT_CONFIG.n_clustering_perturbations == 200
    assert DEFAULT_CONFIG.n_clustering_seeds == 30
    assert DEFAULT_CONFIG.clustering_noise_sd == 0.10
    assert DEFAULT_CONFIG.ollama_model == "llama3:latest"
    assert DEFAULT_CONFIG.ollama_temperature == 0.0


def test_default_config_paths_point_inside_repo():
    assert DEFAULT_CONFIG.input_path.name == "traces.json"
    assert DEFAULT_CONFIG.output_dir.name == "outputs"


def test_fast_config_uses_fewer_repetitions_than_default():
    assert FAST_CONFIG.n_bootstrap < DEFAULT_CONFIG.n_bootstrap
    assert FAST_CONFIG.n_permutations < DEFAULT_CONFIG.n_permutations
    assert FAST_CONFIG.n_monte_carlo < DEFAULT_CONFIG.n_monte_carlo
    assert FAST_CONFIG.n_clustering_perturbations < DEFAULT_CONFIG.n_clustering_perturbations
    assert FAST_CONFIG.n_clustering_seeds < DEFAULT_CONFIG.n_clustering_seeds


def test_fast_config_keeps_same_seed_as_default():
    # el modo rapido debe seguir siendo reproducible, solo mas ligero
    assert FAST_CONFIG.seed == DEFAULT_CONFIG.seed


def test_with_overrides_returns_new_object_without_mutating_original():
    custom = DEFAULT_CONFIG.with_overrides(seed=7)
    assert custom.seed == 7
    assert DEFAULT_CONFIG.seed == 42
    assert isinstance(custom, PipelineConfig)


def test_with_overrides_preserves_unrelated_fields():
    custom = DEFAULT_CONFIG.with_overrides(seed=7)
    assert custom.n_bootstrap == DEFAULT_CONFIG.n_bootstrap
    assert custom.ollama_model == DEFAULT_CONFIG.ollama_model


def test_pipeline_config_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        DEFAULT_CONFIG.seed = 99
