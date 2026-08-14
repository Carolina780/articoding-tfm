from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.check_notebook_consistency import (
    DEFAULT_DATA_PATH,
    NOTEBOOK_SUMMARY_PATH,
    _compute_reference_summary,
    compare_summaries,
)

_skip_without_notebook_summary = pytest.mark.skipif(
    not NOTEBOOK_SUMMARY_PATH.exists(),
    reason=(
        "outputs/notebook_summary.json no existe todavia: ejecuta "
        "notebooks/01_exploracion_xapi.ipynb (jupyter nbconvert --to notebook "
        "--execute --inplace) para generarlo antes de este test."
    ),
)


def test_compare_summaries_detects_no_mismatch_on_identical_structures():
    summary = {
        "a": 1,
        "b": {"c": 0.5, "d": [1, 2, 3]},
    }
    assert compare_summaries(summary, summary) == []


def test_compare_summaries_ignores_tiny_float_rounding_differences():
    notebook_summary = {"accuracy": 0.5000000001}
    reference_summary = {"accuracy": 0.5}
    assert compare_summaries(notebook_summary, reference_summary) == []


def test_compare_summaries_detects_numeric_divergence():
    notebook_summary = {"accuracy": 0.643}
    reference_summary = {"accuracy": 0.500}
    mismatches = compare_summaries(notebook_summary, reference_summary)
    assert len(mismatches) == 1
    assert "accuracy" in mismatches[0]


def test_compare_summaries_detects_missing_key():
    notebook_summary = {"a": 1}
    reference_summary = {"a": 1, "b": 2}
    mismatches = compare_summaries(notebook_summary, reference_summary)
    assert len(mismatches) == 1
    assert "b" in mismatches[0]
    assert "ausente en el notebook" in mismatches[0]


def test_compare_summaries_recurses_into_nested_dicts():
    notebook_summary = {"modelo": {"accuracy": 0.5, "f1": 0.4}}
    reference_summary = {"modelo": {"accuracy": 0.5, "f1": 0.9}}
    mismatches = compare_summaries(notebook_summary, reference_summary)
    assert len(mismatches) == 1
    assert "modelo.f1" in mismatches[0]


@_skip_without_notebook_summary
def test_notebook_summary_matches_pipeline_recomputation():
    """Compara numero a numero (no texto) las metricas clave que el notebook
    guarda en outputs/notebook_summary.json frente a recalcularlas
    directamente desde src/xapi_report.py. Falla si divergen.
    """
    if not Path(DEFAULT_DATA_PATH).exists():
        pytest.skip(
            f"No se ha encontrado {DEFAULT_DATA_PATH}: las trazas xAPI están excluidas "
            "deliberadamente del repositorio (ver .gitignore) y deben aportarse por "
            "separado en cada equipo antes de ejecutar este test."
        )

    notebook_summary = json.loads(NOTEBOOK_SUMMARY_PATH.read_text(encoding="utf-8"))
    reference_summary = _compute_reference_summary()

    mismatches = compare_summaries(notebook_summary, reference_summary)
    assert not mismatches, "Divergencias notebook vs pipeline:\n" + "\n".join(mismatches)
