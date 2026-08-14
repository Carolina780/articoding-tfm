from __future__ import annotations

import pandas as pd

from src.xapi_report import build_student_clustering


def _sample_resumen_alumno() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "student_id": ["a", "b", "c", "d", "e", "f"],
            "pct_superados": [95.0, 90.0, 40.0, 35.0, 88.0, 42.0],
            "pct_superados_a_la_primera": [80.0, 75.0, 20.0, 15.0, 70.0, 25.0],
            "intentos_por_nivel": [1.1, 1.3, 2.8, 3.1, 1.2, 2.6],
        }
    )


def test_build_student_clustering_is_reproducible_across_runs():
    """KMeans se ejecuta con random_state fijo (42) dentro de
    build_student_clustering: dos ejecuciones sobre los mismos datos deben
    asignar exactamente el mismo cluster a cada alumno y el mismo silhouette.
    """
    data = _sample_resumen_alumno()
    result_1 = build_student_clustering(data.copy())
    result_2 = build_student_clustering(data.copy())

    assert result_1 is not None and result_2 is not None
    assert result_1["numero_clusters_modelo"] == result_2["numero_clusters_modelo"]
    assert result_1["silhouette_global_modelo"] == result_2["silhouette_global_modelo"]

    clusters_1 = result_1["resultado_clustering"].set_index("student_id")["cluster"]
    clusters_2 = result_2["resultado_clustering"].set_index("student_id")["cluster"]
    pd.testing.assert_series_equal(clusters_1.sort_index(), clusters_2.sort_index())


def test_build_student_clustering_groups_high_and_low_performers_separately():
    """No es un test de "caja negra" sobre numeros exactos, sino sobre una
    propiedad esperada: alumnos con progreso alto (a, b, e) y progreso bajo
    (c, d, f) deben quedar en clusters distintos, dado lo separados que estan
    los datos sinteticos.
    """
    data = _sample_resumen_alumno()
    result = build_student_clustering(data)
    assert result is not None

    clusters = result["resultado_clustering"].set_index("student_id")["cluster"]
    high_performers = {clusters["a"], clusters["b"], clusters["e"]}
    low_performers = {clusters["c"], clusters["d"], clusters["f"]}
    assert len(high_performers) == 1
    assert len(low_performers) == 1
    assert high_performers != low_performers
