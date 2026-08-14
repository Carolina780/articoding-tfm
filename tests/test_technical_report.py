"""Tests del informe técnico consolidado (separado del localhost docente).

Contexto: los análisis técnicos (clustering detallado, PCA, sensibilidad,
modelo experimental de sesiones, evaluación sintética del detector de
fidelidad) se retiraron del localhost del profesor pero deben seguir
disponibles para los tutores en un documento aparte
(`outputs/informe_tecnico_analisis.{md,html,pdf}`). Este informe no
recalcula nada: se construye a partir de artefactos Markdown/JSON ya
generados por `run_pipeline.py`, pasados aqui como cadenas de texto ya
leidas (ver `read_artifact_text`).
"""

from __future__ import annotations

from io import BytesIO

import pytest

from src.technical_report import build_technical_report_markdown, read_artifact_text
from src.xapi_report import markdown_to_html, markdown_to_pdf_bytes

FAKE_CLUSTERING_ROBUSTEZ_MD = "## Robustez del clustering (contenido de prueba)\n\nSemillas: 5.\n"
FAKE_SENSIBILIDAD_PESOS_MD = "## Sensibilidad a pesos (contenido de prueba)\n\nMonte Carlo: 100 muestras.\n"
FAKE_SENSIBILIDAD_UMBRAL_MD = "## Sensibilidad al umbral (contenido de prueba)\n\nRango: [0.3, 0.7].\n"
FAKE_MODELO_SESION_MD = "## Modelo de sesion (contenido de prueba)\n\nLOSO con 8 alumnos.\n"
FAKE_FIDELITY_MD = "## Evaluacion sintetica (contenido de prueba)\n\nPrecision: 1.0. Recall: 0.5. F1: 0.667.\n"

FAKE_MANIFEST = {
    "fecha_hora_utc": "2026-07-19T10:00:00+00:00",
    "parametros": {
        "seed": 42,
        "n_bootstrap": 2000,
        "n_permutations": 500,
        "n_monte_carlo": 2000,
    },
    "entorno": {
        "python_version": "3.11.9",
        "sistema_operativo": "Windows-10",
        "paquetes": {"pandas": "2.3.3", "scikit-learn": "1.9.0"},
    },
    "hashes_artefactos_numericos": {"resumen_alumno": "abcdef0123456789abcdef0123456789"},
}

FAKE_STUDENT_CLUSTERING = None  # se prueba tambien con un caso poblado por separado


def _build_markdown(**overrides) -> str:
    kwargs = dict(
        generated_at="2026-07-19T10:00:00+00:00",
        num_alumnos=8,
        num_sesiones=16,
        num_intentos=555,
        num_niveles=56,
        periodo_inicio="2026-06-01T00:00:00+00:00",
        periodo_fin="2026-06-30T00:00:00+00:00",
        student_clustering=FAKE_STUDENT_CLUSTERING,
        clustering_robustez_md=FAKE_CLUSTERING_ROBUSTEZ_MD,
        sensibilidad_pesos_md=FAKE_SENSIBILIDAD_PESOS_MD,
        sensibilidad_umbral_md=FAKE_SENSIBILIDAD_UMBRAL_MD,
        modelo_sesion_md=FAKE_MODELO_SESION_MD,
        fidelity_checker_md=FAKE_FIDELITY_MD,
        manifest=FAKE_MANIFEST,
        num_tests=200,
        platform_info="Windows-10",
        artifact_table=[("clustering_robustez.md", "Robustez del clustering", "clustering_robustez.md")],
    )
    kwargs.update(overrides)
    return build_technical_report_markdown(**kwargs)


def test_report_contains_all_required_sections():
    markdown = _build_markdown()
    required_headings = [
        "## 1. Descripción del conjunto de datos",
        "## 2. Clustering",
        "## 3. Robustez del clustering",
        "## 4. PCA",
        "## 5. Sensibilidad de la señal de apoyo",
        "## 6. Modelos experimentales de sesiones",
        "## 7. Evaluación del texto generado mediante Ollama",
        "## 8. Evaluación y selección del modelo local",
        "## 9. Reproducibilidad y pruebas",
        "## 10. Conclusiones técnicas",
        "## 11. Artefactos generados",
    ]
    for heading in required_headings:
        assert heading in markdown


def test_report_has_index():
    markdown = _build_markdown()
    assert "## Índice" in markdown
    assert "1. Descripción del conjunto de datos" in markdown
    assert "10. Conclusiones técnicas" in markdown


def test_report_updates_dynamic_dataset_counts():
    markdown_a = _build_markdown(num_alumnos=8, num_sesiones=16, num_intentos=555, num_niveles=56)
    markdown_b = _build_markdown(num_alumnos=25, num_sesiones=60, num_intentos=1200, num_niveles=56)
    assert "Alumnos: 8" in markdown_a
    assert "Alumnos: 25" in markdown_b
    assert "Sesiones detectadas: 16" in markdown_a
    assert "Sesiones detectadas: 60" in markdown_b
    assert "Intentos reconstruidos: 555" in markdown_a
    assert "Intentos reconstruidos: 1200" in markdown_b


def test_report_includes_pilot_and_pseudonymized_and_growth_warnings():
    markdown = _build_markdown()
    assert "piloto" in markdown.lower()
    assert "identificadores pseudonimizados de origen" in markdown
    assert "incorporen nuevas trazas" in markdown or "incorporen mas alumnos" in markdown.lower() or "nuevas trazas" in markdown


def test_report_embeds_existing_artifacts_verbatim_without_recomputation():
    markdown = _build_markdown()
    # El contenido de los artefactos ya generados se incorpora tal cual,
    # no se reformatea ni se le cambian las cifras.
    assert FAKE_CLUSTERING_ROBUSTEZ_MD.strip() in markdown
    assert FAKE_SENSIBILIDAD_PESOS_MD.strip() in markdown
    assert FAKE_SENSIBILIDAD_UMBRAL_MD.strip() in markdown
    assert FAKE_MODELO_SESION_MD.strip() in markdown
    assert FAKE_FIDELITY_MD.strip() in markdown


def test_report_pca_section_warns_against_general_performance_interpretation():
    markdown = _build_markdown()
    idx = markdown.index("## 4. PCA")
    pca_section = markdown[idx : idx + 800]
    assert "no debe leerse simplemente como" in pca_section


def test_report_reproducibility_section_includes_seed_and_versions():
    markdown = _build_markdown()
    idx = markdown.index("## 9. Reproducibilidad")
    section = markdown[idx : idx + 1200]
    assert "42" in section  # seed
    assert "pandas" in section
    assert "200" in section  # num_tests


def test_report_reproducibility_handles_missing_manifest_gracefully():
    markdown = _build_markdown(manifest=None, num_tests=None)
    assert "No hay un manifiesto de ejecución disponible" in markdown


def test_report_clustering_section_handles_missing_clustering_gracefully():
    markdown = _build_markdown(student_clustering=None)
    assert "No hay suficientes alumnos" in markdown


def test_report_final_artifact_table_lists_name_content_and_path():
    markdown = _build_markdown()
    idx = markdown.index("## 11. Artefactos generados")
    table_section = markdown[idx:]
    assert "clustering_robustez.md" in table_section
    assert "Robustez del clustering" in table_section


def test_report_does_not_include_real_names_only_pseudonymized_context():
    """No se fabrican nombres reales: el generador nunca inserta identificadores

    propios, solo reproduce el contenido ya pseudonimizado de los artefactos
    de entrada (que en este test son cadenas sinteticas sin ningun nombre).
    """
    markdown = _build_markdown()
    for forbidden in ("Nombre:", "DNI", "apellido"):
        assert forbidden not in markdown


# --- Sección 8: evaluación y selección del modelo local ---


def test_model_selection_section_reports_exact_evaluation_results():
    markdown = _build_markdown()
    idx = markdown.index("## 8. Evaluación y selección del modelo local")
    next_idx = markdown.index("## 9. Reproducibilidad")
    section = markdown[idx:next_idx]

    assert "llama3:latest" in section
    assert "qwen2.5:3b-instruct" in section
    assert "llama3:8b-instruct-q2_K" in section
    assert "1 de 10" in section
    assert "0,92 GB" in section
    assert "1,37 GB" in section


def test_model_selection_section_avoids_unverified_overclaiming_language():
    markdown = _build_markdown()
    idx = markdown.index("## 8. Evaluación y selección del modelo local")
    next_idx = markdown.index("## 9. Reproducibilidad")
    section = markdown[idx:next_idx].lower()

    forbidden_claims = (
        "10/10",
        "garantiza",
        "sistema infalible",
        "comprensión semántica total",
        "generalizable a todos los modelos",
        "generalizable a todos los equipos",
        "reemplaza el criterio docente",
    )
    for claim in forbidden_claims:
        assert claim not in section


def test_read_artifact_text_returns_placeholder_when_file_missing(tmp_path):
    missing = tmp_path / "no_existe.md"
    text = read_artifact_text(missing)
    assert "No disponible en esta ejecución" in text
    assert "no_existe.md" in text


def test_read_artifact_text_reads_existing_file(tmp_path):
    path = tmp_path / "existe.md"
    path.write_text("# Contenido con tildes: información, señal\n", encoding="utf-8")
    text = read_artifact_text(path)
    assert "información" in text
    assert "señal" in text


# --- Los tres formatos se pueden generar y abrir correctamente ---


def test_markdown_converts_to_html_without_error():
    markdown = _build_markdown()
    html = markdown_to_html(markdown, title="Informe técnico de análisis")
    assert '<meta charset="utf-8">' in html
    assert "Informe técnico de análisis" in html
    assert "Descripción del conjunto de datos" in html


def test_markdown_converts_to_pdf_without_error_and_is_extractable():
    pypdf = pytest.importorskip("pypdf")
    markdown = _build_markdown()
    pdf_bytes = markdown_to_pdf_bytes(markdown, title="Informe técnico de análisis")
    assert len(pdf_bytes) > 0
    reader = pypdf.PdfReader(BytesIO(pdf_bytes))
    assert len(reader.pages) >= 1
    text = "".join(page.extract_text() or "" for page in reader.pages)
    assert "Descripción del conjunto de datos" in text or "Descripcion del conjunto de datos" in text
