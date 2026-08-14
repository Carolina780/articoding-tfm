"""Conjunto de prueba SINTETICO (escrito a mano, no proviene de datos reales
ni de evaluacion humana) para medir precision/recall/F1 del detector
heuristico de fidelidad numerica `check_llm_report_fidelity`
(src/xapi_report.py). Sirve solo para auditar el propio detector, no como
validacion externa de los informes generados por el LLM.

Cada fixture declara `numeros_inventados`: los valores que, si el detector
funcionase perfectamente, deberian aparecer en `numeros_no_verificados`.
Algunos fixtures estan pensados para documentar limitaciones conocidas del
detector (ver el campo `limitacion_esperada`), no para que el detector las
supere.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.xapi_report import _extract_numeric_tokens, check_llm_report_fidelity  # noqa: E402

# Metricas SINTETICAS de referencia (no son datos reales de alumnado).
METRICS: dict[str, Any] = {
    "num_alumnos": 8,
    "niveles_unicos": 45,
    "pct_superados_medio": 62.5,
    "pct_a_la_primera_medio": 40.2,
    "intentos_por_nivel_mediana": 1.8,
    "media_estrellas": 2.3,
    "pct_3_estrellas": 35.0,
}

FIXTURES: list[dict[str, Any]] = [
    {
        "nombre": "texto_correcto",
        "texto": (
            "El grupo tiene 8 alumnos y ha trabajado 45 niveles distintos. "
            "El progreso medio es del 62.5% de niveles superados, con un 40.2% "
            "resuelto a la primera. La mediana de intentos por nivel es 1.8 y "
            "la media de estrellas es 2.3."
        ),
        "numeros_inventados": [],
        "limitacion_esperada": False,
    },
    {
        "nombre": "cifra_claramente_inventada",
        "texto": (
            "El progreso medio es del 62.5% de niveles superados. Ademas, el "
            "137% de los alumnos ha mejorado su rendimiento este mes."
        ),
        "numeros_inventados": [137.0],
        "limitacion_esperada": False,
    },
    {
        "nombre": "cifra_contradictoria",
        "texto": "El progreso medio del grupo es del 91% de niveles superados.",
        "numeros_inventados": [91.0],
        "limitacion_esperada": False,
    },
    {
        "nombre": "cifra_con_coma_decimal",
        "texto": "El progreso medio es del 62,5% de niveles superados.",
        "numeros_inventados": [],
        "limitacion_esperada": False,
    },
    {
        "nombre": "cifra_dentro_de_tolerancia_por_redondeo",
        "texto": "El progreso medio ronda el 62.3% de niveles superados.",
        "numeros_inventados": [],
        "limitacion_esperada": False,
    },
    {
        "nombre": "omision_sin_cifras_invalidas",
        "texto": "El grupo ha trabajado varios niveles con distintos resultados.",
        "numeros_inventados": [],
        "limitacion_esperada": True,
        "nota_limitacion": (
            "El texto omite las cifras del original (pierde informacion) pero "
            "no contiene ninguna cifra incorrecta. El detector solo contrasta "
            "numeros presentes en el texto: no puede detectar que falten datos "
            "que deberian estar."
        ),
    },
    {
        "nombre": "contradiccion_cualitativa_sin_cifras",
        "texto": "Todo el alumnado ha suspendido este bloque y deberia repetir curso.",
        "numeros_inventados": [],
        "limitacion_esperada": True,
        "nota_limitacion": (
            "Afirmacion falsa (la media real es 62.5% de niveles superados) "
            "pero sin ninguna cifra: el detector solo analiza numeros, no "
            "puede evaluar afirmaciones puramente cualitativas."
        ),
    },
    {
        "nombre": "cifra_pequena_inventada_no_detectada",
        "texto": "Solo 2 alumnos han superado algun nivel este mes.",
        "numeros_inventados": [2.0],
        "limitacion_esperada": True,
        "nota_limitacion": (
            "Cifra falsa (el dato real es 8 alumnos), pero es un numero <=3 "
            "sin signo de porcentaje: el extractor la ignora a proposito para "
            "no confundir viñetas o enumeraciones con datos, y por eso el "
            "detector no la puede marcar como no verificada."
        ),
    },
    {
        "nombre": "cifra_inventada_que_coincide_con_otra_metrica_real",
        "texto": (
            "El grupo esta formado por 8 alumnos, de los cuales 8 han "
            "suspendido todos los niveles."
        ),
        "numeros_inventados": [8.0],
        "limitacion_esperada": True,
        "nota_limitacion": (
            "El segundo '8' es una afirmacion inventada (no hay ningun dato "
            "de alumnos suspendidos en las metricas), pero coincide "
            "numericamente con num_alumnos=8, que si es real. El detector "
            "solo compara numeros sueltos, no el contexto en el que "
            "aparecen, asi que no puede distinguir este caso."
        ),
    },
]


def evaluate_fixtures(
    fixtures: list[dict[str, Any]] = FIXTURES, metrics: dict[str, Any] = METRICS
) -> dict[str, Any]:
    """Evalua check_llm_report_fidelity numero a numero sobre el conjunto de fixtures.

    Para cada fixture se compara el conjunto de numeros detectados en el texto
    (`_extract_numeric_tokens`) contra los numeros que el propio fixture marca
    como inventados. Un numero inventado que ni siquiera se detecta cuenta
    como falso negativo (el detector no tuvo ocasion de marcarlo). La clase
    positiva es "numero inventado / no deberia darse por bueno".
    """
    detalle: list[dict[str, Any]] = []
    tp = fp = fn = tn = 0

    for fixture in fixtures:
        texto = fixture["texto"]
        invented = set(fixture["numeros_inventados"])
        detected = set(_extract_numeric_tokens(texto))
        resultado = check_llm_report_fidelity(texto, metrics)
        flagged = set(resultado["numeros_no_verificados"])

        universo = detected | invented
        for numero in sorted(universo):
            es_inventado = numero in invented
            fue_marcado = numero in flagged and numero in detected
            if es_inventado and fue_marcado:
                resultado_caso = "TP"
                tp += 1
            elif es_inventado and not fue_marcado:
                resultado_caso = "FN"
                fn += 1
            elif not es_inventado and fue_marcado:
                resultado_caso = "FP"
                fp += 1
            else:
                resultado_caso = "TN"
                tn += 1
            detalle.append(
                {
                    "fixture": fixture["nombre"],
                    "numero": numero,
                    "detectado_por_extractor": numero in detected,
                    "es_inventado_segun_fixture": es_inventado,
                    "marcado_no_verificado": fue_marcado,
                    "resultado": resultado_caso,
                    "limitacion_esperada": fixture.get("limitacion_esperada", False),
                }
            )

    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and (precision + recall) > 0
        else None
    )

    return {
        "detalle": detalle,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": round(precision, 3) if precision is not None else None,
        "recall": round(recall, 3) if recall is not None else None,
        "f1": round(f1, 3) if f1 is not None else None,
        "falsos_negativos": [d for d in detalle if d["resultado"] == "FN"],
        "falsos_positivos": [d for d in detalle if d["resultado"] == "FP"],
    }
