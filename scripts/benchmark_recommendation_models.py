"""Bateria de evaluacion ampliada y dinamica de modelos Ollama para la
generacion de recomendaciones docentes por candidato (reescritura controlada,
`app._generate_recommendation_for_candidate`).

Objetivo: comprobar si un modelo (p.ej. `qwen2.5:7b-instruct`,
`qwen2.5:14b-instruct`, `qwen2.5:32b-instruct`) generaliza mas alla de los
candidatos reales del dataset cargado, combinando:

- Candidatos REALES: TODOS los que produce hoy la seleccion determinista de
  produccion (`select_global_recommendation_candidates` +
  `select_individual_recommendation_candidates`, via `build_global_report`/
  `build_individual_metrics`) para el dataset cargado -el informe global mas
  el informe individual de CADA alumno presente en los datos, descubiertos
  dinamicamente desde `resumen_alumno`, nunca una lista de identificadores
  escrita a mano-.
- Candidatos SINTETICOS: generados programaticamente por
  `scripts/synthetic_recommendation_candidates.py`.

Este script NUNCA reimplementa la logica de generacion/reintento/validacion
de UN candidato: cada candidato se genera con exactamente
`app._generate_recommendation_for_candidate` (la misma funcion que usa la
aplicacion Streamlit en produccion). El bucle que recorre varios candidatos
vive en este script (no en `app._generate_recommendations_per_candidate`)
porque necesita escribir cada resultado en disco de inmediato -ver
"Persistencia incremental" mas abajo-, pero la decision de aceptar,
reintentar o hacer fallback para CADA candidato la sigue tomando
integramente esa misma funcion de produccion. Este script tampoco integra
ningun modelo en produccion: nunca escribe en `app.py` ni en
`src/xapi_report.py`, y sus cifras son solo validacion AUTOMATICA -la
revision manual humana sigue siendo obligatoria antes de sacar conclusiones
(ver `render_summary_markdown`)-.

Persistencia incremental (para no desperdiciar saldo de GPU en un servidor
remoto de pago): cada candidato terminado se escribe inmediatamente en el
`.jsonl` de resultados (con flush + fsync); una interrupcion (Ctrl+C, corte
de red, fin de saldo) nunca borra los candidatos ya escritos. `--resume`
reanuda una ejecucion con los mismos parametros sin repetir los candidatos
que ya aparecen en el `.jsonl`. El resumen (CSV/Markdown) siempre se
reconstruye leyendo el `.jsonl` (nunca desde una lista en memoria que
pudiera perderse), y puede regenerarse solo, sin llamar a Ollama, con
`--rebuild-summary`.

Resultados: se guardan en `outputs/benchmark_ollama/` (`BENCHMARK_OUTPUT_DIR`),
un directorio dedicado e ignorado por Git (ver `.gitignore`) porque estos
resultados no son parte de los informes docentes versionados del proyecto.

Seguridad: este script LEE `OLLAMA_BASE_URL`/`OLLAMA_MODEL`/credenciales del
entorno (via `get_ollama_runtime_config`) pero nunca los escribe en ningun
fichero de salida (JSONL/CSV/Markdown/config): revisar `_record_from_log` y
`build_run_config` si se modifica este fichero, para no incluir
`runtime_config.base_url` en ningun campo persistido. Si se guardan: el
nombre del modelo, `keep_alive`, la semilla, el modo y el resto de
parametros no sensibles del benchmark.

Uso (ejemplo, NO se ejecuta automaticamente):

    $env:OLLAMA_MODEL = "qwen2.5:7b-instruct"
    $env:OLLAMA_BASE_URL = "<servidor>"
    $env:OLLAMA_KEEP_ALIVE = "30m"
    python scripts/benchmark_recommendation_models.py --pilot

Ver `--help` para todas las opciones.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import statistics
import sys
import time
from collections import Counter
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import app  # noqa: E402
import scripts.synthetic_recommendation_candidates as synthetic  # noqa: E402
from scripts.synthetic_recommendation_candidates import (  # noqa: E402
    DEFAULT_SEED,
    expected_facts,
    generate_directed_battery_cases,
    generate_synthetic_candidates_with_shapes,
)
from src.config import DEFAULT_CONFIG  # noqa: E402
from src.ollama_runtime import OllamaRuntimeConfig, get_ollama_runtime_config  # noqa: E402
from src.xapi_report import (  # noqa: E402
    RecommendationCandidate,
    _render_candidate_fallback_sentence,
    find_rewrite_violations,
)

# Directorio DEDICADO para los resultados del benchmark (requisito: nunca
# mezclarlos con `outputs/`, que son los informes docentes versionados). Ver
# `.gitignore` ("outputs/benchmark_ollama/"): este directorio nunca se
# versiona, con independencia de que su ruta este dentro de `outputs/`.
BENCHMARK_OUTPUT_DIR = DEFAULT_CONFIG.output_dir / "benchmark_ollama"

# Mismo total de intentos que produccion (`app._MAX_REWRITE_ATTEMPTS`): este
# benchmark nunca concede mas reintentos de los que tendria un docente real.
_MAX_ATTEMPTS = app._MAX_REWRITE_ATTEMPTS

PILOT_SIZE = 12


# ============================================================================
# 1. Candidatos reales, con su forma clasificada dinamicamente
# ============================================================================


def classify_real_candidate_shape(candidate: RecommendationCandidate, report_origin: str) -> str:
    """Clasifica un candidato REAL en una de las 7 formas de
    `synthetic.ALL_SHAPES`, usando SOLO sus campos estructurales (alcance,
    presencia de alumno, estado, clasificacion) y que informe lo genero
    (`report_origin`: "global" o "individual") -nunca un identificador de
    alumno, nivel o bloque concreto-. Es el equivalente, para candidatos
    reales, de lo que ya sabe `generate_synthetic_candidates_with_shapes`
    para los sinteticos (que builder los genero).
    """
    if report_origin == "global":
        if candidate.alcance == "bloque":
            return synthetic.SHAPE_BLOQUE_GLOBAL
        if candidate.alcance == "nivel" and candidate.alumno is None:
            return synthetic.SHAPE_NIVEL_GLOBAL
        if candidate.alcance == "nivel" and candidate.alumno is not None:
            return synthetic.SHAPE_ALUMNO_NIVEL_GLOBAL
        if candidate.alcance == "alumno":
            return synthetic.SHAPE_ALUMNO_SOLO_GLOBAL
    elif report_origin == "individual":
        if candidate.alcance == "nivel" and candidate.estado == "intentado y no superado":
            return synthetic.SHAPE_NIVEL_INDIVIDUAL_PENDIENTE
        if candidate.alcance == "nivel" and candidate.clasificacion == "consolidación":
            return synthetic.SHAPE_NIVEL_INDIVIDUAL_CONSOLIDACION
        if candidate.alcance == "bloque":
            return synthetic.SHAPE_BLOQUE_INDIVIDUAL
    raise ValueError(
        f"forma de candidato real no reconocida (report_origin={report_origin!r}, "
        f"alcance={candidate.alcance!r}, con_alumno={candidate.alumno is not None}, "
        f"estado={candidate.estado!r}, clasificacion={candidate.clasificacion!r})"
    )


def report_group_id(candidate: RecommendationCandidate, origin: str, report_origin: str | None = None) -> str:
    """Identificador del "informe" (o conjunto de recomendaciones que
    PODRIAN mostrarse juntas a un docente), usado para acotar la
    comprobacion de "entidad de otro candidato" al contexto real en el que
    un candidato aparece en produccion -nunca al lote completo del
    benchmark-.

    Corrección (revisión manual del benchmark): un candidato real de nivel,
    perteneciente al informe individual de un alumno con solo candidatos de
    nivel, se rechazaba porque el benchmark comparaba su texto contra las
    entidades de TODOS los demas candidatos del lote completo, incluidos
    candidatos SINTETICOS de bloque que pertenecen a informes completamente
    distintos y que en produccion nunca se generan ni se envian junto a ese
    candidato -el informe individual de ese alumno solo agrupa sus propios
    candidatos de nivel-. Agrupar por "informe" en vez de por "lote
    completo" reproduce fielmente cómo produccion agrupa candidatos:

    - Candidatos REALES de un informe global: un unico grupo
      `"real:global"` (asi los agrupa `select_global_recommendation_candidates`:
      hasta 4 candidatos en una sola llamada a Ollama).
    - Candidatos REALES de un informe individual: un grupo por alumno,
      `"real:individual:<alumno>"` (asi los agrupa
      `select_individual_recommendation_candidates`: hasta 3 candidatos de
      ESE alumno).
    - Candidatos SINTETICOS: cada uno es su propio grupo aislado,
      `"synthetic:<candidate_id>"`. Este generador no produce una nocion
      real de "informe sintetico" que agrupe varios candidatos sinteticos
      (cada uno se genera independientemente, con su propio alumno/nivel/
      bloque sintetico unico): tratarlos como aislados es la opcion
      conservadora que evita falsos positivos entre candidatos sinteticos
      que nunca se mostrarian juntos, sin perder la deteccion real dentro
      de los grupos reales (ver las pruebas dedicadas en
      `tests/test_recommendation_benchmark.py`).
    """
    if origin == "real":
        if report_origin == "global":
            return "real:global"
        return f"real:individual:{candidate.alumno}"
    return f"synthetic:{candidate.candidate_id}"


def build_real_candidates(input_path: Path) -> list[tuple[RecommendationCandidate, str, str]]:
    """Todos los candidatos reales que produce hoy la seleccion de produccion
    para `input_path`, ya clasificados por forma y por grupo de informe
    (`report_group_id`): el informe global (hasta 4) mas el informe
    individual de cada alumno presente en los datos (hasta 3 cada uno).

    Los alumnos se descubren dinamicamente a partir de `resumen_alumno`
    (nunca un identificador escrito en este fichero): si el dataset cambia,
    este conjunto cambia con el, sin ningun ajuste de codigo.
    """
    df_raw = app.load_xapi_jsonl(input_path)
    global_report = app.build_global_report(df_raw, generate_pdf=False)
    tagged: list[tuple[RecommendationCandidate, str, str]] = [
        (c, classify_real_candidate_shape(c, "global"), report_group_id(c, "real", "global"))
        for c in (global_report.metrics.get("recommendation_candidates") or [])
    ]

    df = app.prepare_events(df_raw)
    attempts, df_levels = app.build_attempts(df)
    sessions = app.build_sessions(df)
    attempts_with_sessions = app.assign_attempts_to_sessions(attempts, sessions)
    session_progress = app.build_session_progress(attempts_with_sessions)
    per_level = app.build_per_level(attempts, df_levels)
    resumen_alumno = app.build_student_summary(per_level)
    student_clustering = app.build_student_clustering(resumen_alumno)

    for student_id in resumen_alumno["student_id"]:
        metrics = app.build_individual_metrics(
            student_id, resumen_alumno, per_level, attempts, df_levels, session_progress, student_clustering
        )
        tagged.extend(
            (c, classify_real_candidate_shape(c, "individual"), report_group_id(c, "real", "individual"))
            for c in (metrics.get("recommendation_candidates") or [])
        )
    return tagged


# ============================================================================
# 2. Seleccion piloto: 12 candidatos, deterministas, equilibrados
# ============================================================================


def _quantity_class(candidate: RecommendationCandidate) -> str | None:
    """Clasifica `valor_numerico` en "unidad" (=1), "dos" (=2), "mayor" (>2)
    o "decimal" (no entero). Solo para elegir una seleccion piloto variada;
    no es un criterio de validacion.
    """
    valor = candidate.valor_numerico
    if valor is None:
        return None
    if valor != int(valor):
        return "decimal"
    entero = int(valor)
    if entero == 1:
        return "unidad"
    if entero == 2:
        return "dos"
    return "mayor"


_SINGULAR_COUNT_PATTERN = re.compile(r"\b1\s+(intento|nivel)\b")
_PLURAL_COUNT_PATTERN = re.compile(r"\b(intentos|niveles)\b")


def _has_singular_count_phrase(evidencia: str) -> bool:
    """Heuristica deliberadamente limitada (no un normalizador gramatical
    general, igual que `_unit_count_facts` en `src/xapi_report.py`): solo
    detecta el patron literal "1 intento"/"1 nivel" que SI generan de forma
    consistente `_pluralize_es`/`_format_intentos_es`/`_format_niveles_es`.
    Se usa unicamente para diversificar la seleccion piloto, nunca para
    validar una recomendacion.
    """
    return bool(_SINGULAR_COUNT_PATTERN.search(evidencia or ""))


def _has_plural_count_phrase(evidencia: str) -> bool:
    return bool(_PLURAL_COUNT_PATTERN.search(evidencia or ""))


_TaggedCandidate = tuple[RecommendationCandidate, str, str, str]  # (candidato, origen, forma, report_group)


def select_pilot_candidates(
    real_candidates: list[tuple[RecommendationCandidate, str, str]],
    synthetic_candidates: list[tuple[RecommendationCandidate, str]],
    seed: int,
    size: int = PILOT_SIZE,
) -> list[_TaggedCandidate]:
    """Seleccion piloto determinista de `size` candidatos (12 por defecto).

    Garantiza, sin ningun identificador hardcodeado (solo depende de `seed`
    y de los campos estructurales de los propios candidatos):

    1. Las 7 formas reales de candidato (`synthetic.ALL_SHAPES`) aparecen al
       menos una vez, alternando la preferencia real/sintetico por forma
       (par -> real si existe, impar -> sintetico si existe) para que el
       piloto mezcle ambos origenes en vez de agotar siempre uno de ellos.
    2. Cantidades 1, 2, mayores que 2 y decimales, y evidencia en singular y
       en plural, aparecen en algun candidato del piloto (si faltan tras el
       paso 1, se completan con candidatos adicionales del resto del pool).

    Si tras cubrir 1) y 2) quedan huecos hasta `size`, se rellenan con mas
    candidatos del pool restante, en un orden barajado por `seed` (no el
    orden de aparicion), para que el piloto no dependa siempre de los
    mismos candidatos "de relleno".

    Cada candidato seleccionado lleva tambien su `report_group_id`
    (`real_candidates` ya lo trae de `build_real_candidates`; para los
    sinteticos se calcula aqui con `report_group_id`), para que el
    benchmark pueda acotar despues la comprobacion de "entidad de otro
    candidato" al grupo real, no al piloto completo.
    """
    rng = random.Random(seed)

    pool: dict[str, dict[str, list[tuple[RecommendationCandidate, str]]]] = {
        shape: {"real": [], "synthetic": []} for shape in synthetic.ALL_SHAPES
    }
    for candidate, shape, group in real_candidates:
        pool[shape]["real"].append((candidate, group))
    for candidate, shape in synthetic_candidates:
        pool[shape]["synthetic"].append((candidate, report_group_id(candidate, "synthetic")))

    selected: list[_TaggedCandidate] = []
    selected_ids: set[str] = set()

    def _add(candidate: RecommendationCandidate, origin: str, shape: str, group: str) -> bool:
        if candidate.candidate_id in selected_ids:
            return False
        selected.append((candidate, origin, shape, group))
        selected_ids.add(candidate.candidate_id)
        return True

    # 1) Un representante por forma, alternando el origen preferido.
    for shape_index, shape in enumerate(synthetic.ALL_SHAPES):
        preferred = "real" if shape_index % 2 == 0 else "synthetic"
        fallback = "synthetic" if preferred == "real" else "real"
        origin = preferred if pool[shape][preferred] else fallback
        opciones = pool[shape][origin]
        if not opciones:
            raise ValueError(f"no hay candidatos (reales ni sinteticos) para la forma {shape!r}")
        elegido, grupo = rng.choice(sorted(opciones, key=lambda item: item[0].candidate_id))
        _add(elegido, origin, shape, grupo)

    # 2) Completar cantidades y singular/plural que aun falten.
    resto: list[_TaggedCandidate] = [
        (candidate, origin, shape, group)
        for shape, por_origen in pool.items()
        for origin, candidatos in por_origen.items()
        for candidate, group in candidatos
        if candidate.candidate_id not in selected_ids
    ]
    rng.shuffle(resto)

    required_quantities = {"unidad", "dos", "mayor", "decimal"}
    while len(selected) < size and resto:
        cantidades_cubiertas = {_quantity_class(c) for c, _o, _s, _g in selected} - {None}
        faltan_cantidades = required_quantities - cantidades_cubiertas
        falta_singular = not any(_has_singular_count_phrase(c.evidencia_principal or "") for c, _o, _s, _g in selected)
        falta_plural = not any(_has_plural_count_phrase(c.evidencia_principal or "") for c, _o, _s, _g in selected)

        indice_elegido = None
        if faltan_cantidades or falta_singular or falta_plural:
            for i, (c, _o, _s, _g) in enumerate(resto):
                cumple = (
                    _quantity_class(c) in faltan_cantidades
                    or (falta_singular and _has_singular_count_phrase(c.evidencia_principal or ""))
                    or (falta_plural and _has_plural_count_phrase(c.evidencia_principal or ""))
                )
                if cumple:
                    indice_elegido = i
                    break
        if indice_elegido is None:
            indice_elegido = 0  # relleno determinista: `resto` ya esta barajado por `seed`.
        candidate, origin, shape, group = resto.pop(indice_elegido)
        _add(candidate, origin, shape, group)

    if len(selected) < size:
        raise ValueError(
            f"no hay suficientes candidatos reales+sinteticos para completar el piloto de {size} "
            f"(solo se encontraron {len(selected)})"
        )
    return selected


# ============================================================================
# 3. Generacion INCREMENTAL, persistida candidato a candidato
# ============================================================================


def load_records_from_jsonl(path: Path) -> list[dict[str, Any]]:
    """Lee los registros de un `.jsonl` de benchmark ya escrito. Es la unica
    fuente de verdad para `--resume` (que candidatos ya estan hechos) y para
    reconstruir el resumen (`--rebuild-summary`): nunca se confia en una
    lista en memoria que pudiera haberse perdido en una interrupcion.
    """
    if not path.exists():
        return []
    records = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _attempt_categories(
    log: dict, candidate: RecommendationCandidate, other_entities: set[str] | None
) -> dict[int, list[dict[str, str]]]:
    """Desglosa por categoria (`motivo`) las infracciones de cada intento.

    Vuelve a llamar a `find_rewrite_violations` -la funcion real de
    produccion, sin copiar sus reglas- sobre el texto YA registrado en el
    log para cada intento; con el mismo texto, candidato y borrador de
    entrada, esta llamada es determinista y reproduce exactamente las mismas
    infracciones que ya decidieron el resultado, solo que con su categoria
    (`motivo`) conservada para el resumen. No repite ni cambia la decision
    de aceptar/rechazar, que ya tomo `app._generate_recommendation_for_candidate`.
    """
    draft = _render_candidate_fallback_sentence(candidate)
    por_intento: dict[int, list[dict[str, str]]] = {}
    for intento_num in range(1, _MAX_ATTEMPTS + 1):
        texto = log.get(f"intento_{intento_num}_texto")
        infracciones_guardadas = log.get(f"intento_{intento_num}_infracciones") or []
        if texto is None:
            # JSON invalido o intento no alcanzado: no hay texto que revalidar,
            # se conserva el motivo textual ya registrado por produccion.
            por_intento[intento_num] = [
                {"motivo": "formato_json_invalido", "detalle": detalle} for detalle in infracciones_guardadas
            ]
            continue
        por_intento[intento_num] = find_rewrite_violations(texto, candidate, draft, other_entities=other_entities)
    return por_intento


def _record_from_log(
    candidate: RecommendationCandidate,
    origin: str,
    shape: str,
    report_group: str,
    model: str,
    texto_final: str,
    log: dict,
    other_entities: set[str] | None,
) -> dict[str, Any]:
    procedencia = log.get("procedencia")
    accepted_attempt = None
    if procedencia and procedencia.startswith("ollama_intento_"):
        accepted_attempt = int(procedencia.rsplit("_", 1)[-1])
    fallback_used = procedencia == "fallback"

    categorias = _attempt_categories(log, candidate, other_entities)
    intentos = [
        {
            "attempt": intento_num,
            "texto": log.get(f"intento_{intento_num}_texto"),
            "violaciones": categorias.get(intento_num, []),
        }
        for intento_num in range(1, _MAX_ATTEMPTS + 1)
    ]

    return {
        "candidate_id": candidate.candidate_id,
        "origin": origin,
        "shape": shape,
        "report_group": report_group,
        "alcance": candidate.alcance,
        "tiene_alumno": candidate.alumno is not None,
        "modelo": model,
        "procedencia": procedencia,
        "accepted_attempt": accepted_attempt,
        "fallback_used": fallback_used,
        "motivo_fallback": log.get("motivo_fallback"),
        "tiempo_segundos": log.get("tiempo"),
        "texto_final": texto_final,
        "intentos": intentos,
        "expected_facts": expected_facts(candidate),
    }


def iter_benchmark_records(
    candidates: list[RecommendationCandidate],
    origins: list[str],
    shapes: list[str],
    report_groups: list[str],
    model: str,
    timeout: tuple[int, int],
    runtime_config: OllamaRuntimeConfig,
    jsonl_path: Path,
    already_done_ids: frozenset[str] = frozenset(),
) -> Iterator[dict[str, Any]]:
    """Genera una recomendacion por candidato, EN ORDEN, escribiendo cada
    registro en `jsonl_path` INMEDIATAMENTE despues de calcularlo (modo
    append, con flush + fsync tras cada linea): una interrupcion a mitad de
    la ejecucion (Ctrl+C, corte de red, fin de saldo de GPU) nunca borra los
    resultados ya escritos.

    Candidatos cuyo `candidate_id` ya este en `already_done_ids` se omiten
    sin llamar a Ollama (soporte de `--resume`).

    `other_entities` (la comprobacion de "entidad de otro candidato") se
    acota al GRUPO de informe de cada candidato (`report_groups`, ver
    `report_group_id`), no al lote completo: dos candidatos con distinto
    `report_group` nunca se comparan entre si, igual que en produccion, que
    nunca envia a Ollama en la misma llamada candidatos de informes
    distintos. Se calcula sobre la lista COMPLETA de `candidates` de cada
    grupo (no solo los pendientes), para que reanudar una ejecucion no
    cambie ese criterio de validacion respecto a la ejecucion original.

    Cada candidato se genera con exactamente `app._generate_recommendation_for_candidate`
    (la funcion de produccion real): este generador NUNCA decide por su
    cuenta si aceptar, reintentar o hacer fallback.
    """
    if not (len(candidates) == len(origins) == len(shapes) == len(report_groups)):
        raise ValueError("candidates, origins, shapes y report_groups deben tener la misma longitud")

    entities_by_group: dict[str, set[str]] = {}
    for candidate, group in zip(candidates, report_groups):
        clave = candidate.identificador_tecnico or candidate.entidad
        entities_by_group.setdefault(group, set()).add(clave)

    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as fh:
        for candidate, origin, shape, group in zip(candidates, origins, shapes, report_groups):
            if candidate.candidate_id in already_done_ids:
                continue
            clave = candidate.identificador_tecnico or candidate.entidad
            other_entities = entities_by_group[group] - {clave}
            texto, log = app._generate_recommendation_for_candidate(
                candidate, model=model, timeout=timeout, runtime_config=runtime_config, other_entities=other_entities
            )
            record = _record_from_log(candidate, origin, shape, group, model, texto, log, other_entities)
            fh.write(json.dumps(record, ensure_ascii=False))
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
            yield record


def run_benchmark(
    candidates: list[RecommendationCandidate],
    origins: list[str],
    shapes: list[str],
    report_groups: list[str],
    model: str,
    timeout: tuple[int, int],
    runtime_config: OllamaRuntimeConfig,
    jsonl_path: Path,
    already_done_ids: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Conveniencia sincrona sobre `iter_benchmark_records`: agota el
    generador y devuelve la lista completa de registros nuevos (ya escritos
    de forma incremental en `jsonl_path` mientras se generaban).
    """
    return list(
        iter_benchmark_records(
            candidates, origins, shapes, report_groups, model, timeout, runtime_config, jsonl_path, already_done_ids
        )
    )


# ============================================================================
# 4. Configuracion de la ejecucion (nunca URL/credenciales)
# ============================================================================


def run_slug(model: str, mode: str, seed: int, synthetic_count: int) -> str:
    """Nombre de fichero determinista para una combinacion de parametros: la
    MISMA combinacion (modelo/modo/seed/synthetic-count) produce siempre el
    mismo `.jsonl`, lo que permite que `--resume` y `--rebuild-summary`
    localicen el fichero correcto sin necesidad de pasar una ruta explicita.
    """
    model_part = "".join(ch if ch.isalnum() else "-" for ch in model).strip("-") or "modelo"
    return f"{model_part}_{mode}_seed{seed}_syn{synthetic_count}"


def build_run_config(
    model: str,
    mode: str,
    seed: int,
    synthetic_count: int,
    pilot_size: int | None,
    limit: int | None,
    timeout_connect: int,
    timeout_read: int,
    keep_alive: int | str,
    total_candidates: int,
    real_count: int,
    synthetic_pool_count: int,
) -> dict[str, Any]:
    """Configuracion NO sensible de la ejecucion, para guardar junto a los
    resultados. Nunca incluye `runtime_config.base_url`, `OLLAMA_BASE_URL`,
    ni ninguna otra variable de entorno cruda: solo los parametros del
    benchmark en si (modelo, semilla, modo, keep_alive, tamanos, timeouts).
    """
    return {
        "modelo": model,
        "modo": mode,
        "semilla": seed,
        "synthetic_count_solicitado": synthetic_count,
        "pilot_size": pilot_size,
        "limit": limit,
        "timeout_connect_s": timeout_connect,
        "timeout_read_s": timeout_read,
        "keep_alive": str(keep_alive),
        "total_candidatos": total_candidates,
        "candidatos_reales": real_count,
        "candidatos_sinteticos_en_pool": synthetic_pool_count,
        "iniciado": datetime.now(timezone.utc).isoformat(),
    }


# ============================================================================
# 5. Resumen: validacion automatica vs revision manual, errores criticos
# ============================================================================

# Categorias de `find_rewrite_violations`/`find_individual_recommendation_violations`
# que representan un error CRITICO para la decision docente (cifra, entidad,
# tipo bloque/nivel, alumno o finalidad incorrectos), agrupadas por tipo para
# que el resumen las destaque de forma explicita en vez de mezclarlas en la
# lista general de infracciones por categoria.
_CRITICAL_VIOLATION_GROUPS: dict[str, str] = {
    "cifra_ajena_al_candidato": "cifra",
    "cifra_omitida_del_borrador": "cifra",
    "cantidad_unitaria_no_explicita": "cifra",
    "identificador_no_literal": "entidad",
    "falta_entidad_obligatoria": "entidad",
    "entidad_de_otro_candidato": "entidad",
    "bloque_llamado_nivel": "tipo_bloque_nivel",
    "nivel_llamado_bloque": "tipo_bloque_nivel",
    "nivel_bloque_incorrecto": "tipo_bloque_nivel",
    "alumno_no_literal": "alumno",
    "finalidad_no_observable": "finalidad",
    "finalidad_duplicada": "finalidad",
}
_CRITICAL_GROUP_ORDER = ("cifra", "entidad", "tipo_bloque_nivel", "alumno", "finalidad")


def _pct(count: int, total: int) -> float:
    return round(100.0 * count / total, 2) if total else 0.0


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Estadisticas agregadas: validez al primer intento, tras reintentos,
    aceptacion final por Ollama, fallback, infracciones por categoria
    (incluidos los errores criticos agrupados) y latencia.

    Estas cifras son SOLO validacion automatica. Un candidato en fallback
    NUNCA cuenta como "valido"/"aceptado por Ollama" en ninguna de estas
    cifras: solo `procedencia.startswith("ollama_intento_")` cuenta como
    aceptacion real del modelo. Que un candidato este "aceptado por Ollama"
    aqui NO significa que ya pueda usarse para decidir entre modelos: sigue
    haciendo falta revision manual humana (ver `render_summary_markdown`).
    """
    total = len(records)
    valid_first = sum(1 for r in records if r["accepted_attempt"] == 1)
    valid_retry = sum(1 for r in records if r["accepted_attempt"] in (2, 3))
    valid_final = sum(1 for r in records if r["accepted_attempt"] is not None)
    fallback = sum(1 for r in records if r["fallback_used"])
    assert valid_final + fallback == total, "todo candidato debe terminar en Ollama o en fallback, nunca ambos"

    categorias: Counter[str] = Counter()
    errores_criticos: Counter[str] = Counter()
    for record in records:
        for intento in record["intentos"]:
            for violacion in intento["violaciones"]:
                motivo = violacion["motivo"]
                categorias[motivo] += 1
                grupo_critico = _CRITICAL_VIOLATION_GROUPS.get(motivo)
                if grupo_critico:
                    errores_criticos[grupo_critico] += 1

    tiempos = [r["tiempo_segundos"] for r in records if r["tiempo_segundos"] is not None]

    return {
        "total": total,
        "pct_valido_primer_intento": _pct(valid_first, total),
        "pct_valido_tras_reintento": _pct(valid_retry, total),
        "pct_aceptado_por_ollama": _pct(valid_final, total),
        "fallback_count": fallback,
        "pct_fallback": _pct(fallback, total),
        "infracciones_por_categoria": dict(categorias.most_common()),
        "errores_criticos_por_tipo": {grupo: errores_criticos.get(grupo, 0) for grupo in _CRITICAL_GROUP_ORDER},
        "tiempo_medio_s": round(statistics.mean(tiempos), 2) if tiempos else None,
        "tiempo_mediano_s": round(statistics.median(tiempos), 2) if tiempos else None,
        "tiempo_maximo_s": round(max(tiempos), 2) if tiempos else None,
    }


_CRITICAL_GROUP_LABELS = {
    "cifra": "Cifra (inventada, omitida o cantidad unitaria implicita)",
    "entidad": "Entidad (identificador no literal, ajeno o entidad de otro candidato)",
    "tipo_bloque_nivel": "Tipo bloque/nivel (confundidos o atribuidos a otro bloque)",
    "alumno": "Alumno (no mencionado literalmente)",
    "finalidad": "Finalidad (no observable o duplicada)",
}


def render_summary_markdown(records: list[dict[str, Any]], model: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    overall = summarize(records)
    reales = summarize([r for r in records if r["origin"] == "real"])
    sinteticos = summarize([r for r in records if r["origin"] == "synthetic"])

    def _bloque(titulo: str, stats: dict[str, Any]) -> list[str]:
        lines = [f"## {titulo}", ""]
        if stats["total"] == 0:
            return lines + ["Sin candidatos en este grupo.", ""]
        lines += [
            f"- Candidatos evaluados: {stats['total']}",
            f"- Validos al primer intento: {stats['pct_valido_primer_intento']} %",
            f"- Validos tras reintento (intento 2 o 3): {stats['pct_valido_tras_reintento']} %",
            f"- Aceptados finalmente por Ollama (cualquier intento, solo validacion AUTOMATICA): {stats['pct_aceptado_por_ollama']} %",
            f"- Fallback (no aceptados por Ollama en ningun intento): {stats['fallback_count']} ({stats['pct_fallback']} %)",
            f"- Tiempo por candidato (s): media {stats['tiempo_medio_s']}, mediana {stats['tiempo_mediano_s']}, maximo {stats['tiempo_maximo_s']}",
            "",
            "Errores CRITICOS (todos los intentos, incluidos los rechazados):",
            "",
        ]
        for grupo in _CRITICAL_GROUP_ORDER:
            n = stats["errores_criticos_por_tipo"].get(grupo, 0)
            marca = " <-- revisar" if n > 0 else ""
            lines.append(f"  - {_CRITICAL_GROUP_LABELS[grupo]}: {n}{marca}")
        lines += ["", "Resto de infracciones por categoria:", ""]
        resto = {
            motivo: n
            for motivo, n in stats["infracciones_por_categoria"].items()
            if motivo not in _CRITICAL_VIOLATION_GROUPS
        }
        if resto:
            for motivo, n in resto.items():
                lines.append(f"  - {motivo}: {n}")
        else:
            lines.append("  - (ninguna)")
        lines.append("")
        return lines

    lines = [
        f"# Benchmark de recomendaciones por candidato: {model}",
        "",
        f"Generado: {stamp}",
        "",
        "## Aviso obligatorio: validacion automatica vs. revision manual",
        "",
        "Todas las cifras de este informe describen SOLO la validacion AUTOMATICA "
        "(`find_rewrite_violations`, la misma funcion que usa produccion). Que un "
        "candidato figure como \"aceptado por Ollama\" significa que ha superado esa "
        "validacion automatica, **no que ya pueda usarse para decidir entre modelos**: "
        "cada texto aceptado requiere revision manual humana antes de sacar ninguna "
        "conclusion, exactamente igual que en el resto de este proyecto. Un candidato "
        "en fallback NUNCA se cuenta como respuesta valida del modelo. Este script no "
        "modifica `app.py` ni `src/xapi_report.py`: ningun modelo se integra "
        "automaticamente en produccion como resultado de este benchmark.",
        "",
        *_bloque("Conjunto completo (reales + sinteticos)", overall),
        *_bloque("Solo candidatos reales", reales),
        *_bloque("Solo candidatos sinteticos", sinteticos),
    ]
    return "\n".join(lines)


def write_summary_artifacts(
    records: list[dict[str, Any]], model: str, run_dir: Path, slug: str
) -> dict[str, Path]:
    """Escribe SOLO el resumen (`_resumen.csv`/`_resumen.md`), a partir de
    `records` -tipicamente cargados con `load_records_from_jsonl`, nunca de
    una lista en memoria que pudiera haberse perdido en una interrupcion-.
    No escribe el `.jsonl`: ese lo escribe `iter_benchmark_records` de forma
    incremental durante la propia ejecucion.
    """
    run_dir.mkdir(parents=True, exist_ok=True)

    csv_path = run_dir / f"benchmark_{slug}_resumen.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "candidate_id", "origin", "shape", "report_group", "alcance", "tiene_alumno", "procedencia",
                "accepted_attempt", "fallback_used", "motivo_fallback", "tiempo_segundos",
                "num_infracciones_intento_1", "num_infracciones_intento_2", "num_infracciones_intento_3",
            ]
        )
        for record in records:
            infracciones_por_intento = {item["attempt"]: len(item["violaciones"]) for item in record["intentos"]}
            writer.writerow(
                [
                    record["candidate_id"], record["origin"], record.get("shape"), record.get("report_group"),
                    record["alcance"],
                    record["tiene_alumno"], record["procedencia"], record["accepted_attempt"],
                    record["fallback_used"], record["motivo_fallback"], record["tiempo_segundos"],
                    infracciones_por_intento.get(1, 0), infracciones_por_intento.get(2, 0),
                    infracciones_por_intento.get(3, 0),
                ]
            )

    md_path = run_dir / f"benchmark_{slug}_resumen.md"
    md_path.write_text(render_summary_markdown(records, model), encoding="utf-8")

    return {"csv": csv_path, "md": md_path}


# ============================================================================
# 6. CLI
# ============================================================================


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model", default=None,
        help="Modelo Ollama a evaluar. Por defecto, el resuelto por OLLAMA_MODEL (get_ollama_runtime_config).",
    )
    parser.add_argument("--input", default=str(DEFAULT_CONFIG.input_path), help="Ruta al archivo de trazas xAPI.")
    parser.add_argument(
        "--run-dir", default=str(BENCHMARK_OUTPUT_DIR),
        help="Carpeta dedicada para los resultados del benchmark (ignorada por git; ver .gitignore).",
    )
    parser.add_argument("--synthetic-count", type=int, default=40, help="Tamano del pool sintetico (--pilot elige 12 de dentro de este pool + los reales).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Semilla del generador sintetico y de la seleccion piloto.")
    parser.add_argument("--limit", type=int, default=None, help="Limita el numero total de candidatos evaluados (ignorado con --pilot).")
    parser.add_argument(
        "--only", choices=("all", "real", "synthetic", "directed"), default="all",
        help=(
            "Subconjunto a evaluar (ignorado con --pilot, que siempre usa reales+sinteticos). "
            "'directed' ejecuta la bateria dirigida offline (ver generate_directed_battery_cases): "
            "alumno_solo, bloque_individual, nivel individual, nivel-vs-bloque en informes distintos "
            "y en el mismo informe, singular/plural, y nombres parecidos."
        ),
    )
    parser.add_argument("--pilot", action="store_true", help="Usa la seleccion piloto determinista de --pilot-size candidatos en vez del lote completo.")
    parser.add_argument("--pilot-size", type=int, default=PILOT_SIZE, help="Tamano de la seleccion piloto (solo con --pilot).")
    parser.add_argument("--timeout-connect", type=int, default=10, help="Timeout de conexion (segundos) por llamada a Ollama.")
    parser.add_argument("--timeout-read", type=int, default=400, help="Timeout de lectura (segundos) por llamada a Ollama.")
    parser.add_argument(
        "--resume", action="store_true",
        help="Reanuda una ejecucion anterior con los MISMOS parametros (mismo modelo/modo/seed/synthetic-count), sin repetir candidatos ya presentes en el .jsonl.",
    )
    parser.add_argument(
        "--rebuild-summary", action="store_true",
        help="No llama a Ollama: solo relee el .jsonl existente (mismos parametros que la ejecucion original) y regenera el resumen CSV/Markdown.",
    )
    return parser


def _mode_for(args: argparse.Namespace) -> str:
    return "pilot" if args.pilot else args.only


def main(argv: list[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    runtime_config = get_ollama_runtime_config()
    model = args.model or runtime_config.model
    mode = _mode_for(args)
    run_dir = Path(args.run_dir)

    slug = run_slug(model, mode, args.seed, args.synthetic_count)
    jsonl_path = run_dir / f"benchmark_{slug}.jsonl"
    config_path = run_dir / f"benchmark_{slug}_config.json"

    if args.rebuild_summary:
        records = load_records_from_jsonl(jsonl_path)
        if not records:
            print(f"No hay registros en {jsonl_path} (nada que reconstruir).")
            return 1
        paths = write_summary_artifacts(records, model=model, run_dir=run_dir, slug=slug)
        print(f"Resumen reconstruido a partir de {len(records)} registros de {jsonl_path}:")
        for label, path in paths.items():
            print(f"  Guardado ({label}): {path}")
        return 0

    already_exists = jsonl_path.exists()
    if already_exists and not args.resume:
        print(
            f"Ya existe una ejecucion con estos parametros en {jsonl_path}.\n"
            "Usa --resume para continuarla sin repetir candidatos ya generados, "
            "o borra/renombra el fichero manualmente si quieres reiniciar desde cero."
        )
        return 1
    if args.resume and not already_exists:
        print(f"--resume indicado, pero no existe ninguna ejecucion previa en {jsonl_path}.")
        return 1

    already_done = load_records_from_jsonl(jsonl_path) if args.resume else []
    already_done_ids = frozenset(r["candidate_id"] for r in already_done)

    real_tagged: list[tuple[RecommendationCandidate, str, str]] = []
    synthetic_tagged: list[tuple[RecommendationCandidate, str]] = []

    if args.only == "directed":
        # Bateria dirigida offline: casos fijos construidos a mano (ver
        # `generate_directed_battery_cases`), con su propio `report_group`
        # explicito por caso. Incompatible con --pilot (que mezcla reales y
        # sinteticos del dataset) y con --limit (la bateria es fija).
        directed_cases = generate_directed_battery_cases()
        candidates = [c for c, _label, _group in directed_cases]
        origins = ["directed"] * len(directed_cases)
        shapes = [label for _c, label, _group in directed_cases]
        report_groups = [group for _c, _label, group in directed_cases]
    else:
        need_real = args.pilot or args.only in ("all", "real")
        need_synthetic = args.pilot or args.only in ("all", "synthetic")
        real_tagged = build_real_candidates(Path(args.input)) if need_real else []
        synthetic_tagged = (
            generate_synthetic_candidates_with_shapes(args.synthetic_count, seed=args.seed) if need_synthetic else []
        )

        if args.pilot:
            selection = select_pilot_candidates(real_tagged, synthetic_tagged, seed=args.seed, size=args.pilot_size)
            candidates = [c for c, _o, _s, _g in selection]
            origins = [o for _c, o, _s, _g in selection]
            shapes = [s for _c, _o, s, _g in selection]
            report_groups = [g for _c, _o, _s, g in selection]
        else:
            candidates = [c for c, _s, _g in real_tagged] + [c for c, _s in synthetic_tagged]
            origins = ["real"] * len(real_tagged) + ["synthetic"] * len(synthetic_tagged)
            shapes = [s for _c, s, _g in real_tagged] + [s for _c, s in synthetic_tagged]
            report_groups = [g for _c, _s, g in real_tagged] + [
                report_group_id(c, "synthetic") for c, _s in synthetic_tagged
            ]
            if args.limit is not None:
                candidates, origins, shapes, report_groups = (
                    candidates[: args.limit], origins[: args.limit], shapes[: args.limit], report_groups[: args.limit],
                )

    pendientes = [c for c in candidates if c.candidate_id not in already_done_ids]
    print(f"Modelo: {model}  |  Modo: {mode}  |  keep_alive: {runtime_config.keep_alive}")
    print(
        f"Candidatos totales: {len(candidates)} (reales: {origins.count('real')}, "
        f"sinteticos: {origins.count('synthetic')}, dirigidos: {origins.count('directed')})"
    )
    if args.resume:
        print(f"Ya completados (se omiten): {len(already_done_ids)}  |  Pendientes: {len(pendientes)}")

    if not already_exists:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config = build_run_config(
            model=model, mode=mode, seed=args.seed, synthetic_count=args.synthetic_count,
            pilot_size=args.pilot_size if args.pilot else None, limit=args.limit,
            timeout_connect=args.timeout_connect, timeout_read=args.timeout_read,
            keep_alive=runtime_config.keep_alive, total_candidates=len(candidates),
            real_count=origins.count("real"), synthetic_pool_count=len(synthetic_tagged),
        )
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    t0 = time.time()
    completados = len(already_done_ids)
    try:
        for record in iter_benchmark_records(
            candidates, origins, shapes, report_groups, model=model,
            timeout=(args.timeout_connect, args.timeout_read), runtime_config=runtime_config,
            jsonl_path=jsonl_path, already_done_ids=already_done_ids,
        ):
            completados += 1
            print(f"  [{completados}/{len(candidates)}] {record['candidate_id']} -> {record['procedencia']}")
    except (KeyboardInterrupt, Exception):
        print(
            f"\nInterrumpido tras {completados}/{len(candidates)} candidatos. "
            f"Los resultados ya generados estan a salvo en {jsonl_path}.\n"
            f"Para continuar sin repetirlos: vuelve a lanzar el mismo comando con --resume."
        )
        raise
    print(f"Tiempo total: {round(time.time() - t0, 1)} s")

    all_records = load_records_from_jsonl(jsonl_path)
    paths = write_summary_artifacts(all_records, model=model, run_dir=run_dir, slug=slug)
    print(f"Guardado (jsonl): {jsonl_path}")
    print(f"Guardado (config): {config_path}")
    for label, path in paths.items():
        print(f"Guardado ({label}): {path}")

    overall = summarize(all_records)
    print()
    print(f"Aceptados por Ollama (validacion AUTOMATICA, revision manual sigue siendo obligatoria): {overall['pct_aceptado_por_ollama']} %  |  Fallback: {overall['pct_fallback']} %")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
