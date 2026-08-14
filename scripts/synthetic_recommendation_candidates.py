"""Generador PROGRAMATICO de candidatos de recomendacion SINTETICOS.

Objetivo: ampliar la bateria de evaluacion de modelos Ollama
(`scripts/benchmark_recommendation_models.py`) mas alla de los candidatos
reales del dataset cargado, sin depender de una lista escrita a mano ni de
ningun identificador real (alumno, nivel o bloque de un dataset concreto).

Cada `RecommendationCandidate` sintetico se construye combinando, de forma
determinista (semilla fija) y programatica: alcance (bloque/nivel/alumno,
con o sin alumno asociado), bloque (siempre uno de los nombres canonicos
reales de `src.xapi_report._CANONICAL_BLOCKS`, nunca inventado), cantidad
(1, 2 o valores mayores, enteros y decimales), singular/plural de la
evidencia, e identificadores sinteticos claramente distinguibles de
cualquier pseudonimo real (prefijo "Syn").

Reutiliza directamente las funciones de produccion que ya dan forma al
texto de evidencia (`_format_intentos_es`, `_format_es_decimal`,
`_pluralize_es`, `qualitative_support_reasons`, `_candidate_allowed_numbers`)
en vez de reescribir sus reglas: este modulo combina esos bloques, no
reimplementa la logica de seleccion de candidatos de produccion
(`select_global_recommendation_candidates`/`select_individual_recommendation_candidates`).

Las 7 "formas" de candidato cubiertas son exactamente las que produce hoy la
seleccion de produccion (confirmado por inspeccion directa de
`select_global_recommendation_candidates`/`select_individual_recommendation_candidates`
en `src/xapi_report.py`):

1. bloque de grupo (repeticion y/o calidad)                    -> alcance="bloque", alumno=None
2. nivel dificil de grupo                                      -> alcance="nivel",  alumno=None
3. alumno+nivel pendiente compuesto de grupo ("alumno:" prefix) -> alcance="nivel",  alumno=<id>
4. alumno solo de grupo (motivos cualitativos, sin nivel)       -> alcance="alumno", alumno=<id>
5. nivel pendiente individual                                   -> alcance="nivel",  alumno=<id>
6. nivel de consolidacion individual (superado tras varios intentos) -> alcance="nivel", alumno=<id>
7. bloque de calidad inferior individual                        -> alcance="bloque", alumno=<id>

El valor de `alcance="grupo"` que menciona el docstring de
`RecommendationCandidate` NUNCA se genera aqui porque una inspeccion
completa de las dos funciones de seleccion confirma que la produccion
tampoco lo genera nunca (solo "bloque", "nivel" y "alumno" aparecen
realmente asignados).
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.xapi_report import (  # noqa: E402
    RecommendationCandidate,
    _CANONICAL_BLOCKS,
    _candidate_allowed_numbers,
    _format_es_decimal,
    _format_intentos_es,
    _pluralize_es,
    qualitative_support_reasons,
)

# Semilla fija arbitraria (no proviene de ningun dato real): solo garantiza
# que dos ejecuciones sin `--seed` explicito generen el mismo lote sintetico,
# para que los resultados del benchmark sean comparables entre modelos.
DEFAULT_SEED = 20260728

# Cantidades deliberadamente variadas: 1 (caso critico de cantidad unitaria,
# ver `_unit_count_facts` en `src/xapi_report.py`), 2, y varias mayores,
# ademas de valores decimales (medianas no enteras).
_INTEGER_QUANTITIES = (1, 1, 2, 2, 3, 5, 8, 13, 20)
_DECIMAL_QUANTITIES = (1.5, 2.25, 2.67, 4.5, 6.2)
_STAR_QUALITIES = (0.8, 1.4, 1.5, 2.0, 2.4, 2.9)


def _synthetic_student_id(index: int) -> str:
    return f"SynAlu{index:03d}"


def _synthetic_level_name(index: int) -> str:
    """Identificador sintetico de nivel: deliberadamente NO incluye el nombre
    del bloque. Un candidato de nivel ya asocia su bloque mediante el propio
    campo `RecommendationCandidate.bloque`; incrustar el nombre del bloque en
    el identificador de texto provocaba falsos positivos en la comprobacion
    de produccion que rechaza mencionar la entidad de OTRO candidato (un
    nivel "SynNivelXXX_Variables" contiene literalmente "Variables", que es
    tambien la entidad de cualquier candidato de bloque "Variables" del
    mismo lote sintetico) -algo que nunca ocurre con los nombres de nivel
    reales del dataset, que nunca incrustan el nombre completo de su bloque.
    """
    return f"SynNivel{index:03d}"


class _Cycler:
    """Recorre una secuencia en bucle, con desplazamiento por indice.

    Se usa solo para el bloque (para garantizar que los `_CANONICAL_BLOCKS`
    se recorren todos, en orden, con independencia de la semilla). Las
    cantidades (enteras, decimales, estrellas) se sortean con `rng.choice`
    en cada `_build_*`, para que la semilla (`seed`) tenga un efecto real y
    observable sobre el lote generado.
    """

    def __init__(self, values: tuple):
        self._values = values

    def pick(self, index: int):
        return self._values[index % len(self._values)]


_blocks = _Cycler(_CANONICAL_BLOCKS)


def _build_bloque_global(index: int, uid: int, rng: random.Random) -> RecommendationCandidate:
    block = _blocks.pick(index)
    incluir_calidad = index % 3 != 0
    mediana = rng.choice(_INTEGER_QUANTITIES) if index % 2 == 0 else rng.choice(_DECIMAL_QUANTITIES)
    estrellas = rng.choice(_STAR_QUALITIES)

    partes = [f"mediana de {_format_intentos_es(mediana)} por nivel"]
    if incluir_calidad:
        partes.append(f"calidad media de {_format_es_decimal(estrellas)} sobre 3 estrellas")
    evidencia = "; ".join(partes)

    usa_repeticion = index % 2 == 0
    referencia_intentos = rng.choice(_DECIMAL_QUANTITIES)
    referencia_estrellas = rng.choice(_STAR_QUALITIES)
    motivos = (["repetición de intentos por encima de la referencia del grupo"] if usa_repeticion else []) + (
        ["calidad relativa por debajo de la referencia del grupo"] if incluir_calidad and not usa_repeticion else []
    )
    if not motivos:
        motivos = ["repetición de intentos por encima de la referencia del grupo"]

    return RecommendationCandidate(
        candidate_id=f"synthetic:bloque:{uid:03d}:{block}",
        alcance="bloque",
        entidad=block,
        identificador_tecnico=None,
        estado=None,
        evidencia_principal=evidencia,
        referencia_comparacion=(
            f"mediana del grupo: {_format_intentos_es(referencia_intentos)}"
            if usa_repeticion
            else f"calidad media del grupo: {_format_es_decimal(referencia_estrellas)} sobre 3 estrellas"
        ),
        motivo_seleccion="; ".join(motivos),
        clasificacion="revisión prioritaria",
        acciones_permitidas=(
            "seleccionar uno de los niveles de este bloque con más repetición de intentos y realizar una resolución guiada en clase",
            "detenerse después de cada paso para que los alumnos expliquen la decisión tomada",
        ),
        finalidad_observable="observar en qué paso concreto aparecen las dudas del grupo en este bloque",
        inferencias_prohibidas=(
            "atribuir esta cifra a otro bloque o presentarla como una cifra del grupo entero",
            "afirmar una causa concreta de la repetición o de la calidad",
        ),
        valor_numerico=float(mediana),
        bloque=block,
        alumno=None,
    )


def _build_nivel_global(index: int, uid: int, rng: random.Random) -> RecommendationCandidate:
    block = _blocks.pick(index)
    nivel = _synthetic_level_name(uid)
    mediana = rng.choice(_INTEGER_QUANTITIES) if index % 2 == 0 else rng.choice(_DECIMAL_QUANTITIES)
    referencia = rng.choice(_DECIMAL_QUANTITIES)
    tasa_exito_alta = index % 2 == 0

    return RecommendationCandidate(
        candidate_id=f"synthetic:nivel:{uid:03d}:{nivel}",
        alcance="nivel",
        entidad=nivel,
        identificador_tecnico=nivel,
        estado=(
            "superado por la mayoría de quienes lo intentaron"
            if tasa_exito_alta
            else "con tasa de éxito parcial entre quienes lo intentaron"
        ),
        evidencia_principal=f"mediana de {_format_intentos_es(mediana)} entre los alumnos que lo intentaron",
        referencia_comparacion=f"mediana del grupo: {_format_intentos_es(referencia)}",
        motivo_seleccion="nivel con repetición de intentos por encima de la referencia del grupo",
        clasificacion="revisión prioritaria",
        acciones_permitidas=(
            "resolver el nivel en clase paso a paso",
            "comparar dos soluciones reales para identificar en qué se diferencian",
        ),
        finalidad_observable="comprobar si el grupo reduce el número de intentos en niveles similares posteriores",
        inferencias_prohibidas=(
            "afirmar que los alumnos no lo superan",
            "atribuir este nivel a un bloque distinto de su bloque canónico",
        ),
        valor_numerico=float(mediana),
        bloque=block,
        alumno=None,
    )


def _build_alumno_nivel_pendiente_global(index: int, uid: int, rng: random.Random) -> RecommendationCandidate:
    block = _blocks.pick(index)
    nivel = _synthetic_level_name(uid)
    alumno = _synthetic_student_id(uid)
    intentos = rng.choice(_INTEGER_QUANTITIES)
    niveles_pendientes_alumno = 1 if index % 2 == 0 else rng.choice(_INTEGER_QUANTITIES)
    motivo = (
        "único nivel intentado que permanece sin superar"
        if niveles_pendientes_alumno <= 1
        else f"nivel con más intentos entre los {niveles_pendientes_alumno} niveles intentados que aún no ha superado"
    )

    return RecommendationCandidate(
        candidate_id=f"synthetic:alumno:{uid:03d}:{alumno}:{nivel}",
        alcance="nivel",
        entidad=nivel,
        identificador_tecnico=nivel,
        estado="intentado y no superado",
        evidencia_principal=_pluralize_es(int(intentos), "intento registrado", "intentos registrados"),
        referencia_comparacion=None,
        motivo_seleccion=motivo,
        clasificacion="revisión prioritaria",
        acciones_permitidas=("revisar el intento registrado y pedir al alumno que explique el procedimiento seguido",),
        finalidad_observable="comprobar hasta qué paso puede avanzar sin ayuda",
        inferencias_prohibidas=(
            "afirmar que se conoce la causa por la que no lo ha superado",
            "extender la intervención a todo el bloque",
        ),
        valor_numerico=float(intentos),
        bloque=block,
        alumno=alumno,
    )


def _build_alumno_solo_global(index: int, uid: int, rng: random.Random) -> RecommendationCandidate:
    alumno = _synthetic_student_id(uid)
    # Combinacion variada de motivos, incluido el caso sin ningun indicador
    # destacado (rama de reserva de `qualitative_support_reasons`).
    row = {
        "bajo_progreso": index % 4 == 0,
        "muchos_intentos": index % 4 == 1,
        "baja_fluidez": index % 4 == 2,
        "niveles_pendientes": rng.choice(_INTEGER_QUANTITIES) if index % 4 == 3 else 0,
    }
    evidencia = "; ".join(qualitative_support_reasons(row))

    return RecommendationCandidate(
        candidate_id=f"synthetic:alumno_solo:{uid:03d}:{alumno}",
        alcance="alumno",
        entidad=alumno,
        identificador_tecnico=None,
        estado=None,
        evidencia_principal=evidencia,
        referencia_comparacion=None,
        motivo_seleccion="alumno priorizado según el criterio operativo de la señal de apoyo",
        clasificacion="revisión prioritaria",
        acciones_permitidas=(
            "revisar oralmente con el alumno un nivel reciente",
            "contrastar su estrategia con los datos disponibles",
        ),
        finalidad_observable="detectar en qué paso necesita apoyo",
        inferencias_prohibidas=(
            "aplicar esta conclusión al grupo o a otro alumno",
            "afirmar una causa concreta de sus resultados",
        ),
        valor_numerico=None,
        bloque=None,
        alumno=alumno,
    )


def _build_nivel_individual_pendiente(index: int, uid: int, rng: random.Random) -> RecommendationCandidate:
    block = _blocks.pick(index)
    nivel = _synthetic_level_name(uid)
    alumno = _synthetic_student_id(uid)
    intentos = rng.choice(_INTEGER_QUANTITIES)

    return RecommendationCandidate(
        candidate_id=f"synthetic:nivel_ind_pendiente:{uid:03d}:{nivel}",
        alcance="nivel",
        entidad=nivel,
        identificador_tecnico=nivel,
        estado="intentado y no superado",
        evidencia_principal=_pluralize_es(int(intentos), "intento registrado", "intentos registrados"),
        referencia_comparacion=None,
        motivo_seleccion=f"nivel intentado por {alumno} que todavía no ha superado",
        clasificacion="revisión prioritaria",
        acciones_permitidas=(
            "pedir al alumno que explique el procedimiento seguido",
            "revisar el intento registrado",
            "ofrecer una pista después de localizar el punto de bloqueo",
        ),
        finalidad_observable="observar hasta qué paso puede avanzar sin ayuda",
        inferencias_prohibidas=(
            "afirmar que se conoce la causa por la que no lo ha superado",
            "extender la intervención a todo el bloque",
            f"afirmar que {alumno} no ha superado ningún nivel",
        ),
        valor_numerico=float(intentos),
        bloque=block,
        alumno=alumno,
    )


def _build_nivel_individual_consolidacion(index: int, uid: int, rng: random.Random) -> RecommendationCandidate:
    block = _blocks.pick(index)
    nivel = _synthetic_level_name(uid)
    alumno = _synthetic_student_id(uid)
    intentos = rng.choice(_INTEGER_QUANTITIES) if index % 2 == 0 else rng.choice(_DECIMAL_QUANTITIES)

    return RecommendationCandidate(
        candidate_id=f"synthetic:nivel_ind_consolidacion:{uid:03d}:{nivel}",
        alcance="nivel",
        entidad=nivel,
        identificador_tecnico=nivel,
        estado="superado",
        evidencia_principal=f"{_format_intentos_es(intentos)} hasta superarlo",
        referencia_comparacion=None,
        motivo_seleccion=f"nivel superado por {alumno} tras varios intentos: motivo de consolidación",
        clasificacion="consolidación",
        acciones_permitidas=(
            "comparar el primer intento con la solución final",
            "pedir que explique las modificaciones realizadas",
            "plantear una actividad breve del mismo bloque",
        ),
        finalidad_observable="comprobar qué cambio permitió alcanzar la solución",
        inferencias_prohibidas=(
            "presentarlo como pendiente",
            f"afirmar que {alumno} tiene una repetición general alta sin compararla con la referencia del grupo",
        ),
        valor_numerico=float(intentos),
        bloque=block,
        alumno=alumno,
    )


def _build_bloque_individual(index: int, uid: int, rng: random.Random) -> RecommendationCandidate:
    block = _blocks.pick(index)
    alumno = _synthetic_student_id(uid)
    estrellas = rng.choice(_STAR_QUALITIES)
    referencia_estrellas = rng.choice(_STAR_QUALITIES)

    return RecommendationCandidate(
        candidate_id=f"synthetic:bloque_ind:{uid:03d}:{alumno}:{block}",
        alcance="bloque",
        entidad=block,
        identificador_tecnico=None,
        estado=None,
        evidencia_principal=f"calidad media de {_format_es_decimal(estrellas)} sobre 3 estrellas en este bloque",
        referencia_comparacion=f"calidad media de {alumno}: {_format_es_decimal(referencia_estrellas)} sobre 3 estrellas",
        motivo_seleccion="bloque con calidad relativa por debajo de la propia referencia de este alumno",
        clasificacion="seguimiento",
        acciones_permitidas=(
            "revisar con el alumno una solución de este bloque",
            "pedir que identifique una mejora concreta en su código",
        ),
        finalidad_observable="comprobar si aplica la mejora identificada en un nivel posterior del mismo bloque",
        inferencias_prohibidas=(
            "extender la revisión a otro bloque",
            "presentarlo como una cifra del grupo entero",
        ),
        valor_numerico=float(estrellas),
        bloque=block,
        alumno=alumno,
    )


# Vocabulario compartido de las 7 formas reales de candidato (usado tambien
# por `scripts/benchmark_recommendation_models.py` para clasificar
# candidatos REALES con la misma nomenclatura, via `classify_real_candidate_shape`
# en ese modulo). Los nombres describen la FORMA estructural del candidato,
# nunca un dato de un dataset concreto.
SHAPE_BLOQUE_GLOBAL = "bloque_global"
SHAPE_NIVEL_GLOBAL = "nivel_global"
SHAPE_ALUMNO_NIVEL_GLOBAL = "alumno_nivel_pendiente_global"
SHAPE_ALUMNO_SOLO_GLOBAL = "alumno_solo_global"
SHAPE_NIVEL_INDIVIDUAL_PENDIENTE = "nivel_individual_pendiente"
SHAPE_NIVEL_INDIVIDUAL_CONSOLIDACION = "nivel_individual_consolidacion"
SHAPE_BLOQUE_INDIVIDUAL = "bloque_individual"

# Orden estable: cada "forma" real de candidato de produccion aporta una
# fraccion similar del lote sintetico total. `_SHAPE_BUILDERS[i]` produce
# siempre candidatos de la forma `ALL_SHAPES[i]` (mismo orden, alineado a
# proposito).
_SHAPE_BUILDERS = (
    _build_bloque_global,
    _build_nivel_global,
    _build_alumno_nivel_pendiente_global,
    _build_alumno_solo_global,
    _build_nivel_individual_pendiente,
    _build_nivel_individual_consolidacion,
    _build_bloque_individual,
)

ALL_SHAPES = (
    SHAPE_BLOQUE_GLOBAL,
    SHAPE_NIVEL_GLOBAL,
    SHAPE_ALUMNO_NIVEL_GLOBAL,
    SHAPE_ALUMNO_SOLO_GLOBAL,
    SHAPE_NIVEL_INDIVIDUAL_PENDIENTE,
    SHAPE_NIVEL_INDIVIDUAL_CONSOLIDACION,
    SHAPE_BLOQUE_INDIVIDUAL,
)

assert len(_SHAPE_BUILDERS) == len(ALL_SHAPES), "cada builder debe tener exactamente una forma asociada"


def generate_synthetic_candidates_with_shapes(
    count: int = 40, seed: int = DEFAULT_SEED
) -> list[tuple[RecommendationCandidate, str]]:
    """Igual que `generate_synthetic_candidates`, pero devuelve tambien, junto
    a cada candidato, la forma (`ALL_SHAPES`) que lo genero -metadato interno
    de este generador (que builder se uso), no un dato inferido del
    candidato-. Usado por la seleccion del piloto determinista
    (`scripts/benchmark_recommendation_models.py::select_pilot_candidates`)
    para garantizar cobertura de las 7 formas sin adivinarlas por regex.

    Determinista: la misma `seed` produce siempre el mismo lote, para que
    los resultados del benchmark sean comparables entre ejecuciones y entre
    modelos. Ningun identificador de alumno, nivel o bloque de un dataset
    real aparece en el codigo de este modulo.

    Cada candidato del lote recibe un `uid` GLOBALMENTE unico (no reiniciado
    por forma) para sus identificadores sinteticos de alumno/nivel: si dos
    formas distintas reutilizaran el mismo identificador (p.ej. "SynAlu000"
    en la forma "bloque individual" y en la forma "alumno solo"), la
    comprobacion de produccion que rechaza mencionar la entidad de OTRO
    candidato (`other_entities` en `find_individual_recommendation_violations`)
    generaria falsos positivos al agrupar muchos candidatos sinteticos en un
    mismo benchmark -algo que nunca ocurre en produccion porque cada informe
    real solo agrupa como mucho 3-4 candidatos de un unico alumno o del
    grupo-.
    """
    if count < len(_SHAPE_BUILDERS):
        raise ValueError(f"count debe ser al menos {len(_SHAPE_BUILDERS)} (una por forma de candidato)")

    rng = random.Random(seed)
    candidates: list[tuple[RecommendationCandidate, str]] = []
    shape_index = 0
    per_shape_counter: dict[int, int] = {}
    while len(candidates) < count:
        builder_key = shape_index % len(_SHAPE_BUILDERS)
        builder = _SHAPE_BUILDERS[builder_key]
        local_index = per_shape_counter.get(builder_key, 0)
        per_shape_counter[builder_key] = local_index + 1
        candidates.append((builder(local_index, shape_index, rng), ALL_SHAPES[builder_key]))
        shape_index += 1

    candidate_ids = [c.candidate_id for c, _shape in candidates]
    assert len(candidate_ids) == len(set(candidate_ids)), "candidate_id sintetico duplicado"
    # Los identificadores de NIVEL sintetico son unicos por construccion (usan
    # `uid`, global). Los nombres de BLOQUE no lo son -son una taxonomia fija
    # de 7 nombres canonicos, igual que en produccion, donde varios alumnos
    # distintos comparten legitimamente el mismo bloque-, asi que no se exige
    # unicidad global para ellos.
    niveles = [c.identificador_tecnico for c, _shape in candidates if c.alcance == "nivel"]
    assert len(niveles) == len(set(niveles)), "identificador de nivel sintetico duplicado entre formas distintas"
    return candidates


def generate_synthetic_candidates(
    count: int = 40, seed: int = DEFAULT_SEED
) -> list[RecommendationCandidate]:
    """Igual que `generate_synthetic_candidates_with_shapes`, sin las
    etiquetas de forma (para el uso general del benchmark, que no siempre
    las necesita)."""
    return [candidate for candidate, _shape in generate_synthetic_candidates_with_shapes(count, seed)]


def expected_facts(candidate: RecommendationCandidate) -> dict:
    """Hechos estructurados que debe respetar cualquier recomendacion generada
    para `candidate`, sean reales o sinteticos: entidad exacta, identificador
    exacto (sensible a mayusculas/minusculas), cifras permitidas, tipo de
    entidad (bloque/nivel/alumno), evidencia, accion y finalidad observable.

    Reutiliza `_candidate_allowed_numbers` (la misma funcion que usa el
    validador de produccion) para las cifras esperadas, en vez de volver a
    extraerlas con una regla propia.
    """
    return {
        "candidate_id": candidate.candidate_id,
        "alcance": candidate.alcance,
        "entidad": candidate.entidad,
        "identificador_tecnico": candidate.identificador_tecnico,
        "alumno": candidate.alumno,
        "bloque": candidate.bloque,
        "estado": candidate.estado,
        "clasificacion": candidate.clasificacion,
        "evidencia_principal": candidate.evidencia_principal,
        "referencia_comparacion": candidate.referencia_comparacion,
        "acciones_permitidas": list(candidate.acciones_permitidas),
        "finalidad_observable": candidate.finalidad_observable,
        "inferencias_prohibidas": list(candidate.inferencias_prohibidas),
        "cifras_esperadas": sorted(_candidate_allowed_numbers(candidate)),
    }


def generate_directed_battery_cases() -> list[tuple[RecommendationCandidate, str, str]]:
    """Bateria dirigida OFFLINE (no llama a Ollama): casos construidos a mano
    para ejercitar exactamente los hallazgos de la revision manual del
    benchmark (prompt de `alcance == "alumno"`, accion compuesta de
    "bloque_individual", acotado por informe de "entidad de otro
    candidato"), con identificadores SINTETICOS dinamicos -nunca los
    identificadores de alumno, nivel o candidato reales hallados en esa
    revision-.

    Devuelve tripletas `(candidato, etiqueta_de_caso, report_group)`:
    `report_group` esta asignado EXPLICITAMENTE por caso (no se deriva de
    `report_group_id`), porque el proposito de varias categorias es
    precisamente controlar cuando dos candidatos comparten grupo de informe
    y cuando no -algo que esta bateria necesita fijar a mano, no inferir-.

    Categorias cubiertas:
    - "alumno_solo": candidato de alcance "alumno" (sin nivel ni bloque).
    - "bloque_individual": accion compuesta (identificar Y aplicar/revisar).
    - "nivel_individual_pendiente" / "nivel_individual_consolidacion".
    - "nivel_vs_bloque_informes_distintos": un nivel cuyo identificador
      empieza como el nombre de su propio bloque (misma FORMA que el
      hallazgo real de la revision manual) y un candidato de ese bloque en
      OTRO informe -no deben colisionar-.
    - "nivel_vs_bloque_mismo_informe": la misma pareja, pero en el MISMO
      informe -aqui SI debe seguir detectandose la mencion cruzada real-.
    - "singular" / "plural": mismo tipo de candidato con cantidad 1 vs >1.
    - "nombres_parecidos": un alumno y un bloque del MISMO informe (una
      combinacion real: un informe global puede incluir a la vez un
      candidato de bloque y un candidato "alumno_solo") cuyos nombres
      comparten una subcadena a proposito, para documentar que el acotado
      por informe no cubre colisiones por subcadena DENTRO del mismo grupo
      (limitacion conocida, no corregida en esta ronda: ver el test
      dedicado en `tests/test_entity_type_fixes.py`).
    """
    cases: list[tuple[RecommendationCandidate, str, str]] = []
    # Bloques canonicos reales (taxonomia de produccion, nunca inventada):
    # se usan dos para variar, no porque el caso dependa de cuales sean.
    bloque_a, bloque_b = _CANONICAL_BLOCKS[1], _CANONICAL_BLOCKS[4]

    # 1) alumno_solo
    cases.append((
        RecommendationCandidate(
            candidate_id="directed:alumno_solo:01", alcance="alumno", entidad="DirAlu01",
            identificador_tecnico=None, estado=None,
            evidencia_principal="progreso por debajo de la referencia del grupo", referencia_comparacion=None,
            motivo_seleccion="alumno priorizado según el criterio operativo de la señal de apoyo",
            clasificacion="revisión prioritaria",
            acciones_permitidas=(
                "revisar oralmente con el alumno un nivel reciente",
                "contrastar su estrategia con los datos disponibles",
            ),
            finalidad_observable="detectar en qué paso necesita apoyo",
            inferencias_prohibidas=("aplicar esta conclusión al grupo o a otro alumno", "afirmar una causa concreta de sus resultados"),
            valor_numerico=None, bloque=None, alumno="DirAlu01",
        ),
        "alumno_solo", "directed:informe:alumno_solo_01",
    ))

    # 2) bloque_individual (accion compuesta: identificar Y aplicar/revisar)
    cases.append((
        RecommendationCandidate(
            candidate_id="directed:bloque_individual:01", alcance="bloque", entidad=bloque_a,
            identificador_tecnico=None, estado=None,
            evidencia_principal="calidad media de 1,2 sobre 3 estrellas en este bloque",
            referencia_comparacion="calidad media de DirAlu02: 1,8 sobre 3 estrellas",
            motivo_seleccion="bloque con calidad relativa por debajo de la propia referencia de este alumno",
            clasificacion="seguimiento",
            acciones_permitidas=(
                "revisar con el alumno una solución de este bloque",
                "pedir que identifique una mejora concreta en su código",
            ),
            finalidad_observable="comprobar si aplica la mejora identificada en un nivel posterior del mismo bloque",
            inferencias_prohibidas=("extender la revisión a otro bloque", "presentarlo como una cifra del grupo entero"),
            valor_numerico=1.2, bloque=bloque_a, alumno="DirAlu02",
        ),
        "bloque_individual", "directed:informe:bloque_individual_01",
    ))

    # 3) nivel individual: pendiente y consolidacion
    cases.append((
        RecommendationCandidate(
            candidate_id="directed:nivel_ind_pendiente:01", alcance="nivel", entidad="DirNivel01",
            identificador_tecnico="DirNivel01", estado="intentado y no superado",
            evidencia_principal="2 intentos registrados", referencia_comparacion=None,
            motivo_seleccion="nivel intentado por DirAlu03 que todavía no ha superado", clasificacion="revisión prioritaria",
            acciones_permitidas=(
                "pedir al alumno que explique el procedimiento seguido",
                "revisar el intento registrado",
                "ofrecer una pista después de localizar el punto de bloqueo",
            ),
            finalidad_observable="observar hasta qué paso puede avanzar sin ayuda",
            inferencias_prohibidas=("afirmar que se conoce la causa por la que no lo ha superado",),
            valor_numerico=2.0, bloque=bloque_b, alumno="DirAlu03",
        ),
        "nivel_individual_pendiente", "directed:informe:nivel_ind_pendiente_01",
    ))
    cases.append((
        RecommendationCandidate(
            candidate_id="directed:nivel_ind_consolidacion:01", alcance="nivel", entidad="DirNivel02",
            identificador_tecnico="DirNivel02", estado="superado",
            evidencia_principal="5 intentos hasta superarlo", referencia_comparacion=None,
            motivo_seleccion="nivel superado por DirAlu04 tras varios intentos: motivo de consolidación",
            clasificacion="consolidación",
            acciones_permitidas=(
                "comparar el primer intento con la solución final",
                "pedir que explique las modificaciones realizadas",
                "plantear una actividad breve del mismo bloque",
            ),
            finalidad_observable="comprobar qué cambio permitió alcanzar la solución",
            inferencias_prohibidas=("presentarlo como pendiente",),
            valor_numerico=5.0, bloque=bloque_b, alumno="DirAlu04",
        ),
        "nivel_individual_consolidacion", "directed:informe:nivel_ind_consolidacion_01",
    ))

    # 4) nivel con prefijo tipo-bloque vs bloque del mismo nombre: en
    # informes distintos (no debe colisionar) y en el mismo informe (SI
    # debe seguir detectandose). El identificador reproduce la FORMA del
    # hallazgo real (nivel prefijado por el nombre de su propio bloque en
    # minusculas), nunca un identificador real concreto.
    nivel_tipo_bloque = f"{bloque_a.lower()}_directed_10"
    nivel_base = RecommendationCandidate(
        candidate_id="directed:nivel_vs_bloque:nivel", alcance="nivel", entidad=nivel_tipo_bloque,
        identificador_tecnico=nivel_tipo_bloque, estado="superado",
        evidencia_principal="4 intentos hasta superarlo", referencia_comparacion=None,
        motivo_seleccion="nivel superado por DirAlu05 tras varios intentos: motivo de consolidación",
        clasificacion="consolidación",
        acciones_permitidas=(
            "comparar el primer intento con la solución final",
            "pedir que explique las modificaciones realizadas",
            "plantear una actividad breve del mismo bloque",
        ),
        finalidad_observable="comprobar qué cambio permitió alcanzar la solución",
        inferencias_prohibidas=("presentarlo como pendiente",),
        valor_numerico=4.0, bloque=bloque_a, alumno="DirAlu05",
    )
    bloque_base = RecommendationCandidate(
        candidate_id="directed:nivel_vs_bloque:bloque", alcance="bloque", entidad=bloque_a,
        identificador_tecnico=None, estado=None,
        evidencia_principal="mediana de 2 intentos por nivel", referencia_comparacion=None,
        motivo_seleccion="repetición de intentos por encima de la referencia del grupo",
        clasificacion="revisión prioritaria",
        acciones_permitidas=(
            "seleccionar uno de los niveles de este bloque con más repetición de intentos y realizar una resolución guiada en clase",
        ),
        finalidad_observable="observar en qué paso concreto aparecen las dudas del grupo en este bloque",
        inferencias_prohibidas=(), valor_numerico=2.0, bloque=bloque_a, alumno=None,
    )
    cases.append((
        nivel_base._replace(candidate_id="directed:nivel_vs_bloque:nivel:informes_distintos"),
        "nivel_vs_bloque_informes_distintos", "directed:informe:A_nivel",
    ))
    cases.append((
        bloque_base._replace(candidate_id="directed:nivel_vs_bloque:bloque:informes_distintos"),
        "nivel_vs_bloque_informes_distintos", "directed:informe:B_bloque",
    ))
    cases.append((
        nivel_base._replace(candidate_id="directed:nivel_vs_bloque:nivel:mismo_informe"),
        "nivel_vs_bloque_mismo_informe", "directed:informe:C_mismo",
    ))
    cases.append((
        bloque_base._replace(candidate_id="directed:nivel_vs_bloque:bloque:mismo_informe"),
        "nivel_vs_bloque_mismo_informe", "directed:informe:C_mismo",
    ))

    # 5) singular vs plural (misma forma, cantidad 1 vs >1)
    cases.append((
        RecommendationCandidate(
            candidate_id="directed:singular:01", alcance="nivel", entidad="DirNivel03",
            identificador_tecnico="DirNivel03", estado="intentado y no superado",
            evidencia_principal="1 intento registrado", referencia_comparacion=None,
            motivo_seleccion="nivel intentado por DirAlu06 que todavía no ha superado", clasificacion="revisión prioritaria",
            acciones_permitidas=(
                "pedir al alumno que explique el procedimiento seguido",
                "revisar el intento registrado",
                "ofrecer una pista después de localizar el punto de bloqueo",
            ),
            finalidad_observable="observar hasta qué paso puede avanzar sin ayuda",
            inferencias_prohibidas=(), valor_numerico=1.0, bloque=bloque_b, alumno="DirAlu06",
        ),
        "singular", "directed:informe:singular_01",
    ))
    cases.append((
        RecommendationCandidate(
            candidate_id="directed:plural:01", alcance="nivel", entidad="DirNivel04",
            identificador_tecnico="DirNivel04", estado="intentado y no superado",
            evidencia_principal="7 intentos registrados", referencia_comparacion=None,
            motivo_seleccion="nivel intentado por DirAlu07 que todavía no ha superado", clasificacion="revisión prioritaria",
            acciones_permitidas=(
                "pedir al alumno que explique el procedimiento seguido",
                "revisar el intento registrado",
                "ofrecer una pista después de localizar el punto de bloqueo",
            ),
            finalidad_observable="observar hasta qué paso puede avanzar sin ayuda",
            inferencias_prohibidas=(), valor_numerico=7.0, bloque=bloque_b, alumno="DirAlu07",
        ),
        "plural", "directed:informe:plural_01",
    ))

    # 6) nombres parecidos: alumno y bloque del MISMO informe (combinacion
    # real: un informe global puede incluir a la vez un candidato de bloque
    # y un candidato "alumno_solo") cuyos nombres comparten una subcadena a
    # proposito.
    alumno_parecido = f"Dir{bloque_b}01"
    cases.append((
        RecommendationCandidate(
            candidate_id="directed:nombres_parecidos:alumno", alcance="alumno", entidad=alumno_parecido,
            identificador_tecnico=None, estado=None,
            evidencia_principal="más intentos por nivel de lo habitual", referencia_comparacion=None,
            motivo_seleccion="alumno priorizado según el criterio operativo de la señal de apoyo",
            clasificacion="revisión prioritaria",
            acciones_permitidas=(
                "revisar oralmente con el alumno un nivel reciente",
                "contrastar su estrategia con los datos disponibles",
            ),
            finalidad_observable="detectar en qué paso necesita apoyo",
            inferencias_prohibidas=(), valor_numerico=None, bloque=None, alumno=alumno_parecido,
        ),
        "nombres_parecidos", "directed:informe:nombres_parecidos_01",
    ))
    cases.append((
        RecommendationCandidate(
            candidate_id="directed:nombres_parecidos:bloque", alcance="bloque", entidad=bloque_b,
            identificador_tecnico=None, estado=None,
            evidencia_principal="mediana de 3 intentos por nivel", referencia_comparacion=None,
            motivo_seleccion="repetición de intentos por encima de la referencia del grupo",
            clasificacion="revisión prioritaria",
            acciones_permitidas=(
                "seleccionar uno de los niveles de este bloque con más repetición de intentos y realizar una resolución guiada en clase",
            ),
            finalidad_observable="observar en qué paso concreto aparecen las dudas del grupo en este bloque",
            inferencias_prohibidas=(), valor_numerico=3.0, bloque=bloque_b, alumno=None,
        ),
        "nombres_parecidos", "directed:informe:nombres_parecidos_01",
    ))

    candidate_ids = [c.candidate_id for c, _label, _group in cases]
    assert len(candidate_ids) == len(set(candidate_ids)), "candidate_id duplicado en la bateria dirigida"
    return cases


if __name__ == "__main__":
    lote = generate_synthetic_candidates()
    print(f"Candidatos sinteticos generados: {len(lote)}")
    por_alcance: dict[str, int] = {}
    for c in lote:
        clave = f"{c.alcance}{'+alumno' if c.alumno else ''}"
        por_alcance[clave] = por_alcance.get(clave, 0) + 1
    for clave, n in sorted(por_alcance.items()):
        print(f"  {clave}: {n}")
