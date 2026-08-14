"""Comparación estructural entre soluciones de intentos consecutivos.

Fase 3 del rediseño hacia preguntas docentes (auditoría previa, preguntas
3-4: "¿cómo cambia la solución del alumno entre intentos?" / "¿qué cambio
precede a la superación del nivel?"). Este módulo compara el XML de
Blockly de dos intentos (mismo alumno, mismo nivel, consecutivos) y
produce una descripción estructurada de lo que cambió: bloques añadidos o
eliminados, campos, variables, literales y forma del árbol. No evalúa si
un cambio es pedagógicamente correcto, no lo compara con el solucionario,
no mide similitud entre alumnos y no interpreta intención, comprensión ni
causalidad — solo describe hechos observables sobre la estructura.

Vocabulario permitido y prohibido (instrucción explícita de esta fase):
nunca se usan expresiones como "cambio decisivo", "el cambio que permitió
resolver el nivel", "comprendió el concepto" o "corrigió su error". Las
funciones de este módulo solo describen QUÉ cambió y CUÁNDO (p. ej. "el
intento exitoso incorporó un bloque de tipo controls_whileUntil"), nunca
POR QUÉ ni si eso fue lo que causó el resultado.

Reutilización
--------------
Reutiliza `src/blockly_parser.py` (parseo, hashes, `summarize_solution`)
y `src/solution_reconstruction.py` (`reconstruct_attempt_solutions`) tal
cual, sin reimplementar el parser ni el pareo intento↔solución. Ninguno
de los dos módulos se modifica.

Alineamiento estructural sin usar IDs de Blockly
--------------------------------------------------
Los IDs de bloque no son estables entre intentos (fase 1: hasta ~10% de
los niveles regeneran IDs al recargar el workspace) y esta fase tiene
instrucción explícita de no usarlos como criterio principal. En su lugar,
cada bloque de una secuencia se identifica por una **firma estructural**
(hash estructural, `structural_solution_hash`, ya implementado en la fase
1, aplicado a un `ParsedSolution` sintético de un único bloque). Esa firma
ignora IDs, coordenadas, campos, variables y literales — solo depende del
tipo de cada bloque y de cómo se relacionan sus hijos.

Hay DOS variantes de esa firma, y usar la incorrecta en el sitio
equivocado fue la causa de un error real detectado en auditoría (corregido
en esta versión, ver más abajo):
- `_structural_signature`: firma de un bloque **y todo lo que cuelga de
  él, incluida su propia cadena `next`**. Correcta para alinear los
  bloques de **nivel superior** entre sí (son hermanos independientes, no
  encadenados por `next`; cada uno es un fragmento de programa completo, y
  alinearlos por su contenido íntegro es lo que se quiere).
- `_local_signature`: firma de un bloque **sin seguir su propia `next`**
  (solo tipo + huecos `statement`/`value`). Correcta para alinear los
  elementos DENTRO de una cadena `next` ya aplanada entre sí: si se usara
  `_structural_signature` ahí, la firma de un bloque incluiría todo lo que
  le sigue en la cadena, y cualquier cambio en un punto de la cadena
  cambiaría también la firma de todos los bloques anteriores.

Con la firma adecuada en cada caso, la secuencia se alinea con
`difflib.SequenceMatcher` (el mismo algoritmo de `difflib.unified_diff`,
aplicado a listas de bloques en vez de líneas de texto). Los bloques
`statement:NOMBRE` y `value:NOMBRE` (huecos con nombre fijo dentro de un
bloque, p. ej. la condición de un `if` o el cuerpo de un bucle) se alinean
por ese nombre de hueco, no por secuencia, porque solo puede haber un
bloque por hueco.

**Cada cadena `next` se aplana y se recorre exactamente una vez**
(`_diff_chain_root`, llamado desde el alineamiento de nivel superior y
desde cada hueco `statement`/`value`). Los elementos que salen de esa
aplanada se entregan a `_diff_aligned_block`, que compara tipo, campos y
huecos hijos de cada uno pero **nunca vuelve a seguir su `next`** — esa
relación ya quedó representada como las posiciones siguientes de la MISMA
secuencia aplanada. Una versión anterior de este módulo no respetaba esta
separación (`_align_and_diff_block` volvía a aplanar y recorrer `.next`
para cada elemento ya alineado por el llamador), lo que multiplicaba
`field_changes` de forma explosiva en cadenas largas — corregido tras una
auditoría de calidad; ver los tests de este archivo con cadenas de
longitud ≥3 para la cobertura de regresión.

Comportamiento documentado en los casos pedidos:
- **Mismos árboles, solo cambian los IDs**: la firma estructural de cada
  bloque es idéntica (ignora IDs), así que `SequenceMatcher` los alinea
  como iguales en toda la cadena; no se registra ningún cambio.
- **Se inserta un bloque en una secuencia**: `SequenceMatcher` reconoce el
  tramo común antes y después del bloque nuevo como "equal" y solo marca
  ese bloque como insertado (no desalinea el resto de la cadena).
- **Se elimina un bloque**: análogo, un único bloque marcado como
  eliminado.
- **Cambia un literal o el nombre de una variable**: el campo (`field`)
  que lo contiene NO participa en la firma estructural, así que el bloque
  sigue alineando como "el mismo" en su posición; el cambio se registra
  como `field_changes` (y, si el campo es `VAR`, además como una entrada
  en `variables_changed`), no como un bloque añadido y otro eliminado.
- **Un bloque pasa de una rama a otra** (p. ej. de `statement:DO` a
  `statement:ELSE`): como cada hueco con nombre se compara de forma
  independiente, esto se observa como una eliminación en la rama de
  origen y una adición en la rama de destino — nunca se afirma que sea
  "el mismo bloque movido", solo que una rama perdió ese tipo de bloque y
  la otra lo ganó.
- **Cambia un `if` por un `if-else`** (o cualquier otro cambio de *tipo*
  de bloque en la misma posición alineada): al no coincidir el tipo, esa
  posición se trata como un bloque eliminado (el tipo antiguo) seguido de
  un bloque añadido (el tipo nuevo) en el mismo sitio — consistente con no
  asumir una correspondencia entre bloques de tipos distintos.
- **Cambia la condición de un bucle o condicional**: si el bloque de la
  condición mantiene el tipo (p. ej. sigue siendo `logic_cells_occupied`
  pero cambia el campo `TYPE`), se alinea y el cambio aparece en
  `field_changes`; si cambia de tipo (p. ej. de `logic_boolean` a
  `logic_negate`), se trata como eliminación + adición en ese hueco,
  igual que el caso anterior.

Ninguna de estas reglas afirma equivalencia semántica completa: son
observaciones estructurales y position-aware, no un análisis del
significado del programa.
"""

from __future__ import annotations

import dataclasses
import difflib
from typing import Any, Callable

import pandas as pd

from src.blockly_parser import (
    BlocklyParseError,
    ParsedBlock,
    ParsedSolution,
    exact_solution_hash,
    parse_blockly_xml,
    structural_solution_hash,
    summarize_solution,
)
from src.solution_reconstruction import reconstruct_attempt_solutions
from src.xapi_report import assign_block

# Mismo criterio de "intento real" que usa la fase 2
# (`post_success_retries._ELIGIBLE_STATUSES`, no importado directamente
# porque es un detalle interno de ese módulo): excluye `orphan_completed`
# (sin `initialized` propio) y `multiple_completed` (sin una reapertura
# real), que no representan una transición entre dos intentos distintos.
_ELIGIBLE_STATUSES = {"matched", "missing_solution", "ambiguous", "incomplete"}

# Bloques de control de flujo según la Guía Docente (categorías "Bucles" y
# "Condicionales"): un cambio que añade, quita o sustituye alguno de estos
# tipos se clasifica como `control_structure_change` en vez de una simple
# adición/eliminación de bloque.
CONTROL_STRUCTURE_TYPES = frozenset({
    "controls_repeat", "controls_whileUntil", "logic_if", "logic_ifelse",
})

# Traducción cautelosa de tipos de bloque a la terminología de la Guía
# Docente de Articoding: solo se incluyen tipos con una correspondencia
# inequívoca y documentada en la guía o confirmada en las trazas reales de
# este proyecto (ver auditoría de la fase 1). Un tipo ausente de este
# diccionario se muestra tal cual (su nombre técnico), nunca se inventa
# una etiqueta.
_BLOCK_TYPE_LABELS: dict[str, str] = {
    "start_start": "inicio del programa",
    "movement_move": "mover objeto",
    "movement_move_laser": "mover el láser",
    "movement_rotate": "girar objeto",
    "movement_rotate_laser": "girar el láser",
    "movement_activate_door": "cambiar estado de la puerta",
    "variables_set": "asignar variable",
    "variables_get": "leer variable",
    "math_number": "número",
    "math_arithmetic": "operación aritmética",
    "text": "texto",
    "logic_boolean": "valor booleano",
    "logic_operation": "operador lógico (Y/O)",
    "logic_negate": "negación lógica",
    "logic_cells_occupied": "comprobar casillas ocupadas",
    "controls_repeat": "bucle: repetir N veces",
    "controls_whileUntil": "bucle: mientras/hasta que",
    "logic_if": "condicional: si",
    "logic_ifelse": "condicional: si / si no",
    "procedures_defnoreturn": "definir función",
    "procedures_callnoreturn": "llamar a función",
}

STRUCTURE_CHANGE_CATEGORIES = (
    "no_change",
    "content_only_change",
    "block_addition_or_removal",
    "structural_reorganization",
    "control_structure_change",
    "multiple_change_types",
    "comparison_unavailable",
)

DIFF_FIELDS = [
    "comparison_available",
    "exactly_same",
    "structurally_same",
    "blocks_before",
    "blocks_after",
    "block_count_delta",
    "block_types_added",
    "block_types_removed",
    "block_type_count_changes",
    "variables_added",
    "variables_removed",
    "variables_changed",
    "literals_added",
    "literals_removed",
    "field_changes",
    "top_level_blocks_before",
    "top_level_blocks_after",
    "top_level_delta",
    "depth_before",
    "depth_after",
    "depth_delta",
    "relations_added",
    "relations_removed",
    "structure_change_category",
    "summary_facts",
    "limitations",
]

TRANSITION_TYPES = (
    "failure_to_failure",
    "failure_to_success",
    "success_to_failure",
    "success_to_success",
)

TRANSITION_COLUMNS = [
    "student_id",
    "level_name",
    "block",
    "from_attempt_idx",
    "to_attempt_idx",
    "from_success",
    "to_success",
    "from_timestamp",
    "to_timestamp",
    "elapsed_seconds",
    "same_session",
    "transition_type",
    *DIFF_FIELDS,
    "immediately_precedes_first_success",
    "comparison_status",
]


def label_for_block_type(block_type: str) -> str:
    """Etiqueta legible según la Guía Docente, o el tipo técnico tal cual

    si no hay una correspondencia inequívoca documentada."""
    return _BLOCK_TYPE_LABELS.get(block_type, block_type)


def _solo_bloque(block: ParsedBlock) -> ParsedSolution:
    """Envuelve un único bloque (y su subárbol) en un `ParsedSolution`

    sintético, para poder reutilizar `exact_solution_hash`/
    `structural_solution_hash`/`summarize_solution` (que operan sobre
    `ParsedSolution`) a nivel de un bloque suelto, sin reimplementar esa
    lógica. `variables=[]` no afecta al resultado: ninguna de esas
    funciones consulta la lista de variables declaradas, solo el texto de
    los campos de cada bloque (ver `blockly_parser._canonical_block`).
    """
    return ParsedSolution(variables=[], top_level_blocks=[block], total_blocks=0)


def _structural_signature(block: ParsedBlock) -> str:
    """Firma estructural de un bloque y de la totalidad de su subárbol,

    incluida su propia cadena `next`. Se usa para alinear los bloques de
    **nivel superior** entre sí (son hermanos independientes, no encadenados por `next`, y
    cada uno es un fragmento de programa completo — alinear por su
    contenido íntegro es correcto ahí). NO se usa para alinear los
    elementos DENTRO de una cadena `next` ya aplanada: para eso hace falta
    `_local_signature` (ver más abajo), porque la firma de un bloque con
    `next` no vacío incluye todo lo que le sigue, y usar eso para alinear
    posiciones de una misma cadena haría que un cambio en cualquier punto
    de la cadena alterase también la firma de todos los bloques
    anteriores.
    """
    return structural_solution_hash(_solo_bloque(block))


def _local_signature(block: ParsedBlock) -> str:
    """Firma estructural de un bloque SIN seguir su propia cadena `next`:

    solo su tipo y sus huecos `statement`/`value` (recursivos). Es la
    firma correcta para alinear los elementos de una cadena `next` ya
    aplanada entre sí (`_diff_chain_root`/`_diff_block_sequence`): así la
    firma de un bloque depende solo de su propia forma, no de todo lo que
    venga después en la cadena.
    """
    return _structural_signature(dataclasses.replace(block, next=None))


def _literals_in_subtree(block: ParsedBlock) -> list[tuple[str, str]]:
    """Literales numéricos/de texto dentro de `block` y sus huecos

    `statement`/`value`, SIN seguir su propia `next`. Se usa para un bloque
    tratado como una unidad añadida/eliminada dentro de una secuencia
    (`record_added_subtree`/`record_removed_subtree`): si se incluyera su
    `next`, se contarían también los literales de los elementos
    SIGUIENTES de la misma cadena — que `_collect_next_chain` deja
    colgados del `.next` original de cada bloque que aplana, pero que la
    propia secuencia ya trata como posiciones independientes y aparte (una
    de las causas, junto al doble recorrido, de que la auditoría
    encontrara `literals_added`/`literals_removed` inflados).
    """
    summary = summarize_solution(_solo_bloque(dataclasses.replace(block, next=None)))
    literals = [("NUM", value) for value in summary["numeric_literals"]]
    literals += [("TEXT", value) for value in summary["text_literals"]]
    return literals


class _DiffAccumulator:
    """Acumula los cambios detectados durante el recorrido del árbol.

    `block_types_added`/`block_types_removed` (el resultado final) NO
    salen de aquí: se calculan aparte, por diferencia de conjuntos sobre
    `summarize_solution` del árbol completo (ver `diff_solutions`) — una
    vista agregada por tipo, más robusta que sumar tipo a tipo durante el
    recorrido (un tipo puede añadirse en un sitio y quitarse en otro a la
    vez; la vista agregada por existencia lo refleja correctamente sin
    duplicar esa lógica aquí).
    """

    def __init__(self) -> None:
        self.field_changes: list[dict[str, str]] = []
        self.literals_added: list[tuple[str, str]] = []
        self.literals_removed: list[tuple[str, str]] = []
        self.relations_added: list[tuple[str, str, str]] = []
        self.relations_removed: list[tuple[str, str, str]] = []

    def record_field_change(self, block_type: str, context: str, field_name: str, before: str | None, after: str | None) -> None:
        self.field_changes.append({
            "context": context, "block_type": block_type, "field": field_name,
            "before": before, "after": after,
        })

    def record_added_subtree(self, block: ParsedBlock, context: str, parent_type: str, relation_label: str) -> None:
        self.literals_added.extend(_literals_in_subtree(block))
        self.relations_added.append((parent_type, relation_label, block.type))

    def record_removed_subtree(self, block: ParsedBlock, context: str, parent_type: str, relation_label: str) -> None:
        self.literals_removed.extend(_literals_in_subtree(block))
        self.relations_removed.append((parent_type, relation_label, block.type))


def _assert_no_duplicate_routes(acc: _DiffAccumulator) -> None:
    """Salvaguarda defensiva, no el mecanismo de corrección: con el

    recorrido ya corregido (cada nodo se visita una única vez, ver
    `_diff_chain_root`/`_diff_aligned_block`), `field_changes` nunca debería
    tener dos entradas con la misma ruta de contexto y el mismo campo — si
    alguna vez apareciera, sería indicio de que el recorrido ha vuelto a
    duplicarse (una regresión), no algo que deba silenciarse aquí.
    """
    seen = set()
    for fc in acc.field_changes:
        key = (fc["context"], fc["field"])
        assert key not in seen, (
            f"Ruta de contexto y campo duplicados en field_changes: {key!r} "
            "— indica un recorrido duplicado, no debería ocurrir tras la corrección"
        )
        seen.add(key)


def _diff_block_sequence(
    before_seq: list[ParsedBlock], after_seq: list[ParsedBlock],
    context: str, parent_type: str, relation_label: str, acc: _DiffAccumulator,
    *,
    signature_fn: Callable[[ParsedBlock], str],
    pair_handler: Callable[[ParsedBlock, ParsedBlock, str, str, str, _DiffAccumulator], None],
) -> None:
    """Responsabilidad ÚNICA: decidir qué posiciones de `before_seq` se

    corresponden con cuáles de `after_seq` (con `difflib.SequenceMatcher`
    sobre `signature_fn` aplicada a cada elemento) y, para cada posición
    (alineada, sustituida, añadida o eliminada), delegar exactamente una
    vez en `pair_handler` (par alineado/sustituido) o en
    `acc.record_added_subtree`/`record_removed_subtree` (posición sin
    correspondencia). No sabe nada de tipos de bloque, campos, ni de la
    relación `next`: eso es responsabilidad de quien construye `before_seq`
    /`after_seq` y de `pair_handler`. Se usa con dos parametrizaciones
    distintas (ver `diff_solutions` y `_diff_chain_root`):
    - nivel superior: `signature_fn=_structural_signature` (cada bloque de
      nivel superior es un fragmento de programa independiente; alinear
      por su contenido íntegro, `next` incluido, es lo correcto ahí),
      `pair_handler=_diff_chain_root` (cada bloque de nivel superior
      encabeza su propia cadena `next`, todavía sin aplanar).
    - dentro de una cadena `next` ya aplanada:
      `signature_fn=_local_signature`, `pair_handler=_diff_aligned_block`
      (los elementos siguientes de la cadena YA son posiciones de esta
      misma secuencia, así que el `pair_handler` aquí no debe volver a
      tocar `next`).
    """
    before_sigs = [signature_fn(b) for b in before_seq]
    after_sigs = [signature_fn(b) for b in after_seq]
    matcher = difflib.SequenceMatcher(a=before_sigs, b=after_sigs, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                pair_handler(
                    before_seq[i1 + offset], after_seq[j1 + offset],
                    f"{context}[{i1 + offset}]", parent_type, relation_label, acc,
                )
        elif tag == "replace":
            # Sin IDs no hay forma fiable de saber cuál de los sobrantes
            # es "nuevo" y cuál "el que queda": se emparejan por posición
            # dentro del tramo común (mejor esfuerzo, ver docstring del
            # módulo) y el resto se trata como añadido/eliminado.
            common = min(i2 - i1, j2 - j1)
            for k in range(common):
                pair_handler(
                    before_seq[i1 + k], after_seq[j1 + k],
                    f"{context}[{i1 + k}]", parent_type, relation_label, acc,
                )
            for bi in range(i1 + common, i2):
                acc.record_removed_subtree(before_seq[bi], f"{context}[{bi}]", parent_type, relation_label)
            for aj in range(j1 + common, j2):
                acc.record_added_subtree(after_seq[aj], f"{context}[{aj}]", parent_type, relation_label)
        elif tag == "delete":
            for bi in range(i1, i2):
                acc.record_removed_subtree(before_seq[bi], f"{context}[{bi}]", parent_type, relation_label)
        elif tag == "insert":
            for aj in range(j1, j2):
                acc.record_added_subtree(after_seq[aj], f"{context}[{aj}]", parent_type, relation_label)


def _collect_next_chain(block: ParsedBlock | None) -> list[ParsedBlock]:
    """Aplana `block` y toda su cadena `next` (INCLUIDO `block` mismo) en

    una lista. `block=None` da la lista vacía (hueco `statement`/`value`
    ausente en ese lado)."""
    chain: list[ParsedBlock] = []
    current = block
    while current is not None:
        chain.append(current)
        current = current.next
    return chain


def _diff_chain_root(
    before: ParsedBlock | None, after: ParsedBlock | None,
    context: str, parent_type: str, relation_label: str, acc: _DiffAccumulator,
) -> None:
    """Punto de entrada para una posición que encabeza una cadena `next`

    todavía SIN aplanar: un bloque de nivel superior (como `pair_handler`
    de la secuencia de nivel superior), o el contenido de un hueco
    `statement`/`value` (como mucho un bloque, posible cabeza de su propia
    cadena). Aplana la cadena completa —incluida la propia cabeza— con
    `_collect_next_chain` y la diferencia como una secuencia de hermanos
    con `_diff_block_sequence` (firmas locales, `_diff_aligned_block` como
    manejador de cada pareja). El recorrido de `next` ocurre EXACTAMENTE
    UNA VEZ por cadena aquí: los elementos que salen de aplanarla se
    entregan a `_diff_aligned_block`, que nunca vuelve a tocar `next`.
    """
    before_chain = _collect_next_chain(before)
    after_chain = _collect_next_chain(after)
    _diff_block_sequence(
        before_chain, after_chain, context, parent_type, relation_label, acc,
        signature_fn=_local_signature, pair_handler=_diff_aligned_block,
    )


def _diff_aligned_block(
    before: ParsedBlock, after: ParsedBlock,
    context: str, parent_type: str, relation_label: str, acc: _DiffAccumulator,
) -> None:
    """Compara un ÚNICO par de bloques ya alineados por

    `_diff_block_sequence` (nunca `None`: los huecos ausentes se resuelven
    como secuencia vacía en `_collect_next_chain`, antes de llegar aquí):
    tipo, campos, y sus huecos `statement`/`value` (`_diff_named_children`).
    NUNCA vuelve a aplanar ni a diferenciar la relación `next` de
    `before`/`after`: si este par es un elemento de una cadena `next`, esa
    cadena ya se aplanó ENTERA —con todos sus elementos posteriores
    incluidos como posiciones independientes de la misma secuencia— antes
    de llegar aquí (`_diff_chain_root`); volver a seguir `.next` desde aquí
    visitaría esos mismos elementos posteriores una segunda vez, que es
    exactamente el error que corrige este rediseño.
    """
    if before.type != after.type:
        # No se asume correspondencia entre bloques de tipos distintos en
        # la misma posición: se trata como una sustitución observable
        # (eliminación + adición), no como "el mismo bloque cambiado". Una
        # reubicación entre ramas (ver `_diff_named_children`) puede
        # aparecer así también: eliminación en una rama + adición en otra,
        # nunca como un movimiento demostrado.
        acc.record_removed_subtree(before, context, parent_type, relation_label)
        acc.record_added_subtree(after, context, parent_type, relation_label)
        return

    for field_name in sorted(set(before.fields) | set(after.fields)):
        before_value = before.fields.get(field_name)
        after_value = after.fields.get(field_name)
        if before_value != after_value:
            acc.record_field_change(before.type, context, field_name, before_value, after_value)

    _diff_named_children(before, after, context, acc)


def _diff_named_children(before: ParsedBlock, after: ParsedBlock, context: str, acc: _DiffAccumulator) -> None:
    """Diferencia los huecos con nombre (`statement`/`value`) de un par de

    bloques ya alineados: cada hueco se compara por su propio nombre (como
    mucho hay un bloque por hueco, no hace falta `SequenceMatcher` aquí), y
    su contenido —si lo hay— es la cabeza de su propia cadena `next`, así
    que se entrega a `_diff_chain_root`."""
    for name in sorted(set(before.statements) | set(after.statements)):
        _diff_chain_root(
            before.statements.get(name), after.statements.get(name),
            f"{context}>statement:{name}", before.type, f"statement:{name}", acc,
        )
    for name in sorted(set(before.values) | set(after.values)):
        _diff_chain_root(
            before.values.get(name), after.values.get(name),
            f"{context}>value:{name}", before.type, f"value:{name}", acc,
        )


def _classify_structure_change(
    *, comparison_available: bool, exactly_same: bool | None, structurally_same: bool | None,
    block_count_delta: int | None, block_types_added: list[str], block_types_removed: list[str],
    has_content_change: bool,
) -> str:
    if not comparison_available:
        return "comparison_unavailable"
    if exactly_same:
        return "no_change"

    touched_types = set(block_types_added) | set(block_types_removed)
    has_control_change = bool(touched_types & CONTROL_STRUCTURE_TYPES)
    non_control_touched = touched_types - CONTROL_STRUCTURE_TYPES
    has_block_change = bool(non_control_touched) or (
        bool(block_count_delta) and not touched_types
    )
    has_reorg = (
        block_count_delta == 0
        and not block_types_added
        and not block_types_removed
        and structurally_same is False
    )

    flags = []
    if has_control_change:
        flags.append("control_structure_change")
    if has_reorg:
        flags.append("structural_reorganization")
    if has_block_change:
        flags.append("block_addition_or_removal")
    if has_content_change:
        flags.append("content_only_change")

    if not flags:
        return "no_change"
    if len(flags) == 1:
        return flags[0]
    return "multiple_change_types"


def diff_solutions(before: ParsedSolution | None, after: ParsedSolution | None) -> dict[str, Any]:
    """Compara dos soluciones ya parseadas y devuelve un resultado

    estructurado (ver `DIFF_FIELDS`). `before`/`after` en `None` indica que
    esa solución no está disponible o no se pudo parsear: el resultado
    tiene `comparison_available=False` y el resto de campos vacíos, nunca
    inventados.
    """
    comparison_available = before is not None and after is not None
    if not comparison_available:
        limitations = []
        if before is None:
            limitations.append("solución del intento de origen no disponible o no interpretable")
        if after is None:
            limitations.append("solución del intento de destino no disponible o no interpretable")
        unavailable_result: dict[str, Any] = {
            "comparison_available": False,
            "exactly_same": None,
            "structurally_same": None,
            "blocks_before": None,
            "blocks_after": None,
            "block_count_delta": None,
            "block_types_added": [],
            "block_types_removed": [],
            "block_type_count_changes": {},
            "variables_added": [],
            "variables_removed": [],
            "variables_changed": [],
            "literals_added": [],
            "literals_removed": [],
            "field_changes": [],
            "top_level_blocks_before": [],
            "top_level_blocks_after": [],
            "top_level_delta": None,
            "depth_before": None,
            "depth_after": None,
            "depth_delta": None,
            "relations_added": [],
            "relations_removed": [],
            "structure_change_category": "comparison_unavailable",
            "summary_facts": [],
            "limitations": "; ".join(limitations),
        }
        unavailable_result["summary_facts"] = build_summary_facts(unavailable_result)
        return unavailable_result

    exactly_same = exact_solution_hash(before) == exact_solution_hash(after)
    structurally_same = structural_solution_hash(before) == structural_solution_hash(after)

    before_summary = summarize_solution(before)
    after_summary = summarize_solution(after)

    acc = _DiffAccumulator()
    # Los bloques de nivel superior son hermanos INDEPENDIENTES (no
    # encadenados entre sí por `next`, a diferencia de los elementos de una
    # cadena `next`): se alinean por su firma estructural completa (ver
    # `_structural_signature`) y cada pareja alineada se entrega a
    # `_diff_chain_root`, que aplana y diferencia la cadena `next` propia
    # de ESE bloque de nivel superior exactamente una vez.
    _diff_block_sequence(
        before.top_level_blocks, after.top_level_blocks, "top_level", "top_level", "top_level", acc,
        signature_fn=_structural_signature, pair_handler=_diff_chain_root,
    )
    _assert_no_duplicate_routes(acc)

    before_types = set(before_summary["type_frequency"])
    after_types = set(after_summary["type_frequency"])
    block_types_added = sorted(after_types - before_types)
    block_types_removed = sorted(before_types - after_types)
    block_type_count_changes = {
        block_type: after_summary["type_frequency"].get(block_type, 0) - before_summary["type_frequency"].get(block_type, 0)
        for block_type in sorted(before_types | after_types)
        if after_summary["type_frequency"].get(block_type, 0) != before_summary["type_frequency"].get(block_type, 0)
    }

    declared_before = {name for _, name in before.variables}
    declared_after = {name for _, name in after.variables}
    renamed_pairs = sorted({
        (fc["before"], fc["after"])
        for fc in acc.field_changes
        if fc["field"] == "VAR" and fc["before"] and fc["after"] and fc["before"] != fc["after"]
    })
    renamed_before_names = {pair[0] for pair in renamed_pairs}
    renamed_after_names = {pair[1] for pair in renamed_pairs}
    variables_added = sorted(declared_after - declared_before - renamed_after_names)
    variables_removed = sorted(declared_before - declared_after - renamed_before_names)

    has_content_change = bool(acc.field_changes or renamed_pairs or acc.literals_added or acc.literals_removed)

    block_count_delta = after_summary["total_blocks"] - before_summary["total_blocks"]
    depth_delta = after_summary["max_depth"] - before_summary["max_depth"]
    top_level_delta = after_summary["top_level_block_count"] - before_summary["top_level_block_count"]

    structure_change_category = _classify_structure_change(
        comparison_available=True, exactly_same=exactly_same, structurally_same=structurally_same,
        block_count_delta=block_count_delta, block_types_added=block_types_added,
        block_types_removed=block_types_removed, has_content_change=has_content_change,
    )

    result: dict[str, Any] = {
        "comparison_available": True,
        "exactly_same": exactly_same,
        "structurally_same": structurally_same,
        "blocks_before": before_summary["total_blocks"],
        "blocks_after": after_summary["total_blocks"],
        "block_count_delta": block_count_delta,
        "block_types_added": block_types_added,
        "block_types_removed": block_types_removed,
        "block_type_count_changes": block_type_count_changes,
        "variables_added": variables_added,
        "variables_removed": variables_removed,
        "variables_changed": renamed_pairs,
        "literals_added": acc.literals_added,
        "literals_removed": acc.literals_removed,
        "field_changes": acc.field_changes,
        "top_level_blocks_before": before_summary["top_level_blocks"],
        "top_level_blocks_after": after_summary["top_level_blocks"],
        "top_level_delta": top_level_delta,
        "depth_before": before_summary["max_depth"],
        "depth_after": after_summary["max_depth"],
        "depth_delta": depth_delta,
        "relations_added": acc.relations_added,
        "relations_removed": acc.relations_removed,
        "structure_change_category": structure_change_category,
        "summary_facts": [],
        "limitations": "",
    }
    result["summary_facts"] = build_summary_facts(result)
    return result


def build_summary_facts(diff: dict[str, Any], max_facts: int = 6) -> list[str]:
    """Traduce un resultado de `diff_solutions` a una lista breve de hechos,

    en el orden de prioridad pedido: estructuras de control primero, luego
    bloques añadidos/eliminados, variables, literales, otros campos, y por
    último el balance de número de bloques. Nunca usa lenguaje causal,
    psicológico o diagnóstico: solo describe qué cambió.
    """
    if not diff["comparison_available"]:
        return ["No se puede comparar: " + (diff["limitations"] or "solución no disponible en alguno de los dos intentos") + "."]
    if diff["exactly_same"]:
        return ["El intento repitió exactamente la misma solución (misma estructura, campos y valores; se ignoran identificadores y coordenadas)."]

    facts: list[str] = []

    control_added = [t for t in diff["block_types_added"] if t in CONTROL_STRUCTURE_TYPES]
    control_removed = [t for t in diff["block_types_removed"] if t in CONTROL_STRUCTURE_TYPES]
    for block_type in control_added:
        facts.append(f"El intento de destino incorporó un bloque de tipo {block_type} ({label_for_block_type(block_type)}).")
    for block_type in control_removed:
        facts.append(f"El intento de destino ya no tiene ningún bloque de tipo {block_type} ({label_for_block_type(block_type)}).")

    other_added = [t for t in diff["block_types_added"] if t not in CONTROL_STRUCTURE_TYPES]
    other_removed = [t for t in diff["block_types_removed"] if t not in CONTROL_STRUCTURE_TYPES]
    for block_type in other_added:
        facts.append(f"Se añadió un bloque de tipo {block_type} ({label_for_block_type(block_type)}).")
    for block_type in other_removed:
        facts.append(f"Se eliminó un bloque de tipo {block_type} ({label_for_block_type(block_type)}).")

    for before_name, after_name in diff["variables_changed"]:
        facts.append(f"Cambió el nombre de una variable: de '{before_name}' a '{after_name}'.")

    literal_field_changes = [fc for fc in diff["field_changes"] if fc["field"] in ("NUM", "TEXT")]
    for fc in literal_field_changes:
        facts.append(
            f"Cambió un literal en un bloque de tipo {fc['block_type']} "
            f"({label_for_block_type(fc['block_type'])}): de '{fc['before']}' a '{fc['after']}'."
        )

    other_field_changes = [
        fc for fc in diff["field_changes"]
        if fc["field"] not in ("NUM", "TEXT", "VAR")
    ]
    for fc in other_field_changes:
        facts.append(
            f"Cambió el campo '{fc['field']}' de un bloque de tipo {fc['block_type']} "
            f"({label_for_block_type(fc['block_type'])}): de '{fc['before']}' a '{fc['after']}'."
        )

    if len(facts) < max_facts and diff["block_count_delta"]:
        facts.append(
            f"El número total de bloques pasó de {diff['blocks_before']} a {diff['blocks_after']}."
        )
    if not facts and diff["structurally_same"] is False:
        facts.append("La estructura del árbol de bloques cambió, con el mismo conjunto de tipos de bloque.")
    if not facts:
        facts.append("Se detectó una diferencia entre las dos soluciones sin hechos individuales que resumir.")

    return facts[:max_facts]


def _is_true(value: Any) -> bool:
    """`value is True` que también funciona con `numpy.bool_` (las celdas de

    un DataFrame de pandas devuelven `numpy.bool_`, no `bool`, en cuanto la
    columna no mezcla `None` en ese subconjunto de filas; `numpy.bool_(True)
    is True` es `False`, así que un `is True` literal falla ahí)."""
    return value is not None and bool(value)


def _row_solution(row: pd.Series) -> ParsedSolution | None:
    if not _is_true(row["solution_available"]) or not _is_true(row["parse_ok"]):
        return None
    try:
        return parse_blockly_xml(row["solution_xml"])
    except BlocklyParseError:
        return None


def _transition_type(from_success: Any, to_success: Any) -> str:
    # Un intento sin resultado registrado (`incomplete`, `from_success`/
    # `to_success` en `None`) se clasifica como fallo a efectos de esta
    # categoría de 4 valores fijos; el resultado real (`None`) se conserva
    # sin cambios en las columnas `from_success`/`to_success` de la fila.
    from_word = "success" if _is_true(from_success) else "failure"
    to_word = "success" if _is_true(to_success) else "failure"
    return f"{from_word}_to_{to_word}"


def diff_consecutive_attempts(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica `diff_solutions` a cada par de intentos consecutivos (mismo

    alumno, mismo nivel) reconstruidos por `reconstruct_attempt_solutions`.
    Una fila por transición (intento N -> intento N+1), nunca una fila
    agregada por nivel. `df` debe venir de `prepare_events`.
    """
    solutions = reconstruct_attempt_solutions(df)
    if solutions.empty:
        return pd.DataFrame(columns=TRANSITION_COLUMNS)

    eligible = solutions[solutions["pairing_status"].isin(_ELIGIBLE_STATUSES)].copy()
    rows: list[dict[str, Any]] = []

    for (student_id, level_name), group in eligible.groupby(["student_id", "level_name"], sort=False):
        ordered = group.sort_values("attempt_idx", kind="mergesort").reset_index(drop=True)
        if len(ordered) < 2:
            continue

        first_success_idx = None
        successes = ordered.index[ordered["success"] == True]  # noqa: E712
        if len(successes) > 0:
            first_success_idx = successes[0]

        for i in range(len(ordered) - 1):
            from_row = ordered.iloc[i]
            to_row = ordered.iloc[i + 1]

            before_solution = _row_solution(from_row)
            after_solution = _row_solution(to_row)
            diff = diff_solutions(before_solution, after_solution)

            from_timestamp = from_row["t_fin"] if pd.notna(from_row["t_fin"]) else from_row["t_inicio"]
            to_timestamp = to_row["t_fin"] if pd.notna(to_row["t_fin"]) else to_row["t_inicio"]
            elapsed_seconds = None
            if pd.notna(from_timestamp) and pd.notna(to_timestamp):
                elapsed_seconds = (to_timestamp - from_timestamp).total_seconds()

            same_session = None
            if pd.notna(from_row["session_idx"]) and pd.notna(to_row["session_idx"]):
                same_session = bool(from_row["session_idx"] == to_row["session_idx"])

            immediately_precedes_first_success = (
                first_success_idx is not None and (i + 1) == first_success_idx
            )

            row_limitations = list(
                filter(None, [diff["limitations"] or None])
            )
            if same_session is None:
                row_limitations.append("sesión no disponible para uno de los dos intentos")

            row = {
                "student_id": student_id,
                "level_name": level_name,
                "block": assign_block(level_name),
                "from_attempt_idx": from_row["attempt_idx"],
                "to_attempt_idx": to_row["attempt_idx"],
                "from_success": from_row["success"],
                "to_success": to_row["success"],
                "from_timestamp": from_timestamp,
                "to_timestamp": to_timestamp,
                "elapsed_seconds": elapsed_seconds,
                "same_session": same_session,
                "transition_type": _transition_type(from_row["success"], to_row["success"]),
                **{key: diff[key] for key in DIFF_FIELDS if key != "limitations"},
                "immediately_precedes_first_success": immediately_precedes_first_success,
                "comparison_status": diff["structure_change_category"],
                "limitations": "; ".join(row_limitations),
            }
            rows.append(row)

    return pd.DataFrame(rows, columns=TRANSITION_COLUMNS)
