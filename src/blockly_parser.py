"""Parseo y normalización de soluciones Articoding en XML de Blockly.

Contexto (fase 1 del rediseño, ver Guía Docente y Solucionario en
`referencias_articoding_local/`): cada nivel de Articoding se resuelve
encajando "tarjetas" (bloques Blockly) en un panel de código. La traza xAPI
guarda ese estado como una cadena XML en `result.extensions.code`. Este
módulo SOLO entiende esa cadena y la convierte en una estructura navegable
y en dos representaciones normalizadas comparables. No sabe nada de xAPI,
de intentos ni de alumnos (eso vive en `solution_reconstruction.py`), y no
evalúa si una solución es pedagógicamente correcta ni la compara con el
solucionario docente: eso queda fuera de esta fase.

Forma esperada del XML (observada en las trazas reales del proyecto):

    <xml>
        <variables>
            <variable id="...">nombre</variable>
        </variables>
        <block type="start_start" id="..." x="10" y="-30">
            <field name="...">valor</field>
            <value name="...">
                <block type="..." id="...">...</block>
            </value>
            <statement name="...">
                <block type="..." id="...">...</block>
            </statement>
            <next>
                <block type="..." id="...">...</block>
            </next>
        </block>
        <block type="text" id="..." x="12" y="0">...</block>  <!-- código suelto -->
    </xml>

Los bloques de nivel superior (hijos directos de `<xml>`, aparte de
`<variables>`) pueden ser varios: normalmente uno solo encadenado a partir
de `start_start`, pero puede haber más si el alumno ha dejado tarjetas
sueltas sin enganchar (ver Guía Docente, tercera estrella: "no dejar
código suelto"). Ese número y el orden de esos bloques sueltos SÍ es
información real de la solución y no se descarta.

Normalización — qué conserva y qué ignora cada representación
---------------------------------------------------------------
Ninguna de las dos representaciones usa el atributo `id` de los bloques ni
las coordenadas `x`/`y` como criterio de equivalencia (instrucción
explícita de esta fase: los IDs se regeneran al recargar el workspace en
~10% de los casos observados en las trazas reales, así que no pueden ser
el criterio principal). El `id` y las coordenadas siguen disponibles en la
estructura parseada (`ParsedBlock.block_id`), solo no entran en el hash.

- **Exacta** (`exact_solution_hash` / `exact_normalized_repr`): conserva
  tipo de cada bloque, sus campos (`<field>`, incluidos los nombres de
  variable usados y los literales numéricos/de texto) y la forma completa
  del árbol (next/statement/value, con el nombre de cada hueco). Ignora
  `id` de bloque, coordenadas, y atributos técnicos auxiliares del campo
  `VAR` (`id`, `variableType`: son el id interno de la variable, no su
  nombre). Dos soluciones con exactamente el mismo código pero recargadas
  en sesiones distintas (IDs distintos) producen el mismo hash exacto.
- **Estructural** (`structural_solution_hash` / `structural_normalized_repr`):
  conserva únicamente el tipo de cada bloque y la forma del árbol
  (next/statement/value). Ignora además todo el contenido de los campos:
  nombres de variable, valores literales, direcciones, etc. Reconoce como
  equivalentes soluciones que usan la misma secuencia de tipos de bloque
  aunque cambien los valores concretos (p. ej. mover 3 casillas en vez de
  2, o llamar a la variable "a" en vez de "contador").

Ninguna representación reordena los bloques de nivel superior ni las ramas
`statement`/`value` de un mismo bloque por nombre alfabético de forma que
cambie su significado: el orden de iteración interno se fija (por nombre
de hueco) solo para que el hash sea determinista, no para "limpiar" código
desordenado por el alumno.
"""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

# Tags de Blockly que representan un bloque real (un "shadow" es un bloque
# de relleno por defecto que Blockly muestra cuando un hueco de valor está
# vacío; en las trazas reales de este proyecto no se ha observado, pero se
# trata igual que un "block" por si apareciera).
_BLOCK_TAGS = ("block", "shadow")


class BlocklyParseError(ValueError):
    """El texto no es XML válido o no tiene la forma esperada de un

    documento Blockly de Articoding (raíz `<xml>`)."""


@dataclass
class ParsedBlock:
    type: str
    block_id: str
    fields: dict[str, str] = field(default_factory=dict)
    # Atributos auxiliares por campo (p. ej. `id`/`variableType` del campo
    # VAR): no participan en ninguna normalización, se conservan solo por
    # si una fase posterior los necesita.
    field_attrs: dict[str, dict[str, str]] = field(default_factory=dict)
    x: str | None = None
    y: str | None = None
    next: "ParsedBlock | None" = None
    statements: dict[str, "ParsedBlock"] = field(default_factory=dict)
    values: dict[str, "ParsedBlock"] = field(default_factory=dict)


@dataclass
class ParsedSolution:
    variables: list[tuple[str, str]]  # (id, nombre), en orden de declaración
    top_level_blocks: list[ParsedBlock]
    total_blocks: int


def _local_tag(elem: ET.Element) -> str:
    """Nombre de la etiqueta sin prefijo de namespace, si lo hubiera

    (no se ha observado ningún namespace en las trazas reales, pero un XML
    de Blockly exportado desde otra versión del editor podría llevarlo)."""
    return elem.tag.rsplit("}", 1)[-1]


def _first_block_child(elem: ET.Element) -> ET.Element | None:
    for child in elem:
        if _local_tag(child) in _BLOCK_TAGS:
            return child
    return None


def parse_blockly_xml(xml_text: str | None) -> ParsedSolution:
    """Parsea el XML de Blockly guardado en `result.extensions.code`.

    Lanza `BlocklyParseError` si el texto está vacío, no es XML válido, o
    la raíz no es `<xml>`. No evalúa corrección pedagógica: solo estructura.
    """
    if not isinstance(xml_text, str) or not xml_text.strip():
        raise BlocklyParseError("El código está vacío o no es una cadena de texto")

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise BlocklyParseError(f"XML mal formado: {exc}") from exc

    if _local_tag(root) != "xml":
        raise BlocklyParseError(f"Raíz inesperada: <{root.tag}> (se esperaba <xml>)")

    variables: list[tuple[str, str]] = []
    top_level_blocks: list[ParsedBlock] = []
    counters = {"n": 0}

    def _parse_block(elem: ET.Element) -> ParsedBlock:
        counters["n"] += 1
        block = ParsedBlock(
            type=elem.get("type", ""),
            block_id=elem.get("id", ""),
            x=elem.get("x"),
            y=elem.get("y"),
        )
        for child in elem:
            tag = _local_tag(child)
            if tag == "field":
                name = child.get("name", "")
                block.fields[name] = (child.text or "").strip()
                extra = {k: v for k, v in child.attrib.items() if k != "name"}
                if extra:
                    block.field_attrs[name] = extra
            elif tag == "next":
                inner = _first_block_child(child)
                if inner is not None:
                    block.next = _parse_block(inner)
            elif tag == "statement":
                inner = _first_block_child(child)
                if inner is not None:
                    block.statements[child.get("name", "")] = _parse_block(inner)
            elif tag == "value":
                inner = _first_block_child(child)
                if inner is not None:
                    block.values[child.get("name", "")] = _parse_block(inner)
            # `<mutation>` u otros hijos (p. ej. `<comment>`) se ignoran
            # deliberadamente en esta fase: no aportan tipo ni estructura
            # evaluable para los dos análisis previstos (evolución entre
            # intentos y reintentos tras el éxito).
        return block

    for child in root:
        tag = _local_tag(child)
        if tag == "variables":
            for var_elem in child:
                if _local_tag(var_elem) != "variable":
                    continue
                variables.append((var_elem.get("id", ""), (var_elem.text or "").strip()))
        elif tag in _BLOCK_TAGS:
            top_level_blocks.append(_parse_block(child))

    return ParsedSolution(
        variables=variables, top_level_blocks=top_level_blocks, total_blocks=counters["n"]
    )


def summarize_solution(parsed: ParsedSolution) -> dict[str, Any]:
    """Resumen estructural de una solución ya parseada: tipos de bloque y su

    frecuencia, relaciones next/statement/value, campos, variables
    declaradas y usadas, literales, número de bloques, bloques de nivel
    superior y profundidad máxima. No evalúa corrección pedagógica.
    """
    type_frequency: Counter[str] = Counter()
    relations: list[tuple[str, str, str]] = []
    variables_used: list[str] = []
    numeric_literals: list[str] = []
    text_literals: list[str] = []
    max_depth = 0

    def _walk(block: ParsedBlock, depth: int) -> None:
        nonlocal max_depth
        max_depth = max(max_depth, depth)
        type_frequency[block.type] += 1
        for name, value in block.fields.items():
            if name == "VAR":
                variables_used.append(value)
            elif block.type == "math_number" and name == "NUM":
                numeric_literals.append(value)
            elif block.type == "text" and name == "TEXT":
                text_literals.append(value)
        if block.next is not None:
            relations.append((block.block_id, block.next.block_id, "next"))
            _walk(block.next, depth)
        for name, child in sorted(block.statements.items()):
            relations.append((block.block_id, child.block_id, f"statement:{name}"))
            _walk(child, depth + 1)
        for name, child in sorted(block.values.items()):
            relations.append((block.block_id, child.block_id, f"value:{name}"))
            _walk(child, depth + 1)

    for top in parsed.top_level_blocks:
        _walk(top, depth=1)

    return {
        "block_types": sorted(type_frequency),
        "type_frequency": dict(type_frequency),
        "total_blocks": sum(type_frequency.values()),
        "top_level_blocks": [b.type for b in parsed.top_level_blocks],
        "top_level_block_count": len(parsed.top_level_blocks),
        "max_depth": max_depth,
        "relations": relations,
        "variables_declared": [name for _, name in parsed.variables],
        "variables_used": variables_used,
        "numeric_literals": numeric_literals,
        "text_literals": text_literals,
    }


def _canonical_block(block: ParsedBlock, include_fields: bool) -> tuple:
    fields_part = tuple(sorted(block.fields.items())) if include_fields else ()
    statements_part = tuple(
        (name, _canonical_block(child, include_fields))
        for name, child in sorted(block.statements.items())
    )
    values_part = tuple(
        (name, _canonical_block(child, include_fields))
        for name, child in sorted(block.values.items())
    )
    next_part = _canonical_block(block.next, include_fields) if block.next is not None else None
    return (block.type, fields_part, statements_part, values_part, next_part)


def _canonical_solution(parsed: ParsedSolution, include_fields: bool) -> tuple:
    # El orden de los bloques de nivel superior SÍ se conserva (no se
    # ordena): representa código suelto real, y su orden de aparición es
    # parte de lo que el alumno construyó.
    return tuple(_canonical_block(b, include_fields) for b in parsed.top_level_blocks)


def exact_normalized_repr(parsed: ParsedSolution) -> str:
    """Cadena canónica que conserva tipos, campos (variables/literales) y

    estructura, pero no IDs de bloque ni coordenadas."""
    return repr(_canonical_solution(parsed, include_fields=True))


def structural_normalized_repr(parsed: ParsedSolution) -> str:
    """Cadena canónica que conserva solo tipos de bloque y estructura

    (next/statement/value), ignorando campos, variables y literales."""
    return repr(_canonical_solution(parsed, include_fields=False))


def exact_solution_hash(parsed: ParsedSolution) -> str:
    return hashlib.sha256(exact_normalized_repr(parsed).encode("utf-8")).hexdigest()


def structural_solution_hash(parsed: ParsedSolution) -> str:
    return hashlib.sha256(structural_normalized_repr(parsed).encode("utf-8")).hexdigest()
