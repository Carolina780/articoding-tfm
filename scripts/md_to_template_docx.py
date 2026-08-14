from __future__ import annotations

import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path


W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W = f"{{{W_NS}}}"
ET.register_namespace("w", W_NS)


def text_of_paragraph(element: ET.Element) -> str:
    return "".join(node.text or "" for node in element.findall(f".//{W}t")).strip()


def paragraph(text: str, style: str | None = None) -> ET.Element:
    p = ET.Element(f"{W}p")
    if style:
        p_pr = ET.SubElement(p, f"{W}pPr")
        ET.SubElement(p_pr, f"{W}pStyle", {f"{W}val": style})
    run = ET.SubElement(p, f"{W}r")
    t = ET.SubElement(run, f"{W}t")
    t.text = text
    return p


def code_paragraph(text: str) -> ET.Element:
    return paragraph(text, "Textoindependiente")


def clean_inline(text: str) -> str:
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    return text


def clean_heading_text(text: str) -> str:
    text = clean_inline(text)
    text = re.sub(r"^Capítulo\s+\d+\s*[-:–]\s*", "", text, flags=re.IGNORECASE)
    return re.sub(r"^\d+(?:\.\d+)+\s+", "", text)


def markdown_to_elements(markdown: str) -> list[ET.Element]:
    elements: list[ET.Element] = []
    in_code = False
    first_title_skipped = False

    for raw_line in markdown.splitlines():
        line = raw_line.rstrip()

        if line.startswith("```"):
            in_code = not in_code
            continue

        if in_code:
            if line.strip():
                elements.append(code_paragraph(line))
            continue

        stripped = line.strip()
        if not stripped:
            continue

        heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading:
            level = len(heading.group(1))
            text = clean_heading_text(heading.group(2))
            if level == 1 and not first_title_skipped:
                first_title_skipped = True
                continue
            if text in {"Dedicatoria", "Agradecimientos", "Bibliografía", "Apéndices"}:
                style = "PageHeading"
            elif level == 1:
                style = "Ttulo1"
            elif level == 2:
                style = "Ttulo2"
            elif level == 3:
                style = "Ttulo3"
            elif level == 4:
                style = "Ttulo4"
            elif level == 5:
                style = "Ttulo5"
            else:
                style = "Ttulo6"
            elements.append(paragraph(text, style))
            continue

        if stripped.startswith("- "):
            elements.append(paragraph(clean_inline(stripped[2:]), "Listaconvietas"))
            continue

        elements.append(paragraph(clean_inline(stripped), "Textoindependiente"))

    return elements


def replace_template_body(template_path: Path, markdown_path: Path, output_path: Path) -> None:
    markdown = markdown_path.read_text(encoding="utf-8")
    new_elements = markdown_to_elements(markdown)

    with zipfile.ZipFile(template_path, "r") as source:
        files = {name: source.read(name) for name in source.namelist()}

    root = ET.fromstring(files["word/document.xml"])
    body = root.find(f"{W}body")
    if body is None:
        raise RuntimeError("No se ha encontrado el cuerpo del documento Word.")

    children = list(body)
    sect_pr = children[-1] if children and children[-1].tag == f"{W}sectPr" else None

    replacement_start = None
    for marker in ("Dedicatoria", "Resumen"):
        for index, child in enumerate(children):
            if child.tag == f"{W}p" and text_of_paragraph(child) == marker:
                replacement_start = index
                break
        if replacement_start is not None:
            break

    if replacement_start is None:
        raise RuntimeError("No se ha localizado el inicio del contenido reemplazable.")

    keep = children[:replacement_start]
    if keep and keep[-1].tag == f"{W}p" and text_of_paragraph(keep[-1]) == "":
        if keep[-1].find(f".//{W}sectPr") is not None:
            keep = keep[:-1]
    body.clear()
    for child in keep:
        body.append(child)
    for child in new_elements:
        body.append(child)
    if sect_pr is not None:
        body.append(sect_pr)

    files["word/document.xml"] = ET.tostring(root, encoding="utf-8", xml_declaration=True)

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for name, content in files.items():
            output.writestr(name, content)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(
            "Uso: python scripts/md_to_template_docx.py plantilla.docx memoria.md salida.docx"
        )
    replace_template_body(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
