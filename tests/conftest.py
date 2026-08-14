from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib

# Backend no interactivo para TODA la suite (import más temprano posible,
# antes de que cualquier test importe pyplot): sin esto, qué backend elige
# matplotlib por defecto depende de qué módulo lo importa primero en el
# proceso, y en este entorno el backend interactivo (TkAgg) falla con
# _tkinter.TclError (Tcl/Tk del Python de Microsoft Store incompleto). Antes
# alguno de los test_*.py que sí generaban PDFs fijaba "Agg" a nivel de
# módulo y "arrastraba" a los demás con suerte de orden de import; fijarlo
# aquí, en conftest.py, hace que no dependa de ese orden.
matplotlib.use("Agg", force=True)

import pandas as pd
import pytest

# Permite "from src.xxx import yyy" sin instalar el paquete, tanto si pytest
# se invoca como `pytest` (consola) como `python -m pytest`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.xapi_report import (  # noqa: E402
    ACCESSED,
    COMPLETED,
    INIT,
    LEVEL_TYPE,
    SERIOUS_GAME,
)

BASE_TIME = datetime(2026, 1, 1, 9, 0, 0, tzinfo=timezone.utc)


def t(minutes: float) -> datetime:
    """Instante relativo a BASE_TIME, para construir secuencias de eventos legibles."""
    return BASE_TIME + timedelta(minutes=minutes)


def level_event(
    student_id: str,
    level_name: str,
    verb_id: str,
    timestamp: datetime,
    success: bool | None = None,
    extensions: dict | None = None,
) -> dict:
    result: dict = {}
    if success is not None:
        result["success"] = success
    if extensions is not None:
        result["extensions"] = extensions
    return {
        "actor": {"account": {"name": student_id}},
        "verb": {"id": verb_id},
        "object": {
            "definition": {"type": LEVEL_TYPE},
            "id": f"https://example.org/activities/demo/{level_name}",
        },
        "result": result,
        "timestamp": timestamp,
    }


def session_event(student_id: str, verb_id: str, timestamp: datetime) -> dict:
    return {
        "actor": {"account": {"name": student_id}},
        "verb": {"id": verb_id},
        "object": {
            "definition": {"type": SERIOUS_GAME},
            "id": "https://example.org/activities/demo/articoding",
        },
        "result": {},
        "timestamp": timestamp,
    }


def events_df(events: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(events)


@pytest.fixture
def verbs() -> dict[str, str]:
    return {"init": INIT, "completed": COMPLETED, "accessed": ACCESSED}
