from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from html import escape
from io import BytesIO
from pathlib import Path
import json
import re
import textwrap
from typing import Any, Callable, Literal, NamedTuple

from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt

# Revision manual del localhost (seccion 16): con la fuente por defecto de
# matplotlib en PDF (Type 3, "pdf.fonttype" = 3) las tildes/eñes no llevan
# una tabla ToUnicode correcta, así que se leen mal al copiar/buscar texto, y
# en algunos lectores de PDF se ven directamente como "�". El tipo TrueType
# (42) sí incluye esa tabla, así que el texto en español se copia/busca/lee
# bien.
plt.rcParams["pdf.fonttype"] = 42

import numpy as np
import pandas as pd
import requests
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.model_selection import (
    LeaveOneGroupOut,
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.evaluation import bootstrap_ci_by_group, classification_metrics, permutation_pvalue
from src.group_teacher_evidence import build_group_evidence_summary
from src.teacher_evidence_selection import build_report_evidence_selection
from src.teacher_recommendations import (
    MAX_GROUP_RECOMMENDATIONS,
    MAX_INDIVIDUAL_RECOMMENDATIONS,
    build_group_recommendations,
    build_individual_recommendations,
)


SERIOUS_GAME = "https://w3id.org/xapi/seriousgames/activity-types/serious-game"
LEVEL_TYPE = "https://w3id.org/xapi/seriousgames/activity-types/level"
INIT = "http://adlnet.gov/expapi/verbs/initialized"
COMPLETED = "http://adlnet.gov/expapi/verbs/completed"
ACCESSED = "https://w3id.org/xapi/seriousgames/verbs/accessed"
REQUIRED_XAPI_COLUMNS = {"actor", "timestamp", "verb", "object", "result"}


class OllamaGenerateError(RuntimeError):
    """Error raised when the local Ollama generation endpoint cannot complete."""


class OllamaConnectionError(OllamaGenerateError):
    """No se ha podido establecer conexión con el servidor Ollama configurado."""


class OllamaTimeoutError(OllamaGenerateError):
    """La generación no ha finalizado dentro del tiempo máximo configurado."""


@dataclass
class GlobalReport:
    markdown: str
    html: str
    pdf: bytes
    resumen_alumno: pd.DataFrame
    resumen_nivel: pd.DataFrame
    resumen_bloque: pd.DataFrame
    metrics: dict[str, Any]
    student_clustering: dict[str, Any] | None = None
    navigation_analysis: dict[str, Any] | None = None
    non_consecutive_audit: pd.DataFrame | None = None
    retry_streaks: pd.DataFrame | None = None
    fidelity_check: dict[str, Any] | None = None
    llm_used: bool = False
    ai_attempted: bool = False
    generation_message: str = "Informe calculado a partir de las métricas."
    partial_fallback: bool = False
    recommendation_attempt_log: dict[str, Any] | None = None
    fecha: date | None = None
    quality_by_block: pd.DataFrame | None = None


@dataclass
class IndividualReport:
    markdown: str
    html: str
    pdf: bytes
    resumen_alumno: pd.DataFrame
    resumen_nivel: pd.DataFrame
    metrics: dict[str, Any]
    fidelity_check: dict[str, Any] | None = None
    llm_used: bool = False
    ai_attempted: bool = False
    generation_message: str = "Informe calculado a partir de las métricas."
    partial_fallback: bool = False
    recommendation_attempt_log: dict[str, Any] | None = None
    fecha: date | None = None


def load_xapi_jsonl(source: str | Path | Any) -> pd.DataFrame:
    if isinstance(source, str | Path):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"No se ha encontrado el archivo de trazas: {path}")

    try:
        df = pd.read_json(source, lines=True)
    except ValueError as exc:
        raise ValueError(
            "El archivo no parece un JSON Lines valido. Debe tener un evento xAPI en cada linea."
        ) from exc

    validate_xapi_dataframe(df)
    return df


def validate_xapi_dataframe(df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError("El archivo de datos esta vacio.")

    missing = sorted(REQUIRED_XAPI_COLUMNS.difference(df.columns))
    if missing:
        raise ValueError(
            "El archivo no tiene la estructura xAPI esperada. "
            f"Faltan estas columnas: {', '.join(missing)}."
        )

    nested_columns = ["actor", "verb", "object"]
    invalid_nested = [
        column
        for column in nested_columns
        if not df[column].dropna().map(lambda value: isinstance(value, dict)).any()
    ]
    if invalid_nested:
        raise ValueError(
            "El archivo tiene columnas xAPI, pero algunas no contienen objetos JSON validos: "
            f"{', '.join(invalid_nested)}."
        )


def prepare_events(df: pd.DataFrame) -> pd.DataFrame:
    """Prepara los eventos xAPI para el resto del pipeline.

    El orden cronologico se reconstruye siempre a partir de `timestamp`
    (cuando ocurrio el evento segun el cliente). El campo `stored` (cuando
    ocurrio el almacenamiento en el LRS) NO se usa para ordenar salvo que
    `timestamp` falte o no se pueda interpretar como fecha: en ese caso se
    usa `stored` como respaldo explicito para ese evento concreto, nunca
    como criterio principal.
    """
    df = df.copy()
    df["student_id"] = df["actor"].apply(lambda x: _dig(x, "account", "name"))
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    if "stored" in df.columns:
        stored = pd.to_datetime(df["stored"], utc=True, errors="coerce")
        missing_timestamp = df["timestamp"].isna() & stored.notna()
        df.loc[missing_timestamp, "timestamp"] = stored[missing_timestamp]
    df["verb_id"] = df["verb"].apply(lambda x: _dig(x, "id"))
    df["object_type"] = df["object"].apply(lambda x: _dig(x, "definition", "type"))
    df["object_id"] = df["object"].apply(lambda x: _dig(x, "id"))
    df = df.dropna(subset=["student_id", "timestamp"])
    if df.empty:
        raise ValueError(
            "No se han encontrado eventos con alumno y fecha validos. "
            "Revisa actor.account.name y timestamp."
        )
    return df.sort_values(["student_id", "timestamp"], kind="mergesort").reset_index(drop=True)


def build_global_report(
    df_raw: pd.DataFrame,
    llm_text: str | None = None,
    generate_pdf: bool = True,
    support_weights: dict[str, float] | None = None,
    support_weight_mode: str = "ahp",
    group_evidence: pd.DataFrame | None = None,
) -> GlobalReport:
    """`group_evidence`: tabla de `src/teacher_evidence.py` con TODOS los

    alumnos (sin filtrar), calculada por quien llama (`app.py`) para evitar
    un import circular (`teacher_evidence.py` depende, indirectamente, de
    este módulo). Ver `build_global_metrics`."""
    df = prepare_events(df_raw)
    attempts, df_levels = build_attempts(df)
    sessions = build_sessions(df)
    attempts_with_sessions = assign_attempts_to_sessions(attempts, sessions)
    session_progress = build_session_progress(attempts_with_sessions)
    per_level = build_per_level(attempts, df_levels)
    resumen_alumno = build_student_summary(per_level)
    resumen_nivel = build_level_summary(per_level)
    resumen_bloque = build_block_summary(per_level)
    quality = build_quality_summary(attempts, df_levels)
    quality_by_block = build_quality_by_block(attempts)
    student_clustering = build_student_clustering(resumen_alumno)
    navigation_analysis = build_navigation_deviation_analysis(attempts)
    non_consecutive_audit = build_non_consecutive_transition_audit(attempts_with_sessions)
    retry_streaks = build_retry_streaks(attempts)

    metrics = build_global_metrics(
        resumen_alumno=resumen_alumno,
        resumen_nivel=resumen_nivel,
        resumen_bloque=resumen_bloque,
        quality=quality,
        attempts=attempts,
        sessions=sessions,
        session_progress=session_progress,
        quality_by_block=quality_by_block,
        support_weights=support_weights,
        support_weight_mode=support_weight_mode,
        per_level=per_level,
        group_evidence=group_evidence,
    )

    markdown = llm_text or render_deterministic_markdown(metrics)
    html = markdown_to_html(markdown, title="Informe global de clase")
    pdf = markdown_to_pdf_bytes(markdown, title="Informe global de clase") if generate_pdf else b""

    return GlobalReport(
        markdown=markdown,
        html=html,
        pdf=pdf,
        resumen_alumno=resumen_alumno,
        resumen_nivel=resumen_nivel,
        resumen_bloque=resumen_bloque,
        metrics=metrics,
        student_clustering=student_clustering,
        navigation_analysis=navigation_analysis,
        non_consecutive_audit=non_consecutive_audit,
        retry_streaks=retry_streaks,
        quality_by_block=quality_by_block,
    )


def filter_level_interaction_events(df: pd.DataFrame) -> pd.DataFrame:
    """Todos los eventos de tipo nivel (LEVEL_TYPE), sin filtrar por si
    llegaron a formar parte de un intento reconstruido.

    A diferencia del `df_levels` que devuelve `build_attempts` (que ya solo
    conserva eventos posteriores al primer "initialized" de cada nivel), esta
    funcion conserva toda interacción registrada. Es la base para controles
    de calidad como `build_level_engagement_summary`, que necesitan comparar
    "interacción registrada" con "intento formal reconstruido".
    """
    df_levels = df[df["object_type"].eq(LEVEL_TYPE)].copy()
    if df_levels.empty:
        return df_levels.assign(level_name=None, bloque=None)

    df_levels["level_name"] = df_levels["object_id"].apply(
        lambda x: x.split("/")[-1] if isinstance(x, str) else None
    )
    df_levels = df_levels[~df_levels["level_name"].str.contains("editor_level", na=False)].copy()
    df_levels["bloque"] = df_levels["level_name"].apply(assign_block)
    return df_levels


def build_attempts(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df_levels = df[df["object_type"] == LEVEL_TYPE].copy()
    if df_levels.empty:
        raise ValueError(
            "No se han encontrado eventos de niveles de Articoding en el archivo."
        )

    df_levels["level_name"] = df_levels["object_id"].apply(
        lambda x: x.split("/")[-1] if isinstance(x, str) else None
    )
    df_levels = df_levels[~df_levels["level_name"].str.contains("editor_level", na=False)].copy()
    if df_levels.empty:
        raise ValueError(
            "El archivo solo contiene eventos filtrados o sin nombre de nivel util."
        )

    df_levels["bloque"] = df_levels["level_name"].apply(assign_block)
    df_levels["success"] = df_levels["result"].apply(
        lambda x: x.get("success") if isinstance(x, dict) else None
    )

    df_levels["is_init"] = df_levels["verb_id"].eq(INIT)
    df_levels["is_completed"] = df_levels["verb_id"].eq(COMPLETED)
    df_levels = df_levels.sort_values(
        ["student_id", "level_name", "timestamp"], kind="mergesort"
    ).reset_index(drop=True)
    df_levels["attempt_idx"] = df_levels.groupby(["student_id", "level_name"])[
        "is_init"
    ].cumsum()
    df_levels = df_levels[df_levels["attempt_idx"] > 0].copy()

    starts = (
        df_levels[df_levels["is_init"]]
        [["student_id", "level_name", "bloque", "attempt_idx", "timestamp"]]
        .rename(columns={"timestamp": "t_inicio"})
    )
    ends = (
        df_levels[df_levels["is_completed"]]
        [["student_id", "level_name", "attempt_idx", "timestamp", "success", "result"]]
        .rename(columns={"timestamp": "t_fin"})
    )
    attempts = starts.merge(
        ends,
        on=["student_id", "level_name", "attempt_idx"],
        how="left",
    )
    if attempts.empty:
        raise ValueError(
            "No se han encontrado intentos de niveles. "
            "Revisa que existan eventos initialized y completed."
        )

    attempts["duracion_min"] = (
        (attempts["t_fin"] - attempts["t_inicio"]).dt.total_seconds() / 60
    ).round(2)
    attempts["completado"] = attempts["t_fin"].notna()
    attempts["exito"] = attempts["success"].eq(True)
    attempts = add_attempt_quality(attempts)
    return attempts, df_levels


def build_per_level(attempts: pd.DataFrame, df_levels: pd.DataFrame) -> pd.DataFrame:
    attempts_per_level = (
        attempts.groupby(["student_id", "level_name"])
        .size()
        .reset_index(name="num_intentos")
    )
    success_per_level = (
        attempts.groupby(["student_id", "level_name"])["success"]
        .apply(lambda s: (s == True).any())
        .reset_index(name="superado")
    )
    first_attempt = (
        attempts.sort_values(["student_id", "level_name", "attempt_idx"], kind="mergesort")
        .groupby(["student_id", "level_name"])
        .first()
        .reset_index()[["student_id", "level_name", "success"]]
        .rename(columns={"success": "a_la_primera"})
    )
    first_attempt["a_la_primera"] = first_attempt["a_la_primera"].eq(True)

    level2block = df_levels[["level_name", "bloque"]].drop_duplicates()
    return (
        attempts_per_level.merge(success_per_level, on=["student_id", "level_name"], how="left")
        .merge(first_attempt, on=["student_id", "level_name"], how="left")
        .merge(level2block, on="level_name", how="left")
    )


def build_level_engagement_summary(
    df_levels: pd.DataFrame, attempts: pd.DataFrame
) -> pd.DataFrame:
    """Control de calidad de datos: compara, por alumno, los niveles con los
    que ha habido alguna interacción registrada, los que se han convertido en
    un intento formal (initialized reconstruido) y los que se han superado.

    Una interacción registrada no siempre implica que se haya llegado a
    iniciar un intento completo (ver tambien
    `find_levels_with_interaction_but_no_attempt`), por lo que esta tabla
    ayuda a detectar huecos entre "actividad registrada" y "trabajo real"
    antes de interpretar el resto de métricas.

    Importante: `df_levels` debe ser el resultado de
    `filter_level_interaction_events(df)` (todas las interacciones de tipo
    nivel), no el `df_levels` que devuelve `build_attempts`, que ya viene
    filtrado a partir del primer "initialized" de cada nivel y por tanto no
    puede usarse para detectar interacciones sin intento.
    """
    columns = [
        "student_id",
        "niveles_interactuados",
        "niveles_intentados",
        "niveles_superados",
        "interactua_con_todos_los_niveles",
    ]
    if df_levels.empty:
        return pd.DataFrame(columns=columns)

    total_niveles = df_levels["level_name"].nunique()
    interactuados = (
        df_levels.groupby("student_id")["level_name"].nunique().reset_index(name="niveles_interactuados")
    )

    if attempts.empty:
        intentados = pd.DataFrame(columns=["student_id", "niveles_intentados"])
        superados = pd.DataFrame(columns=["student_id", "niveles_superados"])
    else:
        intentados = (
            attempts.groupby("student_id")["level_name"].nunique().reset_index(name="niveles_intentados")
        )
        superados = (
            attempts[attempts["success"].eq(True)]
            .groupby("student_id")["level_name"]
            .nunique()
            .reset_index(name="niveles_superados")
        )

    resumen = (
        interactuados.merge(intentados, on="student_id", how="left")
        .merge(superados, on="student_id", how="left")
        .fillna(0)
    )
    resumen["niveles_intentados"] = resumen["niveles_intentados"].astype(int)
    resumen["niveles_superados"] = resumen["niveles_superados"].astype(int)
    resumen["interactua_con_todos_los_niveles"] = resumen["niveles_interactuados"].eq(total_niveles)
    return resumen[columns]


def find_levels_with_interaction_but_no_attempt(
    df_levels: pd.DataFrame, attempts: pd.DataFrame
) -> list[str]:
    """Niveles con alguna interacción registrada que nunca llegaron a
    iniciar un intento formal (sin evento "initialized" reconstruible)."""
    interactuados = set(df_levels["level_name"].unique())
    intentados = set(attempts["level_name"].unique()) if not attempts.empty else set()
    return sorted(interactuados - intentados)


def build_sessions(df: pd.DataFrame) -> pd.DataFrame:
    df_sg = df[df["object_type"].eq(SERIOUS_GAME)].copy()
    if df_sg.empty:
        return pd.DataFrame(
            columns=["student_id", "session_idx", "sesion_inicio", "sesion_fin"]
        )

    df_sg["is_init"] = df_sg["verb_id"].eq(INIT)
    df_sg = df_sg.sort_values(["student_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    df_sg["session_idx"] = df_sg.groupby("student_id")["is_init"].cumsum()
    df_sg = df_sg[df_sg["session_idx"] > 0].copy()

    starts = (
        df_sg[df_sg["verb_id"].eq(INIT)]
        [["student_id", "session_idx", "timestamp"]]
        .rename(columns={"timestamp": "sesion_inicio"})
    )
    official_ends = (
        df_sg[df_sg["verb_id"].eq(COMPLETED)]
        [["student_id", "session_idx", "timestamp"]]
        .rename(columns={"timestamp": "sesion_fin_oficial"})
    )
    sessions = starts.merge(official_ends, on=["student_id", "session_idx"], how="left")
    sessions = sessions.sort_values(["student_id", "sesion_inicio"], kind="mergesort").reset_index(drop=True)
    sessions["sesion_inicio_siguiente"] = sessions.groupby("student_id")[
        "sesion_inicio"
    ].shift(-1)

    last_event = (
        df.sort_values(["student_id", "timestamp"], kind="mergesort")
        .groupby("student_id")["timestamp"]
        .max()
        .reset_index(name="ultimo_evento_alumno")
    )
    sessions = sessions.merge(last_event, on="student_id", how="left")
    sessions["limite"] = sessions["sesion_inicio_siguiente"].fillna(
        sessions["ultimo_evento_alumno"]
    )

    relevant_events = df[df["verb_id"].ne(ACCESSED)][["student_id", "timestamp"]].copy()
    pieces: list[pd.DataFrame] = []
    for student_id, student_sessions in sessions.groupby("student_id", sort=False):
        events = (
            relevant_events[relevant_events["student_id"].eq(student_id)][["timestamp"]]
            .sort_values("timestamp", kind="mergesort")
            .reset_index(drop=True)
        )
        if events.empty:
            student_sessions["sesion_fin_estimado"] = student_sessions["sesion_inicio"]
        else:
            student_sessions = pd.merge_asof(
                student_sessions.sort_values("limite", kind="mergesort"),
                events,
                left_on="limite",
                right_on="timestamp",
                direction="backward",
            ).rename(columns={"timestamp": "sesion_fin_estimado"})
        pieces.append(student_sessions)

    if not pieces:
        return pd.DataFrame(
            columns=["student_id", "session_idx", "sesion_inicio", "sesion_fin"]
        )

    sessions = pd.concat(pieces, ignore_index=True)
    sessions["sesion_fin"] = sessions["sesion_fin_oficial"].fillna(
        sessions["sesion_fin_estimado"]
    )
    sessions["duracion_sesion_min"] = (
        (sessions["sesion_fin"] - sessions["sesion_inicio"]).dt.total_seconds() / 60
    ).round(2)
    return (
        sessions[
            ["student_id", "session_idx", "sesion_inicio", "sesion_fin", "duracion_sesion_min"]
        ]
        .sort_values(["student_id", "sesion_inicio"], kind="mergesort")
        .reset_index(drop=True)
    )


def assign_attempts_to_sessions(attempts: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    attempts = attempts.copy()
    if sessions.empty:
        attempts["session_idx"] = pd.NA
        attempts["sesion_inicio"] = pd.NaT
        attempts["sesion_fin"] = pd.NaT
        return attempts

    pieces: list[pd.DataFrame] = []
    for student_id, student_attempts in attempts.groupby("student_id", sort=False):
        student_sessions = sessions[sessions["student_id"].eq(student_id)].sort_values(
            "sesion_inicio", kind="mergesort"
        )
        student_attempts = student_attempts.sort_values("t_inicio", kind="mergesort")
        if student_sessions.empty:
            student_attempts["session_idx"] = pd.NA
            student_attempts["sesion_inicio"] = pd.NaT
            student_attempts["sesion_fin"] = pd.NaT
            pieces.append(student_attempts)
            continue

        merged = pd.merge_asof(
            student_attempts,
            student_sessions,
            left_on="t_inicio",
            right_on="sesion_inicio",
            by="student_id",
            direction="backward",
        )
        merged = merged[
            merged["sesion_fin"].isna() | (merged["t_inicio"] <= merged["sesion_fin"])
        ].copy()
        pieces.append(merged)

    if not pieces:
        return attempts
    return pd.concat(pieces, ignore_index=True)


def build_session_progress(attempts_with_sessions: pd.DataFrame) -> pd.DataFrame:
    if attempts_with_sessions.empty or "session_idx" not in attempts_with_sessions.columns:
        return pd.DataFrame()

    data = attempts_with_sessions.dropna(subset=["session_idx"]).copy()
    if data.empty:
        return pd.DataFrame()

    progress = (
        data.groupby(["student_id", "session_idx"])
        .agg(
            niveles_sesion=("level_name", "nunique"),
            intentos_sesion=("attempt_idx", "count"),
            exitos_sesion=("exito", "sum"),
            estrellas_media_sesion=("num_estrellas", "mean"),
            sesion_inicio=("sesion_inicio", "first"),
            sesion_fin=("sesion_fin", "first"),
        )
        .reset_index()
    )
    progress["intentos_por_nivel_sesion"] = (
        progress["intentos_sesion"] / progress["niveles_sesion"]
    ).round(2)
    progress["tasa_exito_sesion"] = (
        progress["exitos_sesion"] / progress["niveles_sesion"] * 100
    ).round(2)
    progress["estrellas_media_sesion"] = progress["estrellas_media_sesion"].round(2)
    return progress.sort_values(["student_id", "session_idx"], kind="mergesort")


# Orden pedagogico de los bloques de contenidos que usa Articoding, en el
# mismo orden implicito que agrupa `assign_block` (introduccion -> variables
# -> tipos -> operadores -> bucles -> condicionales -> funciones). Se
# duplica aqui como constante explicita, en vez de derivarla de
# `assign_block`, para no tocar esa funcion (ya validada en fases
# anteriores del proyecto).
NAVIGATION_BLOCK_ORDER = (
    "tutorials",
    "variables",
    "types",
    "basic_operators",
    "loops",
    "conditionals",
    "procedures",
)

_LEVEL_ORDER_PATTERN = re.compile(r"^(.+)_(\d+)$")


def infer_curriculum_order(level_names: Any) -> list[str]:
    """Construye el orden de referencia de los niveles a partir del identificador de nivel.

    El orden de referencia esta documentado fuera de las trazas: la Guia
    docente de Articoding define las categorias de contenidos (Introduccion,
    Variables, Tipos de datos, Operadores basicos, Bucles, Condicionales y
    Funciones) y el Solucionario recoge la numeracion y secuencia de los 56
    niveles dentro de cada categoria. `NAVIGATION_BLOCK_ORDER` reproduce ese
    orden de categorias documentado (el mismo que agrupa `assign_block`). El
    identificador de nivel de cada evento (p.ej. "basic_operators_3") es el
    unico dato que las trazas SI incluyen para vincular ese evento con la
    estructura documentada: su prefijo indica la categoria y su sufijo
    numerico, la posicion dentro de ella. Los nombres que no siguen el patrón
    "<bloque>_<numero>", o cuyo prefijo no esta en `NAVIGATION_BLOCK_ORDER`,
    se colocan al final (orden alfabetico) porque no se pueden vincular con
    esa estructura documentada.

    Este análisis se centra en la version progresiva de Articoding (los
    niveles se desbloquean conforme se avanza), que es la disponible para
    este proyecto: en esos datos, cerca del 96% de las transiciones
    observadas ya sigue exactamente este orden.
    """
    unknown_key = len(NAVIGATION_BLOCK_ORDER) + 1

    def sort_key(level_name: str) -> tuple[int, int, str]:
        match = _LEVEL_ORDER_PATTERN.match(level_name)
        if not match:
            return (unknown_key, 0, level_name)
        prefix, number = match.group(1), int(match.group(2))
        try:
            block_index = NAVIGATION_BLOCK_ORDER.index(prefix)
        except ValueError:
            return (len(NAVIGATION_BLOCK_ORDER), 0, level_name)
        return (block_index, number, level_name)

    unique_levels = {name for name in level_names if isinstance(name, str)}
    return sorted(unique_levels, key=sort_key)


def build_navigation_deviation_analysis(
    attempts: pd.DataFrame, top_n_desviaciones: int = 15
) -> dict[str, Any]:
    """Compara la navegacion observada entre niveles con el orden de referencia
    del currículo (`infer_curriculum_order`, documentado en la Guia docente y
    el Solucionario de Articoding) y separa progresion normal de desviaciones
    (saltos hacia delante, retrocesos, repeticiones) y niveles omitidos.

    La secuencia observada de cada alumno se reconstruye por orden
    cronologico de `timestamp` (ver `prepare_events`), que indica cuando
    ocurrio cada interacción; ese orden cronologico es independiente del
    orden de referencia de contenidos y es lo que permite detectar
    desviaciones respecto a el.

    Sobre un análisis previo más simple (conteo de las transiciones más
    frecuentes entre niveles distintos consecutivos) se comprobo que, al
    presentarse los niveles en un orden practicamente fijo, ese conteo
    reproducia casi por completo dicho orden (en los datos disponibles,
    ~96% de las transiciones son progresion normal) y aportaba poca
    información nueva. Esta version separa explicitamente la progresion
    normal de las desviaciones, que son las que pueden resultar de interes.

    Es un análisis EXPLORATORIO y descriptivo, no diagnóstico: una
    desviación (salto, retroceso o repeticion) no se interpreta aqui como
    una dificultad de aprendizaje ni un problema. Puede reflejar exploracion
    voluntaria, revisión deliberada de contenido previo u otras razones
    legitimas. Sirve para localizar casos que pueden merecer una mirada más
    de cerca, no para etiquetarlos automaticamente.

    Definiciones exactas de las tres nociones de "repeticion" que este
    análisis distingue (no son mutuamente excluyentes entre si, salvo la
    primera, que por construccion nunca genera una fila en "transiciones"):

    - "Reintento consecutivo en el mismo nivel": dos intentos seguidos del
      MISMO nivel, sin ningun intento de otro nivel entre medias (p.ej.
      Nivel 6 -> Nivel 6). Se cuenta sobre la secuencia CRUDA de intentos
      (antes de colapsar), no aparece como fila en "transiciones" (que
      colapsa esas repeticiones inmediatas) y es lo que cuenta
      `num_reintentos_consecutivos`.
    - "Vuelta a un nivel anterior" (`tipo == "retroceso"`): la transicion va
      a un nivel con una posicion MENOR en el orden curricular que el nivel
      de origen (p.ej. Nivel 8 -> Nivel 6), con independencia de si ese
      nivel ya se habia intentado antes.
    - "Revisita a un nivel ya intentado" (`es_repeticion`): el nivel de
      destino ya se habia intentado antes en algun punto de la secuencia,
      con independencia de su posicion curricular (p.ej. Nivel 6 -> Nivel 7
      -> Nivel 6). Puede solaparse con "vuelta a un nivel anterior" (una
      vuelta a un nivel ya visitado es ambas cosas a la vez) o no (una
      vuelta a un nivel de posicion anterior nunca antes intentado no es
      revisita). Por eso no deben presentarse como categorías que sumen
      100% entre si; `pct_retroceso_y_revisita` cuantifica ese solape.

    Devuelve un diccionario con:
    - "orden_curriculo": lista de niveles en el orden inferido.
    - "transiciones": una fila por cada cambio de nivel distinto consecutivo
      (colapsando reintentos consecutivos sobre el mismo nivel), con su tipo
      ("progresion_normal", "salto_adelante" -- transicion observada hacia
      un nivel posterior no consecutivo --, "retroceso" o "desconocido" si
      algun nivel no se pudo situar en el orden), la distancia con signo en
      el orden curricular y si el nivel de destino ya se habia visitado
      antes (es_repeticion, "revisita").
    - "resumen_global": porcentajes agregados por tipo, más
      `pct_repeticion` (revisitas), `pct_retroceso_y_revisita` (solape) y
      `total_reintentos_consecutivos` (conteo, no porcentaje, ver arriba).
    - "resumen_alumno": lo mismo desglosado por alumno, más
      `num_reintentos_consecutivos`, `num_repeticiones` (revisitas, conteo)
      y el numero de niveles del currículo que cada alumno no llego a
      intentar.
    - "niveles_omitidos": una fila por cada nivel del currículo observado
      que un alumno concreto no llego a intentar. No implica que el alumno
      "se lo haya saltado": en la version progresiva de Articoding puede
      significar simplemente que ese nivel aun no esta desbloqueado o
      alcanzado para ese alumno.
    - "top_desviaciones": los pares de niveles no correspondientes a
      progresion normal más frecuentes (agregado entre alumnos), pensados
      como punto de partida para la revisión docente, no como conclusion.
    """
    transition_columns = [
        "student_id", "nivel_origen", "nivel_destino", "tipo",
        "distancia_curriculo", "es_repeticion",
    ]
    resumen_alumno_columns = [
        "student_id", "num_transiciones", "pct_progresion_normal",
        "pct_salto_adelante", "pct_retroceso", "pct_desconocido",
        "num_reintentos_consecutivos", "num_repeticiones",
        "num_niveles_omitidos", "pct_niveles_omitidos",
    ]
    empty_result = {
        "orden_curriculo": [],
        "transiciones": pd.DataFrame(columns=transition_columns),
        "resumen_global": {},
        "resumen_alumno": pd.DataFrame(columns=resumen_alumno_columns),
        "niveles_omitidos": pd.DataFrame(columns=["student_id", "level_name"]),
        "top_desviaciones": pd.DataFrame(columns=["nivel_origen", "nivel_destino", "tipo", "veces"]),
    }
    if attempts.empty:
        return empty_result

    orden_curriculo = infer_curriculum_order(attempts["level_name"].dropna().unique().tolist())
    if not orden_curriculo:
        return empty_result
    posicion = {level: idx for idx, level in enumerate(orden_curriculo)}
    todos_los_niveles = set(orden_curriculo)

    ordered = attempts.sort_values(["student_id", "t_inicio"], kind="mergesort")
    transition_rows: list[dict[str, Any]] = []
    omitted_rows: list[dict[str, Any]] = []
    filas_resumen_alumno: list[dict[str, Any]] = []

    for student_id, student_attempts in ordered.groupby("student_id", sort=False):
        secuencia_cruda = student_attempts["level_name"].tolist()
        colapsada = _collapse_consecutive(secuencia_cruda)
        secuencia = [level for level, _ in colapsada]
        # "Reintento consecutivo en el mismo nivel": intentos seguidos del
        # mismo nivel, sin otro nivel entre medias; se mide en la secuencia
        # CRUDA (antes de colapsar) y por eso no genera fila en
        # "transiciones", que colapsa justamente estas repeticiones.
        reintentos_consecutivos_alumno = sum(count - 1 for _, count in colapsada if count > 1)

        tipos_alumno: list[str] = []
        repeticiones_alumno = 0
        vistos: set[str] = set()
        for origen, destino in zip(secuencia, secuencia[1:]):
            vistos.add(origen)
            pos_origen = posicion.get(origen)
            pos_destino = posicion.get(destino)
            if pos_origen is None or pos_destino is None:
                tipo, distancia = "desconocido", None
            else:
                distancia = pos_destino - pos_origen
                if distancia == 1:
                    tipo = "progresion_normal"
                elif distancia > 1:
                    tipo = "salto_adelante"
                else:
                    tipo = "retroceso"
            es_repeticion = destino in vistos
            tipos_alumno.append(tipo)
            repeticiones_alumno += int(es_repeticion)
            transition_rows.append(
                {
                    "student_id": student_id,
                    "nivel_origen": origen,
                    "nivel_destino": destino,
                    "tipo": tipo,
                    "distancia_curriculo": distancia,
                    "es_repeticion": es_repeticion,
                }
            )

        omitidos_alumno = todos_los_niveles - set(secuencia)
        for nivel in omitidos_alumno:
            omitted_rows.append({"student_id": student_id, "level_name": nivel})

        total_alumno = len(tipos_alumno)
        num_omitidos = len(omitidos_alumno)
        filas_resumen_alumno.append(
            {
                "student_id": student_id,
                "num_transiciones": total_alumno,
                "pct_progresion_normal": (
                    round(100 * tipos_alumno.count("progresion_normal") / total_alumno, 2)
                    if total_alumno else None
                ),
                "pct_salto_adelante": (
                    round(100 * tipos_alumno.count("salto_adelante") / total_alumno, 2)
                    if total_alumno else None
                ),
                "pct_retroceso": (
                    round(100 * tipos_alumno.count("retroceso") / total_alumno, 2)
                    if total_alumno else None
                ),
                "pct_desconocido": (
                    round(100 * tipos_alumno.count("desconocido") / total_alumno, 2)
                    if total_alumno else None
                ),
                "num_reintentos_consecutivos": reintentos_consecutivos_alumno,
                "num_repeticiones": repeticiones_alumno,
                "num_niveles_omitidos": num_omitidos,
                "pct_niveles_omitidos": round(100 * num_omitidos / len(orden_curriculo), 2),
            }
        )

    transiciones = pd.DataFrame(transition_rows, columns=transition_columns)
    niveles_omitidos = (
        pd.DataFrame(omitted_rows, columns=["student_id", "level_name"])
        .sort_values(["student_id", "level_name"], kind="mergesort")
        .reset_index(drop=True)
    )
    resumen_alumno = (
        pd.DataFrame(filas_resumen_alumno, columns=resumen_alumno_columns)
        .sort_values("student_id", kind="mergesort")
        .reset_index(drop=True)
    )

    if transiciones.empty:
        resumen_global: dict[str, Any] = {}
        top_desviaciones = pd.DataFrame(columns=["nivel_origen", "nivel_destino", "tipo", "veces"])
    else:
        total = len(transiciones)
        conteos = transiciones["tipo"].value_counts()
        retroceso_y_revisita = int(
            (transiciones["tipo"].eq("retroceso") & transiciones["es_repeticion"]).sum()
        )
        resumen_global = {
            "total_transiciones": int(total),
            "pct_progresion_normal": float(round(100 * conteos.get("progresion_normal", 0) / total, 2)),
            "pct_salto_adelante": float(round(100 * conteos.get("salto_adelante", 0) / total, 2)),
            "pct_retroceso": float(round(100 * conteos.get("retroceso", 0) / total, 2)),
            "pct_desconocido": float(round(100 * conteos.get("desconocido", 0) / total, 2)),
            "pct_repeticion": float(round(100 * transiciones["es_repeticion"].sum() / total, 2)),
            # Solape entre "vuelta a un nivel anterior" y "revisita": no son
            # categorías mutuamente excluyentes (ver docstring de esta funcion).
            "pct_retroceso_y_revisita": float(round(100 * retroceso_y_revisita / total, 2)),
            "total_reintentos_consecutivos": int(resumen_alumno["num_reintentos_consecutivos"].sum()),
        }

        desviaciones = transiciones[transiciones["tipo"] != "progresion_normal"]
        top_desviaciones = (
            desviaciones.groupby(["nivel_origen", "nivel_destino", "tipo"])
            .size()
            .reset_index(name="veces")
            .sort_values("veces", ascending=False)
            .head(top_n_desviaciones)
            .reset_index(drop=True)
        )

    return {
        "orden_curriculo": orden_curriculo,
        "transiciones": transiciones,
        "resumen_global": resumen_global,
        "resumen_alumno": resumen_alumno,
        "niveles_omitidos": niveles_omitidos,
        "top_desviaciones": top_desviaciones,
    }


def build_non_consecutive_transition_audit(attempts_with_sessions: pd.DataFrame) -> pd.DataFrame:
    """Tabla de auditoria tecnica de las transiciones hacia un nivel posterior no consecutivo.

    En la version progresiva de Articoding los niveles se desbloquean
    conforme se avanza, asi que estas transiciones ("salto_adelante" en
    `build_navigation_deviation_analysis") NO deben presentarse como "el
    alumno se salto niveles": pueden deberse, por ejemplo, a eventos
    intermedios no registrados, a que la captura de datos empezara con el
    alumno ya en progreso, a una reconstruccion de sesiones imperfecta, o a
    particularidades de desbloqueo no documentadas aqui. Esta funcion NO
    concluye una causa: reune, caso a caso, los datos disponibles
    (posiciones curriculares, niveles intermedios, marcas de tiempo, sesion
    y si hay eventos intermedios registrados) para que la revisión
    docente/tecnica decida.

    Requiere `attempts_with_sessions` (ver `assign_attempts_to_sessions`),
    no el `attempts` simple: usa `session_idx` para saber si el evento de
    destino es el primer evento registrado de su sesión. Si esas columnas
    no estan presentes, las columnas de sesion quedan vacias pero el resto
    de la auditoria se calcula igual.
    """
    columns = [
        "student_id", "nivel_origen", "posicion_origen", "nivel_destino", "posicion_destino",
        "niveles_intermedios", "sesion_origen", "sesion_destino",
        "t_origen", "t_destino", "diferencia_minutos",
        "intermedios_con_evento_registrado", "es_primer_evento_de_su_sesion",
        "posible_explicacion_tecnica",
    ]
    if attempts_with_sessions.empty:
        return pd.DataFrame(columns=columns)

    orden_curriculo = infer_curriculum_order(
        attempts_with_sessions["level_name"].dropna().unique().tolist()
    )
    if not orden_curriculo:
        return pd.DataFrame(columns=columns)
    posicion = {level: idx for idx, level in enumerate(orden_curriculo)}
    has_session_info = "session_idx" in attempts_with_sessions.columns

    ordered = attempts_with_sessions.sort_values(["student_id", "t_inicio"], kind="mergesort")
    rows: list[dict[str, Any]] = []

    for student_id, student_attempts in ordered.groupby("student_id", sort=False):
        niveles_intentados_alumno = set(student_attempts["level_name"])
        primer_evento_por_sesion: dict[Any, Any] = {}
        if has_session_info:
            primer_evento_por_sesion = (
                student_attempts.dropna(subset=["session_idx"])
                .groupby("session_idx")["t_inicio"]
                .min()
                .to_dict()
            )

        run_id = (student_attempts["level_name"] != student_attempts["level_name"].shift()).cumsum()
        primeras_filas = student_attempts.groupby(run_id).first().reset_index(drop=True)

        for idx in range(len(primeras_filas) - 1):
            origen_row = primeras_filas.iloc[idx]
            destino_row = primeras_filas.iloc[idx + 1]
            origen, destino = origen_row["level_name"], destino_row["level_name"]
            pos_origen = posicion.get(origen)
            pos_destino = posicion.get(destino)
            if pos_origen is None or pos_destino is None or pos_destino - pos_origen <= 1:
                continue

            intermedios = orden_curriculo[pos_origen + 1 : pos_destino]
            intermedios_con_evento = any(nivel in niveles_intentados_alumno for nivel in intermedios)

            sesion_destino = destino_row.get("session_idx") if has_session_info else None
            primer_evento_sesion = primer_evento_por_sesion.get(sesion_destino)
            es_primer_evento = bool(
                pd.notna(primer_evento_sesion) and destino_row["t_inicio"] == primer_evento_sesion
            )

            diferencia_minutos = None
            if pd.notna(origen_row["t_inicio"]) and pd.notna(destino_row["t_inicio"]):
                diferencia_minutos = round(
                    (destino_row["t_inicio"] - origen_row["t_inicio"]).total_seconds() / 60, 2
                )

            explicaciones = []
            if not intermedios_con_evento:
                explicaciones.append(
                    "no hay eventos registrados de este alumno en los niveles intermedios del orden documentado"
                )
            else:
                explicaciones.append(
                    "hay eventos registrados de este alumno en algun nivel intermedio, pero no de "
                    "forma consecutiva en la secuencia observada"
                )
            if es_primer_evento:
                explicaciones.append(
                    "el evento de destino es el primer evento registrado de su sesión (la captura "
                    "podria haber empezado con el alumno ya en progreso)"
                )
            if idx == 0:
                explicaciones.append(
                    "el nivel de origen es el primer nivel con actividad registrada de este alumno"
                )

            rows.append(
                {
                    "student_id": student_id,
                    "nivel_origen": origen,
                    "posicion_origen": pos_origen,
                    "nivel_destino": destino,
                    "posicion_destino": pos_destino,
                    "niveles_intermedios": ", ".join(intermedios),
                    "sesion_origen": origen_row.get("session_idx") if has_session_info else None,
                    "sesion_destino": sesion_destino,
                    "t_origen": origen_row["t_inicio"],
                    "t_destino": destino_row["t_inicio"],
                    "diferencia_minutos": diferencia_minutos,
                    "intermedios_con_evento_registrado": intermedios_con_evento,
                    "es_primer_evento_de_su_sesion": es_primer_evento,
                    "posible_explicacion_tecnica": "; ".join(explicaciones),
                }
            )

    return pd.DataFrame(rows, columns=columns)


def _collapse_consecutive(values: list[Any]) -> list[tuple[Any, int]]:
    collapsed: list[tuple[Any, int]] = []
    for value in values:
        if collapsed and collapsed[-1][0] == value:
            collapsed[-1] = (value, collapsed[-1][1] + 1)
        else:
            collapsed.append((value, 1))
    return collapsed


def build_retry_streaks(attempts: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Calcula la racha maxima de intentos fallidos consecutivos por alumno y nivel.

    Complementa el conteo simple de intentos: dos alumnos con el mismo numero
    de intentos pueden tener patrones muy distintos (fallos seguidos de un
    acierto frente a fallos intercalados con aciertos parciales).
    """
    columns = ["student_id", "level_name", "num_intentos", "racha_maxima_fallos", "superado"]
    if attempts.empty:
        return pd.DataFrame(columns=columns)

    ordered = attempts.sort_values(
        ["student_id", "level_name", "attempt_idx"], kind="mergesort"
    )
    rows: list[dict[str, Any]] = []
    for (student_id, level_name), group in ordered.groupby(
        ["student_id", "level_name"], sort=False
    ):
        exitos = group["exito"].fillna(False).tolist()
        racha = 0
        racha_maxima = 0
        for exito in exitos:
            if exito:
                racha = 0
            else:
                racha += 1
                racha_maxima = max(racha_maxima, racha)
        rows.append(
            {
                "student_id": student_id,
                "level_name": level_name,
                "num_intentos": len(exitos),
                "racha_maxima_fallos": racha_maxima,
                "superado": bool(any(exitos)),
            }
        )

    if not rows:
        return pd.DataFrame(columns=columns)

    return (
        pd.DataFrame(rows)
        .sort_values(["racha_maxima_fallos", "num_intentos"], ascending=[False, False])
        .head(top_n)
        .reset_index(drop=True)
    )


def build_student_summary(per_level: pd.DataFrame) -> pd.DataFrame:
    resumen = (
        per_level.groupby("student_id")
        .agg(
            niveles_intentados=("level_name", "nunique"),
            niveles_superados=("superado", "sum"),
            intentos_totales=("num_intentos", "sum"),
            niveles_superados_a_la_primera=("a_la_primera", "sum"),
        )
        .reset_index()
    )
    resumen["pct_superados"] = (
        resumen["niveles_superados"] / resumen["niveles_intentados"] * 100
    ).round(2)
    resumen["pct_superados_a_la_primera"] = (
        resumen["niveles_superados_a_la_primera"] / resumen["niveles_intentados"] * 100
    ).round(2)
    resumen["intentos_por_nivel"] = (
        resumen["intentos_totales"] / resumen["niveles_intentados"]
    ).round(2)
    return resumen.sort_values(
        ["niveles_superados", "pct_superados", "intentos_totales"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def build_student_clustering(
    resumen_alumno: pd.DataFrame, random_state: int = 42
) -> dict[str, Any] | None:
    """Agrupa alumnos con KMeans sobre progreso, fluidez y esfuerzo.

    `random_state` tiene el mismo valor por defecto (42) que se usaba de
    forma fija antes de exponerlo como parametro, asi que ninguna llamada
    existente (app, notebook, tests) cambia de comportamiento. Se expone
    unicamente para permitir el análisis de sensibilidad a la semilla en
    `src/sensitivity.py`, sin duplicar esta funcion.
    """
    variables = [
        "pct_superados",
        "pct_superados_a_la_primera",
        "intentos_por_nivel",
    ]
    required_columns = {"student_id", *variables}
    if resumen_alumno.empty or not required_columns.issubset(resumen_alumno.columns):
        return None

    data = resumen_alumno[["student_id", *variables]].dropna().copy()
    if data.shape[0] < 3:
        return None

    X = data[variables].astype(float)
    X_scaled = StandardScaler().fit_transform(X)

    k_maximo = min(4, data.shape[0] - 1)
    resultados = []

    for k in range(2, k_maximo + 1):
        try:
            modelo = KMeans(n_clusters=k, random_state=random_state, n_init=20)
            etiquetas = modelo.fit_predict(X_scaled)
            if len(set(etiquetas)) < 2:
                continue
            silhouette = silhouette_score(X_scaled, etiquetas)
        except ValueError:
            continue

        resultados.append(
            {
                "numero_clusters": k,
                "silhouette": float(silhouette),
                "inercia": float(modelo.inertia_),
            }
        )

    if not resultados:
        return None

    resultados_df = pd.DataFrame(resultados)
    k_elegido = int(
        resultados_df.sort_values(
            ["silhouette", "numero_clusters"],
            ascending=[False, True],
        )["numero_clusters"].iloc[0]
    )

    modelo_final = KMeans(n_clusters=k_elegido, random_state=random_state, n_init=20)
    etiquetas_finales = modelo_final.fit_predict(X_scaled)
    if len(set(etiquetas_finales)) < 2:
        return None

    datos_cluster = data.copy()
    datos_cluster["cluster"] = etiquetas_finales
    datos_cluster["silhouette_individual"] = silhouette_samples(
        X_scaled,
        etiquetas_finales,
    )

    centroides_originales = StandardScaler().fit(X).inverse_transform(
        modelo_final.cluster_centers_
    )
    centroides_df = pd.DataFrame(centroides_originales, columns=variables)
    centroides_df["cluster"] = range(k_elegido)
    centroides_df = centroides_df[["cluster", *variables]].round(2)

    resumen_clusters = (
        datos_cluster.groupby("cluster")
        .agg(
            numero_alumnos=("student_id", "nunique"),
            pct_superados_media=("pct_superados", "mean"),
            pct_superados_mediana=("pct_superados", "median"),
            pct_a_la_primera_media=("pct_superados_a_la_primera", "mean"),
            pct_a_la_primera_mediana=("pct_superados_a_la_primera", "median"),
            intentos_por_nivel_media=("intentos_por_nivel", "mean"),
            intentos_por_nivel_mediana=("intentos_por_nivel", "median"),
        )
        .round(2)
        .reset_index()
    )

    distancias = modelo_final.transform(X_scaled)
    distancias_df = pd.DataFrame(
        distancias,
        columns=[f"distancia_cluster_{i}" for i in range(k_elegido)],
    )
    distancias_df["student_id"] = datos_cluster["student_id"].values
    distancias_df["cluster_asignado"] = datos_cluster["cluster"].values
    distancias_df["distancia_asignada"] = [
        distancias[i, cluster]
        for i, cluster in enumerate(distancias_df["cluster_asignado"])
    ]
    distancias_df["distancia_segundo_cluster"] = [
        sorted(fila)[1]
        for fila in distancias
    ]
    distancias_df["diferencia_distancias"] = (
        distancias_df["distancia_segundo_cluster"]
        - distancias_df["distancia_asignada"]
    )
    distancias_df["margen_relativo"] = (
        (
            distancias_df["distancia_segundo_cluster"]
            - distancias_df["distancia_asignada"]
        )
        /
        (
            distancias_df["distancia_segundo_cluster"]
            + distancias_df["distancia_asignada"]
        )
    )

    silhouette_global = resultados_df.loc[
        resultados_df["numero_clusters"].eq(k_elegido),
        "silhouette",
    ].iloc[0]

    return {
        "variables_usadas": variables,
        "numero_clusters_modelo": k_elegido,
        "silhouette_global_modelo": round(float(silhouette_global), 3),
        "resultados_cluster": resultados_df.round(3),
        "resultado_clustering": datos_cluster.round(3),
        "centroides": centroides_df,
        "resumen_clusters": resumen_clusters,
        "distancias": distancias_df.round(3),
    }


def build_level_summary(per_level: pd.DataFrame) -> pd.DataFrame:
    resumen = (
        per_level.groupby("level_name")
        .agg(
            alumnos=("student_id", "nunique"),
            bloque=("bloque", "first"),
            intentos_mediana=("num_intentos", "median"),
            tasa_exito=("superado", "mean"),
            pct_a_la_primera=("a_la_primera", "mean"),
        )
        .reset_index()
    )
    resumen["intentos_mediana"] = resumen["intentos_mediana"].round(2)
    resumen["tasa_exito_pct"] = (resumen["tasa_exito"] * 100).round(2)
    resumen["pct_a_la_primera_pct"] = (resumen["pct_a_la_primera"] * 100).round(2)
    return resumen.sort_values(["intentos_mediana", "tasa_exito_pct"], ascending=[False, True])


def build_block_summary(per_level: pd.DataFrame) -> pd.DataFrame:
    resumen = (
        per_level.groupby("bloque")
        .agg(
            alumnos=("student_id", "nunique"),
            niveles=("level_name", "nunique"),
            intentos_mediana=("num_intentos", "median"),
            tasa_exito=("superado", "mean"),
            pct_a_la_primera=("a_la_primera", "mean"),
        )
        .reset_index()
    )
    resumen["intentos_mediana"] = resumen["intentos_mediana"].round(2)
    resumen["tasa_exito_pct"] = (resumen["tasa_exito"] * 100).round(2)
    resumen["pct_a_la_primera_pct"] = (resumen["pct_a_la_primera"] * 100).round(2)
    return resumen.sort_values(["intentos_mediana", "tasa_exito_pct"], ascending=[False, True])


def add_attempt_quality(attempts: pd.DataFrame) -> pd.DataFrame:
    attempts = attempts.copy()
    attempts["extensions"] = attempts["result"].apply(_extensions)
    attempts["steps"] = attempts["extensions"].apply(lambda x: x.get("steps"))
    attempts["minimum_steps"] = attempts["extensions"].apply(lambda x: x.get("minimum_steps"))
    attempts["special_block"] = attempts["extensions"].apply(lambda x: x.get("special_block"))
    attempts["no_hanging_code"] = attempts["extensions"].apply(lambda x: x.get("no_hanging_code"))

    has_quality = attempts["extensions"].apply(
        lambda x: any(key in x for key in ("minimum_steps", "special_block", "no_hanging_code"))
    )
    attempts["num_estrellas"] = pd.NA
    attempts.loc[has_quality, "num_estrellas"] = (
        attempts.loc[has_quality, "minimum_steps"].map(lambda value: bool(value)).astype(int)
        + attempts.loc[has_quality, "special_block"].map(lambda value: bool(value)).astype(int)
        + attempts.loc[has_quality, "no_hanging_code"].map(lambda value: bool(value)).astype(int)
    )
    attempts["num_estrellas"] = pd.to_numeric(attempts["num_estrellas"], errors="coerce")
    attempts["steps"] = pd.to_numeric(attempts["steps"], errors="coerce")
    attempts["score_raw"] = attempts["result"].apply(
        lambda x: _dig(x, "score", "raw") if isinstance(x, dict) else None
    )
    return attempts


def build_quality_summary(attempts: pd.DataFrame, df_levels: pd.DataFrame) -> dict[str, float | None]:
    level_results = attempts[
        attempts["exito"].eq(True) & attempts["num_estrellas"].notna()
    ].copy()

    if level_results.empty:
        return {
            "media_estrellas": None,
            "pct_3_estrellas": None,
            "mediana_pasos": None,
            "soluciones_con_calidad": 0,
        }

    return {
        "media_estrellas": round(float(level_results["num_estrellas"].mean()), 2),
        "pct_3_estrellas": round(float((level_results["num_estrellas"] == 3).mean() * 100), 2),
        "mediana_pasos": round(float(level_results["steps"].median()), 2),
        "soluciones_con_calidad": int(level_results.shape[0]),
    }


def build_quality_by_block(attempts: pd.DataFrame, min_levels: int = 2) -> pd.DataFrame:
    data = attempts[attempts["exito"].eq(True) & attempts["num_estrellas"].notna()].copy()
    if data.empty:
        return pd.DataFrame(
            columns=[
                "bloque",
                "niveles_con_estrellas",
                "estrellas_media_bloque",
                "pct_3_estrellas_bloque",
                "pasos_mediana_bloque",
            ]
        )

    summary = (
        data.groupby("bloque")
        .agg(
            niveles_con_estrellas=("level_name", "nunique"),
            estrellas_media_bloque=("num_estrellas", "mean"),
            pct_3_estrellas_bloque=("num_estrellas", lambda s: (s == 3).mean() * 100),
            pasos_mediana_bloque=("steps", "median"),
        )
        .reset_index()
    )
    summary = summary[summary["niveles_con_estrellas"] >= min_levels].copy()
    summary["estrellas_media_bloque"] = summary["estrellas_media_bloque"].round(2)
    summary["pct_3_estrellas_bloque"] = summary["pct_3_estrellas_bloque"].round(2)
    summary["pasos_mediana_bloque"] = summary["pasos_mediana_bloque"].round(2)
    return summary


def build_quality_block_signals(quality_by_block: pd.DataFrame | None, k: int = 3) -> dict[str, list[dict[str, Any]]]:
    if quality_by_block is None or quality_by_block.empty:
        return {"mejor_calidad": [], "peor_calidad": []}

    # La mediana de pasos NO interviene en la clasificación de calidad (revisión
    # manual del localhost): no hay un número de pasos óptimo o mínimo documentado
    # fuera de las trazas contra el que comparar, así que ordenar por ella podía
    # sugerir una referencia de eficiencia que este proyecto no puede validar.
    # Se mantiene en la tabla devuelta como dato informativo (informe técnico),
    # pero solo estrellas y % con 3 estrellas deciden el orden.
    columns = [
        "bloque",
        "niveles_con_estrellas",
        "estrellas_media_bloque",
        "pct_3_estrellas_bloque",
        "pasos_mediana_bloque",
    ]
    best = (
        quality_by_block.sort_values(
            ["estrellas_media_bloque", "pct_3_estrellas_bloque"],
            ascending=[False, False],
        )
        .head(k)[columns]
        .to_dict(orient="records")
    )
    best_blocks = {item["bloque"] for item in best}
    worst = (
        quality_by_block[~quality_by_block["bloque"].isin(best_blocks)]
        .sort_values(
            ["estrellas_media_bloque", "pct_3_estrellas_bloque"],
            ascending=[True, True],
        )
        .head(k)[columns]
        .to_dict(orient="records")
    )
    return {"mejor_calidad": best, "peor_calidad": worst}


def build_block_facts(
    resumen_bloque: pd.DataFrame,
    quality_by_block: pd.DataFrame | None,
    k: int = 3,
) -> list[dict[str, Any]]:
    """Hechos de bloque FUSIONADOS por nombre canónico: cada bloque aparece una

    única vez, con todas sus cifras disponibles (repetición/superación y,
    si hay muestra suficiente, calidad) y todos sus motivos de inclusión
    juntos.

    Corrige un error demostrado en la revisión manual: antes,
    `build_qualitative_evidence_clase` construía por separado una entrada
    de "Bloque: Condicionales" a partir de `bloques_dificiles` (repetición)
    y otra a partir de `bloques_peor_calidad` (calidad), cada una con cifras
    y motivo distintos. Con la misma entidad repetida dos veces, Ollama
    combinó datos de una entrada con el motivo de la otra (p.ej. atribuyó
    "3 estrellas"/calidad alta a Condicionales usando una cifra que en
    realidad era la tasa de éxito global del grupo). Aquí se recorre
    SIEMPRE `resumen_bloque` (todos los bloques con actividad, ya agregado
    de forma determinista por `build_block_summary`) como única fuente de
    bloques, y se le añaden, cuando existen, las cifras de calidad de
    `quality_by_block` (`build_quality_by_block`) por nombre de bloque: así
    cada cifra queda etiquetada con su propia procedencia (repetición o
    calidad) dentro de UNA sola entrada por bloque.

    Completamente dinámico: no depende de qué bloques o cuántos existan
    (se adapta si el catálogo curricular cambia); `k` es el único parámetro
    de selección (top-k por criterio), configurable, nunca un identificador
    concreto del conjunto de datos actual.
    """
    if resumen_bloque is None or resumen_bloque.empty:
        return []

    calidad_por_bloque: dict[str, dict[str, float]] = {}
    peor_calidad_nombres: set[str] = set()
    if quality_by_block is not None and not quality_by_block.empty:
        for _, row in quality_by_block.iterrows():
            calidad_por_bloque[str(row["bloque"])] = {
                "estrellas_media_bloque": float(row["estrellas_media_bloque"]),
                "pct_3_estrellas_bloque": float(row["pct_3_estrellas_bloque"]),
            }
        peor_calidad_nombres = set(
            quality_by_block.sort_values(
                ["estrellas_media_bloque", "pct_3_estrellas_bloque"],
                ascending=[True, True],
            )
            .head(k)["bloque"]
        )

    dificiles_nombres = set(
        resumen_bloque.sort_values(
            ["intentos_mediana", "tasa_exito_pct"], ascending=[False, True]
        ).head(k)["bloque"]
    )
    faciles_nombres = set(
        resumen_bloque.sort_values(
            ["intentos_mediana", "tasa_exito_pct"], ascending=[True, False]
        ).head(k)["bloque"]
    )

    seleccionados = dificiles_nombres | faciles_nombres | peor_calidad_nombres
    facts: list[dict[str, Any]] = []
    for _, row in resumen_bloque.iterrows():
        bloque = str(row["bloque"])
        if bloque not in seleccionados:
            continue
        motivos: list[str] = []
        if bloque in dificiles_nombres:
            motivos.append("bloque con mayor repetición de intentos del grupo")
        if bloque in faciles_nombres:
            motivos.append("bloque con mayor fluidez del grupo (pocos intentos)")
        if bloque in peor_calidad_nombres:
            motivos.append("bloque con menor calidad relativa de soluciones del grupo")
        fact: dict[str, Any] = {
            "bloque": bloque,
            "intentos_mediana": float(row["intentos_mediana"]),
            "tasa_exito_pct": float(row["tasa_exito_pct"]),
            "motivos": motivos,
        }
        if bloque in calidad_por_bloque:
            fact.update(calidad_por_bloque[bloque])
        facts.append(fact)

    facts.sort(key=lambda item: item["bloque"])
    return facts


def build_session_summary(
    sessions: pd.DataFrame | None,
    session_progress: pd.DataFrame | None,
) -> dict[str, float | int | None]:
    result: dict[str, float | int | None] = {
        "sesiones_detectadas": 0,
        "duracion_mediana_sesion_min": None,
        "mejora_media_intentos": None,
        "mejora_media_estrellas": None,
    }
    if sessions is not None and not sessions.empty:
        result["sesiones_detectadas"] = int(sessions.shape[0])
        durations = sessions["duracion_sesion_min"].dropna()
        durations = durations[durations >= 0]
        if not durations.empty:
            result["duracion_mediana_sesion_min"] = round(float(durations.median()), 2)

    if session_progress is None or session_progress.empty:
        return result

    intent_improvements: list[float] = []
    star_improvements: list[float] = []
    for _, rows in session_progress.groupby("student_id", sort=False):
        rows = rows.sort_values("session_idx", kind="mergesort")
        if rows.shape[0] < 2:
            continue
        first = rows.iloc[0]
        last = rows.iloc[-1]
        if pd.notna(first["intentos_por_nivel_sesion"]) and pd.notna(last["intentos_por_nivel_sesion"]):
            intent_improvements.append(
                float(first["intentos_por_nivel_sesion"] - last["intentos_por_nivel_sesion"])
            )
        if pd.notna(first["estrellas_media_sesion"]) and pd.notna(last["estrellas_media_sesion"]):
            star_improvements.append(
                float(last["estrellas_media_sesion"] - first["estrellas_media_sesion"])
            )

    if intent_improvements:
        result["mejora_media_intentos"] = round(float(sum(intent_improvements) / len(intent_improvements)), 2)
    if star_improvements:
        result["mejora_media_estrellas"] = round(float(sum(star_improvements) / len(star_improvements)), 2)
    return result


def build_student_evolution(
    student_id: str,
    session_progress: pd.DataFrame | None,
) -> dict[str, float | int | None]:
    result: dict[str, float | int | None] = {
        "sesiones_detectadas": 0,
        "mejora_intentos": None,
        "mejora_estrellas": None,
    }
    if session_progress is None or session_progress.empty:
        return result

    rows = session_progress[session_progress["student_id"].eq(student_id)].sort_values(
        "session_idx", kind="mergesort"
    )
    result["sesiones_detectadas"] = int(rows.shape[0])
    if rows.shape[0] < 2:
        return result

    first = rows.iloc[0]
    last = rows.iloc[-1]
    if pd.notna(first["intentos_por_nivel_sesion"]) and pd.notna(last["intentos_por_nivel_sesion"]):
        result["mejora_intentos"] = round(
            float(first["intentos_por_nivel_sesion"] - last["intentos_por_nivel_sesion"]), 2
        )
    if pd.notna(first["estrellas_media_sesion"]) and pd.notna(last["estrellas_media_sesion"]):
        result["mejora_estrellas"] = round(
            float(last["estrellas_media_sesion"] - first["estrellas_media_sesion"]), 2
        )
    return result


def classify_learning_profile(
    student_row: pd.Series,
    resumen_alumno: pd.DataFrame,
    evolution: dict[str, float | int | None],
) -> str:
    pct_superados = float(student_row["pct_superados"])
    attempts_per_level = float(student_row["intentos_por_nivel"])
    class_median = float(resumen_alumno["intentos_por_nivel"].median())

    if pct_superados < 80:
        return "perfil que puede necesitar apoyo"
    if pct_superados >= 100 and attempts_per_level <= class_median:
        return "perfil eficiente"
    if pct_superados >= 100 and attempts_per_level > class_median:
        return "perfil persistente"
    return "perfil estable"


def build_support_ahp_weights() -> dict[str, Any]:
    criteria = [
        "bajo_progreso",
        "muchos_intentos",
        "baja_fluidez",
        "tiene_pendientes",
    ]
    labels = {
        "bajo_progreso": "Progreso por debajo de la media",
        "muchos_intentos": "Más intentos que la mediana",
        "baja_fluidez": "Menos niveles al primer intento",
        "tiene_pendientes": "Niveles pendientes",
    }
    matrix = np.array(
        [
            [1, 1, 2, 3],
            [1, 1, 2, 2],
            [1 / 2, 1 / 2, 1, 2],
            [1 / 3, 1 / 2, 1 / 2, 1],
        ],
        dtype=float,
    )
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    principal_index = int(np.argmax(eigenvalues.real))
    principal_value = float(eigenvalues[principal_index].real)
    weights_raw = np.abs(eigenvectors[:, principal_index].real)
    weights_normalized = weights_raw / weights_raw.sum()
    weights = {
        criterion: round(float(weight), 3)
        for criterion, weight in zip(criteria, weights_normalized)
    }

    n = len(criteria)
    consistency_index = (principal_value - n) / (n - 1)
    random_index = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90}.get(n, 1.12)
    consistency_ratio = 0.0 if random_index == 0 else consistency_index / random_index

    matrix_rows = []
    for row_label, row_values in zip(criteria, matrix):
        row = {"criterio": labels[row_label]}
        for column_label, value in zip(criteria, row_values):
            row[labels[column_label]] = round(float(value), 3)
        matrix_rows.append(row)

    return {
        "criterios": criteria,
        "etiquetas": labels,
        "pesos": weights,
        "pesos_tabla": [
            {
                "indicador": labels[criterion],
                "peso": weights[criterion],
            }
            for criterion in criteria
        ],
        "matriz_comparacion": matrix_rows,
        "lambda_max": round(principal_value, 3),
        "indice_consistencia": round(float(consistency_index), 3),
        "ratio_consistencia": round(float(consistency_ratio), 3),
        "consistente": bool(consistency_ratio < 0.10),
    }


def normalize_support_weights(weights: dict[str, float] | None) -> dict[str, float]:
    default_weights = build_support_ahp_weights()["pesos"]
    if not weights:
        return default_weights
    cleaned = {
        criterion: max(float(weights.get(criterion, 0.0)), 0.0)
        for criterion in default_weights
    }
    total = sum(cleaned.values())
    if total <= 0:
        return default_weights
    return {
        criterion: round(value / total, 3)
        for criterion, value in cleaned.items()
    }


def build_support_signal_dataset(
    resumen_alumno: pd.DataFrame,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    columns = [
        "student_id",
        "pct_superados",
        "pct_superados_a_la_primera",
        "intentos_por_nivel",
        "niveles_pendientes",
        "bajo_progreso",
        "muchos_intentos",
        "baja_fluidez",
        "tiene_pendientes",
        "senal_apoyo_score",
        "senal_apoyo",
        "prioridad_apoyo",
        "motivo",
        "referencia_pct_superados_grupo",
    ]
    if resumen_alumno.empty:
        return pd.DataFrame(columns=columns)

    data = resumen_alumno.copy()
    data["niveles_pendientes"] = (
        data["niveles_intentados"] - data["niveles_superados"]
    ).clip(lower=0)

    pct_mean = float(data["pct_superados"].mean())
    first_try_mean = float(data["pct_superados_a_la_primera"].mean())
    attempts_median = float(data["intentos_por_nivel"].median())

    data["bajo_progreso"] = data["pct_superados"] < pct_mean
    data["muchos_intentos"] = data["intentos_por_nivel"] > attempts_median
    data["baja_fluidez"] = data["pct_superados_a_la_primera"] < first_try_mean
    data["tiene_pendientes"] = data["niveles_pendientes"] > 0
    # Referencia del grupo para el porcentaje de niveles superados (sección
    # 3, revisión manual): se guarda como columna, con el mismo valor que
    # decide `bajo_progreso`, para que `qualitative_support_reasons` pueda
    # mostrar la evidencia cuantitativa exacta sin recalcularla por su
    # cuenta (una única fuente de verdad) y para que se actualice sola al
    # cargar más alumnos (se recalcula en cada llamada a partir de
    # `resumen_alumno`, nunca un valor fijo).
    data["referencia_pct_superados_grupo"] = round(pct_mean, 2)

    weights = normalize_support_weights(weights)
    data["senal_apoyo_score"] = sum(
        data[column].astype(float) * weight for column, weight in weights.items()
    ).round(2)
    data["senal_apoyo"] = data["senal_apoyo_score"] >= 0.50
    data["prioridad_apoyo"] = data["senal_apoyo_score"].map(
        lambda score: "alta" if score >= 0.50 else ("media" if score >= 0.30 else "baja")
    )

    def explain(row: pd.Series) -> str:
        reasons = []
        if row["bajo_progreso"]:
            reasons.append(
                f"porcentaje de niveles superados por debajo de la media "
                f"({_format_es_decimal(row['pct_superados'])} % frente al {round(pct_mean, 2)} %)"
            )
        if row["muchos_intentos"]:
            reasons.append(
                f"más intentos por nivel que la mediana ({round(attempts_median, 2)})"
            )
        if row["baja_fluidez"]:
            reasons.append(
                f"menos niveles al primer intento que la media ({round(first_try_mean, 2)}%)"
            )
        if row["tiene_pendientes"]:
            reasons.append(f"{int(row['niveles_pendientes'])} niveles pendientes")
        if reasons:
            return "; ".join(reasons)
        return "sin señales destacadas segun las reglas definidas"

    data["motivo"] = data.apply(explain, axis=1)
    return data[columns].sort_values(
        ["senal_apoyo", "senal_apoyo_score", "pct_superados"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def build_support_prediction_model(
    support_dataset: pd.DataFrame,
    seed: int = 42,
) -> dict[str, Any] | None:
    """Arbol de decision como MODELO SUSTITUTO (destilacion) de la regla
    determinista `senal_apoyo`, no como modelo predictivo.

    `senal_apoyo` ya es una funcion determinista y conocida de estas mismas
    variables (umbral sobre una suma ponderada de indicadores; ver
    build_support_signal_dataset). Por tanto, un arbol entrenado para
    reproducirla no "predice" nada que no supieramos ya por construccion: solo
    aproxima esa regla con una estructura más compacta y fácil de leer
    (destilacion de una funcion simbolica en un arbol poco profundo). Por eso
    las métricas aqui se llaman de FIDELIDAD a la regla (que tan bien la
    reproduce el arbol), no de capacidad predictiva, y se comparan siempre
    con un sustituto trivial (predecir siempre la clase mayoritaria de la
    regla) para saber si el arbol aporta algo sobre lo obvio.
    """
    features = [
        "pct_superados",
        "pct_superados_a_la_primera",
        "intentos_por_nivel",
        "niveles_pendientes",
    ]
    if support_dataset.empty or not set(features + ["senal_apoyo"]).issubset(
        support_dataset.columns
    ):
        return None

    model_data = support_dataset[features + ["senal_apoyo"]].dropna().copy()
    if model_data.shape[0] < 4 or model_data["senal_apoyo"].nunique() < 2:
        return {
            "estado": "no entrenado",
            "motivo": "No hay suficientes alumnos o variedad de casos para ajustar el modelo sustituto.",
            "variables_usadas": features,
            "importancia_variables": [],
            "fidelidad_entrenamiento": None,
            "fidelidad_cruzada": None,
            "matriz_confusion": [],
        }

    X = model_data[features].astype(float)
    y = model_data["senal_apoyo"].astype(int)

    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=1, random_state=seed)
    tree.fit(X, y)
    baseline = DummyClassifier(strategy="most_frequent", random_state=seed)
    baseline.fit(X, y)

    importances = [
        {
            "variable": feature,
            "importancia": round(float(importance), 3),
        }
        for feature, importance in sorted(
            zip(features, tree.feature_importances_),
            key=lambda item: item[1],
            reverse=True,
        )
    ]

    # Fidelidad "en entrenamiento": cuanto se parece el arbol a la regla
    # sobre los mismos datos con los que se ajusto. Es la medida correcta
    # para un sustituto/destilacion (queremos saber si aproxima bien la
    # funcion conocida, no si generaliza a datos nuevos).
    fidelidad_entrenamiento = {
        "arbol de decision": classification_metrics(y, tree.predict(X)),
        "sustituto trivial (clase mayoritaria)": classification_metrics(y, baseline.predict(X)),
    }

    min_class_count = int(y.value_counts().min())
    fidelidad_cruzada = None
    matrix_rows: list[dict[str, int]] = []
    if min_class_count >= 2:
        n_splits = min(3, min_class_count)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        tree_predictions = cross_val_predict(
            DecisionTreeClassifier(max_depth=3, min_samples_leaf=1, random_state=seed), X, y, cv=cv
        )
        baseline_predictions = cross_val_predict(
            DummyClassifier(strategy="most_frequent", random_state=seed), X, y, cv=cv
        )
        fidelidad_cruzada = {
            "arbol de decision": classification_metrics(y, tree_predictions),
            "sustituto trivial (clase mayoritaria)": classification_metrics(y, baseline_predictions),
            "validacion": (
                f"validación cruzada estratificada con {n_splits} particiones; mide "
                "estabilidad de la aproximacion a la regla entre subconjuntos, no "
                "generalizacion a un criterio externo"
            ),
        }
        matrix = confusion_matrix(y, tree_predictions, labels=[0, 1])
        matrix_rows = [
            {
                "caso real": "sin señal",
                "predicho sin señal": int(matrix[0, 0]),
                "predicho con señal": int(matrix[0, 1]),
            },
            {
                "caso real": "con señal",
                "predicho sin señal": int(matrix[1, 0]),
                "predicho con señal": int(matrix[1, 1]),
            },
        ]

    return {
        "estado": "entrenado",
        "tipo": "modelo sustituto (destilacion) de una regla determinista, no modelo predictivo",
        "motivo": (
            "El arbol aproxima `senal_apoyo`, que ya es una funcion determinista "
            "de estas mismas variables. Las métricas miden fidelidad a esa regla "
            "(que tan bien la reproduce el arbol), no capacidad predictiva ni "
            "descubrimiento de conocimiento nuevo, y no deben interpretarse como "
            "validación con un criterio docente externo."
        ),
        "variables_usadas": features,
        "importancia_variables": importances,
        "fidelidad_entrenamiento": fidelidad_entrenamiento,
        "fidelidad_cruzada": fidelidad_cruzada,
        "matriz_confusion": matrix_rows,
    }


def build_session_signal_dataset(session_progress: pd.DataFrame | None) -> pd.DataFrame:
    """Prepara una tabla a nivel de sesión (no de alumno) para el modelo experimental.

    Usar la sesión como unidad de análisis, en vez del alumno, multiplica el
    numero de filas disponibles (varias sesiones por alumno). A proposito NO
    se calcula aqui ni el umbral de "bajo rendimiento" ni la imputacion de
    estrellas medias: ambos se calculan dentro de cada pliegue de validación
    (ver _run_session_loso), usando solo alumnos de entrenamiento, para no
    filtrar información del alumno que se evalua en ese pliegue.
    """
    columns = [
        "student_id",
        "session_idx",
        "niveles_sesion",
        "intentos_por_nivel_sesion",
        "estrellas_media_sesion",
        "tasa_exito_sesion",
    ]
    if session_progress is None or session_progress.empty:
        return pd.DataFrame(columns=columns)

    data = session_progress.dropna(
        subset=["niveles_sesion", "intentos_por_nivel_sesion", "tasa_exito_sesion"]
    ).copy()
    if data.shape[0] < 4:
        return pd.DataFrame(columns=columns)

    return data[columns].reset_index(drop=True)


def _session_fold_threshold(train_tasa_exito: pd.Series) -> float:
    """Umbral de 'bajo rendimiento' calculado solo con sesiones de entrenamiento."""
    return float(train_tasa_exito.median())


def _run_session_loso(
    X: pd.DataFrame,
    tasa_exito: pd.Series,
    groups: pd.Series,
    model_factory: Callable[[], Any],
) -> dict[str, Any]:
    """Leave-One-Student-Out sin fuga de información entre alumnos.

    En cada pliegue: (1) el umbral que separa sesiones de "bajo rendimiento"
    se calcula solo con la mediana de tasa_exito_sesion de los alumnos de
    entrenamiento; (2) los valores ausentes de estrellas_media_sesion se
    imputan con la mediana de entrenamiento; ambos se aplican despues, sin
    recalcular, a las sesiones del alumno de test. Ningun estadistico usado
    para transformar el pliegue de test se calcula con datos de ese pliegue.
    Devuelve las predicciones out-of-fold de todos los pliegues (no medias
    por pliegue), junto con el umbral usado en cada uno para poder auditarlo.
    """
    cv = LeaveOneGroupOut()
    y_true_oof: list[int] = []
    y_pred_oof: list[int] = []
    idx_oof: list[int] = []
    umbrales_por_pliegue: dict[Any, float] = {}
    n_pliegues_evaluados = 0

    for train_pos, test_pos in cv.split(X, groups=groups):
        train_index = X.index[train_pos]
        test_index = X.index[test_pos]
        test_student = groups.loc[test_index].iloc[0]

        train_tasa = tasa_exito.loc[train_index]
        umbral = _session_fold_threshold(train_tasa)
        umbrales_por_pliegue[test_student] = umbral

        y_train = (train_tasa < umbral).astype(int)
        y_test = (tasa_exito.loc[test_index] < umbral).astype(int)
        if y_train.nunique() < 2:
            # el pliegue de entrenamiento quedo con una sola clase: no se
            # puede ajustar ni evaluar un clasificador binario aqui.
            continue

        X_train = X.loc[train_index].copy()
        X_test = X.loc[test_index].copy()
        train_median_estrellas = X_train["estrellas_media_sesion"].median()
        X_train["estrellas_media_sesion"] = X_train["estrellas_media_sesion"].fillna(
            train_median_estrellas
        )
        X_test["estrellas_media_sesion"] = X_test["estrellas_media_sesion"].fillna(
            train_median_estrellas
        )

        model = model_factory()
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        y_true_oof.extend(y_test.tolist())
        y_pred_oof.extend(predictions.tolist())
        idx_oof.extend(test_index.tolist())
        n_pliegues_evaluados += 1

    return {
        "y_true": np.array(y_true_oof),
        "y_pred": np.array(y_pred_oof),
        "idx": np.array(idx_oof),
        "umbrales_por_pliegue": umbrales_por_pliegue,
        "n_pliegues_evaluados": n_pliegues_evaluados,
        "n_pliegues_totales": int(groups.nunique()),
    }


def _session_permutation_test(
    X: pd.DataFrame,
    tasa_exito: pd.Series,
    groups: pd.Series,
    model_factory: Callable[[], Any],
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_permutations: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Test de permutacion sobre el procedimiento LOSO completo (sin fuga).

    Compara la métrica observada frente a una distribución nula obtenida
    barajando tasa_exito_sesion entre sesiones (rompe la relacion entre las
    variables predictoras y el resultado, conservando el resto del
    procedimiento identico) y repitiendo el mismo Leave-One-Student-Out en
    cada repeticion. El p-valor es la proporcion de repeticiones nulas que
    igualan o superan la métrica observada.
    """
    observado = _run_session_loso(X, tasa_exito, groups, model_factory)
    if observado["y_true"].size == 0 or len(set(observado["y_true"].tolist())) < 2:
        return {"p_valor": None, "n_permutaciones": 0, "metrica_observada": None}

    metrica_observada = metric_fn(observado["y_true"], observado["y_pred"])

    rng = np.random.default_rng(seed)
    valores = tasa_exito.to_numpy().copy()
    null_metrics: list[float] = []
    for _ in range(n_permutations):
        barajada = pd.Series(rng.permutation(valores), index=tasa_exito.index)
        resultado = _run_session_loso(X, barajada, groups, model_factory)
        if resultado["y_true"].size == 0 or len(set(resultado["y_true"].tolist())) < 2:
            continue
        null_metrics.append(metric_fn(resultado["y_true"], resultado["y_pred"]))

    resultado_p = permutation_pvalue(metrica_observada, null_metrics, alternative="greater")
    resultado_p["metrica_observada"] = round(float(metrica_observada), 3)
    return resultado_p


def build_session_prediction_model(
    session_dataset: pd.DataFrame,
    seed: int = 42,
    n_boot: int = 2000,
    n_permutations: int = 500,
) -> dict[str, Any] | None:
    """Modelo experimental a nivel de sesión, validado con Leave-One-Student-Out
    sin fuga de información (ver _run_session_loso), contrastado frente a dos
    baselines triviales (DummyClassifier de clase mayoritaria y estratificado),
    con intervalos de confianza bootstrap remuestreando alumnos completos (no
    sesiones sueltas, que no son independientes entre si) y un test de
    permutacion sobre el procedimiento completo.

    Con el numero de sesiones disponible en los datos de ejemplo (unas pocas
    decenas, repartidas de forma desigual entre alumnos) el resultado debe
    leerse como exploratorio: ni el intervalo de confianza ni el p-valor de
    permutacion tienen potencia suficiente para afirmar significancia
    estadistica ni capacidad de generalizacion. El objetivo de esta funcion es
    mostrar una metodologia de evaluación correcta para cuando se disponga de
    más trazas, no ofrecer una predicción validada.
    """
    features = ["niveles_sesion", "intentos_por_nivel_sesion", "estrellas_media_sesion"]
    required = set(features + ["student_id", "tasa_exito_sesion"])
    if session_dataset.empty or not required.issubset(session_dataset.columns):
        return None

    model_data = (
        session_dataset[["student_id"] + features + ["tasa_exito_sesion"]]
        .dropna(subset=["student_id", "niveles_sesion", "intentos_por_nivel_sesion", "tasa_exito_sesion"])
        .reset_index(drop=True)
    )
    groups = model_data["student_id"]
    n_alumnos = int(groups.nunique())
    n_sesiones = int(model_data.shape[0])

    if n_sesiones < 4 or n_alumnos < 3:
        return {
            "estado": "no entrenado",
            "motivo": (
                "No hay suficientes sesiones o alumnos distintos para entrenar y "
                "validar el modelo experimental a nivel de sesión con "
                "Leave-One-Student-Out."
            ),
            "numero_sesiones": n_sesiones,
            "numero_alumnos": n_alumnos,
            "variables_usadas": features,
            "modelos": [],
        }

    X = model_data[features].astype(float)
    tasa_exito = model_data["tasa_exito_sesion"].astype(float)

    candidate_models: dict[str, Callable[[], Any]] = {
        "arbol de decision": lambda: DecisionTreeClassifier(
            max_depth=2, min_samples_leaf=1, random_state=seed
        ),
        "regresion logistica": lambda: LogisticRegression(max_iter=1000),
        "baseline clase mayoritaria": lambda: DummyClassifier(
            strategy="most_frequent", random_state=seed
        ),
        "baseline estratificado": lambda: DummyClassifier(strategy="stratified", random_state=seed),
    }
    modelos_con_permutacion_e_importancia = {"arbol de decision", "regresion logistica"}
    f1_metric: Callable[[np.ndarray, np.ndarray], float] = lambda y_t, y_p: f1_score(  # noqa: E731
        y_t, y_p, zero_division=0
    )

    resultados_modelos = []
    for nombre, factory in candidate_models.items():
        oof = _run_session_loso(X, tasa_exito, groups, factory)
        if oof["y_true"].size == 0 or len(set(oof["y_true"].tolist())) < 2:
            resultados_modelos.append(
                {
                    "modelo": nombre,
                    "estado": "sin evaluar",
                    "motivo": (
                        "Ningun pliegue produjo un conjunto de entrenamiento con las "
                        "dos clases presentes; no se pudo validar este modelo."
                    ),
                    "n_pliegues_evaluados": oof["n_pliegues_evaluados"],
                    "n_pliegues_totales": oof["n_pliegues_totales"],
                }
            )
            continue

        metricas = classification_metrics(oof["y_true"], oof["y_pred"])
        oof_groups = groups.iloc[oof["idx"]]
        ic_accuracy = bootstrap_ci_by_group(
            oof["y_true"], oof["y_pred"], oof_groups, accuracy_score, n_boot=n_boot, seed=seed
        )
        ic_f1 = bootstrap_ci_by_group(
            oof["y_true"], oof["y_pred"], oof_groups, f1_metric, n_boot=n_boot, seed=seed
        )
        matrix = confusion_matrix(oof["y_true"], oof["y_pred"], labels=[0, 1])

        permutacion = None
        importancia_variables = None
        if nombre in modelos_con_permutacion_e_importancia:
            permutacion = _session_permutation_test(
                X, tasa_exito, groups, factory, accuracy_score,
                n_permutations=n_permutations, seed=seed,
            )
            importancia_variables = _session_descriptive_importance(
                X, tasa_exito, factory, features, seed=seed
            )

        resultados_modelos.append(
            {
                "modelo": nombre,
                "estado": "evaluado",
                "metricas": metricas,
                "ic_accuracy": ic_accuracy,
                "ic_f1": ic_f1,
                "permutacion": permutacion,
                "importancia_variables": importancia_variables,
                "matriz_confusion": [
                    {
                        "caso real": "rendimiento normal",
                        "predicho normal": int(matrix[0, 0]),
                        "predicho bajo": int(matrix[0, 1]),
                    },
                    {
                        "caso real": "rendimiento bajo",
                        "predicho normal": int(matrix[1, 0]),
                        "predicho bajo": int(matrix[1, 1]),
                    },
                ],
                "n_pliegues_evaluados": oof["n_pliegues_evaluados"],
                "n_pliegues_totales": oof["n_pliegues_totales"],
            }
        )

    return {
        "estado": "entrenado",
        "motivo": (
            f"Validación Leave-One-Student-Out con {n_alumnos} alumnos y "
            f"{n_sesiones} sesiones. El umbral de 'bajo rendimiento' y la "
            "imputacion de estrellas medias se recalculan en cada pliegue "
            "usando solo alumnos de entrenamiento (sin fuga del alumno "
            "evaluado). Con este tamano de muestra los resultados -incluidos "
            "los intervalos de confianza y el p-valor de permutacion- deben "
            "leerse como exploratorios, no como evidencia de significancia "
            "estadistica ni de capacidad de generalizacion."
        ),
        "numero_sesiones": n_sesiones,
        "numero_alumnos": n_alumnos,
        "variables_usadas": features,
        "semilla": seed,
        "n_bootstrap": n_boot,
        "n_permutaciones": n_permutations,
        "modelos": resultados_modelos,
    }


def _session_descriptive_importance(
    X: pd.DataFrame,
    tasa_exito: pd.Series,
    model_factory: Callable[[], Any],
    features: list[str],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Importancia por permutacion de un modelo ajustado con TODOS los datos.

    Es puramente descriptiva/explicativa (que variables usa el modelo cuando
    se le da toda la muestra disponible): no proviene del procedimiento
    out-of-fold y no debe leerse como una medida de capacidad de
    generalizacion.
    """
    X_full = X.copy()
    X_full["estrellas_media_sesion"] = X_full["estrellas_media_sesion"].fillna(
        X_full["estrellas_media_sesion"].median()
    )
    umbral_global = _session_fold_threshold(tasa_exito)
    y_full = (tasa_exito < umbral_global).astype(int)
    if y_full.nunique() < 2:
        return []

    modelo = model_factory()
    modelo.fit(X_full, y_full)
    try:
        permutacion = permutation_importance(modelo, X_full, y_full, n_repeats=30, random_state=seed)
    except ValueError:
        return []

    return [
        {"variable": feature, "importancia": round(float(importancia), 3)}
        for feature, importancia in sorted(
            zip(features, permutacion.importances_mean),
            key=lambda item: item[1],
            reverse=True,
        )
    ]


def build_global_metrics(
    resumen_alumno: pd.DataFrame,
    resumen_nivel: pd.DataFrame,
    resumen_bloque: pd.DataFrame,
    quality: dict[str, float | None],
    attempts: pd.DataFrame | None = None,
    sessions: pd.DataFrame | None = None,
    session_progress: pd.DataFrame | None = None,
    quality_by_block: pd.DataFrame | None = None,
    support_weights: dict[str, float] | None = None,
    support_weight_mode: str = "ahp",
    per_level: pd.DataFrame | None = None,
    group_evidence: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Construye las métricas globales de clase.

    `group_evidence` es la tabla COMPLETA (todos los alumnos, sin filtrar)
    de `src/teacher_evidence.py`, calculada una única vez por quien llama
    (`app.py`): esta función nunca reconstruye intentos ni vuelve a
    ejecutar el parser de Blockly, solo agrega (`build_group_evidence_summary`,
    fase 7). Sin evidencia disponible, las claves nuevas quedan vacías — el
    informe se sigue generando, de forma degradada.

    Formulas exactas de las cifras del resumen (auditadas en la revision
    manual del localhost, para que la etiqueta visible no diverja de lo que
    realmente se calcula):

    - `pct_superados_medio`: para cada alumno se calcula su propio
      porcentaje de niveles superados (niveles_superados / niveles_intentados
      * 100, ver `build_student_summary`); este valor es la MEDIA de esos
      porcentajes individuales entre alumnos (`resumen_alumno["pct_superados"].mean()`).
      Cada alumno cuenta igual, sin ponderar por cuantos niveles intento;
      NO es (suma de niveles superados de todos) / (suma de niveles
      intentados de todos).
    - `pct_a_la_primera_medio`: igual que el anterior, pero sobre el
      porcentaje individual de niveles superados en el primer intento.
    - `intentos_por_nivel_mediana`: para cada alumno, `intentos_por_nivel`
      es su propia media de intentos por nivel intentado
      (intentos_totales / niveles_intentados). Este valor final es la
      MEDIANA de esas medias individuales entre alumnos (mediana de
      medias, no mediana directa de los intentos brutos de cada intento):
      por eso puede tener decimales aunque los intentos sean siempre
      numeros enteros.
    - `pct_3_estrellas` y `mediana_pasos` (ver `build_quality_summary`): a
      diferencia de las tres anteriores, estas SI se calculan sobre el
      conjunto de intentos superados con calidad registrada (una fila por
      intento, agrupando alumnos), no como media/mediana de un valor por
      alumno.
    """
    # "Niveles completados" (fase 7, Resumen del grupo): niveles con
    # actividad donde al menos un alumno superó el nivel (tasa_exito_pct >
    # 0), sobre el total de niveles con actividad (`niveles_unicos`). No
    # confundir con `niveles_dificiles`/`bloques_dificiles` (top-N con más
    # repetición de intentos, sin tocar: los sigue usando el sistema de
    # recomendaciones).
    niveles_completados_grupo = (
        int((resumen_nivel["tasa_exito_pct"] > 0).sum()) if not resumen_nivel.empty else 0
    )
    intentos_totales_grupo = int(attempts.shape[0]) if attempts is not None else None

    niveles_filtrados = resumen_nivel[resumen_nivel["alumnos"] >= 5].copy()
    niveles_dificiles = niveles_filtrados.head(5)
    bloques_dificiles = resumen_bloque.head(3)
    bloques_faciles = resumen_bloque.sort_values(
        ["intentos_mediana", "tasa_exito_pct"], ascending=[True, False]
    ).head(3)
    support_signal_dataset = build_support_signal_dataset(
        resumen_alumno,
        weights=support_weights,
    )
    support_prediction_model = build_support_prediction_model(support_signal_dataset)
    support_ahp = build_support_ahp_weights()
    session_signal_dataset = build_session_signal_dataset(session_progress)
    session_prediction_model = build_session_prediction_model(session_signal_dataset)
    alumnos_apoyo = build_student_signals(
        resumen_alumno,
        kind="support",
        support_weights=support_weights,
    )
    alumnos_buen_rendimiento = build_student_signals(
        resumen_alumno,
        kind="strong",
        exclude_student_ids={alumno["student_id"] for alumno in alumnos_apoyo},
    )
    incomplete_attempts = 0 if attempts is None else int(attempts["completado"].eq(False).sum())
    session_summary = build_session_summary(sessions, session_progress)
    quality_blocks = build_quality_block_signals(quality_by_block)
    bloques_relevantes = build_block_facts(resumen_bloque, quality_by_block, k=3)

    # Evidencias docentes contextualizadas a nivel de grupo (fase 7): agrega
    # `group_evidence` (todos los alumnos) en categorías/niveles a revisar,
    # patrones grupales, progreso observado, ejemplos y cobertura. Nunca usa
    # la señal de apoyo AHP para esta selección (ver
    # `group_teacher_evidence.select_categories_and_levels_to_review`).
    if group_evidence is not None and not group_evidence.empty:
        group_evidence_summary = build_group_evidence_summary(group_evidence)
    else:
        group_evidence_summary = {
            "categories_to_review": [],
            "levels_to_review": [],
            "group_patterns": [],
            "progress_summary": {
                "num_students_with_retries": 0, "num_retry_events": 0,
                "num_students_with_improvement": 0, "num_improvement_events": 0,
                "num_steps_reduced_events": 0, "num_stars_increased_events": 0,
                "num_criterion_gained_events": 0,
            },
            "examples": [],
            "coverage_summary": {"total_events": 0, "comparable_events": 0, "comparison_unavailable_events": 0},
        }

    metrics: dict[str, Any] = {
        "num_alumnos": int(resumen_alumno.shape[0]),
        "niveles_unicos": int(resumen_nivel.shape[0]),
        "niveles_completados_grupo": niveles_completados_grupo,
        "intentos_totales_grupo": intentos_totales_grupo,
        "pct_superados_medio": round(float(resumen_alumno["pct_superados"].mean()), 2),
        "pct_a_la_primera_medio": round(
            float(resumen_alumno["pct_superados_a_la_primera"].mean()), 2
        ),
        "intentos_por_nivel_mediana": round(
            float(resumen_alumno["intentos_por_nivel"].median()), 2
        ),
        "duracion_mediana_min": median_duration(attempts),
        "media_estrellas": quality["media_estrellas"],
        "pct_3_estrellas": quality["pct_3_estrellas"],
        "mediana_pasos": quality["mediana_pasos"],
        "soluciones_con_calidad": quality["soluciones_con_calidad"],
        "intentos_incompletos": incomplete_attempts,
        "sesiones_detectadas": session_summary["sesiones_detectadas"],
        "duracion_mediana_sesion_min": session_summary["duracion_mediana_sesion_min"],
        "mejora_media_intentos": session_summary["mejora_media_intentos"],
        "mejora_media_estrellas": session_summary["mejora_media_estrellas"],
        "senal_apoyo_ponderada": support_signal_dataset.to_dict(orient="records"),
        "modelo_apoyo_experimental": support_prediction_model,
        "modelo_apoyo_sesion": session_prediction_model,
        "ahp_apoyo": support_ahp,
        "pesos_apoyo_usados": [
            {
                "indicador": support_ahp["etiquetas"][criterion],
                "peso": weight,
            }
            for criterion, weight in normalize_support_weights(support_weights).items()
        ],
        "modo_pesos_apoyo": support_weight_mode,
        "alumnos_apoyo": alumnos_apoyo,
        "alumnos_buen_rendimiento": alumnos_buen_rendimiento,
        "niveles_dificiles": niveles_dificiles[
            ["level_name", "bloque", "intentos_mediana", "tasa_exito_pct", "alumnos"]
        ].to_dict(orient="records"),
        "bloques_dificiles": bloques_dificiles[
            ["bloque", "niveles", "intentos_mediana", "tasa_exito_pct"]
        ].to_dict(orient="records"),
        "bloques_faciles": bloques_faciles[
            ["bloque", "niveles", "intentos_mediana", "tasa_exito_pct"]
        ].to_dict(orient="records"),
        "bloques_mejor_calidad": quality_blocks["mejor_calidad"],
        "bloques_peor_calidad": quality_blocks["peor_calidad"],
        # Hechos de bloque FUSIONADOS (sección 4 de la revisión manual): única
        # fuente de bloques para la evidencia enviada a Ollama
        # (`build_qualitative_evidence_clase`). No sustituye a
        # `bloques_dificiles`/`bloques_faciles`/`bloques_peor_calidad` (se
        # mantienen para el informe técnico y las tablas ya existentes).
        "bloques_relevantes": bloques_relevantes,
        "categorias_para_revisar": group_evidence_summary["categories_to_review"],
        "niveles_para_revisar_evidencia": group_evidence_summary["levels_to_review"],
        "patrones_grupales": group_evidence_summary["group_patterns"],
        "progreso_grupal": group_evidence_summary["progress_summary"],
        "ejemplos_grupales": group_evidence_summary["examples"],
        "cobertura_comparaciones": group_evidence_summary["coverage_summary"],
    }
    metrics["recommendation_candidates"] = select_global_recommendation_candidates(
        metrics,
        resumen_bloque,
        quality_by_block,
        per_level=per_level,
        max_candidates=4,
    )
    # Recomendaciones docentes deterministas (fase 8): traducen lo que la
    # fase 7 ya seleccionó (categorías/niveles/patrones/progreso, arriba) en
    # acciones concretas para el grupo. Independiente de
    # `recommendation_candidates` (sistema anterior, sin tocar). Cruza la
    # señal de apoyo (`senal_apoyo_ponderada`, sin recalcular) con los
    # alumnos realmente afectados (`group_evidence`) solo para matizar la
    # prioridad, nunca para decidir si la recomendación existe.
    metrics["teacher_recommendations"] = build_group_recommendations(
        categorias_para_revisar=metrics["categorias_para_revisar"],
        niveles_para_revisar=metrics["niveles_para_revisar_evidencia"],
        patrones_grupales=metrics["patrones_grupales"],
        progreso_grupal=metrics["progreso_grupal"],
        senal_apoyo_ponderada=metrics["senal_apoyo_ponderada"],
        total_alumnos=metrics["num_alumnos"],
        group_evidence=group_evidence,
    )
    return metrics


def build_individual_metrics(
    student_id: str,
    resumen_alumno: pd.DataFrame,
    per_level: pd.DataFrame,
    attempts: pd.DataFrame,
    df_levels: pd.DataFrame,
    session_progress: pd.DataFrame | None = None,
    student_clustering: dict[str, Any] | None = None,
    support_weights: dict[str, float] | None = None,
    student_evidence: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """`student_evidence` es la tabla de `src/teacher_evidence.py` YA

    filtrada a este alumno (p. ej. con `get_student_evidence`), calculada
    una única vez para todos los alumnos por quien llama (`app.py`): esta
    función nunca reconstruye intentos ni vuelve a ejecutar el parser de
    Blockly. Si es `None` (dataset sin soluciones interpretables, o
    llamada antigua que no la pasa), las claves nuevas quedan como listas
    vacías — el informe se sigue generando, de forma degradada."""
    selected = resumen_alumno[resumen_alumno["student_id"].eq(student_id)]
    if selected.empty:
        raise ValueError(f"No se ha encontrado el alumno o código: {student_id}.")

    row = selected.iloc[0]
    student_levels = per_level[per_level["student_id"].eq(student_id)].copy()
    student_attempts = attempts[attempts["student_id"].eq(student_id)].copy()
    student_events = df_levels[df_levels["student_id"].eq(student_id)].copy()
    quality = build_quality_summary(student_attempts, student_events)
    duracion_mediana_min = median_duration(student_attempts)
    quality_blocks = build_quality_block_signals(build_quality_by_block(student_attempts, min_levels=2), k=1)
    evolution = build_student_evolution(student_id, session_progress)
    incomplete_attempts = int(student_attempts["completado"].eq(False).sum())
    learning_profile = classify_learning_profile(row, resumen_alumno, evolution)
    clustering = build_student_clustering_metrics(student_id, student_clustering)

    # Señal de apoyo de ESTE alumno: misma formula (AHP + umbral 0.50) que la
    # lista global de alumnos con señal de apoyo, calculada sobre variables
    # docentes (progreso, intentos, fluidez, pendientes). No usa clustering.
    support_signal = build_support_signal_dataset(resumen_alumno, weights=support_weights)
    student_support = support_signal[support_signal["student_id"].eq(student_id)]
    if student_support.empty:
        senal_apoyo_score = None
        senal_apoyo = False
        senal_apoyo_motivo = None
        senal_apoyo_cerca_umbral = False
        senal_apoyo_bajo_progreso = False
        senal_apoyo_muchos_intentos = False
        senal_apoyo_baja_fluidez = False
    else:
        support_row = student_support.iloc[0]
        senal_apoyo_score = round(float(support_row["senal_apoyo_score"]), 2)
        senal_apoyo = bool(support_row["senal_apoyo"])
        senal_apoyo_motivo = str(support_row["motivo"])
        senal_apoyo_cerca_umbral = abs(senal_apoyo_score - 0.50) <= 0.05
        senal_apoyo_bajo_progreso = bool(support_row["bajo_progreso"])
        senal_apoyo_muchos_intentos = bool(support_row["muchos_intentos"])
        senal_apoyo_baja_fluidez = bool(support_row["baja_fluidez"])

    difficult_levels = (
        student_levels.sort_values(["num_intentos", "superado"], ascending=[False, True])
        .head(5)[["level_name", "bloque", "num_intentos", "superado", "a_la_primera"]]
        .to_dict(orient="records")
    )
    completed_levels = student_levels[student_levels["superado"]].shape[0]
    # "niveles_pendientes" = niveles YA INTENTADOS por este alumno que aun no
    # ha superado (no incluye niveles nunca intentados: ver
    # "niveles_sin_intentos_registrados" mas abajo, un concepto distinto que
    # no debe llamarse "pendientes"). Revision manual: con este calculo,
    # "niveles_pendientes == 0" solo dice que ningun nivel intentado quedo
    # sin superar, no que el alumno haya agotado todo el curriculo.
    pending_levels = student_levels[~student_levels["superado"]].shape[0]
    orden_curriculo = infer_curriculum_order(attempts["level_name"].dropna().unique().tolist())
    niveles_sin_intentos = len(set(orden_curriculo) - set(student_levels["level_name"].unique()))
    # Detalle COMPLETO de los niveles pendientes (revisión manual, corrección
    # definitiva): antes, la evidencia enviada a Ollama solo tenía el RECUENTO
    # de pendientes (`niveles_pendientes`, arriba) y, por separado, un listado
    # de "niveles con más intentos" (`niveles_a_revisar`, más abajo) limitado a
    # los 5 con más repeticiones — sin relación garantizada entre ambos. Un
    # nivel pendiente con pocos intentos (p.ej. 1 solo intento fallido) podía
    # quedar fuera de ese top-5 por completo, así que Ollama nunca recibía su
    # identificador y confundía "niveles con más intentos" (ya superados) con
    # "el nivel pendiente" al redactar. Aquí se calculan TODOS los niveles
    # intentados y no superados, sin límite de cantidad ni de intentos.
    niveles_pendientes_detalle = (
        student_levels[~student_levels["superado"]]
        .sort_values(["num_intentos", "level_name"], ascending=[False, True])[
            ["level_name", "bloque", "num_intentos"]
        ]
        .to_dict(orient="records")
    )

    # Evidencias docentes contextualizadas (fase 6): `student_evidence` ya
    # viene calculada y filtrada a este alumno por quien llama; aquí solo se
    # SELECCIONA qué mostrar (`build_report_evidence_selection`), nunca se
    # recalcula. Sin evidencia disponible (dataset sin soluciones, o
    # llamada que no la pasa), las tres listas quedan vacías: el resto del
    # informe se sigue generando con normalidad.
    level_attempts = dict(zip(student_levels["level_name"], student_levels["num_intentos"]))
    if student_evidence is not None and not student_evidence.empty:
        evidence_selection = build_report_evidence_selection(
            student_evidence, student_id, level_attempts=level_attempts
        )
    else:
        evidence_selection = {
            "niveles_para_revisar": [],
            "evidencias_del_proceso": [],
            "progreso_observado": [],
        }

    metrics: dict[str, Any] = {
        "student_id": student_id,
        "num_alumnos": int(resumen_alumno.shape[0]),
        "niveles_intentados": int(row["niveles_intentados"]),
        "niveles_superados": int(row["niveles_superados"]),
        "niveles_pendientes": int(pending_levels),
        "niveles_sin_intentos_registrados": int(niveles_sin_intentos),
        "pct_superados": round(float(row["pct_superados"]), 2),
        "niveles_superados_a_la_primera": int(row["niveles_superados_a_la_primera"]),
        "pct_superados_a_la_primera": round(float(row["pct_superados_a_la_primera"]), 2),
        "intentos_totales": int(row["intentos_totales"]),
        "intentos_por_nivel": round(float(row["intentos_por_nivel"]), 2),
        "duracion_mediana_min": duracion_mediana_min,
        "intentos_incompletos": incomplete_attempts,
        "sesiones_detectadas": evolution["sesiones_detectadas"],
        "mejora_intentos": evolution["mejora_intentos"],
        "mejora_estrellas": evolution["mejora_estrellas"],
        "perfil_aprendizaje": learning_profile,
        "clustering": clustering,
        "media_clase_pct_superados": round(float(resumen_alumno["pct_superados"].mean()), 2),
        "media_clase_intentos_por_nivel": round(
            float(resumen_alumno["intentos_por_nivel"].mean()), 2
        ),
        "media_clase_pct_a_la_primera": round(
            float(resumen_alumno["pct_superados_a_la_primera"].mean()), 2
        ),
        "niveles_completados": int(completed_levels),
        "media_estrellas": quality["media_estrellas"],
        "pct_3_estrellas": quality["pct_3_estrellas"],
        "mediana_pasos": quality["mediana_pasos"],
        "soluciones_con_calidad": quality["soluciones_con_calidad"],
        "bloque_mejor_calidad": quality_blocks["mejor_calidad"],
        "bloque_peor_calidad": quality_blocks["peor_calidad"],
        "niveles_a_revisar": difficult_levels,
        "niveles_pendientes_detalle": niveles_pendientes_detalle,
        "niveles_para_revisar": evidence_selection["niveles_para_revisar"],
        "evidencias_del_proceso": evidence_selection["evidencias_del_proceso"],
        "progreso_observado": evidence_selection["progreso_observado"],
        "senal_apoyo_score": senal_apoyo_score,
        "senal_apoyo": senal_apoyo,
        "senal_apoyo_motivo": senal_apoyo_motivo,
        "senal_apoyo_cerca_umbral": senal_apoyo_cerca_umbral,
        "senal_apoyo_bajo_progreso": senal_apoyo_bajo_progreso,
        "senal_apoyo_muchos_intentos": senal_apoyo_muchos_intentos,
        "senal_apoyo_baja_fluidez": senal_apoyo_baja_fluidez,
    }
    metrics["recommendation_candidates"] = select_individual_recommendation_candidates(
        metrics, max_candidates=3
    )
    # Recomendaciones docentes deterministas (fase 8): traducen lo que la
    # fase 6 ya seleccionó (`niveles_para_revisar`/`progreso_observado`,
    # arriba) en acciones concretas. Independiente de
    # `recommendation_candidates` (sistema anterior, sin tocar: sigue
    # alimentando el prompt de Ollama cuando `use_ai_text=True`).
    metrics["teacher_recommendations"] = build_individual_recommendations(
        student_id=student_id,
        niveles_para_revisar=metrics["niveles_para_revisar"],
        progreso_observado=metrics["progreso_observado"],
        senal_apoyo=senal_apoyo,
    )
    return metrics


def build_student_clustering_metrics(
    student_id: str,
    student_clustering: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not student_clustering:
        return None

    resultado = student_clustering["resultado_clustering"]
    selected = resultado[resultado["student_id"].eq(student_id)]
    if selected.empty:
        return None

    row = selected.iloc[0]
    cluster_id = int(row["cluster"])

    centroides = student_clustering["centroides"]
    centroide = centroides[centroides["cluster"].eq(cluster_id)]
    if centroide.empty:
        return None
    centroide_row = centroide.iloc[0]

    resumen = student_clustering["resumen_clusters"]
    resumen_cluster = resumen[resumen["cluster"].eq(cluster_id)]
    if resumen_cluster.empty:
        return None
    resumen_row = resumen_cluster.iloc[0]

    distancias = student_clustering["distancias"]
    distancia_row = distancias[distancias["student_id"].eq(student_id)]

    silhouette_individual = round(float(row["silhouette_individual"]), 3)
    if silhouette_individual < 0.2:
        fiabilidad = "baja"
    elif silhouette_individual < 0.5:
        fiabilidad = "media"
    else:
        fiabilidad = "alta"

    clustering = {
        "cluster": cluster_id,
        "numero_clusters_modelo": int(student_clustering["numero_clusters_modelo"]),
        "numero_alumnos_cluster": int(resumen_row["numero_alumnos"]),
        "silhouette_global_modelo": float(student_clustering["silhouette_global_modelo"]),
        "silhouette_individual": silhouette_individual,
        "fiabilidad_pertenencia": fiabilidad,
        "variables_usadas": student_clustering["variables_usadas"],
        "centroide_cluster": {
            "pct_superados": round(float(centroide_row["pct_superados"]), 2),
            "pct_superados_a_la_primera": round(
                float(centroide_row["pct_superados_a_la_primera"]), 2
            ),
            "intentos_por_nivel": round(float(centroide_row["intentos_por_nivel"]), 2),
        },
        "resumen_cluster": {
            "pct_superados_media": round(float(resumen_row["pct_superados_media"]), 2),
            "pct_a_la_primera_media": round(
                float(resumen_row["pct_a_la_primera_media"]), 2
            ),
            "intentos_por_nivel_media": round(
                float(resumen_row["intentos_por_nivel_media"]), 2
            ),
        },
    }

    if not distancia_row.empty and "margen_relativo" in distancia_row.columns:
        clustering["margen_relativo"] = round(
            float(distancia_row["margen_relativo"].iloc[0]), 3
        )

    return clustering


def render_limitations_section() -> str:
    return """## Limitaciones y consideraciones éticas

Este informe se genera a partir de un número reducido de alumnos y sesiones registradas. Las señales de apoyo, los perfiles de agrupamiento y los modelos experimentales son orientaciones metodológicas, no diagnósticos ni predicciones validadas, y no se han contrastado con evaluaciones docentes externas ni con muestras de mayor tamaño.

La señal de apoyo es una ayuda para priorizar la revisión docente, no una decisión automática. Su umbral (0.50) es un valor operativo y exploratorio, no un umbral validado externamente: un análisis de sensibilidad (ver `scripts/run_sensitivity_analysis.py` y `outputs/sensibilidad_*`) muestra que varios alumnos quedan cerca de ese umbral y que su clasificación puede cambiar con variaciones pequeñas en los pesos o en el propio umbral. Por eso conviene leer siempre la puntuación continua y los indicadores originales, no solo la etiqueta binaria.

Los perfiles de agrupamiento (clustering) describen una estructura observada dentro de esta muestra concreta y bajo las perturbaciones evaluadas, no evidencia de que existan perfiles generalizables en una población mayor. Las variables usadas para agrupar están correlacionadas entre si: en el análisis de sensibilidad, un único eje de rendimiento general explica la mayor parte de la varianza, por lo que el agrupamiento no debe interpretarse como tres dimensiones independientes. Algunos alumnos tienen una asignación de cluster menos estable que otros (ver silhouette individual y el análisis de robustez); esos casos deben tratarse con más cautela que el resto.

Los identificadores de alumno son identificadores pseudonimizados de origen: la pseudonimización se realiza antes de que los datos lleguen a este sistema, este proyecto no reemplaza nombres ni genera nuevos códigos, y el pipeline conserva tal cual los identificadores pseudonimizados presentes en las trazas. El sistema no dispone de la tabla de correspondencia con identidades reales. Estos datos deben tratarse como información educativa potencialmente sensible y su uso debe seguir las políticas de protección de datos del centro y limitarse a personal docente autorizado.

La cantidad de actividad registrada varía entre alumnos, lo que puede sesgar las comparaciones directas: más sesiones o intentos no implica necesariamente menor rendimiento. El texto de las recomendaciones redactado con un modelo de lenguaje se contrasta automáticamente frente a las métricas calculadas, pero esa verificación es heurística y no sustituye la revisión docente antes de compartir el informe.
"""


def _has_value(value: Any) -> bool:
    """Disponibilidad determinista de un valor escalar de metrics.

    Se usa tanto para elegir el texto determinista correcto (dato presente
    frente a "no disponible") como, más adelante, para decidir si una
    interpretacion del LLM que diga "no hay datos" es una contradiccion o
    una descripcion correcta del estado real.
    """
    if value is None:
        return False
    try:
        return not pd.isna(value)
    except (TypeError, ValueError):
        return True


def _format_es_decimal(value: float) -> str:
    """Formatea un numero con coma decimal (convencion en espanol) para texto narrativo.

    Solo para frases en prosa dirigidas al docente (p.ej. la mediana de
    intentos por nivel): las tablas, DataFrames y los datos enviados a
    Ollama siguen usando el punto decimal habitual de Python.
    """
    text = f"{float(value):.2f}".rstrip("0").rstrip(".")
    return text.replace(".", ",")


def _format_pct_es(value: Any) -> str:
    """Porcentaje en español natural para la evidencia enviada a Ollama: coma

    decimal, sin decimales sobrantes, espacio antes de "%" (p.ej. "100 %",
    "92,86 %"). Única fuente de verdad para este formato en la evidencia
    (`build_qualitative_evidence_clase`/`_alumno`), para que Ollama nunca
    reciba "100.0%" ni "92.86%".
    """
    if value is None:
        return "sin dato"
    return f"{_format_es_decimal(value)} %"


def _format_intentos_es(count: Any) -> str:
    """Singular/plural en español para un número de intentos (p.ej. "1 intento",

    "6 intentos"). Redondea a entero: el número de intentos es siempre un
    conteo, aunque alguna agregación (mediana de intentos) pueda tener
    decimales, en cuyo caso se conserva la coma decimal y el plural.
    """
    if count is None:
        return "sin dato"
    numeric = float(count)
    if numeric == int(numeric):
        return _pluralize_es(int(numeric), "intento", "intentos")
    return f"{_format_es_decimal(numeric)} intentos"


def _format_niveles_es(count: int) -> str:
    """Singular/plural en español para un número de niveles (p.ej. "1 nivel", "3 niveles")."""
    return _pluralize_es(int(count), "nivel", "niveles")


def render_global_summary_section(metrics: dict[str, Any]) -> tuple[str, bool]:
    """"Resumen del grupo" (fase 7): fusiona lo que antes eran 3 secciones

    separadas (Progreso, Fluidez, Intentos por nivel), que entre ellas no
    repetían cifras pero sí fragmentaban en 3 párrafos indicadores que el
    encargo pide juntos en un único bloque compacto. Añade dos cifras NUEVAS
    que antes no aparecían en ningún sitio del informe global (niveles
    completados por el grupo, intentos totales) y la cobertura de
    comparación de soluciones (fase 5/7). Cada cifra se etiqueta con su
    unidad exacta (alumnos/niveles/intentos/transiciones) para no
    mezclarlas: instrucción explícita de esta fase.
    """
    body = (
        f"El grupo analizado incluye {metrics['num_alumnos']} alumnos y {metrics['niveles_unicos']} "
        "niveles con actividad registrada"
    )
    niveles_completados = metrics.get("niveles_completados_grupo")
    if niveles_completados is not None:
        body += f", de los que {niveles_completados} fueron completados por al menos un alumno"
    body += "."

    intentos_totales = metrics.get("intentos_totales_grupo")
    if intentos_totales is not None:
        body += f" Se registraron {intentos_totales} intentos en total."

    body += (
        f" El porcentaje medio de niveles superados por alumno es del {metrics['pct_superados_medio']}%, "
        f"y el {metrics['pct_a_la_primera_medio']}% de los niveles se supera de media en el primer intento."
    )

    mediana = metrics.get("intentos_por_nivel_mediana")
    if _has_value(mediana):
        body += f" La mediana de intentos por nivel (entre alumnos) es de {_format_es_decimal(mediana)}."

    if _has_value(metrics.get("media_estrellas")):
        body += f" La calidad media registrada por el juego es de {_format_es_decimal(metrics['media_estrellas'])} estrellas."

    coverage = metrics.get("cobertura_comparaciones") or {}
    total_events = coverage.get("total_events", 0)
    if total_events:
        comparable = coverage.get("comparable_events", 0)
        body += (
            f" Se generaron {total_events} evidencias docentes (transiciones previas al primer "
            "éxito, repeticiones sin cambios y reintentos posteriores al éxito); en "
            f"{comparable} de esas {total_events} evidencias fue posible comparar la solución "
            "entre los dos intentos."
        )

    return f"## Resumen del grupo\n\n{body}", True


def _pluralize_es(count: int, singular: str, plural: str) -> str:
    return f"{count} {singular if count == 1 else plural}"


def qualitative_support_reasons(row: dict[str, Any]) -> list[str]:
    """Motivos de la señal de apoyo en lenguaje natural, sin cifras (puntuación,
    pesos, medias o medianas): esos detalles quedan en el informe técnico
    (`row['motivo']`, que sí los incluye) y en `build_support_signal_dataset`.

    Única fuente de verdad reutilizada tanto por la tabla de priorización
    global (`_priority_table_markdown`) como por la sección individual
    (`render_individual_support_section`), para que ambas vistas describan
    el mismo criterio con la misma redacción. Corrige además el singular/
    plural de "niveles pendientes" (revisión manual: "1 niveles pendientes"
    no es correcto).
    """
    reasons: list[str] = []
    if row.get("bajo_progreso"):
        pct_alumno = row.get("pct_superados")
        pct_grupo = row.get("referencia_pct_superados_grupo")
        if pct_alumno is not None and pct_grupo is not None:
            reasons.append(
                "porcentaje de niveles superados inferior a la media del grupo "
                f"({_format_es_decimal(pct_alumno)} % frente al {_format_es_decimal(pct_grupo)} %)"
            )
        else:
            reasons.append("porcentaje de niveles superados inferior a la media del grupo")
    if row.get("muchos_intentos"):
        reasons.append("más intentos por nivel de lo habitual")
    if row.get("baja_fluidez"):
        reasons.append("menor fluidez al primer intento")
    pendientes = int(row.get("niveles_pendientes") or 0)
    if pendientes > 0:
        reasons.append(_pluralize_es(pendientes, "nivel intentado sin superar", "niveles intentados sin superar"))
    if not reasons:
        reasons.append("sin indicadores destacados según los criterios actuales")
    return reasons


def _priority_table_markdown(rows: list[dict[str, Any]]) -> str:
    header = "| Alumno | Prioridad de revisión | Motivos principales |"
    separator = "| --- | --- | --- |"
    lines = [header, separator]
    for row in rows:
        estado = "Priorizar revisión" if row.get("senal_apoyo") else "Sin prioridad destacada"
        motivos = "; ".join(qualitative_support_reasons(row)).replace("|", "/")
        lines.append(f"| {row['student_id']} | {estado} | {motivos} |")
    return "\n".join(lines)


_PRIORITY_TABLE_EXPLANATION = (
    "La prioridad se obtiene combinando los distintos motivos. La presencia de uno o varios "
    "motivos no implica necesariamente que el alumno quede clasificado como prioritario."
)


def render_global_priority_section(metrics: dict[str, Any]) -> tuple[str, bool]:
    """Priorización para la revisión docente: una tabla, un criterio, un alumno por fila.

    Vista docente simplificada (revisión manual del localhost): sin
    puntuación continua, umbral ni cálculo AHP, que quedan documentados en
    el informe técnico (`_priority_table_markdown` original y
    `build_support_signal_dataset`). Antes esta seccion mostraba dos listas
    de prosa con criterios DISTINTOS y no comparables: "alumnos_apoyo"
    (umbral 0.50 sobre la puntuacion AHP) y "alumnos_buen_rendimiento" (una
    regla aparte de progreso/intentos, sin puntuacion continua). Ahora se
    usa el dataset completo de la señal de apoyo (`senal_apoyo_ponderada`,
    una fila por alumno, ver `build_support_signal_dataset`): mismo
    criterio operativo para todos, priorizados o no. No incluye perfiles,
    clusters, diagnosticos ni causas de aprendizaje.
    """
    rows = metrics.get("senal_apoyo_ponderada") or []
    intro = (
        "Esta tabla ayuda a identificar qué alumnos conviene revisar primero. Es una orientación "
        "y no sustituye el criterio docente."
    )
    if not rows:
        body = f"{intro}\n\nNo hay datos suficientes para calcular la señal de apoyo."
        return f"## Priorización para la revisión docente\n\n{body}", False

    tabla = _priority_table_markdown(rows)
    body = f"{intro}\n\n{tabla}\n\n{_PRIORITY_TABLE_EXPLANATION}"
    return f"## Priorización para la revisión docente\n\n{body}", True


    # Nota (fase 7): las antiguas secciones "Bloques que requieren más
    # intentos" / "Bloques resueltos con más fluidez" / "Niveles con más
    # repetición de intentos" (ranking puramente por número de intentos) se
    # retiraron del cuerpo del informe: quedaban redundantes frente a
    # "Categorías y niveles para revisar" (evidencia docente, no solo
    # volumen de intentos) y mostrar ambos rankings a la vez —con criterios
    # distintos y sin relación explicada— era precisamente el tipo de
    # confusión que esta fase pide evitar. Las métricas que las alimentaban
    # (`bloques_dificiles`, `bloques_faciles`, `niveles_dificiles`) NO se
    # han tocado: `_pdf_global_key_findings` y el sistema de recomendaciones
    # las siguen usando tal cual.


def render_global_quality_section(metrics: dict[str, Any]) -> tuple[str, bool]:
    """Calidad de soluciones por bloque (estrellas medias y % con 3 estrellas).

    No incluye el numero de pasos registrados: los pasos de una solucion no
    tienen un valor minimo u optimo documentado fuera de las trazas (el
    campo `minimum_steps` de la traza es un booleano que ya decide el propio
    juego, no una referencia externa que este proyecto pueda calcular o
    validar), asi que comparar la mediana de pasos entre bloques con
    dificultades distintas podia leerse como si existiera una cifra
    "correcta" u "optima" de pasos por bloque, cuando no la hay.
    """
    available = _has_value(metrics["media_estrellas"])
    bloques_mejor_calidad = _bullet_rows(
        metrics["bloques_mejor_calidad"],
        lambda b: (
            f"{b['bloque']}: estrellas medias {b['estrellas_media_bloque']}, "
            f"{b['pct_3_estrellas_bloque']}% con 3 estrellas"
        ),
    )
    bloques_peor_calidad = _bullet_rows(
        metrics["bloques_peor_calidad"],
        lambda b: (
            f"{b['bloque']}: estrellas medias {b['estrellas_media_bloque']}, "
            f"{b['pct_3_estrellas_bloque']}% con 3 estrellas"
        ),
    )
    # La cifra global (estrellas medias / % con 3 estrellas) ya aparece en
    # "Resumen del grupo" (fase 7): aquí solo el desglose por bloque, que es
    # información propia y no redundante.
    body = (
        f"Bloques con mejor calidad:\n\n{bloques_mejor_calidad}\n\n"
        f"Bloques con peor calidad:\n\n{bloques_peor_calidad}"
    )
    return f"## Calidad de soluciones\n\n{body}", available


def render_global_categories_levels_section(metrics: dict[str, Any]) -> tuple[str, bool]:
    """"Categorías y niveles para revisar" (fase 7): hasta 3 categorías y 5

    niveles de `src/group_teacher_evidence.select_categories_and_levels_to_review`
    (criterios explícitos, nunca AHP, nunca solo por volumen de un único
    alumno). Cada fila muestra siempre numerador y denominador de alumnos
    (nunca un porcentaje suelto): instrucción explícita de esta fase.
    Muestra como mucho los 2 criterios de mayor prioridad de cada fila
    (`criteria_labels[:2]`; la lista completa se conserva en
    `matched_criteria`/`criteria_labels` para trazabilidad interna): con
    los 6 criterios completos, una categoría que cumple varios se volvía
    una frase larga que dificultaba mantener el informe compacto.
    """
    categorias = metrics.get("categorias_para_revisar") or []
    niveles = metrics.get("niveles_para_revisar_evidencia") or []
    total_alumnos = metrics.get("num_alumnos", 0)

    if not categorias and not niveles:
        return (
            "## Categorías y niveles para revisar\n\n"
            "No se han identificado categorías o niveles que destaquen con los criterios actuales.",
            False,
        )

    parts = []
    if categorias:
        listado = _bullet_rows(
            categorias,
            lambda c: (
                f"{c['category_name']}: {c['num_students']} de {total_alumnos} alumnos, "
                f"{c['num_events']} eventos ({'; '.join(c['criteria_labels'][:2])})"
            ),
        )
        parts.append(f"### Categorías\n\n{listado}")
    else:
        parts.append("### Categorías\n\nNo hay categorías que destaquen con los criterios actuales.")

    if niveles:
        listado = _bullet_rows(
            niveles,
            lambda n: (
                f"{n['level_id']} ({n['category_name']}): {n['num_students']} de {total_alumnos} alumnos, "
                f"{n['num_events']} eventos ({'; '.join(n['criteria_labels'][:2])})"
            ),
        )
        parts.append(f"### Niveles\n\n{listado}")
    else:
        parts.append("### Niveles\n\nNo hay niveles que destaquen con los criterios actuales.")

    body = "\n\n".join(parts)
    return f"## Categorías y niveles para revisar\n\n{body}", True


def render_global_patterns_section(metrics: dict[str, Any]) -> tuple[str, bool]:
    """"Patrones del proceso" (fase 7): hasta 4 patrones de

    `src/group_teacher_evidence.build_group_patterns`. Un patrón solo llega
    aquí si aparece en más de un alumno (si no, es un caso individual, no
    un patrón del grupo — se muestra, como mucho, en "Ejemplos
    representativos")."""
    patrones = metrics.get("patrones_grupales") or []
    if not patrones:
        return (
            "## Patrones del proceso\n\n"
            "No se han identificado patrones compartidos por varios alumnos con los datos disponibles.",
            False,
        )
    listado = _bullet_rows(
        patrones,
        lambda p: (
            f"{p['label']}: {p['num_students']} alumnos, {p['num_levels']} niveles, {p['num_events']} eventos "
            f"(ejemplos: {', '.join(p['example_levels']) if p['example_levels'] else 'sin ejemplos disponibles'}). "
            f"{p['interpretation']}"
        ),
    )
    return f"## Patrones del proceso\n\n{listado}", True


def render_global_progress_observed_section(metrics: dict[str, Any]) -> tuple[str, bool]:
    """"Progreso observado" (fase 7): mejoras verificables agregadas tras el

    primer éxito (`src/group_teacher_evidence.build_group_progress_summary`).
    Aclara siempre que los eventos pueden superar a los alumnos (varios
    reintentos del mismo alumno); nunca presenta el reintento como
    dificultad por defecto ni afirma que demuestre aprendizaje.
    """
    progreso = metrics.get("progreso_grupal") or {}
    n_students = progreso.get("num_students_with_retries", 0)
    if not n_students:
        return (
            "## Progreso observado\n\n"
            "No se han registrado reintentos posteriores al éxito con los datos disponibles.",
            False,
        )
    body = (
        f"{_pluralize_es(n_students, 'alumno realizó', 'alumnos realizaron')} reintentos posteriores al éxito "
        f"({_pluralize_es(progreso.get('num_retry_events', 0), 'evento registrado', 'eventos registrados')}; "
        "varios eventos pueden pertenecer al mismo alumno)."
    )
    if progreso.get("num_improvement_events"):
        body += (
            f" En {_pluralize_es(progreso['num_improvement_events'], 'reintento exitoso', 'reintentos exitosos')} "
            "se observó una mejora medible: "
            f"{progreso.get('num_steps_reduced_events', 0)} con reducción de pasos, "
            f"{progreso.get('num_stars_increased_events', 0)} con aumento de estrellas y "
            f"{progreso.get('num_criterion_gained_events', 0)} con el criterio de pasos mínimos cumplido tras el reintento."
        )
    return f"## Progreso observado\n\n{body}", True


def render_global_examples_section(metrics: dict[str, Any]) -> tuple[str, bool]:
    """"Ejemplos representativos" (fase 7): hasta 3 ejemplos anonimizados de

    `src/group_teacher_evidence.select_group_examples`, con
    `teacher_facing_text` ya generado (fase 5: hecho/contexto/limitación
    separados)."""
    ejemplos = metrics.get("ejemplos_grupales") or []
    if not ejemplos:
        return (
            "## Ejemplos representativos\n\n"
            "No hay ejemplos suficientes con los datos disponibles para ilustrar los patrones anteriores.",
            False,
        )
    listado = _bullet_rows(ejemplos, lambda e: e.get("teacher_facing_text") or "")
    return f"## Ejemplos representativos\n\n{listado}", True


def render_global_evidence_limitations_section(metrics: dict[str, Any]) -> str:
    """Nota breve y visible (fase 7): distinta de `render_short_methodological_note`

    (tamaño de muestra/RGPD/umbral de apoyo, compartida con el informe
    individual) — específica de lo que las evidencias y patrones del grupo
    NO pueden mostrar.
    """
    num_alumnos = metrics.get("num_alumnos", 0)
    return (
        "## Limitaciones\n\n"
        f"Este análisis se basa en una muestra de {num_alumnos} alumnos. Algunas transiciones no tienen "
        "una solución comparable en uno de los dos intentos; en esos casos no se puede describir qué "
        "cambió. Las trazas permiten observar acciones y cambios, pero no conocer el razonamiento, la "
        "intención ni la ayuda externa recibida durante el proceso. Los patrones descritos son "
        "observaciones descriptivas de este grupo concreto, no una evaluación de la corrección "
        "pedagógica de las soluciones ni una generalización a otros grupos. Los objetivos pedagógicos "
        "citados están documentados principalmente a nivel de categoría, no de cada nivel individual."
    )


GLOBAL_REPORT_SECTIONS: tuple[tuple[str, Callable[[dict[str, Any]], tuple[str, bool]]], ...] = (
    ("resumen", render_global_summary_section),
    ("categorias_niveles", render_global_categories_levels_section),
    ("patrones", render_global_patterns_section),
    ("progreso_observado", render_global_progress_observed_section),
    ("ejemplos", render_global_examples_section),
    ("calidad", render_global_quality_section),
    ("priorizacion", render_global_priority_section),
)


def render_short_methodological_note(metrics: dict[str, Any]) -> str:
    """Nota metodologica breve, en lenguaje no técnico, para el docente.

    Es la version resumida y dinamica (el numero de alumnos se inserta en
    tiempo real desde `metrics`) que se muestra en el informe y en la
    interfaz. El detalle técnico completo (silhouette, RGPD, rutas de
    análisis de sensibilidad, etc.) se conserva aparte en
    `render_limitations_section`, pensada para un expander técnico o para
    los artefactos reproducibles, no para el cuerpo principal del informe.
    """
    num_alumnos = metrics.get("num_alumnos", 0)
    return f"""## Nota metodológica

Estos resultados corresponden a los {num_alumnos} alumnos con datos cargados actualmente y son un apoyo para la revisión docente, no una decisión automática. La señal de apoyo usa un umbral operativo y exploratorio, no validado externamente. Los datos emplean identificadores pseudonimizados de origen y deben tratarse como información educativa potencialmente sensible.
"""


def render_deterministic_markdown(metrics: dict[str, Any]) -> str:
    sections = "\n\n".join(render(metrics)[0] for _, render in GLOBAL_REPORT_SECTIONS)
    limitaciones = render_global_evidence_limitations_section(metrics)
    recomendaciones = render_specific_global_recommendations_markdown(metrics)
    nota = render_short_methodological_note(metrics)

    return f"""# Informe global de clase

{sections}

{limitaciones}

{recomendaciones}

{nota}"""


def assemble_global_report_markdown(metrics: dict[str, Any], recommendations_markdown: str) -> str:
    """Ensambla el informe global final: métricas deterministas + una unica seccion de recomendaciones.

    `recommendations_markdown` debe llegar ya saneado (ver
    `sanitize_llm_recommendations`) bajo el titulo canonico "##
    Recomendaciones" (genérico, sin mencionar el proveedor): esta funcion no
    vuelve a comprobar ni eliminar encabezados, solo compone el documento.
    Las métricas de cada seccion son siempre las deterministas
    (`GLOBAL_REPORT_SECTIONS`); el modelo de lenguaje nunca las escribe ni
    decide si existen, y no puede anadir nuevas secciones al informe.
    """
    sections = "\n\n".join(render(metrics)[0] for _, render in GLOBAL_REPORT_SECTIONS)
    limitaciones = render_global_evidence_limitations_section(metrics)
    nota = render_short_methodological_note(metrics)

    return f"""# Informe global de clase

{sections}

{limitaciones}

{recommendations_markdown}

{nota}"""


def render_global_recommendations_markdown(metrics: dict[str, Any]) -> str:
    bloques = metrics["bloques_dificiles"]
    niveles = metrics["niveles_dificiles"]
    alumnos_apoyo = metrics["alumnos_apoyo"]
    alumnos_buen_rendimiento = metrics["alumnos_buen_rendimiento"]

    recommendations = []
    if bloques:
        block_names = ", ".join(str(block["bloque"]) for block in bloques[:3])
        recommendations.append(
            f"Consolidar los bloques que requieren más intentos antes de resolverse: {block_names}."
        )
    if niveles:
        level_names = ", ".join(str(level["level_name"]) for level in niveles[:3])
        recommendations.append(
            f"Revisar en clase los niveles con más intentos: {level_names}."
        )
    if alumnos_apoyo:
        student_ids = ", ".join(str(student["student_id"]) for student in alumnos_apoyo[:5])
        recommendations.append(
            f"Hacer seguimiento individual a los alumnos con señales de apoyo: {student_ids}."
        )
    if alumnos_buen_rendimiento:
        student_ids = ", ".join(str(student["student_id"]) for student in alumnos_buen_rendimiento[:5])
        recommendations.append(
            f"Proponer ampliación o retos extra a los alumnos con buen rendimiento: {student_ids}."
        )
    recommendations.append(
        "Contrastar estas señales con la observación docente antes de tomar decisiones pedagógicas."
    )

    rows = "\n".join(f"- {recommendation}" for recommendation in recommendations)
    return f"""## Recomendaciones

{rows}
"""


def _naturalize_action_text(action: str, candidate: "RecommendationCandidate") -> str:
    """Ajusta una acción permitida genérica para que mencione la entidad real

    en vez de repetirla por fuera (corrección definitiva, P6, sección 5: evita
    "resolver el nivel en clase paso a paso en el nivel X" o "en clase en el
    bloque X"). Las acciones permitidas de los candidatos usan siempre estas
    mismas fórmulas genéricas ("el alumno", "este bloque", "el nivel"); esta
    función solo sustituye esas fórmulas por el dato real del candidato, sin
    tocar el resto del texto.
    """
    text = action
    if candidate.alumno:
        if "al alumno" in text:
            text = text.replace("al alumno", f"a {candidate.alumno}", 1)
        elif "con el alumno" in text:
            text = text.replace("con el alumno", f"con {candidate.alumno}", 1)
        elif "el alumno" in text:
            text = text.replace("el alumno", candidate.alumno, 1)
    if candidate.alcance == "bloque":
        if "de este bloque" in text:
            text = text.replace("de este bloque", f"del bloque {candidate.entidad}", 1)
        elif "este bloque" in text:
            text = text.replace("este bloque", f"el bloque {candidate.entidad}", 1)
    elif candidate.alcance == "nivel" and "el nivel" in text and candidate.entidad not in text:
        text = text.replace("el nivel", f"el nivel {candidate.entidad}", 1)
    return text


# Familias de acción para el respaldo determinista del informe INDIVIDUAL
# (revisión manual, "recomendaciones casi idénticas"): un nivel ya superado
# tras varios intentos (`clasificacion == "consolidación"`, solo se produce
# en `select_individual_recommendation_candidates`, nunca en el informe
# global) admite varias intervenciones docentes igualmente fundamentadas en
# la evidencia, no solo "comparar el primer intento con la solución final".
# Ninguna familia afirma la causa, la dificultad concreta ni el grado de
# comprensión del alumno; la familia 4 pide algo AL ALUMNO (que él señale
# qué parte revisar), nunca lo concluye el sistema.
_INDIVIDUAL_FALLBACK_ACTION_FAMILIES: tuple[str, ...] = (
    "comparar el primer intento con la solución final para identificar qué cambios permitieron alcanzar la solución",
    "volver a resolver el nivel explicando cada paso y aplicar después el mismo procedimiento en un ejercicio similar",
    "pedir al alumno que explique el procedimiento seguido y que señale qué parte considera que debería revisar",
)


def _render_candidate_fallback_sentence(
    candidate: "RecommendationCandidate", family_index: int | None = None,
) -> str:
    """Una recomendación de respaldo a partir de UN candidato ya seleccionado, en

    una frase natural (corrección definitiva, P6, secciones 5 y 8): el
    respaldo determinista deja de recorrer listas completas de
    bloques/niveles/alumnos por su cuenta y reutiliza exactamente los mismos
    candidatos que se le piden a Ollama, así que nunca puede mostrar más
    recomendaciones que candidatos ni salirse de la evidencia ya verificada.
    Sin plantilla de ficha técnica ("Evidencia:"/"Acción:"/"Finalidad:"):
    cada tipo de candidato -nivel pendiente, nivel superado tras varios
    intentos, bloque, bloque de un alumno concreto- se redacta con una
    construcción natural distinta, siempre a partir de los mismos campos
    dinámicos del candidato (nunca un identificador o cifra fijos).

    `family_index`, si se indica, selecciona de forma determinista una de
    `_INDIVIDUAL_FALLBACK_ACTION_FAMILIES` para un candidato de
    "consolidación" (solo lo pasa `_render_candidates_fallback_markdown` al
    ensamblar el informe individual, para variar la intervención propuesta
    entre candidatos del mismo informe). Con `family_index=None` (valor por
    defecto) el comportamiento es EXACTAMENTE el de antes: esta es también
    la función que construye el borrador que se le pide reformular al
    modelo de lenguaje (`app._generate_recommendation_for_candidate`), que
    nunca pasa este parámetro, así que esa ruta queda intacta.
    """
    accion = candidate.acciones_permitidas[0] if candidate.acciones_permitidas else "revisar la evidencia disponible"
    accion_texto = _naturalize_action_text(accion, candidate)

    if candidate.alcance == "nivel" and candidate.alumno and candidate.estado == "intentado y no superado":
        frase = f"Revisar con {candidate.alumno} el nivel {candidate.entidad}"
        if candidate.evidencia_principal:
            frase += f" ({candidate.evidencia_principal})"
        frase += f", con el fin de {candidate.finalidad_observable}."
        return frase

    if candidate.alcance == "nivel" and candidate.alumno and candidate.clasificacion == "consolidación":
        intentos_frase = (
            _format_intentos_es(candidate.valor_numerico)
            if candidate.valor_numerico is not None
            else candidate.evidencia_principal
        )
        if family_index is not None:
            familia = _INDIVIDUAL_FALLBACK_ACTION_FAMILIES[family_index % len(_INDIVIDUAL_FALLBACK_ACTION_FAMILIES)]
            return (
                f"Revisar con {candidate.alumno} el nivel {candidate.entidad}, superado tras {intentos_frase}: "
                f"{familia}."
            )
        return (
            f"Revisar con {candidate.alumno} el nivel {candidate.entidad}, superado tras {intentos_frase}, "
            f"y {accion_texto} para {candidate.finalidad_observable}."
        )

    if candidate.alcance == "bloque" and candidate.alumno:
        frase = f"{accion_texto[:1].upper()}{accion_texto[1:]}"
        if candidate.evidencia_principal:
            frase += f": {candidate.evidencia_principal}"
        frase += f", con el fin de {candidate.finalidad_observable}."
        return frase

    frase = f"{accion_texto[:1].upper()}{accion_texto[1:]}"
    if candidate.evidencia_principal:
        frase += f": presenta {candidate.evidencia_principal}"
        if candidate.referencia_comparacion:
            frase += f" ({candidate.referencia_comparacion})"
    frase += f", con el fin de {candidate.finalidad_observable}."
    return frase


_NO_RECOMMENDATIONS_FALLBACK_TEXT = (
    "No se dispone de evidencias suficientes para proponer una acción específica basada en cambios de "
    "solución. Puede revisarse el recorrido general y observar al alumno en futuros intentos."
)


def render_specific_global_recommendations_markdown(metrics: dict[str, Any]) -> str:
    """Recomendaciones docentes deterministas (fase 8) para el informe global:

    traduce lo que la fase 7 ya seleccionó (`metrics["teacher_recommendations"]`,
    construido por `build_group_recommendations`) en una lista con viñetas,
    máximo 4. Sustituye el respaldo anterior basado en `bloques_dificiles`/
    `niveles_dificiles`/`alumnos_apoyo` recorridos con reglas propias
    (`metrics["recommendation_candidates"]` sigue existiendo tal cual para
    alimentar el prompt de Ollama, sin tocar; esta función ya no lo usa).
    """
    recommendations = metrics.get("teacher_recommendations")
    if recommendations is None:
        # Métricas antiguas (tests previos a esta fase) sin la clave nueva:
        # nunca se inventa una recomendación con datos que no están.
        texts = [_NO_RECOMMENDATIONS_FALLBACK_TEXT]
    else:
        texts = [rec["teacher_facing_text"] for rec in recommendations[:MAX_GROUP_RECOMMENDATIONS]]
    rows = "\n".join(f"- {text}" for text in texts)
    return f"""## Recomendaciones

{rows}
"""


def render_individual_recommendations_markdown(metrics: dict[str, Any]) -> str:
    """Recomendaciones docentes deterministas (fase 8) para el informe

    individual: traduce lo que la fase 6 ya seleccionó
    (`metrics["teacher_recommendations"]`, construido por
    `build_individual_recommendations`) en una lista numerada, máximo 3.
    Sustituye el respaldo anterior basado en niveles pendientes/repetidos/
    calidad recorridos con reglas propias (`metrics["recommendation_candidates"]`
    sigue existiendo tal cual para alimentar el prompt de Ollama, sin
    tocar; esta función ya no lo usa). Sin encabezado propio:
    `render_deterministic_individual_markdown` ya añade "## Recomendaciones"
    antes de insertar este resultado.
    """
    recommendations = metrics.get("teacher_recommendations")
    if recommendations is None:
        # Métricas antiguas (tests previos a esta fase) sin la clave nueva:
        # nunca se inventa una recomendación con datos que no están.
        texts = [_NO_RECOMMENDATIONS_FALLBACK_TEXT]
    else:
        texts = [rec["teacher_facing_text"] for rec in recommendations[:MAX_INDIVIDUAL_RECOMMENDATIONS]]
    return "\n".join(f"{index}. {text}" for index, text in enumerate(texts, start=1))


def build_level_block_reference(levels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mapeo canónico nivel -> bloque documentado, para adjuntar a la evidencia.

    ÚNICA fuente de verdad: reutiliza `assign_block` (la misma función que ya
    usa `build_per_level`/`resumen_nivel`/los gráficos para asignar el bloque
    de cada nivel), no la reimplementa. `levels` es una lista de dicts con al
    menos "level_name" (y opcionalmente "bloque", que si viene ya calculado
    por el propio pipeline se usa tal cual en vez de volver a derivarlo, para
    no arriesgarse a que diverja). No existe un "nombre visible" del nivel
    distinto del identificador en el modelo de datos actual: se usa el
    identificador tal cual.
    """
    referencia = []
    for item in levels:
        level_name = item.get("level_name")
        if not level_name:
            continue
        bloque = item.get("bloque") or assign_block(level_name)
        referencia.append({"nivel": level_name, "bloque": bloque})
    return referencia


class EvidenceFact(NamedTuple):
    """Un hecho atómico de evidencia para las recomendaciones de Ollama.

    Corrección definitiva de la evidencia (revisión manual, P5, sección 1):
    cada hecho declara expresamente su alcance, la entidad a la que
    pertenece, la métrica, el valor (ya en español natural), una referencia
    de comparación cuando existe, el estado final si aplica, su
    clasificación (para que una "fortaleza" nunca pueda usarse como única
    justificación de una intervención correctiva) y el motivo de inclusión.
    Nunca contiene nombres internos de variables (`pct_superados`,
    `student_id`, etc.): eso solo vive en las claves de `metrics`, no en el
    texto que se envía al modelo.
    """

    metrica: str
    valor: str
    clasificacion: str  # "motivo de revisión" | "fortaleza" | "contexto descriptivo"
    motivo: str
    referencia: str | None = None
    estado: str | None = None
    interpretacion_permitida: str | None = None
    interpretacion_no_justificada: str | None = None
    valor_numerico: float | None = None  # para el validador (grounding); no se imprime como campo aparte


def _render_fact(fact: EvidenceFact) -> str:
    """Renderiza un hecho en una línea. Revisión manual (validación real con Ollama,

    sección 15): con evidencia muy larga (informe global, muchas entidades),
    el modelo llegó a limitarse a repetir la estructura de la evidencia en
    vez de redactar recomendaciones. Se recorta aquí "Interpretación
    permitida" (la menos crítica de las cuatro anotaciones) para acortar
    cada línea; "Interpretación NO justificada" se conserva porque fue la
    que mejor evitó, en esa misma validación, que el modelo confundiera
    niveles pendientes con niveles ya superados.
    """
    frase = f"{fact.metrica}: {fact.valor}."
    if fact.referencia:
        frase += f" Referencia de comparación: {fact.referencia}."
    if fact.estado:
        frase += f" Estado: {fact.estado}."
    frase += f" Clasificación: {fact.clasificacion}. Motivo: {fact.motivo}."
    if fact.interpretacion_no_justificada:
        frase += f" NO: {fact.interpretacion_no_justificada}."
    return f"  - {frase}"


def _render_entity(
    tipo: str,
    nombre: str,
    alcance: str,
    facts: list[EvidenceFact],
    bloque: str | None = None,
) -> str:
    """Un bloque de evidencia para UNA entidad (grupo/alumno/bloque/nivel), con

    todos sus hechos agrupados debajo. Cada entidad aparece una única vez en
    toda la evidencia (ver `build_block_facts` para la fusión de bloques):
    nunca hay dos cabeceras "- Bloque: X" para el mismo nombre canónico.
    """
    header = [f"- {tipo}: {nombre}", f"  Alcance: {alcance}"]
    if bloque:
        header.append(f"  Bloque canónico: {bloque}")
    cuerpo = "\n".join(_render_fact(fact) for fact in facts)
    return "\n".join(header) + "\n" + cuerpo


def build_qualitative_evidence_clase(metrics: dict[str, Any]) -> str:
    """Evidencia dinámica y estructurada (hechos atómicos) para las recomendaciones de clase.

    Construida en tiempo de ejecución, exclusivamente a partir de
    `metrics`: no hay ningún identificador de alumno, nombre de bloque,
    cifra ni volumen de datos fijo en este código, así que se adapta sola
    si cambian los alumnos, los intentos o el catálogo curricular.

    Alcance "grupo": progreso/fluidez/intentos/calidad medios del grupo
    (contexto descriptivo, nunca dato de un alumno concreto).
    Alcance "bloque": `metrics["bloques_relevantes"]` (`build_block_facts`),
    ya fusionado por nombre canónico: cada bloque aparece UNA sola vez, con
    todas sus cifras juntas (repetición, superación y calidad si hay
    muestra suficiente), para que Ollama no pueda mezclar dos entradas
    distintas del mismo bloque.
    Alcance "nivel": los niveles con más repetición de intentos del grupo,
    dejando explícito que la repetición no implica que no se superen.
    Alcance "alumno": los alumnos priorizados por la señal de apoyo, con
    los motivos ya en lenguaje natural (`qualitative_support_reasons`), sin
    la puntuación continua ni los pesos AHP.
    """
    entidades: list[str] = []

    grupo_facts: list[EvidenceFact] = []
    if _has_value(metrics.get("num_alumnos")):
        grupo_facts.append(
            EvidenceFact(
                metrica="número de alumnos con datos registrados",
                valor=_pluralize_es(int(metrics["num_alumnos"]), "alumno", "alumnos"),
                clasificacion="contexto descriptivo",
                motivo="dimensiona el resto de cifras del grupo",
                valor_numerico=float(metrics["num_alumnos"]),
            )
        )
    if _has_value(metrics.get("pct_superados_medio")):
        grupo_facts.append(
            EvidenceFact(
                metrica="porcentaje medio de niveles superados",
                valor=_format_pct_es(metrics["pct_superados_medio"]),
                clasificacion="contexto descriptivo",
                motivo="describe el progreso general del grupo, no el de un alumno concreto",
                interpretacion_permitida="sirve como referencia para comparar con un alumno, bloque o nivel",
                interpretacion_no_justificada="no puede citarse como si fuera el progreso de un alumno, bloque o nivel concreto",
                valor_numerico=float(metrics["pct_superados_medio"]),
            )
        )
    if _has_value(metrics.get("pct_a_la_primera_medio")):
        grupo_facts.append(
            EvidenceFact(
                metrica="porcentaje medio de niveles superados al primer intento",
                valor=_format_pct_es(metrics["pct_a_la_primera_medio"]),
                clasificacion="contexto descriptivo",
                motivo="describe la fluidez general del grupo, no la de un alumno concreto",
                interpretacion_no_justificada="no puede citarse como si fuera la fluidez de un alumno, bloque o nivel concreto",
                valor_numerico=float(metrics["pct_a_la_primera_medio"]),
            )
        )
    if _has_value(metrics.get("intentos_por_nivel_mediana")):
        grupo_facts.append(
            EvidenceFact(
                metrica="mediana de intentos por nivel entre los alumnos",
                valor=_format_intentos_es(metrics["intentos_por_nivel_mediana"]),
                clasificacion="contexto descriptivo",
                motivo="referencia de repetición de intentos del grupo",
                interpretacion_no_justificada="no puede citarse como si fuera el número de intentos de un alumno, bloque o nivel concreto",
                valor_numerico=float(metrics["intentos_por_nivel_mediana"]),
            )
        )
    if _has_value(metrics.get("pct_3_estrellas")):
        grupo_facts.append(
            EvidenceFact(
                metrica="porcentaje de niveles superados con calidad registrada del grupo que obtuvieron 3 estrellas",
                valor=_format_pct_es(metrics["pct_3_estrellas"]),
                clasificacion="fortaleza" if metrics["pct_3_estrellas"] >= 80 else "contexto descriptivo",
                motivo="describe la calidad general del grupo; una calidad alta no es, por sí sola, motivo de intervención",
                interpretacion_no_justificada="no puede atribuirse a un bloque o nivel concreto como si fuera su propia cifra",
                valor_numerico=float(metrics["pct_3_estrellas"]),
            )
        )
    if grupo_facts:
        entidades.append(_render_entity("Grupo", "el grupo", "grupo", grupo_facts))

    for bloque in metrics.get("bloques_relevantes") or []:
        motivos = bloque.get("motivos") or ["bloque relevante para la revisión docente"]
        motivo_txt = "; ".join(motivos)
        es_dificil = any("repetición" in motivo for motivo in motivos)
        es_baja_calidad = any("calidad" in motivo for motivo in motivos)
        facts = [
            EvidenceFact(
                metrica="mediana de intentos por nivel de este bloque",
                valor=_format_intentos_es(bloque["intentos_mediana"]),
                referencia=(
                    f"mediana del grupo: {_format_intentos_es(metrics['intentos_por_nivel_mediana'])}"
                    if _has_value(metrics.get("intentos_por_nivel_mediana"))
                    else None
                ),
                clasificacion="motivo de revisión" if es_dificil else "contexto descriptivo",
                motivo=motivo_txt,
                interpretacion_no_justificada="no puede atribuirse a otro bloque ni presentarse como una cifra del grupo entero",
                valor_numerico=bloque["intentos_mediana"],
            ),
            EvidenceFact(
                metrica="porcentaje de niveles de este bloque terminados con éxito",
                valor=_format_pct_es(bloque["tasa_exito_pct"]),
                clasificacion="fortaleza" if bloque["tasa_exito_pct"] >= 90 else "contexto descriptivo",
                motivo="describe el resultado final de este bloque; una tasa de éxito alta no es, por sí sola, motivo de intervención",
                interpretacion_no_justificada="no puede atribuirse a otro bloque ni presentarse como una cifra del grupo entero",
                valor_numerico=bloque["tasa_exito_pct"],
            ),
        ]
        if "estrellas_media_bloque" in bloque:
            facts.append(
                EvidenceFact(
                    metrica="calidad media de las soluciones de este bloque",
                    valor=f"{_format_es_decimal(bloque['estrellas_media_bloque'])} sobre 3 estrellas",
                    clasificacion="motivo de revisión" if es_baja_calidad else "fortaleza",
                    motivo=motivo_txt,
                    interpretacion_no_justificada="no puede atribuirse a otro bloque ni presentarse como una cifra del grupo entero",
                    valor_numerico=bloque["estrellas_media_bloque"],
                )
            )
            facts.append(
                EvidenceFact(
                    metrica="porcentaje de niveles superados con calidad registrada de este bloque que obtuvieron 3 estrellas",
                    valor=_format_pct_es(bloque["pct_3_estrellas_bloque"]),
                    clasificacion="motivo de revisión" if es_baja_calidad else "fortaleza",
                    motivo=motivo_txt,
                    interpretacion_no_justificada="no puede atribuirse a otro bloque ni presentarse como una cifra del grupo entero",
                    valor_numerico=bloque["pct_3_estrellas_bloque"],
                )
            )
        entidades.append(_render_entity("Bloque", bloque["bloque"], "bloque", facts))

    # Recortado a 3 (revisión manual, validación real, sección 15): con los 5
    # completos, sumados a los bloques y alumnos, la evidencia global se
    # volvía tan larga que el modelo llegó a limitarse a repetir su
    # estructura en vez de redactar recomendaciones.
    niveles_dificiles = (metrics.get("niveles_dificiles") or [])[:3]
    if niveles_dificiles:
        referencia_niveles = build_level_block_reference(niveles_dificiles)
        for item, original in zip(referencia_niveles, niveles_dificiles):
            tasa_exito = original.get("tasa_exito_pct")
            estado = (
                "todos los alumnos que lo intentaron acabaron superándolo"
                if tasa_exito is not None and tasa_exito >= 99.5
                else f"tasa de éxito del {_format_pct_es(tasa_exito)} entre los alumnos que lo intentaron"
            )
            facts = [
                EvidenceFact(
                    metrica="mediana de intentos entre los alumnos que lo intentaron",
                    valor=_format_intentos_es(original.get("intentos_mediana")),
                    referencia=(
                        f"mediana del grupo: {_format_intentos_es(metrics['intentos_por_nivel_mediana'])}"
                        if _has_value(metrics.get("intentos_por_nivel_mediana"))
                        else None
                    ),
                    estado=estado,
                    clasificacion="motivo de revisión",
                    motivo="nivel con más repetición de intentos del grupo",
                    interpretacion_permitida="puede usarse para proponer una actividad de consolidación sobre este nivel",
                    interpretacion_no_justificada="la repetición de intentos no implica que los alumnos no lo hayan superado",
                    valor_numerico=original.get("intentos_mediana"),
                )
            ]
            entidades.append(_render_entity("Nivel", item["nivel"], "nivel", facts, bloque=item["bloque"]))

    alumnos_prioritarios = [
        row for row in (metrics.get("senal_apoyo_ponderada") or []) if row.get("senal_apoyo")
    ][:3]
    if alumnos_prioritarios:
        for row in alumnos_prioritarios:
            motivos_alumno = qualitative_support_reasons(row)
            facts = [
                EvidenceFact(
                    metrica="motivos de la señal de apoyo",
                    valor="; ".join(motivos_alumno),
                    clasificacion="motivo de revisión",
                    motivo="alumno priorizado para revisión docente según el criterio operativo",
                    interpretacion_no_justificada="no puede aplicarse como conclusión para el grupo ni para otro alumno",
                )
            ]
            pendientes = row.get("niveles_pendientes")
            if pendientes:
                facts.append(
                    EvidenceFact(
                        metrica="número de niveles intentados que aún no ha superado",
                        valor=_format_niveles_es(int(pendientes)),
                        clasificacion="motivo de revisión",
                        motivo="niveles ya intentados por este alumno que todavía no ha superado",
                        interpretacion_no_justificada="no puede aplicarse como conclusión para el grupo ni presentarse como una cifra del grupo entero",
                        valor_numerico=float(pendientes),
                    )
                )
            entidades.append(_render_entity("Alumno", str(row["student_id"]), "alumno", facts))
    else:
        entidades.append(
            "- No hay alumnos priorizados para revisión docente con el criterio actual."
        )

    if not entidades:
        return "No hay actividad suficiente registrada para generar evidencia."

    cabecera = (
        "Cada hecho pertenece a UNA sola entidad (grupo, alumno, bloque o nivel), indicada en su "
        "cabecera; no debe aplicarse a ninguna otra. Una entidad clasificada como \"fortaleza\" "
        "describe un resultado positivo y no debe usarse, por sí sola, como motivo de una "
        "intervención correctiva."
    )
    return cabecera + "\n\n" + "\n\n".join(entidades)


def build_qualitative_evidence_alumno(metrics: dict[str, Any]) -> str:
    """Evidencia dinámica y estructurada (hechos atómicos) para las recomendaciones individuales.

    Corrección definitiva (revisión manual, P5, sección 2): separa siempre
    con claridad tres categorías de nivel que antes se mezclaban:

    A. Niveles PENDIENTES (`metrics["niveles_pendientes_detalle"]`): ya
       intentados y todavía no superados. Se incluyen SIEMPRE, con su
       identificador exacto, aunque solo tengan 1 intento y aunque no
       aparezcan entre los niveles con más intentos.
    B. Niveles superados con más intentos (`metrics["niveles_a_revisar"]`):
       ya superados, se incluyen como motivo de CONSOLIDACIÓN, nunca como
       pendientes.
    C. Niveles de referencia SIN intentos registrados: no hay evidencia de
       ese nivel para este alumno, no es una dificultad demostrada.

    Si no hay pendientes, se afirma expresamente que todos los niveles
    intentados están superados y que los niveles con más intentos listados
    no están pendientes, para que Ollama no tenga que inferirlo.
    """
    entidades: list[str] = []
    student_id = metrics.get("student_id")

    alumno_facts: list[EvidenceFact] = []
    niveles_intentados = metrics.get("niveles_intentados") or 0
    niveles_superados = metrics.get("niveles_superados") or 0
    if _has_value(niveles_intentados):
        alumno_facts.append(
            EvidenceFact(
                metrica="número de niveles distintos intentados",
                valor=_format_niveles_es(niveles_intentados),
                clasificacion="contexto descriptivo",
                motivo="dimensiona el resto de cifras de este alumno",
                valor_numerico=float(niveles_intentados),
            )
        )
    if _has_value(niveles_superados):
        alumno_facts.append(
            EvidenceFact(
                metrica="número de niveles superados",
                valor=_format_niveles_es(niveles_superados),
                clasificacion="fortaleza" if niveles_superados > 0 else "contexto descriptivo",
                motivo=(
                    "el alumno ha superado varios niveles; esta cifra por sí sola no es motivo de intervención"
                    if niveles_superados > 0
                    else "no se ha registrado ningún nivel superado todavía"
                ),
                interpretacion_no_justificada="no puede confundirse con el número de niveles pendientes ni con el de niveles intentados",
                valor_numerico=float(niveles_superados),
            )
        )
    pct_superados = metrics.get("pct_superados")
    media_clase = metrics.get("media_clase_pct_superados")
    if _has_value(pct_superados):
        alumno_facts.append(
            EvidenceFact(
                metrica="porcentaje de niveles intentados que ha superado",
                valor=_format_pct_es(pct_superados),
                referencia=(
                    f"media del grupo: {_format_pct_es(media_clase)}" if _has_value(media_clase) else None
                ),
                clasificacion="contexto descriptivo",
                motivo="progreso general de este alumno",
                valor_numerico=float(pct_superados),
            )
        )
    pct_primera = metrics.get("pct_superados_a_la_primera")
    media_primera = metrics.get("media_clase_pct_a_la_primera")
    if _has_value(pct_primera):
        alumno_facts.append(
            EvidenceFact(
                metrica="porcentaje de niveles superados al primer intento, sin repetir",
                valor=_format_pct_es(pct_primera),
                referencia=(
                    f"media del grupo: {_format_pct_es(media_primera)}" if _has_value(media_primera) else None
                ),
                clasificacion="contexto descriptivo",
                motivo="fluidez inicial de este alumno",
                valor_numerico=float(pct_primera),
            )
        )
    intentos_nivel = metrics.get("intentos_por_nivel")
    media_intentos = metrics.get("media_clase_intentos_por_nivel")
    if _has_value(intentos_nivel):
        alumno_facts.append(
            EvidenceFact(
                metrica="media de intentos por nivel intentado",
                valor=_format_intentos_es(intentos_nivel),
                referencia=(
                    f"media del grupo: {_format_intentos_es(media_intentos)}"
                    if _has_value(media_intentos)
                    else None
                ),
                clasificacion="contexto descriptivo",
                motivo="repetición general de intentos de este alumno",
                valor_numerico=float(intentos_nivel),
            )
        )
    pct_3_estrellas = metrics.get("pct_3_estrellas")
    if _has_value(pct_3_estrellas):
        alumno_facts.append(
            EvidenceFact(
                metrica="porcentaje de niveles superados con calidad registrada que obtuvieron 3 estrellas",
                valor=_format_pct_es(pct_3_estrellas),
                clasificacion="fortaleza" if pct_3_estrellas >= 80 else "contexto descriptivo",
                motivo="calidad general de las soluciones de este alumno; una calidad alta no es, por sí sola, motivo de intervención",
                valor_numerico=float(pct_3_estrellas),
            )
        )
    if student_id:
        entidades.append(_render_entity("Alumno", str(student_id), "alumno", alumno_facts))

    # A. Niveles pendientes: SIEMPRE completo, sin límite de cantidad ni de
    # intentos (nunca se filtra por el ranking de "más intentos").
    pendientes_detalle = metrics.get("niveles_pendientes_detalle") or []
    if pendientes_detalle:
        referencia_pendientes = build_level_block_reference(pendientes_detalle)
        for item, original in zip(referencia_pendientes, pendientes_detalle):
            facts = [
                EvidenceFact(
                    metrica="número de intentos registrados",
                    valor=_format_intentos_es(original.get("num_intentos")),
                    estado="no superado",
                    clasificacion="motivo de revisión",
                    motivo=f"nivel intentado por el alumno {student_id} que todavía no ha superado",
                    interpretacion_no_justificada="no implica que el alumno no haya superado el resto de niveles intentados",
                    valor_numerico=original.get("num_intentos"),
                )
            ]
            entidades.append(_render_entity("Nivel", item["nivel"], "nivel", facts, bloque=item["bloque"]))
    elif niveles_intentados > 0:
        entidades.append(
            "- El alumno ha superado todos los niveles que ha intentado. Alcance: alumno. Clasificación: "
            "fortaleza. Motivo: no queda ningún nivel intentado sin superar."
        )

    # B. Niveles superados con más intentos: SOLO consolidación, nunca pendientes.
    niveles_a_revisar = metrics.get("niveles_a_revisar") or []
    superados_con_repeticion = [item for item in niveles_a_revisar if item.get("superado")]
    if superados_con_repeticion:
        referencia_repeticion = build_level_block_reference(superados_con_repeticion)
        nota_pendientes = (
            "no está pendiente: ya está superado" if not pendientes_detalle
            else "está superado; no debe confundirse con los niveles pendientes indicados arriba"
        )
        for item, original in zip(referencia_repeticion, superados_con_repeticion):
            facts = [
                EvidenceFact(
                    metrica="número de intentos hasta superarlo",
                    valor=_format_intentos_es(original.get("num_intentos")),
                    estado="superado",
                    clasificacion="motivo de revisión" if original.get("num_intentos", 0) > 2 else "contexto descriptivo",
                    motivo=f"nivel superado por el alumno {student_id} que necesitó varios intentos; sirve como motivo de consolidación, no de intervención correctiva",
                    interpretacion_permitida="puede usarse para proponer una actividad de consolidación sobre este nivel",
                    interpretacion_no_justificada=f"este nivel {nota_pendientes}",
                    valor_numerico=original.get("num_intentos"),
                )
            ]
            entidades.append(_render_entity("Nivel", item["nivel"], "nivel", facts, bloque=item["bloque"]))

    # C. Niveles de referencia sin intentos registrados: ausencia de evidencia, no dificultad.
    sin_intentos = metrics.get("niveles_sin_intentos_registrados") or 0
    if sin_intentos > 0:
        entidades.append(
            "- "
            + f"Hay {_format_niveles_es(sin_intentos)} de referencia sin ningún intento registrado de "
            f"este alumno. Alcance: alumno. Clasificación: contexto descriptivo. Motivo: son niveles de "
            "referencia que este alumno no ha intentado todavía. Interpretación NO "
            "justificada: no equivalen a niveles pendientes ni a una dificultad demostrada."
        )

    # Bloques de calidad de este alumno (ya excluyentes entre sí por construcción).
    for etiqueta, lista in (("mejor", metrics.get("bloque_mejor_calidad")), ("peor", metrics.get("bloque_peor_calidad"))):
        for bloque in lista or []:
            facts = [
                EvidenceFact(
                    metrica="calidad media de las soluciones de este alumno en este bloque",
                    valor=f"{_format_es_decimal(bloque['estrellas_media_bloque'])} sobre 3 estrellas",
                    clasificacion="fortaleza" if etiqueta == "mejor" else "motivo de revisión",
                    motivo=f"es el bloque con {'mejor' if etiqueta == 'mejor' else 'menor'} calidad relativa de este alumno",
                    interpretacion_no_justificada="no puede atribuirse a otro bloque ni presentarse como una cifra del grupo entero",
                    valor_numerico=bloque["estrellas_media_bloque"],
                ),
                EvidenceFact(
                    metrica="porcentaje de niveles superados con calidad registrada de este alumno en este bloque que obtuvieron 3 estrellas",
                    valor=_format_pct_es(bloque["pct_3_estrellas_bloque"]),
                    clasificacion="fortaleza" if etiqueta == "mejor" else "motivo de revisión",
                    motivo=f"es el bloque con {'mejor' if etiqueta == 'mejor' else 'menor'} calidad relativa de este alumno",
                    interpretacion_no_justificada="no puede atribuirse a otro bloque ni presentarse como una cifra del grupo entero",
                    valor_numerico=bloque["pct_3_estrellas_bloque"],
                ),
            ]
            entidades.append(_render_entity("Bloque", bloque["bloque"], "bloque", facts))

    if not entidades:
        return "No hay actividad suficiente registrada para generar evidencia."

    cabecera = (
        "Cada hecho pertenece a UNA sola entidad (el alumno, un bloque o un nivel), indicada en su "
        "cabecera; no debe aplicarse a ninguna otra ni al grupo. Los niveles con estado \"no "
        "superado\" son los ÚNICOS niveles pendientes: cualquier otro nivel mencionado, aunque haya "
        "necesitado varios intentos, está superado. Una entidad clasificada como \"fortaleza\" "
        "describe un resultado positivo y no debe usarse, por sí sola, como motivo de una "
        "intervención correctiva."
    )
    return cabecera + "\n\n" + "\n\n".join(entidades)


# Prompt MÍNIMO (revisión manual, P5, sección 6): antes había decenas de
# prohibiciones y ejemplos basados en los errores reales observados en una
# tanda de respuestas concretas; la evaluación controlada (diagnóstico
# previo a esta corrección) mostró que, con una evidencia limpia y
# suficiente, un prompt corto de ~6 reglas generales basta para que el
# modelo redacte de forma fiel, sin necesidad de una lista interminable de
# reglas específicas por error. La fidelidad fina (cifra-entidad, alcance,
# identificadores, fortaleza-como-única-razón, expresiones vagas) la
# comprueba el validador determinista (`find_semantic_structure_violations`,
# `find_scope_violations`, `find_linguistic_violations`), no el prompt.
# ÚNICA fuente de verdad compartida por build_prompt_recomendaciones_clase y
# build_prompt_recomendaciones_alumno: no se duplica el texto entre ambas.
def _recommendation_instructions(num_candidatos: int) -> str:
    """Instrucciones dinámicas: exactamente una recomendación por candidato
    (corrección definitiva, P6, sección 5). Ya no se pide "entre 3 y 5": el
    número exacto lo determina la selección determinista de candidatos
    (`select_global_recommendation_candidates`/
    `select_individual_recommendation_candidates`), nunca un rango fijo. A
    Ollama no se le pide elegir entre hechos: la selección ya está hecha;
    solo redacta la prosa de cada candidato ya elegido.
    """
    candidatos_frase = _pluralize_es(num_candidatos, "candidato de recomendación ya seleccionado", "candidatos de recomendación ya seleccionados")
    recomendaciones_frase = _pluralize_es(num_candidatos, "recomendación docente natural", "recomendaciones docentes naturales")
    lista_frase = _pluralize_es(num_candidatos, "recomendación", "recomendaciones")
    return f"""Eres un asesor pedagógico. A continuación tienes EXACTAMENTE {candidatos_frase}. Redacta EXACTAMENTE {recomendaciones_frase}, una por cada candidato, en el mismo orden, sin añadir, fusionar, omitir ni sustituir ningún candidato por otro.

Reglas:
1. Utiliza únicamente los datos de "Evidencia", "Referencia" y "Motivo de selección" del candidato correspondiente. No inventes causas, emociones, errores conceptuales ni contenidos de los ejercicios. Respeta la lista "No permitido" de cada candidato.
2. Cada recomendación debe respetar el "Alcance" y la "Entidad" exacta del candidato; no la apliques a una entidad ni a un bloque distintos, y no la generalices a "otros niveles similares" u "otros alumnos" sin nombrarlos uno a uno.
3. Redacta cada recomendación como una frase natural de una o dos oraciones, empezando con un verbo en infinitivo (p. ej. "Revisar...", "Proponer...", nunca "Revisa..." ni "Propón..."), que integre con naturalidad la entidad exacta, el dato de "Evidencia" que la justifica, una acción concreta tomada de "Acciones permitidas" y la "Finalidad" indicada. No escribas etiquetas técnicas como "Evidencia:", "Acción:", "Finalidad:", "Motivo:" o "Clasificación:", y no repitas la misma finalidad dos veces.
4. Si la "Referencia" del candidato indica una comparación "similar a la referencia", no la describas como una diferencia alta, baja o preocupante.
5. Conserva literalmente los identificadores técnicos de alumnos y niveles (p. ej. "conditionals_9"): no los traduzcas ni los alteres.
6. Escribe en español natural, con destinatarios humanos claros (nunca un pronombre sin decir a quién se refiere) y sin nombres internos de variables.
7. No combines dos candidatos en una misma recomendación ni utilices la entidad, la acción, la finalidad o una cifra de otro candidato.

Devuelve únicamente una lista numerada de {lista_frase}, sin título ni texto adicional."""


def _retry_notice(retry_reasons: list[str] | None) -> str:
    if not retry_reasons:
        return ""
    bullets = "\n".join(f"- {reason}" for reason in retry_reasons)
    return (
        "\nATENCIÓN: la respuesta anterior no es válida por estos motivos:\n"
        f"{bullets}\n"
        "Redacta nuevamente TODAS las recomendaciones cumpliendo estrictamente las instrucciones "
        "anteriores y utilizando exclusivamente la evidencia proporcionada.\n"
    )


def build_prompt_recomendaciones_clase(
    metrics: dict[str, Any], retry_reasons: list[str] | None = None
) -> str:
    """Único prompt que recibe Ollama para el informe global: solo recomendaciones,
    a partir ÚNICAMENTE de los candidatos ya seleccionados de forma determinista
    (`metrics["recommendation_candidates"]`, ver `select_global_recommendation_candidates`
    y `render_candidate_evidence`; corrección definitiva, P6, sección 4).

    Ollama ya no recibe la evidencia completa de bloques/niveles/alumnos
    (`build_qualitative_evidence_clase` se conserva solo para auditoría /
    informe técnico): recibe como máximo 4 candidatos, cada uno con su
    alcance, entidad, evidencia, referencia de comparación ya clasificada,
    motivo de selección, acciones permitidas y finalidad observable. Si
    `retry_reasons` no es None, es el único reintento controlado tras una
    primera respuesta inválida (ver `_generate_recommendations_with_retry`
    en app.py), con la lista concreta de incumplimientos detectados.
    """
    candidates = metrics.get("recommendation_candidates") or []
    evidence = render_candidate_evidence(candidates)
    instructions = _recommendation_instructions(len(candidates))
    return f"""
{instructions}
{_retry_notice(retry_reasons)}
CANDIDATOS:
{evidence}

Formato obligatorio: SOLO la lista numerada (1. ...\n2. ...\n3. ...), sin título ni texto adicional. Máximo 200 palabras.
""".strip()


def build_prompt_recomendaciones_alumno(
    metrics: dict[str, Any], retry_reasons: list[str] | None = None
) -> str:
    """Único prompt que recibe Ollama para el informe individual: solo recomendaciones,
    a partir ÚNICAMENTE de los candidatos ya seleccionados de forma determinista
    (`metrics["recommendation_candidates"]`, ver
    `select_individual_recommendation_candidates` y `render_candidate_evidence`;
    corrección definitiva, P6, sección 4).

    No incluye etiqueta de cluster, centroides, silhouette ni ningún otro
    dato de `metrics["clustering"]`, ni la evidencia completa de
    `build_qualitative_evidence_alumno` (se conserva solo para auditoría /
    informe técnico). Si `retry_reasons` no es None, es el único reintento
    controlado tras una primera respuesta inválida, con la lista concreta de
    incumplimientos detectados.
    """
    candidates = metrics.get("recommendation_candidates") or []
    evidence = render_candidate_evidence(candidates)
    instructions = _recommendation_instructions(len(candidates))
    return f"""
{instructions}

Estas recomendaciones son para el alumno con identificador pseudonimizado {metrics['student_id']}.
{_retry_notice(retry_reasons)}
CANDIDATOS:
{evidence}

Formato obligatorio: SOLO la lista numerada (1. ...\n2. ...\n3. ...\n4. ...), sin título ni texto adicional. Máximo 190 palabras.
""".strip()


def render_individual_summary_section(metrics: dict[str, Any]) -> tuple[str, bool]:
    """"Resumen del recorrido" (fase 6, informe individual): fusiona lo que

    antes eran 4 secciones separadas (Progreso, Fluidez, Intentos por nivel,
    Calidad de soluciones), que entre ellas repetían cifras (p. ej.
    "niveles intentados" aparecía en Progreso Y en Intentos por nivel) —
    instrucción explícita de esta fase: "sin repetir la misma cifra en
    varias secciones". Cada cifra aparece una única vez.

    "Niveles pendientes" son niveles YA INTENTADOS que aun no se han
    superado, no niveles nunca intentados (ver
    "niveles_sin_intentos_registrados" en `build_individual_metrics`): la
    frase lo deja explícito para no leerse como si el alumno hubiera
    agotado todos los niveles de referencia (revisión manual anterior,
    fase 4; el texto se conserva literal, no se reescribe).
    """
    pendientes = metrics["niveles_pendientes"]
    intentados = metrics["niveles_intentados"]
    if pendientes > 0:
        pendientes_texto = f"De esos niveles intentados, {pendientes} permanecen sin superar."
    elif intentados > 0:
        pendientes_texto = "El alumno ha superado todos los niveles que ha intentado."
    else:
        pendientes_texto = "No se han identificado niveles intentados que permanezcan sin superar."
    body = (
        f"El alumno {metrics['student_id']} ha intentado {intentados} niveles y ha "
        f"superado {metrics['niveles_superados']}. {pendientes_texto} El porcentaje de niveles "
        f"superados es del {metrics['pct_superados']}%."
    )
    sin_intentos = metrics.get("niveles_sin_intentos_registrados", 0)
    if sin_intentos > 0:
        body += (
            f" Hay {sin_intentos} niveles de referencia sin ningún intento registrado de este "
            "alumno; esta situación no equivale a niveles intentados que permanezcan sin superar "
            "(puede deberse a que aun no estan desbloqueados o alcanzados en la version "
            "progresiva de Articoding, no necesariamente a que se hayan omitido)."
        )

    if _has_value(metrics.get("intentos_por_nivel")):
        body += (
            f" Ha realizado {metrics['intentos_totales']} intentos en total (media de "
            f"{_format_es_decimal(metrics['intentos_por_nivel'])} intentos por nivel) y ha superado "
            f"el {metrics['pct_superados_a_la_primera']}% de los niveles intentados en el primer intento."
        )
    else:
        body += " No hay intentos registrados para este alumno para calcular los intentos por nivel."

    if _has_value(metrics.get("media_estrellas")):
        # Coma decimal (misma convención que el resto de esta sección, p. ej.
        # "intentos por nivel" un poco más arriba): a diferencia de
        # `render_global_quality_section` (informe global, sin tocar), aquí
        # las dos cifras conviven en la misma frase que otras con coma, así
        # que un punto decimal desentonaría de forma visible.
        body += (
            f" La calidad registrada por el juego muestra una media de "
            f"{_format_es_decimal(metrics['media_estrellas'])} estrellas "
            f"({_format_es_decimal(metrics['pct_3_estrellas'])}% de los niveles superados con calidad "
            "registrada obtuvieron 3 estrellas)."
        )

    return f"## Resumen del recorrido\n\n{body}", True


def render_individual_sessions_section(metrics: dict[str, Any]) -> tuple[str, bool]:
    """Seccion opcional: si no se ha detectado ninguna sesión, no hay nada que mostrar.

    A diferencia del resto de secciones, la ausencia de sesiones no se
    presenta como "sin datos" sino que la seccion completa se omite (mismo
    comportamiento que tenia el informe determinista antes de esta
    refactorizacion): devolver cadena vacia hace que el ensamblador la
    salte por completo. Revision manual (P4): se simplifica el texto a la
    informacion util para el profesor (cuantas sesiones y cuantos intentos
    quedaron sin finalizar), sin las advertencias metodologicas sobre
    asistencia/continuidad (ese detalle queda en el informe tecnico).
    """
    detected = metrics.get("sesiones_detectadas") or 0
    if not detected:
        return "", False
    note = "Se ha detectado 1 sesión registrada." if detected == 1 else f"Se han detectado {detected} sesiones registradas."
    body = f"{note} Intentos iniciados sin finalización registrada: {metrics['intentos_incompletos']}."
    return f"## Sesiones registradas\n\n{body}", True


# Tolerancias de comparación frente a una referencia (revisión manual,
# secciones 7 y 13 de las revisiones sucesivas): por debajo de la
# tolerancia se considera "similar"; por encima, "superior"/"inferior"
# según el signo de la diferencia. Puntos porcentuales para indicadores en
# %; unidades de intentos para intentos por nivel; estrellas para calidad.
# Son umbrales operativos elegidos para esta vista docente simplificada, no
# un resultado estadístico validado. ÚNICA fuente de verdad: ni Ollama ni
# ningún otro código deciden "libremente" si una diferencia es grande.
_COMPARISON_TOLERANCE_PCT = 5.0
_COMPARISON_TOLERANCE_INTENTOS = 0.2
_COMPARISON_TOLERANCE_ESTRELLAS = 0.2


def _classify_magnitude(valor: float, referencia: float, tolerancia: float) -> str:
    """Única fuente de verdad de "similar"/"superior"/"inferior" frente a una referencia.

    Compara únicamente la MAGNITUD (una diferencia dentro de `tolerancia`
    es "similar"); no emite ningún juicio de mejor/peor (p.ej. más intentos
    por nivel no es "peor" aquí, solo "superior" en valor). Reutilizada por
    `_compare_to_class_label` (tabla de comparación, sección 13) y por
    `classify_comparison_to_reference` (selección de candidatos de
    recomendación, sección 7): un valor de 1,61 frente a una referencia de
    1,65 con tolerancia 0,2 es SIEMPRE "similar" en ambos sitios, nunca "alta
    repetición" en uno y "normal" en el otro.
    """
    diferencia = valor - referencia
    if abs(diferencia) <= tolerancia:
        return "similar"
    return "superior" if diferencia > 0 else "inferior"


def _compare_to_class_label(valor_alumno: float, valor_clase: float, tolerancia: float) -> str:
    """"similar"/"ligeramente superior"/"ligeramente inferior", para la tabla de

    comparación individual (sección 13) y su frase de lectura.
    """
    etiqueta = _classify_magnitude(valor_alumno, valor_clase, tolerancia)
    if etiqueta == "similar":
        return "similar"
    return "ligeramente superior" if etiqueta == "superior" else "ligeramente inferior"


def classify_comparison_to_reference(valor: float, referencia: float, tolerancia: float) -> str:
    """"por encima de la referencia"/"similar a la referencia"/"por debajo de la

    referencia": la interpretación comparativa que llega YA CALCULADA en
    cada `RecommendationCandidate` (sección 7 de la revisión manual), para
    que Ollama nunca tenga que decidir por su cuenta si un valor es alto o
    bajo. Misma matemática que `_compare_to_class_label`
    (`_classify_magnitude`), con la terminología usada en los candidatos.
    """
    etiqueta = _classify_magnitude(valor, referencia, tolerancia)
    if etiqueta == "similar":
        return "similar a la referencia"
    return "por encima de la referencia" if etiqueta == "superior" else "por debajo de la referencia"


class RecommendationCandidate(NamedTuple):
    """Candidato determinista a recomendación docente (corrección definitiva, P6).

    Independiente de `EvidenceFact`: mientras un `EvidenceFact` puede
    describir TODA la información calculada (para auditoría o el informe
    técnico), un `RecommendationCandidate` es SOLO lo que de verdad puede
    convertirse en una recomendación accionable. Ollama ya no recibe la
    evidencia completa: recibe ÚNICAMENTE la lista de candidatos ya
    seleccionada de forma determinista y dinámica
    (`select_global_recommendation_candidates`/
    `select_individual_recommendation_candidates`), nunca hardcodeada.
    """

    candidate_id: str
    alcance: str  # "grupo" | "alumno" | "bloque" | "nivel"
    entidad: str
    identificador_tecnico: str | None
    estado: str | None
    evidencia_principal: str
    referencia_comparacion: str | None
    motivo_seleccion: str
    clasificacion: str  # "revisión prioritaria" | "consolidación" | "seguimiento"
    acciones_permitidas: tuple[str, ...]
    finalidad_observable: str
    inferencias_prohibidas: tuple[str, ...]
    valor_numerico: float | None = None
    bloque: str | None = None
    alumno: str | None = None


_CANDIDATE_MIN_QUALITY_SAMPLE = 2  # niveles_con_estrellas mínimo documentado para comparar calidad de bloque


def _canonical_block_rank(bloque: str | None) -> int:
    """Posición del bloque en el orden pedagógico documentado (P6, ajuste 3: último

    criterio de desempate). Se calcula en el momento (no como constante de módulo)
    a partir de `NAVIGATION_BLOCK_ORDER` + `assign_block` -la misma fuente que ya
    usa `infer_curriculum_order`-, en vez de duplicar a mano una lista de nombres
    en español: un bloque nuevo que no exista todavía en esas dos fuentes queda al
    final, nunca hardcodeado.
    """
    orden = [assign_block(f"{prefix}_1") for prefix in NAVIGATION_BLOCK_ORDER]
    if bloque in orden:
        return orden.index(bloque)
    return len(orden)


def _candidate_tiebreak_key(
    intentos_mediana: float | None,
    referencia_intentos: float | None,
    estrellas_media_bloque: float | None,
    muestra: int | None,
    bloque: str | None,
) -> tuple[float, float, int, int]:
    """Desempate determinista entre candidatos con la misma repetición (P6, ajuste 3).

    Nunca se selecciona por el simple orden de aparición del DataFrame: con
    la misma repetición, gana (1) la mayor diferencia respecto a la
    referencia del grupo, luego (2) la calidad relativamente menor, luego
    (3) el mayor número de observaciones, y por último (4) el orden
    canónico del bloque (`_canonical_block_rank`). Se usa como clave de
    ordenación ASCENDENTE: los valores que deben "ganar" (mayor diferencia,
    menor calidad, más observaciones) se niegan donde corresponda para que
    ordenen primero.
    """
    diferencia = abs((intentos_mediana or 0.0) - (referencia_intentos or 0.0))
    calidad = estrellas_media_bloque if estrellas_media_bloque is not None else float("inf")
    observaciones = muestra if muestra is not None else 0
    return (-diferencia, calidad, -observaciones, _canonical_block_rank(bloque))


def _first_pending_level_for_student(per_level: pd.DataFrame | None, student_id: str) -> dict[str, Any] | None:
    """Nivel pendiente prioritario (más intentos primero) de un alumno concreto.

    Usa la MISMA definición de "pendiente" que `build_individual_metrics`
    (intentado y no superado). Permite que el candidato de alumno del
    informe global (sección 2) nombre un nivel concreto en vez de solo la
    puntuación de apoyo.
    """
    if per_level is None or per_level.empty:
        return None
    student_levels = per_level[per_level["student_id"].eq(student_id) & ~per_level["superado"]]
    if student_levels.empty:
        return None
    row = student_levels.sort_values(["num_intentos", "level_name"], ascending=[False, True]).iloc[0]
    return {
        "level_name": str(row["level_name"]),
        "bloque": str(row["bloque"]),
        "num_intentos": int(row["num_intentos"]),
    }


def _bloque_top_level_evidence(per_level: pd.DataFrame | None, bloque: str) -> tuple[str, str | None, float] | None:
    """Nivel concreto con mayor mediana de intentos DENTRO de `bloque`,
    calculado dinámicamente a partir de `per_level` (nunca hardcodeado: sin
    tabla de niveles conocidos, solo agrupa lo que haya en los datos
    cargados). Evita que una recomendación de bloque solo diga "selecciona
    uno de los niveles..." sin indicar cuál.

    Devuelve `(clausula_evidencia, identificador_o_None, cifra)`:
    - Un único nivel con la mediana más alta: identificador fijado (puede
      exigirse como hecho estructurado) y la cláusula cita ese nivel.
    - Varios niveles empatados: identificador `None` (no hay un único nivel
      que exigir), la cláusula lista los niveles empatados y aclara que el
      docente puede elegir cualquiera de ellos.
    - Sin datos suficientes: `None` (el llamador conserva el
      comportamiento anterior, sin nivel concreto).
    """
    if per_level is None or per_level.empty:
        return None
    if not {"bloque", "level_name", "num_intentos"}.issubset(per_level.columns):
        return None
    subset = per_level[per_level["bloque"].eq(bloque)]
    if subset.empty:
        return None
    medianas = subset.groupby("level_name")["num_intentos"].median()
    if medianas.empty:
        return None
    top_valor = float(medianas.max())
    ganadores = sorted(str(nombre) for nombre in medianas[medianas == top_valor].index.tolist())
    cifra = _format_intentos_es(top_valor)
    if len(ganadores) == 1:
        nivel = ganadores[0]
        return f"la mayor mediana de intentos del bloque ({cifra}), en el nivel {nivel}", nivel, top_valor
    lista = ", ".join(ganadores)
    return (
        f"un empate entre varios niveles con la mayor mediana de intentos del bloque ({cifra}): "
        f"{lista} (el docente puede elegir cualquiera de ellos)"
    ), None, top_valor


def _candidate_dedupe_key(candidate: RecommendationCandidate) -> tuple:
    """Clave determinista para detectar candidatos duplicados o equivalentes.

    Mismo ámbito, alumno, bloque, nivel/entidad concreta (identificador
    técnico cuando existe, si no la entidad) y primera acción permitida: dos
    candidatos con la misma clave producirían, en la práctica, la misma
    recomendación final. Protección determinista y comprobable, sin
    comparación semántica: solo compara estos campos ya calculados.
    """
    accion_principal = candidate.acciones_permitidas[0] if candidate.acciones_permitidas else None
    return (
        candidate.alcance,
        candidate.alumno,
        candidate.bloque,
        candidate.identificador_tecnico or candidate.entidad,
        accion_principal,
    )


def _deduplicate_candidates(
    candidates: list[RecommendationCandidate], max_candidates: int,
) -> list[RecommendationCandidate]:
    """Elimina candidatos duplicados o equivalentes (misma clave, ver

    `_candidate_dedupe_key`), conservando el primero de cada clave y el
    orden original, antes de acotar a `max_candidates`. Última red de
    seguridad: la propia selección ya evita, en la mayoría de los casos,
    recomendar el mismo nivel como candidato de "nivel" y como nivel
    destacado de un "bloque" (ver `_niveles_ya_recomendados` en
    `select_global_recommendation_candidates`), pero esta función protege
    también cualquier otra coincidencia exacta.
    """
    seen: set[tuple] = set()
    result: list[RecommendationCandidate] = []
    for candidate in candidates:
        key = _candidate_dedupe_key(candidate)
        if key in seen:
            continue
        seen.add(key)
        result.append(candidate)
        if len(result) >= max_candidates:
            break
    return result


def select_global_recommendation_candidates(
    metrics: dict[str, Any],
    resumen_bloque: pd.DataFrame,
    quality_by_block: pd.DataFrame | None,
    per_level: pd.DataFrame | None = None,
    max_candidates: int = 4,
) -> list[RecommendationCandidate]:
    """Selección determinista y dinámica de candidatos para el informe global.

    Corrección definitiva (P6, sección 2): máximo `max_candidates` (4 por
    defecto), nunca todos los bloques/niveles/alumnos disponibles. Un
    bloque solo se selecciona por repetición si su mediana de intentos
    supera la referencia del grupo más allá de la tolerancia documentada
    (`classify_comparison_to_reference`); por calidad, además, solo con una
    muestra mínima documentada (`_CANDIDATE_MIN_QUALITY_SAMPLE`) y una
    diferencia real frente a la calidad media del grupo. Nunca selecciona
    un bloque solo por ocupar una posición baja en un ranking: si todos los
    resultados son altos y próximos entre sí (dentro de la tolerancia),
    ninguno se selecciona por ese criterio.
    """
    candidates: list[RecommendationCandidate] = []
    referencia_intentos = metrics.get("intentos_por_nivel_mediana")
    referencia_estrellas = metrics.get("media_estrellas")

    # Calidad de cada bloque (media de estrellas y muestra), disponible para
    # TODOS los bloques con datos, no solo los que ya tienen motivo "calidad":
    # el desempate determinista (P6, ajuste 3) necesita esta información
    # incluso para un bloque seleccionado solo por repetición.
    calidad_por_bloque: dict[str, dict[str, Any]] = {}
    if quality_by_block is not None and not quality_by_block.empty:
        for _, row in quality_by_block.iterrows():
            calidad_por_bloque[str(row["bloque"])] = {
                "estrellas_media_bloque": float(row["estrellas_media_bloque"]),
                "niveles_con_estrellas": int(row["niveles_con_estrellas"]),
            }

    bloque_info: dict[str, dict[str, Any]] = {}
    if resumen_bloque is not None and not resumen_bloque.empty and _has_value(referencia_intentos):
        for _, row in resumen_bloque.iterrows():
            comparacion = classify_comparison_to_reference(
                float(row["intentos_mediana"]), float(referencia_intentos), _COMPARISON_TOLERANCE_INTENTOS
            )
            if comparacion == "por encima de la referencia":
                info = bloque_info.setdefault(str(row["bloque"]), {"motivos": []})
                info["motivos"].append("repetición")
                info["intentos_mediana"] = float(row["intentos_mediana"])

    if quality_by_block is not None and not quality_by_block.empty and _has_value(referencia_estrellas):
        for _, row in quality_by_block.iterrows():
            if row["niveles_con_estrellas"] < _CANDIDATE_MIN_QUALITY_SAMPLE:
                continue
            comparacion = classify_comparison_to_reference(
                float(row["estrellas_media_bloque"]), float(referencia_estrellas), _COMPARISON_TOLERANCE_ESTRELLAS
            )
            if comparacion == "por debajo de la referencia":
                info = bloque_info.setdefault(str(row["bloque"]), {"motivos": []})
                info["motivos"].append("calidad")
                info["estrellas_media_bloque"] = float(row["estrellas_media_bloque"])

    def _bloque_sort_key(item: tuple[str, dict[str, Any]]) -> tuple:
        bloque_nombre, info = item
        calidad_info = calidad_por_bloque.get(bloque_nombre, {})
        estrellas = info.get("estrellas_media_bloque", calidad_info.get("estrellas_media_bloque"))
        muestra = calidad_info.get("niveles_con_estrellas")
        return (
            0 if "repetición" in info["motivos"] else 1,
        ) + _candidate_tiebreak_key(info.get("intentos_mediana"), referencia_intentos, estrellas, muestra, bloque_nombre)

    bloques_ordenados = sorted(bloque_info.items(), key=_bloque_sort_key)
    for bloque, info in bloques_ordenados[:2]:
        motivos = info["motivos"]
        evidencia_partes = []
        nivel_repetido = None
        valor_numerico_bloque = info.get("intentos_mediana")
        if info.get("intentos_mediana") is not None:
            # Sección 5 (revisión manual): en vez de solo la mediana agregada
            # del bloque, se identifica -de forma dinámica, a partir de
            # `per_level`- el nivel concreto con mayor repetición dentro de
            # este bloque, para que la recomendación no obligue al docente a
            # buscarlo por su cuenta. Sin datos suficientes, se conserva la
            # cláusula agregada anterior como respaldo.
            nivel_top = _bloque_top_level_evidence(per_level, bloque)
            if nivel_top is not None:
                clausula, nivel_repetido, top_valor = nivel_top
                evidencia_partes.append(clausula)
                valor_numerico_bloque = top_valor
            else:
                evidencia_partes.append(f"mediana de {_format_intentos_es(info['intentos_mediana'])} por nivel")
        if info.get("estrellas_media_bloque") is not None:
            evidencia_partes.append(
                f"calidad media de {_format_es_decimal(info['estrellas_media_bloque'])} sobre 3 estrellas"
            )
        motivo_texto = "; ".join(
            (["repetición de intentos por encima de la referencia del grupo"] if "repetición" in motivos else [])
            + (["calidad relativa por debajo de la referencia del grupo"] if "calidad" in motivos else [])
        )
        if nivel_repetido is not None:
            accion_principal = f"realizar una resolución guiada del nivel {nivel_repetido} en clase"
        else:
            accion_principal = (
                "seleccionar uno de los niveles de este bloque con más repetición de intentos y realizar una "
                "resolución guiada en clase"
            )
        candidates.append(
            RecommendationCandidate(
                candidate_id=f"bloque:{bloque}",
                alcance="bloque",
                entidad=bloque,
                identificador_tecnico=nivel_repetido,
                estado=None,
                evidencia_principal="; ".join(evidencia_partes),
                referencia_comparacion=(
                    f"mediana del grupo: {_format_intentos_es(referencia_intentos)}"
                    if "repetición" in motivos
                    else f"calidad media del grupo: {_format_es_decimal(referencia_estrellas)} sobre 3 estrellas"
                ),
                motivo_seleccion=motivo_texto,
                clasificacion="revisión prioritaria",
                acciones_permitidas=(
                    accion_principal,
                    "detenerse después de cada paso para que los alumnos expliquen la decisión tomada",
                ),
                finalidad_observable="observar en qué paso concreto aparecen las dudas del grupo en este bloque",
                inferencias_prohibidas=(
                    "atribuir esta cifra a otro bloque o presentarla como una cifra del grupo entero",
                    "afirmar una causa concreta de la repetición o de la calidad",
                ),
                valor_numerico=valor_numerico_bloque,
                bloque=bloque,
                alumno=None,
            )
        )

    # Protección contra duplicados/candidatos equivalentes (determinista, sin
    # comparación semántica): un nivel ya destacado como el más repetido de
    # un bloque no vuelve a proponerse como candidato de "nivel" ni como
    # nivel pendiente de un alumno, porque produciría, en la práctica, la
    # misma recomendación ("resolver este nivel en clase") por partida doble.
    niveles_ya_recomendados: set[str] = {
        c.identificador_tecnico for c in candidates if c.identificador_tecnico
    }

    niveles_dificiles = metrics.get("niveles_dificiles") or []
    if _has_value(referencia_intentos):
        niveles_candidatos = [
            nivel
            for nivel in niveles_dificiles
            if classify_comparison_to_reference(
                float(nivel["intentos_mediana"]), float(referencia_intentos), _COMPARISON_TOLERANCE_INTENTOS
            )
            == "por encima de la referencia"
        ]
        # Desempate determinista (P6, ajuste 3), nunca por simple orden de
        # aparición en `niveles_dificiles`: con la misma repetición, gana el
        # nivel con más observaciones (alumnos que lo intentaron, cuando el
        # dato está disponible) y, si sigue empatado, el de bloque anterior
        # en el orden canónico.
        niveles_candidatos.sort(
            key=lambda nivel: _candidate_tiebreak_key(
                float(nivel["intentos_mediana"]),
                referencia_intentos,
                None,
                nivel.get("alumnos"),
                nivel.get("bloque"),
            )
        )
        # Se usa el primer nivel disponible que NO coincida con un nivel ya
        # recomendado como destacado de un bloque (protección contra
        # duplicados): si el más repetido ya fue usado, se pasa al siguiente
        # candidato disponible en vez de dejar la lista sin este motivo.
        nivel_elegido = next(
            (n for n in niveles_candidatos if str(n["level_name"]) not in niveles_ya_recomendados), None,
        )
        if nivel_elegido is not None:
            nivel = nivel_elegido
            candidates.append(
                RecommendationCandidate(
                    candidate_id=f"nivel:{nivel['level_name']}",
                    alcance="nivel",
                    entidad=str(nivel["level_name"]),
                    identificador_tecnico=str(nivel["level_name"]),
                    estado=(
                        "superado por la mayoría de quienes lo intentaron"
                        if (nivel.get("tasa_exito_pct") or 0) >= 90
                        else "con tasa de éxito parcial entre quienes lo intentaron"
                    ),
                    evidencia_principal=f"mediana de {_format_intentos_es(nivel['intentos_mediana'])} entre los alumnos que lo intentaron",
                    referencia_comparacion=f"mediana del grupo: {_format_intentos_es(referencia_intentos)}",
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
                    valor_numerico=float(nivel["intentos_mediana"]),
                    bloque=str(nivel["bloque"]) if nivel.get("bloque") else None,
                    alumno=None,
                )
            )
            niveles_ya_recomendados.add(str(nivel["level_name"]))

    alumnos_prioritarios = [row for row in (metrics.get("senal_apoyo_ponderada") or []) if row.get("senal_apoyo")]
    for top in alumnos_prioritarios:
        student_id = str(top["student_id"])
        pendiente = _first_pending_level_for_student(per_level, student_id)
        if pendiente and str(pendiente["level_name"]) in niveles_ya_recomendados:
            # Ese nivel ya quedó recomendado por otro candidato (protección
            # contra duplicados): se prueba con el siguiente alumno
            # prioritario en vez de mostrar una recomendación equivalente.
            continue
        motivos_alumno = qualitative_support_reasons(top)
        if pendiente:
            # Motivo docente comprensible, sin puntuaciones internas (P6,
            # ajuste 1): a diferencia de la rama "alumno" de abajo, este
            # candidato compuesto alumno+nivel ya no reutiliza
            # `qualitative_support_reasons`/la puntuación de señal de apoyo
            # como motivo -eso implicaría "alumno priorizado según su
            # puntuación"-, solo el hecho docente verificable: cuántos
            # niveles intentados le quedan sin superar a este alumno.
            niveles_pendientes_alumno = (
                int((per_level["student_id"].eq(student_id) & ~per_level["superado"]).sum())
                if per_level is not None and not per_level.empty
                else 1
            )
            motivo_pendiente = (
                "único nivel intentado que permanece sin superar"
                if niveles_pendientes_alumno <= 1
                else f"nivel con más intentos entre los {niveles_pendientes_alumno} niveles intentados que aún no ha superado"
            )
            candidates.append(
                RecommendationCandidate(
                    candidate_id=f"alumno:{student_id}:{pendiente['level_name']}",
                    alcance="nivel",
                    entidad=pendiente["level_name"],
                    identificador_tecnico=pendiente["level_name"],
                    estado="intentado y no superado",
                    evidencia_principal=_pluralize_es(
                        int(pendiente["num_intentos"]), "intento registrado", "intentos registrados"
                    ),
                    referencia_comparacion=None,
                    motivo_seleccion=motivo_pendiente,
                    clasificacion="revisión prioritaria",
                    acciones_permitidas=(
                        "revisar el intento registrado y pedir al alumno que explique el procedimiento seguido",
                    ),
                    finalidad_observable="comprobar hasta qué paso puede avanzar sin ayuda",
                    inferencias_prohibidas=(
                        "afirmar que se conoce la causa por la que no lo ha superado",
                        "extender la intervención a todo el bloque",
                    ),
                    valor_numerico=float(pendiente["num_intentos"]),
                    bloque=pendiente["bloque"],
                    alumno=student_id,
                )
            )
            niveles_ya_recomendados.add(str(pendiente["level_name"]))
        else:
            candidates.append(
                RecommendationCandidate(
                    candidate_id=f"alumno:{student_id}",
                    alcance="alumno",
                    entidad=student_id,
                    identificador_tecnico=None,
                    estado=None,
                    evidencia_principal="; ".join(motivos_alumno),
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
                    alumno=student_id,
                )
            )
        break

    # Red de seguridad final (determinista, sin comparación semántica): por
    # si alguna combinación no cubierta arriba produjese dos candidatos con
    # la misma clave (sección de protección contra duplicados).
    return _deduplicate_candidates(candidates, max_candidates)


def select_individual_recommendation_candidates(
    metrics: dict[str, Any],
    max_candidates: int = 3,
) -> list[RecommendationCandidate]:
    """Selección determinista y dinámica de candidatos para el informe individual.

    Corrección definitiva (P6, sección 3): máximo `max_candidates` (3 por
    defecto), en este orden de prioridad: (1) niveles pendientes —TODOS los
    disponibles en `niveles_pendientes_detalle`, hasta agotar el máximo—,
    (2) niveles superados con más intentos (motivo de consolidación, nunca
    de pendencia), (3) un bloque con calidad relativamente inferior, solo
    si la diferencia frente a la propia referencia del alumno y la muestra
    lo justifican. Nunca selecciona una métrica individual como motivo de
    intervención cuando el resultado es similar o mejor que la referencia
    (`classify_comparison_to_reference`): así, 1,61 intentos por nivel
    frente a una referencia de 1,65 nunca genera un candidato de "alta
    repetición".
    """
    candidates: list[RecommendationCandidate] = []
    student_id = metrics.get("student_id")

    for nivel in metrics.get("niveles_pendientes_detalle") or []:
        if len(candidates) >= max_candidates:
            return _deduplicate_candidates(candidates, max_candidates)
        candidates.append(
            RecommendationCandidate(
                candidate_id=f"nivel:{nivel['level_name']}",
                alcance="nivel",
                entidad=str(nivel["level_name"]),
                identificador_tecnico=str(nivel["level_name"]),
                estado="intentado y no superado",
                evidencia_principal=_pluralize_es(
                    int(nivel["num_intentos"]), "intento registrado", "intentos registrados"
                ),
                referencia_comparacion=None,
                motivo_seleccion=f"nivel intentado por {student_id} que todavía no ha superado",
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
                    f"afirmar que {student_id} no ha superado ningún nivel",
                ),
                valor_numerico=float(nivel["num_intentos"]),
                bloque=str(nivel["bloque"]) if nivel.get("bloque") else None,
                alumno=str(student_id) if student_id else None,
            )
        )

    repetidos = [
        item for item in (metrics.get("niveles_a_revisar") or []) if item.get("superado") and item.get("num_intentos", 0) > 1
    ]
    for nivel in repetidos:
        if len(candidates) >= max_candidates:
            return _deduplicate_candidates(candidates, max_candidates)
        candidates.append(
            RecommendationCandidate(
                candidate_id=f"nivel:{nivel['level_name']}",
                alcance="nivel",
                entidad=str(nivel["level_name"]),
                identificador_tecnico=str(nivel["level_name"]),
                estado="superado",
                evidencia_principal=f"{_format_intentos_es(nivel['num_intentos'])} hasta superarlo",
                referencia_comparacion=None,
                motivo_seleccion=f"nivel superado por {student_id} tras varios intentos: motivo de consolidación",
                clasificacion="consolidación",
                acciones_permitidas=(
                    "comparar el primer intento con la solución final",
                    "pedir que explique las modificaciones realizadas",
                    "plantear una actividad breve del mismo bloque",
                ),
                finalidad_observable="comprobar qué cambio permitió alcanzar la solución",
                inferencias_prohibidas=(
                    "presentarlo como pendiente",
                    f"afirmar que {student_id} tiene una repetición general alta sin compararla con la referencia del grupo",
                ),
                valor_numerico=float(nivel["num_intentos"]),
                bloque=str(nivel["bloque"]) if nivel.get("bloque") else None,
                alumno=str(student_id) if student_id else None,
            )
        )

    if len(candidates) < max_candidates:
        referencia_estrellas = metrics.get("media_estrellas")
        for bloque in metrics.get("bloque_peor_calidad") or []:
            if (bloque.get("niveles_con_estrellas") or 0) < _CANDIDATE_MIN_QUALITY_SAMPLE:
                continue
            if not _has_value(referencia_estrellas):
                continue
            comparacion = classify_comparison_to_reference(
                float(bloque["estrellas_media_bloque"]), float(referencia_estrellas), _COMPARISON_TOLERANCE_ESTRELLAS
            )
            if comparacion != "por debajo de la referencia":
                continue
            candidates.append(
                RecommendationCandidate(
                    candidate_id=f"bloque:{bloque['bloque']}",
                    alcance="bloque",
                    entidad=str(bloque["bloque"]),
                    identificador_tecnico=None,
                    estado=None,
                    evidencia_principal=f"calidad media de {_format_es_decimal(bloque['estrellas_media_bloque'])} sobre 3 estrellas en este bloque",
                    referencia_comparacion=f"calidad media de {student_id}: {_format_es_decimal(referencia_estrellas)} sobre 3 estrellas",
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
                    valor_numerico=float(bloque["estrellas_media_bloque"]),
                    bloque=str(bloque["bloque"]),
                    alumno=str(student_id) if student_id else None,
                )
            )
            break

    return _deduplicate_candidates(candidates, max_candidates)


def render_candidate(index: int, candidate: RecommendationCandidate) -> str:
    """Renderiza UN candidato en el formato que recibe Ollama (sección 4): entidad,

    evidencia, motivo, acciones permitidas y finalidad, sin ningún otro
    hecho de contexto.

    Corrección definitiva (P6, ajuste 2): un candidato compuesto
    alumno+nivel (`candidate_id` con el prefijo "alumno:", generado por
    `select_global_recommendation_candidates` cuando el alumno priorizado
    tiene un nivel pendiente concreto) se representa con una entidad clara
    y explícita -Alumno/Nivel/Bloque/Estado/Intentos/Motivo/Acción
    permitida/Finalidad observable-, en vez del formato genérico
    Alcance/Entidad/Evidencia. Es un formato dinámico: se activa por la
    FORMA del candidato (`candidate_id` con prefijo "alumno:"), nunca por el
    nombre concreto de un alumno o un nivel de un dataset en particular:
    cualquier alumno o nivel futuro con esta misma forma de candidato se
    renderiza igual.
    """
    if candidate.alcance == "nivel" and candidate.alumno and candidate.candidate_id.startswith("alumno:"):
        lines = [f"Candidato {index}", f"Alumno: {candidate.alumno}", f"Nivel: {candidate.entidad}"]
        if candidate.bloque:
            lines.append(f"Bloque: {candidate.bloque}")
        if candidate.estado:
            lines.append(f"Estado: {candidate.estado}")
        if candidate.valor_numerico is not None:
            lines.append(f"Intentos: {int(candidate.valor_numerico)}")
        lines.append(f"Motivo: {candidate.motivo_seleccion}")
        lines.append("Acción permitida:")
        lines.extend(f"- {accion}" for accion in candidate.acciones_permitidas)
        lines.append(f"Finalidad observable: {candidate.finalidad_observable}")
        if candidate.inferencias_prohibidas:
            lines.append("No permitido:")
            lines.extend(f"- {prohibido}" for prohibido in candidate.inferencias_prohibidas)
        return "\n".join(lines)

    lines = [f"Candidato {index}", f"Alcance: {candidate.alcance}", f"Entidad: {candidate.entidad}"]
    if candidate.identificador_tecnico:
        lines.append(f"Identificador: {candidate.identificador_tecnico}")
    if candidate.alumno:
        lines.append(f"Alumno: {candidate.alumno}")
    if candidate.bloque and candidate.alcance == "nivel":
        lines.append(f"Bloque: {candidate.bloque}")
    if candidate.estado:
        lines.append(f"Estado: {candidate.estado}")
    lines.append(f"Evidencia: {candidate.evidencia_principal}")
    if candidate.referencia_comparacion:
        lines.append(f"Referencia: {candidate.referencia_comparacion}")
    lines.append(f"Motivo de selección: {candidate.motivo_seleccion}")
    lines.append("Acciones permitidas:")
    lines.extend(f"- {accion}" for accion in candidate.acciones_permitidas)
    lines.append(f"Finalidad: {candidate.finalidad_observable}")
    lines.append("No permitido:")
    lines.extend(f"- {prohibido}" for prohibido in candidate.inferencias_prohibidas)
    return "\n".join(lines)


def render_candidate_evidence(candidates: list[RecommendationCandidate]) -> str:
    """Evidencia mínima para Ollama: SOLO los candidatos ya seleccionados

    (sección 4 de la revisión manual). Ollama nunca recibe la lista
    completa de hechos: la selección la hace siempre el sistema
    determinista (`select_global_recommendation_candidates`/
    `select_individual_recommendation_candidates`).
    """
    if not candidates:
        return "No hay candidatos de recomendación seleccionados con los criterios actuales."
    return "\n\n".join(render_candidate(index, candidate) for index, candidate in enumerate(candidates, start=1))


# ============================================================================
# Generación INDEPENDIENTE por candidato (corrección definitiva, P6, tercera
# ronda): tras comprobar experimentalmente que separar cada
# `RecommendationCandidate` en su propia llamada a Ollama evita casi todas
# las confusiones bloque/nivel y las mezclas de contenido entre candidatos
# del flujo conjunto, esta sección construye el prompt individual y valida
# su respuesta ÚNICAMENTE contra ESE candidato. El bucle de generación,
# reintento y ensamblaje final vive en `app.py`
# (`_generate_recommendation_for_candidate`/`_generate_recommendations_per_candidate`);
# aquí solo están las piezas puramente deterministas (prompt, expresión
# obligatoria, validador), reutilizables sin depender de Ollama.
# ============================================================================


def _mandatory_entity_prompt_text(candidate: "RecommendationCandidate") -> str:
    """Descripción, en el prompt, de qué debe mencionarse literalmente (sección 2).

    Construida siempre a partir de los campos del propio candidato: nunca
    contiene un identificador, alumno o nombre de bloque de un dataset en
    concreto.

    Corrección (revisión manual del benchmark: un candidato sintético de
    alcance "alumno" fue etiquetado por los tres modelos evaluados como si
    tuviera un nivel): un candidato de `alcance == "alumno"` (el
    identificador ES el propio alumno; no tiene nivel ni bloque asociados,
    p.ej. la forma "alumno_solo_global") caía antes en la rama genérica `if
    candidate.alumno:`, que da por hecho que existe también un "nivel" y
    pide mencionar "nivel {clave}" -con `clave` igual al propio alumno,
    porque `identificador_tecnico` es `None` en esta forma-. Eso instruía al
    modelo a escribir literalmente "nivel <alumno>", una contradicción de
    tipo de entidad. Esta rama, evaluada ANTES que la genérica, es la única
    fuente de verdad correcta: dinámica (usa `candidate.entidad`), sin
    ningún alumno concreto hardcodeado.
    """
    clave = candidate.identificador_tecnico or candidate.entidad
    if candidate.alcance == "bloque":
        return f'"bloque {candidate.entidad}" (nunca "nivel de {candidate.entidad}")'
    if candidate.alcance == "alumno":
        entidad = candidate.entidad
        return (
            f'el alumno "{entidad}" (exactamente con esas mayúsculas/minúsculas). '
            f'"{entidad}" es un ALUMNO, no un nivel, ni un bloque, ni una actividad ni un ejercicio: '
            f'nunca lo llames "nivel {entidad}", "bloque {entidad}", "actividad {entidad}" ni "ejercicio {entidad}"'
        )
    if candidate.alumno:
        return f'el alumno "{candidate.alumno}" y "nivel {clave}" (exactamente con esas mayúsculas/minúsculas)'
    if candidate.alcance == "nivel":
        return f'"nivel {clave}" (exactamente con esas mayúsculas/minúsculas)'
    return f'el alumno "{candidate.alumno or candidate.entidad}"'


_INDIVIDUAL_RECOMMENDATION_PROMPT = """Eres un asesor pedagógico. Redacta una única recomendación docente basada exclusivamente en el candidato proporcionado.

La recomendación debe:

1. comenzar con un verbo en infinitivo;
2. mencionar literalmente la entidad obligatoria;
3. incluir el hecho concreto que justifica la actuación;
4. proponer una acción docente realizable;
5. indicar una finalidad observable;
6. conservar exactamente los identificadores técnicos, incluidas mayúsculas y minúsculas;
7. no inventar causas, dificultades conceptuales, emociones o contenidos;
8. redactarse en estilo impersonal o dirigido al profesor, nunca en primera persona;
9. devolver únicamente la recomendación, sin numeración, encabezados, etiquetas ni comentarios sobre el prompt."""


def build_prompt_recomendacion_individual(
    candidate: "RecommendationCandidate", retry_reasons: list[str] | None = None
) -> str:
    """Prompt de producción para UNA sola recomendación, a partir de UN solo

    candidato (sección 2 de la corrección definitiva P6, tercera ronda): a
    diferencia de `build_prompt_recomendaciones_clase`/`_alumno` (evidencia
    conjunta de varios candidatos), esta llamada nunca ve al resto de
    candidatos del mismo informe, así que no puede confundir su bloque/nivel
    ni mezclar su acción o finalidad con la de otro.
    """
    retry_block = ""
    if retry_reasons:
        bullets = "\n".join(f"- {reason}" for reason in retry_reasons)
        retry_block = (
            f"\n\nATENCIÓN: la respuesta anterior no es válida por estos motivos:\n{bullets}\n"
            "Reescribe POR COMPLETO una única recomendación nueva que corrija todos estos motivos."
        )

    acciones = "; ".join(candidate.acciones_permitidas)
    inferencias = "; ".join(candidate.inferencias_prohibidas)
    referencia = (
        f"\nReferencia de comparación: {candidate.referencia_comparacion}"
        if candidate.referencia_comparacion
        else ""
    )
    estado = f"\nEstado: {candidate.estado}" if candidate.estado else ""

    return f"""{_INDIVIDUAL_RECOMMENDATION_PROMPT}{retry_block}

Entidad obligatoria: {_mandatory_entity_prompt_text(candidate)}
Alcance: {candidate.alcance}
Evidencia principal: {candidate.evidencia_principal}{referencia}{estado}
Acción o acciones permitidas: {acciones}
Finalidad observable: {candidate.finalidad_observable}
Inferencias prohibidas: {inferencias}"""


_LEADING_UNIT_COUNT_PATTERN = re.compile(r"^\s*(\d+)\s+(.+?)\s*$")


def _unit_count_facts(candidate: "RecommendationCandidate") -> tuple[str, tuple[str, str]] | None:
    """Representación dinámica de un conteo unitario (=1) en la evidencia.

    Si `evidencia_principal` empieza por un número seguido de un concepto
    ("1 intento registrado"), y ese número es exactamente 1, devuelve
    `(concepto, (forma_digito, forma_palabra))` — p.ej. ("intento
    registrado", ("1 intento registrado", "un intento registrado")) —
    derivado del propio texto de evidencia del candidato, sin ninguna tabla
    de casos concretos. Para conceptos que empiezan por una palabra
    terminada en "a" se usa el artículo "una" (heurística de género
    limitada a este caso, no un analizador gramatical general). Si el
    conteo no es exactamente 1, devuelve `None`: en ese caso la cifra
    numérica exacta se sigue exigiendo tal cual, sin ningún tratamiento
    especial.
    """
    match = _LEADING_UNIT_COUNT_PATTERN.match(candidate.evidencia_principal or "")
    if not match:
        return None
    cantidad, concepto = match.groups()
    if int(cantidad) != 1:
        return None
    primera_palabra = concepto.split()[0] if concepto.split() else ""
    articulo = "una" if primera_palabra.lower().endswith("a") else "un"
    return concepto, (f"1 {concepto}", f"{articulo} {concepto}")


def build_prompt_recomendacion_reescritura(
    candidate: "RecommendationCandidate", draft_text: str, retry_reasons: list[str] | None = None
) -> str:
    """Prompt de reescritura controlada: Ollama reformula por completo un

    borrador determinista seguro, en vez de redactar desde cero a partir
    solo de los campos estructurados. El borrador se presenta como
    contenido reformulable, nunca como texto a copiar literalmente; los
    hechos obligatorios se listan aparte, marcados como inalterables. La
    redacción final debe seguir siendo íntegramente la respuesta del
    modelo: esta función solo construye el prompt, nunca ensambla el texto
    final.
    """
    entidad_texto = _mandatory_entity_prompt_text(candidate)
    inferencias = "; ".join(candidate.inferencias_prohibidas) if candidate.inferencias_prohibidas else "ninguna"

    # Refuerzo dinámico para la forma "bloque_individual" (revisión manual
    # del benchmark: 4 de 5 candidatos de esta forma, en qwen2.5:32b-instruct,
    # omitían la mitad de la acción -pedían solo "verificar la mejora",
    # nunca pedir al alumno que la identifique-). Se detecta por la FORMA
    # estructural del candidato (`alcance == "bloque"` con `alumno`
    # asignado: la única combinación real que junta un bloque con un
    # alumno), nunca por un nombre de bloque o alumno concreto.
    accion_conjunta_block = ""
    if candidate.alcance == "bloque" and candidate.alumno:
        accion_conjunta_block = (
            "\nATENCIÓN A LA ACCIÓN DOCENTE: esta acción tiene DOS partes, no una: pedir al alumno que "
            "identifique una mejora concreta, Y aplicarla o revisarla en el bloque correspondiente. La "
            "recomendación debe incluir AMBAS partes explícitamente, no solo una de las dos."
        )

    unit_info = _unit_count_facts(candidate)
    unit_block = ""
    if unit_info is not None:
        concepto, formas = unit_info
        unit_block = f"""

FRAGMENTO DE EVIDENCIA OBLIGATORIO:
"{formas[1]}"

Instrucciones adicionales sobre esta cifra:
- Debes incluir literalmente "{formas[1]}" o "{formas[0]}".
- No escribas "el {concepto}" ni ninguna otra forma que no exprese la cantidad de forma explícita.
- La cantidad debe quedar explícita en el texto, no implícita.
- No expliques estas reglas: aplícalas directamente en la redacción."""

    retry_block = ""
    if retry_reasons:
        bullets = "\n".join(f"- {reason}" for reason in retry_reasons)
        retry_block = (
            f"\n\nATENCIÓN: la respuesta anterior tuvo estos problemas, corrígelos y devuelve otra vez el JSON "
            f"completo con la recomendación reformulada por completo:\n{bullets}"
        )

    return f"""Tienes un borrador de recomendación docente, generado por reglas, que puedes reformular libremente
(no lo copies tal cual, redáctalo de nuevo con lenguaje natural):

BORRADOR (solo como referencia de contenido, reformúlalo):
{draft_text}

=== HECHOS INALTERABLES (no pueden cambiar, añadirse ni omitirse) ===
- Entidad obligatoria (debe aparecer literalmente, sin comillas): {entidad_texto}
- Evidencia autorizada (cifras y hechos exactos, consérvalos tal cual, incluida la coma decimal): {candidate.evidencia_principal}
- Referencia de comparación: {candidate.referencia_comparacion}
- Acción docente permitida: {"; ".join(candidate.acciones_permitidas)}{accion_conjunta_block}
- Finalidad observable autorizada: {candidate.finalidad_observable}
- Interpretaciones prohibidas: {inferencias}{unit_block}
=== FIN DE LOS HECHOS INALTERABLES ===

Instrucciones obligatorias:
1. Reescribe completamente el borrador; no lo copies palabra por palabra.
2. Mantén exactamente todos los hechos y cifras de la sección de hechos inalterables. No añadas ninguna cifra que no esté ahí. No elimines ninguna cifra que esté ahí.
3. No cambies ningún identificador. No sustituyas el nombre del bloque o del nivel. No omitas al alumno si el caso es individual.
4. No inventes causas, diagnósticos ni dificultades de aprendizaje.
5. No copies etiquetas técnicas (como "Evidencia:", "Acción:", "Finalidad:").
6. No menciones el borrador, el prompt, el modelo ni el sistema.
7. Redacta en español natural, como lo escribiría un profesor para otro profesor.
8. Empieza con un verbo en infinitivo.
9. Propón una actuación docente concreta.
10. Incluye la evidencia autorizada.
11. Incluye la finalidad observable autorizada.
12. Usa como máximo dos frases. No uses listas, encabezados ni saltos de línea. No añadas comillas innecesarias (tampoco alrededor del alumno ni del identificador).
13. No escribas una descripción meta como "X es una acción docente eficaz" o "se recomienda como estrategia": escribe directamente la recomendación como una instrucción.
14. Devuelve la recomendación completa ya redactada, no una explicación de cómo redactarla.

Responde ÚNICAMENTE con un JSON válido de esta forma exacta, sin ningún texto antes ni después:
{{"recomendacion": "<recomendación completa aquí>"}}{retry_block}
"""


_RECOMENDACION_JSON_SCHEMA = {
    "type": "object",
    "properties": {"recomendacion": {"type": "string"}},
    "required": ["recomendacion"],
    "additionalProperties": False,
}

_NUMBER_TOKEN_PATTERN = re.compile(r"\d+(?:[.,]\d+)?")
_REWRITE_META_PHRASES = ("es una acción docente", "se recomienda como estrategia", "esta recomendación")
_REWRITE_FORBIDDEN_MENTIONS = ("borrador", "prompt", "json", "modelo de ia", "el sistema", "candidato")


def extract_rewrite_recomendacion(raw_text: str) -> tuple[str | None, str | None]:
    """Extrae el texto de `{"recomendacion": "..."}`.

    Devuelve `(texto, None)` si el JSON es válido y tiene exactamente la
    clave `recomendacion` con un valor de texto no vacío, o `(None,
    motivo)` en caso contrario (JSON inválido, texto fuera del JSON, clave
    incorrecta o valor vacío).
    """
    stripped = raw_text.strip()
    try:
        data = json.loads(stripped)
    except ValueError:
        return None, "el texto devuelto no es JSON válido (o contiene texto fuera del JSON)"
    if not isinstance(data, dict):
        return None, "el JSON no es un objeto"
    if set(data.keys()) != {"recomendacion"}:
        return None, f"el JSON no tiene exactamente la clave única 'recomendacion' (claves: {list(data.keys())})"
    valor = data.get("recomendacion")
    if not isinstance(valor, str) or not valor.strip():
        return None, "el valor de 'recomendacion' está vacío o no es texto"
    return valor.strip(), None


def _unit_count_satisfied(text: str, concepto: str, formas_validas: tuple[str, str]) -> bool:
    lowered = text.lower()
    return formas_validas[0].lower() in lowered or formas_validas[1].lower() in lowered


def find_rewrite_violations(
    text: str,
    candidate: "RecommendationCandidate",
    draft_text: str,
    other_entities: set[str] | None = None,
) -> list[dict[str, str]]:
    """Validación de una recomendación obtenida por reescritura controlada.

    Reutiliza `find_individual_recommendation_violations` como base (todas
    las comprobaciones actuales de entidad, evidencia, acción, finalidad,
    inferencias y redacción se mantienen sin cambios) y añade las
    comprobaciones específicas de este flujo: máximo dos frases,
    expresiones meta prohibidas, ausencia de comillas, ausencia de
    menciones al propio sistema, y preservación estricta de las cifras del
    borrador determinista (con tratamiento especial, dinámico y no
    hardcodeado, para conteos unitarios mediante `_unit_count_facts`).
    """
    incidencias = list(find_individual_recommendation_violations(text, candidate, other_entities=other_entities))

    if "\n" in text:
        incidencias.append({"motivo": "salto_de_linea_interno", "detalle": "la recomendación contiene saltos de línea internos"})
    oraciones = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if len(oraciones) > 2:
        incidencias.append({"motivo": "demasiadas_frases", "detalle": f"contiene más de dos frases (se detectaron {len(oraciones)})"})

    lowered = text.lower()
    for phrase in _REWRITE_META_PHRASES:
        if phrase in lowered:
            incidencias.append({"motivo": "expresion_meta", "detalle": f'expresión meta prohibida ("{phrase}")'})
    for word in _REWRITE_FORBIDDEN_MENTIONS:
        if word in lowered:
            incidencias.append({"motivo": "menciona_sistema_interno", "detalle": f'menciona el sistema/proceso interno ("{word}")'})
    for quote_char in ('"', "'", "“", "”", "‘", "’"):
        if quote_char in text:
            incidencias.append({"motivo": "comillas_en_texto", "detalle": "contiene comillas dentro del texto"})
            break

    unit_info = _unit_count_facts(candidate)
    unit_concepto, unit_formas = unit_info if unit_info else (None, None)

    draft_numbers = _NUMBER_TOKEN_PATTERN.findall(draft_text)
    missing_numbers = []
    for n in draft_numbers:
        if n in text:
            continue
        if n == "1" and unit_info is not None and _unit_count_satisfied(text, unit_concepto, unit_formas):
            continue
        missing_numbers.append(n)
    if missing_numbers:
        incidencias.append(
            {"motivo": "cifra_omitida_del_borrador", "detalle": f"falta(n) cifra(s) exacta(s) del borrador: {missing_numbers}"}
        )

    if unit_info is not None and not _unit_count_satisfied(text, unit_concepto, unit_formas):
        incidencias.append(
            {
                "motivo": "cantidad_unitaria_no_explicita",
                "detalle": f'la cantidad unitaria no queda explícita (se requiere "{unit_formas[0]}" o "{unit_formas[1]}")',
            }
        )

    return incidencias


_COMPARISON_INDICATORS = (
    ("Niveles superados", "pct_superados", "media_clase_pct_superados", "%", _COMPARISON_TOLERANCE_PCT),
    (
        "Superados al primer intento",
        "pct_superados_a_la_primera",
        "media_clase_pct_a_la_primera",
        "%",
        _COMPARISON_TOLERANCE_PCT,
    ),
    (
        "Intentos por nivel",
        "intentos_por_nivel",
        "media_clase_intentos_por_nivel",
        "",
        _COMPARISON_TOLERANCE_INTENTOS,
    ),
)

_COMPARISON_READING_TEMPLATES = {
    "Niveles superados": "un progreso {etiqueta} al de la clase",
    "Superados al primer intento": "una fluidez al primer intento {etiqueta} a la de la clase",
    "Intentos por nivel": "un número de intentos por nivel {etiqueta} al promedio del grupo",
}


def _comparison_reading_sentence(etiquetas: dict[str, str]) -> str:
    frases = [
        _COMPARISON_READING_TEMPLATES[nombre].format(etiqueta=etiqueta)
        for nombre, etiqueta in etiquetas.items()
        if nombre in _COMPARISON_READING_TEMPLATES
    ]
    if not frases:
        return ""
    cuerpo = frases[0] if len(frases) == 1 else ", ".join(frases[:-1]) + " y " + frases[-1]
    return f"El alumno presenta {cuerpo}."


def render_individual_comparison_section(metrics: dict[str, Any]) -> tuple[str, bool]:
    """Tabla Indicador/Alumno/Clase/Comparación + una frase de lectura determinista.

    Revisión manual (sección 13): antes solo listaba las medias de la clase
    en prosa, sin mostrar el valor del alumno junto al de la clase. No
    convierte esto en un diagnóstico o clasificación de mejor/peor alumno
    (ver `_compare_to_class_label`): es una comparación descriptiva.
    """
    filas = []
    etiquetas: dict[str, str] = {}
    for nombre, clave_alumno, clave_clase, unidad, tolerancia in _COMPARISON_INDICATORS:
        valor_alumno = metrics.get(clave_alumno)
        valor_clase = metrics.get(clave_clase)
        if valor_alumno is None or valor_clase is None:
            continue
        etiqueta = _compare_to_class_label(float(valor_alumno), float(valor_clase), tolerancia)
        etiquetas[nombre] = etiqueta
        alumno_texto = f"{_format_es_decimal(valor_alumno)}{unidad}"
        clase_texto = f"{_format_es_decimal(valor_clase)}{unidad}"
        filas.append(f"| {nombre} | {alumno_texto} | {clase_texto} | {etiqueta.capitalize()} |")

    if not filas:
        body = "No hay datos suficientes para comparar con la clase."
        return f"## Comparación descriptiva con la clase\n\n{body}", False

    tabla = "\n".join(["| Indicador | Alumno | Clase | Comparación |", "| --- | --- | --- | --- |", *filas])
    lectura = _comparison_reading_sentence(etiquetas)
    body = f"{tabla}\n\n{lectura}"
    return f"## Comparación descriptiva con la clase\n\n{body}", True


def render_individual_levels_to_review_section(metrics: dict[str, Any]) -> tuple[str, bool]:
    """"Niveles para revisar" (fase 6): hasta 3 niveles, seleccionados por

    `src/teacher_evidence_selection.select_levels_to_review` con criterios
    explícitos (comparación no disponible, solución repetida, cambio antes
    del éxito, reintento fallido tras el éxito, mejora, cambio estructural
    — nunca solo por número de intentos). Ese ranking de "más intentos" se
    conserva sin tocar en `metrics["niveles_a_revisar"]` (lo sigue usando
    `select_individual_recommendation_candidates`, sistema de
    recomendaciones que esta fase no modifica); esta sección usa la
    selección nueva, `metrics["niveles_para_revisar"]`.
    """
    rows = metrics.get("niveles_para_revisar") or []
    if not rows:
        return (
            "## Niveles para revisar\n\n"
            "No se han identificado niveles que destaquen con los criterios actuales.",
            False,
        )
    listado = _bullet_rows(
        rows,
        lambda n: f"{n['level_title'] or n['level_id']} ({n['category_name']}): {n['reason']}",
    )
    return f"## Niveles para revisar\n\n{listado}", True


def render_individual_evidences_section(metrics: dict[str, Any]) -> tuple[str, bool]:
    """"Evidencias del proceso" (fase 6): entre 2 y 4 evidencias de

    `src/teacher_evidence_selection.select_process_evidences`, mostradas
    con su `teacher_facing_text` ya generado (fase 5) — determinista, sin
    LLM, separa siempre hecho observado/contexto pedagógico/limitaciones.
    """
    rows = metrics.get("evidencias_del_proceso") or []
    if not rows:
        return (
            "## Evidencias del proceso\n\n"
            "No hay evidencias suficientes con los datos disponibles para este alumno.",
            False,
        )
    listado = _bullet_rows(rows, lambda e: e.get("teacher_facing_text") or "")
    return f"## Evidencias del proceso\n\n{listado}", True


def render_individual_progress_observed_section(metrics: dict[str, Any]) -> tuple[str, bool]:
    """"Progreso observado" (fase 6): mejoras verificables tras el primer

    éxito (reducción de pasos, aumento de estrellas, criterio de estrella
    ganado), de `src/teacher_evidence_selection.select_progress_observed`.
    Instrucción explícita: una mejora nunca se presenta aquí como alerta ni
    se le atribuye comprensión o aprendizaje — solo el hecho medible.

    Barrido de usabilidad (sección 5): `select_progress_observed` también
    selecciona `post_success_solution_change` (la solución cambió, o se
    mantuvo igual, tras el éxito, SIN que eso implique una mejora medible:
    ver `_SOLUTION_CHANGE_FACTS` en `src/teacher_evidence.py`). Mostrar eso
    bajo "Progreso observado" sugeriría una mejora no verificada, así que
    aquí se separa en dos apartados: solo la mejora medible real
    (`post_success_retry_improvement`) queda bajo "Progreso observado"; un
    cambio de solución sin mejora medible se muestra aparte, bajo "Cambios
    posteriores al éxito". No cambia qué evidencias selecciona la fase 6 ni
    su prioridad/diversidad: solo el título bajo el que se presenta cada
    tipo ya seleccionado.
    """
    rows = metrics.get("progreso_observado") or []
    improvement_rows = [r for r in rows if r.get("evidence_type") == "post_success_retry_improvement"]
    change_rows = [r for r in rows if r.get("evidence_type") != "post_success_retry_improvement"]

    if improvement_rows:
        progreso_md = _bullet_rows(improvement_rows, lambda e: e.get("teacher_facing_text") or "")
    else:
        progreso_md = "No se han registrado mejoras verificables adicionales con los datos disponibles."
    section = f"## Progreso observado\n\n{progreso_md}"

    if change_rows:
        cambios_md = _bullet_rows(change_rows, lambda e: e.get("teacher_facing_text") or "")
        section += f"\n\n## Cambios posteriores al éxito\n\n{cambios_md}"

    return section, bool(improvement_rows or change_rows)


def render_individual_evidence_limitations_section() -> str:
    """Nota breve y visible (fase 6, sección "Limitaciones" del informe

    individual): distinta de `render_short_methodological_note` (RGPD,
    tamaño de muestra, umbral de apoyo) y de `render_limitations_section`
    (nota técnica larga, no usada en el cuerpo del informe individual ni
    global). Esta es específica de lo que las evidencias de proceso NO
    pueden mostrar."""
    return (
        "## Limitaciones\n\n"
        "Las trazas registradas permiten observar acciones y cambios en la solución del alumno "
        "(qué cambió, cuándo y en qué nivel), pero no permiten por sí solas conocer la intención, "
        "el razonamiento o la ayuda externa recibida durante el proceso."
    )


def render_individual_support_section(metrics: dict[str, Any]) -> tuple[str, bool]:
    """Orientación para la revisión docente del alumno concreto, con la misma
    lógica que la tabla de priorización global (`render_global_priority_section`).

    Vista docente simplificada (revisión manual del localhost): sin
    puntuación continua, umbral ni pesos AHP, que quedan documentados en el
    informe técnico (`metrics['senal_apoyo_score']`/`senal_apoyo_motivo`,
    ya calculados por `build_support_signal_dataset`). No usa clustering en
    absoluto.
    """
    score = metrics.get("senal_apoyo_score")
    if score is None:
        return "", False
    if metrics.get("senal_apoyo"):
        estado = "Se recomienda revisar este caso con mayor atención."
    else:
        estado = "Sin prioridad destacada en esta ejecución."
    motivos = qualitative_support_reasons(
        {
            "bajo_progreso": metrics.get("senal_apoyo_bajo_progreso"),
            "muchos_intentos": metrics.get("senal_apoyo_muchos_intentos"),
            "baja_fluidez": metrics.get("senal_apoyo_baja_fluidez"),
            "niveles_pendientes": metrics.get("niveles_pendientes"),
        }
    )
    body = f"{estado}\n\nMotivos: {'; '.join(motivos)}."
    return "## Orientación para la revisión docente\n\n" + body, True


def _individual_report_sections(
    metrics: dict[str, Any],
) -> list[tuple[str, Callable[[dict[str, Any]], tuple[str, bool]]]]:
    """Secciones del informe individual cuyo contenido factual es siempre determinista.

    Orden (fase 6, redisño hacia evidencias docentes): resumen del
    recorrido, sesiones (si las hay), niveles para revisar, evidencias del
    proceso, progreso observado, y por último la comparación descriptiva
    con la clase (heredada de una fase anterior, no redundante con las
    nuevas). Señal de apoyo y limitaciones se añaden aparte en el
    ensamblado final, igual que antes hacía "Calidad de soluciones"
    (ahora fusionada dentro de "Resumen del recorrido").
    """
    specs: list[tuple[str, Callable[[dict[str, Any]], tuple[str, bool]]]] = [
        ("resumen", render_individual_summary_section),
    ]
    if metrics.get("sesiones_detectadas"):
        specs.append(("sesiones", render_individual_sessions_section))
    specs.append(("niveles_para_revisar", render_individual_levels_to_review_section))
    specs.append(("evidencias_proceso", render_individual_evidences_section))
    specs.append(("progreso_observado", render_individual_progress_observed_section))
    specs.append(("comparacion", render_individual_comparison_section))
    return specs


def render_deterministic_individual_markdown(metrics: dict[str, Any]) -> str:
    sections = "\n\n".join(render(metrics)[0] for _, render in _individual_report_sections(metrics))
    support_section, support_available = render_individual_support_section(metrics)
    limitaciones = render_individual_evidence_limitations_section()
    nota = render_short_methodological_note(metrics)

    body = sections
    if support_available:
        body = f"{body}\n\n{support_section}"
    body = f"{body}\n\n{limitaciones}"

    return f"""# Informe individual

{body}

## Recomendaciones

{render_individual_recommendations_markdown(metrics)}

{nota}"""


def assemble_individual_report_markdown(metrics: dict[str, Any], recommendations_markdown: str) -> str:
    """Ensambla el informe individual final: métricas deterministas + una unica seccion de recomendaciones.

    Mismo principio que `assemble_global_report_markdown`. No hay perfil de
    clustering, silhouette ni etiqueta de cluster en este documento: el
    clustering se conserva internamente (`build_student_clustering`, la
    seccion técnica de Streamlit y los artefactos reproducibles) pero no
    aparece ni condiciona el informe individual.
    """
    sections = "\n\n".join(render(metrics)[0] for _, render in _individual_report_sections(metrics))
    support_section, support_available = render_individual_support_section(metrics)
    limitaciones = render_individual_evidence_limitations_section()
    nota = render_short_methodological_note(metrics)

    body = sections
    if support_available:
        body = f"{body}\n\n{support_section}"
    body = f"{body}\n\n{limitaciones}"

    return f"""# Informe individual

{body}

{recommendations_markdown}

{nota}"""


def median_duration(attempts: pd.DataFrame | None) -> float | None:
    if attempts is None or attempts.empty or "duracion_min" not in attempts.columns:
        return None
    durations = attempts.loc[attempts["duracion_min"].notna(), "duracion_min"]
    durations = durations[durations >= 0]
    if durations.empty:
        return None
    return round(float(durations.median()), 2)


def build_student_signals(
    resumen_alumno: pd.DataFrame,
    kind: str,
    exclude_student_ids: set[str] | None = None,
    support_weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    if resumen_alumno.empty:
        return []

    exclude_student_ids = exclude_student_ids or set()
    pct_mean = resumen_alumno["pct_superados"].mean()
    intentos_median = resumen_alumno["intentos_por_nivel"].median()
    candidates = resumen_alumno[
        ~resumen_alumno["student_id"].isin(exclude_student_ids)
    ].copy()

    if kind == "support":
        support_data = build_support_signal_dataset(candidates, weights=support_weights)
        selected = support_data[support_data["senal_apoyo"]].sort_values(
            ["senal_apoyo_score", "pct_superados"],
            ascending=[False, True],
        )
        rows = selected.head(5).merge(
            candidates[["student_id", "niveles_superados"]],
            on="student_id",
            how="left",
        )[
            [
                "student_id",
                "pct_superados",
                "intentos_por_nivel",
                "niveles_superados",
                "niveles_pendientes",
                "senal_apoyo_score",
                "motivo",
            ]
        ].to_dict(orient="records")
        return rows
    elif kind == "strong":
        selected = candidates[
            (candidates["pct_superados"] >= pct_mean)
            & (candidates["intentos_por_nivel"] <= intentos_median)
        ].sort_values(["pct_superados", "intentos_por_nivel"], ascending=[False, True])
        if selected.empty:
            selected = candidates.sort_values(
                ["pct_superados", "intentos_por_nivel"], ascending=[False, True]
            )
    else:
        raise ValueError(f"Tipo de señal de alumno no reconocido: {kind}")

    rows = selected.head(5)[
        ["student_id", "pct_superados", "intentos_por_nivel", "niveles_superados"]
    ].to_dict(orient="records")
    for row in rows:
        reasons = []
        if kind == "support":
            if row["pct_superados"] < pct_mean:
                reasons.append(
                    f"porcentaje de niveles superados por debajo de la media de la clase ({round(float(pct_mean), 2)}%)"
                )
            if row["intentos_por_nivel"] > intentos_median:
                reasons.append(
                    f"más intentos por nivel que la mediana del grupo ({round(float(intentos_median), 2)})"
                )
            if not reasons:
                reasons.append("señal combinada de progreso y esfuerzo")
        elif kind == "strong":
            if row["pct_superados"] >= pct_mean:
                reasons.append(
                    f"porcentaje de niveles superados igual o superior a la media ({round(float(pct_mean), 2)}%)"
                )
            if row["intentos_por_nivel"] <= intentos_median:
                reasons.append(
                    f"intentos por nivel igual o inferior a la mediana del grupo ({round(float(intentos_median), 2)})"
                )
            if not reasons:
                reasons.append("buen rendimiento relativo dentro del grupo")
        row["motivo"] = "; ".join(reasons)
    return rows


def generate_with_ollama(
    prompt: str,
    model: str = "llama3:latest",
    url: str = "http://localhost:11434/api/generate",
    timeout: tuple[int, int] = (10, 600),
    num_predict: int = 900,
    temperature: float = 0.0,
    seed: int | None = None,
    keep_alive: int | str = 0,
    response_format: dict[str, Any] | str | None = None,
    num_ctx: int | None = None,
) -> str:
    """Genera texto con un modelo Ollama local o remoto.

    `temperature=0.0` y una `seed` fija reducen la variabilidad de la
    redaccion, pero no garantizan un resultado identico byte a byte entre
    ejecuciones o maquinas distintas (no todos los backends de Ollama
    respetan `seed`, y la aritmetica en punto flotante en GPU no siempre es
    asociativa). El pipeline determinista (métricas, clustering, modelos
    experimentales) no depende de esta funcion: si Ollama no esta disponible,
    las llamadas que la usan capturan `OllamaGenerateError` (o sus subclases
    `OllamaConnectionError`/`OllamaTimeoutError`) y recurren al informe
    calculado con reglas.

    `keep_alive` se reenvia tal cual a la API de Ollama (0 descarga el
    modelo inmediatamente despues de esta llamada; una cadena como "10m" lo
    mantiene cargado ese tiempo). Con `keep_alive=0`, el modelo no permanece
    residente entre llamadas sucesivas (por ejemplo, entre candidatos de la
    generacion independiente), pero esto NO reduce el pico de memoria
    mientras la generacion esta activa: la comprobacion previa de recursos
    (ver `src/ollama_runtime.py`) sigue siendo necesaria. Cuando `url` apunta
    a un servidor remoto, el efecto de `keep_alive` se produce en la memoria
    de ESE servidor, no en la de esta maquina.

    `response_format` restringe la salida a JSON estructurado cuando la API
    de Ollama lo admite: un esquema JSON (dict) limita la respuesta a esa
    forma exacta; la cadena `"json"` exige JSON válido sin restringir su
    forma. Se reenvía tal cual como el campo `format` de la API; si es
    `None` (por defecto), la generación es texto libre, igual que antes.

    `num_ctx` fija la ventana de contexto del modelo si se indica; si es
    `None` se usa el valor por defecto del propio modelo en Ollama.
    """
    options: dict[str, Any] = {"temperature": temperature, "num_predict": num_predict}
    if seed is not None:
        options["seed"] = seed
    if num_ctx is not None:
        options["num_ctx"] = num_ctx
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "keep_alive": keep_alive,
        "options": options,
    }
    if response_format is not None:
        payload["format"] = response_format
    try:
        response = requests.post(url, json=payload, timeout=timeout, stream=True)
        response.raise_for_status()
        chunks: list[str] = []
        for line in response.iter_lines(decode_unicode=True):
            if not line:
                continue
            try:
                data = json.loads(line)
            except ValueError as exc:
                raise OllamaGenerateError(
                    "Ollama ha respondido, pero una parte de la respuesta no es JSON valido."
                ) from exc
            if "error" in data:
                raise OllamaGenerateError(f"Ollama ha devuelto un error: {data['error']}")
            text = data.get("response")
            if isinstance(text, str):
                chunks.append(text)
            if data.get("done"):
                break
    except requests.exceptions.Timeout as exc:
        raise OllamaTimeoutError(
            f"Ollama no ha completado la generacion dentro del tiempo maximo configurado ({timeout})."
        ) from exc
    except requests.exceptions.ConnectionError as exc:
        raise OllamaConnectionError(
            f"No se ha podido conectar con Ollama en {url}: {exc}"
        ) from exc
    except requests.exceptions.HTTPError as exc:
        detail = _ollama_error_detail(response)
        raise OllamaGenerateError(
            f"Ollama ha devuelto HTTP {response.status_code}: {detail}"
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise OllamaGenerateError(
            f"No se ha podido conectar con Ollama en {url}: {exc}"
        ) from exc

    text = _normalize_generated_markdown("".join(chunks))
    if not text:
        raise OllamaGenerateError(
            "Ollama ha respondido sin el campo de texto esperado ('response')."
        )
    return text


def _ollama_error_detail(response: requests.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        return response.text.strip() or "sin detalle"
    detail = data.get("error") if isinstance(data, dict) else None
    return str(detail or data or "sin detalle")


def _normalize_generated_markdown(markdown: str) -> str:
    """Normalizacion generica aplicada a CUALQUIER texto crudo de Ollama.

    Solo unifica el estilo de viñetas ("+"/"*" -> "-") y recorta espacios en
    blanco. Ya no reescribe encabezados de secciones ni elimina secciones
    "no disponible": desde que Ollama solo genera el contenido de
    recomendaciones (ver `sanitize_llm_recommendations`), ese tipo de
    normalizacion por seccion dejo de ser necesaria.
    """
    markdown = re.sub(r"(?m)^(\s*)[+*]\s+", r"\1- ", markdown)
    markdown = re.sub(r"(?m)^\s{2,}-\s+", "- ", markdown)
    return markdown.strip()


_MARKDOWN_HEADING_LINE_PATTERN = re.compile(r"^\s*#{1,6}\s*.*$", re.MULTILINE)


def sanitize_llm_recommendations(text: str) -> str:
    """Trata la respuesta de Ollama como el CONTENIDO de una unica seccion de recomendaciones.

    El modelo no puede anadir secciones al informe: si devuelve titulos o
    subtitulos Markdown propios (p.ej. "## Recomendaciones", "## Nota
    final", "## Perfil comparativo de referencia", encabezados repetidos),
    esas lineas se eliminan por completo. Solo se conserva el resto del
    texto (listas, parrafos), que el llamador inserta bajo el titulo
    canonico "## Recomendaciones" (genérico, sin mencionar el proveedor).
    """
    kept_lines = [
        line for line in text.splitlines() if not _MARKDOWN_HEADING_LINE_PATTERN.match(line)
    ]
    body = "\n".join(kept_lines).strip()
    return re.sub(r"\n{3,}", "\n\n", body)


_UNJUSTIFIED_CLUSTERING_PATTERN = re.compile(
    r"cl[uú]ster|silhouette|centroide|perfil comparativo|pertenencia a (?:un|otro|ese|este) grupo|"
    r"(?:no )?encaja(?:\s+\w+){0,3}\s+en un patr[oó]n",
    re.IGNORECASE,
)


def contains_unjustified_clustering_reference(text: str) -> bool:
    """Comprobacion sencilla (NO una validacion semantica completa) de menciones a clustering.

    La evidencia que reciben `build_prompt_recomendaciones_clase` y
    `build_prompt_recomendaciones_alumno` nunca incluye datos de clustering
    (etiqueta de cluster, centroides, silhouette, perfiles comparativos):
    por tanto, cualquier mencion a esos conceptos en la respuesta de Ollama
    no esta justificada por la evidencia proporcionada, aunque el prompt
    ya se lo pida explicitamente. Es una busqueda de palabras clave: no
    entiende el significado del texto ni detecta parafrasis no previstas.
    """
    return bool(_UNJUSTIFIED_CLUSTERING_PATTERN.search(text))


_SUMMARY_FIGURE_KEYS = (
    "pct_superados_medio",
    "pct_a_la_primera_medio",
    "intentos_por_nivel_mediana",
    "media_estrellas",
    "pct_3_estrellas",
    "mediana_pasos",
    "pct_superados",
    "pct_superados_a_la_primera",
    "intentos_por_nivel",
    "media_clase_pct_superados",
    "media_clase_pct_a_la_primera",
    "media_clase_intentos_por_nivel",
)


def _summary_figure_values(metrics: dict[str, Any]) -> set[float]:
    """Cifras generales del resumen global/individual que YA se muestran en
    las secciones deterministas anteriores del informe (progreso, fluidez,
    esfuerzo, calidad).

    No incluye cifras de un nivel o bloque concreto: esas son la evidencia
    que las recomendaciones si pueden citar para justificar una accion (ver
    `build_prompt_recomendaciones_clase`/`build_prompt_recomendaciones_alumno`).
    """
    values: set[float] = set()
    for key in _SUMMARY_FIGURE_KEYS:
        value = metrics.get(key)
        if isinstance(value, int | float) and not isinstance(value, bool):
            values.add(round(float(value), 2))
            values.add(round(float(value)))
    return values


def contains_repeated_summary_figures(text: str, metrics: dict[str, Any]) -> bool:
    """True si el texto repite alguna cifra general del resumen ya mostrada al docente.

    Complementa `check_llm_report_fidelity` (que detecta cifras SIN
    correspondencia con ninguna métrica): aqui el problema es el contrario,
    una cifra real pero que el docente ya ha visto en una seccion anterior
    del mismo informe, y que las recomendaciones no deberian repetir (el
    prompt pide centrarse en la accion concreta, no releer el resumen).
    Reutiliza `_extract_numeric_tokens` para no confundir numeracion de
    listas o digitos de identificadores de nivel con cifras reales.
    """
    summary_values = _summary_figure_values(metrics)
    if not summary_values:
        return False
    return any(
        any(abs(value - reference) <= 0.05 for reference in summary_values)
        for value in _extract_numeric_tokens(text)
    )


def contains_disallowed_quantitative_figures(text: str, metrics: dict[str, Any]) -> bool:
    """True si el texto contiene alguna cifra que no sea una cifra verificada.

    Revisión manual del localhost (P4, secciones 10-11): la evidencia
    (`build_qualitative_evidence_clase`/`build_qualitative_evidence_alumno`)
    ahora adjunta, para algunas entidades, cifras verificadas ya calculadas
    dinámicamente (ver `_format_cifras_line`), porque una recomendación
    concreta es más útil que una puramente cualitativa. Esta función ya NO
    rechaza toda cifra: solo rechaza las que no aparecen en el conjunto de
    cifras verificadas de `metrics` (`_collect_verified_recommendation_figures`).
    Que la cifra corresponda además a la entidad correcta mencionada en la
    misma frase lo comprueba, aparte, `find_semantic_structure_violations`.
    Reutiliza `_extract_numeric_tokens`, que ya excluye la numeración de
    listas Markdown y los dígitos de identificadores de nivel.
    """
    tokens = _extract_numeric_tokens(text)
    if not tokens:
        return False
    allowed = _collect_verified_recommendation_figures(metrics)
    return any(round(token, 2) not in allowed and round(token) not in allowed for token in tokens)


def _iter_verified_entity_figures(metrics: dict[str, Any]):
    """Genera (alcance, entidad, valor) para cada cifra que una recomendación

    puede citar legítimamente. ÚNICA fuente de verdad, compartida por
    `_collect_verified_recommendation_figures` (bolsa plana) y
    `_entity_verified_figures` (agrupada por entidad): ambas derivan de los
    MISMOS campos de `metrics` que alimentan `build_qualitative_evidence_clase`/
    `build_qualitative_evidence_alumno`, así que no pueden desincronizarse.
    Completamente dinámico: recorre listas ya calculadas (`bloques_relevantes`,
    `niveles_pendientes_detalle`, `senal_apoyo_ponderada`, ...), nunca
    identificadores ni cifras fijas.
    """

    def numeric(value: Any) -> float | None:
        if value is None or isinstance(value, bool):
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    # Alcance grupo (cifras del grupo/clase en su conjunto).
    for key in (
        "num_alumnos",
        "pct_superados_medio",
        "pct_a_la_primera_medio",
        "intentos_por_nivel_mediana",
        "pct_3_estrellas",
        "media_estrellas",
        # Cuando estas cifras aparecen en un informe individual, son la
        # referencia de comparación del grupo, no un dato del alumno.
        "media_clase_pct_superados",
        "media_clase_pct_a_la_primera",
        "media_clase_intentos_por_nivel",
    ):
        value = numeric(metrics.get(key))
        if value is not None:
            yield ("grupo", "el grupo", value)

    # Alcance bloque (informe global): bloques fusionados por nombre canónico.
    for bloque in metrics.get("bloques_relevantes") or []:
        nombre = bloque.get("bloque")
        if not nombre:
            continue
        for key in ("intentos_mediana", "tasa_exito_pct", "estrellas_media_bloque", "pct_3_estrellas_bloque"):
            value = numeric(bloque.get(key))
            if value is not None:
                yield ("bloque", str(nombre), value)

    # Alcance nivel (informe global): niveles con más repetición de intentos.
    for nivel in metrics.get("niveles_dificiles") or []:
        nombre = nivel.get("level_name")
        if not nombre:
            continue
        for key in ("intentos_mediana", "tasa_exito_pct"):
            value = numeric(nivel.get(key))
            if value is not None:
                yield ("nivel", str(nombre), value)

    # Alcance alumno (informe global): alumnos priorizados por la señal de
    # apoyo (fuente completa `senal_apoyo_ponderada`, no la lista recortada
    # `alumnos_apoyo`, para no depender de qué claves tenga cada fila).
    for row in metrics.get("senal_apoyo_ponderada") or []:
        if not row.get("senal_apoyo") or not row.get("student_id"):
            continue
        value = numeric(row.get("niveles_pendientes"))
        if value is not None:
            yield ("alumno", str(row["student_id"]), value)

    # Alcance alumno (informe individual): las cifras propias del alumno del informe.
    student_id = metrics.get("student_id")
    if student_id is not None:
        for key in (
            "niveles_intentados",
            "niveles_superados",
            "pct_superados",
            "pct_superados_a_la_primera",
            "intentos_por_nivel",
            "pct_3_estrellas",
            "media_estrellas",
            "niveles_pendientes",
            "niveles_sin_intentos_registrados",
        ):
            value = numeric(metrics.get(key))
            if value is not None:
                yield ("alumno", str(student_id), value)

    # Alcance nivel (informe individual): niveles pendientes (TODOS, sin
    # límite) y niveles superados con más repetición de intentos.
    for nivel in metrics.get("niveles_pendientes_detalle") or []:
        nombre = nivel.get("level_name")
        value = numeric(nivel.get("num_intentos"))
        if nombre and value is not None:
            yield ("nivel", str(nombre), value)
    for nivel in metrics.get("niveles_a_revisar") or []:
        nombre = nivel.get("level_name")
        value = numeric(nivel.get("num_intentos"))
        if nombre and value is not None:
            yield ("nivel", str(nombre), value)

    # Alcance bloque (informe individual): calidad relativa de este alumno.
    for lista in ("bloque_mejor_calidad", "bloque_peor_calidad"):
        for bloque in metrics.get(lista) or []:
            nombre = bloque.get("bloque")
            if not nombre:
                continue
            for key in ("estrellas_media_bloque", "pct_3_estrellas_bloque"):
                value = numeric(bloque.get(key))
                if value is not None:
                    yield ("bloque", str(nombre), value)


def _collect_verified_recommendation_figures(metrics: dict[str, Any]) -> set[float]:
    """Cifras que las recomendaciones de Ollama tienen permitido citar (bolsa plana,

    sin importar la entidad): ver `_iter_verified_entity_figures`, única
    fuente de verdad.
    """
    values: set[float] = set()
    for _alcance, _entidad, value in _iter_verified_entity_figures(metrics):
        values.add(round(value, 2))
        values.add(round(value))
    return values


def _entity_verified_figures(metrics: dict[str, Any]) -> dict[tuple[str, str], set[float]]:
    """Cifras verificadas asociadas a cada entidad concreta (tipo, nombre).

    A diferencia de `_collect_verified_recommendation_figures` (una bolsa
    plana de cifras permitidas en cualquier parte del texto), esta función
    mantiene la asociación cifra→entidad, para que
    `find_semantic_structure_violations` pueda comprobar, línea a línea, que
    una cifra citada corresponde a la entidad mencionada en esa misma línea
    y no a otra distinta (incluyendo el alcance "grupo": ver
    `_GROUP_REFERENCE_PATTERN`). Ver `_iter_verified_entity_figures`, única
    fuente de verdad.
    """
    entity_figures: dict[tuple[str, str], set[float]] = {}
    for tipo, entidad, value in _iter_verified_entity_figures(metrics):
        bucket = entity_figures.setdefault((tipo, entidad), set())
        bucket.add(round(value, 2))
        bucket.add(round(value))
    return entity_figures


_LEVEL_ID_PATTERN = re.compile(
    r"\b(?:tutorials|variables|types|basic_operators|loops|conditionals|procedures)_\d+\b"
)

# Marca de inicio de entidad en la evidencia estructurada (`_format_entity_nivel`
# / `_bloque` / `_alumno`): permite reconocer, línea a línea, a qué entidad
# pertenece una cifra citada varias líneas más abajo dentro del mismo bloque.
_EVIDENCE_ENTITY_LINE_PATTERN = re.compile(r"^-\s*(Grupo|Nivel|Bloque|Alumno):\s*(.+)$")
_EVIDENCE_ENTITY_LABELS = {"Grupo": "grupo", "Nivel": "nivel", "Bloque": "bloque", "Alumno": "alumno"}

# Referencias al grupo/clase en la prosa de Ollama (no en la evidencia, que ya
# usa la cabecera "- Grupo: el grupo"): sirven para reconocer, dentro de una
# recomendación, que se está hablando del alcance "grupo" y no de un alumno o
# bloque concreto (sección 5 de la revisión manual: alcance).
_GROUP_REFERENCE_PATTERN = re.compile(
    r"\b(el grupo|la clase|todos los alumnos|todo el grupo|toda la clase)\b", re.IGNORECASE
)

# Palabras clave que delatan que el texto describe el CONTENIDO conceptual de
# un bloque (no solo su nombre canónico): sirven para detectar que un nivel
# se ha asociado, en la misma frase, a un bloque distinto del suyo.
_BLOCK_CONCEPT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Introducción": ("introducción", "introduccion"),
    "Variables": ("variable",),
    "Tipos de datos": ("tipo de dato", "tipos de datos", "tipado"),
    "Operadores": ("operador",),
    "Bucles": ("bucle", "iteración", "iteracion", "iterativ"),
    "Condicionales": ("condicional", "condición", "condicion"),
    "Funciones": ("función", "funcion", "procedimiento"),
}

_CANONICAL_BLOCKS = tuple(_BLOCK_CONCEPT_KEYWORDS.keys())

# La evidencia cualitativa (build_qualitative_evidence_clase) nunca genera
# una categoría de "menor fluidez": solo "más fluidez" (bloques_faciles). Si
# el texto usa esta categoría inexistente, es una atribución inventada (caso
# real detectado en revisión manual: Ollama etiquetó así, por error, los
# bloques con MÁS fluidez).
_INVENTED_LOW_FLUENCY_PHRASES = ("menor fluidez", "menos fluidez", "peor fluidez", "baja fluidez")

# Redacción natural obligatoria (corrección definitiva, P6): el texto final
# que lee el docente debe ser una frase natural, nunca una ficha técnica con
# las etiquetas internas de `RecommendationCandidate`. Estas etiquetas pueden
# seguir viviendo en el candidato (para auditoría/depuración), pero no deben
# aparecer literalmente en la prosa que redacta Ollama.
_TECHNICAL_LABEL_PATTERN = re.compile(
    r"\b(Evidencia(?:\s+principal)?|Acci[oó]n(?:es)?(?:\s+permitidas?)?|Finalidad(?:\s+observable)?|"
    r"Motivo(?:\s+de\s+selecci[oó]n)?|Clasificaci[oó]n|Entidad\s+obligatoria|Alcance|Estado|Inferencias\s+prohibidas)\s*:",
    re.IGNORECASE,
)

# Formulación explícitamente prohibida: llamar "nivel" a un bloque, p.ej.
# "el nivel Condicionales" (caso real detectado en revisión manual: Ollama
# escribió "crear una variante del nivel Condicionales").
#
# Corrección definitiva (P6, cuarta ronda): el patrón anterior solo
# reconocía el conector "de " (con espacio, sin la contracción "del") justo
# pegado al nombre del bloque, así que variantes reales de Ollama como
# "el nivel de 'bloque Condicionales'" (comillas insertadas), "el nivel del
# bloque Condicionales", "el nivel correspondiente al bloque Condicionales"
# o "el nivel asociado al bloque Condicionales" no se detectaban. Ahora se
# toleran comillas (rectas o tipográficas, simples o dobles), la palabra
# "bloque" intercalada y varios conectores adicionales. La comprobación
# sigue generándose dinámicamente a partir de `_CANONICAL_BLOCKS` (no hay
# ningún nombre de bloque concreto hardcodeado).
#
# Distinción con el uso CORRECTO ("Seleccionar un nivel del bloque
# Condicionales con más repetición de intentos" / "Seleccionar uno de los
# niveles del bloque Condicionales..."): ahí se hace referencia a UN nivel
# sin especificar, miembro del bloque -no al bloque mismo-. Dos señales
# distinguen esto de la formulación incorrecta: (a) el singular "nivel"
# precedido del artículo indefinido "un"/"una", y (b) el plural "niveles"
# (p.ej. "uno de los niveles del bloque X", "los niveles del bloque X"),
# que por construcción siempre denota el conjunto de niveles del bloque, no
# el bloque mismo. Por eso el patrón solo vigila el SINGULAR "nivel" (nunca
# "niveles") y además excluye, mediante lookbehind, los casos de singular
# precedidos de "un"/"una".
_QUOTE_OR_PUNCT_CLASS = r"[\"'‘’“”,:;()\-\s]*"
_BLOQUE_LLAMADO_NIVEL_PATTERN = re.compile(
    r"(?<!\bun\s)(?<!\buna\s)\bnivel\s+"
    r"(?:el\s+|la\s+|los\s+|las\s+|del\s+|de\s+|"
    r"correspondiente\s+al?\s+|correspondientes\s+al?\s+|"
    r"asociado\s+al?\s+|asociados\s+al?\s+)?"
    + _QUOTE_OR_PUNCT_CLASS
    + r"(?:bloque\s+)?"
    + _QUOTE_OR_PUNCT_CLASS
    + r"(" + "|".join(re.escape(b) for b in _CANONICAL_BLOCKS) + r")\b",
    re.IGNORECASE,
)

# Formulación explícitamente prohibida: llamar "bloque" a un nivel concreto,
# p.ej. "el bloque basic_operators_2".
_NIVEL_LLAMADO_BLOQUE_PATTERN = re.compile(
    r"\bbloque\s+((?:tutorials|variables|types|basic_operators|loops|conditionals|procedures)_\d+)\b",
    re.IGNORECASE,
)

# Contradicción de TIPO de entidad para candidatos de `alcance == "alumno"`
# (revisión manual del benchmark: un candidato sintético de este tipo fue
# etiquetado, por los tres modelos evaluados, como si tuviera un nivel):
# este candidato no tiene nivel ni bloque -su identificador ES el propio
# alumno-, pero ningún chequeo existente detectaba que el texto llamara
# "nivel"/"bloque"/"actividad"/"ejercicio" al identificador del alumno (los
# patrones de arriba solo vigilan bloques y niveles reales, nunca alumnos).
# Categoría separada ("tipo_entidad_incorrecto"), distinta de
# "identificador_no_literal" (entidad ausente) y "entidad_de_otro_candidato"
# (entidad ajena a este candidato pero perteneciente a OTRO candidato real).
#
# Deliberadamente estrecho: solo dispara cuando una de estas palabras va
# INMEDIATAMENTE seguida del identificador exacto de ESTE alumno (p.ej. "el
# nivel <alumno>"), nunca por el uso genérico y correcto de "nivel"/"bloque"
# sin atribuírselo a la entidad (p.ej. "revisar oralmente con el alumno un
# nivel reciente", que es precisamente la acción permitida de este tipo de
# candidato y no debe rechazarse).
_ENTITY_MISLABEL_WORDS = ("nivel", "bloque", "actividad", "ejercicio")


def _entity_type_contradiction_for_alumno(text: str, candidate: "RecommendationCandidate") -> dict[str, str] | None:
    if candidate.alcance != "alumno" or not candidate.entidad:
        return None
    pattern = re.compile(
        r"\b(" + "|".join(_ENTITY_MISLABEL_WORDS) + r")\s+" + re.escape(candidate.entidad) + r"\b",
        re.IGNORECASE,
    )
    match = pattern.search(text)
    if not match:
        return None
    palabra = match.group(1).lower()
    return {
        "motivo": "tipo_entidad_incorrecto",
        "detalle": f'llama "{palabra}" al alumno "{candidate.entidad}" (el identificador es un alumno, no un {palabra})',
    }


# Conceptos pedagógicos que la evidencia cualitativa nunca documenta
# (ni "optimización", ni "complejidad", ni "eficiencia" de una solución, ni
# "patrones" de comportamiento): si Ollama los usa, está infiriendo algo que
# no está en la evidencia.
_FORBIDDEN_EXPRESSIONS = (
    "optimización",
    "optimizacion",
    "más complejo",
    "mas complejo",
    "más compleja",
    "mas compleja",
    "más complejos",
    "mas complejos",
    "más complejas",
    "mas complejas",
    "más eficiente",
    "mas eficiente",
    "más eficientes",
    "mas eficientes",
    "identificar patrones",
)

# Conectores que implican una CAUSA o MECANISMO psicológico/cognitivo
# inventado (no un simple enlace con el motivo ya evidenciado, p.ej. "revisar
# el bloque X porque presenta mayor repetición de intentos" es una
# justificación legítima que reutiliza la evidencia, y no se bloquea). Caso
# real detectado en revisión manual: "...qué le hace repetir intentos en
# ciertos niveles" inventaba una causa psicológica no documentada.
# Comprobación léxica, no semántica: no sustituye un análisis sintáctico
# completo, pero evita sobre-rechazar justificaciones legítimas basadas en
# el motivo ya presente en la evidencia.
_CAUSAL_CLAIM_PHRASES = (
    "esto se debe a",
    "lo que hace que",
    "lo que le lleva a",
    "lo que provoca que",
    "qué le hace",
    "que le hace",
)

# Identificador de nivel con el prefijo del bloque traducido al español en
# vez del identificador real en inglés (caso real detectado en la
# evaluación controlada de la revisión manual: "condicionales_9" en vez de
# "conditionals_9"). Los identificadores reales SIEMPRE usan el prefijo en
# inglés (ver `assign_block`); si aparece uno de estos prefijos españoles
# seguido de "_<número>", es una alteración del identificador, no un nombre
# de nivel real.
_SPANISH_LEVEL_PREFIX_TO_REAL = {
    "condicionales": "conditionals",
    "bucles": "loops",
    "funciones": "procedures",
    "operadores": "basic_operators",
    "tipos": "types",
    "introduccion": "tutorials",
    "introducción": "tutorials",
}
_MISTRANSLATED_LEVEL_ID_PATTERN = re.compile(
    r"\b(" + "|".join(_SPANISH_LEVEL_PREFIX_TO_REAL.keys()) + r")_(\d+)\b", re.IGNORECASE
)

# Nombres internos de variables de Python que nunca deben llegar al docente
# (sección 1 y 16 de la revisión manual): la evidencia ya no los usa, pero
# esto detecta si Ollama los reproduce de todos modos. No coincide con los
# identificadores de nivel reales (`_LEVEL_ID_PATTERN`, prefijos distintos).
_INTERNAL_VARIABLE_NAME_PATTERN = re.compile(
    r"\b(?:pct_\w+|num_\w+|niveles_\w+|student_id|senal_apoyo\w*|intentos_por_nivel|media_clase\w*|score_apoyo\w*)\b",
    re.IGNORECASE,
)

# Generalizaciones sin comparación completa (sección 5 de la revisión
# manual): la evidencia nunca incluye "todos" los bloques o niveles de una
# categoría, así que comparar con "el resto"/"los demás" o afirmar que algo
# es "el mejor"/"el peor" no está respaldado por los hechos proporcionados.
_UNSUPPORTED_GENERALIZATION_PATTERNS = (
    re.compile(r"\b(?:el|del) resto de (?:los )?bloques\b", re.IGNORECASE),
    re.compile(r"\b(?:el|del) resto de (?:los )?niveles\b", re.IGNORECASE),
    re.compile(r"\blos dem[aá]s bloques\b", re.IGNORECASE),
    re.compile(r"\blos dem[aá]s niveles\b", re.IGNORECASE),
    re.compile(r"\btodos los (?:otros|dem[aá]s) bloques\b", re.IGNORECASE),
    re.compile(r"\bsuperior a (?:los dem[aá]s|el resto)\b", re.IGNORECASE),
    re.compile(r"\binferior a (?:los dem[aá]s|el resto)\b", re.IGNORECASE),
    re.compile(r"\bmejor que (?:el resto|los dem[aá]s)\b", re.IGNORECASE),
    re.compile(r"\bpeor que (?:el resto|los dem[aá]s)\b", re.IGNORECASE),
)

# Expresiones vagas que no explican una acción concreta (sección 7 de la
# revisión manual): solo se rechazan si aparecen tal cual, sin que la MISMA
# recomendación añada inmediatamente qué se va a hacer en concreto (una
# heurística léxica, no semántica: puede aceptar algún falso negativo, pero
# evita repetir de memoria fórmulas que no aportan ninguna acción).
_VAGUE_EXPRESSIONS_WITHOUT_ACTION = (
    "apoyo individualizado",
    "retroalimentación constructiva",
    "retroalimentacion constructiva",
    "fortalecer sus habilidades",
    "profundizar en sus conocimientos",
    "facilitar alternativas",
    "consolidar conocimientos",
    "reflexionar sobre sus estrategias",
    "revisar de forma guiada",
    # Corrección definitiva (P6, sección 6): frases genéricas confirmadas en
    # la revisión manual de respuestas reales, sin acción docente concreta.
    "ajustar la estrategia según sea necesario",
    "ajustar la estrategia segun sea necesario",
    "ajustar la estrategia de enseñanza según sea necesario",
    "ajustar la estrategia de enseñanza segun sea necesario",
    "proporcionar apoyo adicional",
    "mejorar sus habilidades",
    "necesidades especiales",
    "estrategias de aprendizaje",
)

# Atribuir una causa, un motivo interno o un error conceptual no observado
# (P6, sección 6 y problema confirmado #4: con 1 solo intento registrado no
# se puede "identificar la causa" de nada). Un `RecommendationCandidate`
# nunca incluye un campo de causa; si Ollama la menciona, la está inventando.
_UNSUPPORTED_CAUSE_PHRASES = (
    "identificar las causas",
    "identificar posibles causas",
    "identificar la causa",
    "analizar las causas",
    "analizar posibles causas",
    "analizar la causa",
    "motivos internos",
    "motivo interno",
    "errores conceptuales",
    "error conceptual",
    # Corrección definitiva (P6, tercera ronda, problema confirmado #1): el
    # número de intentos permite afirmar que hubo repetición antes de
    # superar el nivel, pero NUNCA que exista una carencia de comprensión,
    # una dificultad conceptual o una necesidad especial: eso es una
    # inferencia psicológica no evidenciada por el dato.
    "necesita un ajuste en su comprensión",
    "necesita un ajuste en su comprension",
    "lo que sugiere que necesita",
    "sugiere que necesita",
    "sugiere una dificultad",
    "indica una dificultad",
    "dificultad conceptual",
    "dificultad de comprensión",
    "dificultad de comprension",
    "no comprende",
    "falta de comprensión",
    "falta de comprension",
    "necesidades especiales",
    "necesidad especial",
    "problemas de aprendizaje",
    "problema de aprendizaje",
)

# Generalizar a "otros niveles/alumnos similares" sin enumerarlos uno a uno
# (P6, problema confirmado #3): ningún candidato define una "similitud" con
# otras entidades no nombradas.
_UNGROUNDED_SIMILARITY_PHRASES = (
    "otros niveles similares",
    "otros niveles parecidos",
    "otros alumnos similares",
    "otros alumnos parecidos",
)

# Proponer una intervención sobre "todo el bloque" cuando el candidato
# seleccionado tiene alcance de nivel, no de bloque (P6, problema confirmado
# #5: alu_b solo tenía un nivel prioritario, types_6, no todo el bloque Tipos
# de datos).
_WHOLE_BLOCK_INTERVENTION_PATTERN = re.compile(r"todo\s+el\s+bloque", re.IGNORECASE)


def _allowed_blocks_from_metrics(metrics: dict[str, Any]) -> set[str]:
    """Bloques que aparecen legítimamente en la evidencia enviada a Ollama.

    Corrección definitiva (P6): si `metrics["recommendation_candidates"]`
    existe (aunque esté vacía), esa lista de candidatos YA seleccionados es
    la ÚNICA evidencia real que recibió Ollama (`render_candidate_evidence`),
    así que es la única fuente permitida — un bloque de `bloques_relevantes`
    que no fue seleccionado como candidato nunca llegó al prompt y no debe
    aceptarse solo porque exista en otro campo de `metrics`. Si la clave no
    existe (métricas antiguas, sin candidatos, usadas en tests previos a esta
    corrección), se conserva el comportamiento anterior como reserva.
    """
    candidates = metrics.get("recommendation_candidates")
    if candidates is not None:
        allowed: set[str] = set()
        for candidate in candidates:
            if candidate.alcance == "bloque":
                allowed.add(candidate.entidad)
            if candidate.bloque:
                allowed.add(candidate.bloque)
        return allowed

    allowed: set[str] = set()
    for key in (
        "bloques_relevantes",
        "bloques_dificiles",
        "bloques_faciles",
        "bloques_peor_calidad",
        "bloques_mejor_calidad",
        "niveles_dificiles",
        "niveles_a_revisar",
        "niveles_pendientes_detalle",
        "bloque_mejor_calidad",
        "bloque_peor_calidad",
    ):
        for item in metrics.get(key) or []:
            if isinstance(item, dict) and item.get("bloque"):
                allowed.add(str(item["bloque"]))
    return allowed


def _allowed_levels_from_metrics(metrics: dict[str, Any]) -> set[str]:
    """Identificadores de nivel que aparecen legítimamente en la evidencia enviada a Ollama.

    Igual que `_allowed_blocks_from_metrics`: con candidatos ya
    seleccionados, son la única fuente permitida.
    """
    candidates = metrics.get("recommendation_candidates")
    if candidates is not None:
        return {
            candidate.identificador_tecnico or candidate.entidad
            for candidate in candidates
            if candidate.alcance == "nivel"
        }

    allowed: set[str] = set()
    for key in ("niveles_dificiles", "niveles_a_revisar", "niveles_pendientes_detalle"):
        for item in metrics.get(key) or []:
            if isinstance(item, dict) and item.get("level_name"):
                allowed.add(str(item["level_name"]))
    return allowed


def _known_students_from_metrics(metrics: dict[str, Any]) -> set[str]:
    """Universo de alumnos reales del informe global (no solo los priorizados en la evidencia).

    Solo existe en las métricas globales (`senal_apoyo_ponderada` incluye a
    todos los alumnos de la muestra, no solo a `alumnos_apoyo`). En las
    métricas individuales no hay un roster equivalente, así que esta función
    devuelve un conjunto vacío y la comprobación de alumnos no evidenciados
    queda limitada a comparar contra el propio `student_id`.
    """
    known: set[str] = set()
    for item in metrics.get("senal_apoyo_ponderada") or []:
        if isinstance(item, dict) and item.get("student_id"):
            known.add(str(item["student_id"]))
    return known


def _allowed_students_from_metrics(metrics: dict[str, Any]) -> set[str]:
    """Alumnos que aparecen legítimamente en la evidencia enviada a Ollama (candidato, o el alumno del informe).

    Igual que `_allowed_blocks_from_metrics`: con candidatos ya
    seleccionados, son la única fuente permitida (además del propio alumno
    del informe individual, que el prompt siempre nombra aunque no genere un
    candidato de alcance "alumno").
    """
    candidates = metrics.get("recommendation_candidates")
    if candidates is not None:
        allowed = {candidate.alumno for candidate in candidates if candidate.alumno}
        if metrics.get("student_id"):
            allowed.add(str(metrics["student_id"]))
        return allowed

    allowed: set[str] = set()
    for item in metrics.get("alumnos_apoyo") or []:
        if isinstance(item, dict) and item.get("student_id"):
            allowed.add(str(item["student_id"]))
    if metrics.get("student_id"):
        allowed.add(str(metrics["student_id"]))
    return allowed


def find_semantic_structure_violations(text: str, metrics: dict[str, Any]) -> list[dict[str, Any]]:
    """Validación ESTRUCTURAL (no semántica completa) de fidelidad nivel/bloque/alumno/evidencia.

    Detecta, mediante coincidencias de palabras clave y de oración (no
    comprensión del lenguaje):

    - un identificador de nivel mencionado junto a (misma oración) una
      palabra clave conceptual de un bloque DISTINTO de su bloque canónico
      (`assign_block` es la única fuente de verdad del bloque real);
    - un nombre de bloque canónico mencionado que no aparece en ningún campo
      de evidencia de las métricas (`_allowed_blocks_from_metrics`);
    - un identificador de nivel mencionado que no aparece en la evidencia
      (`_allowed_levels_from_metrics`);
    - un alumno mencionado que, perteneciendo al universo conocido de la
      muestra, no aparece en la evidencia (`_allowed_students_from_metrics`);
    - llamar "nivel" a un bloque (p.ej. "el nivel Condicionales") o "bloque"
      a un nivel (p.ej. "el bloque basic_operators_2");
    - expresiones prohibidas que implican un concepto pedagógico no
      documentado (optimización, complejidad, eficiencia, "identificar
      patrones");
    - conectores causales, que implican una causa no documentada en la
      evidencia;
    - la categoría "menor fluidez", que la evidencia nunca genera;
    - una cifra verificada citada en una línea que no menciona la entidad a
      la que pertenece esa cifra (p.ej. usar la tasa de éxito de un bloque
      para hablar de otro bloque distinto, o una cifra del grupo atribuida a
      un bloque): ver `_entity_verified_figures`, que incluye el alcance
      "grupo" (`_GROUP_REFERENCE_PATTERN`);
    - un identificador de nivel con el bloque traducido al español (p.ej.
      "condicionales_9" en vez de "conditionals_9");
    - generalizaciones sin comparación completa ("el resto de bloques", "los
      demás niveles", superlativos sin toda la evidencia necesaria);
    - afirmar que un alumno no ha superado ningún nivel cuando sí ha
      superado alguno;
    - expresiones vagas que no explican una acción concreta.

    No sustituye una revisión docente ni entiende el significado del texto:
    es una red de seguridad estructural, igual que
    `contains_unjustified_clustering_reference` o
    `contains_disallowed_quantitative_figures`. Cada incidencia es un dict
    con "motivo" (slug corto, para tests/telemetría) y "detalle" (frase en
    español lista para incluirse en el aviso correctivo del reintento).
    """
    incidencias: list[dict[str, Any]] = []
    allowed_blocks = _allowed_blocks_from_metrics(metrics)
    allowed_levels = _allowed_levels_from_metrics(metrics)
    known_students = _known_students_from_metrics(metrics)
    allowed_students = _allowed_students_from_metrics(metrics)
    entity_figures = _entity_verified_figures(metrics)
    candidates = metrics.get("recommendation_candidates")
    # Evidencia realmente enviada a Ollama cuando hay candidatos (P6): sirve
    # para no rechazar una frase que el propio candidato ya incluía
    # literalmente (p.ej. "menor fluidez al primer intento" es un motivo de
    # apoyo real, ver `qualitative_support_reasons`, no una invención).
    candidates_evidence_lower = render_candidate_evidence(candidates).lower() if candidates is not None else None

    # Se divide por frase Y por línea: la evidencia estructurada (bloques de
    # entidad "- Nivel: ...\n  Bloque canónico: ...\n  Motivo: ...") no lleva
    # puntuación entre campos, así que dividir solo por puntuación uniría
    # entidades distintas en una sola "frase" y generaría falsos positivos.
    for sentence in re.split(r"(?<=[.!?])\s+|\n", text):
        level_ids = _LEVEL_ID_PATTERN.findall(sentence)
        if not level_ids:
            continue
        lowered = sentence.lower()
        for level_id in level_ids:
            bloque_canonico = assign_block(level_id)
            # Corrección definitiva (falso positivo "procedimiento" -> Funciones,
            # detectado en validación en vivo): la atribución de un nivel a un
            # bloque INCORRECTO solo se detecta con información explícita y
            # estructurada -el NOMBRE CANÓNICO del bloque mencionado
            # literalmente en la misma frase (p. ej. "Funciones", "Bucles")-,
            # nunca con palabras genéricas del lenguaje pedagógico
            # ("procedimiento", "función", "variable", "condición", "bucle"...)
            # que puedan aparecer en una acción docente legítima sin referirse
            # a ningún bloque. El nivel de verdad de "cuál es su bloque real"
            # sigue siendo el identificador técnico y su mapeo determinista
            # (`assign_block`), y el bloque declarado en el propio
            # `RecommendationCandidate` (ver `_allowed_blocks_from_metrics`).
            for bloque in _CANONICAL_BLOCKS:
                if bloque == bloque_canonico:
                    continue
                if bloque.lower() in lowered:
                    incidencias.append(
                        {
                            "motivo": "nivel_bloque_incorrecto",
                            "detalle": (
                                f"se ha atribuido el nivel {level_id} al bloque '{bloque}' "
                                f"(su bloque canónico es '{bloque_canonico}')"
                            ),
                        }
                    )

    # Cifra por cifra, comprueba que cada número citado en una línea
    # corresponde a una cifra verificada de una entidad (nivel/bloque/alumno)
    # mencionada en esa MISMA línea (no en otra parte del texto): permite
    # citar cifras verificadas, pero no atribuírselas a una entidad distinta
    # de la que realmente las tiene (ver `_entity_verified_figures`). Se
    # opera por LÍNEA, no por frase: `_extract_numeric_tokens` distingue la
    # numeración de listas ("1. Revisar...") de una cifra real mirando el
    # contexto completo de la línea (`_is_list_enumeration_marker`), y
    # trocear más finamente por frase le quita ese contexto y genera falsos
    # positivos con el propio número de la lista. Además, la evidencia
    # estructurada (`_format_entity_nivel`/`_bloque`/`_alumno`) reparte una
    # misma entidad en varias líneas ("- Nivel: X" seguida de "Bloque
    # canónico: ...", "Motivo: ...", "Cifras verificadas: ..."), así que se
    # mantiene una "entidad activa" mientras se recorren líneas consecutivas
    # sin línea en blanco (así es como la evidencia separa entidades
    # distintas). En la prosa de Ollama no hay esas marcas, así que la
    # entidad mencionada se sigue detectando por coincidencia léxica dentro
    # de la línea, igual que en el resto de esta función.
    current_entity: tuple[str, str] | None = None
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            current_entity = None
            continue
        marker = _EVIDENCE_ENTITY_LINE_PATTERN.match(stripped)
        if marker:
            current_entity = (_EVIDENCE_ENTITY_LABELS[marker.group(1)], marker.group(2).strip())
        numbers = _extract_numeric_tokens(stripped)
        if not numbers:
            continue
        mentioned_keys: set[tuple[str, str]] = set()
        if current_entity:
            mentioned_keys.add(current_entity)
        for level_id in _LEVEL_ID_PATTERN.findall(stripped):
            mentioned_keys.add(("nivel", level_id))
        for bloque_mencionado in _CANONICAL_BLOCKS:
            if bloque_mencionado in stripped:
                mentioned_keys.add(("bloque", bloque_mencionado))
        for student_id in allowed_students:
            if re.search(rf"\b{re.escape(student_id)}\b", stripped):
                mentioned_keys.add(("alumno", student_id))
        if _GROUP_REFERENCE_PATTERN.search(stripped):
            mentioned_keys.add(("grupo", "el grupo"))
        line_allowed: set[float] = set()
        for key in mentioned_keys:
            line_allowed |= entity_figures.get(key, set())
        for number in numbers:
            if round(number, 2) not in line_allowed and round(number) not in line_allowed:
                incidencias.append(
                    {
                        "motivo": "cifra_no_asociada_a_entidad",
                        "detalle": (
                            f"la cifra {number} no corresponde a una cifra verificada de la "
                            "entidad mencionada en esa misma línea"
                        ),
                    }
                )

    for bloque in _CANONICAL_BLOCKS:
        if bloque in text and bloque not in allowed_blocks:
            incidencias.append(
                {
                    "motivo": "bloque_no_evidenciado",
                    "detalle": f"se menciona el bloque '{bloque}', que no aparece en la evidencia proporcionada",
                }
            )

    for level_id in set(_LEVEL_ID_PATTERN.findall(text)):
        if level_id not in allowed_levels:
            incidencias.append(
                {
                    "motivo": "nivel_no_evidenciado",
                    "detalle": f"se menciona el nivel {level_id}, que no aparece en la evidencia proporcionada",
                }
            )

    disallowed_students = known_students - allowed_students
    for student_id in disallowed_students:
        if re.search(rf"\b{re.escape(student_id)}\b", text):
            incidencias.append(
                {
                    "motivo": "alumno_no_evidenciado",
                    "detalle": f"se menciona al alumno {student_id}, que no aparece en la evidencia proporcionada",
                }
            )

    for match in _BLOQUE_LLAMADO_NIVEL_PATTERN.finditer(text):
        incidencias.append(
            {
                "motivo": "bloque_llamado_nivel",
                "detalle": f"se ha llamado 'nivel' a un bloque en la formulación prohibida '{match.group(0)}'",
            }
        )

    for match in _NIVEL_LLAMADO_BLOQUE_PATTERN.finditer(text):
        incidencias.append(
            {
                "motivo": "nivel_llamado_bloque",
                "detalle": f"se ha llamado 'bloque' a un nivel en la formulación prohibida '{match.group(0)}'",
            }
        )

    lowered_full = text.lower()
    for expresion in _FORBIDDEN_EXPRESSIONS:
        if expresion in lowered_full:
            incidencias.append(
                {
                    "motivo": "expresion_prohibida",
                    "detalle": f"contiene la expresión prohibida '{expresion}', que no está documentada en la evidencia",
                }
            )

    for phrase in _CAUSAL_CLAIM_PHRASES:
        if phrase in lowered_full:
            incidencias.append(
                {
                    "motivo": "afirmacion_causal",
                    "detalle": f"contiene una posible afirmación causal no evidenciada ('{phrase}')",
                }
            )

    # Redacción natural obligatoria (P6, sección 3): nunca una ficha técnica
    # con las etiquetas internas del candidato en el texto que lee el
    # docente.
    for match in _TECHNICAL_LABEL_PATTERN.finditer(text):
        incidencias.append(
            {
                "motivo": "etiqueta_tecnica_en_texto",
                "detalle": (
                    f"contiene la etiqueta técnica '{match.group(0)}', que no debe aparecer en la redacción "
                    "final (debe integrarse en una frase natural)"
                ),
            }
        )

    # Con candidatos (P6), un candidato de alumno puede incluir legítimamente
    # "menor fluidez"/"baja fluidez" como motivo real de la señal de apoyo
    # (`qualitative_support_reasons`, señal `baja_fluidez`): solo se rechaza
    # si esa frase NO aparece ya en la evidencia que Ollama recibió (así se
    # sigue bloqueando la atribución inventada de "menor fluidez" a un
    # bloque, que la evidencia de bloques nunca genera).
    fluidez_ya_evidenciada = candidates_evidence_lower is not None and any(
        phrase in candidates_evidence_lower for phrase in _INVENTED_LOW_FLUENCY_PHRASES
    )
    if not fluidez_ya_evidenciada and any(phrase in lowered_full for phrase in _INVENTED_LOW_FLUENCY_PHRASES):
        incidencias.append(
            {
                "motivo": "fluidez_inventada",
                "detalle": "usa la categoría 'menor fluidez', que la evidencia no genera (solo 'más fluidez')",
            }
        )

    # Identificador de nivel con el prefijo del bloque traducido al español
    # (p.ej. "condicionales_9" en vez de "conditionals_9"): los
    # identificadores reales nunca se traducen (sección 10.A).
    for match in _MISTRANSLATED_LEVEL_ID_PATTERN.finditer(text):
        prefijo = match.group(1).lower()
        real = _SPANISH_LEVEL_PREFIX_TO_REAL.get(prefijo, prefijo)
        incidencias.append(
            {
                "motivo": "identificador_alterado",
                "detalle": (
                    f"usa '{match.group(0)}' con el bloque traducido al español; el identificador "
                    f"real conserva el prefijo en inglés (sería '{real}_{match.group(2)}')"
                ),
            }
        )

    # Generalizaciones sin comparación completa (sección 5): "el resto de
    # bloques"/"los demás niveles"/superlativos sin que la evidencia incluya
    # todas las entidades necesarias para esa comparación.
    for pattern in _UNSUPPORTED_GENERALIZATION_PATTERNS:
        match = pattern.search(text)
        if match:
            incidencias.append(
                {
                    "motivo": "generalizacion_no_respaldada",
                    "detalle": (
                        f"contiene la generalización '{match.group(0)}', que compara con entidades "
                        "no incluidas por completo en la evidencia proporcionada"
                    ),
                }
            )

    # No afirmar que un alumno no ha superado ningún nivel cuando sí ha
    # superado alguno (sección 10.C: caso real detectado en la evaluación
    # controlada, confusión entre "1 nivel pendiente" y "0 niveles superados").
    niveles_superados_alumno = metrics.get("niveles_superados")
    if niveles_superados_alumno is not None and niveles_superados_alumno > 0:
        if re.search(r"no\s+ha\s+superado\s+ning[uú]n", lowered_full):
            incidencias.append(
                {
                    "motivo": "progreso_negado_incorrectamente",
                    "detalle": (
                        f"afirma que el alumno no ha superado ningún nivel, pero ha superado "
                        f"{niveles_superados_alumno} según la evidencia"
                    ),
                }
            )

    # Nombres internos de variables de Python (nunca deben llegar al docente).
    for match in _INTERNAL_VARIABLE_NAME_PATTERN.finditer(text):
        incidencias.append(
            {
                "motivo": "nombre_interno_de_variable",
                "detalle": f"contiene el nombre interno de variable '{match.group(0)}', que no debe mostrarse",
            }
        )

    # Expresiones vagas que no explican una acción concreta (sección 7).
    for expresion in _VAGUE_EXPRESSIONS_WITHOUT_ACTION:
        if expresion in lowered_full:
            incidencias.append(
                {
                    "motivo": "expresion_vaga",
                    "detalle": f"contiene la expresión vaga '{expresion}' sin explicar una acción concreta",
                }
            )

    # Atribuir una causa, un motivo interno o un error conceptual no
    # observado (P6, sección 6 y problema confirmado #4).
    for phrase in _UNSUPPORTED_CAUSE_PHRASES:
        if phrase in lowered_full:
            incidencias.append(
                {
                    "motivo": "causa_no_evidenciada",
                    "detalle": f"contiene la expresión '{phrase}', que atribuye una causa no observada en la evidencia",
                }
            )

    # Generalizar a "otros niveles/alumnos similares" sin nombrarlos uno a
    # uno (P6, problema confirmado #3).
    for phrase in _UNGROUNDED_SIMILARITY_PHRASES:
        if phrase in lowered_full:
            incidencias.append(
                {
                    "motivo": "generalizacion_no_listada",
                    "detalle": f"contiene la expresión '{phrase}' sin enumerar las entidades concretas a las que se refiere",
                }
            )

    # Comprobaciones específicas de candidatos (P6, secciones 2, 5 y 6): solo
    # se aplican cuando `metrics` procede de la selección determinista nueva
    # (`recommendation_candidates` no es None, aunque esté vacía). Con
    # métricas antiguas sin esa clave (tests previos a esta corrección), se
    # omiten para no romper comprobaciones ya validadas.
    if candidates is not None:
        items = _split_recommendation_items(text)
        block_scoped_entities = {c.entidad for c in candidates if c.alcance == "bloque"}
        level_only_blocks = {c.bloque for c in candidates if c.alcance == "nivel" and c.bloque} - block_scoped_entities
        for candidate in candidates:
            clave = candidate.identificador_tecnico or candidate.entidad
            # Comparación insensible a mayúsculas (bug real detectado en
            # validación en vivo, P6 segunda ronda): un nombre de bloque en
            # español ("Condicionales") puede aparecer perfectamente en
            # minúscula a mitad de frase en una redacción natural
            # ("...el bloque de condicionales..."); solo los identificadores
            # técnicos (siempre en minúscula en los datos reales) deben
            # conservarse literalmente, así que exigir mayúscula exacta aquí
            # solo generaba una infracción redundante sin cambiar el
            # resultado (el nivel/bloque ya se rechaza, si corresponde, por
            # otras comprobaciones más específicas).
            apariciones = sum(1 for item in items if clave.lower() in item.lower())
            if apariciones == 0:
                incidencias.append(
                    {
                        "motivo": "candidato_sin_recomendacion",
                        "detalle": f"no hay ninguna recomendación para el candidato '{clave}'",
                    }
                )
            elif apariciones > 1:
                incidencias.append(
                    {
                        "motivo": "candidato_duplicado",
                        "detalle": f"el candidato '{clave}' aparece en más de una recomendación",
                    }
                )

        # Correspondencia ESTRICTA candidato-recomendación (P6, sección 2): con
        # el mismo número de recomendaciones que de candidatos, la posición
        # de cada recomendación debe corresponder a la posición de su
        # candidato -nunca se acepta que una recomendación use la entidad,
        # la acción permitida, la finalidad o una cifra de OTRO candidato,
        # aunque mencione correctamente su propia entidad-.
        if len(items) == len(candidates):
            for index, (item, candidate) in enumerate(zip(items, candidates)):
                item_lower = item.lower()
                propio = (candidate.identificador_tecnico or candidate.entidad).lower()
                if propio not in item_lower:
                    incidencias.append(
                        {
                            "motivo": "recomendacion_fuera_de_posicion",
                            "detalle": (
                                f"la recomendación en la posición {index + 1} no menciona la entidad "
                                f"de ese candidato ('{candidate.identificador_tecnico or candidate.entidad}')"
                            ),
                        }
                    )
                # Redacción natural (P6, sección 3): la finalidad del propio
                # candidato no debe repetirse dos veces dentro de la misma
                # recomendación (caso real detectado en validación en vivo:
                # "...para comprobar qué cambio permitió alcanzar la
                # solución. [...] Finalidad: comprobar qué cambio permitió
                # alcanzar la solución.").
                if candidate.finalidad_observable and item_lower.count(candidate.finalidad_observable.lower()) > 1:
                    incidencias.append(
                        {
                            "motivo": "finalidad_duplicada",
                            "detalle": (
                                f"la recomendación en la posición {index + 1} repite la misma finalidad "
                                "más de una vez"
                            ),
                        }
                    )
                item_numbers = _extract_numeric_tokens(item)
                for otro_index, otro in enumerate(candidates):
                    if otro_index == index:
                        continue
                    otro_clave = otro.identificador_tecnico or otro.entidad
                    if otro_clave and otro_clave.lower() != propio and otro_clave.lower() in item_lower:
                        incidencias.append(
                            {
                                "motivo": "entidad_de_otro_candidato",
                                "detalle": (
                                    f"la recomendación en la posición {index + 1} menciona la entidad "
                                    f"'{otro_clave}', que pertenece a otro candidato"
                                ),
                            }
                        )
                    propias_naturalizadas = {
                        _naturalize_action_text(a, candidate).lower() for a in candidate.acciones_permitidas
                    }
                    for accion in otro.acciones_permitidas:
                        # Se compara la versión "naturalizada" de la acción del OTRO
                        # candidato (mismo ajuste que usa el respaldo determinista,
                        # `_naturalize_action_text`: sustituye "al alumno"/"este
                        # bloque"/"el nivel" por el dato real de ESE candidato), no
                        # la plantilla genérica en crudo: una redacción natural real
                        # (u Ollama) nunca escribe literalmente "al alumno", escribe
                        # el nombre del alumno.
                        accion_natural = _naturalize_action_text(accion, otro).lower()
                        if accion_natural and accion_natural in item_lower and accion_natural not in propias_naturalizadas:
                            incidencias.append(
                                {
                                    "motivo": "accion_de_otro_candidato",
                                    "detalle": (
                                        f"la recomendación en la posición {index + 1} usa una acción permitida "
                                        f"de otro candidato ('{accion}')"
                                    ),
                                }
                            )
                    if (
                        otro.finalidad_observable
                        and otro.finalidad_observable != candidate.finalidad_observable
                        and otro.finalidad_observable.lower() in item_lower
                    ):
                        incidencias.append(
                            {
                                "motivo": "finalidad_de_otro_candidato",
                                "detalle": (
                                    f"la recomendación en la posición {index + 1} usa la finalidad de otro "
                                    f"candidato ('{otro.finalidad_observable}')"
                                ),
                            }
                        )
                    if otro.valor_numerico is not None and (
                        candidate.valor_numerico is None
                        or abs(otro.valor_numerico - candidate.valor_numerico) > 1e-9
                    ):
                        for numero in item_numbers:
                            if abs(numero - otro.valor_numerico) < 0.01:
                                incidencias.append(
                                    {
                                        "motivo": "cifra_de_otro_candidato",
                                        "detalle": (
                                            f"la recomendación en la posición {index + 1} cita la cifra "
                                            f"{numero}, que pertenece a otro candidato"
                                        ),
                                    }
                                )

        for bloque in level_only_blocks:
            for sentence in re.split(r"(?<=[.!?])\s+|\n", text):
                if bloque in sentence and _WHOLE_BLOCK_INTERVENTION_PATTERN.search(sentence):
                    incidencias.append(
                        {
                            "motivo": "intervencion_bloque_no_evidenciada",
                            "detalle": (
                                f"propone intervenir en todo el bloque '{bloque}', pero la evidencia "
                                "seleccionada solo respalda un nivel concreto de ese bloque"
                            ),
                        }
                    )

    return incidencias


_INFINITIVE_VERBS = (
    "revisar", "trabajar", "pedir", "preparar", "comparar", "crear", "plantear",
    "proponer", "reforzar", "dedicar", "organizar", "favorecer", "fomentar",
    "ofrecer", "guiar", "acompañar", "observar", "anotar", "registrar",
    "consolidar", "retomar", "repasar", "practicar", "ejercitar", "ampliar",
    "adaptar", "priorizar", "planificar", "promover", "animar", "invitar",
    "solicitar", "sugerir", "recomendar", "orientar", "supervisar",
    "verificar", "comprobar", "evaluar", "valorar", "analizar", "explicar",
    "ilustrar", "ejemplificar", "modelar", "demostrar", "mostrar",
    "facilitar", "apoyar", "ayudar", "asistir", "tutorizar", "seguir",
    "incorporar", "introducir", "diseñar", "elaborar", "generar", "definir",
    "establecer", "aplicar", "utilizar", "emplear", "identificar", "detectar",
    "fortalecer", "profundizar", "abordar", "atender", "acordar", "programar",
    "realizar", "proporcionar", "reflexionar", "seleccionar", "localizar",
    "comprender", "describir", "contrastar", "resolver", "completar",
)

# Reconocimiento de infinitivos en español (revisión manual, corrección
# definitiva): la lista cerrada de arriba rechazaba infinitivos válidos no
# incluidos en ella (p.ej. "Proporcionar", "Reflexionar"). En vez de
# depender solo de una lista fija (que nunca puede ser exhaustiva), se
# refuerza con un criterio morfológico: en español, el infinitivo termina
# SIEMPRE en "-ar", "-er" o "-ir" (revisar, comprender, describir); el
# imperativo/presente que usa a veces el modelo ("Revisa", "Utiliza",
# "Considera") termina en otras vocales y NO coincide con este patrón, así
# que se sigue rechazando correctamente. No es un análisis gramatical
# completo (podría aceptar alguna palabra que termine en esas letras sin
# ser un verbo), pero reduce muchísimo los falsos rechazos sin dejar de
# exigir el infinitivo.
_INFINITIVE_SUFFIX_PATTERN = re.compile(r"^[A-Za-zÁÉÍÓÚÑáéíóúñ]{3,}(?:ar|er|ir)$", re.IGNORECASE)


def _looks_like_infinitive(word: str) -> bool:
    return word in _INFINITIVE_VERBS or bool(_INFINITIVE_SUFFIX_PATTERN.match(word))

# Errores de redacción conocidos (detectados en revisión manual de
# respuestas reales de Ollama): no se corrigen automáticamente (eso
# sustituiría la prosa del modelo), pero SI se rechazan para forzar un
# reintento.
_KNOWN_GRAMMAR_ERRORS = ("trabajos calidad", "trabajarte calidad", "detrás las estructuras")

_LIST_ITEM_MARKER_PATTERN = re.compile(r"^(?:\d+[.)]|-)\s+(.*)")


def _split_recommendation_items(text: str) -> list[str]:
    """Separa el texto de recomendaciones en items individuales, para validarlos uno a uno.

    Reconoce numeración Markdown ("1. ", "2)") o viñetas ("- ") como inicio
    de un nuevo item; las líneas siguientes sin marcador se consideran
    continuación del mismo item (envoltorio de línea). Esta separación es
    SOLO para la verificación: el texto que se muestra al docente no se
    toca aquí.
    """
    items: list[str] = []
    current: list[str] | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _LIST_ITEM_MARKER_PATTERN.match(line)
        if match:
            if current is not None:
                items.append(" ".join(current).strip())
            current = [match.group(1)]
        elif current is not None:
            # Texto sin marcador ANTES del primer item reconocido (p.ej. un
            # parrafo suelto que sanitize_llm_recommendations no elimina por
            # no ser un encabezado) se descarta para esta validacion: no es
            # una recomendacion, y no debe fusionarse con el item anterior
            # ni contarse como uno propio.
            current.append(line)
    if current is not None:
        items.append(" ".join(current).strip())
    if not items and text.strip():
        items = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    return items


def find_linguistic_violations(text: str, expected_count: int | None = None) -> list[dict[str, Any]]:
    """Validación lingüística MÍNIMA (no una corrección automática de texto).

    Comprueba, sin reescribir nada: el número de recomendaciones; que cada
    una empiece por un verbo en infinitivo (`_looks_like_infinitive`: lista
    conocida + terminación -ar/-er/-ir, para no depender solo de una lista
    cerrada); que tenga apariencia de oración completa (puntuación final,
    longitud mínima); y que no contenga errores de redacción ya observados en
    revisión manual (`_KNOWN_GRAMMAR_ERRORS`). Si una respuesta incumple, se
    rechaza y Ollama vuelve a redactarla completa: esta función nunca
    modifica el texto.

    `expected_count`: corrección definitiva (P6, sección 5) — con la
    selección de candidatos, el número de recomendaciones exigido ya no es
    un rango fijo ("entre 3 y 5"), sino EXACTAMENTE el número de candidatos
    seleccionados (`len(metrics["recommendation_candidates"])`, hasta 4 en el
    informe global y 3 en el individual). Si se pasa `None` (uso directo sin
    metrics, p. ej. tests previos a esta corrección), se conserva el rango
    3-5 anterior como comportamiento de reserva.
    """
    incidencias: list[dict[str, Any]] = []
    lowered_full = text.lower()
    for error in _KNOWN_GRAMMAR_ERRORS:
        if error in lowered_full:
            incidencias.append(
                {
                    "motivo": "error_redaccion_conocido",
                    "detalle": f"contiene un error de redacción conocido: '{error}'",
                }
            )

    items = _split_recommendation_items(text)
    if expected_count is not None:
        if len(items) != expected_count:
            incidencias.append(
                {
                    "motivo": "conteo_no_coincide_con_candidatos",
                    "detalle": (
                        f"el número de recomendaciones detectadas ({len(items)}) debe ser "
                        f"exactamente {expected_count}, una por cada candidato seleccionado"
                    ),
                }
            )
    elif not (3 <= len(items) <= 5):
        incidencias.append(
            {
                "motivo": "conteo_fuera_de_rango",
                "detalle": f"el número de recomendaciones detectadas ({len(items)}) debe estar entre 3 y 5",
            }
        )

    for item in items:
        if not item:
            continue
        first_word_match = re.match(r"^([A-Za-zÁÉÍÓÚÑáéíóúñ]+)", item)
        first_word = first_word_match.group(1).lower() if first_word_match else ""
        if not _looks_like_infinitive(first_word):
            incidencias.append(
                {
                    "motivo": "no_infinitivo",
                    "detalle": f"una recomendación no comienza con un verbo en infinitivo reconocido: «{item[:70]}»",
                }
            )
        if len(item.split()) < 5 or not re.search(r"[.!?]\s*$", item):
            incidencias.append(
                {
                    "motivo": "oracion_incompleta",
                    "detalle": f"una recomendación no parece una oración completa: «{item[:70]}»",
                }
            )

    return incidencias


def remove_markdown_section(markdown: str, heading: str) -> str:
    lines = markdown.splitlines()
    cleaned: list[str] = []
    index = 0
    target = f"## {heading}".strip().lower()
    while index < len(lines):
        line = lines[index]
        if line.strip().lower() == target:
            index += 1
            while index < len(lines) and not lines[index].startswith("## "):
                index += 1
            continue
        cleaned.append(line)
        index += 1
    return "\n".join(cleaned).strip()


_NUMBER_PATTERN = re.compile(r"(?<![\w.])\d{1,4}(?:[.,]\d+)?%?(?![\w])")
_YEAR_RANGE = range(1900, 2100)
_LIST_MARKER_SUFFIX = re.compile(r"^[.)]\s")


def _is_list_enumeration_marker(text: str, start: int, end: int) -> bool:
    """True si el numero detectado es en realidad la numeracion de una lista.

    Origen documentado del falso positivo "5.0" (revision manual del
    localhost, mensaje "Se han verificado 7 de las 8 cifras detectadas..."):
    Ollama puede devolver una lista numerada ("1. ... 5. Revisar..."), y
    `sanitize_llm_recommendations` solo retira encabezados Markdown, no la
    numeracion de listas. Sin este filtro, el numero de un item de lista
    (p.ej. el "5" de "5. Recomendacion...") se contaba como una cifra
    cuantitativa y, al no coincidir con ninguna metrica, se marcaba como
    "sin correspondencia". Se detecta por posicion (inicio de linea, quiza
    tras viñetas/espacios) y no por su valor exacto, para no depender de
    una excepcion especifica para "5".

    Los identificadores como `basic_operators_5` ya quedan excluidos por el
    lookbehind `(?<![\\w.])` de `_NUMBER_PATTERN` (el "_" previo es un
    caracter de palabra), asi que no necesitan un filtro aparte aqui.
    """
    line_start = text.rfind("\n", 0, start) + 1
    prefix = text[line_start:start]
    if prefix.strip(" \t-*") != "":
        return False
    return bool(_LIST_MARKER_SUFFIX.match(text[end : end + 2]))


def _extract_numeric_tokens(text: str) -> list[float]:
    tokens: list[float] = []
    for match in _NUMBER_PATTERN.finditer(text):
        raw_match = match.group()
        is_percentage = raw_match.endswith("%")
        raw = raw_match.rstrip("%").replace(",", ".")
        try:
            value = float(raw)
        except ValueError:
            continue
        if not is_percentage and value.is_integer() and int(value) in _YEAR_RANGE:
            continue
        if not is_percentage and abs(value) <= 3:
            continue
        if not is_percentage and _is_list_enumeration_marker(text, match.start(), match.end()):
            continue
        tokens.append(value)
    return tokens


# ============================================================================
# Validador de producción de UNA recomendación frente a UN solo candidato
# (corrección definitiva, P6, tercera ronda, sección 3). No es una lista
# cerrada de palabras: cada comprobación usa los campos estructurados del
# propio `RecommendationCandidate` (entidad, estado, clasificación, acciones
# permitidas, finalidad observable, valor numérico) para decidir qué es
# válido en ESTE candidato concreto, no una regla genérica para todos.
# ============================================================================

_SPANISH_STOPWORDS_FOR_MATCH = {
    "el", "la", "los", "las", "de", "del", "al", "a", "que", "y", "o", "en", "con", "para",
    "su", "sus", "uno", "una", "unos", "unas", "este", "esta", "estos", "estas", "ese", "esa",
    "esos", "esas", "más", "mas", "tras", "por", "como", "le", "lo", "se", "es", "un", "sin",
}


def _significant_words(text: str) -> set[str]:
    """Palabras de contenido (sin artículos/preposiciones) de más de 3 letras.

    Se usa para comparar la recomendación con los campos del propio
    candidato (acción permitida, finalidad observable) sin depender de una
    lista de sinónimos fija: cualquier acción o finalidad que el sistema
    genere en el futuro se compara igual, por solapamiento de palabras.
    """
    palabras = re.findall(r"[a-záéíóúñA-ZÁÉÍÓÚÑ]+", text.lower())
    return {p for p in palabras if len(p) > 3 and p not in _SPANISH_STOPWORDS_FOR_MATCH}


def _accion_concreta_presente(text: str, candidate: "RecommendationCandidate") -> bool:
    texto_palabras = _significant_words(text)
    for accion in candidate.acciones_permitidas:
        accion_palabras = _significant_words(accion)
        if not accion_palabras:
            continue
        solapamiento = texto_palabras & accion_palabras
        if len(solapamiento) >= min(2, len(accion_palabras)):
            return True
    return False


_GENERIC_FINALIDAD_PHRASES = (
    "mejorar la comprensión",
    "mejorar la comprension",
    "mejorar sus habilidades",
    "fortalecer sus habilidades",
    "fortalecer habilidades",
    "ajustar la estrategia",
    "consolidar conocimientos",
    "consolidar sus conocimientos",
)


def _finalidad_observable_presente(text: str, candidate: "RecommendationCandidate") -> bool:
    lowered = text.lower()
    if any(phrase in lowered for phrase in _GENERIC_FINALIDAD_PHRASES):
        return False
    texto_palabras = _significant_words(text)
    finalidad_palabras = _significant_words(candidate.finalidad_observable)
    if not finalidad_palabras:
        return False
    solapamiento = texto_palabras & finalidad_palabras
    return len(solapamiento) >= min(2, len(finalidad_palabras))


_PENDING_STATE_PHRASES = (
    "no superado", "no ha superado", "no lo ha superado", "sin superar", "no supera",
    "todavía no", "aún no", "aun no", "pendiente", "intentado y no superado",
)


def _evidencia_presente(text: str, candidate: "RecommendationCandidate") -> bool:
    """El hecho que justifica la actuación aparece en el texto (sección 3.B).

    - Nivel pendiente (`estado == "intentado y no superado"`): debe indicar
      que está intentado y no superado, con alguna de las formulaciones
      equivalentes habituales.
    - Consolidación o nivel superado: debe citar el número de intentos del
      propio candidato (`valor_numerico`).
    - Bloque: debe citar la métrica comparativa del propio candidato
      (`valor_numerico`).
    """
    lowered = text.lower()
    if candidate.estado == "intentado y no superado":
        if any(phrase in lowered for phrase in _PENDING_STATE_PHRASES):
            return True
        # También válido citar el propio hecho evidenciado del candidato
        # (p. ej. su evidencia_principal es "1 intento registrado"): no
        # todas las redacciones naturales dicen literalmente "no superado".
        evidencia_palabras = _significant_words(candidate.evidencia_principal)
        if evidencia_palabras:
            texto_palabras = _significant_words(text)
            return len(texto_palabras & evidencia_palabras) >= min(2, len(evidencia_palabras))
        return False
    if candidate.clasificacion == "consolidación" or candidate.estado == "superado" or candidate.alcance == "bloque":
        if candidate.valor_numerico is None:
            return True
        permitido = {round(float(candidate.valor_numerico), 2), round(float(candidate.valor_numerico))}
        numeros = re.findall(r"\d+(?:[.,]\d+)?", text)
        for numero_texto in numeros:
            valor = float(numero_texto.replace(",", "."))
            if round(valor, 2) in permitido or round(valor) in permitido:
                return True
        return False
    return True


def _candidate_allowed_numbers(candidate: "RecommendationCandidate") -> set[float]:
    numeros: set[float] = set()
    fuentes = [candidate.evidencia_principal or "", candidate.referencia_comparacion or ""]
    for fuente in fuentes:
        for match in re.finditer(r"\d+(?:[.,]\d+)?", fuente):
            valor = float(match.group().replace(",", "."))
            numeros.add(round(valor, 2))
            numeros.add(round(valor))
    if candidate.valor_numerico is not None:
        numeros.add(round(float(candidate.valor_numerico), 2))
        numeros.add(round(float(candidate.valor_numerico)))
    return numeros


# Redacción impersonal obligatoria (sección 3.F, problema confirmado #4): la
# recomendación va dirigida al profesor, nunca en primera persona del
# modelo. Gerundio+"me" ("deteniéndome", "explicándome") es un patrón
# morfológico general (como `_INFINITIVE_SUFFIX_PATTERN`); se refuerza con
# una lista de verbos habituales en primera persona singular/plural que
# Ollama usa al redactar como si fuera quien actúa, no quien aconseja.
_FIRST_PERSON_GERUND_PATTERN = re.compile(r"\b\w+(?:ándome|iéndome)\b", re.IGNORECASE)
_FIRST_PERSON_VERBS = (
    "propongo", "considero", "sugiero", "recomiendo", "observo", "detengo", "realizo",
    "planteo", "reviso", "comparo", "pido", "ofrezco", "aplico", "utilizo", "creo", "pienso",
    "entiendo", "haré", "hare", "voy a", "vamos a", "observaremos", "consideraremos",
    "propondremos", "revisaremos", "compararemos", "pediremos", "plantearemos", "haremos",
    "nuestra estrategia", "nuestro enfoque",
)


def _contains_first_person(text: str) -> bool:
    if _FIRST_PERSON_GERUND_PATTERN.search(text):
        return True
    lowered = text.lower()
    return any(re.search(rf"\b{re.escape(verbo)}\b", lowered) for verbo in _FIRST_PERSON_VERBS)


# Texto metalingüístico o corrupto (sección 3.F, problema confirmado #2): la
# recomendación no debe hablar DEL prompt, del candidato o de la instrucción
# recibida, sino redactar directamente la recomendación.
_METALINGUISTIC_PHRASES = (
    "entidad obligatoria",
    "candidato proporcionado",
    "según las instrucciones",
    "segun las instrucciones",
    "como se ha indicado",
    "basada en el candidato",
    "basado en el candidato",
    "siguiendo el formato",
    "requiere una acción docente",
    "requiere una accion docente",
    "la recomendación debe",
    "la recomendacion debe",
)


def find_individual_recommendation_violations(
    text: str,
    candidate: "RecommendationCandidate",
    other_entities: set[str] | None = None,
) -> list[dict[str, str]]:
    """Validación COMPLETA de una recomendación frente a UN solo candidato

    (corrección definitiva, P6, tercera ronda, sección 3). No reutiliza el
    validador experimental mínimo (6 palabras): comprueba, con los campos
    estructurados del propio candidato, entidad (A), evidencia (B), acción
    (C), finalidad (D), ausencia de inferencias no justificadas (E) y
    redacción impersonal/natural (F). `other_entities`, si se proporciona
    (identificadores/entidades de los DEMÁS candidatos del mismo informe),
    permite además rechazar que la recomendación mencione una entidad ajena,
    aunque cada llamada a Ollama solo reciba su propio candidato.
    """
    incidencias: list[dict[str, str]] = []
    stripped = text.strip()
    lowered = stripped.lower()
    clave = candidate.identificador_tecnico or candidate.entidad

    # --- F. Redacción: comprobaciones de forma, primero (si el texto está
    # roto o es metalingüístico, el resto de comprobaciones no aportan nada). ---
    if _LIST_ITEM_MARKER_PATTERN.match(stripped):
        incidencias.append({"motivo": "numeracion_generada", "detalle": "la recomendación incluye numeración o viñeta propia"})
    if "\n" in stripped:
        incidencias.append({"motivo": "salto_de_linea_interno", "detalle": "la recomendación contiene saltos de línea internos"})
    if _TECHNICAL_LABEL_PATTERN.search(stripped):
        incidencias.append({"motivo": "etiqueta_tecnica_en_texto", "detalle": "contiene una etiqueta técnica del candidato"})
    for phrase in _METALINGUISTIC_PHRASES:
        if phrase in lowered:
            incidencias.append({"motivo": "texto_metalinguistico", "detalle": f"contiene la expresión metalingüística '{phrase}'"})
    if _contains_first_person(stripped):
        incidencias.append({"motivo": "primera_persona", "detalle": "está redactada en primera persona, no en estilo impersonal/docente"})
    if len(stripped.split()) < 8 or not re.search(r"[.!?]\s*$", stripped):
        incidencias.append({"motivo": "recomendacion_incompleta", "detalle": "no parece una recomendación completa (demasiado corta o sin puntuación final)"})
    if candidate.finalidad_observable:
        finalidad_normalizada = candidate.finalidad_observable.lower()
        if lowered.count(finalidad_normalizada) > 1:
            incidencias.append({"motivo": "finalidad_duplicada", "detalle": "repite la misma finalidad más de una vez"})

    # --- A. Entidad ---
    if candidate.alcance == "bloque":
        if f"bloque {candidate.entidad}".lower() not in lowered:
            incidencias.append({"motivo": "falta_entidad_obligatoria", "detalle": f'falta la expresión obligatoria "bloque {candidate.entidad}"'})
        if f"nivel de {candidate.entidad}".lower() in lowered:
            incidencias.append({"motivo": "bloque_llamado_nivel", "detalle": f'usa la formulación prohibida "nivel de {candidate.entidad}"'})
    else:
        if clave not in stripped:
            incidencias.append({"motivo": "identificador_no_literal", "detalle": f'falta el identificador técnico exacto "{clave}" (con sus mayúsculas/minúsculas)'})
        if candidate.alumno and candidate.alumno not in stripped:
            incidencias.append({"motivo": "alumno_no_literal", "detalle": f'falta la mención literal del alumno "{candidate.alumno}" (con sus mayúsculas/minúsculas)'})
        contradiccion_tipo = _entity_type_contradiction_for_alumno(stripped, candidate)
        if contradiccion_tipo:
            incidencias.append(contradiccion_tipo)
    if _BLOQUE_LLAMADO_NIVEL_PATTERN.search(stripped):
        incidencias.append({"motivo": "bloque_llamado_nivel", "detalle": "llama 'nivel' a un bloque"})
    if _NIVEL_LLAMADO_BLOQUE_PATTERN.search(stripped):
        incidencias.append({"motivo": "nivel_llamado_bloque", "detalle": "llama 'bloque' a un nivel"})
    if candidate.alcance == "nivel" and candidate.bloque:
        # Nivel atribuido a un bloque distinto del suyo (sección 3.A): solo se
        # detecta por el NOMBRE CANÓNICO completo de otro bloque mencionado
        # literalmente (mismo criterio ya corregido para el falso positivo
        # "procedimiento"->Funciones), nunca por una palabra genérica.
        for otro_bloque in _CANONICAL_BLOCKS:
            if otro_bloque == candidate.bloque:
                continue
            if otro_bloque.lower() in lowered:
                incidencias.append(
                    {
                        "motivo": "nivel_bloque_incorrecto",
                        "detalle": f"atribuye la entidad a un bloque distinto de su bloque real ('{candidate.bloque}'): menciona '{otro_bloque}'",
                    }
                )
    if other_entities:
        for otra in other_entities:
            if otra and otra.lower() != clave.lower() and otra.lower() in lowered:
                incidencias.append({"motivo": "entidad_de_otro_candidato", "detalle": f"menciona la entidad '{otra}', que no pertenece a este candidato"})

    # --- B. Evidencia ---
    if not _evidencia_presente(stripped, candidate):
        incidencias.append({"motivo": "evidencia_ausente", "detalle": "no incluye el hecho (estado o número de intentos) que justifica la actuación"})
    permitido = _candidate_allowed_numbers(candidate)
    for numero in _extract_numeric_tokens(stripped):
        if round(numero, 2) not in permitido and round(numero) not in permitido:
            incidencias.append({"motivo": "cifra_ajena_al_candidato", "detalle": f"la cifra {numero} no pertenece a este candidato"})

    # --- C. Acción ---
    if not _accion_concreta_presente(stripped, candidate):
        incidencias.append({"motivo": "accion_no_concreta", "detalle": "no incluye una acción docente concreta de las permitidas para este candidato"})

    # --- D. Finalidad ---
    if not _finalidad_observable_presente(stripped, candidate):
        incidencias.append({"motivo": "finalidad_no_observable", "detalle": "no indica una finalidad observable concreta, o usa una expresión genérica"})

    # --- E. Inferencias no justificadas ---
    for phrase in _UNSUPPORTED_CAUSE_PHRASES:
        if phrase in lowered:
            incidencias.append({"motivo": "causa_no_evidenciada", "detalle": f"atribuye una causa no evidenciada ('{phrase}')"})
    for phrase in _CAUSAL_CLAIM_PHRASES:
        if phrase in lowered:
            incidencias.append({"motivo": "afirmacion_causal", "detalle": f"contiene una posible afirmación causal no evidenciada ('{phrase}')"})
    for phrase in _UNGROUNDED_SIMILARITY_PHRASES:
        if phrase in lowered:
            incidencias.append({"motivo": "generalizacion_no_listada", "detalle": f"generaliza sin listar entidades ('{phrase}')"})

    # --- Verbo en infinitivo (regla 1 del prompt) ---
    first_word_match = re.match(r"^([A-Za-zÁÉÍÓÚÑáéíóúñ]+)", stripped)
    first_word = first_word_match.group(1).lower() if first_word_match else ""
    if not _looks_like_infinitive(first_word):
        incidencias.append({"motivo": "no_infinitivo", "detalle": f"no empieza con un verbo en infinitivo reconocido ('{stripped[:40]}')"})

    return incidencias


def _collect_expected_numbers(metrics: dict[str, Any]) -> set[float]:
    """Recorre el diccionario de métricas y recopila todos los valores numericos.

    Sirve como referencia para comprobar si las cifras que aparecen en el
    texto generado por el LLM corresponden a datos realmente calculados.
    """
    expected: set[float] = set()

    def visit(value: Any) -> None:
        if isinstance(value, bool):
            return
        if isinstance(value, int | float):
            expected.add(round(float(value), 2))
            expected.add(round(float(value)))
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, list | tuple):
            for item in value:
                visit(item)

    visit(metrics)
    return expected


def _number_is_grounded(value: float, expected: set[float], tolerance: float = 0.5) -> bool:
    if value in expected:
        return True
    return any(abs(value - reference) <= tolerance for reference in expected)


_VOWELS = "aeiouáéíóúü"


def _count_syllables(word: str) -> int:
    word = word.lower()
    groups = 0
    previous_was_vowel = False
    for char in word:
        is_vowel = char in _VOWELS
        if is_vowel and not previous_was_vowel:
            groups += 1
        previous_was_vowel = is_vowel
    return max(groups, 1)


def estimate_readability(text: str) -> dict[str, Any]:
    """Estima la legibilidad del texto en espanol con la formula de Fernandez-Huerta / INFLESZ.

    Aproxima el conteo de silabas contando grupos de vocales por palabra, lo
    que es una heuristica habitual cuando no se dispone de un silabeador
    linguistico completo.
    """
    plain_text = re.sub(r"[#*`_>-]", " ", text)
    sentences = [s for s in re.split(r"[.!?\n]+", plain_text) if s.strip()]
    words = re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+", plain_text)
    if not words or not sentences:
        return {"puntuacion": None, "nivel": "sin texto suficiente"}

    total_syllables = sum(_count_syllables(word) for word in words)
    syllables_per_word = total_syllables / len(words)
    words_per_sentence = len(words) / len(sentences)
    score = 206.84 - 60 * syllables_per_word - 1.02 * words_per_sentence
    score = round(max(0.0, min(100.0, score)), 1)

    if score >= 80:
        nivel = "muy fácil"
    elif score >= 65:
        nivel = "fácil / normal"
    elif score >= 55:
        nivel = "algo difícil"
    elif score >= 40:
        nivel = "difícil"
    else:
        nivel = "muy difícil"

    return {"puntuacion": score, "nivel": nivel, "formula": "Fernandez-Huerta (aproximada)"}


def check_llm_report_fidelity(generated_text: str, metrics: dict[str, Any]) -> dict[str, Any]:
    """Comprueba, de forma heuristica, si las cifras del texto generado por el LLM
    corresponden a valores presentes en las métricas calculadas.

    No es una verificacion semantica: solo contrasta numeros. Es un primer
    filtro contra alucinaciones numericas, no una garantia de exactitud total.
    """
    numbers = _extract_numeric_tokens(generated_text)
    expected = _collect_expected_numbers(metrics)

    grounded = [n for n in numbers if _number_is_grounded(n, expected)]
    ungrounded = [n for n in numbers if not _number_is_grounded(n, expected)]

    total = len(numbers)
    pct_verificado = round(100 * len(grounded) / total, 1) if total else 100.0
    readability = estimate_readability(generated_text)

    alerta_alta = total >= 3 and pct_verificado < 50 and len(ungrounded) >= 3
    alerta_media = total >= 1 and pct_verificado < 85 and not alerta_alta
    # "success" (todas las cifras verificadas) exige el 100% verificado y
    # ninguna cifra sin correspondencia: un 85.7% verificado (p.ej. 6 de 7)
    # NO cuenta como exito, aunque no dispare alerta_media (umbral < 85%).
    # Ver seccion "Error en la verificacion numerica" del pedido que motivo
    # este campo: antes se mostraba un mensaje de exito con cifras sin
    # verificar.
    todas_verificadas = len(ungrounded) == 0

    return {
        "numeros_detectados": total,
        "numeros_verificados": len(grounded),
        "numeros_no_verificados": sorted(set(ungrounded))[:15],
        "pct_verificado": pct_verificado,
        "alerta_alta": alerta_alta,
        "alerta_media": alerta_media,
        "todas_verificadas": todas_verificadas,
        "legibilidad": readability,
    }


def fidelity_status_label(fidelity: dict[str, Any] | None, used_fallback: bool) -> str:
    """Estado breve (uno de 3 valores fijos) para mostrar al docente junto a las recomendaciones.

    Deliberadamente NO expone precision/recall del detector, ni rutas de
    scripts o nombres de funciones: esos detalles técnicos viven en el
    expander "Control técnico del texto generado por IA"
    (`check_llm_report_fidelity`), no en el uso normal de la aplicacion.
    """
    if used_fallback or fidelity is None:
        return "Se ha utilizado una recomendación de respaldo"
    if not fidelity.get("todas_verificadas", True):
        return "Alguna cifra requiere revisión"
    return "Cifras verificadas"


def render_fidelity_summary_message(fidelity: dict[str, Any]) -> str:
    """Mensaje en lenguaje natural sobre la verificacion numerica de las recomendaciones.

    Nunca afirma que "todas las cifras coinciden" si queda alguna cifra sin
    verificar: antes de esta correccion, un caso con 7 cifras detectadas,
    85.7% verificado y 1 cifra sin correspondencia (5.0) mostraba un
    mensaje de exito ("Todas las cifras detectadas coinciden"), pese a que
    no era el 100%.
    """
    total = fidelity.get("numeros_detectados", 0)
    if total == 0:
        return "No se han detectado cifras en las recomendaciones generadas."
    if fidelity.get("todas_verificadas"):
        return f"Se han verificado las {total} cifras detectadas."
    verificados = fidelity.get("numeros_verificados", 0)
    no_verificados = fidelity.get("numeros_no_verificados") or []
    cifras = ", ".join(str(n) for n in no_verificados)
    en_plural = len(no_verificados) != 1
    return (
        f"Se han verificado {verificados} de las {total} cifras detectadas. "
        f"{'Las cifras' if en_plural else 'La cifra'} {cifras} no "
        f"{'presentan' if en_plural else 'presenta'} una correspondencia clara con las "
        f"métricas calculadas y {'requieren' if en_plural else 'requiere'} revisión."
    )


def insert_generation_status_message(markdown: str, message: str | None) -> str:
    """Inserta el aviso sobre el estado de la generación con IA justo después
    de las recomendaciones y antes de la nota metodológica.

    Antes este aviso ("Cifras verificadas"/"Alguna cifra requiere
    revisión"/"Se ha utilizado una recomendación de respaldo") solo se
    mostraba en Streamlit, por encima del resumen global o individual: como
    describe unicamente el texto de recomendaciones generado por IA, debe
    aparecer junto a el (nunca antes de las métricas deterministas) y de
    forma identica en Streamlit, Markdown, HTML y PDF. Insertarlo aqui, en
    el propio markdown ensamblado, garantiza esa consistencia entre los
    cuatro formatos con una unica fuente de verdad.
    """
    if not message:
        return markdown
    block = f"Estado de la generación con IA: {message}"
    marker = "\n## Nota metodológica"
    index = markdown.rfind(marker)
    if index == -1:
        return markdown.rstrip() + f"\n\n{block}\n"
    return f"{markdown[:index].rstrip()}\n\n{block}\n{markdown[index:]}"


def _is_markdown_table_row(line: str) -> bool:
    return line.startswith("|") and line.endswith("|") and line.count("|") >= 2


_TABLE_SEPARATOR_CELL = re.compile(r"^:?-{1,}:?$")


def _is_markdown_table_separator_row(line: str) -> bool:
    cells = _markdown_table_cells(line)
    return bool(cells) and all(_TABLE_SEPARATOR_CELL.fullmatch(cell) for cell in cells)


def _markdown_table_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip("|").split("|")]


def markdown_to_html(markdown: str, title: str) -> str:
    body_lines = []
    in_list = False
    in_table = False
    table_header_done = False

    def close_table() -> None:
        nonlocal in_table, table_header_done
        if in_table:
            body_lines.append("</table>")
            in_table = False
            table_header_done = False

    for raw_line in markdown.splitlines():
        line = raw_line.strip()
        if not line:
            if in_list:
                body_lines.append("</ul>")
                in_list = False
            close_table()
            continue

        if _is_markdown_table_row(line):
            if _is_markdown_table_separator_row(line):
                continue
            if in_list:
                body_lines.append("</ul>")
                in_list = False
            if not in_table:
                body_lines.append('<table class="report-table">')
                in_table = True
                table_header_done = False
            cells = _markdown_table_cells(line)
            tag = "th" if not table_header_done else "td"
            cells_html = "".join(f"<{tag}>{escape(cell)}</{tag}>" for cell in cells)
            body_lines.append(f"<tr>{cells_html}</tr>")
            table_header_done = True
            continue

        close_table()

        if line.startswith("- "):
            if not in_list:
                body_lines.append("<ul>")
                in_list = True
            body_lines.append(f"<li>{escape(line[2:])}</li>")
            continue

        if in_list:
            body_lines.append("</ul>")
            in_list = False

        if line.startswith("# "):
            body_lines.append(f"<h1>{escape(line[2:])}</h1>")
        elif line.startswith("## "):
            body_lines.append(f"<h2>{escape(line[3:])}</h2>")
        elif line.startswith("### "):
            body_lines.append(f"<h3>{escape(line[4:])}</h3>")
        else:
            body_lines.append(f"<p>{escape(line)}</p>")

    if in_list:
        body_lines.append("</ul>")
    close_table()

    body = "\n".join(body_lines)
    return f"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <title>{escape(title)}</title>
  <style>
    body {{
      font-family: Arial, sans-serif;
      color: #1f2933;
      line-height: 1.55;
      margin: 0;
      background: #f6f7f9;
    }}
    main {{
      max-width: 860px;
      margin: 32px auto;
      padding: 40px;
      background: white;
      border: 1px solid #d9dee7;
    }}
    h1 {{ margin-top: 0; margin-bottom: 24px; font-size: 30px; }}
    h2 {{ margin-top: 34px; margin-bottom: 10px; font-size: 20px; color: #234; border-bottom: 1px solid #e5e7eb; padding-bottom: 6px; }}
    h3 {{ margin-top: 22px; margin-bottom: 8px; font-size: 17px; color: #1f2933; }}
    p {{ margin: 8px 0 14px; }}
    ul {{ margin-top: 6px; margin-bottom: 18px; }}
    li {{ margin: 6px 0; }}
    table.report-table {{ border-collapse: collapse; width: 100%; margin: 10px 0 18px; }}
    table.report-table th, table.report-table td {{ border: 1px solid #d9dee7; padding: 6px 10px; text-align: left; }}
    table.report-table th {{ background: #eef1f5; }}
    @media print {{
      body {{ background: white; }}
      main {{ border: 0; margin: 0; max-width: none; }}
    }}
  </style>
</head>
<body>
  <main>
{body}
  </main>
</body>
</html>
"""


def markdown_to_pdf_bytes(
    markdown: str,
    title: str,
    figures: list[Any] | None = None,
) -> bytes:
    buffer = BytesIO()
    with PdfPages(buffer) as pdf:
        for page in _markdown_to_pdf_pages(markdown, title):
            fig = plt.figure(figsize=(8.27, 11.69))
            ax = fig.add_axes([0, 0, 1, 1])
            ax.axis("off")
            y = 0.94
            for kind, text in page:
                style = _pdf_text_style(kind)
                ax.text(
                    0.08,
                    y,
                    text,
                    ha="left",
                    va="top",
                    transform=ax.transAxes,
                    **style,
                )
                y -= _pdf_line_step(kind)
            pdf.savefig(fig)
            plt.close(fig)

        for page in _figures_on_pdf_pages(figures or [], plt):
            pdf.savefig(page)
            plt.close(page)

    return buffer.getvalue()


def _individual_comparison_dataframe(metrics: dict[str, Any]) -> pd.DataFrame:
    """DataFrame Indicador/Alumno/Clase/Comparación para la tabla del PDF individual.

    Reutiliza `_COMPARISON_INDICATORS`/`_compare_to_class_label` (sección 13):
    misma fuente de verdad que la tabla equivalente de la vista Streamlit
    (`render_individual_comparison_section`), para que el PDF y la pantalla
    nunca puedan mostrar una comparación distinta para los mismos datos.
    """
    filas = []
    for nombre, clave_alumno, clave_clase, unidad, tolerancia in _COMPARISON_INDICATORS:
        valor_alumno = metrics.get(clave_alumno)
        valor_clase = metrics.get(clave_clase)
        if valor_alumno is None or valor_clase is None:
            continue
        etiqueta = _compare_to_class_label(float(valor_alumno), float(valor_clase), tolerancia)
        filas.append(
            {
                "Indicador": nombre,
                "Alumno": f"{_format_es_decimal(valor_alumno)}{unidad}",
                "Clase": f"{_format_es_decimal(valor_clase)}{unidad}",
                "Comparación": etiqueta.capitalize(),
            }
        )
    return pd.DataFrame(filas)


# Traducción de columnas de tabla en el informe PDF (sección 16): traduce
# identificadores técnicos (nombres de columna en snake_case) a las
# etiquetas en español que ya se usan en la vista Streamlit equivalente; las
# columnas no listadas (p.ej. cuando ya vienen en español, como
# "Alumno"/"Comparación") se dejan tal cual.
_PDF_COLUMN_LABELS: dict[str, str] = {
    "student_id": "Alumno",
    "level_name": "Nivel",
    "num_intentos": "Número de intentos",
    "superado": "Superado",
    "a_la_primera": "Superado al primer intento",
    "niveles_intentados": "Niveles intentados",
    "niveles_superados": "Niveles superados",
    "pct_superados": "% superados",
    "intentos_por_nivel": "Intentos por nivel",
    "bloque": "Bloque",
    "niveles": "Niveles",
    "alumnos": "Alumnos",
    "intentos_mediana": "Mediana de intentos",
    "tasa_exito_pct": "Tasa de éxito (%)",
    "pct_3_estrellas_bloque": "% con 3 estrellas",
    "pct_3_estrellas": "% con 3 estrellas",
    "niveles_pendientes": "Niveles pendientes",
}


def _dataframe_table_figure(
    title: str,
    dataframe: pd.DataFrame,
    columns: list[str],
    max_rows: int,
    plt: Any,
) -> Any | None:
    selected_columns = [column for column in columns if column in dataframe.columns]
    if dataframe.empty or not selected_columns:
        return None

    data = dataframe[selected_columns].head(max_rows).copy()
    data = data.rename(
        columns={
            column: _PDF_COLUMN_LABELS.get(column, column.replace("_", " "))
            for column in selected_columns
        }
    )
    data = data.fillna("no disponible")
    for column in data.columns:
        data[column] = data[column].map(_format_table_cell)

    height = min(10.0, 1.2 + 0.25 * (len(data) + 1))
    fig, ax = plt.subplots(figsize=(8.27, height))
    ax.axis("off")
    ax.set_title(title, fontsize=13, fontweight="bold", loc="left", pad=8)
    table = ax.table(
        cellText=data.values,
        colLabels=data.columns,
        cellLoc="left",
        colLoc="left",
        bbox=[0.0, 0.02, 1.0, 0.86],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.6)
    table.scale(1, 1.08)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#d1d5db")
        if row == 0:
            cell.set_text_props(weight="bold", color="#1f2933")
            cell.set_facecolor("#eef2f6")
        else:
            cell.set_facecolor("#ffffff" if row % 2 else "#f8fafc")
    fig.tight_layout()
    return fig


def _format_table_cell(value: Any) -> str:
    """Formatea una celda de tabla del PDF: Sí/No para booleanos (nunca True/False,

    sección 16), coma decimal para números (misma convención que el texto
    narrativo, `_format_es_decimal`).
    """
    if isinstance(value, bool | np.bool_):
        return "Sí" if value else "No"
    if isinstance(value, float | np.floating):
        return _format_es_decimal(value)
    return str(value)


# ============================================================================
# PDF v2: informes docentes global e individual (secciones 10-12 de la
# revisión manual). Sustituye el volcado secuencial de texto+figuras
# (`markdown_to_pdf_bytes`, que sigue usándose sin cambios para el informe
# TÉCNICO de `run_pipeline.py`) por páginas compuestas -cabecera/pie con
# número de página, KPIs, gráfico y tabla combinados en la misma página-,
# sin secciones partidas, sin páginas casi vacías y sin duplicar la misma
# cifra en párrafo, gráfico y tabla a la vez.
# ============================================================================

_PDF_PAGE_SIZE = (8.27, 11.69)
_PDF_LEFT = 0.09
_PDF_RIGHT = 0.91
_PDF_CONTENT_TOP = 0.905
_PDF_CONTENT_BOTTOM = 0.06


def _pdf_new_page() -> Any:
    return plt.figure(figsize=_PDF_PAGE_SIZE)


def _pdf_draw_chrome(fig: Any, titulo_doc: str, fecha: date, pagina: int, total_paginas: int) -> None:
    """Cabecera y pie discretos (sección 12): título del documento y fecha

    arriba, número de página abajo. Se dibujan al FINAL, cuando ya se conoce
    `total_paginas` (sección 14 (?) / P6: nunca "Página 2 de None").
    """
    fig.text(_PDF_LEFT, 0.965, titulo_doc, fontsize=9, color="#5b6572", ha="left", va="center")
    fig.text(
        _PDF_RIGHT, 0.965, f"Fecha del informe: {fecha.strftime('%d/%m/%Y')}",
        fontsize=9, color="#5b6572", ha="right", va="center",
    )
    fig.add_artist(plt.Line2D([_PDF_LEFT, _PDF_RIGHT], [0.955, 0.955], color="#d9dee7", linewidth=0.8))
    fig.add_artist(plt.Line2D([_PDF_LEFT, _PDF_RIGHT], [0.045, 0.045], color="#d9dee7", linewidth=0.8))
    fig.text(0.5, 0.03, f"Página {pagina} de {total_paginas}", fontsize=8.5, color="#8a94a3", ha="center", va="center")


def _pdf_finalize_pages(pages: list[Any], titulo_doc: str, fecha: date) -> list[Any]:
    total = len(pages)
    for indice, fig in enumerate(pages, start=1):
        _pdf_draw_chrome(fig, titulo_doc, fecha, indice, total)
    return pages


def _pdf_wrap(text: str, width: int) -> list[str]:
    return textwrap.wrap(text, width=width) or [text]


class _PdfFlow:
    """Compone páginas A4 en flujo, sin partir un bloque de contenido

    (párrafo corto, recomendación numerada, tabla) entre dos páginas
    (sección 12): cada `add_*` reserva primero el alto que necesita
    (`ensure_space`) y solo entonces empieza una página nueva si no cabe.
    Cada página añadida lleva cabecera/pie coherentes (`_pdf_finalize_pages`,
    llamado por `finish()`).
    """

    def __init__(self, titulo_doc: str, fecha: date):
        self.titulo_doc = titulo_doc
        self.fecha = fecha
        self.pages: list[Any] = []
        self._fig: Any = None
        self._y = _PDF_CONTENT_TOP

    def _start_page(self) -> None:
        self._fig = _pdf_new_page()
        self.pages.append(self._fig)
        self._y = _PDF_CONTENT_TOP

    def ensure_space(self, height: float) -> None:
        if self._fig is None or self._y - height < _PDF_CONTENT_BOTTOM:
            self._start_page()

    def add_heading(self, text: str, fontsize: float = 13.5, min_follow: float = 0.05) -> None:
        """`min_follow` reserva espacio para el inicio del contenido que sigue

        al título, para que un título nunca quede huérfano al final de una
        página (sección 12): si no cabe también el arranque de lo que viene
        después, título y contenido pasan juntos a la página siguiente.
        """
        self.ensure_space(0.032 + min_follow)
        self._fig.text(_PDF_LEFT, self._y, text, fontsize=fontsize, fontweight="bold", color="#1f2933", ha="left", va="top")
        self._y -= 0.032

    def add_paragraph(
        self, text: str, fontsize: float = 10.3, bold: bool = False, color: str = "#1f2933",
        width: int = 100, line_gap: float = 0.0205, gap_after: float = 0.010,
    ) -> None:
        lines = _pdf_wrap(text, width)
        height = line_gap * len(lines) + gap_after
        self.ensure_space(height)
        for line in lines:
            self._fig.text(_PDF_LEFT, self._y, line, fontsize=fontsize, fontweight="bold" if bold else "normal", color=color, ha="left", va="top")
            self._y -= line_gap
        self._y -= gap_after

    def add_numbered_item(self, index: int, text: str, fontsize: float = 10.3, width: int = 97) -> None:
        """Un elemento de lista numerada ("1. ...") como UN bloque indivisible

        (sección 10: "no dividir una recomendación entre páginas")."""
        prefix = f"{index}. "
        lines = _pdf_wrap(text, width - len(prefix))
        line_step = 0.0185
        height = line_step * len(lines) + 0.009
        self.ensure_space(height)
        self._fig.text(_PDF_LEFT, self._y, prefix + lines[0], fontsize=fontsize, color="#1f2933", ha="left", va="top")
        y = self._y - line_step
        indent = _PDF_LEFT + 0.028
        for line in lines[1:]:
            self._fig.text(indent, y, line, fontsize=fontsize, color="#1f2933", ha="left", va="top")
            y -= line_step
        self._y = y - 0.009

    @staticmethod
    def _table_layout(
        dataframe: pd.DataFrame, columns: list[str], col_widths: list[float] | None,
    ) -> tuple[list[str], list[list[str]], list[float], float, list[float]] | None:
        """Prepara cabecera y filas ya envueltas (ajuste de línea) y sus alturas,

        compartido por `add_table` (acotada) y `add_paginated_table` (sin
        límite de filas): una única fuente de verdad para que ambas
        variantes se vean idénticas.
        """
        selected = [c for c in columns if c in dataframe.columns]
        if dataframe.empty or not selected:
            return None
        data = dataframe[selected].copy()
        data = data.rename(columns={c: _PDF_COLUMN_LABELS.get(c, c.replace("_", " ")) for c in selected})
        data = data.fillna("no disponible")
        for column in data.columns:
            data[column] = data[column].map(_format_table_cell)

        n_cols = len(data.columns)
        widths = col_widths if col_widths and len(col_widths) == n_cols else [1.0 / n_cols] * n_cols
        # Caracteres aproximados disponibles por columna con fuente 7.6pt en el
        # ancho completo de la tabla, repartidos según el ancho relativo de cada
        # columna. Se resta un margen de seguridad por el padding interno de celda
        # para que ninguna cadena "justa" escape al ajuste de línea.
        chars_at_full_width = 108
        col_char_widths = [max(8, int(chars_at_full_width * w) - 2) for w in widths]

        line_height = 0.0135
        wrapped_headers = []
        header_lines = 1
        for value, char_width in zip(data.columns, col_char_widths):
            lines = textwrap.wrap(str(value), width=char_width) or [""]
            wrapped_headers.append("\n".join(lines))
            header_lines = max(header_lines, len(lines))
        header_height = header_lines * line_height + 0.006

        row_heights: list[float] = []
        wrapped_rows: list[list[str]] = []
        for _, row in data.iterrows():
            wrapped_cells = []
            max_lines = 1
            for value, char_width in zip(row, col_char_widths):
                lines = textwrap.wrap(str(value), width=char_width) or [""]
                wrapped_cells.append("\n".join(lines))
                max_lines = max(max_lines, len(lines))
            wrapped_rows.append(wrapped_cells)
            row_heights.append(max_lines * line_height + 0.006)

        return wrapped_headers, wrapped_rows, row_heights, header_height, widths

    def _draw_table_chunk(
        self,
        wrapped_headers: list[str],
        chunk_rows: list[list[str]],
        chunk_heights: list[float],
        header_height: float,
        widths: list[float],
    ) -> None:
        table_height = header_height + sum(chunk_heights) + 0.012
        ax_bottom = self._y - table_height
        ax = self._fig.add_axes([_PDF_LEFT, ax_bottom, _PDF_RIGHT - _PDF_LEFT, table_height])
        ax.axis("off")
        table = ax.table(
            cellText=chunk_rows, colLabels=wrapped_headers, colWidths=widths,
            cellLoc="left", colLoc="left", bbox=[0, 0, 1, 1],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7.6)
        row_height_fracs = [header_height / table_height] + [h / table_height for h in chunk_heights]
        for (row, _col), cell in table.get_celld().items():
            cell.set_edgecolor("#d1d5db")
            cell.set_height(row_height_fracs[row])
            cell.PAD = 0.015
            if row == 0:
                cell.set_text_props(weight="bold", color="#1f2933", va="center")
                cell.set_facecolor("#eef2f6")
            else:
                cell.set_text_props(va="center")
                cell.set_facecolor("#ffffff" if row % 2 else "#f8fafc")
        self._y = ax_bottom - 0.014

    def add_table(
        self,
        dataframe: pd.DataFrame,
        columns: list[str],
        max_rows: int,
        title: str | None = None,
        col_widths: list[float] | None = None,
        heading: str | None = None,
        heading_fontsize: float = 12.5,
    ) -> None:
        """`heading`, si se indica, se dibuja junto con la tabla como un único

        bloque reservado con `ensure_space` (sección 12: un título nunca debe
        quedar huérfano al final de página separado de la tabla que titula).
        Tabla ACOTADA a `max_rows`: para una tabla que no debe truncar filas
        (todos los alumnos, todos los niveles...), usar `add_paginated_table`.
        """
        layout = self._table_layout(dataframe.head(max_rows) if not dataframe.empty else dataframe, columns, col_widths)
        if layout is None:
            if heading:
                self.add_heading(heading, fontsize=heading_fontsize, min_follow=0.0)
            return
        wrapped_headers, wrapped_rows, row_heights, header_height, widths = layout

        title_height = 0.028 if title else 0.0
        heading_height = 0.032 if heading else 0.0
        table_height = header_height + sum(row_heights) + 0.012
        total_height = heading_height + title_height + table_height
        self.ensure_space(total_height)
        if heading:
            self._fig.text(_PDF_LEFT, self._y, heading, fontsize=heading_fontsize, fontweight="bold", color="#1f2933", ha="left", va="top")
            self._y -= heading_height
        if title:
            self._fig.text(_PDF_LEFT, self._y, title, fontsize=11.5, fontweight="bold", color="#1f2933", ha="left", va="top")
            self._y -= title_height
        self._draw_table_chunk(wrapped_headers, wrapped_rows, row_heights, header_height, widths)

    def add_paginated_table(
        self,
        dataframe: pd.DataFrame,
        columns: list[str],
        title: str,
        continuation_title: str,
        col_widths: list[float] | None = None,
        heading: str | None = None,
        heading_fontsize: float = 12.5,
    ) -> None:
        """Tabla SIN límite de filas: si no caben todas en la página actual,

        continúa en página(s) siguientes con `continuation_title` (p.ej.
        "... — continuación"), repitiendo la cabecera de columnas en cada
        una. Nunca trunca filas (ningún alumno/nivel queda fuera) ni divide
        una fila entre dos páginas: el hueco de cada página se llena con
        filas completas y el resto pasa entero a la siguiente. Cabecera,
        pie, fecha y numeración los añade `_pdf_finalize_pages` sobre TODAS
        las páginas al final (incluidas las de continuación), como siempre.
        """
        layout = self._table_layout(dataframe, columns, col_widths)
        if layout is None:
            if heading:
                self.add_heading(heading, fontsize=heading_fontsize, min_follow=0.0)
            return
        wrapped_headers, wrapped_rows, row_heights, header_height, widths = layout

        n_rows = len(wrapped_rows)
        index = 0
        first_chunk = True
        while index < n_rows:
            current_title = title if first_chunk else continuation_title
            current_heading_height = 0.032 if (heading and first_chunk) else 0.0
            current_title_height = 0.028 if current_title else 0.0
            # Mínimo para justificar seguir en la página actual: cabecera +
            # al menos la primera fila pendiente. Si no cabe ni eso, se pasa
            # entera la reserva a una página nueva (nunca una fila partida).
            min_height = current_heading_height + current_title_height + header_height + row_heights[index]
            self.ensure_space(min_height)
            if first_chunk and heading:
                self._fig.text(_PDF_LEFT, self._y, heading, fontsize=heading_fontsize, fontweight="bold", color="#1f2933", ha="left", va="top")
                self._y -= 0.032
            if current_title:
                self._fig.text(_PDF_LEFT, self._y, current_title, fontsize=11.5, fontweight="bold", color="#1f2933", ha="left", va="top")
                self._y -= current_title_height

            available = self._y - _PDF_CONTENT_BOTTOM - header_height
            chunk_rows: list[list[str]] = []
            chunk_heights: list[float] = []
            used = 0.0
            j = index
            while j < n_rows:
                h = row_heights[j]
                if chunk_rows and used + h > available:
                    break
                chunk_rows.append(wrapped_rows[j])
                chunk_heights.append(h)
                used += h
                j += 1
            if not chunk_rows:
                # Una fila más alta que el hueco disponible en una página
                # completa: se coloca igualmente (nunca se trunca ni se
                # divide), evitando un bucle sin avanzar.
                chunk_rows.append(wrapped_rows[index])
                chunk_heights.append(row_heights[index])
                j = index + 1

            self._draw_table_chunk(wrapped_headers, chunk_rows, chunk_heights, header_height, widths)
            index = j
            first_chunk = False

    def finish(self) -> list[Any]:
        if self._fig is None:
            self._start_page()
        return _pdf_finalize_pages(self.pages, self.titulo_doc, self.fecha)


def _pdf_kpi_row(fig: Any, y_top: float, kpis: list[tuple[str, str]]) -> float:
    """Dibuja hasta 4 KPI en una fila de recuadros discretos y devuelve la

    nueva posición `y` disponible debajo de la fila.

    La etiqueta se ajusta a un máximo de DOS líneas, calculadas a partir del
    ancho real de la tarjeta (nunca del ancho de la figura completa): el
    parámetro `wrap=True` de `Axes.text` ajusta el texto al ancho del
    `Figure`, no al de esta axes estrecha, así que con una etiqueta larga el
    texto se salía de la tarjeta y se solapaba con la siguiente (bug
    corregido aquí). Si `label` ya trae un salto de línea explícito (p.ej.
    "Niveles superados\nMedia del grupo"), se respeta tal cual como las dos
    líneas deseadas; si no, se ajusta automáticamente.
    """
    n = len(kpis)
    if n == 0:
        return y_top
    gap = 0.02
    total_width = _PDF_RIGHT - _PDF_LEFT
    box_width = (total_width - gap * (n - 1)) / n
    box_height = 0.075
    # Caracteres aproximados que caben en el ancho de la tarjeta a fontsize
    # 8.2pt (misma calibración que las tablas del PDF: ~0.068in por
    # carácter a este tamaño de letra), con un margen de seguridad para que
    # ninguna línea "justa" llegue a tocar el borde de la tarjeta.
    box_width_in = box_width * _PDF_PAGE_SIZE[0]
    chars_per_line = max(6, int(box_width_in / 0.068) - 2)
    for index, (label, value) in enumerate(kpis):
        x0 = _PDF_LEFT + index * (box_width + gap)
        ax = fig.add_axes([x0, y_top - box_height, box_width, box_height])
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor="#eef2f6", edgecolor="#d9dee7", linewidth=0.8))
        ax.text(0.5, 0.66, value, ha="center", va="center", fontsize=16, fontweight="bold", color="#234", transform=ax.transAxes)
        if "\n" in label:
            label_lines = [line.strip() for line in label.split("\n")][:2]
        else:
            label_lines = _pdf_wrap(label, chars_per_line)[:2]
        ax.text(
            0.5, 0.27, "\n".join(label_lines), ha="center", va="center", fontsize=8.2, color="#4b5563",
            transform=ax.transAxes, linespacing=1.35,
        )
    return y_top - box_height - 0.02


# Origen de las recomendaciones (generalizado a cualquier modelo de
# lenguaje, no solo Ollama): internamente se distinguen exactamente tres
# estados ("llm", "fallback", "mixed"; ver `recommendation_origin_state`).
# El texto docente para cada estado nunca menciona el proveedor concreto
# (Ollama u otro), el modelo, la URL, ni "modo sin IA": esos detalles solo
# aparecen en el apartado técnico del informe.
RecommendationOrigin = Literal["llm", "fallback", "mixed"]

_RECOMMENDATION_ORIGIN_MESSAGES: dict[RecommendationOrigin, str] = {
    "llm": (
        "Recomendaciones redactadas con un modelo de lenguaje a partir de las evidencias y "
        "resultados observables del informe, y sometidas a validación automática."
    ),
    "fallback": (
        "Recomendaciones generadas automáticamente a partir de las evidencias y resultados "
        "observables del informe."
    ),
    "mixed": (
        "Algunas recomendaciones fueron redactadas con un modelo de lenguaje y otras se "
        "generaron mediante el método de respaldo basado en métricas."
    ),
}


def recommendation_origin_state(ai_attempted: bool, llm_used: bool, partial_fallback: bool) -> RecommendationOrigin:
    """Estado del origen de las recomendaciones: "llm", "fallback" o "mixed".

    No distingue el motivo técnico exacto de un respaldo (memoria, conexión,
    timeout, validación) ni si no se intentó usar un modelo de lenguaje en
    absoluto: desde la perspectiva docente, ambos casos son "fallback".
    """
    if not ai_attempted or not llm_used:
        return "fallback"
    return "mixed" if partial_fallback else "llm"


def recommendation_origin_message(ai_attempted: bool, llm_used: bool, partial_fallback: bool) -> str:
    """Texto docente exacto para el estado actual (ver `_RECOMMENDATION_ORIGIN_MESSAGES`)."""
    state = recommendation_origin_state(ai_attempted, llm_used, partial_fallback)
    return _RECOMMENDATION_ORIGIN_MESSAGES[state]


def _pdf_origin_note(ai_attempted: bool, llm_used: bool, partial_fallback: bool) -> str:
    """Nota discreta sobre el origen de las recomendaciones (sección 6): sin

    errores técnicos de RAM/conexión/timeout, sin exponer el proveedor, el
    modelo concreto, la URL, ni si el servidor es local o remoto, y sin
    etiquetar un respaldo como generado por un modelo de lenguaje.
    """
    return recommendation_origin_message(ai_attempted, llm_used, partial_fallback)


_RECOMMENDATION_NUMBERED_LINE = re.compile(r"^\d+\.\s+(.*)$")


def _extract_recommendations_from_markdown(markdown: str) -> list[str]:
    """Extrae el texto de cada recomendación de la sección "## Recomendaciones..."

    del markdown ya ensamblado (numerada, cuando procede de Ollama, o con
    viñetas, en el respaldo determinista): única fuente de verdad reutilizada
    por el PDF, para no reensamblar ni reescribir el texto ya aceptado.
    """
    lines = markdown.splitlines()
    start = None
    for index, line in enumerate(lines):
        if line.strip().startswith("## Recomendaciones"):
            start = index + 1
            break
    if start is None:
        return []
    items: list[str] = []
    for line in lines[start:]:
        stripped = line.strip()
        if stripped.startswith("## "):
            break
        match = _RECOMMENDATION_NUMBERED_LINE.match(stripped)
        if match:
            items.append(match.group(1).strip())
            continue
        if stripped.startswith("- "):
            items.append(stripped[2:].strip())
    return items


def _pdf_global_key_findings(report: "GlobalReport") -> list[str]:
    """Tres hallazgos principales, breves y dinámicos (página 1, sección 10):

    calculados a partir de los propios datos cargados, nunca fijos. Con
    datos insuficientes para alguno, se usa una frase neutra en su lugar
    (nunca se inventa una cifra).
    """
    metrics = report.metrics
    hallazgos: list[str] = []

    bloques_dificiles = metrics.get("bloques_dificiles") or []
    if bloques_dificiles:
        b = bloques_dificiles[0]
        hallazgos.append(
            f"El bloque {b['bloque']} presenta la mayor repetición de intentos del grupo "
            f"(mediana {_format_es_decimal(b['intentos_mediana'])}, tasa de éxito {_format_es_decimal(b['tasa_exito_pct'])} %)."
        )
    else:
        hallazgos.append("Ningún bloque presenta una repetición de intentos claramente por encima de la referencia del grupo.")

    filas_apoyo = metrics.get("senal_apoyo_ponderada") or []
    prioritarios = [f for f in filas_apoyo if f.get("senal_apoyo")]
    if filas_apoyo:
        hallazgos.append(
            f"{len(prioritarios)} de {len(filas_apoyo)} alumnos están marcados para revisión prioritaria "
            "según la señal de apoyo combinada."
        )
    else:
        hallazgos.append("No hay datos suficientes para calcular la señal de apoyo del grupo.")

    resumen_global_nav = (report.navigation_analysis or {}).get("resumen_global") or {}
    if resumen_global_nav:
        hallazgos.append(
            f"El {_format_es_decimal(resumen_global_nav['pct_progresion_normal'])} % de las transiciones entre "
            "niveles avanzó al nivel siguiente de forma secuencial."
        )
    elif _has_value(metrics.get("media_estrellas")):
        hallazgos.append(
            f"La calidad media de las soluciones del grupo es de {_format_es_decimal(metrics['media_estrellas'])} sobre 3 estrellas."
        )
    else:
        hallazgos.append("No hay suficientes transiciones entre niveles registradas para describir el recorrido del grupo.")

    return hallazgos[:3]


def build_global_report_pdf_pages(report: "GlobalReport") -> list[Any]:
    """Construye el informe global en páginas: resumen ejecutivo, revisión

    docente, análisis por bloques, resumen por alumno y niveles para
    revisar. El número de páginas ya no es fijo (era exactamente 5 cuando
    "análisis por bloques"/"resumen por alumno"/"niveles para revisar"
    llevaban cada una una gráfica de barras que obligaba a una página
    propia): esas tres gráficas duplicaban exactamente la tabla que tenían
    debajo y se retiraron (revisión de tutores), así que esas tres
    secciones ahora fluyen juntas y se compactan solas en las páginas que
    el contenido realmente necesite, sin huecos grandes ni páginas casi
    vacías. Nunca llama a Ollama ni reescribe el texto de las
    recomendaciones ya aceptado (`_extract_recommendations_from_markdown`
    solo lo LEE de `report.markdown`).
    """
    metrics = report.metrics
    fecha = report.fecha or date.today()
    titulo_doc = "Informe global de clase"
    pages: list[Any] = []

    # --- Página 1: Resumen ejecutivo ---
    page1 = _pdf_new_page()
    pages.append(page1)
    page1.text(_PDF_LEFT, 0.86, "Informe global de clase", fontsize=22, fontweight="bold", color="#1f2933", ha="left", va="top")
    page1.text(
        _PDF_LEFT, 0.815,
        f"{metrics.get('num_alumnos', 0)} alumnos analizados · {metrics.get('niveles_unicos', 0)} niveles con actividad registrada",
        fontsize=11.5, color="#4b5563", ha="left", va="top",
    )
    kpis = [
        ("Niveles superados\nMedia del grupo", _format_pct_es(metrics.get("pct_superados_medio"))),
        ("Superado al\nprimer intento", _format_pct_es(metrics.get("pct_a_la_primera_medio"))),
        (
            "Mediana de intentos\npor nivel",
            _format_es_decimal(metrics["intentos_por_nivel_mediana"])
            if _has_value(metrics.get("intentos_por_nivel_mediana"))
            else "no disponible",
        ),
        ("Niveles superados\ncon 3 estrellas", _format_pct_es(metrics.get("pct_3_estrellas"))),
    ]
    y = _pdf_kpi_row(page1, 0.775, kpis)
    y -= 0.02
    page1.text(_PDF_LEFT, y, "Hallazgos principales", fontsize=13, fontweight="bold", color="#1f2933", ha="left", va="top")
    y -= 0.035
    for hallazgo in _pdf_global_key_findings(report):
        for line in _pdf_wrap(f"• {hallazgo}", 100):
            page1.text(_PDF_LEFT, y, line, fontsize=10.3, color="#1f2933", ha="left", va="top")
            y -= 0.0215
        y -= 0.008

    y -= 0.03
    page1.text(_PDF_LEFT, y, "Contenido de este informe", fontsize=13, fontweight="bold", color="#1f2933", ha="left", va="top")
    y -= 0.035
    indice = [
        "Revisión docente: priorización orientativa y recomendaciones.",
        "Análisis por bloques: repetición de intentos y éxito por bloque.",
        "Resumen por alumno: % de niveles superados frente a la media del grupo.",
        "Categorías, niveles y patrones del proceso, con ejemplos representativos.",
    ]
    for entrada in indice:
        page1.text(_PDF_LEFT, y, f"• {entrada}", fontsize=10.3, color="#4b5563", ha="left", va="top")
        y -= 0.026
    page1_content_bottom = y - 0.02

    # --- Página 2: Revisión docente ---
    flow = _PdfFlow(titulo_doc, fecha)
    flow._start_page()
    flow.add_heading("Revisión docente")
    filas_prioridad = metrics.get("senal_apoyo_ponderada") or []
    if filas_prioridad:
        # Ya vienen ordenadas con "Priorizar revisión" primero
        # (`build_support_signal_dataset`, orden senal_apoyo descendente).
        tabla_prioridad = pd.DataFrame(
            [
                {
                    "Alumno": fila["student_id"],
                    "Prioridad": "Priorizar revisión" if fila.get("senal_apoyo") else "Sin prioridad destacada",
                    "Motivos principales": "; ".join(qualitative_support_reasons(fila)),
                }
                for fila in filas_prioridad
            ]
        )
        flow.add_paginated_table(
            tabla_prioridad, list(tabla_prioridad.columns),
            title="Priorización para la revisión docente",
            continuation_title="Priorización para la revisión docente — continuación",
            col_widths=[0.11, 0.24, 0.65],
        )
        flow.add_paragraph(_PRIORITY_TABLE_EXPLANATION, fontsize=9.3, color="#5b6572", width=110)
    else:
        flow.add_paragraph("No hay datos suficientes para calcular la señal de apoyo.", fontsize=10.3)

    flow.add_heading("Recomendaciones", fontsize=12.5, min_follow=0.07)
    recomendaciones = _extract_recommendations_from_markdown(report.markdown)
    if recomendaciones:
        for index, texto in enumerate(recomendaciones, start=1):
            flow.add_numbered_item(index, texto)
    else:
        flow.add_paragraph("No hay recomendaciones accionables con los datos disponibles.", fontsize=10.3)
    flow.add_paragraph(
        _pdf_origin_note(report.ai_attempted, report.llm_used, report.partial_fallback),
        fontsize=9.0, color="#5b6572", width=110,
    )
    pages.extend(flow.pages)

    # --- Análisis por bloques / Resumen por alumno / Niveles para revisar ---
    # Las tres secciones comparten un único `_PdfFlow` en lugar de una
    # página fija cada una: antes cada una llevaba una gráfica de barras
    # (con su propia página reservada) que duplicaba exactamente los datos
    # de la tabla inmediatamente debajo; al retirar esas gráficas (revisión
    # de tutores: la tabla ya muestra los valores exactos) ya no hace falta
    # reservar una página por sección, así que fluyen juntas y se compactan
    # solas evitando huecos grandes o páginas casi vacías.
    #
    # Barrido de usabilidad (sección 15): con una clase pequeña,
    # "Revisión docente" + "Recomendaciones" (`flow`) caben en una sola
    # página (la 2), y reutilizar el hueco libre de la página 1 sigue
    # siendo lo mejor (menos páginas en total: caso ya cubierto por
    # `test_global_report_reuses_leftover_space_on_page_one_instead_of_a_near_empty_last_page`,
    # sin tocar). Pero con más recomendaciones (clase real, varios
    # candidatos), `flow` puede ocupar dos o más páginas, y esa última
    # página de `flow` (p.ej. una recomendación suelta y la nota de origen)
    # se quedaba casi vacía porque esta sección saltaba igualmente hacia
    # atrás, a la página 1, en vez de continuar ahí. Se elige el hueco que
    # corresponda: si `flow` no salió de su primera página, se reutiliza el
    # de la página 1 (como antes); si `flow` ya ocupa varias páginas, se
    # continúa donde terminó (mismo mecanismo de "página adoptada", pero
    # encadenado en vez de saltar hacia atrás).
    flow2 = _PdfFlow(titulo_doc, fecha)
    if len(flow.pages) == 1:
        flow2._fig = page1
        flow2._y = page1_content_bottom
    else:
        flow2._fig = flow.pages[-1]
        flow2._y = flow._y

    resumen_bloque = report.resumen_bloque.copy()
    quality_by_block = report.quality_by_block if report.quality_by_block is not None else pd.DataFrame()
    combinada = resumen_bloque.merge(
        quality_by_block[["bloque", "pct_3_estrellas_bloque"]] if not quality_by_block.empty else pd.DataFrame(columns=["bloque", "pct_3_estrellas_bloque"]),
        on="bloque", how="left",
    ) if not resumen_bloque.empty else resumen_bloque
    flow2.add_table(
        combinada.sort_values("intentos_mediana", ascending=False) if not combinada.empty else combinada,
        ["bloque", "niveles", "intentos_mediana", "tasa_exito_pct", "pct_3_estrellas_bloque"],
        max_rows=len(combinada),
        title="Resumen por bloque",
        heading="Análisis por bloques",
    )

    resumen_alumno = report.resumen_alumno.copy()
    flow2.add_paginated_table(
        resumen_alumno.sort_values("pct_superados", ascending=False),
        ["student_id", "niveles_intentados", "niveles_superados", "pct_superados", "intentos_por_nivel"],
        title="Tabla resumen por alumno",
        continuation_title="Tabla resumen por alumno — continuación",
        heading="Resumen por alumno",
    )

    # --- Categorías y niveles para revisar / Patrones del proceso /
    # Progreso observado / Ejemplos representativos / Limitaciones (fase 7) ---
    # Reemplaza la antigua tabla "Niveles con mayor mediana de intentos"
    # (ranking puramente por número de intentos, ver
    # `render_global_categories_levels_section` para la justificación
    # completa): mismo `flow2`, mismo patrón de compactación automática, sin
    # tablas anchas (listas numeradas cortas, como en el informe individual).
    total_alumnos = report.metrics.get("num_alumnos", 0)

    flow2.add_heading("Categorías y niveles para revisar", fontsize=12.5, min_follow=0.04)
    categorias = metrics.get("categorias_para_revisar") or []
    niveles_revisar = metrics.get("niveles_para_revisar_evidencia") or []
    if not categorias and not niveles_revisar:
        flow2.add_paragraph(
            "No se han identificado categorías o niveles que destaquen con los criterios actuales.",
            fontsize=10.3,
        )
    else:
        indice_item = 1
        for categoria in categorias:
            texto = (
                f"[Categoría] {categoria['category_name']}: {categoria['num_students']} de {total_alumnos} "
                f"alumnos, {categoria['num_events']} eventos ({'; '.join(categoria['criteria_labels'][:2])})."
            )
            flow2.add_numbered_item(indice_item, texto)
            indice_item += 1
        for nivel in niveles_revisar:
            texto = (
                f"[Nivel] {nivel['level_id']} ({nivel['category_name']}): {nivel['num_students']} de "
                f"{total_alumnos} alumnos, {nivel['num_events']} eventos ({'; '.join(nivel['criteria_labels'][:2])})."
            )
            flow2.add_numbered_item(indice_item, texto)
            indice_item += 1

    flow2.add_heading("Patrones del proceso", fontsize=12.5, min_follow=0.05)
    patrones = metrics.get("patrones_grupales") or []
    if not patrones:
        flow2.add_paragraph(
            "No se han identificado patrones compartidos por varios alumnos con los datos disponibles.",
            fontsize=10.3,
        )
    else:
        for index, patron in enumerate(patrones, start=1):
            ejemplos_txt = ", ".join(patron["example_levels"]) if patron["example_levels"] else "sin ejemplos disponibles"
            texto = (
                f"{patron['label']}: {patron['num_students']} alumnos, {patron['num_levels']} niveles, "
                f"{patron['num_events']} eventos (ejemplos: {ejemplos_txt}). {patron['interpretation']}"
            )
            flow2.add_numbered_item(index, texto)

    flow2.add_heading("Progreso observado", fontsize=12.5, min_follow=0.04)
    progreso = metrics.get("progreso_grupal") or {}
    if not progreso.get("num_students_with_retries"):
        flow2.add_paragraph(
            "No se han registrado reintentos posteriores al éxito con los datos disponibles.",
            fontsize=10.3,
        )
    else:
        texto_progreso = (
            f"{_pluralize_es(progreso['num_students_with_retries'], 'alumno realizó', 'alumnos realizaron')} "
            f"reintentos posteriores al éxito ({_pluralize_es(progreso.get('num_retry_events', 0), 'evento registrado', 'eventos registrados')}; "
            "varios eventos pueden pertenecer al mismo alumno)."
        )
        if progreso.get("num_improvement_events"):
            texto_progreso += (
                f" En {_pluralize_es(progreso['num_improvement_events'], 'reintento exitoso', 'reintentos exitosos')} "
                f"se observó una mejora medible: {progreso.get('num_steps_reduced_events', 0)} con reducción de "
                f"pasos, {progreso.get('num_stars_increased_events', 0)} con aumento de estrellas y "
                f"{progreso.get('num_criterion_gained_events', 0)} con el criterio de pasos mínimos cumplido."
            )
        flow2.add_paragraph(texto_progreso, fontsize=10.3, width=105)

    flow2.add_heading("Ejemplos representativos", fontsize=12.5, min_follow=0.04)
    ejemplos = metrics.get("ejemplos_grupales") or []
    if not ejemplos:
        flow2.add_paragraph(
            "No hay ejemplos suficientes con los datos disponibles para ilustrar los patrones anteriores.",
            fontsize=10.3,
        )
    else:
        for index, ejemplo in enumerate(ejemplos, start=1):
            flow2.add_numbered_item(index, ejemplo.get("teacher_facing_text") or "")

    flow2.add_heading("Limitaciones", fontsize=12.5, min_follow=0.09)
    flow2.add_paragraph(
        f"Este análisis se basa en una muestra de {total_alumnos} alumnos. Algunas transiciones no tienen una "
        "solución comparable en uno de los dos intentos; en esos casos no se puede describir qué cambió. Las "
        "trazas permiten observar acciones y cambios, pero no conocer el razonamiento, la intención ni la "
        "ayuda externa recibida. Los patrones descritos son observaciones descriptivas de este grupo "
        "concreto, no una evaluación de la corrección pedagógica de las soluciones ni una generalización a "
        "otros grupos. Los objetivos pedagógicos citados están documentados principalmente a nivel de "
        "categoría, no de cada nivel individual.",
        fontsize=9.5, width=105,
    )

    flow2.add_paragraph(
        _pdf_method_privacy_note_global(report.metrics.get("num_alumnos", 0)), fontsize=8.6, color="#5b6572", width=115,
    )
    pages.extend(flow2.pages)

    return _pdf_finalize_pages(pages, titulo_doc, fecha)


def _pdf_method_privacy_note_global(num_alumnos: int) -> str:
    """Nota metodológica y de privacidad breve para el PDF global (sección 13):

    resultados de los alumnos cargados, carácter orientativo, identificadores
    pseudonimizados, datos sensibles, sin decisiones automáticas. Nunca
    menciona AHP, el umbral numérico, nombres de validadores, errores de
    infraestructura, URL ni modelo configurado.
    """
    return (
        f"Nota metodológica y de privacidad: estos resultados corresponden a los {num_alumnos} alumnos con "
        "datos cargados actualmente. La priorización es orientativa y no sustituye el criterio docente. Los "
        "identificadores son pseudonimizados de origen y los datos deben tratarse como información educativa "
        "potencialmente sensible. Ninguna decisión es automática: todas las recomendaciones requieren revisión "
        "docente."
    )


def _pdf_method_privacy_note_individual(student_id: str) -> str:
    """Variante individual de `_pdf_method_privacy_note_global` (sección 13):

    mismo contenido, referido al alumno de este informe dentro del conjunto
    de alumnos con datos cargados.
    """
    return (
        f"Nota metodológica y de privacidad: estos resultados corresponden al alumno {student_id}, dentro del "
        "conjunto de alumnos con datos cargados actualmente. Las recomendaciones son orientativas y no "
        "sustituyen el criterio docente. El identificador es pseudonimizado de origen y los datos deben "
        "tratarse como información educativa potencialmente sensible. Ninguna decisión es automática: todas "
        "las recomendaciones requieren revisión docente."
    )


def build_individual_report_pdf_pages(report: "IndividualReport") -> list[Any]:
    """Construye el informe individual en flujo continuo (fase 6): título y

    alumno, KPIs de resumen, niveles para revisar, evidencias del proceso,
    progreso observado, comparación con la clase, recomendaciones y
    limitaciones, con la misma identidad visual (cabecera/pie, KPIs,
    tablas) que el informe global. No incluye "Perfil de aprendizaje" ni
    ninguna etiqueta derivada de clustering (revisión de tutores): el
    clustering se sigue calculando internamente pero no condiciona el
    texto de este informe.

    "Niveles para revisar", "Evidencias del proceso" y "Progreso
    observado" usan las selecciones ya acotadas de
    `src/teacher_evidence_selection.py` (`metrics["niveles_para_revisar"]`/
    `["evidencias_del_proceso"]`/`["progreso_observado"]`), nunca el
    desglose completo de todos los niveles/evidencias del alumno.
    """
    metrics = report.metrics
    fecha = report.fecha or date.today()
    student_id = metrics.get("student_id", "")
    titulo_doc = f"Informe individual · {student_id}"

    flow = _PdfFlow(titulo_doc, fecha)
    flow._start_page()
    flow._fig.text(_PDF_LEFT, 0.86, f"Informe individual: {student_id}", fontsize=20, fontweight="bold", color="#1f2933", ha="left", va="top")
    flow._y = 0.81

    kpis = [
        ("Niveles intentados", str(metrics.get("niveles_intentados", 0))),
        ("% de niveles superados", _format_pct_es(metrics.get("pct_superados"))),
        (
            "Intentos por nivel",
            _format_es_decimal(metrics["intentos_por_nivel"])
            if _has_value(metrics.get("intentos_por_nivel"))
            else "no disponible",
        ),
        ("Niveles superados con 3 estrellas", _format_pct_es(metrics.get("pct_3_estrellas"))),
    ]
    flow._y = _pdf_kpi_row(flow._fig, flow._y, kpis) - 0.007

    flow.add_heading("Resumen del alumno")
    flow.add_paragraph(
        f"Sesiones detectadas: {metrics.get('sesiones_detectadas', 'no disponible')}.",
        fontsize=10.3, line_gap=0.018, gap_after=0.006,
    )

    flow.add_heading("Niveles para revisar", fontsize=12.5, min_follow=0.03)
    niveles_para_revisar = metrics.get("niveles_para_revisar") or []
    if niveles_para_revisar:
        for index, nivel in enumerate(niveles_para_revisar, start=1):
            titulo = nivel.get("level_title") or nivel.get("level_id", "")
            categoria = nivel.get("category_name") or "sin categoría"
            flow.add_numbered_item(index, f"{titulo} ({categoria}): {nivel.get('reason', '')}")
    else:
        flow.add_paragraph(
            "No se han identificado niveles que destaquen con los criterios actuales.",
            fontsize=10.3,
        )

    flow.add_heading("Evidencias del proceso", fontsize=12.5, min_follow=0.03)
    evidencias_del_proceso = metrics.get("evidencias_del_proceso") or []
    if evidencias_del_proceso:
        for index, evidencia in enumerate(evidencias_del_proceso, start=1):
            flow.add_numbered_item(index, evidencia.get("teacher_facing_text") or "")
    else:
        flow.add_paragraph(
            "No hay evidencias suficientes con los datos disponibles para este alumno.",
            fontsize=10.3,
        )

    flow.add_heading("Progreso observado", fontsize=12.5, min_follow=0.03)
    progreso_observado = metrics.get("progreso_observado") or []
    # Barrido de usabilidad (sección 5): un cambio de solución posterior al
    # éxito sin mejora medible (`post_success_solution_change`) no es
    # "progreso" verificado; se muestra en su propio apartado, igual que en
    # Streamlit y en el Markdown determinista (ver
    # `render_individual_progress_observed_section`).
    mejoras = [r for r in progreso_observado if r.get("evidence_type") == "post_success_retry_improvement"]
    cambios = [r for r in progreso_observado if r.get("evidence_type") != "post_success_retry_improvement"]
    if mejoras:
        for index, evidencia in enumerate(mejoras, start=1):
            flow.add_numbered_item(index, evidencia.get("teacher_facing_text") or "")
    else:
        flow.add_paragraph(
            "No se han registrado mejoras verificables adicionales con los datos disponibles.",
            fontsize=10.3,
        )
    if cambios:
        flow.add_heading("Cambios posteriores al éxito", fontsize=12.5, min_follow=0.03)
        for index, evidencia in enumerate(cambios, start=1):
            flow.add_numbered_item(index, evidencia.get("teacher_facing_text") or "")

    # "Evidencias relevantes" se omite como encabezado propio cuando la tabla
    # de comparación existe: su único contenido es esa tabla, cuyo título
    # ("Comparación descriptiva con la clase") ya la identifica, así que un
    # encabezado adicional encima solo añadía una jerarquía redundante sin
    # aportar nada independiente (revisión de tutores). Se conserva como
    # encabezado únicamente en la rama sin datos, donde sí introduce un
    # contenido propio (el aviso de que no hay suficientes datos).
    comparison_data = _individual_comparison_dataframe(metrics)
    if not comparison_data.empty:
        flow.add_table(
            comparison_data, list(comparison_data.columns), max_rows=len(comparison_data),
            title="Comparación descriptiva con la clase",
        )
    else:
        flow.add_heading("Evidencias relevantes", fontsize=12.5)
        flow.add_paragraph("No hay suficientes datos para comparar con la clase.", fontsize=10.3)

    flow.add_heading("Recomendaciones", fontsize=12.5, min_follow=0.07)
    recomendaciones = _extract_recommendations_from_markdown(report.markdown)
    if recomendaciones:
        for index, texto in enumerate(recomendaciones, start=1):
            flow.add_numbered_item(index, texto)
    else:
        flow.add_paragraph("No hay recomendaciones accionables con los datos disponibles.", fontsize=10.3)
    flow.add_paragraph(
        _pdf_origin_note(report.ai_attempted, report.llm_used, report.partial_fallback),
        fontsize=9.0, color="#5b6572", width=110, gap_after=0.006,
    )

    # min_follow=0.075: el párrafo fijo que sigue ocupa ~3 líneas a este ancho
    # (0.0205 de line_gap por línea + 0.010 de gap_after); con un min_follow
    # menor, el encabezado podía "caber" al final de una página sin que su
    # propio párrafo cupiera detrás, quedando huérfano (auditoría visual con
    # datos reales: detectado en 2 de 4 alumnos de ejemplo).
    flow.add_heading("Limitaciones", fontsize=12.5, min_follow=0.075)
    flow.add_paragraph(
        "Las trazas registradas permiten observar acciones y cambios en la solución del alumno "
        "(qué cambió, cuándo y en qué nivel), pero no permiten por sí solas conocer la intención, "
        "el razonamiento o la ayuda externa recibida durante el proceso.",
        fontsize=9.5, width=105,
    )

    flow.add_paragraph(
        _pdf_method_privacy_note_individual(student_id), fontsize=8.0, color="#5b6572", width=115,
        line_gap=0.015, gap_after=0.0,
    )

    return flow.finish()


def global_report_to_pdf_bytes(report: GlobalReport, title: str = "Informe global de clase") -> bytes:
    buffer = BytesIO()
    with PdfPages(buffer) as pdf:
        for page in build_global_report_pdf_pages(report):
            pdf.savefig(page)
            plt.close(page)
    return buffer.getvalue()


def individual_report_to_pdf_bytes(
    report: IndividualReport,
    title: str | None = None,
) -> bytes:
    buffer = BytesIO()
    with PdfPages(buffer) as pdf:
        for page in build_individual_report_pdf_pages(report):
            pdf.savefig(page)
            plt.close(page)
    return buffer.getvalue()


def _markdown_to_pdf_pages(markdown: str, title: str) -> list[list[tuple[str, str]]]:
    """Reparte las líneas ya formateadas en páginas por altura acumulada.

    Revisión manual (sección 16): evita dejar un encabezado ("## ..."/"### ...")
    como única línea al final de una página, con el resto de su sección
    empezando recién en la siguiente (un salto de página incómodo, en medio
    de la sección): si el encabezado y la línea que lo sigue no caben juntos
    en el espacio restante, los dos pasan a la página nueva.
    """
    lines = _markdown_to_pdf_lines(markdown, title)
    pages: list[list[tuple[str, str]]] = [[]]
    used = 0.0

    for index, (kind, text) in enumerate(lines):
        cost = _pdf_line_step(kind)
        required = cost
        if kind in ("h2", "h3") and index + 1 < len(lines):
            required += _pdf_line_step(lines[index + 1][0])
        if pages[-1] and used + required > 0.84:
            pages.append([])
            used = 0.0
        pages[-1].append((kind, text))
        used += cost

    return pages


def _pdf_text_style(kind: str) -> dict[str, Any]:
    if kind == "h1":
        return {"fontsize": 18, "fontweight": "bold", "color": "#1f2933"}
    if kind == "h2":
        return {"fontsize": 13, "fontweight": "bold", "color": "#234"}
    if kind == "h3":
        return {"fontsize": 11.5, "fontweight": "bold", "color": "#1f2933"}
    return {"fontsize": 10.5, "color": "#1f2933"}


def _pdf_line_step(kind: str) -> float:
    if kind == "h1":
        return 0.045
    if kind == "h2":
        return 0.034
    if kind == "h3":
        return 0.029
    return 0.024


def _figures_on_pdf_pages(figures: list[Any], plt: Any) -> list[Any]:
    """Empaqueta figuras/tablas de 2 en 2 por página.

    Revisión manual (sección 16): con un número impar de figuras, la última
    página solo llevaba UNA figura en el hueco superior y dejaba la mitad
    inferior completamente en blanco. Cuando a una página solo le toca una
    figura, se le da un hueco casi a página completa en vez del hueco medio
    pensado para dos.
    """
    pages = []
    slots_pair = [
        [0.08, 0.54, 0.84, 0.38],
        [0.08, 0.08, 0.84, 0.38],
    ]
    slot_single = [[0.08, 0.08, 0.84, 0.84]]

    for index in range(0, len(figures), 2):
        chunk = figures[index : index + 2]
        page = plt.figure(figsize=(8.27, 11.69))
        slots = slot_single if len(chunk) == 1 else slots_pair
        for figure, slot in zip(chunk, slots):
            image = _figure_to_image(figure, plt)
            ax = page.add_axes(slot)
            ax.imshow(image)
            ax.axis("off")
        pages.append(page)

    return pages


def _figure_to_image(figure: Any, plt: Any) -> Any:
    image_buffer = BytesIO()
    figure.savefig(image_buffer, format="png", dpi=180, bbox_inches="tight")
    plt.close(figure)
    image_buffer.seek(0)
    return plt.imread(image_buffer)


def _markdown_to_pdf_lines(markdown: str, title: str) -> list[tuple[str, str]]:
    result: list[tuple[str, str]] = []
    for raw_line in markdown.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("# "):
            result.extend(_wrap_pdf_text(_clean_markdown_inline(line[2:]), "h1", width=58))
        elif line.startswith("## "):
            result.extend(_wrap_pdf_text(_clean_markdown_inline(line[3:]), "h2", width=66))
        elif line.startswith("### "):
            result.extend(_wrap_pdf_text(_clean_markdown_inline(line[4:]), "h3", width=72))
        elif re.fullmatch(r"\*\*[^*]+:\*\*", line):
            result.extend(_wrap_pdf_text(_clean_markdown_inline(line), "h2", width=66))
        elif re.fullmatch(r"\*\*[^*]+\*\*", line):
            result.extend(_wrap_pdf_text(_clean_markdown_inline(line), "h2", width=66))
        elif line.startswith("- ") or line.startswith("* "):
            result.extend(_wrap_pdf_text("- " + _clean_markdown_inline(line[2:]), "p", width=92))
        elif _is_markdown_table_row(line):
            if _is_markdown_table_separator_row(line):
                continue
            cells = [_clean_markdown_inline(cell) for cell in _markdown_table_cells(line)]
            result.extend(_wrap_pdf_text("  |  ".join(cells), "p", width=92))
        else:
            result.extend(_wrap_pdf_text(_clean_markdown_inline(line), "p", width=92))

    if not result:
        result.append(("h1", title))
    return result


def _wrap_pdf_text(text: str, kind: str, width: int) -> list[tuple[str, str]]:
    return [(kind, line) for line in textwrap.wrap(text, width=width)]


def _clean_markdown_inline(text: str) -> str:
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    return text


def assign_block(level_name: Any) -> str:
    if not isinstance(level_name, str):
        return "Otro"
    if level_name.startswith("tutorials"):
        return "Introducción"
    if level_name.startswith("variables"):
        return "Variables"
    if level_name.startswith("types"):
        return "Tipos de datos"
    if level_name.startswith("basic_operators"):
        return "Operadores"
    if level_name.startswith("loops"):
        return "Bucles"
    if level_name.startswith("conditionals"):
        return "Condicionales"
    if level_name.startswith("procedures"):
        return "Funciones"
    return "Otro"


def _dig(value: Any, *keys: str) -> Any:
    current = value
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _extensions(value: Any) -> dict[str, Any]:
    if isinstance(value, dict) and isinstance(value.get("extensions"), dict):
        return value["extensions"]
    return {}


def _bullet_rows(rows: list[dict[str, Any]], formatter) -> str:
    if not rows:
        return "- no disponible"
    return "\n".join(f"- {formatter(row)}" for row in rows)


def _format_optional(value: Any) -> str:
    if value is None or pd.isna(value):
        return "no disponible"
    return str(value)
