"""Genera las figuras pendientes de la memoria del TFM en outputs/figuras_memoria/.

Script de uso puntual (no forma parte del pipeline de generación de
informes ni se importa desde otro módulo): reutiliza EXACTAMENTE los datos
y el procesamiento ya existentes en el proyecto (mismas variables, misma
estandarización, mismos parámetros de KMeans/árbol) para producir
visualizaciones, sin recalcular resultados ni introducir valores nuevos.

Fuentes de cada figura:
- figura_4_1: `report.resumen_bloque` (GlobalReport, misma función
  `build_block_summary` que usa la app y el informe global).
- figura_5_1: esquema metodológico de `_collapse_consecutive` +
  extracción de transiciones (src/xapi_report.py), con el ejemplo dado.
- figura_5_2: `outputs/navegacion_transiciones.csv` (columna `tipo`, ya
  generado por `build_non_consecutive_transition_audit`/pipeline).
- figura_6_1: `material_memoria_adicional/arbol_sustituto_detalle.json`
  (árbol sustituto ya entrenado y evaluado, `build_support_prediction_model`).
- figura_7_1: `report.resumen_alumno` (mismas 3 variables y
  `StandardScaler` que `build_student_clustering`) + PCA(2) solo para
  visualizar en 2D, coloreado con el cluster de
  `material_memoria_adicional/clustering_base_asignaciones.csv`.
- figura_8_1: `material_memoria_adicional/senal_apoyo_completa.csv`
  (`senal_apoyo_score` real por alumno), aplicando la misma regla
  `score >= umbral` ya usada en `build_support_signal_dataset`.
- figura_8_2: `outputs/clustering_coasignacion.csv` (matriz ya calculada).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "outputs" / "figuras_memoria"
MATERIAL_DIR = REPO_ROOT / "material_memoria_adicional"
OUTPUTS_DIR = REPO_ROOT / "outputs"

plt.rcParams.update({
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
    "font.size": 11,
})

DPI = 200


def _save(fig, name: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Generado: {path}")
    return path


# ---------------------------------------------------------------------------
# figura_4_1: mediana de intentos y tasa de éxito por bloque
# ---------------------------------------------------------------------------

def figura_4_1(resumen_bloque: pd.DataFrame) -> None:
    data = resumen_bloque.sort_values("intentos_mediana", ascending=False).reset_index(drop=True)

    fig, ax1 = plt.subplots(figsize=(9, 5))
    x = np.arange(len(data))
    width = 0.4

    bars1 = ax1.bar(x - width / 2, data["intentos_mediana"], width, color="#a65f3f", label="Mediana de intentos")
    ax1.set_ylabel("Mediana de intentos", color="#a65f3f")
    ax1.set_ylim(0, max(data["intentos_mediana"]) * 1.4 + 0.5)
    ax1.tick_params(axis="y", labelcolor="#a65f3f")
    ax1.set_xticks(x)
    ax1.set_xticklabels(data["bloque"], rotation=25, ha="right")

    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + width / 2, data["tasa_exito_pct"], width, color="#2f6f73", label="Tasa de éxito (%)")
    ax2.set_ylabel("Tasa de éxito (%)", color="#2f6f73")
    ax2.set_ylim(0, 110)
    ax2.tick_params(axis="y", labelcolor="#2f6f73")

    for bar in bars1:
        h = bar.get_height()
        ax1.annotate(f"{h:.2f}".replace(".", ","), (bar.get_x() + bar.get_width() / 2, h),
                     textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8.5, color="#7a4630")
    for bar in bars2:
        h = bar.get_height()
        ax2.annotate(f"{h:.2f}".replace(".", ",") + " %", (bar.get_x() + bar.get_width() / 2, h),
                     textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8.5, color="#245356")

    ax1.set_title("Indicadores por bloque: mediana de intentos y tasa de éxito")
    lines = [mpatches.Patch(color="#a65f3f", label="Mediana de intentos"),
             mpatches.Patch(color="#2f6f73", label="Tasa de éxito (%)")]
    ax1.legend(handles=lines, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
    ax1.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    _save(fig, "figura_4_1_indicadores_bloque.png")


# ---------------------------------------------------------------------------
# figura_5_1: esquema de colapso de reintentos consecutivos y extracción de
# transiciones (metodología de `_collapse_consecutive`, src/xapi_report.py)
# ---------------------------------------------------------------------------

def figura_5_1() -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)

    def draw_sequence(y_label, y_box, items, title, box_face, box_edge, text_color, box_w=0.62, box_h=0.75, gap=0.85):
        ax.text(0.2, y_label, title, fontsize=11, fontweight="bold", color="#1f2933", ha="left", va="bottom")
        x = 0.5
        for item in items:
            ax.add_patch(mpatches.FancyBboxPatch(
                (x, y_box), box_w, box_h, boxstyle="round,pad=0.06",
                linewidth=1.2, edgecolor=box_edge, facecolor=box_face,
            ))
            ax.text(x + box_w / 2, y_box + box_h / 2, item, ha="center", va="center",
                    fontsize=13, fontweight="bold", color=text_color)
            x += gap

    secuencia_cruda = ["A", "A", "B", "C", "B"]
    secuencia_colapsada = ["A", "B", "C", "B"]
    transiciones = ["A→B", "B→C", "C→B"]

    # 1. Secuencia cruda: etiqueta y=9.4, caja y=8.3-9.05
    draw_sequence(9.4, 8.3, secuencia_cruda, "1. Secuencia de intentos observada (por sesión)",
                  "#eef2f6", "#4b5563", "#234", gap=1.05)

    # Flecha + explicación entre bloque 1 y 2
    ax.annotate("", xy=(0.85, 7.15), xytext=(0.85, 8.2), arrowprops=dict(arrowstyle="->", color="#4b5563", lw=1.6))
    ax.text(1.25, 7.65, "colapsar reintentos consecutivos del mismo nivel\n(_collapse_consecutive)",
            fontsize=9.3, color="#4b5563", va="center")

    # 2. Secuencia colapsada: etiqueta y=6.55, caja y=5.45-6.2
    draw_sequence(6.55, 5.45, secuencia_colapsada, "2. Secuencia colapsada",
                  "#eef2f6", "#4b5563", "#234", gap=1.05)

    # Flecha + explicación entre bloque 2 y 3
    ax.annotate("", xy=(0.85, 4.3), xytext=(0.85, 5.35), arrowprops=dict(arrowstyle="->", color="#4b5563", lw=1.6))
    ax.text(1.25, 4.8, "extraer una transición por cada par consecutivo",
            fontsize=9.3, color="#4b5563", va="center")

    # 3. Transiciones: etiqueta y=3.7, caja y=2.5-3.35
    draw_sequence(3.7, 2.5, transiciones, "3. Transiciones registradas",
                  "#dfeceb", "#2f6f73", "#1f4a4c", box_w=1.05, box_h=0.85, gap=1.5)

    ax.set_title(
        "De la secuencia de intentos a las transiciones registradas (ejemplo ilustrativo)",
        fontsize=13, loc="left", pad=14,
    )
    fig.tight_layout()
    _save(fig, "figura_5_1_secuencia_transiciones.png")


# ---------------------------------------------------------------------------
# figura_5_2: distribución de tipos de transición
# ---------------------------------------------------------------------------

def figura_5_2(transiciones: pd.DataFrame) -> None:
    conteo = transiciones["tipo"].value_counts()
    etiquetas = {
        "progresion_normal": "Avances\nconsecutivos",
        "salto_adelante": "Transiciones posteriores\nno consecutivas",
        "retroceso": "Vueltas a\nniveles anteriores",
    }
    orden = ["progresion_normal", "salto_adelante", "retroceso"]
    valores = [int(conteo.get(t, 0)) for t in orden]
    colores = ["#2f6f73", "#a5b567", "#a65f3f"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar([etiquetas[t] for t in orden], valores, color=colores)
    for bar, v in zip(bars, valores):
        ax.annotate(str(v), (bar.get_x() + bar.get_width() / 2, v), textcoords="offset points",
                    xytext=(0, 4), ha="center", fontsize=12, fontweight="bold")
    ax.set_ylabel("Número de transiciones")
    ax.set_title("Distribución de las transiciones entre niveles por tipo")
    ax.set_ylim(0, max(valores) * 1.18)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    _save(fig, "figura_5_2_tipos_transicion.png")


# ---------------------------------------------------------------------------
# figura_6_1: árbol sustituto (ya calculado) para la señal de apoyo
# ---------------------------------------------------------------------------

def figura_6_1(arbol_detalle: dict) -> None:
    n_pos = arbol_detalle["fidelidad_entrenamiento"]["arbol de decision"]["n_positivos"]
    n_neg = arbol_detalle["fidelidad_entrenamiento"]["arbol de decision"]["n_negativos"]
    n_total = n_pos + n_neg
    # La condición real (variable Y umbral) se toma tal cual de
    # `reglas_export_text` (salida de sklearn.tree.export_text), no de
    # `variables_usadas` (que solo lista las 4 variables candidatas en el
    # orden en que se le pasaron al árbol, no la que realmente usó el
    # split): así no se puede desincronizar variable y umbral.
    texto_reglas = arbol_detalle["reglas_export_text"]
    primera_linea = texto_reglas.strip().splitlines()[0]
    condicion = primera_linea.split("---", 1)[1].strip()  # "pct_superados_a_la_primera <= 67.13"
    variable, umbral = condicion.split("<=")
    variable = variable.strip()
    umbral_es = umbral.strip().replace(".", ",")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)

    # Nodo raíz
    ax.add_patch(mpatches.FancyBboxPatch(
        (1.1, 4.5), 7.8, 1.1, boxstyle="round,pad=0.08",
        linewidth=1.3, edgecolor="#1f2933", facecolor="#eef2f6",
    ))
    ax.text(5, 5.25, f"{variable} ≤ {umbral_es}", ha="center", va="center", fontsize=11.5, fontweight="bold")
    ax.text(5, 4.78, f"n = {n_total} alumnos", ha="center", va="center", fontsize=9.5, color="#4b5563")

    # Ramas
    ax.annotate("", xy=(2.3, 3.1), xytext=(3.8, 4.5), arrowprops=dict(arrowstyle="->", color="#1f2933", lw=1.3))
    ax.text(2.55, 3.85, "Sí", fontsize=10, fontweight="bold", color="#1f2933")
    ax.annotate("", xy=(7.7, 3.1), xytext=(6.2, 4.5), arrowprops=dict(arrowstyle="->", color="#1f2933", lw=1.3))
    ax.text(7.15, 3.85, "No", fontsize=10, fontweight="bold", color="#1f2933")

    # Hoja izquierda: clase 1 (con señal)
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.6, 2.0), 3.4, 1.1, boxstyle="round,pad=0.08",
        linewidth=1.3, edgecolor="#2f6f73", facecolor="#dfeceb",
    ))
    ax.text(2.3, 2.75, "Hoja: con señal de apoyo", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1f4a4c")
    ax.text(2.3, 2.28, f"clase = 1 · n = {n_pos}", ha="center", va="center", fontsize=9.5, color="#1f4a4c")

    # Hoja derecha: clase 0 (sin señal)
    ax.add_patch(mpatches.FancyBboxPatch(
        (6.0, 2.0), 3.4, 1.1, boxstyle="round,pad=0.08",
        linewidth=1.3, edgecolor="#a65f3f", facecolor="#f3e6de",
    ))
    ax.text(7.7, 2.75, "Hoja: sin señal de apoyo", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#7a4630")
    ax.text(7.7, 2.28, f"clase = 0 · n = {n_neg}", ha="center", va="center", fontsize=9.5, color="#7a4630")

    fidelidad = arbol_detalle["fidelidad_cruzada"]["arbol de decision"]["accuracy"]
    ax.text(
        5, 0.9,
        f"Árbol sustituto (destilación de la regla determinista senal_apoyo, no modelo predictivo) · "
        f"profundidad = {arbol_detalle['profundidad_alcanzada']} · hojas = {arbol_detalle['numero_hojas']} · "
        f"fidelidad cruzada = {str(round(fidelidad, 3)).replace('.', ',')}",
        ha="center", va="center", fontsize=8.7, color="#5b6572", wrap=True,
    )
    ax.set_title("Árbol sustituto de la señal de apoyo (destilación)", fontsize=13, loc="left")
    fig.tight_layout()
    _save(fig, "figura_6_1_arbol_sustituto.png")


# ---------------------------------------------------------------------------
# figura_7_1: PCA de los alumnos, coloreado por el cluster base
# ---------------------------------------------------------------------------

def figura_7_1(resumen_alumno: pd.DataFrame, asignaciones_base: pd.DataFrame) -> None:
    variables = ["pct_superados", "pct_superados_a_la_primera", "intentos_por_nivel"]
    data = resumen_alumno[["student_id", *variables]].dropna().copy()
    data = data.merge(asignaciones_base[["student_id", "cluster"]], on="student_id", how="left")

    X = data[variables].astype(float)
    X_scaled = StandardScaler().fit_transform(X)

    # Verificación de consistencia (no se usa para decidir nada, solo para
    # no dibujar un cluster distinto del ya calculado si algo no cuadrase):
    modelo = KMeans(n_clusters=2, random_state=42, n_init=20)
    etiquetas_recalculadas = modelo.fit_predict(X_scaled)
    coincide = (etiquetas_recalculadas == data["cluster"].to_numpy()).all() or (
        etiquetas_recalculadas == (1 - data["cluster"].to_numpy())
    ).all()
    if not coincide:
        raise RuntimeError(
            "El cluster recalculado con los mismos parámetros no coincide con "
            "clustering_base_asignaciones.csv: revisar el origen de los datos antes de graficar."
        )

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    var_explicada = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(7.5, 6))
    colores = {0: "#2f6f73", 1: "#a65f3f"}
    for cluster_id in sorted(data["cluster"].unique()):
        mask = data["cluster"] == cluster_id
        ax.scatter(
            coords[mask, 0], coords[mask, 1], s=140, color=colores.get(int(cluster_id), "#888"),
            edgecolor="white", linewidth=1.2, label=f"Clúster {int(cluster_id)}", zorder=3,
        )
    for i, student_id in enumerate(data["student_id"]):
        ax.annotate(
            student_id, (coords[i, 0], coords[i, 1]), textcoords="offset points",
            xytext=(8, 6), fontsize=10, color="#1f2933",
        )
    ax.axhline(0, color="#d9dee7", linewidth=0.8, zorder=1)
    ax.axvline(0, color="#d9dee7", linewidth=0.8, zorder=1)
    ax.set_xlabel(f"Componente 1 ({var_explicada[0]:.1f}".replace(".", ",") + " % de varianza explicada)")
    ax.set_ylabel(f"Componente 2 ({var_explicada[1]:.1f}".replace(".", ",") + " % de varianza explicada)")
    ax.set_title("Proyección PCA de los alumnos, coloreada por el clúster base (k=2)")
    ax.legend(loc="best")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    _save(fig, "figura_7_1_pca_alumnos.png")


# ---------------------------------------------------------------------------
# figura_8_1: clasificación de los alumnos al variar el umbral
# ---------------------------------------------------------------------------

def figura_8_1(senal_apoyo: pd.DataFrame) -> None:
    umbrales = np.round(np.arange(0.30, 0.70 + 1e-9, 0.02), 2)
    data = senal_apoyo[["student_id", "senal_apoyo_score"]].copy()
    # Orden descendente de score para que la lectura de arriba a abajo sea
    # "más señal de apoyo primero", igual que en el resto de tablas del informe.
    data = data.sort_values("senal_apoyo_score", ascending=False).reset_index(drop=True)

    clasificacion = np.array([
        [1 if score >= umbral else 0 for umbral in umbrales]
        for score in data["senal_apoyo_score"]
    ])

    fig, ax = plt.subplots(figsize=(9, 5))
    cmap = matplotlib.colors.ListedColormap(["#eef2f6", "#2f6f73"])
    ax.imshow(clasificacion, aspect="auto", cmap=cmap, vmin=0, vmax=1)

    ax.set_yticks(range(len(data)))
    ax.set_yticklabels([f"{sid} (score {str(s).replace('.', ',')})" for sid, s in zip(data["student_id"], data["senal_apoyo_score"])])
    xticks_idx = list(range(0, len(umbrales), 2))
    ax.set_xticks(xticks_idx)
    ax.set_xticklabels([str(round(umbrales[i], 2)).replace(".", ",") for i in xticks_idx], rotation=0)
    ax.set_xlabel("Umbral de senal_apoyo_score")
    ax.set_title("Clasificación de los alumnos con señal de apoyo al variar el umbral (0,30–0,70)", pad=42)

    idx_050 = int(np.argmin(np.abs(umbrales - 0.50)))
    ax.axvline(idx_050, color="#a65f3f", linewidth=2.2)
    # Coordenada x en datos, y en fracción de los ejes: así el rótulo queda
    # siempre justo encima del área del mapa, sin solaparse con el título
    # (que vive fuera del sistema de coordenadas de datos) ni con las filas.
    ax.text(
        idx_050, 1.02, "Umbral operativo\n0,50", color="#a65f3f", ha="center", va="bottom",
        fontsize=9.5, fontweight="bold", transform=ax.get_xaxis_transform(),
    )

    con_senal = mpatches.Patch(color="#2f6f73", label="Con señal de apoyo")
    sin_senal = mpatches.Patch(color="#eef2f6", label="Sin señal de apoyo", ec="#4b5563")
    ax.legend(handles=[con_senal, sin_senal], loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, "figura_8_1_sensibilidad_umbral.png")


# ---------------------------------------------------------------------------
# figura_8_2: matriz de coasignación (heatmap)
# ---------------------------------------------------------------------------

def figura_8_2(coasignacion: pd.DataFrame) -> None:
    matriz = coasignacion.set_index(coasignacion.columns[0])
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(matriz.values, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(matriz.columns)))
    ax.set_xticklabels(matriz.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(matriz.index)))
    ax.set_yticklabels(matriz.index)
    for i in range(len(matriz.index)):
        for j in range(len(matriz.columns)):
            valor = matriz.values[i, j]
            color = "white" if valor < 0.5 else "black"
            ax.text(j, i, f"{valor:.2f}".replace(".", ","), ha="center", va="center", fontsize=8, color=color)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Frecuencia de coasignación")
    ax.set_title("Matriz de coasignación entre alumnos (perturbaciones del clustering)", fontsize=12.5, pad=14)
    fig.tight_layout()
    _save(fig, "figura_8_2_matriz_coasignacion.png")


def main() -> None:
    import sys
    sys.path.insert(0, str(REPO_ROOT))
    import app

    df_raw = app.load_xapi_jsonl(app.DATA_PATH)
    report = app.create_global_report(df_raw, model="fake-model", use_ai_text=False, generate_pdf=False)

    figura_4_1(report.resumen_bloque)

    figura_5_1()

    transiciones = pd.read_csv(OUTPUTS_DIR / "navegacion_transiciones.csv")
    figura_5_2(transiciones)

    with open(MATERIAL_DIR / "arbol_sustituto_detalle.json", encoding="utf-8") as f:
        arbol_detalle = json.load(f)
    figura_6_1(arbol_detalle)

    asignaciones_base = pd.read_csv(MATERIAL_DIR / "clustering_base_asignaciones.csv")
    figura_7_1(report.resumen_alumno, asignaciones_base)

    senal_apoyo = pd.read_csv(MATERIAL_DIR / "senal_apoyo_completa.csv")
    figura_8_1(senal_apoyo)

    coasignacion = pd.read_csv(OUTPUTS_DIR / "clustering_coasignacion.csv")
    figura_8_2(coasignacion)


if __name__ == "__main__":
    main()
