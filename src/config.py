"""Configuracion centralizada del proyecto (fase P1.3).

Unico punto de verdad para los parametros que antes estaban repartidos (con
valores potencialmente distintos) entre `app.py`, los scripts de
`scripts/` y el notebook: semilla, repeticiones de bootstrap/permutacion/
Monte Carlo, rango de umbrales, parametros del clustering, modelo de Ollama
y rutas de entrada/salida.

Los valores por defecto (`DEFAULT_CONFIG`) son los que ya se usaban de forma
dispersa en las fases P0-P1.2 y producen los resultados "oficiales" ya
documentados en `outputs/`: cambiarlos aqui cambiaria esos resultados, asi
que no se tocan sin motivo. `FAST_CONFIG` reduce las repeticiones para
comprobaciones rapidas (no para resultados citables).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class PipelineConfig:
    """Parametros reutilizados por `run_pipeline.py`, los scripts de
    `scripts/`, `app.py` y el notebook. Es intencionadamente un dataclass
    plano (sin capas de configuracion adicionales): con el tamano de este
    proyecto, un YAML o un framework de configuracion aportarian mas
    complejidad que claridad.
    """

    # Datos y salida
    input_path: Path = REPO_ROOT / "data" / "raw" / "traces.json"
    output_dir: Path = REPO_ROOT / "outputs"

    # Semilla global (modelos, clustering, bootstrap, permutaciones, Monte Carlo)
    seed: int = 42

    # Modelo de sesion (LOSO + baselines): src/xapi_report.py::build_session_prediction_model
    n_bootstrap: int = 2000
    n_permutations: int = 500

    # Sensibilidad de pesos de la señal de apoyo: src/sensitivity.py
    n_monte_carlo: int = 2000
    mc_concentration: float = 50.0
    weight_deltas: tuple[float, ...] = (-0.20, -0.10, 0.10, 0.20)

    # Sensibilidad del umbral de activacion de la señal de apoyo
    threshold_low: float = 0.30
    threshold_high: float = 0.70
    threshold_grid_step: float = 0.02

    # Robustez del clustering: src/sensitivity.py::run_clustering_robustness_analysis
    n_clustering_perturbations: int = 200
    n_clustering_seeds: int = 30
    clustering_noise_sd: float = 0.10

    # Ollama / generacion de texto con LLM local.
    # El nombre de modelo es la etiqueta que Ollama usa para enrutar la
    # peticion (debe coincidir con una etiqueta realmente instalada
    # localmente); la identificacion inequivoca del modelo es su digest, que
    # NO se fija aqui como constante porque cambia si el usuario actualiza el
    # modelo instalado, y se captura en tiempo de ejecucion (ver
    # src/environment.py::get_ollama_environment_info) y se guarda en
    # outputs/environment_info.json y en el manifiesto de cada ejecucion.
    ollama_model: str = "llama3:latest"
    ollama_base_url: str = "http://localhost:11434"
    ollama_temperature: float = 0.0
    ollama_num_predict: int = 550
    # Semilla para la generacion, si el backend del modelo la admite (no
    # todos los backends de Ollama la soportan; ver generate_with_ollama).
    # temperature=0.0 + seed fija reduce la variabilidad pero NO garantiza
    # determinismo exacto entre ejecuciones o maquinas distintas (ver README).
    ollama_seed: int | None = 42
    ollama_timeout: tuple[int, int] = (10, 600)

    def with_overrides(self, **kwargs) -> "PipelineConfig":
        """Copia esta configuracion sustituyendo solo los campos indicados."""
        return replace(self, **kwargs)


DEFAULT_CONFIG = PipelineConfig()

# Configuracion reducida para comprobaciones rapidas (python run_pipeline.py
# --fast, o tests manuales): NO reproduce las cifras "oficiales" de
# outputs/, solo sirve para verificar que el pipeline se ejecuta sin errores
# en segundos en lugar de minutos.
FAST_CONFIG = PipelineConfig(
    n_bootstrap=100,
    n_permutations=50,
    n_monte_carlo=100,
    n_clustering_perturbations=15,
    n_clustering_seeds=5,
)
