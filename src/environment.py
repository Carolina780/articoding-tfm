"""Informacion del entorno de ejecucion y utilidades de trazabilidad (P1.3).

Reune lo necesario para documentar en que entorno se produjo una ejecucion
del pipeline (versiones de Python/SO/paquetes, version de Ollama y digest
del modelo instalado si esta disponible) y para calcular identificadores
estables (hashes) de archivos de entrada y de artefactos numericos, sin
exponer su contenido.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import requests

#: Paquetes de ejecucion cuya version se documenta en el informe de entorno.
#: (No es la lista completa de requirements.txt: solo los que afectan
#: directamente a los resultados numericos o a la app.)
TRACKED_PACKAGES = [
    "pandas",
    "numpy",
    "scikit-learn",
    "scipy",
    "matplotlib",
    "streamlit",
    "requests",
]


def get_package_versions(packages: list[str] = TRACKED_PACKAGES) -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "no instalado"
    return versions


def get_python_environment_info() -> dict[str, Any]:
    """Version de Python, sistema operativo y versiones de los paquetes
    principales que afectan a los resultados numericos del pipeline.
    """
    return {
        "python_version": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "sistema_operativo": platform.platform(),
        "arquitectura": platform.machine(),
        "paquetes": get_package_versions(),
    }


def get_ollama_environment_info(
    base_url: str = "http://localhost:11434",
    model: str = "llama3:latest",
    timeout: float = 3.0,
) -> dict[str, Any]:
    """Informacion de Ollama obtenida "best effort": si el servicio local no
    esta disponible, se devuelve con `disponible=False` en vez de fallar. El
    pipeline determinista NUNCA debe depender de que esta funcion tenga
    exito.

    El nombre de modelo (p.ej. "llama3:latest") es solo la etiqueta que usa
    Ollama para enrutar la peticion; la identificacion inequivoca real del
    modelo es su `digest`, que se captura aqui en el momento de la ejecucion
    porque puede cambiar si el usuario actualiza el modelo instalado.
    """
    info: dict[str, Any] = {
        "disponible": False,
        "version": None,
        "modelo_configurado": model,
        "modelo_encontrado": False,
        "digest": None,
        "parametros_modelo": None,
        "modificado": None,
    }
    try:
        version_response = requests.get(f"{base_url}/api/version", timeout=timeout)
        version_response.raise_for_status()
        info["version"] = version_response.json().get("version")
        info["disponible"] = True
    except requests.exceptions.RequestException:
        return info

    try:
        tags_response = requests.get(f"{base_url}/api/tags", timeout=timeout)
        tags_response.raise_for_status()
        for entry in tags_response.json().get("models", []):
            if entry.get("model") == model or entry.get("name") == model:
                info["modelo_encontrado"] = True
                info["digest"] = entry.get("digest")
                info["modificado"] = entry.get("modified_at")
                details = entry.get("details") or {}
                info["parametros_modelo"] = {
                    "family": details.get("family"),
                    "parameter_size": details.get("parameter_size"),
                    "quantization_level": details.get("quantization_level"),
                }
                break
    except requests.exceptions.RequestException:
        pass

    return info


def hash_file(path: Path, algorithm: str = "sha256", chunk_size: int = 1 << 20) -> str:
    """Hash de un archivo sin exponer su contenido: sirve para identificar de
    forma estable el archivo de entrada usado en una ejecucion (p.ej. para
    comprobar que dos ejecuciones han partido exactamente de los mismos
    datos) sin guardar ni imprimir esos datos en ningun artefacto.
    """
    digest = hashlib.new(algorithm)
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_json_value(value: Any, algorithm: str = "sha256") -> str:
    """Hash estable de una estructura serializable a JSON (dict/list/numero/
    texto): sirve para comparar artefactos numericos entre dos ejecuciones
    del pipeline determinista sin tener que comparar campo a campo. Usa
    claves ordenadas para que el hash no dependa del orden de insercion.
    """
    canonical = json.dumps(value, sort_keys=True, default=str, ensure_ascii=True)
    return hashlib.new(algorithm, canonical.encode("utf-8")).hexdigest()


def hash_dataframe(df, algorithm: str = "sha256") -> str:
    """Hash estable de un DataFrame a partir de sus valores (no de su
    representacion en memoria), para comparar tablas (asignaciones de
    clustering, predicciones out-of-fold, etc.) entre ejecuciones.
    """
    canonical = df.to_csv(index=True)
    return hashlib.new(algorithm, canonical.encode("utf-8")).hexdigest()
