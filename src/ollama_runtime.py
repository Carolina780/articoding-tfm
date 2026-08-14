"""Configuracion de entorno de ejecucion para la generacion con Ollama.

Centraliza la lectura de las variables de entorno que controlan el modelo,
el servidor y los umbrales de seguridad usados por `generate_with_ollama`
(`src/xapi_report.py`) y por la generacion independiente por candidato
(`app.py`). Se lee en tiempo de ejecucion, sin cachear nada a nivel de
modulo, para que un cambio de variable de entorno tenga efecto en la
siguiente generacion sin reiniciar el proceso.

Variables reconocidas (todas opcionales; ver `.env.example`):

- `OLLAMA_MODEL`: etiqueta del modelo Ollama a usar.
- `OLLAMA_BASE_URL`: servidor Ollama (local o remoto).
- `OLLAMA_MIN_AVAILABLE_RAM_GB`: umbral minimo de memoria disponible para
  intentar generar con un servidor LOCAL (no se aplica a servidores remotos).
- `OLLAMA_KEEP_ALIVE`: valor de `keep_alive` enviado a la API de Ollama.

Un valor de entorno invalido nunca interrumpe la ejecucion: se sustituye por
su valor predeterminado y la incidencia queda registrada en
`OllamaRuntimeConfig.warnings`, para uso interno (no se muestra al docente).
"""

from __future__ import annotations

import os
import re
import socket
from dataclasses import dataclass
from urllib.parse import urlparse

from src.config import DEFAULT_CONFIG

try:
    import psutil
except ImportError:  # pragma: no cover - psutil es una dependencia declarada en requirements.txt
    psutil = None


DEFAULT_MIN_AVAILABLE_RAM_GB = 6.0
DEFAULT_KEEP_ALIVE: int = 0

# Nombres/direcciones que identifican la propia maquina sin necesidad de
# resolver un nombre de host remoto por DNS (ver `is_local_ollama_host`).
_LOCAL_HOSTNAMES = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})

_KEEP_ALIVE_DURATION_PATTERN = re.compile(r"-?\d+(?:\.\d+)?(?:ns|us|ms|s|m|h)$")


@dataclass(frozen=True)
class OllamaRuntimeConfig:
    """Parametros de ejecucion de Ollama resueltos a partir de variables de entorno."""

    model: str
    base_url: str
    min_available_ram_gb: float
    keep_alive: int | str
    warnings: tuple[str, ...] = ()


def normalize_ollama_base_url(url: str) -> str:
    """Normaliza una URL de servidor Ollama quitando barras finales repetidas.

    Permite concatenar rutas (p.ej. `f"{base_url}/api/generate"`) sin
    preocuparse de si el valor configurado terminaba o no en "/".
    """
    stripped = url.strip()
    without_trailing_slashes = stripped.rstrip("/")
    return without_trailing_slashes or stripped


def _parse_min_available_ram_gb(raw: str | None) -> tuple[float, str | None]:
    if raw is None or not raw.strip():
        return DEFAULT_MIN_AVAILABLE_RAM_GB, None
    try:
        value = float(raw.strip().replace(",", "."))
    except ValueError:
        return DEFAULT_MIN_AVAILABLE_RAM_GB, (
            f'OLLAMA_MIN_AVAILABLE_RAM_GB="{raw}" no es un numero valido; se usa el '
            f"valor predeterminado ({DEFAULT_MIN_AVAILABLE_RAM_GB} GB)."
        )
    if value <= 0:
        return DEFAULT_MIN_AVAILABLE_RAM_GB, (
            f"OLLAMA_MIN_AVAILABLE_RAM_GB={value} no es un umbral valido (debe ser "
            f"positivo); se usa el valor predeterminado ({DEFAULT_MIN_AVAILABLE_RAM_GB} GB)."
        )
    return value, None


def _parse_keep_alive(raw: str | None) -> tuple[int | str, str | None]:
    """Acepta los formatos de `keep_alive` reconocidos por la API de Ollama:

    un numero entero de segundos (0 descarga el modelo inmediatamente tras la
    llamada; -1 lo mantiene cargado indefinidamente) o una cadena de duracion
    como "10m" o "1h".
    """
    if raw is None or not raw.strip():
        return DEFAULT_KEEP_ALIVE, None
    text = raw.strip()
    try:
        return int(text), None
    except ValueError:
        pass
    if _KEEP_ALIVE_DURATION_PATTERN.fullmatch(text):
        return text, None
    return DEFAULT_KEEP_ALIVE, (
        f'OLLAMA_KEEP_ALIVE="{raw}" no tiene un formato reconocido por Ollama '
        f"(numero de segundos o duracion como \"10m\"); se usa el valor "
        f"predeterminado ({DEFAULT_KEEP_ALIVE})."
    )


def get_ollama_runtime_config() -> OllamaRuntimeConfig:
    """Lee la configuracion de Ollama vigente en el momento de la llamada."""
    warnings: list[str] = []

    model = os.environ.get("OLLAMA_MODEL", "").strip() or DEFAULT_CONFIG.ollama_model

    raw_url = os.environ.get("OLLAMA_BASE_URL", "").strip() or DEFAULT_CONFIG.ollama_base_url
    base_url = normalize_ollama_base_url(raw_url)

    min_ram, ram_warning = _parse_min_available_ram_gb(os.environ.get("OLLAMA_MIN_AVAILABLE_RAM_GB"))
    if ram_warning:
        warnings.append(ram_warning)

    keep_alive, keep_alive_warning = _parse_keep_alive(os.environ.get("OLLAMA_KEEP_ALIVE"))
    if keep_alive_warning:
        warnings.append(keep_alive_warning)

    return OllamaRuntimeConfig(
        model=model,
        base_url=base_url,
        min_available_ram_gb=min_ram,
        keep_alive=keep_alive,
        warnings=tuple(warnings),
    )


def is_local_ollama_host(base_url: str) -> bool:
    """Indica si `base_url` apunta a la propia maquina.

    Reconoce `localhost`, `127.0.0.1`, `::1` y el nombre de host de la propia
    maquina, sin resolver por DNS nombres de host remotos: la comprobacion de
    memoria local solo tiene sentido para decidir si se aplica el umbral de
    seguridad de ESTA maquina, nunca para un servidor Ollama en otro equipo.
    """
    try:
        hostname = (urlparse(base_url).hostname or "").strip().lower()
    except ValueError:
        return False
    if not hostname:
        return False
    if hostname in _LOCAL_HOSTNAMES:
        return True
    try:
        local_names = {socket.gethostname().lower(), socket.getfqdn().lower()}
    except OSError:
        local_names = set()
    return hostname in local_names


def available_ram_gb() -> float | None:
    """Memoria disponible del sistema en GB, de forma multiplataforma (via `psutil`).

    Se usa memoria DISPONIBLE (`psutil.virtual_memory().available`), no
    memoria completamente libre: el sistema operativo puede liberar cache y
    buffers bajo presion, y la memoria libre por si sola subestima lo que un
    proceso nuevo puede llegar a usar. Devuelve `None` si `psutil` no esta
    disponible o la lectura falla por cualquier motivo: un fallo de la propia
    medicion se trata como "no se puede verificar" y no bloquea la
    generacion, nunca como "no hay memoria disponible".
    """
    if psutil is None:
        return None
    try:
        return psutil.virtual_memory().available / (1024**3)
    except Exception:
        return None
