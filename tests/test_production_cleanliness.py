"""Comprobaciones de limpieza e higiene para la entrega (cierre de producción).

No son tests de comportamiento del pipeline: verifican que los archivos
destinados al tribunal (código de producción, tests, documentación, README,
configuración) no contienen restos de desarrollo, datos privados del equipo
actual, ni el modelo experimental (`qwen2.5:3b-instruct`,
`llama3:8b-instruct-q2_K`) expuesto como opción en la interfaz docente.
"""

from __future__ import annotations

import inspect
import re
import socket
from pathlib import Path

import app
import src.ollama_runtime as ollama_runtime

REPO_ROOT = Path(__file__).resolve().parent.parent

# Directorios/archivos que sí forman parte de la entrega y se revisan.
_SCANNED_ROOTS = ("src", "tests", "scripts", "app.py", "run_pipeline.py", "README.md", "requirements.txt", "requirements-dev.txt", ".env.example")
_SCANNED_EXTENSIONS = {".py", ".md", ".txt", ".toml", ".yaml", ".yml", ".json"}
_EXCLUDED_DIR_NAMES = {".git", ".venv", "venv", "node_modules", "__pycache__"}

# Este propio archivo declara los términos prohibidos como texto: excluirlo
# de su propio barrido evita un falso positivo trivial.
_SELF_PATH = Path(__file__).resolve()


def _scanned_files() -> list[Path]:
    files: list[Path] = []
    for root_name in _SCANNED_ROOTS:
        root_path = REPO_ROOT / root_name
        if root_path.is_file():
            files.append(root_path)
            continue
        if not root_path.is_dir():
            continue
        for path in root_path.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() not in _SCANNED_EXTENSIONS:
                continue
            if any(part in _EXCLUDED_DIR_NAMES for part in path.parts):
                continue
            files.append(path)
    return [p for p in files if p.resolve() != _SELF_PATH]


# --- 13. Comprobación estática de términos no deseados ---

# Términos que nunca son palabras españolas legítimas: se comparan sin
# distinguir mayúsculas/minúsculas.
_FORBIDDEN_TERMS_CASE_INSENSITIVE = (
    r"\bClaude\b",
    r"\bClaude Code\b",
    r"\bChatGPT\b",
    r"\bAnthropic\b",
    r"seg[uú]n el prompt",
    r"pedido por el usuario",
    r"como solicitaste",
    r"prompt anterior",
    r"\bscratchpad\b",
    r"temporary evaluation",
    r"\bdebug\b",
)

# Marcadores de desarrollo (TODO/FIXME/HACK): por convención se escriben en
# mayúsculas ("# TODO: ..."). Deben compararse EN MAYÚSCULAS, no sin
# distinguir mayúsculas/minúsculas, porque "todo"/"Todo" (con minúscula) es
# una palabra española corriente ("todos los alumnos", "todo el bloque") que
# aparece de forma legítima en todo el proyecto y no es un resto de
# desarrollo.
_FORBIDDEN_TERMS_CASE_SENSITIVE = (
    r"\bTODO\b",
    r"\bFIXME\b",
    r"\bHACK\b",
)


def test_no_forbidden_development_terms_in_delivered_files():
    pattern_ci = re.compile("|".join(_FORBIDDEN_TERMS_CASE_INSENSITIVE), re.IGNORECASE)
    pattern_cs = re.compile("|".join(_FORBIDDEN_TERMS_CASE_SENSITIVE))
    offenders: list[str] = []
    for path in _scanned_files():
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for pattern in (pattern_ci, pattern_cs):
            for match in pattern.finditer(text):
                line_number = text.count("\n", 0, match.start()) + 1
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{line_number}: {match.group(0)!r}")
    assert not offenders, "términos de desarrollo no eliminados:\n" + "\n".join(offenders)


def test_no_conversation_or_assistant_references_in_delivered_files():
    pattern = re.compile(r"\bcambio solicitado\b|\bconversaci[oó]n de desarrollo\b", re.IGNORECASE)
    offenders = []
    for path in _scanned_files():
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if pattern.search(text):
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert not offenders, f"referencias a la conversación de desarrollo en: {offenders}"


# --- 26. Qwen y la cuantización Q2 nunca visibles en la interfaz docente ---


def test_discarded_models_are_not_offered_in_the_teacher_interface():
    app_source = inspect.getsource(app)
    for discarded in ("qwen", "q2_k", "q2_K", "8b-instruct"):
        assert discarded.lower() not in app_source.lower(), (
            f"'{discarded}' no debe aparecer en app.py: solo llama3:latest está "
            "disponible en la interfaz docente"
        )


# --- 30. Ausencia de identificadores del conjunto de datos actual en código nuevo ---


def test_new_runtime_config_code_has_no_hardcoded_dataset_identifiers():
    forbidden_tokens = ("alu_a", "alu_b", "alu_c", "alu_d", "alu_e", "alu_f", "alu_g", "alu_h")
    combined = "\n".join(
        [
            inspect.getsource(ollama_runtime),
            inspect.getsource(app._generate_recommendation_for_candidate),
            inspect.getsource(app._generate_recommendations_per_candidate),
            inspect.getsource(app._generation_message_for),
        ]
    ).lower()
    for token in forbidden_tokens:
        assert token not in combined, f"identificador real hardcodeado: {token}"


# --- 33. El README documenta la ejecución en otro equipo ---


def test_readme_documents_execution_on_another_machine():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "Ejecucion en otro equipo" in readme or "Ejecución en otro equipo" in readme
    for expected in (
        "OLLAMA_MODEL",
        "OLLAMA_BASE_URL",
        "OLLAMA_MIN_AVAILABLE_RAM_GB",
        "OLLAMA_KEEP_ALIVE",
        "pytest",
        "streamlit run app.py",
        "ollama pull",
    ):
        assert expected in readme


# --- 34-36. Ausencia de rutas personales, IP reales del equipo y credenciales ---


def test_no_personal_paths_in_delivered_files():
    forbidden_path_markers = ("OneDrive", "Escritorio", r"C:\Users", "AppData\\Local\\Temp")
    offenders = []
    for path in _scanned_files():
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for marker in forbidden_path_markers:
            if marker in text:
                offenders.append(f"{path.relative_to(REPO_ROOT)}: {marker!r}")
    assert not offenders, f"rutas personales encontradas: {offenders}"


def test_no_real_machine_ip_in_delivered_files():
    try:
        local_ip = socket.gethostbyname(socket.gethostname())
    except OSError:
        local_ip = None
    if not local_ip or local_ip.startswith("127."):
        pytest_skip_reason = "no se ha podido determinar una IP local no loopback en este equipo"
        import pytest

        pytest.skip(pytest_skip_reason)
    offenders = []
    for path in _scanned_files():
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if local_ip in text:
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert not offenders, f"IP real de este equipo encontrada en: {offenders}"


def test_no_credential_like_assignments_in_delivered_files():
    pattern = re.compile(r'(password|api_key|secret|access_token)\s*[:=]\s*["\'][^"\']+["\']', re.IGNORECASE)
    offenders = []
    for path in _scanned_files():
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if pattern.search(text):
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert not offenders, f"posibles credenciales hardcodeadas en: {offenders}"


# --- 37-38. .env no versionado; .env.example sin datos privados ---


def test_env_file_is_gitignored_and_not_present():
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert re.search(r"^\.env$", gitignore, re.MULTILINE), '".env" debe estar en .gitignore'
    assert not (REPO_ROOT / ".env").exists(), "no debe existir un .env real en el repositorio"


def test_env_example_has_no_private_values():
    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    for expected in ("OLLAMA_MODEL", "OLLAMA_BASE_URL", "OLLAMA_MIN_AVAILABLE_RAM_GB", "OLLAMA_KEEP_ALIVE"):
        assert expected in env_example
    for forbidden in ("OneDrive", "Escritorio", "carol", "C:\\Users"):
        assert forbidden not in env_example
