"""Tests de la configuración de entorno de Ollama (cierre de producción).

Cubre la lectura de variables de entorno (`src/ollama_runtime.py`), la
comprobación de memoria antes de generar, la distinción entre servidor
local y remoto, el envío de `keep_alive` a la API, y la categorización
interna de motivos de respaldo (memoria, conexión, timeout, validación,
error inesperado): el motivo técnico exacto se registra en
`log["motivo_fallback"]` para uso interno, pero el mensaje docente es
siempre el mismo discreto por caso (sección 6 de la revisión manual).
"""

from __future__ import annotations

import inspect
import json
from unittest import mock

import pytest

import app
from src.ollama_runtime import (
    OllamaRuntimeConfig,
    available_ram_gb,
    get_ollama_runtime_config,
    is_local_ollama_host,
    normalize_ollama_base_url,
)
from src.xapi_report import (
    OllamaConnectionError,
    OllamaGenerateError,
    OllamaTimeoutError,
    RecommendationCandidate,
)


def _as_json(texto: str) -> str:
    """Envuelve un texto en el JSON `{"recomendacion": "..."}` que espera

    la reescritura controlada (`extract_rewrite_recomendacion`).
    """
    return json.dumps({"recomendacion": texto})


_VALID_TEXT = (
    "Resolver el nivel basic_operators_1 en clase paso a paso, dado que presenta una mediana "
    "de 2 intentos frente a la mediana del grupo de 1,5 intentos, con el fin de comprobar si "
    "el grupo reduce el número de intentos en niveles similares posteriores."
)


def _make_candidate(entidad: str = "basic_operators_1") -> RecommendationCandidate:
    return RecommendationCandidate(
        candidate_id=f"nivel:{entidad}",
        alcance="nivel",
        entidad=entidad,
        identificador_tecnico=entidad,
        estado=None,
        evidencia_principal="mediana de 2 intentos entre los alumnos que lo intentaron",
        referencia_comparacion="mediana del grupo: 1,5 intentos",
        motivo_seleccion="repetición de intentos por encima de la referencia del grupo",
        clasificacion="revisión prioritaria",
        acciones_permitidas=("resolver el nivel en clase paso a paso",),
        finalidad_observable="comprobar si el grupo reduce el número de intentos en niveles similares posteriores",
        inferencias_prohibidas=("afirmar una causa concreta",),
        valor_numerico=2.0,
        bloque="Operadores",
        alumno=None,
    )


@pytest.fixture(autouse=True)
def _clean_ollama_env(monkeypatch):
    for name in ("OLLAMA_MODEL", "OLLAMA_BASE_URL", "OLLAMA_MIN_AVAILABLE_RAM_GB", "OLLAMA_KEEP_ALIVE"):
        monkeypatch.delenv(name, raising=False)


# --- 1-2. OLLAMA_MODEL ---


def test_reads_ollama_model_from_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "llama3:custom-tag")
    assert get_ollama_runtime_config().model == "llama3:custom-tag"


def test_default_model_is_llama3_latest():
    assert get_ollama_runtime_config().model == "llama3:latest"


# --- 3-4. OLLAMA_BASE_URL ---


def test_reads_ollama_base_url_from_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://otro-equipo:11434")
    assert get_ollama_runtime_config().base_url == "http://otro-equipo:11434"


def test_normalizes_base_url_with_or_without_trailing_slash():
    assert normalize_ollama_base_url("http://localhost:11434/") == "http://localhost:11434"
    assert normalize_ollama_base_url("http://localhost:11434///") == "http://localhost:11434"
    assert normalize_ollama_base_url("http://localhost:11434") == "http://localhost:11434"


# --- 5-7. OLLAMA_MIN_AVAILABLE_RAM_GB ---


def test_reads_min_available_ram_gb_from_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_MIN_AVAILABLE_RAM_GB", "3,5")
    config = get_ollama_runtime_config()
    assert config.min_available_ram_gb == 3.5
    assert config.warnings == ()


def test_default_min_available_ram_gb_is_six():
    assert get_ollama_runtime_config().min_available_ram_gb == 6.0


def test_invalid_min_available_ram_gb_falls_back_to_default_with_warning(monkeypatch):
    monkeypatch.setenv("OLLAMA_MIN_AVAILABLE_RAM_GB", "no-es-un-numero")
    config = get_ollama_runtime_config()
    assert config.min_available_ram_gb == 6.0
    assert any("OLLAMA_MIN_AVAILABLE_RAM_GB" in warning for warning in config.warnings)


def test_negative_min_available_ram_gb_falls_back_to_default_with_warning(monkeypatch):
    monkeypatch.setenv("OLLAMA_MIN_AVAILABLE_RAM_GB", "-2")
    config = get_ollama_runtime_config()
    assert config.min_available_ram_gb == 6.0
    assert any("OLLAMA_MIN_AVAILABLE_RAM_GB" in warning for warning in config.warnings)


def test_empty_min_available_ram_gb_uses_default_without_warning(monkeypatch):
    monkeypatch.setenv("OLLAMA_MIN_AVAILABLE_RAM_GB", "")
    config = get_ollama_runtime_config()
    assert config.min_available_ram_gb == 6.0
    assert config.warnings == ()


# --- 8-9. OLLAMA_KEEP_ALIVE ---


def test_default_keep_alive_is_zero():
    assert get_ollama_runtime_config().keep_alive == 0


def test_reads_keep_alive_from_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_KEEP_ALIVE", "10m")
    assert get_ollama_runtime_config().keep_alive == "10m"


def test_reads_numeric_keep_alive_from_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_KEEP_ALIVE", "-1")
    assert get_ollama_runtime_config().keep_alive == -1


def test_invalid_keep_alive_falls_back_to_default_with_warning(monkeypatch):
    monkeypatch.setenv("OLLAMA_KEEP_ALIVE", "para siempre")
    config = get_ollama_runtime_config()
    assert config.keep_alive == 0
    assert any("OLLAMA_KEEP_ALIVE" in warning for warning in config.warnings)


# --- 10-12. Envío de keep_alive a la API de Ollama ---


def test_generate_with_ollama_sends_configured_keep_alive():
    from src.xapi_report import generate_with_ollama

    captured_payloads = []

    class FakeResponse:
        def raise_for_status(self):
            return None

        def iter_lines(self, decode_unicode=True):
            yield '{"response": "Resolver el nivel X.", "done": true}'

    def fake_post(url, json, timeout, stream):
        captured_payloads.append(json)
        return FakeResponse()

    with mock.patch("src.xapi_report.requests.post", side_effect=fake_post):
        generate_with_ollama("prompt", model="llama3:latest", keep_alive=0)
        generate_with_ollama("prompt", model="llama3:latest", keep_alive="10m")

    assert captured_payloads[0]["keep_alive"] == 0
    assert captured_payloads[1]["keep_alive"] == "10m"


def test_candidate_generation_sends_keep_alive_on_first_and_retry_attempt():
    candidate = _make_candidate()
    runtime_config = OllamaRuntimeConfig(
        model="llama3:latest", base_url="http://localhost:11434", min_available_ram_gb=6.0, keep_alive="10m",
    )
    keep_alive_values_seen = []

    def fake_generate(prompt, model="x", **kwargs):
        keep_alive_values_seen.append(kwargs.get("keep_alive"))
        return _as_json("Texto que nunca menciona la entidad correcta ni una acción concreta.")

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate), mock.patch(
        "app.available_ram_gb", return_value=64.0
    ):
        app._generate_recommendation_for_candidate(
            candidate, model="llama3:latest", timeout=(10, 30), runtime_config=runtime_config,
        )

    # Hasta tres intentos totales (el inicial más dos correctivos): los tres
    # deben enviar el mismo keep_alive configurado.
    assert keep_alive_values_seen == ["10m", "10m", "10m"]


# --- 13-16. Memoria local suficiente/insuficiente ---


def test_sufficient_local_memory_allows_the_call():
    candidate = _make_candidate()
    with mock.patch(
        "app.generate_with_ollama", return_value=_as_json(_VALID_TEXT)
    ) as mocked_generate, mock.patch("app.available_ram_gb", return_value=64.0):
        texto, log = app._generate_recommendation_for_candidate(candidate, model="fake", timeout=(10, 30))

    mocked_generate.assert_called_once()
    assert log["procedencia"] == "ollama_intento_1"


def test_insufficient_local_memory_uses_fallback_for_all_candidates():
    candidates = [_make_candidate(entidad=f"basic_operators_{i}") for i in range(3)]
    with mock.patch("app.generate_with_ollama") as mocked_generate, mock.patch(
        "app.available_ram_gb", return_value=0.5
    ):
        texts, logs = app._generate_recommendations_per_candidate(candidates, model="fake", timeout=(10, 30))

    mocked_generate.assert_not_called()
    assert all(log["procedencia"] == "fallback" for log in logs)
    assert all(log["motivo_fallback"] == "insufficient_local_memory" for log in logs)


def test_no_ollama_call_attempted_when_memory_is_insufficient():
    candidate = _make_candidate()
    with mock.patch("app.generate_with_ollama") as mocked_generate, mock.patch(
        "app.available_ram_gb", return_value=0.5
    ):
        app._generate_recommendation_for_candidate(candidate, model="fake", timeout=(10, 30))

    mocked_generate.assert_not_called()


def test_teacher_message_for_full_memory_fallback_is_exact():
    """El mensaje docente ante un respaldo total nunca menciona la memoria del

    equipo (revisión manual, sección 6): el servidor de Ollama configurado
    puede ser local o remoto, y el mensaje no debe distinguir el motivo
    técnico exacto (memoria, conexión, timeout, validación).
    """
    candidates = [_make_candidate(entidad=f"basic_operators_{i}") for i in range(2)]
    with mock.patch("app.generate_with_ollama"), mock.patch("app.available_ram_gb", return_value=0.5):
        _, logs = app._generate_recommendations_per_candidate(candidates, model="fake", timeout=(10, 30))

    message, llm_used, partial_fallback = app._generation_message_for(logs)
    assert llm_used is False
    assert partial_fallback is False
    assert message == app._FALLBACK_MESSAGE
    assert "memoria" not in message.lower()


# --- 17-18. Servidor remoto no bloqueado por la RAM local ---


def test_remote_base_url_skips_local_memory_check():
    candidate = _make_candidate()
    remote_config = OllamaRuntimeConfig(
        model="fake", base_url="http://192.0.2.10:11434", min_available_ram_gb=6.0, keep_alive=0,
    )
    with mock.patch(
        "app.generate_with_ollama", return_value=_as_json(_VALID_TEXT)
    ) as mocked_generate, mock.patch("app.available_ram_gb", return_value=0.1) as mocked_ram:
        texto, log = app._generate_recommendation_for_candidate(
            candidate, model="fake", timeout=(10, 30), runtime_config=remote_config,
        )

    mocked_generate.assert_called_once()
    mocked_ram.assert_not_called()
    assert log["procedencia"] == "ollama_intento_1"


# --- 19-21. Reconocimiento de host local ---


def test_recognizes_localhost():
    assert is_local_ollama_host("http://localhost:11434") is True


def test_recognizes_127_0_0_1():
    assert is_local_ollama_host("http://127.0.0.1:11434") is True


def test_recognizes_ipv6_loopback():
    assert is_local_ollama_host("http://[::1]:11434") is True


def test_does_not_recognize_a_remote_hostname_as_local():
    assert is_local_ollama_host("http://192.0.2.10:11434") is False
    assert is_local_ollama_host("http://otro-equipo-remoto.example:11434") is False


# --- 22. Diferenciación interna de motivos de fallback (nunca mostrada al

# docente: la interfaz y el PDF usan un único mensaje discreto por caso,
# sección 6 de la revisión manual) ---


def test_connection_error_is_categorized_internally_but_messaged_generically():
    candidate = _make_candidate()
    with mock.patch("app.generate_with_ollama", side_effect=OllamaConnectionError("sin conexión")), mock.patch(
        "app.available_ram_gb", return_value=64.0
    ):
        _, log = app._generate_recommendation_for_candidate(candidate, model="fake", timeout=(10, 30))

    assert log["motivo_fallback"] == "connection_error"
    message, _, _ = app._generation_message_for([log])
    assert message == app._FALLBACK_MESSAGE


def test_timeout_is_categorized_internally_but_messaged_generically():
    candidate = _make_candidate()
    with mock.patch("app.generate_with_ollama", side_effect=OllamaTimeoutError("sin respuesta a tiempo")), mock.patch(
        "app.available_ram_gb", return_value=64.0
    ):
        _, log = app._generate_recommendation_for_candidate(candidate, model="fake", timeout=(10, 30))

    assert log["motivo_fallback"] == "timeout"
    message, _, _ = app._generation_message_for([log])
    assert message == app._FALLBACK_MESSAGE


def test_unexpected_error_is_categorized_internally_but_messaged_generically():
    candidate = _make_candidate()
    with mock.patch("app.generate_with_ollama", side_effect=OllamaGenerateError("formato inesperado")), mock.patch(
        "app.available_ram_gb", return_value=64.0
    ):
        _, log = app._generate_recommendation_for_candidate(candidate, model="fake", timeout=(10, 30))

    assert log["motivo_fallback"] == "unexpected_error"
    message, _, _ = app._generation_message_for([log])
    assert message == app._FALLBACK_MESSAGE


def test_validation_rejected_is_categorized_distinctly_from_connection_and_timeout():
    candidate = _make_candidate()
    with mock.patch("app.generate_with_ollama", return_value="Texto que nunca menciona la entidad correcta."), \
            mock.patch("app.available_ram_gb", return_value=64.0):
        _, log = app._generate_recommendation_for_candidate(candidate, model="fake", timeout=(10, 30))

    assert log["motivo_fallback"] == "validation_rejected"


# --- 25. Mensaje prudente cuando hay una combinación de Ollama y respaldo ---


def test_mixed_ollama_and_fallback_uses_a_single_prudent_message_without_labels():
    good_candidate = _make_candidate(entidad="basic_operators_1")
    bad_candidate = _make_candidate(entidad="basic_operators_9")

    def fake_generate(prompt, model="x", **kwargs):
        if "basic_operators_1" in prompt:
            return _as_json(_VALID_TEXT)
        return _as_json("Texto que nunca menciona la entidad correcta.")

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate), mock.patch(
        "app.available_ram_gb", return_value=64.0
    ):
        _, logs = app._generate_recommendations_per_candidate(
            [good_candidate, bad_candidate], model="fake", timeout=(10, 30)
        )

    message, llm_used, partial_fallback = app._generation_message_for(logs)
    assert llm_used is True
    assert partial_fallback is True
    assert message == app._MIXED_MESSAGE
    # "Ollama" es un término neutro que sí puede aparecer (sección 6); lo que
    # nunca debe filtrarse son las etiquetas técnicas internas por intento.
    for etiqueta in ("intento 1", "intento 2", "validación rechazada", "RAM insuficiente"):
        assert etiqueta not in message


# --- 27. Configuración dinámica sin reiniciar el proceso ---


def test_config_reflects_environment_changes_between_calls(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "llama3:latest")
    assert get_ollama_runtime_config().model == "llama3:latest"
    monkeypatch.setenv("OLLAMA_MODEL", "llama3:otro-tag")
    assert get_ollama_runtime_config().model == "llama3:otro-tag"


# --- available_ram_gb: disponible, no solo libre ---


def test_available_ram_gb_uses_psutil_available_memory():
    fake_virtual_memory = mock.Mock(available=8 * (1024**3))
    with mock.patch("src.ollama_runtime.psutil") as fake_psutil:
        fake_psutil.virtual_memory.return_value = fake_virtual_memory
        assert available_ram_gb() == pytest.approx(8.0)


def test_available_ram_gb_returns_none_on_measurement_failure_without_blocking():
    with mock.patch("src.ollama_runtime.psutil") as fake_psutil:
        fake_psutil.virtual_memory.side_effect = OSError("no se puede leer la memoria")
        assert available_ram_gb() is None


# --- Etiqueta genérica del control de IA (checkbox del sidebar): igual para

# servidor local o remoto, sin afirmar "IA local" incondicionalmente ---


def test_sidebar_checkbox_label_and_help_are_generic_for_any_provider():
    """El control que activa el modelo de lenguaje usa la etiqueta y ayuda

    exactas acordadas, sin afirmar "IA local" (el servidor Ollama configurado
    puede ser local o remoto): la MISMA etiqueta genérica debe usarse
    independientemente de si `OLLAMA_BASE_URL` apunta a localhost o a un
    equipo remoto (el checkbox no depende en absoluto del host).
    """
    # `inspect.getsource` devuelve el texto literal del fichero (comillas y
    # saltos de línea incluidos): la concatenación de literales adyacentes
    # solo ocurre en tiempo de ejecución, así que se comprueba cada
    # fragmento tal como aparece escrito en el código, no la cadena unida.
    source = inspect.getsource(app.main)
    assert '"Usar un modelo de lenguaje para redactar las recomendaciones"' in source
    assert "Se utilizará el modelo disponible en el servidor Ollama configurado. Si no está" in source
    assert "disponible o alguna respuesta no supera la validación, se utilizará el método de" in source
    assert "respaldo basado en métricas." in source


def test_no_unconditional_local_ai_wording_anywhere_in_the_teacher_interface():
    """"IA local" (afirmación incondicional de localidad) no debe aparecer en

    ningún texto visible de la interfaz docente (app.py): ni en el checkbox,
    ni en los mensajes de progreso ("spinners"), independientemente de si el
    servidor Ollama configurado (`OLLAMA_BASE_URL`) es local o remoto. El
    apartado técnico (src/xapi_report.py) sí puede seguir mencionando Ollama.
    """
    source = inspect.getsource(app)
    assert "IA local" not in source


# --- Deduplicado exacto de textos finales: relleno con el siguiente

# candidato disponible (nunca reduce el número de recomendaciones) ---


def test_exact_duplicate_text_is_replaced_by_the_same_candidates_own_fallback():
    """Si dos candidatos DISTINTOS producen exactamente el mismo texto final,

    el segundo no se omite: se sustituye por el borrador determinista propio
    de ESE candidato (construido a partir de sus propios hechos), que es
    prácticamente imposible que coincida con el de otro candidato. El
    informe conserva el número de recomendaciones solicitado.
    """
    # Se mockea `_generate_recommendation_for_candidate` directamente (en vez
    # de `generate_with_ollama`) para aislar el comportamiento de
    # deduplicado de `_generate_recommendations_per_candidate`: con un texto
    # sintético que no menciona los hechos propios de cada candidato, la
    # validación real (`find_rewrite_violations`) lo rechazaría antes de
    # llegar a esta capa, así que se sustituye esa capa por completo.
    identical_text = "Texto idéntico devuelto para ambos candidatos, sin cambios."
    candidate_a = _make_candidate(entidad="basic_operators_1")
    candidate_b = _make_candidate(entidad="basic_operators_2")

    def fake_generate_for_candidate(candidate, model, timeout, runtime_config=None, other_entities=None):
        log = {"candidate_id": candidate.candidate_id, "procedencia": "ollama_intento_1", "motivo_fallback": None}
        return identical_text, log

    with mock.patch("app._generate_recommendation_for_candidate", side_effect=fake_generate_for_candidate):
        texts, logs = app._generate_recommendations_per_candidate(
            [candidate_a, candidate_b], model="fake", timeout=(10, 30),
        )

    # Se mantienen las DOS recomendaciones (ninguna se pierde por el duplicado).
    assert len(texts) == 2
    assert len(logs) == 2
    # Los dos textos finales son distintos entre sí (nunca se muestra el
    # mismo texto dos veces).
    assert texts[0] != texts[1]
    assert texts[0] == identical_text
    # El segundo candidato se sustituyó por SU PROPIO borrador determinista.
    assert texts[1] == app._render_candidate_fallback_sentence(candidate_b)
    assert logs[1]["procedencia"] == "fallback"
    assert logs[1]["motivo_fallback"] == "duplicate_text_replaced_with_fallback"
    # El primer candidato conserva su procedencia original (Ollama): nunca
    # se muestran LLM y respaldo a la vez para el MISMO candidato, pero cada
    # candidato puede tener su propia procedencia independiente.
    assert logs[0]["procedencia"].startswith("ollama_intento_")


def test_report_keeps_the_requested_number_of_recommendations_despite_duplicates():
    """Con varios candidatos y un texto duplicado en medio, el número final

    de recomendaciones mostradas coincide con el número de candidatos
    proporcionados (siempre que cada uno tenga una alternativa determinista
    propia disponible, que siempre la tiene).
    """
    identical_text = "Recomendación idéntica repetida por coincidencia del modelo."
    candidates = [_make_candidate(entidad=f"basic_operators_{i}") for i in range(1, 5)]

    call_count = {"n": 0}

    def fake_generate_for_candidate(candidate, model, timeout, runtime_config=None, other_entities=None):
        call_count["n"] += 1
        log = {"candidate_id": candidate.candidate_id, "procedencia": "ollama_intento_1", "motivo_fallback": None}
        # El segundo candidato coincide exactamente con el primero; el resto
        # produce texto único.
        if call_count["n"] in (1, 2):
            return identical_text, log
        return f"Recomendación única número {call_count['n']} sin coincidencias.", log

    with mock.patch("app._generate_recommendation_for_candidate", side_effect=fake_generate_for_candidate):
        texts, logs = app._generate_recommendations_per_candidate(candidates, model="fake", timeout=(10, 30))

    assert len(texts) == len(candidates) == 4
    assert len(logs) == 4
    assert len(set(texts)) == len(texts), "no debe haber textos finales repetidos"


def test_never_shows_llm_and_fallback_simultaneously_for_the_same_candidate():
    """Cada candidato, incluido el sustituido tras un duplicado, produce

    SIEMPRE un único texto final: nunca una combinación ni una concatenación
    de la respuesta del modelo de lenguaje y del respaldo determinista.
    """
    candidate_a = _make_candidate(entidad="basic_operators_1")
    candidate_b = _make_candidate(entidad="basic_operators_2")
    same_text = "Mismo texto devuelto para los dos candidatos por coincidencia."

    def fake_generate_for_candidate(candidate, model, timeout, runtime_config=None, other_entities=None):
        log = {"candidate_id": candidate.candidate_id, "procedencia": "ollama_intento_1", "motivo_fallback": None}
        return same_text, log

    with mock.patch("app._generate_recommendation_for_candidate", side_effect=fake_generate_for_candidate):
        texts, logs = app._generate_recommendations_per_candidate(
            [candidate_a, candidate_b], model="fake", timeout=(10, 30),
        )

    for texto, log in zip(texts, logs):
        # La procedencia es siempre una única fuente ("ollama_intento_N" o
        # "fallback"), nunca ambas combinadas en el mismo registro ni texto.
        assert log["procedencia"] in ("fallback",) or log["procedencia"].startswith("ollama_intento_")
        assert " + " not in texto
