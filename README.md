# TFM Articoding xAPI

Proyecto de analisis de trazas xAPI generadas por Articoding, un serious game para el aprendizaje de programacion.

El objetivo del proyecto es transformar los eventos registrados durante el uso del juego en indicadores educativos utiles para el seguimiento docente, como progreso, esfuerzo, dificultad por nivel, calidad de las soluciones, evidencias docentes trazables, senales orientativas de apoyo y recomendaciones docentes deterministas.

## Estructura del proyecto

```text
TFM-articoding-xapi/
|-- data/
|   `-- raw/
|       `-- traces.json
|-- notebooks/
|   `-- 01_exploracion_xapi.ipynb
|-- outputs/
|   |-- run_manifest.json
|   |-- environment_info.json
|   `-- ... (artefactos numericos, informes, graficas)
|-- scripts/
|   |-- run_pipeline.py            (puente: python -m scripts.run_pipeline)
|   |-- check_pipeline_reproducibility.py
|   |-- run_sensitivity_analysis.py
|   |-- evaluate_session_model.py
|   |-- evaluate_fidelity_checker.py
|   `-- preview_report.py
|-- src/
|   |-- __init__.py
|   |-- config.py                  (configuracion centralizada, parametros unicos)
|   |-- environment.py             (entorno, versiones, hashes, info de Ollama)
|   |-- sensitivity.py             (analisis de sensibilidad y robustez)
|   `-- xapi_report.py
|-- tests/
|-- app.py
|-- run_pipeline.py                (punto de entrada unico y reproducible)
|-- requirements.txt
|-- requirements-dev.txt
`-- README.md
```

## Datos

El archivo principal de datos es:

```text
data/raw/traces.json
```

Contiene trazas xAPI en formato JSON Lines, es decir, un evento por linea. Cada evento incluye informacion como:

- alumno o usuario (`actor`)
- verbo xAPI (`verb`)
- objeto o actividad (`object`)
- resultado (`result`)
- fecha del evento (`timestamp`)
- fecha de almacenamiento (`stored`)

Por privacidad y tamano, los datos brutos estan excluidos del control de versiones mediante `.gitignore`.

`load_xapi_jsonl` (en `src/xapi_report.py`) espera exactamente ese formato:
JSON Lines con `actor.account.name`. Si se parte de una exportacion SIMVA en
bruto (array JSON, con `actor.account.username` en lugar de
`actor.account.name`), hay que normalizarla antes con el script auxiliar
`scripts/normalize_simva_export.py`, que traduce ese formato al JSON Lines
canonico sin modificar ningun modulo del pipeline principal:

```bash
python scripts/normalize_simva_export.py exportacion_simva.json --out data/raw/normalized/
```

Este paso de normalizacion es previo y externo al pipeline reproducible:
`run_pipeline.py` siempre recibe datos ya normalizados como entrada.

## Notebook principal

El analisis se desarrolla en:

```text
notebooks/01_exploracion_xapi.ipynb
```

Este notebook realiza las siguientes tareas:

1. Carga del dataset xAPI.
2. Extraccion de variables relevantes:
   - `student_id`
   - `verb_id`
   - `object_type`
   - `object_id`
   - `timestamp`
3. Filtrado de eventos relacionados con niveles del juego.
4. Reconstruccion de intentos por alumno y nivel.
5. Calculo de metricas de progreso:
   - niveles intentados
   - niveles superados
   - intentos totales
   - niveles superados a la primera
6. Reconstruccion de sesiones de juego.
7. Asociacion de intentos a sesiones.
8. Calculo de indicadores de calidad de solucion:
   - estrellas
   - pasos utilizados
   - uso de bloques especiales
   - ausencia de codigo sobrante
9. Generacion de resumenes por alumno, nivel, bloque y sesion.
10. Clustering exploratorio de alumnos con KMeans, agrupando por un eje dominante de rendimiento general (progreso, fluidez y esfuerzo estan correlacionados entre si, ver "Analisis de sensibilidad y robustez").
11. Preparacion de senales orientativas para apoyo educativo y buen rendimiento.
12. Sistema de recomendacion docente basado en evidencias calculadas.
13. Preparacion de datos estructurados para informes docentes.
14. Generacion de prompts para informes mediante un modelo LLM local usando Ollama.
15. Analisis de sensibilidad y robustez de la senal de apoyo (pesos, umbral) y del clustering.

## Capas tecnicas de IA

El prototipo combina varias tecnicas de inteligencia artificial y analitica del aprendizaje:

- **Clustering exploratorio**: agrupa alumnos mediante KMeans usando porcentaje de niveles superados, porcentaje de niveles superados al primer intento e intentos por nivel. La seleccion de `k` se apoya en silhouette e inercia. Estas tres variables estan correlacionadas entre si: el analisis de sensibilidad (`src/sensitivity.py`) muestra que un unico componente principal explica la mayor parte de la varianza (~73%), por lo que el resultado se interpreta como un eje dominante de rendimiento general, no como tres dimensiones independientes. La agrupacion describe una estructura observada **dentro de la muestra analizada** y bajo las perturbaciones evaluadas (semillas, ruido pequeno, Leave-One-Student-Out), no evidencia de perfiles generalizables a otra poblacion; algunos alumnos tienen una asignacion menos estable que otros. Se recalcula siempre que se cargan nuevas trazas, pero **no aparece en el localhost del profesor** (ni la etiqueta de cluster, ni silhouette, ni centroides): es contenido tecnico reservado al informe consolidado para tutores (`outputs/informe_tecnico_analisis.*`, ver mas abajo) y no se envia al modelo de recomendaciones.
- **Prediccion orientativa de apoyo**: define senales de posible seguimiento a partir de variables relativas al grupo, activadas con un umbral (0.50) que es un valor operativo y exploratorio, no validado externamente. Es una ayuda para priorizar la revision docente, no una decision automatica ni un diagnostico. El analisis de sensibilidad muestra que la clasificacion de varios alumnos cambia con variaciones pequenas de los pesos o del umbral (ver `outputs/sensibilidad_pesos.md` y `outputs/sensibilidad_umbral.md`), por lo que conviene leer siempre la puntuacion continua junto con los indicadores originales.
- **Analisis de sensibilidad y robustez** (`src/sensitivity.py`, `scripts/run_sensitivity_analysis.py`): cuantifica cuanto dependen la senal de apoyo y el clustering de decisiones que ya eran conocidas como potencialmente arbitrarias (pesos AHP, umbral 0.50, numero de clusters). Incluye una rejilla de pesos, perturbacion Monte Carlo, sensibilidad del umbral, correlacion/PCA de las variables del clustering, Leave-One-Student-Out, comparacion con clustering jerarquico y matriz de coasignacion. Es un analisis EXPLORATORIO: no selecciona una configuracion "mejor" ni sustituye una validacion externa.
- **Modelo sustituto (destilacion) de la señal de apoyo (nivel alumno)**: `senal_apoyo` ya es una formula determinista (AHP + umbral); un arbol de decision poco profundo se entrena para aproximarla de forma compacta. No es un modelo predictivo: sus metricas son de **fidelidad a la regla** (comparadas siempre con un sustituto trivial que predice la clase mayoritaria), no de capacidad de generalizacion.
- **Modelo experimental a nivel de sesion, evaluado frente a baselines**: usa cada sesion de juego (no cada alumno) como unidad de analisis. Compara un arbol de decision y una regresion logistica contra dos baselines triviales (`DummyClassifier` de clase mayoritaria y estratificado) con validacion Leave-One-Student-Out **sin fuga de informacion** (el umbral de la etiqueta y la imputacion de valores ausentes se recalculan en cada pliegue solo con alumnos de entrenamiento). Incluye intervalos de confianza bootstrap (remuestreando alumnos, no sesiones sueltas) y un test de permutacion. Con el numero de sesiones disponible, los resultados se presentan como exploratorios, no como prediccion validada.
- **Personalizacion docente de pesos**: la interfaz permite mantener los pesos AHP recomendados o sustituirlos por pesos definidos por el profesor mediante controles deslizantes normalizados.
- **Analisis descriptivo de las transiciones entre niveles** (antes "Patrones de navegacion y reintento"): sobre las trazas xAPI en bruto (ordenadas cronologicamente por `timestamp`, con `stored` como respaldo explicito solo si `timestamp` falta), compara la secuencia real de cada alumno con un orden de referencia del curriculo. Distingue tres nociones de "repeticion" con vocabulario no solapado: **reintento consecutivo en el mismo nivel** (dos intentos seguidos del mismo nivel, sin otro nivel entre medias), **vuelta a un nivel anterior** (transicion hacia un nivel de posicion anterior en el orden documentado, tipo `retroceso`) y **revisita a un nivel ya intentado** (el destino ya se habia intentado antes, en cualquier momento); las dos ultimas pueden solaparse y se muestran como indicadores separados, no como categorias excluyentes. Las transiciones hacia un nivel posterior no consecutivo (antes "saltos hacia delante") tienen ademas una tabla de auditoria tecnica (`build_non_consecutive_transition_audit`, guardada en `outputs/navegacion_auditoria_transiciones_no_consecutivas.csv`) con sesion, marcas de tiempo y niveles intermedios, para que la revision docente/tecnica decida caso a caso en vez de asumir que el alumno "se salto" niveles. Ese orden de referencia esta documentado fuera de las trazas: la Guia docente de Articoding define las categorias de contenidos (Introduccion, Variables, Tipos de datos, Operadores basicos, Bucles, Condicionales y Funciones) y el Solucionario recoge la numeracion y secuencia de los 56 niveles; el identificador de nivel de cada evento es el dato que las trazas si incluyen para vincular cada evento con esa estructura documentada (`infer_curriculum_order` en `src/xapi_report.py`). El analisis se centra en la version progresiva de Articoding (los niveles se desbloquean conforme se avanza), que es la disponible para este proyecto. Es exploratorio y descriptivo: una desviacion no se interpreta como una dificultad de aprendizaje, puede reflejar exploracion voluntaria u otras razones legitimas. Se complementa con las rachas mas largas de intentos fallidos consecutivos por alumno y nivel.
- **"Lectura del grafico" determinista**: cada grafico principal del localhost (progreso por alumno, distribucion por bloque, tasa de exito, niveles con mas intentos) incluye una frase determinista (maximo/minimo del propio dataset que alimenta el grafico) que se recalcula con los datos de cada informe. No usa IA, no interpreta causas y no repite la tabla completa. Sustituye a la antigua herramienta "Interpretacion de graficos con IA local" (retirada por completo: no se enviaban datos de clustering, pero tampoco aportaba mas garantias que una lectura determinista, y complicaba la arquitectura de "Ollama solo redacta recomendaciones").
- **Verificacion automatica del texto generado por IA**: tras generar las recomendaciones con Ollama, se contrastan de forma heuristica las cifras que aparecen en ese texto contra los valores de las metricas calculadas (deteccion de posibles alucinaciones numericas) y se estima la legibilidad del texto en espanol (formula de Fernandez-Huerta aproximada, como control interno). El extractor de cifras ignora explicitamente la numeracion de listas Markdown ("5. Revisar...") y los digitos de identificadores de nivel (`basic_operators_5`), que antes podian marcarse como "cifra sin correspondencia" sin serlo. El estado que ve el docente es siempre uno de tres: "Cifras verificadas" (unicamente con el 100% de las cifras verificadas), "Alguna cifra requiere revision" (si falta alguna) o "Se ha utilizado una recomendacion de respaldo" (si la verificacion falla de forma marcada, ver `alerta_alta` en `check_llm_report_fidelity`), y se muestra siempre junto a las recomendaciones (nunca por encima del resumen), de forma identica en Streamlit, Markdown, HTML y PDF (`insert_generation_status_message`). El detalle numerico completo queda en un expander tecnico cerrado por defecto ("Control tecnico del texto generado por IA"), sin precision/recall del propio detector ni rutas de scripts.
- **Sistema de recomendacion**: Ollama redacta unicamente la seccion final de recomendaciones ("Recomendaciones generadas mediante IA local (Ollama)") a partir de evidencias ya calculadas (progreso, intentos, calidad de soluciones, niveles a revisar); no recibe datos de clustering ni redacta ninguna otra parte del informe. Cualquier titulo o subtitulo que el modelo anada se descarta (`sanitize_llm_recommendations`), asi que no puede crear nuevas secciones en el documento. El prompt tambien pide explicitamente no mencionar perfiles/patrones/clusteres/centroides/silhouette, y no repetir las cifras generales que ya aparecen en el resumen del informe (puede citar cifras de un nivel/bloque concreto y nombres de nivel con numeros). Si la respuesta menciona clustering igualmente (`contains_unjustified_clustering_reference`) o repite cifras del resumen (`contains_repeated_summary_figures`) -ambas son busquedas de palabras clave/cifras, no una validacion semantica-, se descarta y se usa el respaldo determinista de recomendaciones.
- **Explicabilidad**: cada recomendacion se vincula con evidencias calculadas, como intentos, tasas de exito, medias de clase o niveles pendientes.
- **Generacion local con LLM (metricas deterministas + recomendaciones)**: todas las cifras, listas y textos factuales de cada seccion del informe (progreso, fluidez, intentos por nivel, bloques, niveles con mas repeticion, calidad de soluciones, señal de apoyo, priorizacion para la revision docente) los inserta siempre el motor determinista (`GLOBAL_REPORT_SECTIONS`/`render_deterministic_markdown`, `_individual_report_sections`/`render_deterministic_individual_markdown` en `src/xapi_report.py`). Ollama nunca escribe esas cifras ni decide si existen: su unico encargo es la seccion de recomendaciones.
- **Informe tecnico consolidado para tutores** (`outputs/informe_tecnico_analisis.md/.html/.pdf`, generado por `run_pipeline.py` via `src/technical_report.py`): reune, en un documento aparte del localhost docente, todo lo que se retiro de la interfaz principal (descripcion del conjunto de datos, clustering con centroides y silhouette, robustez del clustering, PCA, sensibilidad de la señal de apoyo, modelo experimental de sesiones, evaluacion sintetica del detector de fidelidad con precision/recall/F1, reproducibilidad y conclusiones tecnicas). No recalcula nada: se construye a partir de los artefactos que el propio pipeline ya escribe en `outputs/`. No se enlaza de forma destacada desde el uso normal de la aplicacion.

## Requisitos

El proyecto se ha desarrollado y probado con Python 3.11 en Windows. Las
dependencias estan separadas en dos archivos:

- `requirements.txt`: dependencias de EJECUCION (`app.py`, `run_pipeline.py`,
  `src/`, `scripts/`, notebook). Es el cierre transitivo real de las
  dependencias directas (`numpy`, `pandas`, `scipy`, `scikit-learn`,
  `matplotlib`, `requests`, `streamlit`), calculado con `importlib.metadata`
  a partir del entorno instalado, no un `pip freeze` completo de la maquina.
- `requirements-dev.txt`: dependencias adicionales de DESARROLLO (`pytest`,
  `pytest-cov`, Jupyter/JupyterLab, `nbconvert`, `nbformat`, `ipykernel`).

Para instalar el entorno completo (ejecucion + desarrollo):

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
```

Si solo se necesita ejecutar la app o el pipeline (sin tests ni notebook),
basta con:

```bash
pip install -r requirements.txt
```

## Configuracion centralizada

Todos los parametros con efecto en los resultados numericos (semilla,
repeticiones de bootstrap/permutaciones/Monte Carlo, rango del umbral,
parametros del clustering, modelo y opciones de Ollama) estan definidos en
un unico sitio, `src/config.py`, como un `PipelineConfig` inmutable:

```python
from src.config import DEFAULT_CONFIG, FAST_CONFIG

DEFAULT_CONFIG.seed            # 42 - semilla global
DEFAULT_CONFIG.n_bootstrap      # 2000
DEFAULT_CONFIG.n_permutations   # 500
DEFAULT_CONFIG.n_monte_carlo    # 2000
DEFAULT_CONFIG.ollama_model     # "llama3:latest"
```

`app.py`, `run_pipeline.py` y los scripts de `scripts/` importan estos
valores en lugar de definir constantes propias, de forma que un mismo
parametro no puede quedar desincronizado entre el notebook, la app y los
scripts. `FAST_CONFIG` reduce las repeticiones (bootstrap, permutaciones,
Monte Carlo, perturbaciones de clustering) para comprobaciones rapidas; no
reproduce las cifras oficiales, solo sirve para validar que el pipeline
completo se ejecuta sin errores.

## Pipeline reproducible de extremo a extremo (`run_pipeline.py`)

`run_pipeline.py`, en la raiz del proyecto, es el punto de entrada unico que
ejecuta en orden las diez etapas deterministicas del proyecto (carga y
validacion, reconstruccion de intentos/sesiones, agregaciones, señal de
apoyo AHP, arbol sustituto, modelo de sesion LOSO, clustering, sensibilidad
y robustez, evaluacion del detector de fidelidad del LLM, artefactos
principales) y escribe todos los artefactos en `--output-dir` (por defecto
`outputs/`), junto con un manifiesto de ejecucion y un informe de entorno.

```bash
# Pipeline completo con los parametros oficiales (varios minutos; usa Ollama si esta disponible)
python run_pipeline.py

# Comprobacion rapida (menos repeticiones, no reproduce las cifras oficiales)
python run_pipeline.py --fast

# Sin intentar generar el informe con Ollama (usa siempre el informe determinista)
python run_pipeline.py --skip-llm

# Otros datos de entrada u otra carpeta de salida
python run_pipeline.py --input otra_ruta.json --output-dir otra_carpeta

# Ajustar semilla o repeticiones puntualmente
python run_pipeline.py --seed 7 --n-bootstrap 500 --n-permutations 200
```

`run_pipeline.py` no requiere que Ollama este activo: si no esta disponible
(o se pasa `--skip-llm`), simplemente omite el informe con IA y usa el
informe calculado con reglas, sin que la ejecucion falle. Tampoco levanta la
app de Streamlit.

Artefactos que genera siempre en `--output-dir`:

- `run_manifest.json`: fecha y hora, estado (`ok`/`error`), duracion,
  archivo de entrada y su hash SHA-256, todos los parametros usados,
  informacion del entorno (Python, sistema operativo, versiones de
  paquetes), etapas completadas, artefactos generados, hash de cada
  artefacto numerico principal, informacion de Ollama y un resumen de los
  resultados clave (exactitud del modelo de sesion por modelo, `k` del
  clustering, F1 del detector de fidelidad).
- `environment_info.json`: version de Python, sistema operativo,
  arquitectura, versiones de los paquetes principales y disponibilidad y
  version/digest del modelo de Ollama detectado en el momento de la
  ejecucion.
- `informe_global_clase.md` / `.html`: informe determinista de clase
  (nombre estable, se sobrescribe en cada ejecucion).
- `informe_global_clase_llm.md`: solo si Ollama esta disponible y no se usa
  `--skip-llm`.
- Los artefactos de las etapas 3 a 9 (agregaciones, desviaciones de
  navegacion, señal de apoyo, arbol sustituto, evaluacion del modelo de
  sesion, clustering, sensibilidad de pesos/umbral, matriz de coasignacion,
  evaluacion del detector de fidelidad), en los mismos formatos que
  generaban previamente los scripts individuales
  (`scripts/run_sensitivity_analysis.py`, `scripts/evaluate_session_model.py`,
  `scripts/evaluate_fidelity_checker.py`), que `run_pipeline.py` reutiliza
  internamente en vez de duplicar su logica. Las desviaciones de navegacion
  (`navegacion_transiciones.csv`, `navegacion_resumen_alumno.csv`,
  `navegacion_niveles_omitidos.csv`) son nuevas de la fase P2.1.

Tambien puede invocarse como `python -m scripts.run_pipeline` (modulo
puente en `scripts/run_pipeline.py`, mismo comportamiento).

### Que se versiona de `outputs/` en este repositorio

`outputs/` es la carpeta donde `run_pipeline.py` y la aplicacion de
Streamlit escriben sus resultados (metricas, informes, manifiesto de
reproducibilidad, artefactos de sensibilidad/clustering, etc.). **En esta
version publica del repositorio, `outputs/` no esta versionado en
absoluto**: `.gitignore` la excluye por completo, porque su contenido se
deriva de las trazas educativas cargadas (identificadores de alumno,
aunque pseudonimizados, ligados a resultados individuales) y no debe
distribuirse junto con el codigo.

Para obtener estos artefactos en local:
- ejecutando `python run_pipeline.py` sobre un JSONL propio, que escribe
  el informe global determinista, el informe tecnico consolidado y todos
  los artefactos numericos (manifiesto, entorno, sensibilidad, clustering,
  modelo de sesion, etc.);
- o generando un informe individual o global desde la app de Streamlit,
  con la opcion "Guardar copia en outputs/" activa.

No se distribuye ningun ejemplo de `outputs/` con este repositorio (ni
informes de muestra, ni manifiestos, ni artefactos numericos): todos se
generan bajo demanda a partir de datos propios.

### Reproducibilidad numerica: alcance y limites

Con la misma semilla, todos los artefactos numericos listados en
`run_manifest.json -> hashes_artefactos_numericos` son identicos entre
ejecuciones (mismo hash SHA-256): agregaciones, señal de apoyo, arbol
sustituto, modelo de sesion, asignacion y coasignacion del clustering,
sensibilidad de pesos y de umbral, y evaluacion del detector de fidelidad.
Esto se comprueba automaticamente con:

```bash
python scripts/check_pipeline_reproducibility.py          # rapido (FAST_CONFIG)
python scripts/check_pipeline_reproducibility.py --full    # parametros oficiales, mas lento
```

El script ejecuta el pipeline dos veces con la misma semilla y compara los
hashes (deben coincidir), y dos veces con semillas distintas para comprobar
que los componentes SIN aleatoriedad (agregaciones, señal de apoyo,
sensibilidad del umbral, detector de fidelidad) no cambian con la semilla,
mientras que los componentes con algun proceso aleatorio (arbol sustituto,
modelo de sesion, clustering, sensibilidad de pesos/clustering) pueden
cambiar. Usa siempre `--skip-llm` internamente para no depender de Ollama.

Lo que **no** esta cubierto por esta reproducibilidad numerica:

- **El texto redactado por el LLM** (`informe_global_clase_llm.md`): aunque
  se fija `seed` y `temperature=0.0` en la llamada a Ollama, la
  reproducibilidad exacta del texto generado depende tambien de la version
  del motor de inferencia y del hardware, y no esta garantizada entre
  maquinas o actualizaciones de Ollama. Lo que si es estable y se verifica
  en cada ejecucion es que las cifras que aparecen en el texto coincidan con
  las metricas calculadas (`check_llm_report_fidelity`).
- El **modelo de Ollama en si** no forma parte del repositorio (los modelos
  de Ollama pesan varios GB) y debe descargarse aparte en cada maquina;
  `environment_info.json` registra el digest exacto del modelo detectado
  para poder comprobar despues si dos ejecuciones usaron el mismo modelo.
- Los graficos PNG y los PDF no se comparan byte a byte (dependen de
  version de `matplotlib`/render de fuentes); la comprobacion se hace sobre
  los datos numericos subyacentes, no sobre la imagen.

## Ollama: modelo, version y reproducibilidad

Por defecto el proyecto usa el modelo fijado en `src/config.py`:

```text
llama3:latest
```

en la API local:

```text
http://localhost:11434/api/generate
```

Antes de generar informes con IA es necesario tener Ollama activo y el
modelo descargado:

```bash
ollama run llama3
```

`src/environment.get_ollama_environment_info()` consulta en tiempo de
ejecucion (best-effort, nunca lanza excepcion si Ollama no esta disponible)
la version de Ollama, si el modelo configurado esta presente, su digest y
sus parametros (numero de parametros, cuantizacion). Esta informacion queda
registrada en `environment_info.json` y en `run_manifest.json` en cada
ejecucion del pipeline, de forma que sea posible saber, a posteriori, con
que version exacta de Ollama y de modelo se genero un informe concreto.

Para ejecutar el proyecto sin Ollama instalado (por ejemplo, en una maquina
de verificacion sin GPU ni el modelo descargado), usar `--skip-llm`: todas
las etapas numericas se ejecutan igual y solo se omite el informe con IA,
sustituido siempre por el informe calculado con reglas.

### Configuracion mediante variables de entorno

`app.py` resuelve la configuracion de Ollama en cada ejecucion mediante
`src/ollama_runtime.get_ollama_runtime_config()`, que lee (todas opcionales;
ver `.env.example`):

| Variable | Valor por defecto | Efecto |
|---|---|---|
| `OLLAMA_MODEL` | `llama3:latest` | Modelo a usar. |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Servidor Ollama (local o remoto). |
| `OLLAMA_MIN_AVAILABLE_RAM_GB` | `6` | Umbral minimo de memoria disponible para intentar generar con un servidor LOCAL. No se aplica a servidores remotos. |
| `OLLAMA_KEEP_ALIVE` | `0` | Valor de `keep_alive` enviado a la API (0 descarga el modelo tras cada llamada; tambien admite duraciones como `10m`). |

Un valor invalido en cualquiera de ellas (texto no numerico, umbral
negativo, formato de `keep_alive` no reconocido) nunca interrumpe la
aplicacion: se sustituye por su valor por defecto y la incidencia queda
registrada internamente (nunca se muestra al profesorado).

Antes de cada llamada a Ollama, la aplicacion comprueba la memoria
disponible del sistema (`psutil`, no solo memoria libre) **unicamente**
cuando `OLLAMA_BASE_URL` apunta a la propia maquina (`localhost`,
`127.0.0.1`, `::1` o el nombre de host local); si la memoria disponible esta
por debajo del umbral configurado, se usa directamente la recomendacion de
respaldo de ese candidato, sin intentar cargar el modelo. Con un servidor
remoto, esta comprobacion no se aplica: la memoria de este equipo no
condiciona la generacion.

`OLLAMA_KEEP_ALIVE=0` (valor por defecto) hace que Ollama descargue el
modelo de memoria justo despues de cada llamada, evitando que quede
residente entre los distintos candidatos de una misma generacion. Esto
reduce el uso de memoria ACUMULADO entre llamadas sucesivas, pero no reduce
el pico de memoria mientras una generacion esta activa: por eso la
comprobacion previa de recursos descrita arriba sigue siendo necesaria. En
un servidor remoto, el efecto de `keep_alive` se produce en la memoria de
ese servidor, no en la de este equipo.

### Evaluacion y seleccion del modelo local

Antes de fijar `llama3:latest` como modelo por defecto se evaluaron, con el
mismo prompt, los mismos `RecommendationCandidate` y el mismo validador de
produccion, dos alternativas mas ligeras en RAM: `qwen2.5:3b-instruct` y una
cuantizacion mas agresiva de la misma familia, `llama3:8b-instruct-q2_K`. El
detalle metodologico completo (criterios, resultados por candidato y
limitaciones de hardware) esta en el informe tecnico
(`outputs/informe_tecnico_analisis.md`, seccion "Evaluacion y seleccion del
modelo local"); en resumen:

- **`llama3:latest`** obtuvo la mejor calidad relativa de redaccion en las
  pruebas realizadas, una vez adoptada la generacion independiente por
  candidato (que redujo claramente la confusion entre entidades observada
  con el flujo conjunto anterior). Su limitacion es el consumo de memoria:
  en el equipo de desarrollo (15,65 GB de RAM), un piloto con `keep_alive=0`
  observo un minimo de 0,92 GB libres durante una generacion activa. Se
  mantiene como modelo por defecto condicionado a disponer de recursos
  suficientes (ver umbral `OLLAMA_MIN_AVAILABLE_RAM_GB` y la opcion de
  servidor remoto mas abajo).
- **`qwen2.5:3b-instruct`** consume menos RAM y es mas rapido, pero en la
  evaluacion con el prompt y el validador de produccion solo 1 de 10
  recomendaciones resulto realmente valida tras la revision manual
  (omision de entidades y de evidencia, copia literal de etiquetas del
  prompt). Se descarto por calidad insuficiente.
- **`llama3:8b-instruct-q2_K`** (~3,2 GB en disco) redujo el pico de memoria
  frente a `llama3:latest` pero sin superar el umbral de seguridad (minimo
  observado: 1,37 GB), y ademas respondio en ingles en el unico piloto
  realizado. Se descarto por memoria insuficiente y por esa degradacion
  linguistica.

Estos resultados corresponden a un unico equipo de desarrollo y a un numero
reducido de pruebas: no puede garantizarse que se repitan en otro hardware,
y no se afirma que ninguna familia de modelos sea mejor en terminos
generales.

### Ejecutar Ollama en otro equipo

Cuando la memoria de este portatil sea insuficiente para `llama3:latest`,
`OLLAMA_BASE_URL` puede apuntar a otro ordenador de la red o a un servidor
privado compatible con la API de Ollama (por ejemplo,
`http://192.168.1.50:11434`), en vez de instalar Ollama en esta maquina.
Esto permite usar `llama3:latest` con mas memoria disponible sin modificar
la logica analitica ni enviar los datos a ningun proveedor externo: el
servidor remoto recibe exactamente el mismo prompt, los mismos
`RecommendationCandidate`, el mismo validador, el mismo reintento y el mismo
respaldo que un servidor local. La comprobacion de memoria local
(`OLLAMA_MIN_AVAILABLE_RAM_GB`) no se aplica en ese caso.

La seguridad de red (firewall, autenticacion, exposicion del puerto,
configuracion del servidor Ollama remoto) es responsabilidad del entorno de
despliegue y queda fuera del alcance de este prototipo: no se recomienda
exponer un servidor Ollama directamente a Internet.

## Tests

El nucleo deterministico (reconstruccion de intentos y sesiones, calidad,
agregaciones, AHP), el pipeline reproducible (`run_pipeline.py`,
`src/config.py`, `src/environment.py`) y las utilidades de evaluacion
tienen tests con `pytest`. Instalar las dependencias de desarrollo y
ejecutar:

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -q
```

Cobertura opcional:

```bash
pytest --cov=src -q
```

### Resultado de los tests en este repositorio publico

Durante el desarrollo, con las trazas reales disponibles en local, la suite
completa alcanzo 943 passed / 0 failed. Ese numero corresponde a una
ejecucion interna, con datos que no se distribuyen aqui, y no es reproducible
tal cual con este repositorio.

Este repositorio publico no distribuye `data/raw/traces.json` por privacidad
(ver seccion "Datos"). Los tests que necesitan explicitamente ese archivo
(la muestra original de 8 alumnos y las vistas de Streamlit que generan un
informe con los datos por defecto) se omiten automaticamente
(`SKIPPED`, motivo `requires private Articoding trace dataset, not
distributed in the public repository`) cuando el fichero no esta presente,
en vez de fallar. El resto de la suite (independiente de esos datos) se
ejecuta y pasa con normalidad. Si aportas tu propio `data/raw/traces.json`,
esos tests vuelven a ejecutarse.

## Ejecucion

Abrir Jupyter Lab:

```bash
jupyter lab
```

Despues ejecutar el notebook:

```text
notebooks/01_exploracion_xapi.ipynb
```

## Interfaz web para informes

El proyecto incluye una app web en Streamlit para generar informes docentes sin tener que revisar manualmente las salidas del notebook.

Para abrirla:

```bash
streamlit run app.py
```

La app permite:

- usar el archivo local `data/raw/traces.json`
- cargar otro archivo xAPI en formato JSON Lines
- ver qué dataset esta activo en cada momento (archivo, alumnos detectados y numero de statements cargados)
- seleccionar el alumno del informe individual de una lista desplegable con los alumnos detectados en el dataset activo (con un campo manual como alternativa)
- generar el informe global de la clase
- generar informes individuales por alumno
- visualizar el contenido del informe (texto Markdown) en el navegador
- descargar el informe como PDF
- descargar todos los informes individuales generados como un ZIP de PDFs
- guardar una copia en la carpeta `outputs/`

Al cambiar el dataset activo (otro archivo subido, u otro contenido con el mismo nombre), los informes generados con el dataset anterior se limpian de la pantalla, para que no quede un informe antiguo mostrado junto a datos nuevos.

El archivo PDF se descarga directamente desde la app (`st.download_button`). El Markdown y el HTML del informe se generan siempre, pero la interfaz de Streamlit no ofrece un boton de descarga propio para ellos: el Markdown puede consultarse en un expansor de la propia pagina, y el HTML solo se escribe a disco al ejecutar `run_pipeline.py` desde la linea de comandos.

## Generacion de informes con LLM local

El notebook, la app web y `run_pipeline.py` incluyen funciones para generar
informes docentes usando Ollama en local (ver "Ollama: modelo, version y
reproducibilidad" mas arriba para el modelo por defecto, la API esperada y
como ejecutar el proyecto sin Ollama instalado).

## Ejecucion en otro equipo

El proyecto no depende de rutas absolutas, nombres de usuario ni
configuracion propia de un unico equipo: toda ruta se calcula relativa a la
raiz del proyecto (`src/config.py`) y la configuracion de Ollama se lee de
variables de entorno (ver mas arriba). Para clonar el proyecto y ponerlo en
marcha en otro ordenador:

1. **Python**: version 3.11 (la misma con la que se ha desarrollado y
   probado el proyecto).
2. **Entorno virtual**:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```
3. **Dependencias**:
   ```bash
   pip install -r requirements.txt -r requirements-dev.txt
   ```
4. **Variables de entorno** (todas opcionales; copiar `.env.example` como
   `.env` y ajustar, o exportarlas directamente en la sesion de la
   terminal): `OLLAMA_MODEL`, `OLLAMA_BASE_URL`,
   `OLLAMA_MIN_AVAILABLE_RAM_GB`, `OLLAMA_KEEP_ALIVE` (ver la tabla en
   "Ollama: modelo, version y reproducibilidad"). Sin `.env`, ni ninguna de
   estas variables definida, la aplicacion usa sus valores por defecto.
5. **Tests**:
   ```bash
   pytest -q
   ```
6. **Aplicacion Streamlit**:
   ```bash
   streamlit run app.py
   ```
7. **Ollama** (solo si se quiere generar texto con IA local; la aplicacion
   funciona igualmente sin el, con el informe calculado con reglas):
   instalar desde [ollama.com](https://ollama.com) y comprobar que el
   servicio esta activo (`ollama serve`, o el servicio que arranca
   automaticamente segun el sistema operativo).
8. **Modelo**: descargar el modelo configurado (por defecto,
   `llama3:latest`):
   ```bash
   ollama pull llama3:latest
   ```
9. **Servidor Ollama en otro equipo** (opcional): si este ordenador no tiene
   memoria suficiente, `OLLAMA_BASE_URL` puede apuntar a otro equipo de la
   red con Ollama instalado (ver "Ejecutar Ollama en otro equipo" mas
   arriba), sin cambiar nada mas de la configuracion.
10. **Sin Ollama disponible o sin recursos suficientes**: la aplicacion no
    falla ni bloquea la generacion del informe. Si no se activa "Usar IA
    local para redactar", el informe se genera siempre con metricas y
    reglas deterministas. Si se activa pero Ollama no esta disponible, no
    responde a tiempo, o la memoria local es insuficiente, cada
    recomendacion afectada usa su respaldo determinista individual (ver
    "Generacion de informes con LLM local"), y la aplicacion muestra un
    aviso breve en lenguaje docente explicando que se han usado
    recomendaciones de respaldo, sin tecnicismos ni datos internos.

## Resultados esperados

El analisis permite obtener:

- resumen global de la clase
- metricas individuales por alumno
- niveles que requieren mas intentos o repeticion
- bloques con mejor o peor rendimiento
- evidencias docentes trazables (hecho observado, contexto pedagogico y limitacion de interpretacion) y recomendaciones deterministas basadas en ellas
- clustering exploratorio de alumnos (analisis tecnico interno; no se presenta al profesorado como perfil de aprendizaje)
- senales orientativas de posible apoyo educativo
- puntuacion ponderada de apoyo e importancia de variables en un modelo experimental por alumno y en un modelo experimental por sesion
- analisis descriptivo de las transiciones entre niveles (avance consecutivo, transiciones hacia un nivel posterior no consecutivo, vuelta a un nivel anterior, reintentos consecutivos, revisitas) y rachas de reintento
- tabla unica de "Priorizacion para la revision docente" (identificador pseudonimizado, puntuacion continua, estado priorizado/no priorizado e indicadores deterministas), sin categorias de "buen rendimiento" ni perfiles
- recomendaciones docentes explicables
- prompts e informes docentes automaticos con IA local
- verificacion automatica de las cifras y la legibilidad del texto generado por IA

## Estado del proyecto

Actualmente el proyecto esta organizado como un prototipo analitico con una aplicacion web en Streamlit y funciones reutilizables en `src/`.

Los modulos principales contienen la logica de:

- carga y limpieza de datos (`src/xapi_report.py`)
- reconstruccion de intentos y de soluciones Blockly (`src/xapi_report.py`, `src/solution_reconstruction.py`)
- calculo de metricas (`src/xapi_report.py`)
- evidencias docentes trazables y recomendaciones deterministas (`src/teacher_evidence.py`, `src/teacher_recommendations.py`), el nucleo docente del sistema
- clustering exploratorio (analisis tecnico interno, no expuesto al profesorado)
- senal orientativa de apoyo (tabla unica de priorizacion, sin categoria opuesta de "buen rendimiento")
- generacion de informes
- exportacion de resultados

## Limitaciones y consideraciones eticas

El conjunto de datos de ejemplo (`data/raw/traces.json`) contiene un numero reducido de alumnos y sesiones. Por eso todas las capas de IA del proyecto (clustering, senal de apoyo, modelos experimentales por alumno y por sesion) se presentan como demostradores metodologicos, no como predicciones validadas ni diagnosticos. Los modelos experimentales se validan con protocolos que evitan la fuga de informacion entre datos del mismo alumno (validacion cruzada estratificada y Leave-One-Student-Out), pero con este tamano de muestra los resultados no son generalizables.

Los identificadores de alumno son codigos pseudonimizados. Al tratarse de datos de menores, su uso debe seguir las politicas de proteccion de datos del centro (RGPD / LOPDGDD) y limitarse a personal docente autorizado. La cantidad de actividad registrada varia entre alumnos, lo que puede sesgar las comparaciones directas entre ellos.

El texto redactado con IA local se contrasta automaticamente frente a las metricas calculadas mediante una comprobacion heuristica de cifras (`check_llm_report_fidelity` en `src/xapi_report.py`), pero esa verificacion no es una garantia semantica completa y no sustituye la revision docente antes de compartir un informe.

## Notas

Algunos textos procedentes de las trazas pueden presentar problemas de codificacion de caracteres. Conviene revisar la codificacion antes de utilizar contenido textual en informes finales.
