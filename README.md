# TFM Articoding — análisis de trazas xAPI y soluciones Blockly

Repositorio asociado al Trabajo de Fin de Máster:

**De trazas xAPI y soluciones Blockly a evidencias docentes trazables en Articoding**

Máster Universitario en Inteligencia Artificial  
Universidad Complutense de Madrid  
Curso 2025 – 2026

## Descripción

Este proyecto desarrolla un sistema para transformar trazas xAPI y soluciones Blockly procedentes de Articoding en información orientada a la revisión docente.

El sistema reconstruye intentos y sesiones, asocia las soluciones Blockly disponibles, analiza la evolución de las soluciones entre intentos y los reintentos posteriores al éxito, contextualiza los resultados mediante información pedagógica de Articoding y genera evidencias docentes trazables y recomendaciones prudentes.

La salida principal del sistema es determinista. Los componentes de aprendizaje automático y generación de lenguaje natural se utilizan únicamente como elementos complementarios o experimentales.

El objetivo no es diagnosticar dificultades de aprendizaje, inferir comprensión o intención del alumnado ni sustituir el criterio del profesorado, sino facilitar la revisión de información observable y trazable.

---

## Funcionalidades principales

El sistema incluye:

- carga y validación de trazas xAPI normalizadas;
- reconstrucción de intentos y sesiones;
- asociación de intentos con snapshots de soluciones Blockly;
- tratamiento explícito de datos ausentes, incompletos o ambiguos;
- cálculo de indicadores descriptivos de progreso, repetición de intentos, éxito al primer intento y niveles pendientes;
- análisis de navegación entre niveles;
- análisis de reintentos posteriores al primer éxito;
- comparación estructural entre soluciones consecutivas de un mismo alumno;
- contextualización mediante el catálogo pedagógico de Articoding;
- generación de evidencias docentes trazables;
- generación determinista de recomendaciones docentes;
- señal de apoyo multicriterio mediante AHP;
- análisis exploratorios de clustering, sensibilidad y estabilidad;
- modelo retrospectivo experimental a nivel de sesión;
- componente opcional de lenguaje natural mediante Ollama;
- informes individuales y globales;
- aplicación web desarrollada con Streamlit;
- generación de informes PDF;
- pipeline reproducible desde datos previamente normalizados;
- pruebas automatizadas.

---

## Arquitectura general

El flujo principal puede resumirse en:

1. **Normalización previa de la exportación**
2. **Carga y validación**
3. **Reconstrucción de intentos, sesiones y soluciones**
4. **Análisis de comportamiento y evolución de soluciones**
5. **Contextualización pedagógica**
6. **Construcción de evidencias**
7. **Generación de recomendaciones**
8. **Informes y aplicación Streamlit**

### Normalización previa

Las exportaciones originales de SIMVA pueden presentar diferencias de formato.

El script:

`/scripts/normalize_simva_export.py`

permite convertirlas a un formato JSON Lines homogéneo y normalizar el identificador del actor.

Esta normalización es **previa y externa al pipeline reproducible**.

Por tanto, `run_pipeline.py` parte de un archivo JSONL que ya ha sido normalizado.

---

## Datos

El formato de entrada esperado por el pipeline es JSON Lines, con un evento xAPI por línea.

La ruta convencional utilizada por el proyecto es:

```text
data/raw/traces.json
```

Los datos educativos reales utilizados durante el desarrollo **no se distribuyen en este repositorio**.

La carpeta de datos brutos está excluida del control de versiones para evitar publicar trazas educativas o identificadores de alumnado.

Para ejecutar el sistema es necesario proporcionar una exportación propia compatible y, cuando sea necesario, normalizarla previamente.

### Alcance de los datos utilizados en el TFM

La evaluación descrita en la memoria distingue varios conjuntos:

| Conjunto | Alumnos | Statements | Alcance |
|---|---:|---:|---|
| Muestra original | 8 | 16.121 | Pipeline funcional completo |
| Muestra adicional | 16 | 14.670 | Pipeline funcional completo |
| Muestra combinada | 24 | 30.791 | Pipeline funcional completo |
| Corpus histórico auditado | 301 | 266.673 | Normalización y validación estructural |

El corpus de 301 alumnos **no se procesó mediante toda la cadena funcional**. Se utilizó para comprobar la capacidad de normalización y validación estructural sobre un volumen de datos mayor.

---

## Reconstrucción de intentos y soluciones

El repositorio mantiene dos vías de reconstrucción de intentos con finalidades diferentes.

### Vía de métricas

Se utiliza para indicadores agregados y determinados componentes complementarios.

### Vía de evidencias y soluciones

Realiza una reconstrucción más estricta y conserva explícitamente el estado de asociación entre cada intento y su solución.

Los estados posibles son:

- `matched`
- `missing_solution`
- `multiple_completed`
- `incomplete`
- `orphan_completed`
- `ambiguous`

Estos estados son exclusivamente técnicos.

Por ejemplo, `matched` significa que se ha podido asociar técnicamente una solución con un intento. No significa que la solución sea correcta ni que demuestre comprensión del contenido.

La coexistencia de ambas vías constituye un aspecto pendiente de consolidación técnica.

---

## Análisis de soluciones Blockly

Cuando existen soluciones interpretables en dos intentos consecutivos del mismo alumno y nivel, el sistema compara su estructura.

La comparación puede identificar:

- ausencia de cambio;
- modificación de contenido;
- adición o eliminación de bloques;
- reorganización estructural;
- modificación de estructuras de control;
- combinación de varios tipos de cambio;
- comparación no disponible.

Estas comparaciones son estructurales.

El sistema **no determina equivalencia semántica entre programas**, no compara automáticamente la solución del alumno con el solucionario y no utiliza estas diferencias como diagnóstico de errores conceptuales.

---

## Evidencias docentes

Las evidencias constituyen una de las principales salidas del sistema.

Cada evidencia separa tres elementos:

**Hecho observable + contexto pedagógico + limitación interpretativa**

De esta forma se mantiene explícita la diferencia entre lo que aparece en las trazas y lo que no puede concluirse a partir de ellas.

Entre los tipos de evidencia implementados se encuentran:

- cambios inmediatamente anteriores al primer éxito;
- repetición de una solución;
- comparaciones no disponibles;
- mejoras medibles tras volver a jugar un nivel ya superado;
- reintentos posteriores al éxito;
- cambios de solución posteriores al éxito.

Las evidencias mantienen información suficiente para rastrear su origen dentro de las estructuras reconstruidas.

---

## Recomendaciones docentes

### Recomendaciones deterministas

La salida docente principal utiliza reglas deterministas que convierten las evidencias seleccionadas en propuestas concretas de revisión.

Estas recomendaciones:

- están vinculadas a hechos observables;
- utilizan plantillas controladas;
- no atribuyen automáticamente causas, intención o comprensión;
- no sustituyen el criterio docente;
- pueden generarse sin ningún modelo de lenguaje.

### Dos vías de recomendación

Actualmente existen dos mecanismos diferentes:

1. las recomendaciones deterministas construidas desde la capa de evidencias;
2. los `recommendation_candidates`, generados mediante una vía paralela y utilizados exclusivamente cuando se activa el componente de lenguaje natural.

El modelo de lenguaje no reescribe directamente las recomendaciones deterministas de la primera vía.

La coexistencia de ambos mecanismos se documenta como un aspecto pendiente de consolidación.

---

## Señal de apoyo mediante AHP

El sistema incorpora una señal multicriterio destinada a ayudar a priorizar la revisión docente.

Utiliza cuatro criterios:

| Criterio | Peso |
|---|---:|
| Progreso bajo respecto al grupo | 0,356 |
| Muchos intentos respecto al grupo | 0,326 |
| Fluidez baja respecto al grupo | 0,194 |
| Niveles pendientes | 0,124 |

El umbral utilizado es `0.50`.

Los criterios dependen del grupo cargado y no deben interpretarse como umbrales pedagógicos absolutos.

La señal AHP:

- no constituye una predicción;
- no diagnostica dificultad;
- no determina si una evidencia o recomendación existe;
- únicamente aporta información complementaria de priorización.

La aplicación permite utilizar los pesos recomendados o definir pesos personalizados, que posteriormente se normalizan.

---

## Componentes complementarios y experimentales

### Árbol sustituto

Se utiliza para aproximar de forma interpretable la regla de la señal AHP.

No es un predictor del aprendizaje ni interviene en las recomendaciones.

### Clustering

Se utiliza K-Means como análisis exploratorio de similitud entre alumnos a partir de indicadores agregados.

El clustering:

- no genera perfiles pedagógicos;
- no interviene en las evidencias;
- no interviene en las recomendaciones;
- no se muestra en la interfaz docente de Streamlit;
- se conserva únicamente como análisis técnico.

### Sensibilidad y estabilidad

El pipeline incluye análisis sobre:

- variaciones de los pesos AHP;
- sensibilidad al umbral;
- estabilidad del clustering frente a semillas y perturbaciones;
- Leave-One-Student-Out;
- PCA;
- comparación con clustering jerárquico.

Estos resultados son exploratorios y corresponden a la muestra sobre la que fueron calculados.

### Modelo retrospectivo de sesión

El proyecto incorpora un modelo experimental que utiliza sesiones ya finalizadas como unidad de análisis.

Su finalidad es metodológica y retrospectiva.

No constituye una alerta temprana ni un sistema de predicción desplegado y no interviene en la generación de informes docentes.

---

## Componente opcional de lenguaje natural

El sistema permite utilizar un modelo local mediante Ollama para reformular determinadas recomendaciones.

Este componente es opcional.

Por defecto, el sistema puede funcionar completamente mediante las salidas deterministas.

El modelo configurado por defecto es:

```text
llama3:latest
```

La aplicación Streamlit permite modificar la configuración de Ollama mediante variables de entorno.

El pipeline por línea de comandos utiliza la configuración central del proyecto.

### Alcance del LLM

El modelo:

- no calcula métricas;
- no reconstruye intentos;
- no genera evidencias;
- no decide qué alumnos requieren revisión;
- no recibe información del clustering;
- no modifica el resto del informe.

Su intervención se limita al texto del bloque de recomendaciones cuando esta opción está activada.

### Validación y respaldo

La generación por candidato se valida automáticamente.

Entre otras comprobaciones se controla:

- longitud;
- estructura de la respuesta;
- conservación de las cifras autorizadas;
- ausencia de determinados patrones no permitidos.

Si una respuesta no supera la validación o el modelo no está disponible, se utiliza un texto determinista de respaldo.

Por tanto, la disponibilidad del modelo de lenguaje nunca es necesaria para generar un informe completo.

---

## Aplicación Streamlit

La interfaz web se inicia mediante:

```bash
streamlit run app.py
```

La aplicación permite:

- utilizar un archivo local de trazas;
- cargar un archivo JSONL alternativo;
- comprobar qué conjunto de datos está activo;
- generar un informe global;
- seleccionar un alumno y generar su informe individual;
- generar todos los informes individuales;
- consultar métricas y evidencias;
- utilizar los pesos AHP recomendados o personalizarlos;
- activar opcionalmente la generación mediante LLM;
- consultar el informe completo en la interfaz;
- descargar informes en PDF;
- descargar un ZIP con los informes individuales;
- guardar copias de los resultados en `outputs/`.

El clustering no se muestra en ninguna vista de Streamlit.

Markdown y HTML se utilizan como representaciones internas/generadas del informe, pero la interfaz ofrece descarga directa únicamente de PDF y del ZIP de informes individuales.

---

## Informes

El sistema genera dos salidas docentes principales:

### Informe individual

Incluye, según la información disponible:

- resumen del recorrido;
- sesiones registradas;
- niveles seleccionados para revisión;
- evidencias del proceso;
- progreso observado;
- cambios posteriores al éxito;
- comparación con la clase;
- orientación para la revisión;
- limitaciones;
- recomendaciones;
- nota metodológica.

### Informe global

Incluye:

- resumen del grupo;
- categorías y niveles seleccionados para revisión;
- patrones grupales;
- progreso observado;
- ejemplos;
- calidad de soluciones;
- priorización;
- limitaciones;
- recomendaciones;
- nota metodológica.

La selección de información utiliza límites explícitos para evitar presentar al profesorado todo el volumen de resultados disponible.

---

## Pipeline reproducible desde el JSONL normalizado

El punto de entrada principal es:

```bash
python run_pipeline.py
```

Ejecución rápida para comprobaciones:

```bash
python run_pipeline.py --fast
```

Ejecución sin utilizar el componente de lenguaje natural:

```bash
python run_pipeline.py --skip-llm
```

También pueden especificarse otros datos de entrada y otra carpeta de salida mediante los argumentos disponibles en el script.

El pipeline parte siempre de un JSONL previamente normalizado.

La normalización original de una exportación SIMVA no forma parte de esta ejecución automática.

---

## Reproducibilidad

El núcleo determinista del sistema está diseñado para producir los mismos resultados numéricos cuando se mantienen:

- los mismos datos normalizados de entrada;
- el mismo código;
- la misma configuración;
- la misma semilla;
- un entorno de dependencias compatible.

El pipeline genera información de ejecución y hashes de artefactos para facilitar la comparación entre ejecuciones.

La reproducibilidad exacta no se extiende al texto generado mediante un modelo de lenguaje.

Aunque se utilice temperatura `0.0`, el resultado puede depender de la versión del modelo, del motor de inferencia y del entorno de ejecución.

---

## Resultados de evaluación

### Muestra original de 8 alumnos

- 16.121 statements
- 555 intentos reconstruidos
- 497 intentos con solución asociada (`matched`)
- 22 reintentos posteriores al primer éxito
- 208 transiciones entre soluciones consecutivas
- 175 evidencias docentes

### Muestra adicional de 16 alumnos

- 14.670 statements
- 1.020 intentos reconstruidos
- 940 intentos con solución asociada
- 54 reintentos posteriores al primer éxito
- 639 transiciones entre soluciones consecutivas
- 376 evidencias

### Muestra combinada de 24 alumnos

- 30.791 statements
- 1.575 intentos reconstruidos
- 1.437 intentos con solución asociada
- 76 reintentos posteriores al primer éxito
- 847 transiciones entre soluciones consecutivas
- 551 evidencias

### Corpus histórico

Se normalizaron y validaron estructuralmente cuatro exportaciones históricas que reúnen:

- 301 alumnos únicos;
- 266.673 statements;
- aproximadamente 234 MB de información.

Este último análisis no equivale a una ejecución funcional completa sobre los 301 alumnos.

---

## Tests

Para instalar las dependencias necesarias para desarrollo:

```bash
pip install -r requirements.txt -r requirements-dev.txt
```

Ejecutar:

```bash
pytest -q
```

Durante el cierre del desarrollo, la suite completa ejecutada con los datos privados disponibles localmente alcanzó:

```text
951 passed
0 failed
```

Los datos reales utilizados por determinados tests no se distribuyen en este repositorio.

Por ello, al ejecutar la suite únicamente con el contenido público del repositorio, los tests que requieren esas trazas se omiten automáticamente.

La verificación del repositorio público alcanzó:

```text
916 passed
35 skipped
0 failed
```

Los tests omitidos corresponden a comprobaciones que necesitan las trazas privadas de Articoding no distribuidas públicamente.

---

## Instalación

Se recomienda Python 3.11.

Crear un entorno virtual:

```bash
python -m venv venv
```

En Windows:

```bash
venv\Scripts\activate
```

Instalar únicamente las dependencias de ejecución:

```bash
pip install -r requirements.txt
```

Para desarrollo, notebook y tests:

```bash
pip install -r requirements.txt -r requirements-dev.txt
```

---

## Estructura del repositorio

```text
articoding-tfm/
├── data/
│   ├── raw/
│   └── reference/
├── notebooks/
├── scripts/
├── src/
├── tests/
├── app.py
├── run_pipeline.py
├── requirements.txt
├── requirements-dev.txt
├── pytest.ini
├── .env.example
├── .gitignore
└── README.md
```

### `src/`

Contiene la lógica principal de análisis, reconstrucción, evidencias, recomendaciones, configuración, evaluación y generación de informes.

### `scripts/`

Contiene utilidades de normalización, sensibilidad, evaluación, reproducibilidad y tareas auxiliares.

### `tests/`

Contiene la suite automatizada del proyecto.

### `data/reference/`

Contiene información de referencia utilizada por el sistema, como el catálogo pedagógico.

### `data/raw/`

Ruta prevista para los datos de entrada.

Las trazas reales utilizadas en el TFM no están versionadas.

### `outputs/`

Directorio generado durante la ejecución para informes, artefactos y manifiestos.

Su contenido no se distribuye en la versión pública del repositorio.

---

## Privacidad

Las trazas educativas reales no forman parte del repositorio público.

Los archivos de entrada, artefactos intermedios e informes generados pueden contener identificadores pseudonimizados asociados a resultados individuales y deben tratarse como información potencialmente sensible.

Por este motivo:

- `data/raw/` no distribuye las trazas utilizadas en el TFM;
- `outputs/` no se versiona;
- no se publican informes individuales generados a partir de los datos reales;
- no se incluyen credenciales ni secretos en el repositorio;
- la configuración pública utiliza únicamente valores genéricos.

La pseudonimización no debe confundirse con anonimización completa.

---

## Limitaciones

Entre las principales limitaciones del sistema se encuentran:

- ausencia de una validación formal con profesorado real;
- muestras funcionales todavía reducidas;
- diferencias potenciales entre distintas iteraciones de Articoding;
- coexistencia de dos procedimientos de reconstrucción de intentos;
- coexistencia de dos vías diferentes para las recomendaciones;
- catálogo pedagógico limitado por la información documental disponible;
- análisis estructural de Blockly sin equivalencia semántica completa;
- componentes complementarios evaluados principalmente sobre la muestra piloto;
- ausencia de evaluación de impacto sobre el aprendizaje;
- generación mediante LLM no reproducible de forma exacta;
- normalización inicial de SIMVA externa al pipeline reproducible.

Por tanto, los resultados del proyecto demuestran **viabilidad técnica**, pero no eficacia pedagógica ni capacidad de generalización estadística a otros grupos, versiones del juego o contextos educativos.

---

## Alcance de la contribución

La contribución principal del proyecto es una transformación reproducible, dentro del alcance documentado, de trazas xAPI y soluciones Blockly de Articoding en:

**evidencias docentes trazables y recomendaciones prudentes y comprensibles.**

El sistema mantiene separadas las observaciones procedentes de los datos, su contextualización pedagógica y las limitaciones de interpretación, y reserva al profesorado la decisión final sobre cualquier actuación.
