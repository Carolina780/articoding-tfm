# Significado de las medidas del notebook

Este documento resume las principales medidas calculadas en el notebook `01_exploracion_xapi.ipynb` y explica qué representa cada una dentro del análisis de trazas xAPI de Articoding.

## Medidas de intentos y niveles

### `num_intentos`
Número de intentos realizados por un alumno en un nivel concreto. Se calcula contando los inicios de intento reconstruidos a partir de los eventos del juego.

Interpretación: un valor más alto indica que el nivel ha requerido más repeticiones para ese alumno.

### `superado`
Indica si un alumno ha superado un nivel al menos una vez.

Interpretación: se utiliza como medida básica de logro. Si es `True`, el nivel aparece como conseguido por el alumno.

### `a_la_primera`
Indica si el primer intento registrado de un alumno en un nivel terminó con éxito.

Interpretación: sirve como indicador de fluidez o facilidad inicial. Si muchos niveles se superan a la primera, el alumno necesita menos repetición.

### `duracion_s`
Duración de un intento en segundos, calculada como diferencia entre el momento de inicio y el momento de finalización del intento.

Interpretación: permite estimar cuánto tiempo ha ocupado cada intento.

### `duracion_min`
Duración de un intento en minutos. Es la conversión de `duracion_s` a minutos.

Interpretación: facilita la lectura temporal de los intentos.

### `completado`
Indica si un intento tiene evento de finalización.

Interpretación: permite distinguir intentos cerrados de intentos que no tienen un cierre claro en las trazas.

### `exito`
Indica si un intento concreto terminó con éxito.

Interpretación: se usa para calcular niveles superados, tasas de éxito y progresión por sesión.

## Medidas de progreso por alumno

### `niveles_intentados`
Número de niveles en los que un alumno ha realizado al menos un intento.

Interpretación: mide el alcance del trabajo realizado por el alumno.

### `niveles_superados`
Número de niveles que el alumno ha superado al menos una vez.

Interpretación: resume el progreso conseguido.

### `intentos_totales`
Suma total de intentos realizados por un alumno en todos los niveles.

Interpretación: mide el volumen global de actividad o esfuerzo.

### `niveles_superados_a_la_primera`
Número de niveles que el alumno consiguió superar en su primer intento.

Interpretación: indica cuántos niveles se resolvieron con fluidez desde el inicio.

### `pct_superados`
Porcentaje de niveles intentados que el alumno ha superado.

Formula: `niveles_superados / niveles_intentados * 100`.

Interpretación: mide el rendimiento global del alumno sobre los niveles que ha trabajado.

### `pct_superados_a_la_primera`
Porcentaje de niveles intentados que el alumno superó en el primer intento.

Formula: `niveles_superados_a_la_primera / niveles_intentados * 100`.

Interpretación: mide la fluidez de resolución. Cuanto más alto, menor necesidad de repetición.

### `intentos_por_nivel`
Media simple de intentos por nivel intentado.

Formula: `intentos_totales / niveles_intentados`.

Interpretación: funciona como indicador de esfuerzo. Un valor más alto suele indicar más dificultad o más persistencia.

## Medidas de niveles trabajados

### `niveles_interactuados`
Número de niveles en los que aparece algún tipo de interacción del alumno.

Interpretación: es una medida amplia de contacto con niveles, aunque no siempre implica que exista un intento completo.

### `interactua_con_todos_los_niveles`
Indica si el alumno ha interactuado con todos los niveles disponibles en las trazas.

Interpretación: ayuda a comprobar si el recorrido del alumno cubre todo el conjunto de niveles.

### `niveles_con_interaccion_pero_sin_intento`
Niveles en los que hay alguna interacción registrada, pero no se ha reconstruido un intento formal.

Interpretación: sirve para detectar casos donde el alumno ha entrado o interactuado con un nivel sin llegar a iniciar un intento completo.

## Medidas por nivel

### `alumnos`
Número de alumnos que han intentado un nivel.

Interpretación: indica el tamaño de muestra disponible para interpretar ese nivel.

### `intentos_mediana`
Mediana de intentos necesarios en un nivel.

Interpretación: representa el número típico de intentos. Se usa la mediana porque es más robusta ante casos extremos.

### `tasa_exito`
Proporción de alumnos que han superado un nivel.

Interpretación: mide la dificultad observada del nivel. Valores bajos indican que menos alumnos lo superan.

### `tasa_exito_pct`
Versión en porcentaje de `tasa_exito`.

Interpretación: facilita la lectura en informes.

### `pct_a_la_primera`
Proporción de alumnos que superaron el nivel en el primer intento.

Interpretación: mide la fluidez colectiva en ese nivel.

### `pct_a_la_primera_pct`
Versión en porcentaje de `pct_a_la_primera`.

Interpretación: permite comparar niveles de forma más clara.

### `intentos_max`
Máximo número de intentos registrado por un alumno en un nivel.

Interpretación: ayuda a detectar casos concretos de atasco fuerte.

## Medidas de calidad de solución

### `steps`
Número de pasos o bloques utilizados en la solución registrada.

Interpretación: se usa como medida de eficiencia. Menos pasos, si la solución es correcta, suele indicar una resolución más directa.

### `minimum_steps`
Indica si la solución cumple el criterio de número mínimo de pasos.

Interpretación: aporta una señal de eficiencia técnica.

### `special_block`
Indica si se ha utilizado correctamente el bloque especial esperado por el nivel.

Interpretación: refleja si el alumno ha usado el recurso conceptual que el nivel quería trabajar.

### `no_hanging_code`
Indica si la solución no contiene código suelto o innecesario.

Interpretación: aporta información sobre limpieza y adecuación de la solución.

### `num_estrellas`
Puntuación de calidad de la solución, calculada como suma de tres criterios: `minimum_steps`, `special_block` y `no_hanging_code`.

Interpretación: va de 0 a 3. Cuantas más estrellas, mayor calidad de la solución.

### `niveles_con_estrellas`
Número de niveles con intentos exitosos y datos de estrellas disponibles.

Interpretación: indica sobre cuántos niveles se está calculando la calidad.

### `estrellas_media`
Media de estrellas obtenidas en intentos exitosos.

Interpretación: resume la calidad general de las soluciones. Valores cercanos a 3 indican soluciones más completas o eficientes.

### `pasos_mediana`
Mediana de pasos usados en intentos exitosos.

Interpretación: representa el número típico de pasos necesarios para resolver. Valores menores suelen indicar mayor eficiencia.

### `pct_3_estrellas`
Porcentaje de soluciones exitosas que obtienen 3 estrellas.

Interpretación: mide la proporción de soluciones de máxima calidad.

## Medidas por bloque

### `bloque`
Categoría curricular o temática a la que pertenece cada nivel.

Interpretación: permite analizar el rendimiento por contenidos, no solo por niveles sueltos.

### `niveles`
Número de niveles incluidos en un bloque.

Interpretación: indica el tamaño del bloque dentro del análisis.

### `niveles_en_bloque`
Número de niveles de un bloque trabajados por un alumno.

Interpretación: mide cuánto ha avanzado el alumno dentro de ese contenido.

### `intentos_totales_bloque`
Suma de intentos realizados por un alumno en un bloque.

Interpretación: mide el esfuerzo acumulado en un contenido concreto.

### `mediana_intentos_bloque`
Mediana de intentos por nivel dentro de un bloque para un alumno.

Interpretación: resume la dificultad típica que ese bloque supone para el alumno.

### `tasa_exito_bloque`
Proporción de niveles superados dentro de un bloque.

Interpretación: mide el rendimiento del alumno o de la clase en ese contenido.

### `tasa_exito_bloque_pct`
Versión en porcentaje de `tasa_exito_bloque`.

Interpretación: facilita su uso en informes.

### `pct_a_la_primera_bloque`
Proporción de niveles de un bloque superados en el primer intento.

Interpretación: mide la fluidez dentro de un contenido.

### `pct_a_la_primera_bloque_pct`
Versión en porcentaje de `pct_a_la_primera_bloque`.

Interpretación: facilita la comparación entre bloques.

### `estrellas_media_bloque`
Media de estrellas obtenidas en un bloque.

Interpretación: resume la calidad de las soluciones dentro de ese contenido.

### `pct_3_estrellas_bloque`
Porcentaje de soluciones con 3 estrellas dentro de un bloque.

Interpretación: mide la frecuencia de soluciones de máxima calidad por contenido.

### `pasos_mediana_bloque`
Mediana de pasos usados en soluciones exitosas de un bloque.

Interpretación: representa la eficiencia típica en ese contenido.

## Medidas de sesiones y progresión temporal

### `session_idx`
Identificador de la sesión de juego reconstruida para cada alumno.

Interpretación: permite ordenar el trabajo del alumno en el tiempo.

### `sesion_inicio`
Momento en que empieza una sesión.

Interpretación: marca el inicio del periodo de actividad.

### `sesion_fin`
Momento en que termina una sesión.

Interpretación: marca el cierre oficial o estimado del periodo de actividad.

### `niveles_sesion`
Número de niveles trabajados en una sesión.

Interpretación: mide el alcance de la sesión.

### `intentos_sesion`
Número total de intentos realizados en una sesión.

Interpretación: mide la actividad o carga de trabajo de la sesión.

### `exitos_sesion`
Número de intentos exitosos en una sesión.

Interpretación: resume los logros conseguidos durante esa sesión.

### `estrellas_media_sesion`
Media de estrellas obtenidas en una sesión.

Interpretación: permite observar la calidad de las soluciones a lo largo del tiempo.

### `intentos_por_nivel_sesion`
Relación entre intentos y niveles trabajados en una sesión.

Formula: `intentos_sesion / niveles_sesion`.

Interpretación: sirve para comparar el esfuerzo entre sesiones.

### `tasa_exito_sesion`
Relación entre éxitos y niveles trabajados en una sesión.

Formula: `exitos_sesion / niveles_sesion`.

Interpretación: mide el rendimiento de una sesión.

### `mejora_intentos`
Diferencia entre los intentos por nivel de la primera sesión y los de la última sesión.

Interpretación: si es positiva, el alumno necesita menos intentos al final que al principio, lo que puede indicar mejora en eficiencia.

### `mejora_estrellas`
Diferencia entre la media de estrellas de la última sesión y la de la primera sesión.

Interpretación: si es positiva, la calidad de las soluciones mejora con el tiempo.

## Medidas de clustering

### `variables_cluster`
Conjunto de variables usadas para agrupar alumnos: `pct_superados`, `pct_superados_a_la_primera` e `intentos_por_nivel`.

Interpretación: combinan progreso, fluidez y esfuerzo, pero están correlacionadas entre sí. El análisis de sensibilidad (`src/sensitivity.py`, función `clustering_pca_variance_ratio`) muestra que un único componente principal explica la mayor parte de la varianza (~73% en los datos de ejemplo): el clustering separa sobre todo un eje dominante de rendimiento general, no tres dimensiones independientes.

### `X_escalado`
Versión estandarizada de las variables del clustering.

Interpretación: permite que todas las variables tengan un peso comparable, aunque estén en escalas distintas.

### `numero_clusters`
Número de grupos que se prueban en el clustering.

Interpretación: permite comparar soluciones con distinto número de perfiles.

### `silhouette`
Coeficiente que mide la separación entre clusters.

Interpretación: cuanto más cercano a 1, más clara es la separación; valores cercanos a 0 indican casos cerca de la frontera entre grupos.

### `inercia`
Suma de las distancias internas de los puntos a sus centroides.

Interpretación: mide la compactación de los clusters. Suele bajar al aumentar el número de clusters, por eso se revisa junto al método del codo y la silhouette.

### `cluster`
Grupo asignado a cada alumno por el modelo KMeans.

Interpretación: identifica alumnos con patrones similares según las variables elegidas, dentro de la muestra analizada. No es evidencia de que existan estos perfiles en una población más amplia: el análisis de sensibilidad (`run_clustering_robustness_analysis`) comprueba la estabilidad de esta asignación frente a la semilla, perturbaciones pequeñas y la exclusión de cada alumno (Leave-One-Student-Out); algunos alumnos tienen una asignación notablemente menos estable que otros.

### `numero_alumnos`
Número de alumnos dentro de cada cluster.

Interpretación: muestra el tamaño de cada grupo.

### `centroides`
Valores centrales de cada cluster.

Interpretación: ayudan a describir el perfil típico de cada grupo.

### `silhouette_individual`
Valor silhouette calculado para cada alumno.

Interpretación: indica cómo de bien encaja un alumno en su cluster. Valores bajos señalan alumnos cercanos a la frontera entre grupos.

### `distancia_cluster_0` y `distancia_cluster_1`
Distancia de cada alumno a los centroides de los clusters.

Interpretación: permite ver a qué grupo se parece más cada alumno.

### `cluster_asignado`
Cluster al que el modelo asigna finalmente a cada alumno.

Interpretación: corresponde al centroide más cercano.

### `diferencia_distancias`
Diferencia absoluta entre la distancia al cluster 0 y la distancia al cluster 1.

Interpretación: valores pequeños indican alumnos más ambiguos o cercanos a la frontera.

### `distancia_asignada`
Distancia del alumno al centroide de su cluster asignado.

Interpretación: cuanto menor, más cerca está del perfil típico de su grupo.

### `distancia_otro_cluster`
Distancia del alumno al centroide del cluster no asignado.

Interpretación: sirve para comparar la pertenencia del alumno respecto al otro grupo.

### `margen_relativo`
Medida relativa de separación entre el cluster asignado y el otro cluster.

Interpretación: valores bajos indican una asignación menos clara; valores altos indican que el alumno encaja mejor en su cluster.

## Medidas usadas en los informes generados

## Señales predictivas y recomendación docente

### `senal_apoyo`
Indicador orientativo que identifica alumnos que pueden requerir seguimiento adicional.

Interpretación: se calcula a partir de señales relativas al grupo, como un porcentaje de niveles superados inferior a la media o un número de intentos por nivel superior a la mediana. Es una ayuda para priorizar la revisión docente, no una decisión automática. No debe interpretarse como diagnóstico ni como predicción de calificación.

### `senal_apoyo_score`
Puntuación ponderada que resume varios indicios de posible apoyo.

Interpretación: combina progreso por debajo de la media, más intentos que la mediana, menor fluidez al primer intento y niveles pendientes. Cada factor aporta un peso obtenido mediante una comparación por pares inspirada en AHP. La señal se activa cuando la puntuación alcanza el umbral establecido (0.50), que es un valor operativo y exploratorio, no validado externamente: el análisis de sensibilidad (`src/sensitivity.py`, `outputs/sensibilidad_pesos.md` y `outputs/sensibilidad_umbral.md`) muestra que la clasificación de varios alumnos cambia con variaciones pequeñas de los pesos o del umbral, por lo que conviene interpretar siempre `senal_apoyo_score` junto con la clasificación binaria.

### `ahp_apoyo`
Conjunto de pesos y matriz de comparación utilizados para construir la señal de apoyo.

Interpretación: formaliza la prioridad relativa de los criterios mediante una matriz AHP. Incluye pesos normalizados y ratio de consistencia para justificar que la ponderación no es arbitraria. Se usa como apoyo metodológico, no como validación pedagógica definitiva.

### `pesos_apoyo_usados`
Pesos aplicados realmente al calcular la señal orientativa de apoyo.

Interpretación: pueden proceder de la matriz AHP recomendada o de una configuración personalizada introducida por el docente en la interfaz. En ambos casos se normalizan para que la puntuación sea comparable.

### `importancia_variables_apoyo`
Peso que usa el árbol sustituto para aproximar la señal de apoyo.

Interpretación: `senal_apoyo` ya es una fórmula determinista (AHP + umbral), así que el árbol no descubre nada nuevo: es un modelo **sustituto (destilación)** que la aproxima de forma compacta. Sus métricas (`fidelidad_entrenamiento`, `fidelidad_cruzada` en `build_support_prediction_model`) se comparan siempre con un sustituto trivial que predice la clase mayoritaria de la regla, y se llaman de fidelidad a la regla, no de capacidad predictiva.

### `senal_buen_rendimiento`
Indicador orientativo que identifica alumnos con progreso igual o superior al promedio y menor necesidad de repetición.

Interpretación: permite proponer actividades de ampliación, explicación entre iguales o revisión de calidad de soluciones.

### `motivo`
Texto explicativo asociado a una señal de apoyo o buen rendimiento.

Interpretación: conecta la recomendación con evidencias concretas, por ejemplo progreso por debajo de la media o intentos por nivel por encima de la mediana del grupo.

### `niveles_a_revisar`
Lista de niveles priorizados para un alumno.

Interpretación: se ordenan por número de intentos y estado de superación, de forma que el informe pueda recomendar niveles concretos en lugar de sugerencias genéricas.

### `recomendaciones_docentes`
Conjunto de acciones propuestas a partir de métricas calculadas.

Interpretación: combinan dificultad por nivel, dificultad por bloque, calidad de soluciones, señales de apoyo y perfil comparativo. Son recomendaciones explicables y deben contrastarse con la observación docente.

### `modelo_predictivo_orientativo`
Capa metodológica planteada para experimentar con modelos supervisados sencillos a partir de variables agregadas por alumno.

Interpretación: con el tamaño actual del conjunto de alumnos, esta capa debe presentarse como prototipo técnico. Permite explicar cómo se construiría y evaluaría un modelo de apoyo educativo cuando haya más trazas o etiquetas docentes disponibles.

### `pct_superados_medio`
Para cada alumno se calcula su propio porcentaje de niveles superados (`pct_superados` = niveles superados / niveles intentados de ESE alumno). `pct_superados_medio` es la media de esos porcentajes individuales entre alumnos, **no** (suma de niveles superados de todos) / (suma de niveles intentados de todos): cada alumno cuenta igual, sin ponderar por cuántos niveles intentó.

Interpretación: resume el progreso general de la clase.

### `pct_a_la_primera_medio`
Igual que `pct_superados_medio`, pero sobre el porcentaje individual de niveles superados en el primer intento de cada alumno.

Interpretación: resume la fluidez general de la clase.

### `intentos_por_nivel_mediana`
Para cada alumno, `intentos_por_nivel` es su propia media de intentos por nivel intentado (intentos totales del alumno / niveles intentados por ese alumno). `intentos_por_nivel_mediana` es la **mediana, entre alumnos, de esas medias individuales** (mediana de medias, no una mediana directa de los intentos brutos de cada intento registrado): por eso puede tener decimales aunque los intentos sean siempre números enteros.

Interpretación: se usa como referencia típica de esfuerzo para comparar alumnos.

### `media_estrellas`
Media de estrellas de la clase en intentos exitosos con calidad registrada (una fila por intento, no una media de medias por alumno).

Interpretación: referencia global de calidad de solución.

### `mediana_pasos`
Mediana de pasos usados en intentos exitosos de la clase con calidad registrada (una fila por intento). No existe un número de pasos "óptimo" o "mínimo" documentado fuera de las trazas para comparar bloques entre sí (el campo `minimum_steps` es un booleano que decide el propio juego, no una referencia externa que este proyecto calcule): por eso, desde la revisión de julio de 2026, este dato ya no se muestra en las listas de "bloques con mejor/peor calidad" del informe (que solo listan estrellas medias y % con 3 estrellas).

Interpretación: referencia global de eficiencia, no una medida de "corrección" del código.

### `niveles_dificiles`
Lista de niveles con mayor mediana de intentos y, como criterio secundario, menor tasa de éxito.

Interpretación: identifica niveles que pueden necesitar refuerzo docente.

### `niveles_mas_costosos`
Lista de niveles que han requerido más intentos para un alumno.

Interpretación: ayuda a señalar dificultades concretas en el informe individual.

### `perfil_aprendizaje`
Etiqueta asignada al alumno a partir de su progreso, esfuerzo y mejora temporal.

Interpretación: resume el patrón general del alumno de forma comprensible para el informe docente.

## Modelo experimental a nivel de sesión

### `modelo_apoyo_sesion`
Modelo experimental cuya unidad de análisis es la sesión de juego, no el alumno. Cada fila es una sesión (`build_session_signal_dataset`), lo que aporta más casos que el modelo por alumno.

Interpretación: predice `sesion_bajo_rendimiento` (si la tasa de éxito de la sesión queda por debajo de la mediana **de las sesiones de entrenamiento de ese pliegue**, no de la mediana global) a partir de `niveles_sesion`, `intentos_por_nivel_sesion` y `estrellas_media_sesion`. Se valida con Leave-One-Student-Out (`_run_session_loso`): en cada partición se deja fuera del entrenamiento a un alumno completo, y tanto el umbral de la etiqueta como la imputación de `estrellas_media_sesion` ausente se recalculan solo con alumnos de entrenamiento, para no filtrar información del alumno evaluado. Se comparan un árbol de decisión y una regresión logística frente a dos baselines triviales (`DummyClassifier` de clase mayoritaria y estratificado), con intervalos de confianza bootstrap (remuestreando alumnos completos, no sesiones sueltas) y un test de permutación sobre el procedimiento completo. La importancia de variables por permutación se calcula aparte, sobre un modelo ajustado con todos los datos: es descriptiva, no proviene de la evaluación out-of-fold. Con el número de sesiones disponible en los datos de ejemplo, el resultado es exploratorio: ni el intervalo de confianza ni el p-valor de permutación tienen potencia suficiente para afirmar significancia estadística.

### `sesion_bajo_rendimiento`
Variable objetivo del modelo experimental de sesiones: indica si la tasa de éxito de una sesión concreta queda por debajo del umbral de bajo rendimiento calculado **solo con las sesiones de entrenamiento** de ese pliegue de validación (ver `_session_fold_threshold`).

Interpretación: sirve para comprobar si variables de esfuerzo y calidad dentro de una sesión permiten anticipar sesiones con más dificultad de lo habitual. El umbral varía ligeramente entre pliegues porque cada uno se calcula con un subconjunto distinto de alumnos; es la forma correcta de evitar que la etiqueta de un alumno dependa de sus propios datos.

## Análisis descriptivo de las transiciones entre niveles

(Antes "Patrones de navegación y reintento": renombrado en la revisión de julio de 2026 porque el nombre anterior sugería una interpretación de patrones de comportamiento que el análisis no hace.)

### Tres nociones de "repetición", con vocabulario no solapado

- **Reintento consecutivo en el mismo nivel** (`num_reintentos_consecutivos`): dos intentos seguidos del MISMO nivel, sin ningún intento de otro nivel entre medias (p. ej. Nivel 6 → Nivel 6). Se cuenta sobre la secuencia cruda de intentos, antes de colapsar: por construcción NO genera una fila en `transiciones` (que colapsa justamente estas repeticiones inmediatas).
- **Vuelta a un nivel anterior** (`tipo == "retroceso"`): la transición va a un nivel de posición MENOR en el orden curricular que el nivel de origen (p. ej. Nivel 8 → Nivel 6), con independencia de si ese nivel ya se había intentado antes.
- **Revisita a un nivel ya intentado** (`es_repeticion`): el nivel de destino ya se había intentado antes en algún punto de la secuencia (p. ej. Nivel 6 → Nivel 7 → Nivel 6), con independencia de su posición curricular.

"Vuelta a un nivel anterior" y "revisita" pueden solaparse (una vuelta a un nivel ya visitado es ambas cosas a la vez) o no (una vuelta a un nivel nunca antes intentado no es revisita): por eso se presentan como indicadores separados, con un aviso de posible solape (`pct_retroceso_y_revisita`), no como categorías que sumen 100% entre sí.

Antes de julio de 2026, el valor "Repeticiones" (~5,12% en una ejecución de ejemplo) medía en realidad el porcentaje de **revisitas** sobre el total de transiciones, no los reintentos consecutivos del mismo nivel (que ni siquiera se contaban como indicador propio). Se ha añadido `num_reintentos_consecutivos` como indicador nuevo y se han relabeled los existentes para que el nombre visible coincida con lo que realmente se calcula.

### Análisis de desviaciones de navegación (`build_navigation_deviation_analysis`)
Un primer análisis (conteo simple de las transiciones más frecuentes entre niveles distintos consecutivos, colapsando reintentos sobre el mismo nivel) resultó poco informativo: al presentarse los niveles casi siempre en un orden prácticamente fijo, el conteo simplemente reproducía ese orden (~96% de las transiciones observadas en los datos disponibles seguían exactamente la secuencia esperada). Se reformuló como un análisis de desviaciones respecto a un orden de currículo esperado.

`infer_curriculum_order` infiere ese orden a partir del propio identificador de nivel (bloque + posición numérica dentro del bloque, p. ej. `basic_operators_3`), ya que las trazas xAPI no incluyen metadatos oficiales de orden curricular. Es una asunción de trabajo, no un currículo oficial confirmado por el juego; el alto porcentaje de transiciones que la siguen respalda que es una aproximación razonable.

`build_navigation_deviation_analysis` compara la secuencia real de cada alumno (colapsando reintentos inmediatos sobre el mismo nivel) con ese orden esperado y clasifica cada transición:
- `progresion_normal`: pasa exactamente al siguiente nivel del currículo esperado.
- `salto_adelante`: avanza saltándose uno o más niveles del currículo esperado.
- `retroceso`: vuelve a un nivel anterior en el currículo esperado.
- `desconocido`: alguno de los dos niveles no se pudo situar en el orden inferido.

Además marca `es_repeticion` (si el nivel de destino ya se había intentado antes en la propia secuencia del alumno) y calcula, por alumno, cuántos niveles del currículo observado no llegó a intentar (`num_niveles_omitidos`).

Interpretación: **es un análisis exploratorio y descriptivo, no diagnóstico**. Una desviación (salto, retroceso o repetición) no se interpreta como una dificultad de aprendizaje ni un problema: puede reflejar exploración voluntaria, revisión deliberada de contenido previo, u otras razones legítimas que las trazas no permiten distinguir. Sirve para localizar casos que pueden merecer una mirada más de cerca por parte del profesorado, no para etiquetarlos automáticamente. `top_desviaciones` agrega los pares de niveles no correspondientes a progresión normal más frecuentes entre todo el alumnado, como punto de partida para esa revisión.

### Auditoría técnica de las transiciones hacia un nivel posterior no consecutivo (`build_non_consecutive_transition_audit`)
En la versión progresiva de Articoding los niveles se desbloquean conforme se avanza, así que las transiciones `salto_adelante` NO deben presentarse como "el alumno se saltó niveles" sin más comprobación. Esta función reúne, para cada caso, una fila de auditoría con: identificador pseudonimizado, sesión de origen y de destino, nivel y posición curricular de origen y destino, niveles intermedios del orden documentado, marcas de tiempo de origen y destino, diferencia en minutos, si hay algún evento registrado del alumno en los niveles intermedios, si el evento de destino es el primer evento registrado de su sesión, y una explicación técnica textual (no una conclusión) basada en esos datos. No decide una causa (falta de eventos intermedios, inicio de captura a mitad de progreso, etc.): solo aporta los datos para que la revisión docente/técnica decida caso a caso. Se guarda en `outputs/navegacion_auditoria_transiciones_no_consecutivas.csv` (generado por `run_pipeline.py`), no se muestra en el localhost del profesor.

**Validación manual (julio de 2026, `data/raw/traces.json`):** las 5 transiciones no consecutivas reales de este conjunto de datos (student_A ×2, student_B ×2, student_H ×1) se revisaron una a una contrastando la secuencia cronológica completa de cada alumno. En los 5 casos el nivel de destino era, o bien un nivel ya intentado antes (revisita clara: p. ej. `types_7` para student_A, ya intentado a las 12:35:01 antes de la transición registrada a las 12:37:03; `variables_7` y `types_5` para student_B, ya intentados/superados antes), o bien un nivel nunca antes intentado pero cuyo único nivel intermedio ya se había completado con éxito justo antes (student_A `tutorials_3→tutorials_5` y student_H `tutorials_2→tutorials_4`: el intermedio, `tutorials_4`/`tutorials_3`, ya estaba superado, por lo que el destino ya estaba desbloqueado). Ningún caso corresponde a una entrada genuinamente nueva a contenido no alcanzado antes: los 5 son "regreso a un nivel posterior ya intentado o previamente desbloqueado", no saltos curriculares. Por eso la etiqueta visible es "Transiciones hacia niveles posteriores no consecutivos" (nunca "saltos"), con un aviso explícito de que no implica omitir niveles.

### `racha_maxima_fallos`
Racha más larga de intentos fallidos consecutivos de un alumno en un nivel concreto, calculada por `build_retry_streaks`.

Interpretación: complementa el número total de intentos. Dos alumnos con el mismo número de intentos pueden tener patrones distintos (fallos seguidos de un acierto frente a fallos intercalados con aciertos parciales); una racha larga señala un posible bloqueo puntual.

## Informe con IA: métricas deterministas + recomendaciones (sin interpretaciones del LLM)

Todas las cifras, listas y textos factuales de cada sección del informe global (progreso, fluidez, intentos por nivel, alumnos con señales, bloques, niveles con más repetición, calidad de soluciones) y del informe individual (progreso, fluidez, intentos por nivel, sesiones registradas, comparación descriptiva con la clase, niveles que conviene revisar, calidad, señal de apoyo) las inserta **siempre** el motor determinista (`GLOBAL_REPORT_SECTIONS`, `_individual_report_sections`, `render_deterministic_markdown`/`render_deterministic_individual_markdown` en `src/xapi_report.py`). Ollama **no redacta ninguna interpretación por sección**: su único encargo es la lista de recomendaciones (`build_prompt_recomendaciones_clase`/`build_prompt_recomendaciones_alumno`), a partir de evidencias ya calculadas y sin datos de clustering. `sanitize_llm_recommendations` descarta cualquier línea de título o subtítulo Markdown que el modelo pueda haber añadido (p. ej. "## Recomendaciones", "Nota final", "Perfil comparativo"), así que el modelo no puede crear nuevas secciones en el documento: el contenido no eliminado se inserta bajo el título único "## Recomendaciones generadas mediante IA local (Ollama)" mediante `assemble_global_report_markdown`/`assemble_individual_report_markdown`. La terminología visible usa "Intentos por nivel" (nunca "Esfuerzo" ni "Intensidad de intentos"; se mantiene la clave interna `"esfuerzo"` por compatibilidad).

El clustering (`build_student_clustering`) se sigue recalculando internamente en cada ejecución, pero **no aparece en ningún punto del localhost del profesor** (ni etiqueta/número de clúster, ni silhouette, ni centroides, ni PCA): ese detalle vive únicamente en el informe técnico consolidado (`outputs/informe_tecnico_analisis.*`, ver `src/technical_report.py`), separado del uso normal de la app. Tampoco se envía como evidencia al prompt de recomendaciones: la evidencia depende solo de métricas docentes (progreso, intentos, calidad, niveles a revisar), por lo que no cambia si cambia la asignación de clúster del alumno. Como comprobación adicional (no una validación semántica), `contains_unjustified_clustering_reference` detecta si la respuesta de Ollama menciona igualmente cluster/silhouette/centroide/perfil comparativo/pertenencia a un grupo/"encaja en un patrón"; si ocurre, se descarta y se aplica el mismo respaldo determinista que ante una alerta de fidelidad alta.

La antigua sección global "Alumnos que pueden necesitar apoyo" / "Alumnos con buen rendimiento" se unificó primero en dos listas de prosa bajo "Priorización para la revisión docente", y desde la revisión de julio de 2026 en una **única tabla** (identificador pseudonimizado, puntuación continua `senal_apoyo_score`, estado "Priorizado"/"No priorizado" y los indicadores deterministas que lo explican). El cambio a tabla evitó un problema real de las dos listas anteriores: usaban criterios DISTINTOS y no comparables (`alumnos_apoyo` = umbral 0.50 sobre la puntuación AHP; `alumnos_buen_rendimiento` = una regla aparte de progreso/intentos, sin puntuación continua), lo que podía leerse como si "no priorizado" significara "buen rendimiento". La tabla usa siempre el dataset completo de la señal de apoyo (`senal_apoyo_ponderada`), el mismo criterio para todos los alumnos, y no incluye perfiles, clusters, diagnósticos ni causas de aprendizaje (`render_global_priority_section`).

## Verificación automática del texto generado por IA

### `check_llm_report_fidelity`
Función que contrasta, de forma heurística, los números que aparecen en las recomendaciones redactadas por el LLM local frente al conjunto de valores presentes en las métricas calculadas. Devuelve, entre otros campos, `todas_verificadas` (`True` solo si el 100% de las cifras detectadas tienen correspondencia y no queda ninguna sin verificar).

Interpretación: no es una verificación semántica completa, solo numérica; **tampoco detecta omisiones** de contenido. El estado que ve el docente (`fidelity_status_label`) es siempre uno de tres: "Cifras verificadas" (únicamente con `todas_verificadas=True`), "Alguna cifra requiere revisión" (en cuanto falta una, aunque el porcentaje sea alto, p. ej. 6 de 7 = 85.7%) o "Se ha utilizado una recomendación de respaldo" (si la verificación falla de forma marcada — `alerta_alta` — y el sistema sustituye automáticamente las recomendaciones de IA por las calculadas con reglas). Desde la revisión de julio de 2026 este estado se muestra siempre junto a las recomendaciones (nunca por encima del resumen), insertado en el propio Markdown ensamblado (`insert_generation_status_message`) para que Streamlit, Markdown, HTML y PDF coincidan. Es un primer filtro frente a alucinaciones numéricas, no una garantía total de exactitud; el detalle numérico completo (cifras detectadas/verificadas/sin corresponder) vive en un expander técnico cerrado por defecto en la interfaz, sin precisión/recall del propio detector ni rutas de scripts.

**Falso positivo corregido (revisión de julio de 2026):** el extractor de cifras (`_extract_numeric_tokens`) marcaba como "cifra sin correspondencia" la numeración de listas Markdown que Ollama puede devolver (p. ej. el "5" de "5. Revisar el nivel..."), porque `sanitize_llm_recommendations` retira encabezados pero no numeración de listas. Se corrigió de forma general (por posición del número en el texto: inicio de línea seguido de "." o ")"), no con una excepción específica para el valor 5. Los dígitos de identificadores de nivel (`basic_operators_5`) ya quedaban excluidos por el patrón de la expresión regular (el carácter previo, "_", es de palabra).

**Prompt: no repetir cifras del resumen.** Además de no mencionar clustering, el prompt de recomendaciones pide explícitamente no repetir las cifras generales que ya aparecen en secciones anteriores del informe (porcentajes/medias/medianas del resumen); sí puede citar cifras de un nivel o bloque concreto y nombres de nivel con números. Si la respuesta repite una cifra del resumen (`contains_repeated_summary_figures`), se aplica el mismo respaldo determinista que ante una mención de clustering no justificada.

### `estimate_readability`
Estimación de la legibilidad del texto en español mediante una aproximación de la fórmula de Fernández-Huerta / INFLESZ, contando sílabas por grupos de vocales.

Interpretación: da una referencia orientativa (de "muy fácil" a "muy difícil") de si el texto generado es apto para su lectura por parte del profesorado, no una medición lingüística exacta.
