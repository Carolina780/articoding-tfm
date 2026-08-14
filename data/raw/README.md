# `data/raw/`

Las trazas xAPI reales utilizadas en el TFM no se distribuyen en este
repositorio por privacidad. Esta carpeta esta vacia a proposito.

Para ejecutar el proyecto, coloca aqui tu propio archivo:

```text
data/raw/traces.json
```

en formato JSON Lines (un evento xAPI por linea), tal como se describe en la
seccion "Datos" del [README](../../README.md) principal.

Si partes de una exportacion SIMVA en bruto (array JSON, con
`actor.account.username` en lugar de `actor.account.name`), normalizala
primero con `scripts/normalize_simva_export.py` (ver seccion "Datos" del
README para el detalle y un ejemplo de uso).
