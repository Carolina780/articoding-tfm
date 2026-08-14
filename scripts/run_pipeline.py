"""Puente para poder ejecutar el pipeline como `python -m scripts.run_pipeline`,
ademas de `python run_pipeline.py` (raiz del repositorio). La implementacion
real vive en el modulo de la raiz para que sea el punto de entrada mas
sencillo de encontrar; este archivo solo delega en el.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from run_pipeline import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
