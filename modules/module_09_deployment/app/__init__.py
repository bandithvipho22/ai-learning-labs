"""FastAPI application package for the image classifier service.

Importing this package also puts the module's ``src`` folder on ``sys.path`` so
``uvicorn app.main:app`` works from the module root without an editable install.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
