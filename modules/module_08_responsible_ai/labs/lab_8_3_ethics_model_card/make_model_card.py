"""Lab 8.3 - render a one-page model card from YAML.

Run from the module root::

    python labs/lab_8_3_ethics_model_card/make_model_card.py

Edit ``configs/model_card.yaml`` first. Every required section is checked; an
empty section stops the renderer with a clear message.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2]
SRC = MODULE_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rai.model_card import REQUIRED_SECTIONS, write_model_card  # noqa: E402


def main() -> int:
    """Validate the YAML and write MODEL_CARD.md."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(MODULE_ROOT / "configs" / "model_card.yaml"))
    parser.add_argument("--out", default=str(MODULE_ROOT / "reports" / "MODEL_CARD.md"))
    args = parser.parse_args()

    path = write_model_card(args.config, args.out)
    print(f"Wrote {path}")
    print("Sections rendered: " + ", ".join(REQUIRED_SECTIONS))
    print("Open the file and check that no example text remains.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
