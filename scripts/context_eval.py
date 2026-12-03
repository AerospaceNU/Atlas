"""Print the context eval metrics as JSON (``uv run python scripts/context_eval.py``)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

from context_eval import run_eval


def main() -> None:
    print(json.dumps(run_eval(), indent=2))


if __name__ == "__main__":
    main()
