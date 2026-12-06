#!/usr/bin/env python3
"""Thin wrapper delegating to the canonical mrv.run pipeline entrypoint."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from mrv.run import main

if __name__ == "__main__":
    raise SystemExit(main())
