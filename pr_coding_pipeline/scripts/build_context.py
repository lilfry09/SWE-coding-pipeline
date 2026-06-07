#!/usr/bin/env python3
"""Compatibility entrypoint for pipeline.step4_context_builder."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.step4_context_builder import *  # noqa: F401,F403
from pipeline.step4_context_builder import main


if __name__ == "__main__":
    main()
