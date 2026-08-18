#!/usr/bin/env python3
"""CLI entry point for the Phase 1 yoga pose analysis POC."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from yoga_analyzer.cli import main


if __name__ == "__main__":
    sys.exit(main())
