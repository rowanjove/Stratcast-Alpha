"""Root cross-platform entrypoint for Stratcast.

Usage:
  - No arguments: launches the local Web workstation (`http://127.0.0.1:8420`).
  - With arguments: delegates directly to the Typer CLI (`stratcast <subcommand> ...`).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent


def main() -> None:
    os.chdir(ROOT_DIR)
    from stratcast.cli.app import app

    if len(sys.argv) <= 1:
        sys.argv = [sys.argv[0], "ui", "--port", "8420"]
    app()


if __name__ == "__main__":
    main()
