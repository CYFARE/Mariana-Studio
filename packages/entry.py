"""PyInstaller entry point for the standalone ``mstudio`` launcher."""

from __future__ import annotations

import sys

from mariana.mstudio import main

if __name__ == "__main__":
    sys.exit(main())
