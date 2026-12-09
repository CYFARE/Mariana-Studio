"""Shared test setup.

The default suite is CPU-only on purpose.  A routine bug-sweep run must not
initialize a GPU driver (or allocate VRAM) on a machine whose desktop is driven
by the same device; CUDA parity tests are opt-in with ``MARIANA_TEST_CUDA=1``.
"""

from __future__ import annotations

import os

if os.environ.get("MARIANA_TEST_CUDA") != "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
