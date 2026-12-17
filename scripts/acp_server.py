#!/usr/bin/env python3
"""Serve Mariana Studio as an Agent Client Protocol (ACP) agent over stdio.

An editor launches this script and speaks newline-delimited JSON-RPC 2.0 on
stdin/stdout.  Logs and errors go to stderr so the protocol stream stays clean.

    python scripts/acp_server.py --root /path/to/project --model <model-id>
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # pragma: no cover - direct script execution
    sys.path.insert(0, str(ROOT))

from mariana.studio.acp import AcpServer  # noqa: E402 - path is prepared above
from mariana.studio.app import Studio  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Mariana Studio ACP agent (stdio)")
    parser.add_argument("--root", default=str(ROOT),
                        help="Project folder the agent works in (default: repository root)")
    parser.add_argument("--model", default="",
                        help="Model id to use for prompts (empty: Studio default chat model)")
    args = parser.parse_args(argv)
    # Protocol output owns stdout; service construction must not pollute it.
    with contextlib.redirect_stdout(sys.stderr):
        app = Studio(Path(args.root).resolve())
        server = AcpServer(app.gateway, app.root, app.skills, model=args.model)
    try:
        server.serve(sys.stdin, sys.stdout)
    except KeyboardInterrupt:
        return 130
    finally:
        app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
