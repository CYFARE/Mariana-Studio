#!/usr/bin/env python3
"""Print the Mariana Studio architecture inventory and contract audit.

    python scripts/architecture.py           # human-readable orientation report
    python scripts/architecture.py --json    # machine-readable inventory + findings
    python scripts/architecture.py --root .  # inspect another checkout

Exits 1 when any architecture contract check fails, so a CI or agent hand-off
can use it as a single orientation and conformance gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # pragma: no cover - direct script execution
    sys.path.insert(0, str(ROOT))

from mariana import architecture  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Mariana Studio architecture report")
    parser.add_argument("--json", action="store_true",
                        help="emit the inventory, findings and route table as JSON")
    parser.add_argument("--root", default=str(ROOT),
                        help="repository root to inspect (default: this checkout)")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    findings = architecture.audit(root)
    data = architecture.inventory(root)
    routes = None
    if root == architecture.ROOT:
        from mariana.studio.api import router

        routes = router.describe()
    if args.json:
        payload = {
            "ok": not findings,
            "root": str(root),
            "inventory": data,
            "findings": [finding.as_dict() for finding in findings],
            "routes": routes,
            "route_count": len(routes) if routes is not None else None,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(architecture.report(root, routes=routes))
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
