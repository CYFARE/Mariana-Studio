#!/usr/bin/env python3
"""Install, inspect or remove the per-user ``mstudio`` command.

    python packages/install.py              # build the binary, then install it
    python packages/install.py --source     # install a launcher for this checkout
    python packages/install.py --binary ./mstudio
    python packages/install.py status
    python packages/install.py uninstall
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:  # pragma: no cover - direct script execution
    sys.path.insert(0, str(ROOT))

from mariana import packaging  # noqa: E402


def _load_builder():
    path = HERE / "build.py"
    spec = importlib.util.spec_from_file_location("mstudio_build", path)
    if spec is None or spec.loader is None:
        raise packaging.PackagingError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="packages/install.py",
        description="Install mstudio for the current user (Linux, macOS or Windows).",
    )
    parser.add_argument("action", nargs="?", choices=("install", "uninstall", "status"),
                        default="install", help="action to perform (default: install)")
    parser.add_argument("--binary", metavar="PATH",
                        help="install an existing mstudio binary or mstudio.app")
    parser.add_argument("--source", action="store_true",
                        help="install a thin launcher that runs this checkout (development)")
    parser.add_argument("--no-desktop", action="store_true",
                        help="skip the desktop entry, icon and AppStream metadata")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the planned actions without changing files")
    args = parser.parse_args(argv)
    try:
        if args.action == "status":
            result = packaging.install_status()
            for key, value in result.items():
                if key == "paths":
                    continue
                print(f"{key}: {value}")
            if not result["installed"]:
                print("mstudio is not installed for this user.")
                return 1
            return 0
        if args.action == "uninstall":
            packaging.uninstall(dry_run=args.dry_run)
            print("Dry run complete; nothing was changed." if args.dry_run
                  else "Uninstall complete.")
            return 0
        if args.binary and args.source:
            print("install.py: --binary and --source are mutually exclusive.",
                  file=sys.stderr)
            return 2
        binary: Path | None
        if args.binary:
            binary = Path(args.binary).expanduser()
        elif args.source:
            binary = None
        else:
            binary = _load_builder().build_binary()
        result = packaging.install(
            binary,
            checkout=ROOT if args.source else None,
            desktop=not args.no_desktop,
            dry_run=args.dry_run,
        )
        if args.dry_run:
            print("Dry run complete; nothing was changed.")
        else:
            print(f"Installed mstudio {result['record']['version']} ({result['mode']})")
        return 0
    except (packaging.PackagingError, RuntimeError, OSError) as error:
        print(f"install.py: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
