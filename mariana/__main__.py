"""``python -m mariana`` entry point with the optional nogil lane."""

import sys

from .bootstrap import ensure_core
from .runtime import take_runtime_flags

if __name__ == "__main__":
    sys.argv, _nogil = take_runtime_flags(sys.argv)
else:  # pragma: no cover - imported wrappers never choose an interpreter
    _nogil = None

# Setup and updating must work even when the runtime is missing, so they run
# before torch (and before ensure_core tries to install anything).
if __name__ == "__main__" and sys.argv[1:2] == ["update"]:
    from .update import main as update_main

    raise SystemExit(update_main(sys.argv[2:]))

if __name__ == "__main__" and sys.argv[1:2] == ["setup"]:
    from .setup import main as setup_main

    raise SystemExit(setup_main(sys.argv[2:]))

if __name__ == "__main__" and sys.argv[1:2] == ["runtime"]:
    from .runtime import main as runtime_main

    raise SystemExit(runtime_main(sys.argv[2:]))

if __name__ == "__main__":
    from .setup import reexec_in_venv

    reexec_in_venv(module=True, nogil=_nogil)

ensure_core()

from .cli import main  # noqa: E402 - bootstrapping must happen before torch is imported

if __name__ == "__main__":
    main()
