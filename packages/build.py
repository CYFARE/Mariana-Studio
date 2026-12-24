#!/usr/bin/env python3
"""Build the ``mstudio`` launcher and platform packages for the current OS.

    python packages/build.py binary      # PyInstaller single-file launcher
    python packages/build.py appimage    # Linux AppImage (builds the binary first)
    python packages/build.py flatpak     # Linux Flatpak sources + build when possible
    python packages/build.py app         # macOS mstudio.app bundle
    python packages/build.py windows     # Windows portable folder + zip
    python packages/build.py all         # every target supported on this OS
    python packages/build.py --clean     # remove packages/dist

Artifacts are written to ``packages/dist/`` (git-ignored).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:  # pragma: no cover - direct script execution
    sys.path.insert(0, str(ROOT))

from mariana import packaging  # noqa: E402
from mariana.mstudio import APP_ID, COMMAND, platform_name  # noqa: E402

DIST = HERE / "dist"
STAGE = DIST / "stage" / "app"
APPIMAGETOOL_URL = (
    "https://github.com/AppImage/appimagetool/releases/download/continuous/"
    "appimagetool-{arch}.AppImage"
)
TARGETS = ("binary", "appimage", "flatpak", "app", "windows", "all")


class BuildError(RuntimeError):
    """A build step failed; the message says what to do next."""


def _say(message: str) -> None:
    print(message, flush=True)


def _run(command: list[str], *, env: dict | None = None, cwd: Path | None = None) -> None:
    _say("$ " + " ".join(str(part) for part in command))
    try:
        subprocess.run(command, check=True, env=env,
                       cwd=str(cwd) if cwd is not None else None)
    except (OSError, subprocess.CalledProcessError) as error:
        raise BuildError(
            f"command failed: {' '.join(str(part) for part in command)} ({error})") from None


def _pyinstaller_command() -> list[str]:
    if importlib.util.find_spec("PyInstaller") is not None:
        return [sys.executable, "-m", "PyInstaller"]
    found = shutil.which("pyinstaller")
    if found:
        return [found]
    raise BuildError(
        "PyInstaller is required to build the mstudio binary. Install it with "
        "`pip install pyinstaller` (or `pipx install pyinstaller`) and run the "
        "build again.")


def stage_application() -> Path:
    """Stage the runnable app source (package, requirements, guide files)."""
    if STAGE.exists():
        shutil.rmtree(STAGE)
    packaging.stage_app(ROOT, STAGE)
    return STAGE


def build_binary() -> Path:
    """Build the single-file ``mstudio`` launcher for the current OS."""
    system = platform_name()
    stage = stage_application()
    target_dir = DIST / "binary" / f"{system}-{packaging.architecture()}"
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    work = DIST / "build" / "pyinstaller"
    spec = DIST / "build" / "spec"
    work.mkdir(parents=True, exist_ok=True)
    spec.mkdir(parents=True, exist_ok=True)
    separator = ";" if os.name == "nt" else ":"
    command = [
        *_pyinstaller_command(),
        "--noconfirm", "--clean", "--onefile",
        "--name", COMMAND,
        "--distpath", str(target_dir),
        "--workpath", str(work),
        "--specpath", str(spec),
        "--paths", str(ROOT),
        "--add-data", f"{stage}{separator}app",
        "--exclude-module", "torch",
        "--exclude-module", "numpy",
        "--exclude-module", "tkinter",
        "--log-level", "WARN",
    ]
    icons = packaging.icon_paths(ROOT)
    if system == "windows":
        icon = DIST / "build" / "mstudio.ico"
        icon.write_bytes(packaging.make_ico([
            icons["tiny"].read_bytes(), icons["small"].read_bytes(),
        ]))
        command += ["--icon", str(icon)]
    elif system == "macos":
        icon = DIST / "build" / "mstudio.icns"
        icon.write_bytes(packaging.make_icns(icons["png"].read_bytes()))
        command += ["--icon", str(icon)]
    command.append(str(HERE / "entry.py"))
    _run(command)
    binary = target_dir / (f"{COMMAND}.exe" if system == "windows" else COMMAND)
    if not binary.is_file():
        raise BuildError(f"PyInstaller finished without producing {binary}")
    if system != "windows":
        binary.chmod(0o755)
    _say(f"Built {binary} ({binary.stat().st_size / 1_048_576:.1f} MiB)")
    if system == "linux":
        versioned = DIST / packaging.asset_name(
            packaging.version(ROOT), "binary", "linux", packaging.architecture())
        shutil.copy2(binary, versioned)
        versioned.chmod(0o755)
        _say(f"Exported {versioned} ({versioned.stat().st_size / 1_048_576:.1f} MiB)")
    return binary


def _find_appimagetool() -> Path:
    configured = os.environ.get("APPIMAGETOOL")
    if configured:
        path = Path(configured).expanduser()
        if not path.is_file():
            raise BuildError(f"APPIMAGETOOL={configured} does not exist")
        return path
    found = shutil.which("appimagetool")
    if found:
        return Path(found)
    arch = packaging.architecture()
    url = APPIMAGETOOL_URL.format(arch=arch)
    tools = DIST / "tools"
    target = tools / "appimagetool"
    if target.is_file():
        return target
    tools.mkdir(parents=True, exist_ok=True)
    _say(f"Downloading appimagetool for {arch} from {url}...")
    try:
        with urllib.request.urlopen(url, timeout=120) as response, \
                target.open("wb") as handle:
            shutil.copyfileobj(response, handle)
    except (OSError, urllib.error.URLError) as error:
        raise BuildError(
            f"appimagetool is not installed and could not be downloaded ({error}). "
            "Install it from https://github.com/AppImage/appimagetool or set "
            "APPIMAGETOOL.") from None
    target.chmod(0o755)
    return target


def build_appimage(binary: Path | None = None) -> Path:
    """Stage an AppDir and pack it into an AppImage."""
    if platform_name() != "linux":
        raise BuildError(
            "AppImages are built on Linux; run this target on a Linux host.")
    binary = binary or build_binary()
    ver = packaging.version(ROOT)
    arch = packaging.architecture()
    appdir = DIST / "appimage" / "mstudio.AppDir"
    _say(f"Staging {appdir}...")
    packaging.stage_appimage(ROOT, appdir, binary, version_text=ver)
    tool = _find_appimagetool()
    output = DIST / f"{packaging.bundle_name(ver, 'linux', arch)}.AppImage"
    if output.exists():
        output.unlink()
    environment = {**os.environ, "ARCH": arch, "APPIMAGE_EXTRACT_AND_RUN": "1"}
    _run([str(tool), "--no-appstream", str(appdir), str(output)], env=environment)
    if not output.is_file():
        raise BuildError(f"appimagetool finished without producing {output}")
    output.chmod(0o755)
    _say(f"Built {output} ({output.stat().st_size / 1_048_576:.1f} MiB)")
    return output


def _flatpak_builder() -> list[str] | None:
    configured = os.environ.get("FLATPAK_BUILDER")
    if configured:
        return [configured]
    found = shutil.which("flatpak-builder")
    if found:
        return [found]
    flatpak = shutil.which("flatpak")
    if flatpak:
        try:
            info = subprocess.run([flatpak, "info", "org.flatpak.Builder"],
                                  capture_output=True, check=False)
        except OSError:
            return None
        if info.returncode == 0:
            return [flatpak, "run", "--command=flatpak-builder", "org.flatpak.Builder"]
    return None


def _check_flatpak_sdk(builder: list[str]) -> None:
    """Explain the user-SDK visibility limit of the org.flatpak.Builder app."""
    if len(builder) < 2 or builder[1] != "run":
        return
    flatpak = builder[0]
    version = packaging.FLATPAK_RUNTIME_VERSION
    query = ["info", f"--arch={packaging.architecture()}", "--show-commit",
             "org.freedesktop.Sdk", version]
    try:
        system = subprocess.run([flatpak, *query[:1], "--system", *query[1:]],
                                capture_output=True, check=False)
        user = subprocess.run([flatpak, *query[:1], "--user", *query[1:]],
                              capture_output=True, check=False)
    except OSError:
        return
    if system.returncode == 0 or user.returncode != 0:
        return
    raise BuildError(
        f"org.freedesktop.Sdk//{version} is installed for this user, but "
        "org.flatpak.Builder checks the system Flatpak installation. Install the "
        f"SDK system-wide (`sudo flatpak install flathub org.freedesktop.Sdk//{version}`), "
        "or install flatpak-builder on PATH (`sudo apt install flatpak-builder`, "
        "`sudo pacman -S flatpak-builder`).")


def build_flatpak() -> Path | None:
    """Stage Flatpak sources and build/install when flatpak-builder is present."""
    if platform_name() != "linux":
        raise BuildError(
            "Flatpak packages are built on Linux; run this target on a Linux host.")
    staging = DIST / "flatpak"
    _say(f"Staging {staging}...")
    packaging.stage_flatpak(ROOT, staging,
                            version_text=packaging.version(ROOT))
    manifest = staging / f"{APP_ID}.yml"
    builder = _flatpak_builder()
    if not builder:
        _say("flatpak-builder is not installed; the Flatpak sources are staged but not built.")
        _say(f"  manifest: {manifest}")
        _say("  install flatpak-builder (`sudo apt install flatpak-builder` or")
        _say("  `flatpak install flathub org.flatpak.Builder`) and run:")
        _say(f"  flatpak-builder --user --install --force-clean {staging / 'build'} {manifest}")
        return None
    _check_flatpak_sdk(builder)
    build_dir = staging / "build"
    if build_dir.exists():
        shutil.rmtree(build_dir)
    _run([*builder, "--user", "--install", "--force-clean",
          "--default-branch=stable", str(build_dir), str(manifest)],
         cwd=staging)
    _say(f"Installed Flatpak {APP_ID} for the current user "
         f"(run `flatpak run {APP_ID}` or `mstudio`).")
    _export_flatpak_bundle()
    return manifest


def _export_flatpak_bundle() -> Path | None:
    """Export a single-file ``.flatpak`` bundle from the user repository."""
    flatpak = shutil.which("flatpak")
    if not flatpak:
        return None
    data_home = os.environ.get("XDG_DATA_HOME")
    base = (Path(data_home) if data_home and Path(data_home).is_absolute()
            else Path.home() / ".local" / "share")
    repo = base / "flatpak" / "repo"
    if not (repo / "refs").is_dir():
        _say(f"Note: no user Flatpak repository at {repo}; skipping the .flatpak bundle.")
        return None
    ver = packaging.version(ROOT)
    arch = packaging.architecture()
    bundle = DIST / f"{packaging.bundle_name(ver, 'linux', arch)}.flatpak"
    if bundle.exists():
        bundle.unlink()
    try:
        _run([flatpak, "build-bundle", f"--arch={arch}",
              "--runtime-repo=https://flathub.org/repo/flathub.flatpakrepo",
              str(repo), str(bundle), APP_ID, "stable"])
    except BuildError as error:
        _say(f"Note: could not export the .flatpak bundle ({error}).")
        return None
    if bundle.is_file():
        _say(f"Exported {bundle} ({bundle.stat().st_size / 1_048_576:.1f} MiB)")
        return bundle
    return None


def _zip_directory(source: Path, archive: Path, *, arc_root: str) -> Path:
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        archive.unlink()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(source.rglob("*")):
            if path.is_file():
                bundle.write(path, arcname=f"{arc_root}/{path.relative_to(source).as_posix()}")
    return archive


def build_macos(binary: Path | None = None) -> Path:
    """Stage ``mstudio.app`` and archive it as a zip."""
    if platform_name() != "macos":
        raise BuildError(
            "macOS app bundles must be built on macOS; run this target there.")
    binary = binary or build_binary()
    ver = packaging.version(ROOT)
    bundle = DIST / "macos" / packaging.APP_BUNDLE
    packaging.stage_macos_bundle(ROOT, bundle, binary, version_text=ver)
    archive = DIST / f"{packaging.bundle_name(ver, 'macos', packaging.architecture())}.zip"
    _zip_directory(bundle, archive, arc_root=bundle.name)
    _say(f"Built {archive}")
    return archive


def build_windows(binary: Path | None = None) -> Path:
    """Stage the portable Windows folder and archive it as a zip."""
    if platform_name() != "windows":
        raise BuildError(
            "Windows executables must be built on Windows; run this target there.")
    binary = binary or build_binary()
    ver = packaging.version(ROOT)
    folder = DIST / "windows" / "mstudio"
    packaging.stage_windows_bundle(ROOT, folder, binary, version_text=ver)
    archive = DIST / f"{packaging.bundle_name(ver, 'windows', packaging.architecture())}.zip"
    _zip_directory(folder, archive, arc_root="mstudio")
    _say(f"Built {archive}")
    return archive


def write_checksums() -> Path | None:
    """Write ``SHA256SUMS-<version>.txt`` for the release assets in ``dist``."""
    ver = packaging.version(ROOT)
    if not DIST.is_dir():
        return None
    checksum_name = f"SHA256SUMS-{ver}.txt"
    artifacts = sorted(
        path for path in DIST.iterdir()
        if path.is_file() and ver in path.name and path.name != checksum_name
        and not path.name.startswith("."))
    if not artifacts:
        return None
    lines = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}"
             for path in artifacts]
    target = DIST / checksum_name
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _say(f"Wrote {target}")
    return target


def clean() -> None:
    if DIST.exists():
        shutil.rmtree(DIST)
        _say(f"Removed {DIST}")


def _expand(targets: list[str]) -> list[str]:
    system = platform_name()
    derived = {
        "linux": ["binary", "appimage", "flatpak"],
        "macos": ["binary", "app"],
        "windows": ["binary", "windows"],
    }.get(system, ["binary"])
    expanded: list[str] = []
    for target in targets:
        for item in (derived if target == "all" else [target]):
            if item not in expanded:
                expanded.append(item)
    return expanded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="packages/build.py",
        description="Build the mstudio launcher and platform packages for this OS.",
    )
    parser.add_argument("targets", nargs="*", metavar="TARGET",
                        help=f"one or more of: {', '.join(TARGETS)} (default: binary)")
    parser.add_argument("--clean", action="store_true",
                        help="remove packages/dist and exit")
    parser.add_argument("--list", action="store_true",
                        help="list the build targets and exit")
    args = parser.parse_args(argv)
    if args.list:
        print("targets: " + ", ".join(TARGETS))
        print(f"host:    {platform_name()} {packaging.architecture()}")
        return 0
    if args.clean:
        clean()
        return 0
    requested = args.targets or ["binary"]
    unknown = [item for item in requested if item not in TARGETS]
    if unknown:
        print(f"build.py: unknown target(s): {', '.join(unknown)}. "
              f"Choose from {', '.join(TARGETS)}.", file=sys.stderr)
        return 2
    targets = _expand(requested)
    try:
        binary: Path | None = None
        if "binary" in targets:
            binary = build_binary()
        for target in targets:
            if target == "binary":
                continue
            if target == "appimage":
                build_appimage(binary)
            elif target == "flatpak":
                build_flatpak()
            elif target == "app":
                build_macos(binary)
            elif target == "windows":
                build_windows(binary)
    except (BuildError, packaging.PackagingError, OSError) as error:
        print(f"build.py: {error}", file=sys.stderr)
        return 1
    write_checksums()
    _say(f"Artifacts are in {DIST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
