"""Packaging metadata, bundle staging, icons and per-user install/uninstall."""

from __future__ import annotations

import json
import os
import plistlib
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from mariana import packaging
from tests.helpers import ROOT


def _fake_binary(tmp_path, name="mstudio") -> Path:
    binary = tmp_path / name
    binary.write_bytes(b"#!/bin/sh\necho mstudio\n")
    binary.chmod(0o755)
    return binary


def test_version_and_bundle_names():
    version = (ROOT / "VERSION.txt").read_text(encoding="utf-8").strip()
    assert packaging.version(ROOT) == version
    assert packaging.bundle_name(version, "linux", "x86_64") \
        == f"mstudio-{version}-linux-x86_64"
    assert packaging.bundle_name("2.4.3", "win32", "AMD64") == "mstudio-2.4.3-windows-x86_64"


def test_asset_names_match_release_artifacts():
    assert packaging.asset_name("2.4.3", "binary", "linux", "x86_64") \
        == "mstudio-2.4.3-linux-x86_64"
    assert packaging.asset_name("2.4.3", "appimage", "linux", "x86_64") \
        == "mstudio-2.4.3-linux-x86_64.AppImage"
    assert packaging.asset_name("2.4.3", "flatpak", "linux", "aarch64") \
        == "mstudio-2.4.3-linux-aarch64.flatpak"
    assert packaging.asset_name("2.4.3", "macos", "darwin", "arm64") \
        == "mstudio-2.4.3-macos-aarch64.zip"
    assert packaging.asset_name("2.4.3", "windows", "win32", "AMD64") \
        == "mstudio-2.4.3-windows-x86_64.zip"
    with pytest.raises(packaging.PackagingError, match="unknown package format"):
        packaging.asset_name("2.4.3", "snap", "linux", "x86_64")


def test_architecture_normalises_machine_names():
    assert packaging.architecture("x86_64") == "x86_64"
    assert packaging.architecture("AMD64") == "x86_64"
    assert packaging.architecture("arm64") == "aarch64"
    assert packaging.architecture("aarch64") == "aarch64"
    assert packaging.architecture("i686") == "x86"
    assert packaging.architecture("riscv64") == "riscv64"


def test_app_files_skip_caches_and_stage_app_copies(tmp_path):
    root = tmp_path / "repo"
    (root / "mariana" / "studio" / "web").mkdir(parents=True)
    (root / "mariana" / "__pycache__").mkdir()
    (root / "mariana" / "__init__.py").write_text("", encoding="utf-8")
    (root / "mariana" / "studio" / "web" / "app.js").write_text("", encoding="utf-8")
    (root / "mariana" / "__pycache__" / "x.pyc").write_bytes(b"cache")
    (root / "mariana" / "stale.pyc").write_bytes(b"cache")
    (root / "requirements.txt").write_text("torch\n", encoding="utf-8")
    (root / "requirements-cpu.txt").write_text("torch\n", encoding="utf-8")
    (root / "VERSION.txt").write_text("2.4.3\n", encoding="utf-8")
    (root / "LICENSE").write_text("AGPL-3.0\n", encoding="utf-8")
    (root / "README.md").write_text("# Mariana\n", encoding="utf-8")
    (root / "notes.txt").write_text("not packaged\n", encoding="utf-8")
    files = {str(path) for path in packaging.app_files(root)}
    assert "mariana/__init__.py" in files
    assert "mariana/studio/web/app.js" in files
    assert "requirements-cpu.txt" in files
    assert "VERSION.txt" in files and "LICENSE" in files and "README.md" in files
    assert "notes.txt" not in files
    assert not any("__pycache__" in item or item.endswith(".pyc") for item in files)

    destination = tmp_path / "staged"
    packaging.stage_app(root, destination)
    assert (destination / "mariana" / "studio" / "web" / "app.js").is_file()
    assert not (destination / "mariana" / "__pycache__").exists()
    assert not (destination / "notes.txt").exists()

    (root / "mariana" / "__init__.py").unlink()
    broken = tmp_path / "broken"
    broken.mkdir()
    with pytest.raises(packaging.PackagingError, match="missing"):
        packaging.app_files(broken)


def test_desktop_entry_quotes_exec_path_and_sets_metadata():
    text = packaging.render_desktop_entry("2.4.3", exec_path="/home/me/My Apps/mstudio")
    assert "Type=Application" in text
    assert "Name=Mariana Studio" in text
    assert 'Exec="/home/me/My Apps/mstudio"' in text
    assert "Icon=com.cyfare.MarianaStudio" in text
    assert "Categories=Development;IDE;" in text
    assert "X-AppImage-Version=2.4.3" in text
    assert "Terminal=false" in text
    plain = packaging.render_desktop_entry("2.4.3")
    assert "Exec=mstudio" in plain


def test_metainfo_is_valid_appstream_xml():
    text = packaging.render_metainfo("2.4.3", release_date="2026-12-24")
    root = ET.fromstring(text)
    assert root.tag == "component" and root.attrib["type"] == "desktop-application"
    assert root.findtext("id") == packaging.APP_ID
    assert root.findtext("name") == "Mariana Studio"
    assert root.findtext("metadata_license") == "CC0-1.0"
    assert root.findtext("project_license") == "AGPL-3.0-only"
    assert root.findtext("launchable") == f"{packaging.APP_ID}.desktop"
    assert root.findtext("provides/binary") == "mstudio"
    release = root.find("releases/release")
    assert release is not None
    assert release.attrib == {"version": "2.4.3", "date": "2026-12-24"}
    assert "&" not in text.replace("&amp;", "")


def test_info_plist_parses_with_plistlib():
    payload = packaging.render_info_plist("2.4.3")
    data = plistlib.loads(payload.encode("utf-8"))
    assert data["CFBundleExecutable"] == "mstudio"
    assert data["CFBundleIdentifier"] == packaging.APP_ID
    assert data["CFBundleDisplayName"] == "Mariana Studio"
    assert data["CFBundleShortVersionString"] == "2.4.3"
    assert data["CFBundleVersion"] == "2.4.3"
    assert data["CFBundlePackageType"] == "APPL"
    assert data["NSHighResolutionCapable"] is True


def test_make_ico_and_icns_headers():
    icons = packaging.icon_paths(ROOT)
    small = icons["small"].read_bytes()
    tiny = icons["tiny"].read_bytes()
    ico = packaging.make_ico([tiny, small])
    reserved, kind, count = struct.unpack("<HHH", ico[:6])
    assert (reserved, kind, count) == (0, 1, 2)
    widths = []
    for index in range(count):
        entry = ico[6 + index * 16: 6 + (index + 1) * 16]
        width, height, _colors, _reserved, planes, bits, size, offset = struct.unpack(
            "<BBBBHHII", entry)
        assert planes == 1 and bits == 32
        assert ico[offset:offset + 8] == b"\x89PNG\r\n\x1a\n"
        assert offset + size <= len(ico)
        widths.append((width, height))
    assert widths == [(180, 180), (192, 192)]

    icns = packaging.make_icns(icons["png"].read_bytes())
    assert icns[:4] == b"icns"
    assert struct.unpack(">I", icns[4:8])[0] == len(icns)
    assert icns[8:12] == b"ic09"
    chunk_size = struct.unpack(">I", icns[12:16])[0]
    assert chunk_size == len(icns) - 8
    assert icns[16:24] == b"\x89PNG\r\n\x1a\n"

    with pytest.raises(packaging.PackagingError):
        packaging.make_ico([])
    with pytest.raises(packaging.PackagingError):
        packaging.make_ico([b"not a png"])
    with pytest.raises(packaging.PackagingError):
        packaging.make_icns(b"not a png")


def test_stage_appimage_layout(tmp_path):
    binary = _fake_binary(tmp_path)
    appdir = packaging.stage_appimage(ROOT, tmp_path / "Mstudio.AppDir", binary,
                                      version_text="2.4.3")
    apprun = appdir / "AppRun"
    assert apprun.is_file() and os.access(apprun, os.X_OK)
    text = apprun.read_text(encoding="utf-8")
    assert "MARIANA_APP_ROOT" in text and "usr/lib/mstudio/app" in text
    assert (appdir / "usr" / "bin" / "mstudio").is_file()
    assert os.access(appdir / "usr" / "bin" / "mstudio", os.X_OK)
    assert (appdir / "usr" / "lib" / "mstudio" / "app" / "mariana" / "mstudio.py").is_file()
    assert (appdir / f"{packaging.APP_ID}.desktop").is_file()
    assert (appdir / "usr" / "share" / "applications" / f"{packaging.APP_ID}.desktop").is_file()
    assert (appdir / f"{packaging.APP_ID}.png").is_file()
    assert (appdir / ".DirIcon").is_file()
    assert (appdir / "usr" / "share" / "icons" / "hicolor" / "512x512" / "apps"
            / f"{packaging.APP_ID}.png").is_file()
    assert (appdir / "usr" / "share" / "icons" / "hicolor" / "scalable" / "apps"
            / f"{packaging.APP_ID}.svg").is_file()
    metainfo = appdir / "usr" / "share" / "metainfo" / f"{packaging.APP_ID}.metainfo.xml"
    assert metainfo.is_file()
    assert ET.fromstring(metainfo.read_text(encoding="utf-8")).findtext("id") \
        == packaging.APP_ID
    with pytest.raises(packaging.PackagingError):
        packaging.stage_appimage(ROOT, tmp_path / "bad", tmp_path / "missing")


def test_stage_flatpak_layout_and_manifest(tmp_path):
    staging = packaging.stage_flatpak(ROOT, tmp_path / "flatpak", version_text="2.4.3")
    manifest_path = staging / f"{packaging.APP_ID}.yml"
    manifest = manifest_path.read_text(encoding="utf-8")
    assert f"app-id: {packaging.APP_ID}" in manifest
    assert "runtime: org.freedesktop.Platform" in manifest
    assert "command: mstudio" in manifest
    assert "--share=network" in manifest
    assert "--device=dri" in manifest
    assert "--filesystem=home" in manifest
    assert "--talk-name=org.freedesktop.Flatpak" in manifest
    assert "path: files" in manifest
    assert "install -Dm755 mstudio-wrapper.sh /app/bin/mstudio" in manifest
    files = staging / "files"
    assert not (files / "mstudio").exists()  # runtime Python, no host binary
    assert (files / "mstudio-wrapper.sh").is_file()
    assert os.access(files / "mstudio-wrapper.sh", os.X_OK)
    wrapper = (files / "mstudio-wrapper.sh").read_text(encoding="utf-8")
    assert "MARIANA_APP_ROOT=/app/lib/mstudio/app" in wrapper
    assert "PYTHONPATH=/app/lib/mstudio/app" in wrapper
    assert "/usr/bin/python3 -m mariana.mstudio" in wrapper
    assert (files / "app" / "mariana" / "mstudio.py").is_file()
    assert (files / f"{packaging.APP_ID}.desktop").is_file()
    assert (files / f"{packaging.APP_ID}.metainfo.xml").is_file()
    assert (files / "mstudio.png").is_file() and (files / "mstudio.svg").is_file()

    try:
        import yaml
    except ImportError:  # the CI profile does not install PyYAML
        yaml = None
    if yaml is not None:
        data = yaml.safe_load(manifest)
        assert data["app-id"] == packaging.APP_ID
        assert data["command"] == "mstudio"
        assert data["modules"][0]["buildsystem"] == "simple"
        assert data["modules"][0]["sources"] == [{"type": "dir", "path": "files"}]


def test_stage_macos_and_windows_bundles(tmp_path):
    binary = _fake_binary(tmp_path)
    bundle = packaging.stage_macos_bundle(ROOT, tmp_path / "mstudio.app", binary,
                                          version_text="2.4.3")
    contents = bundle / "Contents"
    executable = contents / "MacOS" / "mstudio"
    assert executable.is_file() and os.access(executable, os.X_OK)
    info = plistlib.loads((contents / "Info.plist").read_bytes())
    assert info["CFBundleExecutable"] == "mstudio"
    assert info["CFBundleShortVersionString"] == "2.4.3"
    icns = (contents / "Resources" / "mstudio.icns").read_bytes()
    assert icns[:4] == b"icns"
    assert (contents / "Resources" / "mstudio.png").is_file()

    folder = packaging.stage_windows_bundle(ROOT, tmp_path / "windows", binary,
                                            version_text="2.4.3")
    assert (folder / "mstudio.exe").is_file()
    assert (folder / "mstudio.exe").read_bytes() == binary.read_bytes()


def test_install_paths_per_platform(tmp_path):
    home = tmp_path / "home"
    linux = packaging.install_paths("linux", {
        "HOME": str(home), "XDG_DATA_HOME": str(tmp_path / "xdg"),
        "XDG_BIN_HOME": str(tmp_path / "bin")})
    assert linux["root"] == tmp_path / "xdg" / "mstudio"
    assert linux["binary"] == tmp_path / "xdg" / "mstudio" / "bin" / "mstudio"
    assert linux["bin"] == tmp_path / "bin" / "mstudio"
    assert linux["desktop"] == tmp_path / "xdg" / "applications" \
        / f"{packaging.APP_ID}.desktop"
    assert linux["icon"] == tmp_path / "xdg" / "icons" / "hicolor" / "512x512" \
        / "apps" / f"{packaging.APP_ID}.png"
    assert linux["metainfo"] == tmp_path / "xdg" / "metainfo" \
        / f"{packaging.APP_ID}.metainfo.xml"
    default_linux = packaging.install_paths("linux", {"HOME": str(home)})
    assert default_linux["bin"] == home / ".local" / "bin" / "mstudio"
    assert default_linux["root"] == home / ".local" / "share" / "mstudio"

    macos = packaging.install_paths("macos", {"HOME": str(home)})
    assert macos["root"] == home / "Applications" / "mstudio.app"
    assert macos["binary"] == home / "Applications" / "mstudio.app" / "Contents" \
        / "MacOS" / "mstudio"
    assert macos["bin"] == home / ".local" / "bin" / "mstudio"
    assert macos["desktop"] is None

    windows = packaging.install_paths("win32", {
        "LOCALAPPDATA": str(tmp_path / "Local")})
    assert windows["root"] == tmp_path / "Local" / "Programs" / "mstudio"
    assert windows["binary"] == tmp_path / "Local" / "Programs" / "mstudio" / "bin" \
        / "mstudio.exe"
    assert windows["launcher_cmd"] == tmp_path / "Local" / "Programs" / "mstudio" / "bin" \
        / "mstudio.cmd"
    assert windows["desktop"] is None


def test_source_launcher_content(tmp_path):
    checkout = tmp_path / "My Checkout"
    posix = packaging.render_source_launcher(checkout, platform="linux")
    assert f"ROOT='{checkout.resolve()}'" in posix
    assert "exec python3 -m mariana.mstudio" in posix
    assert "PYTHONPATH" in posix
    windows = packaging.render_source_launcher(checkout, platform="win32")
    assert "py -3 -m mariana.mstudio %*" in windows
    assert f"PYTHONPATH={checkout.resolve()};" in windows


def test_install_and_uninstall_a_linux_binary(tmp_path):
    home = tmp_path / "home"
    xdg = tmp_path / "xdg"
    bin_dir = tmp_path / "bin"
    env = {"HOME": str(home), "XDG_DATA_HOME": str(xdg), "XDG_BIN_HOME": str(bin_dir)}
    paths = packaging.install_paths("linux", env)
    binary = _fake_binary(tmp_path)
    logs: list[str] = []
    result = packaging.install(binary, version_text="2.4.3", platform="linux",
                               environ=env, log=logs.append)
    assert result["mode"] == "binary" and result["dry_run"] is False
    assert paths["binary"].read_bytes() == binary.read_bytes()
    assert paths["bin"].is_symlink()
    assert os.readlink(paths["bin"]) == str(paths["binary"])
    desktop = paths["desktop"].read_text(encoding="utf-8")
    assert f"Exec={paths['bin']}" in desktop
    assert paths["icon"].is_file() and paths["icon_scalable"].is_file()
    assert paths["metainfo"].is_file()
    record = json.loads((paths["root"] / packaging.INSTALL_RECORD).read_text(encoding="utf-8"))
    assert record["version"] == "2.4.3" and record["mode"] == "binary"
    status = packaging.install_status(platform="linux", environ=env)
    assert status["installed"] is True and status["version"] == "2.4.3"
    assert status["command"] == str(paths["bin"])

    data_marker = paths["root"] / "agent-workspace" / "keep.txt"
    data_marker.parent.mkdir(parents=True)
    data_marker.write_text("keep", encoding="utf-8")
    assert packaging.uninstall(platform="linux", environ=env, dry_run=True, log=logs.append)
    assert paths["binary"].exists() and paths["bin"].is_symlink()
    removed = packaging.uninstall(platform="linux", environ=env, log=logs.append)
    assert str(paths["binary"]) in removed["removed"]
    assert not paths["binary"].exists()
    assert not paths["bin"].exists() and not paths["bin"].is_symlink()
    assert not paths["desktop"].exists() and not paths["icon"].exists()
    assert not paths["metainfo"].exists()
    assert not (paths["root"] / packaging.INSTALL_RECORD).exists()
    assert data_marker.read_text(encoding="utf-8") == "keep"
    assert not packaging.install_status(platform="linux", environ=env)["installed"]


def test_install_source_mode_writes_a_launcher(tmp_path):
    home = tmp_path / "home"
    xdg = tmp_path / "xdg"
    bin_dir = tmp_path / "bin"
    env = {"HOME": str(home), "XDG_DATA_HOME": str(xdg), "XDG_BIN_HOME": str(bin_dir)}
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    paths = packaging.install_paths("linux", env)
    result = packaging.install(None, checkout=checkout, platform="linux",
                               environ=env, version_text="2.4.3", log=lambda _m: None)
    assert result["mode"] == "source"
    launcher = paths["bin"]
    assert launcher.is_file() and os.access(launcher, os.X_OK)
    text = launcher.read_text(encoding="utf-8")
    assert str(checkout.resolve()) in text
    assert "python3 -m mariana.mstudio" in text
    assert paths["desktop"].is_file()
    record = json.loads((paths["root"] / packaging.INSTALL_RECORD).read_text(encoding="utf-8"))
    assert record["mode"] == "source"
    packaging.uninstall(platform="linux", environ=env, log=lambda _m: None)
    assert not launcher.exists() and not paths["desktop"].exists()


def test_install_dry_run_changes_nothing(tmp_path):
    env = {"HOME": str(tmp_path / "home"), "XDG_DATA_HOME": str(tmp_path / "xdg"),
           "XDG_BIN_HOME": str(tmp_path / "bin")}
    binary = _fake_binary(tmp_path)
    logs: list[str] = []
    result = packaging.install(binary, version_text="2.4.3", platform="linux",
                               environ=env, dry_run=True, log=logs.append)
    assert result["dry_run"] is True and logs
    assert not (tmp_path / "xdg").exists()
    assert not (tmp_path / "bin").exists()


def test_uninstall_preserves_an_unrelated_command_file(tmp_path):
    env = {"HOME": str(tmp_path / "home"), "XDG_DATA_HOME": str(tmp_path / "xdg"),
           "XDG_BIN_HOME": str(tmp_path / "bin")}
    paths = packaging.install_paths("linux", env)
    paths["bin"].parent.mkdir(parents=True)
    paths["bin"].write_text("#!/bin/sh\necho not mstudio\n", encoding="utf-8")
    logs: list[str] = []
    packaging.uninstall(platform="linux", environ=env, log=logs.append)
    assert paths["bin"].is_file()
    assert paths["bin"].read_text(encoding="utf-8") == "#!/bin/sh\necho not mstudio\n"
    assert any("kept" in line for line in logs)


def test_packages_folder_contains_shims_and_assets():
    packages = ROOT / "packages"
    shim = packages / "mstudio"
    assert shim.is_file() and os.access(shim, os.X_OK)
    assert "mariana.mstudio" in shim.read_text(encoding="utf-8")
    cmd = packages / "mstudio.cmd"
    assert cmd.is_file() and "mariana.mstudio" in cmd.read_text(encoding="utf-8")
    assert (packages / "build.py").is_file()
    assert (packages / "install.py").is_file()
    assert (packages / "entry.py").is_file()
    png = packages / "assets" / "mstudio.png"
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    svg = packages / "assets" / "mstudio.svg"
    assert "<svg" in svg.read_text(encoding="utf-8")
