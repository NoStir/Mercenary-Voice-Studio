"""Build the portable x64 app with the Python standard library and MSVC."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
DIST = ROOT / "dist"
TITLE = "Mercenary Voice Studio"
PYTHON = Path(sys.base_prefix)


def manifest(name):
    return json.loads((ROOT / "build-support" / (name + ".json")).read_bytes())


def require(ok, reason):
    if not ok:
        raise SystemExit(str(reason))


def under(folder, key):
    p = folder / key
    require(not Path(key).anchor and ".." not in Path(key).parts and
            not any(os.path.isreserved(x) for x in Path(key).parts) and
            p.resolve().is_relative_to(folder.resolve()), f"Invalid path {key}")
    return p


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(offline):
    require(CACHE.resolve().is_relative_to(ROOT), "Unexpected cache location")
    for key, spec in manifest("downloads").items():
        target = under(CACHE, key)
        size, url, sha = spec["size"], spec["url"], spec["sha256"]
        require(url.startswith(("https://huggingface.co/", "https://files.pythonhosted.org/"))
                and 0 < size < 400_000_000, key)
        if target.exists():
            require(target.stat().st_size == size and digest(target) == sha,
                    f"Bad cached input. Remove this file and retry: {target}")
            continue
        require(not offline, f"Missing offline input {key}")
        print("Fetching", key, flush=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            part = Path(tmp) / "download"
            with urlopen(url, timeout=90) as response, part.open("xb") as out:
                require(response.geturl().startswith("https://"), "Insecure redirect")
                while chunk := response.read(1024 * 1024):
                    require(out.tell() + len(chunk) <= size, f"Oversized file {key}")
                    out.write(chunk)
            require(part.stat().st_size == size and digest(part) == sha, f"Bad download {key}")
            part.rename(target)
    print("All downloads verified.", flush=True)


def wheels():
    """Map only the reviewed members. No setup scripts or package installation."""
    wanted = manifest("runtime")
    selected = {}
    for name in manifest("downloads"):
        if not name.startswith("wheels/"):
            continue
        path = under(CACHE, name)
        with ZipFile(path) as z:
            for member in z.namelist():
                if member in wanted:
                    require(member not in selected, f"Duplicate dependency {member}")
                    selected[member] = path
    require(wanted.keys() == selected.keys(), f"Missing wheel entries {wanted.keys() - selected.keys()}")
    return selected


def validate_native():
    msg = "Use an x64 Native Tools Command Prompt with MSVC v143 and Windows SDK."
    require(os.environ.get("VSCMD_ARG_TGT_ARCH", "").lower() == "x64", msg)
    tools = {name: shutil.which(name + ".exe") for name in ("cl", "link", "rc")}
    require(all(tools.values()), msg)
    redist = os.environ.get("VCToolsRedistDir")
    require(redist, msg)
    crt = Path(redist) / "x64/Microsoft.VC143.CRT"
    require(crt.is_dir(), f"{msg} Missing {crt}")
    return tools, crt


def compile_launcher(tools, temp):
    for name in ("launcher.cpp", "studio.rc"):
        shutil.copyfile(ROOT / "native" / name, temp / name)
    shutil.copyfile(ROOT / "src/Studio/voice.ico", temp / "voice.ico")
    commands = [
        [tools["rc"], "/nologo", "/fo", "studio.res", "studio.rc"],
        [tools["cl"], "/nologo", "/std:c++17", "/utf-8", "/c", "/MT", "/O1", "/EHsc",
         "/W4", "/WX", "/Folauncher.obj", "launcher.cpp"],
        [tools["link"], "/nologo", "/machine:x64", "/subsystem:windows,10.00", "/incremental:no",
         "/dynamicbase", "/nxcompat", "/manifest:embed", "/out:Voice Studio.exe",
         "launcher.obj", "studio.res", "user32.lib", "kernel32.lib"],
    ]
    env = {k: v for k, v in os.environ.items() if k.upper() not in ("CL", "_CL_", "LINK", "_LINK_")}
    for cmd in commands:
        print(subprocess.list2cmdline(cmd), flush=True)
        subprocess.run(cmd, cwd=temp, check=True, env=env, creationflags=subprocess.IDLE_PRIORITY_CLASS)


def inputs(crt):
    files = {}
    seen = set()

    def add(key, source):
        require(source.is_file() and not source.is_symlink(), f"Missing or linked file {source}")
        under(DIST, key)
        require(key.casefold() not in seen, f"Duplicate target {key}")
        seen.add(key.casefold())
        files[key] = source

    for key in manifest("files"):
        add(key, under(ROOT / "src", key))
    for key, path in manifest("engine").items():
        add(key, under(PYTHON, path))
    for dll in manifest("redist"):
        add("Studio/engine/" + dll, under(crt, dll))
    for key in manifest("downloads"):
        if key.startswith("Studio/"):
            add(key, under(CACHE, key))
    add("Studio/engine/python314._pth", ROOT / "native/python314._pth")
    add("Notices/Studio-MIT.txt", ROOT / "LICENSE")
    libs = {key: under(PYTHON / "Lib", key) for key in manifest("stdlib")}
    for path in libs.values():
        require(path.is_file() and not path.is_symlink(), f"Missing Python library {path}")
    targets = [*files, *manifest("runtime").values(), "Voice Studio.exe", "Studio/engine/python314.zip"]
    require(len(targets) == len(set(k.casefold() for k in targets)), "Overlapping build targets")
    for key in targets:
        under(DIST, key)
    return files, libs, sorted(targets)


def build(offline, zip_output):
    tools, crt = validate_native()
    require(DIST.resolve().is_relative_to(ROOT), "Unexpected output location")
    dest = DIST / TITLE
    archive = DIST / (TITLE + " - Windows x64.zip")
    require(not dest.exists() and not (zip_output and archive.exists()),
            "Move the existing dist folder aside before rebuilding.")
    fetch(offline)
    selected = wheels()
    files, libs, targets = inputs(crt)
    DIST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DIST) as scratch:
        temp = Path(scratch)
        compile_launcher(tools, temp)
        stage = temp / TITLE
        files["Voice Studio.exe"] = temp / "Voice Studio.exe"
        print("Assembling app...", flush=True)
        for key, src in files.items():
            dst = stage / key
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        with ZipFile(stage / "Studio/engine/python314.zip", "x", ZIP_DEFLATED, compresslevel=3) as z:
            for key, src in libs.items():
                z.write(src, key)
        runtime = manifest("runtime")
        for wheel in sorted(set(selected.values())):
            with ZipFile(wheel) as z:
                for member, path in selected.items():
                    if path == wheel:
                        dst = stage / runtime[member]
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        with z.open(member) as source, dst.open("xb") as out:
                            shutil.copyfileobj(source, out)
        actual = sorted(p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file())
        require(actual == targets, "Unexpected output inventory")
        if zip_output:
            print("Compressing portable ZIP...", flush=True)
            tmp = temp / archive.name
            with ZipFile(tmp, "x", ZIP_DEFLATED, compresslevel=6) as z:
                for key in targets:
                    z.write(stage / key, TITLE + "/" + key)
            with ZipFile(tmp) as z:
                require(z.testzip() is None, "ZIP verification failed")
            print("SHA256", digest(tmp))
            tmp.rename(archive)
        stage.rename(dest)
    print("Built", dest / "Voice Studio.exe")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-only", action="store_true", help="Cache and verify dependencies only")
    parser.add_argument("--offline", action="store_true", help="Require a populated cache")
    parser.add_argument("--zip", action="store_true", help="Also make a portable Windows ZIP")
    args = parser.parse_args()
    require(sys.platform == "win32" and sys.version_info[:2] == (3, 14)
            and sysconfig.get_platform() == "win-amd64" and not sysconfig.get_config_var("Py_GIL_DISABLED"),
            "Use standard x64 CPython 3.14 for Windows with Tcl/Tk.")
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 64)
    if args.fetch_only:
        require(not args.zip, "Use --zip with a full build")
        fetch(args.offline)
        wheels()
    else:
        build(args.offline, args.zip)


if __name__ == "__main__":
    main()
