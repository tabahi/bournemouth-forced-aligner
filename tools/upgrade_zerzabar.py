"""
Move BFA to another ZerZabar release, and keep it only if the tests pass.

    python tools/upgrade_zerzabar.py                     # the newest release on PyPI
    python tools/upgrade_zerzabar.py 0.1.2               # this one
    python tools/upgrade_zerzabar.py --source ../ZerZabar    # try a checkout before releasing it

It installs the library, writes the pin `zerzabar==X` in pyproject.toml and requirements.txt,
downloads every G2P model (the newest on the Hub: they are not pinned) and runs the whole test
suite. If anything fails, the files are put back and the old library is installed again.
Nothing is committed.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REQUIREMENT_FILES = [os.path.join(ROOT, name) for name in ("pyproject.toml", "requirements.txt")]

REQUIREMENT_RE = re.compile(r"\bzerzabar==([\w.]+)")


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def write(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def pypi(version=None):
    """PyPI's record of a release (default: the newest), or None if there is no such release."""
    url = f"https://pypi.org/pypi/zerzabar/{version + '/' if version else ''}json"
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return json.load(r)["info"]
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def pip_install(what):
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", what], check=True)


def installed_version():
    # A new process: this one may have imported the version that was just replaced.
    return subprocess.run([sys.executable, "-c", "import zerzabar; print(zerzabar.__version__)"],
                          cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def run_tests():
    env = {k: v for k, v in os.environ.items()
           if k not in ("ZERZABAR_MODELS", "ZERZABAR_REVISION", "HF_HUB_OFFLINE")}
    env["BFA_TEST_G2P"] = "all"             # download every model, skip none of its tests
    for args in (["tests/test_zerzabar.py"], []):           # the quick, telling ones first
        if subprocess.run([sys.executable, "-m", "pytest", *args], cwd=ROOT, env=env).returncode:
            return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("version", nargs="?", help="ZerZabar version (default: newest on PyPI)")
    ap.add_argument("--source", help="install from this checkout or wheel instead of PyPI")
    args = ap.parse_args()
    if args.version and args.source:
        ap.error("--source has its own version")

    before = {path: read(path) for path in REQUIREMENT_FILES}
    old = REQUIREMENT_RE.search(before[REQUIREMENT_FILES[0]]).group(1)
    version = args.version
    if not args.source:
        info = pypi(version)
        if info is None:
            raise SystemExit(f"zerzabar {version or ''} is not on PyPI")
        version = info["version"]

    ok = False
    try:
        pip_install(args.source or f"zerzabar=={version}")
        version = installed_version()
        print(f"zerzabar {old} -> {version}")
        for path in REQUIREMENT_FILES:
            write(path, REQUIREMENT_RE.sub(f"zerzabar=={version}", before[path]))
        ok = run_tests()
    finally:
        if not ok:
            for path, text in before.items():
                write(path, text)
            print(f"\nNot upgraded: the pin is back to zerzabar {old}.")
            try:
                pip_install(f"zerzabar=={old}")
            except subprocess.CalledProcessError:
                print(f"zerzabar {old} could not be installed again (is it on PyPI?). "
                      f"Install it by hand.")
    if not ok:
        raise SystemExit(1)
    print(f"\nUpgraded to zerzabar {version}. Review `git diff`, add a "
          f"CHANGELOG line and commit.")
    if pypi(version) is None:
        print(f"zerzabar {version} is NOT on PyPI yet: publish it before releasing BFA.")


if __name__ == "__main__":
    main()
