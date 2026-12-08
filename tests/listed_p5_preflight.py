"""Adapter for the P5-A listed-change pin (tests/data/listed_changes/P5-preflight.json).

``which_crystal(text)`` builds the machine ``text`` describes (JSON) in a fresh temporary folder and
returns the name of the CRYSTAL build ``mace preflight`` picks there: ``find_crystal_binary()``, or
the GUI's ``fast_crystal()`` for ``"gui": true``, run in a subprocess with that machine's environment.
It then runs ``mace preflight mgo.d12 -j 1`` once (for the GUI with the ``--crystal-bin`` the GUI
passes) and checks that the build which ran is the one picked. Test-only; nothing in the product
imports this module.

The machine (every key optional):
  module          "present": a ``module`` command whose ``module load CRYSTAL/...`` gives crysGnu
                  (crysCray when PrgEnv-cray is loaded at login and not purged); "fails": its load of
                  CRYSTAL fails; "absent" (the default): no ``module`` command
  loaded          a build already loaded: ``$EBROOTCRYSTAL`` points at it
  path_crystal    a build whose ``bin`` is first on ``PATH``
  bin_dir         ``[crystal] bin_dir`` = that build's ``bin`` (no CRYSTAL module is pinned then)
  mace_crystal_bin, explicit   ``$MACE_CRYSTAL_BIN`` / the explicit path: that build's ``crystal``
  purge           ``[modules] purge`` (default true); prgenv: PrgEnv-cray loaded at login
  scf             ``[crystal] scf``
  gui             true: the GUI's fast path instead of the CLI's search
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MACE_CLI = REPO_ROOT / "mace_cli"
BUILDS = ("crysCray", "crysGnu")
DECK = """MgO
CRYSTAL
0 0 0
225
4.21
2
12 0.0 0.0 0.0
8 0.5 0.5 0.5
END
BASISSET
POB-TZVP-REV2
DFT
PBE0
ENDDFT
SHRINK
8 8
END
"""

_MODULE = {
    "present": ("module() {\n"
                '  echo "$*" >> "{T}/module_calls.log"\n'
                '  case "$1" in\n'
                "    purge) unset EBROOTCRYSTAL; LOADEDMODULES= ;;\n"
                '    load) case "$2" in CRYSTAL/*) case ":$LOADEDMODULES:" in\n'
                '            *:PrgEnv-cray:*) export EBROOTCRYSTAL="{T}/crysCray" ;;\n'
                '            *) export EBROOTCRYSTAL="{T}/crysGnu" ;; esac ;; esac\n'
                '          export LOADEDMODULES="$LOADEDMODULES:$2" ;;\n'
                "  esac\n"
                "}\n"
                "export -f module\n"),
    "fails": ("module() {\n"
              '  echo "$*" >> "{T}/module_calls.log"\n'
              '  case "$1" in load) return 1 ;; esac\n'
              "}\n"
              "export -f module\n"),
    # a login profile of the machine may define one (Lmod): this machine has none
    "absent": "unset -f module 2>/dev/null\nunset module 2>/dev/null\n",
}


def crystal_of(tmp, build):
    return str(Path(tmp) / build / "bin" / "crystal")


def make_world(tmp, spec):
    """Build the machine ``spec`` describes under ``tmp``; return its environment."""
    tmp = Path(tmp)
    for build in BUILDS:
        b = tmp / build / "bin"
        b.mkdir(parents=True, exist_ok=True)
        for exe in ("crystal", "Pcrystal", "Pproperties"):
            p = b / exe
            p.write_text(f'#!/bin/bash\necho "{build}/{exe}" >> "{tmp}/runs.log"\n'
                         'cat >/dev/null\necho " TESTPDIM  END - TERMINATION"\n')
            p.chmod(0o755)
    home = tmp / "home"
    home.mkdir(exist_ok=True)
    (home / ".bash_profile").write_text(_MODULE[spec.get("module", "absent")].replace("{T}", str(tmp)))
    toml = []
    if spec.get("bin_dir") or spec.get("scf"):
        toml.append("[crystal]")
        if spec.get("bin_dir"):
            toml.append(f'bin_dir = "{tmp / spec["bin_dir"] / "bin"}"')
        if spec.get("scf"):
            toml.append(f'scf = "{spec["scf"]}"')
    if "purge" in spec:
        toml += ["[modules]", f"purge = {'true' if spec['purge'] else 'false'}"]
    (tmp / "site.toml").write_text("\n".join(toml) + "\n")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SLURM_", "MACE_", "LMOD", "XDG_"))
           and k not in ("PYTHONPATH", "EBROOTCRYSTAL", "BASH_ENV", "MODULEPATH", "MODULESHOME",
                         "LOADEDMODULES", "COLORTERM", "TERM", "NO_COLOR")}
    path = "/usr/bin:/bin"
    if spec.get("path_crystal"):
        path = f"{tmp / spec['path_crystal'] / 'bin'}:{path}"
    env.update(HOME=str(home), PATH=path, LOADEDMODULES="PrgEnv-cray" if spec.get("prgenv") else "",
               MACE_SITE_CONFIG=str(tmp / "site.toml"), MACE_SITE_GROUP_CONFIG="none",
               XDG_CONFIG_HOME=str(tmp / "xdg"), XDG_CACHE_HOME=str(tmp / "cache"), MACE_NO_BANNER="1")
    if not spec.get("bin_dir"):
        env["MACE_CRYSTAL_MODULE"] = "CRYSTAL/23"
    if spec.get("loaded"):
        env["EBROOTCRYSTAL"] = str(tmp / spec["loaded"])
    if spec.get("mace_crystal_bin"):
        env["MACE_CRYSTAL_BIN"] = crystal_of(tmp, spec["mace_crystal_bin"])
    return env


def build_of(tmp, path):
    """The build a picked ``crystal`` path belongs to, None for none."""
    if path in (None, "", "None"):
        return None
    try:
        return Path(path).relative_to(tmp).parts[0]
    except ValueError:
        return "outside the test machine: " + path


_PICK = ("import sys; sys.path.insert(0, %r)\n"
         "explicit = sys.argv[2] or None\n"
         "if sys.argv[1] == 'gui':\n"
         "    from mace.gui.preflight import fast_crystal as pick\n"
         "else:\n"
         "    from mace.submission.preflight import find_crystal_binary as pick\n"
         "print(pick(explicit))\n")


def which_crystal(text):
    spec = json.loads(text)
    tmp = Path(tempfile.mkdtemp(prefix="p5pf-")).resolve()
    try:
        env = make_world(tmp, spec)
        explicit = crystal_of(tmp, spec["explicit"]) if spec.get("explicit") else ""
        r = subprocess.run([sys.executable, "-c", _PICK % str(REPO_ROOT), "gui" if spec.get("gui") else "cli",
                            explicit], env=env, cwd=str(tmp), capture_output=True, text=True, timeout=300)
        if r.returncode != 0:
            return "error: " + r.stderr[-500:]
        picked = r.stdout.strip().splitlines()[-1]
        build = build_of(tmp, picked)
        (tmp / "mgo.d12").write_text(DECK)
        if spec.get("gui"):
            args = ["--crystal-bin", picked] if build else ["--static-only"]
        else:
            args = ["--crystal-bin", explicit] if explicit else []
        p = subprocess.run([sys.executable, str(MACE_CLI), "preflight", "mgo.d12", "-j", "1", *args],
                           env=env, cwd=str(tmp), capture_output=True, text=True, timeout=300)
        log = tmp / "runs.log"
        ran = [ln.split("/")[0] for ln in (log.read_text().split() if log.exists() else [])]
        if ran != ([build] if build else []):
            return f"mismatch: picked {build}, mace preflight ran {ran} (exit {p.returncode})"
        return build
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
