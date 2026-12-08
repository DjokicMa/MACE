"""Adapters for tests/data/listed_changes/M10-mu-prompt.json, M10-register-order.json and
M10-launch-order.json (audit M10; fifteenth round Q3).

Each builds its folders in a fresh temporary directory and removes it: `opt2d3_transport` runs
`mace opt2d3 --non-interactive -t TRANSPORT` on a suite output copied alone (golden item 3's layout);
`scan_order` runs the database scan on a tree whose walk returns the given order; `array_tasks` runs
`mace submit --array --nosubmit` with `os.listdir` returning the given order for the decks' folder.
"""
import json
import lzma
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
SUITE = REPO / "examples" / "suite"


def _env(**extra):
    env = {k: v for k, v in os.environ.items()
           if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    env.update(MACE_FOLDER_SETTINGS="none", MACE_NO_BANNER="1", **extra)
    return env


def opt2d3_transport(text):
    """text: a suite output (repo-relative, .out.xz). Returns the exit code, whether the absolute μ
    question was asked, and whether a deck was written."""
    src = REPO / text.strip()
    stem = src.name[:-len(".out.xz")]
    with tempfile.TemporaryDirectory() as tmp:
        # A private parent: the Fermi sibling scan (sibling_property_runs) also looks one level up
        # from the output's folder, so with the output straight in the temp dir it would see the
        # shared $TMPDIR and another test's DOSS/BAND run there (the --dist load race).
        root = Path(tmp) / "run"
        root.mkdir()
        (root / f"{stem}.out").write_bytes(lzma.decompress(src.read_bytes()))
        d12 = src.with_name(f"{stem}.d12")
        if d12.is_file():
            shutil.copyfile(d12, root / f"{stem}.d12")
        (root / f"{stem}.f9").write_text("fort9 placeholder\n")
        p = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "opt2d3", "-i", f"{stem}.out",
                            "--non-interactive", "-o", "out", "-t", "TRANSPORT", "--transport-k", "standard"],
                           cwd=str(root), env=_env(), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           timeout=300)
        out = root / "out"
        return {"rc": p.returncode, "asked_absolute_mu": "Minimum μ (eV, absolute)" in p.stdout,
                "deck": bool(out.is_dir() and list(out.glob("*.d3")))}


def scan_order(text):
    """text: output paths, one per line, in the order the file system lists them. Each is a completed
    suite SP output. Returns the scan's order (paths relative to the scanned folder)."""
    from mace.database.populate_completed_jobs import scan_for_completed_calculations
    rels = [ln.strip() for ln in text.splitlines() if ln.strip()]
    data = lzma.decompress((SUITE / "3-slab-2d" / "graphene" / "SP" / "graphene_sp.out.xz").read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "tree"
        for rel in rels:
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_bytes(data)
        listed = [root / rel for rel in rels]
        with mock.patch.object(Path, "rglob", lambda self, pattern: iter(listed)):
            found = scan_for_completed_calculations(root)
        return [Path(c["output_file"]).relative_to(root).as_posix() for c in found]


# os.listdir of the decks' folder returns MACE_M10_ORDER's names first, in that order
_LISTING = ("import json, os, sys, runpy; _l = os.listdir; _d = os.path.realpath(sys.argv[2]); "
            "_o = json.loads(os.environ['MACE_M10_ORDER']); "
            "_k = lambda n: _o.index(n) if n in _o else len(_o); "
            "os.listdir = lambda p='.': sorted(_l(p), key=_k) if os.path.realpath(p) == _d else _l(p); "
            "sys.path.insert(0, sys.argv[1]); sys.argv = sys.argv[3:]; "
            "runpy.run_path(sys.argv[0], run_name='__main__')")
_BAND_D3 = "BAND\nX\n2 8 50 1 8 1 0\n 0 0 0  4 0 4\n 4 0 4  4 2 4\nEND\n"


def array_tasks(text, kind):
    """text: deck names (no extension), one per line, in the order the folder lists them; kind: d12 or
    d3. Returns the jobs by task index of the array's manifest.tsv."""
    from array_helpers import SP_D12
    from fake_slurm import FakeSlurm
    names = [ln.strip() for ln in text.splitlines() if ln.strip()]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fake = FakeSlurm(root)
        env = dict(fake.env)
        home = root / "home"
        home.mkdir()
        env.update(HOME=str(home), USER="tester", MACE_HOSTNAME="dev-amd20.hpcc.msu.edu")
        env.pop("MACE_HOME", None)
        env.pop("PYTHONPATH", None)
        decks = root / "decks"
        decks.mkdir()
        listing = []
        for n in names:
            if kind == "d12":
                (decks / f"{n}.d12").write_text(SP_D12)
                listing.append(f"{n}.d12")
            else:
                (decks / f"{n}.d3").write_text(_BAND_D3)
                (decks / f"{n}.f9").write_text("wavefunction")
                listing += [f"{n}.d3", f"{n}.f9"]
        env["MACE_M10_ORDER"] = json.dumps(listing)
        p = subprocess.run([sys.executable, "-c", _LISTING, str(REPO), str(decks), str(REPO / "mace_cli"),
                            "--no-banner", "submit", "--array", "--nosubmit", "decks"],
                           cwd=str(root), env=env, capture_output=True, text=True, timeout=600)
        manifests = sorted(decks.glob(".mace_arrays/arr_*/manifest.tsv"))
        if p.returncode or len(manifests) != 1:
            raise ValueError(f"mace submit rc={p.returncode}, {len(manifests)} manifest(s): "
                             f"{(p.stdout + p.stderr)[-800:]}")
        rows = [ln.split("\t") for ln in manifests[0].read_text().splitlines() if ln and not ln.startswith("#")]
        return [r[2] for r in rows]
