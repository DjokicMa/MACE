"""Adapters for the FIX-W11c listed-change pins (tests/data/listed_changes/{W11c-soc-functional,
W11c-node-exclusion}.json, and FIX-W11c's cases in B1-temperature.json).

Each pin case calls ``adapter(text, *args, **kwargs)`` (tests/test_listed_changes.py):

    submit_exclude  text = the options of a ``mace submit`` route ("", "--walltime 1:00:00", "--track",
                    "--array --track --walltime 1:00:00", ...); kind = "d12" or "d3". Two decks are
                    submitted through the real CLI with the fake SLURM on PATH, on MSU HPCC (its AMD20
                    nodes amr-000, amr-001, nvf-000 and one other node); returns the ``#SBATCH
                    --exclude=`` value of the job scripts sbatch received (an array's wrapper with
                    --array), None for none, a sorted list when they differ
    soc_step_functional
                    text = a route: "spec" (``mace workflow --spec`` with a CIF input and a spin-orbit SP_2
                    after OPT_1, its later steps written by the engine as a job's completion would) or
                    "quick start" (``mace workflow --quick-start`` from the CIF, then ``mace opt2d12`` with
                    a spin-orbit template on its first deck) or "builder" (the GUI workflow builder's SOC
                    step form inheriting HSE06-D3); returns the SOC deck's functional, the note
                    the CLI printed and whether the deck was refused
    smearing_default
                    opt2d12's Fermi smearing menu answered "temperature-based" and an empty temperature:
                    the width it stores (Ha, 8 decimals) and that width in K
"""
import builtins
import contextlib
import io
import json
import re
import shlex
import site
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MACE_CLI = REPO_ROOT / "mace_cli"
NODES = "".join(f"NodeName={n} Arch=x86_64 State=IDLE\n" for n in ("amr-000", "amr-001", "nvf-000", "skl-001"))
AMD20 = "amr-[000-001],nvf-000"
D12 = """TESTGEOM
CRYSTAL
0 0 0
227
3.5
1
6 0.125 0.125 0.125
END
6 2
0 0 2 2. 1.
 8.0 1.0
 2.0 1.0
0 1 1 4. 1.
 1.0 1.0 1.0
99 0
END
DFT
B3LYP
END
SHRINK
8 8
END
"""
D3 = "BAND\nTESTBAND\n2 8 50 1 8 1 0\n 0 0 0  4 0 4\n 4 0 4  4 2 4\nEND\n"
PBTE_CIF = """data_PbTe
_symmetry_space_group_name_H-M   'F m -3 m'
_symmetry_Int_Tables_number      225
_cell_length_a   6.462
_cell_length_b   6.462
_cell_length_c   6.462
_cell_angle_alpha   90
_cell_angle_beta    90
_cell_angle_gamma   90
loop_
_symmetry_equiv_pos_as_xyz
  'x, y, z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Pb1 Pb 0.0 0.0 0.0 1.0
Te1 Te 0.5 0.5 0.5 1.0
"""
# a spin-orbit SP the CLI can write for PbTe (the GUI builder's suggested choices): the bundled
# triple-zeta library and the official SOC basis set of its heavy atoms
SOC_SPEC_OVERRIDES = {"soc": True, "soc_basis": "pob-tzvp-rev2-soc",
                      "basis_modifications": {"new_basis": "full.basis.triplezeta", "basis_set_type": "EXTERNAL"}}
SOC_TEMPLATE = {"calculation_type": "SP", "soc": True, "soc_basis": "pob-tzvp-rev2-soc",
                "basis_set_type": "EXTERNAL", "basis_set": "full.basis.triplezeta"}


def _env(root, fake):
    env = dict(fake.env)
    home = root / "home"
    home.mkdir(exist_ok=True)
    env.update(HOME=str(home), PYTHONUSERBASE=site.getuserbase(), USER="tester",
               MACE_HOSTNAME="dev-amd20.hpcc.msu.edu", XDG_CACHE_HOME=str(root / "cache"))
    for k in ("MACE_HOME", "PYTHONPATH", "COLORTERM", "TERM"):
        env.pop(k, None)
    return env


def _mace(cwd, env, *args, stdin=""):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(cwd), env=env,
                          input=stdin, capture_output=True, text=True, timeout=600)


def submit_exclude(text, kind="d12"):
    from fake_slurm import FakeSlurm
    with tempfile.TemporaryDirectory(prefix="w11c-") as d:
        root = Path(d)
        fake = FakeSlurm(root / "fs", {"nodes": NODES})
        env = _env(root, fake)
        decks = root / "decks"
        decks.mkdir()
        for name in ("a", "b"):
            if kind == "d3":
                (decks / f"{name}.d3").write_text(D3)
                (decks / f"{name}.f9").write_text("wavefunction")
            else:
                (decks / f"{name}.d12").write_text(D12)
        r = _mace(root, env, "submit", *shlex.split(text), "decks", stdin="\n" * 80)
        if r.returncode != 0:
            return {"rc": r.returncode, "tail": (r.stdout + r.stderr)[-400:]}
        found = set()
        for call in fake.calls("sbatch"):
            if "--test-only" in call["argv"]:
                continue
            m = re.search(r"(?m)^#SBATCH --exclude=(\S+)", call.get("script_text") or "")
            found.add(m.group(1) if m else None)
        if len(found) == 1:
            return found.pop()
        return sorted(found, key=str) if found else {"sbatch": 0}


def _functional(deck):
    lines = [x.strip() for x in deck.splitlines()]
    if "DFT" not in lines:
        return None
    return next((x for x in lines[lines.index("DFT") + 1:] if x != "SPIN"), None)


def _soc_result(deck_text, log, refused, parent=None, with_log=False):
    m = re.search(r"SOC: (\S+ has no two-component form in CRYSTAL23, so .*?steps before it keep \S+?\.)",
                  " ".join(log.split()))
    note = m.group(1) if m else None
    res = {"functional": _functional(deck_text) if deck_text else None, "note": note, "refused": refused}
    if with_log:
        res.update(log=log, parent=_functional(parent) if parent else None)
    return res


def soc_step_functional(text, log=False):
    """See the module docstring; ``log``: also the CLI's output and the first step's functional."""
    from fake_slurm import FakeSlurm
    if text in ("spec", "quick start"):
        pytest.importorskip("ase")  # both start from a CIF, which NewCifToD12 reads with ase
    with tempfile.TemporaryDirectory(prefix="w11c-") as d:
        root = Path(d)
        fake = FakeSlurm(root / "fs")
        env = dict(_env(root, fake), MACE_SITE_CONFIG="none")
        copy = root / "copy"
        cifs = copy / "cifs"
        cifs.mkdir(parents=True)
        (cifs / "PbTe.cif").write_text(PBTE_CIF)
        if text == "spec":
            (copy / ".mace_preview_mirror").write_text("preview\n")
            (cifs / "spec.json").write_text(json.dumps({
                "version": 1, "inputs": {"type": "cif", "files": ["PbTe.cif"]}, "sequence": ["OPT", "SP"],
                "steps": {"SP_2": {"overrides": SOC_SPEC_OVERRIDES}}}))
            p = _mace(cifs, env, "workflow", "--spec", "spec.json", "--write-plan", "--json")
            w = json.loads(p.stdout)
            _mace(cifs, env, *w["launch"][1:])
            p = subprocess.run([sys.executable, "-m", "mace.workflow.projection", "--folder", str(cifs),
                                "--workflow-id", w["workflow_id"], "--json"], cwd=str(cifs),
                               env=dict(env, PYTHONPATH=str(REPO_ROOT)), capture_output=True, text=True,
                               timeout=600)
            out = json.loads(p.stdout)
            sp = next((s for s in out.get("steps") or [] if s["step"] == "SP_2"), None)
            deck = Path(sp["input_file"]).read_text() if sp else None
            first = sorted(p for p in cifs.rglob("*.d12") if "_sp" not in p.name.lower())
            return _soc_result(deck, p.stderr, sp is None, first[0].read_text() if first else None, log)
        if text == "quick start":
            _mace(cifs, env, "workflow", "--quick-start", "--cif-dir", ".", "--workflow", "basic_opt")
            first = sorted(p for p in cifs.rglob("*.d12") if ".mace" not in str(p))
            from mace.gui.workflow_build import stand_in
            parent = stand_in(root / "parent", "PbTe", first[0].read_text())
            (root / "soc.json").write_text(json.dumps(SOC_TEMPLATE))
            p = _mace(parent.parent, env, "opt2d12", "--out-file", parent.name, "--config-file",
                      str(root / "soc.json"), "--yes", "--output-dir", "out")
            decks = sorted((parent.parent / "out").glob("*.d12"))
            deck = decks[0].read_text() if decks else None
            return _soc_result(deck, p.stdout + p.stderr, not decks, first[0].read_text(), log)
        if text == "builder":
            # the workflow builder's SOC step form inheriting HSE06 with D3 (workflow_build.soc_problems)
            from mace.codes.crystal.d12 import soc_ecp as E
            from types import SimpleNamespace
            from mace.gui.workflow_build import soc_problems
            res = {"form": [{"id": "functional", "value": "HSE06"}, {"id": "dispersion", "raw": True}],
                   "problems": []}
            soc_problems(res, SimpleNamespace(soc_basis_problem=lambda i: None), 1)
            probs = [p for p in res["problems"] if p.get("field") == "soc"]
            note = next((p["message"] for p in probs if p["severity"] == "warning"), None)
            refused = any(p["severity"] == "error" for p in probs)
            return {"functional": None if refused else E.two_component_functional("HSE06-D3")[0],
                    "note": note, "refused": refused}
        raise ValueError(f"unknown route {text!r}")


def smearing_default(text):
    from mace.codes.crystal.d12 import d12_interactive as D
    answers = iter(["2", ""])
    real, real_yes = builtins.input, D.yes_no_prompt
    builtins.input = lambda *a, **k: next(answers, "")
    D.yes_no_prompt = lambda *a, **k: True
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            cfg = D.configure_smearing_with_defaults({"smearing": False, "smearing_width": 0.01})
    finally:
        builtins.input, D.yes_no_prompt = real, real_yes
    w = cfg["smearing_width"]
    return {"width": round(w, 8), "kelvin": round(w * 315775.0, 4)}
