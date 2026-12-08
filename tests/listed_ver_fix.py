"""Adapters for the VER-FIX listed-change pins (tests/data/listed_changes/VER-*.json).

Each pin case calls ``adapter(text, *args, **kwargs)`` (tests/test_listed_changes.py):

    planner_choice  text = the answers typed at the workflow planner's first-step menu, one per
                    line (Enter past the last line; yes/no questions take their default); returns
                    the method keys of the configuration the menu builds
    deck_of         the same answers, then the deck `NewCifToD12.py --batch --options_file` writes
                    from that configuration for examples/gui/structures/MgO.cif; returns the
                    method block, from BASISSET to the first END or ENDDFT
    farm_calculations
                    text = the content of every output; two (or more) outputs in one folder,
                    recorded for one material, each with its own job id, go through
                    populate_database into a fresh materials.db; returns the number of
                    calculation rows
    method_label    text = a method name; mace.methods' descriptor as {name, dispersion, corrections}
    canonical       text = a method name; mace.methods.canonical_name
    batch_functional
                    text = a DFT functional; NewCifToD12 --batch for MgO.cif with it (use_dispersion as
                    given): {exit, refused (the wB97X refusal printed), functional (the deck's DFT line)}
"""
import builtins
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MGO_CIF = REPO_ROOT / "examples" / "gui" / "structures" / "MgO.cif"
METHOD_KEYS = ("method", "hf_method", "dft_functional", "basis_set", "use_dispersion")


def _config(text, menu, quiet=True):
    from mace.workflow import planner as planner_mod
    from mace.codes.crystal.d12 import menu_nav
    answers = iter(text.splitlines())
    saved_input, saved_yes_no, saved_nav = builtins.input, planner_mod.yes_no_prompt, menu_nav._REAL_INPUT
    # the planner's own questions and mace convert's method menus (configure_method, WF-METHOD), whose
    # menus and D3 question read through menu_nav, answer from ``text``; the planner's yes/no questions
    # take their default
    builtins.input = menu_nav._REAL_INPUT = lambda *a, **k: next(answers, "")
    planner_mod.yes_no_prompt = lambda prompt, default="yes", *a, **k: str(default).lower() == "yes"
    try:
        with tempfile.TemporaryDirectory() as tmp, \
                contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
            planner = planner_mod.WorkflowPlanner(work_dir=tmp)
            if menu == "basic":
                return planner.get_basic_customization("OPT")
            return planner.get_advanced_customization("OPT")
    finally:
        builtins.input, planner_mod.yes_no_prompt, menu_nav._REAL_INPUT = saved_input, saved_yes_no, saved_nav


def planner_choice(text, menu="basic"):
    cfg = _config(text, menu)
    return {k: cfg[k] for k in METHOD_KEYS if k in cfg}


def method_block(deck_text):
    lines = [ln.strip() for ln in deck_text.splitlines()]
    start = lines.index("BASISSET")
    for n in range(start + 1, len(lines)):
        if lines[n] in ("END", "ENDDFT"):
            return lines[start:n + 1]
    return lines[start:]


def write_deck(cfg, workdir):
    """The deck NewCifToD12.py --batch writes from ``cfg`` for MgO.cif, as text."""
    workdir = Path(workdir)
    cifs = workdir / "cif"
    cifs.mkdir()
    (cifs / "MgO.cif").write_bytes(MGO_CIF.read_bytes())
    options = workdir / "cfg.json"
    options.write_text(json.dumps(cfg))
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    proc = subprocess.run([sys.executable, str(REPO_ROOT / "Crystal_d12" / "NewCifToD12.py"), "--batch",
                           "--options_file", str(options), "--cif_dir", str(cifs), "--output_dir", str(workdir)],
                          capture_output=True, text=True, timeout=300, env=env, cwd=str(workdir))
    decks = sorted(workdir.glob("*.d12"))
    if proc.returncode != 0 or len(decks) != 1:
        raise ValueError("NewCifToD12 exit %s, %d decks: %s" % (proc.returncode, len(decks), proc.stderr[-400:]))
    return decks[0].read_text()


def deck_of(text, menu="basic"):
    cfg = _config(text, menu)
    with tempfile.TemporaryDirectory() as tmp:
        return method_block(write_deck(cfg, tmp))


def farm_calculations(text, names=("mat_sp.out", "mat_rerun_sp.out"), material="mat", calc_type="SP"):
    from mace.database.materials import MaterialDatabase
    from mace.database.populate_completed_jobs import populate_database
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        farm = Path(tmp) / "farm"
        farm.mkdir()
        calcs = []
        for job, name in enumerate(names, start=1):
            out = farm / name
            out.write_text(text)
            calcs.append({"material_id": material, "calc_type": calc_type, "output_file": str(out),
                          "input_file": None, "work_dir": str(farm), "completed": True,
                          "has_termination": True, "slurm_job_id": str(1000 + job)})
        db = MaterialDatabase(str(Path(tmp) / "materials.db"))
        populate_database(calcs, db)
        with db._get_connection() as conn:
            return conn.execute("SELECT COUNT(*) FROM calculations").fetchone()[0]


def method_label(text):
    """mace.methods' record of a method name: name, dispersion, corrections (None for an unknown name)."""
    from mace.methods import descriptor
    d = descriptor(text)
    return None if d is None else {"name": d.name, "dispersion": d.dispersion, "corrections": list(d.corrections)}


def canonical(text):
    """mace.methods.canonical_name of a method name."""
    from mace.methods import canonical_name
    return canonical_name(text)


WB97X_REFUSAL_START = "wB97X takes no D3 correction in CRYSTAL23"
MGO_CFG = {"calculation_type": "SP", "method": "DFT", "basis_set": "POB-TZVP-REV2", "basis_set_type": "INTERNAL",
           "dft_grid": "XLGRID", "is_spin_polarized": False}


def batch_functional(text, use_dispersion=False):
    """NewCifToD12 --batch for MgO.cif with dft_functional ``text``: exit status, whether the wB97X refusal was
    printed, and the functional line of the deck written (None when none was)."""
    cfg = dict(MGO_CFG, dft_functional=text, use_dispersion=use_dispersion)
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        (workdir / "cif").mkdir()
        (workdir / "cif" / "MgO.cif").write_bytes(MGO_CIF.read_bytes())
        (workdir / "cfg.json").write_text(json.dumps(cfg))
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        proc = subprocess.run([sys.executable, str(REPO_ROOT / "Crystal_d12" / "NewCifToD12.py"), "--batch",
                               "--options_file", str(workdir / "cfg.json"), "--cif_dir", str(workdir / "cif"),
                               "--output_dir", str(workdir)],
                              capture_output=True, text=True, timeout=300, env=env, cwd=str(workdir))
        decks = sorted(workdir.glob("*.d12"))
        functional = None
        if decks:
            lines = [ln.strip() for ln in decks[0].read_text().splitlines()]
            functional = lines[lines.index("DFT") + 1]
        return {"exit": proc.returncode, "refused": WB97X_REFUSAL_START in proc.stdout + proc.stderr,
                "functional": functional}
