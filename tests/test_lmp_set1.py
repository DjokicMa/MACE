"""LMP-SET1 (MARCUS_RULINGS round 70 Q6a): the LAMMPS OPT "Convergence" list on the force tolerance, as QE and
CRYSTAL ask theirs: 0 Loose · 1 Standard · 2 Tight · 3 Very tight · 4 Custom… (``mace/codes/lammps/prompts.py``), the
tier values in ``CODE_DEVIATIONS["lammps"]`` (``mace/calculations/deviations.py``). Standard is the generic 0.02 eV/Å
row, so Enter writes what it wrote before.

V2 for the numbers:
- the LAMMPS manual, ``minimize`` (https://docs.lammps.org/minimize.html, read 2026-11-10): "ftol = stopping
  tolerance for force (force units)", "Default: none"; MACE writes ``units metal`` (``lammps/write.py``), so ftol is
  in eV/Å;
- Standard 0.02 eV/Å: the generic row ``Deviation("min.force_tol", "OPT", "*", "mace_choice", 0.02)``
  (``deviations.py``; ``CalcSpec.fmax`` 0.02 eV/Å, ``mace/calculators/base.py:81``);
- MACE's tier factors (decision 33, the ``opt.grad_rms_tol`` rows: Loose × 3, Tight × 1/3, Very tight × 0.1) on 0.02
  eV/Å, as round native values never looser than the factor (round 49; round 52 Q4 (a), 3.33e-4 -> 3e-4):
  Loose 3 × 0.02 = 0.06; Tight 0.02 / 3 = 0.00667 -> 0.006; Very tight 0.1 × 0.02 = 0.002 eV/Å;
- ``minimize <etol> <ftol> <maxiter> <maxeval>``: etol 0 (the ``min.energy_tol`` row 0.0), maxiter 500 (the
  ``min.max_steps`` row), maxeval 5000 = 10 × max steps (the "Not set: 10 × max steps" line,
  tests/data/ux/lammps_diamond_opt.txt);
- the golden inputs: ``tests/data/lammps/golden_inputs/<id>/`` (README there), compared as
  ``tests/test_codes_lammps_write.py`` compares them.
"""
import json
import re
import shutil

import pytest

from mace import codes
from mace.codes import schema
from mace.core.selection import PartialSelection

import test_cli_code_lammps as T
import test_codes_lammps_write as plb
from test_cli_code_qe import child_env, driven, mace, p1_cif, sidecar_of, written

FF = {"method_class": "forcefield"}
UX = plb.REPO_ROOT / "tests" / "data" / "ux"
#: the six OPT golden folders (tests/data/lammps/golden_inputs/README.md)
OPT_CASES = [c for c in plb.CASES if c[2] == "OPT"]
#: the list as the walk prints it (QE's tier names, ``qe/prompts.py`` TIER_TEXT, UX item 28; values in V2 above)
LIST = ("  0: Loose (forces 0.06 eV/Å)\n"
        "  1: Standard (forces 0.02 eV/Å)\n"
        "  2: Tight (forces 0.006 eV/Å)\n"
        "  3: Very tight (forces 0.002 eV/Å)\n"
        "  4: Custom…\n")
PROMPT = "Select LAMMPS convergence (0-4) [Standard (forces 0.02 eV/Å)]: "
SELECT = r"Select LAMMPS convergence \(0-4\) \[[^\n]*\]: $"
KEEP = {"match": r"keep these default settings\? \[Y/n\] $", "answer": "n"}
NO_SAVE = {"match": r"save these options[^\n]*\[Y/n\] $", "answer": "n"}


def _sel(d=3, kind="OPT"):
    return PartialSelection(code="lammps", calc_type=kind, dimensionality=d, extra=dict(FF))


def _layout(sel):
    return codes.get("lammps").prompt_layout(sel)


def _minimize(folder):
    (lmp,) = [p for p in written(folder) if p.suffix == ".lmp"]
    return [ln.split() for ln in lmp.read_text(encoding="utf-8").splitlines() if ln.split()[:1] == ["minimize"]]


def _options(folder):
    return sidecar_of(folder)[1]["run"]["options"]


def _diamond(tmp_path, name):
    work = tmp_path / name
    work.mkdir()
    p1_cif(plb.diamond(), work / "diamond.cif")
    return work


def _drv(tmp_path, work):
    """The answer driver's own folder (its rules and transcript) beside ``work``, so ``written(work)`` is the run's."""
    out = tmp_path / ("drv-" + work.name)
    out.mkdir()
    return out


def _walk(tmp_path, work, rules, *args):
    proc, tr = driven(child_env(tmp_path), _drv(tmp_path, work), [KEEP, NO_SAVE] + list(rules), [r"[\s\S]"],
                      "convert", "--code", "lammps", "--calc-type", "OPT", *args, cwd=work, max_prompts=400)
    assert proc.returncode == 0, (proc.stdout[-2000:], proc.stderr[-3000:], tr and tr.get("error"))
    return proc, "".join(q["question"] + (q["answer"] or "") + "\n" for q in tr["questions"])


# --- 1. Enter-through: the six OPT golden folders, unchanged ---------------------------------------------------------

def _enter_through(prompt):
    if re.search(r"keep these default settings\? \[Y/n\] $", prompt):
        return "n"
    if re.search(r"advanced settings\? \[y/N\] $", prompt):
        return "y"
    return ""


@pytest.mark.parametrize("case", OPT_CASES, ids=[c[0] for c in OPT_CASES])
def test_enter_through_inputs_are_the_golden_folders(case, tmp_path, monkeypatch):
    """Every question asked (the defaults gate "n", each Advanced gate "y") and Enter at each: the walk types
    nothing, and the files written from it are the golden folder's, token by token (in process); through mace_cli
    the batch run equals the in-process write of the CLI's own structure (``run_case``) and the interactive
    Enter-through walk writes the batch run's files byte for byte."""
    T._ase()
    gid, sid, kind, ff, values = case
    d = T.DIMS[sid]
    sel = _sel(d)
    typed = schema.ask(schema.specs_for(sel), sel, label="LAMMPS", values=dict(values), read=_enter_through,
                       write=lambda text: None, layout=_layout(sel))
    assert typed == {}, typed
    work, paths = plb.write(codes.get("lammps"), tmp_path, plb.STRUCTURES[sid](), kind, {**values, **typed}, ff,
                            material=sid)
    for p in paths:
        assert plb.same_tokens(plb.without_inputs_text(p) if p.name.endswith(".mace.json") else p.read_text(
            encoding="utf-8"), plb._stored(plb.GOLDEN / gid, p.name)) == "", \
            (gid, p.name)
    batch, record = T.run_case(case, tmp_path, monkeypatch)
    assert record["run"]["options"]["min.force_tol"] == {"note": "MACE's choice", "origin": "deviation",
                                                         "value": 0.02}
    walk = tmp_path / "walk"
    walk.mkdir()
    (cif,) = batch.glob("*.cif")
    shutil.copy(cif, walk / cif.name)
    args = ["--method-forcefield", ff, "--dimensionality", str(d), *T.flags_for("lammps", kind, values, T.FF),
            cif.name]
    proc, tr = driven(child_env(tmp_path), _drv(tmp_path, walk), T.WALK, [r"[\s\S]"], "convert", "--code", "lammps",
                      "--calc-type", kind, *args, cwd=walk, max_prompts=400)
    assert proc.returncode == 0, (proc.stdout[-2000:], proc.stderr[-3000:], tr and tr.get("error"))
    assert [q["answer"] for q in tr["questions"] if re.search(SELECT, q.get("prompt") or "")] in ([], [None], [""])
    T.compare(walk, batch)


# --- 2. the resolved defaults --------------------------------------------------------------------------------------

@pytest.mark.parametrize("d", [3, 2, 1, 0])
def test_resolved_defaults_unchanged(d):
    """``min.force_tol`` becomes tiered with no tier group for ``min``: Standard is the generic row, so every value,
    origin and note equals ``tests/data/ux/resolved_base.json`` (the pin of ``tests/test_ux_contract.py``)."""
    base = json.loads((UX / "resolved_base.json").read_text(encoding="utf-8"))
    sel = _sel(d)
    resolved, _ = schema.validate_with_origins(schema.specs_for(sel), {}, sel, source="plan")
    now = {k: {"value": schema._thaw(r.value), "origin": r.origin, "note": r.note} for k, r in sorted(resolved.items())}
    assert now == base["lammps|OPT|%d" % d]
    assert now["min.force_tol"] == {"value": 0.02, "origin": "deviation", "note": "MACE's choice"}


# --- 3. the list ---------------------------------------------------------------------------------------------------

def test_convergence_list(tmp_path):
    """The walk lists the tiers and Custom… in the force tolerance's place; 2 writes ftol 0.006 and records it as
    the user's; Custom… asks the force, then the energy tolerance; ``--min-force-tol 0.006`` writes the same input
    as picking Tight. Every dimensionality offers every tier."""
    T._ase()
    tight = _diamond(tmp_path, "tight")
    proc, text = _walk(tmp_path, tight, [{"match": SELECT, "answer": "2"}], "diamond.cif")
    assert LIST + PROMPT + "2\n" in text, text
    assert "force tolerance (eV/Å) [" not in text and "energy tolerance [" not in text      # R10: one control
    assert "    Convergence: Standard (forces 0.02 eV/Å) · MACE\n" in proc.stdout
    assert _minimize(tight) == [["minimize", "0", "0.006", "500", "5000"]]
    tol = _options(tight)["min.force_tol"]
    assert (tol["value"], tol["origin"]) == (0.006, "user")

    custom = _diamond(tmp_path, "custom")
    _, text = _walk(tmp_path, custom, [{"match": SELECT, "answer": "4"},
                                       {"match": r"force tolerance \(eV/Å\) \[0\.02\]: $", "answer": "0.013"},
                                       {"match": r"energy tolerance \[0\]: $", "answer": "1e-8"}], "diamond.cif")
    at = text.index(PROMPT + "4\n")
    assert text.index("force tolerance (eV/Å) [0.02]: 0.013") > at
    assert text.index("energy tolerance [0]: 1e-8") > text.index("force tolerance (eV/Å) [0.02]: 0.013")
    ((word, etol, ftol, steps, evals),) = _minimize(custom)
    assert (word, float(etol), float(ftol), steps, evals) == ("minimize", 1e-8, 0.013, "500", "5000")
    opts = _options(custom)
    assert (opts["min.force_tol"]["value"], opts["min.force_tol"]["origin"]) == (0.013, "user")
    assert (opts["min.energy_tol"]["value"], opts["min.energy_tol"]["origin"]) == (1e-8, "user")

    flag = _diamond(tmp_path, "flag")
    proc = mace(child_env(tmp_path), "convert", "--code", "lammps", "--batch", "--calc-type", "OPT", "--min-force-tol",
                "0.006", "diamond.cif", cwd=flag)
    assert proc.returncode == 0, proc.stderr[-3000:]
    T.compare(flag, tight)

    for d in (3, 2, 1, 0):
        sel = _sel(d)
        (m,) = [q for q in _layout(sel).merged if q.id == "min.convergence"]
        assert (m.text, m.section, m.keys, m.start) == ("Convergence", "optimization",
                                                        ("min.force_tol", "min.energy_tol"), 0)
        current = {k: r.value for k, r in schema.validate_with_origins(schema.specs_for(sel), {}, sel,
                                                                       source="plan")[0].items()}
        opts = schema.merged_options(m, d, current)
        assert ["  %d: %s\n" % (n, o.label) for n, o in enumerate(opts)] == LIST.splitlines(True), d
        assert all(o.offered for o in opts), d
        assert [dict(o.values) for o in opts] == [{"min.force_tol": 0.06}, {"min.force_tol": 0.02},
                                                  {"min.force_tol": 0.006}, {"min.force_tol": 0.002}, {}]
        assert opts[-1].asks == ("min.force_tol", "min.energy_tol")


# --- 4. the GUI form and the CLI --------------------------------------------------------------------------------------

class _St:
    def __init__(self, root):
        self.root = root.resolve()

    def resolve(self, rel, must_exist=True):
        return (self.root / rel).resolve()

    def rel(self, p):
        return p.resolve().relative_to(self.root).as_posix()


class _Handler:
    def __init__(self, st):
        self.state, self.headers, self.out = st, {}, None

    def _json(self, obj, status=200, timing=""):
        self.out = (status, json.loads(json.dumps(obj)))

    def _error(self, status, message):
        self.out = (status, {"error": message})


def test_gui_form_equals_the_cli(tmp_path):
    """Setup's form (``/api/setup/form`` in process) lists the CLI's choices with the CLI's numbers and its default
    line is the CLI banner's line; the command for its Tight choice writes the CLI's Tight input."""
    T._ase()
    from mace.gui import code_setup, server
    root = _diamond(tmp_path, "proj")
    h = _Handler(_St(root))
    server._setup_form_route(h, {"selection": {"code": "lammps", "calc_type": "OPT"}, "values": {},
                                 "path": "diamond.cif"})
    status, form = h.out
    assert status == 200, form
    (q,) = [x for x in form["layout"]["merged"] if x["id"] == "min.convergence"]
    assert "".join("  %d: %s\n" % (c["num"], c["label"]) for c in q["choices"]) == LIST
    assert (q["label"], q["default"]) == ("Convergence", "Standard (forces 0.02 eV/Å)")
    assert q["line"] == "Default 1 - Standard (forces 0.02 eV/Å) · MACE"
    cli = _diamond(tmp_path, "cli")
    proc, text = _walk(tmp_path, cli, [{"match": SELECT, "answer": "2"}], "diamond.cif")
    assert LIST + PROMPT in text
    assert "    Convergence: " + schema._without_position(q["line"][len("Default "):]) + "\n" in proc.stdout
    (tight,) = [c for c in q["choices"] if c["num"] == 2]
    h = _Handler(_St(root))
    code_setup.command_route(h, {"selection": {"code": "lammps", "calc_type": "OPT"}, "values": tight["values"],
                                 "path": "diamond.cif"})
    status, cmd = h.out
    assert status == 200, cmd
    gui = _diamond(tmp_path, "gui")
    proc = mace(child_env(tmp_path), *cmd["argv"], cwd=gui)
    assert proc.returncode == 0, (cmd["argv"], proc.stderr[-3000:])
    T.compare(gui, cli)


# --- 5. follow-ups ---------------------------------------------------------------------------------------------------

def _parent(**force):
    return {"min.force_tol": force["tol"], "min.energy_tol": 0.0}


@pytest.mark.parametrize("tol, line, default", [
    (0.006, "  2: Tight (forces 0.006 eV/Å)\n", "Tight (forces 0.006 eV/Å)"),
    (0.013, "  4: Custom… (forces 0.013 eV/Å)\n", "Custom… (forces 0.013 eV/Å)")])
def test_follow_up_shows_the_parent_tier(tol, line, default):
    """A same-code parent's recorded force tolerance is the child's default (repository law): the list shows the
    tier whose value it equals, else Custom… with the parent's value; Enter keeps it (nothing typed)."""
    sel = _sel(3)
    seen = []

    def read(prompt):
        seen.append(prompt)
        return _enter_through(prompt)
    typed = schema.ask(schema.specs_for(sel), sel, label="LAMMPS", read=read, write=seen.append,
                       layout=_layout(sel), parent_values=_parent(tol=tol))
    assert typed == {}, typed
    text = "".join(x if x.endswith(("\n", ": ")) else x + "\n" for x in seen)
    assert line in text
    assert "Select LAMMPS convergence (0-4) [%s]: " % default in text


@pytest.mark.parametrize("tol, default", [(0.006, "Tight (forces 0.006 eV/Å)"),
                                          (0.013, "Custom… (forces 0.013 eV/Å)")])
def test_follow_up_walk_shows_the_parent_tier(tmp_path, tol, default):
    """The same through mace_cli: an OPT child of a finished LAMMPS OPT run (PL-HP1's h3-hBN-opt, its record's
    ``min.force_tol`` set to ``tol``) shows the parent's tier as the default, and Enter writes the parent's ftol."""
    out = T._finished(tmp_path, "h3-hBN-opt")
    side = out.parent / "job.mace.json"
    record = json.loads(side.read_text(encoding="utf-8"))
    record["run"]["options"]["min.force_tol"] = {"note": "", "origin": "user", "value": tol}
    side.write_text(json.dumps(record), encoding="utf-8")
    proc, tr = driven(child_env(tmp_path), _drv(tmp_path, out.parent), [KEEP, NO_SAVE], [r"[\s\S]"], "convert",
                      "--code", "lammps", "--calc-type", "OPT", "job.log", cwd=out.parent, max_prompts=400)
    assert proc.returncode == 0, (proc.stdout[-2000:], proc.stderr[-3000:], tr and tr.get("error"))
    (lmp,) = [p for p in out.parent.glob("*.lmp") if p.name != "job.lmp"]
    mins = [ln.split() for ln in lmp.read_text(encoding="utf-8").splitlines() if ln.split()[:1] == ["minimize"]]
    assert [float(m[2]) for m in mins] == [tol]
    prompts = [q.get("prompt") or "" for q in tr["questions"]]
    assert "Select LAMMPS convergence (0-4) [%s]: " % default in prompts, prompts


#: the QE OPT list's Tight choice (tests/data/ux/qe_diamond_opt.txt:155; the QE Tight rows: forc_conv_thr 1e-3 Ry/bohr
#: × 0.3 rounded to 3e-4, CODE_DEVIATIONS["qe"], and etot_conv_thr 1e-4 Ry × 0.1 = 1e-5 Ry, decision 33)
QE_TIGHT = "Tight (forces 3e-4 Ry/bohr, energy 1e-5 Ry)"


def _pw_thresholds(folder):
    (pwi,) = [p for p in folder.glob("*.pwi")]
    got = dict(re.findall(r"^\s*(forc_conv_thr|etot_conv_thr)\s*=\s*(\S+)", pwi.read_text(encoding="utf-8"), re.M))
    return {k: float(v.replace("d", "e").replace("D", "e")) for k, v in got.items()}


def test_qe_follow_up_walk_shows_the_parent_tier(tmp_path):
    """The same walk for QE (CRT-P1 decisions, LMP-SET1 stop 3: one call site serves every code): an OPT child of a
    finished QE OPT run set up at Tight (``--opt-tier Tight``; the run's pw.x output is the F04 diamond relax
    fixture, tests/data/qe/F04_diamond_relax) shows Tight as the list's default and the banner's, and Enter writes the
    parent's thresholds (forc_conv_thr 3e-4, etot_conv_thr 1e-5)."""
    T._ase()
    parent = tmp_path / "parent"
    parent.mkdir()
    p1_cif(plb.diamond(), parent / "diamond.cif")
    proc = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", "--calc-type", "OPT", "--opt-tier", "Tight",
                "diamond.cif", cwd=parent)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert _pw_thresholds(parent) == {"forc_conv_thr": 3e-4, "etot_conv_thr": 1e-5}
    (side,) = parent.glob("*.mace.json")
    out = side.with_name(side.name[:-len(".mace.json")] + ".pwo")
    shutil.copy(plb.REPO_ROOT / "tests" / "data" / "qe" / "F04_diamond_relax" / "F04_diamond_relax.pwo", out)
    child = tmp_path / "child"
    child.mkdir()
    proc, tr = driven(child_env(tmp_path), _drv(tmp_path, child), [KEEP, NO_SAVE], [r"[\s\S]"], "convert", "--code",
                      "qe", "--calc-type", "OPT", str(out), cwd=child, max_prompts=400)
    assert proc.returncode == 0, (proc.stdout[-2000:], proc.stderr[-3000:], tr and tr.get("error"))
    assert _pw_thresholds(child) == {"forc_conv_thr": 3e-4, "etot_conv_thr": 1e-5}
    prompts = [q.get("prompt") or "" for q in tr["questions"]]
    assert "Select QE convergence (0-4) [%s]: " % QE_TIGHT in prompts, prompts
    assert "    Convergence: %s · " % QE_TIGHT in proc.stdout, proc.stdout[:3000]
