"""Quantum ESPRESSO and LAMMPS setup through ``mace_cli`` and the real MCP server (REVIEW-P3-C C-5, C-6, C-8, C-14,
C-19; QE-MAG open items 1 and 3; QE-DIM's test 10).

- The writer's notes (``run.<code>.notes`` of the run record) are printed after the "Wrote" lines, and under
  ``--preview`` after the text on the standard error (Batch Setup reads the files from the standard output), each once
  and in the record's order; MCP ``setup_code_preview`` returns the same lines.
- The dimensionality's default treatment of a 2D or 0D structure (``'2D'``, Martyna-Tuckerman) is in the record's
  ``run.options`` with origin ``policy``; a 3D record is unchanged.
- A spin lock with starting moments (site or element keys) is refused with INPUT_PW's NOTE 2 (INPUT_PW 7.5,
  https://www.quantum-espresso.org/Doc/INPUT_PW.html#starting_magnetization: "If you fix the magnetization with
  tot_magnetization, do not specify starting_magnetization"), the same text on the CLI and MCP; nothing is written.
- Two site values that round to one species: the note names both values and the one written.
- ``--cif-dir`` of QE and LAMMPS reads ``*.mcif`` as CRYSTAL's does, each as the single file is written.
- The interactive k-point label with site keys names the mesh the input gets.
- A one-step QE SP plan writes the single setup's input for EC.

The CIFs are the example suite's and ``tests/data/mcif``'s (MACE's NiO: sites Ni1, Ni2, O1)."""
import json
import os
import re
import shutil
import sys
from pathlib import Path

import pytest

from helpers import REPO_ROOT
from test_cli_code_qe import child_env, driven, mace, written

SUITE = REPO_ROOT / "examples" / "suite"
EC_CIF = SUITE / "5-molecule-0d" / "EC" / "OPT" / "EC_opt.cif"
HBN_CIF = SUITE / "3-slab-2d" / "hBN" / "structure" / "hBN.cif"
DIAMOND_CIF = SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
MCIF = REPO_ROOT / "tests" / "data" / "mcif"
NIO_CIF = MCIF / "NiO_afm.cif"
NIO_MCIF = MCIF / "NiO_afm_R-3m.mcif"
#: INPUT_PW 7.5 starting_magnetization, NOTE 2 (the page read on 2026-11-16)
NOTE_2 = "if you fix the magnetization with tot_magnetization, do not specify starting_magnetization"


def _ase():
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
    pytest.importorskip("spglib", reason="the QE writer standardizes the cell with spglib")


def _work(tmp_path, *cifs, name="w"):
    work = tmp_path / name
    work.mkdir(parents=True)
    for c in cifs:
        shutil.copyfile(c, work / c.name)
    return work


def _record(folder):
    (rec,) = [p for p in written(folder) if p.name.endswith(".mace.json")]
    return json.loads(rec.read_text(encoding="utf-8"))["run"]


def _notes_after(stdout, marker):
    """The ``Note:`` lines after the last line that starts with ``marker``."""
    lines = stdout.splitlines()
    last = max(i for i, ln in enumerate(lines) if ln.startswith(marker))
    return [ln[len("Note: "):] for ln in lines[last + 1:] if ln.startswith("Note: ")]


# --- the writer's notes (C-5) ------------------------------------------------------------------------------------------

def test_convert_prints_the_records_notes_after_wrote_and_after_the_preview(tmp_path):
    _ase()
    env = child_env(tmp_path)
    flags = ("convert", "--code", "qe", "--batch", "--net-charge", "1", "--qe-assume-isolated", "none", "EC_opt.cif")
    work = _work(tmp_path, EC_CIF)
    p = mace(env, *flags, cwd=work)
    assert p.returncode == 0, p.stderr[-3000:]
    notes = _record(work)["qe"]["notes"]
    assert any("1/L error" in n for n in notes) and any(n.startswith("a periodic box") for n in notes)
    assert _notes_after(p.stdout, "Wrote ") == list(dict.fromkeys(notes))
    again = _work(tmp_path, EC_CIF, name="again")          # the pseudopotentials unpacked: the record's notes again
    p = mace(env, *flags, cwd=again)
    assert _notes_after(p.stdout, "Wrote ") == list(dict.fromkeys(_record(again)["qe"]["notes"]))
    pv = mace(env, *flags[:3], "--preview", *flags[3:], cwd=_work(tmp_path, EC_CIF, name="pv"))
    assert pv.returncode == 0, pv.stderr[-3000:]
    assert "&SYSTEM" in pv.stdout and "Note: " not in pv.stdout     # the standard output is the input's text alone
    assert [ln[len("Note: "):] for ln in pv.stderr.splitlines() if ln.startswith("Note: ")] == \
        _notes_after(p.stdout, "Wrote ")


def test_a_lammps_input_prints_its_records_notes(tmp_path):
    _ase()
    work = _work(tmp_path, HBN_CIF)
    p = mace(child_env(tmp_path), "convert", "--code", "lammps", "--batch", "--calc-type", "SP", "--lammps-box-margin",
             "150", "hBN.cif", cwd=work)
    assert p.returncode == 0, p.stderr[-3000:]
    notes = _record(work)["lammps"]["notes"]
    assert notes, "a box margin above 100 Å is noted (lammps/capabilities.py W_MARGIN)"
    assert _notes_after(p.stdout, "Wrote ") == list(dict.fromkeys(notes))


# --- the dimensionality's default treatment in the record (C-6) --------------------------------------------------------

@pytest.mark.parametrize("cif,value", [(EC_CIF, "martyna-tuckerman"), (HBN_CIF, "2D"), (DIAMOND_CIF, None)])
def test_the_dimensionality_default_treatment_is_a_policy_value_in_the_record(tmp_path, cif, value):
    _ase()
    work = _work(tmp_path, cif)
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", "--calc-type", "SP", cif.name, cwd=work)
    assert p.returncode == 0, p.stderr[-3000:]
    run = _record(work)
    entry = run["options"]["qe.assume_isolated"]
    if value is None:                                      # a 3D cell: pw.x's own default, unset as before
        assert entry == {"note": "", "origin": "none", "value": None}
        return
    assert entry == {"value": value, "origin": "policy", "note": "the dimensionality's default"}
    assert run["qe"]["assume_isolated"] == value
    (pwi,) = [f for f in written(work) if f.suffix == ".pwi"]
    assert "assume_isolated = '%s'" % value in pwi.read_text(encoding="utf-8")


# --- a spin lock with starting moments (C-19) ---------------------------------------------------------------------------

@pytest.mark.parametrize("moments", [("Ni1=0.6", "Ni2=-0.6"), ("Ni=0.5",)])
def test_a_spin_lock_with_starting_moments_is_refused_with_note_2(tmp_path, moments):
    _ase()
    work = _work(tmp_path, NIO_CIF)
    args = [a for m in moments for a in ("--qe-starting-magnetization", m)]
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", "--calc-type", "SP", "--spin-lock", "0",
             *args, "NiO_afm.cif", cwd=work)
    assert p.returncode == 2, p.stdout[-2000:] + p.stderr[-2000:]
    assert NOTE_2 in p.stderr and "drop one" in p.stderr, p.stderr[-2000:]
    assert written(work) == []


def test_a_spin_lock_alone_is_written(tmp_path):
    _ase()
    work = _work(tmp_path, NIO_CIF)
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", "--calc-type", "SP", "--spin-lock", "0",
             "NiO_afm.cif", cwd=work)
    assert p.returncode == 0, p.stderr[-3000:]
    (pwi,) = [f for f in written(work) if f.suffix == ".pwi"]
    text = pwi.read_text(encoding="utf-8")
    assert "tot_magnetization = 0" in text and "starting_magnetization" not in text


# --- two site values of one species (C-14) -----------------------------------------------------------------------------

def test_two_site_values_that_round_together_are_named_in_the_note(tmp_path):
    _ase()
    work = _work(tmp_path, NIO_CIF)
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", "--calc-type", "SP",
             "--qe-starting-magnetization", "Ni1=0.601,Ni2=0.604", "NiO_afm.cif", cwd=work)
    assert p.returncode == 0, p.stderr[-3000:]
    (pwi,) = [f for f in written(work) if f.suffix == ".pwi"]
    assert "starting_magnetization(1) = 0.601" in pwi.read_text(encoding="utf-8")
    notes = _record(work)["qe"]["notes"]
    hit = [n for n in notes if "0.601" in n and "0.604" in n]
    assert hit and "Ni1" in hit[0] and "Ni2" in hit[0] and "0.601 is written" in hit[0], notes


# --- --cif-dir reads magnetic CIFs (C-8) --------------------------------------------------------------------------------

@pytest.mark.parametrize("code,suffix", [("qe", ".pwi"), ("lammps", ".lmp")])
def test_cif_dir_reads_mcif_files_as_one_file_is_written(tmp_path, code, suffix):
    _ase()
    work = tmp_path / "w"
    _work(work, NIO_CIF, NIO_MCIF, name="cifs")
    env = child_env(tmp_path)
    p = mace(env, "convert", "--code", code, "--batch", "--calc-type", "SP", "--cif-dir", "cifs", cwd=work)
    assert p.returncode == 0, p.stderr[-3000:]
    assert "Found 2 CIF files to process" in p.stdout and "Processing cifs/NiO_afm_R-3m.mcif..." in p.stdout
    got = {f.name: f.read_bytes() for f in written(work / "cifs", keep=(".cif", ".mcif")) if f.suffix == suffix}
    assert len(got) == 2, sorted(got)
    alone = _work(tmp_path, NIO_MCIF, name="alone")
    p = mace(env, "convert", "--code", code, "--batch", "--calc-type", "SP", NIO_MCIF.name, cwd=alone)
    assert p.returncode == 0, p.stderr[-3000:]
    (one,) = [f for f in written(alone, keep=(".mcif",)) if f.suffix == suffix]
    assert got[one.name] == one.read_bytes()


# --- the k-point label with site keys (QE-MAG open item 1) -------------------------------------------------------------

def test_the_interactive_kmesh_label_names_the_written_mesh_with_site_keys(tmp_path):
    _ase()
    from mace import codes
    from mace.codes import cli, schema
    from mace.core.selection import PartialSelection
    sel = PartialSelection(code="qe", calc_type="SP", dimensionality=3, extra={"method_class": "dft"})
    specs = tuple(s for s in schema.specs_for(sel) if s.key != "calc_type")
    layout = codes.get("qe").prompt_layout(sel)
    known = schema.tui_known_questions(specs, label="QE", layout=layout) + list(cli.axis_regexes("QE").values())
    rules = [{"match": schema.layout_regexes("QE", layout)["defaults"], "answer": "y"}]
    work = _work(tmp_path, NIO_CIF)
    proc, tr = driven(child_env(tmp_path), tmp_path, rules, known, "convert", "--code", "qe", "--calc-type", "SP",
                      "--qe-starting-magnetization", "Ni1=0.6,Ni2=-0.6", "NiO_afm.cif", cwd=work)
    assert proc.returncode == 0, (proc.stderr[-3000:], tr and tr.get("error"))
    (pwi,) = [f for f in written(work) if f.suffix == ".pwi"]
    grid = re.search(r"K_POINTS automatic\n\s*(\d+) (\d+) (\d+)", pwi.read_text(encoding="utf-8")).groups()
    label = re.search(r"Automatic from the cell \((\d+) × (\d+) × (\d+)\)", proc.stdout)
    assert label is not None, proc.stdout[-3000:]
    assert label.groups() == grid, (label.group(0), grid)


# --- a one-step plan writes the single setup's input (QE-DIM test 10) --------------------------------------------------

def test_a_one_step_qe_sp_plan_writes_the_single_setups_ec_input(tmp_path):
    _ase()
    from test_engine_codes import Leg          # the synthetic pseudopotentials of user_site have no cutoff hint: 40 Ry
    leg = Leg(tmp_path)
    (tmp_path / "in").mkdir()
    cif = tmp_path / "in" / "EC_opt.cif"
    shutil.copyfile(EC_CIF, cif)
    (tmp_path / "spec.json").write_text(json.dumps({"version": 1, "inputs": {"type": "cif",
                                                                           "files": ["in/EC_opt.cif"]},
                                                    "template": "basic_opt"}))
    doc = json.loads(leg.mace("workflow", "--spec", "spec.json", "--write-plan", "--json", cwd=tmp_path).stdout)
    plan_file = Path(doc["plan_file"])
    p = json.loads(plan_file.read_text())
    p.update(plan_version=2, workflow_sequence=["SP"],
             step_configurations={"SP_1": {"code": "qe", "calculation_type": "SP", "options": {"qe.ecutwfc": 40}}})
    plan_file.write_text(json.dumps(p, indent=1))
    run = leg.mace(*[str(a) for a in doc["launch"][1:]], cwd=tmp_path, stdin="y\n" * 20)
    pwis = list(tmp_path.rglob("step_001_SP/*/*.pwi"))
    assert len(pwis) == 1, (run.stdout + run.stderr)[-3000:]
    (pwi,) = pwis
    ref = tmp_path / "ref"
    ref.mkdir()
    shutil.copyfile(EC_CIF, ref / "EC_opt.cif")
    leg.mace("convert", "--code", "qe", "--calc-type", "SP", "--batch", "--qe-ecutwfc", "40", "EC_opt.cif", cwd=ref)
    (ref_pwi,) = list(ref.glob("*.pwi"))
    assert pwi.name == ref_pwi.name
    assert pwi.read_text() == ref_pwi.read_text()


# --- MCP (the real server over stdio) ------------------------------------------------------------------------------------

@pytest.fixture
def mcp(tmp_path):
    from test_mcp_codes import _base_env
    from test_mcp_server import Client
    root = tmp_path / "root"
    root.mkdir()
    for c in (EC_CIF, NIO_CIF):
        shutil.copyfile(c, root / c.name)
    c = Client(root, "--transport", "builtin", env=_base_env(tmp_path))
    c.initialize()
    yield c, root
    assert c.close() == 0


def test_mcp_preview_returns_the_records_notes(tmp_path, mcp):
    _ase()
    c, root = mcp
    args = {"code": "qe", "calc_type": "SP", "structure": "EC_opt.cif",
            "values": {"qe_tot_charge": 1, "qe_assume_isolated": "none"}}
    c.call("setup_code_preview", args)                     # the first use unpacks the pseudopotentials
    r = c.call("setup_code_preview", args)
    assert not r["isError"], r["content"][0]["text"]
    got = r["structuredContent"]["notes"]
    work = _work(tmp_path, EC_CIF, name="cli")
    from test_mcp_codes import _cli_env
    p = mace(_cli_env(tmp_path), "convert", "--code", "qe", "--batch", "--calc-type", "SP", "--net-charge", "1",
             "--qe-assume-isolated", "none", "EC_opt.cif", cwd=work)
    assert p.returncode == 0, p.stderr[-3000:]
    notes = list(dict.fromkeys(_record(work)["qe"]["notes"]))
    assert got[-len(notes):] == notes and len(got) in (len(notes), len(notes) + 1), (got, notes)


def test_mcp_refuses_a_spin_lock_with_site_moments_with_the_clis_text(tmp_path, mcp):
    _ase()
    c, root = mcp
    r = c.call("setup_code_preview", {"code": "qe", "calc_type": "SP", "structure": "NiO_afm.cif",
                                      "values": {"spin_lock": 0, "qe_starting_magnetization": {"Ni1": 0.6,
                                                                                               "Ni2": -0.6}}})
    assert r["isError"], r
    text = r["content"][0]["text"]
    assert NOTE_2 in text and "drop one" in text, text
    assert sorted(p.name for p in root.iterdir()) == ["EC_opt.cif", "NiO_afm.cif"]


# --- a choice limit's call form (C-15) ----------------------------------------------------------------------------------

def test_a_choice_limit_is_called_in_its_own_form_whatever_its_kind(monkeypatch):
    """``_offered_choices`` reads the limit's signature: a function of the values alone, a ``functools.partial`` of
    a two-argument function and a callable object with ``(values, ctx)`` are each called in their own form."""
    import functools
    from mace.codes import schema
    from mace.core.options import OptionSpec
    spec = OptionSpec(key="x.pick", type="choice", choices=("a", "b"), choice_labels=("A", "B"), default=None)
    calls = []

    def two(values, ctx, why="two"):
        calls.append(("two", ctx))
        return {"b": (why, "short")}

    class Obj:
        def __call__(self, values, ctx=None):
            calls.append(("obj", ctx))
            return {"b": ("obj", "short")}

    for limit, want in ((lambda values: {"b": ("one", "short")}, "one"), (functools.partial(two, why="partial"),
                                                                            "partial"), (Obj(), "obj")):
        monkeypatch.setattr(schema, "_code_table", lambda code, name, limit=limit: {"x.pick": limit})
        got = schema._offered_choices(spec, {}, "the context", "qe")
        assert [(c.value, c.offered, c.reason) for c in got] == [("a", True, ""), ("b", False, want)]
    assert calls == [("two", "the context"), ("obj", "the context")]
