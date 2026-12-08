"""``mace convert --code lammps`` through ``mace_cli`` (QL-H1b; LAMMPS.md L2, LK6, LK37-LK39, the QL-H1b test row
`:604`, PLX-30).

(2) PL-B's goldens through the CLI, differentially (as QE's (1)): the structure of each of PL-B's factories
(``tests/test_codes_lammps_write.py``: the four diamond cases from ``bulk("C", "diamond", a=3.5668)``, the others a suite
CIF) written to a P1 CIF, converted by the CLI, and written again in-process from the same CIF read back through the
shared origin-resolving reader, with the CLI's run name and material id. The 2D/1D/0D cases pass ``--dimensionality``
(hBN 2, polyacetylene 1, EC 0; CRT-W18b m-b3); one case checks the detected default without it.

V2: the names ``SOD_md_lmp_nvt298p15K_UFF4MOF`` and ``diamond_ff_lmp_opt_UFF_boxrelax`` of LAMMPS.md L2 (`:144`); RF2's
text (LK38 `:520`: "the material name {m} cannot be written into a LAMMPS run name: rename the CIF"); C5's labels
"atoms only" and "cell and atoms" (``mace/codes/lammps/schema.py`` ``relax_label``; ruling 9, LC8), capitalized in the
list as UX-3 §1 writes them ("Atoms only", "Cell and atoms").
"""
import hashlib
import json
import re
import shutil

import pytest

from mace import codes
from mace.codes import schema
from mace.core.selection import PartialSelection

import test_codes_lammps_write as plb
from helpers import REPO_ROOT
from test_cli_code_qe import (DIAMOND_CC, DIAMOND_CIF, EC_CIF, HBN_CIF, child_env, compare, driven, flags_for,
                              in_process, mace, p1_cif, read_back, shortest, sidecar_of, written)

FF = "forcefield"
DIMS = {"EC": 0, "polyacetylene": 1, "hBN": 2, "diamond": 3, "SOD": 3}


def _ase():
    return pytest.importorskip("ase", reason="mace convert and the LAMMPS writer read structures with ASE")


# --- (1) the generated flags --------------------------------------------------------------------------------------

def test_generated_flags(tmp_path):
    env = child_env(tmp_path)
    md = mace(env, "convert", "--code", "lammps", "--calc-type", "MD", "--help", cwd=tmp_path)
    assert md.returncode == 0 and "--md-temperature" in md.stdout and "--method-forcefield" in md.stdout
    opt = mace(env, "convert", "--code", "lammps", "--calc-type", "OPT", "--help", cwd=tmp_path)
    assert "--lammps-supercell" in opt.stdout and "--min-force-norm" in opt.stdout
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    cif = p1_cif(plb.diamond(), work / "diamond.cif")
    bad = mace(env, "convert", "--code", "lammps", "--batch", "--calc-type", "OPT", "--min-force-norm", "nosuch",
               cif.name, cwd=work)
    spec = {s.key: s for s in schema.specs_for(PartialSelection(code="lammps", calc_type="OPT",
                                                                extra={"method_class": FF}))}["min.force_norm"]
    with pytest.raises(ValueError) as exc:
        schema.coerce(spec, "nosuch", source="cli")
    assert bad.returncode == 2 and str(exc.value) in bad.stderr
    # a triple flag of a code's parser takes three words (``schema.add_arguments``), so a CIF may follow it
    two = mace(env, "convert", "--code", "lammps", "--batch", cif.name, "--lammps-supercell", "2", "2", cwd=work)
    assert two.returncode == 2 and "--lammps-supercell: expected 3 arguments" in two.stderr and written(work) == []
    three = mace(env, "convert", "--code", "lammps", "--batch", "--calc-type", "SP", cif.name, "--lammps-supercell",
                 "5", "5", "5", cwd=work)          # RS1: diamond needs at least 5 5 5
    assert three.returncode == 0, three.stderr[-2000:]
    _, record = sidecar_of(work)
    assert record["lammps"]["supercell"] == [5, 5, 5]


def test_a_refused_force_field_names_the_definitions_reason(tmp_path):
    """REV-W18 finding 3 (R30): a force field ``options()`` refuses is refused with its reason, before the parser's
    choice error."""
    from mace.codes import base
    listed = base.options(PartialSelection(code="lammps", calc_type="OPT", extra={"method_class": FF}))["method"]
    for value in ("EQeq", "GFN-FF"):
        reason = next(c.reason for c in listed if c.value == value)
        assert reason
        proc = mace(child_env(tmp_path), "convert", "--code", "lammps", "--batch", "--method-forcefield", value,
                    "x.cif", cwd=tmp_path)
        assert proc.returncode == 2 and reason in proc.stderr, proc.stderr
        assert "invalid choice" not in proc.stderr


# --- (2) PL-B's goldens through the CLI, differential ------------------------------------------------------------

def run_case(case, tmp_path, monkeypatch, *, dimensionality_flag=True):
    gid, sid, kind, ff, values = case
    if kind == "MD":                    # the child draws its own seed: both sides type PL-B's 777 instead
        values = {**values, "md.seed": 777}
    structure = plb.STRUCTURES[sid]()
    d = DIMS[sid]
    work = tmp_path / "cli"
    work.mkdir()
    cif = p1_cif(structure, work / ("%s.cif" % sid))
    args = ["convert", "--code", "lammps", "--batch", "--calc-type", kind, "--method-forcefield", ff]
    if dimensionality_flag:
        args += ["--dimensionality", str(d)]
    proc = mace(child_env(tmp_path), *args, *flags_for("lammps", kind, values, FF), cif.name, cwd=work)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    side, record = sidecar_of(work)
    in_process("lammps", kind, read_back(cif, d), values, ff, None, side.name[:-len(".mace.json")],
               record["material_id"], tmp_path / "own", dimensionality=d, method_class=FF, monkeypatch=monkeypatch,
               site_text="")
    compare(work, tmp_path / "own")
    return work, record


@pytest.mark.parametrize("case", plb.CASES, ids=[c[0] for c in plb.CASES])
def test_goldens_through_the_cli(case, tmp_path, monkeypatch):
    _ase()
    run_case(case, tmp_path, monkeypatch)


def test_detected_dimensionality(tmp_path, monkeypatch):
    """Without ``--dimensionality`` the slab's vacuum gives 2 (``core.dimensionality.detect``)."""
    _ase()
    case = [c for c in plb.CASES if c[0] == "hBN-sp"][0]
    _, record = run_case(case, tmp_path, monkeypatch, dimensionality_flag=False)
    assert record["periodicity"] == 2


def test_ec_real_cif(tmp_path, monkeypatch):
    """CRT-W18b m-b4: EC's real-CIF differential runs under ``--code lammps``."""
    _ase()
    work = tmp_path / "cli"
    work.mkdir()
    shutil.copy(EC_CIF, work / EC_CIF.name)
    proc = mace(child_env(tmp_path), "convert", "--code", "lammps", "--batch", "--calc-type", "SP",
                "--dimensionality", "0", EC_CIF.name, cwd=work)
    assert proc.returncode == 0, proc.stderr[-3000:]
    side, record = sidecar_of(work)
    in_process("lammps", "SP", read_back(work / EC_CIF.name, 0), {}, "UFF4MOF", None, side.name[:-len(".mace.json")],
               record["material_id"], tmp_path / "own", dimensionality=0, method_class=FF, monkeypatch=monkeypatch,
               site_text="")
    compare(work, tmp_path / "own")


def test_two_origin_diamond(tmp_path):
    """QE's (1c) through ``--code lammps``: the data file holds a supercell of the 8- (or 2-) atom cell 1.5349 Å
    apart (V2), never one of ase's 16 overlapping atoms."""
    _ase()
    from ase.io import read
    work = tmp_path / "w"
    work.mkdir()
    shutil.copy(DIAMOND_CIF, work / "diamond.cif")
    proc = mace(child_env(tmp_path), "convert", "--code", "lammps", "--batch", "--calc-type", "SP", "diamond.cif",
                cwd=work)
    assert proc.returncode == 0, proc.stderr[-3000:]
    _, record = sidecar_of(work)
    n = record["lammps"]["multiplicity"]
    data = [p for p in written(work) if p.suffix == ".data"][0]
    atoms = read(str(data), format="lammps-data", atom_style="full")
    assert len(atoms) in (8 * n, 2 * n)
    assert abs(shortest(atoms) - DIAMOND_CC) < 0.01


# --- (3) names ---------------------------------------------------------------------------------------------------

def test_names(tmp_path):
    """V2: LAMMPS.md L2 `:144`."""
    _ase()
    env = child_env(tmp_path)
    sod = tmp_path / "sod"
    sod.mkdir()
    shutil.copy(plb.SUITE / "1-porous" / "SOD" / "structure" / "SOD.cif", sod / "SOD.cif")
    proc = mace(env, "convert", "--code", "lammps", "--batch", "--calc-type", "MD", "SOD.cif", cwd=sod)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert (sod / "SOD_md_lmp_nvt298p15K_UFF4MOF.lmp").is_file()
    dia = tmp_path / "dia"
    dia.mkdir()
    p1_cif(plb.diamond(), dia / "diamond.cif")
    proc = mace(env, "convert", "--code", "lammps", "--batch", "--calc-type", "OPT", "--method-forcefield", "UFF",
                "--lammps-box-relax", "diamond.cif", cwd=dia)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert (dia / "diamond_ff_lmp_opt_UFF_boxrelax.lmp").is_file()


def test_opt_type_maps_onto_box_relax(tmp_path):
    """REV-W18 finding 17: ``--opt-type`` sets C5 (``lammps.box_relax``, bound to ``opt.cell_relax``), which LAMMPS
    refuses itself: FULLOPTG is a box relaxation (the ``boxrelax`` tag of LAMMPS.md L2), ATOMONLY is not."""
    _ase()
    env = child_env(tmp_path)
    for word, want, name in (("FULLOPTG", True, "diamond_ff_lmp_opt_UFF_boxrelax"),
                             ("ATOMONLY", False, "diamond_ff_lmp_opt_UFF")):
        work = tmp_path / word
        work.mkdir()
        p1_cif(plb.diamond(), work / "diamond.cif")
        proc = mace(env, "convert", "--code", "lammps", "--batch", "--calc-type", "OPT", "--method-forcefield", "UFF",
                    "--opt-type", word, "diamond.cif", cwd=work)
        assert proc.returncode == 0, (word, proc.stderr[-2000:])
        assert (work / (name + ".lmp")).is_file(), (word, written(work))
        _, record = sidecar_of(work)
        entry = record["run"]["options"]["lammps.box_relax"]
        assert (entry["value"], entry["origin"]) == (want, "user")


def test_rf2(tmp_path):
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    p1_cif(plb.diamond(), work / "__.cif")
    proc = mace(child_env(tmp_path), "convert", "--code", "lammps", "--batch", "__.cif", cwd=work)
    assert proc.returncode == 2
    assert "the material name __ cannot be written into a LAMMPS run name: rename the CIF" in proc.stderr
    assert written(work) == []


# --- (4) the prompts ----------------------------------------------------------------------------------------------

def test_prompts_and_c5(tmp_path):
    """The first gate No, then LK39's order with C5 asked as the merged two-way question, its two labels; every
    question matched by exactly one known regex and by no CRYSTAL one."""
    _ase()
    from mace.codes import cli
    backend = codes.get("lammps")
    sel = PartialSelection(code="lammps", calc_type="OPT", dimensionality=3, extra={"method_class": FF})
    specs = schema.specs_for(sel)
    layout = backend.prompt_layout(sel)
    rx = schema.layout_regexes("LAMMPS", layout)
    known = schema.tui_known_questions(specs, label="LAMMPS", layout=layout) + list(cli.axis_regexes("LAMMPS").values())
    work = tmp_path / "w"
    work.mkdir()
    p1_cif(plb.diamond(), work / "diamond.cif")
    rules = [{"match": rx["defaults"], "answer": "n"}, {"match": rx["merged:lammps.box_relax"], "choose": "Cell and atoms"}]
    proc, tr = driven(child_env(tmp_path), tmp_path, rules, known, "convert", "--code", "lammps", "--calc-type", "OPT",
                      "diamond.cif", cwd=work)
    assert proc.returncode == 0, (proc.stderr[-3000:], tr and tr.get("error"))
    merged = [q for q in tr["questions"] if re.search(rx["merged:lammps.box_relax"], q.get("prompt") or "", re.I)]
    assert len(merged) == 1
    for label in ("Atoms only", "Cell and atoms"):
        assert ": %s" % label in merged[0]["question"]
    _, record = sidecar_of(work)
    assert record["run"]["options"]["lammps.box_relax"]["value"] is True
    table = {s.key: schema._regex(s, "LAMMPS") for s in specs}
    table.update(rx)
    table.update(cli.axis_regexes("LAMMPS"))
    for q in tr["questions"]:
        prompt = q.get("prompt") or q["question"]
        assert len([k for k, r in table.items() if re.search(r, prompt, re.I | re.S)]) == 1, prompt
        assert not [raw for raw, crx in schema._crystal_regexes() if crx.search(prompt)], prompt


def test_damping_time_in_fs(tmp_path):
    """UX-3 §1: the Langevin damping is typed as a damping time in fs, at the flag and at the question alike; 200 fs
    stores γ = 1/200 = 0.005 fs⁻¹ and writes ``damp 0.2`` (V2: https://docs.lammps.org/fix_langevin.html "damp =
    damping parameter (time units)", ps in metal units; hand calculation 200 fs = 0.2 ps; the default 100 fs is the
    goldens' ``langevin 298.15 298.15 0.1``)."""
    _ase()
    from mace.codes import cli
    sel = PartialSelection(code="lammps", calc_type="MD", dimensionality=3, extra={"method_class": FF})
    specs = schema.specs_for(sel)
    layout = codes.get("lammps").prompt_layout(sel)
    rx = schema.layout_regexes("LAMMPS", layout)
    known = schema.tui_known_questions(specs, label="LAMMPS", layout=layout) + list(cli.axis_regexes("LAMMPS").values())
    friction = schema._regex(next(s for s in specs if s.key == "md.friction"), "LAMMPS")
    for route in ("flag", "question"):
        work = tmp_path / route
        work.mkdir()
        p1_cif(plb.diamond(), work / "diamond.cif")
        if route == "flag":
            proc = mace(child_env(tmp_path), "convert", "--code", "lammps", "--batch", "--calc-type", "MD",
                        "--md-friction", "200", "diamond.cif", cwd=work)
        else:
            (tmp_path / "drv").mkdir()
            rules = [{"match": rx["defaults"], "answer": "n"}, {"match": friction, "answer": "200"}]
            proc, tr = driven(child_env(tmp_path), tmp_path / "drv", rules, known, "convert", "--code", "lammps",
                              "--calc-type", "MD", "diamond.cif", cwd=work)
            asked = [q.get("prompt") or q["question"] for q in tr["questions"]
                     if re.search(friction, q.get("prompt") or q["question"])]
            assert len(asked) == 1 and "LAMMPS damping time (fs) [100]: " in asked[0], asked
        assert proc.returncode == 0, (route, proc.stderr[-3000:])
        _, record = sidecar_of(work)
        assert record["run"]["options"]["md.friction"]["value"] == 0.005, route
        (lmp,) = [p for p in written(work) if p.suffix == ".lmp"]
        assert re.search(r"(?m)^fix\s+mace_tstat all langevin 298\.15 298\.15 0\.2 \d+$",
                         lmp.read_text(encoding="utf-8")), route


# --- (4b) UX-3: the lists, the base runs and the layout transcripts -------------------------------------------------

UX = REPO_ROOT / "tests" / "data" / "ux"
#: UX-3 step 0, recorded at UX-3's base 643f05b9 (UX-1's tip) with the old free-text answers through answer_driver
#: (diamond_opt.cif, MD, defaults n, Advanced gates n, seed 4242): the .lmp files are committed with the version
#: written as <version>; the .data files by the sha256 of their text with the version written so
BASE_RUNS = {
    "nh": ("diamond_md_lmp_nvt298p15K_UFF4MOF_nh", "53a564a1422afa786fb26448ca71b1dfeea87d389182d0e4626833ee0be12fcb"),
    "uniform": ("diamond_md_lmp_nvt298p15K_UFF4MOF",
                "dcd6f6890218493e824bf7c19ab47ee8f0b7220b9dcceb99b3700798e31942d7"),
}


def _md_rx():
    from mace.codes import cli
    sel = PartialSelection(code="lammps", calc_type="MD", dimensionality=3, extra={"method_class": FF})
    specs = schema.specs_for(sel)
    layout = codes.get("lammps").prompt_layout(sel)
    known = schema.tui_known_questions(specs, label="LAMMPS", layout=layout) + list(cli.axis_regexes("LAMMPS").values())
    rx = dict(schema.layout_regexes("LAMMPS", layout), **cli.axis_regexes("LAMMPS"))
    for s in specs:
        rx[s.key] = schema._regex(s, "LAMMPS")
    return rx, known


def _versionless(text):
    import mace
    return text.replace(mace.__version__, "<version>")


@pytest.mark.parametrize("case,key,typed", [("nh", "md.thermostat", "2"), ("nh", "md.thermostat", "nose-hoover"),
                                            ("uniform", "md.velocity_init", "2"),
                                            ("uniform", "md.velocity_init", "uniform")])
def test_a_list_answer_writes_the_base_runs_bytes(tmp_path, case, key, typed):
    """UX-3 §2: the number or the ASCII value typed at the new list writes the input the free-text answer wrote at
    the base, byte for byte (the stored strings are unchanged, decision 1)."""
    _ase()
    rx, known = _md_rx()
    work = tmp_path / "w"
    work.mkdir()
    shutil.copy(DIAMOND_CIF, work / DIAMOND_CIF.name)
    rules = [{"match": rx["defaults"], "answer": "n"}, {"match": rx[key], "answer": typed},
             {"match": rx["md.seed"], "answer": "4242"}]
    proc, tr = driven(child_env(tmp_path), tmp_path, rules, known, "convert", "--code", "lammps", "--calc-type", "MD",
                      DIAMOND_CIF.name, cwd=work)
    assert proc.returncode == 0, (proc.stderr[-3000:], tr and tr.get("error"))
    name, data_sha = BASE_RUNS[case]
    base = (UX / ("lammps_base_" + case) / (name + ".lmp")).read_text(encoding="utf-8")
    assert _versionless((work / (name + ".lmp")).read_text(encoding="utf-8")) == base
    data = _versionless((work / (name + ".data")).read_text(encoding="utf-8"))
    assert hashlib.sha256(data.encode("utf-8")).hexdigest() == data_sha


def test_a_list_flag_takes_the_ascii_value(tmp_path):
    """README §3: the flag takes the ASCII value (``--md-thermostat nose-hoover``) and writes the base run's bytes."""
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    shutil.copy(DIAMOND_CIF, work / DIAMOND_CIF.name)
    proc = mace(child_env(tmp_path), "convert", "--code", "lammps", "--batch", "--calc-type", "MD", "--md-thermostat",
                "nose-hoover", "--md-seed", "4242", DIAMOND_CIF.name, cwd=work)
    assert proc.returncode == 0, proc.stderr[-3000:]
    name, _ = BASE_RUNS["nh"]
    base = (UX / "lammps_base_nh" / (name + ".lmp")).read_text(encoding="utf-8")
    assert _versionless((work / (name + ".lmp")).read_text(encoding="utf-8")) == base
    bad = mace(child_env(tmp_path), "convert", "--code", "lammps", "--batch", "--calc-type", "MD", "--md-thermostat",
               "berendsen", DIAMOND_CIF.name, cwd=work)
    assert bad.returncode != 0 and "langevin, nose-hoover" in bad.stderr, bad.stderr[-2000:]   # the list, not free text


def test_ensemble_5_names_the_full_reason(tmp_path):
    """UX-3 §2: choosing ensemble 5 re-asks with the full reason naming "μVT (grand canonical)"."""
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    shutil.copy(HBN_CIF, work / HBN_CIF.name)
    proc = mace(child_env(tmp_path), "convert", "--code", "lammps", "--calc-type", "MD", HBN_CIF.name, cwd=work,
                stdin="\n".join(["", "5", "2", "", "y", "n", ""]))
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert proc.stdout.count("Select LAMMPS ensemble (1-6)") == 2
    assert "μVT (grand canonical) is not available: LAMMPS does not run the μVT (grand canonical) ensemble" \
        in proc.stdout


#: the layout walks (README §3 "Layout snapshots"): every Advanced gate y, "keep these default settings?" n, the
#: save question n, every other question Enter; the committed files are checked line by line against UX-3 §1
WALK = [{"match": r"keep these default settings\? \[Y/n\] $", "answer": "n"},
        {"match": r"advanced settings\? \[y/N\] $", "answer": "y"},
        {"match": r"save these options[^\n]*\[Y/n\] $", "answer": "n"}]
WALKS = {"diamond_sp": (DIAMOND_CIF, "SP"), "diamond_opt": (DIAMOND_CIF, "OPT"), "diamond_md": (DIAMOND_CIF, "MD"),
         "hbn_md": (HBN_CIF, "MD")}


def walk_transcript(tmp_path, name):
    """The questions and answers of one walk, then what the run printed after the last question."""
    cif, kind = WALKS[name]
    work = tmp_path / "w"
    work.mkdir()
    shutil.copy(cif, work / cif.name)
    proc, tr = driven(child_env(tmp_path), tmp_path, WALK, [r"[\s\S]"], "convert", "--code", "lammps",
                      "--calc-type", kind, cif.name, cwd=work, max_prompts=400)
    assert proc.returncode == 0, (proc.stderr[-3000:], tr and tr.get("error"))
    text = "".join(q["question"] + (q["answer"] if q["answer"] is not None else "") + "\n" for q in tr["questions"])
    last = tr["questions"][-1].get("prompt") or ""
    tail = proc.stdout[proc.stdout.rfind(last) + len(last):] if last and last in proc.stdout else ""
    return "$ mace convert --code lammps --calc-type %s %s\n%s%s" % (kind, cif.name, text, tail)


#: UX-2's G7 (``labels.select_text``): after "Select LAMMPS " a label's first letter is lower case unless its first
#: word is an abbreviation; the committed walks follow it, and this applies it to a branch without UX-2 (a no-op with it)
_G7 = re.compile(r"(Select LAMMPS )([A-Z][a-z][^ \n(]*)")


def _g7(text):
    return _G7.sub(lambda m: m.group(1) + m.group(2)[0].lower() + m.group(2)[1:], text)


@pytest.mark.parametrize("name", sorted(WALKS))
def test_layout_transcript(tmp_path, name):
    """UX-3 §2: the full walk equals ``tests/data/ux/lammps_<name>.txt``."""
    _ase()
    got = _g7(walk_transcript(tmp_path, name))
    assert got == (UX / ("lammps_%s.txt" % name)).read_text(encoding="utf-8")


def test_back_across_the_first_gate(tmp_path):
    """Decision 54: "b" at the first gate goes back to the last axis question (the force field)."""
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    p1_cif(plb.diamond(), work / "diamond.cif")
    proc = mace(child_env(tmp_path), "convert", "--code", "lammps", "--calc-type", "SP", "diamond.cif", cwd=work,
                stdin="\n\nb\n\ny\nn\n")
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert proc.stdout.count("Select LAMMPS force field") == 2


# --- (5) a finished LAMMPS run ------------------------------------------------------------------------------------

def _finished(tmp_path, rid, user_supercell=None):
    """PL-HP1's run ``rid`` assembled from MANIFEST.json (tests/test_codes_lammps_read.py); with
    ``user_supercell`` the parent record's ``lammps.supercell`` says the user set it (LK37's ask)."""
    from test_codes_lammps_read import assemble
    _ase()                                      # the writer types the child's structure with ASE (LK8)
    out = assemble(rid, tmp_path / rid)
    if user_supercell is not None:
        side = out.parent / "job.mace.json"
        record = json.loads(side.read_text(encoding="utf-8"))
        record["run"]["options"]["lammps.supercell"] = {"note": "", "origin": "user", "value": user_supercell}
        side.write_text(json.dumps(record), encoding="utf-8")
    return out


def _child(folder):
    (side,) = [p for p in folder.glob("*.mace.json") if p.name != "job.mace.json"]
    return json.loads(side.read_text(encoding="utf-8"))


@pytest.mark.parametrize("rid,atoms", [("h3-hBN-opt", 2), ("h5-hBN-md", 50)])
def test_convert_of_a_finished_run(tmp_path, rid, atoms):
    """An SP child of a finished OPT run (the folded final cell, 2 atoms) and of an MD run (the unfolded
    supercell, 5 x 5 x 1 copies of 2 atoms: PX-FIX's supercell_copies): the child's structure is the parent's
    final structure, and its supercell is the child's own L6 rule (the parent's was policy-derived, B6 "a")."""
    out = _finished(tmp_path, rid)
    proc = mace(child_env(tmp_path), "convert", "--code", "lammps", "--batch", "--calc-type", "SP", "job.log",
                cwd=out.parent)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    record = _child(out.parent)
    assert record["lammps"]["n_input_atoms"] == atoms and record["material_id"] == "hBN"
    rule = record["lammps"]["rule"]["supercell"]
    assert record["lammps"]["supercell"] == rule
    assert record["run"]["options"]["lammps.supercell"]["origin"] == "policy"
    want = codes.get("lammps").final_structure(out)
    (lmp,) = [p for p in out.parent.glob("*.lmp") if p.name != "job.lmp"]
    got = codes.get("lammps").input_structure(lmp)
    assert max(abs(a - b) for p, q in zip(got.positions, want.positions) for a, b in zip(p, q)) <= 1e-10
    helped = mace(child_env(tmp_path), "convert", "--code", "lammps", "--help", cwd=out.parent)
    assert helped.returncode == 0               # REV-W19 finding 12: the positive help text keeps its pin
    assert "a CIF file, or a finished LAMMPS run of this code" in " ".join(helped.stdout.split())


#: a ``sitecustomize`` that hides ASE from the child (REV-W19 finding 6 (a) runs where ASE is installed)
NO_ASE_SITE = '''import sys
class _NoAse:
    def find_spec(self, name, path=None, target=None):
        if name == "ase" or name.startswith("ase."):
            raise ImportError("No module named %r (hidden by the test)" % name)
sys.meta_path.insert(0, _NoAse())
'''


def test_a_finished_run_the_writer_cannot_convert_is_refused(tmp_path):
    """REV-W19 finding 6, through ``mace_cli``, each refused with its own text and no traceback: (b) a completed run
    without a final structure (h3-hBN-opt with job_final.data and job_final.lammpstrj removed), and h8-unknown-pair
    (INPUT_ERROR, MANIFEST: job.lmp, job.log, job.screen), which did not complete and is refused as such first (the
    plan route's order: classified before its record and structure are read); (c) h3-hBN-opt without its
    job.mace.json; (a) h3-hBN-opt with ASE hidden in the child (the writer types the force field with ASE, LK8)."""
    from mace.codes import handoff
    env = child_env(tmp_path)
    from test_codes_lammps_read import assemble
    gone = assemble("h3-hBN-opt", tmp_path / "gone")
    (gone.parent / "job_final.data").unlink()
    (gone.parent / "job_final.lammpstrj").unlink()
    proc = mace(env, "convert", "--code", "lammps", "--batch", "--calc-type", "SP", "job.log", cwd=gone.parent)
    assert (proc.returncode, proc.stdout) == (2, ""), proc.stderr[-3000:]
    assert proc.stderr == "job.log holds no final structure (the run wrote none): convert its input's CIF instead\n"
    none = assemble("h8-unknown-pair", tmp_path / "none")
    proc = mace(env, "convert", "--code", "lammps", "--batch", "--calc-type", "SP", "job.log", cwd=none.parent)
    assert (proc.returncode, proc.stdout) == (2, ""), proc.stderr[-3000:]
    assert proc.stderr == handoff.PARENT_NOT_COMPLETED.format(parent="LAMMPS", job="job", status="failed") + "\n"
    bare = assemble("h3-hBN-opt", tmp_path / "bare")
    (bare.parent / "job.mace.json").unlink()
    proc = mace(env, "convert", "--code", "lammps", "--batch", "--calc-type", "SP", "job.log", cwd=bare.parent)
    assert proc.returncode == 2 and "Traceback" not in proc.stderr, proc.stderr[-3000:]
    assert proc.stderr == "job.log has no readable run record (job.mace.json)\n"
    site = tmp_path / "noase"
    site.mkdir()
    (site / "sitecustomize.py").write_text(NO_ASE_SITE, encoding="utf-8")
    hidden = assemble("h3-hBN-opt", tmp_path / "hidden")
    proc = mace(dict(env, PYTHONPATH=str(site)), "convert", "--code", "lammps", "--batch", "--calc-type", "SP",
                "job.log", cwd=hidden.parent)
    assert proc.returncode == 1 and "Traceback" not in proc.stderr, proc.stderr[-3000:]
    assert proc.stderr == ("mace convert --code lammps needs ase to type the force field: pip install ase (or conda "
                           "install -c conda-forge ase)\n")
    assert sorted(p.name for p in hidden.parent.iterdir()) == sorted([p.name for p in bare.parent.iterdir()] +
                                                                      ["job.mace.json"])    # nothing written


def test_a_user_set_parent_supercell_asks_first(tmp_path):
    """LK37 (B6 "a"): a parent supercell the user set is kept only when the user says so: asked interactively
    (``write.supercell_ask``), ``--lammps-supercell-from`` under ``--batch`` (default: the rule)."""
    out = _finished(tmp_path, "h5-hBN-md", user_supercell=[5, 5, 1])
    env = child_env(tmp_path)
    base = ["convert", "--code", "lammps", "--calc-type", "SP", "--overwrite"]
    rule = mace(env, *base, "--batch", "job.log", cwd=out.parent)
    assert rule.returncode == 0, rule.stderr[-3000:]
    assert _child(out.parent)["lammps"]["supercell"] == [1, 1, 1]          # the rule for the 50-atom cell
    kept = mace(env, *base, "--batch", "--lammps-supercell-from", "parent", "job.log", cwd=out.parent)
    assert kept.returncode == 0, kept.stderr[-3000:]
    assert _child(out.parent)["lammps"]["supercell"] == [5, 5, 1]
    assert _child(out.parent)["run"]["options"]["lammps.supercell"]["origin"] == "parent"
    asked = mace(env, *base, "--dimensionality", "2", "--method-forcefield", "UFF4MOF", "job.log", cwd=out.parent,
                 stdin="\n2\nn\n")                 # keep the defaults, "2: parent", do not save the options
    assert asked.returncode == 0, asked.stdout[-3000:] + asked.stderr[-3000:]
    assert "The parent used a supercell you set (5 5 1)" in asked.stdout
    assert _child(out.parent)["lammps"]["supercell"] == [5, 5, 1]
    policy = _finished(tmp_path / "p", "h5-hBN-md")
    silent = mace(env, *base, "--dimensionality", "2", "--method-forcefield", "UFF4MOF", "job.log", cwd=policy.parent,
                  stdin="\nn\n")
    assert silent.returncode == 0 and "The parent used a supercell you set" not in silent.stdout


def test_a_user_set_parent_supercell_is_kept_for_a_folded_child(tmp_path):
    """REV-W19 finding 10 (B6 "a" as Marcus read it, Q-B6 (a), rounds 52-53: ask only when the child is really a
    supercell): an OPT parent's final structure is folded to the input cell (h3-hBN-opt, 2 atoms, no
    ``supercell_copies``), so a user-set supercell is kept without asking, under ``--batch`` too (follow-ups default
    to the parent's values); ``--lammps-supercell-from rule`` still takes the rule. 6 6 1, not REV's 5 5 1: the
    rule for this 2-atom cell is 5 5 1 itself (the writer refuses less: "use at least 5 5 1"), so only the origin
    would tell REV's case apart."""
    out = _finished(tmp_path, "h3-hBN-opt", user_supercell=[6, 6, 1])
    env = child_env(tmp_path)
    base = ["convert", "--code", "lammps", "--calc-type", "SP", "--overwrite"]
    kept = mace(env, *base, "--batch", "job.log", cwd=out.parent)
    assert kept.returncode == 0, kept.stdout[-2000:] + kept.stderr[-3000:]
    assert "The parent used a supercell you set" not in kept.stdout
    record = _child(out.parent)
    assert record["lammps"]["n_input_atoms"] == 2 and record["lammps"]["rule"]["supercell"] != [6, 6, 1]
    assert record["lammps"]["supercell"] == [6, 6, 1]
    assert record["run"]["options"]["lammps.supercell"]["origin"] == "parent"
    asked = mace(env, *base, "--dimensionality", "2", "--method-forcefield", "UFF4MOF", "job.log", cwd=out.parent,
                 stdin="\nn\n")                    # keep the defaults, do not save the options: no supercell question
    assert asked.returncode == 0, asked.stdout[-3000:] + asked.stderr[-3000:]
    assert "The parent used a supercell you set" not in asked.stdout
    assert _child(out.parent)["lammps"]["supercell"] == [6, 6, 1]
    rule = mace(env, *base, "--batch", "--lammps-supercell-from", "rule", "job.log", cwd=out.parent)
    assert rule.returncode == 0, rule.stderr[-3000:]
    assert _child(out.parent)["lammps"]["supercell"] == _child(out.parent)["lammps"]["rule"]["supercell"]
    assert _child(out.parent)["run"]["options"]["lammps.supercell"]["origin"] == "policy"


def test_convert_of_another_codes_run(tmp_path):
    """A CRYSTAL OPT output into LAMMPS: the input the cross-code handoff allows (``check_handoff``'s verdict, the
    banner first), or exit 2 with the verdict's refusal; never a refusal of the route itself. Without ASE the writer
    refuses first (test_fix_p456a1_regressions)."""
    _ase()
    from mace.codes import cli
    out = tmp_path / "diamond.out"
    out.write_bytes(__import__("lzma").decompress((DIAMOND_CIF.parent / "diamond_opt.out.xz").read_bytes()))
    proc = mace(child_env(tmp_path), "convert", "--code", "lammps", "--batch", out.name, cwd=tmp_path)
    found = cli.follow_up_values(out, "lammps", PartialSelection(code="lammps", calc_type=cli.DEFAULT_CALC))
    if found.refusal is not None:
        assert proc.returncode == 2 and found.refusal in proc.stderr, proc.stderr
        return
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert found.handoff["verdict"].status in ("ok", "geometry_only")
    assert found.banner[0] in proc.stdout
    record = _child(tmp_path)
    assert record["run"]["parent"]["path"] == out.name and record["run"]["code"] == "lammps"
    assert "arrives with MACE's cross-code follow-ups" not in proc.stderr + proc.stdout


# --- (6) mace submit of a golden .lmp ------------------------------------------------------------------------------

def test_submit_a_golden_lmp(tmp_path):
    backend = codes.get("lammps")
    try:
        backend.job_template("scf")        # PL-E: the one stage "scf"; NotImplementedError before PL-E
    except NotImplementedError:
        pytest.skip("LAMMPS job scripts arrive with PL-E")
    from fake_slurm import FakeSlurm
    gold = plb.GOLDEN / "diamond-sp"
    work = tmp_path / "w"
    work.mkdir()
    for p in gold.iterdir():
        if p.suffix == ".gz":
            import gzip
            (work / p.stem).write_bytes(gzip.decompress(p.read_bytes()))
        else:
            shutil.copy(p, work / p.name)
    fake = FakeSlurm(tmp_path)
    env = dict(child_env(tmp_path), **{k: v for k, v in fake.env.items() if k == "PATH"})
    proc = mace(env, "submit", "--nosubmit", "job.lmp", cwd=work)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert (work / "job.sh").is_file() and fake.calls("sbatch") == []
    (work / "job.sh").unlink()
    (work / "job.mace.json").unlink()
    refused = mace(env, "submit", "--nosubmit", "job.lmp", cwd=work)
    assert refused.returncode == 2 and "this LAMMPS input was not written by MACE" in refused.stderr
    assert not (work / "job.sh").exists()
