"""A follow-up from a finished Quantum ESPRESSO or LAMMPS run: GUI Setup on the run (the form's defaults are the
values ``mace convert --code <code> <run>`` shows and writes, origin ``parent``), the parent recorded in the child's
sidecar, an MD child's own seed, and the CLI follow-up's display (the parent's value as the choice it equals, one
banner line for a Custom… tolerance); also the QE reader's blank-separated namelist values and MACE-written charge,
the GUI's display-unit numbers and its dimensionality text.

Parents are real finished runs: the QE PQ-HPCC fixtures (``tests/data/qe/F04_diamond_relax``: pw.x 7.4 relax of
diamond, "Exchange-correlation= PBE", with the run record the single setup writes for it, route_parity.parent_run)
and PL-HP1's LAMMPS runs with their own records (``tests/data/lammps/h3-diamond-opt``, ``h3-hBN-opt``,
``h5-diamond-md``; tests/data/lammps/MANIFEST.json). The CLI runs as ``mace_cli`` subprocesses where its output is
read, with an isolated home and site file."""
import hashlib
import json
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

import route_parity as R
from fake_code import dev_fakes  # noqa: F401 (a fixture)
from helpers import REPO_ROOT, mace_env

CLI = REPO_ROOT / "mace_cli"


def _ase(code="qe"):
    pytest.importorskip("ase", reason="QE's writer writes the parent's record and the input with ASE's masses"
                        if code == "qe" else "the LAMMPS writer types the force field with ASE (cli.py NO_ASE_WRITER)")


def _env(tmp):
    env = mace_env(tmp, USER="tester")
    env.pop("PYTHONPATH", None)
    site = tmp / "site.toml"
    site.write_text("", encoding="utf-8")
    env["MACE_SITE_CONFIG"] = str(site)
    return env


def _mace(tmp, cwd, *argv, answers=None):
    cwd.mkdir(parents=True, exist_ok=True)
    return subprocess.run([sys.executable, str(CLI), "--no-banner", *argv], cwd=str(cwd), env=_env(tmp),
                          input=answers if answers is not None else "", capture_output=True, text=True, timeout=300)


def _sidecar(folder):
    (side,) = [p for p in folder.iterdir() if p.name.endswith(".mace.json")]
    return json.loads(side.read_text(encoding="utf-8"))


class St(R.Root):
    def rel(self, p):
        return Path(p).resolve().relative_to(self.root).as_posix()


def _form(root, body):
    from mace.gui import server
    h = R._Handler(St(root))
    server._setup_form_route(h, body)
    return h.out


#: code -> (role, kind, dim) of the parent each GUI follow-up case reads (route_parity.PARENTS)
PARENT = {"qe": ("set", "OPT", 3), "lammps": ("default", "OPT", 3)}


def _parent(code, tmp, role=None, kind=None, dim=None):
    r, k, d = PARENT[code]
    return R.parent_run(code, role or r, kind or k, d if dim is None else dim, tmp / "parent")


# --- 2. the GUI follow-up's defaults are the CLI walk's ---------------------------------------------------------------

_BANNER = re.compile(r"^\s+(?P<label>[^:]+): (?P<value>.+) · from the parent$")


def _banner(text):
    """{label: value} of the walk's "· from the parent" banner lines."""
    return {m.group("label"): m.group("value") for m in map(_BANNER.match, text.splitlines()) if m}


@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_gui_follow_defaults_are_the_cli_walks(code, tmp_path):
    """The form posted with the finished run shows every value the CLI's interactive walk shows from the parent
    ("<label>: <value> · from the parent", mace_cli's banner), each field with origin ``parent`` and its default line
    "Default <value> · from the parent"; its command is ``mace convert --code <code> --batch <run> --calc-type OPT``
    with no value flag (Enter everywhere keeps the parent's values), and that command writes the CLI's input."""
    _ase(code)
    parent = _parent(code, tmp_path)
    root = parent.out.parent
    walk = _mace(tmp_path, tmp_path / "walk", "convert", "--code", code, "--calc-type", "OPT", "--dimensionality", "3",
                 str(parent.out), answers="\n" * 60)
    assert walk.returncode == 0, walk.stdout[-3000:] + walk.stderr[-3000:]
    shown = _banner(walk.stdout)
    assert shown, walk.stdout[-3000:]
    status, form = _form(root, {"selection": {"code": code, "calc_type": "OPT"}, "values": {},
                                "path": parent.out.name, "host": "setup"})
    assert status == 200 and not form["subject"].get("note"), form
    # a banner line is a field's default line, or a merged question's (a Custom… question keeps its keys' lines)
    lines = {}
    for f in form["fields"]:
        lines.setdefault(f["label"], set()).add(f["default"]["line"])
    for m in form["layout"]["merged"]:
        lines.setdefault(m["label"], set()).add(m.get("line", ""))
    from mace.codes import schema           # the banner names a choice without its menu position (U-307)
    for label, value in shown.items():
        got = {schema._without_position(x[len("Default "):]) for x in lines.get(label, ()) if x.startswith("Default ")}
        assert "%s · from the parent" % value in got, (label, value, lines.get(label))
    parent_fields = [f for f in form["fields"] if f["default"]["origin"] == "parent"]
    assert parent_fields and all(f["default"]["line"].endswith("· from the parent") for f in parent_fields)
    # the banner is the CLI's (follow_up_values, the one builder of both): none for a same-code parent
    from mace.codes import cli as code_cli
    from mace.core.selection import PartialSelection
    banner = code_cli.follow_up_values(parent.out, code, PartialSelection(code=code, calc_type="OPT")).banner
    assert form["layout"]["follow"] == {"run": parent.out.name, "code": code, "product": form["layout"]["follow"]
                                        ["product"], "refusal": "", "parent_keys": form["layout"]["follow"]
                                        ["parent_keys"], "banner": list(banner)}
    from mace.gui import code_setup
    ans = code_setup._checked(St(root), {"selection": {"code": code, "calc_type": "OPT",
                                                        "method": form["subject"]["default_method"]},
                                          "values": {}, "path": parent.out.name})
    assert not isinstance(ans, str), ans
    argv = code_setup.command(St(root), ans)["argv"]
    assert argv == ["convert", "--code", code, "--batch", parent.out.name, *(["--magnetic-order", "not-set"] if code == "qe" else []), "--calc-type", "OPT"], argv
    gui = _mace(tmp_path, tmp_path / "gui", *argv[:4], str(parent.out), *argv[5:])
    cli = _mace(tmp_path, tmp_path / "cli", "convert", "--code", code, "--batch", "--calc-type", "OPT", str(parent.out))
    assert gui.returncode == 0 and cli.returncode == 0, gui.stderr + cli.stderr
    for p in (tmp_path / "cli").iterdir():
        if not p.name.endswith((".mace.json", ".json")):
            assert (tmp_path / "gui" / p.name).read_bytes() == p.read_bytes(), p.name


def test_a_cif_form_is_unchanged_by_the_follow_up_route(tmp_path):
    """A CIF's form has no follow-up member and no parent origin (the follow-up lines change nothing else)."""
    root = tmp_path / "proj"
    root.mkdir()
    cif = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
    shutil.copyfile(cif, root / cif.name)
    status, form = _form(root, {"selection": {"code": "lammps", "calc_type": "OPT"}, "values": {},
                                "path": cif.name, "host": "setup"})
    assert status == 200
    assert "follow" not in (form.get("layout") or {})
    assert not any(f["default"]["origin"] == "parent" for f in form["fields"])
    assert not any(f["key"] == "lammps_supercell" for f in form["fields"])


def test_a_run_record_the_cli_refuses_is_the_forms_note(tmp_path):
    """A finished run without its record: the CLI's refusal ("has no readable run record") is the form's note and
    the command is refused with it (the form is read-only)."""
    from mace.gui import code_setup
    parent = _parent("lammps", tmp_path)
    parent.out.with_suffix(".mace.json").unlink()
    status, form = _form(parent.out.parent, {"selection": {"code": "lammps", "calc_type": "OPT"}, "values": {},
                                             "path": parent.out.name})
    assert status == 200 and "has no readable run record" in form["subject"]["note"], form["subject"]
    why = code_setup._checked(St(parent.out.parent), {"selection": {"code": "lammps", "calc_type": "OPT"},
                                                       "values": {}, "path": parent.out.name})
    assert isinstance(why, str) and "has no readable run record" in why


def test_an_input_is_the_run_beside_it_and_a_lone_input_is_its_own_source(tmp_path):
    """A LAMMPS input whose log is beside it is the run (``_other_code_run``); a QE input MACE can read without its
    output is the source of a new calculation of its structure (MAG-SPEC 4.9 (b)), with no note."""
    from mace.gui import code_setup
    parent = _parent("lammps", tmp_path)
    path, note = code_setup._cif(St(parent.out.parent), {"path": "job.lmp"})
    assert path == parent.out.resolve() and note == ""
    lone = tmp_path / "lone"
    lone.mkdir()
    shutil.copyfile(REPO_ROOT / "tests/data/qe/F04_diamond_relax/F04_diamond_relax.pwi", lone / "F04.pwi")
    path, note = code_setup._cif(St(lone), {"path": "F04.pwi"})
    assert path == (lone / "F04.pwi").resolve() and note == "", (path, note)


def test_the_mcp_preview_of_a_finished_run_carries_the_parent_origin(tmp_path):
    """MCP's Setup tools read Setup's form route with the run's path and no host (mcp_server/tools/codes.py
    ``_form``): a finished run's fields carry origin ``parent`` there too."""
    _ase()
    parent = _parent("qe", tmp_path)
    status, form = _form(parent.out.parent, {"selection": {"code": "qe", "calc_type": "SP"}, "values": {},
                                             "path": parent.out.name})
    assert status == 200
    assert any(f["default"]["origin"] == "parent" for f in form["fields"])


# --- 3. an MD child draws its own seed ----------------------------------------------------------------------------

def _seeds(folder):
    """The seeds of the child's ``velocity … create`` and ``fix … langevin`` lines."""
    (lmp,) = [p for p in folder.iterdir() if p.suffix == ".lmp"]
    text = lmp.read_text(encoding="utf-8")
    return (re.search(r"^velocity\s+all\s+create\s+\S+\s+(\d+)", text, re.M).group(1),
            re.search(r"langevin\s+\S+\s+\S+\s+\S+\s+(\d+)", text).group(1))


def test_md_child_draws_its_own_seed(tmp_path):
    """The LAMMPS contract, G6: ``md.seed`` is ``policy:random_recorded``, drawn by the final validate of each run.
    A child of h5-diamond-md (its record: md.seed 777, origin policy; its job.lmp writes LAMMPS seed 778 = 1 + 777)
    draws its own (two children differ too); a parent whose seed the user set keeps it (B6 "a")."""
    _ase()
    parent = R.parent_run("lammps", "default", "MD", 3, tmp_path / "parent")
    assert parent.options["md.seed"]["origin"] == "policy"
    theirs = _seeds(parent.out.parent)
    kids = []
    for name in ("a", "b"):
        p = _mace(tmp_path, tmp_path / name, "convert", "--code", "lammps", "--batch", "--calc-type", "MD",
                  str(parent.out))
        assert p.returncode == 0, p.stderr
        kids.append(_seeds(tmp_path / name))
        assert _sidecar(tmp_path / name)["run"]["options"]["md.seed"]["origin"] == "policy"
    assert theirs not in kids and kids[0] != kids[1], (theirs, kids)
    side = parent.out.with_suffix(".mace.json")
    record = json.loads(side.read_text(encoding="utf-8"))
    record["run"]["options"]["md.seed"] = {"origin": "user", "value": 4242, "note": ""}
    side.write_text(json.dumps(record), encoding="utf-8")
    p = _mace(tmp_path, tmp_path / "user", "convert", "--code", "lammps", "--batch", "--calc-type", "MD",
              str(parent.out))
    assert p.returncode == 0, p.stderr
    assert _seeds(tmp_path / "user") == ("4243", "4243")          # 1 + 4242 (lammps/write.py seed_lammps)
    assert _sidecar(tmp_path / "user")["run"]["options"]["md.seed"]["value"] == 4242


def test_the_written_check_keeps_a_user_seed(tmp_path, monkeypatch):
    """route_parity's W check on an MD child: green with a user-set parent seed, and it reports the seed lines when
    the child drops that seed (a planted copy of the old rule inverted)."""
    _ase()
    real = R.parent_run

    def with_user_seed(*args, **kw):
        parent = real(*args, **kw)
        side = parent.out.with_suffix(".mace.json")
        record = json.loads(side.read_text(encoding="utf-8"))
        record["run"]["options"]["md.seed"] = {"origin": "user", "value": 4242, "note": ""}
        side.write_text(json.dumps(record), encoding="utf-8")
        return R.Parent(parent.code, parent.out, parent.structure, record, parent.dim)
    monkeypatch.setattr(R, "parent_run", with_user_seed)
    assert R.follow_diff("lammps", "W", "MD", 3, tmp_path / "kept") == {}
    from mace.codes.lammps import write
    keep = write.parent_values
    monkeypatch.setattr(write, "parent_values",
                        lambda options, **kw: {k: v for k, v in keep(options, **kw).items() if k != "md.seed"})
    found = R.follow_diff("lammps", "W", "MD", 3, tmp_path / "dropped")
    assert found and all(any("4243" in line or "424242" in line for line in v) for v in found.values()), found


# --- 4. the child records its parent ------------------------------------------------------------------------------

@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_child_records_its_parent(code, tmp_path):
    """The sidecar's ``run.parent``: the output's path relative to the child, its sha256 as read, the queue's calc id
    (null without a database); with a materials.db row for the output (the queue's record), that calc id is also
    ``run.geometry_source_calc_id``. A CIF child records no parent (its sidecar as before)."""
    _ase(code)
    parent = _parent(code, tmp_path)
    digest = hashlib.sha256(parent.out.read_bytes()).hexdigest()
    p = _mace(tmp_path, tmp_path / "child", "convert", "--code", code, "--batch", "--calc-type", "SP", str(parent.out))
    assert p.returncode == 0, p.stderr
    run = _sidecar(tmp_path / "child")["run"]
    assert run["parent"] == {"path": "../parent/" + parent.out.name, "sha256": digest, "calc_id": None}
    assert run["geometry_source_calc_id"] is None
    db = parent.out.parent / "materials.db"
    with sqlite3.connect(str(db)) as conn:
        conn.execute("CREATE TABLE calculations (calc_id TEXT, output_file TEXT, work_dir TEXT, input_file TEXT, "
                     "created_at TEXT)")
        conn.execute("INSERT INTO calculations VALUES (?, ?, ?, ?, ?)",
                     ("calc_queue_17", str(parent.out.resolve()), str(parent.out.parent.resolve()), None, "2026"))
    p = _mace(tmp_path, tmp_path / "child2", "convert", "--code", code, "--batch", "--calc-type", "SP",
              str(parent.out))
    assert p.returncode == 0, p.stderr
    run = _sidecar(tmp_path / "child2")["run"]
    assert run["parent"]["calc_id"] == "calc_queue_17" and run["geometry_source_calc_id"] == "calc_queue_17"
    cif = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
    shutil.copyfile(cif, tmp_path / cif.name)
    p = _mace(tmp_path, tmp_path / "single", "convert", "--code", code, "--batch", "--calc-type", "SP",
              str(tmp_path / cif.name))
    if code == "lammps" or p.returncode == 0:
        assert p.returncode == 0, p.stderr
        run = _sidecar(tmp_path / "single")["run"]
        assert "parent" not in run and run["geometry_source_calc_id"] is None


def test_the_fake_deck_carries_its_parent(tmp_path, dev_fakes):
    """The development fake writes its parent into its deck (the W check leaves it out as provenance): the CLI's
    RunHandle of the finished run (code, folder, job name, material, no calc id)."""
    parent = R.parent_run("fake", "set", "OPT", 3, tmp_path / "parent")
    child, typed, ns = R.follow_run("fake", "OPT", parent.out)
    names = R.written(child, typed, ns, tmp_path / "child")
    (deck,) = [n for n in names if n.endswith(".json") and not n.endswith(".mace.json")]
    got = json.loads(names[deck])["parent"]
    assert got == {"calc_id": None, "code": "fake", "job_name": parent.out.stem,
                   "material_id": R._material(parent) or parent.out.stem, "work_dir": str(parent.out.parent.resolve())}


# --- 5. a charge MACE wrote is validated -------------------------------------------------------------------------

def test_mace_written_tot_charge_is_not_unvalidated(tmp_path):
    """VERIFY FC3 §8's probe: ``--net-charge 1 --qe-cell input --method-functional PBE`` on diamond writes
    ``tot_charge = 1.0``; MACE's sidecar records charge 1, so the input is not listed as unvalidated. The same input
    without its sidecar (hand-written) still lists ``tot_charge=1.0``."""
    _ase()
    from mace.codes.qe import read
    cif = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
    shutil.copyfile(cif, tmp_path / cif.name)
    p = _mace(tmp_path, tmp_path / "w", "convert", "--code", "qe", "--batch", "--calc-type", "SP", "--net-charge", "1",
              "--qe-cell", "input", "--method-functional", "PBE", str(tmp_path / cif.name))
    assert p.returncode == 0, p.stderr
    (pwi,) = (tmp_path / "w").glob("*.pwi")
    assert re.search(r"^\s*tot_charge = 1\.0$", pwi.read_text(encoding="utf-8"), re.M)
    assert read.parse_input(pwi).unvalidated_features == ()
    hand = tmp_path / "hand.pwi"
    shutil.copyfile(pwi, hand)
    assert read.parse_input(hand).unvalidated_features == ("tot_charge=1.0",)


# --- 6. blank-separated namelist values ---------------------------------------------------------------------------

#: VERIFY FC3 §13's probes. Fortran namelist input (the namelist I/O rules pw.x reads its namelists by, INPUT_PW's
#: "Input File Description": values separated by commas, spaces or both) reads "ibrav=1 celldm(1)=10.2" as two
#: assignments; a quoted string keeps its blanks.
_SI = ("ATOMIC_SPECIES\n Si 28.086 Si.upf\nATOMIC_POSITIONS crystal\n Si 0.0 0.0 0.0\nK_POINTS automatic\n"
       " 2 2 2 0 0 0\n")
NAMELIST_CASES = {
    "system-line": ("&control\n calculation='scf', prefix='x'\n/\n&system\n ibrav=1 celldm(1)=10.2 nat=1 ntyp=1 "
                    "ecutwfc=30 ecutrho=240\n/\n&electrons\n/\n"),
    "quoted-pair": ("&control\n calculation='scf' prefix='x'\n/\n&system\n ibrav=1, celldm(1)=10.2, nat=1, ntyp=1, "
                    "ecutwfc=30, ecutrho=240\n/\n&electrons\n/\n"),
    "spaces-around": ("&control\n calculation = 'scf' , prefix = 'x'\n/\n&system\n ibrav = 1  celldm(1) = 10.2  "
                      "nat = 1 ntyp = 1 ecutwfc = 30 ecutrho = 240\n/\n&electrons\n/\n"),
}
_COMMAS = ("&control\n calculation='scf', prefix='x'\n/\n&system\n ibrav=1, celldm(1)=10.2, nat=1, ntyp=1, ecutwfc=30, "
           "ecutrho=240\n/\n&electrons\n/\n")


@pytest.mark.parametrize("case", sorted(NAMELIST_CASES))
def test_blank_separated_namelist(case, tmp_path):
    from mace.codes.qe import read
    a, b = tmp_path / "blank.pwi", tmp_path / "commas.pwi"
    a.write_text(NAMELIST_CASES[case] + _SI, encoding="utf-8")
    b.write_text(_COMMAS + _SI, encoding="utf-8")
    got, want = read.parse_input(a), read.parse_input(b)
    assert dict(got.namelists) == dict(want.namelists)
    assert got.namelists["control"]["calculation"] == "scf" and got.namelists["system"]["celldm(1)"] == 10.2
    assert got.refusal == want.refusal


def test_a_quoted_value_keeps_its_blanks(tmp_path):
    from mace.codes.qe import read
    nl = read._parse_namelists(["&control", " title = 'a b, c'  prefix='x y'", "/"])[0]
    assert nl["control"] == {"title": "a b, c", "prefix": "x y"}


# --- 7. a number typed in the display unit ------------------------------------------------------------------------

def test_typed_display_unit_is_written(tmp_path):
    """VERIFY FC3 §17's probe: QE SP's canonical ``scf.energy_tol`` default is 1.3605693122994e-06 eV (1e-7 Ry ×
    13.605693122994 eV/Ry, mace/constants.py RY_TO_EV; hand calculation), shown in Ry. Typed as 1.3605693122994e-06
    in Ry, it is posted with its unit and written as conv_thr = 1.3605693122994e-06 Ry (it was dropped as equal to
    the eV default). A typed 1e-08 Ry is written as 1e-08."""
    _ase()
    from mace.gui import code_setup
    root = tmp_path / "proj"
    root.mkdir()
    cif = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
    shutil.copyfile(cif, root / cif.name)
    for typed in (1.3605693122994e-06, 1e-08):
        body = {"selection": {"code": "qe", "calc_type": "SP"}, "path": cif.name,
                "values": {"scf.energy_tol": {"value": typed, "unit": "Ry"}}}
        ans = code_setup._checked(St(root), body)
        assert not isinstance(ans, str), ans
        assert abs(ans.canonical["scf.energy_tol"] - typed * 13.605693122994) < 1e-18
        argv = code_setup.command(St(root), ans)["argv"]
        assert argv[argv.index("--scf-energy-tol") + 1] == repr(typed), argv
        out = tmp_path / ("w%g" % typed)
        p = _mace(tmp_path, out, *argv[:4], str(root / cif.name), *argv[5:])
        assert p.returncode == 0, p.stderr
        (pwi,) = out.glob("*.pwi")
        thr = float(re.search(r"conv_thr\s*=\s*(\S+)", pwi.read_text()).group(1).replace("d", "e"))
        assert abs(thr - typed) <= 1e-9 * typed, thr        # pw.x's conv_thr is written to 10 digits


# --- 8. the dimensionality's text ---------------------------------------------------------------------------------

@pytest.mark.parametrize("value", ["2.0", "x", 5, True])
def test_dimensionality_text(value, tmp_path):
    """FC4 #9b: a posted dimensionality that is not 3, 2, 1 or 0 is refused with MACE's text, never Python's
    "invalid literal for int()" (the routes answer a ValueError with 400 and its text)."""
    from mace.gui import code_setup
    with pytest.raises(ValueError) as exc:
        code_setup.resolve(St(tmp_path), {"selection": {"code": "qe", "calc_type": "SP", "dimensionality": value},
                                          "values": {}})
    assert str(exc.value) == code_setup.BAD_DIMENSIONALITY.format(value=value)
    assert "invalid literal" not in str(exc.value)
    assert code_setup._dimensionality("2") == 2 and code_setup._dimensionality(0) == 0


# --- 9. the follow-up shows the matching choice --------------------------------------------------------------------

def _walk(tmp, code, parent, kind, answers, *extra):
    p = _mace(tmp, tmp / ("walk-%s" % kind), "convert", "--code", code, "--calc-type", kind, *extra, str(parent.out),
              answers=answers)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p.stdout


def test_follow_up_shows_the_matching_choice_qe_cutoff(tmp_path):
    """LMP-SET1 open item 1: a parent run whose wavefunction cutoff the user set to 90 Ry, the family hint "high" of
    its pseudopotentials (pseudo-dojo PBE v0.4.1's C hints: high 45 Ha, × 2 = 90 Ry, the writer's 2 × max(hint));
    the walk lists "3 - Family hint: high (90 Ry)" and offers it as the default, not Custom…; Enter writes
    ecutwfc = 90."""
    _ase()
    parent = _parent("qe", tmp_path)
    side = parent.out.with_suffix(".mace.json")
    record = json.loads(side.read_text(encoding="utf-8"))
    record["run"]["options"]["qe.ecutwfc"] = {"origin": "user", "value": 90.0, "note": ""}
    side.write_text(json.dumps(record), encoding="utf-8")
    out = _walk(tmp_path, "qe", parent, "SP", "\nn\n" + "\n" * 60)
    assert "Select QE wavefunction cutoff (1-4) [Family hint: high (90 Ry)]: " in out, out[-4000:]
    (pwi,) = (tmp_path / "walk-SP").glob("*.pwi")
    assert re.search(r"^\s*ecutwfc = 90$", pwi.read_text(encoding="utf-8"), re.M)


def test_follow_up_shows_the_matching_choice_qe_kmesh(tmp_path):
    """The parent's k mesh as the choice it is: F04's record holds the mesh its writer computed (origin policy,
    16 16 16 on the written cell from the density rule's 16 16 12, its note); a child recomputes it (B6 "a" made the
    QE rule), so the walk's default is "Automatic from the cell", labeled with the mesh the child's input gets: the
    K_POINTS line written (the label showed the rule's 16 × 16 × 12 before, while the input got 16 16 16)."""
    _ase()
    parent = _parent("qe", tmp_path)
    assert parent.options["kmesh.grid"]["origin"] == "policy"
    rule = re.search(r"the density rule gave (\d+) (\d+) (\d+)", parent.options["kmesh.grid"].get("note") or "")
    out = _walk(tmp_path, "qe", parent, "SP", "\nn\n" + "\n" * 60)
    (pwi,) = (tmp_path / "walk-SP").glob("*.pwi")
    written = re.search(r"^K_POINTS automatic\n\s*(\d+) (\d+) (\d+)", pwi.read_text(encoding="utf-8"), re.M).groups()
    assert rule and rule.groups() != written, (rule, written)          # the cell where the two grids differ
    assert "Select QE k-point mesh (1-3) [Automatic from the cell (%s)]: " % " × ".join(written) in out, out[-4000:]


def test_follow_up_shows_the_matching_choice_lammps_custom_banner(tmp_path):
    """REVIEW-P1-B finding 10 (R4): a parent force tolerance of 0.013 eV/Å matches no tier (Loose 0.06, Standard
    0.02, Tight 0.006, Very tight 0.002 eV/Å; the LMP-SET1 pin's tier values), so the banner prints the one merged
    line "Convergence: 4 - Custom… (forces 0.013 eV/Å) · from the parent" in place of the two tolerance lines."""
    _ase("lammps")
    parent = R.parent_run("lammps", "default", "OPT", 2, tmp_path / "parent")
    side = parent.out.with_suffix(".mace.json")
    record = json.loads(side.read_text(encoding="utf-8"))
    record["run"]["options"]["min.force_tol"] = {"origin": "user", "value": 0.013, "note": ""}
    side.write_text(json.dumps(record), encoding="utf-8")
    out = _walk(tmp_path, "lammps", parent, "OPT", "\n" * 60)
    assert "    Convergence: Custom… (forces 0.013 eV/Å) · from the parent" in out.splitlines(), out[-3000:]
    assert "Force tolerance:" not in out and "Energy tolerance:" not in out


def test_a_tier_banner_is_unchanged(tmp_path):
    """The banner of a parent on a tier keeps its line (LMP-SET1's capture l_follow_0.006: "Convergence: 2 - Tight
    (forces 0.006 eV/Å) · from the parent")."""
    _ase("lammps")
    parent = R.parent_run("lammps", "default", "OPT", 2, tmp_path / "parent")
    side = parent.out.with_suffix(".mace.json")
    record = json.loads(side.read_text(encoding="utf-8"))
    record["run"]["options"]["min.force_tol"] = {"origin": "user", "value": 0.006, "note": ""}
    side.write_text(json.dumps(record), encoding="utf-8")
    out = _walk(tmp_path, "lammps", parent, "OPT", "\n" * 60)
    assert "    Convergence: Tight (forces 0.006 eV/Å) · from the parent" in out.splitlines(), out[-3000:]


# --- 10. Explorer details for the code files ----------------------------------------------------------------------

def test_explorer_details_for_code_files(tmp_path):
    """``file_details`` (GET files?details=1) of a QE input and output and a LAMMPS input, log and dump: formula,
    atom count and space group as the code's reader opens them (F04's diamond: 2 C atoms, Fd-3m, "Exchange-
    correlation= PBE" relax; h3-diamond-opt's 250-atom dump); a LAMMPS job.log names its code, and a CRYSTAL output
    named .log (Si_sp.out copied) names none and stays CRYSTAL's."""
    from mace.gui import builders, server
    assert {"pwi", "pwo", "lmp", "trj"} <= set(server.DETAIL_KINDS)
    parent = R.parent_run("lammps", "default", "OPT", 3, tmp_path / "lmp")
    qe = REPO_ROOT / "tests" / "data" / "qe" / "F04_diamond_relax"
    for f in ("F04_diamond_relax.pwi", "F04_diamond_relax.pwo"):
        shutil.copyfile(qe / f, tmp_path / f)
    shutil.copyfile(REPO_ROOT / "examples" / "gui" / "outputs" / "Si_sp.out", tmp_path / "Si_sp.log")
    dump = next(parent.out.parent.glob("*.lammpstrj"))
    paths = [str(tmp_path / "F04_diamond_relax.pwi"), str(tmp_path / "F04_diamond_relax.pwo"),
             str(parent.out.with_suffix(".lmp")), str(parent.out), str(dump), str(tmp_path / "Si_sp.log")]
    got = builders.file_details(paths=paths)
    assert got[paths[3]]["code"] == "lammps" and "code" not in got[paths[5]]
    _ase()                                       # the code readers and CRYSTAL's output index build cells with ASE
    pwo = got[paths[1]]
    assert (pwo["formula"], pwo["n"], pwo["sg"], pwo["code"]) == ("C", 2, "Fd-3m", "qe")
    assert got[paths[0]]["n"] == 2 and got[paths[0]]["code"] == "qe"
    assert got[paths[2]]["formula"] == "C" and got[paths[2]]["code"] == "lammps"
    assert got[paths[3]]["code"] == "lammps"
    assert got[paths[4]]["formula"] == "C" and got[paths[4]]["n"] > 0 and "sg" in got[paths[4]]
    assert got[paths[5]]["role"] == "crystal_out" and "code" not in got[paths[5]]
