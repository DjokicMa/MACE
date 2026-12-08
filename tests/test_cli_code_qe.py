"""``mace convert --code qe`` through ``mace_cli`` (QL-H1b; QE.md Q2, Q18, QC17; QE_PARITY.md §3.2).

Every case runs ``mace_cli`` as a subprocess with ``cwd=`` set, an isolated site file (``MACE_SITE_CONFIG``) and the
HOME-free pseudopotential root of ``tests/conftest.py`` (``MACE_QE_PSEUDO_ROOT``, passed on to the child).

(1) The goldens through the CLI, differentially (CRT-W18 M2: no QE golden comes from a CIF): each golden's own
structure (``tests/qe_cells.py``) is written to a P1 CIF, converted by the CLI with the golden's user values as flags,
and written again in-process by ``QEBackend.write_input`` from the same CIF read through the same shared reader
(``cif_symbols.read_cif`` then ``gui.structures.cif_deck_origin``), with the CLI's run name and material id; the files
are equal byte for byte. The byte goldens themselves stay ``tests/test_codes_qe_write.py``'s.

V2: diamond's C-C distance a·√3/4 = 3.544811 × 1.7320508 / 4 = 1.5349 Å from the suite CIF's ``_cell_length_a
3.544811``; the name example ``diamond_dft_qe_opt_HSE06-D3_pdnc04`` of QE.md Q2 (`:220`); the refusal texts of
QE.md Q2 ("the material name {m} cannot be written into a QE run name: rename the CIF") and Q18 (ESM_CENTERED,
read from ``capabilities``); R_NOT_BUNDLED's spelling ``mace qe pseudo install --from-tarball`` (``qe/pseudo.py:55``).
"""
import dataclasses
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import REPO_ROOT, mace_env
from mace import codes
from mace.codes import schema
from mace.core.selection import PartialSelection

import qe_cells as cells
from test_codes_qe_write import GOLDENS, write_upfs

MACE_CLI = REPO_ROOT / "mace_cli"
DRIVER = REPO_ROOT / "mace" / "gui" / "answer_driver.py"
SUITE = REPO_ROOT / "examples" / "suite"
DIAMOND_CIF = SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
HBN_CIF = SUITE / "3-slab-2d" / "hBN" / "structure" / "hBN.cif"
PA_CIF = SUITE / "4-polymer-1d" / "polyacetylene" / "structure" / "polyacetylene.cif"
EC_CIF = SUITE / "5-molecule-0d" / "EC" / "OPT" / "EC_opt.cif"
#: V2: a·√3/4 with the suite CIF's a = 3.544811 Å: 3.544811 × 1.7320508 / 4 = 1.5349 Å
DIAMOND_CC = 3.544811 * 3 ** 0.5 / 4
TIMEOUT = 170
#: the mace modules ``mace convert --help`` imported at $BASE (4011483f; ``python -X importtime mace_cli convert
#: --help``, step 0's ``base_convert_modules.txt``); the head may add only the ``mace.codes`` registry (§1.8)
BASE_HELP_MACE_MODULES = frozenset("""
mace mace.codes.crystal.d12.basis_file_check mace.codes.crystal.d12.d12_calc_basic mace.codes.crystal.d12.d12_calc_freq
mace.codes.crystal.d12.d12_config mace.codes.crystal.d12.d12_constants mace.codes.crystal.d12.d12_interactive
mace.codes.crystal.d12.d12_writer mace.codes.crystal.d12.menu_nav mace.codes.crystal.d12.soc_ecp
mace.codes.crystal.d12.spglib_compat mace.codes.crystal.d3 mace.codes.crystal.d3.d3_kpoints
mace.codes.crystal.d3.hpkot_static mace.codes.crystal.d3.seekpath_interface mace.codes.crystal.detect
mace.codes.crystal.dimensionality mace.codes.crystal.numbers mace_config mace.core mace.core.calc_types
mace.submission mace.submission.local_run mace.utils mace.utils.calc_detection mace.utils.folder_settings
mace.utils.install_home mace.utils.piped_answers mace.utils.ui mace.utils.helpfmt mace.codes.crystal mace.codes.crystal.d12
mace.codes.crystal.d12.NewCifToD12 mace.magnetic mace.magnetic.cli mace.magnetic.specs mace.magnetic.texts""".split())   # P3M-B (W20): the passthrough imports the package, not the NewCifToD12 stand-in


def _ase():
    return pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")


# --- the child ----------------------------------------------------------------------------------------------------

def child_env(tmp_path, site_text="", **extra):
    """An isolated child: HOME and XDG under ``tmp_path``, a site file of its own, the test's pseudo root."""
    env = mace_env(tmp_path, USER="tester")
    env.pop("PYTHONPATH", None)
    env.pop("MACE_DEV_FAKE_CODES", None)
    site = tmp_path / "site.toml"
    site.write_text(site_text, encoding="utf-8")
    env["MACE_SITE_CONFIG"] = str(site)
    env["MACE_QE_PSEUDO_ROOT"] = os.environ["MACE_QE_PSEUDO_ROOT"]
    env.update(extra)
    return env


def user_site(tmp_path):
    """The goldens' pseudopotential route (``tests/test_codes_qe_write.py`` ``use_user_folder``): synthetic UPFs in a
    user folder named by the site file."""
    folder = write_upfs(tmp_path / "pseudo")
    return '[qe]\npseudo_dir = "%s"\ndefault_pseudo_family = "user"\n' % folder


def mace(env, *args, cwd, stdin=""):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(cwd), env=env, input=stdin,
                          capture_output=True, text=True, timeout=TIMEOUT)


def driven(env, tmp_path, rules, known, *args, cwd, max_prompts=200):
    """``mace_cli`` under ``answer_driver``: (process, transcript)."""
    spec = {"rules": list(rules), "known": list(known), "max_prompts": max_prompts}
    rules_path = tmp_path / "rules.json"
    rules_path.write_text(json.dumps(spec), encoding="utf-8")
    transcript = tmp_path / "transcript.json"
    proc = subprocess.run([sys.executable, str(DRIVER), str(rules_path), str(transcript), str(MACE_CLI), "--no-banner",
                           *args], cwd=str(cwd), env=env, capture_output=True, text=True, timeout=TIMEOUT)
    tr = json.loads(transcript.read_text(encoding="utf-8")) if transcript.exists() else None
    return proc, tr


def written(folder, keep=(".cif",)):
    return sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix not in keep and
                  not p.name.endswith("_options.json") and p.name != "site.toml")


# --- structures, CIFs and the in-process side ---------------------------------------------------------------------

def p1_cif(structure, path):
    """``structure`` as a P1 CIF (ASE's writer, every site listed): ``to_ase(vacuum=15.0)`` for a 2D/1D/0D
    structure, ``to_ase()`` for 3D (``mace/core/structure.py`` ``to_ase``)."""
    _ase()
    from ase.io import write
    atoms = structure.to_ase() if structure.periodicity == 3 else structure.to_ase(vacuum=15.0)
    atoms.pbc = True
    write(str(path), atoms, format="cif")
    return path


def read_back(cif, dimensionality):
    """The CIF through the shared origin-resolving reader (§1.1: ``mace preopt``'s composition)."""
    import warnings
    from mace.core.dimensionality import pbc_for
    from mace.core.structure import Structure
    from mace.gui.structures import cif_deck_origin
    from mace.utils.cif_symbols import read_cif
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        atoms = cif_deck_origin(cif, read_cif(cif))
    return Structure.from_ase(atoms, pbc=pbc_for(dimensionality))


def sidecar_of(folder):
    side = [p for p in written(folder) if p.name.endswith(".mace.json")]
    assert len(side) == 1, written(folder)
    return side[0], json.loads(side[0].read_text(encoding="utf-8"))


def in_process(code, kind, structure, values, method, dispersion, job, material, folder, *, dimensionality,
               method_class, monkeypatch, site_text):
    """``write_input`` as the CLI's calculation is built: validated without a structure, the options map
    recorded, the method from ``mace.methods`` (QE: the functional with its dispersion)."""
    import mace.methods
    from mace.core.calculation import CalculationSpec
    from mace.core.dynamics import MDIntent
    site = folder.parent / ("site-%s.toml" % folder.name)
    site.write_text(site_text, encoding="utf-8")
    monkeypatch.setenv("MACE_SITE_CONFIG", str(site))
    sel = PartialSelection(code=code, calc_type=kind, dimensionality=dimensionality,
                           extra={"method_class": method_class})
    specs = schema.specs_for(sel)
    vals = dict(values)
    keys = {s.key for s in specs}
    if "method.functional" in keys:
        vals["method.functional"] = method
        vals["method.dispersion"] = dispersion or "none"
    resolved, refusals = schema.validate_with_origins(specs, vals, sel, draw_seed=True)
    assert not refusals, [r.reason for r in refusals]
    options = schema.provenance_settings(resolved, specs)["options"]
    desc = mace.methods.descriptor(method)
    if dispersion not in (None, "none"):
        desc = dataclasses.replace(desc, dispersion=dispersion)
    calc = CalculationSpec(method=desc, calc_type=kind, code=code, md=MDIntent() if kind == "MD" else None,
                           settings={"options": options, "material_id": material})
    folder.mkdir(parents=True, exist_ok=True)
    return codes.get(code).write_input(calc, folder, structure=structure, parent=None, job_name=job)


def flags_for(code, kind, values, method_class="dft"):
    """The golden's user values as the generated flags (``schema._flag``; bools as ``--x``/``--no-x``, triples as
    three words, atom lists 1-based)."""
    sel = PartialSelection(code=code, calc_type=kind, extra={"method_class": method_class})
    by_key = {s.key: s for s in schema.specs_for(sel)}
    out = []
    for key, value in values.items():
        spec = by_key[key]
        flag = schema._flag(spec)
        if spec.type == "bool":
            out.append(flag if value else "--no-" + flag[2:])
        elif spec.type in ("triple_i", "vec3f"):
            out += [flag] + [str(v) for v in value]
        else:
            out += [flag, schema._shown_default(spec, value)]
    return out


def compare(cli_folder, own_folder):
    mine = {p.name: p.read_bytes() for p in written(own_folder)}
    theirs = {p.name: p.read_bytes() for p in written(cli_folder)}
    assert sorted(mine) == sorted(theirs)
    for name in mine:
        assert theirs[name] == mine[name], name


# --- (1) the goldens through the CLI, differential ---------------------------------------------------------------
#: every golden's user values are expressible as flags; the initial moments of fe_bcc_fm and nio_afm are lost on
#: both sides (a CIF carries none), so those two compare the moment-free runs
CLI_GOLDENS = sorted(GOLDENS)


def run_golden(case, tmp_path, monkeypatch):
    kind, factory, values, method = GOLDENS[case]
    structure = factory()
    d = structure.periodicity
    site_text = user_site(tmp_path)
    work = tmp_path / "cli"
    work.mkdir()
    cif = p1_cif(structure, work / ("%s.cif" % case))
    functional = method.get("name", "PBE")
    dispersion = method.get("dispersion", "D3BJ") or "none"
    args = ["convert", "--code", "qe", "--batch", "--calc-type", kind, "--dimensionality", str(d),
            "--method-functional", functional, "--method-dispersion", dispersion, cif.name]
    proc = mace(child_env(tmp_path, site_text), *args, *flags_for("qe", kind, values), cwd=work)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    side, record = sidecar_of(work)
    job = side.name[:-len(".mace.json")]
    in_process("qe", kind, read_back(cif, d), values, functional, dispersion, job, record["material_id"],
               tmp_path / "own", dimensionality=d, method_class="dft", monkeypatch=monkeypatch, site_text=site_text)
    compare(work, tmp_path / "own")
    return job


@pytest.mark.parametrize("case", CLI_GOLDENS)
def test_goldens_through_the_cli(case, tmp_path, monkeypatch):
    run_golden(case, tmp_path, monkeypatch)


@pytest.mark.parametrize("cif,d", [(HBN_CIF, 2), (PA_CIF, 1), (EC_CIF, 0)], ids=["hBN", "polyacetylene", "EC"])
def test_real_suite_cifs(cif, d, tmp_path, monkeypatch):
    """(1b, CRT-W18b m-b4): hBN, polyacetylene and EC (0D, a Martyna-Tuckerman box) read unambiguously."""
    _ase()
    site_text = user_site(tmp_path)
    work = tmp_path / "cli"
    work.mkdir()
    local = work / cif.name
    local.write_bytes(cif.read_bytes())
    values = {"qe.ecutwfc": 60.0}
    proc = mace(child_env(tmp_path, site_text), "convert", "--code", "qe", "--batch", "--calc-type", "SP",
                "--dimensionality", str(d), "--method-functional", "PBE", *flags_for("qe", "SP", values), local.name,
                cwd=work)
    assert proc.returncode == 0, proc.stderr[-3000:]
    side, record = sidecar_of(work)
    in_process("qe", "SP", read_back(local, d), values, "PBE", "D3BJ", side.name[:-len(".mace.json")],
               record["material_id"], tmp_path / "own", dimensionality=d, method_class="dft",
               monkeypatch=monkeypatch, site_text=site_text)
    compare(work, tmp_path / "own")


def pwi_atoms(path):
    from ase.io import read
    return read(str(path), format="espresso-in")


def shortest(atoms):
    import numpy as np
    d = atoms.get_all_distances(mic=True)
    return float(np.min(d[np.triu_indices(len(atoms), 1)]))


def test_two_origin_diamond(tmp_path):
    """(1c, CRT-W18 M1): the suite's diamond_opt.cif (Fd-3m, no operators, one site at 1/8 1/8 1/8) is the 8-atom
    (or primitive 2-atom) diamond 1.5349 Å apart (V2), never ase's 16 atoms 1.2533 Å apart."""
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    (work / DIAMOND_CIF.name).write_bytes(DIAMOND_CIF.read_bytes())
    proc = mace(child_env(tmp_path, user_site(tmp_path)), "convert", "--code", "qe", "--batch", "--calc-type", "SP",
                "--method-functional", "PBE", "--qe-ecutwfc", "60", DIAMOND_CIF.name, cwd=work)
    assert proc.returncode == 0, proc.stderr[-3000:]
    pwi = [p for p in written(work) if p.suffix == ".pwi"]
    atoms = pwi_atoms(pwi[0])
    assert len(atoms) in (8, 2)
    assert abs(shortest(atoms) - DIAMOND_CC) < 0.01


AMBIGUOUS = r'''
import runpy, sys
sys.path.insert(0, sys.argv[1] + "/Crystal_d12")
import NewCifToD12
from mace.codes.crystal.d12 import NewCifToD12 as real
def refuse(*a, **k):
    raise real.AmbiguousOriginError("two origin choices build different structures: set _space_group.IT_coordinate_system_code")
for mod in {NewCifToD12, real}:
    mod._origin_from_expansion = refuse
sys.argv = [sys.argv[1] + "/mace_cli"] + sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
'''


def test_an_origin_that_cannot_be_told(tmp_path):
    """A two-origin CIF whose origin ``resolve_cif_origin`` cannot tell (its atoms read both ways, forced here as in
    ``tests/test_cif_two_origin_groups.py``) exits 2 with ``cif_deck_origin``'s ValueError text, writing nothing."""
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    cif = work / "odd.cif"
    cif.write_bytes(DIAMOND_CIF.read_bytes())
    wrapper = tmp_path / "wrap.py"
    wrapper.write_text(AMBIGUOUS, encoding="utf-8")
    env = child_env(tmp_path, user_site(tmp_path))
    proc = subprocess.run([sys.executable, str(wrapper), str(REPO_ROOT), "--no-banner", "convert", "--code", "qe",
                           "--batch", "--method-functional", "PBE", cif.name], cwd=str(work), env=env,
                          capture_output=True, text=True, timeout=TIMEOUT)
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "odd.cif: two origin choices build different structures" in proc.stderr
    assert written(work) == []


# --- (2) a refusal ------------------------------------------------------------------------------------------------

def test_a_refusal_names_the_check_text(tmp_path):
    """(2, CRT-W18b m-b4): ESM on a molecule (EC, 0D): the check's text, exit 2, nothing written."""
    from mace.codes.qe import capabilities as caps
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    (work / EC_CIF.name).write_bytes(EC_CIF.read_bytes())
    proc = mace(child_env(tmp_path, user_site(tmp_path)), "convert", "--code", "qe", "--batch", "--dimensionality",
                "0", "--method-functional", "PBE", "--qe-assume-isolated", "esm", EC_CIF.name, cwd=work)
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert caps.ESM_CENTERED in proc.stderr
    assert written(work) == []


def test_an_unknown_flag_and_a_bad_value_exit_2(tmp_path):
    work = tmp_path / "w"
    work.mkdir()
    env = child_env(tmp_path)
    proc = mace(env, "convert", "--code", "qe", "--batch", "--no-such-flag", "x.cif", cwd=work)
    assert proc.returncode == 2 and "--no-such-flag" in proc.stderr
    proc = mace(env, "convert", "--code", "nosuchcode", "x.cif", cwd=work)
    assert proc.returncode == 2 and "nosuchcode" in proc.stderr


def test_refused_axis_values_name_the_definitions_reason(tmp_path):
    """REV-W18 finding 3 (R30): a calculation type or a functional that ``options()`` lists as refused is refused
    with the definition's reason (``options()``/``evaluate``), not the parser's or the codec's text."""
    from mace.codes import base
    env = child_env(tmp_path)
    sel = PartialSelection(code="qe", calc_type="SP", extra={"method_class": "dft"})
    for axis, flag, value in (("calc_type", "--calc-type", "FREQ"), ("calc_type", "--calc-type", "TAU"),
                              ("method", "--method-functional", "HSE3C")):
        reason = next(c.reason for c in base.options(sel.without(axis))[axis] if c.value == value)
        assert reason
        proc = mace(env, "convert", "--code", "qe", "--batch", flag, value, "x.cif", cwd=tmp_path)
        assert proc.returncode == 2 and reason in proc.stderr, (value, proc.stderr)
        assert "must be one of" not in proc.stderr and "QE runs SP, OPT, not" not in proc.stderr


# --- (3) --opt-type -----------------------------------------------------------------------------------------------

def test_opt_type_maps_onto_cell_relax(tmp_path):
    """D28 (QE.md Q18 `:616`): ATOMONLY is ``opt.cell_relax`` false, FULLOPTG true; ``--help`` names QC17's labels."""
    _ase()
    env = child_env(tmp_path, user_site(tmp_path))
    help_text = mace(env, "convert", "--code", "qe", "--help", cwd=tmp_path).stdout
    assert "--opt-type" in help_text and "atoms only" in help_text and "cell and atoms" in help_text
    for word, want in (("ATOMONLY", False), ("FULLOPTG", True)):
        work = tmp_path / word
        work.mkdir()
        cif = p1_cif(cells.diamond_primitive(), work / "diamond.cif")
        proc = mace(env, "convert", "--code", "qe", "--batch", "--method-functional", "PBE", "--qe-ecutwfc", "60",
                    "--opt-type", word, cif.name, cwd=work)
        assert proc.returncode == 0, proc.stderr[-2000:]
        _, record = sidecar_of(work)
        entry = record["run"]["options"]["opt.cell_relax"]
        assert (entry["value"], entry["origin"]) == (want, "user")


# --- (4) names and --overwrite ------------------------------------------------------------------------------------

def test_names_and_overwrite(tmp_path):
    """V2: QE.md Q2 `:220`: ``diamond_dft_qe_opt_HSE06-D3_pdnc04`` is the default OPT (the bundled PBE v0.4 family
    HSE06 derives); ATOMONLY adds ``atomonly``. A second convert refuses without ``--overwrite``."""
    _ase()
    env = child_env(tmp_path)
    work = tmp_path / "w"
    work.mkdir()
    (work / "diamond.cif").write_bytes(DIAMOND_CIF.read_bytes())
    proc = mace(env, "convert", "--code", "qe", "--batch", "diamond.cif", cwd=work)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert (work / "diamond_dft_qe_opt_HSE06-D3_pdnc04.pwi").is_file()
    before = (work / "diamond_dft_qe_opt_HSE06-D3_pdnc04.pwi").read_bytes()
    again = mace(env, "convert", "--code", "qe", "--batch", "diamond.cif", cwd=work)
    assert again.returncode == 2
    assert "diamond_dft_qe_opt_HSE06-D3_pdnc04.pwi exists: rename it, move it, or give --overwrite" in again.stderr
    over = mace(env, "convert", "--code", "qe", "--batch", "--overwrite", "diamond.cif", cwd=work)
    assert over.returncode == 0, over.stderr[-2000:]
    assert (work / "diamond_dft_qe_opt_HSE06-D3_pdnc04.pwi").read_bytes() == before
    atom = mace(env, "convert", "--code", "qe", "--batch", "--opt-type", "ATOMONLY", "diamond.cif", cwd=work)
    assert atom.returncode == 0, atom.stderr[-2000:]
    assert (work / "diamond_dft_qe_opt_HSE06-D3_pdnc04_atomonly.pwi").is_file()
    # REV-W18 finding 12: every dispersion choice gets its own name, so none, TS and MBD runs do not collide
    for disp, token in (("none", "PBE"), ("TS", "PBE-TS"), ("MBD", "PBE-MBD")):
        run = mace(env, "convert", "--code", "qe", "--batch", "--method-functional", "PBE", "--method-dispersion",
                   disp, "diamond.cif", cwd=work)
        assert run.returncode == 0, (disp, run.stderr[-2000:])
        assert (work / ("diamond_dft_qe_opt_%s_pdnc04.pwi" % token)).is_file(), (disp, written(work))


def test_a_material_name_that_cannot_be_written(tmp_path):
    """QE.md Q2's text when ``format_name`` refuses the material token."""
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    cif = p1_cif(cells.diamond_primitive(), work / "__.cif")
    proc = mace(child_env(tmp_path, user_site(tmp_path)), "convert", "--code", "qe", "--batch",
                "--method-functional", "PBE", "--qe-ecutwfc", "60", cif.name, cwd=work)
    assert proc.returncode == 2
    assert "the material name __ cannot be written into a QE run name: rename the CIF" in proc.stderr
    assert written(work) == []


# --- (5) mace qe pseudo -------------------------------------------------------------------------------------------

def test_pseudo_commands(tmp_path):
    env = child_env(tmp_path, http_proxy="http://192.0.2.1:9", https_proxy="http://192.0.2.1:9", no_proxy="")
    listed = mace(env, "qe", "pseudo", "list", cwd=tmp_path)
    assert listed.returncode == 0, listed.stderr
    for family in ("pseudodojo-nc-sr-pbe-0.4", "pseudodojo-nc-sr-pbesol-0.4", "pseudodojo-nc-sr-pbe-0.5"):
        assert family in listed.stdout
    cited = mace(env, "qe", "pseudo", "cite", cwd=tmp_path)
    assert cited.returncode == 0 and "CC BY 4.0" in cited.stdout
    refused = mace(env, "qe", "pseudo", "install", "pseudodojo-nc-sr-pbe-0.3", cwd=tmp_path)
    assert refused.returncode == 2
    assert "mace qe pseudo install --from-tarball" in refused.stderr
    assert mace(env, "qe", "-h", cwd=tmp_path).stdout.startswith("Usage: mace qe")


# --- (6) the prompts ----------------------------------------------------------------------------------------------

def _layout_case(tmp_path):
    from mace.codes import cli
    backend = codes.get("qe")
    sel = PartialSelection(code="qe", calc_type="OPT", dimensionality=3, extra={"method_class": "dft"})
    specs = tuple(s for s in schema.specs_for(sel) if s.key != "calc_type")
    layout = backend.prompt_layout(sel)
    known = schema.tui_known_questions(specs, label="QE", layout=layout) + list(cli.axis_regexes("QE").values())
    return backend, sel, specs, layout, known


def _ids(tr, specs, layout):
    """Each question of the transcript as the id of the one known regex that matches it."""
    from mace.codes import cli
    table = {s.key: schema._regex(s, "QE") for s in specs}
    table.update({s.key + " category": schema._category_regex(s, "QE") for s in specs if schema._grouped(s)})
    table.update(schema.layout_regexes("QE", layout))
    lay = set(schema.layout_regexes("QE", layout).values())
    table = {k: rx for k, rx in table.items() if k in schema.layout_regexes("QE", layout) or rx not in lay}
    table.update(cli.axis_regexes("QE"))
    out = []
    for q in tr["questions"]:
        hits = [k for k, rx in table.items() if re.search(rx, q.get("prompt") or q["question"], re.I | re.S)]
        assert len(hits) == 1, (q, hits)
        out.append(hits[0])
    return out


def _visible(specs, sel):
    return set(schema.validate_with_origins(specs, {}, sel)[0])


def test_prompts_yes_route(tmp_path):
    """The banner, then the first gate; Yes asks only the Yes-route keys (the family), then the save question."""
    _ase()
    backend, sel, specs, layout, known = _layout_case(tmp_path)
    work = tmp_path / "w"
    work.mkdir()
    p1_cif(cells.diamond_primitive(), work / "diamond.cif")
    rules = [{"match": schema.layout_regexes("QE", layout)["defaults"], "answer": "y"}]
    proc, tr = driven(child_env(tmp_path, user_site(tmp_path)), tmp_path, rules, known, "convert", "--code", "qe",
                      "--method-functional", "PBE", "--qe-ecutwfc", "60", "diamond.cif", cwd=work)
    assert proc.returncode == 0, (proc.stderr[-3000:], tr and tr.get("error"))
    ids = _ids(tr, specs, layout)
    visible = _visible(specs, sel)
    by_key = {s.key: s for s in specs}
    yes = [q for k in layout.yes_keys if k in visible
           for q in ([k + " category"] if schema._grouped(by_key[k]) else []) + [k]]
    want = ["dimensionality", "calc_type", "defaults"] + yes + ["save"]
    assert ids == want
    first = tr["questions"][ids.index("defaults")]["question"]           # the transcript keeps its last 1500 chars
    assert "· from the structure" in first                              # UX-1 §1.4/§1.5: a structure policy
    banner = proc.stdout[:proc.stdout.index("QE keep these default settings?")]
    assert "QE structure: diamond.cif, 2 atoms, 3D (detected 3D)" in banner
    assert "QE settings MACE sets or you changed:" in banner              # UX-1 §1.5, copied
    assert "spin-polarized" in banner.lower() or "spin" in banner.lower()


def _asked_keys(specs, sel, layout, values):
    """The keys ``layout.ask_when`` lets the walk ask for ``values`` (every key without a gate)."""
    resolved, _ = schema.validate_with_origins(specs, values, sel, source="plan")
    mapping = schema._ask_map(sel, None, None, None, {k: r.value for k, r in resolved.items()})
    return {s.key for s in specs if schema._asked(layout, s.key, mapping)}


def _custom_order(specs, sel, layout, values=()):
    """The custom route's questions with every gate answered by Enter: computed from ``specs_for`` and the layout,
    never a hard-coded list (a display question before its key, a grouped list's category before it)."""
    visible = _visible(specs, sel)
    by_key = {s.key: s for s in specs}
    order = [k for k in layout.order if k in by_key] + [s.key for s in specs if s.key not in layout.order]
    merged = {k: m for m in layout.merged for k in m.keys}
    out = []
    for sec, _ in layout.sections:
        keys = [k for k in order if layout.section_of.get(k) == sec and k in visible]
        if not keys:
            continue
        if sec in layout.default_gates:
            out.append("defaults:" + sec)
        adv = lambda k: layout.advanced.get(k, by_key[k].advanced)  # noqa: E731
        asked = _asked_keys(specs, sel, layout, dict(values))  # FIX-W20: layout.ask_when (smearing width, cell rows)
        keys = [k for k in keys if k in asked]
        for k in keys:
            if adv(k) or sec in schema.KEY_TABLE_SECTIONS:
                continue
            out += ["display:" + q.id for q in layout.questions if q.before == k]
            if k in merged:
                if "merged:" + merged[k].id not in out:
                    out.append("merged:" + merged[k].id)
                continue
            out += [k + " category", k] if schema._grouped(by_key[k]) else [k]
        if any(adv(k) or sec in schema.KEY_TABLE_SECTIONS for k in keys):
            out.append("expert:" + sec)
    return out


def test_prompts_custom_route_and_labels(tmp_path):
    _ase()
    backend, sel, specs, layout, known = _layout_case(tmp_path)
    specs = tuple(s for s in specs if not schema.asked_elsewhere(s))   # the magnetic set: its own flow (MAG-d)
    work = tmp_path / "w"
    work.mkdir()
    p1_cif(cells.diamond_primitive(), work / "diamond.cif")
    rx = schema.layout_regexes("QE", layout)
    rules = [{"match": rx["defaults"], "answer": "n"}]
    proc, tr = driven(child_env(tmp_path, user_site(tmp_path)), tmp_path, rules, known, "convert", "--code", "qe",
                      "--method-functional", "PBE", "--qe-ecutwfc", "60", "diamond.cif", cwd=work)
    assert proc.returncode == 0, (proc.stderr[-3000:], tr and tr.get("error"))
    ids = _ids(tr, specs, layout)
    assert ids == ["dimensionality", "calc_type", "defaults"] + _custom_order(
        specs, sel, layout, {"method.functional": "PBE", "qe.ecutwfc": 60.0}) + ["save"]
    # UX-2 §1 (CRYSTAL23's layout), written out here rather than read from the layout; the sections the run asks after
    # the first gate follow it (the axis questions come before the banner: QL-H1b deviation 2)
    contract = ["Structure", "Method", "k-points and SCF", "Optimization", "Charged system", "Spin-orbit coupling",
                "Other pw.x keys"]
    labels = dict(layout.sections)
    assert [labels[sec] for sec, _ in layout.sections] == contract
    asked = []
    for i in ids[ids.index("defaults") + 1:]:
        sec = i.split(":", 1)[1] if i.startswith(("expert:", "defaults:")) else (
            [m.section for m in layout.merged if "merged:" + m.id == i]
            or [q.section for q in layout.questions if "display:" + q.id == i]
            or [layout.section_of.get(i.replace(" category", ""))])[0]
        if sec in labels and labels[sec] not in asked:
            asked.append(labels[sec])
    assert len(asked) >= 6 and asked == [label for label in contract if label in asked], asked
    merged = tr["questions"][ids.index("merged:opt.what")]["question"]
    for label in ("Atoms only", "Cell and atoms", "Cell only", "Cell shape and atoms (constant volume)"):
        assert ": %s" % label in merged
    for q in tr["questions"]:
        prompt = q.get("prompt") or q["question"]
        # a match wholly after "QE " is S1's skip (orchestrator decision 3 on UX-1's stops)
        after = prompt.index("QE ") + len("QE ")
        assert not [raw for raw, crx in schema._crystal_regexes()
                    if (m := crx.search(prompt)) and m.start() < after], prompt


def test_one_dimensionality_question_and_its_answer_as_the_default(tmp_path):
    """REV-W18 finding 5, QE_PARITY.md §3.2 step 1: the dimensionality is asked once; "Periodic directions written"
    sits behind the Structure advanced gate and shows the axis answer as its default, as the banner does (UX-2 §1:
    "your dimensionality answer"). hBN is detected 2D; the axis answer 3D (bulk) is what both show."""
    _ase()
    backend, sel, specs, layout, known = _layout_case(tmp_path)
    work = tmp_path / "w"
    work.mkdir()
    (work / "hBN.cif").write_bytes(HBN_CIF.read_bytes())
    rx = schema.layout_regexes("QE", layout)
    from mace.codes import cli
    rules = [{"match": cli.axis_regexes("QE")["dimensionality"], "choose": "3D (bulk)"},
             {"match": rx["defaults"], "answer": "n"}, {"match": rx["expert:structure"], "answer": "y"}]
    proc, tr = driven(child_env(tmp_path, user_site(tmp_path)), tmp_path, rules, known, "convert", "--code", "qe",
                      "--calc-type", "SP", "--method-functional", "PBE", "--qe-ecutwfc", "60", "hBN.cif", cwd=work)
    assert proc.returncode == 0, (proc.stderr[-3000:], tr and tr.get("error"))
    prompts = [q.get("prompt") or q["question"] for q in tr["questions"]]
    asked = [p for p in prompts if "dimensionality" in p or "periodic directions written" in p]
    assert len(asked) == 2 and asked[0].startswith("Select QE dimensionality"), asked
    gate = next(i for i, p in enumerate(prompts) if re.search(rx["expert:structure"], p, re.I | re.S))
    written_at = next(i for i, p in enumerate(prompts) if "periodic directions written" in p)
    assert written_at > gate
    assert prompts[written_at].rstrip().endswith("[3D]:"), prompts[written_at]
    assert "QE structure: hBN.cif" in proc.stdout and "3D (detected 2D)" in proc.stdout
    line = next(ln for ln in proc.stdout.splitlines() if "Periodic directions written:" in ln)
    # UX-1 §1.5 <Label>: <v> · <source>; the choice by its label (U-307), the answer against the detection (U-032)
    assert line.endswith(": 3D · your dimensionality answer (detected 2D)"), line


@pytest.mark.parametrize("factory,d,labels", [
    (cells.hbn_monolayer, 2, ("Atoms only", "In-plane cell and atoms")),
    (cells.polyacetylene, 1, ("Atoms only", "Chain length and atoms"))], ids=["2D", "1D"])
def test_merged_labels_by_dimensionality(factory, d, labels):
    """QC17's labels per dimensionality (the layout's merged question, in-process)."""
    from mace.codes.qe import prompts
    sel = PartialSelection(code="qe", calc_type="OPT", dimensionality=d, extra={"method_class": "dft"})
    (m,) = [m for m in prompts.layout(sel).merged if m.id == "opt.what"]
    assert tuple(label for label, _ in m.choices(d)) == labels


def test_back_from_the_second_prompt(tmp_path):
    """Decision 54: "b" at the second question (calculation type) asks the first (dimensionality) again; "b" at the
    first says there is nothing to go back to."""
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    p1_cif(cells.diamond_primitive(), work / "diamond.cif")
    proc = mace(child_env(tmp_path, user_site(tmp_path)), "convert", "--code", "qe", "--method-functional", "PBE",
                "--qe-ecutwfc", "60", "diamond.cif", cwd=work, stdin="b\n\nb\n\n\ny\n\n\nn\n")
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert proc.stdout.count("Select QE dimensionality") == 3
    assert "nothing to go back to" in proc.stdout


def test_the_back_hint_once_and_back_from_the_save_question(tmp_path):
    """REV-W18 finding 34 (decision 54: one hint, before the first question; "b" goes back one question): "Type b to
    go back" is printed once, before the first question, and "b" at the save question asks the last question (the
    defaults gate: its Yes route asks nothing more, U-313) again, then the save question; nothing else is asked
    again."""
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    p1_cif(cells.diamond_primitive(), work / "diamond.cif")
    # Enter for dimensionality and calculation type, y at the first gate, b at the save question, y at the gate
    # again, y to save
    proc = mace(child_env(tmp_path, user_site(tmp_path)), "convert", "--code", "qe", "--method-functional", "PBE",
                "--qe-ecutwfc", "60", "diamond.cif", cwd=work, stdin="\n\ny\nb\ny\ny\n")
    out = proc.stdout
    assert proc.returncode == 0, out[-3000:] + proc.stderr[-3000:]
    assert out.count(schema.BACK_HINT) == 1 and out.index(schema.BACK_HINT) < out.index("Select QE dimensionality")
    assert out.count("Select QE pseudopotentials (") == 0
    assert out.count("QE save these options to qe_options.json?") == 2
    assert out.count("QE keep these default settings?") == 2 and out.count("Select QE dimensionality") == 1
    assert "nothing to go back to" not in out
    assert (work / "qe_options.json").is_file()


# --- (7) --explain-defaults, save and --batch --options_file ------------------------------------------------------

def test_explain_defaults(tmp_path):
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    p1_cif(cells.diamond_primitive(), work / "diamond.cif")
    proc = mace(child_env(tmp_path, user_site(tmp_path)), "convert", "--code", "qe", "--explain-defaults",
                "--method-functional", "PBE", "--qe-ecutwfc", "60", "diamond.cif", cwd=work)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert written(work) == []
    sel = PartialSelection(code="qe", calc_type="OPT", dimensionality=3, extra={"method_class": "dft"})
    specs = schema.specs_for(sel)
    resolved, _ = schema.validate_with_origins(specs, {"qe.ecutwfc": 60.0, "method.functional": "PBE"}, sel)
    for spec in specs:
        r = resolved.get(spec.key)
        if r is None or spec.section in schema.KEY_TABLE_SECTIONS or not spec.record:
            continue
        line = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith(schema._text(spec, "qe") + ":")]
        # F456-60: a setting with no resolved value that the written input sets names the input's keyword instead
        # (tests/test_explain_defaults_written.py compares those lines with the written input)
        native = schema._native_key(schema._backend("qe"), spec, "OPT", "qe")
        by_input = r.origin == "none" and native and "(written; %s in the input)" % native in (line or [""])[0]
        # an unset key the writer still writes names what it writes, by the code's display policy (U-308)
        current = {k: x.value for k, x in resolved.items()}
        by_policy = r.value is None and schema._shown_unset(spec, sel, current, None) is not None
        if not line and r.value is None and r.origin == "none" and not by_policy:
            continue                             # at pw.x's default: counted, listed by --explain-defaults-all (U-315)
        assert line and ("(%s" % schema._origin_words(spec, r, "qe", sel) in line[0] or by_input
                         or by_policy and " (" in line[0]), (spec.key, r)


def test_save_and_batch_round_trip(tmp_path):
    _ase()
    env = child_env(tmp_path, user_site(tmp_path))
    work = tmp_path / "w"
    work.mkdir()
    p1_cif(cells.diamond_primitive(), work / "diamond.cif")
    # Enter for dimensionality and calculation type, y at the first gate, Enter for the family's category and the
    # family, y to save
    asked = mace(env, "convert", "--code", "qe", "--method-functional", "PBE", "--qe-ecutwfc", "61", "--opt-type",
                 "ATOMONLY", "diamond.cif", cwd=work, stdin="\n\ny\n\n\ny\n")
    assert asked.returncode == 0, asked.stdout[-3000:] + asked.stderr[-3000:]
    saved = json.loads((work / "qe_options.json").read_text(encoding="utf-8"))
    assert saved["values"]["qe.ecutwfc"] == 61.0 and saved["values"]["opt.cell_relax"] is False
    first = {p.name: p.read_bytes() for p in written(work)}
    again = mace(env, "convert", "--code", "qe", "--batch", "--overwrite", "--options_file", "qe_options.json",
                 "diamond.cif", cwd=work)
    assert again.returncode == 0, again.stderr[-2000:]
    assert {p.name: p.read_bytes() for p in written(work)} == first
    # REV-W18 finding 18: a bare --batch reads qe_options.json from the folder, as CRYSTAL's --batch reads its file
    bare = mace(env, "convert", "--code", "qe", "--batch", "--overwrite", "diamond.cif", cwd=work)
    assert bare.returncode == 0, bare.stderr[-2000:]
    assert "Loaded options from qe_options.json" in bare.stdout
    assert {p.name: p.read_bytes() for p in written(work)} == first


# --- (7b) the custom-route transcripts (UX-2 §3; issue 20, CRT-UX m18) ---------------------------------------------

UX_DATA = REPO_ROOT / "tests" / "data" / "ux"
#: (file, CIF factory or suite path, axis flags): diamond OPT, hBN SP, hBN answered as 3D SP; every question of the
#: custom route asked (n at the first gate, y at every Advanced gate, Enter elsewhere), the bundled families
TRANSCRIPTS = [("qe_diamond_opt.txt", "diamond", ("--calc-type", "OPT")),
               ("qe_hbn_sp.txt", "hbn", ("--calc-type", "SP")),
               ("qe_hbn_as3d_sp.txt", "hbn", ("--calc-type", "SP", "--dimensionality", "3"))]


def transcript_text(proc, tr, work):
    """The child's output with each answer typed after its prompt, the run folder as ``<work>``."""
    out, pos = proc.stdout, 0
    for q in tr["questions"]:
        prompt = q.get("prompt") or ""
        at = out.find(prompt, pos) if prompt else -1
        if at < 0:
            continue
        end = at + len(prompt)
        out = out[:end] + q["answer"] + "\n" + out[end:].lstrip("\n")
        pos = end + len(q["answer"]) + 1
    return out.replace(str(work), "<work>")


@pytest.mark.parametrize("name,cif,flags", TRANSCRIPTS, ids=[t[0] for t in TRANSCRIPTS])
def test_custom_route_transcripts(name, cif, flags, tmp_path):
    """The full custom-route transcript equals the committed file, whose every label, list text, number, unit,
    default line and gate was checked against UX-2 §1 by hand (the files' review is REV-W20's, with the brief)."""
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    if cif == "diamond":
        p1_cif(cells.diamond_primitive(), work / "diamond.cif")
        path = "diamond.cif"
    else:
        (work / "hBN.cif").write_bytes(HBN_CIF.read_bytes())
        path = "hBN.cif"
    dim = int(flags[flags.index("--dimensionality") + 1]) if "--dimensionality" in flags else (3 if cif == "diamond"
                                                                                                else 2)
    sel = PartialSelection(code="qe", calc_type=flags[1], dimensionality=dim, extra={"method_class": "dft"})
    specs = tuple(s for s in schema.specs_for(sel) if s.key != "calc_type")
    layout = codes.get("qe").prompt_layout(sel)
    from mace.codes import cli
    known = schema.tui_known_questions(specs, label="QE", layout=layout) + list(cli.axis_regexes("QE").values())
    rx = schema.layout_regexes("QE", layout)
    rules = [{"match": rx["defaults"], "answer": "n"}] + [{"match": r, "answer": "y"} for k, r in rx.items()
                                                          if k.startswith("expert:")]
    # The committed transcripts hold no first-use note (pseudo.first_use_note): the test process's pseudopotential root
    # (tests/conftest.py, one per process) has its bundled families unpacked by an earlier QE case when the file runs
    # in one process, but under -n 3 this case can be its worker's first QE run (F2-QE-ORDER). The case unpacks them
    # itself first (common §5.3 b); the note's own case is tests/test_codes_qe_pseudo.py. Only the default families,
    # the ones these runs use: an unpacked v0.5 in the process's root would answer test_codes_qe_pseudo's
    # not-bundled case run later in the same process.
    from mace.codes.qe import pseudo
    for family in sorted(set(pseudo.DEFAULTS.values())):
        pseudo.ensure_unpacked(family, root=Path(os.environ["MACE_QE_PSEUDO_ROOT"]))
    proc, tr = driven(child_env(tmp_path), tmp_path, rules, known, "convert", "--code", "qe", *flags, path, cwd=work)
    assert tr is not None and not tr.get("error"), (proc.stderr[-3000:], tr and tr.get("error"))
    got = transcript_text(proc, tr, work)
    if os.environ.get("MACE_UX_TRANSCRIPTS_WRITE"):
        (UX_DATA / name).write_text(got, encoding="utf-8", newline="\n")
    assert got == (UX_DATA / name).read_text(encoding="utf-8")


def test_a_typed_alias_writes_its_canonical_value(tmp_path):
    """G3 (UX-2 §1 "Every choice list"): an alias is taken on input and never listed; ``--qe-diagonalization ParO``
    writes INPUT_PW's ``'paro'`` (INPUT_PW 7.5 diagonalization, https://www.quantum-espresso.org/Doc/INPUT_PW.html
    #diagonalization: 'paro' / 'ParO')."""
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    p1_cif(cells.diamond_primitive(), work / "diamond.cif")
    proc = mace(child_env(tmp_path, user_site(tmp_path)), "convert", "--code", "qe", "--method-functional", "PBE",
                "--qe-ecutwfc", "60", "--qe-diagonalization", "ParO", "diamond.cif", cwd=work,
                stdin="\n\ny\n\n\nn\n")
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    (pwi,) = [p for p in written(work) if p.suffix == ".pwi"]
    assert "diagonalization = 'paro'" in pwi.read_text(encoding="utf-8")


# --- (8) mace convert --help without --code -----------------------------------------------------------------------

REFERENCE = r'''
import sys
sys.path.insert(0, sys.argv[1] + "/Crystal_d12")
from NewCifToD12 import main
sys.argv = ["mace convert", "--help"]
main()
'''


def test_crystal_help_unchanged_and_the_other_codes_block(tmp_path):
    env = child_env(tmp_path)
    ref = subprocess.run([sys.executable, "-c", REFERENCE, str(REPO_ROOT)], cwd=str(tmp_path), env=env,
                         capture_output=True, text=True, timeout=TIMEOUT)
    assert ref.returncode == 0 and ref.stdout.startswith("Usage: mace convert")
    proc = mace(env, "convert", "--help", cwd=tmp_path)
    assert proc.returncode == 0
    # since UXR2-s the other codes are the --code option of CRYSTAL's own page (no block after it)
    assert proc.stdout == ref.stdout
    lines = proc.stdout.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("  --code {"))
    block = " ".join(" ".join(lines[start:lines.index("", start)]).split())
    for name in codes.names():
        if name != codes.code_or_default(None):
            assert name in block
    assert "mace convert --code NAME --help" in block


def test_crystal_help_imports(tmp_path):
    env = child_env(tmp_path)
    proc = subprocess.run([sys.executable, "-X", "importtime", str(MACE_CLI), "--no-banner", "convert", "--help"],
                          cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=TIMEOUT)
    assert proc.returncode == 0
    names = set()
    for line in proc.stderr.splitlines():
        m = re.match(r"import time:\s+\d+ \|\s+\d+ \|( *)(\S+)$", line)
        if m:
            names.add(m.group(2))
    mine = {n for n in names if n.startswith(("mace", "NewCif"))}
    assert mine - BASE_HELP_MACE_MODULES <= {"mace.codes"}, sorted(mine - BASE_HELP_MACE_MODULES)


def test_crystal_convert_ignores_its_default_code_flag(tmp_path):
    """``--code crystal`` (the default) is today's passthrough with the flag removed."""
    env = child_env(tmp_path)
    ref = mace(env, "convert", "--help", cwd=tmp_path)
    proc = mace(env, "convert", "--code", codes.code_or_default(None), "--help", cwd=tmp_path)
    assert proc.returncode == 0 and proc.stdout == ref.stdout


def test_without_ase_the_crystal_text(tmp_path):
    """CI's main job (no ASE): ``--code`` refuses with CRYSTAL's own text and exit status (``NewCifToD12.py``)."""
    try:
        import ase  # noqa: F401
    except ImportError:
        pass
    else:
        pytest.skip("ASE is installed: the no-ASE refusal is checked by the interpreters without it")
    (tmp_path / "x.cif").write_text("data_x\n", encoding="utf-8")
    proc = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", "x.cif", cwd=tmp_path)
    assert proc.returncode == 1 and "mace convert needs ase to read CIF files" in proc.stderr
