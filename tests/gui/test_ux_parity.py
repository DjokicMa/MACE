"""CLI <-> GUI parity of Calculation Setup for QE and LAMMPS (UX-4b §2; audit §6 (a)-(d); round 67).

(a) The command of an untouched form (the selection the pane posts: the code, the first offered calculation of the
grid and, for MD, the first offered ensemble; no method, no dimensionality unless picked) is exactly
``mace convert --code <c> --batch <cif> --calc-type <t>`` with no other flag, and the input ``setup/code/write`` writes
is byte-equal to that command's own batch run in a twin folder. (c) A value the policy resolves is shown as written
(hBN's ``assume_isolated = '2D'``). (d) A per-element value (C = 0.5) goes through the command's flag into the CLI's
``starting_magnetization``. (e) A value typed in a display unit (Ry, bohr) is converted once: the GUI's input equals
the CLI's for the same typed number, and pw.x reads the typed number.

Structures: the suite's diamond_opt.cif (3D), hBN.cif (2D), polyacetylene.cif (1D), EC_opt.cif (0D)."""
import os
import re
import shutil
import subprocess
import sys

import pytest

import guiharness as H
import submit_util as SU

pytestmark = pytest.mark.gui
pytest.importorskip("ase", reason="mace convert reads the CIF with ASE")

REPO = H.REPO_ROOT
SUITE = REPO / "examples" / "suite"
CIFS = {"diamond": SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif",
        "hbn": SUITE / "3-slab-2d" / "hBN" / "structure" / "hBN.cif",
        "chain": SUITE / "4-polymer-1d" / "polyacetylene" / "structure" / "polyacetylene.cif",
        "ec": SUITE / "5-molecule-0d" / "EC" / "OPT" / "EC_opt.cif"}
INPUT_SUFFIXES = (".pwi", ".lmp", ".data", ".in")


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ux_parity")
    site = tmp / "site.toml"
    site.write_text("")
    pseudo = tmp / "pseudo"
    pseudo.mkdir()
    s = SU.Served(tmp, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(pseudo))
    for src in CIFS.values():
        shutil.copyfile(src, s.root / src.name)
    try:
        yield s
    finally:
        s.stop()
        for d, _, names in os.walk(pseudo):        # the unpacked families are read-only (tests/conftest.py)
            os.chmod(d, 0o755)
            for n in names:
                os.chmod(os.path.join(d, n), 0o644)


def _form(srv, selection, values=None, path=None):
    st, _, f = srv.req("api/setup/form", {"selection": selection, "values": values or {}, "host": "setup", "path": path})
    assert st == 200, f
    return f


def _untouched(srv, code, calc, cif):
    """The selection the pane posts for an untouched form (panel.js askForm): the code and the calculation, and for
    a time evolution the first offered ensemble; or None when the code does not offer ``calc`` for this structure."""
    sel = {"code": code, "calc_type": calc}
    f = _form(srv, sel, path=cif)
    axes = f["subject"]["axes"]
    if not any(x["value"] == calc and x["offered"] for x in axes.get("calc_type", [])):
        return None
    dims = {x["value"]: x for x in axes.get("dimensionality", [])}
    det = f["subject"].get("detected_dimensionality")
    if det is not None and det in dims and not dims[det]["offered"]:
        return None
    ens = [x for x in axes.get("ensemble", []) if x["offered"]]
    if ens:
        sel["ensemble"] = ens[0]["value"]
    if f["refusals"]:
        return None
    return sel


def _cli(srv, folder, argv):
    env = {**os.environ, **srv.env, "MACE_NO_BANNER": "1"}
    env.pop("PYTHONPATH", None)
    return subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", *argv], cwd=str(folder),
                          capture_output=True, text=True, env=env, timeout=600)


def _inputs(folder):
    return {p.name: p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file() and p.suffix in INPUT_SUFFIXES}


def _gui_write(srv, sel, values, cif):
    st, r = srv.task_result(srv.req("api/setup/code/write", {"selection": sel, "values": values, "path": cif,
                                                             "layout": "own", "overwrite": True, "wait": 120}), timeout=600)
    assert st == 200 and r["code"] == 0, r
    return r


def _twin(srv, tmp_path, cif, argv):
    twin = tmp_path / "twin"
    twin.mkdir(exist_ok=True)
    shutil.copyfile(srv.root / cif, twin / cif)
    child = _cli(srv, twin, argv)
    assert child.returncode == 0, child.stdout + child.stderr
    return twin


CASES = [(code, calc, name) for code, calc in (("qe", "SP"), ("qe", "OPT"), ("lammps", "SP"), ("lammps", "OPT"),
                                                ("lammps", "MD")) for name in ("diamond", "hbn", "chain", "ec")]


@pytest.mark.parametrize("code, calc, name", CASES)
def test_an_untouched_form_is_the_cli_s_default_run(served, tmp_path, code, calc, name):
    srv, cif = served, CIFS[name].name
    sel = _untouched(srv, code, calc, cif)
    if sel is None:
        pytest.skip(f"{code} does not offer {calc} for {name}")
    st, _, cmd = srv.req("api/setup/code/command", {"selection": sel, "values": {}, "path": cif})
    assert st == 200, cmd
    # audit §6 (a): no flag but the calculation and QE's Magnetic order not-set
    assert cmd["argv"] == ["convert", "--code", code, "--batch", cif,
                           *(["--magnetic-order", "not-set"] if code == "qe" else []), "--calc-type", calc], cmd["argv"]
    r = _gui_write(srv, sel, {}, cif)
    gui = {os.path.basename(w): (srv.root / w).read_bytes() for w in r["written"] if w.endswith(INPUT_SUFFIXES)}
    twin = _twin(srv, tmp_path, cif, cmd["argv"])
    assert gui and _seedless(gui) == _seedless(_inputs(twin)), sorted(gui)


#: the seed an MD run draws when it is written (``md.seed``'s "drawn and recorded for this run" policy,
#: mace/codes/schema.py ``secrets.randbelow``; LAMMPS writes ``1 + seed % SEED_SPAN`` on these two lines): every run
#: draws its own, so the two runs are compared with it masked, and each side's seed must be one number on both lines
SEED_LINES = (re.compile(rb"^(velocity\s+all\s+create\s+\S+\s+)(\d+)(\s)", re.M),
              re.compile(rb"^(fix\s+\S+\s+all\s+langevin\s+\S+\s+\S+\s+\S+\s+)(\d+)(\s*)$", re.M))


def _seedless(inputs):
    out = {}
    for name, data in inputs.items():
        seeds = {m.group(2) for rx in SEED_LINES for m in rx.finditer(data)}
        assert len(seeds) <= 1, (name, seeds)
        for rx in SEED_LINES:
            data = rx.sub(rb"\g<1><seed>\g<3>", data)
        out[name] = data
    return out


def _pwi(r, root):
    return (root / next(w for w in r["written"] if w.endswith(".pwi"))).read_text(encoding="utf-8")


def _num(text, key):
    m = re.search(r"^\s*%s\s*=\s*([-+0-9.eEdD]+)" % re.escape(key), text, re.M)
    assert m, key
    return float(m.group(1).replace("d", "e").replace("D", "e"))


def test_hbn_writes_the_isolated_treatment_the_form_shows(served):
    """audit §6 (c): the form's resolved assume_isolated for hBN (2D) is the written one: '2D' (INPUT_PW 7.5,
    https://www.quantum-espresso.org/Doc/INPUT_PW.html#assume_isolated; UX-2 §1 "from the structure")."""
    srv, cif = served, CIFS["hbn"].name
    sel = _untouched(srv, "qe", "SP", cif)
    f = _form(srv, sel, path=cif)
    shown = (f.get("values_display") or {}).get("qe.assume_isolated") or ""
    field = next(x for x in f["fields"] if x["key"] == "qe.assume_isolated")
    assert "2D" in shown or "2D" in (field["default"].get("line") or ""), (shown, field["default"])
    text = _pwi(_gui_write(srv, sel, {}, cif), srv.root)
    assert re.search(r"assume_isolated\s*=\s*'2D'", text), text


def test_a_per_element_value_reaches_starting_magnetization(served, tmp_path):
    """audit §6 (d), issue 39: C = 0.5 in the per-element table -> the command's flag -> the CLI's written
    starting_magnetization(1) = 0.5 (INPUT_PW 7.5, https://www.quantum-espresso.org/Doc/INPUT_PW.html#starting_magnetization).
    Diamond has one species, so its index is 1 (hand count)."""
    srv, cif = served, CIFS["diamond"].name
    sel = _untouched(srv, "qe", "SP", cif)
    f = _form(srv, sel, path=cif)
    key = next(x["key"] for x in f["fields"] if x["key"] == "qe.starting_magnetization")
    st, _, cmd = srv.req("api/setup/code/command", {"selection": sel, "values": {key: {"C": 0.5}}, "path": cif})
    assert st == 200 and "C=0.5" in cmd["argv"], cmd
    twin = _twin(srv, tmp_path, cif, cmd["argv"])
    text = next(v for k, v in _inputs(twin).items() if k.endswith(".pwi")).decode()
    assert _num(text, "starting_magnetization(1)") == 0.5, text
    gui = _pwi(_gui_write(srv, sel, {key: {"C": 0.5}}, cif), srv.root)
    assert gui == text


def test_a_value_typed_in_its_display_unit_is_converted_once(served, tmp_path):
    """Orchestrator (UX-2's display units): a GUI value is typed in the unit the form shows (Ry, bohr). Typed
    conv_thr 1e-7 Ry (INPUT_PW 7.5, https://www.quantum-espresso.org/Doc/INPUT_PW.html#conv_thr, in Ry) and
    trust_radius_max 0.6 bohr (https://www.quantum-espresso.org/Doc/INPUT_PW.html#trust_radius_max, in bohr) are
    written as typed, and the GUI's input equals the CLI's for the same typed numbers. The pane posts a number typed
    in its field with the field's unit ({value, unit}, schema_form.js ``posted``); a bare number is canonical."""
    srv, cif = served, CIFS["diamond"].name
    sel = _untouched(srv, "qe", "OPT", cif)
    f = _form(srv, sel, path=cif)
    fields = {x["key"]: x for x in f["fields"]}
    assert fields["scf.energy_tol"]["units"] == "Ry" and fields["opt.trust_radius_max"]["units"] == "bohr", \
        (fields["scf.energy_tol"]["units"], fields["opt.trust_radius_max"]["units"])
    typed = {"scf.energy_tol": 1e-7, "opt.trust_radius_max": 0.6}
    posted = {k: {"value": v, "unit": fields[k]["units"]} for k, v in typed.items()}
    gui = _pwi(_gui_write(srv, sel, posted, cif), srv.root)
    assert math_close(_num(gui, "conv_thr"), 1e-7) and math_close(_num(gui, "trust_radius_max"), 0.6), gui
    argv = ["convert", "--code", "qe", "--batch", cif, "--calc-type", "OPT",
            fields["scf.energy_tol"]["cli_flag"], "1e-7", fields["opt.trust_radius_max"]["cli_flag"], "0.6"]
    twin = _twin(srv, tmp_path, cif, argv)
    cli = next(v for k, v in _inputs(twin).items() if k.endswith(".pwi")).decode()
    assert gui == cli


#: the other fields typed in a display unit (QE: INPUT_PW 7.5 etot_conv_thr in Ry, forc_conv_thr in Ry/Bohr,
#: https://www.quantum-espresso.org/Doc/INPUT_PW.html#etot_conv_thr, #forc_conv_thr; LAMMPS: the Langevin damping
#: time in fs): (code, calculation, key, the number typed, the unit the field shows, pw.x's key or None)
TYPED = [("qe", "OPT", "opt.energy_tol", 2e-5, "Ry", "etot_conv_thr"),
         ("qe", "OPT", "opt.grad_rms_tol", 5e-4, "Ry/bohr", "forc_conv_thr"),
         ("lammps", "MD", "md.friction", 250.0, "fs", None)]


@pytest.mark.parametrize("code, calc, key, typed, unit, native", TYPED)
def test_every_display_unit_field_is_converted_once(served, tmp_path, code, calc, key, typed, unit, native):
    """Each other field typed in its display unit takes the same path: the GUI's input equals the CLI's for the same
    typed number, the flag carries the number as typed, and pw.x reads it."""
    srv, cif = served, CIFS["diamond"].name
    sel = _untouched(srv, code, calc, cif)
    fields = {x["key"]: x for x in _form(srv, sel, path=cif)["fields"]}
    assert fields[key]["units"] == unit, fields[key]["units"]
    posted = {key: {"value": typed, "unit": unit}}
    st, _, cmd = srv.req("api/setup/code/command", {"selection": sel, "values": posted, "path": cif})
    assert st == 200 and float(cmd["argv"][cmd["argv"].index(fields[key]["cli_flag"]) + 1]) == typed, cmd
    r = _gui_write(srv, sel, posted, cif)
    gui = {os.path.basename(w): (srv.root / w).read_bytes() for w in r["written"] if w.endswith(INPUT_SUFFIXES)}
    twin = _twin(srv, tmp_path, cif, cmd["argv"])
    assert gui and _seedless(gui) == _seedless(_inputs(twin)), sorted(gui)
    if native:
        text = next(v for k, v in gui.items() if k.endswith(".pwi")).decode()
        assert math_close(_num(text, native), typed), text


def test_a_bare_number_is_the_canonical_value(served):
    """A number posted without a unit is the canonical value (eV), as a merged question's pick posts it: 1e-7 Ry =
    1.3605693122994e-06 eV (CODATA 2018 Rydberg energy 13.605693122994 eV; hand multiplication), written as
    conv_thr = 1e-7 (INPUT_PW 7.5 conv_thr, in Ry)."""
    srv, cif = served, CIFS["diamond"].name
    sel = _untouched(srv, "qe", "OPT", cif)
    gui = _pwi(_gui_write(srv, sel, {"scf.energy_tol": 1.3605693122994e-06}, cif), srv.root)
    assert math_close(_num(gui, "conv_thr"), 1e-7), gui


def math_close(a, b):
    return abs(a - b) <= 1e-9 * max(abs(a), abs(b))
