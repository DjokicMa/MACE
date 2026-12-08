"""Calculation Setup of Quantum ESPRESSO on a molecule and on a 2D slab with ESM: "we should support whatever QE
actually supports" (Marcus Djokic, 2026-11-14).

On EC (0D) the Code row reads "Quantum ESPRESSO" with no scope suffix and is enabled; the Dimensionality list offers
0D with no caption (detected); the Isolated-system list offers None, Makov-Payne, Martyna-Tuckerman and 2D (pw.x runs
'2D' on any cell, so it is offered with no caption) and grays ESM with its own text, the text ``mace convert`` refuses
it with; File › Export Structure › Quantum ESPRESSO Input… is enabled. The
Write Input of the untouched form is the ``mace convert`` input of the command the pane shows, byte for byte, and its
preview is that text (a Martyna-Tuckerman box, Γ only, F26's E6 box). On an hBN bilayer given in the middle of its
cell, ESM is offered and written centered at z = 0 with ``esm_bc = 'bc1'``, as the CLI writes it.

Charged cells ("4 a" and "i htink a is best?", Marcus Djokic, 2026-11-14; ``tests/test_qe_charged_cells.py``): on
NH₄⁺ a Net charge of 1 is taken, Martyna-Tuckerman stays the default and Makov-Payne, None and 2D are offered; on the
charged MgO vacancy supercell Makov-Payne is offered, on its tetragonally strained copy and on the neutral supercell
it is grayed with the check's texts; on hBN a Net charge of 1 is refused under the form. Preview and Write Input equal
the CLI's for the charged molecule and the charged supercell.

The molecule is PQ's F26 EC (``tests/data/qe/F26_ec_mt_vac20``) in a 10 Å P1 CIF, as PQ's EC runs read it (V2: the
pw.x 7.4.1 run of ``tests/data/qe/hpcc/ec_0d_mt_vac20``)."""
import math
import os
import shutil
import subprocess
import sys
import time

import pytest

import guiharness as H
import p4util as U
from test_qe_charged_cells import mgo_vacancy_cif, nh4_cif
from test_code_setup_api import form as api_form
from test_setup_code_switch import changed, code_pane

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

REPO = H.REPO_ROOT
F26 = REPO / "tests" / "data" / "qe" / "F26_ec_mt_vac20" / "F26_ec_mt_vac20.pwi"
E6_BOX = (22.729181, 23.837782, 22.860513)
HBN_A = 2.504
HBN = REPO / "examples" / "suite" / "3-slab-2d" / "hBN" / "structure" / "hBN.cif"


def ec_cif(path):
    """F26's EC as PQ's ``mkec.py`` wrote it (ASE ``center(vacuum=10.0)``, P1)."""
    from ase import Atoms
    from ase.io import write
    text = F26.read_text()
    rows = text.split("CELL_PARAMETERS angstrom\n")[1].splitlines()[:3]
    box = [float(r.split()[i]) for i, r in enumerate(rows)]
    sites = [line.split() for line in text.split("ATOMIC_POSITIONS crystal\n")[1].split("K_POINTS")[0].splitlines()
             if line.strip()]
    atoms = Atoms([s[0] for s in sites], positions=[[float(s[k + 1]) * box[k] for k in range(3)] for s in sites])
    atoms.center(vacuum=10.0)
    atoms.pbc = True
    write(str(path), atoms, format="cif")
    return path


def bilayer_cif(path):
    """An AA' hBN bilayer 3.33 Å apart in the middle of a 20 Å cell (a slab as a CIF gives it)."""
    from ase import Atoms
    from ase.io import write
    a, c = HBN_A, 20.0
    cell = [[a, 0, 0], [-a / 2, a * math.sqrt(3) / 2, 0], [0, 0, c]]
    frac = [(1 / 3, 2 / 3, 0.5), (2 / 3, 1 / 3, 0.5), (1 / 3, 2 / 3, 0.5 + 3.33 / c), (2 / 3, 1 / 3, 0.5 + 3.33 / c)]
    atoms = Atoms("BNNB", scaled_positions=frac, cell=cell, pbc=True)
    write(str(path), atoms, format="cif")
    return path


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("qe_dim")
    site = tmp / "site.toml"
    site.write_text("")
    pseudo = tmp / "pseudo"
    pseudo.mkdir()
    a = U.start_app(tmp, width=1400, height=1000, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(pseudo))
    ec_cif(a[2] / "EC.cif")
    bilayer_cif(a[2] / "bilayer.cif")
    nh4_cif(a[2])
    mgo_vacancy_cif(a[2])
    mgo_vacancy_cif(a[2], c_over_a=1.02, name="MgO_vO_c102.cif")
    shutil.copyfile(HBN, a[2] / "hBN.cif")
    try:
        for name in ("EC.cif", "bilayer.cif", "NH4.cif", "MgO_vO.cif", "MgO_vO_c102.cif", "hBN.cif"):
            H.wait(a[0], "return !!window.MACE.fileByPath(arguments[0])", 30, name)
        yield a
    finally:
        U.stop_app(a)
        for d, _, names in os.walk(pseudo):        # the unpacked families are read-only (tests/conftest.py)
            os.chmod(d, 0o755)
            for n in names:
                os.chmod(os.path.join(d, n), 0o644)


def _child(root, *argv):
    """``mace convert`` as the pane's command, in a twin folder: {name: bytes} of what it wrote."""
    twin = root.parent / ("twin-%d" % len(list(root.parent.glob("twin-*"))))
    twin.mkdir()
    cif = argv[argv.index("--batch") + 1]
    shutil.copyfile(root / cif, twin / cif)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(MACE_NO_BANNER="1", MACE_SITE_CONFIG=str(root.parent / "site.toml"),
               MACE_QE_PSEUDO_ROOT=str(root.parent / "pseudo"))
    p = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", *argv], cwd=str(twin), env=env,
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
    return {f.name: f.read_bytes() for f in twin.iterdir() if f.name != cif}


def _write(base, sel, values, path, **extra):
    """``setup/code/write`` (Write Input; Preview with ``preview=True``), its task waited for as the pane does."""
    st, _, r = U.req(base, "api/setup/code/write", {"selection": sel, "values": values, "path": path, "wait": 120,
                                                    "layout": "beside", "overwrite": True, **extra}, timeout=300)
    if st != 202:
        return st, r

    def result():
        got, _, res = U.req(base, "api/tasks/%s/result" % r["task"]["id"])
        assert got in (200, 409), res
        return (got, res) if got == 200 else None
    done = H._poll(result, 300)                  # the harness's wait (every 0.1 s), no sleep of its own
    return done if done else (202, r)


def _iso(drv, f, value):
    """Pick ``value`` in the Isolated-system list (its options are numbered by the field's choices) and wait for the
    next form; (the form, the command's error or the form's refusals as one text)."""
    iso = next(x for x in f["fields"] if x["key"] == "qe.assume_isolated")
    f2 = changed(drv, "qe.assume_isolated", str([c["value"] for c in iso["choices"]].index(value)))
    got = H.wait(drv, """const s = window.__mace.setup.state(), c = s && s.code;
        if (!c || !c.cmd || c.cmd.form !== c.form) return null;
        return [JSON.stringify(c.values), c.cmd.error || (c.form.refusals || []).map((r) => r.reason).join('|')]""", 60)
    assert value in got[0], got
    return f2, got[1]


def _iso_options(drv):
    """{choice value: title} of the pane's disabled Isolated-system options."""
    iso = drv.execute_script("""const s = window.__mace.setup.state(), f = s.code.form.fields.find((x) =>
        x.key === 'qe.assume_isolated'); return f.choices.map((c) => c.value)""")
    opts = drv.execute_script("""return [...document.querySelectorAll(
        '#inspector .sf-field[data-key="qe.assume_isolated"] option')].map((o) => [o.value, o.disabled, o.title])""")
    assert opts, opts
    values = dict(enumerate(iso))
    return {values[int(v)]: title for v, dis, title in opts if dis and v.isdigit()}


def _keys(text):
    out = {}
    for line in text.splitlines():
        if "=" in line and not line.strip().startswith(("&", "/")):
            k, _, v = line.partition("=")
            out[k.strip()] = v.strip()
    return out


def test_the_form_offers_0d_and_the_isolated_treatments(app):
    root = app[2]
    st, f = api_form(root, {"code": "qe", "calc_type": "SP"}, path="EC.cif")
    assert st == 200, f
    assert f["subject"]["detected_dimensionality"] == 0
    zero = next(c for c in f["subject"]["axes"]["dimensionality"] if c["value"] == 0)
    assert zero["offered"] and not zero["reason"] and not zero.get("short"), zero
    code = next(c for c in f["subject"]["axes"]["code"] if c["value"] == "qe")
    assert code["offered"] and not code["reason"], code
    from mace.codes.qe import capabilities as caps
    iso = next(x for x in f["fields"] if x["key"] == "qe.assume_isolated")
    offered = {c["value"]: c["offered"] for c in iso["choices"]}
    for value in ("none", "makov-payne", "martyna-tuckerman", "2D"):
        assert offered[value], (value, iso["choices"])
    esm = next(c for c in iso["choices"] if c["value"] == "esm")
    assert not esm["offered"] and esm["reason"] == caps.ESM_CENTERED, esm
    assert "martyna-tuckerman" in (iso["default"]["display"] or "").lower() + (iso["default"]["line"] or "").lower(), \
        iso["default"]
    assert not f["refusals"], f["refusals"]


def test_qe_on_a_molecule_in_the_pane(app):
    from mace.codes.qe import capabilities as caps
    drv, base, root = app[0], app[1], app[2]
    U.reset(drv)
    f = code_pane(drv, "EC.cif", calc_type="SP")
    o = drv.execute_script("const o = document.querySelector('#su-code-name option[value=qe]'); "
                           "return [o.textContent, o.disabled]")
    assert o == ["Quantum ESPRESSO", False], o
    assert not f["refusals"], f["refusals"]
    # ESM on a molecule: grayed with the check's own text (its title), the text mace convert refuses it with
    assert _iso_options(drv) == {"esm": caps.ESM_CENTERED}
    st, _, cmd = U.req(base, "api/setup/code/command", {"selection": {"code": "qe", "calc_type": "SP",
                                                                      "dimensionality": 0},
                                                        "values": {"qe.assume_isolated": "esm"}, "path": "EC.cif"})
    assert st == 400 and cmd["error"] == caps.ESM_CENTERED, cmd
    U.reset(drv)
    U.open_doc(drv, "EC.cif")
    H.wait(drv, "return window.__mace.menuReason('file.export.QE') === ''", 30)
    U.no_errors(drv)


def test_write_input_on_a_molecule_is_the_cli_s(app):
    base, root = app[1], app[2]
    sel = {"code": "qe", "calc_type": "SP", "dimensionality": 0}
    st, _, cmd = U.req(base, "api/setup/code/command", {"selection": sel, "values": {}, "path": "EC.cif"})
    assert st == 200 and not cmd.get("error"), cmd
    st, r = _write(base, sel, {}, "EC.cif", preview=True)
    assert st == 200 and r["code"] == 0 and r["preview"], r
    keys = _keys(r["preview"])
    assert keys["assume_isolated"] == "'martyna-tuckerman'"
    assert "1 1 1 0 0 0" in r["preview"].split("K_POINTS automatic")[1]
    cell = r["preview"].split("CELL_PARAMETERS angstrom\n")[1].splitlines()[:3]
    assert [float(row.split()[i]) for i, row in enumerate(cell)] == pytest.approx(E6_BOX, abs=2e-6)
    st, w = _write(base, sel, {}, "EC.cif")
    assert st == 200 and w["code"] == 0, w
    gui = {os.path.basename(p): (root / p).read_bytes() for p in w["written"]}
    cli = _child(root, *cmd["argv"])
    pwi = next(n for n in gui if n.endswith(".pwi"))
    assert gui[pwi] == cli[pwi] and gui[pwi].decode("utf-8") == r["preview"]


def test_esm_on_a_bilayer_is_offered_and_written_at_z_0(app):
    drv, base, root = app[0], app[1], app[2]
    U.reset(drv)
    f = code_pane(drv, "bilayer.cif", calc_type="SP")
    f, got = _iso(drv, f, "esm")
    assert not f["refusals"] and not got, (f["refusals"], got)
    sel = {"code": "qe", "calc_type": "SP", "dimensionality": 2}
    values = {"qe.assume_isolated": "esm"}
    st, _, cmd = U.req(base, "api/setup/code/command", {"selection": sel, "values": values, "path": "bilayer.cif"})
    assert st == 200 and "--qe-assume-isolated" in cmd["argv"], cmd
    st, w = _write(base, sel, values, "bilayer.cif")
    assert st == 200 and w["code"] == 0, w
    text = (root / w["input"]).read_text(encoding="utf-8")
    keys = _keys(text)
    assert keys["assume_isolated"] == "'esm'" and keys["esm_bc"] == "'bc1'"
    z = [float(line.split()[3]) for line in text.split("ATOMIC_POSITIONS crystal\n")[1].split("K_POINTS")[0]
         .splitlines() if line.strip()]
    assert min(z) < 0 < max(z) and abs((max(z) + min(z)) / 2) < 1e-6
    cli = _child(root, *cmd["argv"])
    assert cli[os.path.basename(w["input"])] == text.encode("utf-8")
    U.no_errors(drv)


# --- test 16: charged cells (grayed through the code's choice limits) -----------------------------------------------

def _iso_choices(root, path, values, dimensionality=None):
    sel = {"code": "qe", "calc_type": "SP"}
    if dimensionality is not None:
        sel["dimensionality"] = dimensionality
    st, f = api_form(root, sel, values=values, path=path)
    assert st == 200, f
    iso = next(x for x in f["fields"] if x["key"] == "qe.assume_isolated")
    return f, {c["value"]: (c["offered"], c["reason"] or "") for c in iso["choices"]}


def test_a_charged_molecule_keeps_every_isolated_treatment_but_esm(app):
    from mace.codes.qe import capabilities as caps
    f, got = _iso_choices(app[2], "NH4.cif", {"qe.tot_charge": 1})
    assert not f["refusals"], f["refusals"]
    assert got == {"none": (True, ""), "makov-payne": (True, ""), "martyna-tuckerman": (True, ""),
                   "esm": (False, caps.ESM_CENTERED), "2D": (True, "")}, got
    iso = next(x for x in f["fields"] if x["key"] == "qe.assume_isolated")
    assert "martyna-tuckerman" in ((iso["default"]["display"] or "") + (iso["default"]["line"] or "")).lower()


@pytest.mark.parametrize("path,charge,reason", [("MgO_vO.cif", 2, None), ("MgO_vO_c102.cif", 2, "LATTICE"),
                                                ("MgO_vO.cif", None, "NEUTRAL")], ids=["charged", "strained", "neutral"])
def test_makov_payne_on_the_vacancy_supercell_follows_the_cell(app, path, charge, reason):
    from mace.codes.qe import capabilities as caps
    text = {None: "", "LATTICE": caps.R34_LATTICE.format(got=caps.MP_UNEQUAL), "NEUTRAL": caps.R34_NEUTRAL}[reason]
    f, got = _iso_choices(app[2], path, {} if charge is None else {"qe.tot_charge": charge})
    assert got["makov-payne"] == (reason is None, text), got
    assert got["esm"] == (False, caps.ESM_CENTERED) and got["martyna-tuckerman"] == got["2D"] == (True, "")


def test_the_pane_takes_a_charged_molecule_and_refuses_a_charged_slab(app):
    from mace.codes.qe import capabilities as caps
    drv, base = app[0], app[1]
    U.reset(drv)
    code_pane(drv, "NH4.cif", calc_type="SP")
    f = changed(drv, "qe.tot_charge", "1")
    assert not f["refusals"], f["refusals"]
    assert _iso_options(drv) == {"esm": caps.ESM_CENTERED}
    assert drv.execute_script("const w = document.getElementById('su-code-why'); return w ? w.textContent : ''") == ""
    U.reset(drv)
    code_pane(drv, "hBN.cif", calc_type="SP")
    changed(drv, "qe.tot_charge", "1")
    why = H.wait(drv, "const w = document.getElementById('su-code-why'); return w && w.textContent || null", 60)
    assert why == caps.R8_2D, why
    U.no_errors(drv)


@pytest.mark.parametrize("path,sel,values", [
    ("NH4.cif", {"code": "qe", "calc_type": "SP", "dimensionality": 0}, {"qe.tot_charge": 1}),
    ("MgO_vO.cif", {"code": "qe", "calc_type": "SP"}, {"qe.tot_charge": 2, "qe.assume_isolated": "makov-payne"})],
    ids=["NH4", "MgO_vO"])
def test_preview_and_write_input_on_charged_cells_are_the_cli_s(app, path, sel, values):
    base, root = app[1], app[2]
    st, _, cmd = U.req(base, "api/setup/code/command", {"selection": sel, "values": values, "path": path})
    assert st == 200 and not cmd.get("error") and "--net-charge" in cmd["argv"], cmd
    st, r = _write(base, sel, values, path, preview=True)
    assert st == 200 and r["code"] == 0 and r["preview"], r
    assert "tot_charge = " in r["preview"]
    st, w = _write(base, sel, values, path)
    assert st == 200 and w["code"] == 0, w
    gui = {os.path.basename(p): (root / p).read_bytes() for p in w["written"]}
    cli = _child(root, *cmd["argv"])
    pwi = next(n for n in gui if n.endswith(".pwi"))
    assert gui[pwi] == cli[pwi] and gui[pwi].decode("utf-8") == r["preview"]
