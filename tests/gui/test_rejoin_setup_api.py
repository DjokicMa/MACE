"""GUI Setup's rows of the rejoin setting and of the cross-code dispersion choice, the server side (FIX-P456g:
F456-68 route (6), R456-E-4 = F456-159; decision 58).

QE/LAMMPS Setup: a CIF with a non-periodic axis gets the rows "Atoms across a cell boundary" (touching | nearest |
off) and "Contact margin" (Å) in its Structure section, posted back by ``rejoin`` / ``rejoin_margin`` and written as
``mace convert``'s ``--rejoin`` / ``--rejoin-margin`` when not MACE's own default; the default line names where the
default comes from (Settings › Calculation defaults' value the page sends, the folder file, MACE). CRYSTAL Setup: the
same two rows for a MOLECULE or POLYMER deck, written into the settings file as the CLI's keys ``rejoin`` and
``rejoin_margin`` (no question sets them). A cross-code follow-up whose hand-off drops a dispersion gets a Dispersion
row (drop | refuse): refuse gives ``mace convert``'s own refusal.

Expected inputs: the M_P3 ``tests/data/whole/base/water_neg.pwi`` is what ``off`` writes for ``water_neg.cif`` (the
file's own positions; ``tests/test_rejoin_routes.py`` gives the hand values); the CLI's own output for every other
comparison, never retyped."""
import json
import lzma
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import guiharness as H
from test_code_setup_api import St, Handler, form

REPO = H.REPO_ROOT
WHOLE = REPO / "tests" / "data" / "whole"
WATER = WHOLE / "water_neg.cif"
DIAMOND = REPO / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
SOD = REPO / "examples" / "suite" / "1-porous" / "SOD" / "SP" / "SOD_sp.out.xz"
QE_SP = {"code": "qe", "calc_type": "SP"}


def _ase():
    pytest.importorskip("ase", reason="GUI Setup reads CIF files with ASE")


@pytest.fixture
def folder(tmp_path, monkeypatch):
    for key in ("MACE_REJOIN", "MACE_REJOIN_MARGIN", "MACE_FOLDER_SETTINGS"):
        monkeypatch.delenv(key, raising=False)
    root = tmp_path / "proj"
    root.mkdir()
    for src in (WATER, DIAMOND):
        shutil.copyfile(src, root / src.name)
    return root


def _command(root, values=None, path="water_neg.cif", **body):
    from mace.gui import code_setup
    h = Handler(St(root))
    code_setup.command_route(h, {"selection": QE_SP, "values": values or {}, "path": path, **body})
    return h.out


def _child(root, argv):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_REJOIN", "MACE_REJOIN_MARGIN")}
    env["MACE_NO_BANNER"] = "1"
    return subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", *argv], cwd=str(root), env=env,
                          capture_output=True, text=True, timeout=300)


def _rows(f):
    return {x["key"]: x for x in f["fields"] if x["key"] in ("rejoin", "rejoin_margin", "dispersion_drop")}


def test_a_molecule_s_form_has_the_rejoin_rows_and_a_crystal_s_has_none(folder):
    _ase()
    status, f = form(folder, QE_SP, path="water_neg.cif")
    assert status == 200, f
    rows = _rows(f)
    assert rows["rejoin"]["default"]["line"] == "Default 1 - touching · MACE"
    assert [c["value"] for c in rows["rejoin"]["choices"]] == ["touching", "nearest", "off"]
    assert rows["rejoin_margin"]["default"]["line"] == "Default 2.5 Å · MACE" and rows["rejoin_margin"]["advanced"]
    order = f["layout"]["order"]
    assert order.index("rejoin") < order.index("rejoin_margin")
    assert f["layout"]["key_section"]["rejoin"] == f["layout"]["key_section"]["qe.vacuum"]
    status, f = form(folder, QE_SP, path="diamond_opt.cif")
    assert status == 200 and not _rows(f), _rows(f)


def test_the_row_s_value_is_the_command_s_flag_and_the_cli_writes_it(folder):
    _ase()
    status, cmd = _command(folder, {"rejoin": "off"})
    assert status == 200 and cmd["argv"][-2:] == ["--rejoin", "off"], cmd
    p = _child(folder, cmd["argv"])
    assert p.returncode == 0, p.stdout + p.stderr
    (pwi,) = folder.glob("*.pwi")
    assert pwi.read_bytes() == (WHOLE / "base" / "water_neg.pwi").read_bytes()
    status, cmd = _command(folder)
    assert status == 200 and "--rejoin" not in cmd["argv"], cmd


def test_settings_and_the_folder_file_are_the_row_s_default_and_named(folder):
    _ase()
    from mace.gui import server
    h = Handler(St(folder))
    server._setup_form_route(h, {"selection": QE_SP, "values": {}, "path": "water_neg.cif", "rejoin": "nearest"})
    rows = _rows(h.out[1])
    assert rows["rejoin"]["default"]["line"] == ("Default 2 - nearest · from your settings (Settings › Calculation "
                                                 "defaults)")
    status, cmd = _command(folder, rejoin="nearest")
    assert cmd["argv"][-2:] == ["--rejoin", "nearest"], cmd
    (folder / "mace-folder.toml").write_text('[setup]\nrejoin = "off"\n')
    status, f = form(folder, QE_SP, path="water_neg.cif")
    line = _rows(f)["rejoin"]["default"]["line"]
    assert line == "Default 3 - off · from the folder (setup.rejoin in %s)" % (folder / "mace-folder.toml"), line
    status, cmd = _command(folder)
    assert cmd["argv"][-2:] == ["--rejoin", "off"], cmd


def test_a_bad_folder_value_is_the_cli_s_refusal(folder):
    _ase()
    (folder / "mace-folder.toml").write_text('[setup]\nrejoin = "sometimes"\n')
    status, out = _command(folder)
    work = folder / "cli"
    work.mkdir()
    shutil.copyfile(WATER, work / WATER.name)
    shutil.copyfile(folder / "mace-folder.toml", work / "mace-folder.toml")
    p = _child(work, ["convert", "--code", "qe", "--batch", WATER.name, "--calc-type", "SP"])
    assert p.returncode == 2, p.stdout + p.stderr
    want = p.stderr.strip().splitlines()[-1]
    assert status == 400 and out["error"] == want.replace(str(work), str(folder)), (out, want)
    assert "setup.rejoin in %s must be touching, nearest or off, got 'sometimes'" % (folder / "mace-folder.toml") \
        == out["error"]


# ---------------------------------------------------------------- R456-E-4: the Dispersion row
def _sod(root):
    (root / "SOD_sp.out").write_bytes(lzma.decompress(SOD.read_bytes()))
    shutil.copyfile(SOD.parent / "SOD_sp.d12", root / "SOD_sp.d12")


def test_the_dispersion_row_and_refuse_is_mace_convert_s_refusal(folder):
    _ase()                                         # the QE writer types its masses with ASE
    _sod(folder)
    status, f = form(folder, QE_SP, path="SOD_sp.out")
    assert status == 200, f
    row = _rows(f)["dispersion_drop"]
    assert row["default"]["line"] == "Default 1 - drop · MACE" and row["cli_flag"] == "--handoff-dispersion-drop"
    assert [c["value"] for c in row["choices"]] == ["drop", "refuse"]
    assert "dispersion_drop" in f["layout"]["order"]
    status, cmd = _command(folder, path="SOD_sp.out")
    assert status == 200 and "--handoff-dispersion-drop" not in cmd["argv"], cmd
    p = _child(folder, ["convert", "--code", "qe", "--calc-type", "SP", "--batch", "SOD_sp.out",
                        "--handoff-dispersion-drop", "refuse"])
    assert p.returncode == 2, p.stdout + p.stderr
    status, out = _command(folder, {"dispersion_drop": "refuse"}, path="SOD_sp.out")
    assert status == 400 and out["error"] == p.stderr.strip().splitlines()[-1], out
    status, f = form(folder, QE_SP, {"dispersion_drop": "refuse"}, path="SOD_sp.out")
    assert "dispersion_drop" in _rows(f), "the row stays while refuse is set, so it can be set back"


def test_guard_a_hand_off_that_drops_nothing_has_no_dispersion_row(folder, tmp_path):
    """The golden diamond relax run into QE SP (QE to QE: no hand-off between codes)."""
    from test_codes_qe_read import stage
    golden = REPO / "tests" / "data" / "qe" / "golden_inputs" / "diamond_relax" / "job.mace.json"
    stage("F04_diamond_relax", folder)
    shutil.copyfile(golden, folder / "F04_diamond_relax" / "F04_diamond_relax.mace.json")
    status, f = form(folder, QE_SP, path="F04_diamond_relax/F04_diamond_relax.pwo")
    assert status == 200 and not _rows(f), _rows(f)


# ---------------------------------------------------------------- CRYSTAL Setup
def _crystal(work, src, patches=None, defaults=None, answers=None):
    from mace.gui import setup as S
    store = {}
    get, put = (lambda k: store.get(json.dumps(k, default=str)),
                lambda k, v, n: store.__setitem__(json.dumps(k, default=str), v))
    body = {"answers": answers or {}, "patches": patches or {}, "preview": True, "json_text": None}
    if defaults is not None:
        body["defaults"] = defaults
    return S.run_setup(S.Request(body), "cif2d12", "SP", work, src, src.name, S.source_key("cif2d12", src), get, put,
                       None, schema_info=S.schema())


def _molecule(work, src):
    dim = next(x for x in _crystal(work, src)["form"] if x["id"] == "dimensionality")
    return {"dimensionality": next(o["head"] for o in dim["options"] if o["head"] == "MOLECULE")}


def test_crystal_setup_s_rows_write_the_cli_s_keys(folder, tmp_path):
    _ase()
    pytest.importorskip("spglib", reason="the CRYSTAL deck writer checks symmetry with spglib")
    src = folder / WATER.name
    mol = _molecule(tmp_path / "w0", src)
    assert not [x for x in _crystal(tmp_path / "w1", src, answers={"dimensionality": "CRYSTAL"})["form"]
                if x["id"] == "rejoin"], "a CRYSTAL deck: no row"
    r0 = _crystal(tmp_path / "w2", src, answers=mol)
    row = next(x for x in r0["form"] if x["id"] == "rejoin")
    assert (row["kind"], row["default"], row["source"], row["how"]) == ("menu", "touching", "MACE", "patch")
    assert [o["head"] for o in row["options"]] == ["touching", "nearest", "off"]
    ids = [x["id"] for x in r0["form"]]
    at = ids.index("dimensionality")         # the head of Structure, as QE's and LAMMPS's Setup put them
    assert ids[at + 1:at + 3] == ["rejoin", "rejoin_margin"], ids[at:at + 4]
    r1 = _crystal(tmp_path / "w3", src, patches={"rejoin": "off"}, answers=mol)
    assert json.loads(r1["json_text"])["rejoin"] == "off"
    r2 = _crystal(tmp_path / "w4", src, answers=mol, defaults={"functional": "", "basis_set": "", "rejoin": "off"})
    assert r1["decks"][0]["text"] == r2["decks"][0]["text"] != r0["decks"][0]["text"]
    assert next(x for x in r2["form"] if x["id"] == "rejoin")["default"] == "off"
    # the CLI with the settings file the page wrote, without the key, and --rejoin off: the same deck
    opts = json.loads(r1["json_text"])
    del opts["rejoin"]
    cli = tmp_path / "cli"
    cli.mkdir()
    shutil.copyfile(src, cli / src.name)
    (tmp_path / "opts.json").write_text(json.dumps(opts))
    p = _child(cli, ["convert", "--batch", "--options_file", str(tmp_path / "opts.json"), "--cif_dir", ".",
                     "--rejoin", "off"])
    assert p.returncode == 0, p.stdout + p.stderr
    (deck,) = cli.glob("*.d12")
    assert deck.read_text() == r1["decks"][0]["text"]


def test_guard_crystal_setup_s_default_deck_and_settings_file_are_unchanged_without_a_row(folder, tmp_path):
    """No row set, no Settings value: the settings file has neither key (the deck is the CLI's default)."""
    _ase()
    pytest.importorskip("spglib", reason="the CRYSTAL deck writer checks symmetry with spglib")
    src = folder / WATER.name
    mol = _molecule(tmp_path / "w0", src)
    r = _crystal(tmp_path / "w1", src, answers=mol, defaults={"functional": "", "basis_set": ""})
    opts = json.loads(r["json_text"])
    assert "rejoin" not in opts and "rejoin_margin" not in opts, sorted(opts)


# ---------------------------------------------------------------- CRYSTAL Setup through the real mace gui
# A MOLECULE or POLYMER deck is set up from the GUI's own oriented copy of the structure (server._setup_low_dim, a
# rigid motion: the deck's coordinates are not the CLI's, every distance is), so the pane's deck and the CLI's deck
# are compared by their atoms' distances: sorted, the chain's along its axis by the nearest image.
CHAIN = WHOLE / "chain_wrapped.cif"
EC = REPO / "examples" / "suite" / "5-molecule-0d" / "EC" / "OPT" / "EC_opt.cif"
PA = REPO / "examples" / "suite" / "4-polymer-1d" / "polyacetylene" / "structure" / "polyacetylene.cif"
PAIR = WHOLE / "pair_far.cif"


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    import submit_util as SU
    tmp = tmp_path_factory.mktemp("rejoin_srv")
    s = SU.Served(tmp, MACE_SITE_CONFIG="none")
    for src in (WATER, CHAIN, EC, PA, PAIR):
        shutil.copyfile(src, s.root / src.name)
    try:
        yield s
    finally:
        s.stop()


def _pane(srv, name, dim, patches=None, defaults=None):
    """``setup/run`` as the pane asks it (the file's document, cif2d12 SP, the dimensionality and every-atom
    symmetry answered, preview): the result."""
    body = {"source": {"path": name}, "calc_type": "SP", "answers": {"dimensionality": dim}, "patches": patches or {},
            "preview": True, "wait": 120, "host": "setup",
            "defaults": defaults or {"functional": "", "basis_set": ""}}
    st, res = srv.task_result(srv.req("api/setup/run", body), timeout=300)
    assert st == 200, res
    sym = next((f for f in res["form"] if f["id"] == "low_dim_symmetry"), None)
    if sym is not None:
        body["answers"]["low_dim_symmetry"] = next(o["head"] for o in sym["options"] if "NONE" in o["head"].upper())
        st, res = srv.task_result(srv.req("api/setup/run", body), timeout=300)
        assert st == 200, res
    assert res.get("deck"), res.get("log", "")[-2000:]
    return res


def _atoms(deck):
    """(period of a POLYMER's axis or None, [(Z, (x, y, z))]) of a MOLECULE or POLYMER deck's geometry block (a
    POLYMER's x as a fraction of its a)."""
    lines = deck.splitlines()
    k = next(i for i, l in enumerate(lines) if l.strip() in ("MOLECULE", "POLYMER"))
    poly = lines[k].strip() == "POLYMER"
    i = k + 2
    period = float(lines[i].split()[0]) if poly else None
    i += 1 if poly else 0
    n = int(lines[i].split()[0])
    out = []
    for l in lines[i + 1:i + 1 + n]:
        t = l.split()
        x, y, z = (float(v) for v in t[1:4])
        out.append((int(t[0]) % 100, ((x * period) if poly else x, y, z)))
    return period, out


def _distances(deck):
    import numpy as np
    period, atoms = _atoms(deck)
    p = np.array([a[1] for a in atoms])
    x = p[:, None] - p[None]
    if period is None:
        d = np.linalg.norm(x, axis=-1)
    else:
        d = np.min(np.stack([np.linalg.norm(x + np.array([s * period, 0, 0]), axis=-1) for s in (-1, 0, 1)]), axis=0)
    return sorted(round(float(v), 4) for v in d.ravel()), sorted(a[0] for a in atoms)


def _cli_deck(tmp_path, cif, json_text, name):
    work = tmp_path / name
    work.mkdir()
    shutil.copyfile(cif, work / cif.name)
    (tmp_path / (name + ".json")).write_text(json_text)
    p = _child(work, ["convert", "--batch", "--options_file", str(tmp_path / (name + ".json")), "--cif_dir", "."])
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    (deck,) = work.glob("*.d12")
    return deck.read_text()


@pytest.mark.parametrize("cif, dim", [(WATER, "MOLECULE"), (CHAIN, "POLYMER")], ids=["molecule", "polymer"])
@pytest.mark.parametrize("mode", ["off", "nearest", "touching"])
def test_the_pane_s_low_dim_deck_follows_the_setting_as_the_cli_does(served, tmp_path, cif, dim, mode):
    _ase()
    pytest.importorskip("spglib", reason="the CRYSTAL deck writer checks symmetry with spglib")
    res = _pane(served, cif.name, dim, patches={"rejoin": mode})
    assert '"rejoin": "%s"' % mode in res["json_text"]
    cli = _cli_deck(tmp_path, cif, res["json_text"], "cli")
    assert _distances(res["deck"]) == _distances(cli)
    via = _pane(served, cif.name, dim, defaults={"functional": "", "basis_set": "", "rejoin": mode,
                                                 "rejoin_margin": ""})
    assert _distances(via["deck"]) == _distances(cli), "Settings' value gives the row's deck"


# the decks 85a721519 (this package's base) wrote in the pane for these with nothing set, sha256 recorded at that
# commit through this test's route (the GUI's 1.1.6 widest-gap unwrap; the CLI's touching rule gives the same atoms for
# these, as for 69 of the 70 MOLECULE and POLYMER CIFs of examples/ and tests/data: question 20)
PANE_BASE = {"EC_opt.cif": "83ac4d1c30615cf5a9156598397fbf357d63ef41bbfcda453faa9ae0a86bcc07",
             "polyacetylene.cif": "e6d02058de9c28fc2cce09995aceb3f09be672f3e41c4c0ba28a1caa7762ff85"}


@pytest.mark.parametrize("cif, dim", [(EC, "MOLECULE"), (PA, "POLYMER")], ids=["EC", "polyacetylene"])
def test_guard_with_nothing_set_the_pane_s_deck_is_the_base_s(served, cif, dim):
    import hashlib
    _ase()
    pytest.importorskip("spglib", reason="the CRYSTAL deck writer checks symmetry with spglib")
    res = _pane(served, cif.name, dim)          # the base's page: Settings' functional and basis set only
    assert hashlib.sha256(res["deck"].encode()).hexdigest() == PANE_BASE[cif.name], res["deck"][:400]


@pytest.mark.parametrize("cif, dim", [(EC, "MOLECULE"), (PA, "POLYMER")], ids=["EC", "polyacetylene"])
def test_blank_rejoin_settings_give_the_base_s_deck(served, cif, dim):
    """This page sends Settings' rejoin value with the defaults, blank when none is set: the base's deck."""
    import hashlib
    _ase()
    pytest.importorskip("spglib", reason="the CRYSTAL deck writer checks symmetry with spglib")
    blank = _pane(served, cif.name, dim, defaults={"functional": "", "basis_set": "", "rejoin": "", "rejoin_margin": ""})
    assert hashlib.sha256(blank["deck"].encode()).hexdigest() == PANE_BASE[cif.name]
    assert "rejoin" not in json.loads(blank["json_text"])


def _apart(deck):
    """The shortest distance in Å between an atom of the first N2 of ``pair_far`` and one of the second (the deck's
    atoms in the CIF's order: N1, N2 the first molecule, N3, N4 the second)."""
    import numpy as np
    p = np.array([a[1] for a in _atoms(deck)[1]])
    return round(float(min(np.linalg.norm(p[i] - p[j]) for i in (0, 1) for j in (2, 3))), 3)


def test_with_nothing_set_the_pane_joins_only_what_touches_as_the_cli_does(served, tmp_path):
    """Question 20 (Marcus, round 206: "20a"): GUI Setup's default is the CLI's touching rule. pair_far's two N2 are
    20 Å apart inside the 30 Å cell ((0.7667 - 0.1) x 30, the CIF's own fractions) and 10 Å apart across the c face;
    nothing touches, so the pane writes them 20 Å apart, as ``mace convert`` does (M_P3's recorded deck
    ``tests/data/whole/base/pair_far_MOLECULE.d12``, the file's own positions); ``rejoin`` = ``nearest`` gives 1.1.6
    Setup's widest-gap deck (10 Å: 7010cdb44's recorded ``pair_far_nearest_MOLECULE.d12``)."""
    _ase()
    pytest.importorskip("spglib", reason="the CRYSTAL deck writer checks symmetry with spglib")
    res = _pane(served, PAIR.name, "MOLECULE")
    base = (WHOLE / "base" / "pair_far_MOLECULE.d12").read_text()
    assert _apart(res["deck"]) == _apart(base) == 20.0
    assert _distances(res["deck"]) == _distances(base)
    assert _distances(res["deck"]) == _distances(_cli_deck(tmp_path, PAIR, res["json_text"], "cli"))
    assert "rejoin" not in json.loads(res["json_text"])           # nothing set: the settings file names neither key
    near = _pane(served, PAIR.name, "MOLECULE", patches={"rejoin": "nearest"})
    old = (WHOLE / "base" / "pair_far_nearest_MOLECULE.d12").read_text()
    assert _apart(near["deck"]) == _apart(old) == 10.0
    assert _distances(near["deck"]) == _distances(old)
