"""UXR2-SF3c row 7 (round 224 item 1, the Setup half; C3-607, C3-745): GUI Setup starts at the detected kind.

With nothing answered, Setup's run on the suite's hBN, polyacetylene and EC CIFs starts at the kind ``mace convert``
detects (DIM1): the Dimensionality row of the form document holds that kind, its line names where it comes from,
"<kind> · detected from the structure", and the preview deck is a deck of that kind. A 3D crystal's row starts at
"3D (bulk) (detected)". Served ``mace gui``, its own API; no browser."""
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("ase")
pytest.importorskip("spglib", reason="the CRYSTAL deck writer checks symmetry with spglib")

SUITE = H.REPO_ROOT / "examples" / "suite"
CASES = [("3-slab-2d/hBN/structure/hBN.cif", "SLAB", "2D (slab)"),
         ("4-polymer-1d/polyacetylene/structure/polyacetylene.cif", "POLYMER", "1D (polymer)"),
         ("5-molecule-0d/EC/OPT/EC_opt.cif", "MOLECULE", "0D (molecule)"),
         ("2-dense-3d/diamond/OPT/diamond_opt.cif", "CRYSTAL", "3D (bulk)")]
DETECTED_LINE = " · detected from the structure"


_ROOTS = {}
served_root = _ROOTS.get


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sf3c_start")
    root = tmp / "served"
    for rel, _, _ in CASES:
        d = root / rel.split("/")[1]
        d.mkdir(parents=True)
        shutil.copyfile(SUITE / rel, d / rel.split("/")[-1])
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_TEST_HOOKS="1")
    _ROOTS[base] = root
    yield base
    proc.terminate()
    proc.wait(timeout=15)


def _start(base, rel):
    path = "/".join(rel.split("/")[1:2] + rel.split("/")[-1:])
    st, _, r = U.post(base, "api/setup/run", {"source": {"path": path}, "calc_type": "SP", "answers": {},
                                              "patches": {}, "preview": True, "host": "setup", "wait": 300},
                      timeout=400)
    assert st == 200, r
    return r


@pytest.mark.parametrize("rel,kind,shown", CASES, ids=[c[1] for c in CASES])
def test_setup_starts_at_the_detected_kind_and_says_so(served, rel, kind, shown):
    r = _start(served, rel)
    assert r.get("deck"), (r.get("refused") or r.get("error") or "")[:2000]
    # the preview deck is a deck of that kind (its geometry keyword in the deck's head)
    assert kind in [x.strip() for x in r["deck"].splitlines()[:4]], r["deck"][:300]
    f = next(x for x in r["optionform"]["fields"] if x["key"] == "dimensionality")
    # the row's line names where its kind comes from: the structure (the 3D crystal's too), never "Default ... · MACE"
    assert f["default"]["line"] == f"{shown}: {kind}{DETECTED_LINE}", f["default"]
    # the detected entry is marked as mace convert's defaults screen and the other codes' lists mark it, the others not
    labels = {c["value"]: c["label"] for c in f["choices"]}
    assert labels[kind] == f"{shown} (detected): {kind}", f["choices"]
    assert [v for v, lab in labels.items() if "(detected)" in lab] == [kind], f["choices"]


#: the hBN monolayer with the vacuum just over and just under the 5 Å rule (core.dimensionality.DIM_VACUUM_A)
NEAR_RULE = [(0.2, "SLAB", "2D (slab)"), (-0.2, "CRYSTAL", "3D (bulk)")]


@pytest.mark.parametrize("off,kind,shown", NEAR_RULE, ids=["over", "under"])
def test_near_the_vacuum_rule_the_line_is_the_kind_save_s_command_writes(served, off, kind, shown):
    """Round 267 ruling 1d: the kind the form shows at the start is the kind the command Save prints writes. Setup
    detects with the CLI's own rule (``cli.detected_pbc``), not Settings' vacuum, so the two agree also where a cell
    is a hair over or under the rule."""
    import ase.io
    from ase.data import covalent_radii
    from mace.codes.cli import detected_pbc
    from mace.core.dimensionality import DIM_VACUUM_A
    atoms = ase.io.read(SUITE / CASES[0][0])
    cell = atoms.cell[:].copy()
    cell[2][2] = DIM_VACUUM_A + off + sum(float(covalent_radii[z]) for z in atoms.numbers)
    atoms.set_cell(cell, scale_atoms=False)
    assert sum(detected_pbc(atoms)) == (2 if kind == "SLAB" else 3)
    name = f"near_{kind.lower()}"
    root = served_root(served)
    (root / name).mkdir(exist_ok=True)
    ase.io.write(root / name / f"{name}.cif", atoms, format="cif")
    st, _, r = U.post(served, "api/setup/run", {"source": {"path": f"{name}/{name}.cif"}, "calc_type": "SP",
                                                "answers": {}, "patches": {}, "preview": True, "host": "setup",
                                                "wait": 300}, timeout=400)
    assert st == 200 and r.get("deck"), r
    f = next(x for x in r["optionform"]["fields"] if x["key"] == "dimensionality")
    assert f["default"]["line"] == f"{shown}: {kind}{DETECTED_LINE}", f["default"]
    st, _, s = U.post(served, "api/setup/save", {"source": {"path": f"{name}/{name}.cif"}, "calc_type": "SP",
                                                 "json_text": r["json_text"], "layout": "own", "overwrite": True})
    assert st == 200, s
    # the command Save prints, run as the user runs it from the served folder
    import os
    import subprocess
    import sys
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
    env.update(MACE_NO_BANNER="1")
    p = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", *s["argv"]], cwd=str(root),
                       env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, (s["command"], p.stdout + p.stderr)
    decks = sorted((root / "setup" / name).glob("*.d12"))
    assert len(decks) == 1, (s, decks)
    assert kind in [x.strip() for x in decks[0].read_text().splitlines()[:4]], decks[0].read_text()[:300]
    assert decks[0].read_text() == r["deck"]


def test_no_sleep_and_no_color_literal():
    """The guard set's GUI rules for this package's files: no fixed sleep in its tests; colors only from
    css/tokens.css in the follow-up pane's file."""
    import re
    for me in ("test_uxr2_SF3c_detected_start_api.py", "test_uxr2_SF3c_detected_start_e2e.py",
               "test_uxr2_SF3c_next_form_api.py", "test_uxr2_SF3c_next_form_e2e.py", "test_uxr2_SF3c_code_row_e2e.py"):
        assert "time." + "sleep" not in (H.REPO_ROOT / "tests" / "gui" / me).read_text(), me
    js = (H.REPO_ROOT / "mace" / "gui" / "static" / "js" / "setup" / "code_switch.js").read_text()
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(", js)
