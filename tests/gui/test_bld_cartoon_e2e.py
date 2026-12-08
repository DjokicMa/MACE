"""The protein cartoon (viewport/cartoon.js, Inspector › Biomolecule › Cartoon and Chains, the Style Cartoon (proteins)):
ribbons, strand arrows and coil tubes from 3Dmol's cartoon style on a protein's backbone, colored by secondary
structure, position, B-factor or the user's chain colors, with ligands, waters and the selected residues as ball and
stick; a crystal draws as before. Runs in Firefox, or in Chromium with MACE_GUI_BROWSER=chromium.

Sources of the expected values (VERIFY_RULES V2):
- the fixtures' own rows, read here with regular expressions: PDB entry 1P9I (tests/data/builder_fetch/rcsb/1P9I.cif,
  wwPDB, CC0 1.0): its residues (model 1, first alternate locations), its waters (``HOH``), the atoms of A:LEU:8; one
  author helix ``HELX_P1`` (GLN 3 to GLY 30); crambin (AlphaFold DB AF-P01542-F1 v6, CC-BY-4.0): 46 residues;
- a two-chain protein is written here: 1P9I's atoms twice, 30 Å apart, chains A and B;
- a protein without B-factors is written here: 1P9I's named atoms as an extended XYZ with its names (Save As's form);
- geometry is counted from 3Dmol's model API (the cartoon model's atoms: N, CA, C and O of each residue, 3Dmol's
  cartoon atoms), never from pixels; colors are never asserted as values: one color per state, two states differ;
- the settings and their defaults: mace/gui/static/js/settings.js DEFAULTS (typed here).
"""
import json
import re
import shutil

import pytest

import guiharness as H

pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

pytestmark = pytest.mark.gui

STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
CIF = H.REPO_ROOT / "tests" / "data" / "builder_fetch" / "rcsb" / "1P9I.cif"
CRAMBIN = H.REPO_ROOT / "tests" / "data" / "builder_fetch" / "afdb" / "AF-P01542-F1-model_v6.cif"
NEEDS_NAMES = "Needs chain and residue names (a PDB or mmCIF file)"
NEEDS_B = "Needs B-factors (a PDB or mmCIF file)"
LOOK = {"cartoon.shape": "ribbon", "cartoon.width": 1.3, "cartoon.coilRadius": 0.3, "cartoon.arrows": True,
        "cartoon.opacity": 1, "cartoon.quality": "medium"}
MINE = {"cartoon.shape": "tube", "cartoon.width": 2.0, "cartoon.coilRadius": 0.5, "cartoon.arrows": False,
        "cartoon.opacity": 0.6, "cartoon.quality": "high"}
SHIFT = 30.0


def rows(path=CIF):
    text = path.read_text()
    m = re.search(r"loop_\s*\n((?:_atom_site\.\S+\s*\n)+)((?:(?:ATOM|HETATM)[^\n]*\n)+)", text)
    tags = [t.split(".", 1)[1] for t in m.group(1).split()]
    out, seen = [], set()
    for r in (dict(zip(tags, line.split())) for line in m.group(2).splitlines()):
        key = (r["auth_asym_id"], r["label_comp_id"], r["auth_seq_id"], r["label_atom_id"])
        if r["pdbx_PDB_model_num"] != "1" or key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


ROWS = rows()
WATERS = sum(r["label_comp_id"] == "HOH" for r in ROWS)
RESIDUES = len({(r["auth_asym_id"], r["auth_seq_id"]) for r in ROWS if r["label_comp_id"] != "HOH"})
LEU8 = sum(1 for r in ROWS if (r["auth_asym_id"], r["label_comp_id"], r["auth_seq_id"]) == ("A", "LEU", "8"))
CRAMBIN_RESIDUES = len({r["auth_seq_id"] for r in rows(CRAMBIN)})
HELIX = (int(re.search(r"_struct_conf\.beg_auth_seq_id\s+(\d+)", CIF.read_text()).group(1)),
         int(re.search(r"_struct_conf\.end_auth_seq_id\s+(\d+)", CIF.read_text()).group(1)))


def two_chains(path):
    tags = ["group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id",
            "auth_asym_id", "auth_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z", "B_iso_or_equiv",
            "pdbx_PDB_model_num"]
    lines, n = ["data_TWO", "loop_", *(f"_atom_site.{t}" for t in tags)], 0
    for c, chain in enumerate("AB"):
        for r in ROWS:
            n += 1
            lines.append(" ".join([r["group_PDB"], str(n), r["type_symbol"], r["label_atom_id"], ".", r["label_comp_id"],
                                   chain, chain, r["auth_seq_id"], "?", f"{float(r['Cartn_x']) + c * SHIFT:.3f}",
                                   r["Cartn_y"], r["Cartn_z"], r["B_iso_or_equiv"], "1"]))
    path.write_text("\n".join(lines) + "\n#\n")


def named_xyz(path):
    """1P9I's named atoms as an extended XYZ with labels and groups (no B-factors)."""
    import numpy as np
    from ase import Atoms
    from mace.builder import bio
    s = bio.read_residues(CIF, waters=True)
    a = Atoms(numbers=list(s.numbers), positions=np.asarray(s.positions, float).reshape(-1, 3))
    a.new_array("labels", np.array(list(s.labels), dtype=object))
    a.new_array("groups", np.array(list(s.groups), dtype=object))
    bio.pack_names(a).write(str(path), format="extxyz")


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cartoon")
    root = H.examples_copy(tmp)
    (root / "bio").mkdir()
    shutil.copyfile(CIF, root / "bio" / "1P9I.cif")
    shutil.copyfile(CRAMBIN, root / "bio" / "crambin.cif")
    two_chains(root / "bio" / "two.cif")
    named_xyz(root / "bio" / "named.extxyz")
    xdg = tmp / "xdg"
    proc, base, _ = H.start_server(root, xdg)
    drv = H.browser(width=1400, height=900)
    try:
        H.load(drv, base)
        yield drv, root, xdg, base
    finally:
        drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


@pytest.fixture
def fresh(app):
    app[0].execute_script("window.__mace.closeAll(); document.querySelectorAll('dialog[open]').forEach((d) => d.close());")
    return app


LOADED = "return performance.getEntriesByType('resource').some((e) => e.name.includes(arguments[0]))"


def open_doc(drv, path):
    got = drv.execute_async_script(
        "const done = arguments[1]; window.__mace.open(arguments[0]).then((d) => done(d && d.kind), (e) => done('error: ' + e.message))", path)
    assert got == "structure", (got, drv.execute_script("return [...document.querySelectorAll('#toasts > *')].map((t) => t.textContent)"))
    drv.execute_script("const m = window.__mace.display, a = window.__mace.activeDoc(); ['range', 'render', 'style', 'cartoon'].forEach((g) => m.reset(a, g));")
    H.wait(drv, "return !!document.querySelector('#inspector .insp-section[data-key=render] #dp-stylePreset')", 20)


def style_options(drv):
    return {v: (dis, t) for v, dis, t in drv.execute_script(
        "return [...document.getElementById('dp-stylePreset').options].map((o) => [o.value, o.disabled, o.title])")}


def choose_style(drv, value):
    drv.execute_script("const s = document.getElementById('dp-stylePreset'); s.value = arguments[0];"
                       "s.dispatchEvent(new Event('change', {bubbles: true}));", value)


def cartoon_atoms(drv):
    """The cartoon model's atoms: [resi, chain, atom, ss, color, group of its structure atom, style] or None."""
    return drv.execute_script("""const M = window.MACE, c = M.cartoonModel ? M.cartoonModel() : null, r = M.docResidues();
        if (!c || !r) return null;
        return c.selectedAtoms({}).map((a) => [a.resi, a.chain, a.atom, a.ss, String(a.style.cartoon.colorfunc(a)),
          r.groups[r.of[a.properties.base]], {style: a.style.cartoon.style, ribbon: !!a.style.cartoon.ribbon,
          opacity: a.style.cartoon.opacity, arrows: a.style.cartoon.arrows}]);""")


def note(drv):
    return drv.execute_script("const n = document.querySelector('#inspector .bio-cartoon-note'); return n && n.textContent")


def wait_cartoon(drv, n_atoms, timeout=30, when=lambda atoms: True):
    got = H._poll(lambda: (lambda a: a if a is not None and len(a) == n_atoms and when(a) else None)(cartoon_atoms(drv)), timeout)
    assert got, (n_atoms, note(drv))
    return got


def drawn(drv):
    return drv.execute_script("return window.__mace.viewState().displayedAtoms")


def panel(drv):
    H.wait(drv, "return !!document.querySelector('#inspector .insp-section[data-key=bio] .bio .bio-cartoon')", 20)
    drv.execute_script("const s = document.querySelector('#inspector .insp-section[data-key=bio]');"
                       "if (s.classList.contains('collapsed')) s.querySelector('.insp-head').click();")
    return drv.find_element("css selector", "#inspector .insp-section[data-key=bio]")


def click(drv, el):
    drv.execute_script("arguments[0].scrollIntoView({block: 'center'}); arguments[0].click();", el)


def set_color(drv, how):
    sec = panel(drv)
    click(drv, sec.find_element("css selector", f'[data-color="{how}"]'))
    H.wait(drv, "return window.__mace.display.of(window.__mace.activeDoc()).atomColor === arguments[0]", 10, how)


def by_state(atoms):
    out = {}
    for _, _, _, ss, color, _, _ in atoms:
        out.setdefault(ss, set()).add(color)
    return out


# ---------------------------------------------------------------- boot and budget
def test_the_modules_within_budget():
    import gzip
    size = lambda p: len(gzip.compress((STATIC / p).read_bytes(), 9))  # noqa: E731
    assert size("js/lazy/builder_bio.js") <= 20 * 1024
    assert size("js/viewport/cartoon.js") <= 20 * 1024


def test_the_fixture_facts():
    assert WATERS > 0 and LEU8 > 0 and RESIDUES == 29 and CRAMBIN_RESIDUES == 46 and HELIX == (3, 30)


@pytest.mark.guismoke
def test_nothing_of_the_cartoon_loads_for_a_crystal(fresh):
    drv = fresh[0]
    assert not drv.execute_script(LOADED, "/viewport/cartoon.js")
    open_doc(drv, "structures/diamond.cif")
    got = style_options(drv)
    assert got["cartoon"] == (True, NEEDS_NAMES), got
    n = drawn(drv)
    choose_style(drv, "vesta")
    H.wait(drv, "return window.__mace.display.of(window.__mace.activeDoc()).stylePreset === 'vesta'", 10)
    assert drawn(drv) == n
    assert not drv.execute_script(LOADED, "/viewport/cartoon.js")
    assert not drv.execute_script(LOADED, "/lazy/builder_bio.js")
    assert not H.errors(drv)


# ---------------------------------------------------------------- the cartoon
@pytest.mark.guismoke
def test_the_cartoon_draws_the_backbone_and_leaves_the_waters_to_their_switch(fresh):
    drv = fresh[0]
    open_doc(drv, "bio/1P9I.cif")
    got = style_options(drv)
    assert got["cartoon"][0] is False, got
    t0 = H.now_ms(drv)
    choose_style(drv, "cartoon")
    atoms = wait_cartoon(drv, 4 * RESIDUES)
    assert {a[2] for a in atoms} == {"N", "CA", "C", "O"}
    H.wait(drv, "return window.__mace.viewState().displayedAtoms === arguments[0]", 20, WATERS)
    # the helix of the file's record (GLN 3 to GLY 30, within two residues at each end), no strand
    helix = sorted({int(g.split(":")[2]) for _, _, _, ss, _, g, _ in atoms if ss == "h"})
    assert helix and abs(helix[0] - HELIX[0]) <= 2 and abs(helix[-1] - HELIX[1]) <= 2, helix
    assert "s" not in {a[3] for a in atoms}
    # the assignment ran through the Builder route once, silently: no task, no toast
    assert len(H.requests_since(drv, t0, "builder/run/bio.secondary")) == 1
    assert not [t for t in drv.execute_script("return window.__mace.tasks()") if "bio.secondary" in json.dumps(t)]
    assert not drv.execute_script("return document.querySelectorAll('#toasts > *').length")
    sec = panel(drv)
    click(drv, sec.find_element("css selector", '[data-show="water"]'))
    H.wait(drv, "return window.__mace.viewState().displayedAtoms === 0", 20)
    click(drv, sec.find_element("css selector", '[data-show="water"]'))
    H.wait(drv, "return window.__mace.viewState().displayedAtoms === arguments[0]", 20, WATERS)
    assert not H.errors(drv)


def test_a_selected_residue_is_drawn_as_ball_and_stick_inside_the_cartoon(fresh):
    drv = fresh[0]
    open_doc(drv, "bio/1P9I.cif")
    choose_style(drv, "cartoon")
    wait_cartoon(drv, 4 * RESIDUES)
    sec = panel(drv)
    click(drv, sec.find_element("css selector", '.bio-res[data-g="A:LEU:8"]'))
    H.wait(drv, "return window.__mace.viewState().displayedAtoms === arguments[0]", 20, WATERS + LEU8)
    leu = drv.execute_script("""const s = window.__mace.doc().structure, r = s.residues;
      return s.numbers.map((_, i) => i).filter((i) => r.groups[r.of[i]] === 'A:LEU:8');""")
    styles = [drv.execute_script("return window.__mace.atomStyle(arguments[0])", i) for i in leu]
    assert all(st and st["scale"] for st in styles), styles
    drv.execute_script("window.__mace.editor.select([], 'replace')")
    H.wait(drv, "return window.__mace.viewState().displayedAtoms === arguments[0]", 20, WATERS)
    assert not H.errors(drv)


def test_the_color_schemes(fresh):
    drv = fresh[0]
    open_doc(drv, "bio/1P9I.cif")
    choose_style(drv, "cartoon")
    atoms = wait_cartoon(drv, 4 * RESIDUES)
    # Secondary structure (the style's colors): one color per state, helix and coil differ
    st = by_state(atoms)
    assert len(st["h"]) == 1 and len(st["c"]) == 1 and st["h"] != st["c"], st
    # Position in chain: the first and the last residue differ
    set_color(drv, "position")
    atoms = wait_cartoon(drv, 4 * RESIDUES, when=lambda a: len({x[4] for x in a}) > 3)
    first = [a[4] for a in atoms if a[0] == atoms[0][0]]
    last = [a[4] for a in atoms if a[0] == atoms[-1][0]]
    assert set(first) != set(last), (first, last)
    legend = drv.find_element("css selector", "#inspector .bio-legend").text
    assert "N terminus" in legend and "C terminus" in legend
    # B-factor: offered on the file's document; its legend names the range
    sec = panel(drv)
    assert sec.find_element("css selector", '[data-color="bfactor"]').get_attribute("disabled") is None
    colors_before = {a[4] for a in atoms}
    set_color(drv, "bfactor")
    atoms = wait_cartoon(drv, 4 * RESIDUES, when=lambda a: {x[4] for x in a} != colors_before)
    assert len({a[4] for a in atoms}) > 2
    assert "B-factor" in drv.find_element("css selector", "#inspector .bio-legend").text
    assert not H.errors(drv)


def test_an_alphafold_model_says_plddt_and_a_document_without_b_factors_grays_the_choice(fresh):
    drv = fresh[0]
    open_doc(drv, "bio/crambin.cif")
    choose_style(drv, "cartoon")
    atoms = wait_cartoon(drv, 4 * CRAMBIN_RESIDUES)
    assert {"h", "s", "c"} <= {a[3] for a in atoms}            # crambin has both helices and strands
    set_color(drv, "bfactor")
    H.wait(drv, "return document.querySelector('#inspector .bio-legend').textContent.includes('pLDDT')", 20)
    open_doc(drv, "bio/named.extxyz")
    sec = panel(drv)
    b = sec.find_element("css selector", '[data-color="bfactor"]')
    assert b.get_attribute("disabled") is not None and b.get_attribute("title") == NEEDS_B
    opts = {v: (dis, t) for v, dis, t in drv.execute_script(
        "return [...document.getElementById('dp-atomColor').options].map((o) => [o.value, o.disabled, o.title])")}
    assert opts["bfactor"] == (True, NEEDS_B) and not opts["ss"][0]
    assert not H.errors(drv)


def test_custom_chain_colors_and_hidden_chains(fresh):
    drv = fresh[0]
    open_doc(drv, "bio/two.cif")
    choose_style(drv, "cartoon")
    wait_cartoon(drv, 8 * RESIDUES)
    set_color(drv, "custom")
    one_each = lambda a: all(len({x[4] for x in a if x[1] == c}) == 1 for c in "AB")  # noqa: E731
    atoms = wait_cartoon(drv, 8 * RESIDUES, when=one_each)
    before = {c: {a[4] for a in atoms if a[1] == c} for c in "AB"}
    assert all(len(v) == 1 for v in before.values()) and before["A"] != before["B"], before
    sec = panel(drv)
    pick = sec.find_element("css selector", '[data-chain-color="B"]')
    want = "#123456" if before["A"] != {"#123456"} else "#654321"
    drv.execute_script("arguments[0].value = arguments[1]; arguments[0].dispatchEvent(new Event('input', {bubbles: true}));"
                       "arguments[0].dispatchEvent(new Event('change', {bubbles: true}));", pick, want)
    atoms = wait_cartoon(drv, 8 * RESIDUES, when=lambda a: {x[4] for x in a if x[1] == "B"} == {want})
    assert {a[4] for a in atoms if a[1] == "A"} == before["A"]
    click(drv, panel(drv).find_element("css selector", '[data-chain-show="A"]'))
    atoms = wait_cartoon(drv, 4 * RESIDUES)
    assert {a[1] for a in atoms} == {"B"}
    H.wait(drv, "return window.__mace.viewState().displayedAtoms === arguments[0]", 20, WATERS)
    assert not H.errors(drv)


def test_shape_tube_changes_the_style(fresh):
    drv = fresh[0]
    open_doc(drv, "bio/1P9I.cif")
    choose_style(drv, "cartoon")
    atoms = wait_cartoon(drv, 4 * RESIDUES)
    assert {a[6]["style"] for a in atoms} == {"rectangle"} and not any(a[6]["ribbon"] for a in atoms)
    click(drv, panel(drv).find_element("css selector", '[data-ck="cartoon.shape"][data-v="tube"]'))
    H.wait(drv, "return window.__mace.display.of(window.__mace.activeDoc())['cartoon.shape'] === 'tube'", 10)
    atoms = wait_cartoon(drv, 4 * RESIDUES, when=lambda a: {x[6]["style"] for x in a} == {"oval"})
    assert all(a[6]["ribbon"] for a in atoms)
    # the override dot, then Reset
    assert panel(drv).find_elements("css selector", '[data-unset-cartoon="cartoon.shape"]')
    click(drv, panel(drv).find_element("css selector", "[data-reset-cartoon]"))
    H.wait(drv, "return window.__mace.display.of(window.__mace.activeDoc())['cartoon.shape'] === 'ribbon'", 10)
    assert not H.errors(drv)


def test_the_six_settings_survive_a_reload_and_reset(app):
    drv, _, xdg, base = app
    assert drv.execute_script("const d = window.__mace.settings.defaults(); return arguments[0].map((k) => d[k])",
                              list(LOOK)) == list(LOOK.values())
    for k, v in MINE.items():
        drv.execute_script("window.__mace.settings.set(arguments[0], arguments[1])", k, v)
    drv.execute_async_script("const done = arguments[0]; Promise.resolve(window.__mace.settings.flush()).then(() => done(true))")
    stored = json.loads((xdg / "mace" / "gui.json").read_text())["settings"]
    assert {k: stored.get(k) for k in MINE} == MINE
    H.load(drv, base)
    try:
        assert drv.execute_script("return arguments[0].map((k) => window.__mace.settings.get(k))", list(MINE)) == list(MINE.values())
    finally:
        for k in MINE:
            drv.execute_script("window.__mace.settings.reset(arguments[0])", k)
        drv.execute_async_script("const done = arguments[0]; Promise.resolve(window.__mace.settings.flush()).then(() => done(true))")
    assert drv.execute_script("return arguments[0].map((k) => window.__mace.settings.get(k))", list(LOOK)) == list(LOOK.values())
