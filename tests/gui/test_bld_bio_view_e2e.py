"""Inspector › Biomolecule (lazy/builder_bio.js, BUILDER §15.9): a protein's mmCIF opens in the GUI, colored by chain
or residue class, its water and ions hidden from the drawing, its residues selected from a sequence strip; a protein
over editor.MAX_ATOMS opens view-only with the same panel; a crystal shows neither the panel nor the two Atom colors
values. Runs in Firefox, or in Chromium with MACE_GUI_BROWSER=chromium.

Sources of the expected values (VERIFY_RULES V2):
- the fixture's own ``_atom_site`` rows, read here with a regular expression: PDB entry 1P9I
  (tests/data/builder_fetch/rcsb/1P9I.cif, wwPDB, CC0 1.0): model 1, the first alternate location of each atom, its
  waters (``HOH``), its residues in order and their one-letter codes from this file's own 20-entry table (IUPAC-IUB
  one-letter amino-acid codes); the atoms of A:LEU:8 counted from the same rows;
- the big protein is written here: 1P9I's first-location atoms repeated 25 times, 40 Å apart, each copy its own
  chain (A to Y), so it is over editor.MAX_ATOMS (5000, BK85a) by construction;
- colors are never asserted as values: atoms of one chain (one residue class) share one color, two differ;
- the panel's budget is BK88's 20 KB gzip for the module and for its stylesheet (as test_bld_preview_e2e.py).
"""
import gzip
import re
import shutil

import pytest

import guiharness as H

pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
CIF = H.REPO_ROOT / "tests" / "data" / "builder_fetch" / "rcsb" / "1P9I.cif"
ONE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H",
       "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
       "TYR": "Y", "VAL": "V"}
COPIES, STEP = 25, 40.0


def rows():
    text = CIF.read_text()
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
SEQUENCE = "".join(ONE.get(r["label_comp_id"], "X") for r in
                   {(r["auth_asym_id"], r["auth_seq_id"]): r for r in ROWS if r["label_comp_id"] != "HOH"}.values())
LEU8 = sum(1 for r in ROWS if (r["auth_asym_id"], r["label_comp_id"], r["auth_seq_id"]) == ("A", "LEU", "8"))


def big_protein(path):
    """1P9I's atoms repeated COPIES times along x, chain A, B, ... for copy 0, 1, ..."""
    tags = ["group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id",
            "auth_asym_id", "auth_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z", "pdbx_PDB_model_num"]
    lines, n = ["data_BIG", "loop_", *(f"_atom_site.{t}" for t in tags)], 0
    for c in range(COPIES):
        chain = chr(ord("A") + c)
        for r in ROWS:
            n += 1
            lines.append(" ".join([r["group_PDB"], str(n), r["type_symbol"], r["label_atom_id"], ".", r["label_comp_id"],
                                   chain, chain, r["auth_seq_id"], "?", f"{float(r['Cartn_x']) + c * STEP:.3f}",
                                   r["Cartn_y"], r["Cartn_z"], "1"]))
    path.write_text("\n".join(lines) + "\n#\n")
    return n


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bioview")
    root = H.examples_copy(tmp)
    (root / "bio").mkdir()
    shutil.copyfile(CIF, root / "bio" / "1P9I.cif")
    n_big = big_protein(root / "bio" / "big.cif")
    proc, base, _ = H.start_server(root, tmp / "xdg")
    drv = H.browser(width=1400, height=900)
    try:
        H.load(drv, base)
        yield drv, root, n_big
    finally:
        drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


@pytest.fixture
def fresh(app):
    app[0].execute_script("window.__mace.closeAll(); document.querySelectorAll('dialog[open]').forEach((d) => d.close());")
    return app


def open_doc(drv, path):
    got = drv.execute_async_script(
        "const done = arguments[1]; window.__mace.open(arguments[0]).then((d) => done(d && d.kind), (e) => done('error: ' + e.message))", path)
    assert got == "structure", (got, drv.execute_script("return [...document.querySelectorAll('#toasts > *')].map((t) => t.textContent)"))
    drv.execute_script("const m = window.__mace.display, a = window.__mace.activeDoc(); ['range', 'render', 'style'].forEach((g) => m.reset(a, g));")
    H.wait(drv, "return !!document.querySelector('#inspector .insp-section[data-key=render] #dp-atomColor')", 20)


def panel(drv):
    H.wait(drv, "return !!document.querySelector('#inspector .insp-section[data-key=bio] .bio .bio-strip')", 20)
    drv.execute_script("const s = document.querySelector('#inspector .insp-section[data-key=bio]');"
                       "if (s.classList.contains('collapsed')) s.querySelector('.insp-head').click();")
    return drv.find_element("css selector", "#inspector .insp-section[data-key=bio]")


def colors(drv, n=None):
    """The drawn color of the document's atoms (the first n), with each one's group (the payload's residues)."""
    return drv.execute_script("""const s = window.__mace.doc().structure, r = s.residues;
      return s.numbers.slice(0, arguments[0] || s.numbers.length).map((_, i) => { const st = window.__mace.atomStyle(i);
        return [r.of[i] >= 0 ? r.groups[r.of[i]] : '', st && st.color]; });""", n)


# the number of distinct drawn colors among the first n atoms (the view redraws a frame after the choice)
DISTINCT = """((n) => { const seen = new Set(); for (let i = 0; i < n; i++) { const st = window.__mace.atomStyle(i);
  if (st) seen.add(st.color); } return seen.size; })(arguments[0])"""


def drawn(drv):
    return drv.execute_script("return window.__mace.viewState().displayedAtoms")


def click(drv, el):
    drv.execute_script("arguments[0].scrollIntoView({block: 'center'}); arguments[0].click();", el)


def set_color(drv, sec, how):
    click(drv, sec.find_element("css selector", f'[data-color="{how}"]'))
    H.wait(drv, "return window.__mace.display.of(window.__mace.activeDoc()).atomColor === arguments[0]", 10, how)
    H.wait(drv, "return document.querySelector('#inspector .bio [data-color=\"' + arguments[0] + '\"]').getAttribute('aria-checked') === 'true'",
           10, how)


# ---------------------------------------------------------------- the budget (BK88)
def test_the_panel_module_and_its_stylesheet_within_budget():
    size = lambda p: len(gzip.compress((STATIC / p).read_bytes(), 9))  # noqa: E731
    assert size("js/lazy/builder_bio.js") <= 20 * 1024
    assert size("css/builder_bio.css") <= 20 * 1024


def test_the_fixture_facts():
    assert WATERS > 0 and LEU8 > 0 and len(SEQUENCE) > 10 and set(SEQUENCE) <= set(ONE.values())


# ---------------------------------------------------------------- the protein
def test_a_protein_opens_and_loads_the_panel_not_at_boot(fresh):
    drv = fresh[0]
    loaded = "return performance.getEntriesByType('resource').some((e) => /\\/lazy\\/builder_bio\\.js/.test(e.name))"
    assert not drv.execute_script(loaded)
    open_doc(drv, "bio/1P9I.cif")
    sec = panel(drv)
    assert drv.execute_script(loaded)
    assert drv.execute_script("return window.__mace.doc().structure.numbers.length") == len(ROWS)
    letters = sec.find_element("css selector", ".bio-strip").text
    assert re.sub(r"[\s\d-]", "", letters) == SEQUENCE
    assert not H.errors(drv)


def test_chain_and_residue_colors(fresh):
    drv = fresh[0]
    open_doc(drv, "bio/1P9I.cif")
    sec = panel(drv)
    set_color(drv, sec, "chain")
    H.wait(drv, f"return ({DISTINCT}) === 1", 10, len(ROWS))          # one chain: one color
    got = colors(drv)
    by_chain = {}
    for g, c in got:
        if g:
            by_chain.setdefault(g.split(":")[0], set()).add(c)
    assert by_chain and all(len(v) == 1 for v in by_chain.values()), by_chain
    legend = sec.find_element("css selector", ".bio-legend").text
    assert "Chain A" in legend
    set_color(drv, sec, "residue")
    H.wait(drv, f"return ({DISTINCT}) > 1", 10, len(ROWS))
    got = colors(drv)
    cls = {"GLU": "acidic", "LYS": "basic", "SER": "polar", "LEU": "nonpolar", "HOH": "other"}
    by_cls = {}
    for g, c in got:
        res = g.split(":")[1] if g else ""
        if res in cls:
            by_cls.setdefault(cls[res], set()).add(c)
    assert all(len(v) == 1 for v in by_cls.values()), by_cls
    assert len({next(iter(v)) for v in by_cls.values()}) == len(by_cls) >= 4, by_cls
    assert [x.text for x in sec.find_elements("css selector", ".bio-legend li")] == ["Acidic", "Basic", "Polar", "Nonpolar", "Other"]
    set_color(drv, sec, "scheme")
    assert drv.execute_script("return window.__mace.display.of(window.__mace.activeDoc()).atomColor") == "scheme"
    assert not H.errors(drv)


def test_the_strip_selects_a_residue_and_shift_click_extends(fresh):
    drv = fresh[0]
    open_doc(drv, "bio/1P9I.cif")
    sec = panel(drv)
    click(drv, sec.find_element("css selector", '.bio-res[data-g="A:LEU:8"]'))
    assert H.wait(drv, "const e = window.__maceEd.active(); return e && e.selection.size", 10) == LEU8
    assert sec.find_element("css selector", '.bio-res[data-g="A:LEU:8"]').get_attribute("aria-selected") == "true"
    nxt = drv.execute_script("""const r = [...document.querySelectorAll('#inspector .bio-res')].map((x) => x.dataset.g);
      return r[r.indexOf('A:LEU:8') + 2]""")
    want = drv.execute_script("""const s = window.__mace.doc().structure, r = s.residues, gs = [...document.querySelectorAll('#inspector .bio-res')].map((x) => x.dataset.g);
      const k = gs.indexOf('A:LEU:8'), keep = new Set(gs.slice(k, k + 3)); return r.of.filter((j) => j >= 0 && keep.has(r.groups[j])).length""")
    drv.execute_script("""const el = document.querySelector('#inspector .bio-res[data-g="' + arguments[0] + '"]');
      el.dispatchEvent(new MouseEvent('click', {bubbles: true, shiftKey: true}));""", nxt)
    assert H.wait(drv, "const e = window.__maceEd.active(); return e && e.selection.size > arguments[0] && e.selection.size", 10, LEU8) == want
    assert not H.errors(drv)


def test_hide_water_leaves_the_waters_out_of_the_drawing(fresh):
    drv = fresh[0]
    open_doc(drv, "bio/1P9I.cif")
    sec = panel(drv)
    H.wait(drv, "return window.__mace.viewState().displayedAtoms === arguments[0]", 10, len(ROWS))
    sw = sec.find_element("css selector", '[data-show="water"]')
    assert sw.is_selected()
    click(drv, sw)
    H.wait(drv, "return window.__mace.viewState().displayedAtoms === arguments[0]", 10, len(ROWS) - WATERS)
    assert sec.find_element("css selector", ".bio-count").text == f"{len(ROWS) - WATERS:,} of {len(ROWS):,} atoms drawn: {WATERS} water hidden"
    assert drv.execute_script("return window.__mace.doc().structure.numbers.length") == len(ROWS)
    click(drv, sec.find_element("css selector", '[data-show="water"]'))
    H.wait(drv, "return window.__mace.viewState().displayedAtoms === arguments[0]", 10, len(ROWS))
    assert not H.errors(drv)


def _atom_colors(drv):
    return drv.execute_script("""return [...document.getElementById('dp-atomColor').options].map((o) => [o.value, o.disabled, o.title])""")


def test_atom_colors_offers_chain_and_residue_only_on_a_protein(fresh):
    drv = fresh[0]
    open_doc(drv, "bio/1P9I.cif")
    got = {v: (dis, t) for v, dis, t in _atom_colors(drv)}
    assert not got["chain"][0] and not got["residue"][0]
    open_doc(drv, "structures/diamond.cif")
    got = {v: (dis, t) for v, dis, t in _atom_colors(drv)}
    for v in ("chain", "residue"):
        assert got[v] == (True, "Needs chain and residue names (a PDB or mmCIF file)"), got
    assert not drv.execute_script("return document.querySelector('#inspector .insp-section[data-key=bio]')")
    assert not H.errors(drv)


def test_a_protein_over_the_editor_limit_opens_view_only_with_the_panel(fresh):
    drv, _, n_big = fresh
    assert n_big > 5000
    open_doc(drv, "bio/big.cif")
    sec = panel(drv)
    assert drv.execute_script("return window.__mace.doc().structure.numbers.length") == n_big
    assert drv.execute_script("const e = window.__maceEd.active(); return !e || !!e.viewOnly || !!(e.editBlock && e.editBlock())")
    assert len(sec.find_elements("css selector", ".bio-chain")) == COPIES
    set_color(drv, sec, "chain")
    H.wait(drv, f"return ({DISTINCT}) === 2", 20, 2 * len(ROWS))      # chains A and B
    got = colors(drv, 2 * len(ROWS))
    by_chain = {}
    for g, c in got:
        by_chain.setdefault(g.split(":")[0], set()).add(c)
    assert all(len(v) == 1 for v in by_chain.values())
    assert by_chain["A"] != by_chain["B"]
    click(drv, sec.find_element("css selector", '[data-show="water"]'))
    H.wait(drv, "return window.__mace.viewState().displayedAtoms === arguments[0]", 20, n_big - COPIES * WATERS)
    assert not H.errors(drv)
