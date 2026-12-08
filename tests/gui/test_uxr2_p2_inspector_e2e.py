"""U-197 (G3-28): the Inspector's formula. The formula is drawn with real subscripts (Ag<sub>2</sub>Br<sub>3</sub>,
never the tag as text), the "Z = n" chip stays on one line, and a structure with chain and residue names (a protein
read from a PDB) gets no "Looks like a slab" hint. The markup is made where the formula is drawn: the structure
payload and the other readers (the tab, the window title) keep the plain formula. The real `mace gui` on a copy of
examples/gui with tests/data/builder_bio/1P9I.pdb; MACE_GUI_BROWSER's browser."""
import shutil

import pytest

import guiharness as H
import p4util as U

pytest.importorskip("selenium.webdriver")

PDB = "bio/1P9I.pdb"
RUN = "outputs/Ag2Br3_opt_unfinished.out"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p2_formula")
    root = H.examples_copy(tmp)
    (root / "bio").mkdir()
    shutil.copy(H.REPO_ROOT / "tests" / "data" / "builder_bio" / "1P9I.pdb", root / PDB)
    a = U.start_app(tmp, root=root)
    try:
        yield a
    finally:
        U.stop_app(a)


def _formula(drv):
    return drv.execute_script("""const f = document.getElementById('s-formula'), z = f.querySelector('.zbadge');
      return {html: f.innerHTML.replace(/ <span class="zbadge".*$/, ''), text: f.textContent, subs: [...f.querySelectorAll('sub')].map((s) => s.textContent),
              z: z && [z.textContent, z.getClientRects().length], hint: !!document.getElementById('s-dim-hint'), title: document.title}""")


def test_a_formula_has_subscripts_and_the_payload_stays_plain(app):
    drv, base = app[0], app[1]
    U.reset(drv)
    assert U.open_doc(drv, RUN, wait_atoms=False) == "trajectory"
    H.wait(drv, "return document.getElementById('s-formula').textContent.startsWith('Ag2Br3')", 30)
    f = _formula(drv)
    assert f["html"] == "Ag<sub>2</sub>Br<sub>3</sub>", f
    assert "&lt;sub" not in f["html"] and "<sub>" not in f["text"], f
    st, _, r = U.req(base, "api/structure?path=" + RUN)
    assert st == 200 and r["reduced_formula"] == "Ag2Br3", (st, r.get("reduced_formula"))
    assert "<" not in drv.execute_script("return document.querySelector('.doc-tab.active').textContent") + f["title"]
    U.no_errors(drv)


def test_a_protein_gets_no_slab_hint_and_one_line_chip(app):
    drv, base = app[0], app[1]
    U.reset(drv, 1280, 800)
    assert U.open_doc(drv, PDB) == "structure"
    H.wait(drv, "return document.getElementById('s-formula').textContent.startsWith('C')", 30)
    st, _, r = U.req(base, "api/structure?path=" + PDB)
    assert st == 200 and r.get("residues") and r["reduced_formula"] == "C143N37O77", (st, r.get("reduced_formula"))
    f = _formula(drv)
    assert f["html"] == "C<sub>143</sub>N<sub>37</sub>O<sub>77</sub>", f
    assert not f["hint"], f
    assert f["z"] == ["Z = 1", 1], f
    U.no_errors(drv)
