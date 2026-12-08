"""The server's answers behind three side panels and styles, through the real `mace gui` (no browser):

* /api/related finds the run of a BOLTZTRA file written with an upper-case .DAT (the example suite's
  ``diamond_transport.KAPPA.DAT`` beside ``diamond_transport.out``), so the transport plot's Atoms tab shows its
  structure;
* /api/spins answers a magnetic CIF with its own moments, the values /api/moments gives its spin arrows, so the
  Magnetic (spin-colored) style is available on it;
* the colors the CSS and JavaScript of these screens added come from css/tokens.css only.

Real files: the example suite's diamond TRANSPORT run and NiO's AFM-1 magnetic CIF."""
import lzma
import re
import shutil
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui

SUITE = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d"
STATIC = H.REPO_ROOT / "mace" / "gui" / "static"


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    if not (SUITE / "diamond" / "TRANSPORT").is_dir():
        pytest.skip("examples/suite not present")
    tmp = tmp_path_factory.mktemp("shown_words")
    root = tmp / "root"
    (root / "TRANSPORT").mkdir(parents=True)
    for f in (SUITE / "diamond" / "TRANSPORT").iterdir():
        name = f.name[:-3] if f.name.endswith(".xz") else f.name
        (root / "TRANSPORT" / name).write_bytes(lzma.decompress(f.read_bytes()) if f.name.endswith(".xz") else f.read_bytes())
    (root / "spin").mkdir()
    shutil.copyfile(SUITE / "NiO" / "MAGNETIC" / "NiO" / "AFM-1" / "NiO.mcif", root / "spin" / "NiO.mcif")
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_TEST_HOOKS="1", MACE_GUI_MAX_WORKERS="2")
    yield root, base
    proc.terminate()
    proc.wait(timeout=15)


def api(base, route, path):
    st, _, r = U.req(base, f"api/{route}?path={path}")
    assert st == 200, (st, r)
    return r


@H.needs_ase
def test_a_transport_file_with_an_upper_case_dat_finds_its_run(served):
    root, base = served
    for q in ("KAPPA", "SEEBECK", "SIGMA", "SIGMAS", "TDF"):
        r = api(base, "related", f"TRANSPORT/diamond_transport.{q}.DAT")
        assert r["state"] == "found" and r["source"] == "TRANSPORT/diamond_transport.out", (q, r)
        assert r["structure"]["symbols"] == ["C", "C"], (q, r["structure"]["symbols"])


@H.needs_ase
def test_a_magnetic_cif_gives_the_magnetic_style_its_own_moments(served):
    root, base = served
    spins, moments = api(base, "spins", "spin/NiO.mcif"), api(base, "moments", "spin/NiO.mcif")
    assert moments["state"] == "ok" and moments["unit"] == "μB", moments
    assert spins == {"state": "ok", "source": "spin/NiO.mcif", "values": moments["values"],
                     "symbols": moments["symbols"], "closed": False}, spins
    assert min(spins["values"]) < 0 < max(spins["values"]), spins["values"]          # the ± pattern of AFM-1


# ---------------------------------------------------------------- colors only from the theme's tokens
#: (file, first line's text, last line's text) of what these screens' CSS and JavaScript added, found by content
ADDED = [("css/dialogs.css", "/* a row that is off: its label dimmed", ".set-row.off > label { color: var(--text-3); }"),
         ("css/dialogs.css", ".km-resetcell {", "a row holds cells only) */"),
         ("css/builders.css", "/* a material without a build record", ".bt-none { padding: var(--s-1) 0; max-width: 72ch; }"),
         ("css/shell.css", ".views #tab-opt #opt-viewers {", "/* the axis triad's box (view_own.js) */"),
         ("css/shell.css", "/* a recent file the listing does not hold", "border: 1px dashed var(--border-strong); padding: 2px 4px; }"),
         ("js/lazy/builder_tab.js", "/* A material of the Database view that was not saved", "  return box;\n}"),
         ("js/docs/plot.js", "    // every curve drawn is zero", "text: esc(zero) }];\n    }"),
         ("js/shell.js", "/* A recent path the listing does not hold", "&& goneFromServer(p);"),
         ("js/lazy/db_build_dialog.js", "// the grid while it has no file row", "No files to show</span></div>`;")]
COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|\b(?:red|blue|green|white|black|gray|grey|orange|yellow)\b")  # british-ok: a CSS color name


def test_the_added_lines_hold_no_color_literal_and_this_file_no_sleep():
    for name, start, end in ADDED:
        text = (STATIC / name).read_text(encoding="utf-8")
        i = text.index(start)
        block = text[i:text.index(end, i) + len(end)]
        assert not COLOR.search(block), (name, COLOR.search(block).group(0))
    me = Path(__file__).read_text(encoding="utf-8")
    assert "time." + "sleep" not in me
