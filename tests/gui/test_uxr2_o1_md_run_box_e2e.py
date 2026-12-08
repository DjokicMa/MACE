"""U-453 (UXR CA-127): an MD run's .lmp opens as its input cell (LAMMPS contract LK17, read by
lammps.read.input_structure); the Inspector says so with the run's box, and Open the Run's Box opens the run's dump at
its first frame. Firefox and Chromium, on the suite's diamond MD run (8 atoms, 27 cells, 216 atoms in the run):

- with its dump beside it: the line and the button; the click opens a trajectory of 216 atoms at frame 0;
- the same run without its dump: the line, no button;
- an SP run's .lmp (the suite's SOD): no line."""
import lzma
import shutil

import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

LMP = H.REPO_ROOT / "examples" / "suite" / "lammps"
MD = LMP / "2-dense-3d" / "diamond" / "MD" / "diamond_md_lmp_nvt298p15K_UFF4MOF"
SP = LMP / "1-porous" / "SOD" / "SP" / "SOD_ff_lmp_sp_UFF4MOF"
LINE = "The input cell (8 atoms); the run's box is 27 cells of it (216 atoms)."
BOX = """const s = document.querySelector('#inspector .insp-section[data-key=structure] .run-box');
return s && {text: s.querySelector('p').textContent, button: (s.querySelector('[data-run-box]') || {}).textContent || null};"""


def _run(src, dst, dump):
    dst.mkdir()
    for x in (".lmp", ".log", ".mace.json", ".screen"):
        shutil.copyfile(f"{src}{x}", dst / (src.name + x))
    (dst / (src.name + ".data")).write_bytes(lzma.decompress(open(f"{src}.data.xz", "rb").read()))
    if dump:
        (dst / (src.name + ".lammpstrj")).write_bytes(lzma.decompress(open(f"{src}.lammpstrj.xz", "rb").read()))


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def drv(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("o1runbox")
    root = tmp / "data"
    root.mkdir()
    _run(MD, root / "md", True)
    _run(MD, root / "nodump", False)
    _run(SP, root / "sp", False)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    d = None
    try:
        d = H.browser(request.param, width=1280, height=800)
        d.set_script_timeout(120)
        H.load(d, base)
        yield d
    finally:
        if d is not None:
            d.quit()
        proc.terminate()
        proc.wait(timeout=15)


def open_lmp(drv, path):
    drv.execute_script("window.__mace.closeAll()")
    kind = drv.execute_async_script("const d = arguments[1]; window.__mace.open(arguments[0]).then((x) => d(x && x.kind), (e) => d('ERR ' + e))", path)
    assert kind == "structure", kind
    H.wait(drv, "return !!document.querySelector('#inspector .insp-section[data-key=structure]')", 60)
    return drv.execute_script(BOX)


def test_md_input_line_and_the_runs_box(drv):
    box = open_lmp(drv, f"md/{MD.name}.lmp")
    assert box == {"text": LINE, "button": "Open the Run's Box"}, box
    assert drv.execute_script("return window.__mace.doc().structure.numbers.length") == 8
    drv.execute_script("document.querySelector('#inspector [data-run-box]').click()")
    H.wait(drv, "const d = window.__mace.doc(); return d && d.kind === 'trajectory' && d.structure && d.structure.numbers.length === 216", 90)
    H.wait(drv, "return document.querySelector('#o-frame') && document.querySelector('#o-frame').value === '0'", 30)
    assert drv.execute_script("return window.__mace.doc().path") == f"md/{MD.name}.lammpstrj"
    assert not H.errors(drv), H.errors(drv)


def test_md_input_without_its_dump(drv):
    assert open_lmp(drv, f"nodump/{MD.name}.lmp") == {"text": LINE, "button": None}
    assert not H.errors(drv), H.errors(drv)


def test_sp_input_has_no_line(drv):
    assert open_lmp(drv, f"sp/{SP.name}.lmp") is None
    assert not H.errors(drv), H.errors(drv)
