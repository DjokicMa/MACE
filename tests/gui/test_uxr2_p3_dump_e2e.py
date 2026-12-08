"""U-200 (G3b-16): a LAMMPS dump without MACE's run record beside it.

A dump whose atoms carry an `element` column opens with the Timeline (its frames, the five transport buttons) and
the line "No run record: energies and times are not shown"; one without that column opens as text, as before, with
a toast that says why. The run's own refusal (RF1) for `mace run` and `mace submit` is not touched. The real `mace
gui` on a copy of examples/gui, the suite's dump of h3-EC-opt copied without its record; MACE_GUI_BROWSER's
browser."""
import re
import shutil

import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

DUMP = H.REPO_ROOT / "tests" / "data" / "lammps" / "h3-EC-opt" / "job.lammpstrj"
LINE = "No run record: energies and times are not shown"
TOAST = "job.lammpstrj: a LAMMPS trajectory without its run record or an element column; opened as text"
TIMELINE = """const v = document.getElementById('opt-view'), f = document.getElementById('o-frame'); const d = window.__mace.doc();
  return d && d.path === arguments[0] && v && !v.classList.contains('hidden') && {kind: d.kind, frames: Number(f.max) + 1,
  status: document.getElementById('o-status').textContent,
  buttons: [...document.querySelectorAll('#o-transport button')].map((b) => b.getAttribute('aria-label') || b.textContent.trim())}"""


def _bare(text):
    """The same dump without its element column."""
    out, drop = [], None
    for ln in text.splitlines():
        if ln.startswith("ITEM: ATOMS"):
            cols = ln.split()[2:]
            drop = cols.index("element")
            out.append("ITEM: ATOMS " + " ".join(c for c in cols if c != "element"))
        elif drop is not None and not ln.startswith("ITEM:") and len(ln.split()) > drop + 3:
            parts = ln.split()
            out.append(" ".join(parts[:drop] + parts[drop + 1:]))
        else:
            if ln.startswith("ITEM:"):
                drop = None
            out.append(ln)
    return "\n".join(out) + "\n"


def test_the_reader_reads_a_dump_alone():
    from mace.codes.lammps import read
    text = DUMP.read_text()
    assert read.dump_has_elements(text) and not read.dump_has_elements(_bare(text))
    frames, structs = read.dump_frames_alone(text)
    assert len(frames) == 5 and frames[0]["record"] is False and frames[0]["energy_ev"] is None
    assert len(structs[0].numbers) == 10 and 6 in structs[0].numbers
    assert read.dump_pbc(text) == (False, False, False)


@pytest.fixture(scope="module")
def drv(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p3dump")
    root = H.examples_copy(tmp)
    (root / "alone").mkdir()
    shutil.copy(DUMP, root / "alone" / "job.lammpstrj")
    (root / "bare").mkdir()
    (root / "bare" / "job.lammpstrj").write_text(_bare(DUMP.read_text()))
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    d = None
    try:
        d = H.browser(width=1280, height=800)
        d.set_script_timeout(180)
        H.load(d, base)
        yield d
    finally:
        if d is not None:
            d.quit()
        proc.terminate()
        proc.wait(timeout=15)


def _open(drv, path):
    return drv.execute_async_script("""const d = arguments[arguments.length - 1];
        window.__mace.open(arguments[0]).then((x) => d(x ? [x.kind, x.fileKind] : null), (e) => d(['error', String(e)]))""", path)


@H.needs_ase
def test_a_dump_with_an_element_column_opens_as_a_structure(drv):
    """Its frame opens (the last one, by the dump's own element names), no longer as text."""
    H.wait(drv, "return !!document.querySelector('#file-list .file[data-path=\"alone/job.lammpstrj\"]')", 30)
    assert _open(drv, "alone/job.lammpstrj")[0] in ("structure", "trajectory")
    n = H.wait(drv, "const d = window.__mace.doc(); return d && d.path === 'alone/job.lammpstrj' && "
               "window.__mace.viewport && window.__mace.viewport.displayed()", 30)
    assert n == 10, n
    assert not H.errors(drv), H.errors(drv)


class _St:
    """The server state the frames route reads (its root, ``resolve`` and ``rel``)."""

    def __init__(self, root):
        self.root = root.resolve()

    def resolve(self, rel):
        return (self.root / rel).resolve()

    def rel(self, p):
        return p.resolve().relative_to(self.root).as_posix()


def test_the_frames_route_reads_a_dump_alone(tmp_path):
    """The Timeline's route (properties/frames) plays the dump's own frames when no run is beside it."""
    from mace.gui import properties_routes as PR
    shutil.copy(DUMP, tmp_path / "job.lammpstrj")
    r = PR.frames_view(_St(tmp_path), tmp_path / "job.lammpstrj", None, 1, shape="structure")
    assert len(r["frames"]) == 5 and len(r["structures"]) == 5 and LINE in r["title"], r["title"]
    assert r["path"] == "job.lammpstrj" and r["energy_ev"] == [None] * 5
    (tmp_path / "bare.lammpstrj").write_text(_bare(DUMP.read_text()))
    with pytest.raises(ValueError):
        PR.frames_view(_St(tmp_path), tmp_path / "bare.lammpstrj", None, 1, shape="structure")


def test_a_dump_with_an_element_column_opens_in_the_timeline(drv):
    H.wait(drv, "return !!document.querySelector('#file-list .file[data-path=\"alone/job.lammpstrj\"]')", 30)
    _open(drv, "alone/job.lammpstrj")
    t = H.wait(drv, TIMELINE, 20, "alone/job.lammpstrj")
    assert t["frames"] == 5 and LINE in t["status"], t
    assert t["buttons"] == ["First", "Previous", "Play", "Next", "Last"], t
    assert not H.errors(drv), H.errors(drv)


def test_a_dump_without_the_column_opens_as_text_and_says_why(drv):
    assert _open(drv, "bare/job.lammpstrj") == ["text", "trj"]
    H.wait(drv, "return [...document.querySelectorAll('#toasts > *')].some((t) => t.textContent.includes(arguments[0]))", 10, TOAST)
    assert not H.errors(drv), H.errors(drv)


def test_the_run_still_refuses_without_its_record(tmp_path):
    from mace.codes.lammps import read
    shutil.copy(DUMP, tmp_path / "job.lammpstrj")
    with pytest.raises(ValueError) as e:
        read.sidecar_of(tmp_path / "job.lammpstrj")
    assert re.search(r"job", str(e.value))
