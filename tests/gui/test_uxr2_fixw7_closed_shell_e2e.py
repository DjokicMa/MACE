"""UXR2-FIXW7 row 2 (U4-V1-8), in Firefox and Chromium: the grayed Magnetic style and Spin Moment color call a run
closed-shell only when it is: a spin-polarized CRYSTAL run whose output has no ALPHA-BETA Mulliken block (bcc Fe, an
UNRESTRICTED OPEN SHELL run without PPAN, from the suite's orbital data) and the demo's Si excerpt, which does not say
how it was run, need the spin moments; a RESTRICTED CLOSED SHELL run (Si from the same data) and a spin run whose
moments are all zero are closed-shell."""
import shutil

import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G
from test_uxr2_r2_cells_link_e2e import expand, frames

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

SPINS = "Needs the spin moments of a CRYSTAL run of this structure."
CLOSED = "The CRYSTAL run of this structure is closed-shell: every spin moment is zero."
SCF = H.REPO_ROOT / "tests" / "data" / "orbitals" / "scf"
# a final ALPHA-BETA Mulliken block for the two Si atoms of the demo's single point, both moments zero
ZERO_BLOCK = """
 MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
     ALPHA-BETA ELECTRONS
 MULLIKEN POPULATION ANALYSIS - NO. OF ELECTRONS    0.000000

  ATOM    Z CHARGE  A.O. POPULATION

   1 SI  14  0.000  0.000  0.000  0.000  0.000
   2 SI  14  0.000  0.000  0.000  0.000  0.000

"""


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = G.start(tmp_path_factory.mktemp(f"uxr2fixw7_closed_{request.param}"), request.param, width=1400, height=900)
    spin = a.root / "spin"
    spin.mkdir()
    shutil.copyfile(SCF / "fe.out", spin / "fe.out")
    shutil.copyfile(SCF / "si.out", spin / "si.out")
    (spin / "zero_sp.out").write_text((a.root / "outputs" / "Si_sp.out").read_text() + ZERO_BLOCK)
    try:
        yield a
    finally:
        G.stop(a)


def reasons(drv, path):
    """The Magnetic style's and the Spin Moment color's state and tooltip for the document opened from ``path``."""
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close()); window.__mace.closeAll();"
                       "window.__mace.settings.set('reduceMotion', 'on')")
    drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then((d) => done(d && d.kind))", path)
    H.wait(drv, "const s = window.__mace.activeDoc().spins; return s && s.state !== 'loading'", 20)
    expand(drv, "render")
    frames(drv, 4)
    return drv.execute_script("""const opt = (id, v) => { const o = document.querySelector(`#${id} option[value=${v}]`); return [o.disabled, o.title]; };
      return {magnetic: opt('dp-stylePreset', 'magnetic'), spin: opt('dp-atomColor', 'spin')};""")


@pytest.mark.parametrize("path,want", [("spin/fe.out", SPINS), ("outputs/Si_sp.out", SPINS),
                                       ("spin/si.out", CLOSED), ("spin/zero_sp.out", CLOSED)],
                         ids=["spin-polarized-without-block", "excerpt-without-block", "restricted-closed-shell", "all-moments-zero"])
def test_closed_shell_is_said_only_of_a_closed_shell_run(app, path, want):
    r = reasons(app.drv, path)
    assert r == {"magnetic": [True, want], "spin": [True, want]}, (path, r)
    assert not H.errors(app.drv)
