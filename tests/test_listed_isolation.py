"""A listed-change adapter's result must not depend on another test's files (REV-W13 finding 3).

M10-mu-prompt's `diamond-sp` case runs `mace opt2d3 -t TRANSPORT` on a spin-locked SCF copied
alone and expects no deck (no trustworthy E_F). The Fermi sibling scan
(`fermi_level.sibling_property_runs`) also looks one folder up from the output's folder. When the
adapter put the output straight into `tempfile.TemporaryDirectory()`, that folder was the shared
$TMPDIR, and P6-W-fermi-source's DOSS case, running beside it under `--dist load`, left
`<its temp dir>/f1/diamond_doss.{out,DOSS.DAT}` there: the scan found an E_F and a deck was written.
"""
import lzma
import tempfile

import listed_m10a
from helpers import REPO_ROOT

DIAMOND = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond"
SP = "examples/suite/2-dense-3d/diamond/SP/diamond_sp.out.xz"


def test_m10_diamond_sp_ignores_a_doss_run_beside_its_temp_dir(tmp_path, monkeypatch):
    # $TMPDIR is this test's own folder; the decoy has P6-W-fermi-source's layout:
    # <its temp dir>/f1/diamond_doss.out and diamond_doss.DOSS.DAT (same title as diamond_sp).
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    decoy = tmp_path / "decoy" / "f1"
    decoy.mkdir(parents=True)
    for src in (DIAMOND / "DOSS" / "diamond_doss.out.xz", DIAMOND / "DOSS" / "diamond_doss.DOSS.DAT.xz"):
        (decoy / src.name[:-len(".xz")]).write_bytes(lzma.decompress(src.read_bytes()))
    # the pin's expectation for this case (M10-mu-prompt.json, "diamond-sp")
    assert listed_m10a.opt2d3_transport(SP) == {"rc": 1, "asked_absolute_mu": False, "deck": False}
