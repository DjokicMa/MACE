"""The LAMMPS refusal for xtb names the release it arrives in, MACE 1.2.1 (Marcus, rounds 330-332: "lammps drive
by xtb can also go to 1.2.1"), in the form of the other later-release refusals (``core/refusal.py`` ``NOT_YET``).
A user meets it in Setup: LAMMPS and its GFN2-xTB method are grayed with it, as a later release (GUI Setup and the
MCP ``setup_code_options`` tool, here through ``mace_cli mcp``). ``mace convert --code lammps`` refuses GFN2-xTB
by its force-field list instead ("LAMMPS does not run GFN2-xTB (it runs: UFF4MOF, UFF)"), as before."""
import os

from mace.codes.lammps import capabilities as caps
from mace.core.refusal import NOT_YET

from test_mcp_server import Client

NEW = "xtb in LAMMPS arrives in MACE 1.2.1"


def test_the_xtb_refusal_names_1_2_1():
    assert caps.RL1_XTB == NEW == NOT_YET.format(what="xtb", code="LAMMPS", release="1.2.1")
    assert caps.RL1 == "MLIP support in LAMMPS arrives in the MACE 1.2.0 full release"


def test_setup_grays_lammps_and_gfn2_xtb_with_it(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
    env.update(HOME=str(tmp_path), XDG_CONFIG_HOME=str(tmp_path / "xdg"), MACE_SITE_CONFIG="none",
               MACE_FOLDER_SETTINGS="none", NO_COLOR="1")
    c = Client(tmp_path, "--transport", "builtin", env=env)
    c.initialize()
    try:
        r = c.call("setup_code_options", {"code": "lammps", "calc_type": "SP", "method": "GFN2-xTB"})
        assert not r["isError"], r["content"][0]["text"]
        out = r["structuredContent"]
        assert out["refusals"] == [NEW], out["refusals"]
        items = {(axis, i.get("value")): i for axis, menu in out["axes"].items()
                 for i in ((menu.get("items") if isinstance(menu, dict) else menu) or []) if isinstance(i, dict)}
        for key in (("code", "lammps"), ("method", "GFN2-xTB")):
            assert items[key]["reason"] == NEW and items[key]["later"] is True, (key, items.get(key))
    finally:
        assert c.close() == 0
