"""A structure file whose cell or position is infinite or NaN: spglib ends the whole process on one (a segmentation
fault), so opening such a file in the GUI ended the server. Every route that opens a file says what is wrong, and lives.
"""
import json
import subprocess
import sys
import urllib.parse
from pathlib import Path

import pytest

from conftest import REPO_ROOT

pytest.importorskip("ase", reason="MACE reads structure files with ASE")
pytest.importorskip("spglib")

sys.path.insert(0, str(Path(__file__).resolve().parent / "gui"))
import guiharness as H  # noqa: E402
import p4util as U  # noqa: E402

SAID = "the cell or the position of an atom is not a finite number"
EXTXYZ = '2\nLattice="{a} 0 0 0 4 0 0 0 5" Properties=species:S:1:pos:R:3 pbc="T T T"\nC 0 0 0\nC {x} 1 1\n'
CIF = """data_x
_cell_length_a {a}
_cell_length_b 4
_cell_length_c 5
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C 0 0 0
"""
FILES = {"infinite_cell.extxyz": EXTXYZ.format(a="inf", x=1), "nan_cell.cif": CIF.format(a="nan"),
         "nan_atom.extxyz": EXTXYZ.format(a=3, x="nan"), "infinite_cell.vasp": "x\n1.0\n3 0 0\n0 inf 0\n0 0 5\nC\n1\nDirect\n0 0 0\n"}


@pytest.fixture
def root(tmp_path):
    folder = tmp_path / "root"
    folder.mkdir()
    for name, text in {**FILES, "good.extxyz": EXTXYZ.format(a=3, x=1)}.items():
        (folder / name).write_text(text)
    return folder


def test_the_server_lives(root, tmp_path):
    proc, base, _ = H.start_server(root, tmp_path / "xdg")
    try:
        for name in FILES:
            answer = U.req(base, "api/structure?path=" + urllib.parse.quote(name))
            assert proc.poll() is None, name
            assert answer[0] == 400 and SAID in json.dumps(answer[2]), (name, answer)
        assert U.req(base, "api/structure?path=good.extxyz")[0] == 200
    finally:
        proc.terminate()
        proc.wait(20)


@pytest.mark.parametrize("name", FILES)
def test_the_command_line(root, tmp_path, name):
    r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "analyze", "pxrd", name], cwd=root,
                       env=H.env(tmp_path / "xdg"), capture_output=True, text=True, timeout=120)
    assert r.returncode == 2 and SAID in r.stderr and "Traceback" not in r.stderr


def test_mcp(root, tmp_path):
    from test_mcp_server import Client
    c = Client(root, "--transport", "builtin", env={"XDG_CONFIG_HOME": str(tmp_path / "xdg"), "MACE_GUI_HISTORY_DIR": str(tmp_path / "h")})
    try:
        c.initialize()
        for name in FILES:
            r = c.call("structure_inspect", {"path": name})
            assert r.get("isError") and SAID in r["content"][0]["text"], (name, r)
        assert not c.call("structure_inspect", {"path": "good.extxyz"}).get("isError")
    finally:
        c.close()


@pytest.mark.parametrize("pbc", [(True, True, True), (True, True, False), (False, False, False)])
def test_the_check(pbc):
    from mace.gui import structures as S
    for value in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError, match=SAID):
            S.symmetry([[3, 0, 0], [0, value, 0], [0, 0, 5]], [[0, 0, 0]], [6], pbc)
        with pytest.raises(ValueError, match=SAID):
            S.symmetry([[3, 0, 0], [0, 4, 0], [0, 0, 5]], [[0, value, 0]], [6], pbc)
