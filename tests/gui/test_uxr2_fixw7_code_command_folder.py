"""UXR2-FIXW7 row 3 (found by SF2): the command Setup prints for Quantum ESPRESSO and LAMMPS (``setup/code/command``)
writes where the pane's Write Input writes (``setup/code/write``): ``setup/<stem>/`` for "own", the CIF's folder for
"beside" (the pane's default). Run from the project folder, as the page shows it, the printed command used to write
into the project folder itself. Each case runs the printed command through ``mace_cli`` from the project folder and
looks for the new input."""
import os
import shlex
import shutil
import subprocess
import sys

import pytest

import guiharness as H
from test_code_setup_api import Handler, St

REPO = H.REPO_ROOT
DIAMOND = REPO / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"


@pytest.fixture
def proj(tmp_path):
    root = tmp_path / "proj"
    (root / "cifs").mkdir(parents=True)
    shutil.copyfile(DIAMOND, root / "cifs" / DIAMOND.name)
    pseudo = tmp_path / "pseudo"
    pseudo.mkdir()
    site = tmp_path / "site.toml"
    site.write_text("")
    return root, {"MACE_QE_PSEUDO_ROOT": str(pseudo), "MACE_SITE_CONFIG": str(site), "HOME": str(tmp_path)}


def printed(root, code, layout):
    from mace.gui import code_setup
    h = Handler(St(root))
    body = {"selection": {"code": code, "calc_type": "SP"}, "values": {}, "path": "cifs/" + DIAMOND.name}
    if layout is not None:
        body["layout"] = layout
    code_setup.command_route(h, body)
    st, r = h.out
    assert st == 200, r
    return r


def files(root):
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


WHERE = {"own": "setup/diamond_opt", "beside": "cifs", None: "cifs"}


@pytest.mark.parametrize("code", ["qe", "lammps"])
@pytest.mark.parametrize("layout", ["own", "beside", None], ids=["own", "beside", "pane-default"])
def test_the_printed_command_writes_where_the_pane_writes(proj, code, layout):
    pytest.importorskip("ase", reason="mace convert reads the CIF with ASE")
    root, env = proj
    r = printed(root, code, layout)
    assert r["command"] == "mace " + " ".join(shlex.quote(a) for a in r["argv"])
    before = files(root)
    e = {**os.environ, **env, "MACE_NO_BANNER": "1"}
    e.pop("PYTHONPATH", None)
    argv = shlex.split(r["command"])[1:]                 # the printed text, as a user pastes it
    p = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", *argv], cwd=str(root),
                       capture_output=True, text=True, env=e, timeout=300)
    assert p.returncode == 0, (r["command"], p.stdout[-2000:], p.stderr[-2000:])
    new = sorted(files(root) - before)
    want = WHERE[layout] + "/"
    assert new and all(f.startswith(want) for f in new), (r["command"], want, new)
