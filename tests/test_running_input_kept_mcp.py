"""MCP's write tools never write over the input of a queued or running job, for every code.

``setup_d12_write`` and ``setup_code_write`` (real tool calls over stdio) write an input, `mace submit --track` (the
fake SLURM of tests/fake_slurm.py) records its job in materials.db, and the same call with ``confirm`` is refused with
the job's state and leaves the file as it is, until the row says the job has ended."""
import json
import shutil
import sqlite3

import pytest

from conftest import REPO_ROOT
from fake_slurm import FakeSlurm
from test_mcp_codes import _base_env
from test_mcp_server import TRANSPORT, Client
from test_submit_code_inputs import _mace, env_for

pytest.importorskip("ase")
pytest.importorskip("spglib")

CIF = REPO_ROOT / "examples" / "gui" / "structures" / "MgO.cif"
OPTIONS = json.loads((REPO_ROOT / "tests" / "data" / "names" / "batch_old" / "options" / "g1_options.json").read_text())


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "root"
    r.mkdir()
    shutil.copyfile(CIF, r / "rock.cif")
    return r


@pytest.fixture
def client(root, tmp_path):
    c = Client(root, "--transport", TRANSPORT, env=_base_env(tmp_path))
    c.initialize()
    yield c
    assert c.close() == 0


@pytest.mark.parametrize("code, suffix", [("crystal", ".d12"), ("qe", ".pwi"), ("lammps", ".lmp")])
def test_mcp_refuses_to_replace_the_input_of_a_queued_or_running_job(client, root, tmp_path, code, suffix):
    def write(**more):
        if code == "crystal":
            return client.call("setup_d12_write", {"structure": "rock.cif", "options": OPTIONS, "output_dir": "out", **more})
        return client.call("setup_code_write", {"code": code, "calc_type": "SP", "structure": "rock.cif",
                                                "output_dir": "out", **more})
    r = write()
    assert not r["isError"], r["content"][0]["text"]
    (inp,) = (root / "out").glob("*" + suffix)
    slurm = tmp_path / "slurm"
    slurm.mkdir()
    p = _mace(slurm, env_for(slurm, FakeSlurm(slurm)), "submit", "--track", inp.name, cwd=inp.parent)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
    (db,) = root.rglob("materials.db")
    text = inp.read_bytes() + b"# a line of the user's own\n"
    inp.write_bytes(text)

    def status(to=None):
        with sqlite3.connect(str(db)) as con:
            if to:
                con.execute("UPDATE calculations SET status = ?", (to,))
            return [s for (s,) in con.execute("SELECT status FROM calculations")]
    assert status() == ["submitted"]
    for state, why in ((None, " is queued; it reads this deck when it starts. Save As a new name, or cancel the job first."),
                       ("running", " is running with this deck. Save As a new name, or cancel the job first.")):
        status(state)
        r = write(confirm=True)
        assert r["isError"] and inp.stem + why in r["content"][0]["text"], r
        assert inp.read_bytes() == text
    status("completed")
    r = write(confirm=True)
    assert not r["isError"], r["content"][0]["text"]
    assert inp.read_bytes() != text
