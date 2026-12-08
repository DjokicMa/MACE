"""F456-207's MCP half (R2 :23; route parity, round 67): ``setup_d12_preview`` and ``setup_d12_write`` on another code's
finished run give the deck ``mace next --code crystal`` writes, byte for byte, through GUI Setup's route
(``gui.code_setup.next_deck``): ``calc_type``, the hand-off answers (``codes._ROWS``: ``freq_geometry``, ...) and the
options object as the step's settings (n's decision 7: one mapping, ``mace next --options-file``; ``dft_functional``
PBE0, the DFT block's functional keyword, CRYSTAL23 manual p. 135).

The tools go through the real server (``mace_cli mcp`` over stdio, ``test_mcp_server.Client``); the CLI side is
``mace_cli next`` in a child process on a copy of the same run: the suite's Quantum ESPRESSO SP of diamond (pw.x,
HSE06-D3, examples/suite/qe/2-dense-3d/diamond/SP) with its run record."""
import json
import shutil

import pytest

from conftest import REPO_ROOT
from test_mcp_next_options import _cli, _env, _ok
from test_mcp_server import Client

pytest.importorskip("ase", reason="the QE run's structure is read with ASE")

QE_SP = REPO_ROOT / "examples" / "suite" / "qe" / "2-dense-3d" / "diamond" / "SP"
PWO = "diamond_dft_qe_sp_HSE06-D3_pdnc04.pwo"
DECK = "diamond_sp.d12"
PBE0 = {"dft_functional": "PBE0"}


def _copy(dst):
    dst.mkdir(parents=True)
    for f in QE_SP.iterdir():
        shutil.copyfile(f, dst / f.name)
    return dst


def _cli_deck(tmp_path, name, *extra, opts=None):
    work = _copy(tmp_path / name)
    if opts is not None:
        (work / "o.json").write_text(json.dumps(opts))
        extra = extra + ("--options-file", "o.json")
    p = _cli(tmp_path, "next", PWO, "--code", "crystal", "--batch", *extra, cwd=work)
    assert p.returncode == 0, p.stdout + p.stderr
    return work


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "root"
    _copy(r / "qe")
    shutil.copyfile(REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif",
                    r / "diamond_opt.cif")
    return r


@pytest.fixture
def server(root, tmp_path):
    c = Client(root, "--transport", "builtin", env=_env(tmp_path))
    c.initialize()
    yield c
    assert c.close() == 0


def test_preview_and_write_are_mace_next_s_deck(server, root, tmp_path):
    want = _cli_deck(tmp_path, "cli", "--calc-type", "SP")
    sc = _ok(server.call("setup_d12_preview", {"structure": f"qe/{PWO}", "calc_type": "SP"}))
    assert [d["name"] for d in sc["decks"]] == [DECK]
    assert sc["decks"][0]["text"].encode() == (want / DECK).read_bytes()
    assert sc["command"] == f"mace next --code crystal --calc-type SP --batch qe/{PWO}"
    assert not (root / "qe" / DECK).exists(), "a preview writes nothing"
    sc = _ok(server.call("setup_d12_write", {"structure": f"qe/{PWO}", "calc_type": "SP"}))
    assert (root / "qe" / DECK).read_bytes() == (want / DECK).read_bytes()
    assert f"qe/{DECK}" in sc["written"]
    rec = "diamond_sp.handoff/handoff.json"
    assert (root / "qe" / rec).read_bytes() == (want / rec).read_bytes()


def test_the_options_object_and_a_hand_off_answer_reach_the_deck(server, root, tmp_path):
    want = _cli_deck(tmp_path, "cli", "--calc-type", "SP", opts=PBE0)
    text = (want / DECK).read_text()
    lines = text.splitlines()
    assert "PBE0" in lines[lines.index("DFT") + 1:lines.index("DFT") + 3]
    sc = _ok(server.call("setup_d12_preview", {"structure": f"qe/{PWO}", "calc_type": "SP", "options": PBE0}))
    assert sc["decks"][0]["text"] == text
    freq = _cli_deck(tmp_path, "freq", "--calc-type", "FREQ", "--freq-geometry", "direct")
    sc = _ok(server.call("setup_d12_preview", {"structure": f"qe/{PWO}", "calc_type": "FREQ",
                                               "freq_geometry": "direct"}))
    assert sc["decks"][0]["text"].encode() == (freq / "diamond_freq.d12").read_bytes()


def test_refusals_are_mace_next_s(server, root, tmp_path):
    p = _cli(tmp_path, "next", f"qe/{PWO}", "--code", "crystal", "--calc-type", "FREQ", "--batch", cwd=root)
    assert p.returncode == 2
    r = server.call("setup_d12_preview", {"structure": f"qe/{PWO}", "calc_type": "FREQ"})
    assert r["isError"] and p.stderr.strip().splitlines()[-1] in r["content"][0]["text"], r
    r = server.call("setup_d12_preview", {"structure": f"qe/{PWO}", "calc_type": "SP", "template": "high_accuracy_sp"})
    assert r["isError"] and "not a template" in r["content"][0]["text"], r
    r = server.call("setup_d12_preview", {"structure": "diamond_opt.cif", "freq_geometry": "direct"})
    assert r["isError"] and "freq_geometry: for a deck after another code's run" in r["content"][0]["text"], r
