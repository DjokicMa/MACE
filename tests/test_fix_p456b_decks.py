"""FIX-P456b: CRYSTAL decks of opt2d3 and opt2d12 (F456-91, F456-93, F456-71).

F456-91 (SXS R1, a regression since e0dad5b39): `mace opt2d3 --calc-type BAND`
on a SLABCUT slab whose bulk group's path has no segment in the slab plane
wrote a BAND deck with NLINE 0. The slab's own 2D lattice gives the path:
c1_slabcut's computed cell is a = b = 2.97691955 A, gamma = 90 (the output's
"PRIMITIVE CELL" line of the wave-function geometry), a square lattice, and
its path is Gamma-X-M-Gamma, the in-plane part of the path 1.1.6 wrote for
the same output ("0 0 0  0 2 0", "0 2 0  2 2 0", "2 2 0  0 0 0" at ISS 4).

F456-93: a piped `mace opt2d12` session whose answers run out ended in an
EOFError traceback; it now ends as `mace convert` does: no deck, rc 1.

F456-71: GUI Setup's POTENTIAL with POTC (the potential at the atoms) failed
"Missing required field for POTENTIAL: n_points". POTC's first record is
ICA NPU IPA (manual p. 352): NPU 0 is "computed at the atomic positions",
so a point count is needed only for points of its own (NPU > 0 or < 0);
POT3 (p. 351) and POTM (p. 353) keep theirs.
"""
import json
import lzma
import pickle
import shutil
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

MACE_CLI = REPO_ROOT / "mace_cli"
DATA = REPO_ROOT / "tests" / "data"
SUITE = REPO_ROOT / "examples" / "suite"


def _run(args, cwd, stdin=None, timeout=170):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=cwd,
                          input=stdin, capture_output=True, text=True, timeout=timeout)


def _band_records(deck):
    lines = deck.splitlines()
    head = lines[2].split()
    nline, iss = int(head[0]), int(head[1])
    return nline, iss, [[int(v) for v in line.split()] for line in lines[3:3 + nline]]


# ------------------------------------------------------------------ F456-91: the slab BAND path
def test_slab_band_deck_has_the_slabs_own_in_plane_path(tmp_path):
    shutil.copy(DATA / "crystal_dimensionality" / "c1_slabcut.out", tmp_path / "c1_slabcut.out")
    (tmp_path / "c1_slabcut.f9").write_bytes(b"x")
    r = _run(["opt2d3", "--input", "c1_slabcut.out", "--calc-type", "BAND", "--non-interactive"], tmp_path)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    deck = (tmp_path / "c1_slabcut_band.d3").read_text()
    nline, iss, segments = _band_records(deck)
    assert nline == len(segments) == 3, deck
    # every segment in the plane: I3 = J3 = 0 (manual p. 310, note 3)
    assert all(s[2] == 0 and s[5] == 0 for s in segments), deck
    # Gamma (0,0) - X (0,1/2) - M (1/2,1/2) - Gamma: 1.1.6's in-plane segments of this output, in units of 1/ISS
    h = iss // 2
    assert segments == [[0, 0, 0, 0, h, 0], [0, h, 0, h, h, 0], [h, h, 0, 0, 0, 0]], deck
    assert "GAMMA-X-M-GAMMA" in deck.splitlines()[1], deck
    assert "Traceback" not in r.stdout + r.stderr


def test_an_empty_in_plane_path_is_never_written(tmp_path):
    """No deck with NLINE 0, whatever the lattice: a slab lattice MACE has no 2D path for is refused."""
    from mace.codes.crystal.d3 import CRYSTALOptToD3 as M
    assert M.slab_2d_path(2.97691955, 2.97691955, 90.0)[1] == ["GAMMA", "X", "M", "GAMMA"]
    assert M.slab_2d_path(3.0, 4.0, 90.0)[1] == ["GAMMA", "X", "S", "Y", "GAMMA"]
    assert M.slab_2d_path(2.46, 2.46, 120.0)[1] == ["GAMMA", "M", "K", "GAMMA"]
    assert M.slab_2d_path(2.46, 2.46, 60.0)[1] == ["GAMMA", "M", "K", "GAMMA"]
    # an oblique cell: refused (None), never an empty path
    assert M.slab_2d_path(3.0, 4.0, 75.0) is None


# ------------------------------------------------------------------ F456-93: piped opt2d12 answers that run out
def test_opt2d12_piped_answers_that_run_out_end_cleanly(tmp_path):
    src = DATA / "crystal17" / "2-dense-3d" / "diamond" / "OPT"
    (tmp_path / "diamond_opt.out").write_bytes(lzma.decompress((src / "diamond_opt.out.xz").read_bytes()))
    shutil.copy(src / "diamond_opt.d12", tmp_path / "diamond_opt.d12")
    (tmp_path / "diamond_opt.f9").write_bytes(b"x")
    before = sorted(p.name for p in tmp_path.iterdir())
    r = _run(["opt2d12", "--out-file", "diamond_opt.out", "--d12-file", "diamond_opt.d12"], tmp_path,
             stdin="1\n\n\n")
    text = r.stdout + r.stderr
    assert r.returncode == 2, text[-3000:]
    assert "Traceback" not in text and "EOFError" not in text, text[-3000:]
    assert "before every question was answered; nothing was written." in text, text[-3000:]
    assert sorted(p.name for p in tmp_path.iterdir()) == before


# ------------------------------------------------------------------ F456-71: POTC without a point count
def _diamond_parent(d):
    d.mkdir()
    src = SUITE / "2-dense-3d" / "diamond" / "SP"
    out = d / "diamond_sp.out"
    out.write_bytes(lzma.decompress((src / "diamond_sp.out.xz").read_bytes()))
    shutil.copyfile(src / "diamond_sp.d12", d / "diamond_sp.d12")
    (d / "diamond_sp.f9").write_bytes(b"x")
    return out


def test_gui_setup_potc_at_the_atoms_writes_its_deck(tmp_path):
    from mace.gui import setup as S
    parent = _diamond_parent(tmp_path / "parent")
    cache = {}

    def setup(answers, tag):
        return S.run_setup(S.Request({"answers": answers, "preview": True}), "opt2d3", "POTENTIAL",
                           tmp_path / f"w_{tag}", parent, parent.name, ("t", "POTENTIAL", tag),
                           lambda k: cache.get(pickle.dumps(k)), lambda k, v, n: cache.__setitem__(pickle.dumps(k), v))

    form = setup({}, "0")["form"]
    kind = [f["id"] for f in form if f["question"].startswith("Select type (1-")]
    r = setup({kind[0]: "POTC"}, "1")
    cfg = json.loads(r["json_text"])["configuration"]
    assert cfg["type"] == "POTC" and "n_points" not in cfg
    # POTC, then ICA NPU IPA = 0 0 0: the potential at every atom of the cell (manual p. 352)
    assert "POTC\n0 0 0\nEND" in r["deck"], r["deck"]


def test_cli_config_file_potc_at_the_atoms(tmp_path):
    _diamond_parent(tmp_path / "p")
    d = tmp_path / "p"
    (d / "potc.json").write_text(json.dumps({
        "version": "1.0", "type": "d3_configuration", "calculation_type": "POTENTIAL",
        "configuration": {"calculation_type": "POTENTIAL", "type": "POTC", "ica": 0,
                          "at_atoms": True, "all_atoms": True}}))
    r = _run(["opt2d3", "-i", "diamond_sp.out", "-t", "POTENTIAL", "--config-file", "potc.json"], d)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "POTC\n0 0 0\nEND" in (d / "diamond_potential.d3").read_text()


@pytest.mark.parametrize("conf, missing", [
    ({"type": "POT3"}, "n_points"),                                   # the 3D grid's points per direction (p. 351)
    ({"type": "POTM", "derivative_order": 0, "itol": 5}, "n_points"),  # the map plane's points (p. 353)
    ({"type": "POTC", "ica": 0, "custom_points": True}, "n_points"),  # NPU > 0 points of its own
    ({"type": "POTC", "ica": 2}, "z_range"),                          # ZM, ZP of the planes (p. 352)
])
def test_a_potential_without_its_own_fields_is_still_refused(conf, missing):
    from mace.codes.crystal.d3.d3_config import validate_d3_config
    ok, errors = validate_d3_config({"calculation_type": "POTENTIAL", **conf})
    assert not ok and any(missing in e for e in errors), errors


def test_potc_at_the_atoms_is_a_valid_config():
    from mace.codes.crystal.d3.d3_config import validate_d3_config
    ok, errors = validate_d3_config({"calculation_type": "POTENTIAL", "type": "POTC", "ica": 0, "at_atoms": True})
    assert ok, errors
