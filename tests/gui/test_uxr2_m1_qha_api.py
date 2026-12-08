"""U-155: the QHA results document shows the thermal expansion the database stores, read through the GUI's mechanics
route (mace/elastic/views.py document() and qha_figure("expansion")), on the example suite's diamond QHA (UXR-G2b
G2b-26, the audit's r04). The stored qha_thermal_expansion_300k_per_k is CRYSTAL's Grueneisen table at 300 K
("300.00 0.43112E-06"); the Helmholtz table's last row ("300.00 ... -0.89198E-21") is a numerical end effect. The
tile, the table's alpha_V column, the CSV export and the alpha(T) plot read one table, so the 300 K row equals the
tile. The stored keys are read back from materials.db after a folder build through mace_cli.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from test_uxr2_aa_util import SUITE, suite_rows, unpack  # noqa: E402
from mace.gui import cache as gui_cache  # noqa: E402
from mace.gui import mechanics_routes as MR  # noqa: E402

MECH = ROOT / "tests" / "data" / "hpcc_116" / "mechanics"


class _St:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.parse_cache = gui_cache.ParseCache()

    def resolve(self, rel, must_exist=True):
        t = (self.root / rel).resolve()
        if t != self.root and self.root not in t.parents:
            raise PermissionError("outside the served directory")
        if must_exist and not t.exists():
            raise FileNotFoundError(rel)
        return t

    def rel(self, p):
        return Path(p).resolve().relative_to(self.root).as_posix()


class _Handler:
    def __init__(self, root):
        self.state = _St(root)
        self.headers = {}

    def _json(self, obj, status=200):
        return status, obj

    def _error(self, status, msg):
        return status, {"error": msg}


def _get(h, route, **q):
    return MR.handle(h, "GET", route, {k: [v] for k, v in q.items()})


@pytest.fixture(scope="module")
def diamond(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("m1_qha")
    root = unpack(SUITE / "2-dense-3d" / "diamond" / "QHA", tmp / "root")
    (root / "dia_qha.out").write_bytes((MECH / "dia_qha.out").read_bytes())
    stored, _ = suite_rows(tmp / "rows", "2-dense-3d", "diamond", "QHA")
    return _Handler(root), stored


def test_the_tile_is_the_stored_thermal_expansion(diamond):
    h, stored = diamond
    assert stored["qha_thermal_expansion_300k_per_k"] == 4.3112e-07
    code, body = _get(h, "elastic/document", path="diamond_qha.out")
    assert code == 200 and body["kind"] == "QHA", body
    ex = body.get("qha_expansion")
    assert ex, "the document carries no thermal expansion as the database stores it: the tile reads the Helmholtz table"
    assert ex["value_300k"] == stored["qha_thermal_expansion_300k_per_k"], (ex["value_300k"], stored)
    assert ex["source"] == "gruneisen"


def test_the_series_is_the_stored_keys_table(diamond):
    h, stored = diamond
    code, f = _get(h, "elastic/figure", path="diamond_qha.out", view="expansion")
    assert code == 200, f
    s = f["series"][0]
    at = dict(zip(s["x"], s["y"]))
    assert at[300.0] == stored["qha_thermal_expansion_300k_per_k"], (at[300.0], stored["qha_thermal_expansion_300k_per_k"])
    w = (298.15 - 294.08) / (300.0 - 294.08)
    assert at[294.08] + (at[300.0] - at[294.08]) * w == pytest.approx(stored["qha_thermal_expansion_298k_per_k"], rel=1e-12)
    _, body = _get(h, "elastic/document", path="diamond_qha.out")
    ex = body.get("qha_expansion") or {}
    assert (ex.get("temperature_k"), ex.get("alpha_per_k")) == (s["x"], s["y"])     # the table and the CSV read these


def test_a_run_without_the_grueneisen_table_keeps_the_helmholtz_series(diamond):
    h, _ = diamond
    _, body = _get(h, "elastic/document", path="dia_qha.out")
    q, ex = body["data"]["qha"], body.get("qha_expansion") or {}
    assert ex.get("source") == "helmholtz" and ex.get("alpha_per_k") == q["alpha_v_per_k"]
    i = q["temperature_k"].index(300.0)
    assert ex["value_300k"] == q["alpha_v_per_k"][i] == 4.1522e-07


@pytest.mark.parametrize("view", ["volume", "bulk"])
def test_v_and_b_of_t_are_the_printed_points(diamond, view):
    h, _ = diamond
    _, f = _get(h, "elastic/figure", path="diamond_qha.out", view=view)
    assert [(s["role"], s.get("line")) for s in f["series"]] == [("points", None)] * len(f["series"]), f["series"]
