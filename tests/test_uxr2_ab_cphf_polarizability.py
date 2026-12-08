"""The CPHF polarizability of a slab, chain or molecule is stored (U-382, EXT-04).

CRYSTAL prints no dielectric tensor for a structure without a volume, only "POLARIZABILITY TENSOR ALPHA (INDEPENDENT
COMPONENTS)" in bohr^3 (the suite's hBN slab CPHF: XX 30.5905 and ZZ 4.7404, YY left out as equal to XX; its FREQ run
with INTCPHF prints XX = YY = 30.5969 itself; polyacetylene 2264.0146, 17.4166, 5.5606; EC all six). The CPHF results
document showed it and nothing was stored. The tensor is completed by ``mace.elastic.tensor.cphf_fill`` and
``views.tensor3`` (b's one function); a printed set it does not complete stores nothing, with the reason. Independent
source: the printed rows, read here from the output text.
"""
import json
import lzma
import os
import re
import sqlite3
import subprocess
import sys

import pytest

from test_value_parity_routes import CLI, REPO_ROOT, cli

SUITE = REPO_ROOT / "examples" / "suite"
KEYS = ["cphf_polarizability_%s_bohr3" % c for c in ("xx", "yy", "zz", "xy", "xz", "yz", "iso")]


def _out(rel):
    return lzma.decompress((SUITE / (rel + ".out.xz")).read_bytes()).decode()


def _printed(text):
    """{component: alpha} of the static rows of the block, read here."""
    head = text.index("POLARIZABILITY TENSOR  ALPHA (INDEPENDENT COMPONENTS)")
    rows = re.findall(r"^\s+0\.000\s+([XYZ]{2})\s+(-?\d+\.\d+)\s+-?\d+\.\d+\s*$", text[head:head + 1500], re.M)
    return {c: float(v) for c, v in rows}


def _extract(tmp_path, *rels):
    for rel in rels:
        d = tmp_path / "s" / os.path.dirname(rel)
        d.mkdir(parents=True, exist_ok=True)
        (d / (os.path.basename(rel) + ".out")).write_text(_out(rel))
    cli(tmp_path, "analyze", "--extract-properties", tmp_path / "s", "--db-path", tmp_path / "m.db")
    with sqlite3.connect(str(tmp_path / "m.db")) as conn:
        rows = conn.execute("SELECT c.output_file, p.property_name, p.property_value, p.property_value_text "
                            "FROM properties p JOIN calculations c ON c.calc_id = p.calc_id").fetchall()
    got = {}
    for f, n, v, t in rows:
        got.setdefault(os.path.basename(f), {})[n] = v if v is not None else t
    return got


CASES = {
    "3-slab-2d/hBN/CPHF/hBN_cphf": (30.5905, 30.5905, 4.7404, 0.0, 0.0, 0.0),
    "3-slab-2d/hBN/FREQ/hBN_freq": (30.5969, 30.5969, 4.7400, 0.0, 0.0, 0.0),
    "4-polymer-1d/polyacetylene/CPHF/polyacetylene_cphf": (2264.0146, 17.4166, 5.5606, 0.0, 0.0, 0.0),
    "5-molecule-0d/EC/CPHF/EC_cphf": (32.3025, 42.2627, 31.9121, -1.0105, 1.8254, -8.8848),
}


def test_the_printed_blocks():
    """V2: what each output prints (hBN's CPHF leaves YY out; the FREQ run prints it, equal to XX)."""
    assert _printed(_out("3-slab-2d/hBN/CPHF/hBN_cphf")) == {"XX": 30.5905, "ZZ": 4.7404}
    p = _printed(_out("3-slab-2d/hBN/FREQ/hBN_freq"))
    assert p["XX"] == p["YY"] == 30.5969
    assert len(_printed(_out("5-molecule-0d/EC/CPHF/EC_cphf"))) == 6


def test_slab_chain_and_molecule_store_the_tensor_through_the_cli(tmp_path):
    got = _extract(tmp_path, *CASES)
    for rel, want in CASES.items():
        p = got[os.path.basename(rel) + ".out"]
        vals = [p.get(k) for k in KEYS]
        assert vals[:6] == pytest.approx(list(want), abs=1e-12), rel
        assert vals[6] == pytest.approx(sum(want[:3]) / 3, abs=1e-12), rel
        printed = _printed(_out(rel))
        for c, v in printed.items():          # every printed component as printed
            assert p["cphf_polarizability_%s_bohr3" % c.lower()] == v


def test_a_3d_cphf_run_stores_none_of_them(tmp_path):
    got = _extract(tmp_path, "2-dense-3d/diamond/CPHF/diamond_cphf")
    assert not set(KEYS) & set(got["diamond_cphf.out"])


def test_a_set_cphf_fill_does_not_complete_stores_nothing(tmp_path):
    """A chain with a 3-, 4- or 6-fold axis along x would print XX and YY: made here from the hBN slab's output
    (its ZZ row relabeled YY)."""
    text = _out("3-slab-2d/hBN/CPHF/hBN_cphf").replace("  0.000   ZZ       4.7404", "  0.000   YY       4.7404")
    from mace.elastic import analysis
    from mace.properties.defs import mechanics
    alpha, why = mechanics.cphf_polarizability(analysis.analyze(text))
    assert alpha == {}
    assert why.startswith("CRYSTAL printed only XX, YY of the polarizability tensor")
    d = tmp_path / "s" / "hBN"
    d.mkdir(parents=True)
    (d / "hBN_cphf.out").write_text(text)
    cli(tmp_path, "analyze", "--extract-properties", tmp_path / "s", "--db-path", tmp_path / "m.db")
    with sqlite3.connect(str(tmp_path / "m.db")) as conn:
        names = {r[0] for r in conn.execute("SELECT property_name FROM properties")}
        prov = conn.execute("SELECT property_value_text FROM properties WHERE property_name = "
                            "'extraction_provenance'").fetchone()[0]
    assert not set(KEYS) & names
    assert "CRYSTAL printed only XX, YY of the polarizability tensor" in json.loads(prov)["derived"][
        "mechanics_derived"]["reason"]


def test_analyze_elastic_says_what_it_filled(tmp_path):
    p = tmp_path / "hBN_cphf.out"
    p.write_text(_out("3-slab-2d/hBN/CPHF/hBN_cphf"))
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "PYTHONPATH")}
    r = subprocess.run([sys.executable, str(CLI), "--no-banner", "analyze", "elastic", str(p)], cwd=str(tmp_path),
                       env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "  not printed by CRYSTAL, equal by symmetry: YY = XX" in r.stdout


def test_the_parity_producer_gives_the_stored_keys(tmp_path):
    from mace.properties import parity
    p = tmp_path / "EC_cphf.out"
    p.write_text(_out("5-molecule-0d/EC/CPHF/EC_cphf"))
    got = parity._mechanics_results(p, "CPHF")
    assert [got[k] for k in KEYS[:6]] == list(CASES["5-molecule-0d/EC/CPHF/EC_cphf"])
