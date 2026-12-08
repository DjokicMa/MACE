"""A hybrid Quantum ESPRESSO run's "SCF cycles" counts its outer EXX iterations (U-386, EXT-14).

The XML's n_scf_steps is the last inner SCF of a hybrid run (the suite's EC relax: 1, after 35 outer EXX iterations,
one "est. exchange err (dexx)" line each); it was stored as the run's SCF cycles. It is kept under
qe_scf_inner_cycles, and scf_cycles is the outer count; a non-hybrid run is unchanged (NiO 10, graphene 6).
Independent source: the output's dexx and "convergence has been achieved in N iterations" lines, read here.
"""
import lzma
import re
import shutil
import sqlite3

import pytest

from test_value_parity_routes import REPO_ROOT, cli

SUITE = REPO_ROOT / "examples" / "suite" / "qe"
CASES = {"5-molecule-0d/EC/OPT-atoms-only": (35, 1), "2-dense-3d/diamond/SP": (3, 1), "3-slab-2d/hBN/SP": (3, 2),
         "2-dense-3d/NiO/SP": (10, None), "3-slab-2d/graphene/SP": (6, None)}


def _copy(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        if p.name.endswith(".xz"):
            (dst / p.name[:-3]).write_bytes(lzma.decompress(p.read_bytes()))
        elif p.is_file():
            shutil.copyfile(p, dst / p.name)
    return dst


def _printed(folder):
    text = next(folder.glob("*.pwo")).read_text()
    dexx = len(re.findall(r"^\s+est\. exchange err \(dexx\)", text, re.M))
    inner = int(re.findall(r"convergence has been achieved in\s+(\d+) iterations", text)[-1])
    return (dexx, inner) if dexx else (inner, None)


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("qe")
    for rel in CASES:
        _copy(SUITE / rel, tmp / "s" / rel)
    cli(tmp, "analyze", "--extract-properties", tmp / "s", "--db-path", tmp / "m.db")
    with sqlite3.connect(str(tmp / "m.db")) as conn:
        rows = conn.execute("SELECT c.output_file, p.property_name, p.property_value FROM properties p "
                            "JOIN calculations c ON c.calc_id = p.calc_id WHERE p.property_name IN "
                            "('scf_cycles', 'qe_scf_inner_cycles', 'qe_exx_outer_iterations')").fetchall()
    got = {}
    for f, n, v in rows:
        got.setdefault(f.replace("\\", "/"), {})[n] = v
    return tmp, got


@pytest.mark.parametrize("rel", list(CASES))
def test_scf_cycles(stored, rel):
    tmp, got = stored
    row = next(v for f, v in got.items() if ("/" + rel + "/") in f)
    assert _printed(tmp / "s" / rel) == CASES[rel]
    outer, inner = CASES[rel]
    assert (row.get("scf_cycles"), row.get("qe_scf_inner_cycles")) == (outer, inner)
    if inner is not None:
        assert row["qe_exx_outer_iterations"] == outer


def test_the_key_is_registered_and_labeled():
    from mace.properties import display
    from mace.utils import property_keys
    k = property_keys.key("qe_scf_inner_cycles")
    assert (k.unit, k.type) == ("cycles", "int")
    assert display.describe("qe_scf_inner_cycles")["label"] == "SCF cycles of the last inner loop"
