"""Golden item 19 (the GUI payloads: read_out, /api/out/summary, bz, kpath, transport) and the
pure tests of its case list, driver, path stripping and rounding."""
import re
from pathlib import Path

import pytest

from corpus_golden import item_19 as I
from corpus_golden.run import CASE_ID_RE, REPO_ROOT, Context, golden_params


@pytest.mark.parametrize("case_id", golden_params(19))
def test_item_19(case_id, golden):
    golden.check(19, case_id)


def _cases(corpus=None):
    return I.cases(Context(REPO_ROOT, corpus))


def test_case_ids_unique_and_valid():
    ids = [c.id for c in _cases()]
    assert len(ids) == len(set(ids))
    assert all(CASE_ID_RE.fullmatch(i) and i != "ALL" for i in ids)


def test_repo_case_counts():
    cs = _cases()
    by = {}
    for c in cs:
        key = (c.params["kind"], c.params.get("what", ""), c.source)
        by[key] = by.get(key, 0) + 1
    assert all(c.params["src"] == "repo" for c in cs)
    assert by[("results", "transport", "repo")] == 30 and by[("results", "bandpath", "repo")] == 15
    assert by[("readout", "", "repo")] == by[("outsum", "", "repo")]
    assert sum(by.values()) == 107 * 2 + 45        # 63 CRYSTAL outputs at F_P3; + CRY-PROP-a's and -b's (V1-P456)
    # CI mode runs the CI_FOLDERS outputs and every results case; the rest wait for the corpus
    ci = [c for c in cs if c.source == "repo" and c.params["kind"] != "results"]
    assert ci and all(c.params["rel"].split("/")[0] in I.CI_FOLDERS for c in ci)
    assert len([c for c in cs if c.source == "repo"]) < 125


def test_results_cases_are_files_the_routes_take():
    cs = [c for c in _cases() if c.params["kind"] == "results"]
    for c in cs:
        name = c.params["rel"]
        assert not name.endswith((".out", ".xz"))
        if c.params["what"] == "transport":
            assert c.params["rel"].startswith("TRANSPORT/") and re.search(r"\.(KAPPA|SIGMAS?|SEEBECK|TDF)\.dat$", name, re.I)
        else:
            assert c.params["rel"].startswith("BAND/") and name.endswith((".BAND.DAT", ".f25", ".d3"))


def test_corpus_cases(tmp_path):
    for name in ("SP", "BAND", "TRANSPORT", "EMPTY"):
        (tmp_path / name).mkdir()
    (tmp_path / "SP" / "a.out").write_text("")
    (tmp_path / "BAND" / "b.out").write_text("")
    for n in ("b.BAND.DAT", "b.f25", "b.d3", "b.png"):
        (tmp_path / "BAND" / n).write_text("")
    for n in ("t.KAPPA.dat", "t.TDF.dat", "t.d3"):
        (tmp_path / "TRANSPORT" / n).write_text("")
    repo = len(_cases())
    extra = [c for c in _cases(tmp_path) if c.params["src"] == "corpus"]
    assert len(_cases(tmp_path)) == repo + len(extra)
    assert all(c.params["src"] == "corpus" for c in extra)
    got = sorted((c.params["kind"], c.params.get("what", ""), c.params["material"], c.params["rel"]) for c in extra)
    assert got == sorted([
        ("readout", "", "BAND", "b.out"), ("outsum", "", "BAND", "b.out"),
        ("readout", "", "SP", "a.out"), ("outsum", "", "SP", "a.out"),
        ("results", "bandpath", "BAND", "b.BAND.DAT"), ("results", "bandpath", "BAND", "b.f25"),
        ("results", "bandpath", "BAND", "b.d3"),
        ("results", "transport", "TRANSPORT", "t.KAPPA.dat"), ("results", "transport", "TRANSPORT", "t.TDF.dat")])


@pytest.mark.parametrize("kind,what", [("readout", ""), ("outsum", ""), ("results", "transport"), ("results", "bandpath")])
def test_driver_sets_path_before_any_mace_import(kind, what):
    spec = {"kind": kind, "what": what, "path": "/w/s/x.out", "root": "/w/s", "rel": "x.out"}
    text = I.build_driver(spec, Path("/fake/repo"), Path("/w/mace_path.txt"), Path("/w/payload.json"))
    lines = text.splitlines()
    assert lines[0] == "import sys; sys.path.insert(0, '/fake/repo')"
    first = next(i for i, ln in enumerate(lines) if re.match(r"\s*(import mace|from mace)", ln))
    assert first == 1
    compile(text, "<driver>", "exec")


def test_driver_calls_the_route_producers():
    spec = {"kind": "x", "what": "", "path": "p", "root": "r", "rel": "p"}
    text = I.build_driver(spec, Path("/r"), Path("/s"), Path("/d"))
    for call in ("structures.read_out(path)", "outindex.summary(outindex.build(path", "live=False",
                 "results.transport_data(path, None, None, None, inside=inside)",
                 "results.bz_data(path, inside=inside)", "results.kpath_info(path, inside=inside)"):
        assert call in text


def test_strip_paths_and_pin():
    got = I.strip_paths({"/w/s/a": ["/w/s/x.out and /w/c", 1]}, [("/w/s", "@WORK@"), ("/w/c", "@WORK@")])
    assert got == {"@WORK@/a": ["@WORK@/x.out and @WORK@", 1]}
    assert I.pin({"a": [1.00000000049, -0.0, float("inf")], "b": 3, "c": "x"}) == \
        {"a": [1.0, 0.0, float("inf")], "b": 3, "c": "x"}
    assert I.pin([0.1234567894, 0.1234567896]) == [0.123456789, 0.12345679]


def test_pin_rounds_a_decimal_midpoint_the_same_on_every_cpu():
    # K2-PIN-ROUND: CRYSTAL prints finite decimals, so a value can sit on a 9-decimal midpoint (-0.0003567975); the
    # CPU's math kernels put its last bit on either side (dev-intel18 and dev-amd20 in OPT__1_dia_opt_BULK_OPTGEOM's
    # and OPT__3_dia3_opt_rev1's outsum), and one rounding to 9 decimals then gave two pins
    a, b = -0.0003567974999996171, -0.00035679750000006116
    assert I.pin(a) == I.pin(b) == -0.000356798
    assert I.pin({"x": [a]}) == I.pin({"x": [b]})
    # a difference above the CPU's noise (1e-12) still shows
    assert I.pin(-0.000356797499) != I.pin(-0.0003567975)
