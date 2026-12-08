"""P4-C1a: the GUI's CRYSTAL-text readers go through the one reader, and Clean reports its real step count.

1. ``gui.structures._out_dimensionality`` and ``gui.filekind.dim_of_head`` give
   ``mace.codes.crystal.dimensionality.from_text``'s value (None -> 3, their documented default) on the
   edited-geometry fixtures, every output of the suite (tests/, examples/) and, when the read-only corpus
   test/ is present, every corpus output (decision 23; listed change P4-text-gui).
2. Importing ``mace.gui.structures`` or ``mace.gui.filekind`` does not load the reader; calling one does.
3. Clean (``mace.preopt.clean.clean``, the GUI's spring relaxation and ``mace preopt --method springs``)
   reports the FIRE steps it took: ASE's ``Dynamics.irun`` yields once before the first step, and that
   yield was counted, so a 200-step limit showed 201 (A13; listed change P4-clean-steps).
"""
import json
import lzma
import subprocess
import sys

import pytest

from helpers import CORPUS, REPO_ROOT, mace_env, run_mace
from listed_p4_text_gui import clean_problem

FIXTURES = REPO_ROOT / "tests" / "data" / "crystal_dimensionality"
CORPUS_FLOOR = 700


def _text(path):
    raw = path.read_bytes()
    if path.name.endswith(".xz"):
        raw = lzma.decompress(raw)
    return raw.decode("utf-8", "replace")


def _suite_outputs():
    found = []
    for top in ("tests", "examples"):
        for pattern in ("*.out", "*.out.xz"):
            found += [p for p in (REPO_ROOT / top).rglob(pattern) if p.is_file()]
    return sorted(set(found))


def _disagreements(paths):
    from mace.codes.crystal.dimensionality import from_text
    from mace.gui import filekind, structures
    bad = []
    for path in paths:
        text = _text(path)
        value, _ = from_text(text)
        want = 3 if value is None else value
        got = (structures._out_dimensionality(text.splitlines()),
               structures._out_dimensionality(text.splitlines(True)),     # the outindex head keeps line ends
               filekind.dim_of_head(text.splitlines()))
        if got != (want, want, want):
            bad.append((str(path.relative_to(REPO_ROOT)), want, got))
    return bad


def test_fixtures_follow_the_one_reader():
    paths = sorted(FIXTURES.glob("*.out"))
    assert len(paths) >= 7
    assert _disagreements(paths) == []


def test_suite_outputs_follow_the_one_reader():
    paths = _suite_outputs()
    assert len(paths) >= 130, len(paths)
    assert _disagreements(paths) == []


@pytest.mark.skipif(not CORPUS.is_dir() or not any(CORPUS.iterdir()),
                    reason="the real CRYSTAL corpus (test/) is not here")
def test_corpus_outputs_follow_the_one_reader():
    paths = sorted(p for p in CORPUS.rglob("*.out") if p.is_file())
    assert len(paths) >= CORPUS_FLOOR, len(paths)
    assert _disagreements(paths) == []


@pytest.mark.parametrize("text,want", [
    (" INFORMATION **** SET_MPP **** PCRYSTAL CALCULATION\n", 3),
    (" SLAB CALCULATION\n", 2),
    (" MOLECULAR CALCULATION\n GEOMETRY FOR WAVE FUNCTION - DIMENSIONALITY OF THE SYSTEM    0\n", 0),
    ("", 3),
])
def test_constructed_texts(text, want):
    from mace.gui import filekind, structures
    assert structures._out_dimensionality(text.splitlines()) == want
    assert filekind.dim_of_head(text.splitlines()) == want


@pytest.mark.parametrize("module", ["mace.gui.structures", "mace.gui.filekind"])
def test_reader_loads_only_when_called(module):
    code = (
        "import sys, importlib\n"
        f"m = importlib.import_module({module!r})\n"
        "r = 'mace.codes.crystal.dimensionality'\n"
        "before = r in sys.modules\n"
        "f = m._out_dimensionality if hasattr(m, '_out_dimensionality') else m.dim_of_head\n"
        "v = f([' SLAB CALCULATION'])\n"
        "print(before, r in sys.modules, v)\n"
    )
    env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": str(REPO_ROOT), "MPLBACKEND": "Agg"}
    p = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=env, capture_output=True,
                       text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    assert p.stdout.split() == ["False", "True", "2"]


# --- A13: Clean's step count -------------------------------------------------------------------------

# Two carbon atoms 1.4 A apart: one spring, 13 FIRE steps to fmax 1e-3 (14 before A13).
C2 = {"symbols": "CC", "positions": [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]}
C2_CONVERGES_AT = 13


@pytest.fixture
def clean():
    pytest.importorskip("ase")          # CI's base test set has no ase; the optional-deps job runs these
    from mace.preopt.clean import clean
    return clean


def test_clean_step_limit_reports_the_limit(clean):
    r = clean(clean_problem(C2), max_steps=5, time_limit=60)
    assert not r["converged"] and r["steps"] == 5


def test_clean_converged_reports_the_steps_taken(clean):
    r = clean(clean_problem(C2), time_limit=60)
    assert r["converged"] and r["steps"] == C2_CONVERGES_AT
    r = clean(clean_problem(C2), max_steps=C2_CONVERGES_AT, time_limit=60)
    assert r["converged"] and r["steps"] == C2_CONVERGES_AT


def test_clean_should_stop_once_per_step(clean):
    calls = []
    r = clean(clean_problem(C2), time_limit=60, should_stop=lambda: calls.append(1) or len(calls) >= 3)
    assert not r["converged"] and r["steps"] == len(calls) == 3


def test_preopt_cli_reports_the_step_limit(tmp_path):
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    (tmp_path / "c2.xyz").write_text("2\nC2\nC 0 0 0\nC 1.4 0 0\n")
    p = run_mace("preopt", "c2.xyz", "--method", "springs", "--steps", "5", "--json", cwd=tmp_path,
                 env=mace_env(tmp_path), stdin=None, timeout=300)
    assert p.returncode == 0, p.stderr
    report = json.loads(p.stdout[p.stdout.index("{"):])
    springs = [a for a in report["attempts"] if a["method"] == "springs"]
    assert springs and springs[0]["steps"] == 5 and springs[0]["converged"] is False
    assert "after 5 steps" in report["summary"]
