"""U-007 (UXR-116b 116b-07): ``mace.utils.setting.has_operators`` as two array comparisons, with the result of the
double loop it replaces.

The function decides the setting of every 3D cell MACE reads (the Inspector's setting rows, ``mace analyze symmetry``,
the deck writer's ``NewCifToD12._deck_hall`` check and the Builder's cell): the loop compared each Hall operator with
each cell operator in Python, 39,814 numpy comparisons for the suite's 16-atom diamond cell (138 of the 149 ms of its
structure read, ``shots-uxr/UXR-116b/logs/out/prof``). The reference loop is kept here, as it stood at ``e1dea1418``:

* every call the three setting test files make (``tests/test_bld_cell_setting.py``, ``test_cif_setting_reader.py``,
  ``test_cif_settings.py``, run in a child pytest with a spy that asks both forms) gives the loop's answer, and the
  three files keep every result;
* every pair of Hall settings of one space group (all 230), exact and with noisy translations, gives the loop's
  answer, True and False alike;
* no Hall operator: True; Hall operators and no cell operator: False; both empty: True (``np.stack`` of an empty
  list raises: the form must not use it);
* over five ``setting_rows`` calls (``mace.gui.structures``) on the 16-atom structure of
  ``examples/suite/2-dense-3d/diamond/PHONON_BAND/diamond_phonon_band.out``, the median time spent in the subset check
  is under a third of the reference loop's, and the median of the whole calls under three quarters, in the same process (the
  form of ``tests/test_perf_parity_startup.py``: the times print with MACE_PERF_TIMINGS=1).
"""
import json
import lzma
import os
import statistics
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SUITE_OUT = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "PHONON_BAND" / "diamond_phonon_band.out.xz"
SETTING_FILES = ("tests/test_bld_cell_setting.py", "tests/test_cif_setting_reader.py", "tests/test_cif_settings.py")


def reference(cell_ops, hall_ops, symprec, shortest_edge):
    """``has_operators`` at e1dea1418 (mace/utils/setting.py:125-135), the loop."""
    from mace.utils import setting
    tol = setting._tolerance(symprec, shortest_edge)
    have = [(np.rint(np.asarray(r)).astype(int), np.asarray(t, dtype=float)) for r, t in cell_ops]
    for rot, tra in hall_ops:
        if not any((rot == r).all() and np.all(np.abs((tra - t + 0.5) % 1.0 - 0.5) < tol) for r, t in have):
            return False
    return True


def test_the_empty_cases_answer_as_the_loop():
    from mace.utils import setting
    ops = setting.operators(setting.deck_hall(227))
    for cell, hall in (([], []), ([], ops), (ops, []), (ops, ops)):
        assert setting.has_operators(cell, hall, 1e-5, 1.0) is reference(cell, hall, 1e-5, 1.0), (len(cell), len(hall))
    assert setting.has_operators([], ops, 1e-5, 1.0) is False
    assert setting.has_operators(ops, [], 1e-5, 1.0) is True
    assert setting.has_operators([], [], 1e-5, 1.0) is True
    # generators (zip of spglib's arrays, as NewCifToD12 passes them) are read once, as by the loop
    rot = [r for r, _ in ops]
    tra = [t for _, t in ops]
    assert setting.has_operators(zip(rot, tra), iter(ops), 1e-5, 1.0) is True


def test_every_pair_of_settings_of_each_space_group_answers_as_the_loop():
    from mace.utils import setting
    rng = np.random.default_rng(7)
    n_true = n_false = 0
    for number in range(1, 231):
        halls = [e[0] for e in setting.hall_settings(number)][:6]
        for a in halls:
            cell = setting.operators(a)
            # spglib's translations of a noisy cell: within the tolerance, and once well outside it
            noisy = [(np.asarray(r, float) + rng.normal(0, 1e-9, (3, 3)), np.asarray(t, float) + rng.normal(0, 2e-5, 3))
                     for r, t in cell]
            off = [(r, np.asarray(t, float) + 0.01) for r, t in cell]
            for b in halls:
                want = setting.operators(b)
                for c, symprec, edge in ((cell, 1e-5, 1.0), (noisy, 1e-3, 4.0), (off, 1e-5, 1.0)):
                    got, ref = setting.has_operators(c, want, symprec, edge), reference(c, want, symprec, edge)
                    assert got is ref, (number, a, b, symprec)
                    n_true += ref
                    n_false += not ref
    assert n_true > 500 and n_false > 500, (n_true, n_false)


SPY = '''
import json, os
import numpy as np
from mace.utils import setting

_new = setting.has_operators
_count = {"calls": 0, "true": 0, "false": 0, "different": []}


def _reference(cell_ops, hall_ops, symprec, shortest_edge):
    tol = setting._tolerance(symprec, shortest_edge)
    have = [(np.rint(np.asarray(r)).astype(int), np.asarray(t, dtype=float)) for r, t in cell_ops]
    for rot, tra in hall_ops:
        if not any((rot == r).all() and np.all(np.abs((tra - t + 0.5) % 1.0 - 0.5) < tol) for r, t in have):
            return False
    return True


def _spy(cell_ops, hall_ops, symprec, shortest_edge):
    cell_ops, hall_ops = list(cell_ops), list(hall_ops)
    got, ref = _new(cell_ops, hall_ops, symprec, shortest_edge), _reference(cell_ops, hall_ops, symprec, shortest_edge)
    _count["calls"] += 1
    _count["true" if ref else "false"] += 1
    if got is not ref:
        _count["different"].append([len(cell_ops), len(hall_ops), symprec, shortest_edge, got, ref])
    return ref


def pytest_configure(config):
    setting.has_operators = _spy


def pytest_unconfigure(config):
    with open(os.environ["UXR2A_SPY_OUT"], "w") as fh:
        json.dump(_count, fh)
'''


def test_the_three_setting_files_keep_every_result_and_every_call_answers_as_the_loop(tmp_path):
    pytest.importorskip("ase", reason="the three setting files read CIFs with ASE")
    pytest.importorskip("spglib")
    (tmp_path / "uxr2a_spy.py").write_text(textwrap.dedent(SPY))
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME", "COLORTERM", "TERM")}
    env.update(PYTHONPATH=str(tmp_path), UXR2A_SPY_OUT=str(tmp_path / "spy.json"), PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:xdist", "-p", "uxr2a_spy",
                        "--basetemp", str(tmp_path / "bt"), *SETTING_FILES],
                       cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=1800)
    tail = r.stdout[-3000:] + r.stderr[-2000:]
    assert r.returncode == 0, tail
    assert " failed" not in r.stdout.splitlines()[-1] and " error" not in r.stdout.splitlines()[-1], tail
    spy = json.loads((tmp_path / "spy.json").read_text())
    assert spy["different"] == [], spy["different"][:10]
    assert spy["calls"] > 100 and spy["true"] and spy["false"], spy


def _diamond(tmp_path):
    from mace.gui import structures
    p = tmp_path / "diamond_phonon_band.out"
    p.write_bytes(lzma.decompress(SUITE_OUT.read_bytes()))
    s = structures.read_structure(p)
    assert len(s["numbers"]) == 16 and all(s["pbc"]), (len(s["numbers"]), s["pbc"])
    return s


def _median(fn, n=5):
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def test_the_setting_rows_of_a_16_atom_cell_take_under_a_third_of_the_loop_s_time(tmp_path, monkeypatch):
    """Measured inside setting_rows: the time spent in the subset check (the function this row changed) is under a
    third of the loop's, and the rows as a whole take under three quarters of their time with the loop. The rest of the
    rows' time is spglib's four datasets and ``setting._moved_ops`` (about 55 ms here on a loaded node), which the
    array form does not touch, so the whole read cannot reach a third of the loop's (UXR2-a's profile: 0.34)."""
    pytest.importorskip("spglib")
    pytest.importorskip("ase")
    from mace.gui import structures
    from mace.utils import setting
    s = _diamond(tmp_path)
    cell, frac, numbers = s["cell"], s["frac"], s["numbers"]
    rows = lambda: structures.setting_rows(cell, frac, numbers, 1e-3)  # noqa: E731
    first = rows()
    assert first.get("setting"), first

    def timed(fn):
        spent = []

        def wrapper(*a):
            t0 = time.perf_counter()
            try:
                return fn(*a)
            finally:
                spent.append(time.perf_counter() - t0)
        return wrapper, spent

    def measure(fn):
        wrapper, spent = timed(fn)
        monkeypatch.setattr(setting, "has_operators", wrapper)
        assert rows() == first                   # the same rows either way
        whole, inside = [], []
        for _ in range(5):
            spent.clear()
            t0 = time.perf_counter()
            rows()
            whole.append(time.perf_counter() - t0)
            inside.append(sum(spent))
        return statistics.median(whole), statistics.median(inside)

    new_rows, new_check = measure(setting.has_operators)
    loop_rows, loop_check = measure(reference)
    if os.environ.get("MACE_PERF_TIMINGS") == "1":
        print(f"\nsetting_rows, 16-atom diamond: {new_rows * 1e3:.1f} ms (arrays), {loop_rows * 1e3:.1f} ms (loop); "
              f"the subset check inside: {new_check * 1e3:.1f} ms, {loop_check * 1e3:.1f} ms")
    assert new_check < loop_check / 3, (new_check, loop_check)
    assert new_rows < 0.75 * loop_rows, (new_rows, loop_rows)
