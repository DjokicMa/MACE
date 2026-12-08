"""F456-58 (FIX-P456e): a framework whose atoms overlap is refused, on every framework route (``framework.build``,
``framework.enumerate`` and its variants, ``framework.swap_slot``, ``framework.build_epinet``), with the pair, the
distance and the limit; the limit is the kinds' setting ``framework.overlap`` (round 140 Q5 = a, as recorded:
"refuse a framework whose atoms overlap; adjustable limit"; decision 58). The rule is ``fragments.overlap``, R-frag-5's
rule on the whole structure, written so other kinds can call it.

Part A replays the PORMAKE worker (``tests/data/builder_frameworks/transcript.jsonl``, the real worker's answers);
part B runs only where ``mace build setup pormake`` made the environment.

Sources of the expected values (VERIFY_RULES V2):
- the structures: the transcript's own answers (PORMAKE 0.2.3), and in part B the live worker;
- every distance: computed here from the answer's coordinates by a plain loop over the 27 nearest images (never by
  the product's neighbor search);
- the radii: B. Cordero et al., Dalton Trans. 2008, 2832, Table 2 (H 0.31, B 0.84, C sp3 0.76, N 0.71, O 0.66,
  Mg 1.41, Cr 1.39, Fe low-spin 1.32, Cu 1.32, Y 1.90, Cd 1.44, La 2.07, Ce 2.04, Nd 2.01, U 1.96 Å), the covalent
  radii MACE's bond rule draws with; two metals take them as they are, a metal beside a nonmetal its bond radius,
  for Cd R. D. Shannon's six-coordinate Cd2+ radius 0.95 Å (Acta Cryst. A32, 751 (1976)) + 0.785 Å = 1.735 Å
  (the rule's BOND_EXTRA, ``mace/gui/structures.py``);
- the default 0.5: R-frag-5's tolerance ("the shared bond rule at half its sum", BUILDER.md §15.4,
  ``fragments.OVERLAP_RULE``);
- part B's numbers: EPI-R0's live census (``briefs/P7/EPI-R0.handoff.md``: fnf 0.063 Å, ftw 0.08 Å, pcu 1.304 Å) and
  REVIEW-P456-D's run (ftw 0.128 Å on another machine): the test asserts the refusal, not those digits.
"""
import itertools
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from helpers import MACE_CLI, REPO_ROOT

DATA = REPO_ROOT / "tests" / "data" / "builder_frameworks"
TRANSCRIPT = DATA / "transcript.jsonl"
REPLAY = DATA / "replay_worker.py"
KINDS = ("framework.build", "framework.enumerate", "framework.swap_slot", "framework.build_epinet")
#: Cordero et al. 2008, Table 2 (Å)
RADII = {1: 0.31, 5: 0.84, 6: 0.76, 7: 0.71, 8: 0.66, 12: 1.41, 24: 1.39, 26: 1.32, 29: 1.32, 39: 1.90, 48: 1.44,
         57: 2.07, 58: 2.04, 60: 2.01, 92: 1.96}
BOND_RADIUS = {**RADII, 48: 0.95 + 0.785}
NONMETALS = {1, 5, 6, 7, 8}
SYMBOL = {1: "H", 5: "B", 6: "C", 7: "N", 8: "O"}
#: the recorded enumeration (record_transcript.py ENUM, as tests/test_bld_frameworks.py)
ENUM = {"framework.topologies": "pcu, cds",
        "framework.node_set": "N559, N628, N504, N533, N105, N106, N123, N5, N223, N4, N575, N448, N557, N3",
        "framework.edge_set": "E27, E44, E19, E38, none"}
TEXT = ("Atoms {i} ({a}) and {j} ({b}) are {d} Å apart, under the overlap limit {limit} × the sum of their bond "
        "radii ({cut} Å); nothing was built")


def _lines():
    return [json.loads(x) for x in TRANSCRIPT.read_text(encoding="utf-8").splitlines() if x.strip()]


def _answer(topology, nodes, edges=None):
    for line in _lines():
        r = line.get("request", {})
        if (r.get("op"), r.get("topology"), r.get("nodes"), r.get("edges")) == ("build", topology, nodes, edges):
            return line["answer"]
    raise AssertionError(f"the transcript has no build of {topology} {nodes} {edges}")


def _sum(a, b):
    if a in NONMETALS or b in NONMETALS:
        return BOND_RADIUS[a] + BOND_RADIUS[b]
    return RADII[a] + RADII[b]


def _closest(numbers, positions, cell, pbc=(True, True, True), limit=0.5):
    """The rule's pair, by a plain image loop: of the pairs nearer than ``limit`` × their radii sum, the shortest
    (equal to 1e-6 Å by the atoms' order), as (sum, d, i, j); None without one."""
    pos, cell = np.asarray(positions, float), np.asarray(cell, float)
    best = None
    rng = [range(-1, 2) if p else range(0, 1) for p in pbc]
    for image in itertools.product(*rng):
        shift = np.asarray(image, float) @ cell
        for i in range(len(pos)):
            for j in range(i, len(pos)):
                if i == j and image == (0, 0, 0):
                    continue
                d = float(np.linalg.norm(pos[j] + shift - pos[i]))
                total = _sum(numbers[i], numbers[j])
                if d < limit * total and (best is None or (round(d, 6), i, j) < best[1:4]):
                    best = (total, round(d, 6), i, j, d)
    return best


def _expected(ans, limit=0.5):
    s = ans["structure"]
    nums = [int(z) for z in s["numbers"]]
    total, _, i, j, d = _closest(nums, s["positions"], s["cell"], limit=limit)
    return TEXT.format(i=i + 1, a=SYMBOL[nums[i]], j=j + 1, b=SYMBOL[nums[j]], d=f"{d:.2f}", limit=f"{limit:g}",
                       cut=f"{limit * total:.2f}")


@pytest.fixture
def replayed(tmp_path, monkeypatch):
    """test_bld_frameworks.py's fixture: a ready (fake) environment with the recorded tables, the replaying worker."""
    from mace.builder import deps, frameworks
    import test_bld_frameworks as tbf
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdgd"))
    tbf._make_env(tmp_path / "xdgd", tables=tbf._tables())
    monkeypatch.setattr(frameworks, "WORKER_ARGV", [sys.executable, str(REPLAY), str(TRANSCRIPT)])
    deps.reset()
    yield tmp_path / "xdgd"
    deps.reset()


def _run(kind, **values):
    from mace import builder
    return builder.run(builder.get(kind), values=values)


# --- (A) the setting --------------------------------------------------------------------------------------------

def test_every_framework_kind_has_the_overlap_limit_at_r_frag_5s_tolerance():
    from mace import builder
    from mace.builder import fragments
    assert fragments.OVERLAP_RULE["tolerance"] == 0.5
    specs = [{s.key: s for s in builder.get(k).params}["framework.overlap"] for k in KINDS]
    first = specs[0]
    assert (first.type, first.default, first.required, first.units) == ("float", 0.5, False, None)
    assert (first.constraints.min, first.constraints.max) == (0.0, 1.0) and first.advanced is True
    assert first.label == "Overlap limit" and first.section == "fit"
    assert all(s.to_dict() == first.to_dict() for s in specs)


# --- (A) the replayed builds --------------------------------------------------------------------------------------

def test_an_overlapping_framework_is_refused_with_the_pair_the_distance_and_the_limit(replayed):
    from mace.core.refusal import RefusedError
    want = _expected(_answer("cds", ["N448"], ["E19"]))   # O-H 0.25 Å in the transcript's own coordinates
    with pytest.raises(RefusedError) as exc:
        _run("framework.build", **{"framework.topology": "cds", "framework.nodes": "N448", "framework.edges": "E19"})
    r = exc.value.refusals[0]
    assert (r.reason, r.axis, r.category) == (want, "framework.overlap", "structure")
    assert "(O) and" in want and "(H) are 0.25 Å apart" in want


def test_the_limit_is_the_setting_and_zero_turns_the_check_off(replayed):
    from mace.core.refusal import RefusedError
    n575 = {"framework.topology": "cds", "framework.nodes": "N575"}        # O-C 0.58 Å: 0.41 of the radii sum
    with pytest.raises(RefusedError) as exc:
        _run("framework.build", **n575)
    assert exc.value.refusals[0].reason == _expected(_answer("cds", ["N575"]))
    assert _run("framework.build", **n575, **{"framework.overlap": 0.4}).structure.n_sites == 24
    with pytest.raises(RefusedError) as exc:
        _run("framework.build", **n575, **{"framework.overlap": 0.45})
    assert exc.value.refusals[0].reason == _expected(_answer("cds", ["N575"]), 0.45)
    n448 = {"framework.topology": "cds", "framework.nodes": "N448", "framework.edges": "E19"}  # 0.26 of the sum
    assert _run("framework.build", **n448, **{"framework.overlap": 0.25}).structure.n_sites == 42
    assert _run("framework.build", **n448, **{"framework.overlap": 0}).structure.n_sites == 42
    with pytest.raises(RefusedError):
        _run("framework.build", **n448, **{"framework.overlap": 0.26})


def test_sound_replayed_frameworks_still_build(replayed):
    hk = _run("framework.build", **{"framework.topology": "tbo", "framework.nodes": "N10, N409"}).structure
    assert hk.n_sites == 624
    from mace import builder
    swapped = builder.run(builder.get("framework.swap_slot"), source=hk,
                          values={"swap.slot": "edge:0-1", "swap.block": "E41"})
    assert swapped.structure.n_sites == 1200


def test_the_enumeration_skips_and_counts_the_overlapping_candidates(replayed):
    from mace.builder import frameworks as fw

    class Ctx:
        lines = []

        def progress(self, frac, text="", force=False):
            self.lines.append(text)

        def check(self):
            pass
    combos = list(fw.combinations(ENUM))
    refused = {(t, tuple(n), e) for t, n, e in combos
               if (t, list(n), None if e == "none" else [e]) in [("cds", ["N448"], ["E19"]), ("cds", ["N575"], None)]}
    assert len(combos) == 70 and len(refused) == 2
    ctx = Ctx()
    got = list(fw.enumerate(None, ENUM, ctx=ctx))
    keys = [(v["topology"], tuple(v["nodes"]), v["edges"][0]) for _, v in got]
    combos_req = [(t, list(n), None if e == "none" else [e]) for t, n, e in combos]
    no_fit = sum(1 for line in _lines() if line.get("request", {}).get("op") == "build"
                 and (line["request"].get("topology"), line["request"].get("nodes"),
                      line["request"].get("edges")) in combos_req
                 and line["answer"].get("code") == "R-fw-3")
    assert no_fit == 10
    assert len(got) == 70 - no_fit - 2 and not refused & set(keys)
    assert ctx.lines[-1] == ("12 of 70 combinations skipped (10 with no fit within RMSD 0.3 Å or wrong connection "
                             "points; 2 with atoms closer than the overlap limit 0.5 × the sum of their bond radii)")
    # each skipped candidate's variant is refused when built again (BK39)
    from mace.core.refusal import RefusedError
    with pytest.raises(RefusedError):
        fw.variant(None, ENUM, {"topology": "cds", "nodes": ["N448"], "edges": ["E19"]})


def test_the_enumeration_line_keeps_its_form_without_overlaps(replayed):
    from mace.builder import frameworks as fw

    class Ctx:
        lines = []

        def progress(self, frac, text="", force=False):
            self.lines.append(text)

        def check(self):
            pass
    ctx = Ctx()
    list(fw.enumerate(None, dict(ENUM, **{"framework.overlap": 0}), ctx=ctx))
    assert ctx.lines[-1] == ("10 of 70 combinations skipped (no fit within RMSD 0.3 Å or wrong connection points)")


# --- (A) the routes: CLI (mace_cli in a child process) and MCP --------------------------------------------------

_DRIVER = r'''
import runpy, sys
from mace.builder import frameworks
frameworks.WORKER_ARGV = [sys.executable, sys.argv[1], sys.argv[2]]
sys.argv = [sys.argv[3]] + sys.argv[4:]
runpy.run_path(sys.argv[0], run_name="__main__")
'''


def _cli(replayed, tmp, *args):
    driver = tmp / "drive.py"
    driver.write_text(_DRIVER)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(XDG_DATA_HOME=str(replayed), PYTHONPATH=str(REPO_ROOT))
    return subprocess.run([sys.executable, str(driver), str(REPLAY), str(TRANSCRIPT), str(MACE_CLI), "--no-banner",
                           "build", "run", "framework.build", "--no-input", *args], cwd=str(tmp), env=env,
                          capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)


def test_the_cli_refuses_and_takes_the_limit(replayed, tmp_path):
    want = _expected(_answer("cds", ["N448"], ["E19"]))
    r = _cli(replayed, tmp_path, "--framework-topology", "cds", "--framework-nodes", "N448", "--framework-edges", "E19",
             "--out", "a.cif")
    assert r.returncode != 0 and want in r.stdout + r.stderr, r.stdout + r.stderr
    assert not (tmp_path / "a.cif").exists()
    pytest.importorskip("ase", reason="the CLI writes the built CIF with ase")
    r = _cli(replayed, tmp_path, "--framework-topology", "cds", "--framework-nodes", "N448", "--framework-edges", "E19",
             "--framework-overlap", "0.2", "--out", "b.cif")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / "b.cif").is_file()


def test_mcp_refuses_and_takes_the_limit(replayed, tmp_path):
    pytest.importorskip("ase", reason="MCP writes the built CIF with ase")
    from mace.builder import mcp
    from mace.gui import history
    from mace.mcp_server.context import ServerConfig
    from mace.mcp_server.server import Dispatcher
    from mace import builder
    kind = builder.get("framework.build").id
    before = history.root()
    history.configure(None)
    try:
        bad = Dispatcher(ServerConfig(root=tmp_path)).call_tool("builder_run", {
            "kind": kind, "settings": {"framework_topology": "cds", "framework_nodes": "N448",
                                       "framework_edges": "E19"}, "output": "a.cif"})
        good = Dispatcher(ServerConfig(root=tmp_path)).call_tool("builder_run", {
            "kind": kind, "settings": {"framework_topology": "cds", "framework_nodes": "N448",
                                       "framework_edges": "E19", "framework_overlap": 0.2}, "output": "b.cif"})
    finally:
        history.configure(before)
    assert bad.get("isError") is True and _expected(_answer("cds", ["N448"], ["E19"])) in json.dumps(bad,
                                                                                                  ensure_ascii=False)
    assert not good.get("isError"), good
    assert (tmp_path / "b.cif").is_file() and not (tmp_path / "a.cif").exists()


# --- (A) the shared rule: every dimensionality, both neighbor searches ------------------------------------------

def _structure(numbers, positions, lattice, pbc):
    from mace.core.structure import Structure
    return Structure.from_cell(numbers, positions, lattice, pbc=pbc)


def test_the_rule_counts_images_only_along_periodic_directions():
    from mace.builder import fragments
    # two C atoms 0.40 Å apart only across the c face (c = 3.0 Å: 0.2 and 2.8 along z): 0.26 of 1.52 Å
    pos = [[1.0, 1.0, 0.2], [1.0, 1.0, 2.8]]
    for pbc, hit in [((True, True, True), True), ((False, False, True), True), ((True, True, False), False),
                     ((False, False, False), False)]:
        cell = [[5.0, 0, 0], [0, 5.0, 0], [0, 0, 3.0]]
        lattice = [cell[k] if pbc[k] else None for k in range(3)]
        got = fragments.overlap(_structure([6, 6], pos, lattice, pbc))
        assert (got is not None) is hit, pbc
        if hit:
            i, j, d, cut = got
            assert (i, j, round(d, 6), round(cut, 6)) == (0, 1, 0.4, 0.76)


def test_an_atom_on_its_own_image_in_a_tiny_cell_overlaps():
    from mace.builder import fragments
    s = _structure([6], [[0.0, 0.0, 0.0]], [[0.36, 0, 0], [0, 6.0, 0], [0, 0, 6.0]], (True, True, True))
    i, j, d, cut = fragments.overlap(s)
    assert (i, j, round(d, 6), round(cut, 6)) == (0, 0, 0.36, 0.76)
    assert fragments.overlap_refusal(s).reason == ("Atom 1 (C) is 0.36 Å from its own periodic image, under the "
                                                   "overlap limit 0.5 × twice its bond radius (0.76 Å); nothing was "
                                                   "built")


def test_a_collapsed_cell_is_refused_at_once_as_an_atom_on_its_own_image():
    """PORMAKE 0.2.3 built nbo with N1 on the workstation in this cell (volume 0.2 Å³; a short basis of it has a
    0.0009 Å vector): ASE's neighbor list over it ran out of memory. The check answers without a search."""
    import time
    from mace.builder import fragments
    cell = [[13.0195, -6.5093, -6.5093], [-6.5095, 13.019, -6.5093], [-6.5095, -6.5093, 13.0193]]
    s = _structure([6, 1, 6], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], cell, (True, True, True))
    t0 = time.monotonic()
    r = fragments.overlap_refusal(s)
    assert time.monotonic() - t0 < 5
    assert r is not None and r.reason.startswith("Atom 1 (C) is 0.00 Å from its own periodic image, under the "
                                                 "overlap limit 0.5 × twice its bond radius (0.76 Å)")


def test_numpy_and_ase_find_the_same_pairs_on_every_replayed_framework():
    pytest.importorskip("ase")
    from mace.builder import fragments
    from mace.preopt.clean import bonded_pairs
    done = 0
    for line in _lines():
        ans = line.get("answer") or {}
        if not (ans.get("ok") and "structure" in ans):
            continue
        st = ans["structure"]
        s = _structure([int(z) for z in st["numbers"]], st["positions"], st["cell"], (True, True, True))
        atoms = s.to_ase()
        for limit in (0.3, 0.5, 0.9):
            opts = dict(fragments.OVERLAP_RULE, tolerance=limit)
            a = sorted(bonded_pairs(atoms, opts))
            b = sorted(fragments._close_pairs(np.asarray(s.lattice, float), np.asarray(s.positions, float),
                                              list(s.numbers), s.pbc, opts))
            assert a == b, (line["request"], limit)
        done += 1
    assert done == 62


def _block_ase(monkeypatch):
    """Imports of ``ase`` fail from here on, as on the CI 3.11 job (requirements-test.txt has no ASE)."""
    import builtins
    real = builtins.__import__

    def no_ase(name, *a, **k):
        if name == "ase" or name.startswith("ase."):
            raise ImportError("no ase here")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_ase)


def test_without_ase_the_rule_gives_the_same_refusals(monkeypatch):
    pytest.importorskip("ase")
    from mace.builder import fragments
    cases = []
    for line in _lines():
        ans = line.get("answer") or {}
        if ans.get("ok") and "structure" in ans:
            st = ans["structure"]
            cases.append(_structure([int(z) for z in st["numbers"]], st["positions"], st["cell"], (True,) * 3))
    with_ase = [[fragments.overlap_refusal(s, limit) for limit in (0.3, 0.5, 0.9)] for s in cases]
    _block_ase(monkeypatch)
    without = [[fragments.overlap_refusal(s, limit) for limit in (0.3, 0.5, 0.9)] for s in cases]
    assert without == with_ase
    assert sum(r is not None for row in with_ase for r in row) > 2       # refusals were compared, not only Nones
    st = _answer("cds", ["N448"], ["E19"])["structure"]
    s = _structure([int(z) for z in st["numbers"]], st["positions"], st["cell"], (True,) * 3)
    assert fragments.overlap_refusal(s).reason == _expected({"structure": st})


def test_the_radii_without_ase_are_ases_for_every_element(monkeypatch):
    pytest.importorskip("ase")
    from ase.data import covalent_radii
    from mace.preopt import structure_util as su
    table = su._cordero()
    assert len(table) == 97 and list(table) == [float(r) for r in covalent_radii[:97]]
    numbers = list(range(0, 119)) + [201, 206, 282]                # CRYSTAL's ECP numbers too
    want = su._covalent(numbers)
    _block_ase(monkeypatch)
    assert su._covalent(numbers).tolist() == want.tolist()


# --- (B) live PORMAKE -------------------------------------------------------------------------------------------

def _live():
    from mace.builder import envs
    if not envs.ready("pormake"):
        pytest.skip("[needs the PORMAKE environment] run `mace build setup pormake` (about 1 GB)")


@pytest.mark.parametrize("topology, nodes", [("ftw", "N1, N8"), ("fnf", "N5, N5, N10")])
def test_live_overlapping_frameworks_are_refused(topology, nodes):
    _live()
    from mace.core.refusal import RefusedError
    with pytest.raises(RefusedError) as exc:
        _run("framework.build", **{"framework.topology": topology, "framework.nodes": nodes})
    r = exc.value.refusals[0]
    assert r.axis == "framework.overlap" and r.reason.startswith("Atoms ") and "(H)" in r.reason


def test_live_pcu_still_builds():
    _live()
    s = _run("framework.build", **{"framework.topology": "pcu", "framework.nodes": "N16"}).structure
    assert s.n_sites == 23
