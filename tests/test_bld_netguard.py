"""The net guard on the RCSR route (``framework.build``, ``framework.swap_slot``, ``framework.enumerate``): PORMAKE
finds a net's edges from distances and reads some of its own topology files as another net (hjm, sxt, ulf and yyz
in PORMAKE 0.2.3), so nothing is built unless the graph the worker holds agrees with MACE's bundled RCSR table.

No PORMAKE: the worker is ``tests/data/builder_epinet/fake_worker.py``, which answers the reading each test names.
Sources of the expected values (VERIFY_RULES V2): the graphs are written by hand and explained in
``tests/test_netcover.py``; the record is RCSR's table as bundled (``mace/analysis/rcsr_data``); the eight names
and their checksums are those of PORMAKE 0.2.3's own topology files (``sha256sum`` of the files of the pinned
environment on 2026-11-16, copied here as literals), for which the files' EDGE rows were expanded independently
and compared (the EPI-R0 hand-off).
"""
import json
import stat
import sys

import pytest

from helpers import REPO_ROOT

FAKE_WORKER = REPO_ROOT / "tests" / "data" / "builder_epinet" / "fake_worker.py"
NO_NET = "PORMAKE reads the topology {t} as another net; nothing was built"
UNDECIDED = "MACE cannot check PORMAKE's reading of the topology {t} against RCSR's record; nothing was built"
#: sha256 of PORMAKE 0.2.3's pormake/database/topologies/<name>.cgd
SHIPPED = {
    "dnv": "c2284f33d1b268c8c8871a1404d780301366fc8b3653bb31dd9c653ffa72ef9c",
    "fnf": "8c765026dd62372c93784728856f011f84c6279c6b802a6f056882f6de398612",
    "msx": "7351542a5b05e438443f29d63a08628998457c5cc1ba5ad4449b8e75d3007e90",
    "pti": "c2af98a0c884764a75916ff2261ed219bcb4cccf83680e61d324e747eb27a8ee",
    "tfm": "1187e2b16165bbe506cd55c89ba922d1f2ed148bbe5403c8ee6fade26bc29dcc",
    "xay": "d6f331eec8f57274a26a709c88619026701368da04fc3315ab8b9a81cfa436b4",
    "xbo": "46fe55cc011724cbd2860556e4b4834c59568f8ef620232ec9f9493d6251c7d2",
    "ydq": "f83a07debd2c42e5f6cb5a765c2982216cfe46bf3c4bf6cd2be3cd0e98ba7e11",
}

PCU = {"n": 1, "types": [0], "cn": [6], "edges": [[0, 0, [1, 0, 0]], [0, 0, [0, 1, 0]], [0, 0, [0, 0, 1]]]}
# two interpenetrating pcu nets: the vertices with even and with odd x are never joined
TWO_PCU = {"n": 1, "types": [0], "cn": [6], "edges": [[0, 0, [2, 0, 0]], [0, 0, [0, 1, 0]], [0, 0, [0, 0, 1]]]}
# pcu's cell doubled along x with the edge into the next cell repeating the one inside the cell
REPEATED = {"n": 2, "types": [0, 0], "cn": [6],
            "edges": [[0, 1, [0, 0, 0]], [0, 1, [0, 0, 0]], [0, 0, [0, 1, 0]], [0, 0, [0, 0, 1]],
                      [1, 1, [0, 1, 0]], [1, 1, [0, 0, 1]]]}
# the same cell with b's edge along y through the cell at (1, 1, 0): 20 second neighbors where pcu has 18
TRANSLATED = {"n": 2, "types": [0, 0], "cn": [6],
              "edges": [[0, 1, [0, 0, 0]], [1, 0, [1, 0, 0]], [0, 0, [0, 1, 0]], [0, 0, [0, 0, 1]],
                        [1, 1, [1, 1, 0]], [1, 1, [0, 0, 1]]]}


@pytest.fixture
def guard(tmp_path, monkeypatch):
    from mace.builder import deps, envs, frameworks
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdgd"))
    d = tmp_path / "xdgd" / "mace-tool" / "builder" / "envs" / "pormake"
    (d / "bin").mkdir(parents=True)
    py = d / "bin" / "python"
    py.write_text("#!/bin/sh\nexit 1\n")
    py.chmod(py.stat().st_mode | stat.S_IXUSR)
    (d / "pins.json").write_text(json.dumps({
        "packages": list(envs.PORMAKE_PINS), "python": "3.12.16", "created_utc": "2026-11-16T00:00:00Z",
        "pormake": "0.2.3", "topologies": ["pcu", "dia"], "nodes": {"pcu": [6], "dia": [4]},
        "blocks": {"N6": 6, "N4": 4, "E2": 2}}))
    log = tmp_path / "requests.jsonl"

    def reads(**reading):
        path = tmp_path / "reading.json"
        path.write_text(json.dumps(reading), encoding="utf-8")
        monkeypatch.setattr(frameworks, "WORKER_ARGV", [sys.executable, str(FAKE_WORKER), str(log), str(path)])

    monkeypatch.setattr(frameworks, "WORKER_ARGV", [sys.executable, str(FAKE_WORKER), str(log)])
    deps.reset()
    guard = type("Guard", (), {})()
    guard.log, guard.reads = log, reads
    guard.ops = lambda: [json.loads(x)["request"]["op"] for x in log.read_text().splitlines()] if log.exists() \
        else []
    yield guard
    deps.reset()


def _build(topology="pcu", nodes="N6"):
    from mace.builder import frameworks
    return frameworks.build(None, {"framework.topology": topology, "framework.nodes": nodes})


def _refused(fn, *args, **kwargs):
    from mace.core.refusal import RefusedError
    with pytest.raises(RefusedError) as e:
        fn(*args, **kwargs)
    assert [r.axis for r in e.value.refusals] == ["framework.topology"]
    return [r.reason for r in e.value.refusals]


def _table():
    from mace.analysis import rcsr
    rows = {r["name"]: r for r in rcsr.bundled() if int(r.get("dims", 3)) == 3}
    if not rows:
        pytest.skip("the bundled RCSR table cannot be read (no lzma)")
    return rows


def test_a_reading_that_agrees_with_rcsrs_record_is_built(guard):
    _table()
    assert _build("pcu").structure.n_sites == 1
    assert _build("dia", "N4").structure.n_sites == 1
    assert guard.ops() == ["build", "build"]


@pytest.mark.parametrize("graph", [REPEATED, TRANSLATED, TWO_PCU], ids=["repeated edge", "translation", "copies"])
def test_another_net_is_refused_and_nothing_is_built(guard, graph):
    _table()
    guard.reads(describe=graph, build=graph)
    assert _refused(_build) == [NO_NET.format(t="pcu")]
    assert guard.ops() == []


def test_the_record_of_another_name_does_not_agree(guard):
    _table()
    guard.reads(describe=PCU, build=PCU)                   # the worker holds pcu under the name dia
    assert _refused(_build, "dia", "N4") == [NO_NET.format(t="dia")]


@pytest.mark.parametrize("reading", [{"describe": None}, {"describe": {"n": 1}}, {"describe": [1, 2]}])
def test_a_reading_that_cannot_be_checked_is_refused(guard, reading):
    _table()
    guard.reads(**reading)
    assert _refused(_build) == [UNDECIDED.format(t="pcu")]
    assert guard.ops() == []


def test_without_the_table_nothing_is_built(guard, monkeypatch):
    from mace.analysis import rcsr
    monkeypatch.setattr(rcsr, "bundled", lambda: [])
    assert _refused(_build) == [UNDECIDED.format(t="pcu")]
    monkeypatch.setattr(rcsr, "bundled", lambda: 1 / 0)
    assert _refused(_build) == [UNDECIDED.format(t="pcu")]
    assert guard.ops() == []


def test_a_structure_built_on_another_reading_is_not_returned(guard):
    _table()
    guard.reads(describe=PCU, build=TWO_PCU)
    assert _refused(_build) == [UNDECIDED.format(t="pcu")]
    guard.reads(describe=PCU, build=None)
    assert _refused(_build) == [UNDECIDED.format(t="pcu")]


def test_a_topology_pormake_cannot_read_fails_as_before(guard):
    guard.reads(describe="error")
    with pytest.raises(RuntimeError, match="PORMAKE failed: Exception: Invalid cgd file: pcu"):
        _build()


def test_the_eight_names_are_bound_to_pormakes_files(guard):
    from mace.builder import frameworks
    rows = _table()
    assert frameworks.RCSR_OTHER_NET == SHIPPED
    assert set(SHIPPED) <= set(rows)                      # each has a row, for another net
    # pti's file as shipped: a consistent reading with other sequences than the table's row is built
    assert [tuple(s[:3]) for s in rows["pti"]["cs"]] != [(6, 18, 38)]
    guard.reads(describe=PCU, build=PCU, sha256=SHIPPED["pti"])
    assert _build("pti").structure.n_sites == 1
    # the reading must still be consistent
    guard.reads(describe=REPEATED, build=REPEATED, sha256=SHIPPED["pti"])
    assert _refused(_build, "pti") == [NO_NET.format(t="pti")]
    guard.reads(describe=TWO_PCU, build=TWO_PCU, sha256=SHIPPED["pti"])
    assert _refused(_build, "pti") == [NO_NET.format(t="pti")]
    # another file under the name (another PORMAKE version) is held to the table
    guard.reads(describe=PCU, build=PCU, sha256="0" * 64)
    assert _refused(_build, "pti") == [NO_NET.format(t="pti")]
    # and the checksum of one name does not free another
    guard.reads(describe=PCU, build=PCU, sha256=SHIPPED["pti"])
    assert _refused(_build, "dia", "N4") == [NO_NET.format(t="dia")]
    assert _refused(_build, "xay") == [NO_NET.format(t="xay")]


def test_a_name_without_a_row_is_built_on_a_consistent_reading(guard):
    rows = _table()
    name = "bph"                                           # PORMAKE ships it; RCSR's table has no such row
    assert name not in rows
    guard.reads(describe=PCU, build=PCU)
    assert _build(name).structure.n_sites == 1
    guard.reads(describe=REPEATED, build=REPEATED)
    assert _refused(_build, name) == [NO_NET.format(t=name)]
    guard.reads(describe=TWO_PCU, build=TWO_PCU)
    assert _refused(_build, name) == [NO_NET.format(t=name)]


def test_interpenetrating_copies_only_under_a_catenated_name(guard):
    rows = _table()
    # RCSR's pcu-c has pcu's sequences (every -c row carries its base net's)
    assert rows["pcu-c"]["cs"] == rows["pcu"]["cs"]
    guard.reads(describe=TWO_PCU, build=TWO_PCU)
    assert _build("pcu-c").structure.n_sites == 1
    assert _refused(_build, "pcu") == [NO_NET.format(t="pcu")]
    guard.reads(describe=PCU, build=PCU)                   # one net under a catenated name
    assert _refused(_build, "pcu-c") == [NO_NET.format(t="pcu-c")]


def test_swap_and_enumerate_are_behind_the_guard(guard):
    from mace.builder import frameworks
    _table()
    hk = _build("pcu")
    from mace import builder
    built = builder.run(builder.get("framework.build"), values={"framework.topology": "pcu",
                                                                "framework.nodes": "N6"})
    swap = lambda: builder.run(builder.get("framework.swap_slot"), source=built.structure,      # noqa: E731
                               values={"swap.slot": "edge:0-0", "swap.block": "E2"})
    assert swap().structure.origin.building_blocks == ("node:0=N6", "edge:0-0=E2")
    values = {"framework.topologies": "pcu, dia", "framework.node_set": "N6, N4"}
    assert len(list(frameworks.enumerate(None, values))) == 2
    before = len(guard.ops())
    guard.reads(describe=TRANSLATED, build=TRANSLATED)
    assert _refused(swap) == [NO_NET.format(t="pcu")]
    assert _refused(lambda: list(frameworks.enumerate(None, values))) == [NO_NET.format(t="dia")]
    assert len(guard.ops()) == before and hk.structure.n_sites == 1          # nothing more was built
