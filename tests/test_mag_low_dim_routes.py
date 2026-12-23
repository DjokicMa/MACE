"""The magnetic orderings of a slab or chain CIF on every route: workflows, the terminal question, Batch Setup's
preview, Calculation Setup's check and its list. MACE 1.2.0's preview searched them as 3D crystals there.

The CIF has one Fe per cell, so the count and the cells are known by hand (``tests/test_mag_low_dim_search.py``): up to
2x, 3 antiferromagnetic orderings for a slab, 1 for a chain, none for a molecule, 7 for a crystal. What is written is
read from the magnetic CIFs and decks alone: along which of the CIF's periodic vectors the moment turns over, and how
thick the layer is.
"""
import itertools
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_cli_code_qe import child_env, mace
from test_mag_m_fanout import Run
from test_mag_slab_axes import ALONG, OPTIONS, VACUUM, Deck, np, renamed, rows, write_cif

SLAB = ((3.6, 4.1, 22.0, 90.0, 90.0, 90.0), (("Fe", (0.0, 0.0, 0.48)), ("O", (0.5, 0.5, 0.53))))
CHAIN = ((3.6, 20.0, 22.0, 90.0, 90.0, 90.0), (("Fe", (0.0, 0.50, 0.48)), ("O", (0.5, 0.52, 0.53))))
MOLECULE = ((20.0, 21.0, 22.0, 90.0, 90.0, 90.0), (("Fe", (0.5, 0.50, 0.48)), ("O", (0.5, 0.52, 0.55))))
CRYSTAL = ((3.6, 4.1, 4.4, 90.0, 90.0, 90.0), (("Fe", (0.0, 0.0, 0.0)), ("O", (0.5, 0.5, 0.5))))
CASES = {"slab, vacuum along " + v: (SLAB, axes, 2) for v, axes in VACUUM.items()}
CASES.update({"chain along " + v: (CHAIN, axes, 1) for v, axes in ALONG.items()})
COUNT = {3: 7, 2: 3, 1: 1, 0: 0}
low = pytest.mark.parametrize("case", CASES)


def want(n):
    return sorted(x for x in itertools.product((False, True), repeat=n) if any(x))


def periods(case):
    """The CIF's periodic lengths, in the order of its vectors."""
    structure, axes, n = CASES[case]
    return [structure[0][i] for i in axes if i < n]


def turned_over(numbers, spins, positions, lattice, lengths):
    """Whether the Fe moment turns over along each period (all cells here have right angles: along x, then y)."""
    iron = [i for i, z in enumerate(numbers) if z == 26]
    out = []
    for k, length in enumerate(lengths):
        step = np.eye(3)[k] * length
        hit = []
        for i in iron:
            off = np.array(positions[i]) - positions[iron[0]] - step
            in_plane = np.linalg.lstsq(np.array(lattice).T, off, rcond=None)[0]
            if np.allclose(in_plane, np.round(in_plane), atol=1e-4) and np.allclose(in_plane @ lattice, off, atol=1e-4):
                hit.append(spins[i] * spins[iron[0]] < 0)
        assert len(hit) == 1, "the deck does not repeat along the CIF's period %g" % length
        out += hit
    return tuple(out)


def mcif(path, n):
    """(numbers, moments, positions, periodic vectors) of a magnetic CIF of a study."""
    from mace.utils.mcif import read_mcif
    c = read_mcif(path)
    lattice = rows(c.cellpar)
    return [26 if s == "Fe" else 8 for s in c.symbols], c.moments, np.array(c.fractions) @ lattice, lattice[:n]


def write(folder, case, name="s.cif"):
    structure, axes, _ = CASES[case]
    folder.mkdir(parents=True, exist_ok=True)
    write_cif(folder / name, *renamed(structure, axes))
    return folder / name


# --- the terminal ---------------------------------------------------------------------------------------------------

@low
def test_the_ordering_picked_in_the_terminal_is_the_one_written(tmp_path, case):
    """Default settings, Antiferromagnetic, cells up to 2x: the last entry of the list is picked."""
    n = CASES[case][2]
    work = tmp_path / "w"
    write(work, case)
    answers = ["", "4", "2", str(COUNT[n] + 1), "n", "n"] if COUNT[n] > 1 else ["", "4", "2", "n", "n"]
    p = mace(child_env(tmp_path, COLUMNS="200"), "convert", cwd=work, stdin="\n".join(answers) + "\n" * 21)
    listed = [m.groups() for m in re.finditer(r"^ *\d+: (AFM-\d+) +1 up 1 down .*? 2x  (.*)$", p.stdout, re.M)]
    assert len(listed) == COUNT[n], p.stdout[-3000:] + p.stderr[-1500:]
    study = json.loads((work / "s" / "magnetic_orderings.json").read_text(encoding="utf-8"))
    (made,) = study["orderings"]
    assert (made["id"], made["description"]) == listed[-1]
    spins = turned_over(*mcif(work / "s" / made["structure"], n), periods(case))
    assert spins in want(n)
    if n == 2:                                          # "[10]": the rows of equal moments run along the first vector
        rows_along = {"[10]": (False, True), "[01]": (True, False)}
        named = re.search(r"\[\S+\]", made["description"]).group()
        assert rows_along.get(named, (True, True)) == spins


# --- workflows ------------------------------------------------------------------------------------------------------

def spec(settings="o.json", **rule):
    return {"version": 2, "inputs": {"type": "cif", "files": ["s.cif"], "magnetic": dict(
        {"order": "antiferromagnetic", "cell": "2x", "pick": "all"}, **rule)}, "sequence": ["SP"],
            "steps": {"SP_1": {"settings_file": settings, "magnetic_choice": {"rule": "all"}}}}


def planned(run, doc):
    run.plan(doc)
    return json.loads(Path(run.plan_file).read_text(encoding="utf-8"))["magnetic"]["structures"]["s"]["branches"]


@pytest.mark.parametrize("case", ["slab, vacuum along c", "slab, vacuum along b", "chain along c"])
def test_a_workflow_runs_each_ordering_of_the_layer_once(tmp_path, case):
    """Written and launched with the fake scheduler: one job per ordering, no two alike, and one layer per deck."""
    n = CASES[case][2]
    run = Run(tmp_path)
    write(run.root, case)
    run.file("o.json", json.dumps(dict(OPTIONS, symmetry_handling="P1")))
    doc = spec() if COUNT[n] > 1 else spec(with_fm=True)
    ids = planned(run, doc)
    assert len(ids) == COUNT[n] + (n == 1)
    p = run.execute()
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-2000:]
    decks = [Deck(f.read_text(encoding="utf-8")) for f in sorted(run.step.rglob("*.d12"))]
    assert len(decks) == len(ids) == len(run.rows())
    seen = []
    for deck in decks:
        assert deck.kind == ("SLAB" if n == 2 else "POLYMER")
        across = deck.positions[:, n:]
        assert np.ptp(across, axis=0).max() < 1.6       # 0.05 x 22 = 1.1 Å and 0.02 x 20 = 0.4 Å; a second layer: 22 Å
        if len(deck.numbers) > 2:
            seen.append(turned_over(deck.numbers, deck.spins, deck.positions, deck.periodic, periods(case)))
    assert sorted(seen) == want(n)


def test_a_plan_of_the_preview_is_not_launched(tmp_path):
    """The preview's plan of this slab lists seven orderings: launched now, it stops and says what to do."""
    run = Run(tmp_path)
    write(run.root, "slab, vacuum along c")
    run.file("o.json", json.dumps(dict(OPTIONS, symmetry_handling="P1")))
    run.plan(spec())
    path = Path(run.plan_file)
    plan = json.loads(path.read_text(encoding="utf-8"))
    plan["magnetic"]["structures"]["s"]["branches"] = {str(i): "AFM-%d" % i for i in range(1, 8)}
    path.write_text(json.dumps(plan), encoding="utf-8")
    p = run.execute()
    assert "write the plan again" in p.stdout + p.stderr and not list(run.root.rglob("*.d12"))


def test_a_typed_3d_workflow_is_searched_in_3d(tmp_path):
    """``dimensionality`` CRYSTAL in the settings: the slab's box is a crystal, as its decks are."""
    run = Run(tmp_path)
    write(run.root, "slab, vacuum along c")
    run.file("o.json", json.dumps(dict(OPTIONS, dimensionality="CRYSTAL")))
    assert len(planned(run, spec())) == 7


def planned_here(folder, structure, code="crystal"):
    """The orderings a workflow plans, by the function the spec, the planner and the GUI's builder call."""
    from mace.magnetic import workflow
    folder.mkdir(parents=True, exist_ok=True)
    write_cif(folder / "s.cif", *structure)
    got = workflow.structures(rule={"order": "antiferromagnetic", "cell": "2x", "pick": "all"}, studies=[],
                              files=[folder / "s.cif"], listed=[], run_name=lambda p: "s", code=code, first_type="SP",
                              choice=None)
    return got.structures["s"]["branches"]


@low
@pytest.mark.parametrize("code", ["crystal", "qe"])
def test_the_count_a_workflow_plans(tmp_path, case, code):
    structure, axes, n = CASES[case]
    assert len(planned_here(tmp_path, renamed(structure, axes), code)) == COUNT[n]


def test_a_crystal_and_a_molecule(tmp_path):
    from mace.magnetic import workflow
    assert len(planned_here(tmp_path / "c", CRYSTAL)) == 7
    with pytest.raises(workflow.Refused, match="no antiferromagnetic ordering"):
        planned_here(tmp_path / "m", MOLECULE)


# --- the GUI's server side ------------------------------------------------------------------------------------------

@low
def test_batch_setup_counts_what_it_writes(tmp_path, case):
    from mace.gui import batch
    path = write(tmp_path / "f", case)
    item = {"rel": "f/" + path.name, "json_text": "{}", "status": "ok", "magnetic_values": {
        "magnetic.order": "antiferromagnetic", "magnetic.cell": "2x", "magnetic.pick": "all"}}
    got = batch.plan_magnetic(tmp_path, SimpleNamespace(items={item["rel"]: item}), [item], None)
    assert got["inputs"] == item["magnetic"]["inputs"] == COUNT[CASES[case][2]]


@low
def test_calculation_setups_check(tmp_path, case):
    from mace.gui import setup
    req = SimpleNamespace(magnetic={"magnetic.order": "antiferromagnetic", "magnetic.cell": "2x"}, answers={})
    found = setup._magnetic_plan(req, write(tmp_path, case))
    assert len(found.orderings) == COUNT[CASES[case][2]]


@low
def test_the_list_of_an_edited_document(tmp_path, case):
    """An open structure with a 3D cell: listed with its vacuum, numbered as in the turned cell Setup writes from."""
    from ase import Atoms
    from mace.codes.crystal.orient import standardize_for_dim
    from mace.gui import magnetic_routes
    from mace.magnetic import crystal, study
    structure, axes, n = CASES[case]
    cell, atoms = renamed(structure, axes)
    document = Atoms([el for el, _ in atoms], scaled_positions=[f for _, f in atoms], cell=cell, pbc=True)
    state = SimpleNamespace(sessions={"1": SimpleNamespace(atoms=document)})
    got = magnetic_routes.orderings(state, {"session": "1", "code": "crystal", "order": "antiferromagnetic",
                                            "cell": "2x"})["orderings"]
    assert len(got) == COUNT[n]
    kind = {2: "SLAB", 1: "POLYMER"}[n]
    turned = standardize_for_dim(document.numbers, document.positions, document.cell.array, [True] * 3, kind)
    unit = np.linalg.solve(np.array(turned["cell"]).T, np.array(turned["cart"]).T).T
    write_cif(tmp_path / "s.cif", tuple(np.linalg.norm(turned["cell"], axis=1)) + (90.0, 90.0, 90.0),
              [(el, tuple(f)) for (el, _), f in zip(atoms, unit)])
    written = study.plan(crystal._structure(tmp_path / "s.cif", kind), study.Request(
        order="antiferromagnetic", cell="2x"), code="crystal", source=tmp_path / "s.cif").orderings
    assert [(o["id"], o["description"]) for o in got] == [(o["id"], o["description"]) for o in written]
