"""Adapters for the P4-H listed-change pins (tests/data/listed_changes/P4-clean-rest-length.json,
D13.json): each takes the case text and returns the value the pin compares."""
import json
import shutil
import subprocess

from helpers import REPO_ROOT

CORE_JS = REPO_ROOT / "mace" / "gui" / "static" / "js" / "geom" / "core.js"


def _clean_structure(spec):
    """The constructed structure of a clean_rest case: "rocksalt" (``symbols``, ``a``, the cubic cell,
    optionally ``scale``d), "pair" (two atoms ``d`` Å apart along x in a periodic cubic ``box``) or
    "molecule" (``symbols`` at ``positions``, no periodic axis)."""
    from ase import Atoms
    from ase.build import bulk
    kind = spec["kind"]
    if kind == "rocksalt":
        atoms = bulk(spec["symbols"], "rocksalt", spec["a"], cubic=True)
        if spec.get("scale"):
            atoms.set_cell(atoms.cell.array * spec["scale"], scale_atoms=True)
        return atoms
    if kind == "pair":
        c = spec["box"] / 3
        return Atoms(spec["symbols"], positions=[[c, c, c], [c + spec["d"], c, c]], cell=[spec["box"]] * 3, pbc=True)
    return Atoms(spec["symbols"], positions=spec["positions"], pbc=False)


def clean_rest(text):
    """``mace.preopt.clean.clean`` of the structure the JSON ``text`` describes (``structure``, ``kwargs``
    passed to ``clean``), measured as ``measure``: "a" (the first cell length) or "d" (the distance of
    atoms 0 and 1, nearest image), rounded to 3 decimals. Clean needs ase, which CI's base test set
    does not install: without it the pin's cases are skipped, as every Clean test is."""
    import pytest
    pytest.importorskip("ase")
    from mace.preopt.clean import clean
    spec = json.loads(text)
    out = clean(_clean_structure(spec["structure"]), **spec.get("kwargs", {}))["atoms"]
    if spec["measure"] == "a":
        return round(float(out.cell.cellpar()[0]), 3)
    return round(float(out.get_distance(0, 1, mic=bool(out.pbc.any()))), 3)


JS = """import(process.argv[1]).then((G) => {
  const {values, bond_scale} = JSON.parse(process.argv[2]);
  const s = bond_scale === null || bond_scale === undefined ? {} : {bond_scale};
  console.log(JSON.stringify(G.bondRule(s, (k) => values[k]).tol));
});"""


def bond_tolerance(text):
    """The bond tolerance a structure is drawn with, from the JSON ``text`` {"side", "values",
    "bond_scale"}: "python" is ``structures.bond_rule(values)``'s; "js" is geom/core.js ``bondRule`` of a
    structure carrying ``bond_scale`` (null: none) under a settings ``get`` that returns ``values[k]``
    (undefined for a missing key, as before Settings boots). The js cases run core.js through node and
    skip without it (as tests/test_bond_rule.py does)."""
    import pytest
    spec = json.loads(text)
    if spec["side"] == "python":
        from mace.gui.structures import bond_rule
        return bond_rule(spec["values"])["tolerance"]
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed (the GUI's own tests check core.js in Firefox)")
    out = subprocess.run([node, "--input-type=module", "-e", JS, CORE_JS.as_uri(),
                          json.dumps({"values": spec["values"], "bond_scale": spec.get("bond_scale")})],
                         capture_output=True, text=True, timeout=60)
    if out.returncode:
        raise ValueError(out.stderr.strip())
    return json.loads(out.stdout)
