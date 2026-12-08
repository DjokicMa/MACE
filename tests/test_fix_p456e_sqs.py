"""FIX-P456e (e2), F456-79: SQS's fractions are an element map that may add elements.

``sqs.composition`` takes the periodic-table chip map ({Cu: 0.5, Au: 0.5} on a Cu cell; round 59: elements are picked
with the chip) and keeps its text form "Cu=0.5, Au=0.5" on every route (CLI, GUI, MCP, a recorded build). The field
says so itself (``OptionSpec.adds_elements``), so ``schema._structure_problem`` skips "the structure has no Au" for it
alone; an element map without it is still checked, a misspelled element is still refused with a sentence, and every
other spec's dict is unchanged. The CLI's element maps split comma-joined pairs inside one flag, as site maps do
(``--pyxtal-species "Na=4, Cl=4"`` was refused "must be a number, not '4, Cl=4'").

Sources (V2): the base refusal "'sqs.composition': the structure has no Au" is the ledger's (CRT-P1-decisions
2026-11-19 PB-E2b, run h5); the recorded build is PB-T1's example-suite job copper-gold-sqs (``RECORDED_JOB`` below,
copied from ``refactor/117-pb-t1`` ``examples/suite/builder/enumerate/copper-gold-sqs/sqs/job.json``: its recipe and
its candidate's fingerprint); the fractions and the cell are the test's own.
"""
import json
import subprocess
import sys

import pytest

from helpers import MACE_CLI, mace_env

from mace.core.structure import Structure

COMP = {"Cu": 0.5, "Au": 0.5}
TEXT = "Cu=0.5, Au=0.5"
M2 = ((2, 0, 0), (0, 2, 0), (0, 0, 2))
#: PB-T1's recorded SQS job (copper-gold-sqs, seed 1, icet 4.0): its params and its one candidate's fingerprint
RECORDED_PARAMS = {"jobs.max_candidates": 1, "sqs.composition": "Cu=0.5, Au=0.5", "sqs.cutoffs": "6.0",
                   "sqs.steps": 10000, "sqs.supercell": [[2, 0, 0], [0, 2, 0], [0, 0, 2]]}
RECORDED_SEED = 1
RECORDED_FINGERPRINT = "1811cb2ce7701d415783f9c233fd53d20d7762b42052924085ac5e0ecb503508"


def _cu():
    pytest.importorskip("ase")
    from ase.build import bulk
    return Structure.from_ase(bulk("Cu", cubic=True), pbc=(True, True, True))


def _resolve(values, structure, source="gui"):
    from mace import builder
    from mace.codes import schema
    from mace.core.selection import OfferContext, PartialSelection
    kind = builder.get("enumerate.sqs")
    resolved, refusals = schema.validate_with_origins(builder.specs(kind), dict(values),
                                                      PartialSelection(extra={"kind": kind.id}),
                                                      ctx=OfferContext(structure=structure), source=source,
                                                      draw_seed=False)
    return resolved, [r.reason for r in refusals]


def _value(resolved):
    v = resolved["sqs.composition"]
    return dict(getattr(v, "value", v))


# --- the spec --------------------------------------------------------------------------------------------------

def test_the_field_is_an_element_map_that_may_add_elements():
    from mace import builder
    from mace.core.options import OptionSpec
    spec = next(s for s in builder.get("enumerate.sqs").params if s.key == "sqs.composition")
    assert (spec.type, spec.adds_elements, spec.required) == ("element_map", True, True)
    d = spec.to_dict()
    assert d["adds_elements"] is True
    assert OptionSpec.from_dict(d) == spec                                     # round trip, True
    plain = OptionSpec(key="x.moment", type="element_map")
    assert "adds_elements" not in plain.to_dict()                             # every other spec's dict as before
    assert OptionSpec.from_dict(plain.to_dict()) == plain and plain.adds_elements is False


def test_the_key_is_written_and_round_trips_when_true():
    """test_core_options' round-trip form for the True case: the key in the dict, every field there, the spec back."""
    import dataclasses
    import json
    from mace.core.options import OptionSpec
    spec = OptionSpec(key="x.fractions", type="element_map", scope="builder", adds_elements=True)
    d = spec.to_dict()
    assert d["adds_elements"] is True
    assert set(d) | {"choice_groups", "grayed_reason"} == {f.name for f in dataclasses.fields(OptionSpec)}
    assert OptionSpec.from_dict(json.loads(json.dumps(d))) == spec


def test_no_other_spec_declares_it_and_their_dicts_have_no_new_key():
    """Only sqs.composition says it adds elements (every Builder spec read, every code's source searched), so every
    other spec's dict (the manifests and digests that hash them) is the same as before."""
    from pathlib import Path
    from mace import builder
    seen = sorted({s.key for kind in builder.kinds() for s in builder.specs(kind)
                   if s.adds_elements or "adds_elements" in s.to_dict()})
    assert seen == ["sqs.composition"]
    root = Path(builder.__file__).resolve().parents[1]
    hits = sorted(str(p.relative_to(root)) for p in root.rglob("*.py") if "adds_elements=True" in p.read_text("utf-8"))
    assert hits == ["builder/kinds/enumerate_sites.py"], hits


# --- the check ----------------------------------------------------------------------------------------------------

def test_the_chip_map_on_a_copper_cell_is_accepted():
    resolved, refusals = _resolve({"sqs.composition": COMP, "sqs.supercell": M2}, _cu())
    assert not any("sqs.composition" in r for r in refusals), refusals
    assert _value(resolved) == COMP


@pytest.mark.parametrize("source", ["gui", "plan", "mcp", "cli"])
def test_the_text_form_stays_accepted_on_every_route(source):
    resolved, refusals = _resolve({"sqs.composition": TEXT, "sqs.supercell": M2}, _cu(), source)
    assert not any("sqs.composition" in r for r in refusals), refusals
    assert _value(resolved) == COMP


def test_a_misspelled_element_is_still_refused_with_a_sentence():
    _, refusals = _resolve({"sqs.composition": {"Cu": 0.5, "Cx": 0.5}, "sqs.supercell": M2}, _cu())
    hit = [r for r in refusals if "sqs.composition" in r]
    assert hit and "Cx" in hit[0], refusals
    _, refusals = _resolve({"sqs.composition": "Cu=0.5, Cx=0.5", "sqs.supercell": M2}, _cu())
    assert any("sqs.composition" in r and "Cx" in r for r in refusals), refusals


def test_an_element_map_without_the_attribute_still_needs_the_structures_elements():
    from mace.codes import schema
    from mace.core.options import OptionSpec
    spec = OptionSpec(key="x.moment", type="element_map")
    assert schema._structure_problem(spec, {"Au": 1.0}, _cu()) == "'x.moment': the structure has no Au"
    assert schema._structure_problem(spec, {"Cu": 1.0}, _cu()) == ""


# --- the CLI's element maps ------------------------------------------------------------------------------------

def _coerce(raw):
    from mace.codes import schema
    from mace.core.options import OptionSpec
    return dict(schema.coerce(OptionSpec(key="pyxtal.species", type="element_map"), raw, source="cli"))


def test_one_flag_with_comma_joined_pairs_is_one_map():
    assert _coerce(["Na=4, Cl=4"]) == {"Na": 4.0, "Cl": 4.0}
    assert _coerce(["Na=4,Cl=4"]) == {"Na": 4.0, "Cl": 4.0}


def test_repeated_flags_and_single_pairs_are_read_as_before():
    assert _coerce(["Na=4", "Cl=4"]) == {"Na": 4.0, "Cl": 4.0}
    assert _coerce(["Na=4"]) == {"Na": 4.0}
    assert _coerce("Na=4 Cl=4") == {"Na": 4.0, "Cl": 4.0}
    with pytest.raises(ValueError, match="takes Element=value pairs"):
        _coerce(["Na4"])


def _cli(tmp_path, *args):
    env = mace_env(tmp_path, MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_CONFIG_DIR=str(tmp_path / "cfg"),
                   XDG_CONFIG_HOME=str(tmp_path / "xdgc"), XDG_DATA_HOME=str(tmp_path / "xdgd"))
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *map(str, args)], cwd=str(tmp_path),
                          env=env, text=True, capture_output=True, timeout=600, stdin=subprocess.DEVNULL)


def test_the_cli_reads_pyxtal_species_joined_by_commas(tmp_path):
    from mace.builder import deps
    r = _cli(tmp_path, "build", "run", "generate.pyxtal", "--pyxtal-group", "225", "--pyxtal-species", "Na=4, Cl=4",
             "--out", "G", "--no-input")
    assert "must be a number" not in r.stderr, r.stderr[-2000:]
    if not (deps.status("pyxtal")[0] and deps.status("pymatgen")[0]):   # the only refusals left: missing packages
        lines = [x for x in r.stderr.splitlines() if x.startswith("mace build run: ")]
        assert lines and all("needs the Python package" in x for x in lines), r.stderr[-2000:]


@pytest.mark.parametrize("form", [("--sqs-composition", TEXT), ("--sqs-composition", "Cu=0.5",
                                                                   "--sqs-composition", "Au=0.5")])
def test_the_cli_builds_the_sqs_from_either_form(tmp_path, form):
    pytest.importorskip("ase")                         # the cell is written with ASE
    from ase.io import write
    from mace.builder import deps
    write(str(tmp_path / "cu.cif"), _cu().to_ase())
    r = _cli(tmp_path, "build", "run", "enumerate.sqs", "--input", "cu.cif", *form, "--sqs-supercell",
             "2 0 0 0 2 0 0 0 2", "--seed", "1", "--out", "Q", "--yes")
    assert "sqs.composition" not in r.stderr and "has no Au" not in r.stderr, r.stderr[-2000:]
    if not deps.status("icet")[0]:
        lines = [x for x in r.stderr.splitlines() if x.startswith("mace build run: ")]
        assert lines and all("icet" in x for x in lines), r.stderr[-2000:]
        return
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-2000:])
    line = json.loads((tmp_path / "Q" / "index.jsonl").read_text().splitlines()[0])
    assert line["variant"]["composition"] == {"Au": 16, "Cu": 16}


def test_mcp_takes_the_map_and_the_text(tmp_path):
    pytest.importorskip("ase")                         # the cell is written with ASE
    from ase.io import write
    from mace import builder
    from mace.builder import deps, mcp
    from mace.gui import history
    from mace.mcp_server.context import ServerConfig
    from mace.mcp_server.server import Dispatcher
    write(str(tmp_path / "cu.cif"), _cu().to_ase())
    kind = builder.get("enumerate.sqs").id
    before = history.root()
    history.configure(None)
    try:
        out = {}
        for tag, comp in (("map", COMP), ("text", TEXT)):
            out[tag] = Dispatcher(ServerConfig(root=tmp_path)).call_tool("builder_run", {
                "kind": kind, "path": "cu.cif", "out": f"Q{tag}",
                "settings": {"sqs_composition": comp, "sqs_supercell": [list(r) for r in M2], "seed": 1}})
    finally:
        history.configure(before)
    for tag, res in out.items():
        text = json.dumps(res, ensure_ascii=False)
        assert "has no Au" not in text and "sqs.composition" not in text, (tag, text[:2000])
        if deps.status("icet")[0]:
            assert not res.get("isError"), (tag, text[:2000])
        else:
            assert "icet" in text, (tag, text[:2000])


#: PB-T1's recorded job folder (refactor/117-pb-t1, examples/suite/builder/enumerate/copper-gold-sqs/sqs/, read-only,
#: copied here byte for byte: job.json as compact sorted JSON, its index line and its one candidate's CIF)
RECORDED_JOB = (
    '{"capped":false,"count":1,"error":null,"estimate":{"bytes_per_candidate":2351,"cell":null,"count":1,"count_is_'
    'bound":false,"n_atoms":32,"seconds":1.7387305931188166,"summary":"1 quasirandom structure of 32 atoms (Au16Cu1'
    '6 on 32 mixed sites)"},"finished_utc":"2026-11-20T09:23:29Z","id":"a13f37519409","kind":"enumerate.sqs","max_c'
    'andidates":1,"recipe":{"components":{"ase":"3.29.0","icet":"4.0","mace":"1.1.6","numpy":"2.5.5","python":"3.12'
    '.16"},"inputs":[{"path":"Cu4_build.cif","sha256":"a1718cc1703de52ad081fe83d206794c92d16ea57a0623c06b3d260f5dd7'
    'f7ce"}],"kind":"enumerate.sqs","params":{"jobs.max_candidates":1,"sqs.composition":"Cu=0.5, Au=0.5","sqs.cutof'
    'fs":"6.0","sqs.steps":10000,"sqs.supercell":[[2,0,0],[0,2,0],[0,0,2]]},"seed":1},"record":{"building_blocks":['
    '],"material_class":null,"modifications":["crystal.build: Cu4, 4 atoms, Fm-3m (No. 225)","enumerate.sqs"],"pare'
    'nt":"e24d4e2d2ed8ac77a0eb79a14007962ae3bf9ee955dd6c0e9e2d0385deefdcea","provenance":[["options","{\\"jobs.max_c'
    'andidates\\":{\\"note\\":\\"\\",\\"origin\\":\\"user\\",\\"value\\":1},\\"seed\\":{\\"note\\":\\"\\",\\"origin\\":\\"user\\",\\"valu'
    'e\\":1},\\"sqs.composition\\":{\\"note\\":\\"\\",\\"origin\\":\\"user\\",\\"value\\":\\"Cu=0.5, Au=0.5\\"},\\"sqs.cutoffs\\":{\\'
    '"note\\":\\"\\",\\"origin\\":\\"manual\\",\\"value\\":\\"6.0\\"},\\"sqs.steps\\":{\\"note\\":\\"\\",\\"origin\\":\\"manual\\",\\"val'
    'ue\\":10000},\\"sqs.supercell\\":{\\"note\\":\\"\\",\\"origin\\":\\"user\\",\\"value\\":[[2,0,0],[0,2,0],[0,0,2]]}}"]],"rec'
    'ipe":"{\\"components\\":{\\"ase\\":\\"3.29.0\\",\\"icet\\":\\"4.0\\",\\"mace\\":\\"1.1.6\\",\\"numpy\\":\\"2.5.5\\",\\"python\\":\\'
    '"3.12.16\\"},\\"inputs\\":[{\\"path\\":\\"Cu4_build.cif\\",\\"sha256\\":\\"a1718cc1703de52ad081fe83d206794c92d16ea57a062'
    '3c06b3d260f5dd7f7ce\\"}],\\"kind\\":\\"enumerate.sqs\\",\\"params\\":{\\"jobs.max_candidates\\":1,\\"sqs.composition\\":\\'
    '"Cu=0.5, Au=0.5\\",\\"sqs.cutoffs\\":\\"6.0\\",\\"sqs.steps\\":10000,\\"sqs.supercell\\":[[2,0,0],[0,2,0],[0,0,2]]},\\"s'
    'eed\\":1}","site_block":[],"tool":"mace-builder 1.1.6","topology":null,"variant":null},"schema":"mace.builder.j'
    'ob/1","source":{"bonds":[],"charge":0,"groups":[],"labels":[],"lattice":[[3.61,0.0,0.0],[0.0,3.61,0.0],[0.0,0.'
    '0,3.61]],"magmoms":[],"n_unpaired":null,"numbers":[29,29,29,29],"origin":{"building_blocks":[],"material_class'
    '":null,"modifications":["crystal.build: Cu4, 4 atoms, Fm-3m (No. 225)"],"parent":null,"provenance":[["options"'
    ',"{\\"crystal.a\\":{\\"note\\":\\"\\",\\"origin\\":\\"user\\",\\"value\\":3.61},\\"crystal.alpha\\":{\\"note\\":\\"\\",\\"origin\\'
    '":\\"none\\",\\"value\\":null},\\"crystal.as_group\\":{\\"note\\":\\"\\",\\"origin\\":\\"none\\",\\"value\\":null},\\"crystal.a'
    's_pick\\":{\\"note\\":\\"\\",\\"origin\\":\\"manual\\",\\"value\\":1},\\"crystal.as_setting\\":{\\"note\\":\\"\\",\\"origin\\":\\"'
    'manual\\",\\"value\\":1},\\"crystal.as_variant\\":{\\"note\\":\\"\\",\\"origin\\":\\"manual\\",\\"value\\":1},\\"crystal.b\\":{'
    '\\"note\\":\\"\\",\\"origin\\":\\"none\\",\\"value\\":null},\\"crystal.beta\\":{\\"note\\":\\"\\",\\"origin\\":\\"none\\",\\"value\\'
    '":null},\\"crystal.c\\":{\\"note\\":\\"\\",\\"origin\\":\\"none\\",\\"value\\":null},\\"crystal.gamma\\":{\\"note\\":\\"\\",\\"or'
    'igin\\":\\"none\\",\\"value\\":null},\\"crystal.group\\":{\\"note\\":\\"\\",\\"origin\\":\\"user\\",\\"value\\":225},\\"crystal.'
    'setting\\":{\\"note\\":\\"\\",\\"origin\\":\\"manual\\",\\"value\\":1},\\"crystal.sites\\":{\\"note\\":\\"\\",\\"origin\\":\\"user'
    '\\",\\"value\\":\\"Cu 0 0 0\\"},\\"crystal.symprec\\":{\\"note\\":\\"\\",\\"origin\\":\\"manual\\",\\"value\\":0.001}}"],["fing'
    'erprint","e24d4e2d2ed8ac77a0eb79a14007962ae3bf9ee955dd6c0e9e2d0385deefdcea"]],"recipe":"{\\"components\\":{\\"ase'
    '\\":\\"3.29.0\\",\\"mace\\":\\"1.1.6\\",\\"numpy\\":\\"2.5.5\\",\\"python\\":\\"3.12.16\\",\\"spglib\\":\\"2.8.0\\"},\\"inputs\\":['
    '],\\"kind\\":\\"crystal.build\\",\\"params\\":{\\"crystal.a\\":3.61,\\"crystal.as_pick\\":1,\\"crystal.as_setting\\":1,\\"c'
    'rystal.as_variant\\":1,\\"crystal.group\\":225,\\"crystal.setting\\":1,\\"crystal.sites\\":\\"Cu 0 0 0\\",\\"crystal.sym'
    'prec\\":0.001}}","site_block":[],"tool":"mace-builder 1.1.6","topology":null,"variant":null},"positions":[[0.0,'
    '0.0,0.0],[0.0,1.805,1.805],[1.805,0.0,1.805],[1.805,1.805,0.0]],"provenance":[],"symmetry":{"layer_group":null'
    ',"point_group":null,"rod_group":null,"source":"","space_group":null},"velocities":[]},"started_utc":"2026-11-2'
    '0T09:23:29Z","status":"done"}'
)
RECORDED_INDEX = (
    '{"file":"candidates/vfacf65.cif","fingerprint":"1811cb2ce7701d415783f9c233fd53d20d7762b42052924085ac5e0ecb5035'
    '08","formula":"CuAu","i":0,"n_atoms":32,"periodicity":3,"sha256":"66f816ec01f2c8b281b3cc3c32c2670436474681b807'
    '6b1caa3a98ad7ccc8706","token":"vfacf65","variant":{"composition":{"Au":16,"Cu":16},"label":"Au16Cu16"}}'
)
RECORDED_CIF = (
    'data_image0\n_chemical_formula_structural       CuAuCu5Au4Cu2Au2CuAuCu2AuCuAuCuAu2CuAuCuAuCuAu2\n_chemical_formu'
    'la_sum              "Cu16 Au16"\n_cell_length_a       7.22\n_cell_length_b       7.22\n_cell_length_c       7.22\n'
    '_cell_angle_alpha    90.0\n_cell_angle_beta     90.0\n_cell_angle_gamma    90.0\n\n_space_group_name_H-M_alt    "P'
    ' 1"\n_space_group_IT_number       1\n\nloop_\n  _space_group_symop_operation_xyz\n  \'x, y, z\'\n\nloop_\n  _atom_site_t'
    'ype_symbol\n  _atom_site_label\n  _atom_site_symmetry_multiplicity\n  _atom_site_fract_x\n  _atom_site_fract_y\n  _'
    'atom_site_fract_z\n  _atom_site_occupancy\n  Cu  Cu1       1.0  0.0  0.0  0.0  1.0000\n  Au  Au1       1.0  0.0  '
    '0.25  0.25  1.0000\n  Cu  Cu2       1.0  0.25  0.0  0.25  1.0000\n  Cu  Cu3       1.0  0.25  0.25  0.0  1.0000\n '
    ' Cu  Cu4       1.0  0.0  0.0  0.5  1.0000\n  Cu  Cu5       1.0  0.0  0.25  0.7500000000000001  1.0000\n  Cu  Cu6'
    '       1.0  0.25  0.0  0.7500000000000001  1.0000\n  Au  Au2       1.0  0.25  0.25  0.5  1.0000\n  Au  Au3      '
    ' 1.0  0.0  0.5  0.0  1.0000\n  Au  Au4       1.0  0.0  0.7500000000000001  0.25  1.0000\n  Au  Au5       1.0  0.'
    '25  0.5  0.25  1.0000\n  Cu  Cu7       1.0  0.25  0.7500000000000001  0.0  1.0000\n  Cu  Cu8       1.0  0.0  0.5'
    '  0.5  1.0000\n  Au  Au6       1.0  0.0  0.7500000000000001  0.7500000000000001  1.0000\n  Au  Au7       1.0  0.'
    '25  0.5  0.7500000000000001  1.0000\n  Cu  Cu9       1.0  0.25  0.7500000000000001  0.5  1.0000\n  Au  Au8      '
    ' 1.0  0.5  0.0  0.0  1.0000\n  Cu  Cu10      1.0  0.5  0.25  0.25  1.0000\n  Cu  Cu11      1.0  0.75000000000000'
    '01  0.0  0.25  1.0000\n  Au  Au9       1.0  0.7500000000000001  0.25  0.0  1.0000\n  Cu  Cu12      1.0  0.5  0.0'
    '  0.5  1.0000\n  Au  Au10      1.0  0.5  0.25  0.7500000000000001  1.0000\n  Cu  Cu13      1.0  0.75000000000000'
    '01  0.0  0.7500000000000001  1.0000\n  Au  Au11      1.0  0.7500000000000001  0.25  0.5  1.0000\n  Au  Au12     '
    ' 1.0  0.5  0.5  0.0  1.0000\n  Cu  Cu14      1.0  0.5  0.7500000000000001  0.25  1.0000\n  Au  Au13      1.0  0.'
    '7500000000000001  0.5  0.25  1.0000\n  Cu  Cu15      1.0  0.7500000000000001  0.7500000000000001  0.0  1.0000\n '
    ' Au  Au14      1.0  0.5  0.5  0.5  1.0000\n  Cu  Cu16      1.0  0.5  0.7500000000000001  0.7500000000000001  1.'
    '0000\n  Au  Au15      1.0  0.7500000000000001  0.5  0.7500000000000001  1.0000\n  Au  Au16      1.0  0.750000000'
    '0000001  0.7500000000000001  0.5  1.0000\n'
)

#: the recorded job's input, Cu4_build.cif (crystal.build's Cu, a = 3.61 Å; its sha256 is the recipe's input entry)
RECORDED_INPUT = (
    'data_Cu4\n_cell_length_a    3.61000000\n_cell_length_b    3.61000000\n_cell_length_c    3.61000000\n_cell_angle_al'
    "pha 90.00000000\n_cell_angle_beta  90.00000000\n_cell_angle_gamma 90.00000000\n_symmetry_space_group_name_H-M 'F "
    "m -3 m'\n_symmetry_Int_Tables_number 225\n_space_group_name_H-M_alt 'F m -3 m'\n_space_group_IT_number 225\n\nloop_"
    "\n_space_group_symop_operation_xyz\n  'x,y,z'\n  '-x,-y,z'\n  '-x,y,-z'\n  'x,-y,-z'\n  'z,x,y'\n  'z,-x,-y'\n  '-z,-x"
    ",y'\n  '-z,x,-y'\n  'y,z,x'\n  '-y,z,-x'\n  'y,-z,-x'\n  '-y,-z,x'\n  'y,x,-z'\n  '-y,-x,-z'\n  'y,-x,z'\n  '-y,x,z'\n  "
    "'x,z,-y'\n  '-x,z,y'\n  '-x,-z,-y'\n  'x,-z,y'\n  'z,y,-x'\n  'z,-y,x'\n  '-z,y,x'\n  '-z,-y,-x'\n  'x,y+1/2,z+1/2'\n  "
    "'-x,-y+1/2,z+1/2'\n  '-x,y+1/2,-z+1/2'\n  'x,-y+1/2,-z+1/2'\n  'z,x+1/2,y+1/2'\n  'z,-x+1/2,-y+1/2'\n  '-z,-x+1/2,y"
    "+1/2'\n  '-z,x+1/2,-y+1/2'\n  'y,z+1/2,x+1/2'\n  '-y,z+1/2,-x+1/2'\n  'y,-z+1/2,-x+1/2'\n  '-y,-z+1/2,x+1/2'\n  'y,x"
    "+1/2,-z+1/2'\n  '-y,-x+1/2,-z+1/2'\n  'y,-x+1/2,z+1/2'\n  '-y,x+1/2,z+1/2'\n  'x,z+1/2,-y+1/2'\n  '-x,z+1/2,y+1/2'\n"
    "  '-x,-z+1/2,-y+1/2'\n  'x,-z+1/2,y+1/2'\n  'z,y+1/2,-x+1/2'\n  'z,-y+1/2,x+1/2'\n  '-z,y+1/2,x+1/2'\n  '-z,-y+1/2,"
    "-x+1/2'\n  'x+1/2,y,z+1/2'\n  '-x+1/2,-y,z+1/2'\n  '-x+1/2,y,-z+1/2'\n  'x+1/2,-y,-z+1/2'\n  'z+1/2,x,y+1/2'\n  'z+1"
    "/2,-x,-y+1/2'\n  '-z+1/2,-x,y+1/2'\n  '-z+1/2,x,-y+1/2'\n  'y+1/2,z,x+1/2'\n  '-y+1/2,z,-x+1/2'\n  'y+1/2,-z,-x+1/2"
    "'\n  '-y+1/2,-z,x+1/2'\n  'y+1/2,x,-z+1/2'\n  '-y+1/2,-x,-z+1/2'\n  'y+1/2,-x,z+1/2'\n  '-y+1/2,x,z+1/2'\n  'x+1/2,z"
    ",-y+1/2'\n  '-x+1/2,z,y+1/2'\n  '-x+1/2,-z,-y+1/2'\n  'x+1/2,-z,y+1/2'\n  'z+1/2,y,-x+1/2'\n  'z+1/2,-y,x+1/2'\n  '-"
    "z+1/2,y,x+1/2'\n  '-z+1/2,-y,-x+1/2'\n  'x+1/2,y+1/2,z'\n  '-x+1/2,-y+1/2,z'\n  '-x+1/2,y+1/2,-z'\n  'x+1/2,-y+1/2,"
    "-z'\n  'z+1/2,x+1/2,y'\n  'z+1/2,-x+1/2,-y'\n  '-z+1/2,-x+1/2,y'\n  '-z+1/2,x+1/2,-y'\n  'y+1/2,z+1/2,x'\n  '-y+1/2,"
    "z+1/2,-x'\n  'y+1/2,-z+1/2,-x'\n  '-y+1/2,-z+1/2,x'\n  'y+1/2,x+1/2,-z'\n  '-y+1/2,-x+1/2,-z'\n  'y+1/2,-x+1/2,z'\n "
    " '-y+1/2,x+1/2,z'\n  'x+1/2,z+1/2,-y'\n  '-x+1/2,z+1/2,y'\n  '-x+1/2,-z+1/2,-y'\n  'x+1/2,-z+1/2,y'\n  'z+1/2,y+1/2"
    ",-x'\n  'z+1/2,-y+1/2,x'\n  '-z+1/2,y+1/2,x'\n  '-z+1/2,-y+1/2,-x'\n  '-x,-y,-z'\n  'x,y,-z'\n  'x,-y,z'\n  '-x,y,z'\n"
    "  '-z,-x,-y'\n  '-z,x,y'\n  'z,x,-y'\n  'z,-x,y'\n  '-y,-z,-x'\n  'y,-z,x'\n  '-y,z,x'\n  'y,z,-x'\n  '-y,-x,z'\n  'y,x"
    ",z'\n  '-y,x,-z'\n  'y,-x,-z'\n  '-x,-z,y'\n  'x,-z,-y'\n  'x,z,y'\n  '-x,z,-y'\n  '-z,-y,x'\n  '-z,y,-x'\n  'z,-y,-x'\n"
    "  'z,y,x'\n  '-x,-y+1/2,-z+1/2'\n  'x,y+1/2,-z+1/2'\n  'x,-y+1/2,z+1/2'\n  '-x,y+1/2,z+1/2'\n  '-z,-x+1/2,-y+1/2'\n "
    " '-z,x+1/2,y+1/2'\n  'z,x+1/2,-y+1/2'\n  'z,-x+1/2,y+1/2'\n  '-y,-z+1/2,-x+1/2'\n  'y,-z+1/2,x+1/2'\n  '-y,z+1/2,x+"
    "1/2'\n  'y,z+1/2,-x+1/2'\n  '-y,-x+1/2,z+1/2'\n  'y,x+1/2,z+1/2'\n  '-y,x+1/2,-z+1/2'\n  'y,-x+1/2,-z+1/2'\n  '-x,-z"
    "+1/2,y+1/2'\n  'x,-z+1/2,-y+1/2'\n  'x,z+1/2,y+1/2'\n  '-x,z+1/2,-y+1/2'\n  '-z,-y+1/2,x+1/2'\n  '-z,y+1/2,-x+1/2'\n"
    "  'z,-y+1/2,-x+1/2'\n  'z,y+1/2,x+1/2'\n  '-x+1/2,-y,-z+1/2'\n  'x+1/2,y,-z+1/2'\n  'x+1/2,-y,z+1/2'\n  '-x+1/2,y,z"
    "+1/2'\n  '-z+1/2,-x,-y+1/2'\n  '-z+1/2,x,y+1/2'\n  'z+1/2,x,-y+1/2'\n  'z+1/2,-x,y+1/2'\n  '-y+1/2,-z,-x+1/2'\n  'y+"
    "1/2,-z,x+1/2'\n  '-y+1/2,z,x+1/2'\n  'y+1/2,z,-x+1/2'\n  '-y+1/2,-x,z+1/2'\n  'y+1/2,x,z+1/2'\n  '-y+1/2,x,-z+1/2'\n"
    "  'y+1/2,-x,-z+1/2'\n  '-x+1/2,-z,y+1/2'\n  'x+1/2,-z,-y+1/2'\n  'x+1/2,z,y+1/2'\n  '-x+1/2,z,-y+1/2'\n  '-z+1/2,-y"
    ",x+1/2'\n  '-z+1/2,y,-x+1/2'\n  'z+1/2,-y,-x+1/2'\n  'z+1/2,y,x+1/2'\n  '-x+1/2,-y+1/2,-z'\n  'x+1/2,y+1/2,-z'\n  'x"
    "+1/2,-y+1/2,z'\n  '-x+1/2,y+1/2,z'\n  '-z+1/2,-x+1/2,-y'\n  '-z+1/2,x+1/2,y'\n  'z+1/2,x+1/2,-y'\n  'z+1/2,-x+1/2,y"
    "'\n  '-y+1/2,-z+1/2,-x'\n  'y+1/2,-z+1/2,x'\n  '-y+1/2,z+1/2,x'\n  'y+1/2,z+1/2,-x'\n  '-y+1/2,-x+1/2,z'\n  'y+1/2,x"
    "+1/2,z'\n  '-y+1/2,x+1/2,-z'\n  'y+1/2,-x+1/2,-z'\n  '-x+1/2,-z+1/2,y'\n  'x+1/2,-z+1/2,-y'\n  'x+1/2,z+1/2,y'\n  '-"
    "x+1/2,z+1/2,-y'\n  '-z+1/2,-y+1/2,x'\n  '-z+1/2,y+1/2,-x'\n  'z+1/2,-y+1/2,-x'\n  'z+1/2,y+1/2,x'\n\nloop_\n_atom_sit"
    'e_label\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n_atom_site_occupancy\nC'
    'u1 Cu 0.0000000000 0.0000000000 0.0000000000 1.0\n'
)


def test_the_recorded_build_from_before_replays(tmp_path, monkeypatch):
    """PB-T1's copper-gold-sqs candidate (recorded with the text form, before this change) rebuilds from its record:
    its values validate again and the kind runs (enumerate.sqs replays "stored": the stored candidate is the
    reference). Its fingerprint depends on icet's and numpy's versions (the record names them)."""
    pytest.importorskip("icet")
    from mace.builder import jobs, record
    out = tmp_path / "sqs"
    (out / "candidates").mkdir(parents=True)
    (out / "job.json").write_text(RECORDED_JOB, encoding="utf-8")
    (out / "index.jsonl").write_text(RECORDED_INDEX + "\n", encoding="utf-8")
    (out / "candidates" / "vfacf65.cif").write_text(RECORDED_CIF, encoding="utf-8")
    (tmp_path / "Cu4_build.cif").write_text(RECORDED_INPUT, encoding="utf-8")   # the input, by its recorded path
    monkeypatch.chdir(tmp_path)
    from mace.builder import cli
    rec = jobs.candidate_record_at(out, 0)
    assert json.loads(rec.recipe)["params"]["sqs.composition"] == TEXT          # the recorded text form
    report = record.rebuild(rec, source=cli.read_structure(tmp_path / "Cu4_build.cif"),
                            compare_with=out / "candidates" / "vfacf65.cif")
    assert report.verdict == "stored", (report.verdict, [r.reason for r in report.refusals])
