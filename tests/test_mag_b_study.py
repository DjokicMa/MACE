"""MAG-b row 5: the study, ``mace.magnetic.study`` (MAG-SPEC §5.2, §5.3, §6.3, §4.4).

NiO.cif (rocksalt, Fm-3m, written here) is planned per class and cell choice against
``tests/data/mag_golden/study_NiO.json``; picking has no default when several orderings fit; ``write`` makes the
tree of §5.2, **every file on the stem ``NiO`` and the id in the folder**, so that
``mace.database.materials.create_material_id_from_file`` gives the material ``NiO`` for every written path and for a
deck named on the stem (the pin of CM-09: red if a name carries the id); the study file equals the SPEC's sample key
for key. Adding to a study: the same source adds; an equal ordering is ``Exists``; a new ordering whose id is taken
gets the next free id and a Note; another source starts ``NiO-2``. Custom: the pattern 2, 2, −2, −2 on the four Ni
of the cubic cell is AFM-1; a pattern that starts down is flipped and says so (T-21). Nonmagnetic: ``NM`` on NiO,
``plain`` on diamond. Then the import law of ``study`` and ``cli``.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mace.magnetic import study, texts

REPO = Path(__file__).resolve().parent.parent
GOLDEN = json.loads((REPO / "tests" / "data" / "mag_golden" / "study_NiO.json").read_text(encoding="utf-8"))

NIO_CIF = """data_NiO
_cell_length_a 4.17
_cell_length_b 4.17
_cell_length_c 4.17
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'F m -3 m'
_symmetry_Int_Tables_number 225
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Ni1 Ni 0 0 0
O1 O 0.5 0.5 0.5
"""

P1_HEAD = """data_{name}
_cell_length_a {a}
_cell_length_b {b}
_cell_length_c {c}
_cell_angle_alpha {al}
_cell_angle_beta {be}
_cell_angle_gamma {ga}
_symmetry_space_group_name_H-M 'P 1'
loop_
_symmetry_equiv_pos_as_xyz
x,y,z
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
"""


#: the structure of every file a test wrote, by path: the tests read it back without ASE (V1-MAG-b-12)
WRITTEN = {}


def conventional():
    from test_mag_a_enumeration import nio as nio_cell
    return nio_cell("conventional")


def p1_cif(path, structure):
    """A plain P1 CIF of ``structure`` (labels per element), as a test writes a file to read back."""
    WRITTEN[str(Path(path))] = structure
    from mace.magnetic.study import mcif_cell
    cellpar, symbols, fractions, labels, _ = mcif_cell(structure)
    a, b, c, al, be, ga = ("%.10f" % x for x in cellpar)
    rows = ["%s %s %.12f %.12f %.12f" % ((lab, sym) + tuple(f)) for lab, sym, f in zip(labels, symbols, fractions)]
    path.write_text(P1_HEAD.format(name=path.stem, a=a, b=b, c=c, al=al, be=be, ga=ga) + "\n".join(rows) + "\n",
                    encoding="utf-8")
    return path


def nio_file(folder, name="NiO.cif"):
    """NiO.cif (Fm-3m) on disk; its structure is the conventional cell MAG-a's tests build (Ni first)."""
    path = Path(folder) / name
    path.write_text(NIO_CIF, encoding="utf-8")
    WRITTEN[str(path)] = conventional()
    return path


def mcif_structure(path):
    """A magnetic CIF as a Structure through ``read_mcif`` alone (no ASE)."""
    import numpy as np
    from mace.core.structure import Structure
    from mace.magnetic import sites
    from mace.utils import mcif
    cell = mcif.read_mcif(path)
    rows = np.asarray(mcif.lattice(cell.cellpar))
    carts = (np.asarray(cell.fractions) @ rows).tolist()
    return Structure.from_cell([sites.number(s) for s in cell.symbols], carts, rows.tolist(),
                               pbc=(True, True, True), labels=list(cell.labels), magmoms=list(cell.moments))


def read(path):
    """The structure of a file a test wrote; a ``.mcif`` through ``read_mcif``; anything else through the codes'
    reader (ASE)."""
    hit = WRITTEN.get(str(Path(path)))
    if hit is not None:
        return hit
    if str(path).endswith(".mcif"):
        return mcif_structure(path)
    pytest.importorskip("ase", reason="a CIF is read through the codes' reader, which uses ASE")
    from mace.magnetic.cli import read_structure
    return read_structure(path)


@pytest.fixture(scope="module")
def nio(tmp_path_factory):
    path = nio_file(tmp_path_factory.mktemp("nio"))
    return path, read(path)


def _summary(st):
    groups = [[(o.get("symmetry") or {}).get("number"), (o.get("symmetry") or {}).get("operations"),
               o.get("multiple")] for o in st.orderings]
    out = {"ids": [o["id"] for o in st.orderings], "groups": groups,
           "more_at_2x": st.more_at_2x["count"] if st.more_at_2x else None, "blocked": st.blocked,
           "footer": st.footer}
    return out


@pytest.mark.parametrize("case", sorted(k for k in GOLDEN if not k.startswith("_")))
def test_plan_against_the_golden(nio, case):
    path, structure = nio
    order, cell = case.split()
    st = study.plan(structure, study.Request(order=order, cell=cell), code="crystal", source=path)
    want = dict(GOLDEN[case])
    descriptions = want.pop("descriptions", None)
    assert _summary(st) == want
    if descriptions is not None:
        assert [o["description"] for o in st.orderings] == descriptions


def test_this_cell_says_the_2x_sweep_holds_one_more(nio):
    path, structure = nio
    st = study.plan(structure, study.Request(order="antiferromagnetic", cell="this"), code="crystal", source=path)
    assert st.more_at_2x == {"count": 1, "text": "Cells up to 2× the primitive cell hold 1 more.",
                             "action": {"label": "Show them", "set": {"magnetic.cell": "2x"}}}


def test_pick_has_no_default_when_several_fit(nio):
    path, structure = nio
    st = study.plan(structure, study.Request(order="antiferromagnetic", cell="2x"), code="crystal", source=path)
    with pytest.raises(study.PickNeeded) as exc:
        study.pick(st)
    assert str(exc.value) == "2 orderings fit; name the ones to write with --magnetic-pick (ids, numbers, all or first:N)"
    assert exc.value.count == 2
    assert [o["id"] for o in study.pick(st, "first:1")] == ["AFM-1"]
    assert [o["id"] for o in study.pick(st, "all")] == ["AFM-1", "AFM-2"]
    assert [o["id"] for o in study.pick(st, "AFM-2")] == ["AFM-2"]
    assert [o["id"] for o in study.pick(st, "1,3")] == ["FM", "AFM-2"]       # numbers: positions in the table
    with pytest.raises(study.Refused):
        study.pick(st, "AFM-9")


def _tree(root):
    return sorted(p.relative_to(root).as_posix() for p in Path(root).rglob("*"))


def test_write_makes_the_tree_on_the_stem_and_the_specs_study_file(nio, tmp_path):
    from mace.database.materials import create_material_id_from_file
    path, structure = nio
    req = study.Request(order="antiferromagnetic", cell="2x", pick="AFM-1,AFM-2", with_fm=True, with_nm=True)
    st = study.plan(structure, req, code="crystal", source=path)
    picked = study.pick(st)
    assert [o["id"] for o in picked] == ["FM", "AFM-1", "AFM-2", "NM"]
    written = study.write(st, picked, tmp_path / "setup", name="NiO")
    root = tmp_path / "setup"
    assert _tree(root) == ["NiO", "NiO/AFM-1", "NiO/AFM-1/NiO.mcif", "NiO/AFM-2", "NiO/AFM-2/NiO.mcif", "NiO/FM",
                           "NiO/FM/NiO.mcif", "NiO/NM", "NiO/magnetic_orderings.json"]
    assert not any("AFM" in p.name or "FM" in p.name for p in root.rglob("*") if p.is_file())
    assert [(e["id"], p.name if p else None, f.name) for e, p, f in written] == [
        ("FM", "NiO.mcif", "FM"), ("AFM-1", "NiO.mcif", "AFM-1"), ("AFM-2", "NiO.mcif", "AFM-2"), ("NM", None, "NM")]
    for p in root.rglob("*"):
        if p.is_file() and p.suffix == ".mcif":
            assert create_material_id_from_file(str(p)) == "NiO"
            assert create_material_id_from_file(str(p.parent / "NiO_CRYSTAL_SP_symm_HSESOL3C_SOLDEF2MSVP.d12")) == "NiO"
    data = json.loads((root / "NiO" / "magnetic_orderings.json").read_text(encoding="utf-8"))
    assert (root / "NiO" / "magnetic_orderings.json").read_bytes().endswith(b"}\n")
    assert set(data) == {"schema", "study", "material", "source", "code", "parent", "moments", "orderings"}
    assert data["schema"] == "mace.magnetic-study/1" and data["material"] == "NiO" and data["code"] == "crystal"
    assert len(data["study"]) == 8 and int(data["study"], 16) >= 0
    assert data["source"]["file"] == "NiO.cif" and len(data["source"]["sha256"]) == 64
    assert data["parent"] == {"space_group": 225, "symbol": "Fm-3m", "tolerance": 1e-05}
    assert data["moments"] == {"Ni": 2.0}
    afm2 = next(o for o in data["orderings"] if o["id"] == "AFM-2")
    assert set(afm2) == {"id", "class", "fingerprint", "key", "multiple", "cell", "signs", "net_mub", "compensated",
                         "symmetry", "description", "request", "folder", "structure", "inputs"}
    assert afm2["class"] == "antiferromagnetic" and afm2["multiple"] == 2 and afm2["signs"] == [1, -1]
    assert afm2["net_mub"] == 0.0 and afm2["compensated"] == "symmetry"
    assert afm2["symmetry"] == {"number": 166, "symbol": "R-3m", "operations": 12}
    assert afm2["description"] == "ferromagnetic (111) planes, alternating (type II)"
    assert afm2["request"] == {"order": "antiferromagnetic", "cell": "2x", "listed_as": "AFM-2"}
    assert afm2["folder"] == "AFM-2" and afm2["structure"] == "AFM-2/NiO.mcif" and afm2["inputs"] == []
    nm = next(o for o in data["orderings"] if o["id"] == "NM")
    assert nm == {"id": "NM", "class": "nonmagnetic", "folder": "NM", "structure": None,
                  "request": {"order": "nonmagnetic"}, "inputs": []}
    # the written cell is the ordering's: R-3m's two Ni, one up and one down
    from mace.utils.mcif import read_mcif
    cell = read_mcif(root / "NiO" / "AFM-2" / "NiO.mcif")
    assert sorted(round(m, 4) for m in cell.moments if m) == [-2.0, 2.0]


def test_add_inputs_records_the_writers_files(nio, tmp_path):
    path, structure = nio
    st = study.plan(structure, study.Request(order="ferromagnetic"), code="qe", source=path)
    (entry, mcif_path, folder), = study.write(st, study.pick(st), tmp_path, name="NiO")
    deck = folder / "NiO_dft_qe_sp_PBE_pdnc04_FM.pwi"
    deck.write_text("x", encoding="utf-8")
    study.add_inputs(folder.parent, "FM", [deck])
    study.add_inputs(folder.parent, "FM", [deck])
    data = json.loads((folder.parent / study.STUDY_FILE).read_text(encoding="utf-8"))
    assert data["orderings"][0]["inputs"] == ["FM/NiO_dft_qe_sp_PBE_pdnc04_FM.pwi"]


def test_adding_to_a_study(nio, tmp_path):
    from test_mag_a_enumeration import nio as nio_cell
    path, structure = nio
    two = study.plan(structure, study.Request(order="antiferromagnetic", cell="2x"), code="crystal", source=path)
    study.write(two, study.pick(two, "AFM-1"), tmp_path, name="NiO")
    study.write(two, study.pick(two, "AFM-2"), tmp_path, name="NiO")            # the same source adds
    data = json.loads((tmp_path / "NiO" / study.STUDY_FILE).read_text(encoding="utf-8"))
    assert [o["id"] for o in data["orderings"]] == ["AFM-1", "AFM-2"]
    # the rhombohedral cell of 2 formula units, "this cell", written into the same study: its AFM-1 is AFM-2 here
    rh = study.plan(nio_cell("rhombohedral"), study.Request(order="antiferromagnetic"), code="crystal", source=path)
    assert [o["id"] for o in rh.orderings] == ["AFM-1"]
    assert rh.orderings[0]["key"] == next(o["key"] for o in data["orderings"] if o["id"] == "AFM-2")
    with pytest.raises(study.Exists) as exc:
        study.write(rh, study.pick(rh), tmp_path, name="NiO")
    assert str(exc.value).startswith("AFM-2 is already written in ")
    # a new ordering whose id is taken: the next free id, and a Note
    fresh = tmp_path / "fresh"
    study.write(rh, study.pick(rh), fresh, name="NiO")                           # type II as AFM-1
    written = study.write(two, study.pick(two, "AFM-1"), fresh, name="NiO")      # type I, listed as AFM-1
    assert [e["id"] for e, _, _ in written] == ["AFM-2"] and written[0][2].name == "AFM-2"
    assert written[0][0]["request"]["listed_as"] == "AFM-1"
    assert two.notes[-1] == "Note: AFM-1 of this list is written as AFM-2: the study already has an AFM-1."
    # another source structure is another material (N-32): its own folder and name (NiO_<x>/FM, NiO_<x>.mcif)
    other = nio_file(tmp_path, "NiO_copy.cif")
    other.write_text(NIO_CIF + "# another file\n", encoding="utf-8")
    st3 = study.plan(structure, study.Request(order="ferromagnetic"), code="crystal", source=other)
    (entry, p, folder), = study.write(st3, study.pick(st3), fresh, name="NiO")
    assert folder.parent.name.startswith("NiO_") and folder.name == "FM" and p.name == folder.parent.name + ".mcif"


def test_custom_is_afm_1_and_a_down_start_is_flipped(nio):
    path, structure = nio
    ni = [i + 1 for i, z in enumerate(structure.numbers) if z == 28]
    assert len(ni) == 4
    st = study.plan(structure, study.Request(order="custom", moments={ni[0]: 2, ni[1]: 2, ni[2]: -2, ni[3]: -2}),
                    code="crystal", source=path)
    (o,) = st.orderings
    assert o["id"] == "CUSTOM" and o["symmetry"]["number"] == 123 and not o["flipped"]
    assert st.equals["id"] == "AFM-1" and st.equals["cells"] == "2x"
    assert st.equals["text"] == "This is AFM-1 of cells up to 2×: ferromagnetic (001) planes, alternating (type I)."
    assert texts.T21 not in st.notes
    down = study.plan(structure, study.Request(order="custom", moments={ni[0]: -2, ni[1]: 2, ni[2]: 2, ni[3]: -2}),
                      code="crystal", source=path)
    assert down.orderings[0]["flipped"] and texts.T21 in down.notes


def test_nonmagnetic(nio):
    from test_mag_a_enumeration import fill, fcc_rows
    path, structure = nio
    st = study.plan(structure, study.Request(order="nonmagnetic"), code="crystal", source=path)
    assert [o["id"] for o in st.orderings] == ["NM"] and st.nm and not st.plain
    diamond = fill(fcc_rows(3.567), fcc_rows(3.567), [(6, [0, 0, 0]), (6, [3.567 / 4] * 3)])
    plain = study.plan(diamond, study.Request(order="nonmagnetic"), code="crystal")
    assert plain.plain and plain.orderings == [] and study.pick(plain) == []


def test_the_answer_of_6_3(nio):
    path, structure = nio
    st = study.plan(structure, study.Request(order="antiferromagnetic", cell="2x"), code="crystal", source=path)
    answer = st.to_json()
    assert set(answer) == {"schema", "parent", "asks", "sites", "search", "orderings", "counts", "more_at_2x",
                           "equals", "capped", "blocked", "header", "footer"}
    assert answer["schema"] == "mace.magnetic-orderings/1"
    assert answer["parent"] == {"symbol": "Fm-3m", "number": 225, "tolerance": 1e-05, "loose": None}
    assert answer["asks"] == ["Ni"]
    ni = answer["sites"][0]
    assert ni == {"element": "Ni", "atoms": [1, 2, 3, 4], "moment": 2.0, "magnetic": True,
                  "source": "MACE's table: high-spin Ni2+", "wyckoff": "4a", "linked": True}
    assert answer["search"]["multiples"] == [1, 2] and answer["search"]["shapes"] == {"1": 1, "2": 2}
    afm2 = answer["orderings"][1]
    assert set(afm2) == {"id", "class", "fingerprint", "key", "multiple", "cell", "signs", "up", "down", "net_mub",
                         "compensated", "symmetry", "description", "notes"}
    assert afm2["symmetry"] == {"symbol": "R-3m", "number": 166, "operations": 12, "lower": True}
    assert afm2["notes"] == ["lower than Fm-3m (225): the input is written in R-3m"]
    assert answer["counts"] == {"ferromagnetic": 1, "antiferromagnetic": 2, "ferrimagnetic": 0}
    assert answer["header"] == ["Numbers are the order in this list."]
    assert answer["footer"][0] == "2 antiferromagnetic orderings in cells up to 2× the primitive cell."
    assert json.loads(json.dumps(answer)) == answer
    with_preview = st.to_json(preview=True)["orderings"][1]["preview"]
    assert set(with_preview) == {"numbers", "cart", "cell", "arrows"} and len(with_preview["arrows"]) == 2


def test_request_spellings_and_what_an_options_file_keeps():
    a = study.Request.from_mapping({"magnetic_order": "antiferromagnetic", "magnetic_cell": "2x",
                                    "magnetic_pick": "first:2", "magnetic_with_fm": True,
                                    "magnetic_moments": ["Ni=2", "Fe1=-3"]})
    b = study.Request.from_mapping({"magnetic.order": "antiferromagnetic", "magnetic.cell": "2x",
                                    "magnetic.pick": "first:2", "magnetic.with_fm": True,
                                    "magnetic.moments": {"Ni": 2, "Fe1": -3}})
    assert a == b and a.moments == {"Ni": 2.0, "Fe1": -3.0} and a.pick == "first:2"
    assert study.Request.from_mapping({"magnetic_order": "not-set"}) is None
    assert study.Request.from_mapping({}) is None
    kept, left = study.Request(order="antiferromagnetic", cell="2x", pick="AFM-1,3", moments={"Ni": 2, 4: 1}).saved()
    assert kept == {"magnetic.order": "antiferromagnetic", "magnetic.cell": "2x", "magnetic.with_fm": False,
                    "magnetic.with_nm": False, "magnetic.symprec": 1e-05, "magnetic.moments": {"Ni": 2.0}}
    assert left == ["the orderings AFM-1,3", "the moments of 4"]
    kept, left = study.Request(order="ferrimagnetic", pick="all").saved(sep="_")
    assert kept["magnetic_pick"] == "all" and left == []


def test_the_extra_texts():
    assert texts.UNKNOWN_PICK == "{value} names no ordering of this list ({ids})"
    assert texts.EXISTS == "{id} is already written in {folder}: pick another ordering, or overwrite it"
    assert texts.RENAMED == "Note: {listed} of this list is written as {id}: the study already has {article} {listed}."
    assert texts.SAVED_NOTE == ("Note: the options file does not keep {what}: they name atoms or list positions of "
                                "one structure.")


# --- the import law ---------------------------------------------------------------------------------------------

HEAVY = ("numpy", "spglib", "ase", "mace.builder", "mace.codes", "mace.core.options")


def _loaded(code):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    script = code + "\nimport json, sys\nprint(json.dumps(sorted(sys.modules)))\n"
    out = subprocess.run([sys.executable, "-c", script], cwd=str(REPO), env=env, capture_output=True, text=True,
                         timeout=120)
    assert out.returncode == 0, out.stderr
    mods = json.loads(out.stdout.strip().splitlines()[-1])
    return [m for m in mods if any(m == h or m.startswith(h + ".") for h in HEAVY)]


def test_study_and_cli_import_nothing_heavy():
    assert _loaded("import mace.magnetic.study, mace.magnetic.cli\n"
                   "import argparse\nfrom mace.magnetic import cli\np = argparse.ArgumentParser()\n"
                   "cli.add_arguments(p)\nns = p.parse_args([])\nassert cli.request_from(ns) is None") == []


def test_every_module_of_the_package_imports_lazily():
    assert _loaded("import mace.magnetic.sites, mace.magnetic.cells, mace.magnetic.symmetry,"
                   " mace.magnetic.orderings, mace.magnetic.describe, mace.magnetic.texts, mace.magnetic.specs,"
                   " mace.magnetic.study, mace.magnetic.cli") == []


# --- V1-MAG-b rows -----------------------------------------------------------------------------------------------

def test_the_codes_reader_reads_nio_cif_as_the_conventional_cell(tmp_path):
    pytest.importorskip("ase", reason="a CIF is read through the codes' reader, which uses ASE")
    from mace.magnetic.cli import read_structure
    path = nio_file(tmp_path)
    via_ase = read_structure(path)
    assert list(via_ase.numbers) == list(conventional().numbers)
    a = study.plan(via_ase, study.Request(order="antiferromagnetic", cell="2x"), code="crystal", source=path)
    b = study.plan(conventional(), study.Request(order="antiferromagnetic", cell="2x"), code="crystal", source=path)
    assert [o["key"] for o in a.orderings] == [o["key"] for o in b.orderings]


def test_other_moment_sizes_start_another_study(nio, tmp_path):
    """V1-MAG-b-3 (b), mutation M2: the same source and code with other sizes is another study (SPEC §5.2)."""
    path, structure = nio
    st = study.plan(structure, study.Request(order="ferromagnetic"), code="crystal", source=path)
    study.write(st, study.pick(st), tmp_path, name="NiO")
    other = study.plan(structure, study.Request(order="ferromagnetic", moments={"Ni": 1.5}), code="crystal",
                       source=path)
    (_, p, folder), = study.write(other, study.pick(other), tmp_path, name="NiO")
    assert folder == tmp_path / "NiO-2" / "FM" and p.name == "NiO.mcif"
    data = json.loads((tmp_path / "NiO-2" / study.STUDY_FILE).read_text(encoding="utf-8"))
    assert data["moments"] == {"Ni": 1.5}


def test_the_exists_refusal_names_the_folder_as_given(nio, tmp_path, monkeypatch):
    """V1-MAG-b-8: the folder as the caller gave the target, never resolved."""
    path, structure = nio
    monkeypatch.chdir(tmp_path)
    st = study.plan(structure, study.Request(order="ferromagnetic"), code="crystal", source=path)
    study.write(st, study.pick(st), "out", name="NiO")
    with pytest.raises(study.Exists) as exc:
        study.write(st, study.pick(st), "out", name="NiO")
    assert str(exc.value) == "FM is already written in out/NiO/FM: pick another ordering, or overwrite it"
    assert study.check(st, study.pick(st), "out", name="NiO", overwrite=True)["ids"] == ["FM"]
