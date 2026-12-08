"""``mace.database.names_join.material_for``: a recorded run joins the material of its name only on proof
(PLAN-NAMES §3.5; round 246 answer 3; C2N-10 to C2N-19); ``same_material``: two decks given together are one
material only on proof (§3.8; round 252 B).

One assertion per line of §3.5's table, on a real ``MaterialDatabase`` file and real decks and outputs: the example
suite's diamond (``examples/suite/2-dense-3d/diamond``: an OPT deck and its output, the SP deck ``mace opt2d12``
wrote from that output, and its output), the NiO deck MACE writes and CRYSTAL23's outputs of it
(``tests/data/handoff_structures``), the suite's hBN slab deck (a layer group, which MACE does not read), copied
under other names into the test's folder.

0  a magnetic study lists the input: the study's material (MAG-g's rule); two magnetic CIFs copied out of their study
   folders are two inputs, not test 0 (CN-24).
1  the caller names the material or the parent, or the deck carries a lineage record (C2N-16).
-  the database has no material of the name: the name, created as today (5, no line).
2  the same input, by path or by bytes (a second path is listed in ``inputs``).
3  a continuation: the deck's structure is a run's final geometry (the suite's diamond SP deck written from the OPT,
   from another folder: C2N-10); read from the other end, a finished run that ended in a structure of the material
   (a parent recorded after its child); a displacement set by its ``mace_phonopy.json``; 228 for Ni against 28.
4  the same structure in any cell: two orderings of one NiO cell (moments ignored); a TAU strain set of an fcc
   parent (each deck is the parent's deck plus ELASTIC -2: C2N-11); the stored geometry when the files have moved
   (C2N-14).
5  none of them: ``<name>_<folder>`` with T-N6 and ``metadata`` (``inputs``, ``split_from``), or T-N7 when the deck
   cannot be read; ``nio`` against ``NiO``; exact spelling first, an alias honored; a follow-up of ``NiO_projB``'s
   run lands in ``NiO_projB`` (C2N-15).
   A name the database does not hold, or holds from the same path, reads no structure file and imports neither ase
   nor spglib (what the call itself adds to ``sys.modules``, in a fresh process); 200 such calls take under 1 s.

``same_material``: an OPT deck and an SP deck written by hand from the same structure (``structure``); the suite's
diamond OPT deck with its finished output beside it and the SP deck ``mace opt2d12`` wrote from that output, also
renamed by hand (``continues``); the database's run of the OPT deck, its output elsewhere (``lineage``); a CRYSTAL
deck written from a Quantum ESPRESSO run, by its ``handoff.json`` (``lineage``); and not the same: an SP deck relaxed
elsewhere beside an OPT deck that has not run, whatever its name says.
"""
import hashlib
import json
import lzma
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from mace.database.names_join import WHY_DIFFERS, material_for, same_material

REPO = Path(__file__).resolve().parent.parent
SUITE = REPO / "examples" / "suite"
DIAMOND = SUITE / "2-dense-3d" / "diamond"
HBN = SUITE / "3-slab-2d" / "hBN" / "SP"
NIO = REPO / "tests" / "data" / "handoff_structures"
#: NiO's conventional cell edge in the deck MACE wrote (a = 2.94863528 Å of the rhombohedral cell, x sqrt 2)
NIO_A = 2.94863528 * math.sqrt(2)


def structures():
    """The tests that read a CRYSTAL deck need ase (``input_structure``) and spglib (the comparison)."""
    pytest.importorskip("ase")
    pytest.importorskip("spglib")


def put(src, dst):
    """A real file at ``dst`` (its ``.xz`` unpacked); the parent folders made."""
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_file():
        shutil.copyfile(src, dst)
    else:
        dst.write_bytes(lzma.decompress(Path(str(src) + ".xz").read_bytes()))
    return dst


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def database(tmp):
    from mace.database.materials import MaterialDatabase
    return MaterialDatabase(str(Path(tmp) / "materials.db"))


def recorded(db, material, inp=None, out=None, calc_type="SP", formula="C", metadata=None):
    """One recorded run of ``material`` (made when missing): its calc id."""
    if db.get_material(material) is None:
        db.create_material(material, formula, metadata=metadata)
    calc = db.create_calculation(material, calc_type, input_file=str(inp) if inp else None)
    if out is not None:
        db.update_calculation_status(calc, "completed", output_file=str(out))
    return calc


def diamond(root):
    """The suite's diamond OPT and SP runs under ``root/diamond/{OPT,SP}``: {opt, opt_out, sp, sp_out}."""
    return {"opt": put(DIAMOND / "OPT" / "diamond_opt.d12", root / "diamond" / "OPT" / "diamond_opt.d12"),
            "opt_out": put(DIAMOND / "OPT" / "diamond_opt.out", root / "diamond" / "OPT" / "diamond_opt.out"),
            "sp": put(DIAMOND / "SP" / "diamond_sp.d12", root / "diamond" / "SP" / "diamond_sp.d12"),
            "sp_out": put(DIAMOND / "SP" / "diamond_sp.out", root / "diamond" / "SP" / "diamond_sp.out")}


def retitled(src, dst, title="a copy"):
    """``src`` with another title line: the same structure, other bytes."""
    lines = Path(src).read_text().splitlines(True)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_text(title + "\n" + "".join(lines[1:]))
    return Path(dst)


def nio(dst, a=None, ni=28, title=None):
    """The NiO deck MACE wrote (rhombohedral, two Ni sites with opposite spins: ATOMSPIN), or with ``a`` the same
    deck's settings on the rocksalt conventional cell of edge ``a``; ``ni``: Ni's atomic number in the deck;
    ``title``: another first line (other bytes)."""
    lines = (NIO / "nio_afm.d12").read_text().splitlines()
    if title is not None:
        lines[0] = title
    if a is not None:
        lines[3:9] = ["225", "%.8f" % a, "2", "28 0.0 0.0 0.0", "8 0.5 0.5 0.5"]
        cut = lines.index("ATOMSPIN")
        del lines[cut:cut + 3]
    lines = [(str(ni) + ln[2:]) if ln.startswith("28 ") else ln for ln in lines]
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_text("\n".join(lines) + "\n")
    return Path(dst)


# --- the table, line by line ---------------------------------------------------------------------------------------

def test_a_name_the_database_does_not_hold_is_the_name_itself(tmp_path):
    runs = diamond(tmp_path)
    assert material_for(database(tmp_path), "diamond", runs["opt"]) == ("diamond", 5, None, {})


def test_1_the_material_or_the_parent_the_caller_names(tmp_path):
    runs = diamond(tmp_path)
    db = database(tmp_path)
    calc = recorded(db, "diamond", runs["opt"], runs["opt_out"], "OPT")
    assert material_for(db, "graphite", runs["sp"], material="diamond") == ("diamond", 1, None, {})
    assert material_for(db, "graphite", runs["sp"], parent=calc) == ("diamond", 1, None, {})


def test_1_a_deck_with_a_lineage_record_joins_its_parent_s_material(tmp_path):
    runs = diamond(tmp_path)
    db = database(tmp_path)
    calc = recorded(db, "diamond", runs["opt"], runs["opt_out"], "OPT")
    deck = retitled(runs["sp"], tmp_path / "next" / "graphite_sp.d12")
    record = tmp_path / "next" / "graphite_sp.handoff" / "handoff.json"
    record.parent.mkdir()
    record.write_text(json.dumps({"parent": {"path": "../diamond/OPT/diamond_opt.out", "sha256": sha(runs["opt_out"]),
                                             "calc_id": calc}, "geometry_source_calc_id": calc}))
    assert material_for(db, "graphite", deck) == ("diamond", 1, None, {})


def test_2_the_same_input_by_path_joins_without_a_line(tmp_path):
    runs = diamond(tmp_path)
    db = database(tmp_path)
    recorded(db, "diamond", runs["opt"], runs["opt_out"], "OPT")
    assert material_for(db, "diamond", runs["opt"]) == ("diamond", 2, None, {})


def test_2_a_copy_joins_by_its_bytes_and_is_listed(tmp_path):
    runs = diamond(tmp_path)
    db = database(tmp_path)
    recorded(db, "diamond", runs["opt"], runs["opt_out"], "OPT")
    copy = put(runs["opt"], tmp_path / "elsewhere" / "diamond_opt.d12")
    got = material_for(db, "diamond", copy)
    assert got[:3] == ("diamond", 2, None)
    assert got.metadata == {"inputs": [{"path": str(runs["opt"]), "sha256": sha(runs["opt"])},
                                       {"path": str(copy), "sha256": sha(copy)}]}


def test_3_a_follow_up_deck_from_another_folder_continues_the_run(tmp_path):
    """The SP deck ``mace opt2d12`` wrote from the OPT's output (the conventional cell, 8 atoms) is the OPT's final
    geometry (the primitive cell CRYSTAL prints, 2 atoms): test 3, from any folder (C2N-10)."""
    structures()
    runs = diamond(tmp_path)
    db = database(tmp_path)
    recorded(db, "diamond", runs["opt"], runs["opt_out"], "OPT")
    follow = put(runs["sp"], tmp_path / "projA" / "sp" / "diamond_sp.d12")
    assert material_for(db, "diamond", follow) == ("diamond", 3, None, {})


def test_3_read_from_the_other_end_a_finished_parent_recorded_after_its_child(tmp_path):
    """A folder build records the runs in the order it finds their outputs, so the OPT can come after the SP made
    from it: the OPT's own final geometry is the SP's structure, which proves the chain from the other end. Without
    its output nothing proves it (the OPT started elsewhere)."""
    structures()
    runs = diamond(tmp_path)
    db = database(tmp_path)
    recorded(db, "diamond", runs["sp"], runs["sp_out"], "SP")
    assert material_for(db, "diamond", runs["opt"], output_path=runs["opt_out"]) == ("diamond", 3, None, {})
    assert material_for(db, "diamond", runs["opt"]).test == 5


def test_3_a_displacement_set_joins_by_its_record(tmp_path):
    runs = diamond(tmp_path)
    db = database(tmp_path)
    recorded(db, "diamond", runs["opt"], runs["opt_out"], "OPT")
    folder = tmp_path / "PHONON"
    deck = folder / "diamond_opt_ph222_disp-001.d12"
    text = runs["sp"].read_text().replace("6 1.250000000000E-01", "6 1.300000000000E-01", 1)
    folder.mkdir()
    deck.write_text(text)
    manifest = {"parent_out": str(runs["opt_out"]), "parent_out_sha256": sha(runs["opt_out"]),
                "parent_d12": str(runs["opt"]), "parent_d12_sha256": sha(runs["opt"]),
                "jobs": ["diamond_opt_ph222_disp-001"]}
    (folder / "mace_phonopy.json").write_text(json.dumps(manifest))
    assert material_for(db, "diamond", deck) == ("diamond", 3, None, {})
    (folder / "mace_phonopy.json").unlink()
    assert material_for(db, "diamond", deck).test == 5


def test_3_crystal_s_228_for_ni_is_28(tmp_path):
    structures()
    db = database(tmp_path)
    run = put(NIO / "nio_afm_scf_start.out", tmp_path / "run" / "NiO.out")
    recorded(db, "NiO", put(NIO / "nio_afm.d12", tmp_path / "run" / "NiO.d12"), run, formula="NiO")
    deck = nio(tmp_path / "ecp" / "NiO.d12", ni=228)
    assert "228 0.0000000000" in deck.read_text()
    assert material_for(db, "NiO", deck) == ("NiO", 3, None, {})


def test_4_the_stored_geometry_proves_a_copy_after_the_files_moved(tmp_path):
    """C2N-14: the material's deck and output are gone; the starting geometry the build stored
    (``initial_primitive_*``, ``initial_atomic_positions``) still proves a copy."""
    structures()
    from test_value_parity_routes import cli
    runs = diamond(tmp_path)
    keep = retitled(runs["sp"], tmp_path / "kept" / "diamond_sp.d12")
    cli(tmp_path, "analyze", "--extract-properties", tmp_path / "diamond" / "SP", "--register", "--db-path",
        tmp_path / "materials.db")
    for p in (runs["sp"], runs["sp_out"]):
        p.unlink()
    got = material_for(database(tmp_path), "diamond", keep)
    assert got[:3] == ("diamond", 4, None)


def test_4_two_orderings_of_one_cell_join(tmp_path):
    """Moments are not compared, on purpose: two magnetic orderings of one NiO cell (the deck's ATOMSPIN pair in the
    rhombohedral cell, and no moments in the rocksalt cell) are one material."""
    structures()
    db = database(tmp_path)
    recorded(db, "NiO", nio(tmp_path / "afm" / "NiO.d12"), formula="NiO")
    got = material_for(db, "NiO", nio(tmp_path / "fm" / "NiO.d12", a=NIO_A))
    assert got[:3] == ("NiO", 4, None)
    assert [e["path"] for e in got.metadata["inputs"]] == [str(tmp_path / "afm" / "NiO.d12"),
                                                           str(tmp_path / "fm" / "NiO.d12")]


def test_4_a_strain_set_of_an_fcc_parent_joins_the_parent(tmp_path):
    """C2N-11: a TAU strain deck is its parent's deck plus ELASTIC -2 (CRYSTAL applies the strain), so its structure
    is the parent's, atom for atom."""
    structures()
    from mace.transport.strain import strained_deck
    runs = diamond(tmp_path)
    db = database(tmp_path)
    recorded(db, "diamond", runs["sp"])
    for axis, eps in (("x", -0.01), ("x", 0.01), ("z", 0.005)):
        deck = tmp_path / "TRANSPORT" / ("diamond_sp_strain_%s%+.3f.d12" % (axis, eps))
        deck.parent.mkdir(exist_ok=True)
        deck.write_text(strained_deck(runs["sp"].read_text(), axis, eps))
        assert "ELASTIC" in deck.read_text()
        assert material_for(db, "diamond", deck)[:3] == ("diamond", 4, None)


def test_5_another_structure_gets_its_folder_name_with_one_line(tmp_path):
    structures()
    db = database(tmp_path)
    recorded(db, "NiO", nio(tmp_path / "NiO.d12"), formula="NiO")
    same = nio(tmp_path / "projA" / "nio.d12", a=NIO_A)
    assert material_for(db, "nio", same)[:3] == ("NiO", 4, None)
    other = nio(tmp_path / "projB" / "nio.d12", a=NIO_A * 1.01)
    got = material_for(db, "nio", other)
    assert got[:2] == ("nio_projB", 5)
    assert got.line == ("Note: %s is not the structure of the material NiO (NiO, 12 atoms; here NiO, 8 atoms): "
                        "recorded as nio_projB" % other)
    assert got.metadata == {"inputs": [{"path": str(other), "sha256": sha(other)}], "split_from": "nio"}


def test_3_the_suite_hbn_slab_deck_is_read_and_joins(tmp_path):
    """The suite's hBN deck (layer group 78) is read since LG: the recorded SP's structure (test 3)."""
    structures()
    db = database(tmp_path)
    recorded(db, "hBN", put(HBN / "hBN_sp.d12", tmp_path / "SP" / "hBN_sp.d12"),
             put(HBN / "hBN_sp.out", tmp_path / "SP" / "hBN_sp.out"), formula="BN")
    deck = retitled(HBN / "hBN_sp.d12", tmp_path / "mine" / "hBN_sp.d12")
    assert material_for(db, "hBN", deck)[:3] == ("hBN", 3, None)


def test_5_a_deck_that_cannot_be_read_could_not_be_compared(tmp_path, monkeypatch):
    """A slab deck in a layer group MACE does not read (the suite's hBN, layer group 78, taken out of the proved
    set); with no output to read its start from, it is not compared (T-N7)."""
    from mace.utils import lowdim_groups
    monkeypatch.setattr(lowdim_groups, "LAYER_GROUP_PROVED", lowdim_groups.LAYER_GROUP_PROVED - {78})
    structures()
    db = database(tmp_path)
    recorded(db, "hBN", put(HBN / "hBN_sp.d12", tmp_path / "SP" / "hBN_sp.d12"),
             put(HBN / "hBN_sp.out", tmp_path / "SP" / "hBN_sp.out"), formula="BN")
    deck = retitled(HBN / "hBN_sp.d12", tmp_path / "mine" / "hBN_sp.d12")
    got = material_for(db, "hBN", deck)
    assert got[:3] == ("hBN_mine", 5, "Note: %s could not be compared with the material hBN: recorded as hBN_mine"
                       % deck)


def test_5_the_exact_spelling_first_then_the_others_without_case(tmp_path):
    """C2N-17: a 1.1.6 database made on Linux can hold ``nio`` and ``NiO``."""
    structures()
    db = database(tmp_path)
    recorded(db, "nio", nio(tmp_path / "a" / "nio.d12"), formula="NiO")
    recorded(db, "NiO", nio(tmp_path / "b" / "NiO.d12"), formula="NiO")
    deck = nio(tmp_path / "c" / "nio.d12", a=NIO_A)
    assert material_for(db, "nio", deck)[:2] == ("nio", 4)
    assert material_for(db, "NiO", deck)[:2] == ("NiO", 4)
    assert material_for(db, "NIO", deck)[:2] == ("NiO", 4)        # no exact spelling: the others, sorted


def test_5_an_alias_is_honored(tmp_path):
    structures()
    db = database(tmp_path)
    recorded(db, "NiO", nio(tmp_path / "a" / "NiO.d12"), formula="NiO")
    db.add_material_alias("NiO_old", "NiO")
    assert material_for(db, "NiO_old", nio(tmp_path / "b" / "NiO_old.d12", a=NIO_A))[:2] == ("NiO", 4)


def test_5_a_follow_up_of_a_split_material_lands_in_it(tmp_path):
    """C2N-15: the materials split off the name are asked before a new id: by ``split_from``, and by the id
    ``<name>_<folder>`` the build wrote before 1.2.0."""
    structures()
    db = database(tmp_path)
    recorded(db, "NiO", nio(tmp_path / "NiO.d12"), formula="NiO")
    recorded(db, "NiO_projB", nio(tmp_path / "projB" / "NiO_opt.d12", a=NIO_A * 1.01), formula="NiO",
             metadata={"split_from": "NiO"})
    follow = nio(tmp_path / "projB" / "sp" / "NiO_sp.d12", a=NIO_A * 1.01, title="NiO_sp")
    assert material_for(db, "NiO", follow)[:3] == ("NiO_projB", 4, None)
    recorded(db, "NiO_projC", nio(tmp_path / "projC" / "NiO_opt.d12", a=NIO_A * 1.02), formula="NiO")
    older = nio(tmp_path / "projC" / "NiO_sp.d12", a=NIO_A * 1.02, title="NiO_sp")
    assert material_for(db, "NiO", older)[:3] == ("NiO_projC", 4, None)


def test_0_a_study_s_deck_joins_the_study_s_material_and_its_copied_cifs_do_not(tmp_path):
    """MAG-g's rule is test 0. Two magnetic CIFs copied out of their study folders are two inputs (CN-24)."""
    pytest.importorskip("spglib")
    from test_mag_g_extract import crystal_tree
    decks = crystal_tree(tmp_path / "s")
    db = database(tmp_path)
    assert material_for(db, "NiO", decks["AFM-1"])[:2] == ("NiO", 0)
    copies = []
    for oid in ("AFM-1", "AFM-2"):
        cif = sorted(decks[oid].parent.glob("*.mcif"))[0]
        copies.append(put(cif, tmp_path / "in" / oid / "NiO.mcif"))
    assert [material_for(db, "NiO", c).test for c in copies] == [5, 5]


# --- same_material: two decks given together ------------------------------------------------------------------------

def without_optgeom(src, dst):
    """``src`` (an OPT deck) as a single point of the same structure: its OPTGEOM block removed."""
    lines = Path(src).read_text().splitlines(True)
    start = next(i for i, ln in enumerate(lines) if ln.strip() == "OPTGEOM")
    end = next(i for i, ln in enumerate(lines) if ln.strip() == "ENDOPT")
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_text("".join(lines[:start] + lines[end + 1:]))
    return Path(dst)


def test_two_decks_of_one_structure_are_one_material(tmp_path):
    structures()
    runs = diamond(tmp_path)
    sp = without_optgeom(runs["opt"], tmp_path / "mine" / "diamond_sp.d12")
    assert same_material(runs["opt"], sp) == (True, "structure", None)


#: the name ``mace opt2d12`` gives an SP deck of a generated OPT name, with two tokens edited by hand ("mine" for
#: "symm", PBE0-D3 for PBE-D3)
EDITED = "diamond_opt_BULK_OPTGEOM_mine_CRYSTAL_OPT_symm_PBE0-D3_POB-TZVP-REV2_optimized_sp.d12"


@pytest.mark.parametrize("name", ["diamond_sp.d12", EDITED])
def test_an_sp_deck_written_from_the_opt_s_finished_output_continues_it(tmp_path, name):
    """The SP deck ``mace opt2d12`` wrote from the OPT's output, under its own name or renamed by hand to a long
    generated name with two tokens edited: the OPT's own output beside it ended in the SP deck's structure."""
    structures()
    opt = put(DIAMOND / "OPT" / "diamond_opt.d12", tmp_path / "work" / "diamond_opt.d12")
    put(DIAMOND / "OPT" / "diamond_opt.out", tmp_path / "work" / "diamond_opt.out")
    sp = put(DIAMOND / "SP" / "diamond_sp.d12", tmp_path / "work" / name)
    assert same_material(opt, sp) == (True, "continues", None)
    assert same_material(sp, opt) == (True, "continues", None)


def test_an_sp_deck_relaxed_elsewhere_and_an_opt_deck_that_has_not_run_are_not_proven(tmp_path):
    """The SP deck holds a relaxed structure, the OPT deck the unrelaxed one, and nothing ran: MACE cannot tell
    the same material optimized elsewhere from another polymorph. A generated follow-up name proves nothing."""
    structures()
    opt = put(DIAMOND / "OPT" / "diamond_opt.d12", tmp_path / "work" / "diamond_opt.d12")
    sp = put(DIAMOND / "SP" / "diamond_sp.d12", tmp_path / "work" / "diamond_opt_sp_B3LYP-D3_optimized.d12")
    assert same_material(opt, sp) == (False, None, WHY_DIFFERS)
    assert WHY_DIFFERS == "the structures differ and neither run continues the other"


def test_the_database_s_run_of_one_deck_proves_the_other(tmp_path):
    """Proof (2), its database half: the OPT deck's recorded run (its output in another folder) ended in the SP
    deck's structure."""
    structures()
    runs = diamond(tmp_path)
    db = database(tmp_path)
    opt = put(runs["opt"], tmp_path / "decks" / "diamond_opt.d12")
    recorded(db, "diamond", opt, runs["opt_out"], "OPT")
    sp = put(runs["sp"], tmp_path / "decks" / "diamond_sp.d12")
    assert same_material(opt, sp).same is False
    assert same_material(opt, sp, db=db) == (True, "lineage", None)


def test_a_cross_code_deck_with_its_handoff_record_is_its_parent_s_material(tmp_path):
    """A CRYSTAL deck written from a Quantum ESPRESSO run carries ``<stem>.handoff/handoff.json`` naming that run's
    output: lineage, whatever cell the deck holds now (here the suite's unrelaxed diamond cell, 3.5568 Å, against the
    run's 3.5448 Å, so the structures alone do not prove it)."""
    qe = SUITE / "qe" / "2-dense-3d" / "diamond" / "SP"
    stem = "diamond_dft_qe_sp_HSE06-D3_pdnc04"
    pwi = put(qe / (stem + ".pwi"), tmp_path / "qe" / (stem + ".pwi"))
    pwo = put(qe / (stem + ".pwo"), tmp_path / "qe" / (stem + ".pwo"))
    deck = without_optgeom(DIAMOND / "OPT" / "diamond_opt.d12", tmp_path / "crystal" / "diamond_sp.d12")
    record = tmp_path / "crystal" / "diamond_sp.handoff" / "handoff.json"
    record.parent.mkdir()
    record.write_text(json.dumps({"parent": {"path": "../qe/%s.pwo" % stem, "sha256": sha(pwo), "calc_id": None},
                                  "geometry_source_calc_id": None}))
    assert same_material(deck, pwi) == (True, "lineage", None)
    assert same_material(pwi, deck) == (True, "lineage", None)
    record.unlink()
    assert same_material(deck, pwi).same is False


# --- nothing a single name sees -------------------------------------------------------------------------------------

#: run in a fresh interpreter: a database holding ``diamond`` from ``deck``; then ``material_for`` for an unheld
#: name and for ``diamond`` from the same path, every structure read and file digest counted, the modules each call
#: adds; then 200 unheld names, timed
PROBE = """
import json, sys, time
from pathlib import Path
from mace.database.materials import MaterialDatabase
from mace.database import names_join as J
db_path, deck = Path(sys.argv[1]), Path(sys.argv[2])
db = MaterialDatabase(str(db_path))
db.create_material("diamond", "C")
db.create_calculation("diamond", "OPT", input_file=str(deck))
opened = []
read, digest = J._read, J._sha256
J._read = lambda *a, **k: opened.append(("read", str(a[0]))) or read(*a, **k)
J._sha256 = lambda *a, **k: opened.append(("sha256", str(a[0]))) or digest(*a, **k)
out = {}
for key, name in (("unheld", "graphite"), ("same path", "diamond")):
    before = set(sys.modules)
    got = J.material_for(db, name, deck)
    out[key] = [list(got[:2]), sorted(set(sys.modules) - before)]
t = time.perf_counter()
for i in range(200):
    J.material_for(db, "unheld%d" % i, deck)
out["200 calls"] = time.perf_counter() - t
out["opened"] = opened
out["spglib loaded"] = "spglib" in sys.modules
print(json.dumps(out))
"""


def test_a_single_name_reads_no_structure_and_imports_neither_ase_nor_spglib(tmp_path):
    deck = put(DIAMOND / "OPT" / "diamond_opt.d12", tmp_path / "diamond_opt.d12")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    p = subprocess.run([sys.executable, "-c", PROBE, str(tmp_path / "materials.db"), str(deck)], cwd=str(REPO),
                       env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-3000:]
    got = json.loads(p.stdout.strip().splitlines()[-1])
    assert got["unheld"][0] == ["graphite", 5]
    assert got["same path"][0] == ["diamond", 2]
    for key in ("unheld", "same path"):
        added = got[key][1]
        assert not [m for m in added if m.split(".")[0] in ("ase", "spglib")], (key, added)
    assert got["opened"] == []
    assert got["spglib loaded"] is False
    assert got["200 calls"] < 1.0
