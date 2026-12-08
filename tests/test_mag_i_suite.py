"""The example suite's magnetic-order studies (MAG-SPEC §8.3): NiO and a CrI3 monolayer, each in every starting
ordering of its list, run with Quantum ESPRESSO (PBE) and CRYSTAL (the suite's HSEsol-3c), in ``MAGNETIC/`` folders.

The manifest's ``magnetic`` blocks validate with the suite's own checker; the outputs are real runs, read here by
MACE's own readers and its folder build (energies, site moments, the state reached and the order kept); every file
of a study is named on the structure's stem, the ordering id being the folder (MAG-SPEC §5.2). The inputs are
written again by their recorded commands in tests/test_examples_suite.py
(test_each_magnetic_study_is_the_one_mace_convert_writes_today).
"""
import copy as _copy
import json
import sqlite3
import subprocess
import sys

import pytest

from conftest import REPO_ROOT
from mace import examples_suite as ES

SUITE = REPO_ROOT / "examples" / "suite"
MACE_CLI = REPO_ROOT / "mace_cli"
# the studies and their orderings (MAG-SPEC §3.8: NiO in cells up to 2x lists FM, AFM-1 and AFM-2; the CrI3
# monolayer in its own cell FM and one antiferromagnetic ordering; Quantum ESPRESSO's NiO adds the nonmagnetic run)
STUDIES = {("qe", "NiO"): ["FM", "AFM-1", "AFM-2", "NM"], ("crystal", "NiO"): ["FM", "AFM-1", "AFM-2"],
           ("qe", "CrI3"): ["FM", "AFM-1"], ("crystal", "CrI3"): ["FM", "AFM-1"]}
DIMENSIONALITY = {"NiO": 3, "CrI3": 2}


@pytest.fixture(scope="module")
def manifest():
    return ES.load_manifest(SUITE)


@pytest.fixture(scope="module")
def copy(tmp_path_factory):
    return ES.copy_suite(tmp_path_factory.mktemp("suite") / "s")


def _build_suite():
    sys.path.insert(0, str(REPO_ROOT / "examples" / "gui"))
    import build_suite
    return build_suite


def test_the_studies_validate_with_the_suite_checker(manifest):
    """1. The manifest with its studies is sound by mace/examples_suite.py's own checker; the four studies hold the
    orderings of their lists, each a real run whose files lie in its ordering folder; no database file is copied."""
    assert ES.problems(manifest) == []
    got = {(s["code"], s["entry"]): list(s["block"]["orderings"]) for s in ES.magnetic_studies(manifest)}
    assert got == STUDIES
    for s in ES.magnetic_studies(manifest):
        assert s["dimensionality"] == DIMENSIONALITY[s["entry"]] and s["material"] == s["entry"]
        assert s["folder"].endswith(f"/{s['entry']}/{ES.MAGNETIC}")
        assert s["block"]["study"] == f"{s['folder']}/{s['entry']}/{ES.STUDY_FILE}"
    for r in ES.magnetic_runs(manifest):
        c = r["cell"]
        assert c["origin"] == "mace", r["folder"]
        # a run that has not finished ships its input only, and its note says why
        assert c["status"] == ES.REAL or (c["status"] == ES.PENDING and c.get("note") and c.get("decks")), r["folder"]
        assert all(f.startswith(r["folder"] + "/") for f in c.get("files") or c["decks"]), r["folder"]
    assert not [f["path"] for f in manifest["files"] if f["path"].endswith(".db")]


def _renamed_input(m, block, cell):
    """The ordering's input under a name that does not start with the material (its file record moved along)."""
    old = next(f for f in cell["files"] if f.endswith("/" + cell["input"]))
    new = old.rsplit("/", 1)[0] + "/X" + cell["input"]
    cell["files"] = [new if f == old else f for f in cell["files"]]
    next(f for f in m["files"] if f["path"] == old)["path"] = new
    cell["input"] = "X" + cell["input"]


@pytest.mark.parametrize("breaks, rule", [
    (lambda m, b, c: m["files"].remove(next(f for f in m["files"] if f["path"] == b["study"])),
     "is not a file record of the manifest"),
    (_renamed_input, "does not start with the material's name NiO_"),
    (lambda m, b, c: c.pop("input"), "names the ordering's input"),
    (lambda m, b, c: b.update(command=[]), "command is the `mace` arguments"),
    (lambda m, b, c: b.update(study=b["study"].replace("/NiO/", "/")), "study is "),
    (lambda m, b, c: c.update(files=[f.replace("/AFM-2/", "/AFM-1/") for f in c["files"]]), "outside the cell's folder"),
], ids=["study-file", "input-name", "input", "command", "study-path", "folder"])
def test_each_broken_study_rule_is_a_problem(manifest, breaks, rule):
    """2. Each rule of a study is checked: its study file, each ordering's input inside its own folder and named on
    the structure's stem, the command."""
    m = _copy.deepcopy(manifest)
    (nio,) = [e for a in m["archetypes"] for e in a["entries"] if e["id"] == "NiO"]
    block = nio["codes"]["qe"]["magnetic"]                  # a section code's study sits in its codes block
    breaks(m, block, block["orderings"]["AFM-2"])
    bad = ES.problems(m)
    assert bad and any(rule in p for p in bad), bad


def test_a_finished_cell_reached_the_order_it_was_asked(manifest):
    """2b. A finished ordering's run reached the order it was asked for, or the checker refuses the cell. The red
    case is the stored row of the real CRYSTAL CrI3 FM run at PBEsol0-3c as `mace convert` wrote it (2026-12-03,
    95 SCF cycles): magnetic_state_reached antiferromagnetic, magnetic_order_kept false, set ferromagnetic."""
    assert ES.problems(manifest) == []
    for r in ES.magnetic_runs(manifest):
        res = r["cell"].get("result")
        if r["cell"]["status"] == ES.REAL:
            assert res["asked"] == res["state"] and res["kept"] is not False, r["folder"]
    m = _copy.deepcopy(manifest)
    (nio,) = [e for a in m["archetypes"] for e in a["entries"] if e["id"] == "NiO"]
    nio["magnetic"]["orderings"]["FM"]["result"].update(state="antiferromagnetic", kept=False, asked="ferromagnetic")
    bad = ES.problems(m)
    assert [p for p in bad if "reached antiferromagnetic, not the ferromagnetic order it was asked for" in p], bad


def test_every_file_name_gives_the_material_and_the_id_is_the_folder(manifest):
    """3. MAG-SPEC §5.2: every file of a study starts with the structure's stem and MACE's own reading of an input's
    name gives that material; a Quantum ESPRESSO input carries the ordering id in its name's tag slot, a CRYSTAL deck
    (whose name has no such slot) does not carry it at all."""
    from mace.core.naming import parse_name
    from mace.database.materials import create_material_id_from_file
    for s in ES.magnetic_studies(manifest):
        mat = s["material"]
        for r in ES.magnetic_runs(manifest):
            if (r["code"], r["entry"]) != (s["code"], s["entry"]):
                continue
            for f in r["cell"].get("files") or r["cell"]["decks"]:
                assert f.rsplit("/", 1)[1].startswith(mat), f
            inp = r["cell"]["input"]
            assert create_material_id_from_file(inp) == mat, inp
            parts = parse_name(inp.rsplit(".", 1)[0])
            if s["code"] == "qe":
                assert parts is not None and parts.material == mat and parts.tags == (r["ordering"],), inp
            else:
                assert r["ordering"] not in inp.rsplit(".", 1)[0].split("_"), inp


def test_the_crystal_cri3_study_runs_both_orderings_at_pbesol0_3c(manifest):
    """3b. CRYSTAL23's HSE-type screened exchange stops on the ferromagnetic CrI3 slab (DIIS NaN, then the ranks
    crash; the same deck converges with the global hybrid): both CrI3 orderings run at PBEsol0-3c, so that they
    compare, and the study says why; NiO stays at the suite's HSEsol-3c. The deck names carry the functional."""
    crystal = {s["entry"]: s for s in ES.magnetic_studies(manifest, manifest["code"])}
    cri3, nio = crystal["CrI3"]["block"], crystal["NiO"]["block"]
    assert {oid: c["input"] for oid, c in cri3["orderings"].items()} == {
        oid: "CrI3_SLAB_SP_symm_PBESOL03C_SOLDEF2MSVP.d12" for oid in ("FM", "AFM-1")}
    # the study gives Cr its 3 μB (--magnetic-moment Cr=3), so the ferromagnetic deck holds its net spin for its
    # first SCF cycles (SPINLOCK 6 10) and the run stays ferromagnetic
    fm, afm = cri3["orderings"]["FM"], cri3["orderings"]["AFM-1"]
    assert "--magnetic-moment" in cri3["command"] and "Cr=3" in cri3["command"]
    assert fm["status"] == ES.REAL and fm["result"]["state"] == fm["result"]["asked"] == "ferromagnetic", fm
    assert fm["result"]["kept"] is True
    assert afm["status"] == ES.REAL and afm["result"]["state"] == afm["result"]["asked"] == "antiferromagnetic"
    assert {c["input"] for c in nio["orderings"].values()} == {"NiO_CRYSTAL_SP_symm_HSESOL3C_SOLDEF2MSVP.d12"}
    assert "screened exchange stops on the ferromagnetic state" in cri3["note"] and "note" not in nio
    assert not [f["path"] for f in manifest["files"] if "/MAGNETIC/" in f["path"] and "CrI3_SLAB" in f["path"]
                and "PBESOL03C" not in f["path"]]


def test_the_structures_are_the_ones_the_builder_writes(manifest, copy):
    """4. NiO.cif and CrI3.cif are the builder's own (nio_cif, cri3_cif: rocksalt NiO at a = 4.17 Å; the CrI3
    monolayer at a = 6.867 Å in P-31m), and the structure has the space group the brief gives."""
    bs = _build_suite()
    writers = {"NiO": bs.nio_cif, "CrI3": bs.cri3_cif}
    for s in ES.magnetic_studies(manifest):
        cif = s["block"]["inputs"][0]
        assert (copy / cif).read_text(encoding="utf-8") == writers[s["entry"]](), cif
    spglib = pytest.importorskip("spglib")
    pytest.importorskip("ase")
    from ase.io import read
    for name, group in (("NiO", 225), ("CrI3", 162)):
        atoms = read(str(copy / next(s["block"]["inputs"][0] for s in ES.magnetic_studies(manifest)
                                     if s["entry"] == name)))
        cell = (atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers)
        assert spglib.get_symmetry_dataset(cell, symprec=1e-3).number == group, name


def _stored(copy, tmp_path, folder):
    """{ordering id: stored values} of a study's runs after MACE's folder build of its folder (the GUI's Update
    from Folder: `mace analyze --extract-properties --register`)."""
    from mace.properties import registry
    from test_examples_suite import _convert_env
    db = tmp_path / (folder.replace("/", "_") + ".db")
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "analyze", "--extract-properties",
                        str(copy / folder), "--register", "--db-path", str(db)], cwd=str(tmp_path),
                       env=_convert_env(tmp_path), capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=900)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    out = {}
    with sqlite3.connect(str(db)) as conn:
        for cid, f in conn.execute("SELECT calc_id, output_file FROM calculations"):
            rel = str(f).replace("\\", "/")
            oid = rel.rsplit("/", 2)[-2]
            out[oid] = registry.stored_values(conn, cid)
    return out


def test_each_output_is_read_by_mace_and_its_result_is_the_manifest_one(manifest, copy, tmp_path):
    """5. Each output classifies completed with its code's reader; its energy per formula unit is the manifest's; the
    folder build stores its site moments (one per atom), its ordering id, the order set, the state reached and
    whether the order was kept, and these are the manifest's."""
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    from mace import codes
    for s in ES.magnetic_studies(manifest):
        stored = _stored(copy, tmp_path, s["folder"])
        backend = codes.get(s["code"])
        real = {oid: c for oid, c in s["block"]["orderings"].items() if c["status"] == ES.REAL}
        assert sorted(stored) == sorted(real), (s["folder"], sorted(stored))
        for oid, cell in real.items():
            out = next(copy / f for f in cell["files"] if f.endswith(tuple(ES.ARCHETYPE_OUTPUTS) if s["code"] == "crystal"
                                                                       else tuple(manifest["sections"][s["code"]]["outputs"])))
            assert backend.classify(out)[0] == "completed", out
            res = cell["result"]
            atoms = len(backend.final_structure(out).numbers)
            assert res["formula_units"] * (2 if s["entry"] == "NiO" else 4) == atoms, (out, atoms)
            assert backend.facts(out).energy_ev / res["formula_units"] == pytest.approx(
                res["energy_ev_per_formula_unit"], abs=1e-5), out
            got = stored[oid]
            assert got["magnetic_ordering_id"] == oid, (out, got.get("magnetic_ordering_id"))
            assert got["magnetic_state_reached"] == res["state"] and got["magnetic_order_kept"] == res["kept"], out
            want_class = {"FM": "ferromagnetic", "NM": "nonmagnetic"}.get(oid, "antiferromagnetic")
            assert got["magnetic_order_intended"] == want_class, out
            if oid != "NM":
                assert len(got["magnetic_site_moments"]) == atoms, out


def test_the_readme_gives_each_study_its_numbers(manifest):
    """6. The suite's README (written from the manifest) has the table of the studies' energies and states and the
    sentence that they are examples of the workflow; the NiO SP cell's README sentence points at the plain-CIF run."""
    text = (SUITE / "README.md").read_text(encoding="utf-8")
    assert "## Magnetic orderings" in text
    assert ("These are PBE (Quantum ESPRESSO) and HSEsol-3c or PBEsol0-3c (CRYSTAL) results of a few starting "
            "patterns in small cells; they are examples of the workflow, not a study of NiO or CrI₃.") in text
    assert "CRYSTAL CrI3: CRYSTAL23's HSE-type screened exchange stops on the ferromagnetic state of this slab" in text
    assert "`MAGNETIC/NiO/AFM-2` writes the same ordering from the plain CIF." in text
    for r in ES.magnetic_runs(manifest):
        if r["cell"]["status"] != ES.REAL:
            assert f"{r['entry']} {r['ordering']}: the input only; {r['cell']['note']}" in text, r["folder"]
            continue
        e = r["cell"]["result"]["energy_ev_per_formula_unit"]
        assert f"| {r['entry']} | {r['ordering']} | {e:.4f} |" in text, r["folder"]
