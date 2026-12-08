"""MAG-g row 3: the stored magnetic keys (``mace/properties/defs/magnetic_order.py``; MAG-SPEC §7.1 to §7.3; CM-11,
CM-12, C2M-01, C2M-25), through ``mace analyze --extract-properties`` and the stored rows read back.

Real outputs only. A Quantum ESPRESSO NiO study written by ``mace.magnetic.study.write`` (NiO.cif, the orderings FM,
AFM-1, AFM-2 and NM): the FM folder holds the real ferromagnetic NiO run of ``tests/data/qe/hpcc_mag/nio_fm_label``,
AFM-1 the real antiferromagnetic run of ``tests/data/qe/hpcc/nio_afm_hand``, AFM-2 the suite's NiO run, NM the suite's closed-shell
graphene run (a run without spin listed as the study's NM entry), each renamed on the stem ``NiO`` with its tag, its
sidecar's material the one ``mace convert --code qe`` writes for ``NiO.mcif`` (``NiO``). The class of each run is
its ordering's; the cells are the runs' own. CRYSTAL: a real spin-polarized Ag2S single point as the FM and AFM-1
runs of a study named by pointer files, beside decks with an ATOMSPIN record (the NiO outputs of the CRYSTAL tree that
row 4 builds are not SCF runs, so they get no magnetic row).

Pinned: every key, its unit and value (the site moments equal the code's own key, the total equal); kept for the two
antiferromagnetic runs; the group without moments 225 beside the group as run 166; the suite's diamond and hBN
(spin-polarized with MACE's default moments) and NiO copied outside a study get no "set" key; the NM run's rows;
E - E(FM) = (E/Z - E_FM/Z_FM) x 1000 and absent when the FM run has another functional (CRYSTAL decks beside a real
Ag2S run, a study by pointer file); a two-step chain linked by ``study.carry`` (its E - E(FM) against the FM
follow-up), the same follow-up without its pointer file, and a branch folder ``NiO_sp_f2/`` with ``study.point``.
"""
import json
import lzma
import shutil
import sqlite3
from pathlib import Path

import pytest

from test_mag_b_study import nio_file, read
from test_value_parity_routes import cli

from mace.magnetic import study

REPO = Path(__file__).resolve().parent.parent
QE = REPO / "tests" / "data" / "qe"
SUITE = REPO / "examples" / "suite" / "qe"
QE_RUNS = {"FM": (QE / "hpcc_mag" / "nio_fm_label", "NiO_afm_dft_qe_sp_PBE_pdnc04"),
           "AFM-1": (QE / "hpcc" / "nio_afm_hand", "NiO_afm_hand"),
           "AFM-2": (SUITE / "2-dense-3d" / "NiO" / "SP", "NiO_afm_R-3m_dft_qe_sp_PBE_pdnc04"),
           "NM": (SUITE / "3-slab-2d" / "graphene" / "SP", "graphene_sp")}
DIAMOND = (SUITE / "2-dense-3d" / "diamond" / "SP", "diamond_dft_qe_sp_HSE06-D3_pdnc04")
HBN = (SUITE / "3-slab-2d" / "hBN" / "SP", "hBN_dft_qe_sp_HSE06-D3_pdnc04")
CRY_OUT = REPO / "tests" / "data" / "handoff_structures" / "nio_afm_testgeom.out"
CRY_D12 = REPO / "tests" / "data" / "handoff_structures" / "nio_afm.d12"
AG2S = REPO / "tests" / "data" / "label_band" / "ag2s_sg11_sp.out"
DECK = "NiO_CRYSTAL_SP_symm_HSE06-D3_POB-TZVP-REV2"
#: the CRYSTAL space-group line of each ordering's copy of the real output (as the orderings' decks are run)
CRY_GROUPS = {"FM": ("F M 3 M", 225), "AFM-1": ("P 4/M M M", 123), "AFM-2": ("R -3 M", 166)}
SET_KEYS = ("magnetic_order_intended", "magnetic_ordering_id", "magnetic_order_kept")
RESULT_KEYS = ("magnetic_total_moment_mub", "magnetic_absolute_moment_mub", "magnetic_site_moments",
               "magnetic_max_site_moment_mub", "magnetic_state_reached")


def qe_stem(oid):
    return "NiO_dft_qe_sp_PBE_pdnc04_" + oid


def copy_run(src_dir, src_stem, dst, new_stem, material=None):
    """The files of one real run under a new stem (``.xz`` unpacked); ``material``: the sidecar's material id."""
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(src_dir).iterdir()):
        if not p.name.startswith(src_stem + "."):
            continue
        name = new_stem + p.name[len(src_stem):]
        if name.endswith(".xz"):
            (dst / name[:-3]).write_bytes(lzma.decompress(p.read_bytes()))
        else:
            shutil.copyfile(p, dst / name)
    side = dst / (new_stem + ".mace.json")
    if material is not None and side.is_file():
        data = json.loads(side.read_text())
        data["material_id"] = material
        side.write_text(json.dumps(data, sort_keys=True, separators=(",", ":")))
    return dst / (new_stem + (".pwi" if (dst / (new_stem + ".pwi")).is_file() else ".out"))


def nio_study(root, code, with_nm=False):
    """The study of NiO.cif (antiferromagnetic, cell 2x, AFM-1 and AFM-2, with FM; with NM) under
    ``root/setup/NiO``: ``{id: folder}``."""
    root.mkdir(parents=True, exist_ok=True)
    src = nio_file(root)
    st = study.plan(read(src), study.Request(order="antiferromagnetic", cell="2x", pick="AFM-1,AFM-2",
                                             with_fm=True, with_nm=with_nm), code=code, source=src)
    return {entry["id"]: folder for entry, _mcif, folder in study.write(st, study.pick(st), root / "setup",
                                                                        name="NiO")}


def qe_tree(root, ids=("FM", "AFM-1", "AFM-2", "NM")):
    """The Quantum ESPRESSO NiO study with each folder's real run: ``{id: input}``."""
    folders = nio_study(root, "qe", with_nm="NM" in ids)
    out = {}
    for oid in ids:
        src, stem = QE_RUNS[oid]
        inp = copy_run(src, stem, folders[oid], qe_stem(oid), material="NiO" if oid != "NM" else None)
        study.add_inputs(folders[oid].parent, oid, [inp])
        out[oid] = inp
    return out


def crystal_tree(root):
    """The CRYSTAL NiO study: the same deck name in the three folders, beside a copy of the real output whose
    space-group line is the ordering's: ``{id: deck}``."""
    import re
    folders = nio_study(root, "crystal")
    out = {}
    for oid, (symbol, _number) in CRY_GROUPS.items():
        text = re.sub(r"(SPACE GROUP \(CENTROSYMMETRIC\)\s+:\s+)R -3 M", lambda m: m.group(1) + symbol,
                      CRY_OUT.read_text(), count=1)
        (folders[oid] / (DECK + ".out")).write_text(text)
        deck = folders[oid] / (DECK + ".d12")
        shutil.copyfile(CRY_D12, deck)
        study.add_inputs(folders[oid].parent, oid, [deck])
        out[oid] = deck
    return out


def build(root, folder, db):
    return cli(root, "analyze", "--extract-properties", folder, "--register", "--db-path", db)


def stored(db, output_file):
    """{key: (value, unit)} of the run whose output is ``output_file``, and its row (calc_id, material_id)."""
    from mace.properties import registry
    with sqlite3.connect(str(db)) as conn:
        rows = conn.execute("SELECT calc_id, material_id, output_file FROM calculations").fetchall()
        hit = [r for r in rows if r[2] and Path(r[2]).resolve() == Path(output_file).resolve()]
        assert len(hit) == 1, (output_file, rows)
        calc_id = hit[0][0]
        values = registry.stored_values(conn, calc_id)
        units = {}
        for table in ("properties", "property_blobs"):
            units.update(dict(conn.execute("SELECT property_name, property_unit FROM %s WHERE calc_id = ?" % table,
                                           (calc_id,)).fetchall()))
    return {k: (v, units.get(k)) for k, v in values.items()}, hit[0][:2]


def out_of(inp):
    return Path(inp).with_suffix(".pwo" if Path(inp).suffix == ".pwi" else ".out")


def spglib_or_skip():
    pytest.importorskip("spglib")


@pytest.fixture(scope="module")
def qe_built(tmp_path_factory):
    root = tmp_path_factory.mktemp("qe")
    inputs = qe_tree(root)
    db = root / "materials.db"
    build(root, "setup", db)
    return root, inputs, db


def test_every_key_of_the_quantum_espresso_study(qe_built):
    _root, inputs, db = qe_built
    for oid in ("AFM-1", "AFM-2", "FM"):
        got, (_calc, material) = stored(db, out_of(inputs[oid]))
        assert material == "NiO"
        moments = got["qe_site_magnetic_moments"][0]
        sites = got["magnetic_site_moments"]
        assert sites[1] == "μB"
        assert [s["moment"] for s in sites[0]] == moments
        assert [s["atom"] for s in sites[0]] == list(range(1, len(moments) + 1))
        assert sites[0][0]["element"] == "Ni"
        assert got["magnetic_total_moment_mub"] == (got["qe_total_magnetization_mub"][0], "μB")
        assert got["magnetic_absolute_moment_mub"] == (got["qe_absolute_magnetization_mub"][0], "μB")
        assert got["magnetic_max_site_moment_mub"] == (max(abs(m) for m in moments), "μB")
        assert got["magnetic_ordering_id"] == (oid, "code")
        assert got["magnetic_order_details"][1] == "JSON"
        assert got["magnetic_order_details"][0]["study"] == json.loads(
            (inputs[oid].parent.parent / study.STUDY_FILE).read_text())["study"]
        assert got["magnetic_order_details"][0]["carried_from"] is None
    afm = [stored(db, out_of(inputs[o]))[0] for o in ("AFM-1", "AFM-2")]
    for got in afm:
        assert got["magnetic_state_reached"] == ("antiferromagnetic", "category")
        assert got["magnetic_order_intended"] == ("antiferromagnetic", "category")
        assert got["magnetic_order_kept"] == (True, "boolean")
        assert got["magnetic_order_details"][0]["intended"] == [1, -1, 0, 0]
        assert got["magnetic_order_details"][0]["reached"] == [1, -1, 0, 0]
    fm, _ = stored(db, out_of(inputs["FM"]))
    assert fm["magnetic_state_reached"][0] == "ferromagnetic"
    assert fm["magnetic_order_intended"][0] == "ferromagnetic"
    assert fm["magnetic_order_kept"][0] is True


def test_the_group_without_moments_beside_the_group_as_run(qe_built):
    spglib_or_skip()
    _root, inputs, db = qe_built
    got, _ = stored(db, out_of(inputs["AFM-2"]))
    assert got["space_group_number"][0] == 166
    assert got["magnetic_space_group_without_moments"] == (225, "number")


def test_the_study_nm_run(qe_built):
    """A run without spin listed as the study's NM entry (CM-12)."""
    _root, inputs, db = qe_built
    got, _ = stored(db, out_of(inputs["NM"]))
    assert "qe_site_magnetic_moments" not in got
    assert got["magnetic_state_reached"][0] == "nonmagnetic"
    assert got["magnetic_order_intended"][0] == "nonmagnetic"
    assert got["magnetic_ordering_id"][0] == "NM"
    assert got["magnetic_order_kept"][0] is True
    assert got["magnetic_total_moment_mub"][0] == 0.0
    assert got["magnetic_absolute_moment_mub"][0] == 0.0
    assert "magnetic_site_moments" not in got


def test_energy_against_the_study_ferromagnetic_run(qe_built):
    _root, inputs, db = qe_built
    fm, _ = stored(db, out_of(inputs["FM"]))
    assert fm["magnetic_energy_vs_fm_mev"] == (0.0, "meV")
    e_fm = fm["total_energy_corrected_ev"][0] / 1           # 2 atoms: 1 formula unit
    for oid in ("AFM-1", "AFM-2"):
        got, _ = stored(db, out_of(inputs[oid]))
        want = (got["total_energy_corrected_ev"][0] / 2 - e_fm) * 1000   # 4 atoms: 2 formula units
        value, unit = got["magnetic_energy_vs_fm_mev"]
        assert unit == "meV"
        assert value == pytest.approx(want, rel=1e-9)
        # the runs' own README: per formula unit, the FM run is 265 meV above the AFM run
        assert round(value) == -265


def test_no_set_key_outside_a_study(tmp_path):
    """The suite's default spin-polarized runs (diamond, hBN) and NiO copied outside a study (CM-11)."""
    plain = tmp_path / "plain"
    outs = {}
    for name, (src, stem) in {"diamond": DIAMOND, "hBN": HBN, "NiO": QE_RUNS["AFM-2"]}.items():
        outs[name] = out_of(copy_run(src, stem, plain / name, stem))
    db = tmp_path / "materials.db"
    build(tmp_path, "plain", db)
    for name, out in outs.items():
        got, _ = stored(db, out)
        assert not [k for k in SET_KEYS + ("magnetic_order_details", "magnetic_energy_vs_fm_mev") if k in got], name
        assert all(k in got for k in RESULT_KEYS), name
    assert stored(db, outs["diamond"])[0]["magnetic_state_reached"][0] == "nonmagnetic"
    assert "magnetic_space_group_without_moments" not in stored(db, outs["diamond"])[0]
    nio, _ = stored(db, outs["NiO"])
    assert nio["magnetic_state_reached"][0] == "antiferromagnetic"
    assert [s["moment"] for s in nio["magnetic_site_moments"][0]] == nio["qe_site_magnetic_moments"][0]
    if __import__("importlib").util.find_spec("spglib"):
        assert nio["magnetic_space_group_without_moments"][0] == 225


def _ag2s_pair(root, functionals):
    """Two copies of a real CRYSTAL SP output (Ag2S) as the FM and AFM-1 runs of one study named by pointer
    files, each beside a deck whose DFT block names the functional given."""
    st = {"study": "0f0e0d0c", "parent": {"space_group": 11}}
    outs = {}
    for oid, fn in zip(("FM", "AFM-1"), functionals):
        folder = root / "ag" / oid
        folder.mkdir(parents=True)
        shutil.copyfile(AG2S, folder / "Ag2S_sp.out")
        (folder / "Ag2S_sp.d12").write_text("Ag2S_sp\nCRYSTAL\nEND\nDFT\nSPIN\n%s\nENDDFT\nATOMSPIN\n2\n1 1 2 %d\n"
                                            "END\n" % (fn, 1 if oid == "FM" else -1))
        study.point(folder, st, {"id": oid, "class": "ferromagnetic" if oid == "FM" else "antiferromagnetic"},
                    inputs=["Ag2S_sp.d12"])
        outs[oid] = folder / "Ag2S_sp.out"
    db = root / "materials.db"
    build(root, "ag", db)
    return db, outs


def test_a_crystal_run_that_lost_its_pattern(tmp_path):
    """CRYSTAL's moments are the ALPHA-BETA Mulliken block; the deck's ATOMSPIN record is the pattern set: a real
    spin-polarized Ag2S run whose two Ag were set up and down ends with no moment: nonmagnetic, not kept."""
    db, outs = _ag2s_pair(tmp_path, ("PBE0", "PBE0"))
    got, _ = stored(db, outs["AFM-1"])
    block = got["mulliken_alpha_minus_beta"][0]
    assert [s["moment"] for s in got["magnetic_site_moments"][0]] == [a["mulliken_population"]
                                                                      for a in block["atoms"]]
    assert got["magnetic_site_moments"][0][0]["element"] == "Ag"
    assert got["magnetic_total_moment_mub"][0] == block["total_electrons"]
    assert got["magnetic_ordering_id"][0] == "AFM-1"
    assert got["magnetic_order_intended"][0] == "antiferromagnetic"
    assert got["magnetic_state_reached"][0] == "nonmagnetic"
    assert got["magnetic_order_kept"][0] is False
    details = got["magnetic_order_details"][0]
    assert details["intended"][:2] == [1, -1] and not any(details["intended"][2:])
    assert details["changed_sites"] == [1, 2]
    if __import__("importlib").util.find_spec("spglib"):
        assert got["magnetic_space_group_without_moments"][0] == got["space_group_number"][0] == 11


def test_energy_against_fm_is_absent_for_another_functional(tmp_path):
    db, outs = _ag2s_pair(tmp_path / "other", ("PBE0", "B3LYP"))
    got, _ = stored(db, outs["AFM-1"])
    assert "magnetic_energy_vs_fm_mev" not in got
    report = got["extraction_provenance"][0]["derived"]["magnetic_energy_vs_fm"]
    assert report["status"] == "skipped"
    assert "the functional differs" in report["reason"]
    db, outs = _ag2s_pair(tmp_path / "same", ("PBE0", "PBE0"))
    got, _ = stored(db, outs["AFM-1"])
    assert got["magnetic_energy_vs_fm_mev"] == (0.0, "meV")      # the same output: E/Z equal
    assert got["magnetic_state_reached"][0] == "nonmagnetic"     # a spin-polarized run with no moment


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """AFM-2 and FM of the Quantum ESPRESSO study, each with a follow-up folder outside the study's tree linked by
    ``study.carry``; the AFM-2 follow-up again without its pointer; a branch folder ``NiO_sp_f2`` beside the study
    with a pointer to AFM-1 written by ``study.point``."""
    root = tmp_path_factory.mktemp("chain")
    inputs = qe_tree(root, ids=("FM", "AFM-1", "AFM-2"))
    db = root / "materials.db"
    build(root, "setup", db)
    follow = {}
    for oid in ("FM", "AFM-2"):
        src, stem = QE_RUNS[oid]
        new = "NiO_dft_qe_opt_PBE_pdnc04_" + oid
        inp = copy_run(src, stem, root / "opt" / oid, new, material="NiO")
        study.carry(inputs[oid], inp.parent, inputs=[inp.name])
        follow[oid] = inp
    build(root, Path("opt") / "FM", db)                       # the FM follow-up first: a QE store finds it then
    build(root, Path("opt") / "AFM-2", db)
    bare = copy_run(*QE_RUNS["AFM-2"], root / "bare" / "AFM-2", "NiO_dft_qe_opt_PBE_pdnc04_AFM-2", material="NiO")
    branch = root / "setup" / "NiO_sp_f2"
    src, stem = QE_RUNS["AFM-1"]
    binp = copy_run(src, stem, branch, "NiO_dft_qe_sp_PBE_pdnc04_AFM-1", material="NiO")
    found = study.find(inputs["AFM-1"])
    study.point(branch, found[0], found[1], inputs=[binp.name], study_file="../NiO/" + study.STUDY_FILE)
    build(root, "bare", db)
    build(root, Path("setup") / "NiO_sp_f2", db)
    return root, inputs, follow, bare, binp, db


def test_a_follow_up_carries_the_ordering(chain):
    _root, inputs, follow, _bare, _binp, db = chain
    got, (calc, material) = stored(db, out_of(follow["AFM-2"]))
    assert material == "NiO"
    assert got["magnetic_ordering_id"][0] == "AFM-2"
    assert got["magnetic_order_intended"][0] == "antiferromagnetic"
    assert got["magnetic_order_kept"][0] is True
    assert got["magnetic_order_details"][0]["carried_from"] == "../../setup/NiO/AFM-2/" + inputs["AFM-2"].name
    # against the FM follow-up of the same calculation type, not the FM single point
    fm_follow = stored(db, out_of(follow["FM"]))[1][0]
    fm_first = stored(db, out_of(inputs["FM"]))[1][0]
    from mace.properties import registry
    from mace.properties.defs import magnetic_order
    from mace.utils import db_build
    conn = db_build.open_ro(db)
    try:
        ctx = registry.RunContext(out_of(follow["AFM-2"]), "", registry.stored_values(conn, calc), "SP",
                                  {"input": follow["AFM-2"]}, calc_id=calc, material_id="NiO", code="qe", db=conn)
        used = magnetic_order._find_fm(ctx, conn)
    finally:
        conn.close()
    assert [u.calc_id for u in used] == [fm_follow] != [fm_first]
    assert got["magnetic_energy_vs_fm_mev"][0] == pytest.approx(-265, abs=1)


def test_the_follow_up_without_its_pointer_has_no_set_key(chain):
    _root, _inputs, _follow, bare, _binp, db = chain
    got, _ = stored(db, out_of(bare))
    assert got["magnetic_state_reached"][0] == "antiferromagnetic"
    assert got["magnetic_site_moments"][0]
    assert not [k for k in SET_KEYS if k in got]


def test_a_branch_folder_beside_the_study(chain):
    _root, _inputs, _follow, _bare, binp, db = chain
    got, _ = stored(db, out_of(binp))
    assert got["magnetic_ordering_id"][0] == "AFM-1"
    assert got["magnetic_order_intended"][0] == "antiferromagnetic"
    assert got["magnetic_order_kept"][0] is True


def test_a_carried_pointer_keeps_the_parents_reached_state(tmp_path):
    """The parent run's reached signs ride on the follow-up's pointer (``carry(..., reached=)``) and come back from
    ``find`` (rule 2), which the definition stores as ``carried_reached``; without them the entry has no such key."""
    from mace.magnetic import study
    parent = tmp_path / "AFM-2" / "NiO.pwi"
    parent.parent.mkdir()
    parent.write_text("x\n", encoding="utf-8")
    study.point(parent.parent, {"study": "0123abcd", "parent": {"space_group": 166}},
                {"id": "AFM-2", "class": "antiferromagnetic", "fingerprint": "f", "multiple": 2}, inputs=["NiO.pwi"])
    entry = study.carry(parent, tmp_path / "opt", inputs=["c.pwi"], reached=[1, -1, 0, 0])
    assert entry["reached"] == [1, -1, 0, 0]
    assert study.find(tmp_path / "opt" / "c.pwi")[1]["reached"] == [1, -1, 0, 0]
    plain = study.carry(parent, tmp_path / "opt2", inputs=["d.pwi"])
    assert "reached" not in plain and "reached" not in study.find(tmp_path / "opt2" / "d.pwi")[1]
