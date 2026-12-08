"""The bundled example suite (examples/suite): manifest, hydration, `mace examples`, the GUI hook.

Self-contained: it reads only what is in the repository (the gitignored output corpus is not needed).
Hydration always goes into a temporary copy, never into the checkout.
"""
import ast
import copy as _copy
import hashlib
import json
import lzma
import re
import subprocess
import sys

import pytest

import _private_tokens
from conftest import REPO_ROOT
from mace import examples_suite as ES

SUITE = REPO_ROOT / "examples" / "suite"
MACE_CLI = REPO_ROOT / "mace_cli"
ARCHETYPES = {"porous", "dense-3d", "slab-2d", "polymer-1d", "molecule-0d"}


@pytest.fixture(scope="module")
def manifest():
    return ES.load_manifest(SUITE)


@pytest.fixture(scope="module")
def copy(tmp_path_factory):
    return ES.copy_suite(tmp_path_factory.mktemp("suite") / "s")


def as_schema1(man):
    """``ES.view``'s inverse: the manifest a 1.1.6 MACE wrote (no ``code``, ``sections`` or ``codes``, schema 1)."""
    m = _copy.deepcopy(man)
    m.pop("code", None)
    m.pop("sections", None)
    m["schema"] = 1
    for a in m["archetypes"]:
        for e in a["entries"]:
            e.pop("codes", None)
    return m


@pytest.fixture(scope="module", params=["schema2", "schema1"])
def shaped(request, manifest):
    """The committed manifest, and the schema-1 shape a 1.1.6 reader sees: the schema-1 tests run on both."""
    return manifest if request.param == "schema2" else as_schema1(manifest)


def _recipes_gen():
    """examples/gui/build_recipes.py, the Builder section's generator (PB-T1)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_recipes", REPO_ROOT / "examples" / "gui" / "build_recipes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_suite():
    sys.path.insert(0, str(REPO_ROOT / "examples" / "gui"))
    import build_suite
    return build_suite


# one entry per dimensionality with every calculation type (Marcus: "full coverage of at least 1 3d, 1 2d,
# 1 1d, and 1 0d materials"); n/a only where CRYSTAL23 does not run it, with the manual page
FULL_COVERAGE = {3: "diamond", 2: "hBN", 1: "polyacetylene", 0: "EC"}


def test_five_archetypes_and_every_calc_type_has_a_status(shaped):
    manifest = shaped
    assert {a["id"] for a in manifest["archetypes"]} == ARCHETYPES
    assert manifest["calc_types"] == list(ES.CALC_TYPES)
    entries = {}
    for a in manifest["archetypes"]:
        assert a["entries"], a["id"]
        for e in a["entries"]:
            entries[e["id"]] = e
            for ct, c in e["cells"].items():
                assert ct in ES.CALC_TYPES and c["status"] in ("real", "failed", "pending", "n/a")
                if c["status"] == "n/a":
                    assert c.get("reason")
                if c["status"] == "failed":
                    assert c.get("note"), (e["id"], ct)          # the CRYSTAL line that says why
    for dim, eid in FULL_COVERAGE.items():
        e = entries[eid]
        assert e["dimensionality"] == dim, eid
        assert set(e["cells"]) == set(ES.CALC_TYPES), (eid, set(ES.CALC_TYPES) - set(e["cells"]))
        for ct, c in e["cells"].items():
            if c["status"] == "n/a":
                assert re.search(r"CRYSTAL23 manual.*p\.\d+", c["reason"]), (eid, ct, c["reason"])


def test_real_cells_name_files_and_pending_cells_ship_their_decks(shaped):
    manifest = shaped
    known = {f["path"] for f in manifest["files"]}
    for p in ES.pending(manifest):
        for deck in p["decks"]:
            assert deck in known
        assert p["decks"] or p["requires"], p      # a deck, or what to run first to write it
    for a in manifest["archetypes"]:
        for e in a["entries"]:
            for ct, c in e["cells"].items():
                if c["status"] in ("real", "failed"):
                    assert c["files"] and all(f in known for f in c["files"]), (e["id"], ct)
                    assert any(f.endswith((".out", ".dat", ".DAT")) for f in c["files"]), (e["id"], ct)


def test_stored_files_exist_and_the_repository_stays_lean(manifest):
    total, sections = 0, 0
    under = tuple(s["folder"] + "/" for s in manifest["sections"].values())
    for f in manifest["files"]:
        stored = SUITE / (f.get("stored") or f["path"])
        assert stored.is_file(), f
        if f["path"].startswith(under):
            sections += stored.stat().st_size
        else:
            total += stored.stat().st_size
    # 15 calculation types on four full-coverage entries. CRY-PROP-a (V1 class CPa-size): 10,317,408 stored bytes
    # before the COOP cells and the PATO files, 12,028,645 with them (21 files, 1,711,237 bytes); the line is the
    # measured total + 5 %. CRY-PROP-b (V1 class CPb-size): 12,179,274 with the XFAC cells and the POTM files (18 files,
    # 150,629 bytes); the line is that + 5 %; 12,436,399 with the SPOLBP cells and the KNbO3 entry (60 files, 257,125
    # bytes); the line is that + 5 %
    assert total < 13_058_000, total
    assert sections < 5_000_000, sections    # the QE and LAMMPS cells (QL-EX D-4: at most 5 MB stored)
    # nothing a run leaves behind: wavefunctions, scratch, job scripts
    assert not [f["path"] for f in manifest["files"] if re.search(r"\.(f9|f98|sh|o\d*)$|fort\.", f["path"])]


def test_hydration_restores_every_checksum_and_is_idempotent(manifest, copy):
    for f in manifest["files"]:
        p = copy / f["path"]
        assert p.is_file() and ES._sha256(p) == f["sha256"], f["path"]
        assert not (copy / (f["path"] + ".xz")).exists()
    again = ES.hydrate(copy)
    assert not again["written"] and not again["errors"] and again["present"]


def test_hydration_catches_a_corrupt_file(tmp_path):
    c = ES.copy_suite(tmp_path / "c", hydrated=False)
    victim = next(f for f in ES.load_manifest(c)["files"] if f.get("stored"))
    (c / victim["stored"]).write_bytes(b"not xz")
    res = ES.hydrate(c)
    assert any(victim["path"] in e for e in res["errors"])


def test_gui_hook_unpacks_a_suite_folder_once_and_ignores_others(tmp_path):
    c = ES.copy_suite(tmp_path / "c", hydrated=False)
    ES._DONE.discard(str(c.resolve()))
    res = ES.hydrate_for_root(c / "3-slab-2d")           # a folder inside the suite counts
    assert res and res["written"] and not res["errors"]
    assert ES.hydrate_for_root(c) is None                # already done in this process
    other = tmp_path / "plain"
    other.mkdir()
    assert ES.hydrate_for_root(other) is None


def test_decimate_cube_keeps_header_and_every_second_point():
    sys.path.insert(0, str(REPO_ROOT / "examples" / "gui"))
    import build_suite
    n = (4, 4, 4)
    head = ["title", "comment", "    1   0.0 0.0 0.0"] + [f"{n[k]:5d} " + " ".join("0.5" if i == k else "0.0" for i in range(3)) for k in range(3)] \
        + ["    1    1.0   0.0   0.0   0.0"]
    vals = [str(i) for i in range(64)]
    text = "\n".join(head + [" ".join(vals[a:a + 6]) for a in range(0, 64, 6)]) + "\n"
    out = build_suite.decimate_cube(text).split("\n")
    assert out[3].split()[0] == "2" and abs(float(out[3].split()[1]) - 1.0) < 1e-9
    kept = " ".join(out[7:]).split()
    assert kept == [str(i * 16 + j * 4 + k) for i in (0, 2) for j in (0, 2) for k in (0, 2)]


def test_large_cube_grids_are_decimated_by_four_and_zero_spin_cubes_are_spotted():
    """A chain's RANGE grid (polyacetylene: CRYSTAL's 100 x 518 x 404 points, 275 MB a cube) is decimated
    by 4, not 2, and a closed-shell run's SPIN cube (zero everywhere) is recognized, so neither pushes the
    stored suite past its size limit."""
    sys.path.insert(0, str(REPO_ROOT / "examples" / "gui"))
    import build_suite

    def head(n):
        return "\n".join(["t", "c", "    1   0.0 0.0 0.0"] + [f"{n[k]:5d} 0.1 0.0 0.0" for k in range(3)]
                         + ["    1    1.0   0.0   0.0   0.0"])
    assert build_suite.cube_step(head((100, 100, 403)) + "\n") == 2
    assert build_suite.cube_step(head((100, 518, 404)) + "\n") == 4
    n = (8, 8, 8)
    assert build_suite.decimate_cube(head(n) + "\n" + " ".join(["0.0"] * 512) + "\n", 4).split("\n")[0].endswith(
        "(every 4th grid point of the original)")
    assert build_suite.cube_is_zero(head(n) + "\n" + " ".join(["1.3E-15", "-2.3E-14"] * 256) + "\n")
    assert not build_suite.cube_is_zero(head(n) + "\n" + " ".join(["0.0"] * 511 + ["1.0E-03"]) + "\n")


def test_thinned_cube_grids_keep_an_even_periodic_step(manifest, copy):
    """A cube is thinned only by strides that divide each axis's point count (N/stride points at stride x the
    step), so a periodic grid stays evenly periodic for Bader charges and density dipoles; an axis with a prime
    count (graphene's 403 z points) stays whole."""
    sys.path.insert(0, str(REPO_ROOT / "examples" / "gui"))
    import build_suite
    assert build_suite.cube_strides([100, 518, 404], 4) == [4, 7, 4]
    assert build_suite.cube_strides([100, 140, 105], 2) == [2, 2, 3]
    assert build_suite.cube_strides([100, 100, 403], 2) == [2, 2, 1]
    n = (6, 6, 5)
    head = ["t", "c", "    1   0.0 0.0 0.0"] + [f"{n[k]:5d} " + " ".join("0.5" if i == k else "0.0" for i in range(3))
                                                  for k in range(3)] + ["    1    1.0   0.0   0.0   0.0"]
    out = build_suite.decimate_cube("\n".join(head + [" ".join(["1.0"] * 180)]) + "\n", 2).split("\n")
    assert [int(out[3 + k].split()[0]) for k in range(3)] == [3, 3, 5]
    assert float(out[3].split()[1]) == 1.0 and float(out[5].split()[3]) == 0.5
    for f in manifest["files"]:
        if f["path"].endswith(".CUBE") and "decimated" in f.get("note", ""):
            lines = (copy / f["path"]).read_text().split("\n", 6)
            assert "decimated by" in f["note"] and all(int(lines[3 + k].split()[0]) > 1 for k in range(3)), f["path"]


def test_no_private_paths_in_text_files(copy):
    bad = re.compile(r"/mnt/|/home/|@msu\.edu", re.I)
    for p in copy.rglob("*"):
        if p.is_file():
            text = p.read_text(errors="replace")
            # the owner's login by its digest (tests/_private_tokens.py), in any case as before
            assert not bad.search(text) and not _private_tokens.contains_private(text, _private_tokens.LOGIN_ANY_CASE), p


# Row L-1 (FIX3-P456d): the suite never names the host a run ran on. A cell's note gives the ranks and the time
# ("4 MPI ranks, 6 s"), a file's source the kind of machine ("on an MSU HPCC development node"): a development
# node's name (dev-<family><n>) or one of MSU HPCC's host names (mace/submission/site.py MSU_HOST_RE) is neither.
# The hosts below are made up in those forms (no real node is named here).
def _host_names(text):
    from mace.submission.site import MSU_HOST_RE
    return sorted({w for w in re.findall(r"[A-Za-z0-9-]+", text)
                   if re.fullmatch(r"dev-[a-z]+[0-9]+", w, re.I) or MSU_HOST_RE.match(w)})


def test_the_suite_names_no_host_it_ran_on():
    for name in ("MANIFEST.json", "README.md"):
        lines = (SUITE / name).read_text(encoding="utf-8").splitlines()
        named = [(i + 1, _host_names(t)) for i, t in enumerate(lines) if _host_names(t)]
        assert not named, f"{name}: {len(named)} lines name a host, e.g. {named[:3]}"


@pytest.mark.parametrize("field,text,host", [
    ("ran", "4 MPI ranks on dev-zen99, 6 s", "dev-zen99"),
    ("source", "Quantum ESPRESSO run by `mace run --track -n 8` on an MSU HPCC development node (dev-xyz7), "
               "2026-11-16", "dev-xyz7"),
    ("sources", {"diamond_dft_qe_opt.pwo": "Quantum ESPRESSO run as SLURM job 1 by `mace submit --track` on an MSU "
                                           "HPCC compute node (nal-0), 2026-11-18"}, "nal-0"),
    ("pending", "submitted from dev-abc1, still queued", "dev-abc1")], ids=["ran", "source", "sources", "pending"])
def test_a_cell_record_that_names_its_host_stops_the_section_build(tmp_path, field, text, host):
    """build_suite.py --sections refuses a cell.json whose run texts name a host, with the cell and the field named,
    before anything is staged or written; the texts the suite ships pass."""
    bs = _build_suite()
    rd = tmp_path / "qe" / "2-dense-3d" / "diamond" / "SP"
    rd.mkdir(parents=True)
    info = {"origin": "mace", "ran": "4 MPI ranks, 6 s",
            "source": "Quantum ESPRESSO run by `mace run --track -n 4` on an MSU HPCC development node, 2026-11-16"}
    assert _host_names(json.dumps(info)) == []
    info[field] = text
    assert _host_names(json.dumps(info)) == [host]
    (rd / "cell.json").write_text(json.dumps(info), encoding="utf-8")
    before = (SUITE / "MANIFEST.json").read_bytes()
    with pytest.raises(SystemExit) as e:
        bs.build_sections(tmp_path)
    msg = str(e.value)
    assert "qe/2-dense-3d/diamond/SP" in msg and field in msg and host in msg, msg
    assert (SUITE / "MANIFEST.json").read_bytes() == before
    assert not [p for p in SUITE.parent.iterdir() if p.name.startswith("suite_sections_")]


def test_cli_lists_the_table_and_copies(tmp_path):
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "examples"], capture_output=True, text=True,
                       cwd=str(REPO_ROOT), stdin=subprocess.DEVNULL, timeout=120)
    assert r.returncode == 0, r.stderr
    # the legend names only the words the tables use (UXR2-ad row 6): no cell is deck only today
    for word in ("EC", "polyacetylene", "graphene", "diamond", "SOD", "no example", "output", "n/a"):
        assert word in r.stdout
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "examples", "copy", str(tmp_path / "x")],
                       capture_output=True, text=True, cwd=str(REPO_ROOT), stdin=subprocess.DEVNULL, timeout=120)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "x" / "5-molecule-0d" / "EC" / "OPT" / "EC_opt.out").is_file()


def test_hydrated_outputs_open_in_the_structure_reader(copy):
    pytest.importorskip("ase")
    from mace.gui import structures as S
    want = {"5-molecule-0d/EC/OPT/EC_opt.out": ("C3H4O3", "MOLECULE"),
            "3-slab-2d/hBN/OPT/hBN_opt.out": ("BN", "SLAB"),
            "2-dense-3d/diamond/SP/diamond_sp.out": ("C2", "CRYSTAL"),
            "3-slab-2d/graphene/SP/graphene_sp.out": ("C2", "SLAB"),
            "4-polymer-1d/polyacetylene/OPT/polyacetylene_opt.out": ("C2H2", "POLYMER"),
            "3-slab-2d/4LG_AA/OPT/4LG_AA_opt.out": ("C96", "SLAB"),
            "1-porous/SOD/OPT/SOD_opt.d12": ("O24Si12", "CRYSTAL")}
    for rel, (formula, dim) in want.items():
        s = S.read_structure(copy / rel)
        assert s["formula"] == formula and s["dimensionality"] == dim, rel


def test_hydrated_plot_data_loads(copy):
    pytest.importorskip("plotly")
    from mace.gui import results
    assert results.band_data(copy / "2-dense-3d/diamond/BAND/diamond_band.BAND.DAT")["x"]
    assert results.dos_data(copy / "2-dense-3d/diamond/DOSS/diamond_doss.DOSS.DAT")["energy"]
    assert results.transport_data(copy / "2-dense-3d/C1-RCSR-bcu-f/TRANSPORT/bcu-f_transport.SEEBECK.dat")["blocks"]
    # runs made for the suite on the HPCC: a chain, a slab, a framework
    assert results.band_data(copy / "4-polymer-1d/polyacetylene/BAND/polyacetylene_band.BAND.DAT")["x"]
    assert results.dos_data(copy / "3-slab-2d/graphene/DOSS/graphene_doss.DOSS.DAT")["energy"]
    assert results.band_data(copy / "1-porous/SOD/BAND/SOD_band.BAND.DAT")["x"]
    assert results.transport_data(copy / "4-polymer-1d/polyacetylene/TRANSPORT/polyacetylene_transport.SEEBECK.DAT")["blocks"]
    # phonon band structures and DOS of the full-coverage entries (fort.25 of FREQCALC DISPERSION / PDOS)
    for rel in ("2-dense-3d/diamond/PHONON_BAND/diamond_phonon_band.f25",
                "3-slab-2d/hBN/PHONON_BAND/hBN_phonon_band.f25",
                "4-polymer-1d/polyacetylene/PHONON_BAND/polyacetylene_phonon_band.f25"):
        assert results.band_data(copy / rel)["domain"] == "phonon", rel
    for rel in ("2-dense-3d/diamond/PHONON_DOS/diamond_phonon_dos.f25", "3-slab-2d/hBN/PHONON_DOS/hBN_phonon_dos.f25",
                "4-polymer-1d/polyacetylene/PHONON_DOS/polyacetylene_phonon_dos.f25",
                "5-molecule-0d/EC/PHONON_DOS/EC_phonon_dos.f25"):
        assert results.dos_data(copy / rel)["energy"], rel


def test_mechanics_results_of_every_dimensionality(copy):
    """The ELASTIC, EOS, QHA and CPHF runs read back with `mace elastic analyze` (the GUI's Mechanical Properties
    Results): 3D in GPa and A^3, a slab or polymer in CRYSTAL's per-area or per-length units, a molecule's
    polarizability without a dielectric tensor."""
    from mace.elastic import analysis as A
    d = A.analyze_file(copy / "2-dense-3d/diamond/ELASTIC/diamond_elastic.out")
    c = d["elastic"]["matrix"]
    assert d["elastic"]["unit"] == "GPa" and 1000 < c[0][0] < 1250 and 100 < c[0][1] < 150 and 550 < c[3][3] < 650
    bm = A.analyze_file(copy / "2-dense-3d/diamond/EOS/diamond_eos.out")["eos"]["fits"]["birch_murnaghan"]
    assert 440 < bm["bulk_modulus_gpa"] < 470
    eps = A.analyze_file(copy / "2-dense-3d/diamond/CPHF/diamond_cphf.out")["dielectric"]["principal_epsilon"]
    assert 5.0 < eps[0] < 6.0
    q = A.analyze_file(copy / "4-polymer-1d/polyacetylene/QHA/polyacetylene_qha.out")
    assert q["dimensionality"] == 1 and q["qha"]["units"]["size_unit"] == "A"
    assert "L (A)" in A.report(q) and "GPa x A^2" in A.report(q)
    q = A.analyze_file(copy / "3-slab-2d/hBN/QHA/hBN_qha.out")
    assert q["dimensionality"] == 2 and q["qha"]["units"]["size_unit"] == "A^2"
    for rel, dim in (("5-molecule-0d/EC/CPHF/EC_cphf.out", 0), ("4-polymer-1d/polyacetylene/CPHF/polyacetylene_cphf.out", 1),
                     ("3-slab-2d/hBN/CPHF/hBN_cphf.out", 2)):
        po = A.analyze_file(copy / rel)
        assert po["dimensionality"] == dim and "dielectric" not in po, rel
        assert po["polarizability"]["components"][0]["alpha"] > 0, rel


def test_orbitals_of_a_spin_polarized_closed_shell_run_draw_alpha(copy):
    """CRYSTAL23 writes zero BETA coefficients for EC (SPIN, alpha = beta): the file's BETA fails the
    self-check, and BETA is drawn with the ALPHA orbitals (same levels, no net spin), saying so."""
    import numpy as np
    from mace.orbitals.dataset import OrbitalRun
    run = OrbitalRun.from_path(copy / "5-molecule-0d/EC/ORBITALS/EC_orbitals_orb.molden")
    kd = run.load(1)
    assert kd.status == "ok" and not kd.failed_spins and kd.beta_from_alpha
    assert "β = α" in kd.spin_note()
    homo = kd.homo("ALPHA")
    _, alpha, _ = run.grid(1, "ALPHA", [homo], max_points=100_000)
    _, beta, _ = run.grid(1, "BETA", [homo], max_points=100_000)
    assert alpha.size and abs(alpha).max() > 0
    np.testing.assert_allclose(beta, alpha)


def test_polyacetylene_start_geometry_has_the_literature_bonds():
    sys.path.insert(0, str(REPO_ROOT / "examples" / "gui"))
    import math
    import build_suite
    lines = build_suite.polyacetylene_cif().splitlines()
    a = float(next(x for x in lines if x.startswith("_cell_length_a")).split()[1])
    b = float(next(x for x in lines if x.startswith("_cell_length_b")).split()[1])
    at = {x.split()[0]: (float(x.split()[2]) * a, float(x.split()[3]) * b, float(x.split()[4]) * b)
          for x in lines if re.match(r"^[CH]\d ", x)}
    d = lambda p, q, s=0.0: math.dist(p, (q[0] + s, q[1], q[2]))  # noqa: E731
    assert a == pytest.approx(2.46) and len(at) == 4
    assert d(at["C1"], at["C2"]) == pytest.approx(1.36, abs=1e-6)            # C=C
    assert d(at["C2"], at["C1"], a) == pytest.approx(1.44, abs=1e-6)         # C-C to the next cell
    assert d(at["C1"], at["H1"]) == pytest.approx(1.09, abs=1e-6)
    assert d(at["C2"], at["H2"]) == pytest.approx(1.09, abs=1e-6)
    assert len({p[2] for p in at.values()}) == 1                              # planar


def test_run_outcome_names_the_crystal_line_that_stopped_a_run():
    sys.path.insert(0, str(REPO_ROOT / "examples" / "gui"))
    import build_suite
    ok = " CYC  10 ETOT(AU) -1.0\n EEEEEEEEEE TERMINATION  DATE 21 10 2026\n"
    assert build_suite.run_outcome(ok, "SP") is None
    scf = " == SCF ENDED - TOO MANY CYCLES            E(AU) -7.59E+01 CYCLES 100\n EEEEEEEEEE TERMINATION\n"
    assert "TOO MANY CYCLES" in build_suite.run_outcome(scf, "FREQ")
    grid = " ERROR **** GRID3D **** USE RANGE NOT SCALE - SYSTEM HAS ZERO EXTENT IN Z\n"
    assert "GRID3D" in build_suite.run_outcome(grid, "CHARGE+POTENTIAL")
    assert build_suite.run_outcome(" CYC 1\n", "SP")                           # cut off: no normal termination
    assert build_suite.run_outcome(ok, "OPT")                                 # OPT without OPT END - CONVERGED


def test_cube_problem_flags_the_degenerate_grid_scale_writes_for_a_planar_system():
    sys.path.insert(0, str(REPO_ROOT / "examples" / "gui"))
    import build_suite
    head = " Charge density\n title\n    4    0.000000    1.396725    9.448419\n"
    good = head + "  100    0.046944    0.000000    0.000000\n  344    0.0 0.046950 0.0\n   10    0.0 0.0 0.1\n"
    bad = head + "  100    0.046944    0.000000    0.000000\n  344    0.0 0.046950 0.0\n    1    0.000000    0.000000    Infinity\n"
    assert build_suite.cube_problem(good) is None
    assert "RANGE" in build_suite.cube_problem(bad)


# ---------------------------------------------------------------------------------------- schema 2 (QL-SUITE2)
# QE, LAMMPS and Builder examples get their own sections and folders, separated from the CRYSTAL archetype cells
# (Marcus, B13: "some example QE and llampps runs should be bundled intot he example suite and sperated from the
# crystal ones"; C10: "in example suite, just make sure the stuff is organized"). Schema 2 only adds keys, so a
# schema-1 reader keeps working and every CRYSTAL file record (and so every hydration checksum) is unchanged.

# V2: computed at step 0 of QL-SUITE2 from the W18 base's examples/suite/MANIFEST.json (schema 1, 227 file
# records, all under the five archetype folders) by the expression in _crystal_records_digest
CRYSTAL_FILES_SHA256 = "0f7597874d33fb8836fc6facb00b73814d1ee76609b979cafc314199a64ed332"
# The archetype cells added after schema 1 (CRY-PROP-a, V1 class CPa-S1): the COOP cell's files and the PATO files
# of the CHARGE+POTENTIAL cell of the four full-coverage entries, 21 records. They are new records; the 227 of
# schema 1 keep the digest above.
# CRY-PROP-b (V1 class CPb-S1): the XFAC cell's deck and output of diamond, hBN and polyacetylene and the POTM files
# (deck, output, fort.25) of the four CHARGE+POTENTIAL cells, 18 more new records.
AFTER_SCHEMA_1 = re.compile(r"^[^/]+/[^/]+/(COOP/[^/]+_coop\.(d3|f25|out)"
                            r"|CHARGE\+POTENTIAL/[^/]+_charge_pato(\.d3|\.out|_DENS\.CUBE)"
                            r"|XFAC/[^/]+_xfac\.(d3|out)|CHARGE\+POTENTIAL/[^/]+_potential\.(d3|out|f25)"
                            r"|SPOLBP/[^/]+)$")
# The CRYSTAL magnetic-order studies of NiO and CrI3 (MAG-SPEC §8.3): every file under their MAGNETIC/ folders,
# new records of neither shape above.
MAGNETIC_STUDY = re.compile(r"^[^/]+/[^/]+/MAGNETIC/")
PROPERTY_CELL_ENTRIES = ("2-dense-3d/diamond", "3-slab-2d/hBN", "4-polymer-1d/polyacetylene", "5-molecule-0d/EC")


def _no_section_cells(man, keep_files=False):
    """The manifest without its QE and LAMMPS cells (every entry's ``codes`` empty) and its Builder recipes (a recipe
    section's ``families`` empty) and, unless ``keep_files``, without their file records: the suite as it was before
    QL-EX and PB-T1 added them, for the tests of the section shapes."""
    m = _copy.deepcopy(man)
    for a in m["archetypes"]:
        for e in a["entries"]:
            e["codes"] = {}
    for s in m["sections"].values():
        if s["kind"] == ES.RECIPE_SECTION:
            s["families"] = []
    if not keep_files:
        under = tuple(s["folder"] + "/" for s in m["sections"].values())
        m["files"] = [f for f in m["files"] if not f["path"].startswith(under)]
    return m


def _crystal_records_digest(man):
    folders = tuple(a["folder"] + "/" for a in man["archetypes"])
    recs = [f for f in man["files"] if f["path"].startswith(folders) and not AFTER_SCHEMA_1.match(f["path"])
            and not MAGNETIC_STUDY.match(f["path"])]
    return hashlib.sha256(json.dumps(recs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def test_the_manifest_is_schema_2_sound_and_written_canonically(manifest):
    assert manifest["schema"] == 2
    assert ES.problems(manifest) == []
    assert ES.view(manifest) == manifest
    # the writer's own serialization, so the next --upgrade-manifest (or rebuild) churns nothing
    assert (SUITE / ES.MANIFEST).read_text(encoding="utf-8") == json.dumps(manifest, indent=1) + "\n"


def test_the_schema_1_shape_is_viewed_and_upgraded_back(manifest):
    bs = _build_suite()
    m1 = as_schema1(manifest)
    assert ES.problems(m1) == []
    v = ES.view(m1)
    assert v["code"] == manifest["code"] and v["sections"] == {}
    assert all(e["codes"] == {} for a in v["archetypes"] for e in a["entries"])
    assert list(v) == [k for k in manifest]                       # the keys sit where schema 2 puts them
    up = bs.upgrade(m1)
    plain = _no_section_cells(manifest, keep_files=True)               # schema 1 has no place for the section cells
    assert up == plain and json.dumps(up, indent=1) == json.dumps(plain, indent=1)
    assert bs.upgrade(manifest) == manifest                         # idempotent on schema 2
    assert ES.matrix(m1) == ES.matrix(manifest) and ES.pending(m1) == ES.pending(manifest)


def test_upgrade_refreshes_a_stale_section_and_keeps_the_manifest_own_keys(manifest):
    bs = _build_suite()
    stale = _copy.deepcopy(manifest)
    secs = stale["sections"]
    secs["qe"]["calc_types"] = secs["qe"]["calc_types"][:1]          # a SECTIONS change (a 1.2.0 calc type)
    secs["qe"]["variants"] = {}
    secs["lammps"]["title"] = "an old title"
    del secs["lammps"]["outputs"]
    secs["lammps"]["variants"] = {"MD": ["gone"]}                      # a derived key SECTIONS no longer has
    families = [{"id": "framework", "title": "Frameworks", "recipes": []}]
    secs["builder"]["families"] = families
    ent = stale["archetypes"][0]["entries"][0]
    ent["codes"] = {"qe": {"cells": {}}}
    up = bs.upgrade(stale)
    assert list(up["sections"]) == list(manifest["sections"])
    assert {k: v for k, v in up["sections"].items() if k != "builder"} == \
        {k: v for k, v in manifest["sections"].items() if k != "builder"}
    assert up["sections"]["builder"] == {**manifest["sections"]["builder"], "families": families}
    assert up["archetypes"][0]["entries"][0]["codes"] == {"qe": {"cells": {}}}
    assert bs.upgrade(up) == up                                      # a second upgrade is a no-op


def test_a_newer_schema_is_refused_by_the_view_but_still_hydrates(tmp_path):
    c = ES.copy_suite(tmp_path / "c", hydrated=False)
    m = json.loads((c / ES.MANIFEST).read_text(encoding="utf-8"))
    m["schema"] = 3
    (c / ES.MANIFEST).write_text(json.dumps(m, indent=1) + "\n", encoding="utf-8")
    newer = r"written by a newer MACE \(schema 3\); this MACE reads schemas 1 and 2"
    with pytest.raises(ValueError, match=newer):
        ES.view(ES.load_manifest(c))
    assert len(ES.problems(m)) == 1 and re.search(newer, ES.problems(m)[0])
    res = ES.hydrate(c, only=("2-dense-3d/diamond/SP/",))          # hydration needs only `kind` and `files`
    assert res["written"] == ["2-dense-3d/diamond/SP/diamond_sp.out"] and not res["errors"]


def test_crystal_file_records_and_cells_are_those_of_schema_1(manifest):
    assert _crystal_records_digest(manifest) == CRYSTAL_FILES_SHA256
    later = sorted(f["path"] for f in manifest["files"] if AFTER_SCHEMA_1.match(f["path"]))
    stems = {d: d.split("/")[1] for d in PROPERTY_CELL_ENTRIES}
    want = [f"{d}/COOP/{stems[d]}_coop.{x}" for d in PROPERTY_CELL_ENTRIES[:3] for x in ("d3", "f25", "out")]
    want += [f"{d}/CHARGE+POTENTIAL/{stems[d]}_charge_pato{x}" for d in PROPERTY_CELL_ENTRIES
             for x in (".d3", ".out", "_DENS.CUBE")]
    want += [f"{d}/XFAC/{stems[d]}_xfac.{x}" for d in PROPERTY_CELL_ENTRIES[:3] for x in ("d3", "out")]
    want += [f"{d}/CHARGE+POTENTIAL/{stems[d]}_potential.{x}" for d in PROPERTY_CELL_ENTRIES for x in ("d3", "out", "f25")]
    # SPOLBP (CRY-PROP-b): the four entries' displacement pairs and the KNbO3 entry, 12 files a cell
    spolbp = [f for f in later if "/SPOLBP/" in f]
    assert len(spolbp) == 60 and {f.rsplit("/", 2)[0] for f in spolbp} == set(PROPERTY_CELL_ENTRIES) | {"2-dense-3d/KNbO3"}
    want += spolbp
    assert later == sorted(want)
    # the CRYSTAL magnetic-order studies: each one's structure, options file and study file, and its orderings' files
    studies = ES.magnetic_studies(manifest, manifest["code"])
    assert {s["folder"] for s in studies} == {"2-dense-3d/NiO/MAGNETIC", "3-slab-2d/CrI3/MAGNETIC"}
    mag = [f for s in studies for f in s["block"]["inputs"] + [s["block"]["study"]]]
    mag += [f for r in ES.magnetic_runs(manifest, manifest["code"]) for f in r["cell"].get("files") or r["cell"]["decks"]]
    assert sorted(f["path"] for f in manifest["files"] if MAGNETIC_STUDY.match(f["path"])) == sorted(mag)
    v1 = ES.view(as_schema1(manifest))
    for a, a1 in zip(manifest["archetypes"], v1["archetypes"]):
        assert [e["cells"] for e in a["entries"]] == [e["cells"] for e in a1["entries"]], a["id"]
    assert ES.code_cells(manifest, manifest["code"]) == ES.code_cells(as_schema1(manifest), manifest["code"])


def test_readme_and_ignore_list_are_what_the_writer_makes_of_the_manifest(manifest):
    bs = _build_suite()
    assert bs.readme(manifest) == (SUITE / "README.md").read_text(encoding="utf-8")
    assert bs.ignore_text(manifest) == (SUITE / ".gitignore").read_text(encoding="utf-8")


def test_sections_come_from_the_code_capabilities_and_sit_outside_the_archetypes(manifest):
    from pathlib import Path
    from mace.codes.lammps import capabilities as LC
    from mace.codes.lammps.backend import LammpsBackend
    from mace.codes.qe import capabilities as QC
    from mace.codes.qe.backend import QEBackend
    bs = _build_suite()
    secs = manifest["sections"]
    assert list(secs) == list(bs.SECTIONS) == ["qe", "lammps", "builder"]
    want = json.loads(json.dumps(bs.SECTIONS))          # the derived keys; a recipe section's families are its own
    assert {n: {k: v for k, v in s.items() if k in bs.SECTION_DERIVED} for n, s in secs.items()} == \
        {n: {k: v for k, v in s.items() if k in bs.SECTION_DERIVED} for n, s in want.items()}
    assert {n: set(s) for n, s in secs.items()} == {n: set(s) for n, s in want.items()}
    qe, lmp, bld = secs["qe"], secs["lammps"], secs["builder"]
    assert qe["kind"] == lmp["kind"] == "code" and bld["kind"] == "recipes"
    assert qe["calc_types"] == list(QC.RUNS) and qe["variants"] == {"OPT": list(QC.OPT_TYPES)}
    rec = LC.record(LammpsBackend().model.kind)                     # what LammpsBackend.capabilities returns
    assert lmp["calc_types"] == [k for k, (status, _) in rec.calc_kinds.items() if status == "supported"]
    assert qe["outputs"] == [QEBackend().output_for(Path("x.pwi")).suffix]
    assert lmp["outputs"] == [LammpsBackend().output_for(Path("x.lmp")).suffix]
    assert [f["id"] for f in bld["families"]] == _recipes_gen().family_ids()
    assert [s["folder"] for s in secs.values()] == ["qe", "lammps", "builder"]       # the layout QL-EX, PB-T1 use
    arch = [a["folder"] for a in manifest["archetypes"]]
    assert not [(s, a) for s in secs.values() for a in arch if a.startswith(s["folder"]) or s["folder"].startswith(a)]
    assert all(set(e["codes"]) <= {"qe", "lammps"} for a in manifest["archetypes"] for e in a["entries"])
    # the recipes are the generator's table (PB-T1 part b): one per row, in its folder, with its title
    assert [(r["family"], r["recipe"], r["record"]["title"]) for r in ES.recipes(manifest)] == \
        sorted(((x["family"], x["id"], x["title"]) for x in _recipes_gen().RECIPES),
               key=lambda t: [f["id"] for f in bld["families"]].index(t[0]))


def _section_suite(root, manifest):
    """A copy of the real suite plus one cell of each shape: a real QE SP on diamond (a small input, an output
    stored .xz), a QE OPT variant ("cell and atoms") with its deck, a LAMMPS MD n/a citing decision 14, and one
    Builder recipe. The other QE and LAMMPS kinds of the four full-coverage entries are n/a citing decision 14,
    so the coverage law (live on every section holding a cell) holds."""
    c = ES.copy_suite(root, hydrated=False)
    m = _no_section_cells(manifest)
    ent = {e["id"]: e for a in m["archetypes"] for e in a["entries"]}

    def put(rel, data, stored=False):
        rec = {"path": rel, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "source": "this test"}
        (c / rel).parent.mkdir(parents=True, exist_ok=True)
        if stored:
            blob = lzma.compress(data)
            (c / (rel + ".xz")).write_bytes(blob)
            rec.update(stored=rel + ".xz", stored_bytes=len(blob))
        else:
            (c / rel).write_bytes(data)
        m["files"].append(rec)
        return rel

    pwi = put("qe/2-dense-3d/diamond/SP/diamond_sp.pwi", b"&CONTROL\n  calculation = 'scf'\n/\n")
    pwo = put("qe/2-dense-3d/diamond/SP/diamond_sp.pwo", b"     Program PWSCF v.7.3 starts on ...\n" * 50, stored=True)
    deck = put("qe/2-dense-3d/diamond/OPT-cell-and-atoms/diamond_opt.pwi", b"&CONTROL\n  calculation = 'vc-relax'\n/\n")
    recipe = put("builder/framework/sod-si/recipe.json", b'{"kind": "framework"}\n')
    m["files"].sort(key=lambda f: f["path"])
    secs = m["sections"]

    def na():
        return {"status": "n/a", "reason": "not run in this synthetic suite (decision 14)"}
    blocks = {code: {eid: {"cells": {k: na() for k in secs[code]["calc_types"]}} for eid in FULL_COVERAGE.values()}
              for code in ("qe", "lammps")}
    blocks["qe"]["diamond"]["cells"]["SP"] = {
        "status": "real", "files": [pwi, pwo], "origin": "hand-written",
        "record": {"pseudo_family": "SSSP efficiency", "version": "1.3.0", "sha256": {"C": "0" * 64}}}
    blocks["qe"]["diamond"]["cells"]["OPT"] = {"variants": {"cell and atoms": {"status": "pending", "decks": [deck],
                                                                               "origin": "mace"}}}
    blocks["lammps"]["diamond"]["cells"]["MD"] = {"status": "n/a", "reason": "LAMMPS MD is decision 14's"}
    for eid in FULL_COVERAGE.values():
        ent[eid]["codes"] = {code: blocks[code][eid] for code in ("qe", "lammps")}
    secs["builder"]["families"] = [{"id": "framework", "title": "Frameworks",
                                    "recipes": [{"id": "sod-si", "title": "Sodalite, pure silica", "files": [recipe]}]}]
    (c / ES.MANIFEST).write_text(json.dumps(m, indent=1) + "\n", encoding="utf-8")
    return c, m


def test_the_loader_reads_a_suite_with_section_cells(tmp_path, monkeypatch, manifest):
    bs = _build_suite()
    c, m = _section_suite(tmp_path / "c", manifest)
    assert ES.problems(m) == []
    rows = {(r["entry"], r["kind"], r["variant"]): r for r in ES.code_cells(m, "qe")}
    assert len(rows) == 4 * 2                         # SP and OPT on the four full-coverage entries
    assert rows[("diamond", "SP", None)]["folder"] == "qe/2-dense-3d/diamond/SP"
    assert rows[("diamond", "SP", None)]["cell"]["status"] == "real"
    assert rows[("diamond", "OPT", "cell and atoms")]["folder"] == "qe/2-dense-3d/diamond/OPT-cell-and-atoms"
    assert [(r["family"], r["recipe"], r["folder"]) for r in ES.recipes(m)] == [
        ("framework", "sod-si", "builder/framework/sod-si")]
    assert ES.pending(m, code="qe")[0]["variant"] == "cell and atoms"
    # hydration restores the new .xz, with its checksum
    res = ES.hydrate(c, only=("qe/",))
    assert res["written"] == ["qe/2-dense-3d/diamond/SP/diamond_sp.pwo"] and not res["errors"]
    pwo = next(f for f in m["files"] if f["path"].endswith(".pwo"))
    assert ES._sha256(c / pwo["path"]) == pwo["sha256"]
    # copy_suite copies the section files (hydrated, without the .xz)
    monkeypatch.setattr(ES, "default_suite_dir", lambda: c)
    d = ES.copy_suite(tmp_path / "d")
    assert ES._sha256(d / pwo["path"]) == pwo["sha256"] and not (d / pwo["stored"]).exists()
    assert (d / "builder/framework/sod-si/recipe.json").is_file()
    assert (d / "qe/2-dense-3d/diamond/OPT-cell-and-atoms/diamond_opt.pwi").is_file()
    # `mace examples` shows the CRYSTAL table unchanged, then a table per section that holds a cell
    real = ES.list_lines(_no_section_cells(manifest), SUITE)
    lines = ES.list_lines(m, SUITE)
    end = real.index("", real.index(manifest["code"].upper()) + 2)      # the CRYSTAL table ends; the legend follows
    assert lines[:end] == real[:end]
    rest = "\n".join(lines[end:])
    for title in ("Quantum ESPRESSO", "LAMMPS", "Builder recipes", "OPT cell and atoms", "framework/sod-si"):
        assert title in rest
    # the README gains the sections only now
    base, more = bs.readme(_no_section_cells(manifest)), bs.readme(m)
    cut = base.index("## Provenance")
    assert more.startswith(base[:cut]) and more.endswith(base[cut:]) and "## Quantum ESPRESSO" in more
    assert "## Quantum ESPRESSO" not in base and "## Builder recipes" not in base


def _cell(m, code, eid):
    return next(e for a in m["archetypes"] for e in a["entries"] if e["id"] == eid)["codes"][code]["cells"]


def _outside(m):
    rec = next(f for f in m["files"] if f["path"].endswith(".pwo"))
    rec["path"] = "qe/2-dense-3d/hBN/SP/diamond_sp.pwo"
    _cell(m, "qe", "diamond")["SP"]["files"][1] = rec["path"]


def _kind(m):
    _cell(m, "qe", "diamond")["MD"] = {"status": "n/a", "reason": "decision 14"}


def _variant(m):
    group = _cell(m, "qe", "diamond")["OPT"]["variants"]
    group["no such opt type"] = group.pop("cell and atoms")


def _uncited(m):
    _cell(m, "lammps", "diamond")["MD"]["reason"] = "not run"


def _vague_section(m):
    _cell(m, "lammps", "diamond")["MD"]["reason"] = "the manual section is unclear"


def _folder(m):
    m["sections"]["lammps"]["folder"] = "2-dense-3d"


def _section_kind(m):
    m["sections"]["builder"]["kind"] = "gallery"


def _coverage(m):
    next(e for a in m["archetypes"] for e in a["entries"] if e["id"] == "EC")["codes"]["lammps"]["cells"].pop("MD")


@pytest.mark.parametrize("breaks, rule", [
    (_outside, "outside the cell's folder"),
    (_kind, "is not a calculation type of section qe"),
    (_variant, "is not an OPT variant of section qe"),
    (_uncited, "n/a without a citation"),
    (_vague_section, "n/a without a citation"),
    (_folder, "overlaps the archetype folder 2-dense-3d"),
    (_section_kind, "unknown section kind 'gallery'"),
    (_coverage, "no 0D entry has every calculation type of section lammps"),
], ids=["file-outside-folder", "kind", "variant", "uncited-na", "vague-section-na", "section-folder", "section-kind",
        "coverage"])
def test_each_broken_rule_is_one_problem(tmp_path, manifest, breaks, rule):
    _, m = _section_suite(tmp_path / "c", manifest)
    breaks(m)
    found = ES.problems(m)
    assert len(found) == 1 and rule in found[0], found


@pytest.mark.parametrize("reason", ["the LAMMPS manual, section 5.3", "the QE manual, p. 12", "decision 14"])
def test_a_numbered_citation_cites(tmp_path, manifest, reason):
    _, m = _section_suite(tmp_path / "c", manifest)
    _cell(m, "lammps", "diamond")["MD"]["reason"] = reason
    assert ES.problems(m) == []


@pytest.mark.parametrize("key", ["code", "sections", "codes"])
def test_a_schema_2_manifest_without_a_key_is_refused(tmp_path, manifest, key):
    m = _copy.deepcopy(manifest)
    if key == "codes":
        m["archetypes"][-1]["entries"][-1].pop("codes")
    else:
        m.pop(key)
    lacks = f"this example suite's manifest (schema 2) lacks {key!r}"
    with pytest.raises(ValueError) as exc:
        ES.view(m)
    assert str(exc.value) == lacks
    assert ES.problems(m) == [lacks]
    for call in (ES.matrix, ES.pending, lambda man: ES.list_lines(man, SUITE)):
        with pytest.raises(ValueError, match=re.escape(lacks)):
            call(m)
    path = tmp_path / ES.MANIFEST                                    # --upgrade-manifest says so, writes nothing
    text = json.dumps(m, indent=1) + "\n"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit, match=re.escape(lacks)):
        _build_suite().upgrade_manifest(path)
    assert path.read_text(encoding="utf-8") == text


def test_the_loader_names_no_code_and_no_section():
    """mace/examples_suite.py stays code-neutral (tests/test_no_cross_contamination.py rules 1b, 1c): the only
    code name in it is the one view() gives a schema-1 manifest, and no comparison is with a code or section name
    or with a section-kind or origin literal (those rules compare against SECTION_KINDS and ORIGINS)."""
    from test_no_cross_contamination import REAL_CODE_NAMES, _str_values
    bs = _build_suite()
    src = (REPO_ROOT / "mace" / "examples_suite.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    names = set(bs.SECTIONS) | set(REAL_CODE_NAMES)
    assert [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and n.value in names] == ["crystal"]
    words = names | set(ES.SECTION_KINDS) | set(ES.ORIGINS)
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            for o in [node.left, *node.comparators]:
                assert not set(_str_values(o) or ()) & words, ast.unparse(node)
    assert ES.SECTION_KINDS == ("code", "recipes") and ES.ORIGINS == ("mace", "hand-written")
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    # mace.utils: ui.wrap, which wraps the listing on a terminal (UXR2-ad row 6); it names no code
    assert not [m for m in imported if m.startswith("mace.") and m not in ("mace.core.calc_types", "mace.utils")], \
        imported


def test_gui_hook_reaches_the_suite_from_a_section_folder(tmp_path):
    c = ES.copy_suite(tmp_path / "c", hydrated=False)
    deep = c / "qe" / "2-dense-3d" / "diamond" / "OPT" / "cell-and-atoms"     # five folders below the suite
    deep.mkdir(parents=True)
    assert ES.find_suite(deep) == c
    ES._DONE.discard(str(c.resolve()))
    res = ES.hydrate_for_root(deep)
    assert res and res["written"] and not res["errors"]
    other = tmp_path / "plain" / "a" / "b"
    other.mkdir(parents=True)
    assert ES.hydrate_for_root(other) is None


def test_cli_list_prints_the_list_lines_and_no_empty_section(manifest):
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "examples"], capture_output=True, text=True,
                       cwd=str(REPO_ROOT), stdin=subprocess.DEVNULL, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout == "\n".join(ES.list_lines(manifest, ES.default_suite_dir())) + "\n"
    for name, s in manifest["sections"].items():          # a section's table only once it holds a cell or recipe
        held = ES.code_cells(manifest, name) if s["kind"] == ES.CODE_SECTION else ES.recipes(manifest)
        assert (f"{s['title']} ({s['folder']}/)" in r.stdout) == bool(held), name


# ---------------------------------------------------------------------------------------- the QE and LAMMPS cells (QL-EX)
# Marcus, B13: "some example QE and llampps runs should be bundled intot he example suite and sperated from the crystal
# ones"; the example-suite law (every calculation type on a 3D, 2D, 1D and 0D material); round 98 item 1 ("we should
# support whatever QE actually supports"): QE SP and OPT ("atoms only", MACE's default for its default hybrid) on the four
# full-coverage entries, LAMMPS SP, OPT and MD on one entry of each archetype, and one hand-written QE input (graphene
# SP: diamond's SP is MACE's cell), each a real run; and NiO AFM-II (QL-EX D-5, round 98 item 2: "2. both a and b"), its
# starting moments from a magnetic CIF, a QE-only entry of the dense-3D archetype.
QE_CELLS = {(e, k, "atoms only" if k == "OPT" else None) for e in FULL_COVERAGE.values() for k in ("SP", "OPT")} \
    | {("graphene", "SP", None), ("NiO", "SP", None)}
LAMMPS_CELLS = {(e, k, None) for e in ("SOD", "diamond", "hBN", "polyacetylene", "EC") for k in ("SP", "OPT", "MD")}
HAND_WRITTEN = {("qe", "graphene", "SP")}
#: cells whose run is a queued SLURM job (deck only until it ends; the continuation that adds its output empties this):
#: none (QE diamond OPT, job 21198710, ended and is a real cell)
PENDING = set()
#: MACE's bundled pseudopotential table (mace/codes/qe/data/pseudodojo-nc-sr-pbe-0.4.json), the QE default (PQ-D)
PSEUDO_FAMILY, PSEUDO_VERSION = "pseudodojo-nc-sr-pbe-0.4", "0.4.1"
INPUT_SUFFIXES = {"qe": (".pwi", ".pseudo.sha256"), "lammps": (".lmp", ".data")}


def _cells(manifest, code):
    return {(r["entry"], r["kind"], r["variant"]): r for r in ES.code_cells(manifest, code)}


def _output(manifest, code, r):
    (out,) = [f for f in r["cell"]["files"] if f.endswith(tuple(manifest["sections"][code]["outputs"]))]
    return out


def _real(manifest, code):
    return [r for r in ES.code_cells(manifest, code) if r["cell"]["status"] == ES.REAL]


def test_section_cells_are_d1s(manifest):
    """1. The manifest is sound and holds exactly D-1's cells, each a real run with its origin (a PENDING cell: its
    MACE-written input, deck only, its note naming the queued job)."""
    assert ES.problems(manifest) == []
    known = {f["path"] for f in manifest["files"]}
    for code, want in (("qe", QE_CELLS), ("lammps", LAMMPS_CELLS)):
        cells = _cells(manifest, code)
        assert set(cells) == want, sorted(set(cells) ^ want)
        for (eid, kind, _), r in cells.items():
            c = r["cell"]
            if (code, eid, kind) in PENDING:
                assert c["status"] == ES.PENDING and c["decks"] and set(c["decks"]) <= known, (code, eid, kind)
                assert re.search(r"SLURM job \d+", c["note"]) and not c.get("files"), c
            else:
                assert c["status"] == ES.REAL, (code, eid, kind, c.get("note"))
                assert c["files"] and set(c["files"]) <= known
            assert c["origin"] == ("hand-written" if (code, eid, kind) in HAND_WRITTEN else "mace"), (code, eid, kind)
            assert ("input" in c) == (c["origin"] == "mace"), (code, eid, kind)


def test_each_dimensionality_has_every_section_kind_for_real(manifest):
    """2. The law per section: for 3D, 2D, 1D and 0D an entry with every kind of the section, each a real cell (or
    a PENDING one, whose job is queued)."""
    for code in ("qe", "lammps"):
        kinds = manifest["sections"][code]["calc_types"]
        real = {}
        for r in ES.code_cells(manifest, code):
            if r["cell"]["status"] == ES.REAL or (code, r["entry"], r["kind"]) in PENDING:
                real.setdefault((r["dimensionality"], r["entry"]), set()).add(r["kind"])
        for dim in ES.DIMENSIONALITIES:
            assert any(d == dim and set(kinds) <= got for (d, _), got in real.items()), (code, dim, real)


def test_qe_records_name_the_bundled_pseudopotentials(manifest, copy):
    """3. Each QE cell's record: the pseudopotential family, version and checksums, equal to the cell's own
    .pseudo.sha256 and to MACE's bundled table (the independent source)."""
    from mace.codes.qe import pseudo
    table = pseudo.bundled_manifest(PSEUDO_FAMILY)
    assert table["version"] == PSEUDO_VERSION
    by_file = {v["file"]: v["sha256"] for v in table["elements"].values()}
    for r in ES.code_cells(manifest, "qe"):
        rec = r["cell"]["record"]
        if r["cell"]["origin"] == "mace":                              # a hand-written input names its own files
            assert rec["pseudo_family"] == PSEUDO_FAMILY and rec["version"] == PSEUDO_VERSION, r["folder"]
        (sums,) = [f for f in r["cell"].get("files") or r["cell"]["decks"] if f.endswith(".pseudo.sha256")]
        listed = dict(line.split()[::-1] for line in (copy / sums).read_text().splitlines() if line.strip())
        assert rec["checksums"] == listed and listed and all(by_file[f] == h for f, h in listed.items()), r["folder"]
        if r["cell"]["status"] == ES.PENDING:
            continue                                                   # no output yet: no code version
        assert re.fullmatch(r"\d+\.\d+(\.\d+)?", rec["code_version"] or ""), rec
    for r in ES.code_cells(manifest, "lammps"):
        rec = r["cell"]["record"]
        assert rec["force_field"] == "UFF4MOF" and rec["version"] and rec["code_version"], r["folder"]


def _convert_env(tmp):
    import os
    e = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    e.update(MACE_SITE_CONFIG=str(tmp / "site.toml"), MACE_FOLDER_SETTINGS="none", XDG_DATA_HOME=str(tmp / "xdg-data"),
             XDG_CONFIG_HOME=str(tmp / "xdg-config"), XDG_CACHE_HOME=str(tmp / "xdg-cache"),
             MACE_QE_PSEUDO_ROOT=str(tmp / "pseudo"))
    return e


def _same_tokens(a, b, tol=1e-8):
    """The same input, token for token: every word equal, every number equal to 1e-8 (a LAMMPS data file prints 15
    significant digits, so a coordinate that is zero comes out as about 1e-10 of rounding noise, whose digits follow
    the machine's numerical libraries: mace/codes/lammps/write.py ``_fmt``), up to the version on a ``# MACE <x.y.z>
    LAMMPS`` line (a stored input keeps the version it was written with)."""
    a, b = (re.sub(r"^# MACE \S+ LAMMPS", "# MACE <version> LAMMPS", t, flags=re.M) for t in (a, b))
    ta, tb = a.split(), b.split()
    if len(ta) != len(tb) or a.count("\n") != b.count("\n"):
        return False
    for x, y in zip(ta, tb):
        if x == y:
            continue
        try:
            if abs(float(x) - float(y)) > tol:
                return False
        except ValueError:
            return False
    return True


@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_each_input_is_the_one_mace_convert_writes_today(manifest, copy, tmp_path, code):
    """4. Re-running `mace convert --code <code> --batch` on each MACE cell's structure with its recorded flags gives
    a byte-equal QE input, and a LAMMPS input equal token for token (numbers to 1e-8, _same_tokens); the hand-written
    cell is not MACE's: its origin says so."""
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    env = _convert_env(tmp_path)
    checked = 0
    for r in ES.code_cells(manifest, code):
        c = r["cell"]
        if c["origin"] != "mace":
            continue
        work = tmp_path / r["folder"].replace("/", "_")
        work.mkdir()
        (work / c["input"]["file"]).write_bytes((copy / c["input"]["source"]).read_bytes())
        p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "convert", "--code", code, "--batch",
                            c["input"]["file"], *c["input"]["args"]], cwd=str(work), env=env, capture_output=True,
                           text=True, stdin=subprocess.DEVNULL, timeout=300)
        assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
        inputs = [f for f in c.get("files") or c["decks"] if f.endswith(INPUT_SUFFIXES[code]) and "_final." not in f]
        assert inputs, r["folder"]
        for f in inputs:
            name = f.rsplit("/", 1)[1]
            if code == "lammps":
                assert _same_tokens((work / name).read_text(), (copy / f).read_text()), f
            else:
                assert (work / name).read_bytes() == (copy / f).read_bytes(), f
            checked += 1
    assert checked >= {"qe": 2 * 8, "lammps": 2 * 15}[code]


def test_each_magnetic_study_is_the_one_mace_convert_writes_today(manifest, copy, tmp_path):
    """4b. Re-running each magnetic-order study's recorded command (the manifest's ``command``, in a folder holding
    its ``inputs``) writes the study file and every ordering's magnetic CIF and input byte for byte (MAG-SPEC §8.3;
    tests/test_mag_i_suite.py checks the runs)."""
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    env = _convert_env(tmp_path)
    studies = ES.magnetic_studies(manifest)
    assert studies
    for s in studies:
        work = tmp_path / s["folder"].replace("/", "_")
        work.mkdir()
        for f in s["block"]["inputs"]:
            (work / f.rsplit("/", 1)[1]).write_bytes((copy / f).read_bytes())
        p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *s["block"]["command"]], cwd=str(work),
                           env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=300)
        assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
        base = s["folder"] + "/" + s["material"]
        want = [s["block"]["study"]] + [f for oid, c in s["block"]["orderings"].items()
                                        for f in c.get("files") or c.get("decks") or []
                                        if f.endswith(("/" + c["input"], ".mcif"))]
        for f in want:
            assert (work / s["material"] / f[len(base) + 1:]).read_bytes() == (copy / f).read_bytes(), f


def test_each_output_classifies_completed_and_md_holds_frames_at_298k(manifest, copy):
    """5. Each output classifies `completed` with its code's backend; each LAMMPS MD cell holds at least 2 frames
    and its thermo rows, from a Langevin thermostat at 298.15 K (B1)."""
    from mace import codes
    from mace.codes.lammps import read as LR
    for code in ("qe", "lammps"):
        for r in _real(manifest, code):
            out = copy / _output(manifest, code, r)
            backend = codes.for_output(out)
            assert backend.name == code and backend.classify(out)[0] == "completed", (r["folder"], backend.classify(out))
    for r in ES.code_cells(manifest, "lammps"):
        if r["kind"] != "MD":
            continue
        out = copy / _output(manifest, "lammps", r)
        (dump,) = [copy / f for f in r["cell"]["files"] if f.endswith(".lammpstrj") and "_final." not in f]
        assert len(LR.dump_timesteps(dump.read_text())) >= 2, dump
        lmp = next(copy / f for f in r["cell"]["files"] if f.endswith(".lmp"))
        assert re.search(r"^fix\s+\S+\s+all\s+langevin\s+298\.15\s+298\.15\s", lmp.read_text(), re.M), lmp
        temps = LR.column(LR.Run(out).run_block(), "temp")
        assert len(temps) >= 2 and all(t > 0 for t in temps[1:]), out


def test_cli_list_prints_the_section_tables_with_their_status(manifest):
    """6. `mace examples list` (through mace_cli) prints the QE and LAMMPS tables, each cell's status word."""
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "examples", "list"], capture_output=True,
                       text=True, cwd=str(REPO_ROOT), stdin=subprocess.DEVNULL, timeout=120)
    assert r.returncode == 0, r.stderr
    for code in ("qe", "lammps"):
        sec = manifest["sections"][code]
        head = f"{sec['title']} ({sec['folder']}/)"
        table = r.stdout.split(head + "\n\n", 1)[1].split("\n\n", 1)[0].splitlines()   # the table after the title
        width = len(table[0]) - len(table[0].lstrip())                    # the label column
        ids = table[1].split()                                             # one column per entry
        status = {(eid, ln[:width].strip()): word for ln in table[2:] for eid, word in zip(ids, ln[width:].split())}
        for (eid, kind, var) in _cells(manifest, code):
            want = "deck" if (code, eid, kind) in PENDING else "output"
            assert status[(eid, kind if var is None else f"{kind} {var}")] == want, (code, eid, kind, var)


def test_the_example_database_holds_one_row_per_section_cell(manifest, tmp_path, monkeypatch):
    """8. `mace examples hydrate`'s database (F11): one calculation per real QE and LAMMPS cell, its code set and its
    energy that of the code's own reader; the Database explorer (PG-DB's routes, in process) lists them."""
    import sqlite3
    from mace import codes
    c = ES.copy_suite(tmp_path / "c")
    for k, v in _convert_env(tmp_path).items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    got = ES.build_db(c)
    assert got["built"], got
    # the build writes again the files a run's store writes (a QE or LAMMPS run's .final.cif, .final.extxyz,
    # _traj.extxyz; ASE's float formatting may differ in the last digit); the cells ship them, so it adds no file in
    # the section folders and changes no other
    under = tuple(manifest["sections"][code]["folder"] + "/" for code in ("qe", "lammps"))
    for f in manifest["files"]:
        if f["path"].startswith(under) and not re.search(r"(\.final\.(cif|extxyz)|_traj\.extxyz)$", f["path"]):
            assert ES._sha256(c / f["path"]) == f["sha256"], f["path"]
    known = {f["path"] for f in manifest["files"]}
    assert not [p for p in c.rglob("*") if p.is_file() and p.relative_to(c).as_posix().startswith(under)
                and p.relative_to(c).as_posix() not in known]
    conn = sqlite3.connect(str(got["db"]))
    rows = conn.execute("SELECT calc_id, code, output_file, status, material_id FROM calculations "
                        "WHERE code IN ('qe', 'lammps')").fetchall()
    want = {_output(manifest, code, r): code for code in ("qe", "lammps") for r in ES.code_cells(manifest, code)
            if r["cell"]["status"] == ES.REAL}
    # and one per run of a magnetic-order study of these codes (MAG-SPEC §8.3)
    want.update({_output(manifest, r["code"], r): r["code"] for r in ES.magnetic_runs(manifest)
                 if r["code"] in ("qe", "lammps") and r["cell"]["status"] == ES.REAL})
    assert {o: code for _, code, o, _, _ in rows} == want
    assert all(st == "completed" for _, _, _, st, _ in rows)
    names = {"qe": "total_energy_corrected_ev", "lammps": "ff_total_energy_ev"}  # the reported (corrected) energy
    for cid, code, o, _, _ in rows:
        stored = dict(conn.execute("SELECT property_name, property_value FROM properties WHERE calc_id = ?", (cid,)))
        e = codes.get(code).facts(c / o).energy_ev
        assert e is not None and stored.get(names[code]) == pytest.approx(e, abs=1e-8), (o, stored.get(names[code]), e)
    # NiO: the magnetic CIF's antiferromagnetic order survives the run (no net moment, about 1.4 μB on each Ni)
    (nio,) = [cid for cid, _, o, _, _ in rows if o.startswith("qe/2-dense-3d/NiO/SP/")]
    mag = dict(conn.execute("SELECT property_name, property_value FROM properties WHERE calc_id = ?", (nio,)))
    assert abs(mag["qe_total_magnetization_mub"]) < 0.05 and mag["qe_absolute_magnetization_mub"] > 2.0, mag
    conn.close()
    # the explorer's Material page (GET api/db/x/material, the real server) lists each of them with its output
    sys.path.insert(0, str(REPO_ROOT / "tests" / "gui"))
    import guiharness as H
    import p4util as U
    from urllib.parse import quote
    proc, base, _ = H.start_server(tmp_path, tmp_path / "xdg-gui", MACE_GUI_NO_WARMUP="1")
    try:
        for mid in sorted({m for *_, m in rows}):
            st, _, doc = U.req(base, f"api/db/x/material?path=c/materials.db&id={quote(mid)}")
            assert st == 200, doc
            listed = {x["calc_id"]: x for x in doc["calculations"]}
            for cid, code, o, _, m in rows:
                if m == mid:
                    assert listed[cid]["output_rel"] == f"c/{o}" and listed[cid]["code"] == code, listed.get(cid)
    finally:
        proc.terminate()
        proc.wait(timeout=15)


# ------------------------------------------------------------------------------ CRY-PROP-a: COOP and PATO (test 18)

def test_the_bonding_population_cells_and_the_difference_density_files(manifest):
    """COOP is the ninth of 15 calculation types; diamond, hBN and polyacetylene hold a real COOP cell and EC an
    n/a cell with CRYSTAL's refusal and the manual's pages (Marcus, round 116 "6 a"); the four entries'
    CHARGE+POTENTIAL cells hold the PATO deck, output and density cube, named in the cell's note; the new outputs
    name no run folder."""
    assert ES.problems(manifest) == []
    assert len(manifest["calc_types"]) == 17 and manifest["calc_types"][8] == "COOP"   # XFAC, SPOLBP (CRY-PROP-b) next
    cells = {e["id"]: e["cells"] for a in manifest["archetypes"] for e in a["entries"]}
    recs = {f["path"]: f for f in manifest["files"]}
    assert sorted(i for i, c in cells.items() if "COOP" in c) == ["EC", "diamond", "hBN", "polyacetylene"]
    for d in PROPERTY_CELL_ENTRIES[:3]:
        stem = d.split("/")[1]
        cell = cells[stem]["COOP"]
        assert cell["status"] == "real", stem
        assert cell["files"] == [f"{d}/COOP/{stem}_coop.{x}" for x in ("d3", "f25", "out")]
    na = cells["EC"]["COOP"]
    assert na["status"] == "n/a"
    for text in ("p.321", "p.320", "DOSS CALCULATION REQUEST FOR MOLECULE - FORBIDDEN"):
        assert text in na["reason"], text
    for d in PROPERTY_CELL_ENTRIES:
        stem = d.split("/")[1]
        cell = cells[stem]["CHARGE+POTENTIAL"]
        assert cell["status"] == "real"
        for x in (".d3", ".out", "_DENS.CUBE"):
            assert f"{d}/CHARGE+POTENTIAL/{stem}_charge_pato{x}" in cell["files"], (stem, x)
        assert f"{stem}_charge_pato: the same grid for the superposition of atomic densities (PATO)" in cell["note"]
    outs = [p for p in recs if AFTER_SCHEMA_1.match(p) and p.endswith(".out")]
    assert len(outs) == 7 + 7 + 25                  # CRY-PROP-b: 3 XFAC and 4 POTM outputs; 5 SPOLBP cells of 5
    for p in outs:                  # the scratch line of `mace run` names the run folder: read <scratch>
        assert recs[p]["note"] == "the folders the run was made in read <scratch>", p
        data = (SUITE / (recs[p].get("stored") or p)).read_bytes()
        text = (lzma.decompress(data) if recs[p].get("stored") else data).decode()
        assert "scratch: removed <scratch>/" in text and "/mnt/" not in text, p


# ------------------------------------------------------------------------------ CRY-PROP-b: XFAC and POTM

def test_the_structure_factor_cells_and_the_potential_maps(manifest):
    """XFAC is the tenth of 16 calculation types; diamond, hBN and polyacetylene hold a real XFAC cell (the deck and
    the output, whose table the structure factors are) and EC an n/a cell with the manual's page (XFAC, p. 357) and
    the probe's F(000); the four CHARGE+POTENTIAL cells hold the POTM deck, output and fort.25, named in the note."""
    assert manifest["calc_types"][9] == "XFAC"
    cells = {e["id"]: e["cells"] for a in manifest["archetypes"] for e in a["entries"]}
    for d in PROPERTY_CELL_ENTRIES[:3]:
        stem = d.split("/")[1]
        cell = cells[stem]["XFAC"]
        assert cell["status"] == "real" and sorted(cell["files"]) == [f"{d}/XFAC/{stem}_xfac.d3", f"{d}/XFAC/{stem}_xfac.out"]
    assert cells["EC"]["XFAC"]["status"] == "n/a" and "p.357" in cells["EC"]["XFAC"]["reason"]
    for d in PROPERTY_CELL_ENTRIES:
        stem = d.split("/")[1]
        cell = cells[stem]["CHARGE+POTENTIAL"]
        for x in ("d3", "out", "f25"):
            assert f"{d}/CHARGE+POTENTIAL/{stem}_potential.{x}" in cell["files"], (stem, x)
        assert f"{stem}_potential: the electrostatic potential on a plane (POTM" in cell["note"]


def test_the_spontaneous_polarization_cells_and_the_knbo3_entry(manifest):
    """SPOLBP (CRY-PROP-b): a displacement pair on each full-coverage entry, real on 0D to 3D (CRYSTAL23 runs it on a
    molecule too), and the CRYSTAL23 manual's own ferroelectric, tetragonal KNbO3 (p. 362), as a fifth 3D material that
    holds this example only."""
    ents = {e["id"]: e for a in manifest["archetypes"] for e in a["entries"]}
    for eid in FULL_COVERAGE.values():
        cell = ents[eid]["cells"]["SPOLBP"]
        assert cell["status"] == "real", (eid, cell)
        names = {f.rsplit("/", 1)[1] for f in cell["files"]}
        assert {f"{eid}_ref.cif", f"{eid}_disp.cif", f"{eid}_ref_sp.d12", f"{eid}_disp_sp.d12",
                f"{eid}_disp_spolbp.d3", f"{eid}_disp_spolbp_ref.d3", f"{eid}_disp_spolbp_pol.d3",
                f"{eid}_disp_spolbp.out"} <= names, (eid, names)
        assert "displacement example, not a ferroelectric" in cell["note"]
    kn = ents["KNbO3"]
    dense = next(a for a in manifest["archetypes"] if a["folder"] == "2-dense-3d")
    assert kn in dense["entries"] and kn["dimensionality"] == 3 and set(kn["cells"]) == {"SPOLBP"}
    assert kn["cells"]["SPOLBP"]["status"] == "real" and "p. 362" in kn["cells"]["SPOLBP"]["note"]
    assert "0.358931" in kn["cells"]["SPOLBP"]["note"] and "comments" in kn["notes"]


# ---------------------------------------------------------------------------------------- the Builder recipes (PB-T1)

def test_the_golden_suite_walks_skip_only_the_recipe_sections(tmp_path):
    """Golden items 1, 8, 11 and 12 walk the suite but not a section of kind "recipes": the Builder recipes are
    tests/test_bld_recipes_e2e.py's cases. A recipe section added later is skipped by its kind, read from the
    manifest; an archetype and a section of any other kind are walked as before."""
    from corpus_golden import item_01, item_08, item_11, item_12
    from corpus_golden.run import Context
    assert ES.RECIPE_SECTION == "recipes"
    suite = tmp_path / "examples" / "suite"
    walked = ["1-porous/X/x.cif", "qe/2-dense-3d/X/OPT/y.cif", "lammps/c/z.cif"]
    skipped = ["builder/cell/one/a.cif", "later/fam/two/b.cif"]
    for rel in walked + skipped:
        (suite / rel).parent.mkdir(parents=True, exist_ok=True)
        (suite / rel).write_text("data_x\n", encoding="utf-8")
    (suite / "MANIFEST.json").write_text(json.dumps({"schema": 2, "archetypes": [{"id": "porous", "folder": "1-porous"}],
        "sections": {"qe": {"kind": "code", "folder": "qe"}, "lammps": {"kind": "code", "folder": "lammps"},
                     "builder": {"kind": "recipes", "folder": "builder"},
                     "later": {"kind": "recipes", "folder": "later"}}}), encoding="utf-8")
    assert item_01._suite_cifs(tmp_path) == sorted(walked)
    assert item_08._suite_names(tmp_path) == sorted(r.rsplit("/", 1)[1] for r in walked)
    assert sorted(rel for rel, kind, _ in item_11._suite_items(tmp_path) if kind == "cif") == \
        sorted("suite/" + r for r in walked)
    cifs = [c.params["src"] for c in item_12.cases(Context(repo=tmp_path, corpus=None)) if c.params.get("kind") == "cif"]
    assert sorted(cifs) == sorted(f"examples/suite/{r}" for r in walked)
