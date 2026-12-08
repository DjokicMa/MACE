"""QE hybrids and the functional axis (PQ-B2 §1.1-§1.4, §2; QE.md Q8, QC1-QC4, QC8, QC9; PQ_H0_REPORT.md §6-§8).

Every write that needs a user folder sets ``qe.pseudo_family = "user"`` (a value of ``PSEUDO_FAMILIES``) and
points the W15 seam ``write._user_pseudo_folder`` at synthetic UPF text in ``tmp_path`` (as
``tests/test_codes_qe_write.py`` does), so the folder stays the user's after PQ-D derives a bundled family for an
unset family. Every expected number names its source (VERIFY_RULES V2).
"""
import json
import re
from pathlib import Path

import pytest

from mace import codes
from mace.codes import base
from mace.codes.qe import capabilities as caps
from mace.codes.qe import dft_names, read
from mace.codes.qe import schema as qs
from mace.codes.qe import write
from mace.core.calculation import intent_of
from mace.core.refusal import Refusal, RefusedError
from mace.core.selection import OfferContext
from mace.methods import dft

import qe_cells as cells
import test_codes_qe_write as tw

DATA = Path(__file__).resolve().parent / "data" / "qe"
ENTRY = codes.entry("qe")  # the registry's own entry, every field (REV-W20b 10)
DFT_SOURCE = Path(dft.__file__)
Z = {"B": 3, "C": 4, "N": 5, "Si": 4}      # test data: PseudoDojo NC SR v0.4.1's valences (as test_codes_qe_write)


@pytest.fixture(scope="module", autouse=True)
def qe_code():
    added = False
    try:
        codes.entry("qe")
    except codes.UnknownCode:
        codes.register(ENTRY)
        added = True
    yield
    if added:
        codes._unregister("qe")


def upfs(folder: Path, functional="PBE", pseudo_type="NC", only=None) -> Path:
    """Synthetic UPF headers named as the PseudoDojo files (no UPF is committed)."""
    folder.mkdir(parents=True, exist_ok=True)
    for el, z in Z.items():
        ptype = pseudo_type if only is None or el in only else "NC"
        (folder / ("%s_std.upf" % el)).write_text(
            '<UPF version="2.0.1">\n<PP_HEADER\n   element="%s"\n   pseudo_type="%s"\n   functional="%s"\n'
            '   z_valence="%8.2f"\n/>\n</UPF>\n' % (el, ptype, functional, z), encoding="utf-8", newline="\n")
    return folder


@pytest.fixture
def user_folder(tmp_path, monkeypatch):
    """A user pseudopotential folder (PBE headers); ``set(folder)`` points the seam at another one."""
    state = {"folder": upfs(tmp_path / "pbe")}
    monkeypatch.setattr(write, "_user_pseudo_folder", lambda calc: state["folder"])

    def set_(folder):
        state["folder"] = folder
    return set_


def calc(kind, values, name, *, rung="hybrid", dispersion="D3BJ", checked=True):
    values = {"qe.pseudo_family": "user", **values}
    return tw.make_calc(kind, values, name=name, rung=rung, dispersion=dispersion, checked=checked)


def written(kind, structure, values, folder, name, **kw):
    pytest.importorskip("ase")
    folder.mkdir(parents=True, exist_ok=True)
    paths = write.write_input(codes.get("qe"), calc(kind, values, name, **kw), folder, structure=structure,
                              parent=None, job_name="job")
    run = json.loads(paths[1].read_text())["run"]
    return tw.pwi_keys(paths[0].read_text()), run


def refused(kind, structure, values, folder, name, **kw):
    folder.mkdir(parents=True, exist_ok=True)
    with pytest.raises(RefusedError) as exc:
        write.write_input(codes.get("qe"), calc(kind, values, name, checked=False, **kw), folder,
                          structure=structure, parent=None, job_name="job")
    assert not list(folder.iterdir())                                       # before any file (CODES §4 B3)
    return [r.reason for r in exc.value.refusals]


# --- 1. the functional map ---------------------------------------------------------------------------------------
#: V2: PQ_H0_REPORT.md §8's table (:257-267) and §6-§7 (HSE06: F06a_diamond_hse06_k4.pwi:16 input_dft = 'HSE');
#: PBE, PBESOL: XClib/qe_dft_list.f90@qe-7.4.1 :96, :116 (dft.py's comment)
PQ_H0_SPELLINGS = {
    "PBE": "PBE", "PBESOL": "PBESOL", "HSE06": "HSE", "PBE0": "PBE0", "B3LYP": "B3LYP",
    "HSEsol": "XC-000I-000I-430L-000I-000I-000I", "PBESOL0": "XC-000I-000I-274L-000I-000I-000I",
    "BLYP": "BLYP", "PWGGA": "PW91", "SCAN": "SCAN", "r2SCAN": "R2SCAN", "SCAN0": "SCAN0",
}


#: V2: PQ-B2c's dev-node probes, one Si SCF each that passed (~/scratch/mace-claude-scratch/pq-b2c/session.log:135,
#: :139, :142, :150-154: the "Exchange-correlation=" line of each job.pwo and its `!` energy); promoted by FIX-W17
PQ_B2C_SPELLINGS = {
    "SOGGA": "SOGGA", "WCGGA": "XC-000I-000I-118L-134L-000I-000I", "SVWN": "XC-001L-007L-000I-000I-000I-000I",
    "vdW-DF": "VDW-DF", "vdW-DF2": "VDW-DF2", "vdW-DF-cx": "VDW-DF-CX", "optB88-vdW": "VDW-DF-OBK8",
    "rVV10": "RVV10",
}
#: the QE-only names (no CRYSTAL keyword; the nonlocal vdW-DF family, PQ-B2c §1.3)
QE_ONLY = ("vdW-DF", "vdW-DF2", "vdW-DF-cx", "optB88-vdW", "rVV10")


def test_functional_map_holds_the_probed_rows():
    # every row is a probed one: PQ-H0's table or PQ-B2c's passing probes, each citing its probe line in dft.py
    assert dft.QE_INPUT_DFT == {**PQ_H0_SPELLINGS, **PQ_B2C_SPELLINGS}
    assert "TPSS" not in dft.QE_INPUT_DFT and "M06L" not in dft.QE_INPUT_DFT     # never run in pw.x (PQ-B2 §1.1)
    lines = DFT_SOURCE.read_text(encoding="utf-8").splitlines()
    crystal = {d.name for d in dft.descriptors()}
    for name, spelling in dft.QE_INPUT_DFT.items():
        d = dft.descriptor(name)
        assert d is not None and d.name == name and d.method_class == "dft", name
        if name in QE_ONLY:                                  # QE_ONLY's descriptor, never a CRYSTAL listing
            assert d.source == dft.QE_ONLY_SOURCE and d.rung == "GGA" and name not in crystal, name
            assert dft.descriptor(name + "-D3") is None, name
        else:                                                # a FUNCTIONAL_CATEGORIES name
            assert d.source == dft.SOURCE and name in crystal, name
        assert dft_names.check_input_dft(spelling) is None, (name, spelling)    # never a short name pw.x mangles
        if name in ("PBE", "PBESOL"):
            continue
        line = next(x for x in lines if x.strip().startswith('"%s": ' % name))
        probe = r"PQ_H0_REPORT\.md:\d+" if name in PQ_H0_SPELLINGS else r"session\.log:\d+"
        assert re.search(r"#.*" + probe, line), (name, line)                       # the probe line, next to the key
    assert dft_names.check_input_dft("HSESOL") and dft_names.check_input_dft("PBESOL0")         # R31, never written
    assert set(caps.LIBXC_FUNCTIONALS) & set(dft.QE_INPUT_DFT) == {"SCAN", "SCAN0", "r2SCAN", "HSEsol", "PBESOL0",
                                                                   "WCGGA", "SVWN"}       # every XC-… id is libxc
    assert {n for n, s in dft.QE_INPUT_DFT.items() if s.startswith("XC-")} <= set(caps.LIBXC_FUNCTIONALS)


def test_libxc_names_need_a_libxc_build(monkeypatch):
    """QC3: on a site without libxc a libxc name is NEEDS_BUILD (OfferContext.site_features) with QE's generated
    version table; its built-in (pending) rows, the fallback, give no build verdict; a native name passes."""
    structure = cells.silicon_primitive()
    without = OfferContext(site_features={"qe": frozenset()})
    assert caps.versions().pending is False
    pending = intent_of(calc("SP", {}, "HSEsol", dispersion=None))
    monkeypatch.setattr(caps, "versions", caps.builtin_versions)
    monkeypatch.setattr(codes.get("qe"), "_capabilities", None)
    assert not isinstance(base.offer("qe", "SP", structure, pending, ctx=without), Refusal)
    monkeypatch.undo()
    monkeypatch.setattr(codes.get("qe"), "_capabilities", None)
    for name in ("HSEsol", "SCAN", "r2SCAN", "SCAN0", "PBESOL0", "WCGGA", "SVWN"):
        intent = intent_of(calc("SP", {}, name, dispersion=None))
        got = base.offer("qe", "SP", structure, intent, ctx=without)
        assert isinstance(got, Refusal) and got.reason == caps.needs_libxc(name), (name, got)
        for ctx in (OfferContext(site_features={"qe": frozenset({"libxc"})}), None):    # None: the reference build
            assert not isinstance(base.offer("qe", "SP", structure, intent, ctx=ctx), Refusal), name
    for name in ("PBE0", "HSE06", "B3LYP", "BLYP", "PWGGA", "SOGGA", "vdW-DF", "rVV10"):      # native (QC3)
        intent = intent_of(calc("SP", {}, name, dispersion=None))
        assert not isinstance(base.offer("qe", "SP", structure, intent, ctx=without), Refusal), name


# --- 2. method.functional ----------------------------------------------------------------------------------------

def test_method_functional_offers_the_default_by_rung():
    fn = next(s for s in qs.SPECS if s.key == "method.functional")
    assert fn.default == qs.FUNCTIONAL_DEFAULT == "HSE06" and "HSE06" in fn.choices        # FIX-W15 nit 5 closed
    assert fn.choices == tuple(dft.QE_INPUT_DFT)
    for name, label in zip(fn.choices, fn.choice_labels):
        assert qs.RUNGS[name] == dft.descriptor(name).rung, name                   # mace.methods' rung
        assert label == name + (qs.NONLOCAL_VDW_SUFFIX if name in qs.caps.NONLOCAL_VDW else "")  # UX-2 §1
        group = next(g for g, members in fn.choice_groups if name in members)
        assert group == {"LDA": "LDA/LSD Functionals", "GGA": "GGA Functionals", "meta-GGA": "meta-GGA Functionals",
                         "hybrid": "Hybrid Functionals (including range-separated)"}[
                             "meta-GGA" if name == "SCAN0" else qs.RUNGS[name]], name     # SCAN0: CRYSTAL's group
    assert "PBE and PBEsol in this release" not in fn.help and "hybrid" in fn.help and "LDA" in fn.help
    assert set(qs.RUNGS) == set(fn.choices)
    # CRYSTAL never offers a QE-only name (its record lists FUNCTIONAL_CATEGORIES only)
    crystal = codes.get("crystal").capabilities
    for name in QE_ONLY:
        assert name not in crystal.functionals and name in codes.get("qe").capabilities.functionals, name


def test_new_functionals_write_their_input_dft_and_limits(user_folder, tmp_path, monkeypatch):
    si = cells.silicon_primitive()
    for name, spelling in PQ_B2C_SPELLINGS.items():
        k, run = written("SP", si, {"qe.ecutwfc": 36.0, "kmesh.grid": (2, 2, 2)}, tmp_path / name, name,
                         rung=qs.RUNGS[name], dispersion=None)
        assert k["input_dft"] == "'%s'" % spelling and "vdw_corr" not in k, name
        # D3 with each of them stops pw.x "functional name unknown" (session.log:136-137, :140-141, :143-144) or,
        # for the nonlocal family, is MACE's policy (the kernel is the dispersion): refused at offer() before a file
        want = (caps.NONLOCAL if name in QE_ONLY else caps.LIMITED).format(name=name)
        assert refused("SP", si, {"qe.ecutwfc": 36.0}, tmp_path / (name + "_d3"), name, rung=qs.RUNGS[name]) == [
            want], name
        assert not base.lint_reason(want)
    for name in QE_ONLY:                      # no other dispersion either: D2, TS, MBD all refused with NONLOCAL
        for d in ("D2", "TS", "MBD", "D3ZERO-3B"):
            assert caps.dispersion_limits()[(d, name)] == caps.NONLOCAL.format(name=name), (d, name)
        assert ("D2", name) not in caps.override_limits()
        keys, notes, _ = write._method_keys(name, "D3BJ", "PBE", None)          # a handed-on D3 (PX-A): dropped
        assert "vdw_corr" not in keys and notes == [caps.N_NONLOCAL.format(name=name, dispersion="D3BJ")]
    # SVWN on a bundled family (always PBE or PBEsol): the LDA note and the recorded mismatch
    site = tmp_path / "empty_site.toml"
    site.write_text("", encoding="utf-8")
    monkeypatch.setenv("MACE_SITE_CONFIG", str(site))
    k, run = written("SP", si, {"qe.ecutwfc": 36.0, "kmesh.grid": (2, 2, 2),
                                "qe.pseudo_family": "pseudodojo-nc-sr-pbe-0.4"}, tmp_path / "svwn_b", "SVWN",
                     rung="LDA", dispersion=None)
    label = run["pseudo"]["label"]
    assert write.NOTE_LDA_TABLE.format(name="SVWN", label=label) in run["qe"]["notes"]
    assert json.loads(run["flags_json"])["pseudo_mismatch"] == "SVWN on PBE"
    assert not base.lint_reason(write.NOTE_LDA_TABLE.format(name="SVWN", label=label))
    # through a user folder (LDA files are the user's): no LDA note
    _, run = written("SP", si, {"qe.ecutwfc": 36.0, "kmesh.grid": (2, 2, 2)}, tmp_path / "svwn_u", "SVWN",
                     rung="LDA", dispersion=None)
    assert not [n for n in run["qe"]["notes"] if "LDA" in n]


# --- 3.-6. writing hybrids -------------------------------------------------------------------------------------------

def test_hse06_sp_writes_input_dft_and_d3_and_no_exx_key(user_folder, tmp_path):
    k, run = written("SP", cells.diamond_primitive(), {"qe.ecutwfc": 82.0, "kmesh.grid": (4, 4, 4)},
                     tmp_path / "a", "HSE06")
    # V2: F06a_diamond_hse06_k4.pwi:16-19 (input_dft = 'HSE', vdw_corr = 'dft-d3', dftd3_version = 4)
    assert (k["input_dft"], k["vdw_corr"], k["dftd3_version"]) == ("'HSE'", "'dft-d3'", "4")
    assert not {"nqx1", "nqx2", "nqx3", "screening_parameter", "exx_fraction", "exxdiv_treatment",
                "x_gamma_extrapolation", "ecutfock", "ecutvcut", "exx_maxstep"} & set(k)        # W1 only (Q8)
    assert write.NOTE_OMEGA in run["qe"]["notes"]
    assert write.NOTE_OMEGA == "ω = 0.106 bohr⁻¹ (Quantum ESPRESSO's default; CRYSTAL's HSE06 uses 0.11)"       # QC8
    # QE's 0.106 bohr⁻¹: INPUT_PW.def@qe-7.4.1 screening_parameter "default {0.106}"; qe_dft_list.f90:186-196
    assert run["options"]["qe.screening_parameter"] == {"value": 0.106, "origin": "policy", "note": write.NOTE_OMEGA}
    assert json.loads(run["flags_json"]) == {}                                # HSE06 on PBE: no mismatch (Q8)
    # a user ω is written by W1, with no QE-default note
    k2, run2 = written("SP", cells.diamond_primitive(), {"qe.ecutwfc": 82.0, "kmesh.grid": (4, 4, 4),
                                                         "qe.screening_parameter": 0.11}, tmp_path / "b", "HSE06")
    assert k2["screening_parameter"] == "0.11" and write.NOTE_OMEGA not in run2["qe"]["notes"]
    assert run2["options"]["qe.screening_parameter"]["origin"] == "user"


def test_hsesol_libxc_and_its_d3_limit(user_folder, tmp_path):
    si = cells.silicon_primitive()
    user_folder(upfs(tmp_path / "pbesol", functional="PBESOL"))
    k, run = written("SP", si, {"qe.ecutwfc": 36.0, "kmesh.grid": (2, 2, 2)}, tmp_path / "a", "HSEsol",
                     dispersion=None)
    # V2: F16b_hsesol_libxc.pwi:16 input_dft = 'XC-000I-000I-430L-000I-000I-000I', no vdw_corr (F16b-i ran)
    assert k["input_dft"] == "'XC-000I-000I-430L-000I-000I-000I'" and "vdw_corr" not in k
    assert "pseudo_mismatch" not in json.loads(run["flags_json"])               # HSEsol on PBEsol (Q8's table)
    # ω: pw.x takes libxc's 0.11 bohr⁻¹ for id 430 (pq-b2c/session.log:159-161: <screening_parameter>1.1e-1, `!!`
    # equal to an explicit 0.11 run), CRYSTAL's HSEsol ω (CRYSTAL23 manual p. 137 table: 0.11 a0⁻¹); nothing written
    note = "ω = 0.11 bohr⁻¹ (libxc's default for HSEsol, as CRYSTAL's HSEsol)"
    assert write.NOTE_OMEGA_LIBXC.format(name="HSEsol") == note and note in run["qe"]["notes"]
    assert run["options"]["qe.screening_parameter"] == {"value": 0.11, "origin": "policy", "note": note}
    assert "screening_parameter" not in k and write.NOTE_OMEGA not in run["qe"]["notes"]
    k2, run2 = written("SP", si, {"qe.ecutwfc": 36.0, "kmesh.grid": (2, 2, 2), "qe.screening_parameter": 0.106},
                       tmp_path / "w", "HSEsol", dispersion=None)
    assert k2["screening_parameter"] == "0.106" and note not in run2["qe"]["notes"]
    user_folder(upfs(tmp_path / "pbe", functional="PBE"))
    k, run = written("SP", si, {"qe.ecutwfc": 36.0, "kmesh.grid": (2, 2, 2)}, tmp_path / "b", "HSEsol",
                     dispersion=None)
    assert json.loads(run["flags_json"])["pseudo_mismatch"] == "HSEsol on PBE"
    assert "pseudopotential mismatch: HSEsol on PBE" in run["qe"]["notes"]
    # QE has no D3 parameters for HSEsol (QC2; F16b-ii/iii "functional name unknown"): a direct HSEsol + D3 is
    # refused at offer() before any file; the drop with N3 (ruling 5) is PX-A's handoff step, and the writer's own
    # branch drops it with N3 when a limited pair reaches it
    assert refused("SP", si, {"qe.ecutwfc": 36.0}, tmp_path / "c", "HSEsol") == ["QE has no D3 parameters for HSEsol"]
    keys, notes, mismatch = write._method_keys("HSEsol", "D3BJ", "PBESOL", None)
    assert keys == {"input_dft": "XC-000I-000I-430L-000I-000I-000I"} and mismatch is None
    assert notes == [caps.N3.format(name="HSEsol")] == ["QE has no D3 parameters for HSEsol: the D3 correction is "
                                                        "dropped"]
    # SCAN keeps D3(BJ) (QC2: "SCAN, R2SCAN | offered | limited"); zero damping is limited for it
    assert write._method_keys("SCAN", "D3BJ", "PBE", None)[0]["dftd3_version"] == 4
    assert write._method_keys("SCAN", "D3ZERO", "PBE", None)[1] == [caps.N3.format(name="SCAN")]


def test_hybrid_opt_relaxes_the_atoms_only(user_folder, tmp_path):
    d = cells.diamond_primitive()
    for name in ("PBE0", "B3LYP", "HSE06"):
        k, run = written("OPT", d, {"qe.ecutwfc": 90.0}, tmp_path / name, name)
        assert k["calculation"] == "'relax'", name                             # R21 default (QE.md E27, F7)
        assert run["options"]["opt.cell_relax"] == {"value": False, "origin": "policy",
                                                    "note": write.NOTE_HYBRID_ATOMS_ONLY}
        assert write.NOTE_HYBRID_ATOMS_ONLY in run["qe"]["notes"]
        assert refused("OPT", d, {"qe.ecutwfc": 90.0, "opt.cell_relax": True}, tmp_path / (name + "x"),
                       name) == [caps.R21]
    assert caps.R21 == "Quantum ESPRESSO does not run cell relaxation with hybrid functionals (it runs: atoms only)"
    # a meta-GGA is not a hybrid: its closed-shell default OPT relaxes the cell (the spin-polarized one: test below)
    k, _ = written("OPT", d, {"qe.ecutwfc": 90.0, "spin.polarized": False}, tmp_path / "scan", "SCAN",
                   rung="meta-GGA")
    assert k["calculation"] == "'vc-relax'" and k["tstress"] == ".true."
    # QC4: hybrid stress forbids pools (setup.f90:728-729, F07b "stress for hybrid functionals not available with
    # pools"); 8 irreducible k (F06a's k 4 4 4, PQ_H0_REPORT.md §7), nspin 2, 32 ranks
    assert write.choose_pools(8, 2, 32, hybrid=True, stress=True) == 1


#: REV-W17 finding 2: pw.x stops in the stress of every meta functional with nspin 2 (stres_gradcorr.f90:54-55
#: @qe-7.4.1, "Meta-GGA stress does not work with spin polarization"; si_scan_sp replay pq-b2c/session.log:163, and
#: with tstress = .false. the same `!` energy and JOB DONE, :164). SCAN0 is rung hybrid, so the set is not a rung
META_RUNGS = {"SCAN": "meta-GGA", "r2SCAN": "meta-GGA", "SCAN0": "hybrid"}


def test_spin_polarized_meta_gga_writes_no_stress(user_folder, tmp_path):
    assert caps.META_GGA == ("SCAN", "r2SCAN", "SCAN0")
    assert {n: qs.RUNGS[n] for n in caps.META_GGA} == META_RUNGS
    si = cells.silicon_primitive()
    for name, rung in META_RUNGS.items():
        k, run = written("SP", si, {"qe.ecutwfc": 36.0, "kmesh.grid": (2, 2, 2)}, tmp_path / name, name,
                         rung=rung, dispersion=None)
        assert (k["nspin"], k["tstress"], k["tprnfor"]) == ("2", ".false.", ".true."), name   # spin stays default
        assert caps.N_META_NO_STRESS in run["qe"]["notes"], name
        k, run = written("SP", si, {"qe.ecutwfc": 36.0, "kmesh.grid": (2, 2, 2), "spin.polarized": False},
                         tmp_path / (name + "_cs"), name, rung=rung, dispersion=None)
        assert (k["nspin"], k["tstress"]) == ("1", ".true."), name                   # closed shell: stress kept
        assert caps.N_META_NO_STRESS not in run["qe"]["notes"], name
    k, _ = written("SP", si, {"qe.ecutwfc": 36.0, "kmesh.grid": (2, 2, 2)}, tmp_path / "pbe", "PBE", rung="GGA",
                   dispersion=None)
    assert (k["nspin"], k["tstress"]) == ("2", ".true.")                           # a GGA keeps its stress


def test_spin_polarized_meta_gga_opt_relaxes_the_atoms_only(user_folder, tmp_path):
    d = cells.diamond_primitive()
    for name, rung in (("SCAN", "meta-GGA"), ("r2SCAN", "meta-GGA")):
        k, run = written("OPT", d, {"qe.ecutwfc": 90.0}, tmp_path / name, name, rung=rung)
        assert (k["calculation"], k["tstress"], k["nspin"]) == ("'relax'", ".false.", "2"), name
        assert run["options"]["opt.cell_relax"] == {"value": False, "origin": "policy",
                                                    "note": caps.N_META_ATOMS_ONLY}
        assert refused("OPT", d, {"qe.ecutwfc": 90.0, "opt.cell_relax": True}, tmp_path / (name + "x"), name,
                       rung=rung) == [caps.R45.format(name=name)]
        assert not base.lint_reason(caps.R45.format(name=name))
    # SCAN0 is a hybrid: R21's atoms-only default and refusal, once (never R45 on top), and no stress
    k, _ = written("OPT", d, {"qe.ecutwfc": 90.0}, tmp_path / "scan0", "SCAN0", dispersion=None)
    assert (k["calculation"], k["tstress"]) == ("'relax'", ".false.")
    assert refused("OPT", d, {"qe.ecutwfc": 90.0, "opt.cell_relax": True}, tmp_path / "scan0x", "SCAN0",
                   dispersion=None) == [caps.R21]
    for note in (caps.N_META_NO_STRESS, caps.N_META_ATOMS_ONLY):
        assert not base.lint_reason(note)


def test_user_exx_keys_and_their_checks(user_folder, tmp_path):
    d = cells.diamond_primitive()
    base_values = {"qe.ecutwfc": 82.0, "kmesh.grid": (4, 4, 4)}
    k, run = written("SP", d, {**base_values, "qe.nqx": (2, 2, 2), "qe.exx_fraction": 0.3, "qe.exx_maxstep": 50},
                     tmp_path / "a", "PBE0")
    assert (k["nqx1"], k["nqx2"], k["nqx3"], k["exx_fraction"], k["exx_maxstep"]) == ("2", "2", "2", "0.3", "50")
    assert run["options"]["qe.nqx"] == {"value": [2, 2, 2], "origin": "user", "note": ""}
    # R25: a vcut treatment needs x_gamma_extrapolation off (exx_base.f90:508-520@qe-7.4.1, QC9)
    assert refused("SP", d, {**base_values, "qe.exxdiv_treatment": "vcut_ws", "qe.x_gamma_extrapolation": True},
                   tmp_path / "b", "PBE0") == [caps.R25]
    k, _ = written("SP", d, {**base_values, "qe.exxdiv_treatment": "vcut_ws", "qe.x_gamma_extrapolation": False},
                   tmp_path / "c", "PBE0")
    assert (k["exxdiv_treatment"], k["x_gamma_extrapolation"]) == ("'vcut_ws'", ".false.")
    # QC9: ecutwfc < ecutfock <= ecutrho (82 < f <= 328 Ry, ecutrho = 4 × 82); a reduced ecutfock with SP is written
    k, _ = written("SP", d, {**base_values, "qe.ecutfock": 200.0}, tmp_path / "d", "PBE0")
    assert k["ecutfock"] == "200"
    assert refused("SP", d, {**base_values, "qe.ecutfock": 400.0}, tmp_path / "e", "PBE0") == [
        caps.ECUTFOCK_RANGE.format(lo=82.0, hi=328.0)]


def test_reduced_ecutfock_with_ultrasoft_or_paw_is_refused(user_folder, tmp_path):
    """QE_PARITY.md E9 (:678) and INPUT_PW.def@qe-7.4.1:871-883 ecutfock: "Not implemented ... for US-PP and PAW
    pseudopotentials" (quoted at QE_PARITY.md:541)."""
    d = cells.diamond_primitive()
    values = {"qe.ecutwfc": 82.0, "kmesh.grid": (4, 4, 4)}
    for ptype in ("US", "PAW"):
        user_folder(upfs(tmp_path / ptype, pseudo_type=ptype, only=("C",)))
        assert refused("SP", d, {**values, "qe.ecutfock": 200.0}, tmp_path / ("r" + ptype), "HSE06") == [
            write.ECUTFOCK_US_PAW]
        k, _ = written("SP", d, values, tmp_path / ("w" + ptype), "HSE06")      # ecutfock unset: = ecutrho
        assert "ecutfock" not in k
    assert not base.lint_reason(write.ECUTFOCK_US_PAW)
    user_folder(upfs(tmp_path / "nc"))
    k, _ = written("SP", d, {**values, "qe.ecutfock": 200.0}, tmp_path / "nc_w", "HSE06")
    assert k["ecutfock"] == "200"


# --- 7. the EXX loop facts ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("fixture, dexx, converged_line", [
    # F06a_diamond_hse06_k4.pwo:315 0.00019168, :358 0.00000095, :475 5.1E-09 Ry; :479 "EXX self-consistency reached"
    ("F06a_diamond_hse06_k4", [0.00019168, 0.00000095, 5.1e-09], 479),
    # F09_hbn_hse06_2d.pwo:316 0.00021884, :359 0.00000277, :462 0.00000006 Ry; :466
    ("F09_hbn_hse06_2d", [0.00021884, 0.00000277, 0.00000006], 466),
])
def test_exx_loop_facts(fixture, dexx, converged_line):
    out = DATA / fixture / ("%s.pwo" % fixture)
    lines = out.read_text().splitlines()
    assert lines[converged_line - 1].strip() == "EXX self-consistency reached"
    exx = read.facts(out).raw["exx"]                                     # RunFacts.raw is frozen: dexx a tuple
    assert dict(exx) == {"outer_iterations": len(dexx), "dexx": tuple(dexx), "est_exchange_err": dexx[-1],
                         "converged": True}


def test_exx_loop_facts_none_for_a_non_hybrid():
    assert read.facts(DATA / "F03_diamond_pbe_scf" / "F03_diamond_pbe_scf.pwo").raw["exx"] is None
    assert read.exx_loop("") == {"outer_iterations": 0, "dexx": [], "est_exchange_err": None, "converged": False}


# --- 8. the hybrid goldens against the PQ-H0 inputs (QB-3, V2) -----------------------------------------------------
#: PQ-H0 inputs outside the fixture folders (the probe's raw folder; sha256 of each .pwi): F15 (SCAN) 5d9cc128…,
#: F16_pbe0 4abd36a4…; their output echoes in-repo for F15: F15_si_scan.pwo:61-63 (36 Ry, 144 Ry, 1.0E-07), :28 SCAN
RAW = {
    "F15_scan": {"ecutwfc": "36", "ecutrho": "144", "input_dft": "'SCAN'", "conv_thr": "1e-07",
                 "electron_maxstep": "1600", "K_POINTS": ["2 2 2 0 0 0"]},
    "F16_pbe0": {"ecutwfc": "36", "ecutrho": "144", "input_dft": "'PBE0'", "nqx1": "1", "nqx2": "1", "nqx3": "1",
                 "vdw_corr": "'dft-d3'", "dftd3_version": "4", "dftd3_threebody": ".false.", "conv_thr": "1e-07",
                 "electron_maxstep": "2", "K_POINTS": ["2 2 2 0 0 0"]},
}
PAIRS = {"diamond_hse06_sp": "F06a_diamond_hse06_k4", "diamond_hse06_relax": "F07_diamond_hse06_vcrelax",
         "hbn_hse06_sp": "F09_hbn_hse06_2d", "si_hsesol_sp": "F16b_hsesol_libxc", "si_scan_sp": "F15_scan",
         "si_pbe0_sp": "F16_pbe0"}
COMPARED = ("calculation", "ecutwfc", "ecutrho", "input_dft", "nqx1", "nqx2", "nqx3", "vdw_corr", "dftd3_version",
            "dftd3_threebody", "nspin", "starting_magnetization(1)", "occupations", "smearing", "degauss",
            "assume_isolated", "conv_thr", "electron_maxstep", "nstep", "K_POINTS", "CELL_PARAMETERS")
_SPIN = ("nspin", "starting_magnetization(1)", "occupations", "smearing", "degauss")
#: every difference from the PQ-H0 input, with its decision
DECISIONS = {
    **{("diamond_hse06_relax", k): v for k, v in {
        "calculation": "atoms only: R21's default (QE.md E27); F7 ran vc-relax to measure the hybrid stress",
        "nstep": "MACE's 400 (QE.md D27); F7's check ran nstep = 2",
        "CELL_PARAMETERS": "the golden starts from F04's displaced cell (Imma) so the atoms move; F7 used a = 3.60 Å",
    }.items()},
    **{("si_hsesol_sp", k): v for k, v in {
        "nqx1": "MACE leaves nqx at pw.x's default, the k mesh (ruling 6); F16b set 1 1 1 to save time",
        "nqx2": "as nqx1", "nqx3": "as nqx1",
        **{s: "spin-polarized is MACE's default (QE.md D6); F16b ran nspin = 1 by script" for s in _SPIN},
    }.items()},
    **{("si_scan_sp", k): v for k, v in {
        "vdw_corr": "goldens default to D3BJ (QE.md D15; QC2: SCAN has BJ parameters); F15 ran plain SCAN",
        "dftd3_version": "as vdw_corr", "dftd3_threebody": "as vdw_corr",
        **{s: "spin-polarized is MACE's default (QE.md D6); F15 ran nspin = 1 by script" for s in _SPIN},
    }.items()},
    **{("si_pbe0_sp", k): v for k, v in {
        "nqx1": "MACE leaves nqx at pw.x's default (ruling 6); F16 PBE0 set 1 1 1", "nqx2": "as nqx1",
        "nqx3": "as nqx1", "electron_maxstep": "MACE's 300 (scf.max_cycles); F16 PBE0's D3 check ran 2 steps",
        **{s: "spin-polarized is MACE's default (QE.md D6); F16 PBE0 ran nspin = 1 by script" for s in _SPIN},
    }.items()},
    # QE's maximum SCF cycles 300 (UX-2 §2; MARCUS_RULINGS round 52 Q3 (b)); PQ-H0 ran MACE's former 1600 (16 x 100)
    **{(c, "electron_maxstep"): "MACE's 300 for QE (round 52 Q3); PQ-H0 ran the former 1600"
       for c in ("diamond_hse06_sp", "diamond_hse06_relax", "hbn_hse06_sp", "si_hsesol_sp", "si_scan_sp")},
}
#: the shared ``pseudo`` fixture names its Si file PBEsol (F12's table); F15 and F16 PBE0 ran the PBE table's Si
#: (sha256 39822757… in their .pseudo.sha256), so their goldens record the mismatch
MISMATCH = {"si_scan_sp": "SCAN on PBESOL", "si_pbe0_sp": "PBE0 on PBESOL"}


def _pq_h0(fixture):
    if fixture in RAW:
        return dict(RAW[fixture])
    return tw.pwi_keys((DATA / fixture / ("%s.pwi" % fixture)).read_text())


@pytest.mark.parametrize("case", sorted(PAIRS))
def test_hybrid_goldens_key_by_key(case, tmp_path, monkeypatch):
    pytest.importorskip("ase")
    folder = tw.write_upfs(tmp_path / "pseudo")
    tw.use_user_folder(monkeypatch, tmp_path / "site.toml", folder)      # PQ-D's route, as tw's pseudo fixture
    paths = tw.write_golden(case, tmp_path / case)
    for p in paths:                                                      # the committed golden, byte for byte
        assert (tw.without_inputs(p, {"job.pwi": "main"}) if p.name.endswith(".mace.json") else p.read_bytes()) \
            == (tw.GOLDEN / case / p.name).read_bytes(), (case, p.name)     # run.inputs by rule (work order D6)
    mine = tw.pwi_keys(paths[0].read_text())
    theirs = _pq_h0(PAIRS[case])
    for key in COMPARED:
        if key == "CELL_PARAMETERS" and PAIRS[case] in RAW:
            continue
        a, b = mine.get(key), theirs.get(key)
        if key == "calculation":
            b = b or "'scf'"
        if a != b:
            assert (case, key) in DECISIONS, (case, key, a, b)
    for (c, key), why in DECISIONS.items():
        if c == case:
            assert mine.get(key) != theirs.get(key) or key == "CELL_PARAMETERS", (c, key, why)
    flags = json.loads(json.loads(paths[1].read_text())["run"]["flags_json"])
    assert flags.get("pseudo_mismatch") == MISMATCH.get(case)
