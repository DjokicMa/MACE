"""PQ-B2c's promotions (W17; round 27 item 1 "b", item 9 "recc"): the dispersion corrections that passed a pw.x 7.4.1
SCF in PQ-B2c's dev-node probe session (D2, TS, MBD) become guided ``method.dispersion`` choices, XDM (failed)
stays an expert override, and ``EXX_NOT_CONVERGED`` is classified on a real output (F28).

V2: every promoted row cites its probe line in ``~/scratch/mace-claude-scratch/pq-b2c/session.log`` next to the
row (capabilities.py); the pw.x spellings come from INPUT_PW.def@qe-7.4.1 (sha256 5df9455f..., :1800-:1830); the
functional limits from the QE 7.4.1 source (Modules/tsvdw.f90:206-221, Modules/mbdlib.f90:110-120,
PW/src/input.f90:1319); the F28 line from its fixture and electrons.f90:342-344.
Every write that needs a user folder follows tests/test_codes_qe_hybrids.py (synthetic UPF headers, no UPF file).
"""
import collections
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from mace import codes
from mace.codes import base
from mace.codes import schema as base_schema
from mace.codes.qe import capabilities as caps
from mace.codes.qe import classify as qc
from mace.codes.qe import read as qr
from mace.codes.qe import schema as qs
from mace.core.refusal import RefusedError
from mace.methods import dft

import qe_cells as cells
import test_codes_qe_hybrids as th
import test_codes_qe_write as tw
from test_codes_qe_hybrids import user_folder  # noqa: F401  (fixture: PBE headers, the seam monkeypatched)
from test_codes_qe_write import pseudo  # noqa: F401  (fixture: the golden UPF set, the seam monkeypatched)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data" / "qe"
MANIFEST = json.loads((DATA / "MANIFEST.json").read_text())["fixtures"]
CAPS_SOURCE = Path(caps.__file__)

#: the names PQ-B2c promoted, each with the vdw_corr its probe wrote (pq-b2c/inputs/runs/a_*/job.pwi)
PROMOTED = {"D2": "grimme-d2", "TS": "ts", "MBD": "mbd"}
#: INPUT_PW.def@qe-7.4.1 vdw_corr options: :1800 D2, :1813 TS, :1821 MBD (spellings verbatim); :1828 XDM, whose
#: probe failed on both cells (NaN, then SIGSEGV: session.log), stays recorded and writable as qe.xdm
DEF_SPELLINGS = {"D2": ("grimme-d2", "Grimme-D2", "DFT-D", "dft-d"),
                 "TS": ("TS", "ts", "ts-vdw", "ts-vdW", "tkatchenko-scheffler"),
                 "MBD": ("MBD", "mbd", "many-body-dispersion", "mbd_vdw")}
NOT_PROMOTED_SPELLINGS = ("XDM", "xdm")
#: QE 7.4.1 source: TS sR only for PBE (0.94) and PBE0 (0.96), Modules/tsvdw.f90:210-221; MBD PBE, PBE0, HSE,
#: Modules/mbdlib.f90:110-120; D2's s6 0.75 for every functional (input.f90:1319), "good for PBE" (INPUT_PW london_s6)
RUNS_WITH = {"TS": ("PBE", "PBE0"), "MBD": ("PBE", "PBE0", "HSE06")}
PARAMETERS = {"D2": (("PBE",), ("qe.london_s6",))}


@pytest.fixture(scope="module", autouse=True)
def qe_code():
    added = False
    try:
        codes.entry("qe")
    except codes.UnknownCode:
        codes.register(th.ENTRY)
        added = True
    yield
    if added:
        codes._unregister("qe")


# --- 1. the tables -----------------------------------------------------------------------------------------------

def test_promoted_names_are_in_the_record_with_their_probe_line():
    assert caps.DISPERSION[:4] == ("D3BJ", "D3BJ-3B", "D3ZERO", "D3ZERO-3B")          # D3 rows unchanged
    assert caps.DISPERSION[4:] == tuple(PROMOTED) and caps.VDW_CORR == PROMOTED
    assert codes.get("qe").capabilities.dispersion == frozenset(caps.DISPERSION)
    lines = CAPS_SOURCE.read_text(encoding="utf-8").splitlines()
    for name, value in PROMOTED.items():
        line = next(x for x in lines if x.strip().startswith('"%s": "%s"' % (name, value)))
        assert re.search(r"#.*session\.log:\d+", line), (name, line)                  # the probe line (V2)
        assert value in DEF_SPELLINGS[name]
    # XDM did not pass: not offered, still written through its expert override (the obsolescent logical, which
    # pw.x 7.4.1 maps to vdw_corr='xdm', PW/src/input.f90:1298-1301)
    assert "XDM" not in caps.DISPERSION and "XDM" not in caps.VDW_CORR
    assert "qe.xdm" in {s.key for s in qs.specs_for_kind("SP")}
    # the functionals PQ-B2c probed: the passing ones promoted by FIX-W17 (rows in QE_INPUT_DFT and RUNGS,
    # tests/test_codes_qe_hybrids.py test 1), the failing or unmatched ones stay out (hand-off "Not promoted")
    for name in ("SOGGA", "WCGGA", "SVWN", "vdW-DF", "vdW-DF2", "vdW-DF-cx", "optB88-vdW", "rVV10"):
        assert name in dft.QE_INPUT_DFT and name in qs.RUNGS, name
    for name in ("VBH", "B97", "M06L", "TPSS"):
        assert name not in dft.QE_INPUT_DFT, name


# --- 2. the offered choices ----------------------------------------------------------------------------------------

def test_method_axis_offers_what_the_record_holds():
    disp = next(s for s in qs.SPECS if s.key == "method.dispersion")
    fn = next(s for s in qs.SPECS if s.key == "method.functional")
    assert disp.choices == ("none",) + caps.DISPERSION
    assert fn.choices == tuple(dft.QE_INPUT_DFT)
    assert disp.default == "D3BJ" and fn.default == "HSE06"                 # never a new default (memory rule)
    # the help names every guided choice (REV-W17 carried item), and the G row lists every vdw_corr MACE writes
    assert all(w in disp.help for w in ("D3", "D2", "Tkatchenko-Scheffler", "many-body dispersion"))
    assert set(qs.key_row("vdw_corr").choices) == {"none", "dft-d3"} | set(caps.VDW_CORR.values())


def test_xdm_stays_an_expert_override(pseudo, tmp_path):
    pytest.importorskip("ase")
    paths = tw.write_case("SP", cells.diamond_primitive(), {"qe.ecutwfc": 60.0, "qe.xdm": True}, tmp_path / "x",
                          dispersion=None)
    system = paths[0].read_text().split("&SYSTEM")[1].split("/\n")[0]
    assert "  xdm = .true.\n" in system and "vdw_corr" not in system
    opts = json.loads(paths[1].read_text())["run"]["options"]
    assert opts["qe.xdm"]["note"] == base_schema.EXPERT_OVERRIDE_NOTE


# --- 3. the writer ---------------------------------------------------------------------------------------------------

def _written(dispersion, values=None, name="PBE", rung="GGA", structure=None, folder=None):
    pytest.importorskip("ase")
    values = {"qe.ecutwfc": 60.0, "kmesh.grid": (4, 4, 4), **(values or {})}
    paths = tw.write_case("SP", structure or cells.diamond_primitive(), values, folder, name=name, rung=rung,
                          dispersion=dispersion)
    return paths[0].read_text()


@pytest.mark.parametrize("name", sorted(PROMOTED))
def test_writer_adds_vdw_corr_only(name, pseudo, tmp_path):
    # the probe inputs were the dispersion-free input plus this one line after ecutrho (pq-b2c/gen.py)
    plain = _written(None, folder=tmp_path / "plain")
    text = _written(name, folder=tmp_path / name)
    want = plain.replace("  ecutrho = 240\n", "  ecutrho = 240\n  vdw_corr = '%s'\n" % PROMOTED[name])
    assert want != plain and text == want
    keys = tw.pwi_keys(text)
    for k in ("london_s6", "london_c6", "london_rvdw", "london_rcut", "ts_vdw_econv_thr", "ts_vdw_isolated",
              "xdm", "xdm_a1", "xdm_a2", "dftd3_version", "dftd3_threebody"):
        assert k not in keys, (name, k)


@pytest.mark.parametrize("name", ["D2"])
def test_parameters_needed_outside_the_built_in_functionals(name, user_folder, tmp_path):
    allowed, keys = PARAMETERS[name]
    structure = cells.silicon_primitive()
    for functional, rung in (("SCAN", "meta-GGA"), ("PBESOL", "GGA")):
        if functional in allowed:
            continue
        reasons = th.refused("SP", structure, {"qe.ecutwfc": 36.0}, tmp_path / functional, functional, rung=rung,
                             dispersion=name)
        want = caps.override_limits()[(name, functional)]
        assert reasons == [want] and not base.lint_reason(want), (name, functional, reasons)
        assert all(k.split(".", 1)[1] in want for k in keys)
        given = {k: 1.0 for k in keys}
        got, _ = th.written("SP", structure, {"qe.ecutwfc": 36.0, **given}, tmp_path / ("ok_" + functional),
                            functional, rung=rung, dispersion=name)
        assert got["vdw_corr"] == "'%s'" % PROMOTED[name]
        for k in keys:
            assert k.split(".", 1)[1] in got, (name, functional, k)
    for functional in allowed:
        assert (name, functional) not in caps.override_limits()


@pytest.mark.parametrize("name", ["TS", "MBD"])
def test_ts_and_mbd_only_with_the_functionals_pw_x_runs_them_with(name):
    limits = caps.dispersion_limits()
    for functional in dft.QE_INPUT_DFT:
        if functional in RUNS_WITH[name]:
            assert (name, functional) not in limits
        elif functional in caps.NONLOCAL_VDW:           # the nonlocal family takes no other dispersion (MACE policy)
            assert limits[(name, functional)] == caps.NONLOCAL.format(name=functional)
        else:
            text = limits[(name, functional)]
            assert text == "Quantum ESPRESSO does not run %s dispersion with %s (it runs: %s)" % (
                name, functional, ", ".join(RUNS_WITH[name]))
            assert not base.lint_reason(text)


# --- 4. the reader -----------------------------------------------------------------------------------------------

def test_reader_maps_every_input_pw_spelling(tmp_path):
    cards = ("ATOMIC_SPECIES\n Si 28.085 Si.upf\nCELL_PARAMETERS angstrom\n 0 2.7155 2.7155\n 2.7155 0 2.7155\n"
             " 2.7155 2.7155 0\nATOMIC_POSITIONS crystal\n Si 0 0 0\n Si 0.25 0.25 0.25\nK_POINTS automatic\n"
             " 4 4 4 0 0 0\n")
    system = "  ibrav = 0\n  nat = 2\n  ntyp = 1\n  ecutwfc = 30\n  input_dft = 'pbe'\n"
    for name, spellings in DEF_SPELLINGS.items():
        for spelling in spellings:
            f = tmp_path / "d.pwi"
            f.write_text("&CONTROL\n/\n&SYSTEM\n%s  vdw_corr = '%s'\n/\n&ELECTRONS\n/\n%s" % (system, spelling, cards))
            p = qr.parse_input(f)
            assert qr.dispersion_of(p) == name, spelling
            assert not any(x.startswith("vdw_corr=") for x in p.unvalidated_features), spelling
            assert qr.intent_from_input(f).method.dispersion == name
    # a value MACE does not offer stays recorded verbatim (PQ-C §1.7)
    for spelling in NOT_PROMOTED_SPELLINGS + ("d3m",):
        f = tmp_path / "u.pwi"
        f.write_text("&CONTROL\n/\n&SYSTEM\n%s  vdw_corr = '%s'\n/\n&ELECTRONS\n/\n%s" % (system, spelling, cards))
        p = qr.parse_input(f)
        assert qr.dispersion_of(p) is None and "vdw_corr=%s" % spelling in p.unvalidated_features, spelling


# --- 5. the limits -----------------------------------------------------------------------------------------------

def test_dispersion_limits_keep_qc2_and_add_ts_mbd():
    limits = caps.dispersion_limits()
    d3 = {k: v for k, v in limits.items() if k[0].startswith("D3")}
    assert d3 == {**{(d, n): caps.LIMITED.format(name=n) for d in caps.DISPERSION[:4]
                     for n in caps.D3_LIMITED[d.replace("-3B", "")] if n in dft.QE_INPUT_DFT},
                  **{(d, n): caps.NONLOCAL.format(name=n) for d in caps.DISPERSION[:4] for n in caps.NONLOCAL_VDW}}
    assert {k[0] for k in limits} - {k[0] for k in d3} == {"TS", "MBD", "D2"}
    assert {k[1] for k in limits if k[0] == "D2"} == set(caps.NONLOCAL_VDW)     # D2's other limit: london_s6
    assert codes.get("qe").capabilities.dispersion_limits == limits


# --- 6. EXX_NOT_CONVERGED ----------------------------------------------------------------------------------------

def test_exx_not_converged_on_the_f28_output(tmp_path):
    import test_codes_qe_read as tr
    out = tr.stage("F28_exx_maxstep", tmp_path)
    text = out.read_text()
    # the real stop line (electrons.f90:342-344), not FORMAT 9120 (:374), which the loop never reaches
    assert "     Calculation (EXX) stopped after iteration #     1\n" in text and "JOB DONE." in text
    assert "EXX convergence NOT achieved" not in text and not qc.DOUBLE_BANG_RE.search(text)
    assert qc.classify(out) == ("failed", "EXX_NOT_CONVERGED")
    facts = qr.facts(out)                     # F28_exx_maxstep.xml <exit_status>0</exit_status> agrees (row 4)
    assert facts.error_class == "EXX_NOT_CONVERGED" and facts.raw["exit_status"] == 0
    assert facts.raw["exit_status_mismatch"] is None and facts.raw["exx"]["converged"] is False
    assert MANIFEST["F28_exx_maxstep"]["classes"] == ["EXX_NOT_CONVERGED"]
    # row 5's anchored pattern never takes the EXX line (contracts/QE.md Q12 order)
    assert not qc.SCF_NOT_CONVERGED_RE.search(text)
    for fid in ("F06a_diamond_hse06_k4", "F09_hbn_hse06_2d"):
        if fid in MANIFEST:
            assert qc.classify(tr.stage(fid, tmp_path)) == ("completed", "COMPLETED"), fid
    counts = collections.Counter(v["classes"][0] for v in MANIFEST.values())
    assert counts["EXX_NOT_CONVERGED"] == 1


# --- 7. import budget --------------------------------------------------------------------------------------------

def test_backend_import_stays_light():
    code = "import mace.codes.qe.backend, sys; print(' '.join(sorted(sys.modules)))"
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=120,
                          env={k: v for k, v in __import__("os").environ.items() if k != "PYTHONPATH"})
    assert proc.returncode == 0, proc.stderr
    loaded = set(proc.stdout.split())
    assert not {"numpy", "ase", "spglib", "d12_constants", "mace.codes.qe.write", "mace.codes.qe.read"} & loaded
