"""PQ-A parts 1-4: QE's capability record and strings, the import budget, the deviation rows, and the three
contract suites run for ``qe`` (QE.md Q18; CODES §3-§8; PQ-A §2).

``qe`` is registered per test (``codes.register`` of ``mace.codes.qe.backend:QEBackend``, as
``tests/test_options_offer.py`` registers its fakes) and unregistered after, so the suites' own runs never see
it (``test_code_conformance.py``'s ``test_code_list_covers_registry``)."""
import subprocess
import sys
import time

import pytest

import test_code_conformance as tcc
import test_options_offer as too
import test_surface_parity as tsp
from fake_code import dev_fakes  # noqa: F401 (a fixture of the suites called in part 4)
from helpers import REPO_ROOT, minimal_env
from mace import codes
from mace.calculations import deviations
from mace.codes import base, schema
from mace.codes.qe import capabilities as caps
from mace.core.options import ManualDefault, NO_MANUAL_DEFAULT
from mace.core.refusal import NEEDS_BUILD
from mace.core.selection import OfferContext, PartialSelection
from mace.methods.dft import COMPOSITES_3C
from test_code_conformance import foreign  # noqa: F401 (a fixture of test_conformance)
from test_options_offer import fakes, harness  # noqa: F401 (fixtures of test_o1_o2_...)

ENTRY = codes.entry("qe")  # the registry's own entry, every field (REV-W20b 10)
CTX = OfferContext(include_hidden=True)


def _register_qe():
    """Register ``qe`` unless it is registered already (PQ-H1a's permanent entry); True when this call added it."""
    try:
        codes.entry("qe")
    except codes.UnknownCode:
        codes.register(ENTRY)
        return True
    return False


@pytest.fixture
def qe():
    added = _register_qe()
    try:
        yield codes.get("qe")
    finally:
        if added:
            codes._unregister("qe")


def _first(**axes):
    refusals = base.evaluate(PartialSelection(code="qe", calc_type="SP", **axes), CTX)[0]
    return refusals[0][1].reason if refusals else None


# --- 1. the record -----------------------------------------------------------------------------------------------

def test_record_validates(qe):
    rec = qe.capabilities
    base.validate_capabilities(rec, qe)
    for sid, text in caps.strings().items():
        assert not base.lint_reason(text), (sid, text, base.lint_reason(text))
    # R21: the NOT_RUN form of core/refusal.py:29, 77 characters (CRT-D M4; counted by hand from QE.md Q18)
    assert caps.R21 == "Quantum ESPRESSO does not run cell relaxation with hybrid functionals (it runs: atoms only)"
    assert len(caps.R21) == 91
    # "we should support whatever QE actually supports" (Marcus Djokic, 2026-11-14): 0D under Martyna-Tuckerman
    assert rec.periodicities[0] == ("supported", "")
    assert rec.periodicities[1] == ("supported", "")                     # E9: F24 passed; N2 on every 1D run
    assert rec.periodicities[2] == rec.periodicities[3] == ("supported", "")
    for name in COMPOSITES_3C:                                            # 7 keys, dft.py COMPOSITES_3C
        assert rec.functionals[name] == (False, caps.R5)
    assert len([n for n, (ok, _) in rec.functionals.items() if not ok]) == 7
    # the offered set is QE_INPUT_DFT's keys (PQ-B2): PBE, PBESOL and the ten names PQ-H0 ran in pw.x 7.4.1 (V2:
    # PQ_H0_REPORT.md:257-267, the §8 table, and §6-§7 for HSE06)
    from mace.methods.dft import QE_INPUT_DFT
    assert {n for n, (ok, _) in rec.functionals.items() if ok} == set(QE_INPUT_DFT)
    assert {"PBE", "PBESOL", "HSE06", "PBE0", "B3LYP", "HSEsol", "PBESOL0", "BLYP", "PWGGA", "SCAN", "r2SCAN",
            "SCAN0"} <= set(QE_INPUT_DFT)
    assert rec.method_classes["hf"] == ("unsupported", caps.R6)
    assert dict(rec.charged_cells) == caps.CHARGED_CELLS == {3: (True, ""), 2: (False, caps.R8_2D),
                                                              1: (False, caps.R8_1D), 0: (True, "")}
    assert rec.calc_kinds["SP"] == rec.calc_kinds["OPT"] == ("supported", "")
    assert rec.calc_kinds["FREQ"] == ("unsupported", "FREQ in Quantum ESPRESSO arrives in MACE 1.2.1")
    for kind in ("BAND", "DOSS"):           # Marcus, round 347
        assert rec.calc_kinds[kind] == ("unsupported", "%s in Quantum ESPRESSO arrives in the MACE 1.2.0 full release" % kind)
    assert rec.calc_kinds["ELASTIC"] == ("unsupported", "Quantum ESPRESSO does not run ELASTIC (it runs: SP, OPT)")
    # D2, TS, MBD appended by PQ-B2c (V2: ~/scratch/mace-claude-scratch/pq-b2c/session.log:64-69, each a pw.x 7.4.1
    # PBE SCF on diamond and 2D hBN with "Dispersion Correction" and JOB DONE.; XDM failed, :70-71)
    assert rec.dispersion == frozenset({"D3BJ", "D3BJ-3B", "D3ZERO", "D3ZERO-3B", "D2", "TS", "MBD"})
    # QC2's table (contracts/QE.md:638-650): D3BJ* limited for M06L, PW91, SCAN0, PBESOL0, HSEsol; D3ZERO* for
    # SCAN, R2SCAN, PW91, SCAN0, PBESOL0, HSEsol; live only for the offered names
    # FIX-W17: SOGGA, WCGGA, SVWN in both families (pw.x "functional name unknown" with dftd3_version 4 and 3,
    # ~/scratch/mace-claude-scratch/pq-b2c/session.log:136-137, :140-141, :143-144)
    qc2 = {"D3BJ": ("M06L", "PWGGA", "SCAN0", "PBESOL0", "HSEsol", "SOGGA", "WCGGA", "SVWN"),
           "D3ZERO": ("SCAN", "r2SCAN", "PWGGA", "SCAN0", "PBESOL0", "HSEsol", "SOGGA", "WCGGA", "SVWN")}
    # PQ-B2c's rows: TS only with PBE and PBE0 (Modules/tsvdw.f90:210-221@qe-7.4.1, else errore), MBD only with PBE,
    # PBE0, HSE (Modules/mbdlib.f90:110-120)
    runs_with = {"TS": "PBE, PBE0", "MBD": "PBE, PBE0, HSE06"}
    # the nonlocal vdW-DF family takes no other dispersion (MACE policy, PQ-B2c §1.3): every name limited
    vdw_df = ("vdW-DF", "vdW-DF2", "vdW-DF-cx", "optB88-vdW", "rVV10")
    assert rec.dispersion_limits == {**{(d, n): "QE has no D3 parameters for %s" % n
                                        for d in ("D3BJ", "D3BJ-3B", "D3ZERO", "D3ZERO-3B")
                                        for n in qc2[d.replace("-3B", "")] if n in QE_INPUT_DFT},
                                     **{(d, n): "Quantum ESPRESSO does not run %s dispersion with %s (it runs: %s)" % (d, n, ok)
                                        for d, ok in runs_with.items() for n in QE_INPUT_DFT
                                        if n not in ok.split(", ")},
                                     **{(d, n): "%s includes its own nonlocal dispersion, so MACE adds no other "
                                                "dispersion correction" % n for d in rec.dispersion for n in vdw_df}}
    assert rec.spin_modes == frozenset({"closed", "collinear"})
    assert rec.restart_kinds == frozenset({"geometry"}) and rec.model_kind == "planewave+pp"
    # QC3: libxc for SCAN, SCAN0, r2SCAN, TB09, HSEsol, PBESOL0; never TPSS or M06L
    feats = rec.versions.features
    for name in ("SCAN", "SCAN0", "r2SCAN", "TB09", "HSEsol", "PBESOL0"):
        assert feats["method:%s" % name].requires == frozenset({"libxc"})
    assert "method:TPSS" not in feats and "method:M06L" not in feats
    assert caps.needs_libxc("SCAN") == NEEDS_BUILD.format(what="SCAN", code="Quantum ESPRESSO", feature="libxc")
    assert rec.versions.reference == "7.4.1" and rec.versions.floor is None
    # evaluate() (CODES §7): a 3c name -> R5, HF -> R6; 0D and 1D offered
    assert _first(method="PBE", dimensionality=0) is None
    assert _first(method="HSE3C", dimensionality=3) == caps.R5
    assert _first(method="RHF", dimensionality=3) == caps.R6
    assert _first(method="PBE", dimensionality=1) is None
    assert not base.lint_reason(caps.N2.format(v=20.0))


# --- 2. the import budget ----------------------------------------------------------------------------------------

def test_import_budget():
    code = ("import time; t = time.perf_counter(); import mace.codes.qe.backend; import sys; "
            "print(round(time.perf_counter() - t, 3)); "
            "print(' '.join(sorted(m for m in sys.modules)))")
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=minimal_env(), capture_output=True,
                          text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    seconds, mods = proc.stdout.splitlines()[:2]
    loaded = set(mods.split())
    print("import mace.codes.qe.backend: %s s" % seconds)
    forbidden = {"numpy", "spglib", "ase", "d12_constants"} | {"mace.codes.qe." + m for m in
                                                               ("write", "read", "classify", "pseudo", "pseudo_files")}
    forbidden.add("mace.calculations")                                    # CODES L6 (tests/test_startup_imports.py)
    assert not forbidden & loaded, sorted(forbidden & loaded)


# --- 3. the deviation rows ---------------------------------------------------------------------------------------

def test_deviation_rows(qe):
    new = [r for r in deviations.DEVIATIONS
           if r.setting in ("opt.stress_tol", "box.vacuum", "structure.periodicity", "opt.cell_dofree")]
    assert len(new) == 7
    s = list(deviations.SETTINGS)                      # the four QE rows in one run (later WPs append their own)
    i = s.index("opt.stress_tol")
    assert s[i:i + 4] == ["opt.stress_tol", "box.vacuum", "structure.periodicity", "opt.cell_dofree"]
    assert deviations.SETTINGS["opt.stress_tol"].tiered is True
    spec = next(s for s in qe.option_specs(PartialSelection(code="qe", calc_type="OPT"))
                if s.key == "qe.press_conv_thr")
    sel = PartialSelection(code="qe", calc_type="OPT", extra={"method_class": "dft"})
    # V2: INPUT_PW press_conv_thr 0.5 kbar (INPUT_PW.def, QE_PARITY §1.1 &CELL) x the opt.grad_rms_tol factors of
    # DEFAULTS_DEVIATIONS.md §3 (Loose 3, Standard none, Tight 1/3, VeryTight 0.1):
    # 0.5 x 3 = 1.5; 0.5; 0.5 / 3 = 0.16666...; 0.5 x 0.1 = 0.05 kbar
    want = {"Loose": 1.5, "Standard": 0.5, "Tight": 0.5 / 3, "VeryTight": 0.05}
    for tier, value in want.items():
        row = deviations.deviation_for("opt.stress_tol", "OPT", tier)
        assert row.tier == tier
        got = schema.resolve_default(spec, code="qe", selection=sel, tier=tier)
        assert got.value == pytest.approx(value, rel=1e-12), (tier, got)
        assert got.origin == ("manual" if tier == "Standard" else "deviation")
    assert round(want["Tight"], 4) == 0.1667
    for setting, value in (("box.vacuum", 20.0), ("structure.periodicity", "qe_periodicity:detected"),
                           ("opt.cell_dofree", "qe_cell_dofree:dimension")):
        row = deviations.deviation_for(setting, "OPT")
        assert (row.kind, row.value) == ("mace_choice", value)
    # the two B3 rows resolve through their value policies (no structure: None with the policy's note)
    by_key = {s.key: s for s in qe.option_specs(PartialSelection(code="qe", calc_type="OPT"))}
    r = schema.resolve_default(by_key["qe.periodicity"], code="qe", selection=sel)
    assert (r.value, r.origin, r.note) == (None, "policy", "detected when a structure is given")
    r = schema.resolve_default(by_key["qe.cell_dofree"], code="qe", selection=sel)
    assert (r.value, r.origin) == (None, "policy")
    ctx = OfferContext(structure=tcc._cell(3))
    assert schema.resolve_default(by_key["qe.periodicity"], code="qe", selection=sel, ctx=ctx).value == 3
    assert schema.resolve_default(by_key["qe.cell_dofree"], code="qe", selection=sel, ctx=ctx).value == "all"
    assert isinstance(qe.manual_default("opt.stress_tol", "OPT"), ManualDefault)
    assert qe.manual_default("box.vacuum", "SP").value is NO_MANUAL_DEFAULT


# --- 4. the contract suites for qe (CRT-C m6, CRT-D M3) ----------------------------------------------------------

# per suite: (function, its parameter naming the code); the list of PQ-A §4 step 0 at the base 1c9c0942
SUITES = {
    "test_code_conformance": [(tcc.test_conformance, "name"), (tcc.test_facets_and_capabilities, "name"),
                              (tcc.test_option_specs_valid, "name"), (tcc.test_options_offer_agree, "name"),
                              (tcc.test_refusal_strings_stable, "name"),
                              (tcc.test_write_input_refused_writes_nothing, "name")],
    "test_surface_parity": [(tsp.test_surface_parity_fields, "name"), (tsp.test_surface_parity_axes, "name")],
    "test_options_offer": [(too.test_o1_o2_every_complete_selection_of_a_real_code, "code")],
}
SKIPS = {"test_write_input_refused_writes_nothing": "qe.write is PQ-B's"}


def test_contract_suites(request, capsys):
    import inspect
    calls = {suite: 0 for suite in SUITES}
    skipped = []
    added = _register_qe()
    try:
        for suite, functions in SUITES.items():
            for fn, code_param in functions:
                if fn.__name__ in SKIPS:
                    skipped.append((fn.__name__, SKIPS[fn.__name__]))
                    continue
                kwargs = {}
                for name in inspect.signature(fn).parameters:
                    kwargs[name] = "qe" if name == code_param else request.getfixturevalue(name)
                fn(**kwargs)
                calls[suite] += 1
    finally:
        if added:
            codes._unregister("qe")
    with capsys.disabled():
        print("\ncontract suites for qe: %s; skipped %s" % (calls, skipped))
    for suite, functions in SUITES.items():
        want = len([f for f, _ in functions if f.__name__ not in SKIPS])
        assert calls[suite] == want and calls[suite] > 0, (suite, calls)
