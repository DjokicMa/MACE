"""The P2 setup and listing polish, through ``mace_cli`` where a user sees it: the LAMMPS ``--min-tier`` flag, the
code column of ``mace analyze --list-properties``, the QE help and banner texts, the triple flags' value names, the
LAMMPS box gap's label, the MSER options' help, the QE 0D caption, the QE Target pressure's tier, the search kind's
databases and the QHA labels. The browser half is ``tests/gui/test_ux_polish_e2e.py``."""
import json
import subprocess
import sys

import pytest

from helpers import REPO_ROOT
from mace.codes import labels, schema
from mace.core.selection import PartialSelection
from test_cli_code_qe import DIAMOND_CIF, child_env, mace, sidecar_of, user_site, written

MACE_CLI = REPO_ROOT / "mace_cli"


def _ase():
    return pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")


def _cif(tmp_path):
    work = tmp_path / "w"
    work.mkdir(parents=True)
    (work / "diamond.cif").write_bytes(DIAMOND_CIF.read_bytes())
    return work


def _help(tmp_path, *args):
    proc = mace(child_env(tmp_path, user_site(tmp_path)), *args, "--help", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return " ".join(proc.stdout.split())


def _lmp(folder):
    lmp = [p for p in written(folder) if p.suffix == ".lmp"]
    assert len(lmp) == 1, written(folder)
    return lmp[0].read_text(encoding="utf-8")


# --- item 14: --min-tier ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("tier,name", [("loose", "Loose"), ("standard", "Standard"), ("tight", "Tight"),
                                       ("very-tight", "VeryTight")])
def test_min_tier_writes_what_min_force_tol_writes(tmp_path, tier, name):
    """``--min-tier T`` writes the same input as ``--min-force-tol`` at tier T's value and records the value as typed
    (origin user, as the flag); the value is the deviation row of the tier (resolved, not typed here)."""
    _ase()
    from mace.calculations import deviations
    row = deviations.deviation_for("min.force_tol", "OPT", name, code="lammps")
    assert row is not None and row.kind == "mace_choice", row
    env = child_env(tmp_path)
    a, b = _cif(tmp_path / "a"), _cif(tmp_path / "b")
    p = mace(env, "convert", "--code", "lammps", "--calc-type", "OPT", "--batch", "--min-tier", tier, "diamond.cif", cwd=a)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    q = mace(env, "convert", "--code", "lammps", "--calc-type", "OPT", "--batch", "--min-force-tol", str(row.value),
             "diamond.cif", cwd=b)
    assert q.returncode == 0, q.stdout[-2000:] + q.stderr[-2000:]
    assert _lmp(a) == _lmp(b)
    # LAMMPS's minimize etol ftol maxiter maxeval: the tier's force tolerance is the second number
    line = next(ln for ln in _lmp(a).splitlines() if ln.startswith("minimize"))
    assert float(line.split()[2]) == row.value, line
    _, side = sidecar_of(a)
    assert side["run"]["options"]["min.force_tol"]["origin"] == "user"
    assert side["run"]["options"]["min.force_tol"]["value"] == row.value


def test_min_tier_and_min_force_tol_are_refused_together(tmp_path):
    _ase()
    work = _cif(tmp_path)
    p = mace(child_env(tmp_path), "convert", "--code", "lammps", "--calc-type", "OPT", "--batch", "--min-tier", "tight",
             "--min-force-tol", "0.006", "diamond.cif", cwd=work)
    assert p.returncode == 2 and "give --min-tier or --min-force-tol, not both" in p.stdout + p.stderr
    assert written(work) == []


def test_min_tier_in_the_lammps_help_only(tmp_path):
    text = _help(tmp_path, "convert", "--code", "lammps", "--calc-type", "OPT")
    assert "--min-tier TIER" in text and "Choices: loose, standard, tight, very-tight." in text
    assert "--min-tier" not in _help(tmp_path, "convert", "--code", "qe", "--calc-type", "OPT")


# --- item 10: the code column ------------------------------------------------------------------------------------

def _listing(*args):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "analyze", "--list-properties", *args],
                          capture_output=True, text=True, timeout=300, cwd=str(REPO_ROOT))


def test_list_properties_json_names_the_code():
    r = _listing("--json")
    assert r.returncode == 0, r.stderr[-2000:]
    rows = {x["name"]: x for x in json.loads(r.stdout)}
    assert all("code" in x for x in rows.values())
    # the LAMMPS thermo property (mace/properties/defs/thermo.py: codes=("lammps",)) and LAMMPS's own keys
    thermo = [x for x in rows.values() if x["derived"] == "thermo"]
    assert thermo and {x["code"] for x in thermo} == {"LAMMPS"}
    assert rows["ff_total_energy_ev"]["code"] == "LAMMPS"
    assert rows["qe_ecutwfc_ry"]["code"] == "Quantum ESPRESSO" and rows["qe_ecutwfc_ry"]["calc_types"] == ["SP", "OPT"]
    assert rows["band_fundamental_gap_ev"]["code"] == "CRYSTAL23"


def test_list_properties_text_is_grouped_by_code():
    r = _listing("--calc-type", "MD")
    assert r.returncode == 0, r.stderr[-2000:]
    heads = [ln for ln in r.stdout.splitlines() if ln.endswith(" keys)")]
    assert [h.rsplit(" (", 1)[0] for h in heads] == ["CRYSTAL23", "LAMMPS"], heads
    lammps = r.stdout.split("LAMMPS (", 1)[1]
    assert "md_mean_temperature_k" in lammps and "md_mean_temperature_k" not in r.stdout.split("LAMMPS (", 1)[0]


def test_code_text_says_all_for_every_code():
    from mace import codes
    from mace.properties import inventory
    assert inventory.code_text(tuple(codes.names())) == "all"
    assert inventory.code_text(("crystal",)) == "CRYSTAL23"


# --- items 2, 4, 5, 9, 15, 19, 20: texts -------------------------------------------------------------------------

def test_qe_0d_has_no_caption():
    # "we should support whatever QE actually supports" (Marcus Djokic, 2026-11-14): 0D is offered, so no caption
    assert ("qe", "dimensionality", 0) not in labels.SHORT_REASONS


def test_qe_symmetry_tolerance_says_its_unit_once(tmp_path):
    text = _help(tmp_path, "convert", "--code", "qe", "--calc-type", "SP")
    at = text.index("spglib symmetry tolerance")
    line = text[at:at + 120]
    assert "MACE uses 1e-5 when not set" in line and line.count("Å") == 1, line


def test_triple_flags_name_their_values(tmp_path):
    qe = _help(tmp_path, "convert", "--code", "qe", "--calc-type", "SP")
    assert "(three values: N1 N2 N3)" in qe and "H K L" not in qe
    slab = _help(tmp_path, "build", "run", "cell.slab")
    assert "(three values: H K L)" in slab


def test_lammps_box_gap_is_vacuum():
    sel = PartialSelection(code="lammps", calc_type="MD", dimensionality=2, extra={"method_class": "forcefield"})
    spec = next(s for s in schema.specs_for(sel) if s.key == "lammps.box_margin")
    assert spec.label == "Vacuum" and spec.cli_flag == "--lammps-box-margin"


def test_qe_target_pressure_is_basic():
    sel = PartialSelection(code="qe", calc_type="OPT", dimensionality=3, extra={"method_class": "dft"})
    spec = next(s for s in schema.specs_for(sel) if s.key == "qe.press")
    assert spec.advanced is False and spec.units == "kbar" and spec.visible_when is not None


def test_the_banner_names_mace_for_its_own_defaults(tmp_path):
    _ase()
    work = _cif(tmp_path)
    p = mace(child_env(tmp_path, user_site(tmp_path)), "convert", "--code", "qe", "--calc-type", "SP", "--batch",
             "--explain-defaults", "diamond.cif", cwd=work)
    assert p.returncode == 0, p.stderr[-2000:]
    lines = {ln.strip().split(":", 1)[0]: ln.strip() for ln in p.stdout.splitlines() if ln.startswith("  ")}
    # QE's manual has no functional and its vdw_corr default is none (qe/defaults.py): both values are MACE's
    assert lines["Functional"].endswith("HSE06 (MACE's default)"), lines["Functional"]
    assert lines["Dispersion correction"].endswith("D3(BJ) (MACE's default)"), lines["Dispersion correction"]
    assert "(manual)" not in lines["Functional"] + lines["Dispersion correction"]


def test_mser_help_says_what_it_applies_to(tmp_path):
    text = _help(tmp_path, "convert", "--code", "lammps", "--calc-type", "MD")
    assert text.count("for the stored thermo averages only; a frame chosen for a follow-up uses MSER-5") == 2


# --- item 22, the QHA labels ---------------------------------------------------------------------------------------

def test_search_lists_only_databases_it_can_search():
    from mace import builder as B
    spec = next(p for p in B.get("fetch.search").params if p.key == "search.provider")
    assert spec.choices == ("cod", "oqmd") and spec.choice_labels == ("COD", "OQMD")


@pytest.mark.parametrize("name,label", [("qha_volume_298k_ang3", "QHA volume V (298.15 K)"),
                                        ("qha_bulk_modulus_300k_gpa", "QHA bulk modulus B (300 K)"),
                                        ("qha_thermal_expansion_298k_per_k", "QHA thermal expansion α (298.15 K)")])
def test_qha_labels(name, label):
    from mace.properties import display
    assert display.describe(name)["label"] == label


def test_moire_top_not_set_text():
    assert labels.BUILDER_NOT_SET["moire.top"] == "a copy of this structure (a homobilayer)"
