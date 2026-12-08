"""FIX-W20 group B: LAMMPS help and default texts, and the code rows of ``mace site`` (REV-b 14, 36, 39 a1-a3;
AUD-UNIFY U10). In-process, with an isolated site file."""
import argparse
import re

from conftest import REPO_ROOT

from mace.codes import labels, schema
from mace.codes.lammps import defaults as ldefaults
from mace.core.selection import PartialSelection
from mace.submission import site_cli

FF = {"method_class": "forcefield"}


def _help(kind):
    sel = PartialSelection(code="lammps", calc_type=kind, extra=FF)
    p = argparse.ArgumentParser(prog="x")
    schema.add_arguments(p, schema.specs_for(sel), selection=sel)
    return p.format_help()


def test_md_help_names_what_is_typed():
    text = _help("MD")
    assert "--md-frame-stride STEPS" in text and "--md-analysis-mser-min-batches BATCHES" in text
    assert "EVERY" not in text and "EQUILIBRATION" not in text
    flat = " ".join(text.split())
    assert "thermostat damping time (Langevin: 1/γ of the friction γ" in flat
    assert "Langevin friction γ (LAMMPS damp = 1/γ)" not in flat


def test_opt_energy_tolerance_reads_relative():
    flat = " ".join(_help("OPT").split())
    assert "relative energy change between steps that stops the minimization (0 = off) · LAMMPS: minimize etol" in flat
    assert "--lammps-min-dump-every ITERATIONS" in flat
    sel = PartialSelection(code="lammps", calc_type="OPT", extra=FF)
    spec = next(s for s in schema.specs_for(sel) if s.key == "min.energy_tol")
    assert labels.label(spec, "lammps") == "Energy tolerance"          # the UX-3 table; "relative" is in the help


def test_seed_has_one_text():
    assert labels.POLICY_TEXT["random_recorded"] == ldefaults.NOT_SET["md.seed"]


def test_force_field_row_has_a_readable_help():
    sel = PartialSelection(code="lammps", calc_type="MD", extra=FF)
    rows = labels.axis_rows(sel, [])
    assert rows and rows[0]["help"] == ldefaults.MODEL_HELP["forcefield"]
    assert "charges:" not in rows[0]["help"]


def test_code_rows_print_the_built_in_value(tmp_path):
    p = tmp_path / "site.toml"
    p.write_text('[qe]\npseudo_dir = "/opt/upf-sets/mine"\n')
    env = {"MACE_HOME": str(REPO_ROOT), "HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "MACE_SITE_CONFIG": str(p)}
    rows = {r["code"]: r for r in site_cli.code_settings(env)}
    lines = site_cli._code_lines(list(rows.values()))
    assert any(re.fullmatch(r"\s+\[lammps\] lmp\s+lmp  \(built-in\)", line) for line in lines), lines
    assert any(re.fullmatch(r"\s+\[qe\] pw\s+pw\.x  \(built-in\)", line) for line in lines), lines
    assert any("[qe] pseudo_dir" in line and "/opt/upf-sets/mine  (site.toml" in line for line in lines), lines
    qe = {k["key"]: k for k in rows["qe"]["keys"]}
    assert qe["[qe] pseudo_dir"]["builtin"] is None and qe["[qe] pw"]["builtin"] == "pw.x"
    assert qe["[qe] default_pseudo_family"]["builtin"] is None          # no value of its own: "(none)  (built-in)"
    assert any(re.fullmatch(r"\s+\[qe\] default_pseudo_family\s+\(none\)  \(built-in\)", line) for line in lines), lines


def test_pseudo_root_built_in_honors_the_environment(tmp_path):
    p = tmp_path / "site.toml"
    p.write_text("")
    env = {"MACE_HOME": str(REPO_ROOT), "HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "MACE_SITE_CONFIG": str(p),
           "MACE_QE_PSEUDO_ROOT": str(tmp_path / "families")}
    qe = {k["key"]: k for k in next(r for r in site_cli.code_settings(env) if r["code"] == "qe")["keys"]}
    assert qe["[qe] pseudo_root"]["builtin"] == str(tmp_path / "families")       # MACE_QE_PSEUDO_ROOT wins, as its help says
