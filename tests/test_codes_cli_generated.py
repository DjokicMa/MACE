"""The generated QE command-line flags (`mace/codes/cli.py`; CODES §10.4, QE.md Q18 and its "Tests to write
first" row for PQ-H1a: "every Q0 flag generated; `mace --help` imports no `mace.codes`") and the `qe` registry
entry (CODES §6 G1-G2; LAMMPS.md PLX-1: `qe` only).

Every expected value is differential (the backend's own spec list and capability record, `schema.coerce`,
`schema.validate`) or names its contract line; nothing here is a number the code printed.
"""
import argparse
import subprocess
import sys

import pytest

from helpers import MACE_CLI, REPO_ROOT, minimal_env
from mace import codes
from mace.codes import cli, schema
from mace.core.selection import PartialSelection
import test_defaults_overridable as d58
from test_option_schema_generators import _cli_argv
from test_startup_imports import make_env, run_importtime

BAD_CHOICE = "no-such-choice"


def _cases():
    """(kind, method class) for every QE calc kind and method class the capability record offers."""
    caps = codes.get("qe").capabilities
    kinds, classes = d58._offered(caps.calc_kinds), d58._offered(caps.method_classes)
    assert kinds and "dft" in classes, (kinds, classes)        # QE.md Q18: SP and OPT, DFT functionals
    return [(kind, cls) for kind in kinds for cls in classes]


def _sel(kind, cls):
    return PartialSelection(code="qe", calc_type=kind, extra={"method_class": cls})


def _options(parser):
    return [o for a in parser._actions if not isinstance(a, argparse._HelpAction) for o in a.option_strings]


def _expected_flags(specs):
    """CODES §10.4 and `schema.add_arguments`: one flag per spec, a bool's `--no-` twin, a text spec's `-file`."""
    out = []
    for s in specs:
        flag = schema._flag(s)
        out.append(flag)
        if s.type == "bool":
            out.append("--no-" + flag[2:])
        elif s.type == "text":
            out.append(flag + "-file")
    return out


def _value(spec, resolved):
    shown = resolved.get(spec.key)
    return schema.coerce(spec, schema._thaw(d58.other_value(spec, shown.value if shown else None)), source="plan")


# --- 1. every Q0 flag is generated, and only those ----------------------------------------------------------

def test_every_q0_flag_generated():
    backend = codes.get("qe")
    for kind, cls in _cases():
        parser, specs = cli.subparser("qe", kind, method_class=cls)
        assert specs == schema.specs_for(_sel(kind, cls))                  # the backend's assembly, differential
        own = {s.key for s in backend.option_specs(_sel(kind, cls))}
        assert own and own <= {s.key for s in specs}                       # QE.md Q0: the code's own catalog
        options = _options(parser)
        assert len(options) == len(set(options)), (kind, cls)              # each flag once
        assert sorted(options) == sorted(_expected_flags(specs)), (kind, cls)
        expert = [g for g in parser._action_groups if g.title == "Advanced settings"]
        advanced = {s.key for s in specs if s.advanced}
        if advanced:
            assert len(expert) == 1
            assert {a.dest.split("#")[0] for a in expert[0]._group_actions} == advanced, (kind, cls)
        else:
            assert not expert
        again = argparse.ArgumentParser()
        assert cli.add_arguments(again, "qe", kind, method_class=cls) == specs
        assert _options(again) == options


def test_lammps_registers_no_opt_cell_relax():
    """UX-3 (UX_AUDIT_QE_LAMMPS.md issue 22): LAMMPS's "What to optimize" is ``lammps.box_relax`` (``--opt-type``
    sets it), so ``mace convert --code lammps`` registers no ``--opt-cell-relax``, which it refused for every value;
    QE keeps the flag (its own key, D28)."""
    for code, flags in (("lammps", ()), ("qe", ("--opt-cell-relax", "--no-opt-cell-relax"))):
        cls = "forcefield" if code == "lammps" else "dft"
        parser, specs, _ = cli._parser(code, codes.get(code), "OPT", cls)
        options = _options(parser)
        assert "opt.cell_relax" in {s.key for s in specs}, code                 # still resolved (C5's default)
        assert tuple(o for o in options if "opt-cell-relax" in o) == flags, code
        assert "--opt-type" in options, code


# --- 2. nothing is baked into the parser ------------------------------------------------------------------

def test_nothing_baked_in():
    for kind, cls in _cases():
        parser, specs = cli.subparser("qe", kind, method_class=cls)
        ns = parser.parse_args([])
        assert vars(ns) == {} and cli.values(ns, specs) == {}              # only what was typed (CODES §10.4)
        assert all(a.default is argparse.SUPPRESS for a in parser._actions if not isinstance(a, argparse._HelpAction))
        got = cli.resolve("qe", kind, {}, method_class=cls)
        assert got == schema.validate(specs, {}, _sel(kind, cls), source="cli")      # CODES §9 resolves the rest
        assert parser.format_help()
        resolved, _ = schema.validate_with_origins(specs, {}, _sel(kind, cls))
        helps = {a.dest: a.help or "" for a in parser._actions}
        for s in specs:                    # no resolved default reaches a flag's help (CODES §10.4)
            r = resolved.get(s.key)
            if r is None or r.value is None or s.type in ("bool", "choice"):
                continue
            shown = schema._shown_default(s, r.value)
            if shown not in "%s %s %s" % (s.help, s.label, s.units):
                assert shown not in helps[s.key], (kind, s.key, shown)


# --- 3. a value per spec round-trips; a bad choice is refused with the codec's text ---------------------------

def test_round_trip_per_spec():
    for kind, cls in _cases():
        parser, specs = cli.subparser("qe", kind, method_class=cls)
        resolved, _ = schema.validate_with_origins(specs, {}, _sel(kind, cls))
        for spec in specs:
            if schema.asked_elsewhere(spec):    # the magnetic set's flags: tests/test_mag_d_*.py (their own codec)
                continue
            value = _value(spec, resolved)
            got = cli.values(parser.parse_args(_cli_argv(spec, value)), specs)
            assert got == {spec.key: value}, (kind, spec.key)
            if spec.type == "atoms":       # typed 1-based, canonical 0-based, resolved without a second shift
                assert _cli_argv(spec, value)[1:] == [str(i + 1) for i in value]
                done, refusals = cli.resolve("qe", kind, got, method_class=cls)
                assert done[spec.key] == value and not [r for r in refusals if spec.key in r.reason], refusals
            if spec.type == "choice":
                assert BAD_CHOICE not in spec.choices
                with pytest.raises(ValueError) as want:
                    schema.coerce(spec, BAD_CHOICE, source="cli")
                with pytest.raises(ValueError) as bad:                     # R30: the codec's text on the CLI
                    cli.values(parser.parse_args([schema._flag(spec), BAD_CHOICE]), specs)
                assert str(bad.value) == str(want.value), spec.key


# --- 4. the user's value wins; a parent's value is carried (decision 58, CODES §9) ----------------------------

def test_user_wins_and_parent_is_carried():
    for kind, cls in _cases():
        specs = cli.specs("qe", kind, method_class=cls)
        resolved, _ = schema.validate_with_origins(specs, {}, _sel(kind, cls))
        checked = 0
        for spec in specs:
            if spec.key not in resolved:
                continue
            value = _value(spec, resolved)
            typed, _ = cli.resolve("qe", kind, {spec.key: value}, method_class=cls)
            assert typed[spec.key] == value, (kind, spec.key)
            parent, _ = cli.resolve("qe", kind, {}, parent_values={spec.key: value}, method_class=cls)
            assert parent[spec.key] == value, (kind, spec.key)
            other = schema.coerce(spec, schema._thaw(d58.other_value(spec, value)), source="plan")
            assert other != value
            mine, _ = cli.resolve("qe", kind, {spec.key: value}, parent_values={spec.key: other}, method_class=cls)
            assert mine[spec.key] == value, (kind, spec.key)                 # the user's over the parent's
            checked += 1
        assert checked, kind


# --- 5. the registry entry ---------------------------------------------------------------------------------

def test_qe_entry():
    e = codes.entry("qe")
    assert (e.name, e.target, e.label) == ("qe", "mace.codes.qe.backend:QEBackend", "QE")      # CODES §6
    assert (e.hidden, e.dev, e.submittable) == (False, False, True)
    assert e.label == codes.get("qe").label                                # one label (QEBackend.label)
    assert "qe" in codes.names()
    assert "lammps" in codes.names()                                       # LAMMPS.md PLX-1: PL-B registered it


def _child(source):
    proc = subprocess.run([sys.executable, "-c", source], cwd=str(REPO_ROOT), env=minimal_env(),
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return proc.stdout.strip().splitlines()[-1]


def test_registering_imports_no_backend():
    out = _child("import sys, mace.codes as c; assert 'qe' in c.names(); "
                 "print('modules:' + ','.join(sorted(m for m in sys.modules if m.startswith('mace.codes.'))))")
    assert out.startswith("modules:") and "mace.codes.qe" not in out, out                  # CODES §6 G1


# --- 6. startup ---------------------------------------------------------------------------------------------

def test_mace_help_imports_no_codes_module(tmp_path):
    proc, entries, _ = run_importtime([MACE_CLI, "--help"], tmp_path / "cwd", make_env(tmp_path))
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert entries                                                           # importtime lines were parsed
    hits = sorted({n for n, _ in entries if n == "mace.codes" or n.startswith("mace.codes.")})
    assert hits == [], hits                                                  # QE.md PQ-H1a row; CODES §10.4


def test_importing_cli_is_free():
    out = _child("import sys, mace.codes; before = set(sys.modules); import mace.codes.cli; "
                 "print(','.join(sorted(m for m in set(sys.modules) - before if m.startswith('mace'))))")
    assert out.split(",") == ["mace.codes.cli"], out                     # no mace.codes.schema (CODES §10.4)


# --- 7. errors ----------------------------------------------------------------------------------------------

def test_unknown_code():
    with pytest.raises(codes.UnknownCode) as exc:
        cli.specs("nope", "SP")
    assert str(exc.value).startswith("unknown code 'nope' (known: crystal, qe"), str(exc.value)    # CODES §6 G2


def test_unavailable_code(monkeypatch):
    import dataclasses
    broken = dataclasses.replace(codes.entry("qe"), target="mace.codes.qe.no_such_module:QEBackend")
    monkeypatch.setitem(codes._ENTRIES, "qe", broken)
    monkeypatch.delitem(codes._INSTANCES, "qe", raising=False)
    with pytest.raises(codes.CodeUnavailable) as want:
        codes.get("qe")
    with pytest.raises(codes.CodeUnavailable) as got:
        cli.specs("qe", "SP", method_class="dft")
    assert got.value.reason == want.value.reason and got.value.reason.startswith("QE ")            # CODES §6 G1
