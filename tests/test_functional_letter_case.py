"""A functional written in another letter case, or with blanks around it, gives the input of the name as MACE spells it.

CRYSTAL reads its keywords in any case, but the deck writers look a name up as MACE spells it. "uhf" was written as a
functional inside a DFT block, "hse3c" lost the method's own basis set and "pbesol" was written instead of PBESOLXC.
"""
import json
import shutil
import subprocess
import sys

import pytest

import test_legacy_plan_functionals as legacy
from conftest import REPO_ROOT
from mace.codes.crystal.d12 import d12_constants as K
from mace.codes.crystal.d12.d12_config import config_to_cif_options

SI = REPO_ROOT / "examples" / "gui" / "outputs" / "Si_sp.out"
MGO = REPO_ROOT / "examples" / "gui" / "structures" / "MgO.cif"
NAMES = list(dict.fromkeys(f for c in K.FUNCTIONAL_CATEGORIES.values() for f in c["functionals"]))
NAMES += [f"{f}-D3" for f in NAMES if f in K.D3_FUNCTIONALS]


def _spellings(name):
    return [name.lower(), name.upper(), name.swapcase(), f" {name} "]


@pytest.mark.parametrize("name", NAMES)
def test_every_functional_mace_lists_is_known_in_any_case(name):
    for spelled in [name, *_spellings(name)]:
        assert K.functional_spelling(spelled) == name
        assert K.normalize_functional(spelled) == (name, None)
        cfg = {"functional": spelled, "method_modifications": {"new_functional": spelled}}
        assert K.normalize_config_functionals(cfg) == ([], [])
        assert cfg == {"functional": name, "method_modifications": {"new_functional": name}}


@pytest.mark.parametrize("other", ["NOPE", "nope-d3", "", None, 7])
def test_a_name_mace_does_not_know_is_left_as_written(other):
    assert K.functional_spelling(other) == other


@pytest.mark.parametrize("key", ["functional", "dft_functional"])
def test_an_options_file_names_its_functional_in_any_case(key):
    base = {"calculation_type": "SP", "method": "DFT", "basis_set": "STO-3G"}
    for name in ("PBESOL", "HSE06", "r2SCAN", "CAM-B3LYP"):
        want = config_to_cif_options({**base, key: name})
        assert want["dft_functional"] == name
        for spelled in _spellings(name):
            assert config_to_cif_options({**base, key: spelled}) == want
            mods = config_to_cif_options({**base, key: "PBE", "method_modifications": {"functional": spelled}})
            assert mods["method_modifications"] == {"functional": name}


@pytest.mark.parametrize("name", ["RHF", "UHF", "HF3C", "HFSOL3C"])
def test_an_options_files_hartree_fock_method_in_any_case(name, capsys):
    base = {"calculation_type": "SP", "basis_set": "MINIX"}
    want = config_to_cif_options({**base, "method": "HF", "hf_method": name})
    assert want["hf_method"] == name
    for spelled in _spellings(name):
        assert config_to_cif_options({**base, "method": "HF", "hf_method": spelled}) == want
        capsys.readouterr()
        got = config_to_cif_options({**base, "method": "DFT", "dft_functional": spelled})
        assert got["method"] == "HF" and got["hf_method"] == name and "dft_functional" not in got
        assert f"{name} is a Hartree-Fock method" in capsys.readouterr().out


def test_setup_and_mcp_show_what_a_hartree_fock_name_was_read_as(capsys):
    from mace.gui.setup import problems_from
    config_to_cif_options({"calculation_type": "SP", "method": "DFT", "dft_functional": "uhf", "basis_set": "STO-3G"})
    config_to_cif_options({"calculation_type": "SP", "method": "HF", "basis_set": "STO-3G"})
    first, second = problems_from(capsys.readouterr().out)
    assert first["severity"] == second["severity"] == "info"
    assert "UHF is a Hartree-Fock method" in first["message"] and "names HF without RHF or UHF" in second["message"]


def _deck(tmp_path, tool, name, tag, **more):
    d = tmp_path / tag
    d.mkdir()
    if tool == "opt2d12":
        cfg = {"calculation_type": "SP", "inherit_settings": True, "functional": name, **more}
        args = ["opt2d12", "--out-file", str(SI), "--config-file", "c.json", "--non-interactive", "--output-dir", str(d)]
    else:
        pytest.importorskip("ase")         # mace convert reads a CIF with it
        cfg = {"calculation_type": "SP", "method": "DFT", "basis_set": "STO-3G", "dft_functional": name,
               **more}
        shutil.copyfile(MGO, d / "MgO.cif")
        args = ["convert", "--batch", "--options-file", "c.json", "--cif-dir", str(d), "--output-dir", str(d)]
    (d / "c.json").write_text(json.dumps(cfg))
    p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", *args], cwd=d, capture_output=True,
                       text=True, timeout=600)
    (deck,) = d.glob("*.d12") or [None]
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    return [ln.rstrip() for ln in deck.read_text().splitlines()[1:]]         # without the title


@pytest.mark.parametrize("tool", ["opt2d12", "convert"])
@pytest.mark.parametrize("spelled,name,has,never", [
    ("uhf", "UHF", "UHF", "DFT"), ("pbesol", "PBESOL", "PBESOLXC", "pbesol"), ("Hse3c", "HSE3C", "HSE3C", "Hse3c"),
    (" wcgga ", "WCGGA", "EXCHANGE", "wcgga")])
def test_the_command_lines_write_the_same_input(tmp_path, tool, spelled, name, has, never):
    got = _deck(tmp_path, tool, spelled, "other")
    assert got == _deck(tmp_path, tool, name, "own")
    assert has in got and never not in got


@pytest.mark.parametrize("tool,flag", [("opt2d12", "dispersion"), ("convert", "use_dispersion")])
def test_dispersion_is_written_for_a_functional_in_any_case(tmp_path, tool, flag):
    """"pbe" with D3 on was written PBE without D3, an input CRYSTAL runs."""
    assert "PBE-D3" in _deck(tmp_path, tool, "pbe", "other", **{flag: True})


@pytest.mark.parametrize("key", ["new_functional", "custom_functional"])
def test_a_workflow_steps_functional_in_any_case(tmp_path, key):
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
    a, b = (legacy._cfg(tmp_path / d, {key: name}) for d, name in (("a", "uhf"), ("b", "UHF")))
    assert {k: a.get(k) for k in ("functional", "method_modifications")} == \
        {k: b.get(k) for k in ("functional", "method_modifications")}
    assert "uhf" not in json.dumps(a, default=str)


def _refusal(tmp_path, name, kind):
    from mace.workflow.spec import SpecError, load_spec
    shutil.copyfile(MGO, tmp_path / "MgO.cif")
    first, mods = {}, {"method_modifications": {"new_functional": name}}
    if kind == "first":
        first, mods = {"OPT_1": {"overrides": {"dft_functional": name}}}, {}
    spec = {"version": 1, "label": "x", "inputs": {"type": "cif", "files": ["MgO.cif"]}, "sequence": ["OPT", "SP"],
            "steps": {**first, "SP_2": {"overrides": {**mods, "dispersion_form": "D3ZERO"}}}}
    path = tmp_path / "s.json"
    path.write_text(json.dumps(spec))
    try:
        load_spec(path)
    except SpecError as e:
        return str(e)
    return None


@pytest.mark.parametrize("kind", ["first", "later"])
def test_a_specs_dispersion_check_knows_the_functional_in_any_case(tmp_path, kind):
    assert _refusal(tmp_path, "pbe", kind) is None
    want = _refusal(tmp_path, "mPW1PW91", kind)              # CRYSTAL23 does not run this form with it
    assert "D3(zero) with mPW1PW91" in want
    assert _refusal(tmp_path, "mpw1pw91", kind) == want
