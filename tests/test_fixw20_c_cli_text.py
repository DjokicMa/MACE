"""FIX-W20C: CRYSTAL CLI texts. The FREQ IR-method menu marks its real default, 3 (CPHF), and no longer calls
Berry phase the default (AUD-CRY-TIERS P11, §6 (a) 6). The cif2d12 settings summary says the dimensionality as its
menu does, "3D (bulk): CRYSTAL" (the UX-CRY carry; d12_interactive.DIMENSIONALITY_SHOWN)."""
import re

import pytest

from helpers import REPO_ROOT

FREQ = REPO_ROOT / "mace" / "codes" / "crystal" / "d12" / "d12_calc_freq.py"


def test_the_ir_method_menu_marks_its_real_default():
    src = FREQ.read_text(encoding="utf-8")
    assert "INTPOL - default" not in src
    berry = re.findall(r'print\("1: Berry phase \(INTPOL\)"\)', src)
    cphf = re.findall(r'print\("3: CPHF/CPKS \(INTCPHF - most accurate, default\)"\)', src)
    reads = re.findall(r'_read_choice\("\\nSelect method \(1-3\) \[3\]: ", \("1", "2", "3"\), "3"\)', src)
    assert len(berry) == len(cphf) == len(reads) == 3, (len(berry), len(cphf), len(reads))


@pytest.mark.parametrize("dim, shown", [("CRYSTAL", "3D (bulk): CRYSTAL"), ("SLAB", "2D (slab): SLAB"),
                                        ("POLYMER", "1D (polymer): POLYMER"),
                                        ("MOLECULE", "0D (molecule): MOLECULE"), (None, "3D (bulk): CRYSTAL")])
def test_the_settings_summary_says_the_dimensionality_as_its_menu(dim, shown, capsys):
    from mace.codes.crystal.d12 import NewCifToD12 as N
    from mace.codes.crystal.d12.d12_interactive import DIMENSIONALITY_SHOWN
    options = {"method": "DFT", "dft_functional": "PBE"}
    if dim is not None:
        options["dimensionality"] = dim
    N.print_summary(options)
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("Dimensionality:")]
    assert lines == ["Dimensionality: " + shown]
    assert shown in DIMENSIONALITY_SHOWN.values()


def test_opt2d12_names_the_same_table():
    src = (REPO_ROOT / "mace" / "codes" / "crystal" / "d12" / "CRYSTALOptToD12.py").read_text(encoding="utf-8")
    assert 'ui.info(f"  Dimensionality: {DIMENSIONALITY_SHOWN.get(dim, dim)}")' in src
