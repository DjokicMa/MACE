"""FIX-W20 group E, Q4a (round 70 Q4 (a)): phonopy/generate without a dim runs opt2d12's automatic supercell (no
--dim, the CLI's default: each lattice vector at least d12_calc_phonopy.SUGGESTED_LENGTH); a typed size is passed
as before and a malformed one is refused."""
from pathlib import Path

import pytest

from mace.gui import phonopy_routes as R


class St:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def resolve(self, rel, must_exist=True):
        p = (self.root / rel).resolve()
        if p != self.root and self.root not in p.parents:
            raise PermissionError("outside the served directory")
        return p


def test_no_dim_is_the_automatic_supercell(tmp_path):
    (tmp_path / "parent.out").write_text("")
    st = St(tmp_path)
    argv, _, _ = R.generate_argv(st, {"parent": "parent.out"})
    assert "--dim" not in argv and argv[argv.index("--non-interactive") + 1:] == ["--pm", "auto"], argv
    argv, _, _ = R.generate_argv(st, {"parent": "parent.out", "dim": "  "})
    assert "--dim" not in argv, argv
    argv, _, _ = R.generate_argv(st, {"parent": "parent.out", "dim": "3 3 2"})
    assert argv[argv.index("--dim"):argv.index("--dim") + 4] == ["--dim", "3", "3", "2"], argv
    for bad in ("2 2", "a b c", "2 2 2 2"):
        with pytest.raises(R.PhonopyRouteError):
            R.generate_argv(st, {"parent": "parent.out", "dim": bad})


def test_the_cli_default_is_the_one_the_gui_names():
    from mace.codes.crystal.d12 import d12_calc_phonopy as P
    js = (Path(R.__file__).parent / "static" / "js" / "setup" / "modules.js").read_text(encoding="utf-8")
    assert P.SUGGESTED_LENGTH == 10.0
    assert "Default Automatic (each lattice vector ≥ %g Å) · MACE" % P.SUGGESTED_LENGTH in js
