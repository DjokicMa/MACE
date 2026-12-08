"""A magnetic Quantum ESPRESSO cell stores the group of the cell as run (U-385, EXT-08).

NiO AFM names its two nickel sites Ni1 and Ni2 with opposite starting magnetizations ("Starting magnetic structure":
Ni1 0.094, Ni2 -0.094) and pw.x finds "12 Sym. Ops., with inversion" (R-3m, 166); spglib was given element numbers
only, so the two sites were one species and the cell was stored as Fm-3m (225). Two labels of one element are now kept
apart only when their starting magnetization differs; labels without a moment (or with equal ones) stay one species.
Independent source: pw.x's own operation count, read here from the output.
"""
import lzma
import re
import shutil
import sqlite3

import pytest

from test_value_parity_routes import REPO_ROOT, cli

pytest.importorskip("spglib")

QE = REPO_ROOT / "tests" / "data" / "qe"
SUITE = REPO_ROOT / "examples" / "suite" / "qe" / "2-dense-3d"
DIAMOND = SUITE / "diamond" / "SP" / "diamond_dft_qe_sp_HSE06-D3_pdnc04.pwi"


def _copy(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        if p.name.endswith(".xz"):
            (dst / p.name[:-3]).write_bytes(lzma.decompress(p.read_bytes()))
        elif p.is_file():
            shutil.copyfile(p, dst / p.name)
    return dst


def _stored(tmp_path, folder):
    db = tmp_path / (folder.name + ".db")
    cli(tmp_path, "analyze", "--extract-properties", folder, "--db-path", db)
    with sqlite3.connect(str(db)) as conn:
        return dict(conn.execute("SELECT property_name, property_value FROM properties "
                                 "WHERE property_name IN ('space_group_number', 'qe_sym_ops')").fetchall())


def _read(folder):
    """The reader's own extraction of a test fixture (no sidecar or pseudopotentials beside it to build from)."""
    from mace.codes.qe import read
    return read.extract(next(folder.glob("*.pwo")), "m", "c")


def _pw_ops(folder):
    text = next(folder.glob("*.pwo")).read_text()
    return int(re.search(r"^\s+(\d+) Sym\. Ops\.", text, re.M).group(1))


@pytest.mark.parametrize("src", [QE / "F11_nio_afm_72", QE / "F11_nio_afm_741", SUITE / "NiO" / "SP"],
                         ids=["F11_72", "F11_741", "suite_NiO_SP"])
def test_nio_afm_stores_r3m(tmp_path, src):
    folder = _copy(src, tmp_path / src.name)
    assert _pw_ops(folder) == 12
    got = _stored(tmp_path, folder) if src.parent.name != "qe" else _read(folder)
    assert (got["space_group_number"], got["qe_sym_ops"]) == (166, 12)


@pytest.mark.parametrize("src, sg", [(QE / "F10_fe_bcc_fm", 229), (SUITE / "diamond" / "SP", 227)],
                         ids=["F10_fe_bcc_fm", "suite_diamond_SP"])
def test_one_label_per_element_is_unchanged(tmp_path, src, sg):
    folder = _copy(src, tmp_path / src.name)
    got = _stored(tmp_path, folder) if src.parent.name != "qe" else _read(folder)
    assert got["space_group_number"] == sg


def _two_carbon_labels(tmp_path, mags):
    """The suite's diamond input with its two atoms named C1 and C2 and the given starting magnetizations."""
    text = DIAMOND.read_text()
    text = text.replace("  starting_magnetization(1) = 0.1\n", "".join(
        f"  starting_magnetization({i}) = {m}\n" for i, m in enumerate(mags, 1) if m is not None))
    if not any(m is not None for m in mags):
        text = text.replace("  nspin = 2\n", "")
    text = text.replace("  ntyp = 1\n", "  ntyp = 2\n")
    text = text.replace("  C 12.011000 C_std.upf\n", "  C1 12.011000 C_std.upf\n  C2 12.011000 C_std.upf\n")
    text = text.replace("  C 0.75 0.75 0.75\n  C 0.5 0.5 0.5\n", "  C1 0.75 0.75 0.75\n  C2 0.5 0.5 0.5\n")
    p = tmp_path / "diamond_c1_c2.pwi"
    p.write_text(text)
    return p


@pytest.mark.parametrize("mags, sg", [((None, None), 227), ((0.1, 0.1), 227), ((0.1, -0.1), 216)],
                         ids=["no_moment", "equal_moments", "opposite_moments"])
def test_a_labeled_cell_is_split_only_by_its_moments(tmp_path, mags, sg):
    """The input is parsed by the reader's own parse_input and its cell given to the reader's group function
    with the starting magnetizations it reads, as the extraction does for a run whose geometry is its input."""
    from mace.codes.qe import read
    inp = read.parse_input(_two_carbon_labels(tmp_path, mags))
    assert inp.refusal is None and list(inp.labels) == ["C1", "C2"]
    space, layer = read._spglib_groups(inp.labels, inp.positions_A, inp.cell_A, inp.pbc,
                                       read.starting_magnetizations(inp, ""))
    assert (space, layer) == (sg, None)


def test_the_starting_magnetizations_come_from_the_input_else_the_output():
    from mace.codes.qe import read
    text = (QE / "F11_nio_afm_72" / "F11_nio_afm_72.pwo").read_text()
    assert read.starting_magnetizations(None, text) == {"Ni1": 0.094, "Ni2": -0.094, "O": 0.0}
    inp = read.parse_input(QE / "F11_nio_afm_741" / "F11_nio_afm_741.pwi")
    got = read.starting_magnetizations(inp, "")
    assert got["Ni1"] == -got["Ni2"] != 0 and got.get("O", 0.0) == 0.0
