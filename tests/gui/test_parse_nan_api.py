"""A structure file whose cell or positions hold "nan" or "inf" is refused, and the GUI goes on.

spglib crashed the process that read such a cell (a segmentation fault), so opening one ended the GUI server. MACE's
own Open Structure wrote such a text for the stored chain and molecule of a pw.x or LAMMPS run
(tests/test_stored_lowdim_structure.py). Through the real `mace gui`: api/parse, the route a dropped file and Open
Structure use, and api/structure, a file of the folder."""
import pytest

import guiharness as H
import p4util as U

pytest.importorskip("ase")

NAN = "nan nan nan"
TEXTS = {"slab": f'2\nLattice="2.504 0 0 -1.252 2.1685 0 {NAN}" Properties=species:S:1:pos:R:3 pbc="T T F"\nB 0 1.4457 10\nN 1.252 0.7228 10\n',
         "chain": f'2\nLattice="2.46 0 0 {NAN} {NAN}" Properties=species:S:1:pos:R:3 pbc="T F F"\nC 0 0 0\nC 1.23 0.66 0\n',
         "molecule": f'2\nLattice="{NAN} {NAN} {NAN}" Properties=species:S:1:pos:R:3 pbc="F F F"\nC 0 0 0\nO 1.2 0 0\n',
         "atom": '2\nLattice="4 0 0 0 4 0 0 0 4" Properties=species:S:1:pos:R:3 pbc="T T T"\nC 0 0 0\nO nan 0 0\n'}
TEXTS.update({k + "_inf": t.replace("nan", "inf") for k, t in list(TEXTS.items())})
CIF = "data_x\n" + "".join(f"_cell_{k} {v}\n" for k, v in (
    ("length_a", "{}"), ("length_b", 4), ("length_c", 4), ("angle_alpha", 90), ("angle_beta", 90), ("angle_gamma", 90))) \
    + "loop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\nC1 C 0 0 0\n"
TEXTS.update({"cif": CIF.format("nan"), "cif_inf": CIF.format("inf")})
GOOD = '1\nLattice="4 0 0 0 4 0 0 0 4" Properties=species:S:1:pos:R:3 pbc="T T T"\nC 0 0 0\n'


@pytest.mark.parametrize("case", TEXTS)
def test_a_nan_in_a_dropped_structure_is_refused(tmp_path, case):
    root = tmp_path / "root"
    root.mkdir()
    name = "a.cif" if case.startswith("cif") else "a.xyz"
    (root / name).write_text(TEXTS[case])
    proc, base, _ = H.start_server(root, tmp_path / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_TEST_HOOKS="1")
    try:
        def parse(text, name="a.xyz"):
            return U.req(base, "api/parse?box=1", raw=text.encode(), headers={"X-File-Name": name})
        for st, _, r in (parse(TEXTS[case], name), U.req(base, "api/structure?path=" + name)):
            assert st == 400 and "the cell or the position of an atom is not a finite number" in r["error"], (st, r)
        assert parse(GOOD)[0] == 200 and proc.poll() is None          # the server still answers
    finally:
        proc.terminate()
        proc.wait(timeout=15)
