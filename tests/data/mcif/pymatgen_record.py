"""The expected values of ``tests/test_fix_p3c_mcif_independent.py``, from pymatgen's own reader.

``pymatgen_NiO_afm.mcif`` and ``pymatgen_Cr_afm.mcif`` were written by pymatgen's ``CifWriter(structure,
write_magmoms=True)`` (their first line, "# generated using pymatgen"; pymatgen 2025.4.24): P1 cells with the
moment loop in the older ``_atom_site_moment_crystalaxis_*`` spelling, the NiO AFM-II cell of ``NiO_afm_R-3m.mcif``
expanded to its 12 sites and a two-site antiferromagnetic bcc Cr cell. They are not MACE's files, so the magnetic-CIF
reader is checked against a second writer and a second reader (V2).

Run ``python pymatgen_record.py <file.mcif> ...`` with pymatgen installed: each file's cell (a, b, c, alpha, beta,
gamma) and per site the element, the fractional position and the moment vector (muB) as pymatgen's ``CifParser``
reads them (``parse_structures(primitive=False)``). The test holds these lines as literals.
"""
import sys
import warnings


def main(paths):
    warnings.filterwarnings("ignore")
    from pymatgen.io.cif import CifParser
    for path in paths:
        s = CifParser(path).parse_structures(primitive=False)[0]
        print(path, [round(x, 8) for x in s.lattice.abc + s.lattice.angles])
        for site in s:
            m = site.properties.get("magmom")
            m = getattr(m, "moment", m)
            print("  ", site.specie.symbol, [round(float(f), 8) for f in site.frac_coords],
                  [round(float(v), 6) for v in m])


if __name__ == "__main__":
    main(sys.argv[1:])
