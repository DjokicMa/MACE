Three plain CPHF runs of CRYSTAL23 (public 1.0.1, October 2022), made 2026-11-25 to see which components of
the polarizability and dielectric tensor CRYSTAL prints for a hexagonal, a tetragonal and an orthorhombic
crystal (tests/test_uxr2_b_cphf_tensor.py; mace.elastic.tensor.cphf_fill).

Each run: `mace convert --cif_dir cif --batch --options_file cfg_SP.json` (calculation type SP), `mace run -n 8`
of the SP deck, `mace opt2d12 --out-file <SP>.out --calc-type CPHF --non-interactive`, `mace run -n 8` of the
CPHF deck. The parent is an SP: CPHF is computed at the input geometry, so the strained cells keep their
strain. Method: the suite's hBN recipe (examples/gui/build_suite.py convert_from_cif): HSEsol-3c with its
SOLDEF2MSVP basis, spin-polarized, TOLINTEG 8 8 8 9 24, TOLDEE 8; 8 MPI processes.

  file              crystal                                   fields applied   components printed   CRYSTAL's principal eps
  hbn_cphf.out      bulk hBN, P6_3/mmc (194), as              X, Z             XX 4.1659, ZZ 2.3495  4.165872 4.165872 2.349501
                    examples/gui/structures/hBN.cif
  mgo_tet_cphf.out  MgO with c = 1.05 a: I4/mmm (139)         X, Z             XX 2.8395, ZZ 2.9349  2.839485 2.839485 2.934895
  mgo_ort_cphf.out  MgO with a, 1.03 a, 1.06 a: Fmmm (69)     X, Y, Z          XX 2.8382, YY 2.8932, 2.838239 2.893167 2.949480
                                                                               ZZ 2.9495

Redacted: the last line of each output (the job script's "scratch: removed ..." line) named the scratch folder
of the run; it reads /mnt/scratch/user/scr/... (tests/data/README.md). Every other character is as CRYSTAL and
the job script wrote it.

The options file (the same for the three, "name" being hBN, MgO_tet, MgO_ort):
{"version": "1.0", "type": "d12_configuration", "configuration": {"name": "<name>", "calculation_type": "SP", "optimization_type": "FULLOPTG", "method": "DFT", "functional": "HSESOL3C", "is_3c_method": true, "dispersion": false, "basis_set": "SOLDEF2MSVP", "basis_set_type": "INTERNAL", "dft_grid": null, "tolerances": {"TOLINTEG": "8 8 8 9 24", "TOLDEE": 8}, "optimization_settings": {"toldeg": 0.0003, "toldex": 0.0012, "toldee": 7, "maxcycle": 800}, "scf_settings": {"method": "DIIS", "maxcycle": 800, "fmixing": 30}, "spin_polarized": true}}

==================== hbn_cphf.out
-- the CIF
data_hBN
_chemical_name_common 'hBN'
_cell_length_a 2.5040
_cell_length_b 2.5040
_cell_length_c 6.6610
_cell_angle_alpha 90.00
_cell_angle_beta 90.00
_cell_angle_gamma 120.00
_symmetry_space_group_name_H-M 'P 63/m m c'
_symmetry_Int_Tables_number 194

loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
B1 B 0.3333333333 0.6666666667 0.2500000000 1.0
N2 N 0.3333333333 0.6666666667 0.7500000000 1.0
-- the CPHF deck (opt2d12 from the SP output)
hBN_CRYSTAL_SP_symm_HSESOL3C_SOLDEF2MSVP_cphf_HSESOL3C_optimized
CRYSTAL
0 0 0
194
2.50400000 6.66100000
2
5 3.333333333333E-01 -3.333333333333E-01 2.500000000000E-01 Biso 1.000000 B
7 3.333333333333E-01 -3.333333333333E-01 -2.500000000000E-01 Biso 1.000000 N
CPHF
END
BASISSET
SOLDEF2MSVP
DFT
SPIN
HSESOL3C
XLGRID
ENDDFT
TOLINTEG
8 8 8 9 24
TOLDEE
8
SHRINK
15 30
SCFDIR
MAXCYCLE
800
FMIXING
30
DIIS
HISTDIIS
100
PPAN
END

==================== mgo_tet_cphf.out
-- the CIF
data_MgO_tet
_chemical_name_common 'MgO strained: c = 1.05 a (from Fm-3m, a 4.2120)'
_cell_length_a 2.9783
_cell_length_b 2.9783
_cell_length_c 4.4226
_cell_angle_alpha 90.00
_cell_angle_beta 90.00
_cell_angle_gamma 90.00
_symmetry_space_group_name_H-M 'I 4/m m m'
_symmetry_Int_Tables_number 139

loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Mg1 Mg 0.0000000000 0.0000000000 0.0000000000 1.0
O2 O 0.0000000000 0.0000000000 0.5000000000 1.0
-- the CPHF deck (opt2d12 from the SP output)
MgO_tet_CRYSTAL_SP_symm_HSESOL3C_SOLDEF2MSVP_cphf_HSESOL3C_optimized
CRYSTAL
0 0 0
139
2.97830000 4.42260000
2
12 0.000000000000E+00 0.000000000000E+00 0.000000000000E+00 Biso 1.000000 Mg
8 -5.000000000000E-01 -5.000000000000E-01 -1.110223024625E-16 Biso 1.000000 O
CPHF
END
BASISSET
SOLDEF2MSVP
DFT
SPIN
HSESOL3C
XLGRID
ENDDFT
TOLINTEG
8 8 8 9 24
TOLDEE
8
SHRINK
15 30
SCFDIR
MAXCYCLE
800
FMIXING
30
DIIS
HISTDIIS
100
PPAN
END

==================== mgo_ort_cphf.out
-- the CIF
data_MgO_ort
_chemical_name_common 'MgO strained: a, 1.03 a, 1.06 a (from Fm-3m, a 4.2120)'
_cell_length_a 4.2120
_cell_length_b 4.3384
_cell_length_c 4.4647
_cell_angle_alpha 90.00
_cell_angle_beta 90.00
_cell_angle_gamma 90.00
_symmetry_space_group_name_H-M 'F m m m'
_symmetry_Int_Tables_number 69

loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Mg1 Mg 0.0000000000 0.0000000000 0.0000000000 1.0
O2 O 0.0000000000 0.0000000000 0.5000000000 1.0
-- the CPHF deck (opt2d12 from the SP output)
MgO_ort_CRYSTAL_SP_symm_HSESOL3C_SOLDEF2MSVP_cphf_HSESOL3C_optimized
CRYSTAL
0 0 0
69
4.21200000 4.33840000 4.46470000
2
12 0.000000000000E+00 0.000000000000E+00 0.000000000000E+00 Biso 1.000000 Mg
8 -5.000000000000E-01 -5.000000000000E-01 5.000000000000E-01 Biso 1.000000 O
CPHF
END
BASISSET
SOLDEF2MSVP
DFT
SPIN
HSESOL3C
XLGRID
ENDDFT
TOLINTEG
8 8 8 9 24
TOLDEE
8
SHRINK
10 20
SCFDIR
MAXCYCLE
800
FMIXING
30
DIIS
HISTDIIS
100
PPAN
END
