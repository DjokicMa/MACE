# What to cite

MACE prepares, runs and analyzes calculations that other programs and
methods carry out. Cite MACE itself ([README](../README.md#citation)), and
then the work your results depend on. The list below names the references
for everything MACE runs or bundles; cite the ones you used.

## Always

- **CRYSTAL23**, for every CRYSTAL calculation: A. Erba, J. K. Desmarais, S.
  Casassa, B. Civalleri, L. Donà, I. J. Bush, B. Searle, L. Maschio, L.
  Edith-Daga, A. Cossard, C. Ribaldone, E. Ascrizzi, N. L. Marana, J.-P.
  Flament and B. Kirtman, CRYSTAL23: A Program for Computational Solid State
  Physics and Chemistry, J. Chem. Theory Comput. 19, 6891 (2023),
  doi:10.1021/acs.jctc.2c00958.
- **Basis sets and functionals**: the papers of the basis set family and the
  functional you chose (the pob-TZVP and pob-TZVP-rev2 references are in
  [Crystal_d12/README.md](../mace/codes/crystal/d12/README.md) and
  [Crystal_d12/basis_sets/PROVENANCE.md](../mace/codes/crystal/d12/basis_sets/PROVENANCE.md)).

## Quantum ESPRESSO and LAMMPS

- **Quantum ESPRESSO** (`pw.x`, as each output asks): P. Giannozzi et al., J.
  Phys.: Condens. Matter 21, 395502 (2009); P. Giannozzi et al., J. Phys.:
  Condens. Matter 29, 465901 (2017); P. Giannozzi et al., J. Chem. Phys. 152,
  154105 (2020) (<https://www.quantum-espresso.org/quote>).
- **PseudoDojo** (the bundled pseudopotential tables): M. J. van Setten et
  al., Comput. Phys. Commun. 226, 39 (2018), doi:10.1016/j.cpc.2018.01.012,
  and D. R. Hamann, Phys. Rev. B 88, 085117 (2013),
  doi:10.1103/PhysRevB.88.085117.
- **LAMMPS**: LAMMPS - A flexible simulation tool for particle-based
  materials modeling at the atomic, meso, and continuum scales, Comp. Phys.
  Comm. 271, 108171 (2022), doi:10.1016/j.cpc.2021.108171.
- **UFF**: A. K. Rappé, C. J. Casewit, K. S. Colwell, W. A. Goddard III and
  W. M. Skiff, J. Am. Chem. Soc. 114, 10024 (1992), doi:10.1021/ja00051a040.
- **UFF4MOF**: M. A. Addicoat, N. Vankova, I. F. Akter and T. Heine, J. Chem.
  Theory Comput. 10, 880 (2014), doi:10.1021/ct400952t; D. E. Coupry, M. A.
  Addicoat and T. Heine, J. Chem. Theory Comput. 12, 5215 (2016),
  doi:10.1021/acs.jctc.6b00664.

The licenses of Quantum ESPRESSO, LAMMPS and PseudoDojo are in
[QE.md](QE.md#licenses-and-citations) and
[LAMMPS.md](LAMMPS.md#licenses-and-citations).

## Band paths, symmetry and structures

- **SeeK-path** (the band and phonon k-paths of 3D cells): Y. Hinuma, G.
  Pizzi, Y. Kumagai, F. Oba and I. Tanaka, Band structure diagram paths based
  on crystallography, Comput. Mater. Sci. 128, 140 (2017),
  doi:10.1016/j.commatsci.2016.10.015.
- **spglib** (space groups in the deck generators and the GUI): A. Togo, K.
  Shinohara and I. Tanaka, Spglib: a software library for crystal symmetry
  search, Sci. Technol. Adv. Mater.: Methods 4, 2384822 (2024),
  doi:10.1080/27660400.2024.2384822.
- **ASE** (structure reading and writing): A. H. Larsen et al., The atomic
  simulation environment - a Python library for working with atoms, J. Phys.:
  Condens. Matter 29, 273002 (2017), doi:10.1088/1361-648X/aa680e.

## Phonons (phonopy)

- **phonopy**: A. Togo, L. Chaput, T. Tadano and I. Tanaka, Implementation
  strategies in phonopy and phono3py, J. Phys.: Condens. Matter 35, 353001
  (2023), doi:10.1088/1361-648X/acd831; and A. Togo and I. Tanaka, First
  principles phonon calculations in materials science, Scr. Mater. 108, 1
  (2015), doi:10.1016/j.scriptamat.2015.07.021.

## Point defects (`mace defects`)

- **Image-charge correction**: G. Makov and M. C. Payne, Periodic boundary
  conditions in ab initio calculations, Phys. Rev. B 51, 4014 (1995),
  doi:10.1103/PhysRevB.51.4014.
- **Its scaling**: S. Lany and A. Zunger, Assessment of correction methods
  for the band-gap problem and for finite-size effects in supercell defect
  calculations: Case studies for ZnO and GaAs, Phys. Rev. B 78, 235104
  (2008), doi:10.1103/PhysRevB.78.235104.

## Starting geometries (`mace preopt`, the GUI's Clean)

A pre-optimized geometry is only a starting point that CRYSTAL optimizes
again, but cite the method that made it: GFN-FF and the xtb program, or the
ML potential (MACE-MPA-0 or CHGNet) and its training data. The references
are in [preopt.md](preopt.md#citations); the CLI prints the one for the
method it ran, and the GUI's **Copy Citation** copies it.

## Topology (`mace analyze topology`, the GUI's Topology tab)

- **RCSR**, whose net symbols and bundled list of 3-periodic nets identify
  the topology: M. O'Keeffe, M. A. Peskov, S. J. Ramsden and O. M. Yaghi, The
  Reticular Chemistry Structure Resource (RCSR) Database of, and Symbols for,
  Crystal Nets, Acc. Chem. Res. 41, 1782 (2008), doi:10.1021/ar800124u.

## The Builder (mace build, the GUI's Build menu)

Every structure the Builder makes lists its kind's citations in its build
record (`mace build show`, the GUI's Build tab). The references of the kinds
that cite one:

- **PORMAKE** (the framework kinds): S. Lee, B. Kim, H. Cho, H. Lee, S. Y.
  Lee, E. S. Cho and J. Kim, ACS Appl. Mater. Interfaces 13, 23647 (2021),
  doi:10.1021/acsami.1c02471. Its block library draws on **ToBaCCo**: Y. J.
  Colón, D. A. Gómez-Gualdrón and R. Q. Snurr, Cryst. Growth Des. 17, 5801
  (2017), doi:10.1021/acs.cgd.7b00848; and on **CoRE MOF 2019**: Y. G. Chung
  et al., J. Chem. Eng. Data 64, 5985 (2019), doi:10.1021/acs.jced.9b00835,
  and the dataset, Computation-Ready Experimental Metal-Organic Framework
  (CoRE MOF) 2019 Dataset (Zenodo, 2019), doi:10.5281/zenodo.3370144.
- **RCSR** (the nets of the framework and topology kinds): M. O'Keeffe, M. A.
  Peskov, S. J. Ramsden and O. M. Yaghi, Acc. Chem. Res. 41, 1782 (2008),
  doi:10.1021/ar800124u.
- **EPINET** (the non-commercial opt-in nets): Acta Cryst. A 65, 81-108
  (2009), doi:10.1107/S0108767308040592; Solid State Sci. 8, 740-752 (2006),
  doi:10.1016/j.solidstatesciences.2006.04.001.
- **CrystalNets.jl**: L. Zoubritzky and F.-X. Coudert, CrystalNets.jl:
  Identification of Crystal Topologies, SciPost Chem. 1, 005 (2022),
  doi:10.21468/SciPostChem.1.2.005.
- **PyXtal** (random symmetric and molecular crystals): S. Fredericks et al.,
  Comput. Phys. Commun. 261, 107810 (2021), doi:10.1016/j.cpc.2020.107810.
- **MatterGen** (generated crystals): C. Zeni et al., Nature (2025),
  doi:10.1038/s41586-025-08628-5.
- **OQMD** (fetched crystals): J. E. Saal, S. Kirklin, M. Aykol, B. Meredig
  and C. Wolverton, Materials Design and Discovery with High-Throughput
  Density Functional Theory: The Open Quantum Materials Database (OQMD), JOM
  65, 1501-1509 (2013), doi:10.1007/s11837-013-0755-4; and S. Kirklin, J. E.
  Saal, B. Meredig, A. Thompson, J. W. Doak, M. Aykol, S. Rühl and C.
  Wolverton, The Open Quantum Materials Database (OQMD): assessing the
  accuracy of DFT formation energies, npj Comput. Mater. 1, 15010 (2015),
  doi:10.1038/npjcompumats.2015.10.
- **The Materials Project** (fetched crystals): A. Jain, S. P. Ong, G.
  Hautier, W. Chen, W. D. Richards, S. Dacek, S. Cholia, D. Gunter, D.
  Skinner, G. Ceder and K. A. Persson, Commentary: The Materials Project: A
  materials genome approach to accelerating materials innovation, APL
  Materials 1, 011002 (2013), doi:10.1063/1.4812323.
- **PDB2PQR and PROPKA** (protonation): E. Jurrus et al., Improvements to the
  APBS biomolecular solvation software suite, Protein Sci. 27, 112-128
  (2018); T. J. Dolinsky et al., PDB2PQR: expanding and upgrading automated
  preparation of biomolecular structures for molecular simulations, Nucleic
  Acids Res. 35, W522-W525 (2007); C. R. Søndergaard, M. H. M. Olsson, M.
  Rostkowski and J. H. Jensen, Improved Treatment of Ligands and Coupling
  Effects in Empirical Calculation and Rationalization of pKa Values, J. Chem.
  Theory Comput. 7, 2284-2295 (2011); and M. H. M. Olsson, C. R.
  Søndergaard, M. Rostkowski and J. H. Jensen, PROPKA3: consistent treatment
  of internal and surface residues in empirical pKa predictions, J. Chem.
  Theory Comput. 7, 525-537 (2011).
- **The fiber models** of DNA or RNA Helix (shipped with MACE): S. Arnott,
  D. W. L. Hukins, S. D. Dover, W. Fuller and A. R. Hodgson, J. Mol. Biol.
  81, 107-122 (1973); W. Fuller, M. H. F. Wilkins, H. R. Wilson, L. D.
  Hamilton and S. Arnott, J. Mol. Biol. 12, 60 (1965); S. Arnott, P. J.
  Campbell Smith and R. Chandrasekaran, Handbook of Biochemistry and Molecular
  Biology, 3rd ed., Nucleic Acids vol. II, 411-422 (CRC Press, 1976); the
  tables as AmberClassic's `src/nabc/fd_helix.c` holds them (Copyright (c)
  2018 David A. Case, BSD-2-Clause).
- **3DNA** (DNA or RNA Helix (3DNA fiber)): X.-J. Lu and W. K. Olson, Nucleic
  Acids Res. 31, 5108-5121 (2003); and X.-J. Lu and W. K. Olson, Nat. Protoc.
  3, 1213-1227 (2008).

## The GUI's 3D views

- **3Dmol.js**: N. Rego and D. Koes, 3Dmol.js: molecular visualization with
  WebGL, Bioinformatics 31, 1322 (2015), doi:10.1093/bioinformatics/btu829.

The licenses of the code and data MACE ships (3Dmol.js, the Lucide icons, the
element colors, the RCSR nets, the fiber models) and of the optional software
and data the Builder uses are listed in the [README](../README.md#license).
