# MACE example suite

```
mace examples                 # the table below
mace examples hydrate         # unpack the compressed files
mace gui --dir examples/suite --open
```

Inputs and CRYSTAL23 outputs for five material archetypes across the calculation types, so the GUI's viewer and plots can be tried without running anything first. Folders: `<archetype>/<system>/<calculation type>/`.

Four entries cover every calculation type, one per dimensionality: diamond (3D), h-BN (2D), polyacetylene (1D) and EC (0D). Each starts from an OPT run; SP runs at the optimized geometry and every other calculation starts from that SP (its output for the d12 decks, its wavefunction for the properties runs), with the decks MACE writes (`mace opt2d12`, `mace opt2d3`). n/a marks only what CRYSTAL23 does not run for that dimensionality, with the manual page below. The other entries are extra examples.

| Archetype | System | OPT | SP | FREQ | BAND | DOSS | TRANSPORT | CHARGE+POTENTIAL | ORBITALS | COOP | XFAC | SPOLBP | PHONON_BAND | PHONON_DOS | ELASTIC | EOS | QHA | CPHF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Porous framework (zeolite/MOF/COF-like) | SOD | output | output | output | output | output | output | output | - | - | - | - | - | - | - | - | - | - |
| Dense 3D crystal | diamond | output | output | output | output | output | output | output | output | output | output | output | output | output | output | output | output | output |
| Dense 3D crystal | C1-RCSR-bcu-f | - | - | - | - | - | output | - | - | - | - | - | - | - | - | - | - | - |
| Dense 3D crystal | KNbO3 | - | - | - | - | - | - | - | - | - | - | output | - | - | - | - | - | - |
| 2D material / slab | hBN | output | output | output | output | output | output | output | output | output | output | output | output | output | output | n/a | output | output |
| 2D material / slab | graphene | output | output | n/a | output | output | output | output | - | - | - | - | - | - | - | - | - | - |
| 2D material / slab | 4LG_AA | output | - | - | - | output | - | - | - | - | - | - | - | - | - | - | - | - |
| 1D polymer | polyacetylene | output | output | output | output | output | output | output | output | output | output | output | output | output | output | n/a | output | output |
| 0D molecule | EC | output | output | output | n/a | n/a | n/a | output | output | n/a | n/a | output | n/a | output | n/a | n/a | n/a | output |

- `output`: a real CRYSTAL23 output is included
- `n/a`: CRYSTAL does not run it for this system, or gives no usable result (reason below)
- `-`: no example of this system here

## n/a

- hBN EOS, polyacetylene EOS: EOS scans the cell volume with volume-constrained optimizations (CRYSTAL23 manual, ch. 12, p.282), which CRYSTAL23 runs for 3D systems only (p.12: "Constant volume or pressure constrained geometry optimizations (3D only)"); probe runs of EOS on h-BN and polyacetylene stopped with "FOR EOS CALCULATION THE SYSTEM MUST BE 3D"
- graphene FREQ: no usable FREQ for this semimetal: without Fermi smearing its SCF oscillates (the FREQ run stopped with SCF ENDED - TOO MANY CYCLES at 200 cycles), and with smearing CRYSTAL23's analytic gradients, from which FREQCALC builds the Hessian, are not reliable for a conducting system (CRYSTAL23 manual, SMEAR, p.127). FREQ runs from smeared SPs (Broyden mixing) gave the E2g (G) mode at 235 cm-1 with SMEAR 0.005 and at -719 cm-1 with SMEAR 0.001, where graphene's is near 1580 cm-1, so no FREQ deck or output is shipped
- EC BAND: a molecule has no band structure (CRYSTAL23 manual, BAND: "does not run for molecules", p.309)
- EC DOSS: CRYSTAL computes no density of states for a molecule (CRYSTAL23 manual, DOSS: "do not run for molecules", p.320)
- EC TRANSPORT: BOLTZTRA's transport distribution function sums band velocities over the k points of the Brillouin zone (CRYSTAL23 manual, eq. 14.4, p.314), and a molecule has no bands (BAND: "does not run for molecules", p.309)
- EC COOP: CRYSTAL computes the bonding populations as it computes the density of states (CRYSTAL23 manual, COOP/COHP: "As with the calculation of the density of states", p.321; DOSS: "do not run for molecules", p.320); a probe run of COOP and COHP on EC stopped with "DOSS CALCULATION REQUEST FOR MOLECULE - FORBIDDEN"
- EC XFAC: the structure factors are those of a crystalline system over its reciprocal lattice vectors (CRYSTAL23 manual, XFAC, p.357); a probe run of XFAC on EC computed F(000) alone, the electron count
- EC PHONON_BAND: a phonon dispersion samples k points defined by a SCELPHONO supercell of a 1D, 2D or 3D periodic system (CRYSTAL23 manual, pp.232-233; SCELPHONO takes a 3D, 2D or 1D expansion matrix, p.73); CRYSTAL23 stops a MOLECULE at SCELPHONO (SUPERCELL OPTION NOT ALLOWED FOR MOLECULES)
- EC ELASTIC: elastic constants are strain derivatives along the periodic directions, and the elements of a non-periodic direction are null by definition (CRYSTAL23 manual, ch. 13, p.288): a molecule has none; a probe run of ELASTCON on EC stopped with "SYSTEM MUST BE PERIODIC FOR ELAPIEZO"
- EC EOS: EOS scans the cell volume with volume-constrained optimizations (CRYSTAL23 manual, ch. 12, p.282), which CRYSTAL23 runs for 3D systems only (p.12: "Constant volume or pressure constrained geometry optimizations (3D only)"); a molecule has no cell volume
- EC QHA: QHA fits phonon frequencies against the cell volume, relaxing the structure at each volume (CRYSTAL23 manual, sec. 9.2, p.253); it is generalized to 1D and 2D systems (p.14), not to molecules: a probe run of QHA on EC stopped with "ELASTIC OPTION NOT ALLOWED FOR MOLECULES"

## Database

`mace examples hydrate` also builds `materials.db` in this folder with MACE's own folder build (the GUI's Update from Folder, `mace analyze --extract-properties` with `--relative-paths`): every material and calculation above, their lineage, the outputs' own dates and the arrays the plots are drawn from, so the GUI's Database document can show a run whose files are not here. It is not committed: it is built on first use and again when this suite or the installed MACE version changes (`--rebuild-db` builds it again anyway, `--no-db` skips it). Its paths are relative to this folder, so a copy keeps every file: `mace examples copy DEST`, then `mace examples hydrate DEST`. A read-only install builds it in the user's data folder (`~/.local/share/mace/examples/materials.db`). In the GUI, Help › Open Example Database opens it.

## Magnetic orderings

Each `MAGNETIC/` folder holds one structure written in several starting magnetic orderings by `mace convert --magnetic-order antiferromagnetic --magnetic-pick all --magnetic-with-fm` (the manifest's `command`) and each ordering run as a single point by `mace run --track`: `<system>/magnetic_orderings.json` is the study file, `<system>/<ordering>/` the ordering's magnetic CIF, input and run. CRYSTAL's are in the archetype folders, the other codes' under their section's folder.

| Code | System | Ordering | E per formula unit (eV) | ΔE (meV per formula unit) | State reached | Kept the order set |
|---|---|---|---|---|---|---|
| CRYSTAL | NiO | FM | -43049.5484 | 102 | ferromagnetic | yes |
| CRYSTAL | NiO | AFM-1 | -43049.5310 | 119 | antiferromagnetic | yes |
| CRYSTAL | NiO | AFM-2 | -43049.6503 | 0 | antiferromagnetic | yes |
| Quantum ESPRESSO | NiO | FM | -5014.6653 | 265 | ferromagnetic | yes |
| Quantum ESPRESSO | NiO | AFM-1 | -5014.6249 | 306 | antiferromagnetic | yes |
| Quantum ESPRESSO | NiO | AFM-2 | -5014.9306 | 0 | antiferromagnetic | yes |
| Quantum ESPRESSO | NiO | NM | -5014.1561 | 775 | nonmagnetic | yes |
| CRYSTAL | CrI3 | FM | -52237.2617 | 0 | ferromagnetic | yes |
| CRYSTAL | CrI3 | AFM-1 | -52237.2289 | 33 | antiferromagnetic | yes |
| Quantum ESPRESSO | CrI3 | FM | -3479.5672 | 0 | ferromagnetic | yes |
| Quantum ESPRESSO | CrI3 | AFM-1 | -3479.5494 | 18 | antiferromagnetic | yes |

These are PBE (Quantum ESPRESSO) and HSEsol-3c or PBEsol0-3c (CRYSTAL) results of a few starting patterns in small cells; they are examples of the workflow, not a study of NiO or CrI₃.

CRYSTAL CrI3: CRYSTAL23's HSE-type screened exchange stops on the ferromagnetic state of this slab (DIIS NaN at cycle 5, then the ranks crash; the same deck converges with the global hybrid), so this example uses PBEsol0-3c for both orderings; NiO uses HSEsol-3c.

Below MACE's default method:

- Quantum ESPRESSO NiO: PBE, below MACE's default QE method (HSE06-D3(BJ)), as the NiO SP cell
- Quantum ESPRESSO CrI3: PBE, below MACE's default QE method (HSE06-D3(BJ)), as the NiO study

Quantum ESPRESSO's NiO SP cell (`qe/2-dense-3d/NiO/SP/`) starts from a magnetic CIF; `MAGNETIC/NiO/AFM-2` writes the same ordering from the plain CIF.

Rebuild with `python examples/gui/build_suite.py --magnetic /path/to/runs`.

## Quantum ESPRESSO

Quantum ESPRESSO examples, separate from the CRYSTAL ones above. Folders: `qe/<archetype>/<system>/<calculation type>/`, a variant in `<calculation type>-<variant>/`.

| Archetype | System | SP | OPT (atoms only) |
|---|---|---|---|
| Dense 3D crystal | diamond | output | output |
| Dense 3D crystal | NiO | output | - |
| 2D material / slab | hBN | output | output |
| 2D material / slab | graphene | output | - |
| 1D polymer | polyacetylene | output | output |
| 0D molecule | EC | output | output |

Each output is a real Quantum ESPRESSO run made by `mace run --track` or `mace submit --track` (each cell's note gives its MPI ranks and run time, its files' source the kind of machine) from the input beside it. MACE wrote the inputs with `mace convert --code qe --batch` from the archetype's own structure (the manifest's `input` gives the structure and the flags); written by hand: graphene SP. Each cell's `record` names its pseudopotentials and their checksums and the code version. In a run's output and sidecar the absolute folders it ran in read `<scratch>` (each such file's manifest note says so); nothing else is changed. Rebuild with `python examples/gui/build_suite.py --sections /path/to/runs`.

Below MACE's default method:

- NiO SP: PBE, below MACE's default QE method (HSE06-D3(BJ)): at the default this input has 189 k-points, 29 bands, two spins and a 12×12×12 exact-exchange mesh, and its first exact-exchange step did not finish in 25 minutes on 16 processes; the HSE06 run is planned for the 1.2.0 full release.

## LAMMPS

LAMMPS examples, separate from the CRYSTAL ones above. Folders: `lammps/<archetype>/<system>/<calculation type>/`, a variant in `<calculation type>-<variant>/`.

| Archetype | System | SP | OPT | MD |
|---|---|---|---|---|
| Porous framework (zeolite/MOF/COF-like) | SOD | output | output | output |
| Dense 3D crystal | diamond | output | output | output |
| 2D material / slab | hBN | output | output | output |
| 1D polymer | polyacetylene | output | output | output |
| 0D molecule | EC | output | output | output |

Each output is a real LAMMPS run made by `mace run --track` from the input beside it. MACE wrote the inputs with `mace convert --code lammps --batch` from the archetype's own structure (the manifest's `input` gives the structure and the flags). Each cell's `record` names its force field and the code version. In a run's output and sidecar the absolute folders it ran in read `<scratch>` (each such file's manifest note says so); nothing else is changed. Rebuild with `python examples/gui/build_suite.py --sections /path/to/runs`.

## Builder recipes

Folders: `builder/<family>/<recipe>/`.

| Family | Recipe | What it builds | Periodicity | Kinds | Needs |
|---|---|---|---|---|---|
| Cell | `cell/mgo-supercell` | MgO 2 × 2 × 2 supercell | 3D | `cell.supercell` | ase |
| Cell | `cell/mgo-001-slab` | MgO (001) slab, four layers, from the conventional cell | 2D | `cell.standardize`, `cell.slab` | ase, spglib |
| Cell | `cell/strained-diamond` | Diamond from its space group, strained 2 % in every direction | 3D | `crystal.build`, `cell.strain` | ase, spglib |
| Molecule | `molecule/ethylene-carbonate` | Ethylene carbonate from its SMILES | 0D | `molecule.from_smiles` | ase, rdkit |
| Molecule | `molecule/benzene-sketch` | Benzene from a drawn molfile | 0D | `molecule.sketch` | ase, rdkit |
| Fetch | `fetch/cod-mgo` | MgO from COD entry 1000053 (CC0) | 3D | `fetch.cod` | ase, cod, the network |
| Fragments | `fragments/toluene-from-benzene` | Toluene: a methyl group on benzene | 0D | `molecule.from_smiles`, `fragment.attach` | ase, rdkit |
| Frameworks | `frameworks/hkust-1` | HKUST-1 from the tbo net (PORMAKE) | 3D | `framework.build` | pormake, hydrate first |
| Frameworks | `frameworks/rock-salt-net` | Rock salt from its space group, and its net (pcu) | 3D | `crystal.build`, `topology.identify` | ase, rcsr, spglib |
| Enumerate | `enumerate/toluene-groups` | Fluorotoluenes: one F on each hydrogen site of toluene, duplicates removed | 0D | `molecule.from_smiles`, `enumerate.groups`, `screen.dedupe` | ase, rdkit, spglib |
| Enumerate | `enumerate/silicon-in-diamond` | Diamond with a quarter of its carbon atoms replaced by silicon, every distinct arrangement | 3D | `crystal.build`, `enumerate.substitute` | ase, bsym, pymatgen, spglib |
| Enumerate | `enumerate/copper-gold-sqs` | Cu-Au random alloy, a special quasirandom structure | 3D | `crystal.build`, `enumerate.sqs` | ase, icet, spglib |
| Generate | `generate/rock-salt-pyxtal` | Random NaCl crystals of space group 225 (PyXtal) | 3D | `generate.pyxtal` | pymatgen, pyxtal |
| Surfaces | `surfaces/twisted-bilayer-graphene` | Twisted bilayer graphene at 21.787° | 2D | `surface.moire` | ase |
| Surfaces | `surfaces/water-on-mgo-001` | A water molecule on MgO (001) | 2D | `cell.standardize`, `cell.slab`, `surface.adsorbate` | ase, pymatgen, spglib |
| Surfaces | `surfaces/graphene-hbn-interface` | Graphene on h-BN, a strained interface | 2D | `surface.interface` | pymatgen |
| Nanostructures | `nano/carbon-nanotube-6-6` | (6, 6) armchair carbon nanotube | 1D | `nano.tube` | ase |
| Nanostructures | `nano/copper-cluster` | Cu13 icosahedral cluster | 0D | `nano.cluster` | ase |
| Packing | `packing/water-box` | 16 water molecules in an 8 Å periodic box | 3D | `pack.box` | packmol, rdkit |
| Polymers | `polymers/polyethylene-chain` | Polyethylene, a periodic chain of two repeats | 1D | `polymer.chain` | ase, rdkit |
| Polymers | `polymers/polyethylene-oligomer` | Polyethylene oligomer of four monomers, H-capped | 0D | `polymer.oligomer` | ase, rdkit |
| Biomolecules | `bio/alanine-peptide` | Tri-alanine, an extended peptide from its sequence | 0D | `bio.peptide` | biopython, peptidebuilder |
| Biomolecules | `bio/b-dna-helix` | B-DNA double helix of four base pairs (GCGC) | 0D | `bio.nucleic` | - |

Not working yet, and what to do instead:

- `cell/mgo-supercell`, `cell/mgo-001-slab`, `cell/strained-diamond`, `fragments/toluene-from-benzene`, `frameworks/rock-salt-net`, `enumerate/toluene-groups`, `enumerate/silicon-in-diamond`, `enumerate/copper-gold-sqs`, `surfaces/twisted-bilayer-graphene`, `surfaces/water-on-mgo-001`, `surfaces/graphene-hbn-interface`: the Build tab's Rebuild cannot find the recipe's input file (it says "changed since the build"); rebuild from the command line: `mace build rebuild <file> --root <its folder>`.
- `frameworks/hkust-1`: `mace build save` and the Build tab's Save… refuse the CIF as edited (the CIF writer turns its cell); use the file as it is.
- `frameworks/rock-salt-net`, `enumerate/toluene-groups`: the Build tab shows no record for a report; print it with `mace build show X.build.json`.
- `enumerate/toluene-groups`, `enumerate/silicon-in-diamond`, `enumerate/copper-gold-sqs`, `generate/rock-salt-pyxtal`: the Build tab shows no record for a candidate file; print it with `mace build show <job>/candidates/<file>`.
- `enumerate/toluene-groups`: running the commands again makes a new job with other times, so its report records another job file.

Rebuild any of them: `mace build rebuild <file> --root <its folder>` (a report: `mace build rebuild X.build.json --compare X.json --root <its folder>`); open a file in the GUI and its Build tab shows the record.

Every file is written by `mace build run` (examples/gui/build_recipes.py) from MACE's own inputs or the numbers in the recipe's commands, or from the third-party data named here: `fetch/cod-mgo`: COD entry 1000053 (CC0-1.0, public domain), fetched by fetch.cod; `frameworks/hkust-1`: Built with PORMAKE (MIT License) from the RCSR net tbo and the blocks N10 (ToBaCCo) and N409 (CoRE MOF 2019, CC BY 4.0); PROVENANCE.txt holds the citations.

## Provenance

Output files are unmodified copies of CRYSTAL23 runs by the Mendoza group (the group's own data, shared for use with MACE), of files in MACE's tests/data, or of CRYSTAL23 runs made for this suite on the MSU HPCC from the decks next to them; each file's origin is in `source`. Wavefunction (fort.9) and scratch files are not included. Input decks marked "written by mace" were generated from those outputs by MACE itself. Cube grids are decimated by 2 along each axis (by 4 for the polyacetylene grids, 100 x 518 x 404 points in CRYSTAL's run). The diamond decks embed a published pob-TZVP-type carbon basis set.

## Size

Text files over 32 KiB are stored `.xz`-compressed and unpacked in place the first time the GUI lists this folder or `mace examples hydrate` runs; `MANIFEST.json` carries each file's SHA-256. On a read-only install use `mace examples copy DEST`. A DOSS run's fort.25 repeats its DOSS.DAT in another format and is left out (4LG_AA's DOSS keeps one).

Rebuild with `python examples/gui/build_examples.py --suite --corpus /path/to/test --results /path/to/runs`: the runs folder holds the finished runs (`<archetype>/<system>/<calculation type>/`), and every deck the build writes must be the one that ran.
