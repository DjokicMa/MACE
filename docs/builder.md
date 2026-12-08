# The Builder: making structures with `mace build` and the Build menu

The Builder makes new structures: supercells, slabs and defects of a crystal,
molecules from SMILES or a sketch, crystals fetched from open databases,
frameworks on a net, nanotubes, clusters and nanoparticles, surfaces with
adsorbates, packed boxes and pores, polymers, proteins and nucleic acids, and
whole families of candidates (substitutions, orderings, random symmetric
crystals) that it can screen and hand to a workflow. Read this page when you
want a structure MACE does not have yet; to set up a calculation on a
structure you have, see [docs/gui.md](gui.md) and [docs/cli.md](cli.md).

## What the Builder is

Every builder is a **kind** with an id (`nano.tube`, `fetch.cod`, ...). The
same kinds, with the same settings, defaults and refusals, are on three
surfaces:

- **The GUI:** the **Build** menu (each kind opens a dialog or panel with a
  live preview) and the **Build** tab at the bottom of the window, which
  shows the build record of the open structure.
- **The command line:** `mace build`, one subcommand per action
  ([docs/cli.md](cli.md#mace-build) lists every option).
- **MCP:** `mace mcp` reaches every kind through `builder_list`,
  `builder_describe` and `builder_run` (and `builder_report` for a kind that
  only reports), beside `builder_show`, `builder_rebuild` and `builder_save`;
  the cell kinds that existed before the Builder keep their tools
  `structure_supercell`, `structure_slab` and `structure_standardize`.

A kind that needs something you do not have (a Python package, a program, an
environment, a downloaded tool, an acknowledgment or a key) is grayed out with
the reason, and nothing else is affected. Every result is written with its
**build record**, a `.build.json` file beside it that says how to make it
again.

## A first build

A carbon nanotube, in each surface. In the GUI, choose
**Build › Builder › Nanostructures › Nanotube…**, set the kind (armchair, zigzag or
chiral) and (n, m), watch the preview, and click **Create**: the tube opens
as a new document, and the **Build** tab shows its record (**Rebuild**,
**Save…** to materials.db, **Save as Class…**).

On the command line:

```bash
mace build list
mace build run nano.tube --tube-n 8 --tube-kind zigzag
mace build show C32_tube_8-0.extxyz
mace build rebuild C32_tube_8-0.build.json
mace build save C32_tube_8-0.extxyz --db materials.db
```

`mace build run KIND --help` lists a kind's settings; each setting key is a
flag (`tube.n` is `--tube-n`). With no setting given on a terminal, `run`
asks for them one by one.

Over MCP, call `builder_run` with
`{"kind": "nano.tube", "settings": {"tube_n": 8, "tube_kind": "zigzag"}}`;
the tool writes the file and its record in the served folder.

## The kinds

The tables follow the order of `mace build list`. **In the GUI** is the menu
entry; **builds from** is the periodicity of the structure a kind needs open
(3D crystal, 2D slab or layer, 1D rod or polymer, 0D molecule or cluster), or
nothing; **makes** is what it writes (a report kind writes a JSON report
instead of a structure; an enumerating kind writes a job folder of
candidates); **needs** names its components (see
[What each kind needs](#what-each-kind-needs)); **replay** is how
`mace build rebuild` compares (see
[Build records and rebuilds](#build-records-and-rebuilds)).

Kinds that place atoms refuse a result with two atoms too close.
**Build Crystal…** (`crystal.overlap`), the three PORMAKE framework kinds
(`framework.overlap`), the polymer kinds (`polymer.overlap`) and PyXtal (`pyxtal.overlap`,
`molxtal.overlap`; a candidate that fails is drawn again) take an **Overlap
limit**, 0.5 by default, times the sum of the two atoms' bond radii. The
polymer kinds also take a **Contact limit** (`polymer.contact`, 0.6 by
default) for atoms three or more bonds apart, times the sum of their van der
Waals radii (the CCDC table, Bondi's values). 0 turns a check off.

### Cell

| Kind | Id | In the GUI | Builds from | Makes | Needs | Replay |
|---|---|---|---|---|---|---|
| Supercell | `cell.supercell`, alias `supercell` | **Build › Supercell…** | 3D, 2D or 1D | 3D, 2D or 1D | `ase` | exact |
| Slab from bulk | `cell.slab`, alias `slab` | **Build › Slab from Bulk…** | 3D | 2D | `ase` | exact |
| Point defect | `cell.defect`, alias `defect` | **Build › Point Defect › Vacancy…**, **Build › Point Defect › Substitution…**, **Build › Point Defect › Interstitial…**, **Build › Point Defect › Antisite…** | 3D | 3D | `ase` | exact |
| Transform cell | `cell.standardize`, alias `standardize` | **Build › Transform Cell…** | 3D or 2D | 3D or 2D | `spglib` | exact |
| Symmetrize | `cell.symmetrize`, alias `symmetrize` | **Build › Symmetrize…** | 3D | 3D | `spglib` | exact |
| Strain or deform cell | `cell.strain` | **Build › Builder › Strain/Deform Cell…** | 3D, 2D or 1D | 3D, 2D or 1D | `ase` | exact |
| Crystal from a space group | `crystal.build` | **Build › Builder › Build Crystal…** | nothing | 3D | `ase`, `spglib` | exact |
| Special positions of a space group | `crystal.positions` | **Build › Builder › Special Positions of a Space Group…** | nothing | a report | `ase`, `spglib` | exact |
| Reduce symmetry | `crystal.reduce` | **Build › Builder › Reduce Symmetry…** | 3D | 3D | `ase`, `spglib` | exact |

The five classic dialogs (Supercell, Slab from Bulk, Point Defect, Transform
Cell and Symmetrize) are described in
[docs/gui.md](gui.md#building-structures). **Build › Transform Cell…** has a
**Setting or origin** choice: every setting of the structure's space group,
its origin choices and hexagonal or rhombohedral axes, and a layer's standard
origin. **Strain/Deform Cell…** strains the open cell: uniaxial or biaxial
along lattice vectors or Cartesian axes,
hydrostatic, or a strain matrix in percent, with the atoms following the cell
or keeping their positions. **Build Crystal…** makes a crystal from a space
group: the lattice (the values the crystal system fixes are shown, not
typed) and atoms on the group's special positions, which
`crystal.positions` lists as a report. **Reduce Symmetry…** (also in the
Inspector) lists the subgroups of the structure's group; **This structure**
declares the chosen subgroup, **New tab** makes a copy in it.

### Molecule

| Kind | Id | In the GUI | Builds from | Makes | Needs | Replay |
|---|---|---|---|---|---|---|
| Molecule from SMILES | `molecule.from_smiles` | **Build › Builder › Molecule › Molecule from SMILES…** | nothing | 0D | `rdkit`, `ase` | tolerance (0.1 Å) |
| Molecule from a molfile or SDF | `molecule.from_file` | **Build › Builder › Molecule › Molecule from Molfile or SDF…** | nothing | 0D | `rdkit`, `ase` | tolerance (0.1 Å) |
| Re-embed molecule | `molecule.embed` | **Build › Builder › Molecule › Re-embed Molecule…** | 0D | 0D | `rdkit`, `ase` | tolerance (0.1 Å) |
| Perceive bonds | `molecule.perceive` | **Build › Builder › Molecule › Perceive Bonds…** | 0D | 0D | `rdkit`, `ase` | exact |
| 2D depiction and SMILES | `molecule.depict` | **Build › Builder › Molecule › 2D Depiction and SMILES…** | 0D | a report | `rdkit`, `ase` | exact |
| Sketch a molecule | `molecule.sketch` | **Build › Builder › Molecule › Sketch Molecule…** | nothing | 0D | `rdkit`, `ase` | tolerance (0.1 Å) |

The molecule kinds make a 3D molecule from a SMILES string, a molfile or SDF
file, or a drawing, with hydrogens added and a force-field cleanup (MMFF by
default, UFF, or none). **Sketch Molecule…** draws in Ketcher, which is
downloaded once on request (`mace build setup ketcher`, or **Set Up Ketcher**
in the panel; about 35 MB); without it the panel takes a pasted molfile or one
line of SMILES. Re-embed, Perceive Bonds and 2D Depiction work on an open
molecule.

### Fetch

| Kind | Id | In the GUI | Builds from | Makes | Needs | Replay |
|---|---|---|---|---|---|---|
| Crystal from COD | `fetch.cod` | **Build › Builder › Fetch › Crystal from COD…** | nothing | 3D | `cod`, `ase` | exact |
| Structure from the PDB | `fetch.rcsb` | **Build › Builder › Fetch › Structure from the PDB…** | nothing | 3D or 0D | `rcsb`, `ase` | exact |
| Predicted protein from AlphaFold DB | `fetch.afdb` | **Build › Builder › Fetch › Predicted Protein from AlphaFold DB…** | nothing | 0D | `afdb` | exact |
| Crystal from OQMD | `fetch.oqmd` | **Build › Builder › Fetch › Crystal from OQMD…** | nothing | 3D | `oqmd` | exact |
| Crystal from Materials Project | `fetch.mp` | **Build › Builder › Fetch › Crystal from Materials Project…** | nothing | 3D | `materials-project` | exact |
| Crystal from Materials Project, including non-commercial data | `fetch.mp_all` | **Build › Builder › Fetch › Crystal from Materials Project, Including Non-Commercial Data…** | nothing | 3D | `materials-project`, `materials-project-nc` | exact |
| Search open databases | `fetch.search` | **Build › Builder › Fetch › Search Open Databases…** | nothing | a report | `cod`, `oqmd`, `rcsb` | stored |

The fetch kinds download one entry by its id: COD, the PDB (with or without
waters, as a molecule or as its crystal cell), AlphaFold DB (by UniProt
accession), OQMD and the Materials Project (see
[Licenses and opt-ins](#licenses-and-opt-ins) for its key). **Search Open
Databases…** lists COD or OQMD entries by elements (50 rows by default).
Each result records where it came from and the data's license.

### Fragments

| Kind | Id | In the GUI | Builds from | Makes | Needs | Replay |
|---|---|---|---|---|---|---|
| Replace fragment | `fragment.swap` | **Build › Builder › Fragments › Replace Fragment…** | 3D, 2D, 1D or 0D | 3D, 2D, 1D or 0D | `rdkit`, `ase` | tolerance (0.1 Å) |
| Attach group | `fragment.attach` | **Build › Builder › Fragments › Attach Group…** | 3D, 2D, 1D or 0D | 3D, 2D, 1D or 0D | `rdkit`, `ase` | tolerance (0.1 Å) |
| Remove and cap | `fragment.remove` | **Build › Builder › Fragments › Remove and Cap…** | 3D, 2D, 1D or 0D | 3D, 2D, 1D or 0D | `ase` | tolerance (0.1 Å) |

The fragment kinds edit the selected atoms of any structure: **Replace
Fragment…** swaps them for a library group or a SMILES fragment, **Attach
Group…** adds a group at a selected atom, and **Remove and Cap…** deletes
them and caps the cut bonds with hydrogen (or leaves them open). Each
applies to **This structure** or opens a **New tab**, as the other Build
dialogs do.

### Frameworks

| Kind | Id | In the GUI | Builds from | Makes | Needs | Replay |
|---|---|---|---|---|---|---|
| Framework from a topology | `framework.build` | **Build › Builder › Frameworks › Framework from a Topology…** | nothing | 3D | `pormake` | tolerance (0.1 Å) |
| Enumerate frameworks | `framework.enumerate` | **Build › Builder › Frameworks › Enumerate Frameworks…** | nothing | 3D (job folder) | `pormake` | tolerance (0.1 Å) |
| Swap a node or linker | `framework.swap_slot` | **Build › Builder › Frameworks › Swap a Node or Linker…** | 3D | 3D | `pormake` | tolerance (0.1 Å) |
| Identify topology (RCSR) | `topology.identify` | **Build › Builder › Frameworks › Identify Topology (RCSR)…** | 3D | a report | `rcsr` | exact |
| Identify topology (CrystalNets.jl) | `topology.crystalnets` | **Build › Builder › Frameworks › Identify Topology (CrystalNets.jl)…** | 3D | a report | `crystalnets` | exact |
| Identify topology against EPINET (non-commercial) | `topology.epinet` | **Build › Builder › Frameworks › Identify Topology (EPINET, non-commercial)…** | 3D | a report | `epinet` | exact |
| Framework from an EPINET net (non-commercial) | `framework.build_epinet` | **Build › Builder › Frameworks › Framework from an EPINET Net (non-commercial)…** | nothing | 3D | `pormake`, `epinet` | tolerance (0.1 Å) |

The framework kinds place PORMAKE building blocks on RCSR nets. Run
`mace build setup pormake` once (an environment of about 1,100 MB with Python
3.12 or newer, under your data folder); then **Framework from a Topology…**
takes a topology and one block per node and edge type, **Enumerate
Frameworks…** combines lists of topologies and blocks into a job folder
(blocks that do not fit within the RMSD bound, 0.3 Å by default, are
skipped), and **Swap a Node or Linker…** changes one slot's block in a built
framework. Each build first checks that PORMAKE read the net as RCSR's (or
EPINET's) own and refuses it otherwise. PORMAKE's reading of a net file can
differ between computers; MACE builds only on the reading it can check here.
The three **Identify Topology** kinds find the net of an open crystal (see
[Topologies](#topologies)).

### Enumerate

| Kind | Id | In the GUI | Builds from | Makes | Needs | Replay |
|---|---|---|---|---|---|---|
| Enumerate functional groups | `enumerate.groups` | **Build › Builder › Enumerate › Enumerate Functional Groups…** | 3D, 2D, 1D or 0D | 3D, 2D, 1D or 0D (job folder) | `rdkit`, `ase`, `spglib` | tolerance (0.1 Å) |
| Enumerate substitutions (bsym) | `enumerate.substitute` | **Build › Builder › Enumerate › Enumerate Substitutions (bsym)…** | 3D | 3D (job folder) | `pymatgen`, `bsym` | exact |
| Enumerate orderings (enumlib) | `enumerate.enumlib` | **Build › Builder › Enumerate › Enumerate Orderings (enumlib)…** | 3D | 3D (job folder) | `pymatgen`, `enumlib` | exact |
| Special quasirandom structures | `enumerate.sqs` | **Build › Builder › Enumerate › Special Quasirandom Structures…** | 3D | 3D (job folder) | `icet`, `ase` | stored |

**Enumerate Functional Groups…** puts library groups on chosen sites of any
structure. The three site enumerations work on a crystal: **Enumerate
Substitutions (bsym)** and **Enumerate Orderings (enumlib)** put other
elements, or vacancies, on a fraction of an element's sites in a supercell you
choose and write every symmetry-distinct arrangement once; **Special
Quasirandom Structures** (icet) arranges a composition you give (such as
`Cu=0.5, Au=0.5`) so its pair correlations match a random alloy's. Each runs
as a job (see [Enumerations](#enumerations)).

### Generate

| Kind | Id | In the GUI | Builds from | Makes | Needs | Replay |
|---|---|---|---|---|---|---|
| Random symmetric crystals (PyXtal) | `generate.pyxtal` | **Build › Builder › Generate › Random Symmetric Crystals (PyXtal)…** | nothing | 3D, 2D, 1D or 0D (job folder) | `pyxtal`, `pymatgen` | tolerance (0.1 Å) |
| Random molecular crystals (PyXtal) | `generate.pyxtal_molecular` | **Build › Builder › Generate › Random Molecular Crystals (PyXtal)…** | nothing | 3D (job folder) | `pyxtal`, `pymatgen`, `rdkit` | tolerance (0.1 Å) |
| Generated crystals (MatterGen) | `generate.mattergen` | **Build › Builder › Generate › Generated Crystals (MatterGen)…** | nothing | 3D (job folder) | `mattergen` | stored |

PyXtal makes random structures of a chosen symmetry: crystals, layers, rods
and clusters from a group number and a composition, and molecular crystals
from a SMILES string. MatterGen makes new crystals, unconditioned or for a
chosen chemical system, in its own environment on the GPU
(`mace build setup mattergen` once: about 7,400 MB, Python 3.10 to 3.12, a
CUDA GPU; the weights download from Hugging Face without an account). Every
run is a job folder with an estimate first.

### Surfaces

| Kind | Id | In the GUI | Builds from | Makes | Needs | Replay |
|---|---|---|---|---|---|---|
| Stack two layers | `merge.stack` | **Build › Builder › Surfaces › Stack Structures: Two Layers…** | 2D | 2D | `ase` | exact |
| Twisted bilayer (moiré) | `surface.moire` | **Build › Builder › Surfaces › Twisted Bilayer (Moiré)…** | 2D | 2D | `ase` | exact |
| Interface (lattice matched) | `surface.interface` | **Build › Builder › Surfaces › Interface (Lattice Matched)…** | 2D | 2D | `pymatgen` | exact |
| Adsorbate on a surface | `surface.adsorbate` | **Build › Builder › Surfaces › Adsorbate on a Surface…** | 2D | 2D | `pymatgen` | tolerance (0.1 Å) |

**Twisted Bilayer (Moiré)…** stacks a copy of a layer, or a second layer,
at a twist angle from the list of commensurate angles within the atom and
strain limits. **Interface (Lattice Matched)…** puts a second 2D layer on the
open one with pymatgen's lattice-matching search (smallest supercell first;
the open layer keeps its lattice and the film is strained onto it).
**Adsorbate on a Surface…** places a molecule on an on-top, bridge or hollow
site. **Stack Structures: Two Layers…** stacks a second layer at a distance
and offset, straining one or both within a mismatch limit.

### Nanostructures

| Kind | Id | In the GUI | Builds from | Makes | Needs | Replay |
|---|---|---|---|---|---|---|
| Nanotube | `nano.tube` | **Build › Builder › Nanostructures › Nanotube…** | nothing | 1D | `ase` | exact |
| Nanoribbon | `nano.ribbon` | **Build › Builder › Nanostructures › Nanoribbon…** | nothing | 1D | `ase` | exact |
| Nanowire from bulk | `nano.wire` | **Build › Builder › Nanostructures › Nanowire from Bulk…** | 3D | 1D | `ase` | exact |
| Wulff nanoparticle | `nano.wulff` | **Build › Builder › Nanostructures › Wulff Nanoparticle…** | nothing | 0D | `ase` | exact |
| Cluster (icosahedron, octahedron, decahedron) | `nano.cluster` | **Build › Builder › Nanostructures › Cluster…** | nothing | 0D | `ase` | exact |
| Nanoparticle from a crystal | `nano.carve` | **Build › Builder › Nanostructures › Nanoparticle from Crystal…** | 3D | 0D | `ase`, `spglib` | exact |
| Nanotube from a 2D sheet | `nano.roll` | **Build › Builder › Nanostructures › Nanotube from Sheet…** | 2D | 1D | `ase`, `spglib` | exact |
| Set composition | `nano.compose` | **Build › Builder › Nanostructures › Set Composition (Alloy, Core-Shell, Janus)…** | 1D or 0D | 1D or 0D | `ase`, `spglib` | exact |
| Enumerate ordered arrangements | `nano.orderings` | **Build › Builder › Nanostructures › Enumerate Ordered Arrangements…** | 1D or 0D | 1D or 0D (job folder) | `ase`, `spglib` | exact |

Nanotubes, nanoribbons, nanowires cut from a crystal, Wulff particles,
clusters (icosahedra, octahedra, decahedra) and particles carved from a
crystal by a sphere or facet planes. **Nanotube from Sheet…** rolls any 2D
sheet by (n, m). **Set Composition (Alloy, Core-Shell, Janus)…** makes a
cluster or rod multi-element: a random alloy, a core-shell, Janus halves,
ordered planes, elements per shell or on picked atoms. **Enumerate Ordered
Arrangements…** lists every assignment of two or three elements to the
shells as a job.

### Packing

| Kind | Id | In the GUI | Builds from | Makes | Needs | Replay |
|---|---|---|---|---|---|---|
| Merge: molecule into a pore | `merge.insert` | **Build › Builder › Packing › Merge Structures: Molecule into a Pore…** | 3D | 3D | `ase` | exact |
| Box of molecules | `pack.box` | **Build › Builder › Packing › Box of Molecules…** | nothing | 3D | `packmol`, `rdkit` | tolerance (0.5 Å) |
| Guests in pores | `pack.pore` | **Build › Builder › Packing › Guests in Pores…** | 3D | 3D | `packmol`, `rdkit` | tolerance (0.5 Å) |
| Solvated slab | `pack.solvate_slab` | **Build › Builder › Packing › Solvated Slab…** | 2D | 2D | `packmol`, `rdkit` | tolerance (0.5 Å) |

The packing kinds run Packmol (`pip install packmol` puts the program on
your `PATH`): a periodic box of molecules by count or density, guests in the
pores of a framework, and a solvent layer on a slab (water by default).
**Merge Structures: Molecule into a Pore…** places one molecule from a file
at a pore's center, a fractional position or beside a selected atom, and
refuses an overlap.

### Polymers

| Kind | Id | In the GUI | Builds from | Makes | Needs | Replay |
|---|---|---|---|---|---|---|
| Periodic polymer chain | `polymer.chain` | **Build › Builder › Polymers › Periodic Polymer Chain…** | nothing | 1D | `rdkit`, `ase` | tolerance (0.1 Å) |
| Oligomer | `polymer.oligomer` | **Build › Builder › Polymers › Oligomer…** | nothing | 0D | `rdkit`, `ase` | tolerance (0.1 Å) |
| Copolymer | `polymer.copolymer` | **Build › Builder › Polymers › Copolymer…** | nothing | 1D or 0D | `rdkit`, `ase` | tolerance (0.1 Å) |

Chains from monomer SMILES in which `[*:1]` marks the head and `[*:2]` the
tail (`[*:1]CC[*:2]` is polyethylene). **Periodic Polymer Chain…** makes a 1D
cell with the chosen number of monomers per cell, **Oligomer…** a chain of 2
to 500 monomers capped with H or CH₃, and **Copolymer…** an alternating,
random or block sequence of two monomers, capped or periodic. Tacticity
(isotactic, syndiotactic, atactic) sets the backbone's stereocenters. A
polymer crystal or a melt comes from Build › Packing.

### Biomolecules

| Kind | Id | In the GUI | Builds from | Makes | Needs | Replay |
|---|---|---|---|---|---|---|
| Repair protein (PDBFixer) | `bio.repair` | **Build › Builder › Biomolecules › Repair Protein (PDBFixer)…** | 3D or 0D | 0D | `pdbfixer`, `openmm` | tolerance (0.1 Å) |
| Protonate (PDB2PQR and PROPKA) | `bio.protonate` | **Build › Builder › Biomolecules › Protonate (PDB2PQR and PROPKA)…** | 3D or 0D | 0D | `pdb2pqr`, `propka` | tolerance (0.1 Å) |
| Trim to a cluster model | `bio.trim` | **Build › Builder › Biomolecules › Trim to a Cluster Model…** | 3D or 0D | 0D | `ase` | exact |
| Secondary structure | `bio.secondary` | **Build › Builder › Biomolecules › Secondary Structure…** | 3D or 0D | a report | — | exact |
| Peptide from sequence | `bio.peptide` | **Build › Builder › Biomolecules › Peptide from a Sequence…** | nothing | 0D | `peptidebuilder`, `biopython` | exact |
| DNA or RNA helix | `bio.nucleic` | **Build › Builder › Biomolecules › DNA or RNA Helix…** | nothing | 0D | — | exact |
| DNA or RNA helix (3DNA fiber) | `bio.nucleic_3dna` | **Build › Builder › Biomolecules › DNA or RNA Helix (3DNA fiber)…** | nothing | 0D | `3dna` | exact |

See [Biomolecules](#biomolecules-1) for the files these kinds read and the
protein view.

### Screen

| Kind | Id | In the GUI | Builds from | Makes | Needs | Replay |
|---|---|---|---|---|---|---|
| Send top candidates to a workflow | `funnel.to_workflow` | **Build › Builder › Screen › Send Top Candidates to a Workflow…** | nothing | a report | `ase`, `spglib` | exact |
| Remove duplicates (spglib) | `screen.dedupe` | **Build › Builder › Screen › Remove Duplicates (spglib)…** | nothing | a report | `spglib`, `ase` | exact |
| Remove duplicates (pymatgen StructureMatcher) | `screen.dedupe_matcher` | **Build › Builder › Screen › Remove Duplicates (pymatgen StructureMatcher)…** | nothing | a report | `pymatgen`, `ase` | exact |
| MLIP pre-screen | `screen.mlip` | **Build › Builder › Screen › MLIP Pre-screen…** | nothing | a report | `ase` | stored |
| Rank screened candidates | `screen.rank` | **Build › Builder › Screen › Rank Screened Candidates…** | nothing | a report | — | exact |

The screen kinds work on an enumeration's job folder; see
[Screening and the hand-off to a workflow](#screening-and-the-hand-off-to-a-workflow).

## What each kind needs

Nothing the Builder uses is installed with `requirements.txt` except ASE and
spglib. A missing component affects only the kinds that name it. In the Build
menu such a kind is an enabled "(needs setup)" entry that says what it needs;
its Needs Setup dialog lists every reason with what to do (a command to copy,
a Builder setup with its plan, an acknowledgment, where to set a key), and
**Open in Settings** goes to the item's row. `mace build list --all` prints
every reason of each kind. Settings › Builder tools lists every component
with its state and the same actions (`mace setup list --page builder`). The
reasons look like this:

```text
Molecule from SMILES needs the Python package rdkit (pip install rdkit)
Box of molecules needs the program packmol on PATH (pip install packmol)
Identify topology (CrystalNets.jl) needs the program julia on PATH (install Julia (conda install -c conda-forge julia, or julialang.org) and the CrystalNets.jl package)
Framework from a topology runs in its own environment: run mace build setup pormake first
Identify topology against EPINET (non-commercial) needs epinet, downloaded once with its license shown: run mace build setup epinet
Identify topology against EPINET (non-commercial) is for academic, non-commercial use only: acknowledge its license first (mace build setup epinet --accept-academic-license, or the GUI's acknowledgment)
Crystal from Materials Project needs a Materials Project API key in the MP_API_KEY environment variable
Nanowire from bulk builds from 3D structures; this one is 2D
Nanowire from bulk needs an open structure
```

A package or program installed while `mace gui` runs is found without a
restart.

**Python packages.** `pip install -r requirements-optional.txt` installs all
of them (with MACE's other optional packages); the Builder's block of that
file is:

| Pin | License | Kinds |
|---|---|---|
| `rdkit<2027` | BSD-3-Clause | `enumerate.groups`, `fragment.swap`, `fragment.attach`, `generate.pyxtal_molecular`, `molecule.from_smiles`, `molecule.from_file`, `molecule.embed`, `molecule.perceive`, `molecule.depict`, `pack.box`, `pack.pore`, `pack.solvate_slab`, `polymer.chain`, `polymer.oligomer`, `polymer.copolymer`, `molecule.sketch`, `surface.adsorbate`, `topology.identify` |
| `pymatgen<2027` | MIT | `enumerate.substitute`, `enumerate.enumlib`, `generate.pyxtal`, `generate.pyxtal_molecular`, `screen.dedupe_matcher`, `surface.interface`, `surface.adsorbate` |
| `bsym<3` | MIT | `enumerate.substitute` |
| `icet<5` | MPL-2.0 | `enumerate.sqs` |
| `pyxtal<2` | MIT | `generate.pyxtal`, `generate.pyxtal_molecular` |
| `packmol>=21.2,<22` | MIT | `pack.box`, `pack.pore`, `pack.solvate_slab` |
| `pdbfixer<2` | MIT | `bio.repair` |
| `openmm<9` | MIT (API, Reference and CPU platforms); LGPL (CUDA and OpenCL platforms) | `bio.repair` |
| `PeptideBuilder<2` | MIT | `bio.peptide` |
| `biopython<2` | Biopython License Agreement | `bio.peptide` |
| `pdb2pqr<4` | BSD-3-Clause | `bio.protonate` |
| `propka<4` | LGPL-2.1 | `bio.protonate` |
| `plotly<6.2` | MIT | none directly: pymatgen's plots |
| `kaleido==0.2.1` | MIT | none directly: plotly's image export |

**Programs on your `PATH`.** Packmol comes with its pip package. Build
enumlib's `enum.x` yourself (github.com/msg-byu/enumlib). 3DNA's `fiber` is
your own 3DNA v2.4.9 or later (BSD-3-Clause, github.com/x3dna-dssr/x3dna-v2.4); a 3DNA whose version
MACE cannot read from `$X3DNA/config/version` counts as v2.4.8 (academic use only, after an acknowledgment, its
results tagged). **Identify Topology
(CrystalNets.jl)…** runs `julia` with the CrystalNets.jl package installed in
it.

**Environments MACE makes.** PORMAKE and MatterGen run in their own Python
environments, made once by `mace build setup pormake` (Python 3.12 or newer,
about 1,100 MB) and `mace build setup mattergen` (Python 3.10 to 3.12, about
7,400 MB, a CUDA GPU). The setup shows the license and citation lines first,
checks the free space, and asks before it downloads (`--yes` answers for
you). Each environment is a folder `mace-tool/builder/envs/<name>` under your
data folder (`$XDG_DATA_HOME`, else `~/.local/share`); delete the folder to
remove it.

**Tools downloaded once.** Ketcher (the molecule sketcher, about 35 MB) and
EPINET's nets are fetched by `mace build setup ketcher` and
`mace build setup epinet` into `mace-tool/builder/<tool>` under the same data
folder, with their license shown first. EPINET needs the acknowledgment
described below.

**Data hosts.** The fetch kinds read www.crystallography.net (COD),
files.rcsb.org (PDB), alphafold.ebi.ac.uk, oqmd.org and
api.materialsproject.org. A request waits 60 s at most
(`MACE_BUILDER_FETCH_TIMEOUT`, seconds) and reads 200 MB at most
(`MACE_BUILDER_FETCH_MAX_MB`).

## Licenses and opt-ins

MACE is MIT-licensed and commercial-safe by default: nothing academic-only or
non-commercial is shipped, bundled, made a default, picked automatically or
put in a preset. Such a component is an **opt-in**: you acknowledge its
license once (the acknowledgment is recorded with its date), MACE fetches it
from its upstream source, and every result made with it is tagged. The
acknowledgment is `mace build setup <tool> --accept-academic-license` (on a
terminal you also type `ACADEMIC`; off a terminal add `--yes`) or the GUI's
acknowledgment dialog; MACE keeps it in `licenses/<tool>.json` in its config
folder (`$MACE_CONFIG_DIR`, else `$XDG_CONFIG_HOME/mace`, else
`~/.config/mace`). A result's record carries the tag and
`acknowledged <tool> <date>`.

**The Materials Project.** **Crystal from Materials Project…** reads your API
key from the `MP_API_KEY` environment variable (an `export` line in
`~/.bashrc` works); MACE never writes the key anywhere. It asks for the data
licensed for commercial use only. **Crystal from Materials Project, Including
Non-Commercial Data…** also returns the non-commercial data (CC-BY-NC-4.0) and
needs the acknowledgment `mace build setup materials-project-nc
--accept-academic-license` as well as the key.

**ML models.** The MLIP pre-screen offers the academic-only models only after
their own acknowledgment (see [docs/preopt.md](preopt.md)); its results carry
the model's tag.

Every component the Builder can use, with the license the code records for
it:

| Component | License | Use | Result tag | Needs | How MACE gets it |
|---|---|---|---|---|---|
| `ase` | LGPL-2.1-or-later | used when installed | — | — | `requirements.txt` (installed with MACE) |
| `rdkit` | BSD-3-Clause | used when installed | — | — | `pip install rdkit` |
| `ketcher` | Apache-2.0 | used when installed | — | — | `mace build setup ketcher` (downloaded once) |
| `pormake` | MIT | used when installed | — | — | `mace build setup pormake` |
| `crystalnets` | MIT | used when installed | — | — | your own install |
| `pymatgen` | MIT | used when installed | — | — | `pip install pymatgen` |
| `enumlib` | MIT | used when installed | — | — | your own install |
| `bsym` | MIT | used when installed | — | — | `pip install bsym` |
| `icet` | MPL-2.0 | used when installed | — | — | `pip install icet` |
| `pyxtal` | MIT | used when installed | — | — | `pip install pyxtal` |
| `mattergen` | MIT | used when installed | — | — | `mace build setup mattergen` |
| `packmol` | MIT | used when installed | — | — | `pip install packmol` |
| `pdbfixer` | MIT | used when installed | — | — | `pip install pdbfixer` |
| `openmm` | MIT (API, Reference and CPU platforms); LGPL (CUDA and OpenCL platforms) | used when installed | — | — | `pip install openmm` |
| `peptidebuilder` | MIT | used when installed | — | — | `pip install PeptideBuilder` |
| `biopython` | Biopython License Agreement | used when installed | — | — | `pip install biopython` |
| `pdb2pqr` | BSD-3-Clause | used when installed | — | — | `pip install pdb2pqr` |
| `propka` | LGPL-2.1 | used when installed | — | — | `pip install propka` |
| `3dna` | BSD-3-Clause (3DNA v2.4.9 or later) | used when installed | — | — | your own install |
| `3dna-nc` | CC-BY-NC-4.0 (3DNA v2.4.8) | opt-in | (non-commercial) | an acknowledgment | your own install |
| `dssr` | DSSR (free for academic users) | opt-in | (academic license) | an acknowledgment | your own install |
| `spglib` | BSD-3-Clause | used when installed | — | — | `requirements.txt` (installed with MACE) |
| `rcsr` | no license or terms stated | used when installed | — | — | shipped with MACE |
| `fiber-models` | BSD-2-Clause | used when installed | — | — | shipped with MACE |
| `epinet` | CC-BY-NC-SA-4.0 | opt-in | (non-commercial) | an acknowledgment | `mace build setup epinet` (downloaded once) |
| `rcsb` | CC0-1.0 | used when installed | — | — | downloaded from files.rcsb.org when you fetch |
| `afdb` | CC-BY-4.0 | used when installed | — | — | downloaded from alphafold.ebi.ac.uk when you fetch |
| `cod` | CC0-1.0 | used when installed | — | — | downloaded from www.crystallography.net when you fetch |
| `materials-project` | CC-BY-4.0 | opt-in | — | `MP_API_KEY` | downloaded from api.materialsproject.org when you fetch |
| `materials-project-nc` | CC-BY-NC-4.0 | opt-in | (non-commercial) | an acknowledgment | downloaded from api.materialsproject.org when you fetch |
| `oqmd` | CC-BY-4.0 | used when installed | — | — | downloaded from oqmd.org when you fetch |

Never used by the Builder (not imported, run or fetched): Open Babel
(`openbabel`), ToBaCCo (`tobacco`), AuToGraFS (`autografs`), mBuild
(`mbuild`), Polyply (`polyply`) and the `mp-api` client.

Every PORMAKE result carries these lines in its record, and
`mace build setup pormake` shows them first:

```text
Built with PORMAKE (MIT License). Cite: S. Lee, B. Kim, H. Cho, H. Lee, S. Y. Lee, E. S. Cho and J. Kim, ACS Appl. Mater. Interfaces 13, 23647 (2021), doi:10.1021/acsami.1c02471
PORMAKE's block library draws on ToBaCCo: Y. J. Colón, D. A. Gómez-Gualdrón and R. Q. Snurr, Cryst. Growth Des. 17, 5801 (2017), doi:10.1021/acs.cgd.7b00848
PORMAKE's block library also draws on CoRE MOF 2019: Y. G. Chung et al., J. Chem. Eng. Data 64, 5985 (2019), doi:10.1021/acs.jced.9b00835
Net topologies from RCSR: M. O'Keeffe, M. A. Peskov, S. J. Ramsden and O. M. Yaghi, Acc. Chem. Res. 41, 1782 (2008), doi:10.1021/ar800124u
MACE asserts no license on the generated structure. Upstream terms for reference: PORMAKE MIT; ToBaCCo code LGPL-3.0 / GPL-3.0; CoRE MOF 2019 dataset CC BY 4.0; some PORMAKE blocks originate from Cambridge Structural Database entries.
```

## Build records and rebuilds

Every structure the Builder writes has a **build record** beside it: for
`C32_tube_8-0.extxyz`, the file `C32_tube_8-0.build.json`. The record holds
the recipe (the kind, every setting with where its value came from, the seed
of a random kind, the input structure by path and fingerprint) and the
versions of MACE, Python and each component used, with the result's
fingerprint and its provenance: the source and license of fetched data, the
attribution lines of a framework, the license tag and acknowledgment of an
opt-in, the GPU device, the job and candidate of an enumeration. The
**Build** tab shows these rows for the open structure, and `mace build show`
prints the same rows (`--json` as pairs).

`mace build rebuild` (the **Rebuild** button of the Build tab, the MCP tool
`builder_rebuild`) runs the recipe again and compares the result with the
record's fingerprint, or with the saved file when the fingerprint differs.
The fingerprint is the identity of the exact numbers written: an equal
fingerprint proves the same structure, and a different one (a rebuild on
another CPU can differ in the last digits) is decided by the comparison.
How it compares is the kind's **replay** class:

- **exact:** the same structure; positions and the lattice may differ by float
  noise up to 10⁻⁶ Å.
- **tolerance:** a kind whose result can move slightly between machines (an
  embedding, a packing, a force-field cleanup) is the same within its
  tolerance in Å (the **Replay** column of the tables).
- **stored:** a result that cannot be reproduced bit for bit (MatterGen, an
  MLIP screen, a database search, a quasirandom structure): the rebuild keeps
  the stored result, and says `different` when a file you give it to compare
  does not match that result.

The verdict and the exit status of `mace build rebuild`:

| Verdict | Exit status | Means |
|---|---|---|
| `same` | 0 | the rebuilt structure is the recorded one |
| `within_tolerance` | 0 | it agrees within the kind's tolerance |
| `different` | 1 | it differs |
| `stored` | 0 | the kind is not reproducible; the stored result stands |
| `refused` | 2 | the rebuild could not run (its reason is printed) |

When a component's version changed since the build, the rebuild says so as
**drift** (`drift: rdkit 2026.9.1 -> 2026.10.0`), beside the verdict. A
structure edited after it was built no longer matches its record, so the
Build tab and `mace build save` say so instead of using the record.

## Saving to materials.db

`mace build save FILE` (the Build tab's **Save…**, or
`mace build run KIND --save`) stores a built structure and its record in
`materials.db` (`--db PATH`; default `materials.db` in the current folder).
The material id is `--name`, or one made from the kind and its numbers
(`supercell-2-2-2`); the structure is written as `<material id>.cif` (3D) or
`.extxyz` (2D, 1D and 0D) with its record, in `--folder DIR` (default: the
file's folder). A
file changed after it was built is refused. `mace build run --material ID`
builds from a saved material, and the new record names it as its input.

A **material class** is a named, versioned description of a family of
structures: a base (a material, a file or a recipe), its sites, the
modifications allowed and, optionally, an enumeration. **Save as Class…** in
the Build tab or the gallery, and `mace build class save`, save one into the
project library (`.mace/builder/classes` in the project folder) or your user
library; `mace build class list` and `show` list and print them, and
`mace build class apply NAME@VERSION --out DIR` enumerates one into a job
folder. Saving the same class again changes nothing; other content under an
existing name and version is refused.

```bash
mace build run supercell --input MgO.cif --supercell-matrix "2 0 0 0 2 0 0 0 2" --save
mace build class save supercell-2-2-2 --name mgo-supercell
mace build class list
```

## Enumerations

The enumerating kinds write a **job folder** of candidates instead of one
structure: `enumerate.groups`, `enumerate.substitute`, `enumerate.enumlib`,
`enumerate.sqs`, `framework.enumerate`, `generate.pyxtal`,
`generate.pyxtal_molecular`, `generate.mattergen` and `nano.orderings`. The
folder holds `job.json` (the recipe, the seed and the state), `index.jsonl`
(one line per candidate) and the candidate files under `candidates/`.

- **The cap.** A job stops at **Maximum candidates** (`jobs.max_candidates`,
  default 10,000; `--jobs-max-candidates N`), and says so.
- **The estimate.** Every run first shows its estimate: candidates, disk and
  time. A run is **large** above 1,000 candidates, 1 GB on disk or 10 minutes
  (each threshold set by `MACE_BUILDER_LARGE_COUNT`, `MACE_BUILDER_LARGE_GB`
  and `MACE_BUILDER_LARGE_MINUTES`); a large run starts only after you confirm
  it: the GUI asks, `mace build run` asks on a terminal or takes `--yes`, and
  the MCP tools take `confirm_large`.
- **Resume.** `job.json` is rewritten every 100 candidates; a stopped job goes
  on with `mace build run --resume OUT` (or **Resume** in the panel) with the
  recipe and seed of `job.json`.
- **The gallery.** In the GUI the enumerate panel shows the candidates as they
  come; the gallery filters them by label, formula and periodicity and saves
  the selection to materials.db or as a class.
- **The listing.** `mace build jobs OUT` prints `job.json` and the index lines
  as JSON (`--offset`, `--limit`, at most 500 lines).

```bash
mace build run enumerate.sqs --input CuAu.cif --sqs-composition "Cu=0.5, Au=0.5" --out sqs-job
mace build run --resume sqs-job
mace build jobs sqs-job --limit 20
```

## Screening and the hand-off to a workflow

The **Build › Builder › Screen** kinds take an enumeration's job folder (or the index of
an earlier screen) and write a screen folder `screen-<hash>/` inside it, with
`screen.json` and one `index.jsonl` line per candidate; each step keeps the
survivors of the one before.

1. **Remove Duplicates (spglib)…** drops a candidate whose formula, space group
   and Wyckoff sites equal a kept one's and whose volume per atom differs by at
   most a fraction (`dedupe.volume_tol`, 0.01); **Remove Duplicates (pymatgen
   StructureMatcher)…** uses pymatgen's matcher instead.
2. **MLIP Pre-screen…** relaxes (OPT) or evaluates (SP) every survivor with a
   machine-learned potential from `mace preopt` on the GPU device (see
   [GPU steps](#gpu-steps)), and records the energy per atom, the volume change
   and the largest force with the model, its tier and its training reference.
3. **Rank Screened Candidates…** orders them by energy per atom, volume change
   or largest force and keeps the best (10 by default). Energies from
   different methods are never compared; a screen that holds two methods'
   lines is refused with "energies from different methods are never compared:
   rank one method at a time".
4. **Send Top Candidates to a Workflow…** (**Send to Workflow** in the screen
   panel) writes `workflow-<hash>/` with the best candidates as CIFs in
   `inputs/` (as built, or the MLIP-relaxed geometry), a `workflow_spec.json`
   and a `README.txt` of their ranks and numbers. The spec names no method,
   basis or resources, so `mace workflow --spec` plans every step with
   `mace workflow`'s own defaults (the `full_electronic` template unless you
   pick another; the CRYSTAL method and spin-polarized settings unchanged).

The screen folders live in the job folder. With **Save survivors** on (the
default), the MLIP pre-screen also saves each screened candidate into
materials.db as a run, which the Database explorer's Calculations view lists.

## Biomolecules

The **Build › Builder › Biomolecules** kinds work on proteins and nucleic acids read
from a PDB or mmCIF file, fetched (**Build › Builder › Fetch › Structure from the
PDB…**, **Build › Builder › Fetch › Predicted Protein from AlphaFold DB…**) or built.
Such a file is read as a molecule (0D), with its residues and chains; any
other periodic structure is refused. The GUI opens `.pdb` files and
macromolecular `.cif` files; `.ent` and `.mmcif` files are read by
`mace build run --input` and the MCP tools.

- **Repair Protein (PDBFixer)…** adds missing heavy atoms (and, when asked,
  missing residues), replaces nonstandard residues, keeps or removes the
  heterogens and waters, and adds hydrogens for a pH (7.0 by default).
- **Protonate (PDB2PQR and PROPKA)…** sets protonation states and charges
  for a pH with PDB2PQR and PROPKA (force field PARSE by default).
- **Trim to a Cluster Model…** keeps what lies within a radius (6 Å by
  default) of a residue or of picked atoms, as whole residues, and caps the
  cut bonds with hydrogen.
- **Secondary Structure…** assigns helices and strands from the backbone's
  hydrogen bonds (MACE's own assignment) and reports them.
- **Peptide from a Sequence…** builds a peptide with PeptideBuilder:
  extended, α-helix, β-sheet or your own φ and ψ.
- **DNA or RNA Helix…** builds B-DNA, A-DNA or A-RNA, single or double
  stranded, from fiber models shipped with MACE; **DNA or RNA Helix (3DNA
  fiber)…** runs your own 3DNA `fiber` program instead.

**The protein view.** A protein can be drawn as a cartoon: Inspector ›
Rendering › Style › Cartoon (proteins), Settings › Viewport › Atom drawing ›
Cartoon, or **Draw as a cartoon** in the Inspector's Biomolecule section.
Helices are ribbons, strands arrows and the coil a thin tube; ligands, ions,
waters and the selected residues stay ball and stick. The shape (Ribbon,
Tube, Trace), helix width, coil radius, strand arrows, opacity and
smoothness are kept per document, with defaults in Settings; the colors are
by chain, residue, structure, position (N to C terminus), B-factor (pLDDT
for an AlphaFold model) or your own chain colors. A Build result over 5,000
atoms opens view-only (see [docs/gui.md](gui.md#building-structures)).

## Topologies

**Build › Builder › Frameworks** holds three ways to name the net of an open crystal
(a framework is first reduced to its building units, or read atom by atom):

- **Identify Topology (RCSR)…** matches against the RCSR list of 3-periodic
  nets that ships with MACE (the same list as `mace analyze topology`).
- **Identify Topology (CrystalNets.jl)…** runs CrystalNets.jl in your own
  Julia (600 s at most; `MACE_CRYSTALNETS_TIMEOUT` sets the seconds).
- **Identify Topology (EPINET, non-commercial)…** matches against EPINET's
  14,645 nets, an opt-in for non-commercial work:
  `mace build setup epinet --accept-academic-license` records the dated
  acknowledgment and downloads the nets once from the Australian National
  University's record (never shipped with MACE). **Framework from an EPINET
  Net (non-commercial)…** builds a PORMAKE framework on one of them. Every
  EPINET result is tagged "(non-commercial)".

The topology panel shows the match with its citation; for an RCSR match,
**Show net** draws the net over the structure in the viewport.

```bash
mace build setup epinet --accept-academic-license --yes
```

## GPU steps

Two kinds use a GPU: `generate.mattergen` and `screen.mlip`. They run on the
device of the GUI's GPU setting (Settings), which `MACE_GUI_GPU` overrides on
the command line and in the GUI; the default device is 0. In a SLURM job
without a GPU the device is "none". The device is recorded in the build
record.

## Examples

The example suite's Builder section is `examples/suite/builder/`, titled
"Builder recipes" in the suite's `MANIFEST.json`: structures made with
`mace build run`, each in `examples/suite/builder/<family>/<recipe>/` beside
its build record, so `mace build rebuild <file> --root <its folder>` replays
one. `mace examples path` prints the suite folder (unpacked first):

```bash
mace examples path
```

## Limits

- A build stops at 250,000 atoms; the supercell, slab, defect and packing
  kinds refuse a larger result before building it. In the GUI a Build result
  over 5,000 atoms opens view-only (see
  [docs/gui.md](gui.md#building-structures)).
- An enumeration stops at **Maximum candidates** (10,000 by default); a
  listing (`mace build jobs`) shows at most 500 index lines at a time.
- A fetch reads 200 MB at most per answer; **Search Open Databases…** lists
  at most 500 rows.
- **Sketch Molecule…** takes at most 200,000 characters of molfile or SMILES.
- **Reduce Symmetry…** lists only the chosen cell's own subgroups when the
  group has more than 384 operations in that cell.

## Citing

Each kind's citations are in its build record and in
[docs/citations.md](citations.md#the-builder-mace-build-the-guis-build-menu).
