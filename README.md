# MACE - Mendoza Automated CRYSTAL Engine

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/hero-on-dark.svg">
    <img src="docs/logo/hero.svg" alt="MACE" width="420">
  </picture>
</p>

<p align="center">
  <strong>A scientific computing toolkit for CRYSTAL, Quantum ESPRESSO and LAMMPS workflows</strong>
</p>

<p align="center">
  <strong>Version 1.2.0</strong> (preview)
</p>

<p align="center">
  <a href="docs/gui.md">GUI guide</a> ·
  <a href="docs/cli.md">Command reference</a> ·
  <a href="INSTALLATION.md">Installation</a> ·
  <a href="DOCUMENTATION.md">Technical documentation</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

---

MACE automates [CRYSTAL](https://www.crystal.unito.it/) calculations on
clusters, from a CIF to optimized structures, band structures, densities of
states, phonons and spectra. It writes the decks, submits and tracks the jobs,
recovers failed runs, and runs each next step of a workflow by itself. The
MACE GUI shows a folder's structures, runs, plots and database in your web
browser, and the `mace` command does everything from a terminal.

Since 1.2.0 MACE also runs [Quantum ESPRESSO](https://www.quantum-espresso.org/)
(`pw.x`: SP and OPT) and [LAMMPS](https://www.lammps.org/) (SP, OPT and MD
with the UFF4MOF or UFF force field), and one workflow can hand a structure
from one code to the next.

MACE is a separate tool that drives these codes; it includes none of them.
Every CRYSTAL user needs their own CRYSTAL license; Quantum ESPRESSO and LAMMPS
are GPL-2.0 programs that you or your cluster install.

## Getting started

1. **Install MACE on your cluster** (required for full use): the codes run
   there, so job submission, workflows, job tracking, callbacks and recovery
   need MACE there.
2. **On your own computer, you need at minimum one of:** ssh and a browser
   (with the standalone connect script, no Python), VS Code Remote-SSH, a
   plain ssh tunnel, or a local MACE for `mace gui connect`. A local install
   alone prepares inputs and shows copied outputs, but does not run jobs.
3. **Open the GUI:** find your OS and terminal in
   [Choose your setup](docs/gui.md#choose-your-setup) and follow that section.

[INSTALLATION.md, "Where to install"](INSTALLATION.md#where-to-install)
explains each side.

## Install

```bash
git clone https://github.com/DjokicMa/MACE.git
cd MACE
pip install -r requirements.txt      # Python 3.11 or newer
python setup_mace.py --add-to-path   # optional: puts `mace` on your PATH
```

On a cluster, install the packages into the Python your job scripts load
too, and run `mace site` once. To update later, run `mace update`
([docs/update.md](docs/update.md)). [INSTALLATION.md](INSTALLATION.md) has the
details, what each optional package and external program adds (Quantum
ESPRESSO and LAMMPS included), and what changed since 1.1.4.

## Quick start: the GUI

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/gui-dark.png">
  <img src="docs/images/gui-light.png" alt="The MACE GUI showing the MgO example: the explorer, the 3D structure with its atom table, and the inspector" width="720">
</picture>

```bash
mace gui --dir . --open           # on your own computer
mace gui connect --gateway me@hpcc.example.edu --node dev-node-01 --dir ~/runs
                                  # from your computer: start it on a cluster node,
                                  # tunnel to it and open your browser, in one step
```

In VS Code Remote-SSH, run `mace gui --dir ~/runs` in the integrated terminal
and Ctrl+click the link it prints. Every setup (Windows, macOS, Linux;
PowerShell, MobaXterm, VS Code, plain ssh) has its own steps in
[Choose your setup](docs/gui.md#choose-your-setup).
The server only listens on 127.0.0.1 and asks for a sign-in token; nothing is
installed on your laptop. Try it on [`examples/gui`](examples/gui), or on
[`examples/suite`](examples/suite): real inputs and outputs for a porous framework,
a dense crystal, a 2D slab, a 1D polymer and a molecule (`mace examples`).

## Quick start: the command line

```bash
mace site                                   # new cluster: account, partition, CRYSTAL module
mace workflow --interactive                 # plan OPT -> SP -> BAND/DOSS/FREQ; MACE runs each step
mace convert --cif-dir ./cifs               # or by hand: CIFs to D12 decks
mace convert --code qe --cif-dir ./cifs     # the same CIFs as Quantum ESPRESSO inputs (or --code lammps)
mace submit ./cifs                          # submit them to SLURM
mace run dia_sp.d12 dia_band.d3             # small decks on a dev node, no SLURM
mace monitor                                # what MACE tracks
mace plotting                               # plot what is in this folder
mace --help                                 # every command, in groups
```

## What it does

**In the GUI** ([docs/gui.md](docs/gui.md)):
- Structures with symmetry, an editor and builders (supercells, slabs,
  defects, Clean geometry), molecules, slabs and polymers
- The Build menu and Build tab: molecules, fetched crystals, frameworks,
  nanostructures, surfaces, polymers, proteins, enumerations and screening,
  each result with a build record that rebuilds it ([docs/builder.md](docs/builder.md))
- Optimizations step by step with Run Analysis (energy, the four convergence
  criteria against their thresholds), Compare, and two documents side by side
- Band, DOS, IR, Raman and FREQ plots (normal modes animated, peaks linked to
  modes), cube volumes with isosurfaces, slices and property maps, image export
- Calculation Setup and Batch Setup for CRYSTAL, Quantum ESPRESSO and LAMMPS
  (the Code menu), which write the same inputs as the CLI, with a
  [Magnetic order](docs/gui.md#magnetic-order) row for the collinear spin
  orderings of a structure; Submit, the Jobs panel and the Cluster view (nodes,
  limits, quotas, a job's progress and ETA)
- The Workflows view, and [New Workflow…](docs/gui.md#new-workflow) with a
  code for each step
- `materials.db` browsing, and building or updating a database from a folder

**On the command line** ([docs/cli.md](docs/cli.md)):
- Codes: CRYSTAL by default, Quantum ESPRESSO and LAMMPS with `--code qe` or
  `--code lammps` ([docs/QE.md](docs/QE.md), [docs/LAMMPS.md](docs/LAMMPS.md));
  `mace next` writes the next calculation from a run of any code, and
  `mace codes` shows what each installed build runs ([docs/versions.md](docs/versions.md))
- Workflows: `mace workflow`, with automatic recovery (`mace recover`); a step
  can run in another code than the step it starts from; between CRYSTAL and
  Quantum ESPRESSO it takes the closest functional the code has
  ([docs/workflows.md](docs/workflows.md))
- Decks: `mace convert`, `opt2d12`, `opt2d3`, `opt2cif`, checked with `mace preflight`
- Magnetic orderings: `mace convert --magnetic-order` writes one CRYSTAL or
  Quantum ESPRESSO input per symmetry-distinct collinear ordering, and
  `mace database --action orderings` shows what each run reached
  ([Magnetic orderings](docs/cli.md#magnetic-orderings))
- Jobs: `mace submit` (also as SLURM job arrays), `mace run` on a dev node,
  `mace monitor`, `mace completion`, `mace cluster`
- Results: `mace analyze` (also structure analysis: porosity, PXRD, topology,
  [docs/analysis.md](docs/analysis.md)), `mace plotting`, `mace database`,
  `mace animate` (normal modes and trajectories as GIF, WebM or MP4),
  `mace slice` (a cube along any plane)
- Structures: `mace build` (every Builder kind, [docs/builder.md](docs/builder.md)),
  `mace supercell`, `mace transform` (rotate and translate atoms)
- Force fields, tight binding and ML potentials: `mace calc`
  ([docs/calculators.md](docs/calculators.md))
- Mechanical properties: ELASTCON, EOS, QHA and CPHF decks (`mace opt2d12`
  choices 4-7) and their analysis (`mace analyze elastic`); phonons with phonopy
  (`mace opt2d12` choice 8, `mace analyze phonopy`); transport relaxation times:
  `mace tau`
- Special systems: charged systems and ion clusters (`mace ions`), point
  defects (`mace defects`), starting geometries (`mace preopt`, `mace mlip`)
- Any SLURM, PBS Pro, OpenPBS or Torque cluster, or MACE's local queue
  ([docs/schedulers.md](docs/schedulers.md)): site settings for job scripts
  (`mace site`, [Site settings](docs/cli.md#site-settings-mace-site-sitetoml))
- Agents and editors: MACE's 44 tools over the Model Context Protocol
  (`mace mcp`; `mace mcp --check` counts them, [docs/mcp.md](docs/mcp.md))
- Examples: `mace examples` lists and copies the bundled example suite

## Documentation

- [INSTALLATION.md](INSTALLATION.md) - installation, requirements, other clusters
- [docs/update.md](docs/update.md) - updating MACE here and on your cluster (`mace update`)
- [docs/gui.md](docs/gui.md) - the MACE GUI
- [docs/ssh-setup.md](docs/ssh-setup.md) - SSH keys, agents and `~/.ssh/config` for `mace gui connect`
- [docs/cli.md](docs/cli.md) - every command and its options
- [docs/builder.md](docs/builder.md) - the Builder (`mace build`, the GUI's Build menu): every kind, what it needs, its license
- [docs/workflows.md](docs/workflows.md) - workflows across codes: what each step starts from, what never crosses, method matching, the handoff answers
- [docs/schedulers.md](docs/schedulers.md) - job schedulers (SLURM, PBS Pro, OpenPBS, Torque) and the local queue
- [docs/QE.md](docs/QE.md) - Quantum ESPRESSO: what MACE runs in QE, pseudopotentials, site keys, commands
- [docs/LAMMPS.md](docs/LAMMPS.md) - LAMMPS: what MACE runs in LAMMPS, UFF typing, site keys, commands
- [docs/versions.md](docs/versions.md) - code versions: the CRYSTAL, Quantum ESPRESSO and LAMMPS versions MACE checks and how it picks the installed one
- [docs/preopt.md](docs/preopt.md) - starting geometries (`mace preopt`, the GUI's Clean)
- [docs/analysis.md](docs/analysis.md) - structure analysis (`mace analyze <tool>`: porosity, PXRD, topology, ...)
- [docs/properties.md](docs/properties.md) - properties: what the database stores and what the GUI shows
- [docs/calculators.md](docs/calculators.md) - force fields, tight binding and ML potentials (`mace calc`)
- [docs/cli.md, "Magnetic orderings"](docs/cli.md#magnetic-orderings) - collinear spin orderings (`mace convert --magnetic-*`); in the GUI, Setup's [Magnetic order](docs/gui.md#magnetic-order) row
- [docs/mcp.md](docs/mcp.md) - MACE's 44 tools for agents and editors (`mace mcp`)
- [docs/defects/README.md](docs/defects/README.md) - point defects
- [DOCUMENTATION.md](DOCUMENTATION.md) - technical documentation: workflows,
  job arrays, phonons, the database, architecture
- [mace/codes/crystal/d12/README.md](mace/codes/crystal/d12/README.md) and [mace/codes/crystal/d3/README.md](mace/codes/crystal/d3/README.md) - CRYSTAL's deck generators
- [mace/README.md](mace/README.md) - the `mace` package, folder by folder
- [docs/developer/code_integration.md](docs/developer/code_integration.md) - adding a code
- [CHANGELOG.md](CHANGELOG.md) - what changed, and how to upgrade
- [docs/citations.md](docs/citations.md) - the software and methods to cite

## Citation

If you use MACE in your research, please cite it. GitHub's **"Cite this
repository"** button (from `CITATION.cff`) gives the same reference. Please
also cite CRYSTAL and the methods and libraries your results depend on
([docs/citations.md](docs/citations.md)).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18635425.svg)](https://doi.org/10.5281/zenodo.18635425)

> Djokic, M., Maldonado-Lopez, D., Lewis, B., Comaskey, W. P., & Mendoza-Cortes, J. L. (2026). Mendoza Automated CRYSTAL Engine (MACE). Zenodo. https://doi.org/10.5281/zenodo.18635425

```bibtex
@software{djokic_2026_mace,
  author       = {Djokic, Marcus and
                  Maldonado-Lopez, Daniel and
                  Lewis, Brandon and
                  Comaskey, William P. and
                  Mendoza-Cortes, Jose L.},
  title        = {Mendoza Automated CRYSTAL Engine (MACE)},
  year         = 2026,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.18635425},
  url          = {https://doi.org/10.5281/zenodo.18635425}
}
```

That DOI covers every version and always resolves to the latest archived
release. To cite the exact version you used, use its own DOI instead:

| Version | DOI |
|---|---|
| 1.0.0 | [10.5281/zenodo.18635426](https://doi.org/10.5281/zenodo.18635426) |

## Authors

Marcus Djokic (primary developer); Daniel Maldonado Lopez, Brandon Lewis and
William Comaskey (contributors); Prof. Jose Luis Mendoza-Cortes (PI), Mendoza
Group, Michigan State University. See [AUTHORSHIP.md](AUTHORSHIP.md).

## License

MIT - see [LICENSE](LICENSE). Copyright (c) 2021-2026 Marcus Djokic, Mendoza
Group, Michigan State University.

**Third-party code in the GUI** (`mace/gui/static/`), each with its license
beside it: 3Dmol.js 2.5.5 (BSD-3-Clause, with the libraries its build
bundles in `vendor/3dmol/THIRD_PARTY_LICENSES.txt`), the Lucide 0.469 icons
(ISC; Feather, MIT), and the VESTA and Jmol element colors of pymatgen's
`ElementColorSchemes.yaml` (MIT, The Materials Project / LBNL; commit
9100860d, regenerated by `mace/gui/tools/make_element_colors.py`). The
colorblind-safe element colors beside them are MACE's own (MIT), made from
the Okabe–Ito hues (see `element_colors.LICENSE.txt`). The editor themes
(Catppuccin, Dracula, Gruvbox, Nord, One Dark, Solarized, Tokyo Night) use
the colors their projects publish, each under MIT (`css/THEMES.LICENSE.txt`). plotly.js
(MIT) is served from your installed `plotly` package, not shipped. The MACE
logo (`docs/logo/`) is part of this repository (MIT). The ML potentials of
`mace mlip` are third-party models with their own licenses, shown before
they are downloaded ([docs/preopt.md](docs/preopt.md#ml-potentials)).

**Third-party data:** `mace/analysis/rcsr_data/3dall.txt.xz` is the
Reticular Chemistry Structure Resource's list of 3-periodic nets
(<http://rcsr.net>, downloaded 2026-10-22, unmodified), used to identify
topologies. RCSR states no license or terms of use for it; it is RCSR's work,
redistributed with credit and not covered by MACE's MIT License. Please cite
M. O'Keeffe, M. A. Peskov, S. J. Ramsden and O. M. Yaghi, Acc. Chem. Res. 41,
1782 (2008), doi:10.1021/ar800124u (`rcsr_data/NOTICE.txt`).

**Optional third-party software and data the Builder uses**
([docs/builder.md](docs/builder.md#licenses-and-opt-ins)): none is installed
with MACE except ASE and spglib, and only the two data sets marked "shipped
with MACE" are in the repository. An opt-in is offered only after its dated
acknowledgment or your own key, and its results are tagged. The licenses are
the ones MACE's code records (`mace/builder/licenses.py`).

| Component | What | License | How MACE gets it |
|---|---|---|---|
| `ase` | ASE | LGPL-2.1-or-later | `requirements.txt` |
| `rdkit` | RDKit | BSD-3-Clause | pip, optional |
| `ketcher` | Ketcher 3.18.0 (with Indigo) | Apache-2.0 | `mace build setup ketcher` (downloaded once) |
| `pormake` | PORMAKE 0.2.3 | MIT | `mace build setup pormake` (its own environment) |
| `crystalnets` | CrystalNets.jl | MIT | your own install |
| `pymatgen` | pymatgen | MIT | pip, optional |
| `enumlib` | enumlib | MIT | your own install |
| `bsym` | bsym | MIT | pip, optional |
| `icet` | icet | MPL-2.0 | pip, optional |
| `pyxtal` | PyXtal | MIT | pip, optional |
| `mattergen` | MatterGen 1.0.3 and its weights | MIT | `mace build setup mattergen` (its own environment) |
| `packmol` | Packmol | MIT | pip, optional (the `packmol` program) |
| `pdbfixer` | PDBFixer | MIT | pip, optional |
| `openmm` | OpenMM | MIT (API, Reference and CPU platforms); LGPL (CUDA and OpenCL platforms) | pip, optional |
| `peptidebuilder` | PeptideBuilder | MIT | pip, optional |
| `biopython` | Biopython | Biopython License Agreement | pip, optional |
| `pdb2pqr` | PDB2PQR | BSD-3-Clause | pip, optional |
| `propka` | PROPKA | LGPL-2.1 | pip, optional |
| `3dna` | 3DNA v2.4.9 or later (`fiber`) | BSD-3-Clause | your own install |
| `3dna-nc` | 3DNA v2.4.8 (`fiber`) | CC-BY-NC-4.0 | your own install; opt-in (acknowledgment) |
| `dssr` | DSSR | DSSR (free for academic users) | your own install; opt-in (acknowledgment) |
| `spglib` | spglib | BSD-3-Clause | `requirements.txt` |
| `rcsr` | RCSR nets (`mace/analysis/rcsr_data/`) | no license or terms stated | shipped with MACE |
| `fiber-models` | Nucleic-acid fiber models (`mace/builder/data/fiber/`) | BSD-2-Clause | shipped with MACE |
| `epinet` | EPINET nets | CC-BY-NC-SA-4.0 | `mace build setup epinet` (downloaded once); opt-in (acknowledgment) |
| `rcsb` | RCSB PDB entries | CC0-1.0 | fetched by the user |
| `afdb` | AlphaFold DB models | CC-BY-4.0 | fetched by the user |
| `cod` | COD entries | CC0-1.0 | fetched by the user |
| `materials-project` | Materials Project data | CC-BY-4.0 | fetched by the user; opt-in (`MP_API_KEY`) |
| `materials-project-nc` | Materials Project non-commercial data | CC-BY-NC-4.0 | fetched by the user; opt-in (acknowledgment) |
| `oqmd` | OQMD entries | CC-BY-4.0 | fetched by the user |

Issues and contributions: GitHub Issues and pull requests (fork, branch, add
tests for new behavior).
