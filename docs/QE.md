# Quantum ESPRESSO in MACE

MACE writes, runs, recovers and stores plane-wave DFT calculations with
Quantum ESPRESSO's `pw.x`, next to CRYSTAL23 and LAMMPS. Quantum ESPRESSO is
new in MACE 1.2.0. This page says what MACE runs in Quantum ESPRESSO, how to
point MACE at `pw.x` and its pseudopotentials, the commands, and what is stored
and shown. The command reference is [cli.md](cli.md); the GUI's Setup pane is
[Calculation Setup](gui.md#calculation-setup).

## What MACE runs

Two calculation types run in Quantum ESPRESSO: **SP** (a single point,
`calculation = 'scf'`) and **OPT** (a geometry optimization, `relax` or
`vc-relax`). OPT is the default of `mace convert --code qe`. What an OPT
optimizes is one question, "What to optimize", whose choices depend on the
dimensionality:

| Choice | 3D | 2D | 1D | 0D |
|---|---|---|---|---|
| Atoms only (`relax`) | yes | yes | yes | yes (the only one) |
| Cell and atoms (`cell_dofree = 'all'`) | yes | - | - | - |
| In-plane cell and atoms (`'2Dxy'`) | - | yes | - | - |
| Chain length and atoms (`'x'`) | - | - | yes | - |
| Cell only (every atom fixed) | yes | - | - | - |
| Cell shape and atoms (constant volume, `'shape'`) | yes | - | - | - |

The flags are `--opt-cell-relax` (cell and atoms), `--qe-cell-only` and
`--qe-cell-dofree`. A hybrid functional (HSE06, the default, PBE0, B3LYP, ...)
optimizes the atoms only, because Quantum ESPRESSO's hybrid stress does not
match the energy: the run says so in a note, and asking for a cell relaxation
is refused:

> Quantum ESPRESSO does not run cell relaxation with hybrid functionals (it runs: atoms only)

A spin-polarized meta-GGA (SCAN, r2SCAN, SCAN0) has no stress in `pw.x`
either, so it also runs atoms only. A molecule's box is never relaxed.

Refused, with the reason on every surface (CLI, GUI, MCP, workflow plan):

> FREQ in Quantum ESPRESSO arrives in MACE 1.2.1

> BAND in Quantum ESPRESSO arrives in the MACE 1.2.0 full release

> DOSS in Quantum ESPRESSO arrives in the MACE 1.2.0 full release

> Quantum ESPRESSO does not run MD (it runs: SP, OPT)

> MACE runs Quantum ESPRESSO with DFT functionals only; Hartree-Fock is not offered for Quantum ESPRESSO

> 3c composites need CRYSTAL's Gaussian basis; not available in Quantum ESPRESSO

> Quantum ESPRESSO does not run noncollinear spin (it runs: closed, collinear)

> Quantum ESPRESSO does not run DFT+U (it runs: plain DFT)

Every other calculation type of MACE (ELASTIC, EOS, TRANSPORT, ...) is refused
the same way ("Quantum ESPRESSO does not run ELASTIC (it runs: SP, OPT)"). The
functionals are those of `--method-functional` in `mace convert --code qe
--help`, by rung (LDA, GGA, meta-GGA, hybrid, and the nonlocal vdW-DF family);
the dispersion corrections are Grimme D3 (BJ or zero damping, with or without
the three-body term), D2, Tkatchenko-Scheffler and MBD (`--method-dispersion`).

### Defaults

Every default is adjustable. The Setting column is the name of the row in
Setup and in the questions `mace convert --code qe` asks; `mace convert --code
qe --explain-defaults FILE` prints every resolved default with where it comes
from.

| Setting | Flag | SP | OPT |
|---|---|---|---|
| Functional | `--method-functional` | HSE06 | HSE06 |
| Dispersion correction | `--method-dispersion` | D3BJ | D3BJ |
| Spin polarized | `--spin-polarized` | Yes | Yes |
| Starting magnetization | `--spin-initial-moment` | 0.1 | 0.1 |
| Smearing for a floating moment | `--qe-float-smearing` | 0.005 Ry | 0.005 Ry |
| Wavefunction cutoff hint | `--qe-cutoff-hint` | hint:normal | hint:high |
| SCF tolerances | `--scf-tier` | Standard | Standard |
| SCF energy tolerance | `--scf-energy-tol` | 1e-7 Ry | 1e-6 Ry |
| SCF max cycles | `--scf-max-cycles` | 300 | 300 |
| Smearing | `--scf-smearing` | No | No |
| Smearing width | `--scf-smearing-width` | 0.02 Ry | 0.02 Ry |
| Convergence | `--opt-tier` | - | Standard |
| Force tolerance (largest component) | `--opt-grad-rms-tol` | - | 0.001 Ry/bohr |
| Energy tolerance | `--opt-energy-tol` | - | 1e-4 Ry |
| Max optimization steps | `--opt-max-steps` | - | 400 |
| Relax the cell | `--opt-cell-relax` | - | Yes (No with a hybrid functional, the default) |
| Max ionic step | `--opt-trust-radius-max` | - | 0.8 bohr |
| Stress tolerance | `--qe-press-conv-thr` | - | 0.5 kbar (when the cell is relaxed) |

- The wavefunction cutoff is twice the pseudopotential family's cutoff hint
  (the hints are in Ha, `pw.x` takes Ry) for the largest element, unless
  `--qe-ecutwfc` is given; the charge-density cutoff is 4 × that
  (`--qe-ecutrho`).
- The k-point mesh comes from the cell lengths (`--k-grid` or `--k-spacing`
  set it yourself).
- Energies are shown and typed in Ry, forces in Ry/bohr and the ionic step in
  bohr, as `pw.x` takes them.
- Settings › Calculation defaults' **Functional** (Quantum ESPRESSO) sets the
  functional of an input made from a CIF (`MACE_SETUP_QE_FUNCTIONAL`, or a
  folder's `[setup] qe_functional`); a follow-up keeps its parent's.

## Dimensionality

MACE runs Quantum ESPRESSO on 3D, 2D, 1D and 0D structures. The dimensionality
is detected from the vacuum (`--dimensionality` sets it), and MACE writes the
box and the Coulomb treatment (`assume_isolated`) for it:

| Dimensionality | Written as | Default treatment | Also offered |
|---|---|---|---|
| 3D (bulk) | the primitive cell (`--qe-cell`) | `none` | `makov-payne` for a charged simple-cubic cell |
| 2D (slab) | the layer centered in a box, 20 Å of vacuum along z | `2D` | `esm` |
| 1D (polymer) | the chain along x, 20 Å of vacuum on y and z | `none` | - |
| 0D (molecule) | the molecule in a box, 20 Å of vacuum | `martyna-tuckerman` | `makov-payne`, `2D`, `none` |

- **Vacuum.** `--qe-vacuum` is the vacuum added around a 2D, 1D or 0D
  structure, in total (default 20 Å). For `assume_isolated = '2D'` the box
  must be more than twice the layer's thickness along z; MACE raises a box
  that is too short and says so.
- **2D: ESM.** `--qe-assume-isolated esm` writes the effective screening
  medium with `esm_bc = 'bc1'` (`--qe-esm-bc`) and the layer at z = 0. On any
  other dimensionality it is refused:

  > ESM is for a 2D slab (INPUT_PW assume_isolated 'esm'): MACE writes it for 2D structures

- **1D.** `pw.x` has no Coulomb truncation for a chain, and the input says
  so:

  > pw.x has no 1D Coulomb truncation: the chain is separated from its images by 20 Å of vacuum on y and z only

- **0D.** Martyna-Tuckerman corrects the energy and the potential and
  `pw.x` computes no stress for it, which is why a molecule's box is not
  relaxed:

  > the molecule is isolated by the Martyna-Tuckerman correction (assume_isolated='martyna-tuckerman') in a 22.7292 × 23.8378 × 22.8605 Å box; pw.x computes no stress for it

  Makov-Payne needs a cubic box, which MACE writes:

  > the molecule's energy is corrected by Makov-Payne (assume_isolated='makov-payne') in a cubic 23.8378 Å box, the cell pw.x's correction needs

- `--qe-periodicity` writes a structure with fewer periodic directions as a
  periodic 3D cell (its box is a lattice vector and nothing is truncated).

### Charged cells

`--net-charge` (Setup's Charged system group) sets `tot_charge` for 3D cells
and molecules:

- **3D:** `pw.x` adds a compensating background, and the input says so:

  > pw.x adds a uniform compensating background (jellium) to a charged cell: compare energies only between cells of the same charge and size

  The charge is per written cell: a structure whose primitive cell is smaller
  is refused until `--qe-cell input` writes it as given. On a charged
  simple-cubic cell `--qe-assume-isolated makov-payne` adds `pw.x`'s
  Makov-Payne terms, which MACE keeps as notes only:

  > pw.x's Makov-Payne terms assume vacuum screening (no dielectric constant) and the whole cell's quadrupole: for a defect in a solid they are not a correction; MACE stores the uncorrected total

  A cell that is not simple cubic is refused:

  > pw.x's Makov-Payne term is right only for a simple-cubic cell (this cell reads as ibrav=2): use a supercell of the conventional cube

- **0D:** a charged molecule is isolated by Martyna-Tuckerman (the default):

  > the ion is isolated by the Martyna-Tuckerman correction: pw.x adds no compensating background

  or by Makov-Payne in its cubic box.

- **2D and 1D** are refused:

  > Quantum ESPRESSO does not run charged 2D cells (it runs: charged 3D cells and charged molecules): a charged slab needs a counter-charge model (ESM electrodes or a gate) chosen per study

  > Quantum ESPRESSO does not run charged 1D cells (it runs: charged 3D cells and charged molecules): pw.x has no 1D Coulomb truncation, so its background would fill the vacuum

## Pseudopotentials

MACE bundles three PseudoDojo norm-conserving, scalar-relativistic tables
(standard accuracy, UPF; CC BY 4.0) and never downloads pseudopotentials:

| Family | Contents | Default for |
|---|---|---|
| `pseudodojo-nc-sr-pbe-0.4` | PBE v0.4.1, 72 elements | every functional but the PBEsol ones |
| `pseudodojo-nc-sr-pbesol-0.4` | PBEsol v0.4.1, 72 elements | PBESOL, PBESOL0, HSEsol |
| `pseudodojo-nc-sr-pbe-0.5` | PBE v0.5, 72 elements (not yet checked in `pw.x`) | - |

A bundled family is unpacked, read-only, the first time a run needs it (or
with `mace qe pseudo unpack`), and every file is checked against the sha256 of
its manifest. Families unpack and install under `MACE_QE_PSEUDO_ROOT`, else the
site's `[qe] pseudo_root`, else `~/.local/share/mace/pseudo`. Each input gets a
checksums file beside it (`<name>.pseudo.sha256`); the job script checks the
files before `pw.x` starts, and a file changed since the input was written
stops the job (`PSEUDO_CHANGED`).

The family of a run is, in order: `--qe-pseudo-family`, the site's `[qe]
default_pseudo_family`, the bundled default for the functional, then your own
folder. `--qe-pseudo-family user` reads your own files from the site's `[qe]
pseudo_dir`. A family you downloaded is installed from its tarball and checked
against its manifest:

```bash
mace qe pseudo list                          # bundled and installed families, licenses, defaults
mace qe pseudo cite pseudodojo-nc-sr-pbe-0.4 # the citations and license of a family
mace qe pseudo unpack pseudodojo-nc-sr-pbesol-0.4
mace qe pseudo install FAMILY --from-tarball PATH
```

The run name carries the family's token (`pdnc04`, `pdnc05`): for example
`diamond_dft_qe_sp_HSE06-D3_pdnc04`. The [mace qe](cli.md#mace-qe) section
lists every option.

## Installing and pointing MACE at pw.x

MACE calls `pw.x`; it does not install Quantum ESPRESSO (an external GPL-2.0
program). On MSU HPCC the built-in module is
`QuantumESPRESSO/7.4.1-foss-2023b`, the version MACE is checked against
(`mace codes` lists it). Elsewhere, name your build in `site.toml`
([Site settings](cli.md#site-settings-mace-site-sitetoml)):

```toml
[modules]
qe = ["QuantumESPRESSO/7.4.1-foss-2023b"]   # the modules a QE job loads

[qe]
pw = "pw.x"                 # the executable (default pw.x)
bin_dir = "/opt/qe/bin"     # pw.x from this folder; without [modules] qe, no module is loaded
threads = 1                 # OMP_NUM_THREADS of a QE job (1 to 256; default 1)
pools = "auto"              # k-point pools (pw.x -nk): "auto" (default) or a number
pseudo_root = "/opt/mace/pseudo"     # where families unpack and install
pseudo_dir = "/home/me/my_upf"       # your own pseudopotential files (qe.pseudo_family user)
default_pseudo_family = "pseudodojo-nc-sr-pbesol-0.4"

[resources.qe]              # a QE job's size; [resources.qe.OPT] for one calculation type
ntasks = 16
walltime = "12:00:00"
```

`mace site show` prints each of these with where its value comes from. With
`pools = "auto"`, MACE takes the largest number of pools that divides the
tasks, leaves at least four tasks per pool and does not exceed the
irreducible k-points (twice that when spin-polarized); a hybrid functional with
stress gets one pool, which `pw.x` needs. On MACE's local queue, which may
grant fewer cores than a job asked for, set `pools = 1`
([schedulers.md](schedulers.md#the-local-queue-no-scheduler)).

Without `[resources.qe]`, a QE job asks for 32 tasks on one node with 1 CPU
per task and 4G per CPU, one day for SP and three days for OPT. The job script
is generated from `mace/submission/submitqe.sh` on the prelude every MACE job
script shares (modules, scratch, the completion step), and runs in
`$SCRATCH/qe/<job>` (`mace submit --no-scratch` runs it in the input's own
folder, in `qe/<job>` there).

## Commands

| What | CLI | GUI | MCP |
|---|---|---|---|
| Input from a CIF | `mace convert --code qe` | Calculation Setup (Code: Quantum ESPRESSO) | `setup_code_write` |
| A folder of CIFs | `mace convert --code qe --cif-dir` | Batch Setup | - |
| The next calculation from a run | `mace next` | Calculation Setup on the run's `.pwo` | `setup_next_options` |
| Run now, on this node | `mace run` | Run on This Node… | - |
| Submit | `mace submit` | Submit… | `job_submit` |
| A workflow | `mace workflow --spec` | New Workflow… | - |
| Recover a failed run | `mace recover` | - | - |

```bash
mace convert --code qe diamond.cif                                    # asked interactively
mace convert --code qe --batch diamond.cif                            # the defaults, an OPT
mace convert --code qe --batch --calc-type SP --method-functional PBE diamond.cif
mace convert --code qe --batch --calc-type OPT --method-functional PBE --opt-cell-relax diamond.cif
mace convert --code qe --batch --explain-defaults hBN.cif              # every default and its origin
mace convert --code qe --batch --save-options --method-functional PBESOL diamond.cif
mace convert --code qe --batch --cif-dir cifs/ --output-dir qe/ --preview
mace run -n 4 --timeout 30m diamond_dft_qe_sp_HSE06-D3_pdnc04.pwi
mace submit diamond_dft_qe_opt_HSE06-D3_pdnc04.pwi --track
mace next --list diamond_dft_qe_opt_HSE06-D3_pdnc04.pwo
mace recover --dry-run
```

- **`mace convert --code qe`** asks its questions in CRYSTAL's order, or none
  with `--batch`; `--save-options` writes the answers to `qe_options.json`
  (`--options-file` names another file), which `--batch` reads back. `--cif-dir`
  writes every CIF and magnetic CIF (`.mcif`) of a folder; `--preview` shows
  each file and writes nothing. The input is `<name>.pwi`, with its run record
  `<name>.mace.json` and the checksums file. The full description is in
  [mace convert](cli.md#mace-convert).
- **`mace run`** runs the input now through the job script `mace submit` would
  submit; `pw.x` is asked to stop cleanly before `--timeout`. **`mace submit`**
  recognizes a `.pwi` by its content; `--track` records it in `materials.db`.
- **Workflows.** A version 2 spec runs a step in Quantum ESPRESSO with
  `"code": "qe"` and its `options` (the keys `mace convert --code qe` takes);
  [examples/workflows](../examples/workflows/README.md) has a LAMMPS → QE →
  CRYSTAL example. In the GUI, each step of New Workflow… can run in another
  code, with each link's check shown between the steps, and a magnetic CIF can
  start it. See [mace workflow](cli.md#mace-workflow) and
  [New Workflow…](gui.md#new-workflow).
- **Recovery.** `mace recover` (and the completion step of a tracked job)
  reads the run's class from its output. An SCF that does not converge is
  rerun once with `mixing_beta` at most 0.3; a failed diagonalization once
  with `diagonalization = 'cg'`; an optimization that ran out of steps or time,
  or whose BFGS failed, restarts from its last geometry (twice); a single
  point out of time asks for a longer walltime. These stop with the reason
  instead:

  > pw.x refused the input: correct it and submit it again

  > a pseudopotential file changed since the input was written: write the input again

  > the run ran out of memory: raise the memory or the node count in the job script and resubmit

  > MACE has no automatic fix for an EXX loop that does not converge in this release

  > the run ended without a verdict: read its output

  A job SLURM stopped for memory before `pw.x` wrote why is recorded as
  `MEMORY` once its job has ended (from SLURM's accounting).

## Magnetism

- **Starting magnetization per element or site.**
  `--qe-starting-magnetization` (Starting magnetization per element or site
  in Setup) takes an element or a CIF site label (`_atom_site_label`), one
  pair per flag or comma-joined, as a fraction from -1 to 1:
  `--qe-starting-magnetization Ni1=0.6,Ni2=-0.6` gives NiO's two Ni sites
  opposite moments. MACE writes one species per distinct value, in the cell
  those values allow, named after your sites. Without it, a spin-polarized run
  starts every species at `--spin-initial-moment` (0.1). In Setup's Quantum
  ESPRESSO pane an element whose sites carry more than one label gets one row
  per site.
- **A magnetic CIF (`.mcif`)** is read for its moments (collinear only; a
  noncollinear, incommensurate or partly occupied file is refused): MACE
  expands its magnetic operations and starts each site at its moment divided by
  the pseudopotential's valence electrons, with no flag (a flag still wins).
  The GUI opens an `.mcif` as a structure and sets it up as a CIF.
- **Magnetic order** (the `--magnetic-*` flags, the Magnetic order row of
  Setup's Quantum ESPRESSO pane) writes one input per magnetic ordering of a
  structure, as for CRYSTAL ([Magnetic orderings](cli.md#magnetic-orderings)):
  each in the ordering's own cell, with one species per distinct starting
  moment, its `starting_magnetization` the moment divided by the
  pseudopotential's valence electrons (NiO's AFM-2: 0.1111111111 and
  -0.1111111111 on its two Ni species, 2 μB over 18 electrons, 0 on O).
  Nonmagnetic writes `nspin = 1`; Not set keeps 0.1 on every species. No
  `tot_magnetization` or other constraint is added: the moment floats, and
  `--magnetic-lock-cycles` (CRYSTAL's spin lock) is refused. A follow-up
  starts from the site moments its parent reached, so a later step's "kept"
  is measured against them, while a CRYSTAL follow-up starts again from the
  pattern that was set.
- **CRYSTAL reads the same site labels and `.mcif` files** for its starting
  spins (ATOMSPIN): `mace convert --atomspin Ni1=1 --atomspin Ni2=-1`, the
  Starting spins row of Setup's Charged system group, and `atomspin` in MCP's
  `setup_d12_*`. The deck is written in the symmetry the spins allow. The
  options file `--save-options` writes does not hold `--atomspin`: give it
  again with `--batch`.
- A Quantum ESPRESSO run is collinear: after a CRYSTAL run with spin-orbit
  coupling the input says so:

  > QE runs this step collinear: the parent's spin-orbit coupling is not carried

## Follow-ups and other codes

`mace next RUN` (the GUI's Calculation Setup on a `.pwo`) lists what each
code can run after a run and writes the one you choose; the default is the
parent's code. A Quantum ESPRESSO follow-up of a Quantum ESPRESSO run is what
`mace convert --code qe RUN` writes: the parent's final structure, and the
parent's values as the defaults.

Between two codes MACE uses the cross-code handoff of the workflow engine: the
parent's structure (an MD run's chosen frame, `--frame`) and the closest match
of its method (the same functional, else the closest of its family, else the
same rung), with a banner that lists each substitution and what is not carried.
A Quantum ESPRESSO run after a CRYSTAL run takes the parent's k-point density
when the CRYSTAL deck's cell is primitive (else it builds its own mesh, and the
banner says so) and starts from its final Mulliken spins; a CRYSTAL run after a Quantum ESPRESSO run
builds its own mesh and does not carry the pseudopotentials. CRYSTAL's
properties (BAND, DOSS, ...) need a CRYSTAL SCF first; `mace next --list`
grays them with that reason. The routes and flags are in
[mace next](cli.md#mace-next).

```bash
mace next --list diamond_dft_qe_sp_HSE06-D3_pdnc04.pwo
mace next --batch --calc-type OPT diamond_dft_qe_sp_HSE06-D3_pdnc04.pwo
mace next --batch --code crystal --calc-type SP diamond_dft_qe_sp_HSE06-D3_pdnc04.pwo
```

## What is stored and shown

A tracked run (`mace submit --track`, `mace run --track`, a workflow step) or a
folder build (the GUI's Update from Folder, `mace analyze
--extract-properties`) stores what Quantum ESPRESSO's reader reads in
`materials.db`:

- the total energy, the energy with the D3 correction and the corrected
  energy, which is the value MACE reports (eV and Ha), the D3 energy, the
  Fermi energy and the band gaps (α and β when spin-polarized);
- the initial and final cell, positions and density, the space group, the
  magnetization (total, absolute, per site) and its classification;
- the run's own values: cutoffs, k mesh and irreducible k-points, final
  stress, pressure and largest force, the exact-exchange loop, SCF and
  optimization cycles, wall time and `pw.x`'s notes;
- with `[database] arrays` (all classes by default): the final geometry, the
  SCF and relaxation histories and every relaxation step.

Shared quantities use the keys CRYSTAL's extractor uses, and the property list
(`mace analyze --list-properties`, the GUI's) names Quantum ESPRESSO beside
CRYSTAL23 for them; the cell is labeled as the cell the run ran. The Calculation page's Results show every
value, and Frames plays a relaxation's steps, from the files or from the
database ([The Database document](gui.md#the-database-document)). MACE also
writes `<name>.final.cif` and `<name>.final.extxyz` beside the run. `mace
plotting` draws no Quantum ESPRESSO output yet.

## Licenses and citations

- **Quantum ESPRESSO** is GPL-2.0 software that MACE calls and never ships.
  Cite it as `pw.x` asks at the top of each output: P. Giannozzi et al., J.
  Phys.: Condens. Matter 21, 395502 (2009); P. Giannozzi et al., J. Phys.:
  Condens. Matter 29, 465901 (2017); P. Giannozzi et al., J. Chem. Phys. 152,
  154105 (2020) (<https://www.quantum-espresso.org/quote>).
- **PseudoDojo** (the bundled tables, CC BY 4.0, the PseudoDojo project,
  pseudo-dojo.org; the notice is `mace/codes/qe/data/pseudo/NOTICE.txt`): M. J.
  van Setten et al., Comput. Phys. Commun. 226, 39 (2018),
  doi:10.1016/j.cpc.2018.01.012, and D. R. Hamann, Phys. Rev. B 88, 085117
  (2013), doi:10.1103/PhysRevB.88.085117. `mace qe pseudo cite` prints them.
- The functional and dispersion papers of your method; MACE itself
  ([citations.md](citations.md)).
