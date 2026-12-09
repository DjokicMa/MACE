# LAMMPS in MACE

MACE writes, runs, recovers and stores classical force-field calculations with
LAMMPS (`lmp`), next to CRYSTAL23 and Quantum ESPRESSO. LAMMPS is new in MACE
1.2.0. This page says what MACE runs in LAMMPS, how to point MACE at `lmp`, the
commands, and what is stored and shown. The command reference is
[cli.md](cli.md); the GUI's Setup pane is
[Calculation Setup](gui.md#calculation-setup).

## What MACE runs

Three calculation types run in LAMMPS, with the UFF4MOF (the default) or UFF
force field (`--method-forcefield`), on 3D, 2D, 1D and 0D structures:

- **SP**, a single point: the energy and its parts, the forces, the pressure
  and stress.
- **OPT** (the default of `mace convert --code lammps`), a minimization
  (`minimize`, conjugate gradient or steepest descent). It moves the atoms;
  `--lammps-box-relax` also relaxes the box with `fix box/relax` (the in-plane
  cell for a slab, which always relaxes to zero in-plane stress; a pressure
  target with `--lammps-box-relax-pressure` for 3D). LAMMPS has no relaxation of
  the cell alone, and a 0D or 1D box is never relaxed. `--min-tier` sets the
  force tolerance from the Convergence list: `loose` 0.06, `standard` 0.02,
  `tight` 0.006, `very-tight` 0.002 eV/Å.
- **MD**, molecular dynamics at constant volume and temperature (NVT), with
  the Langevin (the default) or Nosé-Hoover thermostat
  (`--md-thermostat nose-hoover`).

Refused, with the reason on every surface (the GUI's and MCP's menus gray
them):

> NVE in LAMMPS arrives in the MACE 1.2.0 full release

> NPT in LAMMPS arrives in the MACE 1.2.0 full release

> NPH in LAMMPS arrives in the MACE 1.2.0 full release

> MLIP support in LAMMPS arrives in the MACE 1.2.0 full release

> xtb in LAMMPS arrives in MACE 1.2.1

> MACE runs UFF in LAMMPS without charges: EQeq charges run only through mace calc

> GFN-FF runs through xtb (mace calc), not through LAMMPS

> MACE runs LAMMPS on neutral cells only: UFF carries no charges here

### Defaults

Every default is adjustable. The Setting column is the name of the row in
Setup and in the questions `mace convert --code lammps` asks; `mace convert
--code lammps --explain-defaults FILE` prints every resolved default with where
it comes from. Temperatures default to 298.15 K.

| Setting | Flag | SP | OPT | MD |
|---|---|---|---|---|
| vdW cutoff | `--lammps-vdw-cutoff` | 12.5 Å | 12.5 Å | 12.5 Å |
| vdW switching width | `--lammps-vdw-switch-width` | 1.5 Å | 1.5 Å | 1.5 Å |
| Force tolerance | `--min-force-tol` | - | 0.02 eV/Å | - |
| Force norm | `--min-force-norm` | - | two | - |
| Max optimization steps | `--min-max-steps` | - | 500 | - |
| Energy tolerance | `--min-energy-tol` | - | 0 | - |
| Minimizer | `--min-algorithm` | - | cg | - |
| Relax the box | `--lammps-box-relax` | - | No | - |
| Temperature | `--md-temperature` | - | - | 298.15 K |
| Time step | `--md-timestep` | - | - | 1 fs |
| Steps | `--md-steps` | - | - | 1000 |
| Thermostat | `--md-thermostat` | - | - | langevin |
| Damping time | `--md-friction` | - | - | 100 fs |
| Initial velocities | `--md-velocity-init` | - | - | maxwell-boltzmann |
| Save every | `--md-frame-stride` | - | - | 10 steps |
| MSER batch size | `--md-analysis-mser-batch` | - | - | 5 |
| Fewest batches for equilibration | `--md-analysis-mser-min-batches` | - | - | 4 |

- The random seed of an MD run is drawn when the input is written and recorded
  (`--md-seed` sets it).
- The minimization's force evaluations default to ten times its steps
  (`--lammps-maxeval`), and about fifty frames of its path are saved
  (`--lammps-min-dump-every`).
- Settings › Calculation defaults' **Force field** (LAMMPS) sets the force
  field of an input made from a CIF (`MACE_SETUP_LAMMPS_FORCE_FIELD`, or a
  folder's `[setup] lammps_force_field`); a follow-up keeps its parent's.

## UFF typing and the supercell

MACE types every atom with the UFF or UFF4MOF table built into it (the same
parameters `mace calc` uses) and writes its bonds, angles, dihedrals and
impropers. An atom the table has no type for is
refused, one line per atom:

> UFF4MOF has no parameters for atom 1 (Og): LAMMPS cannot type it

LAMMPS needs each bonded term within one periodic image, so MACE replicates the
cell to the smallest supercell UFF's bonded terms need (`--lammps-supercell N1
N2 N3` sets it; the rule allows bonds stretched by 1.1, LAMMPS's own factor,
`--lammps-supercell-stretch`). A supercell that is too small, or that repeats a
non-periodic axis, is refused:

> the supercell 1 1 1 is too small for UFF's bonded terms in LAMMPS: use at least 2 2 2

> the supercell must be 1 along the non-periodic axes of a 2D structure

Energies are stored per input cell (the supercell's energy divided by its
copies). After a LAMMPS run whose supercell you set, the next LAMMPS run asks
which supercell to use (`--lammps-supercell-from rule` or `parent`; `--batch`
takes the rule):

> The parent used a supercell you set (2 2 2); the child's structure is 8 copies already. Use the rule for the child's structure, or keep your supercell?

## Dimensionality

The dimensionality is detected from the vacuum (`--dimensionality` sets it).
A non-periodic axis is written as a non-periodic box face, the atoms
`--lammps-box-margin` from it (default: the vdW cutoff plus 2 Å; it is not
used for 3D):

| Dimensionality | boundary | Replicated along |
|---|---|---|
| 3D (bulk) | `p p p` | a, b and c |
| 2D (slab) | `p p m` | a and b |
| 1D (polymer) | `p m m` | a |
| 0D (molecule) | `m m m` | nothing |

A magnetic CIF (`.mcif`) gives LAMMPS its positions; its moments are not used.

## Installing and pointing MACE at lmp

MACE calls `lmp`; it does not install LAMMPS (an external GPL-2.0 program). The
force fields need LAMMPS's MOLECULE and EXTRA-MOLECULE packages. On MSU HPCC
the built-in modules are `LAMMPS/2Aug2023_update2-foss-2023a-kokkos` (CPU) and
`LAMMPS/2Aug2023_update2-foss-2023a-kokkos-CUDA-12.1.1` (GPU), the version MACE
is checked against (`mace codes` lists it). Elsewhere, name your build in
`site.toml` ([Site settings](cli.md#site-settings-mace-site-sitetoml)):

```toml
[modules]
lammps = ["LAMMPS/2Aug2023_update2-foss-2023a-kokkos"]                 # the CPU build
lammps_gpu = ["LAMMPS/2Aug2023_update2-foss-2023a-kokkos-CUDA-12.1.1"] # the GPU build

[lammps]
lmp = "lmp"             # the executable (default lmp)
bin_dir = "/opt/lammps/bin"   # lmp from this folder; without [modules] lammps, no module is loaded
threads = 1             # OMP_NUM_THREADS (1 to 256; default 1)
kokkos_cpu = false      # true: the CPU build runs KOKKOS with [lammps] threads per rank
gpu_device = 0          # the GPU a mace run job uses (default 0)
gpu_type = "a100"       # a SLURM GPU job asks for --gpus=a100:<n> (unset: --gpus=<n>)

[resources.lammps.MD]   # a LAMMPS job's size; [resources.lammps] for every kind
gpus = 1                # more than 0: the GPU build (-k on g <n> -sf kk), one task per GPU unless ntasks is set here
```

`mace site show` prints each of these with where its value comes from. Without
`[resources.lammps]`, a LAMMPS job asks for 8 tasks (SP, OPT; four hours) or 16
(MD; one day) on one node, 1 CPU per task, 2G per CPU and no GPU. The job script
is generated from `mace/submission/submitlammps.sh` on the prelude every MACE
job script shares, and runs in `$SCRATCH/lammps/<job>` (`mace submit
--no-scratch` runs it in its own folder). `mace run` uses at most the one GPU
of `[lammps] gpu_device`:

> mace run uses the one GPU of [lammps] gpu_device; set gpus = 1 or submit the job

## Commands

| What | CLI | GUI | MCP |
|---|---|---|---|
| Input from a CIF | `mace convert --code lammps` | Calculation Setup (Code: LAMMPS) | `setup_code_write` |
| A folder of CIFs | `mace convert --code lammps --cif-dir` | Batch Setup | - |
| The next calculation from a run | `mace next` | Calculation Setup on the run's `.log` | `setup_next_options` |
| Run now, on this node | `mace run` | Run on This Node… | - |
| Submit | `mace submit` | Submit… | `job_submit` |
| A workflow | `mace workflow --spec` | New Workflow… | - |
| Recover a failed run | `mace recover` | - | - |

```bash
mace convert --code lammps SOD.cif                                  # asked interactively
mace convert --code lammps --batch SOD.cif                          # the defaults, an OPT
mace convert --code lammps --batch --calc-type OPT --lammps-box-relax --min-tier tight SOD.cif
mace convert --code lammps --batch --calc-type MD --md-temperature 400 --md-steps 20000 SOD.cif
mace convert --code lammps --batch --calc-type SP --dimensionality 2 hBN.cif
mace convert --code lammps --cif-dir cifs/ --output-dir lammps/      # asked once, for every file
mace run -n 4 SOD_ff_lmp_opt_UFF4MOF.lmp
mace submit SOD_md_lmp_nvt298p15K_UFF4MOF.lmp --track
mace next --list SOD_md_lmp_nvt298p15K_UFF4MOF.log
mace next --batch --code qe --calc-type SP --frame last --md-supercell use SOD_md_lmp_nvt298p15K_UFF4MOF.log
mace plotting --thermo SOD_md_lmp_nvt298p15K_UFF4MOF.log --db materials.db
```

- **`mace convert --code lammps`** writes `<name>.lmp` and `<name>.data`, with
  the run record `<name>.mace.json`; the names are
  `SOD_ff_lmp_opt_UFF4MOF` (SP and OPT) and `SOD_md_lmp_nvt298p15K_UFF4MOF`
  (MD, the temperature in the name). The questions, the options file
  (`lammps_options.json`), `--cif-dir` and `--preview` work as for Quantum
  ESPRESSO: [mace convert](cli.md#mace-convert).
- **A follow-up.** `mace next RUN` (the GUI's Calculation Setup on a LAMMPS
  `.log`) lists what each code can run after the run. After an MD run the next
  calculation starts from one frame: `--frame representative` (the default),
  `last`, a frame number or `sample:K`. A frame that is a supercell stops under
  `--batch` unless `--md-supercell use` is given; a FREQ in another code
  reoptimizes first (`--freq-geometry`). A force field's method is not carried
  to another code (the banner says "not carried: method"). See
  [mace next](cli.md#mace-next).
- **Workflows.** A version 2 spec runs a step in LAMMPS with
  `"code": "lammps"`; [examples/workflows](../examples/workflows/README.md) has
  an MD → QE → CRYSTAL example ([mace workflow](cli.md#mace-workflow),
  [New Workflow…](gui.md#new-workflow)).
- **Recovery.** A minimization killed at its walltime restarts once from the
  last saved frame; a single point or MD run out of time asks for a longer
  walltime. These stop with the reason instead:

  > a bond broke (Bond atoms missing): a smaller timestep or another force field is the user's choice

  > atoms were lost: a smaller timestep or another force field is the user's choice

  > the minimization reached its iteration limit: raise it and submit again

  > the run ran out of memory: raise the memory or the node count in the job script and resubmit

## Relation to mace calc

[`mace calc`](calculators.md) runs UFF and UFF4MOF too, in MACE itself, with
optional EQeq charges, and needs no LAMMPS. It reads a CIF with its 3D cell, so
a slab, chain or molecule from a CIF is computed in that periodic cell with its
vacuum. `mace convert --code lammps` detects the dimensionality from the vacuum
and writes non-periodic box faces for it; `--dimensionality` sets it. A LAMMPS
run is a tracked job (submitted, recovered, stored); a `mace calc` result is a
JSON report and files beside the structure.

## What is stored and shown

A tracked run or a folder build stores what LAMMPS's reader reads in
`materials.db`: the force-field energy per input cell and its parts, the
forces, the 3D pressure and stress (a slab's in-plane stress per area), the
supercell and the UFF types, why the minimization stopped, and the input and
final structures. An MD run also stores its thermo averages after equilibration
(found by MSER) and its whole thermo series; with `[database] arrays` (all
classes by default) every frame of the trajectory is stored too.

The Properties tab shows the run's rows and, for an MD run, its **Thermo** view
(temperature, potential and total energy, and the pressure of a 3D cell against
time), which `mace plotting --thermo` draws from the database too. The
Calculation page's Frames plays an MD run or a minimization, from the
trajectory file or from the database
([The Database document](gui.md#the-database-document)). MACE writes
`<name>.final.extxyz` (and `<name>.final.cif` for 3D) beside the run, and an MD
run's `<name>_traj.extxyz`.

## Licenses and citations

- **LAMMPS** is GPL-2.0 software that MACE calls and never ships. Cite LAMMPS -
  A flexible simulation tool for particle-based materials modeling at the
  atomic, meso, and continuum scales, Comp. Phys. Comm. 271, 108171 (2022),
  doi:10.1016/j.cpc.2021.108171, and the website <https://www.lammps.org>
  ([Citing LAMMPS](https://docs.lammps.org/Intro_citing.html)).
- **UFF**: A. K. Rappé, C. J. Casewit, K. S. Colwell, W. A. Goddard III and
  W. M. Skiff, J. Am. Chem. Soc. 114, 10024 (1992), doi:10.1021/ja00051a040.
- **UFF4MOF**: M. A. Addicoat, N. Vankova, I. F. Akter and T. Heine, J. Chem.
  Theory Comput. 10, 880 (2014), doi:10.1021/ct400952t; D. E. Coupry, M. A.
  Addicoat and T. Heine, J. Chem. Theory Comput. 12, 5215 (2016),
  doi:10.1021/acs.jctc.6b00664.
- MACE itself ([citations.md](citations.md)).
