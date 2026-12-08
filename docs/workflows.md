# Workflows across codes

A workflow is a chain of calculations (OPT, SP, FREQ, BAND, ...) planned once
for a set of structures: MACE submits each step when the step it is built from
has finished. How to plan, start and follow a workflow is in
[mace workflow](cli.md#mace-workflow) and the GUI's
[Workflows](gui.md#workflows) view. This page is about the steps of one
workflow that run in different codes: CRYSTAL, Quantum ESPRESSO (QE) and
LAMMPS. What each code runs, and its settings, is in [QE](QE.md) and
[LAMMPS](LAMMPS.md).

## Mixed-code workflows

### When to mix codes

A force field explores a structure quickly, a plane-wave code relaxes it, and
CRYSTAL computes its properties on the relaxed geometry. Each step runs in the
code that suits it, and only the structure and the method choices are handed
on. The example chain is LAMMPS MD → QE OPT → CRYSTAL SP:
[examples/workflows/mixed_lammps_qe_crystal.json](../examples/workflows/mixed_lammps_qe_crystal.json)
(its [README](../examples/workflows/README.md) says how to run it).

```json
{
  "version": 2,
  "inputs": {"type": "cif", "files": ["../suite/2-dense-3d/diamond/OPT/diamond_opt.cif"]},
  "label": "mixed-lammps-qe-crystal",
  "sequence": ["MD", "OPT", "SP"],
  "steps": {
    "MD_1": {"code": "lammps"},
    "OPT_2": {"code": "qe", "handoff": {"frame": "last", "md_supercell": "use"}}
  }
}
```

A step's `code` names its code (no `code`: CRYSTAL), and its `handoff` holds
the answers of the link into it: here the QE OPT starts from the last frame of
the MD run and runs on that frame although it is a supercell. A spec with
another code's step is a version 2 spec (see
[Workflow specs](cli.md#workflow-specs)).

### What each step starts from

MACE checks every link between two steps when the workflow is planned, and
again when the parent has finished. The GUI's workflow builder shows the
result on each link as OK, Geometry only, Question or Refused.

| Parent → child | Link | The child starts from | Method | Asked |
|---|---|---|---|---|
| CRYSTAL → QE | OK | the final structure, its Mulliken spins as starting magnetizations, its charge | Matched to the closest QE functional | — |
| QE → CRYSTAL | OK | the final structure, its site moments as starting spins (ATOMSPIN), its charge | Matched to the closest CRYSTAL functional | `freq_geometry` |
| CRYSTAL → LAMMPS | Geometry only | the final structure, typed for the force field | The child code's own (a force field) | — |
| QE → LAMMPS | Geometry only | the final structure, typed for the force field | The child code's own (a force field) | — |
| LAMMPS → CRYSTAL | Geometry only | one frame of the MD run, or the final structure of an OPT or SP | The child code's own default | `frame`, `md_supercell`, `freq_geometry` |
| LAMMPS → QE | Geometry only | one frame of the MD run, or the final structure of an OPT or SP | The child code's own default | `frame`, `md_supercell` |
| CRYSTAL → CRYSTAL | OK | the parent's run, as a CRYSTAL follow-up always does | The step's own (the parent's, unless the step changes it) | — |
| QE → QE | OK | the final structure and the parent's values | The step's own (the parent's, unless the step changes it) | — |
| LAMMPS → LAMMPS | OK | one frame of the MD run (with its velocities), or the final structure | The step's own (the parent's, unless the step changes it) | `frame`, `md_supercell`, `lammps_supercell` |

"Asked" lists the answers of the link (see [the five answers](#the-five-answers)):
`frame` after an MD run, `md_supercell` after a LAMMPS MD run into a step
that is not MD, `freq_geometry` when the child is a FREQ, and
`lammps_supercell` only when you set the parent's supercell yourself. A
property step (BAND, DOSS, ...) of CRYSTAL after another code is refused
([below](#refusals-you-may-meet)).

A CRYSTAL step's deck has its parent's record, `<deck>.handoff/handoff.json`,
beside it.

### What never crosses

Between codes, the structure crosses with its charge, its spin and its
magnetic moments (into a code that takes them), and the method is matched;
from CRYSTAL to QE the k-point density can cross too. Nothing else does:

- A wavefunction or a restart file never does: a CRYSTAL property step needs
  an SP in CRYSTAL first, and a CRYSTAL step after another code starts its SCF
  from scratch.
- Basis sets and pseudopotentials never do: each code uses its own.
- A force field never does, and neither does a DFT method into LAMMPS: a link
  into or out of LAMMPS hands on the geometry only.
- An MD trajectory never does; one frame of it does. Its velocities go with
  the frame only into another LAMMPS step.
- A k-point mesh crosses only from CRYSTAL to QE, as the same k-point density,
  when the CRYSTAL deck's cell is primitive; CRYSTAL and LAMMPS build their own:

> CRYSTAL builds its own k mesh from the structure, so the parent's mesh is not carried

For a link between codes `mace next` prints a banner: each substitution,
each note, and on its last line "not carried: …", which names what stays
behind: `method`, `k mesh`, `pseudopotentials`, `magnetic moments`.
`mace workflow --status ID`, the Workflows view and the GUI's link line show
the same substitutions and what is not carried. The banner of a QE SP after
the example suite's hBN optimization in CRYSTAL (HSEsol-3c):

```
QE from the CRYSTAL run hBN_opt (a cross-code follow-up):
  HSESOL3C becomes its base functional HSEsol in QE
  QE has no D3 parameters for HSEsol: the D3 correction is dropped
  the gCP correction does not cross codes
  basis sets and pseudopotentials never cross codes
  k mesh 17×17×1 recomputed for the child's cell at the parent's spacing of 0.1811 1/Å (Γ-centered; the parent's was 16×16×1)
  the parent's secondary grid (32) is not carried over
```

### Method matching

Between CRYSTAL and QE the child runs the closest functional it has to the
parent's, in this order: the same functional; the base functional of a
composite method (HSEsol-3c → HSEsol); one of the same family; the closest
on the same rung (hybrid, meta-GGA, GGA), the child's default breaking ties;
the nearest rung, with a warning. For example:

> QE has no PBE0-13 functional: PBE0 from the same family is used instead

> QE has no B1WC functional: B3LYP, the closest hybrid functional it has, is used instead

The dispersion correction is kept, else replaced by the closest one of its
family; when the child code has no D3 parameters for the matched functional
it is dropped (the default) or the step is refused (`dispersion_drop`). A
gCP correction and the basis set are dropped, and a spin-orbit (two-component)
CRYSTAL parent gives a collinear QE child. A link into or out of LAMMPS matches nothing:
the child runs its own default method, as `mace convert --code <code>` would.

A method you set for the step wins over the match, with a note:

> QE runs PBE, set for this step, instead of the match for the parent's HSE06

In a spec that is `method.functional` and `method.dispersion` in the step's
`options` (a CRYSTAL step: `overrides.method_modifications`).

### The five answers

A link asks what the check cannot decide alone. Each answer is a key of the
`handoff` of the step the link leads into (`steps.<KEY>.handoff`, `<KEY>`
being `OPT_2` in the example), a flag of `mace workflow --spec` and of
`mace next`, and a question in the GUI.

| Answer | What it decides | Choices | Default | Plan key | Flag | In the GUI |
|---|---|---|---|---|---|---|
| `frame` | the MD frame the next step starts from | `representative`, `last`, a frame number `N`, `sample:K` | `representative` | `handoff.frame` | `--frame` | the link's frame field; Frame in Calculation Setup |
| `freq_geometry` | a FREQ after another code or MD: reoptimize first? | `reoptimize`, `direct` | `reoptimize` | `handoff.freq_geometry` | `--freq-geometry` | the link's question; FREQ geometry in Calculation Setup |
| `md_supercell` | a step after a LAMMPS MD run: run on a supercell frame? | `use`, `stop` | `stop` in `mace next`; a spec must answer it | `handoff.md_supercell` | `--md-supercell` | the link's question; MD supercell in Calculation Setup |
| `dispersion_drop` | a D3 correction the next code has no parameters for: drop it? | `drop`, `refuse` | `drop` | `handoff.dispersion_drop` | `--handoff-dispersion-drop` | not asked; Open Workflow Spec… keeps a spec's value |
| `lammps_supercell` | a LAMMPS step after a LAMMPS run with your supercell: which supercell? | `rule`, `parent` | `rule` | `handoff.lammps_supercell` | `--lammps-supercell-from` | the link's question; Supercell from in Calculation Setup |

The interactive planner (`mace workflow --interactive`) asks each answer that
applies, with its default.

### The FREQ question

A frequency calculation needs an energy minimum of its own code. A geometry
from another code or from an MD frame is not one, so a FREQ after it asks:

> FREQ needs an energy minimum in CRYSTAL, and this geometry comes from a QE run: reoptimize it in CRYSTAL first, or run FREQ on it as it is

With `reoptimize` (the default) MACE puts an OPT in the FREQ's code before it:

> an OPT in CRYSTAL runs before FREQ

With `direct` the FREQ runs on that geometry, and the run is marked:

> FREQ runs on this geometry as it is, so the run is recorded as nonstationary

`mace workflow --status`, the Workflows view and the Properties tab then show
the run's hand-off line:

> Flagged: not a stationary point

### MD frames

An MD run hands on one frame (`frame`):

- `representative` (the default): the frame closest to the averages of the
  equilibrated part, found with MSER-5 (the last frame when no equilibrated
  part is found, with a note); `representative:d=F` cuts the first fraction F
  as equilibration instead.
- `last`, or a frame number `N` (a negative number counts from the end).
- `sample:K`: K frames of the equilibrated part, each the head of its own
  branch: the rest of the workflow runs once per frame. `mace next` takes the
  first of them. A TAU step inside such a branch is refused:

> a TAU step inside a sampled-frame branch is not run: its strained runs are grouped per material, not per branch; give the step before the branch one frame (handoff.frame) instead of sample:K

A periodic LAMMPS MD runs on a supercell (UFF's bonded terms need one; see
[LAMMPS](LAMMPS.md#uff-typing-and-the-supercell)), so its frames are
supercells, and a DFT step on such a frame costs much more. MACE never does
that silently; the link asks `md_supercell`:

> the MD frames of LAMMPS are supercells: run QE on such a frame, or stop

A LAMMPS step after a LAMMPS run whose supercell you set takes the supercell
rule for its own structure unless you answer `parent`:

> the LAMMPS step uses the supercell rule for its own structure (set handoff.lammps_supercell to parent to keep yours)

### Refusals you may meet

A property step of CRYSTAL right after another code. MACE prints the fix with
it (an SP in CRYSTAL before the step; Insert… in the GUI puts it there):

> BAND in CRYSTAL reads the wavefunction of a CRYSTAL SCF run, and this parent ran in QE: run an SP in CRYSTAL first

A step answered `stop` after an MD frame that is a supercell:

> the MD frame is a supercell of 125 copies and this step was set to stop: no QE run is made

A charged structure into LAMMPS:

> MACE runs LAMMPS on neutral cells only: UFF carries no charges here

### Where to do it

- `mace workflow --spec SPEC` checks a spec and `--write-plan` writes its
  plan; the flags `--step-code STEP=CODE` and the five answers' flags fill the
  spec's keys ([Workflow specs](cli.md#workflow-specs)).
- `mace workflow --interactive` plans step by step and asks each link's
  questions.
- In the GUI, Calculation › New Workflow… builds the same spec, with a code
  for each step and each link's check and questions; Open Workflow Spec…
  loads a saved one ([New Workflow…](gui.md#new-workflow)).
- `mace next RUN` sets up one follow-up of a finished run in any code, with
  the same check, banner and flags ([mace next](cli.md#mace-next)).

```bash
mace workflow --spec mixed_lammps_qe_crystal.json
mace workflow --spec mixed_lammps_qe_crystal.json --write-plan
mace workflow --spec md_sp.json --step-code SP_2=qe --frame sample:3 --md-supercell use --write-plan
mace next --code qe --calc-type SP --batch hBN_opt.out
```

## Inputs of one name

A workflow runs each structure under its material name. When two inputs give
the same name, MACE names them apart before anything is written and shows the
table first (`Inputs: N files.`, then File, Runs as and Why):

- Two CIFs of one name (`A/NiO.cif` and `B/NiO.cif`) each run under the name
  with its folder added (`NiO_A`, `NiO_B`). A workflow file can give the name
  itself: `{"file": "B/NiO.cif", "name": "NiO_B"}` in `inputs.files`
  ([Workflow specs](cli.md#workflow-specs)).
- Two decks of one material and one calculation type run under names of their
  own (NiO-PBE, NiO-HSE06).
- An OPT deck and an SP deck of one material (`NiO_opt.d12`, `NiO_sp.d12`) are
  its two steps: the OPT deck runs first, and the workflow makes the SP step
  from the optimized structure with the SP deck's settings. When the OPT deck's
  own output has finished and the SP deck was written from it, the SP deck
  itself runs as the SP step. The interactive planner and the quick start start
  a material once: give such a pair in a workflow file or to `mace submit
  --progress`.

Two structures are the same when, in some choice of their cells, one cell is
the other stretched or squeezed by at most 0.02 % in every direction, and every
atom sits within 0.002 Å of an atom of the same element at the same place in
the cell. A pair MACE cannot show to be one structure is named in a sentence,
and the workflow is not submitted.

## Magnetic orderings in a workflow

MACE writes a structure's magnetic orderings as described in
[Magnetic orderings](cli.md#magnetic-orderings): one folder per ordering,
each with its magnetic CIF (`.mcif`), and one study file that keeps them one
material. This section is about what a workflow does with them.

### One ordering through every step

An ordering enters a workflow as its magnetic CIF: a workflow of
`setup/NiO/AFM-2/NiO.mcif`, or of `next/NiO.mcif` from `mace database
--action orderings --select lowest --copy-to next`, is a workflow of NiO in
AFM-2, and each step's run is recorded as a run of AFM-2 (its Database rows
say which ordering it is, the order set and whether it was kept). The two
codes carry the ordering differently:

- **CRYSTAL** writes the parent's ATOMSPIN record into every follow-up deck
  of the same geometry (OPT, SP, FREQ and the others), so each step starts
  again from the pattern that was set. A record that cannot be carried (the
  child's atoms differ from the parent's, the child is closed shell) is
  named with its reason.
- **Quantum ESPRESSO** starts each follow-up from the site moments its parent
  reached, so it continues the state the parent found, and a later step's
  "kept" is measured against that.

**Restarts.** With the workflow's restart from the parent density (GUESSP,
`execution.guessp_restart`), a CRYSTAL step starts from its own parent step's
density matrix and from nowhere else, so a restart never crosses from one
ordering to another. A deck that restarts this way carries no ATOMSPIN
(CRYSTAL does not take both: "the deck sets ATOMSPIN, which does not work
with GUESSP"): the density holds the ordering, and the step after it gets the
record back. A restart from another ordering's density, or from the
nonmagnetic calculation, is never offered: GUESSP needs the same symmetry and
atoms, and refuses a different spin treatment. Quantum ESPRESSO has no
density restart in MACE.

### Several orderings in one workflow

A version 2 workflow file can run several orderings of each structure side by
side and, after its first step, go on with the lowest. The real run of this
example (NiO, Quantum ESPRESSO at PBE, MACE's local queue, 8 cores, no
command typed between `--execute` and the end) is in
`tests/data/mag_golden/workflow/real_run/qe/`; the same workflow in CRYSTAL
at HSEsol-3c is beside it.

```
{"version": 2, "label": "NiO-orderings-real-qe",
 "inputs": {"type": "cif", "files": ["NiO.cif"],
            "magnetic": {"order": "antiferromagnetic", "cell": "2x", "pick": "first:2", "with_fm": true}},
 "sequence": ["SP", "OPT"],
 "steps": {"SP_1": {"code": "qe", "options": {"method.functional": "PBE", "method.dispersion": "none"},
                    "magnetic_choice": {"rule": "lowest"}, "resources": {"ntasks": 8, "walltime": "1:00:00"}},
           "OPT_2": {"code": "qe", "resources": {"ntasks": 8, "walltime": "1:00:00"}}}}
```

- **`inputs.magnetic`** is either the rule of a folder (`order`, `cell`
  `this`, `2x` or `4x`, `pick` `all` or `first:N`, `with_fm`, `with_nm`,
  element `moments`; no Custom, no supercell, no ids) or the studies MACE
  wrote: `{"studies": ["NiO/magnetic_orderings.json"]}` (paths relative to
  the file; the form `--copy-to` writes for several orderings). Inputs start
  from structure files (`"type": "cif"`). Two magnetic CIFs of one study
  listed as files each run through every step.
- **`magnetic_choice`** on the first step says what goes on after it:
  `{"rule": "lowest"}` the lowest ordering, with `"within_mev": N` every
  ordering within N meV per formula unit of it, or `{"rule": "all"}` every
  ordering through every step. `"if_lowest_changed": "hold"` stops the
  structure, instead of going on with the lowest candidate, when the lowest
  energy came from a run that ended in a pattern nobody set (`continue`, the
  default, warns). A file that gives several orderings without it is refused
  ("inputs.magnetic gives several orderings: add "magnetic_choice" to the
  first step ...").
- Under the rule "lowest", the nonmagnetic calculation is added unless
  `with_nm` is false (a cell with an odd number of electrons has none): a run
  that ends nonmagnetic then counts as that state.

`mace workflow --spec` prints each structure's orderings and the job count
before anything is written:

```
Magnetic order for 1 structure: Antiferromagnetic, cells up to 2x, first 2 for
  each, with the ferromagnetic state.
  File             Magnetic  Writes                              Symmetry left
  NiO.cif          Ni        FM, AFM-1, AFM-2                    Fm-3m (225), …
SP_1 (Quantum ESPRESSO): settings spec options; ntasks=8 (spec), walltime=1:00:00 (spec)
OPT_2 (Quantum ESPRESSO): settings builtin (QE defaults); ntasks=8 (spec), walltime=1:00:00 (spec)
Jobs: 5 if one ordering continues, at most 8 (1 structure: 4 first-step runs (3 orderings and the nonmagnetic calculation), then 1 step for each one that continues; not counting resubmitted jobs)
```

Every ordering of every structure is a job of the first step, each in a run
folder of its own (`step_001_SP/NiO_sp_f2/` and so on, under the workflow's
output folder), and the study (`step_001_SP/NiO/magnetic_orderings.json`, one
folder per ordering with its magnetic CIF) beside them; the queue budget and
the plan's job cap hold what does not fit. Once
every first-step run of a structure has ended, MACE compares them as `mace
database --action orderings` does (one table: one code, method, settings and
calculation type) and writes the decision once, in `magnetic_choice.json`
beside the study file; it is never made again. The chosen ordering's next
step starts, and the others stop. In the real run: AFM-2, 265.3 meV per
formula unit below FM (CRYSTAL: 101.9), as the [two-stage
route](cli.md#try-several-orderings-then-continue-with-the-lowest) finds on
the same runs. `mace workflow --status` then shows:

```
  Material  SP                       OPT
  NiO       completed 4/4 orderings  completed 1/1 orderings
```

and, with the choice's own block, "NiO SP: chose AFM-2 of 4 (FM +265.3, AFM-1
+305.6, Nonmagnetic +774.5 meV per formula unit)" and its warnings under
"Orderings:". A run that failed is left out and the choice goes on with the
others; the status names it.

**When the status says an ordering's job is no longer in the queue** (the
scheduler ended it and nothing recorded how), it prints the command that
records it, `mace workflow --resume <id>`; the choice is then made as usual.
A run that holds the choice for another reason prints its own command: `mace
recover --calc-id <calc>` for a recovery that waits, or `mace workflow
--choose <id> --material NiO --without AFM-1` for a canceled run. `mace
workflow --choose <id> --material NiO` chooses now among the finished runs
(`--without` leaves orderings out), and a second `mace workflow --execute` of
the same plan completes a first step that was interrupted.

**Limits.** The choice is made once, after the first step, between cells of
different size and k-point meshes; it cannot be remade inside the workflow
("the choice was made (AFM-2); it cannot be remade inside the workflow: mace
database --action orderings --select ... --copy-to DIR"). A single-point
ranking at an unrelaxed geometry can differ from the ranking after
relaxation, and no Hubbard U is set. A fitted relaxation time (a TAU step)
cannot be part of such a workflow ("a fitted relaxation time (a TAU step)
cannot be part of a workflow with several orderings; give TRANSPORT a
relaxation time, or run it from the chosen ordering"), while transport with a
relaxation time you give can. A later step's "kept" in Quantum ESPRESSO is
measured against what its parent reached. The first step writes one folder
and one job per ordering, not a job array. The two-stage route
([Try several orderings, then continue with the
lowest](cli.md#try-several-orderings-then-continue-with-the-lowest)) has none
of these limits and costs one more command.
