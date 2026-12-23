# Changelog

All notable changes to MACE (Mendoza Automated CRYSTAL Engine) will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Upgrading

- In MACE GUI, open the folder that holds all runs of your database. A new run
  may be filed as a second material when the earlier runs of its material lie
  outside the open folder; MACE GUI then says so.
- If you ran `setup_mace.py`, run it again, or change its line in your shell's
  startup file to `export PYTHONPATH="$MACE_HOME${PYTHONPATH:+:$PYTHONPATH}"`.
- A frequency run over a range of temperatures that is already in your database
  keeps its old Gibbs energy, entropy and heat capacity until you extract it
  again: `mace analyze --extract-properties FOLDER`, without
  `--skip-unchanged`.
- Check the CRYSTAL decks that the 1.2.0 preview wrote with a magnetic order (in
  the terminal, the GUI, MCP or with `--magnetic-order`) from a CIF of a slab
  whose vacuum is not along c, or of a chain that does not run along a. If a cell
  length on the deck's fourth line is the vacuum's, the deck holds another
  structure and its results are wrong: write it and run it again.
- `--magnetic-supercell` counts along the CIF's own a, b and c. For such a CIF,
  also with `--code qe`, give the multipliers in that order: a chain along c
  takes `1,1,2`, where the preview took `2,1,1`.
- Look again at the magnetic orderings of slabs, chains and molecules that the
  1.2.0 preview made in cells larger than the CIF's. A workflow (CRYSTAL or
  Quantum ESPRESSO) ran some states twice, and others with two layers, chains or
  molecules that have the vacuum between them: in such an input the atoms lie a
  vacuum's width apart. Do not use those results, or the steps that followed from
  them. An ordering picked in the terminal can be another than the one chosen
  (`magnetic_orderings.json` beside it describes the one written). Write the plan
  files of such workflows again.
- LAMMPS runs of molecules and chains with the Nosé-Hoover thermostat now hold
  the temperature you set. Before, a small molecule ran hotter than its log
  showed (10 atoms: 335 K at 298 K); repeat such runs.
- Formation energies from `mace defects analyze` for HF-3c and HFsol-3c sets now
  include CRYSTAL's SRB term. Run the command again on finished sets, with
  chemical potentials that include SRB; transition levels do not change.
- `mace defects analyze` now excludes a geometry optimization that did not
  converge or was cut, and gives a converged one its final energy. Run it again
  on sets with optimized cells.
- Check defect results of 1.1.6 and the 1.2.0 preview that you stored or
  published: formation energies with HF-3c or HFsol-3c, and formation energies
  and transition levels of sets with an optimized cell, for any method. The
  charged-cell offset of an optimized cell is still that of its starting
  geometry: for charged states, run a single point at the final geometry and
  use its output.
- `mace defects analyze` now uses the energy extrapolated to zero temperature
  (E0) for runs with SMEAR, as CRYSTAL does for the final energy of an
  optimization. Run it again on such sets.
- Energy differences read from the GUI's Compare lacked the D3, gCP and SRB
  terms. Compare the runs again.
- Repeat the `mace calc md` runs (and MD in the GUI's Calculators) of structures
  below about 100 atoms, or 400 for NVT with hydrogen. They were too hot, by
  about 100% for 2 atoms, 14% for 8 and 1% for 100; NVT with hydrogen more, 45%
  for 10 atoms, 4% for 100 and 1% for 400. The temperature shown could still
  look right.
- `mace tau fit` and the TAU step now include the D3, gCP and SRB terms in C, so
  C, the mobility and the relaxation time change for these methods (by 0.4 to
  19 % in our tests). Run `mace tau fit` again on the same outputs, also in the
  folder of a finished TAU step. A TAU step with `strict` now also holds
  TRANSPORT when numerical noise makes C uncertain.
- Strain decks of slabs and polymers that MACE wrote before stop in CRYSTAL.
  Write them again: `mace tau strain --force`, or a new TAU step.
- MACE goes on by itself only with the jobs of trusted databases: the ones your
  MACE makes, and the ones with held, queued or running jobs when you upgrade.
  For any other (a moved or copied folder, one from someone else, one where you
  only submitted without `--track`, a workflow that had only failed or finished
  jobs, a plan written earlier and not started) it asks once in a terminal;
  `mace queue trust DIR` says yes at any time.
- In such a folder and the folders in it, a job script (`<input>.sh`) that your
  MACE did not write is submitted only after that yes; without a terminal,
  `mace submit` stops and says so. One that MACE wrote earlier and nobody
  changed is written again instead. In a folder with no database or workflow
  files, there or above it, it is submitted as before, and MACE names it once.
- A workflow plan that your MACE did not write, or that was edited since, asks
  before it starts, wherever the file lies.
- MACE writes no job script or template through a symbolic link. A folder whose
  `workflow_outputs`, `workflow_scripts` or `workflow_configs` is a link asks
  once.
- Your own edited copy of a converter in a project folder is no longer used; a
  workflow step names it.
- Only job scripts written from now on have the new ending (see Fixed); an
  older one keeps its own. `mace submit --overwrite-sh` writes it again.
- Extract the runs again (`mace analyze --extract-properties FOLDER`, without
  `--skip-unchanged`) if some CRYSTAL inputs have a `DFTD3` block, a `TWOCOMPON`
  block, or a functional with a `HYBRID`, `NONLOCAL` or `SR-OMEGA` line. Their
  stored formation, cohesive, surface, adsorption and reaction energies, and
  magnetic energies against the ferromagnetic run, may combine two methods:
  D3(zero), three-body D3 or own D3 parameters with plain D3. Such an energy is
  removed; choose references of one method for it.

### Fixed

- `mace mlip install` works again: it installs PyTorch versions that the
  potentials support. `--gpu` takes the build for the NVIDIA cards it sees,
  older ones included. A second run keeps a PyTorch that works, and a finished
  installation is no longer deleted when its first start is slow.
- Frequency inputs no longer hold keywords that CRYSTAL23 refuses. These runs
  stopped at once and now work: the thermodynamics template, VSCF and VCI,
  phonon bands along k-point labels, phonon bands of polar materials (WANG),
  and the ANHARM calculation. An older input is still read, and is written
  without the wrong lines.
- The phonon band template uses the path you choose, for crystals and slabs;
  it always used the automatic one. Enter is the path of the structure's own
  lattice, and the template of another lattice gives a warning.
- A frequency run over a range of temperatures now has the Gibbs energy,
  entropy and heat capacity of the printed temperature nearest to 298.15 K in
  the database. It had those of the first temperature, or none when that was
  0 K.
- The planner no longer asks which vibrational modes to compute: CRYSTAL has no
  such choice in a frequency run.
- The CPHF iterations and tolerance, and the planner's temperatures, reach the
  frequency input; they were asked for and not written. Enter keeps CRYSTAL's
  own values.
- MACE GUI no longer shows or copies what is in a file that a database names
  outside the open folder or in a hidden or credential folder. Such a run's
  plots come from the database, and the GUI does not link it as another run's
  parent; recover it, continue its workflow or link it with `mace` in a
  terminal.
- The `PYTHONPATH` line that `setup_mace.py` writes no longer adds the folder
  you are in to the places Python loads files from. With an old line, `mace`
  drops that folder when it starts; Python itself can load a file from it
  before that.
- A CIF or other structure file with an infinite or NaN cell or position no
  longer ends the GUI server, `mace preopt`, `mace convert` or another command
  with a crash: MACE says what is wrong with the file, also for a CIF whose
  angles form no cell. A run's output with such a number no longer ends
  `mace opt2d3` or `mace opt2cif --verify` with a crash.
- Open Structure on the Calculation page gives the stored slab, chain or
  molecule of Quantum ESPRESSO and LAMMPS a real cell; it held "nan" vectors,
  which could stop the GUI.
- `mace convert` writes the input of the CIF as it is when the questions end. A
  CIF replaced while they were open could give an input with the old atoms, or
  a slab written as a 3D crystal, without a message. If an answer does not fit
  the new structure, that file is refused.
- `mace convert`: a CIF without readable atoms is named and left out, and the
  other files are written; with a magnetic order it stopped the whole folder.
- `mace convert`: `--magnetic-moment` for a site or an element the structure does
  not have is said; it was ignored.
- The help lines of the pw.x keys, in Setup and `mace convert --code qe --help`,
  are short sentences in MACE's own words; many were cut off or unclear.
- The help of the pw.x keys ecfixed, qcutz and w_1 gives their defaults (0, 0
  and 0.01); it named another key instead.
- The Fermi energy among the Key results in JSON (`mace database --action
  calculations --summary --json`, and the GUI's material routes) now has its
  `value` in eV, as its `unit_text` says. It was the stored number in Hartree,
  so a script that reads `value` as Hartree must change; the stored number is
  still `fermi_energy_au` in the properties.
- `mace database --action distribution` names the unit of each property. The
  plotting script `autoDOS.py` converts the Fermi energy of an old database to
  eV; it printed the number in Hartree as eV.
- The GUI and MCP no longer write over the Quantum ESPRESSO or LAMMPS input of
  a queued or running job, as already for CRYSTAL. When a folder holds several
  inputs of the job's name, all of them are kept until it ends.
- Writing many inputs with a long job queue no longer takes minutes in the GUI.
- The isosurface browser of the cube plotting script drew some files with the
  atoms of an earlier file when one run made several, as with "ALL files".
  `mace plotting --cube` and the GUI were right.
- `mace plotting --cube` refuses the engine's output flags in `--engine-args`
  also when they are shortened or written with `=`.
- Without ASE or SciPy, `mace analyze`, the GUI's analysis tasks and the MCP
  tools name the missing Python package and the command that installs it,
  instead of ending in a traceback, a server error or a bare import error.
- `mace convert --magnetic-order` no longer writes a wrong structure for a CIF of
  a slab with its vacuum along a or b, or of a chain along b or c: the CRYSTAL
  deck repeated the vacuum and left out a real period, without a warning.
  `--magnetic-supercell` now counts along the CIF's own a, b and c (also for
  Quantum ESPRESSO).
- Workflows, the "Magnetic order" question of `mace convert`, Batch Setup's
  preview and Calculation Setup search the magnetic orderings of a slab or chain
  along its periodic vectors only. They searched it as a 3D crystal: a slab with
  one iron atom ran 7 antiferromagnetic orderings up to 2x where 3 exist, one of
  them two layers apart across the vacuum. For a molecule, larger cells and
  Custom moments no longer end in an error.
- LAMMPS molecular dynamics of a molecule or a chain with the Nosé-Hoover
  thermostat counts only the degrees of freedom that move. It also counted the
  rotation that such a run never starts and gave its heat to the vibrations; a
  chain also kept a random spin about its axis. Langevin, the default, and slabs
  and crystals were right.
- Calculation Setup: the 3D view keeps the arrows of the magnetic ordering you
  picked. After a change in the form, a late answer to an earlier request could
  show the first ordering's arrows again, or none.
- `mace defects analyze` left the SRB term out of the energies of HF-3c and
  HFsol-3c runs, so their formation energies were wrong.
- `mace defects analyze` gave an optimized cell the energy of its starting
  geometry; it now gives the energy of the final one.
- The GUI's Compare Convergence, Compare With Active and Compare with Input use
  energies with the D3, gCP and SRB terms. The plot drew the first geometry of
  an optimization without them, so too high; the energy difference of two runs
  lacked them, and was missing for a converged optimization. The energy chart
  of a molecule has them too, and its final energy. So have the energy shown
  beside a structure, the labels of an exported animation and the MCP structure
  tool.
- An output that stops in the middle of a line, just after a geometry, no longer
  keeps the GUI and `mace animate` busy without end. A run that was killed, or
  wrote nothing for ten minutes, could do this.
- New Workflow › Open Workflow Spec… and Clone… show each step's settings as the
  spec has them, spin-orbit coupling included; a form could show the inherited
  value while the spec's was written. Changing one setting no longer drops the
  step's others, and the spec's Magnetic order is kept.
- New Workflow: a setting changed just before Review opens is in the preview, and
  a basis set you picked stays when spin-orbit coupling is switched off.
- A functional written in another letter case ("uhf", "pbesol", "hse3c") gives the
  same input as MACE's own spelling, in `mace opt2d12`, `mace convert` and
  workflows. CRYSTAL refused some of the old inputs (UHF inside a DFT block,
  PBESOL instead of PBESOLXC). Others ran with other settings: no D3 although
  dispersion was on ("pbe" gave PBE, not PBE-D3), or a 3c method on the parent's
  basis set or without its grid. Run those calculations again.
- On a calculation's page in the Database, picking another unit for a value
  converts it; the pick did nothing.
- Compare converts values that two runs store in different units to the first
  run's unit; it printed both numbers under one unit. Where no conversion
  exists, each value has its own unit and is not marked as a difference.
- The Fermi energy in a database that MACE 1.0.0 wrote is labeled Hartree, the
  unit of its number. The label said eV.
- `mace calc md` and the GUI's Calculators run at the temperature you ask for.
  With ASE 3.23 or newer, NVT ran small structures too hot: 10 atoms of ethylene
  carbonate at over 400 K for 298 K. NPT ran too hot and NVE started too hot
  with every ASE. The temperature shown could look right; it now counts the
  atoms' own motion only.
- `mace convert` and the GUI: a CIF with an incomplete row in its atom list is
  not read; `mace convert` wrote an input with the atoms that were left. A CIF
  with fewer atoms than its own formula and Z state is read with a warning, one
  that lacks only hydrogen with a note.
- `mace convert`: a CIF whose cell has a letter in it, a missing value or a
  length of 0 is refused, and the next files are written; the first ended the
  command with a crash, the others gave an input.
- `mace convert`: a file refused while its input is written no longer stops a
  folder with a magnetic order.
- `--magnetic-moment ni=2` is nickel for CRYSTAL too, as for Quantum ESPRESSO.
- `mace tau fit`, the TAU step and the GUI's Transport Relaxation Time left the
  D3, gCP and SRB terms out of the energies that give C. With SMEAR they now
  use E0, as `mace defects analyze` does.
- `mace tau strain` and the TAU step wrote decks for slabs and polymers that
  CRYSTAL refuses, and the fit could not read a slab's or a polymer's strained
  outputs. Both work now.
- The fit warns when CRYSTAL's numerical noise makes C uncertain, or when the
  runs used different TOLINTEG, and says what to do; R² alone did not show it.
- In the TAU step such a C is of low confidence, so `strict` holds TRANSPORT for
  it. A step held for low confidence now says why and how to go on.
- The single points of phonopy's displaced supercells no longer give a material
  Key results, its method, a reference energy or a magnetic ordering, and "Open
  Structure" and "Continue With…" do not take them. They stay in the list of
  its runs.
- The single points of phonopy's displaced supercells are no step of a workflow.
  With a set in the workflow's database, MACE could leave out the planned SP
  and start BAND and DOSS from a displaced cell. The progress tables counted
  such a run as the material's SP.
- In a folder from someone else MACE no longer submits held or failed jobs or
  continues a workflow by itself. Your own jobs there are submitted and recorded
  as before. A workflow plan that came with the folder starts only once you allow
  the folder.
- The analysis of a phonopy displacement set reads the set's `phonopy_disp.yaml`
  as plain data; phonopy itself would run Python code that the file names. A set
  that holds anything else is refused. The set's files are written through no
  symbolic link.
- MACE cancels a running job by itself only when the queue lists it as yours in
  the folder of its record.
- A workflow with hybrid isolation starts in a folder that has a `materials.db`;
  it stopped with a database error.
- Neither a submission nor the GUI's Submit preview runs job script generators
  that came with a folder. The Submit dialog says when a folder holds job
  scripts that your MACE did not write.
- The Submit dialog no longer remembers *Regenerate job scripts* for the next
  submit.
- MACE no longer runs a converter such as `CRYSTALOptToD12.py`, or a Python
  module, that lies in a project folder in place of its own.
- The end of a job script no longer runs a `numpy.py` or a queue manager that
  lies in the job's folder. When it finds no MACE install, the log says which
  command records the run.
- One rule now says whether two CRYSTAL runs used the same method, for the
  Database's compare and the reference energies. It reads the input's `DFTD3`
  block. Reference energies combined runs with D3(zero) or three-body D3 with
  plain D3 runs, and refused HSE06-D3 with HSE06 and `DFTD3` VERSION 4, which
  are one method. The Database stored all of them as HSE06; it now stores the
  D3 version, and says "D3 version not recorded" for a run that has none and
  whose files are gone.
- PBEXC and the PBE pair are PBE, and the PBE pair with HYBRID 25 is PBE0,
  also in the Database, which stored no method for them. A keyword with a
  `HYBRID`, `NONLOCAL`, `SR-OMEGA`, `MR-OMEGA`, `LR-OMEGA` or `SR-HYB` line is
  no longer taken as the functional without it, nor two `LSRSH-PBE` inputs with
  other values as one. With D3, PBE0 and PBE with HYBRID 25 stay two methods:
  CRYSTAL gives the second one PBE's D3 parameters.
- Reference energies and the Database's compare no longer combine a run with
  spin-orbit coupling (CRYSTAL's `TWOCOMPON`, Quantum ESPRESSO's `lspinorb`)
  with a run without it.

## [1.2.0] - 2026-12-08

This is the 1.2.0 preview, tagged `v1.2.0-preview`. The final 1.2.0 will be
this preview plus the fixes found in it. Everything since 1.1.6 is listed
below; coming from 1.1.6, read Upgrading first.

### Upgrading

- `mace run`, `mace submit` and the GUI's Run on This Node and Submit now record
  each run in `./materials.db` (1.1.6 did only with `--track`); `--no-track`, or
  clearing "Record in materials.db", turns this off, and a failed job is still
  resubmitted only with `--track`.
- A CRYSTAL deck written from a finished run by `mace opt2d12`, `mace opt2d3`,
  `mace next`, `mace defects potc`, the GUI, MCP and workflow steps now has
  `<deck>.handoff/handoff.json` beside it naming its parent run; the database
  records that parent instead of inferring it. Move or rename that folder with
  its deck. Phonopy displacement sets keep their own manifest.
- `mace database --action export` (csv and json, and the GUI's Database
  export) now leads with the material id, formula and dimensionality, then the
  properties by category, and writes one metadata column (`metadata_json`);
  1.1.6 ordered the columns alphabetically and wrote the metadata twice.
- `mace database --action correlate` needs at least 5 samples per pair by
  default (`--min-samples`; 1.1.6: 3) and leaves out pairs of one quantity in
  two units.
- Two decks of one material and one calculation type (`NiO_PBE.d12`,
  `NiO_HSE06.d12`) in a workflow file, in `mace submit --progress` and in the
  GUI's workflow builder now run as `NiO-PBE` and `NiO-HSE06`; 1.1.6 refused
  them. Two such structure files run under those names instead of `NiO` and
  `NiO_2`. A plan written by an older MACE keeps its names. 
- An OPT deck and an SP deck of one material given together (in a workflow file,
  `mace submit --progress` or the GUI's workflow builder) now run as its two
  steps, the OPT first, when MACE can show they hold one structure; 1.1.6
  refused every such pair with 'give the same material name; rename one'.
- An output's job id is read only from its own job log (`NiO-123.o`). 1.1.6 also
  took `NiO2-123.o`, which gave `NiO` the other run's job id and dropped that
  run from a database build.
- A finished output completes only the row of its own input, never another
  deck's row in the same folder.
- A database build now names outputs of one name that hold different structures
  `NiO_A` and `NiO_B` in any order and keeps apart those not shown to be one
  structure, where 1.1.6 called the first `NiO` and joined the rest unless the
  formula or space group differed; existing ids are kept.
- In the GUI, the panels, Zen Mode, Cluster, Workflows, Theme and Zoom UI moved
  from View to a new Window menu; Replace Element… is in Edit only, Coordination
  Analysis in Analysis only, and the Quantum ESPRESSO input is set up from
  Calculation › Set Up Quantum ESPRESSO Input…. Shortcuts are unchanged.
- The Explorer's right-click menu lists only what can apply to the file's kind;
  everything else is still in the menu bar and the command search.
- With no document open, paste a structure with File › Import from Clipboard… or
  Ctrl+V.
- With the UI scale above 100 %, the Inspector becomes a drawer over the 3D view
  when the window is narrower than 1100 px times the scale (1650 px at 150 %),
  as it already did below 1100 px at 100 %.
- A workflow file that lists two structure files of one name
  (`rocksalt/NiO.cif`, `highP/NiO.cif`) now runs both, each under its name with
  its folder added (`NiO_rocksalt`, `NiO_highP`), and shows the names before it
  writes anything; 1.1.6 ran one of them and said nothing. A `name` on an input
  sets the name yourself.
- `mace workflow` reads a listed `NiO.CIF`, and when a listed structure cannot
  be started it names the file and ends with exit status 1 (also with
  `--quick-start`); 1.1.6 went on without that structure and ended with 0.
- `mace submit DIR` with a `.d12` and a `.d3` of one name in the folder submits
  the other inputs, leaves those two, says how to run them and ends with exit
  status 1. 1.1.6 submitted the SCF job twice, or with `--track` two jobs that
  wrote one output.
- `mace completion --organize` does not move a file onto a different file of the
  same name in `sorted/`: it leaves it and lists it. With `-r`, outputs of one
  name in different folders are listed with their folders.
- `mace convert` and the workflow planner now ask "Magnetic order" for a
  structure with an element that can carry a magnetic moment (Enter, "Not set",
  writes the 1.1.6 input), so a piped answer script needs one more empty line
  there; `--magnetic-order not-set`, `--batch` and a saved options file skip the
  question.
- MACE no longer carries a built-in SLURM account: a job script names the
  account you set (`mace site set slurm.account <name>`, `MACE_SLURM_ACCOUNT`)
  or the one you choose when `mace submit` in a terminal or the GUI's Submit
  asks once, else it has no `#SBATCH -A` line and SLURM charges your default
  account.
- With several SLURM accounts and none chosen, `mace submit` in a terminal asks
  once which account to use, and `-i` and the workflow planner ask whether to
  remember the Account answer. Piped answer files are never asked, so their
  order is unchanged.
- A BAND run in a folder with more than 2,000 sibling folders again finds the
  DOS run beside it (exactly one match is still required).
- `mace analyze phonopy` now judges each displaced-supercell output by its last
  SCF, as the parent check does, so an output whose last SCF ran out of cycles
  stops the analysis with "SCF did not converge (the last 'SCF ENDED' line
  reports no convergence)".
- Outputs of runs that edit the geometry (SLABCUT, CLUSTER, NANOTUBE and the
  other geometry-editing keywords) are now read with the dimensionality CRYSTAL
  prints for the edited system, and properties outputs (BAND, DOSS) of slabs and
  polymers with the one their lattice vectors show; earlier versions read the
  input geometry's banner, so a SLABCUT slab counted as 3D.
- Clean (the GUI's spring relaxation and `mace preopt --method springs`) now
  reports the number of steps it took; it reported one more (a 200-step limit
  showed 201).
- The GUI's dimensionality hint, MCP's `structure_inspect` and Setup now use the
  vacuum rule of `mace calc` and `mace preopt` (at least 5 Å between atom
  surfaces), so a stacked slab with 6 Å of vacuum shows as 2D (not 3D) and a
  chain such as polyacetylene as 1D (not 2D).
- `mace preopt` and `mace calc` take `--vacuum-threshold` (Å of empty space
  between atom surfaces that makes an axis non-periodic; default 5, the rule
  they already used), and each report records the value as
  `dimensionality_vacuum_A`.
- `mace` reads an anisotropic SHRINK record (`0 ISP` followed by three factors)
  the same way in every tool, as CRYSTAL prints it; the dummy-output writer used
  to read it as 0 0 0.
- The defect builder's equivalent-density SHRINK suggestion reads the host's
  SHRINK record the way CRYSTAL does: a record with text after IS ISP is read
  instead of skipped, and a deck that ends with the SHRINK keyword no longer
  stops it with an error; dummy outputs read a lower-case SHRINK keyword.
- The stored energies keep their meaning: `total_energy_au`/`total_energy_ev` is
  the energy without D3, gCP and SRB, and
  `total_energy_corrected_au`/`total_energy_corrected_ev` the final energy with
  whichever of them the method has; the GUI's labels now say so ("E_total
  without D3/gCP/SRB", "E_total (final, corrections included)").
- The final (corrected) energy of HF-3c and HFsol-3c runs now includes
  CRYSTAL's SRB term, and the SRB energy is stored as
  `srb_energy_au`/`srb_energy_ev`; rebuild the database (`mace analyze
  --extract-properties <folder> --register`) to refresh older rows.
- The functional of HF-3c and HFsol-3c runs is now shown and stored (`HF3C`,
  `HFSOL3C`); it was empty.
- Stored periodic axes for molecules corrected; nothing shown changes.
- The number of optimization cycles is now the point count CRYSTAL prints at OPT
  END (outputs that print two convergence lines reported the first), and an SCF
  that ran more than 999 cycles (`CYCLES ***`) is stored with an unknown cycle
  count and the flag `scf_cycles_overflow`.
- The stored energy of a Hartree-Fock optimization (including HF-3c) is now the
  final geometry's; it was the first SCF's.
- The final energy MACE reports (run card, `facts()`, CLI and plots) is now the
  total with D3, gCP and SRB included where the method has them; the energy
  without them is shown beside it, labeled "without D3/gCP/SRB". The stored keys
  do not change.
- The run summary MACE's tools read (`facts()`) reports an SCF that ran more
  than 999 cycles (`CYCLES ***`) with an unknown cycle count, as the stored
  value does; it reported 999.
- `opt2d3`'s default band path (Enter at "Select format") now treats every slab
  and polymer output as one, as the workflow does: a slab made with SLABCUT, a
  helix, and properties outputs of slabs and polymers now get the high-symmetry
  label path, not the SeeK-path one.
- The defect tools (`mace defects`) now read an output whose last SCF ran more
  than 999 cycles (`CYCLES ***`): its energy is used and its cycle count is
  reported as unknown; they used an earlier SCF's energy and cycles, or found no
  SCF line.
- Outputs that print a coordinate with CRYSTAL's three-digit Fortran exponent
  and no E (`-1.213352918592-100`) are now read with all their atoms by the CIF
  converter, the optimization-restart reader, the defect tools, the GUI, the
  ion-fragment reader and the database build, which stopped on them or dropped
  those atoms: rebuild the database to refresh older rows. Job folders that get
  MACE's scripts copied into them now also get `crystal_numbers.py`, the number
  reader these use.
- For HF-3c and HFsol-3c optimizations, the first point of the GUI's
  optimization chart, energy card and comparison tables, the plot gallery's
  optimization pane and `mace analyze --convergence` now uses the energy with
  the D3, gCP and SRB corrections, like every later point; it used the bare
  Hartree-Fock energy.
- After the upgrade the GUI reads an optimization's convergence facts and output
  index again instead of reusing a copy made before (their versions are now 5),
  so an HF-3c or HFsol-3c optimization opened before shows its corrected first
  point; `mace analyze --convergence --json` prints version 5.
- Spin-polarized HF-3c and HFsol-3c decks written by the workflow planner and by
  `NewCifToD12` now carry UHF (an unrestricted run, the form `opt2d12` already
  wrote) and keep a SPINLOCK when one is set, and the planner's plain
  Hartree-Fock choice writes UHF when spin polarization is on (the default);
  these decks were written closed shell.
- An odd-electron HF-3c or HFsol-3c structure with spin polarization on (a
  charged cell, or one given a SPINLOCK) is now written as an unrestricted UHF
  deck with its SPINLOCK, by `NewCifToD12` and by `opt2d12`'s charge and
  `--spinlock` options; it was refused as closed shell. With spin off it is
  still refused.
- `opt2d12` and the other scripts that read a CRYSTAL output now recognize HF-3c
  and HFsol-3c runs; without the `.d12` beside the output they read them as RHF.
- The workflow planner now offers HF-3c and HFsol-3c under Hartree-Fock; it
  listed them as DFT functionals and wrote decks CRYSTAL23 refuses (KEYWORD HF3C
  NOT RECOGNIZED).
- Two outputs of different jobs in one folder that resolve to the same material
  are now both registered; the second was skipped and its properties were stored
  without a calculation. Rebuild the database to refresh older rows.
- `wB97X-D3` is now treated as CRYSTAL's own ωB97X-D3 functional (range
  separation 0.25, D3 with zero damping), not as wB97X plus D3(BJ); asking for
  D3 on plain wB97X is refused by every writer, which used to drop it silently.
- When a workflow launch falls back to the planner's own submission, a
  first-step deck whose copy name is taken is no longer skipped silently: an
  identical earlier copy is reused, a different one is neither overwritten nor
  submitted, and MACE names both files.
- A follow-up step whose workflow is not recorded anywhere now finds its
  workflow folder by the material id recorded in the step folder (or, for older
  folders without that record, by the exact folder name), so it no longer joins
  another material's workflow whose folder name contains its own (`1_dia` and
  `11_dia_sp`).
- A calculation whose name matches a material of another structure in another
  folder now gets an id from its name and folder (`NiO_B`) instead of a hash of
  the folder's absolute path, so ids are the same on every machine; an older
  database keeps its ids, read as aliases.
- Workflow and `mace submit -i` job scripts now use the memory setting a step
  carries: a properties step with a per-CPU memory value gets `--mem-per-cpu`,
  and a calculation step with a total memory value gets `--mem`, where both used
  the template's own form and value before.
- `mace preflight` now checks decks with the CRYSTAL build your job scripts load
  (the site's CRYSTAL module) when `[crystal] bin_dir` is not set, even if
  another CRYSTAL is already loaded or on your `PATH`. To use another build,
  pass `--crystal-bin PATH` or set `MACE_CRYSTAL_BIN`.
- The walltime recovery no longer treats an `sbatch --test-only` answer without
  a predicted start time as an acceptance: it then keeps the job within the
  configured maximum walltime, as when SLURM cannot be asked.
- Clean (the GUI's spring relaxation and `mace preopt --method springs`) now
  relaxes a bond between a heavy cation (Pd, Ag, Cd, In, Pt, Au, Hg, Tl, Pb, Bi)
  and a non-metal toward its length in the structure instead of pulling it
  short; other bonds relax as before.
- The Fermi energy MACE stores and the GUI shows now comes from one reader, the
  most precise value the output prints for its final geometry (an insulator's
  valence-band top; a molecule's HOMO, now labeled HOMO): rebuild the database
  (`mace analyze --extract-properties <folder> --register`) to refresh older
  rows.
- New CRYSTAL decks with a meta-GGA functional (SCAN, r2SCAN, the Minnesota
  families, B1B95, ...) no longer write XLGRID, so CRYSTAL uses its own larger
  grid; a grid you choose is still written, a follow-up deck keeps its parent's,
  and DEFAULT in the grid menu drops an old XLGRID line.
- Every CRYSTAL optimization menu, summary and plan now says what is optimized:
  cell and atoms (FULLOPTG), atoms only (ATOMONLY) or cell only (CELLONLY).
- A Loose convergence level is offered beside Standard, Tight and Very tight
  (level 0 in opt2d12 and cif2d12, level 4 in the workflow planner): CRYSTAL23's
  own SCF defaults and an optimization 3× looser than Standard; existing levels
  and their menu numbers are unchanged.
- `mace calc md`, `mace tau`, a workflow's tau step, the GUI's MD and
  relaxation-time fields and opt2d12's temperature-based smearing default now
  start at 298.15 K (was 300 K), so a TRANSPORT step after a tau step uses the
  relaxation time at 298.15 K.
- `mace calc md --ensemble npt` and the GUI's MD panel can now set the Berendsen
  coupling times (`--taut`, `--taup`; defaults 100 fs and 1000 fs, as before).
  The run's provenance records them.
- `mace workflow --quick-start` from CIFs, `mace workflow --spec` with CIF
  inputs and the GUI's workflow builder for CIFs now write HSE06-D3 decks, the
  same method as every other CRYSTAL default (was B3LYP-D3).
- `mace opt2d3 --non-interactive` no longer stops at a chemical-potential
  question when the output has no trustworthy Fermi energy: it writes no
  TRANSPORT deck and says why (give an absolute range in a settings file, or run
  BAND or DOSS from that SCF first).
- Building a database from a folder registers its outputs in sorted path order,
  so which of two same-named but different structures keeps the plain material
  id (the other gets its folder name added) no longer depends on the file
  system.
- `mace submit` (with or without `--array`) and a workflow's first step take a
  folder's decks in sorted name order (`m10` before `m2`), so array task numbers
  and submission order are the same on every file system. Arrays already
  submitted keep their task numbers.
- The pore wireframe in Structure Analysis no longer splits where a channel
  crosses a cell face, whatever math library numpy uses; elsewhere a wireframe
  vertex may merge with its neighbor differently than before (a shift of a
  thousandth of a grid step), and the pore surfaces and every pore number are
  unchanged.
- The workflow time left that `mace cluster job`, the GUI's job details and
  `mace monitor --status` show now counts a step stored with spaces around its
  calculation type (such as ` OPT10 `) as that type; it was counted as a type of
  its own.
- With an incomplete ase install (ase imports but its database module does not,
  for example without scipy), the warning "ASE not available. Structure storage
  will be limited." now prints when a database first uses its structure store
  instead of when MACE starts, and an error inside ase's database module no
  longer stops `mace` commands that never use that store.
- `python mace/workflow/monitor_workflow.py` now runs the matching `mace`
  command and shows its output: `mace monitor --status` (`--action status`, the
  default), `mace monitor --status --detailed` (`calculations`),
  `mace monitor --action stats` (`stats`) or `mace database --action query`
  (`materials`), instead of printing its own summary of the same database.
- A step that needs the Fermi energy (TRANSPORT's chemical-potential range, a
  DOSS window) and `mace opt2d3` now read it with MACE's one Fermi reader, from
  BAND/DOSS, then SP, then OPT, so such ranges can move (about 1.3 eV on some
  insulators) and an output whose value cannot be trusted gets no range.
- When none of a workflow's BAND/DOSS, SP or OPT outputs has a trustworthy Fermi
  energy (for example after a spin-locked SCF), MACE now runs a DOSS step first
  and then the TRANSPORT step, instead of skipping TRANSPORT; `mace workflow
  --status` shows the added step and TRANSPORT waiting for it.
- A finished ELASTIC, EOS, QHA or CPHF workflow step is recorded once, under its
  material (no second material `<material>_<module>`), and the workflow reports
  `completed`; rebuilding a database from the outputs removes such rows from
  older databases.
- The copy of a workflow spec MACE saves with each plan
  (`workflow_configs/spec_<id>/spec.json`) can now be run again with `mace
  workflow --spec`, and copies saved by older versions are accepted too.
- Job scripts MACE writes for tracked submissions now carry a checksum line that
  matches the script as written (it was computed before MACE added the database
  line).
- Writing a workflow plan reserves one workflow id instead of two
  (`workflow_configs/.workflow_ids/`).
- A folder no longer joins a workflow just because a folder above it holds
  workflow folders: `mace submit` and the queue manager join one only through
  the workflow ID its job scripts carry, its own project folder or its
  `workflow_outputs/`; `[workflow] parent_search = true` or
  `MACE_WORKFLOW_PARENT_SEARCH=1` restores the old search.
- A workflow step's folder number no longer counts the folders of another
  material whose name starts with the same characters (`1_dia` and `1_dia3`):
  the first SP of `1_dia` is `1_dia_sp`.
- A spin-polarized run whose spin-up and spin-down bands are identical (MACE's
  default spin-polarized setting on a non-magnetic material) is labeled 'α = β
  (non-magnetic)' in the GUI and `mace plotting`, and its note says 'identical
  (non-magnetic)'. Only a run computed without spin (one spin block) reads
  'closed shell'.
- On the vacuum scale, `mace plotting` and the GUI place the Fermi energy with
  MACE's one Fermi reader (the most precise value the POTC output prints)
  instead of its 3-decimal line, so the dotted line and the readout agree; it
  can move by up to 13.6 meV.
- The run card of a geometry optimization says what was optimized: cell and
  atoms, atoms only or cell only (a bare OPTGEOM is CRYSTAL's default, cell and
  atoms).
- A spin-orbit step after a CIF start (whose steps use HSE06-D3) now uses
  PBE0-D3, because CRYSTAL23's two-component SCF cannot run HSE06; the steps
  before it keep HSE06-D3, and MACE says so. Before, such a step was refused.
- In a workflow with more than one SCF of a material, a step that needs the
  Fermi energy now takes it first from the SCF whose wavefunction it runs from
  and that SCF's own BAND/DOSS runs, not from the material's newest BAND/DOSS;
  workflows from the built-in templates are unchanged.
- DOS runs now also store the intrinsic Fermi level, intrinsic carrier
  concentration and carrier curves at 298.15 K (new `_298k` keys, shown first);
  the `_300k` keys still hold 300 K values.
- Band and DOS plots and the DOS analysis now use the CODATA 2018 hartree
  (27.211386245988 eV, was 27.2114) and count the top valence-band grid point by
  an explicit rule, so stored DOS values of insulators move (the intrinsic Fermi
  level by up to 1.5 %, n<sub>i</sub> by up to about 30 %): extract DOS runs
  again.
- `mace submit` no longer adds an AMD20 node exclusion by default (1.1.6 added
  it with `--walltime`, `-i` and `--array --walltime`). To keep CRYSTAL jobs to
  chosen node types, set `[crystal] node_features` in site.toml, or pass
  `--exclude-amd20` or `--exclude-nodes`.
- `mace cluster` and the GUI's cluster view say "about" for a maintenance or
  reservation start that falls in the repeated hour when clocks go back, since
  SLURM's time does not say which of the two it is.
- A workflow FREQ step planned with "Phonon calculations" and "High-symmetry
  points only" now writes a phonon dispersion deck at the high-symmetry points
  (SCELPHONO with the unit cell, DISPERSION and BANDS), as `mace opt2d12` writes
  it, instead of a Gamma-point FREQCALC; plans saved before keep the old step
  settings until they are planned again.
- opt2d12 and cif2d12 now honor the "Enable PPAN (Mulliken population
  analysis)?" answer and a configuration's `ppan` setting; PPAN stays on by
  default.
- For HSEsol-3c, MACE now writes the integration grid you choose (it used to
  force XLGRID), and warns when that grid is coarser than XLGRID; the default
  stays XLGRID.
- `mace update` now refuses a shared MACE install (a folder installed by
  `scripts/install-mace.sh --shared`) with a message to ask the maintainer, and
  its message for a checkout you cannot write now says "Ask the maintainer
  (whoever installed it) to update it".
- `Crystal_d12/` and `Crystal_d3/` scripts now import the MACE package. Run
  them through `mace` (`mace convert`, `mace opt2d12`, `mace opt2d3`) or, when
  running a script directly, keep the `MACE_HOME`/`PYTHONPATH` lines that
  `setup_mace.py --add-to-path` writes; a copy of a script outside the install
  needs `MACE_HOME`. Delete flat copies of 1.1.6 scripts in working folders; a
  flat copy made by `copy_dependencies` needs `MACE_HOME`.
- The first 1.2.0 command that opens `materials.db` adds six columns to
  `calculations` and an empty table for stored arrays; existing rows read as
  CRYSTAL; 1.1.6 still reads the file.
- The `Crystal_d12/` and `Crystal_d3/` scripts and data moved to
  `mace/codes/crystal/d12/` and `mace/codes/crystal/d3/`, and the old paths keep
  working until after MACE 1.2.0; `Crystal_d3/Archived/` and
  `mace_config.get_template_path` are removed, and a `MACE_HOME` must point at a
  1.2.0 checkout.
- A CRYSTAL run that reached its normal last line (EEEEEEEEEE TERMINATION) with
  no error now counts as finished even when its output has no "TOTAL CPU TIME"
  line (for example a QHA run): MACE stores its results and continues its
  workflow instead of recording it as failed.
- The `mace monitor` error report now names an MPI abort with no CRYSTAL
  message (for example a charged cell without CHARGED) as the job monitor does:
  "unknown error" with CRYSTAL's own error line or how to reveal it, instead of
  "runtime error".
- The `mace monitor` error report now calls an optimization whose step size
  collapsed (trust radius 0, then MPI_Abort) recoverable, as the job monitor
  already treats it (a fresh optimization from the best geometry), instead of
  an unrecoverable runtime error.
- A job that `mace manager` or the early-failure check cancels while it is
  still running (for example an out-of-memory kill) is now recorded as failed
  with the same error type as at the job's end and recovered the same way (more
  memory, disk cleanup or more walltime), instead of staying canceled with no
  recovery.
- An HSE-type hybrid run that crashed on an odd-electron open-shell system is
  now sorted by `mace completion` into its own `screened_hybrid_odd` folder
  (before: `potential` or `memory`), and the GUI's failed list says more memory
  won't help and to change the functional, instead of suggesting more memory.
- opt2d12 and the workflow planner ask one more question after "High-symmetry
  points only": the phonon supercell (auto, the smallest that makes the path's
  points exact, e.g. 2×4×4 = 64 atoms for diamond; or n1 n2 n3). Enter keeps
  1 1 1 and today's Γ-only deck; scripted answers need one more line.
- CRYSTAL23 Setup asks the method type first, lists the DFT groups in
  Jacob's-ladder order with the 3c composites last (HF-3c and HFsol-3c under
  Hartree-Fock's Composite (3c)) and names the dimensionalities 3D (bulk):
  CRYSTAL and so on, so numbered answers change (hybrid is now 4, meta-GGA 3);
  typed names and decks do not.
- `mace plotting --band` now draws a band structure with its matched DOS in one
  figure, as `mace gui` does, written as `<material>.BAND_DOS.<format>` instead
  of `<material>.BANDS.<format>`; `--no-band-dos` gives the bands-alone figure
  and file name.
- Help text and the GUI's default-source notes now name
  `mace/codes/crystal/d12/README.md` and the moved module files; the old
  `Crystal_d12/` and `Crystal_d3/` paths keep working until after MACE 1.2.0.
- mace convert's flags are written --cif-dir, --output-dir, --save-options and
  --options-file in its help and the docs; the old --cif_dir, --output_dir,
  --save_options and --options_file keep working, and every multi-word flag of
  mace convert, opt2d12 and opt2d3 also reads with underscores (--out_file,
  --non_interactive, --config_file).
- Calculation Setup's Phonopy step now uses the same automatic supercell as
  `mace opt2d12 --calc-type PHONOPY` (each lattice vector at least 10 Å) unless
  you type a size; it no longer always uses 2×2×2, so a small cell gets a larger
  supercell and a large cell a smaller one. Type 2 2 2 to keep the old set.
- CRYSTAL's command-line menus list each option once, as the described lines, so
  a script that reads the bare "1: EXTERNAL" lines or the external menu's
  directory paths from the output reads the described lines instead; piped
  answers are unchanged.
- `mace opt2d12` follow-ups keep a parent deck's EXTPRESS pressure and its
  FRAGMENT (ATOMFREE), FIXCOOR and GCPAUTO records instead of dropping them.
- `mace workflow`'s method menus are now mace convert's (the method type, then
  the functional's group and the functional, numbered as mace convert numbers
  them), so an answer file that chose a method by number needs the new numbers;
  Enter still gives HSE06 with D3, and in Composite (3c) PBEH3C (it gave B973C).
- `mace workflow` lists its workflow templates once (the described lines); piped
  answers are unchanged.
- Plain Hartree-Fock defaults to UHF when spin polarization is on (the default)
  in `mace convert`, `mace opt2d12` and the GUI, as `mace workflow` already did:
  pressing Enter at the Hartree-Fock method list now writes UHF, or RHF when
  spin polarization is off; a typed RHF and a parent's RHF are kept.
- On a machine without SLURM that is not a login node, `[scheduler] backend =
  "auto"` now runs submitted jobs on that machine through MACE's local queue (at
  most `[scheduler.none] cores` at once, default half the machine's cores);
  `mace site set scheduler.backend slurm` keeps submitting to SLURM only.
- `mace opt2d12` from a parent deck without PPAN now defaults to no PPAN, as the
  parent; a parent with PPAN, a fresh deck and an output-only parent still
  default to yes.
- Answering No at "Apply Eckart conditions" now writes NOECKART (it was
  ignored); the default is still yes, and a follow-up of a deck with NOECKART
  defaults to no.
- An options file saved before 1.2.0 that says "method": "HF" without RHF or UHF
  now reads UHF when spin polarization is on (it read RHF), and says so; set
  "hf_method": "RHF" to keep a closed-shell deck.
- Workflow plans offer CHARGE and POTENTIAL steps, the planner's first step asks
  the k-point mesh, target pressure, fixed atoms, D3 form and gCP as mace
  convert does (later OPT steps too, from the parent step's values), and `mace
  workflow --spec` carries PPAN to later steps.
- MACE 1.2.0 stores band, DOS, geometry, history, transport, phonon and spectrum
  arrays in materials.db (compressed, lossless to the printed digits); a
  database built by 1.1.6 gets them when its outputs are extracted again without
  --skip-unchanged (in Update from Folder, untick Only new and changed files);
  [database] arrays turns classes off.
- An output that mentions DOSS and prints a Fermi energy is no longer stored as
  a DOSS run unless it is one; re-extract such a run to correct its type.
- QHA runs store the volume, bulk modulus and thermal expansion at 298.15 K
  (interpolated between the two grid temperatures around it) beside the 300 K
  values; a database built by 1.1.6 gets them when its outputs are extracted
  again without --skip-unchanged (in Update from Folder, untick Only new and
  changed files).
- Folder builds file a material's CPHF, ELASTIC, EOS, QHA and phonon runs under
  one material; an existing database keeps its ids until mace database --action
  merge-materials (run it with --dry-run first) merges them, keeping the old ids
  as aliases.
- Folder builds record each run's own start and end dates (from its output);
  folder builds and the queue's completion step infer the parent of properties
  runs and the geometry source of other runs (marked inferred) and fill the code
  version and method; rebuild a database with mace analyze --extract-properties
  DIR --register --skip-unchanged to add them to older rows.
- mace database --action properties prints the labels and units of the GUI's
  Properties tab instead of title-cased keys, and the LaTeX export's energy is
  the final (corrected) total with the plain one labeled beside it: scripts that
  parsed the old text need the new labels.
- MACE 1.2.0 drains held work only in the databases its own install registered
  (a 1.1.6 install still drains every registered one); a database an earlier
  MACE registered is drained by the install that wrote its held job scripts, by
  a completion step of its own jobs, or by `mace queue drain --db <db>`.
- Job scripts written by MACE 1.2.0 keep a FREQ run's FREQINFO.DAT and
  HESSFREQ.DAT beside the output (as <job>.FREQINFO.DAT, <job>.HESSFREQ.DAT) and
  stage FREQINFO.DAT back for a FREQCALC RESTART deck, so a FREQ run cut by its
  walltime can restart; scripts written earlier do not; run mace submit again to
  rewrite them.
- On MSU HPCC, job scripts written by MACE 1.2.0 also load
  SciPy-bundle/2023.07-gfbf-2023a for the completion step (numpy no longer comes
  from ~/.local), and a completion step that cannot import numpy says so and
  names [modules] python; a site.toml with its own [modules] python list is
  unchanged.
- `mace convert` now writes the LEVSHIFT, HISTDIIS and BIPOSIZE/EXCHSIZE answers
  (or an options file's `scf_settings`) into the deck; before, it asked them and
  wrote its defaults. Options files that record these keys get them in their
  decks.
- Direct SCF can be switched off: `scf_settings.scf_direct: false`, the plan key
  `scf_modifications.SCFDIR: false`, the question "Direct SCF (SCFDIR)?" or
  Setup's Direct SCF row write NODIRECT; scripted answers to mace convert's or
  opt2d12's advanced SCF questions see one more question after HISTDIIS.
- An explicit TOLDEE or SCF MAXCYCLE below an ELASTIC, EOS, QHA, CPHF, PHONOPY
  or FREQ deck's floor (a typed answer, a step's `tolerance_modifications` or
  `scf_modifications`) is written as given, with a warning; the parent's own
  values are still raised to the floor.
- MSD and QHA results add 298.15 K values (`*_298k`) beside the 300 K ones,
  listed first; the carrier, band-edge, MSD and mechanics properties are version
  2, so runs extracted by 1.1.6 are offered re-extraction.
- CRYSTAL's bundled basis libraries carry license records (no terms stated by
  any source; citations shown; the article licenses quoted), and the legacy
  `stuttgart` library no longer ships Tl (281) or `231.SDF`.
- `mace analyze --list-properties` groups its keys by code and gives each row a
  `code` (also in `--json`); it now lists Quantum ESPRESSO's and LAMMPS's own
  keys too.
- A CRYSTAL17 ECH3/POT3 run is now read as a CHARGE+POTENTIAL run (its grid,
  cube files and computed properties are stored, as for CRYSTAL23); CRYSTAL17
  prints only the ECH3/POT3 timing lines, without CRYSTAL23's START and END
  lines.
- A CRYSTAL17 output whose conventional-cell row is cut by the 5000-character
  window of the starting-geometry reader no longer stores wrong crystallographic
  cell parameters (diamond: c 3.5, alpha 4, beta 4, gamma 8); it stores none, as
  CRYSTAL23 outputs of the same run.
- A CRYSTAL17 FREQ run with Born charges now stores its static and
  high-frequency dielectric constants, as a CRYSTAL23 run does (CRYSTAL17 prints
  the header of the vibrational contributions' sum with a stray apostrophe,
  which was not recognized).
- A CRYSTAL17 QHA run now stores CRYSTAL's Grueneisen-model table and the mode
  Grueneisen parameter at 298.15 K and 300 K, as a CRYSTAL23 run does (CRYSTAL17
  prints the table without its volume column, and another table had been read in
  its place).
- CRYSTAL MOLECULE and POLYMER decks of a molecule or chain whose atoms cross
  the CIF cell boundary are now written whole, together with what touches it
  across that boundary (1.1.6 wrote them as given, split across the box; SLAB
  decks were already whole).
- A follow-up of a parent with ATOMSPIN carries the parent's starting spins
  (1.1.6 dropped them, so the child started ferromagnetic).
- `mace/utils/copy_dependencies.py` is deprecated and will be removed in the
  MACE 1.2.0 full release: the Crystal_d12 and Crystal_d3 scripts import the
  mace package (a flat copy finds it through `MACE_HOME`). It still copies its
  files and now prints a deprecation line; its file list no longer grows.
- `copy_dependencies.py` exits 1 and prints no success line when the target
  folder is missing or a copy fails.
- A CIF in a non-standard setting of its space group (Pbnm, P2₁/n, a shifted
  origin, ...) is now written to a CRYSTAL deck in the standard setting, named
  in a `Setting:` line, and a CIF without symmetry operators is read in the
  setting its symbol names; 1.1.6 wrote a different structure, so convert such
  CIFs again.
- A CIF whose cell is larger than the conventional cell of its space group (a
  supercell, or a centered cell such as 'C 4/m m m') is now written whole in its
  own cell; 1.1.6 kept one atom per symmetry orbit of the smaller cell, so atoms
  were missing from the deck. Convert such CIFs again.
- MOLECULE decks, and SLAB or POLYMER decks written without symmetry (group 1),
  of a CIF that has symmetry now list every atom; 1.1.6 listed only the
  symmetry-unique atoms, so atoms were missing from the deck. Convert such CIFs
  again.
- A SLAB deck in a layer group and a POLYMER deck in a named rod group are now
  held to the group's axes and origin (a polymer's y and z as distances, one
  atom per symmetry orbit) and refused when the structure does not fit (some
  layer groups only warn), where 1.1.6 wrote a different structure.
- A MOLECULE deck of a closed-shell molecule with exact symmetry is now written
  in the point group MACE finds (the symmetry-unique atoms only, in CRYSTAL's
  axes for that group, so coordinates and atom numbering follow those axes),
  where 1.1.6 wrote every atom; `low_dim_symmetry: NONE` restores the earlier
  deck.
- Update from Folder… (and `mace analyze --extract-properties --register`) now
  records runs that failed or did not finish, with the reason; 1.1.6 skipped
  them.
- Exported, filtered and compared values of a material now come from the run the
  Database view shows, and the export names its method; before, they could come
  from another run.
- Formulas of organic compounds (carbon and hydrogen, without an alkali or
  alkaline-earth metal) are written in Hill order in the Materials list and the
  structure viewer: ethylene carbonate is now C3H4O3, not H4C3O3. Other formulas
  are unchanged.
- A chain's FREQ and QHA decks are written in rod group 1 with every atom, also
  after a chain that ran in a rod group (1.1.6 kept the group): CRYSTAL23 gave
  wrong modes in rod groups with a screw axis. `freq_rod_group: KEEP` keeps the
  group.
- `mace submit --exclude-nodes` passes every name on to the scheduler and warns
  about one it does not recognize (a name with a space, a quote or `;` is
  refused); 1.1.6 dropped such a name without a word.
- `mace opt2d12` asks new questions (Target pressure and FRAGMENT after
  MAXTRADIUS; the dispersion form, gCP and, with the parent's .f9 beside the
  output, GUESSP after Direct SCF (SCFDIR)) where Enter keeps the 1.1.6 deck, so
  a piped 1.1.6 answer script needs an answer at each, or use `--save-options`
  and `--options-file`.
- `mace analyze phonopy` now leaves the three acoustic modes at Gamma out of
  the thermal properties; in 1.1.6 the rounding noise of those modes could add
  a small term to the heat capacity that depended on the CPU.
- A follow-up deck of a restricted open-shell (ROHF) run now keeps ROHF and the
  parent's spin; 1.1.6 wrote a closed-shell RHF deck for it without a word.
- CIFs written with `--preserve-symmetry` now list the space group's symmetry
  operators, so every CIF reader rebuilds the same atoms.
- `mace opt2cif --preserve-symmetry` now reads its CIF back and writes none,
  saying why, when the space group's operators do not rebuild the output's atoms
  (a supercell or another setting); 1.1.6 wrote a wrong file for such an output.
- GUI Setup now joins the pieces of a molecule or chain split across the box
  edge only when their atoms touch, as the command line does; 1.1.6's Setup cut
  the box at its widest gap. `rejoin` restores either rule.
- A workflow started by MACE 1.1.4-1.1.6 continues with your `[slurm] account`,
  else your SLURM default account, not the account its copied job-script
  templates in `workflow_scripts/` name; to keep that account, set it with `mace
  site set slurm.account <name>`.
- Properties job scripts written by MACE 1.2.0 keep unit 27 of a POLARI run
  beside the output (as `<job>.f27`) and stage `<job>.f28` and `<job>.f29` for a
  SPOLBP deck; a job with none of these files runs as before.
- `mace analyze elastic` and the GUI's CPHF results now complete the dielectric
  tensor of a cubic or uniaxial crystal from the components CRYSTAL prints;
  1.1.6 read the others as zero (a cubic crystal showed ε<sub>yy</sub> =
  ε<sub>zz</sub> = 0 and a third of its polarizability).
- `mace manager --dry-run` is refused (exit status 2): the queue manager has no
  dry run. 1.1.6 printed a note and submitted the jobs. `mace manager --status`
  shows the queue without submitting.
- A slab, chain or molecule no longer stores space group 1, in the materials
  table and, for a polymer, as its `space_group_number` property; its layer, rod
  or point group is stored as before.
- `mace run --track` no longer refuses to start when `materials.db` cannot be
  opened: the inputs run, recording is tried again as each one ends, and a run
  that still cannot be recorded says so with the command that records it
  afterwards. 1.1.6 ended with exit status 2 and ran nothing.
- A band structure's valence and conduction edges are now counted from the
  electrons; 1.1.6 took any band rising more than 27 meV above CRYSTAL's Fermi
  energy as empty, which called hBN a metal and stored wrong effective masses
  and Fermi velocities for it. Extract such BAND runs again.
- `band_structure_k_points` counts each k point once; 1.1.6 counted both spin
  blocks.
- A properties run whose output prints the Fermi energy to three digits now
  takes the parent SCF's value; stored work functions change by up to about 14
  meV.
- The equation-of-state fits of a slab or chain (`eos_fits`) are stored as
  `area_ang2` or `length_ang` with the modulus in GPa·Å or GPa·Å²; 1.1.6 stored
  them as `volume_ang3` and `bulk_modulus_gpa`.
- A slab's surface energy is stored only against the bulk it was cut from, or
  one you name with `--reference bulk=`; 1.1.6 used any 3D run of the same
  formula and method.
- `mace convert` now writes a slab CIF in its layer group when the atoms lie on
  the group's fixed origin (hBN: layer group 78), and otherwise in layer group 1
  with a note; 1.1.6 stopped with no deck. `--layer-group` and `--rod-group` set
  the group.
- `mace convert` no longer asks "Use the 'reduced' structure anyway?" when the
  asymmetric unit holds every atom of a cell without symmetry-equivalent atoms
  (a P1 molecule, a two-atom cell): piped answers for such CIFs are one line
  shorter.
- `mace opt2d3` no longer asks a 3D parent for its non-periodic directions on
  CHARGE and POTENTIAL: piped answers for a 3D bulk are two lines shorter per
  map.
- `mace opt2d3 --non-interactive` without a wavefunction file beside the output
  writes no deck, says so in one line and ends with exit status 2; 1.1.6 printed
  a question nobody answered and ended with 1.
- After choosing a functional category, Enter now selects PBE (GGA), r2SCAN
  (meta-GGA), HSE06 (hybrid) or HSEsol-3c (3c); 1.1.6 selected the first name of
  the list.
- `mace opt2d12` now asks the calculation type before "Use these exact
  settings"; a piped y or n there is read as 1.1.6 read its first question.
- Exit statuses follow one rule now: 2 for a wrong use or a refusal, 1 for a
  failure while working, 0 when the work was done or you answered no. The
  commands below changed; 1.1.6 ended most of these cases with 0 or with a
  traceback.
- `mace recover` and `mace engine --action status`: 2 for a calculation, an
  error class or a material they do not know, and for a calculation that has not
  failed. Answering no to `mace workflow --cancel`: 0. `mace workflow --spec`
  naming a step past the last one: 2.
- `mace opt2cif`: 1 when an output fails to convert, 2 when it finds none; a
  properties output is skipped and does not count. `mace opt2d12 --directory` on
  a missing folder and `mace convert --batch` without its options file: 2.
- A missing input file: 2 and one line in `mace completion -d`, `mace slice`,
  `mace tau`, `mace animate --list-modes` and `mace defects build`. `mace
  defects` without an action: 2.
- `mace plotting`: 2 when nothing could be drawn from what it was given; 1 when
  some figures were drawn and a named file was missing or failed (1.1.6 skipped
  a missing name and ended with 0).
- `mace database`: 2 for a wrong use or a refusal (an unknown material, action,
  option or value, an option without its value, a database path that does not
  exist, a request it cannot answer, `history --operation rollback`); 1 when
  `validate` finds errors or an export cannot be written.
- `mace analyze` without a known tool, `mace monitor --status --json` and `mace
  analyze --convergence` on another code's output: 2; piped answers that run
  out, are wrong three times in a row or are refused: 2 with one line each and
  nothing written; output piped into a command that stops reading (`| head`): 0,
  quietly.
- A plot's Export writes PNG and SVG on a white page in a light theme (1.1.6: a
  transparent page) and names each CSV column with its quantity and unit; a band
  structure's DOS follows as a second block of the file.
- A CRYSTAL run that failed under `--track` now stores the same formula and
  dimensionality as a folder build of its output; 1.1.6 kept the deck's formula
  for it.
- `mace manager` counts your queued jobs as `mace queue status` does, jobs on
  partitions a plain `squeue` hides included; 1.1.6 could show more free slots
  than you had, and a `--max-jobs` below your queue budget could be exceeded.
- `mace monitor --action report` prints its summary as text and writes a file
  only with `--output FILE`; 1.1.6 printed a Python dictionary and always wrote
  `system_report_<time>.json`.
- `mace engine --action workflow` counts a material's finished calculation types
  against the types its own workflow plans; 1.1.6 printed them against a fixed 4
  (for example "7/4 steps").
- `scf_fmixing_percentage` now holds the run's own Fock mixing; 1.1.6 stored 30
  for every run. Extract again to correct stored rows.
- The lowest and highest frequency of a phonon dispersion run are now taken over
  the whole path, and a polymer's four zero modes are all left out; 1.1.6 read
  both from the first printed k point and kept a polymer's fourth zero mode as a
  vibration.
- The Mulliken summary no longer stores `oxidation_state` and `formal_charge`:
  1.1.6 derived them by rounding the Mulliken charge (carbon in diamond read
  -2).
- `dos_at_fermi` is 0 for a run with a band gap; 1.1.6 stored the DOS grid point
  nearest the Fermi energy, which for an insulator lies in the valence band.
- The QHA thermal expansion at 298.15 K and 300 K is read from CRYSTAL's
  Grüneisen table; 1.1.6 read the Helmholtz table's last rows, a numerical end
  effect (diamond: 1.6e-08 K⁻¹ instead of 4.2e-07 K⁻¹). Extract QHA runs again.
- A slab's band path is labeled from its deck (for hBN: M–Γ–K); 1.1.6 stored
  BAND.DAT's placeholder labels (A-A-A). `band_gap_is_direct` is yes when the
  direct and the fundamental gap are equal.
- `mace convert` now turns a CIF's cell as GUI Setup does (every distance kept,
  with a one-line note) before writing a SLAB, POLYMER or MOLECULE deck when the
  cell's axes are not at right angles or its vacuum is not along c, also when
  the dimensionality is typed; 1.1.6 wrote such a deck with wrong interatomic
  distances.
- File › Export Structure now names a CIF by its form: `<name>_P1.cif` with
  every atom and `<name>_<space group>_<number>.cif` for the symmetrized cell
  (for example `MgO_Fm-3m_225.cif`; a structure with no space group, such as a
  molecule, gets no suffix). 1.1.6 named both `<name>.cif`.
- A piped script whose answer is refused now ends with exit status 2 and writes
  nothing, in `mace convert`, `mace opt2d12`, `mace opt2d3` and the planner;
  1.1.6 asked again, took the next line for it and could write a deck or plan
  with other settings than asked.
- MCP: `workflow_status` with an unknown id and `calc_run` with a failed command
  now answer as errors (`isError: true`), `output_summary` refuses a file that
  is not a run's output, and `structure_vacuum` reports the repeats it wrote;
  1.1.6 answered the first three as successes with the failure inside, and
  reported `[1, 1, 1]`.
- A material without a band-structure run now shows a band gap in the Materials
  list, in Key results and in `mace database --action calculations --summary`,
  taken from its single point, else its optimization, and marked (SCF mesh). Its
  exported and filtered `band_gap` is the same value; 1.1.6 exported the last
  stored `band_gap` row, whichever run wrote it.
- The first screens of `mace convert`, `mace opt2d12`, `mace opt2d3` and the
  workflow planner are shorter; the planner's steps are numbered in order, and
  Enter at a level question takes the level marked Default (1.1.6 refused a
  blank answer). The questions and their order are unchanged.
- The workflow planner and `mace submit --progress interactive` ask one question
  about resources for all steps, and the planner one about advanced options;
  1.1.6 asked up to three per step and the planner three blocks of settings. A
  piped script that answered each with a blank line needs fewer lines there.
- `mace slice` names the CSV's third column by its quantity and unit (for a
  potential map `# x_A,y_A,potential_Ha_per_e`); 1.1.6 wrote `value`.
- A job submitted without tracking no longer leaves an empty materials.db in its
  folder when it ends; 1.1.6 created one.
- `mace database`, `mace manager --status`, `mace recover --action stats` and
  `mace engine` no longer create a `materials.db` where none exists: they say so
  and end with exit status 2. Inside a workflow folder they read the workflow's
  own database as before.
- `mace database --action validate --fix` is refused: validate never changed a
  database; 1.1.6 printed "Fixes Applied" and changed nothing.
- A CIF the GUI writes (File › Export Structure, Save, Save As) names its data
  block after the document (`data_MgO`) and labels its atoms as the screen does,
  a label that repeats with a running number (`Mg1_1`); 1.1.6 wrote
  `data_image0` and numbered the labels per element.
- A run recorded under a name the database already has joins that material only
  when it is the same input file, continues one of its runs or is the same
  structure; otherwise it becomes its own material with its folder added
  (`NiO_projB`), where 1.1.6 filed it under `NiO`.
- `mace opt2cif` now keeps a `.cif` beside the output that MACE has no record of
  writing and that differs from the new one (your `NiO.cif` beside `NiO.out`)
  and reports that output as not converted (exit status 1), where 1.1.6 replaced
  it; `--overwrite` or `--output-dir DIR` writes the new CIF.
- `mace opt2d3` takes settings only from the output's own deck (`NiO.d12`,
  `NiO_opt.d12`), never from a neighbor whose name only starts the same
  (`NiO2.d12`), and uses a bare `fort.9` only when the folder holds one output;
  the GUI's Setup does the same.
- File names that differ only in case (`nio.cif`, `NiO.cif`) count as one name:
  each gets its folder added. 1.1.6 ran them as `nio` and `NiO`, which is one
  folder on a file system that ignores case.
- `mace opt2cif --output-dir`, `mace opt2d3 -o` and `mace plotting -o` write the
  files of two inputs that would share a file name side by side (`NiO_A.cif`,
  `NiO_B.cif`), where 1.1.6 wrote the second over the first, and keep a small
  record, `.mace_names.json`, in a folder you name.
- `mace convert` and the workflow planner now read a CIF's dimensionality from
  its vacuum (at least 5 Å between atom surfaces), so Enter writes a SLAB,
  POLYMER or MOLECULE deck for such a file where 1.1.6 wrote a 3D deck with a
  full cell relaxation; `--dimensionality 3` keeps the 3D deck.
- Batch Setup's folder name now follows the calculation you pick until you type
  a name of your own.
- Batch Setup now refuses an option that Setup shows grayed with one message
  that says why, instead of failing each file.
- After Submit, Batch Setup names the jobs it submitted, with a button that
  opens Jobs.
- `mace convert` now writes `.mace_names.json` (and a `.lock` file) into the
  output folder; MACE uses it to keep output names apart.
- `mace database --db PATH` and, in a folder with one workflow, `mace analyze
  --extract-properties --db PATH` now use PATH; 1.1.6 ignored `--db` there (it
  read `materials.db` in the folder, or the workflow's database). `--db-path
  PATH` works as before.
- Without ase, new registrations can store another formula than older rows of
  the same compound (CH where an older row has C2H2) until those rows are
  ingested again with ase installed; a formula filter matches the new spelling
  only.
- Batch Setup puts a file's folder after its name (`NiO_A`, `NiO-slab`) and
  shows it in the Preview, where 1.1.6 put it in front (`slab_NiO…`) and
  recorded such decks under materials named `slab`, `bulk` or `pbe`; writing a
  new batch over an earlier MACE's batch folder is refused.
- In Setup, writing a second, different structure of the same name from another
  folder into its own folder goes to a folder of its own (`setup/NiO_B/`); 1.1.6
  asked to overwrite `setup/NiO/`.
- `mace database` reads the database named with `--db-path=PATH` (and
  `--db=PATH`); 1.1.6 ignored the `=` form and read `./materials.db`.
- `mace monitor` and `mace status` read the database named with `--db` (or
  `--db-path`) also in a folder with a workflow, and say which workflow database
  they leave; 1.1.6 read the workflow's database there.
- `mace database --units` takes a Key result's display name (`band_gap`) or
  family name (`gap`) and converts the stored value it reads, as `--filter`
  reads it; 1.1.6 ignored `--units` for such a name.
- An HSE-type hybrid run whose SCF blew up (DIIS NaN) on an even-electron
  high-spin state is reported as `screened_hybrid_spin_error` in its own
  `mace completion` folder and is no longer resubmitted with more memory.
- `mace database --action query --material-id` names each other input file
  recorded for the material on an `Input:` line (a deck copied to another
  folder, a merged material); 1.1.6 printed no input file.
- File > Open Folder now opens your home folder. In every folder MACE GUI
  serves, hidden files and folders (names that start with a dot) are neither
  listed nor opened, except MACE's own: a workflow's database, a job array's
  logs, the project's class library and the example database.
- Building a database, `mace completion --recursive`, the queue manager
  (`mace manager`) and the MCP `outputs_scan` tool no longer read outputs
  inside hidden folders or with hidden names (names that start with a dot);
  `--include-hidden` (MCP `include_hidden`, the GUI build dialog's "Include
  hidden folders") reads them as before.
- A recovered workflow step is now resubmitted with the job-script template of
  its own step; before, a workflow whose steps were not in the default order
  could not resubmit it.
- The results of a recovered run are now stored on its own row; before, a
  recovered run that kept the failed run's file names had its results stored on
  the superseded row.
- Batch Setup's commands.sh now passes `--magnetic-order not-set` on each
  CRYSTAL line when no magnetic order is set, so running it again never asks
  about a magnetic order; the decks it writes are unchanged.
- A CRYSTAL batch in Batch Setup now lists the folder's magnetic CIFs (.mcif)
  and selects them with the CIFs, so writing it also writes their decks.
- Calculation Setup's CRYSTAL command now includes --magnetic-order not-set
  when Magnetic order is left unset; the input it writes is unchanged.
- In Calculation Setup, turning Spin polarized off for a structure with an
  element that can carry a magnetic moment now sets Magnetic order to
  Nonmagnetic: Write Input writes the same deck into the structure's NM folder
  (setup/<name>/NM/) beside magnetic_orderings.json.
- Select All and Select None work in a trajectory's views: they pick its atoms
  for framing, centering and measuring; the trajectory stays view-only.
- `mace manager` now submits every deck that has no calculation of its own and
  lists the decks it submits for the first time, so its first pass after the
  upgrade can submit decks 1.1.6 skipped (another deck of the same material name
  had been submitted); `--max-jobs` still limits each pass.
- A tracked run that left no output of its own is no longer completed from
  another output file in its folder; once its job has left the queue it is
  treated as a run that wrote no output. In a folder with several decks a run's
  file list holds only its own files.
- `mace analyze --extract-properties` without a folder, or with `--db-path` in
  a folder that does not exist, says so in one line and ends with 2; 1.1.6
  ended with 1 (and a traceback for the missing folder).
- A d12 deck written from a CIF now writes 0.0000000000 for a coordinate on a
  cell face where 1.1.6 could write 1.0000000000 or -0.0000000000: the same
  position, and the deck is now the same on every computer.

### Added

- Calculation Setup (Quantum ESPRESSO, LAMMPS): 3 Save asks where a CIF's input
  goes, Own folder (setup/<name>/, the default) or In place (beside the CIF).
- `mace run` and `mace submit` take `--no-track` (record nothing); `mace status`
  and `mace recover` settle a recorded job whose completion step did not run
  ("Settled <id>: ...; its job left the queue."); MCP's `job_submit` takes
  `record` (default true).
- `mace convert --name FILE=NAME` names a CIF's deck; `--preview` prints the
  decks a CIF folder would write and writes nothing.
- Calculation Setup: a CRYSTAL follow-up of a Quantum ESPRESSO or LAMMPS run
  shows the questions `mace next --code crystal` asks (method, basis set, SCF
  and the rest) under the hand-off rows, says "from the parent" where the
  parent's method is carried, and writes the deck `mace next --code crystal`
  writes for the same answers.
- Calculation Setup, Batch Setup and the workflow builder: What this build runs…
  beside the Code menu shows what the installed build of the code runs, as
  `mace codes CODE` prints it.
- `mace convert` (CRYSTAL) takes the `--magnetic-*` flags and `--magnetic-list`:
  one deck per chosen ordering in a folder of its own (the material unchanged)
  with a study file, a folder under one rule with a summary before anything is
  written, and a follow-up written by `mace opt2d12` from a run of an ordering
  stays a run of that ordering. An ordering with a net moment whose starting
  moments you gave (`--magnetic-moment`) or a magnetic CIF gave holds its net
  spin for its first 10 SCF cycles (SPINLOCK; `--magnetic-lock-cycles`, 0 off);
  not with MACE's default moments, with SMEAR or in a geometry optimization.
- `mace convert --code qe` reads a hand-written or hand-edited pw.x input as the
  source of a new calculation: its structure with its starting spins and the
  settings MACE can read back, with one Note naming what it does not read; an
  input with its finished run beside it is that run's follow-up, and the input's
  own calculation type is the default. A LAMMPS input MACE did not write is
  refused with its reason.
- `mace plotting --name FILE=NAME` and `--dry-run`.
- MACE finds the rod group of a chain and names it at conversion; with
  `low_dim_symmetry: AUTO` (`--low-dim-symmetry auto`, or Setup's row) a
  closed-shell chain whose symmetry is exact within `symmetry_tolerance` is
  written in it, with its symmetry-unique atoms moved onto CRYSTAL's axes; its
  frequency decks stay in rod group 1. By default chains are written as before,
  apart from the frequency decks. `mace opt2d12` prints one line when it writes
  a spin-polarized chain deck without SMEAR or SPINLOCK from a parent that looks
  metallic, suggesting either; nothing in the deck changes.
- The example suite has a Builder section
  (`examples/suite/builder/<family>/<recipe>/`): 23 structures made with
  `mace build`, in 12 families, each beside its build record.
  `mace build rebuild <file> --root <its folder>` replays any of them, the
  GUI's Build tab shows each record, and `mace examples` lists them.
- With several SLURM accounts and none chosen, MACE asks once which one job
  scripts name (`mace submit` in a terminal, the `-i` and planner Account
  answers, the GUI's Submit dialog and Settings › Advanced) and saves the
  answer as `[slurm] account` in your `site.toml`.
- `mace calc` and `mace preopt` record the method as a structured descriptor
  (`method_descriptor`, `method_fingerprint`) and the calculation's code and
  type (`calculation`) in their provenance JSON; nothing else in the outputs
  changes.
- The standalone connect scripts save a profile (`mace-gui-connect.sh --save
  [NAME]`, `mace-gui-connect.ps1 -Save [-SaveAs NAME]`) and ask the first-run
  questions on a terminal, as `mace gui connect` does; no Python needed.
- `mace codes --list` (listed by `mace help` and `mace help setup`): the
  calculation codes in this installation, their versions and what each can run.
- Workflow specs accept `code: crystal` on a step (other codes come with
  mixed-code workflows).
- Workflows may set a code per step; such plans are written as version 2 and
  need MACE 1.2.0 or later. MACE 1.1.6 refuses a version 2 spec ("spec version 2
  is not supported (this MACE reads version 1)"), stops at a version 2 plan with
  an MD step ("Invalid calculation type: MD"), and starts a version 2 plan whose
  other code's steps are SP or OPT without reading their code. CRYSTAL-only
  workflows are unchanged.
- `scripts/install-mace.sh`: one-command cluster install from a release tag;
  `--shared` makes a versioned group install with a modulefile.
- `mace update` tells you to ask the maintainer on a shared install.
- `[naming] tokens` (profile and `site.toml`) and `--name-tokens`: which parts
  new file names write; the default `legacy` keeps every 1.1.6 name. New file
  names in MACE's naming grammar take their material id from the name's
  material part; every name MACE has written keeps its id (a hand-made name in
  the grammar's form, such as `SOD_dft_crys_opt_HSEsol3c`, now gives `SOD`).
- `mace run` and `mace submit` take `--scratch DIR` (or `.mace_scratch`) to put
  a chosen directory first in the job script's scratch list; scripts generated
  without it are unchanged. The GUI's Submit dialog has the same Scratch
  directory field for both routes (empty keeps the default).
- File-name tokens for Quantum ESPRESSO and LAMMPS runs (code, pseudopotential
  family and force-field names); existing names keep their material ids.
- Quantum ESPRESSO (pw.x) backend core: capability record, the option catalog
  in CRYSTAL's order (structure, calculation, optimization, method,
  pseudopotentials and cutoffs, k-points and SCF, spin and occupations,
  advanced electronic), every refused pw.x feature listed with its reason.
- Quantum ESPRESSO k-point meshes follow CRYSTAL's density rule (checked
  against it on every test deck), and the lookup of a user's QE pseudopotential
  folder.
- Quantum ESPRESSO input writer (pw.x SP, relax and vc-relax, including
  cell-only, constant-volume, fixed-atom and pressure optimizations, for 3D, 2D
  and 1D cells of every crystal system), each input form checked in pw.x 7.4.1.
- Quantum ESPRESSO input reader (every ibrav, card unit and K_POINTS form) and
  output reader and classifier (energies, forces, stress, Fermi level,
  magnetization, symmetry count, final structure; every outcome class of the
  QE test runs).
- Quantum ESPRESSO is a registered code: `mace run` runs a QE input given by
  name (recognized by its content, hand-written inputs included) with a QE job
  script that shares CRYSTAL's install pin, scratch guard and completion step (a
  pseudopotential checksum failure leaves no empty scratch folder and no
  Terminated line in the job log), and the GUI Setup's Code menu lists QE with
  its generated options form. Site files take `[modules] qe`, `[qe]` and
  `[resources.qe]` tables. When `[qe] pools` does not divide a job's MPI
  processes, pw.x runs with the largest pool count below it that does, and the
  job log says so.
- The PseudoDojo norm-conserving pseudopotential tables for Quantum ESPRESSO
  (PBE and PBEsol, v0.4.1, standard accuracy; CC BY 4.0) ship with MACE,
  xz-compressed, and are unpacked read-only on first use with every checksum
  checked and the license notice recorded; the family and version can be chosen
  per run or as a site default (`[qe] default_pseudo_family`), your own folder
  (`[qe] pseudo_dir`) is used when you name it, and other PseudoDojo versions
  install from a downloaded tarball with their own license recorded. PBE v0.5
  ships as a choice and becomes the default once it is checked in pw.x. MACE
  writes Quantum ESPRESSO inputs with hybrid functionals (HSE06, PBE0, B3LYP,
  and HSEsol and PBEsol0 through libxc), meta-GGAs (SCAN, r2SCAN, SCAN0 through
  libxc), BLYP, PW91, SOGGA, WCGGA and SVWN (WCGGA and SVWN through libxc) and
  the nonlocal vdW-DF family (vdW-DF, vdW-DF2, vdW-DF-cx, optB88-vdW, rVV10;
  Quantum ESPRESSO only), each accepted and run by pw.x 7.4.1. Hybrid
  optimizations relax the atoms only (pw.x's hybrid stress does not match the
  energy); spin-polarized meta-GGA runs are written without the stress, which
  pw.x cannot compute for them, and their optimizations relax the atoms only.
  QE's own HSE screening parameter (0.106 bohr⁻¹) is used for HSE06 and libxc's
  0.11 bohr⁻¹ for HSEsol (as in CRYSTAL); both are shown. Grimme D2,
  Tkatchenko-Scheffler and many-body dispersion (MBD) are guided choices, each
  run by pw.x 7.4.1; the vdW-DF family takes no other dispersion correction; XDM
  stays available as an expert override. About fifty other pw.x settings of an
  SP or optimization can be set as expert overrides (not validated by MACE); the
  pw.x title takes one line of text. The job's completion step records Quantum
  ESPRESSO runs: it finds the run's output, classifies it (SLURM's out-of-memory
  and time-limit verdicts first, then the job log's time-limit line), stores its
  properties and final structure in materials.db with the run's code and method,
  and records hand-written inputs too; failed QE runs keep their file records
  and code version, and `mace recover` keeps their own error class.
  `mace run --track` of a QE input records the same way (no CRYSTAL properties
  on a QE run). A Quantum ESPRESSO or LAMMPS run whose results cannot be stored
  (a database or file-system error) is recorded failed (STORE_FAILED) and
  `mace run` counts it failed; a failed run keeps its flags (a LAMMPS box
  relaxation above its threshold: `box_relax_unconverged`). CRYSTAL runs are
  recorded exactly as before.
- LAMMPS is a registered code, listed by `mace codes`. MACE writes a LAMMPS data
  file and input script for a UFF or UFF4MOF single point, minimization (atoms
  only, or cell and atoms with a pressure check and a second minimization; the
  force norm `max`, `two` or `inf`) or Langevin NVT run, with the supercell, box
  and coefficients recorded. MACE's UFF typing puts a conjugated chain's double
  bonds on its shorter bonds (the order the neighbors are listed in never
  decides; an exact tie keeps a fixed order), so polyacetylene and a structure
  from an MD frame keep the Kekulé structure their geometry shows.
- `mace convert --code qe` and `mace convert --code lammps` write Quantum
  ESPRESSO and LAMMPS inputs from a CIF (or from a finished run of that code),
  asking the questions in CRYSTAL's order: a summary of every default, "keep
  these default settings?", then each section with its expert settings behind a
  gate, and one question that says what is optimized; `--batch`,
  `--options_file`, `--explain-defaults` and `--overwrite` work as for CRYSTAL
  (`--explain-defaults` names LAMMPS's default force field); `--qe-vacuum`
  applies to 2D and 1D structures without `--qe-periodicity`; a CIF given after
  `--k-grid N1 N2 N3` is read; a refused choice whose options are all
  unavailable says why once, without "must be one of" or "needs a value" lines
  (the Builder's refusals too). `mace qe pseudo list|install|cite|unpack`
  manages the bundled pseudopotential families. `mace submit` (with or without
  `--track`) takes QE and LAMMPS inputs, MACE-written or hand-written QE ones;
  CRYSTAL decks are submitted exactly as before.
- LAMMPS job scripts: `mace run <name>.lmp` and `mace submit` of a MACE-written
  LAMMPS input generate a job script with the site's modules, account and job
  sizes (`[lammps]`, `[modules] lammps`/`lammps_gpu`, `[resources.lammps]` and
  `[resources.lammps.SP|OPT|MD]`), CRYSTAL's scratch guard and copy-back
  (`--no-scratch` keeps the run in the input's folder), and a GPU variant when
  `gpus` is set (device from `[lammps] gpu_device`, default 0);
  `[lammps] gpu_type` asks SLURM for a GPU type (`--gpus=<type>:<n>`), and
  without it the script asks `--gpus=<n>`. `mace site set` and `mace site unset`
  now edit the QE and LAMMPS settings too (e.g.
  `mace site set qe.pseudo_dir …`).
- `--no-scratch` (`mace submit`, `mace run`, the GUI's Submit and Run on This
  Node as "No scratch folder", the MCP job tool) runs a LAMMPS input in its own
  folder, and CRYSTAL decks and QE inputs in the input's folder too (crys23/ or
  qe/ subfolder), with a warning; scratch stays the default. GUI Submit lists
  the folder an in-place run fills.
- Charged 3D Quantum ESPRESSO cells: `--net-charge` (CRYSTAL's flag) sets pw.x's
  `tot_charge`; an odd electron count follows CRYSTAL's rule (the spin lock
  must have the electron count's parity; without one the run stays
  spin-polarized with smearing), and the run notes that pw.x adds a compensating
  background. Charged 2D and 1D QE cells are refused with the reason.
- Calculation Setup writes Quantum ESPRESSO and LAMMPS inputs. Pick the code in
  the Code menu: the form shows the same sections and labels as
  `mace convert --code`, basic settings first and each section's expert settings
  folded, one control that says what is optimized, and for QE a table of other
  pw.x keys; every value shows its default and where it comes from. Write input,
  Run on This Node and Submit run the same `mace convert`, `mace run` and
  `mace submit` commands the pane shows. QE results appear in the bottom panel's
  Properties tab with the run's code, version, method and net charge, and the
  final structure opens from there; a QE run that stopped on a pseudopotential
  checksum shows there too. QE's automatic k-point label shows the mesh the
  input gets.
- MACE reads LAMMPS runs: the energy, the per-term energies and forces per input
  cell, the final structure (rotated back and folded to the input cell), the MD
  trajectory and thermo series, and a class for every finished run (completed, a
  minimization stop, an input error, lost atoms, a crash, a time limit; a box
  relaxation counts as converged only when the cell is), so `mace run`,
  `mace submit --track` and `mace convert --code lammps <run>` work on finished
  LAMMPS runs; a child of a finished LAMMPS run keeps the parent's supercell
  only when you set it, and asks first when the child's structure is itself a
  supercell, such as an MD frame (`--lammps-supercell-from rule|parent` answers
  under `--batch`). An MD frame or an unfolded supercell records how many copies
  of the input cell it holds.
- A scheduler setting, `[scheduler] backend` in site.toml
  (`mace site set scheduler.backend …`; default `auto`, which picks SLURM or
  PBS by the tools it finds, or MACE's local queue on a machine with neither):
  MACE's job submission, queue reads and the GUI's cancel and release now go
  through one scheduler interface, so other schedulers can be added; SLURM job
  scripts and commands are unchanged.
- MACE detects which version of each code a site runs: from a run's output
  banner (CRYSTAL 14, 17 and 23, QE, LAMMPS), from the module name, and for
  LAMMPS from `lmp -h`. `mace site check` stores what it finds, with LAMMPS's
  packages and styles, in `site_detected.json` beside your site.toml (a version
  you pin there wins), and `mace codes` shows each code's reference and
  installed version. Each code's version table (below) decides what a version
  is offered or refused and which notes it gets.
- LAMMPS results in materials.db: the force-field energy per input cell and per
  atom with its bond, angle, torsion, inversion and van der Waals parts, the
  largest force and the per-atom forces, the 3D pressure and stress (2D:
  in-plane stress per area), the supercell and UFF types, the minimization stop,
  the final and input structures, and for MD runs the mean temperature and its
  spread, the potential energy per atom, the energy drift, the 3D pressure,
  volume and density over the equilibrated frames, the frame count, the
  simulated time and the whole thermo series; the trajectory is recorded with
  its checksum and written as `<name>_traj.extxyz`. LAMMPS rows record their run
  type (`calc_subtype`), and an MD run's results are stored in one pass over its
  trajectory. They appear in the bottom panel's Properties tab.
  `md.analysis.mser_batch` and `md.analysis.mser_min_batches` both take effect,
  a minimum below 4 batches included. QE hybrid runs also store their EXX loop
  (outer iterations, each dexx, the last estimate, whether it converged), and
  every QE run its MPI processes and k-point pools.
- Automatic recovery for Quantum ESPRESSO and LAMMPS runs. A QE SCF that does
  not converge is retried once with a smaller mixing factor (mixing_beta 0.3), a
  failed diagonalization once with the cg solver, and a relax that stopped
  (maximum steps, a BFGS failure or the time limit) up to twice from its last
  geometry; a LAMMPS minimization killed by the time limit restarts once from
  its last saved frame. Input errors, changed pseudopotentials, memory stops and
  crashes are never retried, and a single point or MD run that ran out of time
  asks you to raise the walltime. The job callback, `mace recover` (plan,
  `--dry-run`, `--yes`) and `--prepare-only` use the same tables; earlier
  attempts are kept as `.prev<N>` files and recorded with the run, and every
  limit and value can be changed under `codes:` in recovery_config.yaml. With
  automatic recovery off, a failed run's note names `mace recover` only for a
  class it retries, and otherwise says the run needs a person;
  `mace recover --dry-run` names the job script `mace run` wrote
  (`.mace_local/<name>.sh`), and its lineage total counts an attempt prepared
  with `--prepare-only` and run with `mace run --track`.
- The GUI gains a Build tab in the bottom panel: for a structure made with the
  Builder, or a material saved from one, it shows every field of its build
  record, links the parent, rebuilds it and reports whether the result is the
  same, saves it to materials.db with its record, and saves it as a material
  class.
- A live 3D preview in every Builder dialog, updated as you change a value (with
  an Auto-update switch), with the formula, size and warnings beside it; Create
  gives what the preview shows.
- `mace build` makes structures from the command line with every Builder kind
  (`list`, `run KIND` with one flag per parameter, `save`, `show`, `rebuild`,
  `jobs`, `class`, `setup`), records how each was built, and matches the GUI's
  Build tab; the MCP server gains one tool per Builder kind plus `builder_list`,
  `builder_save`, `builder_rebuild` and `builder_show`.
- The Builder fetches structures from COD, the PDB (RCSB), AlphaFold DB, OQMD
  and the Materials Project (`fetch.*` kinds on every surface), recording each
  source's license and attribution with the result; the Materials Project key is
  read from `MP_API_KEY` only and never stored, `fetch.mp` asks only for
  commercially usable (`BY-C`) data, and non-commercial data needs the separate,
  acknowledged `fetch.mp_all`.
- The Builder's fetch kinds (COD, OQMD, the Materials Project, AlphaFold DB, the
  PDB and the open-database search) start with the preview's Auto-update switch
  off: press Fetch to preview, or turn the switch on (it is remembered for these
  kinds); every other kind previews by itself.
- The GUI's Properties tab shows a Thermo view for MD runs (temperature,
  potential and total energy, and pressure for 3D cells against time, with the
  equilibration cut and the stored averages) and plays the run's trajectory
  frames; `mace plotting --thermo RUN` draws the same view from materials.db, or
  writes its numbers with `--format json`. A LAMMPS dump (`.lammpstrj`) opens in
  the Timeline, which plays, pauses and steps through its frames (the stored
  frames when the file is gone).
- `mace completion` also lists Quantum ESPRESSO and LAMMPS runs in the folder,
  each classified by its own code (finished by calculation type, failed by
  error, still running); CRYSTAL outputs are reported as before.
- A local job queue for machines without a job scheduler: where no SLURM is
  found (and the machine is not a login node), `mace submit` and `mace workflow`
  run jobs on this machine, at most `[scheduler.none] cores` cores at once
  (default half of the machine's cores, never all of them;
  `mace site set scheduler.none.cores N`), each through its usual job script,
  and workflows advance when a job ends; `mace site set scheduler.backend none`
  chooses it explicitly; `mace status` lists the queue and the GUI's cancel
  works on it. GUI Submit and the workflow builder submit to the local queue
  under `[scheduler] backend = "none"`, as `mace submit` does (the preview still
  queues nothing, and its job scripts keep the account line the run keeps); the
  Submit dialog shows SLURM's account, node exclusion and `sbatch --test-only`
  check only for SLURM, the local queue's core limit under it, and a QE or
  LAMMPS input's own modules. `mace run` still runs a deck right away. SLURM job
  scripts and commands are unchanged, and SLURM is used wherever it is found.
  With PBS or the local queue, MACE reads and names only that scheduler.
- CRYSTAL: a k-point mesh setting for new decks (SHRINK), a restart from the
  parent's density matrix for follow-ups (GUESSP), an external pressure for 3D
  optimizations (EXTPRESS, in GPa, 0 = none), the dispersion form as a list
  (D3(BJ), D3(BJ) + three-body, D3(zero), D3(zero) + three-body as in Quantum
  ESPRESSO, D2), the gCP correction (GCPAUTO, for the basis sets CRYSTAL23
  parametrizes) and fixed atoms for optimizations (FRAGMENT); all opt-in: decks
  set up as before are unchanged. CRYSTAL's capability record lists the
  dispersion forms MACE writes.
- CRYSTAL's 3c methods record their dispersion: the DFT 3c methods (PBEh-3c,
  HSE-3c, B97-3c, PBEsol0-3c, HSEsol-3c) as D3(BJ) with the three-body term
  CRYSTAL adds for them (carrying such a run to a code without that term says it
  is dropped), and HF-3c and HFsol-3c as D3 with Becke-Johnson damping, as
  CRYSTAL prints it.
- Workflows run steps in Quantum ESPRESSO and LAMMPS as well as CRYSTAL: each
  step is written from the previous step's result through the cross-code handoff
  (closest-match functional, carried moments and k mesh, a recorded frame of an
  MD run, or one branch per frame with `sample:K`), a finished QE or LAMMPS step
  starts the next one, and a step that cannot follow its parent is recorded on
  the parent with the reason; in a shared database a workflow step uses only
  runs of its own code; `mace submit` and `mace run` refuse a QE input whose
  calculation MACE does not set up (bands, nscf, md, vc-md) with the reason; a
  charged CRYSTAL step, a doped one (DOPING) included, hands its net charge to a
  following QE or LAMMPS step; plans run CHARGE and POTENTIAL steps; a later OPT
  step's D3 form and gCP reach its deck; a same-code step that sets only the
  functional or only the dispersion keeps the parent's other half, as
  `mace convert --code` follows up. A FREQ run on its parent's geometry as it
  is (`--freq-geometry direct`) says so in its plots and FREQ tab and beside
  its ZPE and Gibbs Key results.
- On a PBS cluster, `mace submit --walltime` on a script MACE wrote earlier
  sets its `#PBS -l walltime` (and keeps the cores of a script written from a
  customized template), and `mace submit --array` shows each PBS member's
  request.
- PBS Pro, OpenPBS and Torque: on a PBS site `mace submit` writes #PBS job
  scripts (`[scheduler] backend = "auto"` picks PBS when qsub, qstat and qdel
  are found; `mace site set scheduler.backend pbs`; the dialect is detected or
  set with `scheduler.pbs_variant`), with a short block after the header that
  maps the scheduler's variables, so the CRYSTAL, QE and LAMMPS job bodies run
  unchanged; job arrays, workflow follow-ups, `mace monitor` and the GUI's Jobs
  panel work on PBS; the `--cancel` help, MCP's `job_cancel`, the workflow
  monitor hint and the Jobs panel's PBS confirmations (`qrls 4103[5]`) name the
  site's own scheduler commands, MCP's `job_status` lists and looks up jobs on
  every scheduler, and `mace site check` labels the PBS item PBS; SLURM job
  scripts and commands are unchanged. On PBS, `mace cluster`'s overview, nodes,
  fit, reservations, limits and job views need SLURM. A PBS job script names an
  account only when you set one (`slurm.account`);
  `scheduler.pbs_account_directive` chooses `#PBS -A`, `-P` or
  `-W group_list=`, and `scheduler.pbs_account_default` can take the name from
  an environment variable. A workflow that asks to exclude nodes or set a node
  constraint is refused on PBS when its spec is read, naming the setting; a
  Torque GPU request names the count, and the GPU type as a node property.
- materials.db stores the full band structure, DOS, final geometry, optimization
  history, transport tensors, phonon bands and DOS, normal modes, IR/Raman
  spectra and SCF history of each run, compressed and lossless to the printed
  digits; `mace plotting` draws band, DOS, phonon and spectrum plots from it
  when the files are gone, and the GUI its band and DOS plots (`[database]
  arrays` chooses the classes).
- QHA runs store the volume, bulk modulus and thermal expansion at 298.15 K
  beside the 300 K values.
- `mace database --action merge-materials` (with `--dry-run`; it also moves the
  property history and versions, a clashing version number renumbered after the
  material's last; a SPOLBP reference run goes under its reference structure),
  `--action properties --calc-id`, `--action calculations --tree` and
  `--action compare --calcs`.
- The DOS carrier temperature is adjustable (default 298.15 K): another
  temperature adds `*_custom` carrier values at it beside the 298.15 K and 300 K
  ones. Set it with `mace analyze --dos-temperature`, `MACE_DOS_TEMPERATURE_K`
  or `[properties] dos_temperature_k`, in that order of precedence (else
  298.15 K); GUI Settings sets the DOS carrier temperature
  (`[properties] dos_temperature_k`). A bad `[properties] dos_temperature_k` is
  refused instead of falling back to 298.15 K.
- SCFDIR can be switched off (NODIRECT; options, plan, CLI and GUI); Setup grays
  Direct SCF's No for a spin-orbit run, with the manual's reason, and its
  default reads CRYSTAL default.
- An explicit TOLDEE or MAXCYCLE below a module's floor is written as given,
  with a warning.
- The bundled CRYSTAL basis libraries carry license records with their sources
  and citations (no terms stated by any source; the article licenses quoted),
  and two untraced legacy records are removed.
- Calculation Setup sets up a follow-up from a finished Quantum ESPRESSO or
  LAMMPS run: right-click its output (or input) and choose Set Up Calculation;
  the parent's values are the defaults, marked "from the parent", as
  `mace convert --code … <run>` writes them. A LAMMPS `job.log` opens as a
  LAMMPS run and its chip names it, and a run written while the GUI is open is
  ready for Set Up Calculation without a reload.
- A LAMMPS MD follow-up (mace convert --code lammps <finished MD run>) draws its
  own random seed; give --md-seed to repeat a seed.
- A follow-up's .mace.json run record holds run.parent (the parent run's path,
  sha256 and calc id) and sets run.geometry_source_calc_id when the queue knows
  the parent.
- LAMMPS's box gap setting is labeled "Vacuum" (flag --lammps-box-margin).
- LAMMPS optimizations ask the force tolerance as a Convergence list: a tier
  (0-3) or 4 (Custom…) and then the force and energy tolerances; --min-force-tol
  and --min-energy-tol set them directly.
- QE runs default to at most 300 SCF cycles (electron_maxstep), and a Tight QE
  optimization uses a force tolerance of 3e-4 Ry/bohr (forc_conv_thr); at the
  Loose SCF tier a QE optimization converges the SCF to 1e-5 Ry (conv_thr).
- materials.db: the derived-property registry lists `thermo` (LAMMPS MD runs).
- MCP: `setup_code_options`, `setup_code_preview` and `setup_code_write` set up
  Quantum ESPRESSO and LAMMPS inputs with the same options, defaults and
  refusals as `mace convert --code` and GUI Setup, each value in its option's
  display unit as Setup shows it; `outputs_scan`, `output_summary` and
  `output_properties` read every code's outputs; `properties_thermo` returns an
  MD run's thermo view.
- The Properties tab's frame player and Animate play Quantum ESPRESSO
  optimizations (every step of a .pwo, from the input geometry, with its energy
  and cell) and LAMMPS dumps (optimizations and MD, with element names and
  energies from the log), as they play CRYSTAL optimizations; the player keeps a
  molecule in view, and its Play button fits a 1280 × 800 window.
- The Explorer creates folders, renames, moves (drag a selection onto a folder,
  or Move to…) and moves files to a MACE Trash with Undo; the Trash (File ›
  Trash…) restores or empties items, and its folder and retention (default: kept
  7 days, emptied at the next `mace gui` start) are settings (Settings › Files
  and data, or `[gui] trash_dir` and `trash_retention` in site.toml). Files a
  queued or running job uses are refused with the job named, and the Undo note
  about running jobs appears only when the moved items hold job files; long
  names keep their details visible.
- `mace convert --code lammps --min-tier` picks a LAMMPS optimization
  convergence tier by name.
- Build › Surfaces › Twisted Bilayer (Moiré): a twisted bilayer of one 2D layer
  or two, at a commensurate angle MACE lists with its atom count (and the strain
  for two layers), kept in MACE's 2D frame; a layer given in a rectangular cell
  is reduced to its primitive cell, and a nearly hexagonal bottom layer is built
  without a seam.
- Build › Packing: a box of molecules, guests in the pores of a framework and a
  solvated slab, placed by Packmol (when installed) with counts from a number or
  a density; the builds are seeded and replayable. Packing's refusals name what
  can change the result and where to make a rectangular supercell; Packmol's
  work files go in the build's own folder.
- Builder enumeration jobs: a deterministic, resumable job folder (`job.json`,
  `candidates/`, `index.jsonl`) with a cap of 10,000 candidates by default, a
  time and disk estimate shown before every run and a confirmation for large
  runs (thresholds adjustable through `MACE_BUILDER_LARGE_COUNT`,
  `MACE_BUILDER_LARGE_GB`, `MACE_BUILDER_LARGE_MINUTES`); `mace build class
  apply` and `mace build run --resume` now work.
- `requirements-optional.txt` lists the Builder's optional packages (RDKit,
  pymatgen, bsym, icet, PyXtal, Packmol, PDBFixer with OpenMM, PeptideBuilder
  with Biopython, PDB2PQR, PROPKA), each with its license in a comment; all are
  commercial-safe, none is needed for `mace` to start, and a missing one grays
  out only its Builder kinds (a broken one is refused like a missing one). icet
  installs from source and needs a C++ compiler.
- `mace workflow --spec` takes the mixed-code answers on the command line:
  `--step-code STEP=CODE`, `--frame`, `--freq-geometry`, `--md-supercell`,
  `--handoff-dispersion-drop` and `--lammps-supercell-from` fill the spec's
  per-step keys where a step has none (a step's own value wins).
- A workflow that samples K frames of an MD run (`sample:K`) runs its later
  CRYSTAL steps once per frame too, each in its own branch; a TRANSPORT step
  there runs after the DOSS it waits for, and a TAU step there is refused when
  the plan is checked.
- The workflow builder can give each step a code (Quantum ESPRESSO, LAMMPS or
  CRYSTAL); its spec is version 2 only when a step is not CRYSTAL, and a cloned
  workflow keeps each step's code and settings.
- `mace workflow --status` and the GUI's workflow view count each step by its
  own runs (a Quantum ESPRESSO OPT2 is its own step, not a second OPT attempt)
  and show each step's code, where its geometry came from ("geometry from LAMMPS
  NVT, frame 100"), one entry per sampled frame, and a step that could not
  follow its parent with the reason; the Properties tab's run strip shows the
  same hand-off record, and a sampled step's frames have their file buttons.
- `mace convert --code qe|lammps --save-options` saves the answers; a folder's
  `mace-folder.toml` `[setup] qe_options`/`lammps_options` is used as the
  options file, and `[setup] qe_functional`/`lammps_force_field` (Settings ›
  Calculation defaults) set the default method of a new QE or LAMMPS input.
- The QE and LAMMPS Setup panes have CRYSTAL's Options file (JSON) section:
  view, load and save the same file `mace convert --code` reads.
- QE's pseudopotential family list offers a family installed from a tarball
  (CLI, GUI and MCP).
- `mace convert --code qe|lammps --cif-dir DIR [--output-dir DIR]` sets up a
  folder of CIFs (answers asked once, or from the options file with `--batch`),
  and `--preview` shows the input without writing anything; the inputs go to the
  CIF folder or `--output-dir`, as CRYSTAL's decks do (one CIF still writes in
  the current folder unless `--output-dir` is given), and a folder run's options
  file is saved in the current folder. Batch Setup (Batch Prepare + Submit…)
  works for Quantum ESPRESSO and LAMMPS and takes the Settings method as the
  code pane does.
- The Database document is an explorer: Materials and Calculations views with
  filters (the CLI's `--filter` grammar), a Material page (Key results with
  their source runs, the calculations as a lineage tree, a timeline or a table),
  a Calculation page (every stored property in the Properties tab's table, plots
  drawn from the database, settings, provenance, files) and Compare (values,
  plots, structures; energies only within one method); `mace database --action
  calculations --summary` prints the Key results. Key results come from a
  material's highest-level method; a LAMMPS or Quantum ESPRESSO run's cell is
  labeled as the cell it ran; a run's node and CPU model are shown; the property
  filter takes `gap`; the columns `codes`, `band_gap` and `finished_at` can be
  set; Compare shows each run's method, an academic model with its tag; at
  1280 px the Materials table shows five columns and a "+N columns" mark, and
  it writes organic formulas carbon first (C3H4O3).
- `mace examples hydrate` builds the example suite's materials.db with MACE's
  own build (relative paths, rebuilt when MACE or the suite changes;
  `--rebuild-db`); Help › Open Example Database opens it.
- A Quantum ESPRESSO run stored in materials.db without its MACE record keeps
  its method.
- Quantum ESPRESSO sets up molecules (0D): `mace convert --code qe`, GUI Setup
  and MCP write a Martyna-Tuckerman box (`assume_isolated =
  'martyna-tuckerman'`; vacuum 20 Å, adjustable), and Makov-Payne in a cubic box
  on request; QE is no longer marked "periodic". Validated on real pw.x with
  PBE and with the default HSE06-D3 input (the example suite's ethylene
  carbonate, SP and OPT).
- QE's ESM option for 2D slabs is written as pw.x needs it: the slab centered at
  z = 0 and `esm_bc='bc1'` unless you set it.
- Quantum ESPRESSO runs charged molecules (0D): under Martyna-Tuckerman by
  default, with no compensating background, or under Makov-Payne in a cubic box;
  charged 2D and 1D cells stay refused, with the reason.
- A charged simple-cubic 3D cell can be run with pw.x's Makov-Payne option
  (`--qe-assume-isolated makov-payne`); MACE stores the uncorrected total and
  keeps pw.x's Makov-Payne terms as notes, since they assume no dielectric
  screening.
- QE moment flags take CIF site labels: `mace convert --code qe
  --qe-starting-magnetization Ni1=0.6 --qe-starting-magnetization Ni2=-0.6` (or
  `Ni1=0.6,Ni2=-0.6`; and the same rows in GUI Setup and MCP) sets an
  antiferromagnet; MACE writes one species per distinct moment.
- Magnetic CIF files (`.mcif`, collinear) are read on the QE and LAMMPS routes
  and in the GUI viewer; their moments become QE's starting magnetization;
  `--cif-dir` and Batch Setup read them for every code.
- `mace convert` sets CRYSTAL's starting spins (ATOMSPIN) from CIF site labels
  (`--atomspin Ni1=1 --atomspin Ni2=-1`, the same Starting spins row in
  Calculation Setup and in MCP `setup_d12_*`) or from a magnetic CIF (`.mcif`,
  by default; `--atomspin none` turns it off), and writes the deck in the
  symmetry the spins allow; MACE's hand-off from another code uses the same
  path. One refused file no longer ends a folder conversion. In an opt2d12
  config, `"atomspin"` takes only `"none"`; any other value is refused.
- `mace convert` (CRYSTAL MOLECULE and POLYMER decks, Quantum ESPRESSO, LAMMPS)
  writes a molecule, chain or layer stack that the cell boundary cuts whole,
  together with what touches it across the boundary; atoms that touch nothing
  there stay where the file puts them. Each case prints one line. `--rejoin
  touching|nearest|off` and `--rejoin-margin` (or `MACE_REJOIN`,
  `MACE_REJOIN_MARGIN`) change it; `off` keeps the file's positions.
- Quantum ESPRESSO and LAMMPS setup prints the run record's notes after the
  "Wrote" lines (MCP returns them), refuses a spin lock together with starting
  moments, and records a 2D or 0D cell's isolated-system treatment.
- `mace submit --exclude-amd20` applies to Quantum ESPRESSO and LAMMPS jobs when
  site.toml sets `[crystal] node_features`; a job SLURM stopped for memory is
  recorded as MEMORY; every run records its node and CPU model. A QE or LAMMPS
  run that ended without a verdict is looked up in the scheduler's accounting
  for `[queue] accounting_max_age_days` (default 3), then recorded as not in
  accounting.
- A short volume view keeps the atoms of a range seen along an axis inside it;
  `mace gui connect`'s nested hop tries another port when its port on the
  gateway is taken.
- `[paths] scratch_fallback` in site.toml (or `MACE_SCRATCH_FALLBACK`) sets the
  directory a job script tries after `$SCRATCH` and `[paths] scratch` (default
  `/mnt/scratch/$USER`, unchanged; `""` turns it off); `mace run`, `mace site
  check` and the OPT restart read the same value; with it set, the job script's
  comment list names the directories its scratch guard tries, in order.
- Builder: frameworks from RCSR topologies and building blocks with PORMAKE
  (Build › Frameworks; `mace build run
  framework.build|framework.enumerate|framework.swap_slot`), run in its own
  environment that `mace build setup pormake` creates; every result cites
  PORMAKE (MIT License) and, as a courtesy, ToBaCCo, CoRE MOF 2019 and RCSR, and
  says that MACE asserts no license on the generated structure (a record stored
  earlier keeps the lines it was stored with); the PORMAKE build gives the same
  structure on every CPU.
- Builder: Enumerate functional groups (Build › Enumerate; `mace build run
  enumerate.groups`): every symmetry-distinct placement of a set of groups on
  chosen sites of a molecule, chain, slab or crystal, written as a resumable job
  with a count and time estimate first; it can be canceled, and
  `--groups-symprec` sets its symmetry tolerance.
- Builder: Repair Protein (PDBFixer), Protonate (PDB2PQR and PROPKA) and Trim to
  a Cluster Model (Build › Biomolecules; `mace build run
  bio.repair|bio.protonate|bio.trim`), keeping chain and residue names from the
  PDB file or the fetched structure, also for a PDB file opened in the GUI.
- Builder screening: remove duplicates (spglib, or pymatgen's StructureMatcher),
  pre-screen with one machine-learned potential per run (on the configured GPU
  device) and rank within that model (Build › Screen; `mace build run
  screen.*`); survivors are saved as runs in materials.db (code: MACE MLIP
  engine) with their model, tier and training reference, listed in the Database
  explorer's Calculations view; counts, the status report, the next workflow
  step, reference energies, automatic submission, the batch view and the cluster
  history leave them out, and `mace database --action stats`, `mace status`, the
  status report and the explorer name the MLIP pre-screens they leave out.
  Survivors are saved from the CLI, the GUI and MCP (Save survivors, on by
  default); repeating a pre-screen adds no second row; academic-only models are
  listed only when asked (`--academic`), and their results carry "(academic
  license)".
- Replace Fragment…, Attach Group… and Remove and Cap… show the new atoms and
  the cut bonds on the structure behind the dialog and can change the open
  structure in place
  (Result: This structure, the default, or New tab), undone in one step; the
  Build menu's Frameworks, Enumerate, Biomolecules and Screen submenus have
  icons.
- Site settings for the account line and the group-nodes exclusion:
  `[slurm] account = ""` writes no `#SBATCH -A` line (`mace site set
  slurm.account ""`, Settings › Advanced › No account line, or `none` as the
  Account answer of `mace submit -i` and the workflow planner);
  `[slurm] exclude_group` is the node list `--exclude-mendoza` and the menus'
  group choice exclude (built in: the five nodes 1.1.6 excluded; `[]` hides the
  choice) and `exclude_group_partition` the partition it is checked against;
  `[slurm] general_accounts`, `detect_account` (`MACE_ACCOUNT_DETECT`),
  `[scheduler] pbs_account_directive` and `pbs_account_default` are read,
  checked, shown by `mace site` and edited with `mace site set`.
- `mace next <run>` sets up the next calculation from a finished run of any
  code: it lists what each code can run next (grayed with the reason where it
  cannot), defaults to the parent's code and values, hands CRYSTAL runs to `mace
  opt2d12`/`mace opt2d3`, and writes another code's input through the cross-code
  handoff; `mace convert --code`, GUI Setup and the MCP setup tools take another
  code's finished run the same way and list what can follow it. After a Quantum
  ESPRESSO or LAMMPS run, `mace next --code crystal` and a workflow's CRYSTAL
  step take the converter's symmetry options and CRYSTAL's settings or a
  settings file (`--config-file`, `--options-file`), as after a CRYSTAL run;
  GUI Setup and MCP `setup_d12_preview`/`setup_d12_write` write the same deck.
- The workflow builder (New Workflow…) sets each step's code (CRYSTAL, Quantum
  ESPRESSO, LAMMPS), draws each step's settings in that code's own form and
  colors each link by whether the result can follow, with the reason and the
  fix; Open Workflow Spec… loads a saved spec into the builder to check, change
  and submit.
- materials.db also stores each run's cube files and trajectories (LAMMPS MD
  frames, Quantum ESPRESSO relaxation steps) and the final geometry,
  optimization and SCF history of Quantum ESPRESSO and LAMMPS runs; the Volume
  document, the Frames view, `mace plotting --cube`, `mace slice` and `mace
  animate` draw them when the files are gone (`[database] arrays` chooses the
  classes).
- The example suite (`mace examples`) has Quantum ESPRESSO and LAMMPS sections
  beside the CRYSTAL archetypes, each a real run (and NiO with its moments from
  a magnetic CIF; its QE cell stays at PBE and says why, the HSE06 run is
  planned for the MACE 1.2.0 full release), and the example database includes
  them; a variant cell sits in `<type>-<variant>/` (`OPT-atoms-only/`), so the
  GUI lists it; `examples/workflows/` holds a LAMMPS → Quantum ESPRESSO →
  CRYSTAL workflow spec.
- MACE's support for older code versions comes from each code's version table
  (recorded feature checks and hand-written rows): `mace codes`,
  `mace convert --code`, `mace next`, workflow plans, the GUI's code setup and
  the MCP tools refuse or annotate a feature by the installed CRYSTAL, Quantum
  ESPRESSO or LAMMPS version. `docs/versions.md` lists what was checked on
  CRYSTAL17 and on older Quantum ESPRESSO builds; QE's rows for 7.3.1, 7.3 and
  7.2 are generated from feature checks recorded against 7.4.1.
- `mace opt2d3` and the GUI's Calculation Setup offer bonding populations
  (COOP/COHP, type 8), stored in the database with their integrals to the Fermi
  level, drawn in the GUI and by `mace plotting --coop`, and available as a
  workflow step; the charge density can be written as the difference from the
  superposition of atomic densities (PATO).
- `mace opt2d3` and the GUI's Calculation Setup offer X-ray structure factors
  (XFAC, type 9), with the pattern in `mace analyze pxrd` and the GUI's PXRD
  tab, and spontaneous polarization by the Berry phase (SPOLBP, type 10) from a
  structure and a reference structure; POTENTIAL offers a 2D potential map
  (POTM), and 2D maps are stored in the database and drawn by `mace plotting
  --map`.
- Builder: Build › Frameworks › Identify Topology (RCSR, or CrystalNets.jl when
  Julia and the package are installed) draws the net over the structure, with 2D
  sketches of the building units; EPINET nets are an opt-in for non-commercial
  work after a dated acknowledgment (`mace build setup epinet`), fetched from
  their record, never shipped, and every result is tagged "(non-commercial)".
- Builder: Peptide from a Sequence (PeptideBuilder) and DNA or RNA Helix (MACE's
  fiber models, or 3DNA's `fiber` when installed) under Build › Biomolecules,
  with chain, residue and atom names; Secondary Structure… reports helices and
  strands. 3DNA v2.4.9 or later (BSD-3-Clause) runs as is; v2.4.8 (CC-BY-NC-4.0)
  or a 3DNA whose version cannot be read runs only after the dated academic
  acknowledgment (`mace build setup 3dna-nc`), its results tagged.
- Biomolecules in the viewer: color by chain or residue, a sequence strip that
  selects residues, Hide water and Hide ions, and protein cartoons (ribbons,
  strand arrows, coil tubes) colored by chain, residue type, secondary
  structure, position or B-factor; proteins over 5,000 atoms open view-only.
- Builder: enumerating kinds open an Enumerate panel that shows the number of
  candidates and the time and disk they take before anything runs, writes them
  to a job folder you choose (with Cancel and Resume) and a gallery to save the
  ones you pick; a pool build keeps its work files in a Work folder you choose.
- Builder: Build › Generate makes random symmetric crystals, layers, rods,
  clusters and molecular crystals with PyXtal, and crystals with MatterGen in
  its own environment (`mace build setup mattergen`) on the configured GPU.
- Builder: Build › Screen opens one Screen panel with the ranking table (model,
  tier and training reference beside every energy) and Send to Workflow, which
  writes the top candidates and a workflow spec with MACE's defaults (`mace
  build run funnel.to_workflow`) and opens New Workflow on that spec, keeping
  the first step's dimensionality.
- Builder: Build › Surfaces › Interface (Lattice Matched) and Adsorbate on a
  Surface (pymatgen, when installed): a second 2D layer matched within area and
  strain limits, and a molecule on an ontop, bridge or hollow site, both in
  MACE's 2D frame.
- Builder: Build › Polymers makes periodic chains, capped oligomers and
  copolymers from monomer SMILES with [*:1]/[*:2] attachment points, with
  tacticity.
- Builder: Build › Molecule › Sketch Molecule… draws a molecule and gives it in
  3D; the drawing tool, Ketcher (Apache-2.0), is downloaded once on request
  (`mace build setup ketcher`), and without it the dialog takes a pasted Molfile
  or SMILES.
- Builder: Strain/Deform Cell… (uniaxial, biaxial or hydrostatic strain, or a
  strain matrix), Molecule into a Pore… and Stack Structures: Two Layers….
- Builder: Enumerate Substitutions (bsym), Enumerate Orderings (enumlib, with
  your own `enum.x` and `makestr.x`) and Special Quasirandom Structures (icet)
  under Build › Enumerate, each a resumable job with a count estimate first.
- Builder: multi-element nanostructures: Nanoparticle from Crystal…, Nanotube
  from Sheet… (any 2D sheet rolled by (n, m)), Set Composition… (random alloy,
  core-shell, Janus or ordered layers, with a shell table and live preview) and
  Enumerate Ordered Arrangements….
- Reduce Symmetry also lists subgroups that need another cell, origin or axes,
  and moves the structure into the subgroup's standard cell (`mace build run
  crystal.reduce --reduce-group 139`; `--reduce-subgroups cell` gives the
  earlier list).
- Documentation: `docs/QE.md` and `docs/LAMMPS.md` (what MACE runs in each code,
  installing, the commands, what is stored, licenses and citations),
  `docs/developer/code_integration.md` (adding a code), `docs/workflows.md`
  (workflows whose steps run in different codes), `docs/schedulers.md` (SLURM,
  PBS Pro, OpenPBS, Torque and the local queue) and `docs/builder.md` (every
  Builder kind, what it needs and its license; `docs/citations.md` says what to
  cite).

- `mace opt2d12 --atomspin ATOM=SPIN` (and Setup's Starting spins row for a
  follow-up, the MCP setup tools, a configuration file's `atomspin` map) changes
  a follow-up's starting spins by atom number or element, or drops them with
  `none`. A step that restarts from its parent's density matrix (GUESSP) hands
  its starting spins on to its own follow-up.
- One setting joins a molecule or chain split across the cell edge on every
  route: `rejoin` (`touching`, `nearest` or `off`) and `rejoin_margin` (Å), as
  `mace convert --rejoin` and `--rejoin-margin`, an options file, `MACE_REJOIN`,
  a folder file's `[setup]` keys, Settings › Calculation defaults, a workflow's
  first CIF step and the MCP setup tools. The note that a non-periodic axis has
  no gap wider than a bond names its CIF. CRYSTAL Setup reads `rejoin` from the
  folder file beside the CIF, as QE Setup does.
- `--explain-defaults` says what the written input holds, and Quantum ESPRESSO
  pseudopotentials unpack under `$XDG_DATA_HOME/mace/pseudo` when it is set.
- A chain, a crystal, a framework or a generated candidate whose atoms come
  closer than its limit (a setting: Overlap limit, Contact limit) is refused; a
  PyXtal candidate is drawn again.
- ICOOP and ICOHP to the Fermi level are CRYSTAL's band sums; the GUI draws
  −COHP too, on a signed axis; a slab's or chain's powder pattern is refused;
  each 2D-map extreme names its nearest atom; an XFAC deck of the atomic
  superposition (PATO) is written as `<name>_xfac_pato.d3`, beside the SCF
  density's `<name>_xfac.d3`.
- A workflow's FREQ or QHA step takes `freq_rod_group`, and a molecule written
  in its point group no longer warns about the CIF's space group.
- A material's headline method follows the method with the higher rung, then the
  more finished runs, then the newest optimization; exported, filtered and
  compared values of every stored key of a Key result (`band_gap`,
  `direct_band_gap`, `fermi_energy_au`, ...) are the cells the Database view
  shows.
- Setup's Run and Submit write a Quantum ESPRESSO or LAMMPS input first, as for
  CRYSTAL; Preview opens the input as a document; the LAMMPS data file is listed
  beside its input; GUI Submit and Run on This Node show a hand-edited input's
  line in a Notes row, as `mace run` prints it.
- A CIF the Builder wrote saves with its record whatever its cell's orientation;
  `mace build save` agrees with `mace build rebuild` on a machine that does not
  rebuild a record bit for bit; the GUI rebuilds and saves an example recipe
  from the folder that holds its inputs, and shows a report's and a job
  candidate's record. A hand-edited structure saves as unedited only when it
  equals its rebuild; a stored kind's job candidate can be saved; `job.json`
  holds what the recipe reproduces and `job.run.json` the run's clock; MCP
  `builder_rebuild` takes `root`, as `mace build rebuild --root`.
- The interactive planner plans a custom sequence that starts with another
  code's step (MD from the CIFs), and stops with one sentence when an Expert
  step's setup writes nothing. An Expert CRYSTAL step with no CRYSTAL deck
  before it (after another code's step) starts from the deck of the plan's CIF
  at the method the plan converts its CIFs with (CRYSTAL's default when the
  plan names none), not a minimal template.
- The magnetic-order core (`mace.magnetic`): starting moments by element, the
  symmetry-distinct collinear orderings of a cell or of cells up to 4× the
  primitive cell, their symmetry and descriptions; the magnetic CIF writer and
  the oxidation-number reader (`mace.utils.mcif`); one declaration of the
  Magnetic order options and their texts; magnetic studies (one folder per
  ordering, one material) and the files that tie a run to its ordering. No
  command, GUI pane or MCP tool uses it yet.
- `mace convert --layer-group N` and `--rod-group N` name a slab's or chain's
  group, as `mace next` does.
- `mace convert --explain-defaults` prints CRYSTAL's default settings and exits,
  as it does for Quantum ESPRESSO and LAMMPS.
- The CPHF polarizability of a slab, chain or molecule (and of its FREQ run with
  INTCPHF) is stored: its six components and its trace / 3 in Bohr³, a component
  CRYSTAL leaves out as equal by symmetry filled from the one it equals.
- A slab's or chain's QHA area or length, isothermal modulus and areal or linear
  expansion at 298.15 K are stored, in the units CRYSTAL prints.
- A potential map whose maximum lies on a nucleus says so beside the value, with
  the atom and the distance.
- A phonon plot has Frequency from and to in the unit shown; the Brillouin zone
  sketch keeps each label beside its point.
- Export ▾ › In another style writes one PNG or SVG of the plot in any other
  Plot style of its family (Publication, Presentation, Print grayscale,
  Colorblind safe, Default; VESTA-like for maps) without changing the plot
  shown.
- Settings › Files and data › Scratch folder and Fallback scratch folder show
  and change the site's [paths] scratch and scratch_fallback (as `mace site set`
  does); site/settings answers both with where each comes from.
- An MD run's LAMMPS input says it is the input cell and how many cells and
  atoms the run's box holds; Open the Run's Box opens the run's trajectory at
  its first frame.
- `mace convert --dimensionality 0|1|2|3` names the periodic dimensions, as
  `--code qe` and `--code lammps` take it.
- `mace site check --code CODE` limits the check to the named codes (once per
  code).
- A crystal's SP, FREQ, CPHF, ELASTIC, EOS and QHA runs store their density and
  conventional cell, as an OPT did.
- The Raman intensities of a crystal's or slab's FREQ run are stored (its
  POLYCRYSTALLINE ISOTROPIC INTENSITIES table), as a molecule's and a polymer's
  were.
- A gap read from a properties run's own k mesh (NEWK) is stored with a note
  naming that mesh.
- `mace queue status --json` gives `other_databases`, the paths of databases
  another MACE install registered; `mace queue status` and `mace queue drain`
  say how many jobs those hold and where.
- A QHA output's modes document has a Quasi-harmonic Results button that opens
  its quasi-harmonic results.
- A run's multi-frame extended XYZ (its `_traj.extxyz`) opens in the Timeline
  with its frames, times and energies; a Quantum ESPRESSO relaxation output says
  which of its frames it shows.
- The MCP instructions name the Quantum ESPRESSO and LAMMPS setup tools, the
  Builder, analyses and quick calculations; every argument of MACE's own MCP
  tools is described (lengths in Å, files as "Path of …"); CRYSTAL runs carry
  `code`, `outcome`, `calc_kind` and `error_class` in `outputs_scan` and
  `output_summary` like every code's; `setup_code_options` marks a later
  release's choice `later` and names codes in full.
- The Explorer lists a workflow's own database under the workflow's name,
  "<name> (workflow database)"; it opens in the Database view and is read-only
  in the GUI.
- A symmetry-aware Delete or Add Atom that changes more atoms than picked says
  how many, with Undo ("Deleted Mg1 and its 3 symmetry copies", "Added 192 O
  atoms (one orbit)").
- Spin-polarized CRYSTAL and Quantum ESPRESSO runs store their magnetic moments
  (total, absolute, per site, largest) and the state they reached; runs of a
  magnetic study also store the order set, the ordering, whether it was kept,
  the symmetry without moments and the energy against the study's ferromagnetic
  run per formula unit, and, for a run that did not keep its order or converged
  under its spin lock, a note that says so and what to do.
- `mace next --code crystal` after a Quantum ESPRESSO or LAMMPS run shows the
  settings the CRYSTAL deck will be written with (the parent's mapped method,
  CRYSTAL's defaults, the carried dimensionality) and asks `mace convert`'s
  questions for that calculation type, except the dimensionality, the
  calculation type and the symmetry handling the parent's structure fixes; Enter
  writes the deck as before; `--batch` prints the settings before writing.
- `mace codes CODE` shows what this build of a code runs, feature by feature:
  each row of its version table under Calculation types, Methods or Keywords,
  with its status on the installed version (validated, checked, untested, "needs
  CRYSTAL 23", or "not in this build") and a note; `--json` gives the same rows.
- `mace codes` prints a "Features:" line per code with the counts, and its JSON
  a `features` object; `mace codes --features` prints every code's table in one
  output.
- A magnetic CIF's moments reach the editor; the Atoms table shows them in a
  read-only column, Moment (μB).
- The Atoms table's Label column shows a CIF's own site labels (Mg1, O2), kept
  through edits; a file without labels shows the element and its number as
  before.
- `mace convert --code qe` asks Magnetic order for a structure with an element
  that can carry a magnetic moment (for a folder once, as the rule for every
  file, with a summary before anything is written), takes the same choices as
  `--magnetic-*` flags, and writes one input per chosen ordering in a folder of
  its own (the ordering in the name's last part, the material unchanged), with a
  study file that keeps the orderings of one structure together; a follow-up of
  such a run stays a run of its ordering. LAMMPS shows Magnetic order grayed.
<!-- with MAG-c it may name mace convert's own flags again -->
- `mace opt2d3 --name FILE=NAME` and `--dry-run`; `mace opt2cif --name
  FILE=NAME` and `--overwrite`.
- A LAMMPS dump without its run record plays in the Timeline when its atoms
  carry an element column ("No run record: energies and times are not shown");
  `mace animate` reads such a dump too.
- MCP: `magnetic_orderings` lists a structure's magnetic orderings as `mace
  convert --magnetic-list` does; `setup_d12_preview` and `setup_d12_write` take
  `magnetic` and write one deck per ordering.
- The Material page shows where a material came from: its input file and every
  input joined to it, a file in this folder opened from the page.
- Batch Setup lists magnetic CIFs (.mcif) for CRYSTAL as for the other codes.
- Batch Setup takes one Magnetic order rule for all files: the Preview shows
  what each structure gets (Magnetic, Writes, Symmetry left) and the inputs it
  writes, and the studies land in the batch folder.
- The workflow builder takes a Magnetic order rule on a CIF start's first step
  and writes it into the spec; with several orderings it says how many jobs run.
- A workflow file can run several magnetic orderings of a structure side by
  side: `inputs.magnetic` takes the rule or the studies MACE wrote, and the
  check prints each structure's orderings and the job count.
- The workflow planner's Magnetic order question plans every ordering of its
  answer through the workflow, as a workflow file does, and says the job count
  before the closing question.
- A workflow with several magnetic orderings of a structure and the rule
  "lowest" goes on with the lowest after its first step (`mace workflow
  --choose` decides by hand; `--resume` records a screening job the scheduler
  killed).
- A long LAMMPS dump's frames are read on demand, one frame or a range; a dump
  that grew is indexed from its last frame on; the run's energies are parsed
  once.
- The comparison of two trajectory frames (`properties/frames/compare`), by atom
  id, unwrapped where the dump says so.
- A dump with no id column opens (its frames are shown; no comparison).
- Four Settings keys for a trajectory's playback.
- A trajectory's Play has a Speed (×¼ to ×1024) in the Inspector's Playback
  section, and says what it draws.
- Go to a frame or a timestep in a trajectory's Steps group, and Go to Step… in
  the palette.
- A long LAMMPS dump's Timeline reaches every frame of its file; Last finds
  frames a running job wrote since the open.
- Magnetic order in Calculation Setup for CRYSTAL and Quantum ESPRESSO: Not set,
  Nonmagnetic, Ferromagnetic, Antiferromagnetic, Ferrimagnetic or Custom. MACE
  lists the symmetry-distinct up/down orderings of the cell, or of cells up to
  2× or 4× the primitive cell, shows each on the 3D view with the symmetry it
  leaves, and writes one input per ordering you tick, each in its own folder.
- Under Custom, Setup's Starting moments take one row per element or, with Per
  site…, one per set of symmetry-equivalent atoms; Set atoms separately… says
  when the structure's symmetry makes them equivalent and offers to reduce the
  symmetry or set them separately, and the input is written in the highest
  symmetry that keeps the moments. Flip selected turns the selected atoms'
  starting moments over.
- The 3D view draws spin arrows: the starting pattern while a magnetic order is
  set, the spins of a magnetic CIF or a spin-polarized input, and the computed
  moments of a finished run, with the atoms that changed marked.
- The Database's Material page shows the magnetic orderings of a material:
  energy per formula unit against the lowest and against the ferromagnetic run,
  the state each run reached and whether it kept the order set; Continue With…
  copies the orderings to go on with and opens Batch Setup or the workflow
  builder on them (`mace database --action orderings`; `--select lowest
  --copy-to DIR` collects the lowest ordering of each material for the next
  workflow, `--code` names the code of a material run in two).
- Runs of one magnetic study are recorded as calculations of one material,
  whatever their cells and space groups.
- `mace workflow --status`, the Workflows view and the Material page's Magnetic
  orderings card show which ordering a workflow chose after its first step, its
  warnings, or what the choice waits for and the command that releases it.
- Calculation Setup opens on a Quantum ESPRESSO input, or a LAMMPS input MACE
  wrote, without its run: a new calculation of its structure, the values it
  gives shown from the input and the Note lines of `mace convert`; Write Input
  writes an unchanged input MACE wrote again byte for byte. File > Save
  Structure as Magnetic CIF… (and a button in Setup) saves a document's
  structure and starting spins as a magnetic CIF and opens Setup on it.

### Changed

- Batch Setup: the settings step and the per-file Override dialog are the
  Calculation Setup form; Submit says what it submitted and opens the Jobs view
  on request.
- The workflow builder draws each step's settings with the Calculation Setup
  form; the code menus name each code by its product name.
- A plain `mace run` in a workflow's folder runs unrecorded and says so in one
  line.
- The Workflows view lists under each workflow's state the steps that need you
  (Failed, Not submitted, Held), says a failed step's cause in words, opens the
  workflow's own database (Open Database) and a failed step's Calculation page
  (Open Calculation), and its Cancel dialog names the command it runs under
  Details.
- `mace workflow --status` prints a hand-off's answers in words, one line each
  ("MD supercell: used"), "Flagged: not a stationary point", and a blocked
  frame's reason as "SP (step 2), frame 100 failed".
- `mace convert --code qe` names an ordering's input with its folder (`Wrote
  NiO/FM/..._FM.pwi`); its `--help` says it reads a Quantum ESPRESSO input too.
- The Build menu lists the Builder's kinds under one Builder submenu.
- Calculation › Set Up LAMMPS Input… opens Calculation Setup with LAMMPS (it was
  under File › Export Structure).
- The command search shows the files mode as a Files chip and names the = mode
  fractional ↔ Cartesian.
- Setup's tooltip says what it does.
- Batch Setup's first step names the batch's code ("Code: <product>").
- Calculation Setup (CRYSTAL): the Save step has no Write decks now box: Write
  Input writes the settings file and the deck, Save Settings JSON… the settings
  file only.
- Calculation Setup: CRYSTAL's rows are drawn by the same form as the Quantum
  ESPRESSO and LAMMPS panes; what is posted and the decks are unchanged.
- `mace workflow --spec` shows the names first when a workflow file lists two
  structure files of one name, and runs both, each under the name with its
  folder added; a `{"file": ..., "name": ...}` entry names a file yourself.
- `mace workflow --execute` and `--quick-start` read a listed `NiO.CIF`, name
  each structure that did not start in one closing line and end with exit status
  1.
- Export Image's "Include the axis triad" starts checked for PNG and unchecked
  for SVG, as in 1.1.6; switching the format sets it to that format's default
  unless you changed it.
- `mace database --action calculations` prints a run's parent and node on a
  second line under its row.
- The GUI's previews and `mace submit --nosubmit` only read `site_detected.json`
  and no longer refresh it; `MACE_SITE_RECORD_READ_ONLY=1` keeps any command
  from writing it.
- A job script that already names an account (an edited script, or a workflow
  copy whose line is not in MACE's own template form) is used as written, and
  MACE says so once per script: "MACE: <script> keeps the account line already
  in it or in its copy, <name>: used as written".
- The GUI's file explorer lists JSON-lines files (`.jsonl`) and opens them as
  text.
- Band structures load faster in the GUI, in `mace plotting` and in
  `mace analyze`, and `mace analyze` parses each BAND.DAT once for the band
  edges and the effective masses (the same values, bit for bit).
- Live progress of a long CRYSTAL run refreshes faster in the GUI and in
  `mace cluster job --follow`: each refresh scans only the new part of the
  output for the calculation type, and FREQ normal modes load faster (the same
  readings).
- Charge-density and potential cubes open faster and with less memory in the
  GUI, `mace plotting` and `mace analyze` (the same values, bit for bit).
- The GUI's file explorer lists large folders several times faster (the same
  files, in the same order).
- `mace status` (`mace monitor --status`) starts about a third of a second
  sooner: ASE's database module is now loaded only when a structure store is
  used (the same output).
- CRYSTAL's output readers (`property_extractor`, `calc_detection`,
  `completion_checker`, `out_convergence`, `fermi_level`, `transport_mesh`,
  `dat_file_processor`, `settings_extractor`, `formula_extractor`) now live in
  `mace/codes/crystal/`; the old import paths and scripts keep working
  unchanged until after MACE 1.2.0.
- The Clean geometry spring model now lives in `mace/preopt/clean.py`, and
  `d12_atoms` and the covalent radii in `mace/preopt/structure_util.py`;
  `mace.gui.clean` and `mace.gui.structures` keep every name until after
  MACE 1.2.0.
- A spin-orbit step whose functional has no two-component form is refused the
  same way by opt2d12 and the workflow builder, naming one list of the
  functionals CRYSTAL23's two-component SCF takes.
- `mace submit --help` says that no route excludes nodes by default and how to
  keep CRYSTAL jobs to chosen node types.
- `mace site check` names the mace and numpy its Completion Python check
  imported.
- `d12_parsers.py` is split into `d12_deck_text.py`, `d12_input_parser.py` and
  `d12_output_parser.py`; every name is still importable from `d12_parsers`.
- The workflow engine writes decks and stages restarts through the CRYSTAL
  backend; no output changes.
- `mace submit` uses CRYSTAL's one submit core for `.d12` and `.d3` decks; no
  output changes.
- The CRYSTAL error table and the recovery detector live in
  `mace.codes.crystal.recovery`; the old import paths keep working.
- `Crystal_d12/` and `Crystal_d3/` import the MACE package plainly: the guarded
  fallbacks (UI shims, constant literals, inline and by-path copies) are gone,
  and the six entry scripts find the package through `_mace_path.py` (its own
  install, else `MACE_HOME`); `copy_dependencies` copies `_mace_path.py`.
- The recovery engine takes its handlers from the CRYSTAL code
  (`recovery_handlers()`, keyed by handler name); same names, same fixes.
- The queue manager imports its error classes from `mace.codes.crystal.recovery`
  and keeps its early-failure check as one named list.
- The Builder core (`mace.builder`: kind registry, build records that keep
  license tags through derived builds, variant names, license gate) and
  `mace.utils.license_ack`, which now holds preopt's academic acknowledgment
  unchanged.
- The GUI's Properties tab and `mace database --action properties` mark the
  carrier concentrations (and the intrinsic Fermi level beside them) of a
  molecule in a periodic box, a structure with at least 5 Å of vacuum along
  all three cell vectors, "molecule in a periodic box: not meaningful"; the
  stored values do not change.
- The first MACE 1.2.0 command that opens a materials.db adds six columns to
  its calculations table (the code of each run and its method; existing rows
  read as CRYSTAL) and an empty table for stored arrays; MACE 1.1.6 still reads
  the file.
- The GUI's cell builders (supercell, slab, defects, standardize, symmetrize)
  now live in the code-neutral Builder (`mace/builder/cell.py`); the GUI,
  `mace supercell` and the MCP tools call the same functions as before.
- The Builder saves a built structure to its file, a build record beside it and
  one materials.db row (no schema change), refusing names MACE's name matching
  would confuse, and keeps material classes as versioned JSON in the project
  and user libraries; saved materials are found from any working directory.
- The GUI server has the Builder's API (`/api/builder/`: kind manifest, forms,
  builds through the registry, enumeration job listings, tool setup) and serves
  fetched Builder assets under their own sandboxing policy; a build's job folder
  and database are checked before it runs; today's builder dialogs and
  documents are unchanged.
- The `Crystal_d12/` and `Crystal_d3/` scripts and their data now live in
  `mace/codes/crystal/d12/` and `mace/codes/crystal/d3/`; the old paths keep
  working (on PATH, as imports where the `mace` package is importable, and as
  copies) until after MACE 1.2.0. The EXTERNAL basis-set prompt shows the
  bundled basis sets in their new folder.
- A job the running-job check cancels (for example an out-of-memory kill seen
  while it is still queued) is now recorded as failed with the end-of-job error
  type and recovered the same way.
- The `mace monitor` report gives the job monitor's answer for an MPI abort
  with no CRYSTAL message and calls a collapsed optimization step recoverable.
- An HSE-type hybrid crash on an odd-electron open-shell system gets its own
  `mace completion` folder (`screened_hybrid_odd`) and GUI hint to change the
  functional.
- A run that reached CRYSTAL's normal last line with no error counts as
  finished without a TOTAL CPU TIME line (a QHA run): results stored, workflow
  continues.
- The QE basis-set drift after a vc-relax is stored and shown in meV/atom.
- "High-symmetry points only" phonon decks offer a supercell choice in opt2d12,
  Setup, the workflow builder and plans: auto computes the smallest supercell
  that makes the path's points exact; 1 1 1 (the Γ-only deck) is the default.
- The example suite's manifest is schema 2: it has sections for QE, LAMMPS
  and Builder examples in their own folders (`qe/`, `lammps/`,
  `builder/`), separate from the CRYSTAL archetype tree, which is unchanged;
  `mace examples` reads schemas 1 and 2.
- The Builder can make nanotubes, graphene nanoribbons, nanowires cut from a
  bulk crystal, Wulff nanoparticles and icosahedral, octahedral and decahedral
  clusters, in MACE's standard orientation (a 1D structure along x) with no
  vacuum stored; a nanotube's saved recipe records its length.
- The Builder can make a molecule from SMILES, a molfile or an SDF record (a
  seeded RDKit 3D embedding, then RDKit's MMFF or UFF and optionally MACE's
  Clean), re-embed one, find the bonds and bond orders of a 3D molecule such as
  a CRYSTAL output, and give its 2D drawing, SMILES or molfile; RDKit is an
  optional dependency (BSD-3-Clause).
- The Builder can replace a selected fragment of a molecule or crystal with a
  library group or a SMILES fragment, attach a group in place of a hydrogen (or
  to an atom with a free direction), and remove atoms with hydrogen caps; new
  fragments are aligned on the cut bonds, periodic images included, and MACE's
  Clean runs afterwards unless turned off; the summary states the result's
  total charge and unpaired electrons.
- The GUI lists every Builder kind in the Build menu and the command palette,
  grouped by area and grayed with the reason when it cannot run here, and opens
  each in one generic dialog whose fields come from the kind's options:
  nanotubes, nanoribbons, Wulff particles, clusters and molecules from SMILES
  or a file open without a structure, the other kinds on the open structure.
- QE and LAMMPS setup questions use short labels, show defaults as round numbers
  in each code's own units with where they come from, ask the advanced settings
  of each section behind its own question, number every list (grouped lists
  restart per group), show the ensembles as NVE (microcanonical) … NμPT
  (osmotic) in lists and messages, and refuse a dimensionality the code does not
  run at the first question.
- QE setup follows CRYSTAL23's layout: Structure, Method (the method type, then
  the functionals grouped LDA → GGA → meta-GGA → hybrid → Composite (3c),
  numbered as in CRYSTAL23, each group's entries from 1, the groups QE does not
  offer shown grayed; the nonlocal vdW functionals under GGA), k-points and SCF,
  Optimization, Charged system, each with Basic and Advanced settings; defaults
  in Ry, Ry/bohr, bohr and kbar; QE's maximum SCF cycles default is 300 and the
  Tight optimization force tolerance is 3e-4 Ry/bohr.
- LAMMPS setup is grouped into Method, Optimization and Molecular dynamics with
  Basic and Advanced settings; the force field, thermostat, initial velocities,
  minimizer and force norm are lists; the Langevin damping is set as a damping
  time in fs (same written value).
- Option forms show yes/no settings as switches, numbered and grouped lists,
  each default with where it comes from, and a Basic/Advanced switch per
  section.
- Calculation Setup shows QE and LAMMPS in CRYSTAL23's frame (1 Structure, 2
  Settings with the numbered calculation grid, collapsible sections, Preview),
  gives every section a Basic/Advanced switch like the Inspector's (CRYSTAL23
  too, whose Dimensionality and Symmetry rows now sit in 1 Structure), and shows
  the method only in the Method section.
- Codes are grouped by method family (Gaussian-type orbitals, plane waves,
  classical force fields) with their full names in `mace codes`, Calculation
  Setup and the Calculation menu's new Code submenu; menus, Analysis reasons and
  Settings › Calculation defaults cover CRYSTAL23, Quantum ESPRESSO and LAMMPS;
  QE and LAMMPS files open in the GUI.
- A band structure and its DOS (and phonon bands and phonon DOS) now pair by
  themselves when they sit in sibling step folders of the same material, such as
  the example suite's BAND/ and DOSS/, and `--all`, `--band-dos` and the Plot
  Gallery's band + DOS panes pair the same way; every pair is checked (formula,
  cell, Fermi level or supercell), so a same-folder pair whose Fermi levels
  differ by more than 0.05 eV is now drawn with the DOS shifted onto the band
  run's Fermi level, and the combined figure opens by default, with a switch to
  show one half alone.
- Builder dialogs: the periodic-table picker for elements, the selection as atom
  chips, switches and choice buttons, units and clearer labels, sections with
  Basic and Advanced, refusals under their field, Title Case menu entries; the
  Build tab shows atom numbers from 1.
- MACE's own code imports the CRYSTAL deck generators from
  `mace.codes.crystal.d12`/`d3` and no longer puts the
  `Crystal_d12/`/`Crystal_d3/` folders on `sys.path`; the old folders keep their
  stand-ins, on PATH and as imports, until after MACE 1.2.0. Help text and the
  GUI's default-source notes name the moved files. The GUI's CLI cache now also
  follows edits in the moved modules.
- QE setup asks the smearing width only with smearing on, and no cell-relaxation
  setting for a hybrid optimization (which runs atoms only); the defaults
  summary lists each merged question once by its own label.
- A Loose QE optimization converges the SCF to 1e-5 Ry (was 1e-6, the same as
  Standard).
- `mace convert`'s flags read --cif-dir, --output-dir, --save-options and
  --options-file; every multi-word flag of `mace convert`, `mace convert
  --code`, `mace opt2d12` and `mace opt2d3` reads in either spelling.
- QE/LAMMPS Setup lists mark unavailable entries "(not available)" and give each
  reason under the row ("Grayed: ..."); merged questions sit where the CLI asks
  them (Functional before Wavefunction cutoff); and the Dimensionality, Method
  type and Ensemble lines name their source. Numbers have no spinners. Rows,
  segment and Add key match CRYSTAL's. QE's Spin-orbit coupling is shown grayed
  with its note. The footer says when the command matches the settings.
- The Phonopy step in Calculation Setup uses opt2d12's automatic supercell
  unless you type a size.
- The Explorer hides `*_pre116_backup_*.db` files (they are kept), and its Setup
  filter lists `.pwi` and `.lmp` inputs.
- `mace codes` and the GUI's Code select name CRYSTAL23 without a scope suffix
  (`mace codes`: "CRYSTAL23 (crystal)").
- CRYSTAL Setup sorts its settings into Basic and Advanced by the CLI's flow;
  default lines name the value and where it comes from; labels have no keywords
  (the keyword is in the help line, which sits under the control); long choices
  are shortened (the detail is in the help line); charged-system switches say
  what happens when not set; the DFT grid's keyword-less choice is named; the
  Code select grays a code that cannot set up the structure's dimensionality;
  CRYSTAL's footer is every code's launch row; Optimization type names its
  target; option groups are numbered; a later workflow step's CRYSTAL form has
  no Method row (the method is the first step's).
- CRYSTAL's command-line menus (optimization type, basis set type, the internal
  and external basis sets, the DFT integration grid and the CIF space-group
  choice) are printed once instead of twice, and the 2022 update's menu line
  reads as its library name; prompts, answers and decks are unchanged.
- `mace opt2d12` follow-ups keep a parent deck's EXTPRESS pressure and its
  FRAGMENT (ATOMFREE), FIXCOOR and GCPAUTO records instead of dropping them, and
  CRYSTAL's capability record lists the dispersion forms MACE now writes.
- `mace workflow`'s method menus ask the method type first (Hartree-Fock, DFT,
  Post-HF for later), then the functional's group and the functional, with the
  same groups, numbers, functionals and defaults as `mace convert`; pressing
  Enter still gives HSE06 with D3. PZ and PWLDA, which CRYSTAL23 does not take
  as functional keywords, are no longer offered, and the workflow template menu
  is printed once. Answer files that chose a method by number need the new
  numbers.
- Plain Hartree-Fock defaults to UHF when spin polarization is on (the default)
  in `mace convert`, `mace opt2d12` and the GUI, as `mace workflow` already did,
  and to RHF when it is off; a typed RHF and a parent's RHF are kept.
- LAMMPS optimizations ask the convergence as a list like CRYSTAL and Quantum
  ESPRESSO: Loose, Standard, Tight and Very tight force tolerances (0.06, 0.02,
  0.006, 0.002 eV/Å) or Custom… for your own values; Standard is the 0.02 eV/Å
  used before, so inputs set up as before are unchanged.
- Internal: the handoff rules between CRYSTAL, Quantum ESPRESSO and LAMMPS are
  in place for mixed-code workflows: a functional the next code lacks is
  replaced by its closest match (ties go to the higher rung, and a functional
  you set for the step always wins), a D3 correction the next code has no
  parameters for is dropped with a banner (or refused, if you choose), a
  spin-orbit parent runs collinear in QE with a banner, CRYSTAL's Mulliken spins
  become QE's starting moments, CRYSTAL's k mesh carries into QE, and an MD
  frame that is a supercell asks before a DFT step uses it; LDA now ranks below
  GGA on the functional ladder.
- Internal: CRYSTAL accepts a structure from Quantum ESPRESSO or LAMMPS through
  the same CIF route `mace convert` uses (the deck `mace convert` writes from
  the CIF MACE keeps beside it), with QE's magnetic moments written as ATOMSPIN
  starting spins on a symmetry that keeps the spin pattern; a restart file from
  another code is refused; and a k mesh carried from CRYSTAL into QE is fitted
  to the cell QE writes instead of being refused.
- A workflow spec may set the code of each step (`code`, with the step's
  `options` and `handoff` answers); such specs and their plans are version 2 and
  need MACE 1.2.0 or later, CRYSTAL-only workflows are unchanged, `mace workflow
  --spec --json` checks every cross-code edge and inserts an OPT before a FREQ
  that would start from another code's geometry, and the interactive planner
  asks for each step's code when a second code is configured. The OPT a
  workflow puts before a FREQ takes the FREQ's resources; a spec may set that
  OPT under the key the check names (the resources it names win, the others stay
  the FREQ's). A workflow's first step in another code gets its spec resources
  (node exclusion, walltime, job size), as its later steps do.
- Workflow plans offer CHARGE and POTENTIAL steps; the planner's first step asks
  the k-point mesh, target pressure, fixed atoms, D3 form and gCP as
  `mace convert` does, and later OPT steps ask the target pressure (3D
  structures only) and fixed atoms with the parent step's values as defaults
  (the D3 form and gCP when the step changes the method; gCP on an inherited
  basis, as `mace opt2d12` does); the planner's questions, the later OPT steps'
  included, are indented to their step; `mace workflow --spec` carries PPAN to
  later steps as the planner does.
- `mace database` prints properties with the labels and units of the GUI's
  Properties tab; the LaTeX export reports the corrected total energy and labels
  the plain one.
- `mace convert --help` lists the other codes by category.
- Calculation Setup shows CRYSTAL's remaining CLI questions as named rows in
  each section's Advanced (HISTDIIS, memory sizes, MAXTRADIUS, symmetry details,
  frequency, charge-density, potential and transport settings) and tiers the
  ELASTIC, EOS, QHA and CPHF forms; untouched decks are unchanged.
- CRYSTAL's Setup pane: your own basis folder can be chosen in the GUI (option
  3; never a hidden or credential folder); the k-point mesh is a numbered list
  (From the structure or Custom…); Target pressure is shown grayed with its
  reason outside 3D, and a follow-up of a parent with a kept CVOLOPT does not
  offer it and names the parent deck as its source; an empty Fixed atoms row
  reads "Not set: every atom moves"; every default line names its real source;
  the footer fits two rows at 1280 px. A follow-up keeps its parent's NODIRECT,
  and GUESSP restarts accept it.
- MCP `job_submit` submits any code's inputs through the configured scheduler
  (the local queue included) and names and keeps every code's finished results
  (File History); `calc_run` passes `--vacuum-threshold` and `structure_inspect`
  takes the vacuum threshold of its dimensionality hint.
- Setup polish: unavailable options are no longer cut off, LAMMPS calls the box
  gap "Vacuum" like the other codes, the workflow builder labels the k-point
  mesh as Setup does and notes grayed choices, the Builder's Fetch menu has its
  icon and full titles and grays a search database that cannot be searched;
  `mace analyze --list-properties` and the GUI's property list show which code
  each property comes from; band + DOS figures in the GUI show the E<sub>F</sub>
  key, and the GUI and `mace plotting` draw no crowded tick label at the panel
  seam and name the region outside the DOS window (no data) in the legend.
- The Quantum ESPRESSO and LAMMPS Setup panes show each unit after its field, as
  CRYSTAL's does; each code keeps its own unit.
- The planner's sequence display names every step kind by its step-menu name (a
  kind outside its own table showed its raw key), and its first-step summary
  lists the k-point mesh, target pressure, fixed atoms, D3 form and gCP answers.
- Frequency decks of a molecule written in its point group use central
  differences (`NUMDERIV 2`) by default.
- MACE's own messages wrap at the terminal's width with a hanging indent and
  never break a path; output sent to a pipe or a file is not wrapped.
- Color follows one rule: color and bold only when the output is a terminal,
  NO_COLOR is unset, TERM is not dumb and, on Linux and macOS, TERM is set.
  NO_COLOR now also removes the banner's bold.
- A piped run that runs out of answers, or whose answers are out of step, says
  so in one line that names the command, and in `mace convert`, `mace opt2d12`
  and `mace opt2d3` the question.
- Opening a database whose schema MACE updates now says so in one line (`<file>:
  updated to the current schema`, with the copy's name when one was made); a new
  file says nothing (1.1.6 printed up to five "Adding ... column" lines).
- `mace run` counts inputs and ranks with real plurals.
- `mace opt2cif` prints one line per file and "Converted N, skipped N[, failed
  N]"; `mace opt2d12 --directory DIR` on a missing folder and `mace convert
  --batch` without its options file say so in one line.
- `mace convert`'s default symmetry screen says the origin follows the CIF's
  atom positions (AUTO); saved options no longer carry the unused
  `origin_choice` key.
- `mace opt2d3` names a crystal's lattice and a slab's layer group plainly,
  prints the SeeK-path lines once, says which shrink factor the BAND deck uses,
  names files as typed and says the DOS window sentence once; `mace opt2d3
  --help` has an example for every calculation type.
- `mace convert`'s last question names the options file it writes.
- A band or DOS plot's toolbar fits on one row at 1280x800: Axes & Ranges is the
  first group of ⋯ Plot Options, as on every other plot.
- A transport plot of all temperatures draws one hue from faint to strong with a
  T (K) color bar instead of a legend entry per temperature.
- Transport and spectrum subtitles say what is plotted (Seebeck coefficient S,
  15 temperatures (BOLTZTRA); IR spectrum, 4,001 points (CRYSTAL IRSPEC.DAT)).
- Export ▾ › Publication Figure (no "…") says in its tooltip that it is the
  figure mace plotting writes.
- A 2D map's log color bar is labeled with round values (0.03, 0.1, 0.3, 1 …)
  and no log₁₀ in its title.
- Settings › Calculation defaults numbers every list as Setup does: "1 -
  <default> (default)" first, then the other choices; a saved choice equal to
  the default is listed by its name.
- Settings › Viewport's rows are grouped under ten sub-headings; Cartoon,
  Volumes and Pores start folded.
- Settings speaks plainly: the rows that do nothing yet are hidden, the
  variables and file keys behind a value are in its label's tooltip, shortcuts
  read as typed on this keyboard, and the Keyboard list's When column wraps.
- The Settings dialog grows with the window (up to 1100 x 760) and opens each
  section at its top; Plot style is in Plots, IR line shape in Plots,
  Normal-mode amplitude in Viewport, the DOS carrier temperature in Files and
  data.
- The toolbar is one Tab stop; the arrow keys move between its buttons.
- `mace codes` gives each code's methods, installed and reference versions and
  the calculation types it runs in plain words; `--json` is `mace.codes.list/2`,
  with typed values beside the `/1` keys.
- `mace site check`, `mace site --help`, `site.toml`, the launcher and the
  LAMMPS MLIP and xtb refusals name the release that brings each missing feature
  (1.2.1, a later release or the 1.2.0 full release).
- One sentence for the queue budget: "MACE keeps at most 900 of your jobs queued
  (…)".
- `mace recover` lists each failed run in two lines with its error in words
  ("out of memory"), names the files it would write relative to the folder, and
  counts a run whose fix changes nothing apart (`no_fix`); `--action stats`
  counts failures in words and no longer stops on a run not classified yet.
- `mace workflow --quick-start` prints the plan file, one line per submitted job
  and the command that follows the workflow.
- MCP `builder_list` answers a short index of the Builder's kinds (id, title,
  group, available, reason, license); `kind: "<id>"` gives one kind's form and
  `full: true` every form, as `mace build list --json`.
- An input's Structure / Text switch shows the text in the structure's place and
  closes it again on the way back: one tab per file (a text opened from the
  Explorer stays).
- Closing a modified document asks in MACE's own dialog (Save…, Close Without
  Saving, Cancel), and Close All, Close Others and Close to the Right ask once
  for all modified documents.
- The Quantum ESPRESSO and LAMMPS defaults banner and `--explain-defaults` name
  each choice by its label, list what the input gets for a setting left unset
  (the slab's Coulomb cutoff, the pseudopotential family, the written cell) and
  a magnetic file's starting moments, and say where each value comes from in
  words; `--explain-defaults-all` also lists the settings left at the code's
  defaults.
- The Quantum ESPRESSO and LAMMPS questions read in lower case after the code's
  name ("QE spin polarized? [Y/n]"), the key-table gate reads "QE set other pw.x
  keys?", the save question names its file, and Enter at "keep these default
  settings?" asks nothing more in Quantum ESPRESSO.
- In `mace convert --code qe|lammps` and `mace next` a wrong answer says "Enter
  a number from 1 to 4.", "Enter y or n." or "<setting> must be a number (you
  typed '…')."; option values are read without regard to case; the help page
  ends with the calculation type's flags; an existing input's name is refused
  before the first question; `mace next` groups the kinds another code's run
  cannot reach.
- `mace submit --exclude-amd20` and `--exclude-type` say in one line which nodes
  they exclude.
- `mace status` says once that it is `mace monitor --status`; `mace manager
  --status` says the queue budget once, in one sentence.
- `mace convert --help` lists `--code` with its options instead of a block after
  the examples.
- A slab's or chain's power factor and thermal conductivities say they are per
  the nominal thickness or cross-section CRYSTAL assumes, and the power factor
  is a Key result of bulk crystals only.
- MCP refusals name the tools' own arguments: a CRYSTAL deck after an MD
  supercell frame says `set md_supercell to "use"`; `job_submit` names the
  inputs it takes (.d12, .d3, .pwi, .lmp) and asks for the inputs of one code
  per call; `setup_d3_preview` without the run's wavefunction says so in one
  sentence; an unknown ensemble is "ensemble must be one of nve, nvt, npt, nph,
  muvt, osmotic (lower case)" on every surface (MCP, `mace convert --code`, GUI
  Setup).
- MCP `structure_clean` refuses an unknown method before its replace preview;
  `job_submit` refuses a malformed walltime in its preview; `job_cancel` says
  "queued or running"; `deck_preflight` with `static_only` answers the verdict
  "structural check only: CRYSTAL was not run"; `mace mcp --transport sdk
  --check` fails with "the mcp package is not installed" when it is not.
- MCP `setup_templates` describes every D3 template.
- GUI Setup, Quantum ESPRESSO and LAMMPS: a changed row's default line names
  your value and the default it replaces ("GGA 2 - PBE · yours (default: Hybrid
  4 - HSE06)").
- GUI Setup, the code pane's and the Builder's forms: a list wider than its
  column stays beside its label, cut with an ellipsis and whole in its tooltip,
  as every row's.
- GUI Setup after another code's run, the default code's pane: the kinds that
  cannot follow the run are listed one line per reason ("After an SP in CRYSTAL:
  BAND, DOSS, …"); the MD supercell stop says to set the MD supercell row to
  Use; Preview shows it is busy while it runs.
- GUI Setup, Quantum ESPRESSO Preview: at a pseudopotential family's first use
  the preview names the family in one line first and puts the unpack and license
  note under the other notes; the empty Other pw.x keys table reads "No other
  pw.x keys set."
- When Run on This Node ends, the Problems panel has one entry per input
  (finished in how long, or failed and why) with Open Output, and one notice
  offers Open Output and Reveal in Explorer.
- Submit's Site block on SLURM: the account reads "Account: <name> (<source>) ·
  Change…"; the site values fold under "Site settings (N, …)"; Exclude's text
  box sits under its choices; the list is "Inputs (n)" for every code; a deck
  with too few finished runs to estimate from reads one line, its details one
  click away.
- On a PBS site, a job script written for SLURM is shown as such beside
  Regenerate job scripts, not as a failed submission.
- Submit under MACE's local queue or PBS shows only the site rows that scheduler
  uses and says once what it leaves out.
- A slab's or chain's structure says "Space groups apply to 3D cells. A slab has
  a layer group, a chain a rod group." (it named spglib and CRYSTAL).
- The cells picker's link toggle reads "Same on all axes".
- Settings › Viewport prints depth cueing as a percentage, as the Inspector does
  ("40 %").
- Inspector › Rendering opens with one group, Atoms: Style, Atom Style, Atom
  Colors, Element Colors and Atom Size. Atom Style and Element Colors (the two
  unlabeled lists that were under Display) now have labels and still apply to
  every document.
- A missing input of mace preflight, mace supercell and mace transform is named
  in one line as typed (`mace <command>: <path>: no such file`).
- `mace transform` names the atom it moved ("moved atom 1 by ..."), `mace
  supercell` writes its repeats as 2 × 2 × 2 and the dimensionality as 3D, and
  `mace preflight --static-only` says "structural check only: CRYSTAL was not
  run" once, the words of MCP's deck_preflight, then "1 deck checked: 1
  structure-only".
- `mace completion` writes every code's block alike: sentence-case titles
  ("Geometry optimization (OPT)") and its own "Total files scanned".
- `mace mlip list` and `mace calc list` print a status in words ("needs setup")
  and a hint one step per line; `--json` keeps the ids. Their listings and `mace
  tau`'s report wrap to the terminal.
- `mace examples list` shows a system only where a code has an example of it, a
  legend of one line per word, and the Builder recipes in two columns; the
  suite's README tables follow the same rule.
- An old property name is read with "Note: ... the old name is still read; use
  the new one".
- The example suite's phonon notes say their supercells keep the examples fast
  and are not converged; its Builder list no longer names four limits that are
  fixed.
- `mace plotting` prints one line per figure for cubes, orbitals and vibration
  modes, without the engines' cube blocks and lattice vectors.
- A figure `mace plotting` cannot draw is named once, in one line on stderr,
  with the file as typed; an unknown option names the nearest one.
- `mace plotting --thermo` titles the figure with the material, the code, the
  ensemble and the temperature ("diamond: LAMMPS MD, NVT 298.15 K"); the footer
  names the file.
- `mace plotting --bz` sets the point labels clear of the k path with a white
  halo and dashes the zone's back edges.
- `mace plotting --gallery` (and the GUI's Plot Gallery) titles each pane with
  the material's name, draws one pane per structure, keeps k labels from
  overlapping, ticks optimization steps at integers, and prints a caption table
  only when a database gave a value.
- `mace plotting` draws no title by default on the plotly band and DOS figures
  and the cube, Raman, structure and 2D map figures; `--title TEXT` sets one.
  The Raman intensity axis reads "Intensity (arb. units)" and fits the peaks.
- `mace plotting --view slice-all` draws 12 flat slices across the layer
  (`--slices N`), labeled with their positions in Å; a single slice says its
  position in Å.
- `mace plotting --transport` draws coinciding components once ("xx = yy = zz")
  and all temperatures in one hue with a T (K) color bar; a log 2D map's color
  bar reads round values.
- Calculation Setup (CRYSTAL): CHARGE+POTENTIAL shows its questions as the
  Charge density and Potential rows CHARGE and POTENTIAL have; DOSS, COOP and
  TRANSPORT say "the Fermi energy" in words; TRANSPORT's ranges show their units
  beside the box; FREQ's rows are Template and Frequency type; a follow-up's
  k-point mesh comes first; POTC no longer shows a grid it does not ask.
- Calculation Setup (CRYSTAL): an OPT follow-up shows the parent's convergence
  level and maximum step as the defaults; SPOLBP asks for its reference
  structure without an error; a UHF parent's follow-up has no Spin polarized row
  (both answers write the same deck); a magnetic CIF whose moments differ on
  equivalent sites is not offered a symmetrized copy.
- Recover in the Jobs tab and the Workflows view shows the cause and the change
  of each calculation and how many jobs it resubmits, with `mace recover
  --dry-run`'s text under Details; with nothing to resubmit, Resubmit is grayed
  with the reason, and a resubmit that submits nothing says why once per
  calculation.
- A CRYSTAL optimization's Timeline has First, Previous, Play, Next and Last as
  a LAMMPS dump's has, and counts its steps as the .out counts its points
  ("Initial geometry", then "Step 3 of 6 · E = … Ha"); the slider is named Step.
- A setting outside the tables reads "non-standard axes" (Range, Transform Cell,
  mace build).
- MCP: 44 tools (all 30 of 1.1.6's; the Builder through builder_list,
  builder_describe, builder_run, builder_report, builder_show, builder_rebuild
  and builder_save).
- The Builder's MCP tools are `builder_list`, `builder_describe`, `builder_run`
  and `builder_report` in place of one tool per kind; every tool's description
  says what it does, when to use it and what it needs; the tool list is about 59
  kB (it had grown to 188 kB).
- A run recorded under a name the database already has joins that material only
  when it is the same input file, continues one of its runs, or is the same
  structure; otherwise it becomes its own material with its folder added
  (`NiO_projB`), and one line says so (`mace run --track`, `mace submit
  --track`, another code's recorded runs).
- `mace database`'s pages read Usage, Options and Examples within 79 columns;
  the properties overview counts materials; a workflow folder's database is
  named in one first line.
- `mace database --action properties --units NAME:UNIT` converts through the
  units of the GUI's Properties tab, in the material and the calculation views,
  and refuses a name or unit it cannot show (exit status 2); `--all-units` lists
  the stored names with their units.
- `mace database --action query` prints one heading and the Materials view's
  columns (Material, Formula, Dimensionality, Symmetry, Runs, Finished);
  `--material-id` prints the Material page's header lines; `properties
  --material-id` lists the rows under each run; `compare --materials` without
  `--properties` shows the Key results and refuses an unknown id, a single id
  and an unknown `--output-format` (2); `calculations --tree` needs
  `--material-id` (2).
- The Timeline's step buttons are icon buttons with tooltips; its readout says
  "Step k of M", with the step's energy in its tooltip.
- `--db PATH` and `--db-path PATH` both name the database on every command that
  reads one (`mace database`, `monitor`, `workflow`, `analyze
  --extract-properties`, `engine`, `recover`, `queue drain`, `build`,
  `plotting`, `cluster estimate`); the help prints `--db`. `mace manager` has no
  database option: it reads `materials.db` in its folder.
- The workflow planner's summary before submission gives the job count (`Jobs: 6
  (2 structures × 3 steps)`).
<!-- held: no approved sentence yet; the line:
  `mace workflow --quick-start` with an OPT deck and an SP deck of one material
  refuses them and names `mace workflow --spec` and `mace submit --progress`,
  which run them as two steps; 1.1.6 ran both as first steps (`NiO`, `NiO_2`). -->
- Whether two runs of one name are one structure is decided by counted work,
  never by time: the same answer on any machine at any load; a pair too large to
  compare is recorded apart as "could not be compared", never as another
  structure (`[naming]` work counts in site.toml).
- `--db` in every spelling argparse takes (`--db=PATH`, `--db-path PATH`,
  `--db-path=PATH`, `--db-p PATH`) names the database on every command that
  takes it; `mace analyze --extract-properties`, `mace monitor` and `mace
  status` read the named database also in a folder with a workflow, and say
  which workflow database they leave.
- A run or a pair of decks MACE did not compare says why: the count it reached,
  the count allowed and the `[naming]` key of site.toml that sets it.
- The Inspector no longer carries the 1.1.x editor card "More editing
  (classic)": each of its controls has a newer home in the menus, the toolbar,
  the Inspector's sections or the Move tool.
- CRYSTAL's settings summaries (`mace convert`, `mace opt2d12`, `mace opt2d3`)
  say Yes and No, not True and False.
- `mace --help` has the same form as the command pages.

### Removed

- The unused `code/OldSLURMTemplates/` templates, and workflow-executor code
  that nothing called; MACE behaves as before.
- `Crystal_d3/Archived/` (old scripts and basis-set folders; still in the git
  history); its spin-orbit ECPs, which SOC decks read, moved to
  `mace/codes/crystal/d12/basis_sets/sopseud/`, and
  `mace_config.get_template_path` with its three template folders went with it.

### Fixed

- `mace database --action validate` checks every run's value and accepts a
  formula such as C2.
- The interactive database explorer's filter, query, save, compare and value
  commands work.
- `mace database --action workflow` counts a workflow's steps by its CRYSTAL
  runs and times them by the runs' own times.
- `mace database --action missing` expects a lattice key only at the
  dimensionalities that store it.
- `mace database --action aggregate` groups by the stored crystal system (a
  slab's or chain's group is its layer or rod group) and names the energy unit
  (Ha).
- `mace database --action export --format latex` keeps the columns
  `--include-property` names, names the file before writing it and prints one
  install hint; an export that finds no materials names the database file.
- `mace database --action correlate` and `--action distribution` leave out pairs
  of one quantity in two units and keys of one value, and say so; the Values
  line is capped.
- A TRANSPORT inside a sampled-frame branch shows the DOSS MACE adds for it as a
  step of its own (status and Workflows view).
- `mace convert --cif-dir` with `NiO.cif` and `NiO.mcif` in one folder writes
  two decks (`NiO_cif_...`, `NiO_mcif_...`) instead of one written over the
  other; an output folder named with `--output-dir` keeps a record of which CIF
  wrote each deck, so a second run keeps the names.
- `mace convert --code qe|lammps --cif-dir` writes two CIFs of one name
  (`NiO.cif`, `NiO.mcif`) as two inputs, each with its own sidecar and data file
  or pseudopotential record, also with `--overwrite`; a CIF that is refused or
  cannot be read is reported and the others are written (exit status 1), no
  traceback. An existing sidecar, data file or pseudopotential record of the
  input's name is refused like the input unless `--overwrite`.
- A magnetic study written from another structure into a folder that already
  holds a study of the same name gets its own folder and name (`NiO_B/`,
  `NiO_B.mcif`) and is recorded as another material; the same structure for
  another code still goes to `NiO-2/`.
- A slab's or a polymer's phonon deck (SCELPHONO 2x2 or one integer) is read
  again: it no longer stops the deck reader, and `mace submit` and `mace run`
  register its material as BN or CH, not BNF or C2H2.
- A child cell equal to its parent's within rounding, in another basis, keeps
  the parent's k mesh instead of one more point per axis.
- View > Tasks shows the Tasks tab also on the Welcome screen.
- At 1280 px a task's buttons move under its row instead of being cut at the
  panel's edge.
- A click on a status-bar button is no longer lost when the bar updates during
  the click.
- The Inspector's Basic/Advanced switch no longer covers the Setup tab.
- Folder headings in the Explorer read as they are on disk.
- With split editors, Open Editors lists both groups' documents and marks the
  active one; the right group's Inspector has its close button.
- A wave function, a results document and Batch Setup of another code are named
  in the panels' placeholders.
- The read-only structure card and the Atoms banner of a plot or volume fit
  their column with long file names.
- Compact density reaches text buttons.
- Floating panels and the remaining dialogs follow the UI scale.
- Log axes of the Timeline's cards label whole decades (10⁻⁵), and an axis whose
  values lie inside one decade also labels 2 and 5 of it.
- The Explorer's kind chips are one Tab stop.
- View › Style and the command search set the drawing style wherever the focus
  is; Alt+1 to Alt+4 still work only in the 3D view.
- Analysis › Plot Band Structure and Plot Density of States are offered only for
  the run that wrote the band or DOS file.
- Set Coordinates…, Duplicate, Delete and Cut with nothing selected say Select
  atoms first.
- The Replace tool with atoms selected says how to use it.
- Calculation Setup's footer marks an error it cuts with "…" and shows the whole
  error as the line's tooltip.
- A second output in a folder with one tracked run, extracted without Register,
  no longer files its values on that run's calculation.
- The workflow view's grayed buttons, its details and its list pass the
  accessibility checks.
- The active bottom tab stays in view after a UI scale change.
- The Problems list no longer carries a list role the accessibility checks
  reject.
- The command search's placeholder fits its box at 1280x800; with the box empty,
  the line under it names every mode in full.
- Quantum ESPRESSO and LAMMPS Setup say a detected dimensionality as CRYSTAL's
  does ("2D (slab) · detected from the structure").
- An extended XYZ or a Quantum ESPRESSO output without MACE's run record beside
  it plays its frames; the Timeline says that energies and times are not shown.
- Calculation Setup: the preview tab no longer reads Out of date for a CRYSTAL
  deck that matches its settings.
- Calculation Setup: beside a view with no structure (Workflows, Jobs, Batch)
  the pane asks for one and no longer offers Save As CIF.
- Calculation Setup: the clicked calculation keeps the focus; the title stays on
  one line.
- Calculation Setup: a molecule or chain CIF in a folder whose mace-folder.toml
  sets the rejoin rule previews the deck Save writes (the rule is written into
  the settings file).
- Calculation Setup: SPOLBP's Reference structure lists only outputs whose
  <name>.f9 or .f98 is beside them.
- A workflow no longer converts an MCIF it does not list beside the listed CIFs
  (it replaced the listed `NiO.cif`'s deck), and one whose first step runs in
  Quantum ESPRESSO or LAMMPS runs two structure files of one name as two inputs
  in two folders.
- The workflow's converters keep no name record in its step folders; `mace
  workflow --status` lists the structures by the names they run under.
- `mace plotting -o` names apart the figures of two inputs of one name: band,
  DOS and band + DOS figures (also from a fort.25), cube views, Brillouin zones,
  FREQ mode pages and IR/Raman spectra; COOP/COHP figures and 2D maps the same
  way.
- `mace submit` uses an existing job script only for the input its copy line
  names: one MACE wrote for another input is written again, an edited one is
  refused.
- `mace plotting --coop` says a COOP/COHP file it cannot read once.
- The Database view's Materials list shows twelve rows or more at 1280 x 800:
  Refresh and Update from Folder… stand in the top row, the counts are one line
  with the per-type counts behind By type, four filters show with More filters
  for the rest, and the columns a narrow window hides are named in words.
- A property filter the Database view cannot read says why under its box; Space
  selects a material and Enter opens its page.
- A material names each code once and its source in words; a molecule's
  HOMO–LUMO gap shows in the Materials list, and a gap from the SCF mesh is
  marked; the Calculations view keeps dates on one line and says a failure in
  words.
- The Material page never hides a finished run under a newer failed one; Key
  results lead with the primary method and other methods fold under one line;
  check boxes pick runs for Compare from the keyboard; Timeline bars are
  numbered and never overlap; an academic-only model's runs carry an Academic
  chip, and a License filter finds them.
- Magnetic and Spin Moment no longer call a spin-polarized run closed-shell when
  its output has no Mulliken spin block; they say the spin moments are needed.
- An error notice stays until you close it or use its button, as in 1.1.6 (it
  closed after 8 s in the preview's earlier builds).
- Calculation Setup (LAMMPS): a value for a setting the code does not use here
  (Magnetic order) is refused with the row's reason and never reaches the
  command, the written input, the preview or the options file.
- When the menu bar is too narrow for every menu (a small window, a large UI
  scale, a zoomed browser), a More menus button lists the menus that are cut.
- Build › Frameworks: a framework is no longer built on another net than the one
  asked for. PORMAKE finds a net's edges from distances and reads some net files
  as another net (in PORMAKE 0.2.3 its own hjm, sxt, ulf and yyz, and about
  0.6 % of the EPINET files it accepts). MACE now compares the net PORMAKE holds
  with RCSR's record, or, for an EPINET net, proves it against the net's own
  graph, and refuses with the reason when it is not the net.
- The pore wireframe stays joined at cell faces with any BLAS library (OpenBLAS
  rounds some zero coordinates to about 1e-17, which split vertices).
- The FREQ SCF-level menus stop piped answers that end after a 0 with a message
  instead of a traceback.
- The workflow builder's spin-orbit functional menu offers exactly the
  functionals the spin-orbit deck accepts: mPW1PW91, mPW1K, PBESOL, SOGGA,
  PWGGA, VBH and WCGGA are offered (1.1.6 grayed them out although the deck took
  them), and PBE without D3, which the deck refuses, is no longer offered (PBE
  with D3 still is).
- The right editor group takes its window's theme and settings even when it
  opens while a change is being saved.
- Opening an orbitals file under load no longer hangs on Reading the orbitals…
  (or reports it lost after a reconnect); the index shows in the Tasks panel
  while it runs.
- Keyboard navigation in a menu is no longer undone by a hover the pointer did
  not make.
- The structure reader's temporary copy is removed before an error answer is
  sent (no visible change).
- Setup now asks for TRANSPORT's chemical potentials as absolute energies when
  the run has no trustworthy Fermi energy, as `mace opt2d3` does, instead of
  stopping.
- The GUI's volume slice, plane, check and surface-potential tasks no longer
  wait forever when they take longer than a moment; they show in the Tasks panel
  while they run.
- `mace site` and the GUI's site view show `[crystal] node_features` (the node
  types CRYSTAL jobs may run on).
- The properties table says the carrier concentrations are computed at
  298.15 K and 300 K.
- The connect script asks for the node to run on before the jump host, and a
  Ctrl+Z inside an answer ends input instead of being saved.
- The cluster installer's check no longer writes a database into the folder it
  runs from.
- Calculation Setup asks whether to write PPAN.
- A workflow's later SCF steps can turn PPAN off or on (the workflow builder's
  PPAN row, which was locked, and the planner's question), and follow the step
  they are built from.
- opt2d12's interactive route and Calculation Setup ask HSEsol-3c's integration
  grid (XLGRID by default) and warn when it is coarser; `mace workflow`'s
  planner warns when the grid is planned. opt2d12 on several files with shared
  settings writes the HSEsol-3c grid you choose or keep (it wrote XLGRID),
  XLGRID on a switch to HSEsol-3c, and warns when that grid is coarser.
- opt2d12 and the workflow planner say that "High-symmetry points only"
  phonons are the Γ-point frequencies on a 1×1×1 supercell.
- A finished output that the database records relative to its own folder (as
  `examples/gui/materials.db` does) is no longer registered twice by
  `mace analyze --register` or the GUI's Extract: recorded and scanned paths
  are compared in one resolved form.
- opt2d12 shared mode switched to a 3c method no longer fails when the parents
  use an EXTERNAL basis.
- With `MACE_HOSTNAME` set, the CRYSTAL-module notice in job scripts and
  `mace submit` output names that host, as MACE's other host checks do.
- `mace convert --code qe|lammps` refuses a calculation type or method MACE
  lists as unavailable with the same reason the GUI gives (e.g. "FREQ in QE
  arrives in MACE 1.2.1").
- QE run names keep runs with TS or MBD dispersion apart (`-TS`, `-MBD`).
- `mace convert --code lammps --opt-type FULLOPTG|ATOMONLY` sets the box
  relaxation instead of being refused.
- A bare `mace convert --code <name> --batch` reads `<name>_options.json` in
  the current folder when it exists, as CRYSTAL's `--batch` does.
- The QE questions ask the dimensionality once (the periodic dimensionality
  written moved behind the Structure expert gate) and show the structure's
  values (dimensionality, k-point mesh) in the defaults banner; "Type b to go
  back" is printed once, and "b" at the save question goes back to the last
  question.
- `[qe] bin_dir` without `[modules] qe` no longer breaks the QE job script.
  `gpus` is read only at `[resources.lammps]`/`[resources.lammps.<KIND>]`: a
  `[resources]` or `[resources.<TYPE>]` `gpus` (warned as unknown) no longer
  makes LAMMPS jobs GPU jobs, `[resources.qe] gpus` is now warned as unknown,
  and a generic `ntasks` keeps one task per GPU. `mace run` refuses a LAMMPS
  job of two or more GPUs (it uses the one GPU of `[lammps] gpu_device`).
- QE: a spin lock on a closed-shell run, a spin lock whose parity differs from
  the electron count, and a fractional net charge with fixed occupations are
  refused with the fix (pw.x stops on each).
- QE: the net charge is per written cell; a charged run whose `qe.cell` changes
  the atom count is refused (set `qe.cell` to `input`).
- Builder: Perceive and the 2D depiction no longer give FSI⁻ (LiFSI) a false
  sulfur stereocenter.
- `mace examples`: a schema-2 suite manifest missing `code`, `sections` or an
  entry's `codes` is refused with a message instead of a traceback.
- The QE and LAMMPS Setup pane writes the method `mace convert --code` writes by
  default (HSE06-D3 for QE), and switching the Code resets a calculation or
  method the new code does not run to that code's default; a document closed
  before a picked code's first form answer reopens without the previous code's
  calculation or method that the picked code does not offer.
- The QE and LAMMPS Setup pane no longer writes an input from the saved file
  after an unsaved structure edit, and Run on This Node and Submit stay disabled
  until the input on screen is written.
- Run on This Node on a folder of QE or LAMMPS inputs runs its inputs.
- The GUI's background tasks keep working after a worker process stops or a
  Builder kind refuses in one; before, every later task (every Builder preview
  among them) failed with "the process pool is not usable anymore" until the GUI
  was restarted. The task whose worker stopped says so, and a refusal lists its
  reasons.
- Builder › Save refuses a database or folder outside the served folder, or a
  folder that does not exist, before it reads the structure (an install without
  ASE answered 503).
- `mace recover --yes` on a recovery prepared with `--prepare-only` names the
  job and row it submitted.
- The shipped recovery_config.yaml names `codes:` and lists the QE and LAMMPS
  recovery defaults as comments.
- Properties tab: QE and LAMMPS values and the MD thermo series have written
  labels.
- Band + DOS refusals and notes name the other half by its path from the band
  file's folder, as the GUI.
- `mace plotting`: a found band + DOS pair with POTC files beside one half is
  drawn on E_F, as `--partner` and the GUI; the combined figure says the band's
  Fermi-level note on the matplotlib backend too.
- QE and LAMMPS `--help` lines show one unit and the pw.x key; unset QE toggles
  show pw.x's own default in the CLI as in the GUI; `mace site` and Settings
  print the built-in value of unset QE/LAMMPS keys; `mace run` refuses a LAMMPS
  job of two or more GPUs before it starts; a vdW-DF functional grays every
  dispersion correction.
- A vdW-DF functional (nonlocal vdW family) defaults the QE dispersion
  correction to none (was D3(BJ), which the writer dropped).
- The FREQ IR-method menu marks CPHF (3), its real default.
- cif2d12/opt2d12 summaries say the dimensionality as the menu does (3D (bulk):
  CRYSTAL).
- `mace run`, `mace recover` and `mace plotting` help name CRYSTAL23, Quantum
  ESPRESSO and LAMMPS.
- An unset QE toggle was drawn No while pw.x uses Yes (it now shows the value
  pw.x uses); Preview in a read-only folder; a Builder "Not set:" line under a
  set value; prefilled atoms marked changed; a switch with nothing to reveal.
- The Builder dialog's disabled Create looks disabled; the seed shows only with
  its row; the Name waits for a preview; molecule ghosts lie on their source;
  Wulff asks for a surface energy as a hint until a facet is touched; labels and
  the nanotube's Type no longer wrap or clip; the depiction follows the theme;
  the refused band + DOS switch is grayed; the gallery shows a pane's note; Open
  Structure opens a Builder-saved material; a LAMMPS dump without its run record
  is listed and opened as text and says so; the structure chip shows 3D (bulk)
  on QE/LAMMPS files.
- A follow-up set up with `mace convert --code` from a finished run shows the
  parent's values as its defaults, as it writes them.
- MACE's local queue: Cancel signals only the job it started (a job left by a
  reboot is shown as failed and no longer holds the queue); each job runs with
  its own submitter's environment, and a changed core limit applies at once;
  `[scheduler.none] keep_days` sets how long finished entries are kept (default
  7 days).
- `mace status`, `mace workflow --status` and `mace workflow --cancel` work with
  MACE's local queue (and every other scheduler MACE submits to); the job texts
  name the scheduler in use; `mace site` (and `--json`) lists every setting
  table, each code's own too.
- A Quantum ESPRESSO or LAMMPS job that left the queue with no accounting record
  is classified from its output instead of staying running.
- `mace completion`: in a folder with several codes' runs, CRYSTAL's block has
  its code's title, and a run with no end line is shown as such; an output that
  cannot be read is listed as not readable.
- `mace workflow --cancel` cancels each job through the scheduler that took it,
  named by its id in its folder: a SLURM job is never left running because
  MACE's local queue is in use here (it is canceled through SLURM, or the cancel
  is refused before anything changes), a job id both schedulers hold for one
  folder is refused, and a local-queue job is canceled under SLURM, also when
  squeue fails; the submit help, its closing line and the GUI's workflow Cancel
  name the scheduler in use.
- A follow-up set up with `mace convert --code` from a finished Quantum ESPRESSO
  or LAMMPS run takes the parent's functional and dispersion (or force field)
  and the values the parent was given, recomputes the values MACE derives for
  the child's own method (the hybrid's screening, the optimization's cell rule),
  refuses a parent that did not complete, and `--explain-defaults` shows those
  values; a CRYSTAL child of a QE parent with D3(zero), D2 or three-body D3 now
  writes that form.
- An ML-potential calculation on the output of a CRYSTAL deck with DOPING takes
  the net charge from the Mulliken electron count (it read the count before the
  doping); a fractional doping asks for --charge.
- A thinned LAMMPS dump's frames keep their own spacing.
- `mace opt2d12` follow-ups keep a parent deck's missing PPAN (the settings
  summary says the value comes from the parent) and its GCPAUTO (where the new
  functional and basis set run it), and no longer ask a target pressure a kept
  CVOLOPT would drop; `mace convert` no longer asks fixed atoms for a
  symmetrized slab or chain MACE cannot number, and says why; answering No at
  "Apply Eckart conditions" now writes NOECKART, and a follow-up of a NOECKART
  deck defaults to No; a deck with an opt-in dispersion form names that form
  (-D2, -D3ZERO, -D3-3B, -D3ZERO-3B, as QE's run names do); `mace workflow`'s
  copy of a fully named input keeps its material id.
- GUI Submit keeps a finished Quantum ESPRESSO or LAMMPS result (the overwrite
  tick and a File History copy, as for CRYSTAL), previews another code's run
  without copying its outputs, and offers the queue `mace submit` uses (MACE's
  local queue where `auto` takes it).
- `mace build` and the Builder MCP tools: `save` stays inside the served folder
  and takes `--root`; `run` refuses `--input` for a kind that takes no
  structure; nanotube ids name their chirality; default file names follow the
  GUI's; a refusal never ends in a traceback.
- The Builder's GUI Rebuild compares with the saved file, reads a reopened
  file's build record, and counts atoms as the dialog numbers them.
- The thermo view fits the 1280 × 800 window, its PNG/SVG/PDF footer uses real
  subscripts, and its frames load on first play.
- Saving or rebuilding a reopened built file in the GUI reads its .build.json.
- An output that mentions DOSS and prints a Fermi energy is no longer stored as
  a DOSS run.
- Folder builds of the materials database keep one material per system, record
  each run's own start and end dates, infer the lineage of properties runs, and
  fill the run's code version and method; QE and LAMMPS outputs enter the
  database through `mace analyze --extract-properties` and Update from Folder,
  where a LAMMPS run without its data file is skipped with that reason instead
  of stopping the build.
- A job's completion step drains held work only in the databases of its own MACE
  install (a test or second install no longer submits another install's held
  jobs).
- CRYSTAL job scripts keep FREQINFO.DAT and HESSFREQ.DAT and stage FREQINFO.DAT
  for a restart, so a FREQ run cut by its walltime can restart (FREQCALC
  RESTART).
- On MSU's HPCC the completion step loads the SciPy-bundle module
  (`SciPy-bundle/2023.07-gfbf-2023a`; numpy no longer comes from ~/.local), and
  stops with a message naming `[modules] python` when numpy is missing.
- UFF bond orders no longer depend on the neighbor search's order (conjugated
  chains such as polyacetylene).
- `mace recover` goes on with the next calculation when a code's recovery table
  cannot be loaded; looking up CRYSTAL's code no longer imports the properties
  tools.
- `mace convert` writes the LEVSHIFT, HISTDIIS and BIPOSIZE/EXCHSIZE answers it
  asks for; carrier-concentration and band-edge results stored before 1.2.0 are
  offered re-extraction; MSD and QHA report 298.15 K values beside the 300 K
  ones.
- A LAMMPS MD follow-up draws its own random seed instead of repeating the
  parent's; follow-ups record their parent run in the sidecar; pw.x inputs with
  blank-separated namelist values are read; a charge MACE wrote is no longer
  listed as unvalidated; a value typed in the GUI's display unit is written as
  typed; a QE follow-up shows the parent's cutoff and mesh as the matching
  choices; the Explorer shows formula, atoms and space group for .pwi, .pwo,
  .lmp and .lammpstrj files.
- A LAMMPS follow-up's banner names a tolerance that matches no tier in one
  line.
- GUI Submit and Run on This Node take a folder's inputs as `mace submit` does,
  so a LAMMPS log or a backup copy is no longer taken as an input.
- The QE defaults banner names MACE (not the manual) as the source of the HSE06
  and D3(BJ) defaults; the Builder's nanowire name prefill follows the wire's
  direction; the MSER options' help says what they apply to.
- A Builder kind grayed because a package was missing becomes available once the
  package is installed, without restarting `mace gui`.
- A packing kind's build record names the Packmol version its wheel installed,
  not "unknown".
- File › Export Structure › Quantum ESPRESSO Input and LAMMPS Input open
  Calculation Setup with that code; the Explorer's Submit… works on .pwi and
  .lmp inputs.
- The command search's Color Theme list previews a theme under the pointer only
  once the pointer moves; a list drawn under a resting pointer (Chromium)
  previewed the theme under it.
- The workflow builder's later SCF steps offer the Method type (Hartree-Fock or
  DFT, with their groups), the D3 form, gCP, GUESSP restart and direct SCF as
  Calculation Setup's follow-up does, and write what the interactive planner
  writes for the same answers.
- MACE reads CRYSTAL17 outputs as it reads CRYSTAL23's: an ECH3/POT3 run is
  recognized by its timing lines, no crystallographic cell is read from a row
  cut at the 5000th character, a FREQ run stores its dielectric constants and a
  QHA run its Grüneisen table; values CRYSTAL17 does not print are left out, not
  guessed.
- A band structure and a DOS computed from the same run pair in the GUI and in
  `mace plotting` even when they are in unrelated folders; transport and
  normal-mode plots are drawn from the database when the files are gone; layer,
  rod and point groups show for 2D, 1D and 0D materials instead of space group
  1, and a molecule file without a cell shows its point group; phonon runs read
  "Phonon bands (FREQ)".
- An OPT2 or OPT3 workflow step no longer stops with a TypeError when the
  material has a stored OPT run without an input deck (a run recorded from its
  output alone).
- `copy_dependencies.py` reported 'All dependencies successfully copied' and
  exited 0 when the target folder did not exist or a copy failed; it now names
  the missing folder and exits 1.
- A protein mmCIF (from the PDB or AlphaFold DB) opens in the GUI, and a Builder
  result with chain and residue names keeps them when it is saved, written with
  `--out` or rebuilt, so the biomolecule kinds run on it again.

- The command palette runs Cut, Copy, Paste, Undo and Redo on the structure
  again, and large files are sent to the GUI without reading them into memory.
- At a 1024-px window the toolbar and Setup's calculation buttons fit when the
  system font is DejaVu Sans.
- The vacuum MACE reports along a cell vector no longer depends on the order of
  atoms at one height (it moved with the numpy version and the CPU): a plane of
  atoms reaches out by its largest radius.
- The frequency table is read past an IR intensity CRYSTAL prints as asterisks
  (stored as missing); the modes after it were lost.
- `mace opt2d12` ends with one sentence and writes no deck when piped answers
  run out, instead of an EOFError traceback.
- `mace database` on a file that is not a materials database says so ("<name>
  is not a MACE materials database", exit 2) instead of a traceback.
- A material registered without a source file takes the .d12 or .cif input of
  its first calculation that has one.
- `mace gui connect` no longer says it is trying another port when it has
  stopped trying.
- A `mace gui` server killed while a pool worker was starting no longer leaves
  that worker and its resource tracker running.
- MACE GUI restarts idle pool workers past 60 % of a node's CPU-time limit (a
  finite `ulimit -t` was read once and the check skipped), and names the limit
  when it stops a task.
- `mace gui` no longer starts a math-library thread per core, at every start
  and, with an MKL numpy, at the server's first linear-algebra call; those
  threads spent CPU time against a node's per-process limit.
- `mace opt2d12 --calc-type PHONOPY` no longer starts a math-library thread per
  core while it writes the displaced cells, which could exhaust a shared node's
  CPU-time limit.
- When a completion step's Python cannot import a module error recovery needs
  (PyYAML), MACE says so once, in one sentence that names the module, what stops
  working (a failed run is recorded but not fixed and resubmitted automatically)
  and the site key `[modules] python`; 1.1.6 printed a vaguer warning.
- `mace analyze phonopy` leaves the three acoustic modes at Gamma out of the
  thermal properties, so they no longer depend on the signs of their rounding
  noise.
- An input file opened as a structure has a Structure | Text switch, and View ›
  Open as Text.
- A new Plot Gallery opens at its first pane (it kept the last gallery's scroll
  and left panes undrawn).
- `mace examples path` prints only the folder, so `$(mace examples path)` works.
- A folder build on an install without ASE says which reader a run's formula
  needs, instead of leaving it unknown without a word.
- The structure view keeps the whole structure after a theme or Element Colors
  change when atom labels, a measurement, polyhedra or a pore overlay are shown,
  and Export Image draws it whole; it kept only part of the structure, and the
  export wrote the broken picture.
- On a machine whose temporary folder is reached through a symbolic link, the
  workflow builder's Review works; it failed for every chain ("… is not in the
  subpath of …").
- Choosing another calculation in Setup keeps the settings that still apply (a
  changed Functional or Dimensionality went back to its default) and names what
  does not apply in a message with Undo.
- With Reduce motion on, the first structure of a session fits the 3D view; it
  could overflow the view or fill only part of it.
- The run card's table no longer runs past the Inspector; the energy without
  D3/gCP/SRB has a row of its own.
- A structure opens faster: the check of its setting rows' symmetry operators is
  about 14 times faster (16-atom diamond cell: 6 ms instead of 83 ms).
- `mace run --track` says which input could not be recorded and why, and the
  summary repeats it with the command that records it afterwards.
- After an untracked run that did not complete, `mace run` advises Update from
  Folder only when a folder build would record the run.
- A tracked run stopped at its timeout keeps its partial output on its row.
- Update from Folder records a hand-written Quantum ESPRESSO run whose
  pseudopotential files are not there, noted as not verified; `mace run` and
  `mace submit` still refuse it.
- Update from Folder records a failed LAMMPS run that has no run record from its
  input and data file, and says which file is missing when it cannot.
- Update from Folder says how many compressed outputs (.xz) it skipped and how
  to unpack them.
- Quantum ESPRESSO and LAMMPS materials are stored with the reduced formula (the
  cell's in `cell_formula`) and the dimensionality the run declared, on every
  route.
- A magnetic Quantum ESPRESSO cell stores the group of its spin arrangement (NiO
  AFM: R-3m).
- A hybrid Quantum ESPRESSO run's SCF cycles count its outer EXX iterations; the
  last inner loop's cycles are kept beside them.
- A Quantum ESPRESSO chain's stress note names its cross-section.
- A Quantum ESPRESSO gap below 0.1 meV is stored as 0, with a note; a single
  point stores no relaxation history.
- A LAMMPS run under a second stores its loop time as its wall time.
- An MD run's E_tot drift is taken over the rows the means use, with a note
  under a thermostat.
- A plot's open menu or options popover now closes when another document is
  shown.
- A 2D map's range in Plot options is a line of text with its unit as markup, no
  longer an upper-cased heading.
- When CRYSTAL wrote no Fermi level, the band plot says where E_F comes from in
  two short sentences on a line of its own; the full reason is in its tooltip.
- Plot options lists read Settings: X and Average of xx, yy, zz; their boxes
  take the column's width.
- Copy CLI Command of a COOP or COHP plot writes mace plotting --coop with the
  run's file and quantity; it used the document's title.
- A plot's SVG keeps real quotes in its font lists, so drawing programs match
  the named fonts.
- Traces ▾ of a COOP plot no longer offers DOS options, and Band style is grayed
  on a spin-polarized band plot with the reason.
- With Units ▾ at Ha, meV, kJ/mol or kcal/mol, the energy window and the Fermi
  shift are shown and typed in that unit.
- ⋯ Plot Options puts the zoom boxes under Zoom; Reference ▾'s choices are no
  longer cut.
- Background › Custom… and Color pair › Custom… open the color picker.
- A band plot with no run output beside it says No Brillouin zone in a sentence
  of its own.
- Settings › ML potentials says how to set up an ML environment for a model that
  needs one.
- Settings › Appearance › UI scale offers 80 to 150 %, the range of View › Zoom
  UI, so a scale set there is shown.
- With two editor groups, the status bar described the left group's structure
  while the right group had the focus.
- When the MACE server could not be reached, menus and views showed the
  browser's error with an internal address, or nothing; the page now says once
  that the server is not reachable and nothing was changed, shows the banner at
  once, keeps the open document, and opens the view on the next click once the
  server answers. After a server restart it says Disconnected without waiting
  for a click.
- The Run card shows long values under their label, dates as 2026-01-10 17:43,
  the dimensionality as 3D (bulk), and the time left in two lines.
- Copy CLI on the Run card copied a command that does not exist (`mace check`);
  it now copies `mace analyze --convergence <file>`.
- Opening a second side panel (Export Image, Structure Analysis) left the first
  one open under it; it now closes.
- On a PBS site and with `[scheduler] backend = "none"`, the Cluster view shows
  only Storage and says once what it covers; Overview, Nodes, Will It Start? and
  Limits no longer open there to say "No SLURM on this machine (sinfo not
  found)".
- The Cluster view's Storage tab heads an NFS home quota (`server:/home` in
  `quota`) Home, not Other, and `mace cluster quota` types it Home.
- The Job view says "1 core on 1 node" and leaves out SLURM's "None" and
  "(null)" reasons; a queued job's output in the served folder reads "Not
  written yet", not "Outside the folders this GUI may open".
- `mace next --list` lists the kinds another code's run cannot reach in one line
  per cause ("After an SP in CRYSTAL: …", "From a finished CRYSTAL run only:
  …"); `--json` rows gain `group`.
- `mace next` on a compressed output says to unpack it first (`xz -d`).
- `mace site check` finds a CRYSTAL or Quantum ESPRESSO module the module system
  lists under its full name, and names each code with what it found or why not;
  `mace codes` says which version MACE assumes when none is found.
- `mace site` lists a settings table only when you set a key in it, and the
  account line no longer gives a name and "not determined yet" at once.
- `mace site set` on an unknown key names the three nearest keys instead of
  every key; `mace site`, `mace site check`, `mace codes` and `mace next --list`
  wrap to the terminal.
- Quantum ESPRESSO's libxc functionals give no "not validated" note on a QE
  newer than 7.4.1, as the other functionals.
- LAMMPS's supercell rule no longer adds a copy for a ratio a millionth above an
  integer (hBN at supercell_stretch 1.0: 4 × 4, was 5 × 5).
- `mace monitor`'s dashboard names its rows Runs, Queue, Files, Last 24 h and
  Performance, counts failed runs, shows the time without microseconds and fits
  80 columns.
- A wrong argument to `mace monitor` names `mace monitor`, not the script.
- The queue manager's start-up and log lines ("Error recovery enabled", "Queue
  locking enabled", "Enhanced QM: …", the recovery attempts) appear only in a
  job's completion step; a command you run does not print them.
- Without PyYAML, a command that tracks runs says error recovery is off for this
  run; a job's completion step still says for this completion step.
- `mace cluster` names its limits ("limits: 520 running, 1,000 submitted"),
  prints fairshare once to two decimals, says "1 core on 1 node", and gives
  SLURM's pending reason only when there is one.
- A job the completion step submits at its own end says "Queued: submitted at
  the end of this step", not "queue budget full"; `mace workflow --status` and
  `mace monitor --status` read the queue fresh.
- `mace workflow --quick-start --cif-dir ./cifs` (a relative folder, the help's
  own example) works; a CIF the plan lists that is missing is named.
- `mace engine` without `--material-id` shows every material's summary; an
  unknown material is one sentence.
- `mace recover`, `mace engine`, `mace workflow` name themselves in their
  errors; `mace workflow` alone prints its help.
- `mace recover` no longer repeats the recovery engine's log lines between its
  own; `mace recover` with no tracked database answers in the form "mace
  recover: no materials.db in ...; nothing to recover."
- A folder build's closing lines agree: "could not be read" counts the outputs
  nothing was extracted from, recorded failed runs are said after the new count,
  and their materials are counted.
- With `--relative-paths` the band and DOS files a run's analysis read are
  recorded relative to the database's folder.
- A wrong argument to `mace analyze --extract-properties` names that command,
  not an internal script.
- The Modes tab's IR and Raman strip has a wavenumber axis; its columns read IR
  (km/mol) and Raman (arb. units); translations and rotations show no activity.
- Inspector › Mode's True size sentence reads across the section.
- Structure Analysis shows its command line on a row of its own with a Copy
  button, keeps each label beside its box and names every field for screen
  readers; the radiation reads Cu Kα; a measured pattern is chosen with Choose
  File….
- A volume's slice map uses a robust color range (a density in log₁₀), so a
  plane through an atom shows its structure; its toolbar shows on hover.
- An insulator whose valence top on the band path lies a little above CRYSTAL's
  Fermi level (hBN at K) is no longer drawn as a metal: Band style Auto decides
  by the run's electron count, and when Overlay is drawn its dashed line has a
  legend entry.
- The DOS or COOP panel beside a band structure labels its ticks with a true
  minus, keeps them horizontal (at most three in a narrow panel) and shows its
  0; one spin shown alone is drawn on a positive axis.
- COOP and COHP legends head the curves Interactions; a run whose α and β curves
  are the same draws them once with one line α = β (non-magnetic); otherwise the
  spin keys are line styles in the curve's own color, and the legend sits
  outside the frame.
- Band and DOS axes print plain numbers (−5000 meV) and powers of ten on a log
  DOS axis, never SI prefixes (10k, 100μ).
- With Units at Ha, meV, kJ/mol or kcal/mol the DOS axis reads states per that
  unit.
- Publication and Presentation figures get the margins their larger text needs;
  the DOS smoothing note and a phonon DOS's no-data note sit under the DOS axis
  title.
- A DOS projection keeps its color in the light and dark themes.
- Builder panels: labels wrap instead of being cut; one prompt rule (Enter …,
  Choose …); the MLIP pre-screen names its model's force threshold and step
  count; Build Crystal's refusals name their field and the preview says when the
  values are refused; Reduce Symmetry's rows are whole.
- Builder jobs: MLIP zeros print as 0, one count of screened candidates, no
  second Rank on a ranked result, Create All (N), Build record rows as
  sentences.
- `mace build run KIND --help` says what each off switch does; an unknown kind
  names the nearest ones instead of all.
- The Builder's MCP refusals name the tools' arguments (`tube_m`, `db`, `path`)
  instead of flags and dotted keys.
- A build record (`.build.json`) and a run record (`.mace.json`) open indented,
  the build record with Show Build Record (the bottom Build tab); they showed
  one unwrapped line and Open in Setup.
- A dropped Quantum ESPRESSO or LAMMPS file says it opens from the Explorer (it
  said MACE can't open it), the welcome text says the same, and a dropped .d12's
  tab carries the d12 chip, not CIF.
- Open as Text is available for a LAMMPS dump; Volume Difference no longer fills
  its second volume with an unrelated cube; the dialog for leaving a special
  position starts with its sentence, capitalized; About opens with the focus on
  its button; the View-along button shows an eye and says what a click offers.
- Quantum ESPRESSO: Enter after the GGA functional category takes PBE (it took
  BLYP and wrote it beside PBE pseudopotentials) and after meta-GGA r2SCAN.
- A detected dimensionality is no longer saved in
  `qe_options.json`/`lammps_options.json`, so a later `--batch` run no longer
  writes a slab as a crystal.
- Quantum ESPRESSO: the per-site starting magnetization is asked before the
  uniform value, with the structure's sites named.
- Ctrl-C at a question ends `mace` with one line, `mace <command>: canceled.`,
  instead of a traceback (status 130 as before).
- An unknown command is named in one sentence with the nearest commands (`mace:
  unknown command 'convrt'. Did you mean convert or recover? ...`).
- `mace help --help` lists every command of each group; `mace --no-banner
  credits` prints the credits; `mace version` names the codes this installation
  runs.
- mace's help pages no longer name script paths or flags they do not list; `mace
  analyze --help` lists `symmetry FILE`.
- `mace <command> --help` pages fit in 79 columns.
- Property rows are listed in one order on every page and in `mace database
  --action properties`; the Lattice group reads a, b, c, α, β, γ.
- Compare shows one row per quantity, converts a value stored in the other unit,
  and prints a non-magnetic run's magnetization as 0.
- Compare's columns name their run's material, type, code and method and which
  cell their rows are of; runs of different methods show one line in place of
  their energies.
- `mace database --action compare --calcs` fits 100 columns for three runs, with
  whole ids in a legend.
- A failure class, a calculation type and a phonon or slab XFAC run's plots are
  named in words on the Database pages.
- The structure panel of a cube found beside several SCF runs uses the
  properties run that wrote it.
- Labels: Metallic (BAND.DAT); a stress tensor says its sign; units K⁻¹, Ha, s;
  an electronic ZT is an upper bound; an MD run's averages keep their digits.
- `mace mcp --list-tools` fits the terminal (piped output unchanged) and tags
  only a site's own plugins; `mace mcp --help` has MACE's help form.
- A piped `mace convert`, `mace opt2d12` or `mace opt2d3` run in which a
  question refused an answer writes nothing and ends with exit status 2, naming
  each refused answer.
- GUI Setup, Options file: the Load… and Save… message is on its own line under
  the buttons and is scrolled into view.
- Submit and Run on This Node: the note beside the button names it by its label
  ("Nothing runs until you click Run 1 input.").
- Submit is disabled, with the reason, when the chosen queue cannot take jobs on
  this machine (MACE's local queue on a login node).
- Submit no longer offers CRYSTAL's workflows for Quantum ESPRESSO and LAMMPS
  inputs, and shows a refusal in the command's own words without "[ERROR]
  Error:".
- Submit for another code's inputs shows none of CRYSTAL's job sizes and node
  types, and its Check checks that code only.
- Submit's Scratch directory box shows its default whole.
- Open as Text shows the live chip and Follow (tail) only for a run's output or
  log that is still being written, and drops the chip when the run ends.
- The page's tunnel line is empty when no login host is known; the terminal's
  hint keeps its placeholder.
- A file the Explorer does not list says why: below the four folder levels it
  lists (with File › Open Folder…), does not exist, or a kind MACE does not
  open; a workflow's step files open from the Workflow and Job views at any
  depth, a step's output as its run; an open during the first listing waits for
  it.
- A file's chip reads the same in the Explorer, its tab, Open Editors, Recent
  and the status bar; the Explorer's counts no longer change after the first
  paint.
- The Explorer's footer counts what a filter shows ("2 of 86 files"); an empty
  folder says "This folder has no files MACE opens." without empty chips;
  middle-cut names have no gap.
- A request that cannot reach the server says "The MACE server is not reachable.
  Nothing was changed." once.
- A style or atom color that cannot apply says why in its grayed option's
  tooltip, in one sentence; the paragraph under Inspector › Rendering › Style
  that listed them is gone.
- Inspector › Range reads how many atoms the view drew and how many the cell
  holds ("27 atoms drawn (8 in the cell)"); the Cell and Symmetry buttons line
  up from the left.
- The camera refits after Show Polyhedra, after Orthographic / Perspective, and
  when a structure with chain and residue names opens (framed on its atoms).
- Export Image draws the axis triad whole, with its letters, at the picture's
  lower left at every size; an SVG export can include the triad.
- Print patterns › Every element hatches the whole sphere.
- The status bar's hovered-atom readout clears after an edit.
- The Orbit readout shows one angle; Measure says how to start another
  measurement; Lasso and Orbit have their own cursors; a Lasso click on empty
  space clears the selection; the Move by and Rotate panels keep clear of the
  gizmo and the Rotate wheels stay inside the view; Rotate › View says it turns
  about the view's center.
- On a short window the volume document scrolls and its slice map no longer
  covers the 3D view.
- A database build keeps the runs of one magnetic study in one material instead
  of splitting them by the space group each ordering leaves.
- The workflow planner no longer asks CRYSTAL's CIF conversion questions or
  prints CRYSTAL's method for a first step another code runs (MD in LAMMPS).
- The planner's OPT put before a FREQ (its geometry from another code or an MD
  run) gets the FREQ's job size, walltime and excluded nodes, as a spec's does.
- `mace workflow --spec FILE` names each step's code and says what each link
  between codes hands on; a job script without an account line says so.
- A refused link's fix is its own sentence: '<reason>. Fix: add SP@crystal
  before BAND_3'.
- The planner asks a link's questions right after the step they belong to, names
  Quantum ESPRESSO in full and asks the MD supercell question as yes or no
  (default: stop).
- After a LAMMPS MD run whose supercell question is still open, Quantum
  ESPRESSO's `--explain-defaults` and form no longer say the functional,
  dispersion and spin come from the parent.
- `mace next --overwrite` no longer replaces the finished parent run's own
  input; it stops and points to `--output-dir DIR`.
- GUI Setup's Options file no longer saves the detected dimensionality, so it
  matches `--save-options`.
- `mace convert --code qe|lammps` and `mace next` with piped answers write
  nothing and end with status 2 when an answer is refused.
- The Quantum ESPRESSO net-charge refusal names the flag `--qe-cell input`.
- A workflow step's own CRYSTAL method in `overrides` after another code's step
  is the method the step records (it recorded CRYSTAL's default), and a DFT grid
  alone no longer replaces the carried method.
- `mace examples hydrate --force` on a copy made by `mace examples copy` says
  there is nothing to rewrite.
- `mace plotting --cube`, `--diff` and `--orbitals` refuse the isosurface view
  in one line when scikit-image is not installed, instead of writing an empty
  box; `--view slice` works without it. scikit-image is listed in
  requirements-optional.txt.
- `mace plotting --freq FILE --format png` says once that the vibration view is
  written as HTML (or `--gif`).
- `mace plotting --cube FILE` draws only the files given; the difference against
  the PATO cube is `--diff`.
- `mace plotting --band` says how many of the file's bands fall in the energy
  window.
- `mace plotting --help` and its argparse help say that `--e-lower` and
  `--e-upper` are in eV whatever `--units` is.
- `mace plotting --structure` writes the format `--format` asks for (SVG and PNG
  by default), draws a coordination-number legend with `--color-by-coord`, and
  no longer draws bonds that end at the supercell's edge.
- `mace plotting --band --backend matplotlib` no longer labels the energy axis E
  − E_F for a band file whose Fermi level is not known.
- The Jobs tab keeps each job on one line with icon actions and fits a 1280 px
  window with the side panels open (Input, CPUs and Reason or Node move into
  tooltips there); its column "Deck" reads "Input"; a job you submit from this
  window shows at once.
- The optimization document keeps a 280 px 3D view at 1280x800 and wraps the
  legend's cell line instead of cutting it.
- The Inspector's formula has real subscripts; a protein gets no slab hint.
- The Explorer's file list is one Tab stop.
- Tools › Compare Two Structures… shows its page with lists A and B and a way
  back to the document.
- A phonon run's .PHONBANDS.DAT or .PHONDOS.DAT points to its .f25 and offers to
  open it.
- A Builder candidate or a build record's parent below four folder levels opens;
  a workflow database opened by its path is titled by its workflow.
- Supercell and Transform Cell keep each atom's names and magnetic moment; where
  atoms merge with different values the step says which were dropped, as Reduce
  Symmetry does.
- The Atoms table's coordinate headers name their unit: x, y, z for fractions,
  (Å) for Cartesian and non-periodic directions.
- Biomolecule switches report their state to screen readers; Edit Cell's two
  choices are one group ("Keep Cartesian positions"); the empty Trash is a
  sentence; the Trash says "Emptied after 7 days, at start".
- Transform Cell's Cell choice is a 2 × 2 grid; "Read this file as…" stays on
  one line.
- Export Animation names a trajectory's frames, and gives small files in kB.
- Copy Diagnostics keeps "crystal on PATH" when the served folder is named
  crystal.
- Calculate Bonds shows "Drawn atoms only" whole; Report a Problem's link uses
  the app's link color; Update MACE says "No release found." and, like the
  Tunnel dialog, focuses its first control.
- GUI Setup at a slab, chain or molecule CIF previews the deck the converter
  writes, the one Save's printed command writes; where the converter refuses the
  file, the preview shows and Save writes the cell without symmetry (P1), with
  one line saying why.
- The Wulff nanoparticle builder asks for a surface energy in one sentence,
  "Enter at least one surface energy", in the Builder pane, under a facet and in
  `mace build run`.
- `mace mcp --read-only` offers the Builder's report kinds (special positions,
  topology identification, secondary structure, 2D depiction) through
  `builder_report`.
- MCP `job_cancel`'s preview names only your own jobs, and every other id with
  the reason it cannot be canceled.
- `mace workflow --interactive` names the MD supercell's size in its question,
  for example "Run CRYSTAL on the MD supercell (216 atoms)? [y/N]".
- `mace workflow --interactive` says a refused piped answer and writes nothing
  when the refusal comes before a CRYSTAL step's Expert sample after another
  code's step; before, it ended with exit status 2 and no reason.
- `mace database --action history --operation compare --version N --version2 M`
  compares two snapshots (the top-level --version took the flag since 1.1.6).
- `mace database ... --action A ... --help` (or -h) prints A's page in any
  order.
- `mace database`'s line naming a workflow's database wraps to the terminal.
- The ELASTIC 3D surfaces open with the whole surface and its axis titles in
  view, in a short or a tall window.
- Results documents write units and small numbers as the rest of the page does
  (TPa⁻¹, 1.9 × 10⁻⁴), never cut a tile's label or number, and say in their note
  what they show.
- Run Analysis prints powers of ten on its log axes (no 100µ, 1n), draws no
  empty axes under Tracked, shows SCF cycle counts in a neutral color, keeps the
  SCF legend beside the two panels in a narrow card, and its view strip (like a
  results document's) is a segmented control in the interface font.
- The Frames view shows the mace animate command on one line under the player.
- A CPHF results document shows CRYSTAL's own ε∞ and n even when MACE does not
  complete the printed tensor, and its index ellipsoid's ticks follow the theme.
- The QHA results document shows the thermal expansion the Material page stores
  (CRYSTAL's Grüneisen table at 300 K) in its tile, table, export and α(T) plot,
  writes it as 4.31 × 10⁻⁷ K⁻¹, and draws V(T) and B(T) as the printed points.
- In a narrow window or at a large UI scale the toolbar no longer scrolls
  sideways or loses Clean… and Setup: groups that do not fit move into ⋯ (More
  tools), and the menu bar and status bar keep their important items in view.
- The bottom panel's tab strip has ⋯ (All tabs) to reach every tab when they do
  not fit.
- Dialogs and the command search follow the UI scale and stay inside the window.
- Open Editors shows whole rows.
- A notice's action is never cut.
- The Jobs tab also follows a Run on This Node when it ends.
- `mace plotting --band` (plotly) labels a lone band file whose Fermi level is
  not known "Energy (eV), E_F not known" and draws no E_F line, as the
  matplotlib figure does.
- The activity bar and the explorer's Recent rows are one Tab stop each (arrow
  keys move inside).
- The read-only banner of a run's Atoms, Coordination and Measurements panels
  names CRYSTAL's POINT for a restart.
- The sign-in page uses MACE's colors (light and dark), its logo, one sentence,
  the box, the button and the error under the box; "Where is my link?" holds the
  terminal lines.
- The Tasks tab lists Setup's questions, the Builder's preview and Find in a
  text file once they have run 2 s, or when they fail (with the error); a
  running task's time counts up.
- A 404 from the GUI server says its sentence without "not found:".
- A SLAB deck in any of CRYSTAL's 80 layer groups is read as every atom of its
  cell: the viewer, `mace preopt`, `mace calc`, the deck's formula and a run's
  material before its output exists no longer need the run's output.
- Without ase, MACE registers a deck that lists every atom, or holds one
  element, with its formula (CH, not C2H2; C, not C96); 1.1.6 stored the
  atom-line formula. Any other deck keeps the formula it had and MACE says it
  can be wrong: install ase for the right one. The fresh-database tool
  (`create_fresh_database.py`) stores the deck's formula instead of
  `Material_<n>elements` where it can be sure of it.
- The interactive workflow planner reads magnetic CIF files (`.mcif`) in its
  input folder, as `mace convert` and workflow files do.
- Batch Setup for Quantum ESPRESSO and LAMMPS writes two CIFs that share a name
  as two inputs (`NiO_A`, `NiO_B`) instead of refusing them.
- Batch Setup no longer shows a run as next in a workflow because another file
  of that name is in the workflow's plan; a plan's decks are matched by their
  paths.
- Batch Setup's Preview says "same as the default deck" for an unchanged deck,
  and its row buttons stay inside the pane.
- `mace database --filter` no longer warns that no material stores a name it
  matches (`band_gap`), and `--units` takes a Key result's display name or
  family name (`band_gap:meV`, `gap:meV`).
- The status bar reads View for the Cluster view and a job's details, and Saved
  for Run Analysis, never Unsaved.
- Two open databases no longer read alike: a database in a subfolder is titled
  by its folder (suite/materials.db).
- A Problems row from Calculation Setup names its document (Setup: Si_sp.out).
- `mace workflow --resume` and `--process` no longer erase a refusal a step
  stored on the row it ran from (only the three processed marks are written
  back).
- An organized submission (`manager.py --organize --submit-file`) no longer
  writes over a deck copied there from another input; it is refused with both
  paths and exits 2.
- The MCP magnetic write asks before it replaces an ordering written before.
- A plotting failure line names its file once.
- Settings' Custom number of days is grayed while it is off, and its label is
  readable.
- The Build tab of a material not saved from the Builder says so in neutral
  words.
- Transport quantities with long names get a short y-axis title, in the GUI and
  on the command line.
- An IR or Raman spectrum whose drawn curve is zero says so, in the GUI and on
  the command line.
- A transport plot's Atoms tab finds the run of an upper-case `.DAT` file.
- Recent no longer calls an existing file in a deep folder Missing.
- The Magnetic style colors a magnetic CIF by its moments.
- Calculation pages give the gap source and the Fermi notes in words.
- Effective masses show their unit as mₑ.
- The keymap, Quick Open, History, Update Database, the headings and the status
  bar have their screen-reader roles.
- An optimization view's axis triad stays on its 3D view.
- Setup: a FREQ after an SP with Loose SCF tolerances loads, with "Reset for
  FREQ: SCF tolerances (Loose is not offered here)."; it stopped at "Asking mace
  convert for its defaults".
- Setup: Quantum ESPRESSO's order changed to one without "Search in" no longer
  refuses the old cell; Custom shows Starting moments in Basic; the footer gives
  the CLI's reason when no deck was written.
- Setup, Batch Setup and New Workflow: default and grayed lines are readable in
  Catppuccin Latte; grayed buttons say why to screen readers; the orderings list
  spans its row.
- New Workflow: the review says in one sentence why the later steps could not be
  previewed, and Submit is grayed when it would send no job.
- `mace gui` no longer prints a traceback when stopped with SIGTERM on
  Python 3.11.
- A long menu opens its list inside the window (Setup and the forms built the
  same way).
- A Builder job that crashes now reports its last error line instead of only an
  exit code.
- A queue sweep no longer turns a completed job back to running.
- The optional CI jobs use all four CPUs and three shards.

### Testing

- CI runs the regression suite in parallel, each test file running whole on one
  worker (pytest-xdist, `-n auto --dist loadfile`), on Ubuntu 24.04;
  `requirements-test.txt` adds `pytest-xdist`.
- A golden harness (`tests/corpus_golden/run.py`) records what 1.1.6 produces,
  case by case, so each 1.2.0 change can show that only its listed cases differ.
- A startup-import guard fails when `mace --help` starts importing a heavy
  package (ase, scipy, phonopy, plotly, matplotlib, torch, pandas, pyarrow and
  others) or a module that is not in its baseline.
- New tests share `tests/helpers.py` (a `mace_cli` runner with a clean
  environment, the `test/` corpus locator, synthetic CRYSTAL output builders
  checked against real outputs) and the `isolated_dir` fixture.
- A ratchet test fails a new test that reads, by name, its `tmp_path`'s parent
  or pytest's basetemp, where other tests' folders are.
- Golden items record what the 1.2.0 base produces, case by case: item 1 the decks
  `mace convert` writes for every corpus and suite CIF (defaults), for the
  7 templates and 9 example configs on one 3D, 2D, 1D and 0D CIF, and with the
  slab and molecule configs on every corpus slab and molecule CIF; item 2 the
  decks `mace opt2d12` writes from every corpus and suite OPT/SP output for its
  eight calculation types, PHONOPY's displaced set included; item 3 the decks
  `mace opt2d3` writes (BAND in four k-path modes, DOSS, TRANSPORT at each k
  preset, CHARGE+POTENTIAL and ORBITALS); item 4 the job scripts `mace submit`,
  `mace submit --array` and `mace run` write for every calculation type on five
  site setups; item 5 the plan, job scripts and first-step decks
  `mace workflow --spec --write-plan` gives each workflow template for a CIF
  and a deck start; item 6 the extraction of every corpus and suite output and
  a fresh `materials.db` built from each folder, with the derived-property
  provenance rows; items 7 and 8 how every corpus and suite file is classified
  (calculation type, bucket, error class, convergence facts) and the material
  id each of the four naming rules gives it; items 9 and 10 the questions
  Calculation Setup, the batch prepare and the workflow builder ask the CLI
  along the recorded answer routes, with the answers and decks, and the Setup schema tables; item 11 the verdict
  of every dimensionality detector on every corpus and suite output, deck and
  CIF; item 12 what every k-point function gives on the corpus, the suite and
  fixed grids, the transport mesh notes and Fermi levels included; item 13 the
  final structure each of the five output readers gives for every corpus and
  suite output.
- Golden item 16 records what the workflow engine writes after each step
  completes (decks, staged wavefunctions, step folders, job scripts and
  submissions) for every workflow template and for sequences that reach every
  follow-up type, from a 3D, 2D, 1D and 0D start; golden item 17 records, bit
  for bit (the DOS analysis summary to 9 decimals), the band and DOS arrays every
  reader and the GUI's band and DOS data give for each BAND and DOSS file
  (BAND.DAT, DOSS.DAT and fort.25).
- A test resumes workflow folders written by MACE 1.1.6 (every template, from a
  CIF and a deck start) with the current engine, and re-checks 1.1.6 workflow
  specs.
- Seven GUI tests no longer fail on a busy machine: the polyhedra draw and the
  output-index timing checks keep their strict budgets only with
  `MACE_GUI_BENCH=1` and a loose one otherwise; the linked-cameras check uses
  the harness's default wait; the builder check waits until "This structure"
  is enabled; the ML check replaces a run only after the model has loaded; the
  editor check counts only edit requests; and the profile check waits for the
  inspector's override marker.
- The golden records keep why `mace opt2d3` refused a deck, and the extraction
  records name the numerics they were captured with (numpy 1.x built on MKL),
  so a numpy upgrade skips those cases by name instead of failing them.
  PHONOPY's displaced coordinates are recorded to 9 decimals, so the math
  library numpy is built on no longer changes them.
- The volume color bar no longer carries literal fallback colors (a token check
  forbids them); every theme defines its colors, so nothing changes on screen.
- The sodalite pocket-tiling browser test is skipped when ase is not installed,
  instead of failing.
- Golden item 21 records `mace recover --prepare-only`'s files and commands for
  the corpus failure outputs.
- A test drives the generated prompts of the development fake codes and checks
  they give the same values as the command-line flags; the surface-parity check
  now compares the GUI's Setup form.
- Tests for a plain-functional OPT's total energy (the last point), the Fermi
  placeholder tolerance and the M10 adapter's private folder; golden items 6
  and 18 keep 9 significant digits for the intrinsic carrier concentration (of
  a 3D, 2D or 1D cell) and the cell size.
- `tests/test_phonon_high_symmetry_text.py`; D58-G1-grid's interactive, Setup
  and builder cases.
- `tests/test_ps_bootstrap.py` (launch conditions) and the
  no-guarded-`mace`-import ratchet (rule 6 of `test_no_cross_contamination.py`).
- `tests/test_recovery_injection.py`: a failure injected for every recovery
  handler through the job callback and fake SLURM.
- End-to-end test of a CRYSTAL OPT handing its structure to a development fake
  code through fake SLURM and a temporary database.
- End-to-end tests of a CRYSTAL OPT feeding development fake MD and MC codes,
  and an MD frame feeding a CRYSTAL SP, stored only through the existing tables.
- The golden harness reports a case whose child was killed by a signal as an
  error, never as changed, and never writes it as the golden.
- Unit tests of the golden rounding that keeps 9 significant digits (a bare
  pair, a pair inside a JSON string and a properties row).
- About 100 test files import the CRYSTAL deck generators from
  `mace.codes.crystal.d12`/`d3` instead of by their old bare names.
- The rest of the test files, and the golden harness where it imports from its
  own tree, import the CRYSTAL deck generators from
  `mace.codes.crystal.d12`/`d3` instead of putting the old
  `Crystal_d12`/`Crystal_d3` folders on `sys.path`; the session-wide paths in
  `tests/conftest.py` and the harness stay until P3M-B decides.
- A parity test checks LAMMPS's UFF energies (per term and in total), forces and
  3D pressure on real LAMMPS outputs against `mace calc`'s UFF on the same
  structures, to 1e-11 eV, 1e-10 eV/Å and 1e-10 GPa once the two kcal/mol
  constants (MACE's CODATA 2018, ASE's CODATA 2014; 7.9e-9 relative) and
  LAMMPS's own pressure unit are matched; the one known difference, LAMMPS's
  improper sign at pyramidal group-15 centers with bond angles below 90°
  (already flagged on the run), is reproduced exactly.
- Stale tests brought to the merged tip (registry entries, tier numbers,
  `choice_groups`, `--no-band-dos`, display-unit TUI answers), the cheatsheet
  PDF count, two rule-7 limit cases, the MSER defaults agreement.
- End-to-end LAMMPS tests follow MD, minimization and single-point runs on a
  molecule, a chain, a layer and a bulk crystal from the CIF through `mace
  convert --code lammps`, `mace submit --track`, the job's completion callback,
  `materials.db` (properties, the MD thermo series and file records) and the
  GUI's Properties tab, plus a job stopped by the time limit and the refusals
  `mace convert` gives.
- An end-to-end Quantum ESPRESSO test follows a run from the CIF through `mace
  convert --code qe`, `mace submit --track`, the job's completion callback,
  `materials.db` and the GUI's Properties tab, with a follow-up SP that takes
  the finished optimization's values, a hand-written pw.x input, 1D and 2D
  cells, and a failed optimization through automatic recovery.
- The Builder's license table is checked against its source document, the
  requirements files and the code (excluded components are never imported, run
  or fetched; opt-in kinds are never a default).
- Golden items 6 and 18 compare each stored array's header exactly and its
  decoded values at 9 significant digits (near-zero noise in the final geometry
  as 0.0), so a CPU's last-bit difference no longer reads as a change (checked
  on three node types).
- CRYSTAL17 outputs of the example decks (diamond SP, OPT, FREQ, phonons, CPHF,
  elastic, EOS, QHA and its properties runs) are test data with a per-feature
  verdict.
- Optional container test clusters in `tests/docker/` with a stub CRYSTAL: SLURM
  and OpenPBS on Docker (`MACE_DOCKER_TESTS=1`), SLURM in user
  space on Singularity (`MACE_SINGULARITY_TESTS=1`, `MACE_SLURM_SIF`); `python
  -m pytest -m docker tests/test_docker_clusters.py` runs them.
- CI's GUI smoke tests run in two parallel jobs, each under 20 minutes; a test
  checks that every smoke test runs in exactly one of them.
- CI's job with the optional packages runs in two parallel jobs, the corpus
  golden items with the Builder tests and every other test, since in one piece
  it passed its 90-minute timeout; a test checks that every test file runs in
  exactly one of them.
- The test suite never writes pseudopotentials into the user's data folder.
- Live end-to-end checks on SLURM and OpenPBS test clusters in Docker and on the
  local queue: a job and a two-step workflow submitted with `mace submit`,
  finished with the completion callback and stored in the database; the OpenPBS
  test outputs are recorded from a live OpenPBS 23.06.06 server, and Torque is
  covered by its documented outputs.
- Three plain CPHF outputs (bulk hBN, and MgO strained to a tetragonal and to an
  orthorhombic cell) are test data in `tests/data/uxr2_cphf/`.

## [1.1.6] - 2026-10-23

This is the final 1.1.6. A preview of this release was tagged `v1.1.6-preview` on
2026-10-17. This section lists everything since 1.1.5, the preview's changes and the fixes and
additions made after it together; coming from 1.1.5, read Upgrading first.

### Upgrading from 1.1.5

**Getting 1.1.6**

- **The first update is a `git pull`.** `mace update` is new in 1.1.6, so a
  1.1.5 checkout cannot run it. Update each 1.1.5 checkout (your computer
  and the cluster) by hand once: `git -C <MACE folder> pull`, then
  `pip install -r requirements.txt` if you install into an environment. From
  then on `mace update` (and `mace update --remote` for the cluster's
  checkout) does it.
- **Update every MACE that reads your files or runs your jobs.** The job
  scripts and their completion step run the cluster's MACE, and a
  `site.toml` may be shared (a group file, one home folder used by two
  checkouts). A MACE 1.1.5 there:
  - ignores the new site.toml keys (`[resources] walltime`, `[resources]
    auto`, the per-type tables `[resources.OPT]` ...
    `[resources."CHARGE+POTENTIAL"]` and `[folders]`) with an "unknown keys
    ignored" warning, and writes its built-in walltime and the plain
    `[resources]` job size;
  - runs an ORBITALS deck (made by a 1.1.6 GUI or CLI) as a plain properties
    job: its script leaves the `.molden` files in
    `$SCRATCH/crys23/prop/<job>/`, and its completion step records the job
    as complete without checking for them. A workflow planned with 1.1.6
    whose ORBITALS step is reached by a 1.1.5 callback skips that step, and
    `mace workflow --status` shows it as blocked.

  The new `MACE_SLURM_WALLTIME` environment variable sets a default walltime
  for every job, over site.toml's: unset it if your shell sets it for
  something else.
- **New: folder settings in `mace-folder.toml`.** MACE looks for the file in
  the working folder and every parent folder below your home. One found
  there changes `mace submit` (job size, walltime and partition, within
  site.toml's `[folders]` rules), the workflow planner's offers, `mace
  plotting`, `mace opt2d12`, `mace opt2d3`, `mace convert --batch` and the
  GUI's defaults. MACE says which file it used; `MACE_FOLDER_SETTINGS=none`
  turns folder settings off. Its `[plots]` keys have `mace plotting`'s flag
  names (`style`, `spin_colors`, `dos_spin`, `dos_smooth`, `band_color`,
  `energy_window`, `backend`, ...; see docs/gui.md, "Folder settings").
- **New optional dependencies; a missing one never breaks `mace` startup.** Each is imported
  only by the command that uses it, which names what to install:
  - `mcp<3` (MIT, requirements-optional.txt) for `mace mcp --transport auto|sdk`; without it
    `mace mcp` uses its built-in transport. The CI optional job now installs it (with pydantic,
    starlette, httpx, uvicorn).
  - Zeo++ (BSD-style LBNL license; an external `network` binary, not on PyPI) for `mace analyze
    porosity --engine zeopp|both`; `MACE_ZEOPP` points at it.
  - xtb ≥ 6.7 and DFTB+ (LGPL-3.0, external programs; tblite optional), and the ML potentials
    in their own environment (`mace mlip setup`: mace-torch, orb-models 0.7.0, mattersim 1.2.5;
    ORB-v3 and MatterSim need torch ≥ 2.8 and numpy 2) for `mace calc`.
  - phonopy (`phonopy<5`, already optional) now also drives Analysis › Phonons with Phonopy…;
    the dialog says when it is missing.
  - ffmpeg on the machine running `mace gui`, for WebM and MP4 animations (GIF needs nothing
    new).

  Every ML model MACE offers allows commercial use (code and weights MIT, BSD or Apache-2.0).
  Clean and `mace preopt` still see only MACE-MPA-0 and CHGNet.
- **The bundled example suite.** `examples/suite/` (about 10 MB in the repository) holds real
  CRYSTAL23 inputs and outputs for five material archetypes, every calculation type for one
  material per dimensionality. The GUI Explorer unpacks its compressed files in place (about
  122 MB) the first time it lists the folder; on a read-only
  install use `mace examples copy DEST`.

**Job scripts and the cluster**

- **CRYSTAL job scripts changed: rewrite the ones you keep.** A job script
  MACE writes from its template now differs from 1.1.5's:
  - it copies `SCFOUT.LOG` back as `<job>.SCFOUT.LOG` (the SCF of every
    optimization point, for the GUI's SCF timeline and `mace analyze
    --scf`);
  - it copies back what a FREQ run writes: the IR and Raman spectra as
    `<job>_IRSPEC.DAT` and `<job>_RAMSPEC.DAT`, and the phonon dispersion or
    DOS as `<job>.f25`, `<job>.PHONBANDS.DAT` and `<job>.PHONDOS.DAT` (1.1.5
    left them all in scratch, so the GUI and `mace plotting --ir/--raman` had
    nothing to open);
  - it stages the parent's density matrix as `fort.20` only for a bare
    `GUESSP` record (1.1.5 also staged it for `GUESSPAT` and `GUESSPATNC`,
    atomic guesses that read no matrix);
  - it stages the matrix for the two-component restarts `GUESSPSO` and
    `GUESSPNOSO` (`<job>.f20`, or for `GUESSPSO` the job's own `<job>.f9`),
    and warns when either is outside the `TWOCOMPON` block, where CRYSTAL
    stops at input;
  - a properties script copies ORBITALS' `.molden` files back (an ORBITALS
    deck run with a 1.1.5 script leaves them in scratch);
  - its completion line carries your queue budget (below).

  Scripts you edited are left alone, and a regenerated `<job>.sh` differs
  from 1.1.5's (a diff or a copy in version control shows it). Rewrite an
  existing `<job>.sh` with `mace submit --overwrite-sh`; SOC restarts and
  ORBITALS decks need it. A workflow planned with 1.1.5 keeps the scripts
  copied at plan time: plan it again to get the new ones.

**Queue and workflows**

- **One queue budget for all your MACE jobs; work that does not fit is
  held.** MACE now keeps at most *budget = your SLURM submit limit - reserve*
  jobs queued (running and pending, each array task counted, every workflow,
  manual submission and recovery together). The limit is read from SLURM
  (`scontrol show assoc_mgr` MaxSubmitJobs and `sacctmgr` association/QOS
  MaxSubmit, the smallest); the reserve is 100 (a tenth of a limit below
  1000). On MSU HPCC (1040) that is 940. When the limit cannot be read MACE
  keeps the old 900 (950 - 50) and says so once. Set `[queue] reserve`,
  `budget` or `limit` in site.toml to change it (`mace queue status` shows
  it). A job that does not fit is **held** (a new calculation status) and
  submitted as slots free up; `mace workflow --status`, `mace monitor
  --status`, the GUI and the `--json` outputs show it as held with the
  reason.
- **`mace manager` without `--max-jobs` uses the budget** (1.1.5: 250 jobs,
  30 reserved). With `--max-jobs N` it keeps at most N minus `--reserve`
  queued, or the budget when that is smaller; `--reserve` now defaults to 0
  (was 30), so `mace manager --max-jobs 200` keeps 200 queued, not 170, and
  `--reserve` without `--max-jobs` does nothing (it says so; set `[queue]
  reserve` in site.toml instead).
- **`mace recover --yes` uses the budget too** (1.1.5: no resubmission once
  220 jobs were queued, 250 - 30). `--max-jobs N` keeps at most N minus
  `--reserve` queued; `--reserve` now defaults to 0 (was 30), and
  `--reserve` without `--max-jobs` does nothing (it says so, as `mace
  manager` does).
- **`mace queue` is no longer an alias of `mace manager`.** It takes only
  `drain` and `status`; a bare `mace queue` or any other form (`mace queue
  --status`) prints its help and exits 2, where 1.1.5 ran the manager (which
  submits the decks under the current folder). Use `mace manager`.
- **Old job scripts keep their queue line.** Jobs queued by 1.1.5 carry
  `--max-jobs 950 --reserve 50`; their completion steps keep at most the
  smaller of 900 and the new budget queued. New job scripts carry the budget
  (`--max-jobs 1040 --reserve 100` on a 1040 limit).
- **A workflow has no job limit of its own unless you set one.** New plans
  store no `max_concurrent_jobs`, and the 200 that every plan of 1.1.5 and
  earlier stored (whether or not anyone chose it) counts as not set:
  workflows share the budget. A `max_jobs` you set (spec
  `execution.max_jobs`, `mace workflow --max-jobs`, the GUI builder's "Keep
  at most N") is now a hard cap on every job of the workflow, its first step
  and each BAND/DOSS job included: what is over it is held. The 1-1000 check
  on a plan's queue `max_jobs` is gone (MSU HPCC allows 1040).
- **Earlier refused jobs resume on their own.** The first queue drain after
  the update turns rows that SLURM refused under 1.1.5 into held rows and
  submits them: a `pending` row without a job id for more than 10 minutes
  (and no job of its name queued), and a `failed` row without a job id whose
  error was a limit refusal or "SLURM submission failed", when its job script
  is still there. A workflow stalled by refused submissions continues.
- **A `mace-drain` job can appear in your queue.** When work is held and no
  MACE job is queued (the queue is full of other jobs), MACE submits one
  small job named `mace-drain` (1 core, 5 minutes, starting 15 minutes later,
  your site's account and partition) that runs `mace queue drain`. When
  squeue cannot be read (twice), it is submitted too, at most once an hour,
  so held work does not stall. There is never more than one. `[queue]
  sentinel = false` in site.toml turns it off.
- **An untracked `mace submit` over the budget asks before it uses the
  reserve.** It submits what fits, lists the rest and asks; `--yes` uses the
  reserve without asking, and without a terminal it does not. `mace submit
  --array` submits the tasks that fit as the array and holds (or lists) the
  rest instead of refusing the whole wave.
- **`mace recover` now resubmits.** 1.1.5 only wrote the fixed decks and job
  scripts and printed the commands; 1.1.6 shows the plan, asks, then applies
  the fixes and resubmits. Without a terminal (a script, a cron job, a pipe)
  the question reads the end of the input, which counts as No: nothing is
  written or submitted. Add `--yes` to resubmit unattended, or
  `--prepare-only` for 1.1.5's result. `mace recover --json` asks nothing:
  without `--yes` or `--dry-run` it exits 2 with a JSON error.
- **`mace recover` finds the workflow databases too.** Without `--db` it
  reads `materials.db` and every workflow's `.mace_context_*/materials.db`
  in the current folder (with `--dir DIR`, in that folder), where 1.1.5 read
  `./materials.db` only. Pass `--db PATH` to read one database, as before.
  Steps of a paused or canceled workflow are left alone until `mace workflow
  --resume ID`.
- **The workflow planner offers site.toml's memory as set.** A
  `mem_per_cpu` set in site.toml (or a `mace-folder.toml`) was scaled per
  calculation type (`"5G"` was offered as 4G for SP and 7G for FREQ); it is
  now offered unscaled, so a workflow planned by pressing Enter gets a
  different `--mem-per-cpu`. With no memory setting the offers are
  unchanged.
- **A workflow spec with both `settings_file` and `overrides` on one step
  is refused** (except a CIF start's first step), where 1.1.5 accepted it
  and ignored the overrides. Put the settings in one of the two.
- **Workflow steps with `new_functional` keep the parent's D3.** Add
  `"use_dispersion": false` to a step for the old behavior. An HF3C or
  HFSOL3C child of a spin-polarized parent is now UHF: name
  `"spin_polarized": false` in its config for the old closed-shell deck.
- **Output that scripts read.** `--json` commands print no banner, so stdout
  is one JSON document. A bare `mace workflow --status` prints the workflow
  list (as `--list`), not "Recent calculations". `mace status` and `mace
  monitor --status` add an ETA column and a footer with the array and
  workflow totals (`--summary` is unchanged); to fill it they ask SLURM (the
  cached `squeue` answer, plus one `sacct` when an array is listed). In a
  folder without `materials.db` they print a note and no longer create the
  file.
- **`mace submit --progress` runs its first step in a step folder.** `mace submit --progress
  TEMPLATE` (and the Submit dialog's *Then run the rest of a workflow*) copies each deck into
  `workflow_outputs/<id>/step_NNN_<TYPE>/<material>/`, with the files its job script reads (a
  `.d3` takes its `.f9`), and submits it there with a new job script; 1.1.5 submitted the decks
  in their own folder. Nothing beside the decks is written or replaced, `--overwrite-sh` does
  not apply to it, and the jobs write their `.out`, `.f9` and logs in the step folders. A deck
  whose `.out` is a finished run of its type is not run again: its row is recorded completed
  with that output and its next step is submitted at launch (1.1.5 ran the job again and
  overwrote the output). A deck changed after its `.out` was written, or whose `.out` is a
  symlink, runs again; `--rerun-finished` runs every deck. Two decks that give the same
  material name are refused before a plan is written. With `--array` the first step's job
  arrays are written in its step folder (`step_NNN_<TYPE>/.mace_arrays/`), as the later steps'
  are. `mace submit` without `--progress` (with or without `--track`) still runs the decks in
  place and still keeps an edited job script. A progression started in place by 1.1.5 still
  progresses: the completion callback of a job running in the decks' folder finds its row there
  and starts the next step in the workflow's step folders.

**Decks**

- **`mace phonopy` is part of `mace opt2d12` and `mace analyze`.** The displaced supercells
  are opt2d12's choice 8, `mace opt2d12 --out-file X.out --calc-type PHONOPY --dim 2 2 2`
  (with `--amplitude`, `--pm`, `--cry-sym`, `--keep-shrink`, `--force` as before; `--d12`
  is `--d12-file`, and the set's folder goes in `--output-dir`), and `mace phonopy collect
  DIR` is `mace analyze phonopy DIR` with the same options. `mace phonopy ...` now prints
  where it went and exits 2. The decks go through opt2d12's questions (the parent's settings
  as the defaults) and its deck writer: the set's folder and jobs are named as opt2d12 names
  a deck of the parent, with the supercell as its type (`mat_opt_ph222_PBE0_optimized/`,
  jobs `mat_opt_ph222_PBE0_optimized_disp-001`, was `phonopy_mat_opt_222/` and
  `mat_opt_ph222_disp-001`); the block-3 records come in opt2d12's order (TOLDEE with the
  tolerances, GRADCAL just before the final END), MAXCYCLE is at least 200, the title is the
  job name, `--toldee` is gone (TOLDEE is the tolerance question's, at least 10) and no
  `TEMPLATE` file is written. The `.ext` files and `phonopy_disp.yaml` are byte for byte
  1.1.5's, and a set written by 1.1.5 or the preview is analyzed as before. When the last job
  of a set ends, its completion callback runs `mace analyze phonopy` (where phonopy is
  installed).
- **BAND decks of 3D crystals follow SeeK-path by default.** For a 3D crystal, Enter at `mace
  opt2d3`'s "Select format (1-4)" is now format 4 (SeeK-path k-point vectors, title
  "SeeKPath"), and so are workflow BAND steps, the planner's Basic answer and Enter at its path
  format, quick-start and `mace submit --progress`: they still write the deck opt2d3 writes on
  Enter. Answer `1` for the high-symmetry label path. A slab or a polymer keeps the label path
  by default, the deck 1.1.5 wrote (SeeK-path's path of the corresponding 3D group doubles a
  slab's segments in a non-centrosymmetric layer group and can run a polymer's chain from Gamma
  to the next Gamma); format 4 is still there when chosen. The seekpath package is already in
  requirements.txt; without it a 3D BAND step stops with the install command, or
  `--static-kpath` (also a switch in Setup's BAND section) writes the static table path. A
  workflow planned before keeps its own BAND configuration.
- **A DOSS deck's energy points follow from an energy step.** `mace opt2d3` asks for an energy
  resolution instead of a number of points: Screening (0.2 eV), Standard (0.02 eV, Enter), Fine
  (0.005 eV), another step, or a number of points written as given (for screening many
  structures). With a step the DOSS record's second number is ceil(span / step), at least 1000
  and at most 99997 (CRYSTAL's limit: DOSS.DAT prints NPT + 2 in five digits). With every band
  (the default range) the span runs from the core levels to the highest virtual bands, so
  Standard needs tens of thousands of points (diamond 39552, where 1.1.5 wrote 10000 and the
  1.1.6 preview 1000, a 0.9 eV grid too coarse for the DOS effective masses and band-edge
  character). Above 5000 points the deck covers the energies around E_F instead, by periodic
  dimensionality, because CRYSTAL needs an energy window's bounds (BMI, BMA) in band gaps: on the
  MSU HPCC (CRYSTAL23) a 1D polyacetylene DOSS whose upper bound fell inside a band stopped with
  "double free or corruption" (with or without projections), while the same bands by index ran
  and matched the all-bands DOS within 0.7%. A 3D or 2D material gets a window, -20 to +15 eV
  (1750 points at Standard): the whole valence band of a carbon or oxide material (diamond's is
  about 21 eV wide), without the core levels and the high virtual bands; with a BAND run of the
  same SCF beside it the bounds move outward (never inward) into the nearest band gaps, and the
  deck output says which moved and why (diamond: from -20 to -24.2 eV, below its valence band).
  A 1D material gets its bands by index: from the first band above the core (CRYSTAL's core
  count, plus an ECP's semicore orbitals) to as many bands above the highest occupied one as
  below it, at least the minimal valence shells' bands and 4 (polyacetylene: bands 3 to 12, up to
  E_F+16.6 eV); `--doss-conduction-bands N` (`conduction_bands`) sets how many lie above the
  highest occupied band, and after the run a band-index DOS that stops below E_F+15 eV gets a
  note naming it (`mace analyze`'s `doss_reach_note`, `mace plotting --dos`, the GUI's DOS plot).
  opt2d3 says which and asks ("Use a window around E_F (-20 to +15 eV) instead? [Y/n]", bounds
  editable; a 1D material: "Use bands 3 to 12 by index instead? [Y/n]" and the conduction bands),
  and Enter, `--non-interactive`, settings files, workflow steps and Setup all write that deck.
  No, `--doss-window all` (or `"all_bands": true` in a settings file) keeps every band; a window
  you give is written as given; without a trustworthy E_F a 3D or 2D deck keeps every band and
  says why. Setup's DOSS section (a Resolution row, a Window around E_F row, and for a 1D material
  Bands by index and Conduction bands rows), the workflow planner, quick-start and `mace submit
  --progress` use the same rules; `--doss-step`, `--doss-points`, `--doss-window` and
  `--doss-conduction-bands` set them on the command line. A deck, a settings file (`--config-file`) or a
  planned workflow that names a number of points (`n_points`) keeps it; answer Points and 1000
  for the preview's decks.
- **TRANSPORT decks are placed around a trustworthy E_F and get their own k mesh.** CRYSTAL's
  MURANGE and TDFRANGE are absolute energies; MACE now writes them around the parent's E_F (the
  SCF's, else a BAND or DOSS run of the same SCF beside it). After an SCF that ended with its spins
  locked (SPINLOCK, MACE's spin-polarized default for closed shells) and with no BAND or DOSS run,
  `--config-file` and workflow steps refuse the deck with the reason, and `mace opt2d3` asks for
  absolute chemical potentials: run BAND or DOSS first. 1.1.5 wrote -2..+2 eV and -5..+5 eV as
  absolute energies whatever E_F was. The NEWK mesh before BOLTZTRA is no longer the parent's
  SHRINK: Standard (the default) is a k spacing of 0.064 / 0.015 / 0.009 1/Å for 3D / 2D / 1D, IS
  = the largest ceil(|b_i| / spacing), never below the parent's; Screening keeps the parent's mesh,
  Fine is finer, and `--transport-k SPACING|PRESET` or `--transport-is IS` set it. The meshes are
  far denser than 1.1.5's (diamond IS 48 instead of 12, a slab ~200, a polymer ~300), so a 3D run
  takes minutes on 4 cores (diamond under 2, SOD 24; a slab's or polymer's seconds) and BOLTZTRA's
  scratch files are written on the node's local disk (below), and σ, S, κ and L change: at
  the SCF meshes they were 10-170% off in σ. Answer Screening (or `--transport-k screening`) for
  1.1.5's mesh.
- **Charge and potential grids of flat slabs, polymers and molecules use RANGE.** When the
  atoms of a 2D, 1D or 0D structure span less than 0.5 Å along a non-periodic direction
  (monolayer graphene, a planar chain), the ECH3/POT3 deck from `mace opt2d3` (and a workflow's
  CHARGE+POTENTIAL step) writes RANGE, the atoms plus 5 Å on each side (in bohr), instead of
  SCALE, which has no extent to scale there: CRYSTAL23 stopped with "GRID3D **** USE RANGE NOT
  SCALE" or wrote a cube one point thick. Every other deck is unchanged, and opt2d3 says when
  it switches.
- **FREQ decks get at least 200 SCF cycles.** A FREQ deck tightens TOLDEE to 11 but kept the
  parent's MAXCYCLE, so a slowly converging metallic or semimetal run could stop with "SCF ENDED
  - TOO MANY CYCLES". Its SCF MAXCYCLE is now the parent's, raised to 200 when it is lower; a
  higher one (MACE's usual 800) is kept. A parent deck with SCF records but no MAXCYCLE still
  gives 800, as in 1.1.5, so the floor never lowers a value MACE wrote before.
  ELASTIC, EOS, QHA and CPHF decks, which also run at a tighter TOLDEE than their parent, get
  the same floor. It holds on every route that writes these decks (opt2d12's menu,
  `--non-interactive`, config files, the workflow engine and the GUI's Setup preview), and
  opt2d12 says when it raises the value. More cycles do not help an SCF that oscillates: the
  example suite's graphene FREQ (no SMEAR) still stopped, at 200 cycles, as its SP parent did at
  100.
- **A 3D phonon band deck writes its path as k-point coordinates.** Enter through `mace
  opt2d12`'s FREQ template 6 (phonon band structure) for a 3D crystal wrote the high-symmetry
  path as label records ("X GAMMA"), which CRYSTAL23 stops at with "INPFREQ **** FORMAT ERROR
  IN FREQCALC INPUT DECK" (measured on diamond). The same path is now written as integer
  records at its shrinking factor (diamond: `BANDS / 16 100 / 4 / 8 0 8 0 0 0 / ...`), and the
  deck's title still names it (X-GAMMA-L-W-GAMMA). The SeeK-path and literature formats were
  already coordinates.
- **Phonons and QHA for polymers and molecules.** opt2d12 writes what CRYSTAL23 runs for these,
  each measured on the MSU HPCC for the example suite: a polymer's phonon band structure
  (template 6: `SCELPHONO` with one integer, and BANDS from Gamma to X as `2 100 / 1 / 0 1`;
  the 3D record `0 0 0 1 0 0` stayed at Gamma) and phonon DOS (template 7); a slab's phonon DOS
  (template 7, SCELPHONO 2x2), which MACE refused as not yet run; a molecule's phonon
  DOS (template 7) as the Gamma-only `FREQCALC` + `PDOS` the manual allows (p.236), since
  CRYSTAL23 stops a molecule at SCELPHONO; and QHA for slabs and polymers ("QHA generalized to
  1D and 2D systems", manual p.14), which MACE refused as 3D only. QHA with a SCELPHONO
  supercell stays 3D only, and a molecule's QHA, ELASTIC and EOS stay refused, as CRYSTAL23
  stops them ("ELASTIC OPTION NOT ALLOWED FOR MOLECULES", "SYSTEM MUST BE PERIODIC"), and so
  does EOS for slabs and polymers ("FOR EOS CALCULATION THE SYSTEM MUST BE 3D").

**Prompts and scripted input**

- **`mace opt2d3` BAND at a terminal asks one more question,** "Edit the
  band k-path?" (default No), after the BAND settings. Piped answers are
  read as in 1.1.5 (there the question is asked only with `--edit-kpath`);
  `--config-file` and shared settings never ask it. ORBITALS is appended to
  the menu as 7, so 1-6 keep their numbers.
- **`mace opt2d3` no longer asks "Define charge density map plane?"** A
  piped "y" still works; a piped "n" now refuses instead of writing an
  invalid deck. ECHG configs need `map_points` and `map_coord_type`. A 0D
  two-component parent gets no CHARGE deck.
- **`opt2d12 --non-interactive --calc-type` no longer asks at a terminal**
  and no longer waits on a pipe left open with nothing on it: it keeps the
  parent's settings. Pipe the answers (and close the pipe) to choose others.
- **opt2d12 charge switches.** An odd `--net-charge` on a parent that carries
  SPINLOCK now fails until you give `--spinlock`; `--chemod` or
  `--fragment-bond-scale` alone now fail, and `--spinlock` alone is written.
- **SOC deck names gain `_soc` (opt2d12) or `_SOC` (convert).** Scripts that
  look for the old SOC deck name need updating. Saved options store a
  bundled basis library by name, which 1.1.5 cannot read.
- **A symbol-only CIF in a two-origin space group** (other than Fd-3m) may
  now give a different, correct deck, a `0 0 1` origin record, or a refusal.
- **`mace submit -i` with per-type resources.** Once a site sets
  `[resources.<TYPE>]` tables or `auto`, `mace submit -i` asks one set of
  size prompts per group of decks (at a terminal, each set names its group).
  Answers piped in for 1.1.5's one set would land on the wrong group, so on a
  pipe `mace submit -i` now refuses when the decks split into more than one
  group: it lists the groups in the order they are asked and submits
  nothing. Run it at a terminal, or leave out `-i` and let the
  `[resources.<TYPE>]` tables (with `--walltime`/`--exclude-nodes`) size
  each group; a script that answers each group in that order sets
  `MACE_SUBMIT_PIPED_GROUPS=1`.
- **Piped answers.** Besides opt2d3's format prompt (see Decks), the FREQ "Configure advanced
  options?" branch of `mace plotting` asks one more question at its end (cells, default 1 1 1),
  and opt2d12's method and functional-category prompts also take a functional's name. Every
  other prompt and its order is unchanged.

**Database**

- **The database is migrated when 1.1.6 first opens it.** MACE copies it
  beside itself first (`materials_pre116_backup_<time>.db`, never pruned),
  then removes duplicate property rows (keeping the newest), adds a unique
  (material, calculation, property) index and an index on `calc_id`, and
  moves the large JSON values (neighbor tables, overlap populations,
  `processed_*`) to a new `property_blobs` table. It runs once, under the
  database's write lock; if the backup fails nothing changes and MACE tries
  again next time. MACE 1.1.5 can still read a migrated database (without
  the values moved to `property_blobs`); do not write it with 1.1.5, and
  restore the backup to go back.
- **Re-extract your database once.** Run `mace analyze --extract-properties
  <dir> --register` without `--skip-unchanged` (or untick "Only new and
  changed files" in the GUI). The rows of tracked calculations get 1.1.6's
  names, values, units and categories, and the rows of names 1.1.6 no longer
  writes are removed; rows filed under old untracked ids stay. Values that
  change include:
  - effective masses and the mobilities made from them, Mulliken A.O.
    populations, unit labels, `magnetic_classification`, a conducting run's
    band gap, FREQ restart energies, `scf_cycles` and `calculation_type`
    (see Fixed);
  - `scf_tolinteg`, now the five TOLINTEG exponents as text (`"8 8 8 9
    24"`; was `True`);
  - on spin-polarized DOSS rows, `dos_at_fermi_total` and
    `dos_structure.total_dos_at_fermi` hold both spins (they held alpha
    only), and `real_*_effective_mass` is no longer stored for metals and
    semimetals;
  - `electronic_classification` has one scheme: metal below 0.01 eV,
    semiconductor up to 4 eV, insulator above (1.1.5 used 2 eV for the
    .out's gap and 4.08 eV for the band analysis, and wrote `conductor` for
    metals). Runs with a 2-4 eV gap are now semiconductors; BAND runs are
    classified from their band structure.
- **Property keys are renamed and merged.** MACE 1.1.6 writes one name per
  quantity, with a category and a unit from one registry
  (`mace/utils/property_keys.py`). Exports and queries use the new names:
  `cpu_time_total_s` (was `total_cpu_time`), `fermi_energy_au`
  (`fermi_energy`, `fermi_energy_band`, `fermi_energy_dos`),
  `spin_polarized` (`is_spin_polarized`, `chargepot_spin_polarized`),
  `dos_at_fermi_total` (states/eV; was `dos_total_at_fermi` and
  `dos_at_fermi_both_spins_ev`, and per Hartree `doss_dat_at_fermi` and
  `dos_at_fermi_level`), `band_fundamental_gap_ev` (`band_dat_band_gap_ev`,
  `band_indirect_gap_ev`, `band_gap_advanced_ev`),
  `transport_zt_electronic_max_avg` (`transport_zt_electronic_max`,
  `transport_zt_max`), `transport_power_factor_max_avg`,
  `transport_zt_total_max_avg`, the final geometry under its plain names
  (`primitive_a` for `final_primitive_a`, ...), and the others listed in
  docs/cli.md ("Database property keys"). The old names are read until MACE
  1.1.7: a query, filter, export column list or GUI property filter that
  names one gets the new key (with a note on stderr), and a database not yet
  re-extracted shows its rows under the new names.
- **Unit conversions use CODATA 2018.** MACE converted with CODATA 2014 and some
  truncated factors (see Changed); a value re-extracted by 1.1.6 differs from 1.1.5's in
  the tenth significant digit at most. A script that compares stored values with `==` across
  the two versions should compare with a tolerance.
- **`mace analyze --extract-properties DIR` now registers the folder's
  calculations.** Pass `--no-register` for the old untracked extraction
  (the GUI's Register off already does). An export with no rows now exits 1.
- **The GUI's database JSON export has the CLI's shape.** Export Table in the
  Database view now writes `mace database --action export`'s files: in the
  JSON, `record_count` is inside `metadata` (it was at the top level), there
  is no `source` key, and the records are indented rather than one compact
  line each. A script that reads it reads `data["metadata"]["record_count"]`.
  CSV exports are unchanged.

**Plots and figures (CLI)**

- **`mace plotting` band and DOS figures are drawn by plotly, as the GUI
  draws them.** `--band`, `--dos` and `--all` write the GUI's figure (its
  layout, fonts, line widths, legends, merged "H|P" k labels, colors, on
  white) through kaleido: PNG, SVG, PDF, and now HTML. The file names are
  unchanged (`<material>.BANDS.png`, `<material>.DOSS.png`); `--all` also
  writes the new band + DOS figure (`<material>.BAND_DOS.png`, `mace
  plotting --band-dos`). `--backend matplotlib` (or `[plots] backend =
  "matplotlib"` in `mace-folder.toml` or site.toml, or
  `MACE_PLOT_BACKEND=matplotlib`) draws with matplotlib, closer to 1.1.5's
  figures but with the 1.1.6 defaults below. Where plotly or kaleido is
  missing (an HPCC's plain `python3`) MACE draws with matplotlib and says so
  once. `--alpha`, `--no-gaps`, `--projection` and `--no-composition` apply
  to the matplotlib figures only.
- **New size and resolution.** The plotly figure is the GUI pane's: band
  and band + DOS 7.9 x 4.4 in, DOS 5.4 x 5.4 in, PNG at 300 dpi with the
  resolution written into the file (1.1.5: portrait 4 x 8 in at 600 dpi).
  `--backend matplotlib` draws 3.5 x 5 in (a band figure widens with many k
  labels) at 600 dpi, with 11 pt axis labels and 10 pt tick labels (were
  bold 16 and 14 pt) and thinner lines. Neither draws the "Band
  Structure"/"Density of States" title. `--width`/`--height` (inches) and
  `--dpi` set the size and resolution with either backend.
- **A -6 to 6 eV window by default** (was -8 to 8 eV), the GUI's, for
  `--band`, `--dos`, `--all` and the band/DOS galleries when
  `--e-lower`/`--e-upper` are not given (and no `mace-folder.toml` sets
  `[plots] energy_window`). Pass `--e-lower -8 --e-upper 8` for the old
  range. Interactive `mace plotting` offers -6 to 6 eV too (was -2 to 5 eV).
- **Spin colors are blue/red, spin down dashed; closed-shell bands in the
  pair's first color.** Band and DOS spin pairs are named schemes shared by the
  GUI and the CLI: Blue/red (#1f4e9c / #c0392b on a light plot, #7aa7f0 /
  #f08a7c on a dark one; the default and Presentation's), MACE pink/cyan
  (`--spin-colors mace`), Black/vermilion (Publication's) and Custom
  (`--spin-up-color`/`--spin-down-color`). Spin down is dashed in every
  scheme (`--spin-down-solid` draws it solid), and band lines are opaque
  (`--alpha` now defaults to 1). A run that is not spin-polarized (closed
  shell, or alpha = beta) draws its bands and its one-sided DOS total in the
  pair's first color (blue by default), and a metal the second color dashed
  on top (`--band-style`, see Changed); `--band-color HEX` sets another.
- **The DOS has a new layout,** in the plotly and matplotlib figures, the
  galleries and the GUI alike:
  - a spin-polarized DOS is mirrored with magnitudes on both sides of zero
    and "up"/"down" labels; a closed-shell DOS is one-sided, filled in
    the band color. A one-sided DOS is the total, alpha + beta, so it is
    twice as tall as 1.1.5's alpha-only curve. `--dos-spin mirrored` draws
    a closed-shell run mirrored;
  - the totals are filled in the spin pair, and the projection colors keep
    clear of it. A projection is drawn in the GUI's colors and named as the
    GUI names it ("C p", "Mg"); without `--projection` the projections are
    the ones `--dos-colors` (auto by default) picks;
  - only the 2-4 projections that carry the DOS in the window are drawn; the
    GUI's Plot options show the rest. With `--backend matplotlib`,
    `--projection both` (1.1.5's default) still draws its whole projection
    set;
  - the energies outside the DOS run's window (no data, not zero states)
    are shaded;
  - one legend with two titled groups, Spin and Projections;
  - smoothing is new and off by default: `--dos-smooth EV` (or `[plots]
    dos_smooth`) draws a Gaussian-smoothed DOS, labeled in the plot.
- **The matplotlib figures follow the GUI's defaults too.** A plain energy
  title (was bold), `DOS (states/eV)` (was states/eV/U.C.), regular DOS
  ticks (were only ±max), no minor grid, the total at least as heavy as the
  projections, one "H|P" tick at a path break (was two labels stacked) and
  no "Wave Vector" title.
- **A dotted Fermi line; Raman left to right.** The Fermi level in band,
  DOS and band + DOS figures is a gray dotted line (1.1.5's CLI drew it
  dash-dot), as the GUI draws it, so it does not read as spin down. Raman
  spectra (`--spectra`) run from low to high wavenumber like the GUI's (IR
  keeps its reversed axis), and the zz line of the single-crystal panel is
  black (was goldenrod).
- **`mace plotting` labels Γ where the k-path writes G for it.** MACE's
  default k-paths write `G` for the zone center; a path that also has
  `GAMMA` (seekpath's), or whose `G` is not 0 0 0, keeps `G`.
- **Files, output and exit code.** `--format` now applies to band and DOS
  figures (`--band --format svg` writes only the SVG; without `--format`
  PNG and SVG, as before). With `-o DIR` band and DOS figures go to DIR (they
  went beside the data whatever `-o` said), and plotting one file no longer
  also plots the folder's other BAND.DAT or DOSS.DAT files. A plotly figure
  prints `Generated: <file name>` per file where 1.1.5 printed `Saved: <full
  path>, <full path>`: a script that read that line looks in the output
  folder instead (`--backend matplotlib` prints `Saved:` as before). `mace
  plotting` returns 1 when any requested figure was not drawn.
- **Atoms in VESTA colors.** Structure SVGs, FREQ views and cube overlays
  draw atoms in VESTA colors; `--palette legacy` gives the old ones.
- **Cube figures.** Without `--iso` they draw one surface (+/- for signed
  data) at opacity 0.5; pass `--iso v1,v2,...` for several. A single
  `--slice` is a 2D map instead of a top-down 3D surface. Spin and
  difference isosurfaces are + blue, - red, with captions that name the
  colors; potentials are drawn red = negative (next item), and a signed difference
  slice uses the diverging map (was Viridis). Slices span the 1st to 99th
  percentile, symmetric about zero for spin and potential: `--clip` now
  defaults to 99 (was 99.5). Pass `--clip 99.5` for a range closer to
  1.1.5's, or `--color-range LO,HI` to set it outright (log10 units for a log
  density; write a negative LO as `--color-range=-0.01,0.01`).
- **Electrostatic potential figures flip their colors.** Potentials are now
  drawn in the chemistry convention by default: red = negative
  (electron-rich), blue = positive (electron-poor). A potential drawn before
  with red = positive (POT3 cube isosurfaces and slices from `mace plotting`,
  surfaces colored by a potential, the GUI's volume slices) now shows the
  opposite colors, and so do figures re-rendered from old scripts. To get the
  old colors: Settings › Viewport › Potential colors › **Physics (red +,
  blue −)** in the GUI, `mace plotting --cube ... --potential-colors physics`,
  or `[plots] potential_colors = "physics"` in a `mace-folder.toml`.
- **Normal modes are drawn at their physical amplitude.** CRYSTAL prints each mode at its
  zero-point classical amplitude; the GUI scaled every mode so its largest atom moved 0.5 Å and
  called that 1×, a 3× to 40× exaggeration. FREQ views now open at the true size (stiff modes
  move a few hundredths of an Å; the arrows still show the direction): the Exaggeration slider
  (×1 to ×100) or **Fit 0.5 Å** (remembered in Settings › Files › Normal-mode amplitude,
  `freq.amplitudeScale`) gives the old look. `mace plotting --freq` without `--normalize` now
  moves the atoms 0.53× as far as before (it added bohr to Å) with arrows 0.53× as long
  (`--arrow-scale 28` on the engine restores the length), and draws a periodic structure in its
  real cell. `mace animate` and the server-rendered Export Animation draw the physical
  amplitude too; `mace animate --amplitude-scale normalized` is the 0.5 Å fit.

**GUI**

- **Settings › Functional and Basis set now apply.** In 1.1.5 these two
  settings were saved but not used. Now Calculation Setup uses them for decks
  made from a CIF, and opt2d12 uses the functional where the parent's cannot
  be used. If you set them before, the GUI says so once when it first
  starts; check them in Settings › MACE defaults, or clear them to keep
  MACE's defaults.
- **Plots look like the CLI's.** Band and DOS plots and the Gallery take the
  spin colors, the closed-shell band color, the DOS layout and the dotted
  Fermi line above. Settings › Plots › Color pair, Band style, Band color,
  Spin down line and Spin DOS (or a plot's Style section) choose others; DOS smoothing is off
  unless you set it.
- **2D maps use a robust color range.** The fort.25 maps (ECHG, POTM) used
  the full minimum-to-maximum range, so the spikes at the nuclei took the
  whole scale; they now span the 1st to 99th percentile, symmetric about zero
  for a signed map. Plot options › Color range › Full gives the old range.
- **Atoms are drawn at 40 % of their atomic radius (VESTA's rule).** With
  Radii Atomic and Atom scale 0.4 (the defaults, unchanged), a ball-and-stick
  atom is 0.4 x VESTA's atomic radius (Na 0.76, Ti 0.59, Fe 0.50, O 0.30
  Angstrom); 1.1.5 drew 0.28 x the van der Waals radius, and every
  transition metal at the same 0.42 Angstrom. Settings › Viewport › Radii
  van der Waals brings back the old sizes.
- **A periodic cube or orbital view draws the boundary atoms.** The volume
  views now take the top bar's display options, and their atoms follow the
  Boundary Atoms setting (Settings › Viewport › Boundary atoms, on by
  default), so a periodic cube also shows the atoms on the cell's faces,
  edges and corners; 1.1.5 drew the cube's own atoms only. Untick Boundary
  Atoms (top bar, or Inspector › Range & boundary) for one view, or turn
  the setting off for every new one.
- **`mace gui connect` gives up on an unreachable host after 20 seconds.**
  1.1.5 waited for the system's TCP timeout. The 20 seconds apply only when
  neither an `--ssh-option` nor your `~/.ssh/config` sets `ConnectTimeout`
  for that host: set it there (a slow VPN) and `mace gui connect`, the
  standalone scripts and `mace update --remote` keep your value. Through a
  jump host that may ask for a passphrase or 2FA, the node gets 120 seconds
  (its login to the gateway counts toward them); the gateway itself is still
  checked within 20, and a node that is down is found in about 10 seconds
  when the gateway accepts a login without a prompt (an agent's key).
- **`mace gui --open` and `mace gui connect` open their own window.** With
  Brave, Chrome, Chromium, Edge or Vivaldi installed, MACE GUI opens in that
  browser's app mode, in a profile of its own: you sign in there once per
  link as before, but its cookies, zoom and window size are not your
  browser's. `--browser tab`, or `open = "tab"` in the `[gui]` table of
  site.toml, keeps the 1.1.5 browser tab; a `$BROWSER` you set does too.
- **`mace gui` on a shared node no longer starts on 8765.** On an ssh session or a batch job
  the default port is 20000 + (your user id mod 10000), the next free one if that is taken, and
  it is printed; on your own computer it stays 8765, and `--port` or `MACE_GUI_PORT=8765` is
  used exactly. Bookmarks and `ssh -L` lines with 8765 for a node need the printed port, and
  browser drafts are per port. The server also listens on `::1` (VS Code port forwarding).
  `mace gui` for a folder you already serve reports that session and exits 0 (`--new-session`
  starts another; `mace gui --sessions` lists them). A server started over `ssh node "mace
  gui"` without a terminal now stops when the connection ends; `--keep` or `MACE_GUI_KEEP=1`
  keeps it (nohup, `--managed` and `--slurm` are unaffected).
- **The Inspector opens in Basic.** Niche controls (light direction and strength, fractional
  range rows, Arrow length, occupancy, symmetry tolerance, the classic editing section, ...)
  are behind View › Advanced Inspector or a section's "N more in Advanced" button, kept per
  view kind (`inspector.tier`; `MACE_GUI_INSPECTOR_TIER=advanced` sets a server-wide default).
  Values you set are unchanged.
- **Vacuum has five modes, and the default is Bounding box.** Inspector › Display › Vacuum (per
  document; Settings › Viewport › Vacuum spacing for new ones) replaces the Vacuum checkbox:
  Bounding box (the atoms' extent + 1 Å), Open, File-defined, CRYSTAL 500 Å and Custom. A
  molecule now shows its bounding box: pick Open to hide it.
- **A slab repeats along c only when you ask for it.** The display-range presets keep a slab's
  c (a polymer's b and c, a molecule's x, y, z) at 1 and the toolbar says 3×3×1; a custom range
  or the N × M × L picker above 1 there repeats the structure at the Vacuum mode's spacing, and
  Build › Supercell builds it the same way (layers with vacuum between them). `mace supercell
  --vacuum` makes the same cells.
- **Heavy-cation compounds show more bonds.** Pd, Ag, Cd, In, Pt, Au, Hg, Tl, Pb and Bi bond to
  anions out to about the Shannon ionic sum (AgCl, the Pb-O of PbTiO3 drew none), every element
  up to Og has a covalent radius, and the van der Waals set fills the elements 3Dmol lacks with
  Alvarez's radii. The bond table, Compare, the gallery thumbnails and the Polyhedral style
  follow. A polyhedron center is now a cation with 4 to 12 anion ligands (SiC draws only SiC4;
  SiO4 and SO4 show beside metal polyhedra; a perovskite's A site is a ball, see Changed), and
  Polyhedra is now one of the Styles (Inspector › Rendering).
- **Alloys show their bonds, and polyhedra keep the other bonds.** A structure of metals only
  draws its metal-metal bonds (a compound's metals still need Bonds between metals); with
  polyhedra on, the A site's bonds and the bonds between neighboring polyhedra stay in the
  chosen style (see Fixed). Build › Calculate Bonds… sets the criteria per structure.
- **Clean Geometry holds the bonds the view draws** (see Fixed). Its springs held pairs within
  1.2 × the covalent sum and never two metals; they now hold the view's bonds: 1.15 × the bond
  radii (a heavy cation's longer one too), metal-metal pairs in a structure of metals only (or
  with Bonds between metals), and the structure's own Calculate Bonds… criteria. A metal or an
  alloy now cleans instead of reporting nothing to clean. A bond stretched to between 1.15 and
  1.2 × the sum is not drawn and is no longer held by default, so Clean can push its atoms apart:
  pick Bonds held › Lenient in the Clean panel (`mace preopt --bonds lenient`), which holds them
  as before, or raise the tolerance in Build › Calculate Bonds…. The example cells (Si, NaCl, MgO)
  and the spring regression set clean exactly as before. `mace preopt`'s springs use the default
  rule. Rendered animations (Export Animation › Rendered by MACE, `mace animate`) draw the view's
  bonds too: no more Mg-Mg in MgO, and a heavy cation's bonds to anions.
  `mace analyze` (bonds, topology, polyhedra, planes) counts with the bond radii too: a heavy
  cation's bonds to anions (Ag-Cl, the Pb-O of PbTiO3) now count, and pairs closer than 0.1 Å
  never do.
- **Cube views draw atoms at the Inspector's sizes**, as the structure view does; the
  isosurfaces are unchanged.
- **Keys.** `R` is the new Rotate tool (a custom keymap binding R keeps yours), and Ctrl during
  a right-drag orbit now inverts the angle snap.

**Requirements**

- **requirements.txt caps plotly below 6.2.** plotly 7 cannot export with
  kaleido 0.2.1, so an environment that already has plotly 7 must downgrade
  to export plotly figures (the fallback note gives the line).
- **Excel export needs `openpyxl`** (requirements-optional.txt), for `mace
  database --action export --format excel` and the GUI's Excel export (1.1.5's
  Excel export failed). The other formats need nothing extra.

### Added

- **Clean › Bonds held, and `mace preopt --bonds`.** The bonds the springs hold: **As shown**
  (the default: the bonds the view draws, with the structure's Calculate Bonds… criteria),
  **Lenient** (1.2 × the sum of the bond radii, metal-metal pairs in a structure of metals only:
  it also holds bonds stretched a little past what the view draws, as Clean did before 1.1.6) or
  **None** (no bond, the repulsion alone, which also runs where the others have nothing to clean).
  The panel remembers the choice, and the classic Clean uses it too; `mace preopt --bonds
  shown|lenient|none` is the same choice, recorded in its provenance JSON.
- **GUI: Calculate Bonds… sets the bond criteria, per structure or as the
  default.** Build › Calculate Bonds… (also the viewport's menu and Settings ›
  Viewport › Bond tolerance), as Materials Studio's Calculate Bonds: the
  tolerance on the sum of the bond radii (0.8 to 1.6), the shortest bond (0.1 Å),
  metal-metal pairs in compounds, across cell boundaries (Bonded atoms outside),
  and per element pair a Min/Max window or Never. A live preview counts the
  bonds per cell and between the drawn atoms and lists each pair's count and
  lengths; Recalculate applies the criteria to this structure (kept with the
  document), Save as Default to every structure without its own, Reset to
  Defaults makes it follow Settings again. One rule (`geom/core.js bondRule`)
  draws the bonds and finds Bonded atoms outside, bonded neighbors and
  fragments, coordination and the polyhedra, so they all agree; without pair
  rules it gives exactly the bonds drawn before (300 of 300 JARVIS-DFT cells
  identical). The Bond tool's hand edits stay on top and can be cleared there.
  New settings `bondMin` and `bondPairs`; Bond tolerance now ranges 0.8 to 1.6.
- **Derived properties: one registry, stored with each run.** `mace/properties`
  holds every property MACE computes from a run rather than reads off its
  output: its database keys (unit, value type, a label, a display group and
  precision), the calculation types it applies to, what it needs (keys the
  extractor read, files beside the run such as a BAND.DAT or DOSS.DAT, other
  runs such as a bulk or the elements) and its compute function, one module
  per area in `mace/properties/defs/`. `mace analyze --extract-properties`
  (and so the completion callback and the GUI's database build) runs every
  one that applies after its own extraction and stores it with the run's
  rows; a curve goes to `property_blobs`. The first ones: the GUI run card's
  energy per atom, functional, basis set, CRYSTAL version and MPI processes
  (the card now reads the same functions, so it and the database agree); a
  BAND run's band-edge effective masses, the automatic masses of `mace tau`
  (`effective_mass_{electron,hole}_{mc,md}`); and a FREQ run's
  thermodynamics at every temperature it printed. Each run gets an
  `extraction_provenance` row: the MACE version and, per derived property,
  its version, the files it read, or why it was skipped. A property that
  needs other runs takes them from `--reference NAME=FILE|CALC_ID` or finds
  them in the database. Nothing the extractor stored before changes: on the
  707 corpus outputs every earlier key and value is the same, plus the new
  keys.
- **FREQ thermodynamics at every temperature.** A FREQCALC with TEMPERAT (or
  PRESSURE) prints its thermodynamics once per temperature; the database
  kept only the first block (the scalar keys, whose
  `thermodynamic_temperature_k` says which). `thermodynamics_vs_temperature`
  now holds every (T, P) point: ET, PV, TS, ET+PV−TS, G, H = G + TS, S and
  Cv in each of CRYSTAL's units. The scalar keys are unchanged.
- **`mace analyze --list-properties`**: every key the database stores, its
  unit, the calculation types it applies to and where it comes from, the
  derived properties (`--derived`), one calculation type (`--calc-type`), and
  what the GUI computes or shows from a run that the database lacks
  (`--gui`); `--json` and `--markdown`. The same inventory is
  [docs/properties.md](docs/properties.md), with how to add a derived
  property.
- `MaterialDatabase.store_material_property` stores a dict or list value as
  JSON, and `blob=True` puts a large JSON value in `property_blobs`.
- **GUI: a Properties tab in the bottom panel.** For the run of the document
  in focus (an output, or a plot, spectrum, volume or deck it wrote) it lists
  everything materials.db holds for that run, grouped, with units, labels and
  where each value came from (the file, the extractor or the GUI, a derived
  property's version, when); **All runs of** the material groups every
  calculation by type. A run not in the database shows its values computed on
  the fly (nothing stored) and **Extract** puts it in (the command shown, with
  a backup first); with no database it says so and offers Create Database….
  Copy, CSV and JSON export the rows shown. The database is the open Database
  document's when it has the run, else the nearest `materials.db` up to the
  served folder.
- **GUI: units in the Properties tab.** A preset at the top shows every value
  in Hartree atomic units, eV/Å (solid state), kJ/mol (chemistry, with gaps
  and band edges kept in eV) or as stored, and **Normalize** shows the
  per-cell values (total energies, the FREQ thermodynamics, the cell volume,
  the DOS at E<sub>F</sub>, the total magnetization) per atom or per formula
  unit; intensive values are never divided. A row's Unit cell is a drop-down
  of that row's units (energy: Hartree, mHartree, Ry, eV, meV, kJ/mol,
  kcal/mol, cm⁻¹; length: Å, Bohr, nm, pm; pressure: GPa, MPa, kbar, bar,
  Mbar, atm, Hartree/Bohr³; dipole: D, e·Å, e·Bohr; frequency: cm⁻¹, THz, meV;
  and so on): picking one changes only that row, until the preset changes
  again (Normalize rescales such a row and keeps its unit). Energies are shown
  to CRYSTAL's printed precision (10 decimals in Hartree, 10⁻¹⁰ Hartree in any
  other unit); other values keep their digits. `energy_per_atom_ev` is
  labeled as the energy per atom without D3 and gCP. A quantity stored under
  several keys that differ only by unit
  (E<sub>D3</sub> in Hartree and eV, the thermodynamics in Hartree, eV and
  kJ/mol, a surface energy in J/m² and eV/Å²: 30 quantities) is one row,
  converted from its most precise key. Copy, CSV and JSON give the value in
  the unit shown with the stored value and unit beside it; the choice is kept
  in this browser. Display only: the database's keys, values and units do not
  change. The factors (`mace/properties/units.py`, from `mace/constants.py` and
  the exact CODATA 2018 constants) are what `mace analyze --list-properties
  --units` prints; which keys are extensive and which hold one quantity is
  declared in the registry (`property_keys.EXTENSIVE` and `SAME_QUANTITY`,
  `Output(extensive=..., same_as=...)`).
- **GUI: Save to Database in the Relaxation Time dialog.** A strain-series
  fit's τ and mobility are stored, per carrier and axis, with the series'
  unstrained run (only when you click it; a re-extraction keeps them).

- **MACE GUI opens in its own window.** `mace gui --open`, `mace gui connect` (and its Enter to
  open again) and the standalone scripts open MACE GUI in the app mode of a Chromium-family
  browser, the first of Brave, Chrome, Chromium, Edge and Vivaldi that is installed: a window
  of its own without tabs or an address bar, titled MACE with the MACE icon, its title bar in the
  theme's colors, in a browser profile of its own under `~/.cache/mace/gui/` (Windows:
  `%LOCALAPPDATA%\mace\gui\`), so it gets its own taskbar entry (window class `MACE` on Linux).
  `--browser tab` (`-Browser tab`), `[gui] open = "tab"` in site.toml or a `$BROWSER` of yours
  opens a browser tab as before, and so does a computer without such a browser (Firefox has no
  app mode). The page is also an installable web app: a manifest named MACE with its icons at
  192 and 512 px, so a Chromium-family browser offers to install it; the session's path
  `/s/<session>/` stays its start and scope.
- **GUI: a band plot's Brillouin zone and k-path in the Inspector.** The
  zone view was part of the k-path editor, in the Advanced tier only. Every
  band plot (a BAND.DAT, a band fort.25, a phonon run's fort.25) now has an
  **Inspector › Brillouin zone** section in every tier. It shows the zone of
  the run's cell with the path the bands were computed along and its points
  labeled, and lists the segments with their k, the ISS (shrinking factor),
  the number of k points and the file they come from (the run's `.d3`, else
  the fort.25's records or the BAND.DAT's header; a phonon run's ISS from the
  FREQCALC BANDS of its `.d12`). A slab's zone is now 2D and a polymer's 1D
  (a properties run's output prints no SLAB or POLYMER, so the zone, here
  and in `mace plotting --bz`, was 3D).
- **GUI: band + DOS from two folders (Add DOS…, Add Band…).** A band plot and
  a DOS plot of one system are drawn together only when the other file sits
  beside the opened one; a workflow writes them to `BAND/` and `DOSS/`. A band
  plot now has **Add DOS…** next to Log Y, and a DOS plot **Add Band…**. Each
  lists the served folder's DOS (or band) files, the same material and the
  nearest folders first, and draws the band + DOS figure. The pair is checked
  from the runs' outputs: a different formula is refused, and a different
  cell or a Fermi level more than 0.05 eV apart is a warning. Both halves use
  one energy zero: when the Fermi levels differ, the DOS is moved onto the
  band run's. The plot remembers the pairing (Remove DOS / Remove Band
  undoes it). Copy CLI Command and Publication Figure carry it as the new
  `mace plotting --band-dos FILE --partner OTHER`. Publication Figure of a
  band + DOS plot now draws an edited k-path too (`--band-path`).
- **GUI: phonon dispersion + phonon DOS from two folders (Add Phonon DOS…,
  Add Phonon Bands…).** A phonon run's plots now pair like the electronic
  ones. A phonon dispersion (a `PHONON_BAND` run's fort.25) has **Add Phonon
  DOS…**, and a phonon DOS (a `PHONON_DOS` run's fort.25) **Add Phonon
  Bands…**. The figure has the dispersion on the left and the DOS on the
  right, on one frequency axis in the plot's unit (cm⁻¹, THz or meV). Both
  halves share zero frequency, with no Fermi level and no shift, and an
  imaginary mode stays in view on both panels. The picker lists only the phonon
  runs' files. A different formula or supercell (SCELPHONO) is refused, and an
  electronic half never pairs with a phonon half. Before, the pair check read
  the SCF's Fermi level from the phonon outputs and could shift the DOS. The
  pairing is remembered as the electronic one. The new `mace plotting
  --phonon-band-dos FILE --partner OTHER` draws the same figure as
  `<material>.PHONON_BAND_DOS.<format>`. `--band-dos` on a phonon run's
  fort.25 now writes that name too, not `.BAND_DOS`. A phonon plot's frequency
  window now follows the modes, not the PDOS grid's upper limit.
- **The relaxation time of a workflow's TRANSPORT step, from deformation
  potentials.** A TRANSPORT step's relaxation time (CRYSTAL's RELAXTIM) can now
  be `default` (10 fs), a number of fs, or `auto`. With `auto`, a new
  optional step type, **TAU**, runs before TRANSPORT:
  - When the SP finishes, it writes strained single points of the SP deck
    with `mace tau strain`'s decks. There are 4 strains per axis and one
    unstrained run.
  - The axes come from the symmetry:
    - x for a cubic crystal;
    - x and z for a tetragonal, trigonal or hexagonal one;
    - x, y and z below that;
    - a slab's in-plane axes, or a polymer's x.
  - The strained runs are submitted as one group in
    `workflow_outputs/<id>/step_NNN_TAU/<material>/`, beside BAND and DOSS.
  - When the whole group has finished, in any order, the engine fits E1 and
    C. The masses come from the workflow's own BAND and DOSS runs, or from the
    step's `m_star`. The fit writes `tau_<carrier>_<axis>.json` (what `--tau-fs`
    reads) and `tau_summary.json`, then generates TRANSPORT with
    RELAXTIM = τ.

  TRANSPORT is never held, except by the step's `strict` option. In these cases
  it runs with 10 fs (the step's `fallback_fs`), and the reason is recorded in
  the summary, the TRANSPORT row and `mace workflow --status`:
  - a metal;
  - too few finished strained runs;
  - no effective mass;
  - τ outside 1–10⁵ fs.

  A poor E1 fit (R² < 0.9) is used and flagged as low confidence. A failed
  strained run is recovered like any SP and stays in its group; the group fits
  without a run that failed for good.
  The TAU step costs queue time: 5 strained single points for a cubic crystal,
  9 for a tetragonal or hexagonal one, 13 below that, each with the SP's cores
  and memory and 1.5x its time limit. Workflows without a TAU step run as
  before (TRANSPORT keeps CRYSTAL's 10 fs).

  How to set it up:
  - **Specs:** `"TRANSPORT_N": {"overrides": {"relaxation_time": "auto"}}`
    inserts the TAU step. Its options are `axes`, `strains`, `carrier`,
    `m_star`, `strict`, `fallback_fs` and `temperature`.
  - **`mace workflow` custom chains:** these take TAU too.
  - **GUI, New Workflow…:** TRANSPORT's settings have **Relaxation time:
    Default (10 fs) / Fixed / From deformation potentials**. The last one adds
    the TAU step, with its own settings. The preview shows the strained decks.
  - **GUI, Workflows view:** the TAU step shows its group (done/total) and a
    result card with E1, C, the masses and their sources, τ, the RELAXTIM
    used, and the fallback reason if there is one.
- **GUI: plot background.** Plot options › Style › Background (and the
  Style ▾ menu) sets a plot's background as the 3D view's: Theme, White, Black
  or a Custom color, with light or dark text and grid to match; Make This the
  Default and Settings › Plots › Background set every plot's. PNG/SVG exports
  follow it; `mace plotting` and the Publication Figure keep white.
- **GUI: repeat along a non-periodic axis.** A custom display range of more
  than 1 along a slab's c (a polymer's b and c, a molecule's x, y, z) repeats
  the atoms and a cube's or orbital's isosurfaces at the spacing of the
  document's Vacuum mode (Inspector › Display › Vacuum; Settings › Viewport ›
  **Vacuum spacing** for new documents; see Vacuum modes below). The presets
  still keep that axis at 1; the Inspector shows the real cell.
- **GUI: rotation modes for the 3D views.** Settings › Viewport ›
  **Rotation**: Free (the trackball, as before) or **Turntable**, which
  turns about the structure's up and the screen's horizontal
  axis, so the structure stays upright with no roll however you drag. **Angle
  snap** (Off, 15°, 30°, 45°, 90°) turns a drag in whole steps, and the arrow
  keys then turn by one step. **Snap View to Nearest Axis** (key 0) lines the
  view up with the nearest of a, b, c, a\*, b\*, c\*, x, y, z. All of them
  in the toolbar's View Along ▾ menu and View › Rotation and Zoom, live in the
  structure view and in the run, mode and volume views, and saved.
- **GUI: Zoom toward.** Settings › Viewport › **Zoom toward**: View center
  (the rotation center stays put) or **Mouse pointer** (the point under the
  pointer stays under it, as map apps zoom), in the structure view and the
  run, mode and volume views alike, with Invert scroll zoom in both; also in
  the View Along ▾ menu.
- **GUI: Style presets for the 3D view.** Inspector › Rendering has a new
  **Style** dropdown beside Lighting: Default, VESTA-like (VESTA's radii,
  colors and bond thickness whatever Settings choose), Space-filling (van der
  Waals spheres, no bonds), Wireframe / sticks (for big cells and
  supercells), Grayscale print (element colors as grays of the same
  lightness, with outlines), Polyhedral (translucent coordination polyhedra
  around cations with 4 to 12 more electronegative neighbors, built from the
  drawn periodic images) and Magnetic (atoms colored by their Mulliken spin
  moment from the run, blue down, white none, red up, with a legend), plus
  Custom. A style that cannot apply (Magnetic without a spin-polarized run,
  Polyhedral outside the structure view) is grayed out with the reason.
  Per document, with Reset, Save as Default and a Settings › Viewport default.
- **GUI: Glossy dark lighting.** The Rendering preset is now the **Lighting**
  dropdown, with a new Glossy dark (black background, shiny atoms, strong
  depth cueing, for slides) and a Shininess slider. Saved documents keep
  their preset as their lighting; any lighting combines with any style.
- **GUI: Jobs and Workflows buttons in the activity bar.** They open the
  bottom panel's Jobs tab and the Workflows view, as View › Jobs and View ›
  Workflows do, with a tooltip and keyboard access like the other buttons.
- **GUI: edit slabs, polymers and molecules.** Move, Add, Delete, Replace, Bond, Measure, Edit
  Cell, Supercell and Clean Geometry work on them in P1: nothing wraps or has periodic images
  along a non-periodic direction, so the two faces of a slab are never bonded through its
  vacuum (Sym mode stays 3D-only and says so). P1 SLAB, POLYMER and MOLECULE decks open from
  the `.d12`, and an extended XYZ with `pbc="T T F"` opens as a slab. `mace supercell INPUT [N1
  N2 N3 | --matrix M] [--vacuum bbox|file|crystal|open|GAP]` builds the same supercells from
  the command line.
- **GUI: Vacuum modes.** Inspector › Display › Vacuum: Bounding box (the atoms' extent + 1 Å,
  the default), Open (no walls, no repeats), File-defined (a CRYSTAL output's 500 Å, an
  extended XYZ's or a cube's box), CRYSTAL 500 Å and Custom (0 to 1000 Å), per document. See
  Upgrading.
- **GUI: Rotate tool and Move gizmo.** The Rotate tool (R) puts compass wheels on the
  structure: drag one to turn the selected atoms (about the pivot, one undo step) or the
  view about that axis only, with a live readout both ways round (`+30.0° / −330.0°`), snapping
  modifiers (Ctrl inverts the snap, Shift snaps, Alt keeps the larger turn) and a panel for an
  exact angle about x, y, z, a, b, c, a*, b*, c*, the line of sight or a typed [u v w]. The
  panel's **Pivot** picks what the atoms turn about: the selection's centroid (the default) or
  center of mass, the cell's center (for a slab or molecule, the middle of its drawn box), the
  origin, or an atom (Pick, then click it; shown as "Picked atom (Ti1)"). A marker shows the
  pivot, the wheels sit on it, the undo step names it ("Rotate 3 Atoms about Ti1"), and one
  selected atom about its own centroid gets a hint instead of turning in place; each document
  keeps its own, with the default in Settings › Viewport › Rotate pivot
  (`viewport.rotatePivot`). The Move tool gets 3D arrows, plane squares and exact Δx Δy Δz (or
  Δa Δb Δc) fields. Settings › Viewport › Angle snap gains Custom (`viewport.snapStep`, 0.1 to
  180°). `mace transform` rotates and translates atoms of a structure file by exact amounts
  with the same axis names and pivots (`--about centroid|com|cell|origin|atom:N|x,y,z`).
- **GUI: slice a cube along any plane.** Volume › Slice takes grid planes, Miller planes (h k
  l) and planes normal to [u v w], with Position, Tilt and Twist, a mini unit-cell preview you
  can drag, and Alt-drag in the 3D view; the map previews from the view's grid and is replaced
  by the full-grid plane when it stops. `mace slice CUBE --hkl H K L | --uvw U V W | --axis
  a|b|c` writes the same plane (PNG, SVG, PDF or CSV).
- **Print patterns for black-and-white output.** Settings › Viewport › Print patterns (Off,
  Similar grays, Every element; `viewport.printPatterns`, default Off) and View: Cycle Print
  Patterns put slashes, cross-hatching, stipples and other patterns on each atom's visible
  surface. Export Image (PNG with its own choice, and SVG as `<pattern>` tiles), Export
  Animation and the element legend draw them too: each legend swatch carries its atoms'
  pattern, in an exported image's corner and in Export Element Legend of the open structure.
- **Export Animation and `mace animate`.** File › Export Animation… writes a GIF (one palette,
  optional transparency, loop count), or WebM and MP4 when ffmpeg is on PATH (or
  `MACE_FFMPEG`), of the FREQ view's mode, an optimization's steps, or an MD or NEB trajectory
  (.xyz, .extxyz, .traj), captured from the view or drawn on the server, with FPS, size, scale,
  background, print patterns and every n-th step. `mace animate FILE` does it headless
  (`--mode`, `--list-modes`, `--frames`, `--amplitude`, `--amplitude-scale
  physical|normalized`, `--every`, `--fps`, `--size`, `--background`, `--grayscale`,
  `--patterns`, `--check`, ...); a mode is drawn at its physical amplitude unless
  `--amplitude-scale normalized`, and the server-rendered export uses the FREQ view's own
  scale.
- **GUI: Inspector | Setup tabs and a Basic/Advanced Inspector.** Tabs at the top of the
  Inspector column bring you back from Calculation Setup (also Show Inspector in the palette);
  View › Advanced Inspector shows the niche controls, and in Basic a section ends with "N more
  in Advanced".
- **GUI: Inspector detail setting.** Settings › Appearance › Inspector detail: Remember per
  view (the default: the Basic/Advanced choice kept per view kind), Always Basic or Always
  Advanced. In an Always mode the Inspector's switch, View › Advanced Inspector and "N more in
  Advanced" change only the view on screen, until another view shows. The setting comes before
  the per-view choices, which come before `MACE_GUI_INSPECTOR_TIER`.
- **GUI: an N × M × L cells picker** (1 to 10 per axis, presets, an "=" link) in Inspector ›
  Range & boundary, FREQ › Mode and View › Display Range › N × M × L…, with Build… for a
  supercell; the OPT view repeats whole cells in every comparison layout. `mace plotting --freq
  FILE --freq-supercell N1 N2 N3` repeats cells in the CLI viewer.
- **GUI: FREQ amplitude scale.** Physical (×1 is the zero-point amplitude CRYSTAL prints, with
  an Exaggeration slider to ×100) or Fit 0.5 Å; the header names the scale and a note gives the
  true and the drawn displacement.
- **GUI: arrange the activity bar.** Right-click it to hide, show or move a view, reset it or
  hide the bar; drag buttons to reorder them; View › Activity Bar shows a hidden bar.
- **Band and DOS plots from fort.25.** A BAND or DOSS `.f25` (or `fort.25`) opens in the Plot
  viewer and plots with `mace plotting` exactly as its run's BAND.DAT or DOSS.DAT (checked on
  76 and 80 corpus files); `--f25-run N` picks one run of an appended file. Phonon bands and
  the phonon DOS from a FREQCALC DISPERSI fort.25 plot in cm⁻¹, THz or meV (`--units
  cm-1|THz`). CRYSTAL's own PHONBANDS.DAT drops a point and repeats a stale row in every panel
  after the first, so MACE plots from the fort.25.
- **GUI: categorized plot menus.** Band and DOS plots have Style, Traces, Axes & Ranges,
  Reference and Labels menus, with Energy zero (Auto, Fermi level, Vacuum), the dotted Fermi
  line, k-point labels and the "up"/"down" words on or off (`--no-fermi-line`, `--no-k-labels`,
  `--no-spin-labels`, plotly).
- **`mace opt2d12` takes a functional's name** (`PBE0`, `UHF`, `r2SCAN`, ...) at "Select method
  type" or "Select functional category"; numbers work as before.
- **Mechanical properties and other CRYSTAL23 modules.** Follow-up decks of an optimized
  structure for ELASTCON, ELAPIEZO, PIEZOCON, PIEZOCP, PHOTOELA, EOS, QHA and CPHF/CPKS, with
  every manual sub-keyword and the manual's limits enforced (opt2d12's calculation-type menu,
  choices 4-7, and `mace opt2d12 --calc-type ELASTIC|EOS|QHA|CPHF --elastic-settings JSON`;
  a parent that is not a finished OPT or SP run is refused). `mace analyze elastic OUT`
  reports the stiffness and
  compliance tensors, Voigt/Reuss/Hill moduli, Young's modulus, Poisson's and Pugh ratios,
  anisotropy, Born stability, sound velocities and Debye temperature, piezoelectric, Pockels
  and piezo-optic tensors, EOS fits, QHA V(T), K(T), α(T), and the CPHF polarizability, ε∞,
  refractive indices, β and γ; `mace analyze --extract-properties` stores them (new category
  `mechanical`; ε∞, n, β, γ under `electronic`). `mace completion`, the database scans and the
  GUI sort these runs as ELASTIC, EOS and QHA (folders `completeelastic`, `completeeos`,
  `completeqha`), not as OPT or FREQ: they print the OPTGEOM lines and an OPT END per strain or
  volume. GUI: Calculation Setup (below) and Analysis › Mechanical Properties Results….
- **ELASTIC, EOS, QHA and CPHF as workflow steps.** A workflow can end in these modules after an
  OPT or SP (`mace workflow` custom chains and "Modify this workflow", a spec's `sequence`, the
  GUI builder's Add a step). Each structure's deck is the one `mace opt2d12 --calc-type ...`
  writes from the OPT before the step (the SP without one): its geometry, functional, basis set
  and SCF settings, SCF TOLDEE at least 8 (QHA 10) and MAXCYCLE at least 200. The module block
  is the step's `elastic_settings` (the `--elastic-settings` keys: the planner asks opt2d12's
  module questions, a spec sets it as the step's override, the builder's step form has
  Calculation Setup's module fields and shows the deck it gives); without one CRYSTAL's defaults
  apply. Each step is one CRYSTAL job of a week (7G per core for ELASTIC and QHA, 5G for EOS and
  CPHF; `[resources.ELASTIC]` etc. in the site settings), and nothing is built from it. No
  ready-made template has these steps, so `mace submit --progress TEMPLATE` still refuses an
  ELASTIC, EOS, QHA or CPHF deck. Finite-displacement phonons (opt2d12's choice 8) are no
  workflow step: `mace workflow --show-templates` says so.
- **GUI: Phonons with Phonopy.** Calculation Setup writes the displaced set (below); Analysis ›
  Phonons with Phonopy… submits it with a suggested walltime, collects the forces and draws the
  phonon bands, DOS and thermal properties (THz or cm⁻¹), each step running the CLI command it
  shows.
- **GUI: phonopy and mechanical-property decks in Calculation Setup.** With a finished CRYSTAL
  `.out` in Setup, the calculation types go on after 3 FREQ as opt2d12's menu numbers them: **4
  ELASTIC** (ELASTCON, ELAPIEZO, PIEZOCON, PIEZOCP or PHOTOELA, numbered as the CLI's module
  menu), **5 EOS**, **6 QHA** and **7 CPHF** write their deck with `mace opt2d12 --calc-type`,
  and **8 Phonopy** writes the displaced supercells with `mace opt2d12 --calc-type PHONOPY`;
  SP, OPT and FREQ show their numbers 1-3 too. Each has its form in step 2 and its own Write button, command and
  log in step 3. **Calculation › Regular Calculations** (and the commands `calc.mechanics` and
  `calc.phonopy`) open Setup there. Analysis › **Mechanical Properties
  Results…** (`mace analyze elastic`) and **Phonons with Phonopy…** (1 · Forces, 2 · Phonons:
  the jobs, `mace analyze phonopy` and the plots) read the runs, each with an **Open Setup**
  button to the deck step; right-click a phonopy set folder or one of its files in the
  Explorer for Phonons with Phonopy….
- **GUI: ELASTIC, EOS, QHA and CPHF outputs open as their results.** Clicking such an output in
  the Explorer (its chip reads `ELASTIC`, `EOS`, `QHA` or `CPHF`, outlined as data that opens)
  opens a results document in the plot area, as a transport file opens as its plots: a Results
  tab and one tab per plot of the run. ELASTIC: C and S, the Voigt/Reuss/Hill moduli, Born
  stability per criterion of the crystal system (Mouhat & Coudert), sound velocities and the
  Debye temperature, the piezoelectric, Pockels and piezo-optic tensors, and the directional
  Young's modulus and linear compressibility as a 3D surface or polar cuts in the xy, xz and yz
  planes (a slab: its in-plane moduli in N/m and its in-plane polar plot). EOS: the four fits,
  E(V) with the computed points and P(V) (each fit's curves agree with the tables CRYSTAL prints
  for it). QHA: V(T), α(T) (volume and lattice), B_T and B_S, Cp − Cv and the harmonic Cv of each
  volume. CPHF: ε∞, α and χ(1) tensors, principal values and refractive indices, β and γ; ε(ω)
  for a DYNAMIC run. The Inspector's Calculation section lists the module, its options,
  NUMDERIV and STEPSIZE, the EOS volume range, the QHA temperatures, the CPHF response, the
  functional and the basis, above the Run card. Export ▾ has PNG, SVG, CSV, Copy as TSV and Copy
  CLI Command; Analysis › Mechanical Properties Results… has **Open as Document**. Right-click ›
  Open as Structure still shows the geometry.
- **`mace analyze elastic OUT --plot NAME`** draws those plots with matplotlib (`youngs`,
  `compressibility` with `--shape surface|planes`, `eos`, `pv`, `volume`, `expansion`, `bulk`,
  `heat`, `epsilon`, or `all`; `--format png|svg|pdf`, `-o DIR`, `--style`), from the same
  arrays the GUI draws: Copy CLI Command prints this line.
- **Elastic: shear modulus, Poisson's ratio, sound velocities, anisotropy, hardness, piezoelectric
  coupling.** From C, with ELATE's conventions (Gaillac, Pullumbi & Coudert, J. Phys.: Condens.
  Matter 28, 275201 (2016)): G(n, m) and ν(n, m) with their minimum and maximum over m ⊥ n
  (exact, as the eigenvalues of a 2×2 form, with the m of each) and the global extremes with their
  direction pairs; the universal, Zener and Chung–Buessem anisotropy indices and E, G and ν max/min;
  Pugh's ratio (ductile above 1.75), the Cauchy pressure or relations; the Vickers hardness of Chen
  (2011) and Tian (2012); Clarke's and Cahill's minimum thermal conductivity; the Christoffel phase
  and group velocities of the three acoustic waves (equal to CRYSTAL's SEISMIC VELOCITIES table);
  the longitudinal piezoelectric coefficient d_L(n) or e_L(n) and the coupling k²(n) = d_L²/(s_L ε0
  ε_L) with a given static permittivity (`--epsilon`; else the run's ε∞, an upper bound); a slab's
  in-plane G(θ), ν(θ) and its 2D anisotropy A^SU. `mace analyze elastic` prints them (and `--json`
  has them under `derived`); `--plot shear|poisson|sound|piezo` and the results document's new
  tabs draw them (G and ν as ELATE's min/max envelopes or plane cuts). Diamond: G 513.9–618.3 GPa
  ((C11 − C12)/2 to C44), ν 0.0042–0.106, A^U 0.041; c-BN is auxetic along [110]/[1−10] (ν −0.016).
- **EOS: B(P), V/V0(P), fit residuals, enthalpy and transition pressures.** Each fit's bulk modulus
  and volume along its pressure, the residuals of the computed energies with each fit's RMS and a
  good/fair/poor rating, and H(P) = E + PV per formula unit (the composition read from the output).
  `mace analyze elastic A.out --compare B.out [--fit F]` gives the pressures where the enthalpies of
  two phases of one composition cross (`--json`: `transitions`), and `--plot bp|vp|residuals|enthalpy`
  draws them; the EOS document's Enthalpy tab has **Add phase…** for the same comparison. Diamond's
  fits have residual RMS 0.005–0.023 meV.
- **QHA: Grüneisen parameter, F, S, Cp and Cv along V(T), and the F(V) family.** From a complete
  QHA output: CRYSTAL's Grüneisen table, each volume's harmonic EL, E0, ET, TS, S and Cv
  interpolated to the zero-pressure V(T) (F, S, Cv; Cp = Cv + (Cp − Cv)) and the thermodynamic
  γ_th = α_V B_T V/Cv; V(T)/V0 with the lattice parameters; F(V) at several temperatures from
  CRYSTAL's PVT table with each curve's minimum (at V(T): diamond 11.2263 Å³ at 10 K, 11.2328 Å³
  at 600 K, against 11.2261 and 11.2326 in the HELMHOLTZ table). `mace analyze elastic` prints
  them (`--json`: `qha.thermo`, `qha.gruneisen`), `--plot vratio|gamma|free|entropy|fv` draws them,
  and the QHA results document has the same tabs.
- **CPHF: principal axes, index ellipsoid, birefringence, n(ω) and SHG d_eff.** The eigenvalues and
  axes of ε∞ with n = √ε, the optical class and birefringence (a uniaxial crystal's n_o, n_e, sign
  and optic axis; a biaxial one's 2V) and the indicatrix as a 3D glyph; a DYNAMIC run's n(ω), κ(ω)
  and absorption coefficient when ε has an imaginary part; from β, the SHG d tensor's d11, d22,
  d33, its largest longitudinal and total |d(n)| with their directions and the powder averages, and
  the directional |d(n)| (`--plot indicatrix|refractive|absorption|shg`; `--json`: `optics`).
- **FREQ with INTCPHF: Born charges, ε0 and LO-TO splitting.** `mace analyze elastic` reads a
  frequency run's Born charge tensors (with Tr(Z*)/3 and the acoustic sum), ε∞ and ε0 = ε∞ + the
  vibrational sum CRYSTAL prints, and computes the LO frequencies along x, y, z and the principal
  axes of ε∞ from the mode Born charges, frequencies and ε∞ (CRYSTAL prints none in these runs; the
  Lyddane–Sachs–Teller relation checks them: AgBr's polar mode 139.8 → 165.3 cm⁻¹). The FREQ view's
  **Dielectric** button opens them as a results document; `--json` has them under `born`.
- **Transport relaxation time (`mace tau estimate|strain|fit`).** Deformation-potential theory
  (Bardeen-Shockley 3D, Takagi/Qiao 2D, Beleznay 1D), τ(E) in 3D and τ from a mobility;
  strained SP decks through CRYSTAL's ELASTIC edit and E1/C fits from their outputs. Every
  result prints its method, formula, reference and the RELAXTIM line; `--save tau.json` is
  accepted by `mace analyze --tau-fs`. GUI: Analysis › Transport Relaxation Time…, which takes
  m\* from the BAND and DOSS runs beside the series when m\* is left empty, as `mace tau fit
  --m-star auto` does, and says where each mass came from.
- **`mace tau`: effective masses from the band structure and DOS.** m\* no
  longer has to be typed in. `mace tau fit` (default `--m-star auto`) finds the
  BAND (BAND.DAT or .f25) and DOSS outputs of the same structure beside the
  strain series (same folder, else the folder above and its subfolders, checked
  against the cell), or takes `--band`/`--dos`; `mace tau estimate` takes
  `--m-star auto --carrier --axis --band/--dos`. The physics now uses two
  masses: tau takes the density-of-states mass m_d, the mobility the band mass
  m_c along the transport axis (Herring & Vogt 1956), so RELAXTIM depends on
  m_d alone (`--m-dos` sets it; an isotropic band is unchanged).
  - BAND: a parabola within 40 meV of the edge (`--mass-window`) along every
    path segment through the VBM/CBM, k in bohr⁻¹ checked against the lattice;
    the direction along (or by the lattice symmetry equivalent to) the axis
    gives m_c; degenerate bands are all listed and combined (m_c
    carrier-weighted, m_d summed as their DOS); a path too coarse for the
    window is refused, not fitted.
  - DOSS: m_d from the integrated DOS near the edge (3D, 2D and 1D forms),
    divided by N_v^(2/3) for an edge in N_v equivalent valleys, with its R² and
    a warning that a DOS mass depends on CRYSTAL's Legendre smoothing and the k
    mesh.
  - The output and the JSON say which mass was used and where it came from;
    an explicit `--m-star` wins; with no usable file the "m\* is required"
    error names the files that would give one. The GUI's fit route accepts
    m_star "auto" and returns the masses. Diamond (B3LYP-D3): electrons m_l
    1.62 (literature 1.4–1.56), per-valley m_d 0.55 (0.50–0.57); holes along
    [100] 0.30/0.48 (0.29/0.54).
- **GUI workflows: what a later step can change.** An SP, OPT2 or FREQ step's form
  edits what the CLI planner's customization edits: functional and D3, basis set, SCF
  convergence, OPT type and convergence, FREQ template, NUMDERIV and IR, as plan keys the
  engine reads (`mace workflow --spec` takes `basis_modifications`, `tolerance_modifications`,
  `optimization_type`, `optimization_settings` and `frequency_settings` too). The DFT grid and
  the rest of the SCF block are no longer locked: each row shows the parent step's value as
  inherited ("inherited from OPT (step 1) (XLGRID)") and can be changed for that step alone
  (**Reset** goes back): DFT grid, SCF tolerances, MAXCYCLE, FMIXING, the mixing method
  (DIIS or Broyden), level shifting (LEVSHIFT), SPINLOCK and Fermi smearing. They reach the
  spec as `grid_modifications` (`{"new_grid": "XXLGRID"}`) and `scf_modifications`
  (`MAXCYCLE`, `FMIXING`, `METHOD`, `LEVSHIFT`, `SMEAR`, `SPINLOCK`, `TOLDEE`), which
  `mace opt2d12 --config-file` also reads and writes as its interactive "modify settings"
  answers would. A MAXCYCLE set on a FREQ step is written as set (a value under 200 is a
  warning); left inherited, FREQ keeps its 200-cycle floor. Setup's opt2d12 form shows the
  mixing method, LEVSHIFT and SPINLOCK as rows of their own. The Resources
  section has a start-by-itself switch (`execution.auto_progression`), and Submit
  offers the MSU HPCC node-group exclusions where they apply (`--exclude-amd20`,
  `--exclude-mendoza`).
- **Workflows: spin polarization per step.** Spin polarization was the one SCF setting a
  later step could not change. The step's **Spin polarized** row now shows the step before's
  ("inherited from OPT (step 1) (spin-polarized)") and can be switched for that step alone, so a
  closed-shell OPT can get a tough geometry to converge and OPT2 and the steps after it run
  spin-polarized; spin-polarized stays the default. It reaches the spec as
  `scf_modifications` `"SPIN": true/false`, which the engine hands to `CRYSTALOptToD12` and
  `mace opt2d12 --config-file` also reads; the CLI planner's Advanced OPT, SP and FREQ setups ask
  for it. Spin on writes SPIN alone, as MACE's own spin-polarized decks do; spin off drops SPIN
  and SPINLOCK (a Hartree-Fock deck switches between UHF and RHF), and an odd-electron parent is
  refused. A deck that changes the spin treatment starts from a fresh SCF guess: CRYSTAL's restart
  reader stops on a density matrix of the other spin treatment ("RESTART NOT POSSIBLE -
  OPEN-CLOSED SHELL INCOMPATIBILITY", measured for GUESSPNOSO; the GUESSP entry, manual p. 114,
  does not cover it), so a carried GUESSP is dropped, the deck's title ends with "SPIN on
  (closed-shell parent), fresh SCF guess" (or "SPIN off ..."), the step's row and the spec check
  say so, and the engine's GUESSP restart already skips such a step. A SOC step treats spin
  itself: SPIN is refused there, and its GUESSPNOSO restart from a closed-shell step is refused
  when the spec is checked.
- **Workflows: the k-point mesh per step.** The k-point mesh was the last SCF setting a later
  step could not change: its row stayed locked. The step's **k-point mesh (SHRINK)** row now
  shows the step before's ("inherited from OPT (step 1) (SHRINK 12 24)") and takes the step's
  own: `IS ISP` ("8 16"), the per-axis factors `IS1 IS2 IS3` ("8 8 4"; a slab's third factor is
  1, a polymer's second and third) or `auto`, MACE's mesh from each structure's cell (the rule
  `mace convert` gives a CIF). Reset or an empty field goes back, and the steps after inherit the
  change. It reaches the spec as `kpoint_modifications` (`{"new_k_points": "8 16"}`), which the
  engine hands to `CRYSTALOptToD12` and `mace opt2d12 --config-file` also reads
  (`k_points_for_all_files` takes `auto` too); the CLI planner's Advanced OPT, SP and FREQ setups
  ask for it. Factors the space or layer group makes equivalent are raised to agree, with a note
  in the log and the row, since CRYSTAL stops with SHRINK BREAKS SYMMETRY otherwise. A changed
  mesh keeps the GUESSP restart: the manual asks the restart for the same symmetry, atoms, basis
  functions and shells and allows other computational conditions (p. 114). A one-line mesh's
  own ISP is now kept when the deck writes the per-axis form (P1, slabs, polymers).
- **Two-component runs:** the final total and per-atom magnetization vectors are read and
  stored (`two_component_magnetization*`).
- **Structure analysis (`mace analyze <tool>`).** `porosity` (MACE's own engine, and Zeo++ when
  installed: Di, Df, Dif, accessible and non-accessible volume and area, void fraction,
  channels and pockets, probe presets, `--cube`), `pxrd` (simulated patterns), `peaks`,
  `index`, `refine` (Pawley and Rietveld, Rp/Rwp/GOF), `topology` (coordination sequences,
  point symbols, RCSR's 3645 3-periodic nets bundled plus 21 built-in nets, interpenetration;
  `rcsr import` adds a newer RCSR file),
  `polyhedra`, `bonds`, `morphology`, `planes` and `zeopp`, each with `--json`. GUI: Analysis ›
  Structure Analysis, with pores, crystal shapes, Miller planes and nets drawn in the 3D view.
  See docs/analysis.md.
  Results are kept per structure and name the method, the probe and its radius and the radii
  set. Against Zeo++ 0.3 (`-ha`, same radii) on SOD, LTA, FAU, CHA, MFI and HKUST-1, Di and
  Df agree within 0.05 Å, AV/NAV within 0.005 of the cell, and the channel dimensionality and
  accessible/closed cages exactly; with the IZA convention the native engine gives the IZA
  database's included and free spheres to 0.01 Å. A CRYSTAL slab, polymer or molecule gets a
  box with at least 5 Å of vacuum around its atoms along its non-periodic directions. Pores
  are drawn as closed, smooth, see-through surfaces, each pocket whole around its own center,
  in color-blind-safe bluish green (accessible) and orange (pockets), with opacity, Solid or
  Wireframe, and Color pockets individually.
- **GUI: Structure Analysis runs go on in the background until you cancel them.** Switching
  to another document, another tab of the panel or closing the panel leaves a run going (a
  long porosity run used to look canceled: its status line was gone and the next Compute
  Pores replaced it). The tab's status line comes back with its progress and a **Cancel**
  button, and the Tasks tab lists the run by tool and structure ("Porosity: SOD") with its
  progress, Cancel and, once done, **Open**. A result that lands for another document waits
  there; Peaks & Fit, Planes and the cleavage ranking show their latest result again. Runs in
  two browser windows no longer replace each other.
- **GUI: an Analysis tab in the bottom panel.** Every Structure Analysis result of the
  document in front (or of all open documents) is listed with its tool, time, the settings it
  was computed with (sorbate and probe radius, radii set, grid spacing, engine; radiation and
  wavelength for a powder pattern; simplification, tolerance, model, (hkl), ...), its key
  numbers and its own table (peak list, vertex classes and coordination sequences, every
  polyhedron, facets, the plane). Actions: Show/Hide in 3D, Run Again, Copy Command (the
  `mace analyze` line), JSON and CSV (settings included), Delete Mesh Data and Delete Result.
  The Structure Analysis panel's All Results opens it. Each document keeps its own overlays.
- **Porosity per channel and pocket.** The porosity result (`--json`, the GUI) lists every
  channel system and closed pocket (`features`): accessible or not, dimensionality, probe-center
  and probe-occupiable volume, surface area, its own largest included sphere and center, and
  centroid. The channels add up to AV, POAV and ASA and the pockets to NAV, PONAV and NASA
  exactly; the other numbers are unchanged. The Analysis tab shows them as a table with the
  sorbate, totals and averages; a click on a row draws that channel or pocket in a highlight
  color (`--pore-highlight`) with the rest dimmed and frames it.
- **GUI: Inspector › 3D Overlays.** A structure's Inspector lists the overlays Structure
  Analysis drew on it (pores, a net, a crystal shape, Miller planes), each with its eye and
  Delete (the overlay and its mesh data go from memory; the result stays in the Analysis tab).
  The row picked shows its own controls: for pores the accessible channels and closed pockets
  apart with their colors, Color pockets individually, Solid or Wireframe, opacity, and each
  channel or pocket on its own (shown, or highlighted and framed); for a net, a shape or planes
  their color, style and opacity. Pores start from Settings › Viewport › Pore surfaces; a change
  here stays with that structure's overlay, and Reset goes back to the Settings.
- **GUI: mesh quality and mesh styles for every 3D surface.** One set of presets for pore
  surfaces, volume isosurfaces (densities, spin, potentials, orbitals, differences) and a net's
  spheres: Draft (screening many materials), Standard (the default, the surfaces as before),
  High and Publication (dense triangulation for a figure), with the numbers under Advanced
  (pores: render grid, refine, smoothing, triangle cap; volumes: grid points, refine by cubic
  interpolation, smoothing passes) inside hard limits. Settings › Viewport › Mesh quality is the
  default; the Inspector's 3D Overlays section and the Volume view change one overlay, and only
  that one is made again (pores by the server without the analysis; earlier meshes are kept, so
  going back is instant). On LTA (N₂, 0.25 Å) Draft is 51 k triangles, Standard 72 k, High 292 k
  (about 5 s) and Publication 517 k (about 11 s). Styles: Solid (translucent below opacity 1),
  Wireframe, Solid + edges and Points, Smooth or Flat shading, and the sides drawn (pores: far +
  faint near walls, far only, both sides). Export Image can re-mesh the pore surfaces at
  Publication quality for the image only, and Settings › Viewport › Drop the faint near walls
  while dragging (off by default) turns the view with fewer triangles.
- **Structure analysis on many files.** `mace analyze <tool> FILE...` (porosity, pxrd,
  topology, polyhedra, bonds, morphology, planes) takes several files: one line per structure,
  `--csv PATH` writes one row per structure and `--json` a list of `{file, tool, params,
  result}`. A file that fails is reported and the rest go on (exit code 1); `--cube`, `--out`,
  `--plot`, `--rdf`, `--obj`, `--probe all` and the Zeo++ engines stay one-file options. One
  file prints what it printed before. GUI: select structure files in the Explorer, right-click
  › **Analyze Structures…** (also a folder's menu, Analysis › Structure Analysis and the panel's
  Batch…): one tool and its settings, one background task per file, 1 to 4 at a time (Settings
  › Advanced › Analyze Structures: files at once, 2 by default). The Analysis tab's Batches show
  the summary with the command line's CSV columns (Export CSV, JSON, Copy Command, Cancel the
  Rest), and each file's result is listed with that file when it is open.
- **RCSR nets bundled for topology.** `mace/analysis/rcsr_data/3dall.txt.xz` is RCSR's list of
  3-periodic nets (http://rcsr.net/data/3dall.txt, downloaded 2026-10-22, unmodified, 473 KB
  compressed), so `mace analyze topology` and the GUI's Topology tab name dia, pcu, bcu, qtz,
  sod, fau, lta, cha and the rest with no import step. A list you import is still tried first.
  RCSR states no license or terms for the file; it is redistributed with credit
  (`rcsr_data/NOTICE.txt`: source, date, sha256) and is not under MACE's MIT License. The
  topology output (CLI, `--json` `citation`, GUI) and `mace analyze rcsr status` print the
  citation: O'Keeffe, Peskov, Ramsden and Yaghi, Acc. Chem. Res. 41, 1782 (2008),
  doi:10.1021/ar800124u; it is also in README, docs/analysis.md and docs/citations.md.
- **Force fields, tight binding and ML potentials (`mace calc`).** Single point, optimization,
  frequencies, MD and partial charges on any structure MACE reads, with UFF and UFF4MOF and
  EQeq charges (native), GFN2-xTB, GFN1-xTB and GFN-FF (xtb), DFTB+, and MACE-MP,
  ORB-v3, MatterSim and CHGNet (in the ML environment). `--device auto` uses GPU 0 only (or
  SLURM's GPU), else the CPU. `mace calc list` and `mace calc setup` show what is installed.
  Slabs, polymers and molecules keep their periodicity here and in `mace preopt`. GUI:
  Calculation › Calculators…. See docs/calculators.md.
- **`mace calc --model-file`: an ML model file you already have.** Your own MACE-OFF23, a
  fine-tuned MACE model or a MatterSim checkpoint, on your drive or the cluster's, runs with
  `-b mlip --model-file PATH --model-backend mace-torch|mattersim --model-license-ok`. The last
  flag is required: it states that you hold the model's license and that it allows this use.
  MACE prints that the model is user-supplied and that its license terms are your
  responsibility, reads the file where it is (never downloading, copying or listing it) and
  records its path and sha256 in the report. Command line only; the Calculators panel offers the
  registry's models.
- **`mace mcp`: MACE's tools over the Model Context Protocol** (stdio) for agent frameworks,
  editors and notebooks: files, structures (supercell, slab, standardize, vacuum, clean), deck
  preview and writing, preflight, job submit/status/cancel, output and database queries,
  structure analysis and calculators. Paths stay inside `--root`, `--read-only` offers only
  reading tools, and submitting, canceling or replacing a file needs `"confirm": true`.
  `calc_run` passes on only the `mace calc` options it lists, by their full names, and never a
  model file, its license statement or a Slater-Koster folder (those come from you). `mace
  mcp --check`, `--list-tools`, `--config`. See docs/mcp.md.
- **Shared nodes, sessions and research spaces.** Per-user GUI ports, a session registry (`mace
  gui --sessions`) and loopback on `::1` too (see Upgrading); research spaces
  (`/mnt/research/<group>`) with Quota % and Files % in `mace cluster quota`, the Cluster
  view's Storage tab and File › Open Folder (site.toml `[quota] research_roots`,
  `research_paths`); a Held badge and a Release button for held jobs. docs/gui.md has "Several
  people on one node" and "Windows and VS Code, step by step".
- **The example suite and `mace examples`.** `examples/suite/` has real CRYSTAL23 runs of a
  porous framework (SOD), dense 3D carbon (diamond, an RCSR bcu net), 2D h-BN and graphene (one
  and four layers), 1D trans-polyacetylene and a 0D molecule (EC) across OPT, SP, FREQ, BAND,
  DOSS, TRANSPORT, CHARGE+POTENTIAL, ORBITALS, PHONON_BAND, PHONON_DOS, ELASTIC, EOS, QHA and
  CPHF, with a MANIFEST.json of every file's origin, SHA-256 and status (output, failed run with
  CRYSTAL's line quoted, deck only, n/a with the reason). Diamond (B3LYP-D3), h-BN, polyacetylene
  and EC (HSEsol-3c) cover every type, one material per dimensionality, chained the MACE way: OPT,
  SP at its geometry (`mace opt2d12 --calc-type SP`), then every other run from that SP with the
  decks `mace opt2d12` (FREQ templates 4, 6 and 7; ELASTIC, EOS, QHA, CPHF) and `mace opt2d3`
  write, spin-polarized as MACE writes them (closed-shell results have alpha = beta). Their n/a
  cells are only what CRYSTAL23 does not run for that dimensionality, each with the manual page
  and, where a probe run stopped, CRYSTAL's line: BAND, DOSS, TRANSPORT, PHONON_BAND, ELASTIC, EOS
  and QHA for the molecule, EOS for the slab and the polymer. Checked against reference values:
  diamond's elastic constants C11/C12/C44 1150/123/618 GPa, EOS B0 464.5 GPa, eps_inf 5.39,
  gap 5.99 eV and real phonons with the Raman mode at 1380 cm-1 (exp. 1332; the B3LYP-D3 /
  pob-TZVP-type cell is 0.6% small); h-BN's phonons (up to 1415 cm-1) and gap (5.99 eV); real frequencies for
  polyacetylene and EC. Cube grids are thinned only by strides that divide each axis's point count,
  so a periodic grid stays evenly periodic. The BAND and DOSS runs of SOD and graphene were rerun from spin-polarized
  SPs with today's decks (SOD's SeeK-path BAND). The five DOSS runs were rerun from their SPs (CRYSTAL23, MSU HPCC) with
  opt2d3's defaults at the Standard step, 0.02 eV apart (the preview's 1000 points over every band gave 0.7-2.5
  eV): diamond, h-BN, graphene and SOD a window around E_F, -20..+15 eV with its bounds moved outward into band
  gaps by the BAND runs beside them (diamond -24.2..+15 eV, 1959 points; h-BN -21.4..+15, 1821; graphene
  -23.1..+15, 1906; SOD -23.1..+16.2, 1965), polyacetylene its bands by index (bands 3 to 12, 1855 points, up to
  E_F+17.0 eV), whose -20..+15 eV window had stopped CRYSTAL with "double free or corruption"; so diamond's DOS gives its
  DOS effective mass (0.56 m_e per valley) and C p band edges; a DOSS run's fort.25 (its DOSS.DAT in another
  format) is not shipped. The five TRANSPORT runs were rerun with MURANGE and TDFRANGE around E_F (diamond's E_F
  from its BAND run, its SP's spins being locked) at the Standard TRANSPORT k mesh: NEWK IS 48 (diamond, 49 min
  on 4 cores with BOLTZTRA's scratch files on the shared file system, under 2 min on the node's disk), 16 (SOD,
  24 min), 194 (h-BN), 197 (graphene) and 284 (polyacetylene, under 30 s each); the stored
  suite is 10.4 MB (its limit is now 11 MB: converged transport data compresses less). `mace examples list|hydrate|copy
  DEST|path` (the table now one row per calculation type); `examples/gui/build_examples.py --suite
  --results` rebuilds it and checks that every deck it writes is the one that ran.
  Graphene's SP converges (12 cycles) with SMEAR 0.001, FMIXING 80 and BROYDEN 0.0001 50 2,
  which the OPT deck written from it keeps; its BAND, DOSS, TRANSPORT and CHARGE+POTENTIAL
  decks read the SP wavefunction. Its FREQ cell is n/a: without smearing the semimetal's SCF
  oscillates, and with it CRYSTAL23's analytic gradients are not reliable for a conducting
  system (manual p.127), so the runs gave E2g at 235 and -719 cm-1 where graphene's G mode is
  near 1580 cm-1. `mace examples` and the suite README say why.
- **The top-bar display options work in the volume views.** Charge density,
  potential and spin cubes and the orbital view (they were grayed out with
  "The volume view has its own display options") now take the display range
  (supercell), Show Unit Cell, Show Bonds, Labels, Boundary Atoms, Show Axes,
  View Along a, b, c (and a*, b*, c*), Reset View and the 90-degree turns, the
  same commands as the structure view. A supercell of a cube draws the
  isosurface in every cell with the atoms (surfaces for up to 27 cells); the
  orbital view's Cells fields are the display range itself, so the toolbar and
  the picker never disagree, and the Inspector's Cell box is the Show Unit
  Cell setting. A volume of a molecule has no cell: range, boundary atoms and
  View Along say so, the rest works.

- **`mace queue drain` and `mace queue status`.** `drain` submits held jobs
  of every active workflow while the queue budget has room, in the `[queue]
  order` (`depth`, the default: next steps of started materials first, then
  the oldest first steps; `breadth`; `mixed` with `followup_share`);
  `--dry-run` and `--json`. `status` shows the budget and where it comes
  from, your queued jobs, held work by reason and the sentinel. Every
  completion step, `mace workflow --process` and the GUI (at most every two
  minutes while it is open) drain too. Any other use of `mace queue` prints
  its help and exits 2.
- **The user-wide queue budget** (mace/queue/budget.py): one lock all your
  MACE processes share, a count from `squeue` plus a short ledger of
  submissions squeue does not list yet, a registry of active workflow
  databases, and the held status with its reasons (queue budget full, the
  workflow's max_jobs, SLURM refused it). site.toml `[queue]` gains
  `reserve`, `budget`, `limit`, `order`, `followup_share` and `sentinel`.
- **The `mace-drain` sentinel job** restarts held work when no MACE job is
  queued (see Upgrading).
- **The GUI shows held jobs:** a Held count per workflow in the Workflows
  list, a Held state with the reason in the grid and a note, and in Jobs a
  queue budget line and a *Held* list.

- **mace plotting draws the GUI's band and DOS figure (plotly).** The figure
  builder of the GUI's plot pane moved into a module of its own
  (`js/docs/bandfig.js`, no DOM) and the preset styling into
  `plotpresets.js`; `mace/plotting/plotly_bands.py` is their port, on the same
  readers' data and the same shared presets, and a test runs the GUI's code
  in node to check that both give the same figure JSON for every preset,
  spin scheme, DOS mode and layout. `--backend plotly|matplotlib`,
  `[plots] backend` (folder or site), one kaleido process per run.
- **`mace plotting --band-dos`**: a band structure and its DOS in one figure
  on a shared energy axis, from `--all` and the interactive menu too; with
  matplotlib it is the gallery's band + DOS pane.
- **Spin color schemes** (MACE pink/cyan, Blue/red, Black/vermilion, Custom)
  in `presets.py`, shared with the GUI; `--spin-colors`, `--spin-down-solid`,
  `--units`, and `[plots]` keys with the same names as the flags.
- **DOS smoothing, off by default.** `mace plotting --dos-smooth EV` (a
  Gaussian sigma in eV, 0 to 1), a folder's `[plots] dos_smooth`, and the
  GUI's Settings, Style section and Style menu draw a smoothed DOS, for
  display only and labeled in the plot. Plotly and matplotlib figures, the
  galleries and the GUI take it.

- **Orbitals (CRYSTAL23 ORBITALS).** A new properties calculation type,
  ORBITALS, writes the parent SCF's molecular or Bloch orbitals as Molden
  files (NEWK + ORBITALS, ICAR and ILOC on separate lines, ILOC always 0).
  It is offered in `mace opt2d3`, the workflow planner and specs, the GUI's
  Calculation Setup, Batch Setup and workflow builder, and job scripts copy
  the `.molden` files back. The k points default to the band edges' net: IS 1
  when both edges are at Γ, else IS 2 (all real points); complex k points of
  slabs and crystals are not offered, and two-component (SOC) parents are
  refused because CRYSTAL23 crashes there. A step is complete only when its
  `.molden` files exist. The new `mace.orbitals` reader checks every file
  (orthonormality under the analytic overlap), evaluates Bloch orbitals with
  the lattice sum at CRYSTAL's own atom images, and writes Gaussian cubes in
  `<job>_orbitals/`. `mace plotting --orbitals` picks orbital, k point and
  spin (`--mo`, `--k`, `--orb-spin`, `--part re|im|abs2`,
  `--degenerate-sum`, `--cells`, `--list-orbitals`) and draws them like other
  cubes; the GUI opens `.molden` files in an orbital picker (level diagram
  per k point and spin) on the volume view. The database stores an index of
  the files, k points and levels (`orbitals_*`), never grids. See
  docs/cli.md (mace plotting › Orbitals) and docs/gui.md.
- **`mace plotting --energy-reference` and `--fermi-shift`** (band, DOS,
  `--all`, and the band, DOS and band + DOS galleries). `--energy-reference
  auto` (the default, as before) draws the vacuum scale when the run's POTC
  files (`<material>_POTC.POTC.DAT` and `<material>_POTC.out`) are beside the
  data and E − E_F otherwise; `fermi` draws E − E_F even with a POTC run;
  `vacuum` asks for the vacuum scale and skips a file without the POTC files
  with an error. `--fermi-shift EV` is the GUI's Fermi shift: the energies
  move by −EV, the dashed line and the window stay, so the energy EV above
  E_F becomes the reference; the axis title then reads E − (E_F + EV) (or
  E_vac) and the legend E_F + EV. Without the options every figure is the
  one before them.
- **The GUI's Publication Figure… keeps the band/DOS plot's energy zero.**
  It passes the Fermi shift on screen (dragged or typed) as `--fermi-shift`,
  and with a POTC run `--energy-reference vacuum`, copying the POTC files
  along with the data; it passed only the energy window, so a shifted plot
  exported unshifted, and a POTC run's figure was drawn as E − E_F while the
  page showed the vacuum scale. The shown command draws the same figure in
  the data's folder. `api/plot` takes `shift` and `reference` too.
- **MACE GUI tells you about MACE updates and installs them.** It runs
  `mace update --check --json` in the background (20 s after the start, then
  every 6 hours; Settings › Server sets the channel, release by default, the
  interval, or turns it off) and on demand (**Help › Check for Updates…**).
  An available update shows a quiet "MACE x.y.z available" in the status
  bar; its dialog shows the installed and the new version, the CHANGELOG
  sections in between, and what to know first (`mace update`'s own refusal
  with the `git stash` line, a read-only or another user's install, queued
  SLURM jobs, running GUI tasks, and a requirements change with its pip
  command, run only when you tick it). **Update Now and Restart** updates
  and restarts the server in place (same port, sign-in and session; the
  page reloads), refused while GUI tasks run (or **Update When Tasks
  Finish**); **Update When I Sign Out** runs the update after Sign Out and
  Stop Server, once the server has stopped, and reports at the next start;
  **Not Now** and **Skip This Version**. A server on a network address
  (`--insecure-network`) never updates from the browser. See docs/gui.md
  (Updating MACE from the GUI) and docs/update.md.
- **`mace update --check --json`**: one JSON object for `--channel` (the
  versions, the CHANGELOG sections, the refusal `mace update` would print,
  local changes with the stash line, the requirements change with its pip
  command, the queue counts), for scripts and MACE GUI.
- **Charged systems in Calculation Setup.** A *Charged system* section
  takes the charged-system switches of `mace convert` and `mace opt2d12`:
  `--ion-charges auto`, `--net-charge`, `--site-states`, `--chemod`,
  `--fragment-bond-scale`, `--spinlock` and `--spinlock-cycles`. Setup
  passes them as switches only, on the command it runs and on the command
  it prints and saves, so its deck is the CLI's deck for the same switches,
  byte for byte. The CLI's own refusals show in Problems. Batch Setup takes
  the same switches except `--site-states`, and puts them on every command
  of the batch.
- **Settings › Advanced: cluster defaults.** The site settings as `mace
  site` shows them, with where each value comes from. Set, Unset and Create
  site.toml run `mace site set`, `mace site unset` and `mace site --init`.
  Edits need the page's folder generation and are off while MACE GUI
  listens on the network.
- **Runtime estimate in Submit.** The Submit dialog shows `mace cluster
  estimate DECK --cores N` for the decks it submits, or why it cannot
  estimate. It is advisory and never holds Submit back.

- **`mace site set --folder [DIR] KEY VALUE` and `mace site unset --folder
  [DIR] KEY` set a project folder's `mace-folder.toml` from the shell.** Only
  the GUI's Settings > Save to this folder could write it; the CLI read it
  but had to be hand-edited. Both now use one writer and one set of
  refusals (`folder_settings.save_target`): a symbolic link, a file or
  folder everyone can change, the home folder, a file MACE ignores and a
  file above the folder are never written. The CLI also sets the keys the
  GUI does not (`setup.*_config`, `[submit]`), and refuses a `[submit]`
  value the site's `[folders]` rules would ignore, with the site's reason.
  The GUI now also refuses to save into a folder everyone can write to,
  where MACE would ignore the file it wrote.
- **Job size per calculation type.** Site settings take a table per
  calculation type, `[resources.OPT]`, `[resources.SP]`, `[resources.FREQ]`,
  `[resources.BAND]`, `[resources.DOSS]`, `[resources.TRANSPORT]` and
  `[resources."CHARGE+POTENTIAL"]`, with the same keys as `[resources]`
  (`ntasks`, `nodes`, `cpus_per_task`, `mem`, `mem_per_cpu`, `walltime`).
  Per key, a value chosen for one job wins, then the environment
  (`MACE_SLURM_NTASKS`, ...), then the type's table, then
  `[resources.properties]` (properties types), then `[resources]`, then the
  built-in value. The tables reach every place `[resources]` does: the
  planner's offers, `mace submit` (decks of mixed types in one folder each get
  their own type's size; `-i` asks once per type that has a table), `--array`,
  `--track`, `--progress` plans, `mace workflow --quick-start`, the next steps
  of a workflow and the GUI. `mace site` lists the size and walltime of every
  type and the table each value comes from.
- **Default walltime in the site settings.** `[resources] walltime =
  "24:00:00"` (also `D-HH:MM:SS` and `D-HH`; `MACE_SLURM_WALLTIME` for one
  session) replaces the built-in 7 days (CRYSTAL jobs) and 2 hours
  (properties jobs) in every job script MACE writes and in the walltime the
  planner and `mace submit -i` offer; it goes in `[resources.properties]` and
  the per-type tables too. `--walltime` and a typed answer still win. A
  walltime above the partition's limit is written as set, and `mace site`
  warns about it.
- **`mace site set KEY VALUE` and `mace site unset KEY`** change one setting
  of your own `site.toml` from the shell (`mace site set resources.ntasks 16`,
  `mace site set resources.FREQ.walltime 3-00:00:00`), creating the file as
  `mace site --init` does when it is absent. Comments, blank lines and the
  other values stay as they are; the key and the value are checked before
  anything is written, and MACE prints the value the job scripts now get.
  `docs/cli.md` ("Change the default cores per job") shows them, with the "16
  cores per job, fewer for properties" example; `mace site --init` writes a
  commented `walltime` line and a per-type example.
- **Size-aware job sizes (`[resources] auto = true`).** MACE can size each
  job from its deck: atomic orbitals, irreducible k-points, spins and
  symmetry, read from the parent run's output when it is in the folder, else
  worked out from the deck (basis shells or MACE's bundled basis libraries,
  the space group, SUPERCEL and SHRINK), and the calculation type (an OPT is
  many SCFs, a FREQ one per displacement, a band structure little work). The
  cores, memory and walltime come from simple rules fitted to about 680
  completed CRYSTAL23 runs and checked on other runs kept aside for testing:
  none of those peaked above its suggested memory, and the walltime covered
  90 to 100 % of them per type. Off by default: with it off every job script and planner
  offer keeps its bytes. It can be turned on per type (`[resources.BAND] auto
  = true`, `mace site set resources.auto true`), sits below every value you
  set (a value chosen for one job, the environment, `site.toml`), and reaches
  `mace submit` (one size per group of decks; `-i` offers it; `--array`,
  `--track`), the next steps of a workflow, the planner, `--progress` plans
  and quick-start (the size of the plan's largest input), each with a
  one-line reason such as "~1,800 AOs, 24 k-points x 2 spins -> 32 cores".
  `mace site suggest DECK...` (`--json`, `--type`) prints the suggestion and
  the reason even when `auto` is off; the GUI's Submit dialog shows the reason
  under each deck, from the same function (`GET /api/submit/suggest`).
- **GUI: expand or collapse every section of the right-hand panel at once.**
  The Inspector (when it has more than one section) and Calculation Setup
  have Expand All Sections and Collapse All Sections buttons in their
  headers, also under View › Inspector Sections (Ctrl+Alt+] and Ctrl+Alt+[,
  changeable in Settings › Keyboard; disabled, with the reason, when there
  is one section). Shift-click on a section heading does the same (Alt-click
  too, where the desktop does not take Alt-drag). Which sections are open is
  remembered as before.
- **GUI: resize, reorder, hide and show the Explorer's sections.** Drag the
  line between two sections (Open Editors, Files, Materials.db, Recent) to
  resize them, or focus it with Tab and use the arrow keys; double-click it
  to go back to the default height. The Files section takes the rest of
  the Explorer. Drag a section's heading to move it, or press Alt+Up or
  Alt+Down on the focused heading. Right-click a heading (or Shift+F10) for
  Move Up, Move Down, the sections to show and Reset Sidebar Layout. The
  sections to show are also under View › Explorer Sections (with every one
  hidden, the Explorer says so and offers Show All Sections). Reset Sidebar
  Layout is in the command search and can get a shortcut in
  Settings › Keyboard. The layout is saved with your profile, like the
  panel sizes.
- **GUI: five more themes.** High Contrast Light and High Contrast Dark (7:1
  text, WCAG AAA), Colorblind Safe (Okabe–Ito hues for accents, status,
  plots and axes), Sepia (an e-reader's page: brown text on warm tan paper,
  softer than black on white, warm accents only, for long reading sessions)
  and True Black (OLED),
  beside System (still the default), Light and Dark. Each is a full set of
  design tokens checked for contrast, and plots and 3D views follow it. Pick
  one from cards in Settings › Appearance (pointing at a card previews it),
  under View › Theme, or with Color Theme… in the command search, where the
  arrow keys preview each theme. The choice is saved in your profile.
- **GUI: theme groups and ten editor themes.** The theme pickers (Settings ›
  Appearance, View › Theme, Color Theme… in the command search) show the 18
  themes in labeled groups: Light & Dark (System, Light, Dark, Sepia, True
  Black), Accessibility (High Contrast Light and Dark, Colorblind Safe) and
  Editor themes. The editor themes follow
  their published (MIT-licensed) palettes: Catppuccin Mocha and Latte,
  Dracula, Gruvbox Dark, Nord, One Dark, Solarized Dark and Light, Tokyo
  Night and Tokyo Night Storm. They vary the surfaces, accents, selection,
  borders, status colors, file badges, plot colors and the 3D background;
  the layout and fonts stay MACE's. Every theme is checked for WCAG contrast
  of every text, status, badge, focus, plot and 3D color on every surface it
  is drawn on (AA; AAA for the high-contrast themes), so the few palette
  colors that fell short are lightened or darkened in their own hue. The
  Paper theme is now called Sepia ("paper" still finds it); saved choices
  keep working.
- **GUI: Plot style Publication.** Settings › Appearance › Plot style:
  Default or Publication. Publication draws every plot (band, DOS, runs,
  IR/Raman and transport, volume slices, the Gallery, the FREQ stick
  spectrum) as a figure for a paper, in any theme and on any plot
  background: Okabe–Ito colors after a first series in black (white on a
  dark plot), black axes, frame and outside ticks, larger tick labels,
  heavier lines and no decorative grid; GUI PNG/SVG exports match. For white
  figures choose Plot style Publication with Plot background Light (and the
  3D Lighting preset Publication).
- **Plot styles: a preset per plot family, in the GUI and `mace plotting`.**
  Settings › Appearance › Plot style sets the look of every plot (Same for
  all), and Band & DOS style, Spectra style, Maps & volumes style and SCF &
  run charts style can each take their own. The presets: Default; Publication
  (Okabe–Ito after black, black frame, outside ticks, no grid); VESTA-like
  (maps and volumes: VESTA's rainbow section map with black contours and
  yellow/cyan isosurfaces; other plots draw Default); Presentation (large
  text, thick lines); Print grayscale (black and grays told apart by line
  style and markers); Colorblind safe (Okabe–Ito, cividis maps). Each is a
  small data object in `mace/plotting/presets.py`, shared with the GUI,
  with room for saved presets of your own. `mace plotting --style NAME`
  draws band, DOS, gallery, IR/Raman and cube figures the same way; a
  folder's `mace-folder.toml [plots] style` sets it for the GUI and the CLI.
  GUI exports and the publication figure the GUI
  asks `mace plotting` for are drawn in the preset on screen.
- **DOS projections.** Settings › Plots › DOS projections (and each DOS plot's Plot
  options): Auto, Total only, By element (the element's 3D color, darkened
  where too light to read on the plot), By orbital (s, p, d, f in four
  hues, elements by line style) or Element × orbital (shades of each
  element's color, s/p/d/f also by line style), with DOS total on or off.
  Auto: by orbital for one element, element × orbital for two or three (up
  to 12 lines), by element for more. Projections are named "Mg s", "O p",
  "Mg" in the legend. `mace plotting --dos-colors MODE` (or `--dos-projections`) and
  `--no-dos-total` (or `--dos-total`, over a folder file's `dos_total =
  false`) do the same; the Gallery's DOS panes follow too.
- **Spin styling.** Settings › Plots: Spin up and Spin down colors (blank:
  the plot style's pair, Blue/red by default), Spin down line
  (dashed, dotted, dash-dot, solid) and Spin DOS (Auto: a spin-polarized run
  mirrored, a closed-shell run one-sided; Mirrored; Overlaid). The band
  plot, the DOS, the Gallery and `mace plotting` (`--spin-style`,
  `--spin-up-color`, `--spin-down-color`, `--spin-dos`) follow them, and
  `mace plotting --gallery` and the Gallery's command too. A Gallery DOS
  pane follows the DOS plot's rule (with both spins every projection solid,
  an element's orbitals shaded by their weight in the window).
- **Maps: colormap and contour style by preset.** A 2D map and a volume's
  slice take the Maps & volumes preset's colormap; a map's Plot options add
  Contour style (filled, lines or both).
- **GUI: a light or dark plot in any theme.** Settings › Appearance › Plot
  background: Follow theme (the default, as before), Light or Dark. Band,
  DOS, run (SCF and optimization), spectra, volume-slice and Gallery plots
  then draw on their own surface with matching text, grid, axes and series,
  and PNG/SVG exports match what is shown. The 3D view's White or Black
  background (Settings › Viewport › Background) now also keeps its axis
  triad, labels, cell lines and selection legible when it is the other
  lightness from the theme, for example a white 3D view in a dark theme.
- **GUI: element color palettes.** View › Element Colors… edits the colors
  atoms are drawn in on a periodic table, with a color picker and a reset to
  the preset per element, and every 3D view, the periodic-table picker, the
  slab preview and exported images show the change at once. Presets: VESTA
  (the MACE default), Jmol (CPK) and a new colorblind-safe scheme. Save your
  own palettes by name, rename or delete them, set one as the default, and
  export or import them as JSON. They are kept in
  `~/.config/mace/element_colors.json`, so the default follows you to any
  browser. That default is your own choice: a folder's `color_scheme` still
  wins while its folder is served, and a change made only for this session
  is not saved as the default. A folder file can name any preset (`vesta`,
  `jmol`, `cvd`, `legacy`); a palette of your own is not saved to a folder.
  The periodic table is one tab stop: the arrow keys move between elements,
  Enter picks one, and each element is announced with its color.
- **`mace plotting --palette NAME`.** Structure SVGs, FREQ mode views and
  cube atom overlays draw atoms in the GUI's default palette (or the one
  named), through one loader shared with the GUI.
- **Element legends for figures, in the GUI and the CLI.** File › Export
  Element Legend… (and the 3D view's, the Explorer's and Batch Setup's
  menus) makes a legend of one structure's elements, or the union over
  selected files, a folder, a Batch Setup selection or all open documents,
  in the element palette, with a live preview: vertical, horizontal or grid
  layout, circle or square swatches, sizes, symbol and/or name, sort order,
  text and background colors. It exports editable SVG (one group per
  element, text as text), PNG at a chosen DPI (transparent or not) and
  TSV/CSV/JSON tables (symbol, name, Z, hex, RGB). Export Image… can put
  the legend in a corner of the picture. `mace plotting --legend [FILES or
  FOLDERS]` (with `--palette`, `--legend-*` layout options, `--format
  svg|png|tsv|csv|json` and `--dpi`) writes the same file through the same
  function. A PNG legend is at most 50 megapixels; a larger one is refused
  with the DPI that fits.
- **Edit a band structure's k-path: on the plot, and before the BAND run.**
  One editor shows the path as a strip of chips, the way the plot's k axis
  reads it (Γ → M → K → Γ … A | L → M). Drag a segment or a jump (`|`) to
  reorder; click a segment to reverse it; hide or remove it; Jumps first,
  Jumps last and Continuous only rearrange the parts; Reset to computed path
  undoes it all. Pointing at a control marks what it will change, in the
  strip, on the plot and in the Brillouin zone view, before you click. Every
  control has a tooltip and works from the keyboard, with undo and redo.
  - *Band plot (Plot Options):* the plot follows each change from the
    BAND.DAT already there, with no new run. The CSV export and the
    Publication Figure use the edited path, and Save as preset keeps an edit
    for other plots with the same points.
  - *Calculation Setup (opt2d3 BAND):* the same editor on the path the deck
    computes, plus Add point (a label and fractional coordinates) and a
    warning when the path skips a high-symmetry point. The deck preview
    follows each change.
  - *CLI:* `mace opt2d3` at a terminal asks "Edit the band k-path?" after the
    BAND settings (default No; `--edit-kpath` asks it with piped answers
    too) and opens a small text editor with the same operations. The edit is
    saved as the `band_path` key of the configuration file, which Calculation
    Setup writes too (Crystal_d3/README.md), by point labels, so it carries
    over to other materials. `mace plotting --band FILE --band-path
    EDIT.json` draws a band structure along an edited path.
  - With no edit the deck is byte-for-byte the one written before. An edited
    deck says `(edited)` in its title.
- **A view of the first Brillouin zone with the k-path.** Beside the k-path
  editor (band plot and Calculation Setup) a small 3D view shows the zone
  of the run's cell (the Wigner-Seitz cell of the reciprocal lattice; a
  slab's 2D zone, a polymer's segment), the reciprocal axes b1 b2 b3, the
  high-symmetry points labeled as on the band plot (F₀, Δ₀, …), and the path
  as arrows in the direction it runs; hidden segments are faint and dashed,
  a jump is a dashed connector, and a point outside the first zone is
  marked and named under the view (the same state one reciprocal vector
  over, but a path to it leaves the zone). It is linked both ways with the
  strip: the segment under the pointer in one is marked in the other and on
  the plot, and a click on a segment selects its chip. In Setup a click on a
  point (or its button under the view) adds a segment to it. Drag to turn
  it, scroll to zoom; it follows the theme and the UI scale.
  `mace plotting --bz` draws the same zone and path as a figure (PNG and
  SVG; `--band-path` for an edited path), with the same geometry.
- **Every optimization point's SCF, not only the first.** CRYSTAL writes
  the SCF cycles of an optimization's later points to `SCFOUT.LOG` in the
  scratch directory. The CRYSTAL job script now copies it back next to the
  output as `<job>.SCFOUT.LOG` when this run wrote it (an older one left in
  scratch, or none, changes nothing), and the SCF timeline reads it: the
  run view's Step and Run Analysis › SCF list every point (matched to the
  point by the energy its SCF ended with), Latest is the last point, and
  `mace analyze --convergence FILE --scf --step point:N` prints any of
  them. Generated job scripts gain those four lines and nothing else.
- **GUI: a single-point output opens with its SCF convergence.** An SP
  `.out` opens as a structure (no run view), so its SCF was only in Run
  Analysis. The inspector now shows the SCF card as its first section,
  followed by the Run card (which a single point opened in the structure
  editor lacked), with the same controls as the run view's card and a
  re-read every 15 s while the output grows; a FREQ output shows it under
  Mode. Optimizations keep the card in the run view's Timeline.
- **GUI and CLI: SCF convergence, cycle by cycle.** The run view has an SCF
  card under Energy along the run: |ΔE| per SCF cycle on a log axis against
  the TOLDEE the run used (read from the output, or the CRYSTAL23 default
  with its source), or each cycle's energy minus the last, with the notable
  cycles marked: Fock/KS mixing, DIIS taking over, a SPINLOCK's release, a
  "possibly conducting" state, quasi-degeneracy warnings and TOO MANY
  CYCLES. Step picks the SCF when the output prints several (Latest by
  default, which follows a running job); Units, Copy TSV (with the spin
  density of a spin-polarized run) and Open as Plot work as on the energy
  card. Run Analysis › SCF draws the same with a step picker and reads an
  output still being written again every 15 s, so a single point's SCF can
  be watched live; the inspector's run card has an SCF button. `mace
  analyze --convergence FILE --scf [--step latest|first|N|point:N] [--unit]
  [--json]` prints the same data, from the parser `mace status`'s ETA
  already uses (out_convergence).
- **Time left for IR/Raman by CPHF/CPKS.** `mace cluster job` and the
  Job document now give a range for the CPHF/CPKS stage of a FREQ run
  with intensities (cycles per field direction from the directions already
  done, the range of MACE's test runs before the first finishes; time from
  the last cycles), a bound for the IR/Raman tensors (at most the CPHF
  stages' time), and the central point that follows them (0.75-1.75 x the
  reference SCF). Tested on the 9 test runs with CPHF, each predicted
  without its own material's runs: cycles left covered 79 %, time left
  84 %, tensors 90 %, central point 86 %; all marked "rough" (9 runs, one
  with Raman).
- **Time left for properties runs, block by block.** A properties run
  (BAND, DOSS, ECH3/POT3, BOLTZTRA) shows each block of its `.d3` as done,
  running or pending, with how long the done ones took; DOSS, POT3 and
  BOLTZTRA get a range scaled from the block before them (the ratio's range
  over half of MACE's test runs, checked on the other half: DOSS 36 of 36,
  POT3 26 of 28; BOLTZTRA from 4 runs), marked "rough". A run still in its
  first block says it has no earlier block to scale from.
- **Progress for EOS, ELASTCON and ANHARM runs.** A deck with an EOS,
  ELASTCON or ANHARM block shows which volume, strained configuration or
  X-H distance runs and how many there are (from RANGE, DEFORM x NUMDERIV
  or POINTS26, else CRYSTAL23's defaults: 6 volumes, 7 points; ELASTCON's
  strain count is CRYSTAL's own symmetry analysis, so it is unknown
  without DEFORM), with time left from the units already done. MACE has no
  test run of these kinds, so the counts
  follow the CRYSTAL23 manual and every range is marked "rough"; the run
  ends only at CRYSTAL's own end, not at each unit's OPT END.
- **Metals and stalled runs in the time-left estimate.** An SCF that has
  printed "POSSIBLY CONDUCTING STATE" gets a wider upper end (x1.5, chosen
  on half of MACE's test runs): on the other half the metals' cycles left
  were covered 74 % of the time before and 89 % after, insulators unchanged
  at 95 %. A running job whose output has been silent for 10x its current
  stage's time per step (and at least 30 min) reads "possibly stalled"; no
  finished test run was ever silent for more than 6.9x. GUESSP restarts keep
  their flag but no narrower range: the only two GUESSP test runs are
  1000-cycle slab SCFs, too few to justify one.
- **Time beyond the job: queue wait, arrays, workflows.** `mace cluster
  job ID` and the GUI's Job document add, under "Beyond this job": a
  pending job's queue wait (SLURM's own start estimate, as `squeue --start`
  shows it, labeled "queue wait estimate from SLURM"); when an array's last
  task should end (time per task from its finished tasks, before any
  finished from this task's own estimate, pending tasks starting at their
  SLURM estimate); and the rest of a workflow (each planned step after this
  job from the history model's nearest finished runs, plus this job's time
  left; later steps' queue waits are not estimated and the text says so).
  All "rough": no array or workflow history was available to test them.
  The GUI's run card (inspector) now also shows the time-left levels of an
  output still being written, read again every 30 s.
- **`mace status` / `mace monitor --status` show each job's time left.** A
  compact ETA column per active tracked job ("~2.1 h (1.4-3.2 h) rough",
  ">= 1.4 h", "possibly stalled", "starts in ~3.0 h (SLURM)" for a pending
  job; blank when unknown) and a footer with the array and workflow totals,
  from the same functions as `mace cluster job`. SLURM is asked once for the
  table (the cached squeue, plus one sacct when an array is listed).
  `--summary` is unchanged.
- **GUI split view: tabs now also drag back.** Tabs now also drag from the
  right editor group to the left, not only across to the right. Dropping a
  tab on a tab strip puts it at that position, which
  also reorders tabs within a group. Dropping it on the other group's editor
  area moves it there, and dropping it on the right half of a single group
  splits the editor. Esc cancels a drag. Closing the right group's last tab,
  or moving that tab out, closes the group. Closing the left group's last
  tab brings the right group's documents back to the left.
- **GUI split view from the keyboard.** Shift+Left and Shift+Right move a
  focused tab.
  The tab menu has Move Left and Move Right. View › Editor Groups adds Focus
  Left Group and Focus Right Group (no default key, because the browser
  reserves Ctrl+1 and Ctrl+2). Each tab strip is labeled with its group for
  screen readers, and moves are announced.
- **GUI: more ways to hide and restore panels.** The Explorer, the
  Inspector and the bottom panel can be hidden and brought back in more ways.
  - **To hide one**, use the × in its header (the Inspector always has a
    header bar with its name and the ×, however many sections it shows), its key (Ctrl+B, Ctrl+Alt+B or
    Ctrl+J), View menu, the command palette, its toggle at the right of the
    status bar, or drag its splitter past its smallest size.
  - **To bring one back**, click the slim tab left on that edge of the
    editor. Its tooltip names the key. The status-bar toggles and the View
    menu checkmarks show which panels are open.
  - **View › Hide All Panels** (Ctrl+Shift+F) hides all three. Running it
    again, or clicking the floating Show Panels pill, brings back exactly the
    panels that were open.
  - The first time you hide a panel in a session, a toast says how to get it
    back. Its "Don't show again" choice is saved in your profile.
  - The layout is saved and restored across reloads. In a narrow window
    (below 1100 px), the Inspector's edge tab opens it as a drawer.
- **Plot Gallery** (Analysis › Plot Gallery…, or Plot Gallery in the
  Explorer's menu of a folder or of picked files): many outputs' plots of one
  kind in a grid of panes. The set is a folder, the Explorer's selection, a
  Batch Setup folder or an open database's (filtered) materials; the kind is
  band structure, DOS, band structure + DOS, IR, Raman, the energy along each
  optimization, SCF convergence or structure thumbnails. Columns, shared or
  independent axes, one energy window around E_F for every band and DOS pane
  (it opens on Settings' band/DOS window),
  One at a Time (arrow keys, wrapping), and a caption table (material id,
  formula, band gap and energy from the `materials.db` beside the files).
  Export the grid as one SVG or PNG figure and the captions as CSV. A set
  over one page (200 panes by default, 25 to 500) is paged, with global pane
  numbers and captions numbered by page; the selection limit is 5000 files.
  Panes are drawn as they come into view and dropped when they leave it.
  Plot Gallery… on a set whose gallery is open goes back to that tab.
- `mace plotting --gallery KIND FILES/FOLDER [--cols N] [-o OUT]
  [--independent-axes] [--caption-csv PATH] [--max N] [--page P] [--db PATH]`: the same
  grid as one figure (SVG, PNG or PDF) and the caption table, from the same
  code; the GUI's export runs this command, and the line it shows always
  names the energy window of a band or DOS gallery.
- A database update that stopped before its end (a CPU-time limit, a kill, a
  cancel) is continued by the next `--skip-unchanged` update ("Only new and
  changed files"), which now says so: "Resumed: N of M already done", in the
  terminal, in `--progress-json` (`{"resumed": {...}}`, first) and in the
  summary. The GUI's update names a CPU-time-limit stop and how to continue.
- **Folder settings (`mace-folder.toml`).** A project folder can carry its
  own defaults for everyone who works in it: display options (element
  colors, atom style, bond cutoff, unit cell, projection), plot defaults
  (energy unit, band/DOS energy window and Fermi shift, log |ΔE|),
  Calculation Setup defaults and presets, Database view columns, and Submit
  job size and walltime per job kind. The file is commented TOML, found by
  walking up from the folder, safe to keep in git (data only, checked keys,
  paths stay inside the folder). A value changed in the GUI session or given
  on the command line wins over the folder's, which wins over your own
  defaults. Settings shows where each value comes from and saves it to the
  folder, as your default, or resets it to yours; Settings › This folder
  lists the file. `mace plotting`, `mace opt2d12`, `mace opt2d3`,
  `mace convert --batch` and `mace submit` honor the same file (the GUI's
  Publication Figure and gallery export draw with the folder's band/DOS
  window, and the command they show names it; GUI Setup says when a folder's
  `opt2d12_config`/`opt2d3_config` preset is not used there); cluster
  resources stay within the new `site.toml` `[folders]` rules. Without the
  file nothing changes. See docs/gui.md, "Folder settings".
- Calculation Setup and `mace convert` start a deck made from a CIF with the
  functional and basis set from Settings or the folder's `[setup]`
  (`mace opt2d12` uses that functional only where the parent's cannot be
  used; follow-ups keep their parent's method). Interactive `mace plotting`
  offers the folder's energy window, and workflow plans take the folder's
  `[submit]` walltime as they take its job size.
- Settings › Plots: the band/DOS energy window and Fermi shift new plots
  open with; Settings › Files and data: the Database view's columns.
- **`mace recover` fixes failed tracked runs and resubmits them.** It finds
  the failed calculations in the tracked database, classifies each failure
  the way the queue manager does (the shared CRYSTAL error table), and shows
  a table of the calculation, its error class, the proposed fix and the
  retries used of the limit (per error type and per lineage). After a
  confirmation (or `--yes`) it applies the fixes and resubmits through the
  queue manager's own recovery path, so tracking, a workflow step's
  `workflow_id` and step (the workflow goes on when the recovered run
  completes) and the retry limits hold as in the job callbacks. Each
  resubmission takes the shared queue lock and checks again that the
  calculation is still failed, that no newer run of it is submitted or
  running, that `squeue` lists no job of its deck, and that the queue has
  room (`--max-jobs`, `--reserve`): two runs never resubmit one calculation
  twice. `--dry-run` shows the diff of every file a fix would write and the
  `sbatch` command; `--calc-id`, `--dir` and `--errors` scope the run;
  `--json` prints the plan. Calculations without an automatic recovery are
  listed with the reason, and so are the steps of a paused or canceled
  workflow, which are left alone until the workflow is resumed (the job
  callbacks leave them alone too); the check is made again under the queue
  lock just before each resubmission. The dry run copies the files it fixes
  to `$TMPDIR`, or next to the database, never into the system `/tmp`. A job that ended more than
  `MACE_RECOVER_MAX_AGE_DAYS` (default 3) days ago, which the callbacks never
  resubmit, gets its own question (`--include-stale` with `--yes`). A fix
  that leaves the job script alone submits the existing `<job>.sh` as it is
  (`--overwrite-sh` writes it again from the template).
  `--prepare-only` keeps the 1.1.5 behavior (write the fixed files, print
  the commands).
- **Recover in the GUI's Jobs panel.** A failed tracked job under *Finished*
  has **Recover…**, and **Recover Failed…** covers the whole folder: both show
  the `mace recover --dry-run` text and the command, then run that command
  (`mace recover --yes`), the CLI itself. Recover Failed…'s command names
  the calculations its preview offered (`--calc-id`), so one that fails
  after the preview is not resubmitted unseen. Refused while MACE GUI listens on
  the network, like Submit and Cancel.
- **`mace update`**: moves this MACE git checkout to the newest `release`
  (`vX.Y.Z` tag), `preview` (`vX.Y.Z-preview` or final, whichever is newer)
  or `latest` (`origin/main`), safely: it refuses with local changes (listed,
  with the `git stash` line) or local commits, never forces or resets, shows
  the CHANGELOG sections in between and asks first (`--yes`, `--dry-run`).
  Tags on your branch's upstream are fast-forwarded (so `git pull` keeps
  working), others get a `mace-<tag>` branch. When requirements changed it
  lists the new packages, names the Python that runs MACE (venv, conda
  environment or system/module Python) and asks whether to run pip now or
  leave it to you (system Python: `--user`, default "myself"); without a
  terminal or with `--yes` it only prints the command, `--pip`/`--no-pip`
  decide without asking, and a failed pip run keeps the code update and says
  so. It checks `mace_cli --version`, and warns when
  your SLURM jobs or a `mace gui` server run this code. `--check` reports
  every channel. A release tag moved on GitHub (a preview's `vX.Y.Z` retagged
  `vX.Y.Z-preview`) is followed, with a note. `--remote [PROFILE]` does the same in the cluster's checkout
  over a `mace gui connect` profile (works with an older cluster MACE and
  with 2FA). See docs/update.md.
- **Standalone connect for MACE on the cluster only**: the scripts take
  `--update-remote [release|preview|latest]` (`-UpdateRemote`) to update the
  cluster's MACE first, print the cluster's MACE version on connecting, and
  are published with `scripts/SHA256SUMS`; docs/gui.md ("Only MACE on the
  cluster") has the download-and-verify lines for a release tag.
- **`mace gui connect --check`**: read-only diagnostics of the ssh setup a
  connection needs, one `OK`/`WARN`/`FAIL` line per finding with one exact
  fix line under each problem. It checks the `ssh` command and its version
  (Windows: OpenSSH 8.1+ and Windows' own OpenSSH), `ssh -G` for the gateway
  (user, host name, key files, `ProxyJump`, connection sharing, an
  email-like or unresolvable gateway) and for the node (what connect adds for
  the jump hop, and whether a plain `ssh -J` would ask for the node's
  password), the agent (`ssh-add -l`, fingerprints only, matched against the
  key's `.pub`; Windows: the ssh-agent service), and the permissions of
  `~/.ssh`. Then, unless `--no-net`, it logs in to the gateway and to the
  node by each hop running only `true` (`BatchMode=yes`; a 2FA gateway is
  reported, not probed; a live `ControlMaster` connection is reused) and
  ends with the hop that works and the exact `mace gui connect` line.
  `--fix-config` prints a suggested `~/.ssh/config` block from `ssh -G`
  (never written). It reads no private key and asks for nothing. The
  standalone scripts have it too, with the same messages:
  `mace-gui-connect.sh --check` and `mace-gui-connect.ps1 -Check`. See
  docs/ssh-setup.md, "Check your setup".
- **`mace gui connect` names an unreachable host**: "cannot reach host
  <host> (timeout / DNS / connection refused / no route)", after at most 20
  seconds (`-o ConnectTimeout=20`, unless an `--ssh-option` or your ssh
  config sets its own; the nested hop's inner ssh gets yours too),
  and warns before connecting when the gateway matches no `Host` in
  `~/.ssh/config` and does not resolve. The scripts do the same.
- **A remote MACE older than this computer's** is a warning that names the
  cluster install to update (`git -C <folder> pull`; the server now reports
  its install folder).
- **The node's `mace` command is looked for**: when the default `mace` (or a
  one-word `--mace` path) is not there, the node's login shell tries
  `mace_cli` in that path's folder, `$MACE_HOME`, `~/mace` and `~/MACE`, and
  connect says which one it used.
- **Total ZT of a TRANSPORT run with your lattice thermal conductivity.**
  `mace analyze --extract-properties --kappa-lattice VALUE|FILE` stores
  `transport_zt_total_max`, the highest ZT = S²σT/(κₑ + κ_L), where κ_L is in
  W/(m·K). Give one value, or a CSV of `T,kappa_L` rows, which MACE interpolates
  linearly and never extrapolates. If the table does not reach every
  temperature of a run, MACE stores no total for that run, names the
  missing temperatures, and removes a total an earlier extraction stored for
  it. MACE also stores where the peak is, κ_L and κₑ there, τ, where κ_L came
  from (the value, or the table's path and sha256), and the fingerprint of
  the `.out` and `.dat` files the total was computed from. The electronic
  keys (`transport_zt_electronic_max` and the others) are never changed. A
  later extraction without the flag keeps the total's rows while those files
  are unchanged, and removes them, saying so, once they have changed. One
  κ_L for the runs of more than one material is warned about, naming them.
  For an open-shell run σ and κ₀ are the alpha + beta totals (see Fixed).
  SIGMA.dat and KAPPA.dat hold σ and κ₀ at the run's RELAXTIM relaxation time
  (CRYSTAL23 manual Eq. 14.4; the files are in SI units, not per τ). τ cancels
  in ZTₑ but not in the total, because κ_L has no τ. MACE therefore uses the τ
  printed in the run's `.out`, or `--tau-fs FS`, which scales σ and κ₀ by
  τ/τ_run, and stores no total when the `.out` does not give τ. In the GUI,
  ZT in the transport plot's Quantity choice draws ZTₑ and, once you enter a
  lattice κ_L (a value, or a CSV named as it sits beside the run, else from
  the served folder) and optionally τ, the ZT total
  curve beside it. Its numbers are the CLI's, computed by the same code.
  docs/cli.md (`mace analyze`) and docs/gui.md
  (Transport) describe it.
- **Transport plots of every quantity a run's files give, from any of them.**
  Open any of a BOLTZTRA run's SEEBECK, SIGMA, SIGMAS, KAPPA or TDF files in
  the GUI. As a density volume offers its run's potential, the plot finds the
  run's other files beside it, and its **Quantity** choice offers, in the same
  document:
  - the five files' own quantities;
  - quantities derived from them on the run's own μ/T grid:
    - the power factor S²σ in µW/(cm·K²);
    - κₑ = κ₀ − TσS²;
    - ZT = S²σT/(κₑ + κ_L), or without κ_L, ZTₑ (κ_L = 0), labeled an
      upper bound;
    - the Lorenz number κₑ/(σT) in 10⁻⁸ W·Ω/K², beside Sommerfeld's
      L₀ = 2.44;
    - σ/τ and PF/τ at the run's RELAXTIM. MACE reads τ from the `.out`, else
      the `.d3` (CRYSTAL's 10 fs without RELAXTIM), and the plot says which.

  A quantity the files do not allow is grayed, with the reason (for example,
  that it needs the run's KAPPA.dat). Files on different grids are refused,
  not interpolated. Other controls:
  - the temperature: one, or all;
  - the component: xx, yy, zz, their average, or all three;
  - the axis: μ, or the carrier concentration in cm⁻³ (p- and n-type apart).

  **Publication Figure** and **Copy CLI Command** carry all of these to the
  new `mace plotting --transport FILE` (`--quantity`, `--component`,
  `--temperature`, `--x-axis`, `--kappa-lattice`, `--tau-fs`), which finds
  the files the same way and draws the same curves (one module,
  `mace/utils/transport_plot.py`). Checked against a hand calculation at a
  grid point of a real run. docs/cli.md (Transport plots) and docs/gui.md
  (Transport) describe it.
- **`mace opt2d12 --d12-file DECK` takes a deck as the parent** (no
  `--out-file`): the new deck has the deck's own geometry records and its
  settings, as an `.out` follow-up takes its settings from the `.d12` beside
  it, and is named `<deck>_<calc>_<functional>.d12`. Asked for the deck's own
  calculation with its settings, it gives the deck back (checked on all 324
  such decks among MACE's test files). Decks whose geometry is elsewhere (EXTERNAL,
  DLVINPUT) or edited after the atoms (SUPERCEL, ATOMSUBS, SLABCUT, a
  MOLECULE extraction from a crystal, ...) are refused with a pointer to their
  run's `.out`. `--out-file` with
  `--d12-file` is unchanged.
- **GUI: Calculation Setup from a `.d12` or a finished `.out`, no CIF
  needed.** Right-click a `.d12` in the Explorer (**Set Up Calculation**) or
  open it with Setup open: the printed command is `mace opt2d12 --d12-file`
  and the deck is the CLI's, byte for byte (SP, OPT, FREQ; properties need a
  run's `.out`). Step 1 names the parent (`.out` or `.d12`) and the command,
  each field says "from parent .out" or "from parent .d12", and the CLI's
  warning about the parent (an unfinished optimization: the deck has its
  starting geometry, as on the command line) is shown with it. Batch Setup
  has a *Decks (.d12) as parents* filter.
- **GUI: Submit… and Batch Prepare + Submit… in the Setup sidebar.** Submit…
  writes the deck Setup previewed (Save with Write decks now) and opens the
  Submit dialog on it; Batch Prepare + Submit… opens Batch Setup on the
  file's folder with this kind of file, this calculation, this file as the
  representative and the changed fields. Nothing is submitted without the
  Submit dialog's own click, and while the GUI is open to the network Submit…
  refuses before writing anything.
- **Workflow specs, workflow status and pause / resume / cancel (the CLI
  half of the GUI workflow builder).**
  - *Specs:* a workflow spec is one JSON file that describes a whole
    workflow: its inputs (CIFs or decks), a template or any step sequence,
    and per step a Calculation Setup file (`settings_file`), `overrides` and
    job resources (a step's `constraint` becomes the `#SBATCH --constraint=`
    line of every job of that step, recoveries included). `mace workflow
    --spec SPEC` checks it and shows every
    step's settings and resources with where each value comes from;
    `--write-plan` writes the plan (for decks, in the decks' folder), which
    you launch with the new `mace
    submit --progress-plan PLAN` (decks) or `mace workflow --execute PLAN`
    (CIFs). A step the spec leaves alone is the template's step, byte for
    byte.
  - *Decks in step folders:* `--progress-plan` (what New Workflow runs for `.d12` decks)
    copies each deck into `workflow_outputs/<id>/step_NNN_<TYPE>/<material>/` as
    `<material>_<type>.d12`, with the `.f20`, `.ext` and, for a GUESSP restart, `.f9` its job
    script reads, and submits it there with a new job script, as every later step runs. An
    EXTERNAL deck takes its geometry file as `.ext`, also one its own job script copied to
    fort.34 (a `$JOB.gui`, say); a deck with none is refused before anything is submitted. A
    deck with OPTGEOM RESTART gets a new scratch directory there, without the OPTINFO.DAT of
    its earlier run, so its optimization starts over; the launch says so (run it in place to
    continue it). The decks' folder is left as it is, and `--overwrite-sh` does not apply. A
    deck whose `.out` is a finished run of its type is not run again: its row is recorded
    completed with that output, where it is, and its next step is submitted at launch; a deck
    changed after its `.out` was written, or whose `.out` is a symlink, runs again, and
    `--rerun-finished` runs every deck. Two decks that give the same material name are
    refused.
  - *Status:* `mace workflow --status ID [--json]` shows each material's
    step states (planned, queued, running, completed, failed, paused, and
    so on) and each running step's time left; `mace workflow --list
    [--json]` lists the folder's workflows, including ones started from the
    command line and plans written by MACE 1.1.4 and 1.1.5.
  - *Pause, resume, cancel:* `mace workflow --pause|--resume|--cancel ID`.
    While a workflow is paused or canceled, finished jobs are recorded but
    nothing new is submitted; `--resume` starts the steps held meanwhile;
    `--cancel` lists the workflow's own queued and running jobs, asks (or
    `--yes`), and cancels only those; if `scancel` fails for some, each job
    is reported as canceled or not. `--resume` and `--process` wait for any
    job callback that is setting up a next step, so no step is submitted
    twice. A workflow that records into the folder's shared `materials.db`
    resumes only its own calculations.
- **The GUI's Workflows view (read only).** View › Workflows (also under
  Calculation and in the command search) lists every workflow under the
  folder, up to two levels down, including ones started from the command
  line and plans written by MACE 1.1.4 and 1.1.5. A workflow shows as a grid
  of materials by steps, each cell in plain words (Not started, Starting,
  Queued, Running, Finishing, Completed, Failed, Being recovered, Blocked,
  Not submitted, On hold, Paused, Canceled), the same states as `mace
  workflow --status`; a running step shows its time left and a progress
  bar. Selecting a step shows its job, run time, progress, attempts and
  error, with buttons to open its output, input deck, job script and Job
  Details. The view updates itself: each poll of your jobs that changes a
  step sends `workflow.changed` to the page. It reads the plan, the
  workflow's database (read-only), your jobs and the control file on each
  request and writes nothing.
- **New Workflow… in the GUI.** Calculation › New Workflow… (also the
  Explorer's context menu on CIFs, decks or a folder, and the Workflows
  view) builds a workflow in five sections: the structures (CIF files, or
  `.d12` decks run as they are in the workflow's step folders, from one
  folder, with the name each gets in MACE), the steps (a ready-made chain
  or steps added one by one, each explained), each step's settings in Calculation Setup's form, the
  resources of each step's job, and a review of exactly what Submit runs.
  A CIF start's first step shows the settings the workflow really converts
  the CIFs with (the plan's own defaults, not `mace convert`'s), and only
  what you change differs; a later SP, OPT2 or FREQ keeps each structure's
  parent settings and lets you change its method (functional and
  dispersion; the 3c methods get their basis) and the settings under *GUI
  workflows: what a later step can change*; BAND, DOSS, TRANSPORT and
  CHARGE+POTENTIAL use opt2d3's form on a stand-in parent, and a changed
  one runs the deck `mace opt2d3 --config-file` writes with the same
  settings (a step left as it is keeps the workflow's defaults). Calculation
  Setup's form for TRANSPORT, CHARGE, POTENTIAL and CHARGE+POTENTIAL lists
  opt2d3's questions before anything is changed, a menu by its heading, and
  a question asked in both CHARGE+POTENTIAL blocks once per block. A spec's
  properties-step `settings_file` for another calculation type is refused.
  Every value says where it comes from (workflow
  default, inherited from the step before, MACE default, site setting,
  environment variable, set here) and has a Reset; a time limit longer
  than the partition allows is flagged. The GUI writes only a workflow spec
  (`<folder>/workflow_configs/gui_specs/<name>_<time>/`) and runs the CLI:
  `mace workflow --spec SPEC --write-plan`, then the command it prints
  (`mace workflow --execute PLAN` or `mace submit --progress-plan PLAN`).
  The review runs those same commands in a staged copy of the folder with
  SLURM's state changes recorded, not made, and shows the plan, the
  job-script templates, each structure's first deck and job script, and the
  later steps of one structure as the engine writes them from stand-in
  parent outputs (labeled projected), with the commands to copy. Submit
  launches exactly what that review showed, and only once; it takes a
  one-launch-at-a-time lock in the folder, refuses structures that still
  have unfinished steps in a workflow there, and is turned off while MACE
  GUI is open to the network; the submitted job scripts are compared with
  the preview's. The new workflow then opens in the Workflows view.
- **Workflow actions in the GUI, and `mace workflow --process ID`.** The
  Workflows view's buttons run the CLI in the workflow's folder: **Pause**,
  **Resume** and **Cancel Workflow…** (`mace workflow --pause|--resume|--cancel
  ID`; they replace the command to copy). Cancel first lists the workflow's
  own queued and running jobs and asks; it then cancels exactly that list
  (if the list changed meanwhile it cancels nothing and asks again). A
  failed step has **Recover…**: `mace recover --calc-id ID --dry-run` shows
  the error, the fix and every file it changes, and **Resubmit** runs it
  with `--yes`, keeping the step in its workflow. A step that was not
  submitted because its parent's completion step never ran has **Process
  Now**: the new `mace workflow --process ID` does what that callback would
  have done, for this workflow only (refused while it is paused or
  canceled). `--process` and `--resume` start steps under the queue lock
  the job callbacks hold, so a callback in flight and a click never submit
  the same step twice. **Clone…** opens New Workflow… pre-filled with the workflow's
  structures, steps, settings and resources: exactly the builder's choices
  for a workflow made there (saved as `builder_draft.json` next to its
  spec), the launched spec for one started with `mace workflow --spec`, and
  the plan's structures, steps and job sizes for one started with `mace
  submit --progress` (a note says what could not be copied); it is off,
  with the reason, when the structures are gone. Resume, Cancel, Recover
  and Process Now change SLURM's state and are turned off while MACE GUI is
  open to the network; Pause is not. A job MACE submitted in the last two
  minutes shows as Queued, not Finishing, while the cached `squeue` answer
  predates it (`mace workflow --status` too).
- **The builder's Account column shows what the job scripts get.** `mace
  workflow --spec SPEC --json` now names each step's account, including
  none: the column shows your own account, MACE's built-in one only where
  it is kept, or "no account line" when the job script has no `#SBATCH -A`
  (SLURM charges your default account). Where your SLURM accounts cannot be
  read and the built-in account is kept on a cluster other than MSU HPCC,
  the cell says the cluster may refuse it and how to set yours. The review
  says "SLURM's default account" for a job script without an account line.
- **One list of workflow templates.** The planner, quick start, `mace
  workflow --show-templates` and the progress report now read the same list.

- **Two-component spin-orbit (SOC) decks, on request only.** A `"soc": true`
  key in a cif2d12 options file or an opt2d12 template turns the single-point
  deck MACE writes into a CRYSTAL23 2c-SCF with SOC: every atom whose basis
  carries an ECP that is, number for number, the scalar part of one of the 81
  Stuttgart spin-orbit ECPs in `Crystal_d3/Archived/basis/sopseud/` gets that
  ECP as `INPSOC` (manual pp. 84-87, INTERNAL convention, as the manual's own
  Eu example) with its valence shells unchanged, and a `TWOCOMPON` / `SOC` /
  `END` block goes before `SCFDIR` (manual sec. 6.2). This holds for the
  `full.basis.doublezeta` and `triplezeta` ECPs of Rb-Bi except Yb. Run on
  the stock CRYSTAL/23 build on HPCC: CRYSTAL echoes "AREP + INTERNAL SOREP
  PSEUDOPOTENTIAL" with these numbers for Au, Pb, Te, Bi and Hg. At FMIXING
  85 and TOLDEE 7, PbTe (SHRINK 7 7) converged to -461.17736594 Ha and a Bi2
  bilayer (SHRINK 0 10 / 10 10 1) to -429.65783240 Ha; SOC lowers the energy
  of the same 2c run without SOC by 2.31 (PbTe) and 4.80 (Bi2) eV/atom. fcc
  Au converged only on a 12 12 mesh (-135.86079676 Ha, 0.22 eV/atom below
  the 2c run without SOC, and -135.88783469 Ha with PBE0-D3): on MACE's
  default SHRINK 10 10, and on 11 11, it aborted in the first SCF cycles
  ("POSSIBLY CONDUCTING STATE" and then "ERROR **** ZERO **** FERMI ENERGY
  NOT IN INTERVAL"), and 10 10 with SMEAR 0.005 converged. SPIN in a 2c deck
  has no effect (the same energy with and without it). Because of those
  runs a SOC deck also leaves out
  DIIS and HISTDIIS (a DIIS record stops a 2c run: "DIIS NOT COMPATIBLE WITH
  2-COMP SCF"), writes SHRINK with the Gilat net equal to the Monkhorst net
  (fcc Au at 12 24 never converged, at 12 12 it did), and uses FMIXING 50
  with at least 200 cycles. In a scan of FMIXING 30/50/60/70/85 (TOLDEE 7),
  50 converged fastest everywhere - Bi2 bilayer 12 cycles, PbTe 9, fcc Au at
  12 12 25 - with the energies 85 gave (Bi2, PbTe within 3e-7 Ha, Au within
  5e-6 Ha); 30 aborted Bi2 in cycle 1. Any other FMIXING in the deck is
  replaced, and the log names the value replaced; a `"soc_fmixing"` key
  (0-100) in the options file or template asks for another FMIXING. A
  MAXCYCLE below 200 set by the parent or template is kept, with a warning.
  SPIN and the -D3 forms
  of BLYP, PBE, B3LYP, PBE0 and PW1PW are accepted. The deck is refused, and
  nothing written, for what manual chapter 6 does not support
  (optimizations, frequencies, meta-GGA or range-separated functionals, a
  DFTD3 block, BROYDEN, GUESSP - whose refusal names the 2c restarts
  GUESSPSO and GUESSPNOSO of manual p. 173, which MACE does not write since
  the manual does not say which file they read - keywords the chapter does
  not list), for an
  internal basis-set library, and for an ECP that is not a spin-orbit ECP's
  scalar part. Without the key every deck is byte-identical to before.
  `Crystal_d12/soc_ecp.py`.
- **SOC decks and metals: a warning, and SMEAR on request.** fcc Au in 2c
  aborted on MACE's default mesh and converged with SMEAR 0.005, but MACE
  never adds SMEAR by itself. `opt2d12` reads the parent's .out: when its last
  SCF cycle reports "POSSIBLY CONDUCTING STATE" or a band gap below 0.1 eV
  ("DIRECT/INDIRECT ENERGY BAND GAP"), and the SOC deck has no SMEAR, it
  warns and, at a terminal, asks for a SMEAR width (Enter keeps the deck
  without SMEAR); in a batch, with `--yes` or `--non-interactive` the deck is
  written unchanged and the run's closing summary lists it. A `"smear"` key
  (width in hartree; SMEAR, manual p. 126, one of the SCF keywords a 2c-SCF
  accepts, p. 169) in an opt2d12 template or cif2d12 options file writes
  SMEAR after the SHRINK records of a SOC deck, with a note. cif2d12, which
  has no parent to read, prints one warning per run for SOC decks without
  SMEAR. Scalar decks are not affected.
- **A two-component run is recorded as one.** `mace/utils/calc_detection.py`
  gains `is_two_component_output`, which recognizes a 2c-SCF .out by lines
  CRYSTAL prints for it ("TOTAL X-COMP MAGNETIZATION" / "TOTAL Y-COMP
  MAGNETIZATION" each cycle, "- NUMBER OF FULLY OCCUPIED/TOTAL SPINORS -";
  read from an fcc Au 2c-SCF on HPCC; never the title), and
  `is_two_component_deck` / `is_spin_orbit_deck` for a deck's TWOCOMPON block
  (manual p. 170) with SOC in it (p. 175). The calculation type stays SP; the
  property extractor stores `scf_two_component` = True with the other `scf_*`
  flags of such a run, and nothing for any other run.
- **A deck derived from a SOC deck is a SOC deck too, for what 2c allows.**
  The .d12 parser recognizes a parent deck's TWOCOMPON block with SOC in it,
  and `opt2d12` then writes the child as a SOC deck (saying so) unless the
  template sets `"soc": false`, which writes a scalar deck with a warning -
  also that its basis keeps the parent's INPSOC records, whose use in a 1c
  SCF the manual does not describe. The parent's INPSOC records are kept when
  they are exactly the ones MACE writes (same numbers, INTERNAL, same
  SOSCALE) and refused otherwise. A parent known only from a 2c .out (see
  `is_two_component_output`) gives a scalar deck with a warning, since
  whether it had SOC cannot be read there. An OPT or FREQ child of a SOC
  parent is refused, with no deck written: CRYSTAL23 has no geometry
  optimization or frequency calculation in 2c (manual p. 166).
- **The workflow planner can plan a SOC single point.** The SP step menu has
  a new level 4 (levels 0-3 keep their numbers and settings): everything
  inherited, plus `"soc": true`, which the engine hands to `opt2d12` (a plan
  step's `"soc": false` is handed on too, for a scalar step after a SOC
  one). A plan that asks for SOC on any step other than an SP is refused
  before it is saved or executed (CRYSTAL23 has no 2c optimization or
  frequency run, manual p. 166), and an OPT or FREQ step right after a SOC
  SP, or a TRANSPORT or CHARGE+POTENTIAL step whose nearest SP/OPT before it
  is a SOC SP (as in SP, BAND, DOSS, TRANSPORT - the step the engine takes
  its wavefunction from), is warned about. Plans without SOC run as before.
- **Properties decks from a SOC parent are limited to what CRYSTAL supports
  in 2c.** `opt2d3` (`Crystal_d3/CRYSTALOptToD3.py`) recognizes a
  two-component parent by the lines its .out prints for a 2c-SCF, or by its
  .d12's TWOCOMPON block, and refuses TRANSPORT (BOLTZTRA) and POTENTIAL /
  CHARGE+POTENTIAL (POT3, POTC), writing nothing: they are not among the
  properties manual sec. 6.4 (p. 183) lists for a 2c-SCF solution, and "any
  feature not explicitly mentionned in this chapter is not supported" in 2c
  (p. 166). BAND, DOSS and CHARGE (ECH3) go ahead, with a note of what was
  measured on HPCC with the stock serial `properties` on a 2c fort.9: BAND
  runs and BAND.DAT holds all 2 x NAO spinor bands (p. 166) even for a deck
  asking for bands 1-NAO; ECH3 runs (ECHG was not run); DOSS runs once its
  record is valid, and since which spinor bands a band range from NAO
  selects was not measured, DOSS keeps a warning to check that range.
  Decks from scalar parents are unchanged.

- **SOC decks can use CRYSTAL's internal STUTSC ECP (opt-in).** A
  `"soc_ecp": "stutsc"` key in a cif2d12 options file or an opt2d12 template
  writes the one-line `STUTSC` record (CRYSTAL's Stuttgart spin-orbit
  library, manual p. 84) in place of MACE's INPSOC records; the header and
  the valence shells stay as they are. It is written only for elements where
  CRYSTAL's STUTSC was measured to be the same potential as MACE's INPSOC,
  with the same core (`soc_ecp.STUTSC_CORES`): Te, Au, Pb and Bi from bulk and
  slab SOC runs (identical energies for Bi2 and Au, 2.8e-7 Ha for PbTe), and
  Rb-Mo, Ru-I, Cs, Ba and Ta-Bi from one-atom MOLECULE decks (same
  PSEUDOPOTENTIAL INFORMATION table and nuclear charge, identical cycle-1
  energies; CRYSTAL's data has one digit less for In and Pb). Not for Hf:
  MACE's Hf potential is the published ECP60MDF (Figgen et al. 2009), and
  CRYSTAL's STUTSC gives the r² term of its local potential the exponent of
  the first term (10.2488560 where ECP60MDF has 10.7291270), which cost
  +9.67e-5 Ha on HPCC (HfO2). Nor La-Lu, where CRYSTAL stops after the
  PSEUDOPOTENTIAL INFORMATION header; those, and anything with SOSCALE other
  than 1 (STUTSC has no scale factor), are refused with the reason.
  Validated on HPCC: STUTSC and INPSOC give bitwise identical energies for
  Bi and agree within 2.8e-7 Ha for Pb and Te. The
  pairing check of the INPUT ECP runs first, as for INPSOC. A deck derived
  from a SOC deck keeps a STUTSC record only when its valence basis is MACE's
  library basis for such an element (or the official pob-TZVP-rev2-SOC
  block), as MACE does not take over a potential it did not write; with
  `"stutsc"` a kept INPSOC becomes STUTSC. The opt2d12 warning for a scalar
  child of a SOC parent now names STUTSC records too. The default stays
  INPSOC, and decks without the key are unchanged.

- **SOC decks can use the official pob-TZVP-rev2-SOC basis sets (opt-in).**
  `"soc_basis": "pob-tzvp-rev2-soc"` in a cif2d12 options file or an opt2d12
  template replaces every ECP atom's basis block whole by the
  X_pob_TZVP_rev2_SOC set for its element from the CRYSTAL basis set library
  (crystal.unito.it, "To be used with CRYSTAL23"): CRYSTAL's STUTSC
  spin-orbit ECP with the valence basis published for it (J. Laun, T.
  Bredow, J. Comput. Chem. 43 (2022) 839, doi 10.1002/jcc.26839; J. K.
  Desmarais, J. P. Flament, A. Erba, Phys. Rev. B 101 (2020) 235142). The 30
  sets (Rb-I except Tc, Cs, Ba, Hf-Bi) are in
  `Crystal_d12/basis_sets/pob-tzvp-rev2-soc.lib`, each with its source URL,
  references and retrieval date (2026-10-01), built by
  `basis_sets/build_library.py` and read through
  `basis_library.soc_basis_record`; every record is checked when loaded. The
  valence shells are numerically pob-TZVP-rev2's: for Cs, Ba and Hf-Bi the
  ones `full.basis.triplezeta` already has, for Rb-I those of
  `full.basis.triplezeta.rev2022` (`full.basis.triplezeta` has pob-TZVP 2018
  there). The official Hf record names STUTSC, which for Hf is not the
  published potential (see STUTSC above), so Hf gets the official valence
  shells on MACE's INPSOC, with a note; a deck derived from one with the
  official Hf STUTSC block gets INPSOC the same way. All-electron atoms keep
  their block, with a note that there is no SOC operator on them (manual
  p. 175); MACE's Tc, which has no SOC set,
  stays all-electron the same way, and atom numbers never change. A deck with
  any other ECP element (La-Lu, actinides, Po onwards), `"soc_ecp":
  "inpsoc"`, a SOSCALE other than 1, or BASISSET is refused with the reason.
  The log notes that the valence basis now differs from a scalar parent's, so
  the SOC contribution needs a 2c run without SOC in this basis (manual
  p. 174), which MACE does not write. Run on HPCC (PBE0, FMIXING 50): a Bi2
  bilayer gives the energy of MACE's own SOC deck (-429.65783255 Ha; Bi's set
  is pob-TZVP-rev2 with STUTSC), and the hand-edited 2c deck without SOC
  -429.30489497 Ha; PbTe converges to -461.17688867 Ha (MACE's INPSOC deck
  -461.17736583) and -461.00744195 Ha without SOC, a SOC contribution of
  2.305 eV/atom against 2.309 with MACE's basis. Decks without the key are
  unchanged.

- **A SOC deck can restart from its parent's density matrix (opt-in,
  `opt2d12` and the workflow engine).** `"soc_guess": "guesspso"` in an
  opt2d12 template (or a workflow plan step) writes GUESSPSO in the
  TWOCOMPON block (manual p. 173) and stages the parent's `.f9` next to the
  deck as `<deck stem>.f20`, the file the job script copies to fort.20. The
  parent must be a two-component run, with SOC or without (p. 173 asks only
  for a previous 2c-SCF; the log says which), its `.f9` beside its `.out`
  must be non-empty, and the parent deck and the deck as written must have
  the same symmetry frame and the same shells per atom, ECP records aside
  (so INPSOC to STUTSC is fine, `soc_basis` from a parent in another basis
  is not): CRYSTAL does not check that the matrix fits (pp. 114-115). A
  different existing `.f20` is never overwritten, and a deck named as its
  parent in the parent's directory is refused. Otherwise nothing is written
  and the reason is given. Such a deck gets FMIXING 80 (measured on Bi2 only:
  from a staged 2c matrix FMIXING 50 diverged, charges 19.7/26.3, and 80
  converged in 5 cycles) unless `"soc_fmixing"` sets another. The workflow
  engine copies the parent's `.f9` to where opt2d12 looks for it and moves
  the `.f20` with the deck, renamed to the job; a 2c restart deck without
  one fails the step instead of leaving a deck that aborts. Measured on HPCC
  (Bi2 bilayer): from a parent stopped after 6 cycles, the opt2d12 child and
  the engine's SP2 step both read the matrix ("SCF GUESS FROM PREVIOUS
  SPIN-ORBIT DENSITY MATRIX") and converged in 3 cycles at FMIXING 80 to the
  converged parent's energy (5e-9 Ha); the same deck without its `.f20`
  stopped at once. `mace preflight`
  fails, and `mace submit` does not submit, a GUESSPSO deck with neither
  `<stem>.f20` nor a non-empty `<stem>.f9`, or a GUESSPNOSO deck without
  `<stem>.f20`. cif2d12 refuses `soc_guess` (no parent). The SOC GUESSP
  refusal now points at `soc_guess`. `soc_guess` is never inherited from a
  parent deck: each child opts in. Decks without the key are unchanged.

- **A SOC deck can start from a 1c parent's density matrix (opt-in).**
  `"soc_guess": "guesspnoso"` (with `"soc": true`) writes GUESSPNOSO in the
  TWOCOMPON block and stages the parent's `.f9` as for GUESSPSO, only when
  the parent is what manual p. 173 asks for: a one-component SCF that was
  unrestricted (UHF, p. 131, or SPIN, p. 140) and ran without symmetry
  (SYMMREMO, p. 78, or group 1), read from the parent deck with its .out as
  the fallback (CRYSTAL's "SPIN POLARIZED" / "UNRESTRICTED" lines and
  "NUMBER OF SYMMETRY OPERATORS"), with a non-empty `.f9` and the same frame
  and shells. Otherwise nothing is written, and the reason quotes what
  CRYSTAL would do, measured on CRYSTAL23: abort at once with "ERROR ****
  READFG **** RESTART NOT POSSIBLE - SYMMETRY INCOMPATIBILITY" (a parent that
  kept its symmetry) or "... - OPEN-CLOSED SHELL INCOMPATIBILITY" (a
  restricted parent), never run on from a matrix that does not fit. It says
  how to rerun the parent (from a SOC deck: drop TWOCOMPON, add SYMMREMO and
  SPIN, keep the INPSOC basis) and names 2NDVARIAT (p. 174) as the manual's
  one-cycle alternative. The child gets no SYMMREMO: opening TWOCOMPON deactivates
  symmetry (p. 169), and opt2d12 does not write it; for a SYMMREMO parent
  whose group is not 1 a warning says the atom order was checked only for a
  Bi2 bilayer. A parent's SPIN carries over (a 2c deck accepts it). Measured
  on HPCC (Bi2 bilayer, PBE0): CRYSTAL reads the matrix ("SCF GUESS FROM A
  PREVIOUS RUN DENSITY MATRIX", cycle 0 at the 1c energy) from a P1 parent
  and from a SYMMREMO parent in layer group 72 alike; at FMIXING 50 the
  restart diverged, at 80 it converged in 29 cycles to the cold-start SOC
  energy (5.6e-8 Ha apart; a cold start takes 12 cycles at 50). So the
  restart gets FMIXING 80, like GUESSPSO, unless `soc_fmixing` is set.
- **The SOC conversion refuses a stuttgart record CRYSTAL cannot read.**
  As every deck path does since 1.1.5 (stuttgart 204, 219, 220, 227 and
  294), `soc_ecp.read_stuttgart`, which reads the stuttgart family for the
  spin-orbit conversion, refuses those records, naming the record and the
  fault, and writes no deck. It and the scalar-ECP comparison read the
  basis libraries (`Crystal_d12/basis_sets/<family>.lib`).
- **An OPT or FREQ deck of a metallic SOC parent is refused before any
  SMEAR warning.** `opt2d12` refuses the deck the 2c-SCF cannot run first,
  and says nothing about SMEAR for a deck it does not write.
- **A SOC deck names its all-electron atoms.** CRYSTAL puts SOC only in the
  ECP (manual p. 175), so an all-electron atom gets no spin-orbit term. The
  log names those atoms, and from Ga (Z = 31) on it is a warning: in
  `full.basis.triplezeta` Ga-Br are all-electron and their 4p splitting
  (about 0.3-0.5 eV) is missing. For Ga-Se it names the stuttgart
  library's ECP10 record that does carry the term (provenance not
  verified), which no writer picks and has to be entered by hand; Br has no
  such ECP in MACE. For Ga-Se the warning gives what was measured on HPCC
  with InAs: the split-off gap Delta0 was about 0.07 eV with the
  all-electron As of `full.basis.triplezeta` and about 0.35 eV with the
  stuttgart ECP10 As and INPSOC (experiment 0.39 eV), so about 80% of the
  splitting is lost while the total energy moves only about 0.6 mHa; it
  strongly recommends the ECP10 records when the band structure matters.
- **SOC decks with CHEMOD, and ECP labels above 300.** CHEMOD after `99 0`
  is kept (the manual pairs it with the 2c atomic guess, p. 172). GHOSTS,
  CHARGED and any other basis-set input record are refused by name, since
  chapter 6 does not mention them (p. 166). An ECP atom labeled 382 is Pb,
  as 282 is (Z is the label modulo 100, p. 25), and keeps its label.
  `sopseud/219.mol` (K) lists its d terms twice; it is refused rather than
  converted (K is all-electron in every bundled family, so no deck had it).
- **SOC decks: what the HPCC runs showed, in refusals, warnings and docs.**
  Measured with CRYSTAL/23-intel-2023a:
  - ANDERSON in a TWOCOMPON deck is accepted by CRYSTAL without a word, and
    the PbTe SCF then diverged and stopped with "FERMI ENERGY NOT IN
    INTERVAL", where the same deck without it converged in 9 cycles. MACE
    already refused ANDERSON in 2c; the refusal now says this.
  - OPTGEOM with TWOCOMPON stops at input, with the reason only in fort.87
    ("TWO-COMPONENT SCF IS NOT COMPATIBLE WITH OPTGEOM"). The OPT refusal
    says so. The job script's branch for a killed 2c OPT is unreachable;
    it stays, with a comment citing this (the recovery copies that block
    into older job scripts).
  - `PRINTOUT` `EIGENVAL` in a 2c run printed garbage symmetry labels, split
    into alpha and beta sets and segfaulted after the SCF. A SOC deck with
    it is refused, saying so; cif2d12 and opt2d12 write every SOC deck
    through the same conversion.
  - GUESSPSO or GUESSPNOSO outside the TWOCOMPON block stops CRYSTAL at
    input ("KEYWORD GUESSPSO NOT ALLOWED"). `mace preflight` fails such a
    deck and `mace submit` refuses it, also with `--nosubmit` (no script is
    written: no staged matrix fixes it); the SOC conversion refuses it and
    points to `soc_guess`.
  - EuO (open-shell 4f) from a cold start stopped with "FERMI ENERGY NOT IN
    INTERVAL", and with SMEAR 0.005 or 0.01 its energy swung by about 8 Ha
    per cycle until MAXCYCLE. A SOC deck with La-Lu or an actinide gets a
    warning naming a route that may work, untested: a 1c SPIN parent
    without symmetry, then GUESSPNOSO.
  - CHEMOD works in 2c: the guess changes, and the energy matches the deck
    without it within 6e-7 Ha, also with GUESSPATNC.
  - The PbTe sanity deck as MACE writes it converges to -461.17736583 Ha in
    9 cycles, 1.1e-7 Ha from the reference.
  These results are in the SOC section of `docs/cli.md`.
- **SOC documentation.** `docs/cli.md` has a SOC section (basis families and
  elements, INPSOC / STUTSC / the official SOC basis, all-electron atoms,
  single points only, k-mesh and SMEAR for metals).
- **SOC single points in the GUI: Calculation Setup, Batch Setup and the
  workflow builder.** A "Spin-orbit coupling" section, for SP decks only
  (shown grayed out for OPT, FREQ and properties decks, with the reason
  the CLI gives: CRYSTAL23 has no optimization or frequencies in a
  two-component run, manual p. 166), sets SOC on or off, the ECP route
  (INPSOC, the default; STUTSC, grayed out for Hf with the measured reason;
  or the official pob-TZVP-rev2-SOC basis), the starting guess (from
  scratch, GUESSPNOSO from a spin-polarized parent without symmetry, or a
  GUESSPSO restart from a two-component parent; only what the parent
  allows, since a .d12 parent has no wavefunction) and a SMEAR width for
  metals (0.005 Ha suggested, the width fcc Au converged with on HPCC). The
  GUI writes no deck of its own: the choices are the keys of the CLI's
  settings file (`"soc"`, `"soc_ecp"`, `"soc_basis"`, `"soc_guess"`,
  `"smear"`), and the preview and the saved deck are what `mace convert` /
  `mace opt2d12` write from that file, byte for byte (tested). The CLI's
  own warnings (all-electron atoms that lose their spin-orbit splitting,
  with the measured InAs numbers; f elements; metals and the k-mesh) and
  refusals (an internal basis, HSE06 and other functionals 2c does not
  run, ANDERSON and BROYDEN, CHEMOD with the official basis, GHOSTS and
  CHARGED) are shown in the section in its words. Batch Setup applies the
  same keys to every file; the workflow builder sets them per SP step as
  that step's `overrides` in the workflow spec, which the engine hands to
  `opt2d12` (it now also hands on `"smear"`), and refuses SOC on any other
  step.
- **A default place for the ML environment.** A venv in
  `${XDG_DATA_HOME:-~/.local/share}/mace-tool/mlip/venv`, beside the default
  weights folder, is found by `mace preopt`, `mace calc` and the GUI with
  nothing set or recorded; `MACE_MLIP_PYTHON`, then the record of
  `mace mlip setup --python`, still win. `mace mlip setup` prints that place
  as DIR, and `mace mlip list` names the environment it uses and where it
  came from.
- **`mace mlip install` makes the ML environment.** It shows the plan first
  (the folder, default `${XDG_DATA_HOME:-~/.local/share}/mace-tool/mlip/venv`;
  the Python 3.10+ it builds from; each package with its license; about
  1.5 GB and 46,000 files for mace-torch and CHGNet; the free space and,
  where `quota` answers, the space and file quota, with a warning above
  90 %), asks, then makes the venv, upgrades pip, installs the CPU build of
  torch (`--gpu`: CUDA, when a GPU answers) and the registry's pinned
  packages (`--backend mace-torch,chgnet,orb-models,mattersim`) with
  PYTHONPATH unset, runs `pip check` and the probe, records the interpreter
  and fetches the default model's weights after showing their license
  (`--no-fetch`). Output streams; a failed or canceled run removes the folder
  it created, an existing environment is repaired in place by a second run.
  `--dry-run` prints the plan and the same steps by hand, which is what
  `mace mlip setup` prints. A model whose pins conflict with mace-torch's
  can run in its own named environment (`venv-<name>`, `mace mlip setup
  --env`).
- **GUI: Settings › ML potentials sets up the ML environment.** Also
  **Calculation › ML Potentials…** and an **ML Potentials…** button in Clean
  and the Calculators. It shows the environment MACE uses and where it came
  from, and each model with its licenses and status. **Set Up ML
  Environment…** runs `mace mlip install`'s installer as a server task: the
  location, the packages with their licenses, a CUDA option, and the Python,
  size, free space and quota checked before Start; the default weights only
  when both the download and their license are ticked. The log streams;
  Cancel stops pip and removes a folder the run created; Clean and the
  Calculators see the new environment without a restart. **Use an Existing
  Python…** probes and records an interpreter; **Download Weights…** shows a
  model's license, size, training data and citation and downloads after you
  accept. A GUI on the network installs only into the default place; on a
  host where the environment cannot start (a gateway) setup is disabled with
  the reason.
- **More ML potentials for `mace calc`, with their license rules.**
  Commercial-safe by default: nothing academic-only is shipped, bundled, a
  default, chosen by `auto` or in a preset.
  - **OrbMol-v2** (Orbital Materials, Apache-2.0 code and weights, orb-models
    0.7, Python 3.12+; trained on OMol25 and OPoly26 at ωB97M-V/def2-TZVPD)
    for molecular chemistry. It takes the total charge and spin multiplicity:
    `--charge`, the new `--multiplicity` (or `--uhf`), else read from the
    .d12 (CHARGED/CHEMOD/DOPING, SPINLOCK) or CRYSTAL .out (electron count,
    SPINLOCK, Mulliken spins) the structure came from, else charge 0 and the
    lowest multiplicity, stated in the result with a warning for an odd
    electron count or an open shell; the values and their sources are in the
    report. Molecules and periodic 3D cells (Particle Mesh Ewald, also on a
    CPU); no slabs or polymers and no cell relaxation (it predicts no stress).
  - **UMA** (Meta's fairchem-core, MIT code; weights under the FAIR Chemistry
    License v1 of May 14, 2025, which allows commercial use under its
    Acceptable Use Policy) in its own environment (`mace mlip install
    --backend fairchem-core`: its torch and e3nn pins conflict with
    mace-torch's). Its weights are gated on Hugging Face: `mace mlip fetch`
    shows the license and the policy, records the accept, and downloads with
    your own access (`hf auth login` or HF_TOKEN); MACE never accepts the gate
    for you or stores a token, and without access it names the page to ask
    on. `--task-head omat|omol|oc20|odac|omc`, by default omat for solids,
    slabs and polymers and omol (with charge and multiplicity) for molecules.
  - **MACE-OFF24 and MACE-OFF23 medium** (Academic Software License), as an
    explicit opt-in only: never a default or chosen by `auto`, listed only
    with `mace mlip list --all` or `--academic`, fetched from ACEsuit's
    repository only after `--accept-academic-license` (and, at a terminal, a
    typed ACADEMIC) or the GUI's acknowledgment, which is recorded with its
    date beside the weights; never run without that record. Every result made
    with one is labeled "(academic license)": its summary, report and
    provenance, the CIF header and marker (`license=academic`), the GUI.
  - The GUI's Calculators show Charge and Spin multiplicity for OrbMol-v2 and
    UMA's omol head and UMA's Task head; Settings › ML potentials installs
    UMA's environment, downloads gated weights after the terms are accepted,
    and offers MACE-OFF with its acknowledgment.

### Changed

- **Pore surfaces are drawn at Preview mesh quality by default.** Analysis ›
  Porosity's channels and pockets are the heaviest surfaces the 3D view draws
  (two walls each, now repeated over every cell of a supercell), so they have
  a mesh quality of their own, Settings › Viewport › Pore surface mesh
  quality, apart from the Mesh quality the other surfaces use. It starts at
  the new **Preview** tier (pore surfaces only, below Draft: a 24-point grid,
  smoothed more), and the Inspector's 3D Overlays section raises one overlay
  to any preset, which that structure's overlay keeps. Export Image still
  makes the surfaces at Publication for the picture.

- **Finite-displacement phonons with phonopy are opt2d12's choice 8 (`--calc-type PHONOPY`),
  and their analysis is `mace analyze phonopy DIR`.** The calculation menu lists 8 after 7
  CPHF, and the GUI's Calculation › Regular Calculations and Setup number it 8 as well. The
  displaced decks go through opt2d12's questions and deck writer, so they carry the parent's
  settings as any opt2d12 deck does; phonopy builds the displacements and the `.ext` files. The
  completion callback of a set's last job runs the analysis. The mechanical-property results
  are `mace analyze elastic RUN.out`. See Upgrading for what moved.
- **Plots: real subscripts, superscripts and symbols in every label.** Axis
  titles, legends, colorbars, hover text and subtitles read E − E<sub>F</sub>,
  E − E<sub>vac</sub>, κ<sub>L</sub>, κ<sub>e</sub>, ZT<sub>e</sub>,
  L<sub>0</sub>, S<sup>2</sup>σ, cm<sup>−1</sup>, Å<sup>3</sup> and
  W m<sup>−1</sup> K<sup>−1</sup> instead of E_F, κ_L, cm⁻¹ or W/(m·K), with a
  true minus sign, in the GUI and `mace plotting` alike (plotly HTML, PNG, SVG
  and PDF; matplotlib draws them as mathtext in the text font). One table per
  symbol and unit (`mace/utils/plot_labels.py` and its twin
  `mace/gui/static/js/labels.js`) labels both, so the band, DOS, phonon,
  transport, IR/Raman, cube slice, fort.25 map, Run Analysis, phonopy, PXRD and
  structure analysis charts and the gallery say the same thing. Units always
  follow the quantity in parentheses, compound units with negative powers. CSV
  and TSV headers, the terminal and file names stay plain text. Only text
  changes, no data; the visible differences:
  - the matplotlib band and DOS figures and the gallery title the energy axis
    as the GUI does, E − E<sub>F</sub> (eV), or E − (E<sub>F</sub> + 0.50 eV)
    (eV) with a Fermi shift (they read "E (eV)", "E vs vacuum (eV)" or
    "E - (E_F+0.5)");
  - the matplotlib gallery showed its axis titles' markup as text
    ("E − (E&lt;sub&gt;vac&lt;/sub&gt; +0.5)"); it draws the subscripts now;
  - the GUI's transport subtitle showed the quantity's markup as text after a
    Quantity change;
  - cube slices (GUI, `mace plotting`, the slice CLI) name the quantity and
    its unit on the colorbar, e.g. Density (e bohr<sup>−3</sup>), and their
    axes Along a (Å) and ⊥ a (Å);
  - the transport CSV export names the unit in ASCII (`seebeck_avg_uV/K`); it
    dropped the µ before (`seebeck_avg_V/K`).
- **GUI: scrolling up zooms in, toward the structure, in every 3D view.** The
  run and comparison views (OPT, FREQ, volumes and the others drawn by 3Dmol)
  zoomed out on scrolling up, the opposite of the structure viewport. A new
  Settings › Viewport › Invert scroll zoom flips the direction in all of them;
  it applies at once and is saved.
- **GUI: the structure view's wheel now zooms toward the view center by
  default**, as the run, mode and volume views always did, so the rotation
  center stays in the middle; Settings › Viewport › Zoom toward › Mouse
  pointer brings back zooming toward the pointer (now in every view).
- GUI: the arrow keys turn the run, mode and volume views about the screen's
  axes, as in the structure view (they turned about the model's own x and y,
  so Left and Right went a different way once the view was turned).
- **Electrostatic potentials follow the chemistry convention: red = negative,
  blue = positive** (as GaussView, VMD, Jmol and most papers), in the GUI and
  `mace plotting` alike: POT3 cube isosurfaces and slices, POTM/CLAS fort.25
  2D maps, and surfaces colored by a potential. Every legend and caption names
  the colors drawn ("Red (−): Negative potential (e⁻-rich) | Blue (+): ...").
  The old physics colors (red = positive) are one choice away: Settings ›
  Viewport › Potential colors (Chemistry | Physics), `mace plotting
  --potential-colors chemistry|physics`, or `[plots] potential_colors`; a
  volume's own Color › Red = negative overrides the setting for that view.
  Spin densities and differences keep + blue, − red. See Upgrading.
- **SeeK-path is the default BAND path** in the CLI, the GUI and workflows. See Upgrading.
- **DOSS decks are set by an energy step** (Screening 0.2 eV, Standard 0.02 eV, the default,
  Fine 0.005 eV, or a number of points as given) in `mace opt2d3`, the GUI and workflows: the
  deck gets ceil(span / step) points within 1000-99997 (10000 in 1.1.5, 1000 in the preview).
  99997 is CRYSTAL's real maximum: the manual sets none, but DOSS.DAT's header prints NPT + 2 in
  five digits, and a 200000-point run wrote "NEPTS *****" (HPCC probe). One resolver
  (Crystal_d3/d3_config.doss_npts) serves `mace opt2d3` (its menu, `--doss-step`,
  `--doss-points`, `--doss-window`, and the new `--non-interactive`), Setup's Resolution and
  Window around E_F rows, the workflow planner and builder, and quick-start. The span of an
  all-bands range is estimated from the atoms (the deepest core level to ~20 Hartree; diamond:
  790 eV estimated, 890 eV in the run), since no output before the DOSS run prints it; above
  5000 points the deck covers a window around E_F for a 3D or 2D material (-20 to +15 eV, the
  default on every route, its bounds moved outward into band gaps by a BAND run of the SCF) and a
  1D material's bands by index (`--doss-conduction-bands`), since CRYSTAL needs a window's bounds
  in gaps (a 1D bound inside a band crashed CRYSTAL23); `--doss-window all` keeps every band; the
  range menu's "Energy window around Fermi level" starts at the same bounds, -10/+20 eV before),
  and a grid coarser than
  0.05 eV is warned about. The window needs a trustworthy E_F (below), and inside it the DOS is
  the all-bands DOS (a band crossing a bound is included; HPCC probe on diamond). See Upgrading.
- **GUI: one row per choice in Calculation Setup.** The Method row is gone (the Functional row
  lists the Hartree-Fock variants last and names the method and family), and one Basis set row
  replaces Basis set type and Parent's basis set (for a follow-up, "Keep the parent's basis
  set" is the default). A Hartree-Fock or 3c functional hides the D3 and grid rows it cannot
  use. Every menu option in Setup, Batch Setup and the workflow builder carries the number the
  CLI gives it, and the external basis menu names a set before its folder. The API still takes
  the old ids; decks are unchanged for the same choices.
- **Convergence levels show their values.** In Setup, Batch Setup and the workflow builder
  each SCF tolerance level reads "2 - Tight (TOLINTEG: 8 8 8 9 24, TOLDEE: 9)" and each
  optimization convergence level its TOLDEG, TOLDEX, TOLDEE and MAXCYCLE; the row's hint
  names the chosen level's values. The CLI's menus and the planner's FREQ notes print the
  same values, all from the one table in `d12_constants`.
- **Bonds, radii and polyhedra of heavy elements.** See Upgrading.
- **Slabs, polymers and molecules in the editor:** Clean Geometry keeps no space group for them
  and relaxes only the periodic directions; saving one as CIF or POSCAR boxes it with 15 Å of
  vacuum (extended XYZ keeps `pbc`); Edit Cell scales only the periodic directions, and the
  Inspector's Cell section shows the non-periodic vector read-only.
- **`mace preopt` and `mace calc` keep a slab's, polymer's or molecule's periodicity.** They
  read P1 SLAB, POLYMER and MOLECULE decks (which 1.1.5 refused), extended XYZ with its `pbc`,
  plain XYZ and POSCAR; `--relax-cell` relaxes only the periodic directions (a slab given with
  `pbc="T T F"` now relaxes its in-plane cell), and results are written as `.extxyz` plus a P1
  CIF boxed with 15 Å. `mace preopt --device auto` is accepted (CPU for the size limits).
- **The ML model registry has scopes.** Clean and `mace preopt` see exactly MACE-MPA-0 and
  CHGNet, as before; `mace calc` and `mace mlip list --all` see the new models. The ML
  environment probe also reports orb-models and mattersim.
- **GUI Inspector:** the 2×2×2 and 3×3×3 buttons are the cells picker; FREQ's "Arrow scale" is
  **Arrow length**; the Volume inspector's Slice section comes after Color, and "Show a lattice
  plane" reads "Show a slice plane".
- **GUI: short Explorer chips.** Band and DOS data (`.BAND.DAT`, `.DOSS.DAT` and a BAND or DOSS
  fort.25) read `BAND` and `DOS`, outlined as plot data, and a fort.25 map `MAP`. The text
  output of every properties run (BAND, DOSS, TRANSPORT, CHARGE+POTENTIAL, ORBITALS) is a
  dashed `out`, as other outputs are (it was `TRANSP`, `CHG+POT` and so on); its tooltip still
  names the calculation.
- **GUI: coordination polyhedra read as in VESTA.** The centers are the cations coordinated by
  anions (O, N, F, Cl, S, ...): a perovskite draws its BO6 octahedra and leaves the A site a
  ball (its polyhedra share faces with the smaller ones), never carbon, an anion or an
  intermetallic, and a cation-cation contact (Mg-Si in an olivine) is no vertex. Faces are
  translucent (50 %) in the center's color with thin edges a shade darker; the sticks from a
  center to its anions are gone, the center atom is small and the corner anions smaller. A
  polyhedron is drawn once, around the center inside the drawn cells, not again at its copies
  on the far faces (those copies, and anions at no drawn corner, are left out), and a corner
  outside the cells gets its atom. Inspector › Rendering › Polyhedra sets the center elements,
  Face Opacity, Edges and Center Atom (Small, Hidden, Full Size) per document; Settings ›
  Viewport holds the defaults. `mace analyze polyhedra` lists the same polyhedra, and the SVG
  export draws them too.
- **GUI: the Move tool applies where the button came up** (it used the last preview frame), and
  below 1100 px the toolbar's tool buttons are 28 px wide so the Rotate button fits the 1024 px
  minimum window.
- **`mace gui --port` has no fixed default** (see Upgrading), and "Drafts saved under another
  port" shows only when the port differs from your usual one.
- **Help › Documentation and every docs link** point at the `v<version>` tag only for a final
  version whose tag exists in the checkout, else at `main` (a version not yet tagged gave a
  404).
- **The database's property keys (DB_AUDIT L1-L8, B8, B14, B15).**
  - **One key registry.** `mace/utils/property_keys.py` lists every name the
    extractor writes with its category, unit, type and meaning; it replaces
    the substring rules that filed thermochemistry under structural/other,
    the ECH3/POT3 keys under population analysis and split the transport
    keys. Categories: lattice, structural, crystallographic, energy,
    electronic, band_structure, density_of_states, population_analysis,
    optimization, frequency, thermodynamics, transport, charge_potential,
    orbitals, scf_settings, computational. units.py takes its default units
    from it, and validation.py checks the database's own names.
  - **Merged duplicates:** `classification_band_gap` into `band_gap`; the
    four BAND.DAT gaps into `band_fundamental_gap_ev`; the two DOS gaps into
    `dos_band_gap_from_dos_ev`; five DOS-at-E_F keys into
    `dos_at_fermi_total`/`_alpha`/`_beta` (states/eV); three spin flags into
    `spin_polarized` (an unrestricted run); three Fermi energies into
    `fermi_energy_au` (the SCF's, else the BAND/DOSS print);
    `final_primitive_*`, `final_crystallographic_*`, `final_density`,
    `final_atomic_positions` into the plain names; `scf_diis_enabled` into
    `scf_diis`; `doss_dat_metallic` into `dos_is_metallic`;
    `electronic_classification_advanced` into `electronic_classification`.
  - **Removed** (dead, constant or redundant): `has_dielectric_data`,
    `dielectric_extraction_note`, `dos_analysis_gcrit_factor`,
    `band_start` when it is 1, `band_structure_k_range_min`,
    `advanced_analysis_available`/`_method` and the "No BAND.DAT" note,
    `magnetic_type`, `conductivity_type`, `conductivity_type_advanced`,
    `conductivity_estimate_advanced`, `insulator_type`,
    `semiconductor_type`, `is_semimetal_advanced`, `band_gap_advanced_ha`,
    the Drude `real_*_mobility` (a fixed τ = 1e-14 s, read by nothing), and
    the never-matching regexes (memory, alternative CPU times, DOS energy
    range and broadening, VBM/CBM energies, the gap-based effective-mass
    estimate).
  - **Renamed:** `total_cpu_time` to `cpu_time_total_s`; the Mulliken
    tables' per-atom `mulliken_charge` to `mulliken_population` (it is the
    atom's electron population; the processed net charges were right).
    **New:** `wall_time_s` (the last TELAPSE), `layer_group_number` and
    `layer_group_symbol` of a slab.
  - **`calculation_type`** uses MACE's calculation types (OPT, SP, FREQ,
    BAND, DOSS, TRANSPORT, CHARGE+POTENTIAL, ORBITALS), as
    `calculations.calc_type` does (was `geometry_optimization` and
    `single_point` for two of them).
  - **No placeholders:** a slab's `primitive_c` (and a polymer's b and c),
    the formal 500 Å, is not stored; a molecule stores no
    `space_group_number` (CRYSTAL prints P 1 for one).
  - **`lowest_frequency_cm` leaves out the rigid-body modes** (the 3, or a
    molecule's 6, linear 5, modes closest to zero, as
    `num_imaginary_frequencies` does); it is negative for an imaginary mode.
    It was the lowest positive mode, usually a rigid-body one of a few cm⁻¹.
  - **Thermoelectric values per axis.** A TRANSPORT run stores the peak
    power factor and ZTₑ along each axis (`transport_power_factor_max_xx`
    ... `_zz`, `transport_zt_electronic_max_xx` ... `_zz`) and the best axis
    (`*_best_axis`), and with `--kappa-lattice` the total ZT per axis
    (`transport_zt_total_max_xx` ... `_zz`, `transport_zt_total_best_axis`).
    PF and ZTₑ of tensors averaged over their diagonal are no physical
    quantity of an anisotropic cell (the afi framework: 19.55 averaged,
    15.44 / 15.44 / 20.46 by axis); the averaged values stay as
    `transport_*_max_avg`, and `transport_tensor_average` says which average
    they are. A slab has xx and yy only, and its average is the in-plane one
    (the vacuum direction no longer dilutes it by a third); the 2D files'
    columns (`sigma_xx sigma_xy sigma_yy`, CRYSTAL23 manual p. 315) are read
    by name. `mace analyze --extract-properties` prints the axes of each
    TRANSPORT run, and the GUI's Database view explains each key on hover.
  - **Schema:** a unique (material, calculation, property) index, an index
    on `properties(calc_id)`, and the `property_blobs` table for the large
    JSON values (the GUI's inspector shows them with the rest; exports leave
    them out unless named). The always-NULL `confidence` column is kept so
    MACE 1.1.5 can read the database. See Upgrading for the migration.
  - **Removed `dat_file_processor.process_calculation_dat_files`** (no
    caller; it stored a Python dict's text as a property).

- **GUI band plots: spin down dashed over spin up, in a blue / red pair.**
  Spin down was a thinner dotted line in the first series' color drawn under
  spin up, so on a weakly polarized run it disappeared under spin up; it is
  now dashed at full width over spin up, and both spins use the plot style's
  spin pair (blue / red by default; Publication black / vermilion).
  The subtitle says how far apart α and β are. The DOS beside it draws its
  total in the same pair when both spins are shown, and the total's fill is
  a little stronger (18 %).
- **GUI DOS: projections by mode.** A DOS draws the projections its
  DOS projections mode picks (Auto: by orbital for one element, element × orbital
  for two or three, by element for more) in element or orbital colors,
  named "C p" (was every projection in palette order, named "C (p)").
- **A new DOS layout, the same in the GUI, `mace plotting` (plotly and
  matplotlib) and the galleries.** A spin-polarized DOS is mirrored with
  magnitudes on both sides and up/down labels; a closed-shell DOS is
  one-sided, filled in the band color. The totals are filled in the
  spin pair, and the projection colors keep clear of it. Only the 2-4
  projections that carry the DOS in the window are drawn (the rest are
  hidden; Plot options shows them). The energies outside the DOS run's
  window are shaded as no data, the Fermi line is dotted, and one legend
  holds two titled groups, Spin and Projections. Closed-shell bands beside
  it are drawn in the closed-shell band color (`--band-color`).
- **GUI: atoms drawn at 40 % of their atomic radius (VESTA's rule).**
  With Settings › Viewport › Radii Atomic (the default, unchanged) and Atom
  scale 0.4, ball-and-stick atoms are 0.4 × VESTA's atomic radius (Na 0.76,
  Ti 0.59, Fe 0.50, O 0.30 Å), where every atom was 0.28 × its van der
  Waals radius and every transition metal the same 0.42 Å. Radii van der
  Waals draws the old sizes.
- **GUI: the zone center of MACE's default k-paths reads Γ from the data.**
  The GUI turned every bare `G` into Γ itself, including seekpath's `G` of
  tI2 and mC2, which is not the zone center; the label now comes from the
  shared reader (see Fixed).

- **The GUI's side panels follow the document in focus (the panel
  context).** The Inspector and the bottom panel always refer to the
  document in the center (with the editor split, the focused group's), and
  each names it in its header ("Inspector · NaCl.cif", "Atoms · NaCl.cif").
  A panel with nothing for that document shows a short note instead ("No
  timeline: mgo_doss.DOSS.DAT is a DOS plot. The Timeline tab applies to
  optimization runs.", with a button such as **Open mgo_doss.out**), and its
  tab is dimmed but stays in place; the Modes tab is now always shown,
  dimmed unless a FREQ output is in focus. A band or DOS plot, an IR or
  Raman spectrum, a volume, a 2D map, a `.d3` or a job log shows the
  structure of the run it came from in the Atoms table, Coordination and the
  Inspector's Structure and Cell, read-only and labeled with its source
  (new `/api/related`: the run of the same name, the material's SCF run
  nearby, the properties run that wrote it, the material's `.d12`, the
  cube's own atoms); when two runs fit equally well the panel offers both.
  A DOS plot's projections are listed with the atoms they cover. Tasks and
  Problems (every document) and Jobs (the folder) are global and say so.
  Switching back to a document restores its panels' scroll position and
  selection (`docs/gui.md`, What the side panels show).
- **`mace plotting`'s default band/DOS energy window is -6 to 6 eV, the
  GUI's** (was -8 to 8 eV): `--e-lower`/`--e-upper`, the gallery's window
  (`mace plotting --gallery`, the GUI's Plot Gallery) and the help and docs.
  See Upgrading from 1.1.5.
- **One formula helper, `mace/utils/formula.py`, for the CLI and the GUI.**
  The materials.db formula (`mace analyze --extract-properties`), the
  structure view's reduced formula, Z and Hill formula, the Database view's
  reduced formula, the slab builder's termination names and the ion
  fragments' Hill formula each had their own code (four orders over three
  element tables). They now call one module; every output is unchanged,
  checked against the former code's results for every element, random
  mixtures, and the material ids and formulas of the real test outputs. The
  structure view's Hill formula keeps ase's form (H first even with no
  carbon: HF), which differs from the ion fragments' textbook Hill (FH).
- **The GUI's database export is `mace database --action export`.** The
  Database view's Export Table hands its filtered, sorted rows to the CLI's
  own export writer (now `mace/utils/db_export_formats.py`) instead of its
  own CSV/JSON code, so it writes Excel, LaTeX and HTML too, and every format
  is the CLI's file byte for byte apart from the export time. The CSV was
  already identical; the JSON was not: the GUI wrote one compact line per
  record, put `record_count` outside `metadata`, and added a `source` key. A
  filtered export now names the GUI's filters in its metadata, as the CLI
  names its `--filter` text.
- **Docs reorganized by setup, so a new user finds how to run `mace gui`
  in their own situation.** docs/gui.md starts with a table of contents,
  "Where MACE runs" and a "Choose your setup" table (where the GUI runs, your
  OS, how you connect, where you view it), and each row links to one section
  with numbered steps from zero: `mace gui connect`, the standalone `.sh` and
  `.ps1` scripts, MobaXterm, VS Code Remote-SSH, a plain ssh tunnel, and
  running it on your computer only. INSTALLATION.md has a new "Where to
  install" section (MACE on the cluster for full use; what your own computer
  needs at minimum; what a local install alone is for), and the README a
  short "Getting started". Old links to docs/gui.md's sections still work.
- **A memory the site settings set is offered as set by the planner.** The
  planner used to scale it per calculation type (a `mem_per_cpu = "5G"` was
  offered as 4G for SP and 7G for FREQ); it now scales only its built-in
  values. With no settings the offers are unchanged.
- **`mace submit` checks the folder or deck before the `-i` prompts**, so a
  wrong path or a folder without decks stops before any question.
- **`mace plotting` draws atoms in VESTA colors by default, matching the
  GUI.** Structure SVGs, FREQ mode views and cube atom overlays used their
  own color tables before. To get the old colors back, pass
  `--palette legacy`, or choose the "Legacy" preset in the GUI's View ›
  Element Colors and click Set as Default.
- **Building the database is about 6x faster.** `mace analyze
  --extract-properties <dir> --register` writes each output's property rows
  in one transaction (one commit per output instead of one per row) and
  registers each calculation in one, and its whole-file searches skip files
  that cannot match. On the 707-output test corpus the build takes under 2
  minutes instead of 9 to 12, and stores exactly the same rows. If the
  database stays locked while an output is saved, none of that output's
  rows are written (before, the rows saved until then stayed).
- **Closed-shell bands are blue.** A run that is not spin-polarized draws its
  bands in the color pair's first color (blue in the default style) beside a
  DOS total of the same color, with no spin legend; a metal (no gap at E_F)
  draws Overlay, the second color dashed on top. The Band style control
  (Single, Overlay, Ink, Auto; GUI Style section and Settings › Plots, `mace
  plotting --band-style`, `[plots] band_style`) chooses another: Ink draws them
  in the plot's text color. Each plot preset has its own `bands` color;
  `--band-color`, Settings › Plots › Band color, the plot's Style section and
  `[plots] band_color` set another. Spin-polarized runs keep the spin colors.
  The GUI calls the spin pair **Color pair**, in its own Colors group (it
  drives the bands and the DOS), and the projection choice **DOS projections**
  (`--dos-projections` is an alias of `--dos-colors`).
- **New `mace plotting --width`, `--height` (inches) and `--dpi`** for band,
  DOS and band + DOS figures, with both backends.

### Fixed

- **Phonon plots no longer show a spin legend.** The phonon dispersion, the
  phonon DOS and the phonon band + DOS figure (`mace plotting
  --phonon-band-dos` and the GUI's paired phonon plot) showed "Spin /
  α = β (closed shell)". Phonons have no spin: the DOS's legend group is now
  "Phonon DOS" (Total, or the projections), a dispersion alone has no
  legend, and the GUI's note line and `mace plotting`'s console say "6 phonon
  branches" instead of "closed shell" and the Fermi-level hint. Electronic
  band and DOS legends are unchanged.
- **The DOS smoothing note is in the plot's unit.** A phonon DOS said
  "smoothed, σ = 0.003 eV" on a cm⁻¹ axis; it now says "σ = 24.2 cm⁻¹" (or
  THz, meV, or the electronic plot's unit). The smoothing itself was already
  right: σ is set in eV and applied to the eV-scale data.
- **Color by Potential's color bar is honest.** The bar on a density surface
  colored by its potential always said "red = negative (electron-rich)" and
  put a "0" tick in the middle. It is now a thin vertical bar at the view's
  right edge, like the slice colorbars. It shows round ticks at their true
  places, the unit (Ha e⁻¹) and colors taken from the surface's own
  gradient. Sign words appear only when the range has both signs. A range of
  one sign says so ("all positive on this surface"). `mace plotting`'s
  dual-cube figure says the same in its caption, and its colorbar now shows
  the unit.
- **The automatic potential range no longer starts at a false 0.** A surface
  point on the grid's first plane read the interpolator's fill value 0
  (a round-off just outside the grid; hexagonal and fcc cells), so an
  all-positive potential got the range 0 to max (h-BN, diamond). The range
  is now the surface's own, in the GUI and in `mace plotting`.
- **Export Image and Copy Image work on a Volume document.** They were
  structure-only. The PNG holds the view with its axis triad and the
  potential color bar. The off-screen render no longer runs CSS transitions
  under Reduce motion, so the viewer is never read at a stale size.
- **The orbital picker clears the Explorer's edge tab.** With the Explorer
  hidden, the tab on the editor's left edge covered the picker's first
  column ("Cells" read "ells"). The picker now leaves room for the tab. The
  plot, output, text and volume views were checked and were already clear.
- **The Inspector's Brillouin zone grows with the Inspector.** The zone's
  box was 260 px high at any width. It is now near square, so a wider
  Inspector shows a larger zone. The canvas is redrawn sharp at the new size
  and fitted again.
- **Pore surfaces, Miller planes and nets are drawn over the whole display
  range.** Structure Analysis' overlays of the cell were drawn in one unit
  cell only, even with the structure shown 3×3×3 (the N × M × L cells picker
  or a display-range preset). They are now drawn in each cell of the range,
  as the atoms are, except along a slab's or polymer's open axes: the mesh is
  built once and each cell draws a copy moved by its lattice vector, so 27
  cells cost about one cell's build. The channels join across the cell faces
  (also in Wireframe), each pocket is whole once per cell with its own color
  in every copy, and a Miller plane on a cell face is not drawn twice. A
  crystal shape is not periodic and stays one.

- **Orbitals: β is drawn for a spin-polarized run with α = β.** The Orbitals picker said "Self-check
  passed (β failed: not drawn)" for every spin-polarized closed-shell run (MACE's default, SPINLOCK;
  the example suite's diamond, h-BN, polyacetylene and EC). CRYSTAL23's ORBITALS writes the β block
  of such a run with coefficients that are not orbitals (zeros for EC, rank 3 for diamond, values up
  to 1e42 for h-BN), while its α orbitals pass the check to 1e-5; a run whose spins differ (O<sub>2</sub>,
  bcc Fe) has valid β coefficients. MACE's reading was right and the check stays as it was. When
  every β level has the energy and occupation of its α partner and the `.out` reports no net spin,
  β now shows the α orbitals, checked again, and the picker and `mace plotting --orbitals` say so
  ("β = α: CRYSTAL wrote no valid β coefficients …"). Otherwise a failing β is still refused.
- **The Rotate tool is grayed out where it cannot act.** It was offered in the orbital, volume,
  Modes and optimization-run views, and did nothing there (its wheels and panel belong to the
  structure view). It now works in structure documents only; elsewhere it is grayed out with the
  reason (drag to turn the view, or View › Rotate 90°, Alt+arrows), and a Rotate tool left on goes
  back to Select when such a view opens.
- **Band + DOS from two folders: a spin-locked run's Fermi level.** The pair check read CRYSTAL's -1.0 Ha
  placeholder from a DOSS output as its E_F and warned "The Fermi levels differ by -25.09 eV" for the
  example suite's diamond; it now takes the derived E_F the rest of MACE uses (mace.utils.fermi_level).
- **A cube's isosurfaces join across the cells of a supercell.** A density, potential or spin
  cube shown over a display range had a gap at every cell boundary: the page drew each cell's
  surface with 3Dmol's addIsosurface, which smooths the mesh as an open sheet and pulls its
  border in from the cell's faces, and it set the cells the grid's points times its voxel apart,
  one voxel more than the cell of CRYSTAL's closed grid (100 planes span 99 voxels; a strided
  grid or the example suite's every-2nd-point cubes stopped short too). The cell the atoms,
  the cell box and the surfaces repeat by is now CRYSTAL's own (the cube's header), and a
  periodic axis reaches the page as whole voxels of one period plus the closing plane (a stride
  that does not divide the period is resampled across the face, refined grids use the periodic
  cubic spline). The page pads that grid with the next cells' planes, marches and smooths it with
  3Dmol's own MarchingCube and cuts the mesh back to the cell, so the cells' surfaces meet
  without a seam or a doubled face, at every mesh quality and style and for both signs. The
  mesh is made once per level and moved to each cell (one march, not one per cell). A slab's
  vacuum axis, a polymer's b and c and a molecule are drawn as before; orbitals already draw
  their cells from one grid.
- **Clean Geometry holds the bonds the view draws.** Clean's bonded pairs (`clean.bonded_pairs`)
  were the pairs within 1.2 × the covalent sum with every metal-metal pair skipped, while its
  documentation said "as the viewer draws them": an alloy whose bonds the view draws (PdZn, a
  Cu-Au cell) got "nothing to clean", and a structure's Build › Calculate Bonds… criteria were
  ignored. The server now has one copy of the browser's bond rule (`structures.bond_rule` and
  `bond_pairs`, the twin of geom/core.js bondRule and periodicBonds, which tests/test_bond_rule.py
  pins to it). Clean and `mace preopt`'s springs use it, with the document's criteria (the Clean
  panel sends them), and so do `mace analyze` (bonds, topology, polyhedra, planes), Compare's
  bond table, the coordination shells and rendered animations, whose bonds (1.15 × the covalent
  sum with no metal rule) drew Mg-Mg in MgO and no Ag-Cl in AgCl.
- **TRANSPORT and DOSS-window decks are placed around a trustworthy Fermi energy.** CRYSTAL's
  MURANGE and TDFRANGE (eV) and a DOSS window's BMI/BMA (Hartree) are absolute energies. After an
  SCF that ended with its spins locked (SPINLOCK, MACE's spin-polarized default for a
  closed-shell system) the output prints no E_F, and opt2d3 wrote the TRANSPORT deck's -2..+2 eV
  as absolute energies ("Could not extract Fermi energy, using manual values"): the example
  diamond's μ window lay inside its gap (E_F -2.12 eV), σ was ~0, and only 969 points passed the
  σS check. A DOSS window without E_F was centered on E = 0. E_F now comes from the SCF, else a
  BAND or DOSS run of the same SCF beside it (mace.utils.fermi_level.scf_fermi: same title,
  opt2d3's names, the run folder or the folders beside it); without one a TRANSPORT deck relative
  to E_F is refused with the reason (`--config-file`, workflow steps) or asked as absolute
  energies (interactively), and a DOSS window is dropped for all bands, never placed around the
  -1.0 placeholder. Setup stages the BAND or DOSS run it uses. TRANSPORT's "relative to VBM"
  answer, which also wrote its numbers as absolute energies, uses the same E_F.
- **TRANSPORT has its own k mesh.** BOLTZTRA's NEWK reused the parent SCF's SHRINK, which
  converges energies, not the transport distribution (a sum of band velocities over the k points on
  0.01 eV bins): at the example suite's SCF meshes σ was 10-170% and S up to 215 µV/K (mean) off the
  converged values, and diamond's 300 K Lorenz number swung from 0.02 to 24 × 1e-8 W Ω/K² across its
  valence band. opt2d3 now asks for the mesh ("Select k-point mesh"): Screening (the parent's mesh),
  Standard (the default), Fine, a k spacing or an IS; `--transport-k` and `--transport-is` set it,
  and Setup, the planner, settings files and workflow steps use the same resolver
  (Crystal_d3/d3_config.transport_mesh). A spacing gives IS = the largest ceil(|b_i| / spacing) over
  the periodic reciprocal vectors, never below the parent's IS, ISP = 2 IS. Standard is 0.064 / 0.015
  / 0.009 1/Å for 3D / 2D / 1D: from HPCC runs of the five suite materials at their SCF mesh and up to
  32 times finer, the coarsest spacing with σ within 5% and S within 5 µV/K of the densest run at
  300 K. The transport plot and `mace analyze` (`transport_mesh_note`) flag a run whose mesh is below
  60% of that Standard IS, or whose 300 K Lorenz number in the bands is more than 30% from Sommerfeld's.
- **BOLTZTRA's scratch files are written on the node's local disk.** BOLTZTRA writes one
  scratch file a rank, fort.70.peN (4.5 GB each for diamond at the Standard NEWK IS 48), that
  nothing reads after the run. On MSU HPCC's shared scratch file system that diamond run took
  62 minutes, 2622 s of them in CRYSTAL's SMAT stage; with the files on the node's /tmp it took
  1:47 with byte-identical SIGMA.DAT and SEEBECK.DAT (dev-amd20, 4 ranks). The Gilat net (ISP 96
  or 48) changed neither the time nor the results. The properties job script (SLURM jobs and
  `mace run`) now makes fort.70.peN links to a directory on the node (`$TMPDIR`, else `/tmp`,
  when it has 64 GB free; `MACE_BOLTZTRA_GB` sets that) and removes it after the run; without
  one the files are written in the scratch directory as before. A job script generated before
  this keeps the old behavior until it is generated again.
- **TDFRANGE follows E_F.** The transport distribution range was written as -5..+5 eV absolute,
  so for any material with E_F below about -3 eV it missed the chemical potentials: σ, S and κ
  were zero at every point of the example SOD (E_F -6.75 eV) and h-BN (-5.63 eV) runs. It is now
  E_F -5..+5 eV, like MURANGE's E_F ±2 eV.
- **The workflow planner's Basic DOSS summary says what the deck is.** It listed "Total DOS only
  (no projections)", "1000 energy points" and "-20 to 20 eV" while the step writes opt2d3's
  default deck: projected on each element's orbital types with element totals, every band, at
  the Standard energy step.
- **A spin-locked SCF's band structure has a Fermi level again.** A
  spin-polarized SCF (SPIN, MACE's default) that ends with its spins still
  locked (SPINLOCK 0 50 on diamond: 6 cycles) computes no Fermi level: CRYSTAL
  keeps its placeholder −1.0 Hartree, every properties run prints FERMI
  ENERGY −0.100E+01, and a BAND run without NEWK writes its BAND.DAT and
  fort.25 as E − (−1.0). The example diamond's band analysis then gave a
  direct 249 eV gap and no hole masses, the band plot sat 27 eV off, and
  `fermi_energy_au` was stored as −1.0 (also for its DOSS run, whose DOSS.DAT
  has the right −0.07797). One helper, `mace.utils.fermi_level`, now gives
  every reader its Fermi level: the file's own, or, for the placeholder, the
  top of the occupied bands from the electron count split by the locked
  α − β (diamond: −0.07797 Ha, what the DOSS run's NEWK computes), and no
  number for bands that overlap (a metal). The extractor and its derived
  properties (band edges, masses, classification), the GUI's band plot,
  `mace plotting` and the fort.25 conversion all use it; the
  property output (`fermi_energy_note`), the plot and `mace plotting` say
  when E_F was derived. A properties run without band data (CHARGE+POTENTIAL,
  ORBITALS) stores no Fermi energy instead of −1.0. With the edges back at
  E_F, a band flat to the BAND.DAT's 5 decimals at its top no longer puts the
  hole mass's extremum at an inner tied point ("1.00 of K–Γ"): a segment end
  within the edge tolerance is the extremum, as the band-edge analysis
  already had it. SPIN stays the default.

- **An EOS or QHA run card shows the run's reference-cell energy.** The run
  card (Run Analysis) read the whole output and showed the last SCF energy,
  a strained volume's; the database stores the energy of the reference
  (unstrained, the parent's) cell, the first SCF. The card now reads the
  energy, atoms and structure through the extractor's own
  `mechanics_reference_text`, so it and the database agree (diamond EOS:
  -76.194117800537 Ha, not -76.19415621681).

- **The Properties tab computes a run's reference energies as the run.** For
  a run not in a database, the tab's values looked the reference runs up
  in the run's database without knowing which of its runs it was, so the
  lookup could take the run itself, its material's runs or its saved
  choices differently from the extraction. The tab now computes a run the
  database holds under its calc_id and material, the extraction's own
  path, and the parity test compares through the same route.

- **A FREQ run's phonon DOS file comes back from scratch.** The SCF job
  script copied back IRSPEC.DAT, RAMSPEC.DAT, PHONBANDS.DAT and fort.25 but
  not PHONDOS.DAT (FREQCALC PDOS); it now comes back as `<job>.PHONDOS.DAT`,
  the name the example suite uses, and `mace completion` moves it with its
  run. A job script MACE writes from the template differs from the preview's
  by this line.

- **Phonon band structures are labeled M, Γ, K, not "(9,0,0)/18".** A
  phonon dispersion's ticks (the GUI's plot and Inspector, and `mace
  plotting`) showed the segment ends as integer coordinates over ISS: FREQCALC
  BANDS takes no labels, so the deck holds only integers. opt2d12 already
  titles the deck with the path it wrote (`... - Phonon Band Structure -
  default - M-GAMMA-K`, the slab's layer-group path, the polymer's Γ-X, the
  space group's for a crystal), as opt2d3 titles a BAND deck. The ticks now
  take those names, read by the electronic band plot's own title parser
  (`ipBANDS_V2.kpoint_path_labels`), when they fit the segment ends (one per
  tick, Γ exactly at the origin); otherwise the coordinates stay.

- **Phonon supercells are their cell's structure in the reference
  energies.** A SCELPHONO run's atoms and energy are the supercell's while
  its cell (the first one printed) and its FREQ thermodynamics are the input
  cell's. h-BN's 2x2 phonon supercell (B4N4) was therefore taken for a BN
  sheet with three BN adsorbates in the same cell and given an adsorption
  energy; diamond's SP, OPT and CPHF runs got a formation energy of
  +0.006 eV/atom against diamond's own phonon supercell (a k-point sampling
  difference, not a phase); and the supercell's ΔH and ΔG came out at
  907 eV/atom (its H per C2 against its C16 energy). A run's cell is now
  the supercell's (the expansion's determinant times the input cell), a
  SCELPHONO run's thermodynamics are scaled to its supercell (EL tells: a
  SUPERCELL geometry's FREQ prints them for the whole cell and is unchanged),
  and the elemental lookup leaves out runs of the run's own structure
  (the same composition and cell per input cell), so every diamond run is
  the lowest-energy C phase and skipped. Real adsorption complexes (FSI on
  four-layer graphene) are found as before.

- **opt2d12's tolerance menus offer a parent's own values.** A parent whose
  TOLINTEG/TOLDEE are none of the Standard/Tight/Very tight levels (phonopy's
  Si example: TOLINTEG 8 8 8 8 16, TOLDEE 9) had no choice of its own in the
  SCF tolerance menu: Enter kept the values, but the menu listed only the
  presets and Custom, Custom offered Standard's 7 7 7 7 14 / 7, and
  Calculation Setup's tolerance select showed the raw "8 8 8 8 16" outside
  its options. The menu now lists `5. Keep the parent's - TOLINTEG: 8 8 8 8
  16, TOLDEE: 9` after Custom, as the default (1-4 keep their numbers, so
  answer files are unaffected); Custom's level and values default to the
  parent's (FREQ: its default, below); and Setup
  selects "Keep the parent's" with its values. The optimization convergence
  menu does the same for OPTGEOM criteria that match no preset (`5. Keep the
  parent's - TOLDEG=..., TOLDEX=..., MAXCYCLE=...`). `--non-interactive`
  already kept the parent's values and still does.

- **A FREQ deck's SCF tolerances are never looser than the parent's.** FREQ's
  default, Very tight (TOLINTEG 9 9 9 11 38, TOLDEE 11), replaced the
  parent's tolerances whatever they were, so a parent at 10 10 10 12 40 / 12
  got a looser FREQ deck. Each TOLINTEG entry and TOLDEE is now the larger of
  the parent's and Very tight's, on every route: the menu's default,
  `--non-interactive`, `--config-file` (the workflow engine's FREQ steps,
  which name no tolerances), "Use these exact settings" and Calculation
  Setup. A parent tighter in every value keeps its own (`5. Keep the
  parent's`, the default); one tighter in some values only gets the merged
  set as `6. Very tight, or the parent's where tighter`. A FREQ parent still
  keeps its own tolerances.

- **opt2d12's piped-answer check no longer reads OPTGEOM's TOLDEE as the SCF
  TOLDEE.** An OPT deck from an SP parent with TOLDEE 9, written with blank
  answers piped in, warned "TOLDEE: 9 -> 7": the check read the first TOLDEE
  in the deck, which was OPTGEOM's. It now reads the OPTGEOM block's TOLDEE
  apart, as "OPTGEOM TOLDEE", compared only when both decks optimize.

- **The PHONOPY "set folder is not empty" question is named in Setup's
  question list.** Folding `mace phonopy` into opt2d12 added the question with
  its text built at run time, so the check that every opt2d12 question is
  answered by Setup or listed could not name it and failed. The question is
  now written out where opt2d12 asks it and listed as not reachable from
  Setup (its run writes into a fresh folder, and its saved command passes
  `--yes`, which refuses without asking).

- **Physical constants: CODATA 2018 throughout, from one place.** The shared
  Bohr radius (`mace/constants.py BOHR_TO_ANGSTROM`) was the CODATA 2014
  0.52917721067 Å; it is now the CODATA 2018 0.529177210903 Å (a 4×10⁻¹⁰
  relative change of every Bohr ↔ Å conversion). The database's
  `UnitConverter` used CODATA 2014 and truncated factors (kJ/mol
  2625.499638, cm⁻¹ 219474.631363, THz 6579.683920711, Hartree/Bohr³
  29421.0108 GPa, 1 THz = 33.35641 cm⁻¹); the Born-charge LO-TO code used
  the CODATA 2014 Hartree in cm⁻¹, and the cube viewer a 6-digit Bohr. Every
  MACE module now imports its Bohr, Hartree, J, kJ/mol, kcal/mol, cm⁻¹ and THz
  factors from `mace/constants.py`, which derives them from the exact SI
  constants, and a test fails on a new hard-coded copy. Stored values change
  at most in the tenth significant digit.
- **GUI: alloys and intermetallics draw their bonds.** Metal-metal pairs are left unbonded so an ionic solid's cations stay apart (no Mg-Mg in MgO), and that rule left a structure of metals only with no bond at all: 143 of 300 random JARVIS-DFT CIFs drew none, 139 of them all-metal (PdZn, YbAg, YZnGa). A structure of metals only now keeps its metal-metal bonds in the viewer, the editor's neighbor and fragment selection, Bonded atoms outside, the classic views and Compare's bond table, as `mace analyze bonds` and topology already counted them; the 161 with a nonmetal draw exactly what they drew. 6 of the 300 still draw none (rocksalt GeSe and SnS, fcc Al: bonds just past 1.15 × the covalent sum; a one-atom cell whose bonds all leave it); raise the tolerance or reach across the cell boundaries (Build › Calculate Bonds…).
- **GUI: the rest of the structure keeps its style under polyhedra.** Only a center's sticks to its anions go (the polyhedron's edges stand for them); the A site's bonds (Sr-O in SrTiO3), the bonds between neighboring polyhedra (S-S in pyrite, Mg-Si in an olivine) and a carbonate's C-O are drawn in Ball and Stick, Sticks and Wireframe as without polyhedra. In Sticks the corner anions no longer vanish (an atom without bonds is a ball of the stick radius) and a left-out atom (a center's copy on a far face) is no longer drawn as a stick joint; the corner balls outside the cell take the style's size (they were ball-and-stick size in Wireframe and Space Filling). A corner at a coordinate ending in half a hundredth of an ångström (SrTiO3's 3.905 Å) is the drawn atom again, not a second ball over a hidden one.
- **Mechanics: an overflowed β table is "diverged", not "centrosymmetric".** CRYSTAL's `-8.9595+158` (no E) is now read as a number; a diverged, overflowed or incomplete β/γ table gives no SHG analysis and no zero conclusion (Ag2SeCl, P4mm, was reported centrosymmetric from 2 of its 10 rows).
- **Mechanics: a dielectric tensor that breaks the crystal symmetry is flagged.** ε∞ and ε0 are checked against the space group's crystal family (cubic isotropic; tetragonal, hexagonal, trigonal uniaxial), with CRYSTAL's CPHF DIIS test as a second sign; on a mismatch the report and the GUI warn and the principal n, 2V, optic sign and LO-TO splitting are not stored (Ag2SeCl's "biaxial, 2V 62.86°"). A CPHF that was unstable (DIIS test above 10³) or stopped unconverged is not stored either, whatever the symmetry allows (monoclinic Ag1Cl5, ε up to 777).
- **Mechanics: each computed LO frequency goes with its own TO mode.** Modes non-polar along q keep their frequency instead of being paired by sort order (Ag2Br2 along x: E1 136.3 → 161.6 cm⁻¹, was 136.3 → 145.7 and 147.0 → 161.6).
- **Mechanics: the derived numbers of a mechanically unstable C are flagged and not stored.** Directional extremes, sound velocities, hardness, Young's modulus, Debye temperature and the rest of an unstable tensor (E_min −3.8e8 GPa for C44 = −20 GPa) are shown as unphysical and kept out of the database; the report no longer crashes on their infinite values.
- **Mechanics: directions are labeled as Cartesian unless the crystal is cubic.** `x+y`, `x−z` for symmetry directions, `[u v w]` only in a cubic crystal, and an extreme off the symmetry directions by its components instead of a snapped `[3 4 0]`.
- **Mechanics: comparing an EOS run with itself finds no transition** (it reported 400 crossings where ΔH = 0); ΔH within 0.01 meV/f.u. is no difference.
- **Mechanics: a soft solid's Chen hardness is 0, not negative.** The formula's value (−1.24 GPa for K = 100, G = 20 GPa) is shown beside it and not stored.
- **Mechanics: a CPHF tensor with a non-positive principal value no longer stops `mace analyze elastic`** (a division by zero in the optic axial angle); it is reported as unphysical.
- **Reference energies no longer depend on the order a folder is read in.**
  `mace analyze --extract-properties DIR` computes the properties that read
  other runs (formation, cohesive, surface, adsorption, reaction energies) in
  a second pass after every run's own rows are stored, for every run of the
  folder (unchanged ones under `--skip-unchanged` too), so a lookup whose
  answer changed is updated; a saved `--reference` choice still wins.
- **Derived properties can be turned off.** `--no-derived` (or
  `MACE_DERIVED=0`) and `--skip-property NAME` (or `MACE_SKIP_PROPERTIES`)
  keep the stored rows; the queue's completion callback and the MCP results
  tool skip the slow `bader_charges` and `packing_fraction`
  (`MACE_DERIVED_EXPENSIVE=1` keeps them), and derived properties use at most
  `MACE_DERIVED_THREADS` (default: half the cores, at most 4) BLAS/OpenMP
  threads.
- **A reference run that cannot be read no longer deletes derived rows.** A
  locked database while a reference loaded aborted every derived property of
  the run and the re-extraction then removed its stored derived values; now
  only that property is an `error` (with the lookup's reason, not "needs the
  reference run") and its stored values stay.
- **The derived-property registry loads whole in every GUI server thread**
  (concurrent first requests could see an empty registry).
- **`--reference` checks its name** (`elements`, `atoms`, `bulk`, `surface`,
  `adsorbate`, `reactants`, `products`) and warns when an output without a
  calculation record cannot save the choice; saving a choice no longer commits
  the output's rows halfway through their transaction.
- **A standalone CPHF run is an SCF run for derived properties:** Mulliken
  summary, dipole, packing fraction and the reference energies apply to it,
  and it can be a reference run.
- **ΔH and ΔG of a run without its own FREQ run borrow only the thermal
  correction.** Another FREQ run of the material lent its whole G and H, so
  diamond's SP (C2) against its 2x2x2 supercell's FREQ run gave ΔH = -14515
  eV; now G - EL and H - EL are scaled by the ratio of atoms and added to the
  run's energy (ΔH = ΔE there), and a FREQ run whose composition is not a
  multiple of the run's is not used.
- **The functional of a deck with `EXCHANGE`/`CORRELAT` is that pair**
  (`PBE/PBE`, `LDA/VWN`, ` HYBRID n` for exact exchange), not `EXCHANGE`, so
  reference energies refuse to combine PBE and LDA runs; named functionals
  (B3LYP-D3, HSESOL3C, ...) read as before.
- **`mace analyze --extract-properties` no longer hangs on a polymer's phonon band output.** The FREQ
  table search had no terminator after a 1D dispersion's k-point tables (the example suite's
  polyacetylene PHONON_BAND), so it rescanned the rest of the file from each of its 99 tables:
  minutes per file, and the property parity test over the suite timed out at 900 s. The table now
  also ends at the next dispersion k point or the end of the file (3 ms; the suite's parity run
  takes 30 s).
- **The orbital viewer draws the spin channel that passes its self-check.** CRYSTAL23's ORBITALS
  run of a spin-polarized closed-shell system (MACE's SPIN default, alpha = beta) writes the BETA
  coefficients as zeros (a molecule) or as numbers that are not orbitals (periodic), measured on
  the example suite's EC, diamond, h-BN and polyacetylene, while the ALPHA ones pass the
  orthonormality check to 1e-6. The GUI and `mace plotting --orbitals` refused the whole file
  ("fails the orthonormality self-check"); they now draw ALPHA and refuse only BETA, saying which
  spin passes, and the status line reads "Self-check passed (β failed: not drawn)".
- **`mace elastic analyze` reads the polarizability of a molecule, polymer or slab.** A CPHF run
  of a 0D, 1D or 2D system prints "POLARIZABILITY TENSOR ALPHA (INDEPENDENT COMPONENTS)" and no
  dielectric tensor (its volume is not defined), and the analysis said "no ... results in this
  output", in the GUI's Mechanical Properties Results too. It now reports the alpha tensor in
  bohr^3 (the example suite's EC, polyacetylene and h-BN CPHF runs). A slab's or polymer's QHA and
  its EOS fit are reported in the units CRYSTAL prints for them (area in A^2 and modulus in GPa x A,
  length in A and GPa x A^2), in the report, the GUI dialog and its plots, where they read as a
  volume in A^3 and a modulus in GPa; the database keys in A^3 and GPa take only a 3D run's values.
- **GUI: Log Y on band and DOS plots is the DOS axis.** On a band + DOS plot
  Log Y applied to the DOS but read as if it applied to the whole figure, and
  on a band plot alone it plotted |E| of signed band energies. A band plot
  alone now has no Log Y; a band + DOS plot's button reads **Log DOS** and
  makes only the DOS axis logarithmic; a DOS plot alone keeps Log Y. The
  energy axis is never logarithmic, in `mace plotting` too. The new `mace
  plotting --log-dos` (for `--dos` and `--band-dos`) is the same switch, and
  Publication Figure and Copy CLI Command now carry it.
- **GUI: the optimization view of a slab, polymer or molecule draws the
  structure view's box.** With a display range such as 3×1×1, the
  optimization view of `polyacetylene_opt.out` drew a skewed sliver beside
  the atoms instead of a cell around them. The view passes its cells as
  n1×n2×n3, which the Vacuum box took for one count, so the periodic edges
  were not numbers. Every look (Overlay, Two-tone, Side by side, Displacement
  map) now draws each frame's box in the document's Vacuum mode around that
  frame's atoms, as the structure view does. A molecule's optimization and
  FREQ modes views draw its box too. The FREQ modes view refits when the
  display range changes. Side by side frames both panes at their new
  half width; it had used the full pane's width when it first opened.
- **Workflows: switching a later SP step to SOC picks a basis set it can run.** The step
  inherited the workflow's internal POB-TZVP-REV2, and the form showed the CLI's refusal in
  settings-file words ("set \"basis_set_type\": \"EXTERNAL\" ..."). Switching SOC on now sets
  the step's basis set to the matching external library (TZVP-REV2 for POB-TZVP-REV2,
  DZVP-REV2 for POB-DZVP-REV2) and, when every ECP atom of the structures has one, the
  official pob-TZVP-rev2-SOC basis set as the ECP route; the Spin-orbit coupling group says
  what it picked, names an element without a SOC basis set (its ECPs get INPSOC), and grays
  out the internal sets and the functionals the two-component SCF does not take (HSE06). An
  internal basis or such a functional left on a SOC step is named with the row to change, and
  the preview refuses the former.
- **Workflows: a later step can switch between internal and external basis sets.** The
  workflow builder's Basis set row offered MACE's bundled external libraries on a later step,
  then refused them ("a later step takes an internal basis set; an external one is chosen on
  the first step"). CRYSTAL takes either on any deck: a step now switches in either direction
  (external TZVP-REV2 on OPT, internal POB-DZVP-REV2 on SP, external DZVP-REV2 on SP2), and
  the spec's `basis_modifications` takes `{"new_basis": "full.basis.doublezeta",
  "basis_set_type": "EXTERNAL"}` next to an internal set's name. The CLI planner's basis menu
  offers the two bundled libraries (8, 9).
- **Workflows: a planned step's SCF and DFT grid changes are written.** The CLI planner's
  Advanced SP setup saved "Modify SCF convergence settings" (TOLDEE, FMIXING) and "Modify DFT
  integration grid" answers as `scf_modifications` and `grid_modifications`, and the engine
  never read them: the step ran with its parent's values. It now passes both to
  `CRYSTALOptToD12`, and the SCF question also asks MAXCYCLE and the mixing method.
- **Workflows: OPT3 inherits OPT2's settings, not the first OPT's.** The engine copies the
  first OPT's deck beside OPT2's when it writes OPT3 (for the symmetry), then took whichever
  deck the folder listed first as the parent: OPT3 (and the steps after it) could get the first
  OPT's k-point mesh, spin, DFT grid or SCF records instead of the ones OPT2 changed. It now
  takes the parent step's own deck.
- **GUI: a moved panel is no longer cut off at the window's edge.** A floating
  panel (Structure Analysis, Edit Cell, Set Coordinates, ...) dragged to a
  place on a wide window and opened again on a narrower one kept that place:
  only 240 px of a 600 px panel had to stay on screen, so the right column of
  the porosity results ("11.10% · 0.0…") and the Probe radius field were cut.
  A moved panel now stays whole inside the window when it opens, when it
  changes size and when the window is resized.
- **A chosen SeeK-path BAND path (format 4) of a slab or polymer.** A slab in a
  non-centrosymmetric layer group got the primed time-reversal copy of every segment from the
  static no-inversion tables (GAMMA-X-|-Y-GAMMA-V-|-GAMMA-X'-|-Y'-GAMMA-V', six segments for
  three); without a two-component parent (spin-orbit coupling), where -k is not k, the copies
  are left out. A polymer's path ran from Gamma to the next Gamma ("0 0 0  4 0 0" at ISS 4) when
  SeeK-path's primitive cell of the chain was half of CRYSTAL's; it now ends at X (k = 1/2).
  3D decks are unchanged.
- **A finished CPHF run is a CPHF, not an SP.** CPHF/CPKS outputs were read as SP: `mace
  completion` (now `completecphf`), the database scan, the property extractor, MACE GUI's batch
  view, the cluster history and `mace cluster` progress (mode `cphf` once the CPHF/CPKS block
  runs) now call them CPHF, from the module banner and results table CRYSTAL prints. FREQ runs
  with INTCPHF and PHOTOELA runs, which print them too, stay FREQ and ELASTIC. `mace submit
  --progress` refuses a deck whose type has no step in the template (no template has an
  ELASTIC, EOS, QHA or CPHF step) before writing a plan, as the GUI's Submit dialog does: such
  a deck ran as step 1 and started nothing after it.
- **Windows: another user's live process keeps its lock.** MACE GUI's check whether a
  process is alive read a refused OpenProcess (access denied: another user's process) as
  gone, so a launch lock or session record of a running process could be taken over. The
  pre-optimization sweep and `mace run`'s checks of earlier runs ask Windows the same way
  instead of `os.kill(pid, 0)`, which ends the process there.
- **A workflow step waiting in the queue for over a day keeps its folder.** Every
  `mace workflow --process`, `--status` and completion callback removed any
  `workflow_outputs/workflow_*` folder over a day old with no output in it, so a step
  staged there and still pending lost its deck and job script and the workflow
  stopped. Only a folder with no file at all, of a workflow with no step submitted, queued,
  running or held, is removed now.
- **Windows: the GUI's Clean methods are detected, and pre-optimization temp folders work.**
  They were named after `os.getuid()`, which Windows does not have, so the startup check failed
  and every Clean method showed as unavailable. On Windows the folder is named after the user,
  left-over folders are not swept, and a canceled child is stopped without POSIX signals.
- **A subcommand's `--help` shows its options.** `mace mlip fetch -h`, `mace calc opt --help`
  and `mace analyze porosity --help` printed the command's overview; they now print the
  subcommand's or tool's own options. `mace mlip --help`, `mace calc --help` and `mace analyze
  --help` are unchanged.
- **ML potentials: GPU 0 is nvidia-smi's GPU 0.** The ML worker (`mace calc`, `mace preopt`,
  Clean) now runs with `CUDA_DEVICE_ORDER=PCI_BUS_ID` unless you set another order; CUDA's own
  default numbers the fastest GPU first, so on a machine with two different GPUs `--device auto`
  could take the one nvidia-smi calls GPU 1.
- **An extended XYZ saved as `.xyz` keeps its cell and periodicity.** ase writes extended XYZ
  under `.xyz`; the GUI, `mace analyze` and `mace mcp` read such a file as a plain XYZ molecule,
  so `mace analyze pxrd si.xyz` failed and a `structure_vacuum` slab came back as a molecule.
  A `.xyz` whose comment line has `Lattice="` is now read as extended XYZ; a plain XYZ is a
  molecule as before, and so is an extended XYZ that says `pbc="F F F"`.
- **A follow-up of an elastic, EOS or QHA run gets the unstrained structure.** These runs
  optimize every strained cell or volume to its own FINAL OPTIMIZED GEOMETRY, and `mace
  opt2d12`, `mace opt2cif` and a RESTART deck took the first of them: a
  diamond EOS run gave a = 3.44764 Å instead of 3.54481 Å, an ELAPIEZO run a non-cubic cell
  under group 227. They now read the reference cell, the run's input geometry, at which its
  central point is computed. A run that pre-optimized its structure (PREOPTGEOM, or ELASTCON
  PRESSURE) is refused as a parent, with a note to use the optimization's output instead.
- **`mace analyze --extract-properties` stores an elastic, EOS or QHA run as one.** It
  recorded EOS, ELAPIEZO and PHOTOELA runs as SP and ELASTCON and QHA runs as FREQ, with the
  last strained cell's geometry, energies and populations and, for ELASTCON NUCHESS and QHA,
  the frequencies and thermodynamics of a strained or Γ-only Hessian. The type is now ELASTIC,
  EOS or QHA; geometry, energies and populations are the reference cell's (its central point)
  and no frequency keys are stored. Extract such runs again to replace the old rows.
- **Elastic, EOS, QHA and CPHF decks are sized as what they are.** `mace submit`, the queue
  manager and the GUI took a deck's type from OPTGEOM and FREQCALC only, so these decks got the
  SP's `[resources.SP]` table and size-aware suggestion, while on HPCC they ran 9 to 93 times
  as long as the SP of the same structure. A deck with ELASTCON, ELAPIEZO, PIEZOCON, PIEZOCP or
  PHOTOELA is now ELASTIC, and EOS, QHA and CPHF decks are their own types: each takes a
  `[resources.<TYPE>]` table (`mace site set resources.ELASTIC.walltime 3-00:00:00`), and the
  suggestions scale the SP's work by the measured ratios (docs/cli.md).
- **RESTART and RESTART2 of elastic, EOS and QHA runs work through MACE.** They read the run's
  ELASINFO.DAT or EOSINFO.DAT, which the job script left in scratch, and a RESTART deck had a
  new job name (another scratch folder) and CRYSTAL's default settings instead of the
  parent's. The job script now copies the file back as `$JOB.ELASINFO.DAT` /
  `$JOB.EOSINFO.DAT` and stages it for a deck with RESTART or RESTART2; `"restart"` in
  `--elastic-settings` (or the module question) keeps the parent deck's module settings and puts the parent run's file (copied
  back, or in the parent job's scratch folder) next to the new deck under its name, and refuses
  when there is none. Any follow-up of the same module keeps the parent's settings too. Job
  scripts written before keep their old staging: write them again for a restart.
- **GUI: Atom size and Bond radius resize the Stick style.** The Display section's Stick style
  drew fixed sizes (0.16 Å) whatever the sliders said; it now scales with them (unchanged at
  the defaults).
- **GUI: a fort.34 with symmetry operators opens, and so does the EXTERNAL deck
  that reads it.** CRYSTAL writes a fort.34 (.f34, .gui, .ext) as its symmetry
  operators plus the asymmetric unit; ase's reader refuses anything beyond P1
  ("High symmetry geometry is not allowed."). MACE now expands the asymmetric
  unit with the operators itself (bulk, slab, polymer, and molecule; checked
  against the final geometry of corpus OPT outputs), a damaged file says which
  record is wrong, and the error notice names the file once.
  Where both readings of the operators close (a chiral screw axis: 3₁/3₂, 4₁/4₃, 6₁/6₅,
  6₂/6₄), MACE takes the one that generates fewer atoms (the other adds the mirror image),
  then the one whose space group matches the file's group record; with neither, the column
  reading (x' = R x + t, as CRYSTAL23 writes it), with a warning naming both groups.
- **GUI: a single-point output is no longer presented as an optimization.**
  Its Run Analysis shows only the SCF tab (Energy, Convergence, Cell and
  Tracked plotted empty optimization axes), Optimization Trajectory,
  Convergence Criteria, Cell Along the Run and Track Measurement say why
  they are off, the Inspector calls its geometry "single-point" instead of
  "initial", and an SP whose geometry CRYSTAL printed more than once opens
  as one structure instead of a trajectory.
- **GUI: Build › Supercell (and the other builders) work on outputs with long
  workflow names.** The default name was the whole file stem, past the 61
  characters a name may have (or with characters such as `,` and `^`), so
  Create stayed disabled; the stem is now shortened and cleaned.
- **GUI: a 2×2×2 or 3×3×3 display range shows all three directions.** The
  camera kept the 1×1×1 zoom, so in a wide viewport the cells along c were
  cut off and the range looked like 2×2×1. A new range now refits an
  untouched view (a turned view zooms out to fit, its orientation kept). A
  SLAB or POLYMER still repeats only its periodic directions, and the toolbar
  now says so (3×3×1, with a note) instead of showing 3×3×3. The cube and
  orbital views do the same: a new range refits the camera around all the
  repeated isosurfaces and atoms (it kept the 1×1×1 view, so a 3×3×3 cube
  showed only the cells that fit), and a slab cube or orbital, whose
  periodicity comes from the cell in its header, shows 3×3×1 with the note.
- **GUI: the OPT view's Frame slider stays put while you drag it.** Crossing
  frame 0 hid the Δr choice and the legend's Cell line, which reflowed the
  toolbar and moved the slider under the pointer. Δr now keeps its place
  (hidden and disabled at frame 0), the legend keeps two lines, and the frame
  and Arrow × readouts keep their width. The sliders of the FREQ and volume
  options (Amplitude, Level, Opacity and the others) no longer resize as their
  value's readout grows.
- **GUI: the Rendering preset Custom is no longer grayed out.** It could only
  be reached by editing a value. Custom is now selectable at any time: it is
  your own look, kept (and saved) whenever you edit a rendering value, and
  choosing it again after another preset brings it back. With none saved yet,
  it starts from the current view and a note says so.
- GUI: a fast scroll down in a run, mode or volume view in Firefox no longer
  zooms the wrong way or blanks the view (the zoom step read Firefox's legacy
  wheelDelta before the standard deltaY, and its formula divides by zero at
  −600).
- **Charge and potential decks of flat 2D, 1D and 0D structures run.** opt2d3 wrote SCALE for
  their non-periodic grid, which CRYSTAL23 refuses for monolayer graphene and turns into a
  one-point cube for planar polyacetylene; it now writes RANGE there (see Upgrading). Checked
  on the MSU HPCC.
- **FREQ:** the GUI's "1.0×" was a hidden 0.5 Å fit, and `mace plotting --freq` added bohr
  displacements to Å coordinates and drew a periodic output's fractional coordinates as Å
  (collapsing the cell into about 1 Å). See Upgrading.
- **Cube views:** the Inspector's Atom size, Bond radius, radii, colors and style now change
  the atoms of a `.cube` view live; the Opacity readout follows its slider; the slice plane and
  the isosurfaces use the view's tokens, so a Dark theme with a White background (or Light with
  Black) no longer hides the plane; a fractional range along a non-periodic axis reports the
  copies drawn.
- **GUI:** underscores in panel-header file names are no longer cut off, and the right group's
  bottom panel in split view has its own ×.
- **Plots:** `Plotting/ipDOS_V2.py` exits 1 when a file fails (it exited 0).
- **Phonopy's parent check no longer refuses a SPINLOCK parent as magnetic.** It read
  SPINLOCK's "ALPHA-BETA ELECTRONS LOCKED TO ..." echo as a Mulliken block when the run printed
  none.
- **Clean and `mace preopt` find the vacuum around a planar molecule** perpendicular to a cell
  axis (ase's water); the wrap-around gap came out 0.
- **Windows:** `mace gui connect`, `--check` and mace-gui-connect.ps1 find ssh when PATH lost
  it (System32\OpenSSH, Program Files\OpenSSH, Git for Windows, VS Code's remote.SSH.path), and
  the GUI checks whether a process is alive without `os.kill(pid, 0)`, which ends the process
  on Windows.
- **`mace gui connect` says when the node behind the gateway is down.** With the jump hop, a
  node that was down (or whose ssh hung) and a passphrase or 2FA approval that took more than
  20 seconds both ended in "Connection to UNKNOWN port 65535 timed out" and "cannot reach host
  UNKNOWN": through the gateway ssh only knows that the node did not answer in time, and its
  login to the gateway counts toward that time. The message now names the node first: "the node
  ... did not answer through the gateway ...: it may be down or not accept logins (try another
  node, or mace gui connect --check)", then the slow login, with the `ssh-add` line and
  `--ssh-option=-oConnectTimeout=300`. A line while waiting says how long it waits and that
  Ctrl+C and another node is the way out. Through a jump host that may ask (no `BatchMode yes`
  in its ssh config) the node gets 120 seconds, so that a passphrase typed in time works; a
  gateway that does not answer still fails after 20 (a quick TCP check first), and your own
  `ConnectTimeout` still wins. Beside the connection, a second login to the gateway that cannot
  prompt (it works with an agent's key or a key without a passphrase) checks within 8 seconds
  whether the node's ssh answers, so a node that is down fails in about 10 seconds instead of
  120; the session's helper ssh (`ssh -W`), which used to stay behind, is stopped with it. When
  your key has a passphrase and no agent holds it, connect says that ssh will ask for it twice
  (gateway and node) and prints the `ssh-add` line that makes it ask once. Same in
  mace-gui-connect.sh; mace-gui-connect.ps1 has the messages and the waiting line, not the check.
- **The browser MACE opens no longer prints into its terminal.** On a KDE desktop, `mace gui
  --open` and `mace gui connect` showed "kf.iconthemes: Icon theme "elementary" not found."
  (KDE's opener, harmless) between their own lines. What the browser it starts prints now goes
  to `browser.log` in MACE GUI's cache folder (`~/.cache/mace/gui/`); `mace gui login-url
  --open` and the standalone scripts are quiet too.
- `mace cluster quota` reads a `quota -s -w` file system name that wraps its numbers to the
  next line.
- **Database: a group-1 MOLECULE, SLAB or POLYMER deck is recorded with its own dimensionality.**
  When the formula came from the deck (the output prints no geometry), such a material was
  recorded as CRYSTAL and a molecule's formula reduced (C2H4 as CH2). 3D decks are recorded as
  before.
- **A slab, polymer or molecule saved as extended XYZ opens again as itself, and repeated
  supercells along a non-periodic axis no longer overlap.** Save As / Export extXYZ and `mace
  supercell --format extxyz` wrote the drawing box (the slab's thickness) as the Lattice, so the
  reopened file's vacuum was the thickness and its repeats overlapped; the non-periodic cell
  vectors are now the vacuum vectors (a CRYSTAL output's 500 Å, else the atoms plus 15 Å), and an
  extended XYZ with `pbc="T T F"` (or `"F F F"` with a Lattice) opens with its drawing box and that
  vacuum. After a supercell along a non-periodic axis the vacuum vector there becomes the new
  block's period (a second 1x1x2 at the file's 500 Å stacked copies on copies), a file vector that
  does not clear the atoms is not used for the spacing, and a reversed or too short spacing is
  refused.
- **`mace plotting --band/--dos/--band-dos` refuses equal or inverted
  `--e-lower`/`--e-upper`** (exit 2), as the GUI does: equal limits drew a
  zero-height plot and inverted ones were swapped silently.
- **GUI: a band file whose DOS partner is a symlink out of the served
  folder** opened with an error naming the outside path; the partner is now
  not offered, and no plot reads it.
- **opt2d3 CHARGE map plane: a point that was not three numbers** (an
  answer meant for another question) ended in a traceback; it is refused
  with a message and no deck, and so is a potential type other than 1 or 2.
- **Calculation Setup and the workflow builder: a CHARGE+POTENTIAL menu row**
  (the charge or potential type, the non-periodic directions) sent its
  option's name ("POTC") where opt2d3 reads the menu number, so POT3 drew
  POTC, ECH3 drew ECHG, an explicit RANGE kept SCALE, and the potential type
  is now refused; the name is
  typed as its menu line's number.
- **A truncated BAND.DAT or DOSS.DAT was plotted as a wrong figure.** A
  partial copy (a full quota, an rsync in progress) drew lines back to
  E = 0, a missing spin-down block as a closed-shell run, or half of spin
  up as spin down. `mace plotting` (both backends) now exits 1 and the GUI
  shows the message instead, giving the points read and the points the
  header announces.
- **opt2d12 interactive stopped on "Use Fermi smearing? y"** when the
  parent had no smearing (a TypeError traceback); the width menu now
  offers the 0.01 Ha default.
- **`Plotting/ipDOS_V2.py` with the `custom:NEG:POS` x-scale drew nothing.**
  It stopped with "cannot access local variable 'xlimit'"; it now draws the
  given range.
- **The DOS total was labeled "105 -1".** MACE's DOSS decks write a print
  record (`105 -1`) before END; the projection reader took it as the total's
  label, so neither the GUI nor `mace plotting` drew a Total (no fill, no
  spin pair) and `--dos-colors total` drew an empty plot. The reader now
  follows the DOSS block (header, energy window, projections, print records);
  decks on disk work as they are.
- **`mace plotting --dos` ignored `--spin-up-color`/`--spin-down-color`.**
  The DOS total's spin pair now follows them (and `--spin-colors`).
- **`mace plotting --help`** said `--alpha` defaults to 0.3 and left out
  `--style`, the spin options and `--dos-colors`.
- **Band labels at a path break** were stacked ("H" over "P", cut off in
  Presentation); they are one "H|P" tick, as in the GUI.
- **Spin-polarized DOS by orbital: dashes meant two things.** With both
  spins drawn the dash is spin down only; orbitals (and the elements of
  orbital mode) are told apart by color shade. An element's largest
  projection (Cr d of CrO2) gets the strongest shade and a solid line, never
  the faintest or dotted one. GUI and CLI alike.
- **A gray band below a DOS whose data stop inside the window.** The shading
  of the energies outside the computed DOS window read as part of the total's
  fill; it is gone (the plot's note gives the computed window).
- **The VB/CB composition note had stray commas** ("Fe(d),", "Cr(d), , O(p)").

- **SOC decks no longer get charged-system records the SOC writer refuses.**
  `mace convert` added the records of `--net-charge`, `--ion-charges`,
  `--chemod` and `--spinlock` after the SOC deck was written, so a TWOCOMPON
  deck could carry CHARGED, DOPING or SPINLOCK (or CHEMOD with
  `"soc_basis"`), none of which the two-component chapter lists (p. 166).
  They are now checked as the SOC writer checks a deck's own records: a
  neutral CHEMOD is kept, anything else is refused with the reason, and
  Calculation Setup shows that refusal in its Spin-orbit coupling section.
  `mace opt2d12` refuses the charged-system options on a SOC deck (it
  stopped before with "invalid literal for int()" on the INPSOC records),
  and checks the records it carries from a parent the same way.
- **`mace plotting` labeled the zone center "G" where the GUI wrote Γ (B1).**
  MACE's default k-paths write `G` for 0 0 0; the shared k-path reader now
  names it Γ when the path has no `GAMMA` and that point is 0 0 0, so the
  CLI and the GUI agree (and a seekpath `G` that is not the center stays
  `G` in both).
- **The GUI and `mace plotting` disagreed on when a spin DOS is mirrored
  (B2).** The GUI collapsed only an exactly mirrored pair, the CLI always
  mirrored. One rule now (`presets.dos_spin_polarized`): a closed-shell run
  one-sided, a spin-polarized run mirrored, unless Spin DOS / `--spin-dos`
  says otherwise.
- **`mace plotting --cube` captions named the wrong sign colors (B6).**
  "Red (+): spin-up excess" over surfaces most views draw + blue. Spin and
  difference volumes are + blue and − red in every renderer (the GUI's 3D
  view and slices, the CLI's isosurfaces and slices) and the captions say
  the colors drawn; the iso browser's "+ only"/"− only" buttons follow the
  sign, not the color.
- **Settings › Viewport › Radii did nothing (B7).** The setting was not
  wired, and 3Dmol's radius table has no Sc–Co, Y–Mo or La–Lu, so Fe, Ti
  and La all drew at the same 0.42 Å as O. Atomic (VESTA's atomic radii),
  Covalent (Cordero), Ionic (Shannon, six-coordinate) and van der Waals now
  set the radius every view draws.
- **`mace plotting --band/--dos -o DIR` ignored DIR (B8).** The figures were
  written beside the data; they now go to DIR (see Upgrading).
- **The GUI's Gallery drew spin down solid** and its DOS projections in
  palette order; it now draws them as the plots do (dashed spin down, DOS
  colors).

- **The GUI's side panels no longer show an earlier document's data.** The
  bottom panel's Timeline kept the last optimization run's chart and tables
  under any document focused after it (a structure, a plot, a volume, the
  gallery). Every document-scoped panel now follows the document in focus
  (see Changed: the panel context).
- **GUI plots agree with each other and with `mace plotting`.** The
  Gallery's band panels use the band plot's spin colors (spin up in the
  accent, spin down in the first series; they were red and purple there)
  and its dotted Fermi line in the text color (was in the grid color), and the
  default line width is 1.5 px wherever a plot falls back to it (Settings ›
  Plots › Line width already gave 1.5). A structure view without a stored
  bond tolerance draws bonds at 1.15 × the covalent radii, the Settings
  default, not 1.2. See Upgrading for the `mace plotting` side.

- **The GUI's band/DOS plot draws the API's energies, as `mace plotting`
  does** (CLI/GUI parity audit of the plot math). With a POTC run beside the
  data the energies are on the vacuum scale with E_F at the vacuum shift;
  the page subtracted E_F again and drew E - E_F under an "E - E_vac" axis.
  It now draws them as they come, the dotted line at E_F, the window around
  it, and the readout and data export on the same scale. Without POTC
  nothing changes (E_F is 0).
- **The DOS axis of a band/DOS plot with a Fermi shift fits the states on
  screen**; it was fitted to the window without the shift.
- **Dragging the Fermi line of a DOS-only plot sets the Fermi shift**; the
  line moved but no shift was set.
- **`mace database --action export --format excel` failed on every
  database a build writes** ("Cannot convert {'cell_formula': ...} to
  Excel"): a material's metadata is a dict, which openpyxl refuses. The cell
  now holds its JSON text.
- **The HTML export shows a filter such as `band_gap < 9` as text**; its
  metadata was written unescaped, so the `<` started markup.
- **A CPHF cycle line whose polarizability runs into its label**
  ("ALPHA26707.7") is now counted in the CPHF/CPKS progress.
- **A properties run is recognized from its header** before its first block
  finishes (it used to show no progress until then).
- **Two workflow plans written in one folder before either was launched no
  longer share job scripts.** Each plan's first submission uses the
  templates kept with that plan, not the folder's `workflow_scripts/`, which
  hold the plan written last.
- **The planner's menu lacked `opt_sp_freq`.** It is now item 10, so the old
  menu numbers and the default stay valid.
- **`opt2d12` no longer writes a deck without a basis for one of its
  elements when it moves to an EXTERNAL basis family that lacks it.** A
  parent with an internal basis that has the element (STO-3G has Kr) moved to
  `full.basis.triplezeta` (no He, Ne, Ar, Kr or Xe) skipped the coverage
  check, and the deck was written with `99 0 / END` after the other records:
  exit 0 and "Successfully created", for a deck CRYSTAL rejects. Every route
  that runs `opt2d12` reached it (a config file, a workflow step, GUI Setup
  and Batch Setup, `--d12-file`). A basis read from a library path is now
  checked against that library, and the writers refuse a missing record:
  `Not writing <deck>: basis set 'full.basis.triplezeta' has no basis for Kr
  (Z=36)`. A deck that keeps the parent's own EXTERNAL records is unchanged.
- **`cif2d12` no longer writes a deck with no basis at all when the EXTERNAL
  basis directory does not exist** (an options file saved on another
  machine). The directory is refused up front (`the EXTERNAL basis set
  directory <path> does not exist on this machine`), and a missing record is
  an error everywhere a basis record is read (`read_basis_file` returned ""
  for it before).
- **Open-shell BOLTZTRA runs: σ and κ₀ are the alpha + beta totals.** For
  a spin-polarized run CRYSTAL writes SIGMA, SIGMAS and KAPPA as an alpha
  block and then a beta block (`# 1 [Alpha ...]` / `# 1 [Beta ...]`;
  CRYSTAL23 manual, BOLTZTRA), and SEEBECK once, as it is not spin dependent.
  The extractor keyed the rows on (T, μ) alone, so the beta block overwrote
  the alpha one: `transport_power_factor_max`, `transport_kappa0_at_zt_max`,
  `transport_kappa_electronic_at_zt_max` and the GUI's SIGMA and KAPPA plots
  had one spin channel (about half the total for a non-magnetic run), while
  ZTₑ came out right only because the ratio cancels. The two channels are
  now summed; the `transport` record says `"spin_channels": "alpha+beta"`.
  A SEEBECK file with per-spin blocks (not the documented layout) is combined
  as (σα Sα + σβ Sβ)/(σα + σβ).
- **SIGMAS.dat and TDF.dat plot.** SIGMAS.dat of a spin-polarized run (the
  default) gave no rows. Its header ("electrical conductivity * Seebeck
  coefficient") names the Seebeck coefficient, so it was read as a per-spin
  SEEBECK.dat with nothing to weight it by. It is now read by its name, and its
  alpha and beta blocks are summed. MACE also no longer drew TDF.dat wrongly:
  - a spin-polarized run's TDF had its beta block drawn after its alpha block
    on one line, back across the energy axis; the two are now summed point by
    point;
  - a slab's or polymer's TDF (4 or 2 columns) gave no rows;
  - a TDF.dat with a header and no rows, which CRYSTAL can write, now says so.

  The GUI found a run's other transport files only as `.dat`. MACE's own runs
  write `.DAT`, so the quantity buttons and ZT were missing there; any case is
  found now.
- **Transport values: κₑ below the files' precision is left out, and MACE's
  own runs reach the database.** κₑ = κ₀ − TσS² is computed from files that
  print 8 significant digits. Where TσS² ≈ κ₀ it is uncertain by up to
  2×10⁻⁷ κ₀, and the example diamond run's ZTₑ peak, 1.6×10⁹, came from a point
  where κₑ was 6×10⁻¹⁰ κ₀. A point with |κ₀ − TσS²| < 2×10⁻⁶ κ₀ (10 times that
  uncertainty) is now left out of ZTₑ, and of the GUI's and `mace plotting`'s
  κₑ and Lorenz number. It is counted in the `transport` record
  (`zt_points_kappa_e_below_precision`) and in the plot's notes. The total ZT
  keeps such a point only where κ_L is at least 100 times that uncertainty.
  The database extractor also looked for the run's SEEBECK, SIGMA and KAPPA
  files only as `.dat`, so TRANSPORT runs written by MACE (`.DAT`) stored no
  transport values on Linux; it now finds them.
  **Stored peaks can change when you extract again**:
  - `transport_zt_electronic_max_*` and `transport_zt_total_max_*` where a peak
    was at such a point (the example diamond run's ZTₑ goes from 1.6×10⁹ to
    2.4×10⁵);
  - every transport key of a MACE-written run, which is now stored for the
    first time.

  The corpus runs written as `.dat` have no such point and are unchanged.
- **No "Continue anyway?" for a basis set that lacks an element.** `cif2d12`
  and `opt2d12` asked it at a terminal, and Yes wrote a deck CRYSTAL always
  rejects. The deck is refused with a message naming the elements, at a
  terminal as in a batch, and GUI Setup shows that refusal.
- **The GUI reads a run's `.d12` beside its output only inside the served
  folder.** The convergence view read the deck's SCF thresholds through a
  symbolic link out of the folder; now such a link is ignored, as for the
  other files read beside an output (the new SCFOUT.LOG and Brillouin-zone
  siblings follow the same rule).
- **A GUI splitter drag the browser cancels no longer gets stuck.** When a
  drag was canceled (a touch turned into a scroll, a dialog took the
  pointer) or lost its pointer capture, the splitter stayed in its dragging
  state and went on resizing the panel as the pointer moved. A canceled drag
  now puts the panel back; a lost capture keeps the size reached.
- **GUI Setup no longer runs the CLI twice after typing in Chromium-based
  browsers.** Chromium fires a `change` on the field being typed in when the
  form is drawn again for the preview, which queued a second preview of the
  same value 600 ms later (two deck tasks, the first canceled). A value the
  typing already applied is no longer applied again.
- **The GUI's Database table lines up and fits at 1280 px in every
  browser.** The header did not leave room for the table's scrollbar, so
  with many rows its columns were 12-15 px wider than the rows below them,
  and the column minimums left no room for a classic scrollbar: in
  Chromium-based browsers (Chrome, Brave, Edge) the table scrolled sideways
  by 1 px at 1280 px. The header now keeps the same scrollbar gutter as the
  rows, and the SG and Updated columns start a little narrower.
- **A GUI submenu no longer vanishes as the pointer slides into it.** Moving
  along a row such as File › Export Structure into its submenu at a normal
  hand speed rebuilt the submenu under the pointer, and the old submenu's
  hover timer then closed every menu, so the entry was gone before the click.
  The open submenu is kept, and a closed menu's timer does nothing.
- **The GUI's "changed on disk" check runs in a page's first 2 seconds.** The
  check is held to one every 2 s, timed from the page load, and "never
  checked" was stored as time 0, so every check in the first 2 s after
  loading or reloading the page was dropped: a file changed in that window
  showed no banner until the next focus.
- **A GUI request refused before its body was read no longer garbles the
  next one.** A POST answered at once (no or a stale sign-in, a stale folder
  generation, a bad Host) left its body on the keep-alive connection, where
  it was read as the next request; such a reply now closes the connection.
- **A wait of `Infinity` no longer crashes a GUI task route.** JSON allows
  it, and it overflowed the timer into a 500; every task route caps its wait
  at 0 to 600 s.
- **The GUI's helper dialogs are named by their titles.** A screen reader
  announced them as just "dialog".
- **Batch Setup's default folder name uses today's local date.** It used
  the UTC date: tomorrow's in an evening in the Americas.
- **The empty right editor group closes after a failed move back.** When
  reopening a document moved back to the left failed, the emptied right
  group stayed open.
- **`opt2d12` labels an ECP atom with its element.** Each geometry line ends
  with a comment naming the element (`282 x y z Biso 1.000000 Pb`); for an
  EXTERNAL-basis parent, which keeps the conventional number 200+Z of an ECP
  atom, the label was looked up with that number and came out `X`. It is now
  the element of the number modulo 100. Deck change: in every `opt2d12` child
  (scalar or SOC) of a parent whose geometry carries atom numbers above 100,
  that trailing comment changes from `X` to the element symbol. Atom numbers
  and coordinates do not change; CRYSTAL reads only NAT and the coordinates
  on these lines, so the run is the same.
- **An `opt2d12` child keeps its parent deck's SMEAR.** The .d12 parser
  stored SMEAR as `use_smearing`, but the deck writer reads `smearing`, which
  only the .out parser set (from a "FERMI SMEARING" line) and which `opt2d12`
  took from the .out even when the parent deck had SMEAR. A parent whose .out
  lacks that line gave a child without SMEAR - for a SOC parent, a deck that
  can abort as fcc Au did at SHRINK 10 10. The parser now sets `smearing`
  too, and `opt2d12` prefers the deck's value. Deck change: such a child,
  SOC or not, now has the parent's `SMEAR` / width after its SHRINK records;
  a child whose parent .out has the "FERMI SMEARING" line had it already.
- **A stuttgart deck has its `99 0` record again.** 92 records of the
  bundled stuttgart library (1.1.5's `stuttgart.lib`: H-Zn, Ga-As, Tc and
  most ECP records) are stored without a final newline, so the next record,
  or the `99 0` that ends the basis input, was glued onto the record's last
  line (`0.4743762600 1.0000000000000099 0` in a GaAs deck, which then had
  no `99 0`). Every record a deck writer reads now ends with a newline.
  Deck change: stuttgart decks only, which CRYSTAL could not read before.
- **The job script no longer takes GUESSPSO, GUESSPNOSO or GUESSPAT for
  GUESSP.** `submitcrystal23.sh` (`mace/submission/`, reached through
  TEMPLATE_DIR) looked for a line starting with `GUESSP`, so a 2c deck's GUESSPSO (manual p. 173) or an atomic guess
  (GUESSPAT p. 115, GUESSPATNC p. 171) had a `.f9` staged as fort.20, and
  without one the log said GUESSP had been dropped while the record stayed.
  Job-script change: the one-component GUESSP staging now matches the
  GUESSP record only, and GUESSPSO / GUESSPNOSO get their own branch, which
  never takes the record out of the deck. GUESSP, GUESSPNOSO and 2NDVARIAT
  inside a TWOCOMPON block keep 1.1.5's branch, which runs first. The manual does not say which file those two read
  (pp. 170-175); fort.20 is where a density-matrix guess is read from
  (pp. 114-115), so `$JOB.f20` is staged there if present, else, for
  GUESSPSO only, the job's own non-empty `$JOB.f9` (a 2c matrix from an
  earlier run of the same deck). Measured on HPCC (Bi2): a GUESSPSO deck
  restarts from the 2c matrix staged as fort.20, and CRYSTAL stops on
  GUESSPSO with nothing in fort.20. With nothing to stage, the log says so
  per record: for GUESSPSO that CRYSTAL stops (measured), for GUESSPNOSO
  that it needs the 1c parent's matrix as `$JOB.f20` and that what CRYSTAL
  then does was not measured. opt2d12, the workflow engine and `mace
  preflight` word their refusals the same way. The recovery's refresh of
  pre-RESTART job scripts writes the new GUESSP line. Decks are unchanged.
  A GUESSPNOSO or GUESSPSO outside the TWOCOMPON block gets a warning that
  CRYSTAL stops on it there ("KEYWORD ... NOT ALLOWED", measured); only a
  bare GUESSP at the top level is read like GUESSPNOSO, which the warning
  for a top-level GUESSPNOSO used to claim of it as well.
- **Effective masses come from a fit of the band.** The band-curvature
  mass was a 3-point difference over BAND.DAT energies printed to 1e-5 Ha
  with a k step of about 0.004 bohr⁻¹, so it could only take values near
  1.76/n (diamond's CBM electron mass was 0.885). The window was also cut at
  the end of the k-path, took the first of degenerate bands, and ran from
  the alpha into the beta block. The mass is now a least-squares quadratic
  fit over ±0.05 bohr⁻¹ around the band edge, inside one segment of the
  path and one spin block (one-sided at a segment end); of degenerate bands
  the one that stays at the edge (the heavy hole) is used. Diamond's
  electron mass is now 1.61 and its hole mass 0.48 (was 0.30).
  `real_electron_mobility` and `real_hole_mobility` are computed from these
  masses and change with them.
- **An OPT stopped before OPT END no longer counts D3 and gCP twice.** From
  the second point on, the `TOTAL ENERGY(DFT)` line already includes them;
  without OPT END the extractor added them once more
  (`total_energy_corrected_au` of the 4LG HSESOL3C OPT stopped at point 15
  was -3644.77194 instead of -3644.67757). The last point's line is now the
  corrected total, as for a finished OPT.
- **Mulliken A.O. populations keep all their values.** CRYSTAL prints them 8
  per line and continues on indented lines, which were taken as the next
  atom and dropped (an O atom kept 8 of 15). `mulliken_alpha_plus_beta` and
  `mulliken_alpha_minus_beta` now hold every population.
- **Unit labels.** `band_gap_advanced_ha` is in Hartree (was labeled eV),
  the DOS at E_F from a DOSS.DAT (`dos_at_fermi_level`, `doss_dat_at_fermi`)
  in states/(Hartree·cell), `dos_total_at_fermi` in states/eV,
  `doss_dat_energy_min`/`_max` in Hartree, `band_dat_vbm_ev`/`_cbm_ev` in eV,
  `electronic_energy_kj_mol` in kJ/mol. Text and true/false keys
  (`band_gap_type`, `band_gap_is_direct`, `conductivity_type`,
  `conductivity_type_advanced`, `conductivity_estimate_advanced`,
  `effective_mass_calculation_method`) no longer get eV, S/m or m_e.
  Re-extracting now also updates the category of an existing row (the unit
  already was).
- **`magnetic_classification` follows the run's spin.** It was
  `spin_polarized` whenever both Mulliken spin tables were printed, so a
  closed-shell molecule run unrestricted (alpha - beta = 0) was
  `spin_polarized`. It is now `spin_polarized` for an unrestricted run with
  a net spin (SUMMED SPIN DENSITY, or the alpha and beta electrons of
  NUMERICALLY INTEGRATED DENSITY) or atomic spin populations, else
  `non_magnetic`. A FREQ restarted from a wavefunction prints no spin and
  keeps the earlier rule.
- **A run conducting in every SCF cycle stores a band gap of 0.** It stored
  none, so no `electronic_classification` or `conductivity_type` either,
  while an OPT ending conducting stored 0. This applies to SP, FREQ and
  DOSS outputs.
- **FREQ restart runs have a total energy.** A FREQ run restarted from a
  wavefunction prints no SCF energy, only the central point's: it is now
  stored as `total_energy_corrected_au` (it equals the corrected total, D3
  and gCP included, wherever both are printed). Every FREQ output of the
  test corpus has one now (65 of 96 had none).
- **`scf_cycles` and `scf_fmixing_percentage` are stored.** Their patterns
  matched no CRYSTAL23 output. The cycles are the last SCF's (`== SCF ENDED
  ... CYCLES n`, or the `( n)` of the last `TOTAL ENERGY(DFT)(AU)` line,
  the only record of an OPT's later points); the mixing comes from `FOCK/KS
  MATRIX MIXING SET TO n %`.
- **`calculation_type` for SP and CHARGE+POTENTIAL runs.** It was stored for
  OPT, FREQ, BAND, DOSS and TRANSPORT only: an SP is now `single_point`, an
  ECH3/POT3 run `CHARGE+POTENTIAL`.
- **Space group "C M C A".** CRYSTAL23 prints the pre-2002 symbol of Cmce
  (No. 64), which was not recognized: those outputs had no space group.
- **The BAND.DAT HOMO column follows the first band written.** A BAND run
  from band N > 1 read the gap, band edges and direct/indirect flag from the
  wrong columns. Runs from band 1 (all of the test corpus) are unchanged.
- **Input settings recognize the 3c methods and SPIN.** The functional of a
  HSESOL3C, HSE3C, PBEH3C, B973C, HF3C or PBESOL03C deck was not read, and
  SPIN was not recorded; `functional_info` now has the 3c method and
  `spin`, and the recorded keywords include SPIN, TWOCOMPON, SOC, SMEAR,
  GUESSP, SPINLOCK, ATOMSPIN, CHARGED, CHEMOD, SUPERCEL, INTENS, INTCPHF and
  INTRAMAN.
- **One `--register` run records every output.** A material first recorded
  from an output without a structure (a BAND run) kept "structure unknown"
  for the rest of the build, so outputs of another structure joined it and
  the next SPs in their folder were taken for the same calculation: their
  properties were saved untracked, and a second run recorded them as 4 new
  materials. They are recorded in the first run now.
- **Workflow specs and the GUI builder: numbered steps build.** A chain
  with SP2, OPT3 or another numbered repeat (the builder offers them) no
  longer stops with `KeyError: 'SP2_3'` in `mace workflow --spec` and
  `--write-plan`; OPT → SP → SP2 with SOC builds from a CIF or a d12 start.
- **ORBITALS after a SOC single point is refused before anything runs.**
  The spec check, `mace workflow --execute` and `mace submit
  --progress-plan` now refuse the chain also when SOC is set in a step's
  `overrides` (the form the GUI builder writes) or in a CIF start's
  conversion settings. The planner's SOC errors were dropped by the check.
- **A CIF workflow converts only the CIFs it was given.** A spec or GUI
  builder workflow that picked some of a folder's CIFs converted and
  submitted every CIF in the folder, while the preview counted the picked
  ones.
- **A spec step's `overrides` next to its `settings_file` are refused.**
  The check showed them, but the run used only the settings file. On a CIF
  start's first step they are still merged into the conversion settings.
- **`mace workflow --process` and `--resume` start the next step of a
  completed row without the workflow stamp.** The row was marked processed
  with nothing started, so the step stayed blocked. A row whose plan cannot
  be read is no longer marked processed.
- **`mace workflow --cancel --yes` fails when SLURM cannot be asked.** With
  live jobs in the database and no `squeue` answer it exits 1, reports
  `ok: false` with the jobs as `unverified`, and leaves the workflow as it
  was (it was marked canceled while its jobs ran on).
- **Jobs past the SLURM submit limit were lost.** A workflow's first step
  sent every deck to sbatch and its next steps and BAND/DOSS jobs never looked
  at your queue: past MaxSubmitJobs SLURM refused them, and MACE left the deck
  rows `pending` with no job (shown as queued, never retried, and counted as
  queued against the workflow's limit, which could stall it for good) or
  marked them failed ("SLURM submission failed") with no recovery. Every
  submission is now admitted against the queue budget, a refusal holds the
  job, and nothing is lost. See Upgrading.
- **Completed steps were progressed newest first.** One completion step
  processes every finished calculation; it went newest-created first, so the
  material that had waited longest waited longest. They now go oldest first.
- **SLURM's refusal text was swallowed** on the tracked `mace submit` path
  ("Submitted 0/2" and nothing else); it is printed again.
- **An exported workflow shows its real status.** A workflow whose results
  were exported and deleted (`export_and_delete`) showed as "planned / Not
  started"; status now reads `workflow_results/<id>/<id>_materials.db`.
- **`--json` output is pure JSON.** `mace workflow ... --json` and `mace
  recover --json` printed the banner first on stdout.
- **A bare `mace workflow --status` lists the folder's workflows.** It said
  "No recent calculations" for a running workflow, created a `materials.db`
  in the folder, and pointed to a `python mace.py queue --status` command
  that does not exist. The generated `WORKFLOW_MONITORING.md` now lists
  `--list`, `--status`, `--pause` and `--resume`.
- **Workflow TRANSPORT decks match opt2d3's byte for byte.** `TRANGE` is
  written `100.0 800.0 50.0` (was `100 800 50`).
- **`soc_fmixing` can be set on a workflow's SOC step** in a spec's or a
  plan's `overrides` and in the GUI builder's draft, checked as the CLI
  checks it.
- **Workflow settings copies are found after a folder moves**, and a d3
  step says so when its settings copy is missing (it fell back to the
  defaults silently).
- **GUI workflow builder.** A symlink in the folder that leads outside the
  served folder is skipped without naming its target (it broke the input
  list and let the defaults read a CIF outside the folder); the launch
  lock holds for as long as its launch runs; a capped Workflows list keeps
  the newest workflows.
- **`mace completion --organize` no longer moves another job's Molden
  files.** For job `Si` it also took `Si_orbitals_orb_*.molden`. The
  completion check, the database file records and the properties job
  script now accept only `<job>_orb.molden` and
  `<job>_orb_<n>_K<ijk>_(real|complex).molden`, and the job script moves
  them out of `$SCRATCH` instead of copying (no second set against the
  file quota).
- **`mace submit DIR` from another folder reads DIR's
  `mace-folder.toml`.** It read the working folder's, so the first job and
  its follow-ups (submitted from DIR by the completion callback) got
  different sizes. `MACE_FOLDER_SETTINGS` still wins.
- **`mace submit` and the queue manager refuse an ORBITALS deck that `mace
  preflight` fails** (ICAR and ILOC on one line, ILOC not 0, a
  two-component parent) instead of queuing a job that writes no Molden file.
- **A GUESSPSO restart in organized or workflow mode takes its `.f9`
  along**, so the job script has a matrix to stage.
- **`mace site set` in a read-only folder names `site.toml`**, not its
  temporary copy.
- **The GUI keeps running after Update Now and Restart.** A GUI started
  with `mace gui --slurm` or `mace gui connect --slurm` stopped about 5
  minutes after the restart, and one kept alive by reattached `mace gui
  connect` sessions stopped at once: the restart now keeps the attached
  connections. Before restarting, Update Now checks that the updated code
  loads every GUI module (it ran `mace gui --help`, which loads none); if
  it does not, the old server keeps running and the dialog shows the error.
  Two Update Now clicks at once start one update.
- **`mace status` and `mace monitor --status` leave out recovered jobs' old
  rows.** Each recovery left a RESUBMITTED row listed as an active job.
- **`mace recover`:** a read-only database or folder is reported instead
  of a traceback; a busy queue lock exits 1, so scripts can retry; and
  `--dry-run` reads the scratch folder the job really used, so it agrees
  with the real run on adding RESTART to a timed-out optimization.
- **Orbital pictures with f functions were wrong.** CRYSTAL writes a
  spherical f coefficient of -N/sqrt(40); MACE read it as N, so every f
  function had 1/40 of its norm and the wrong sign (bcc Fe at Gamma: max
  |C^H S C - 1| was 0.975, now 2e-4). The self-check now also requires each
  basis function to be normalized, and every orbital that is drawn is checked
  itself, not only the occupied ones plus two. An orbital cube cached by an
  older MACE, or for another set of MOs, is recomputed rather than reused,
  and two sets of more than six MOs no longer share a file name.
- **Orbital levels and Molden files.** `mace plotting --orbitals` lists a
  metal's levels relative to E_F, as the GUI does, with CRYSTAL's occupation
  instead of an electron count. A molecule's ORBITALS output no longer takes
  the parent SCF's placeholder "FERMI ENERGY -0.100E+01" as its Fermi level.
  A Molden `[5D]` flag alone now means 5D and 7F, and an MO coefficient index
  outside the basis is an error instead of being wrapped onto another
  function.
- **CLI cube and orbital PNGs.** Orbital lobes are + blue / - red, as in the
  GUI (they were reversed). A single slice is a flat 2D map with no empty
  3D-axis strip, keeps the cell's true shape and has the unit on its
  colorbar. The isosurface view draws one see-through surface (a +/- pair for
  signed data) at the GUI's starting level instead of four nested opaque
  ones, the whole box stays in the frame, and molecules are reported as
  molecules and drawn with bonds.
- **A two-origin space group in a CIF gave a wrong structure.** A CIF with
  only a Hermann-Mauguin symbol was expanded in origin choice 1 and written
  under `0 0 0`, which CRYSTAL reads as origin choice 2 (manual p.19): FeSe
  P4/nmm in origin 2 became 12 atoms in P1, anatase 24, and an origin-1 CIF
  was read in the wrong origin. `mace convert` now reads the origin of all 24
  two-origin groups from the CIF's operators, its setting tags, or else its
  atoms; origin choice 1 is written as `0 0 1`, and a CIF whose origin cannot
  be told is refused with the tag to add. The GUI viewer and `mace preopt`
  use the same rule.
- **opt2d12 dropped requested SPINLOCK, CHEMOD and fragment settings.**
  `--spinlock` given with a charge change now replaces the parent's SPINLOCK
  (diamond at +1 got SPINLOCK 0 with 11 electrons); a carried SPINLOCK that
  no longer fits the electron-count parity is refused with the value to give.
  `--spinlock`/`--spinlock-cycles` without a charge change are now written
  (checked against the electron count), and `--chemod`/`--fragment-bond-scale`
  without one are refused. All were ignored silently.
- **A SOC deck overwrote the scalar deck of the same run.** SOC decks are now
  named apart (`_soc` in opt2d12, `_SOC` in convert), in the CLI and the GUI,
  and both tools warn when they replace an existing deck.
- **Getting to a SOC deck took one refusal per blocker.** A deck that cannot
  be made SOC now gets one refusal listing every change with the keys to set
  (EXTERNAL basis library, an allowed two-component functional, SP).
  `"basis_set"` takes a bundled library by name, saved settings store a
  bundled library by name instead of an absolute path, and the SOC example in
  docs/cli.md works as written. With `soc_basis`, heavy all-electron atoms
  (Z >= 31) get the missing-splitting warning, and SOC notes name an element
  by its atomic number ("Cl (atomic number 17)") instead of "atom 17".
- **PPAN was described as "parallel diagonalization".** It is CRYSTAL's
  Mulliken population analysis; the opt2d12 and convert prompts say so.
- **opt2d3 wrote a CHARGE deck for a two-component molecule.** On HPCC, ECH3
  from a 0D SOC parent exited 0 with a 0-byte DENS_CUBE.DAT; opt2d3 now
  refuses it with that reason, and the BAND/DOSS molecule refusal comes
  before the two-component notes. A finished charge/potential run with an
  empty `_DENS`, `_POT` or `_SPIN.CUBE` is now reported as failed
  (`cube_empty`) by `mace check`, recovery, the queue manager and the GUI.
- **Edited band paths CRYSTAL cannot run.** The k-path editor (opt2d3,
  `band_path`, GUI) refuses a point with non-zero k_z on a slab or non-zero
  k_y/k_z on a polymer (manual p.309, note 3). A labels-only edited path is
  checked against CRYSTAL's label tables: a label CRYSTAL cannot read is
  written as coordinates, or refused by name (monoclinic Ag2S stopped with
  "K-POINTS NOT CODIFIED").
- **An ECHG deck without its map plane.** opt2d3 wrote `ECHG/0/END` with
  rc 0 when no plane was given; MAPNET is mandatory (manual p.324). The plane
  is now always asked at a terminal, and a config without `map_points` is
  refused with the missing keys named.
- **A workflow step that changes the functional keeps the parent's D3.** A
  step's `new_functional` dropped the parent's D3 in the CLI while the GUI
  builder kept it. A follow-up keeps what the step does not change, so PBE0
  on a B3LYP-D3 parent is now PBE0-D3 in both (when the new functional has
  CRYSTAL23 D3 parameters). Add `"use_dispersion": false` to the step to drop
  the D3.
- **`mace analyze --extract-properties DIR` left the database empty.** As
  documented, it stored properties with no materials or calculations rows,
  so `mace database` showed 0 materials and every export printed a bare
  "Export failed.". A folder is now registered first; `--no-register` keeps
  the untracked extraction and says what it means. An empty export says why
  and exits 1.
- **The LaTeX export did not compile:** every `_` became
  `\textbackslash{}_` (and `&`, `%`, `#`, `$`, braces likewise). Escaping is
  one pass now.
- **Excel export needs openpyxl,** which no requirements file listed. It is
  in `requirements-optional.txt` and the docs, and the missing-package
  message gives the install line.
- **`dos_total_at_fermi` held the alpha channel only** of a spin-polarized
  DOSS (about 2/3 of Fe's DOS at E_F); it and `doss_dat_at_fermi` now hold
  both spins, and `dos_at_fermi_alpha`/`_beta` keep the channels.
- **Effective masses for metals.** Metals and semimetals no longer store
  band-edge effective masses or the Drude mobilities made from them (Fe
  stored a hole mass of 7.18), and the fit uses the spin block that holds
  the band edge.
- **Smaller extractor and database fixes.** `spin_polarized` was False for
  unrestricted runs that end conducting. Closed-shell Mulliken A.O.
  populations were cut at 8 per atom and taken from the first PPAN print
  instead of the last. Validation rejected the `metallic`/`non_metallic`
  conductivity types the extractor writes, and `fermi_energy`'s default unit
  was eV although the stored value is Hartree. A BAND.DAT was read three
  times per BAND output; it is read once.
- **`mace plotting --dos` and the GUI drew half the DOS of an unrestricted
  run whose spins agree,** labeled "Total" (every MACE run is unrestricted by
  the SPIN default). The one-sided curve is now alpha + beta, in the GUI,
  plotly and matplotlib alike; Mirrored draws one spin on each side. A
  restricted (NSPIN 1) file is drawn as written.
- **The Fermi shift on the energy axis.** With a Fermi shift the plotly and
  GUI band figures title the axis E - (E_F + s) or E - (E_vac + s) and name
  the dotted line E_F + s, as the matplotlib figures do; on the vacuum scale
  the line read "E_F" while sitting s above the Fermi level.
- **`mace plotting` exited 0 after a failed figure.** It now lists the
  figures it could not draw (a file error, a band + DOS file with no partner,
  `--energy-reference vacuum` without POTC files) and exits 1.
- **`mace plotting` band figures dropped bands in a wide window.** Large
  cells lost bands to the GUI's 400-band and +/-25 eV cut; the CLI keeps every
  band that enters the requested window. The GUI keeps its cap but ranks
  bands by how near they come to E_F.
- **A fresh install could not export plotly figures.** `plotly>=5` resolved
  to plotly 7, which needs kaleido 1 (and Chrome), so MACE fell back to
  matplotlib with the note "(RuntimeError: )". requirements.txt now pins
  plotly below 6.2 beside kaleido 0.2.1, and the note gives the cause and the
  install line.
- **Plotly band and DOS lines looked faceted at 300 dpi** (plotly simplified
  them at screen size before kaleido scaled up). Line simplification is off
  for band and DOS traces, in the GUI and CLI alike.
- **Plotly PNGs had no resolution metadata,** so LaTeX and Word placed them
  25-33 in wide; they now carry their dpi. The plotting help and menu no
  longer call every PNG 600 dpi (only the matplotlib backend's are).
- **`mace opt2d12 --non-interactive --calc-type` could wait forever** on "Use
  these exact settings for the new calculation?" when its stdin was a pipe
  that nobody closed (a script or GUI that starts it and never writes), and
  it asked the question at a terminal. It now never waits: answers already
  on stdin (the workflow engine's) are read as before, and with none it keeps
  the parent's settings, as with nothing on stdin. So do `--directory` runs.
  `mace convert --batch` and `mace opt2d3 --config-file` were checked and ask
  nothing.
- **A refused opt2d12 rerun deleted the older deck of the same name.** Some
  refusals come after the deck is written (the charge-record checks, such as
  `--chemod` without a charge change), and the new deck had already replaced
  the old one. The older deck is now put back on any refusal.
- **An HF-3c child of a spin-polarized parent was closed shell.** HF3C and
  HFSOL3C dropped the parent's spin, while the DFT 3c methods keep SPIN, and a
  parent's SPINLOCK was still written into the closed-shell deck, which
  CRYSTAL stops on. Following the parent, the deck is now unrestricted
  (`UHF`, manual p. 131) before the HF-3c block, in the CLI and the
  Calculation Setup preview alike. A closed-shell parent's child stays RHF.
- **Porosity: a dense crystal's largest free sphere is 0, not negative.** MgO
  with the He probe gave Df = -0.457 A (and NaCl, LiF and diamond similar
  values) in `mace analyze porosity`, its batch summary and the GUI: every
  path of the Voronoi network runs through overlapping atom spheres there, and
  that negative clearance was reported as a diameter. With no free path, Df,
  Dif and Df along a/b/c are now 0, as the grid method already gave.
- **`mace-gui-connect.ps1` runs under pwsh on Linux and macOS.** It read its
  profile from `%APPDATA%` and `~/.ssh/config` from `%USERPROFILE%`, which
  are not set there, and stopped with "Cannot bind argument to parameter
  'Path' because it is null" (always for the profile; for the email-like
  gateway check, with such a gateway). It now reads the profile where `mace
  gui connect` keeps it (`$XDG_CONFIG_HOME` or `~/.config/mace/connect.toml`)
  and `~/.ssh/config` from `$HOME`. Windows is unchanged.
- **`mace update --remote` through a jump host waits for its passphrase or
  2FA.** Like `mace gui connect` before its fix, it gave the gateway a 20 s
  ConnectTimeout, which through `-J` (or a ProxyJump in your ssh config) also
  covers the login to the jump host, so a prompt answered after 20 s failed.
  It now uses `mace gui connect`'s rule: 120 s when a jump host may prompt
  (no `BatchMode yes` for it), and a first jump host that does not answer
  still fails in seconds ("cannot reach host ... (timeout)"). The standalone
  scripts' `--update-remote` / `-UpdateRemote` do the same.
- **"an ELASTIC step", not "a ELASTIC step".** Messages that name a
  calculation type (the workflow spec's refusals, opt2d12's module and SCF
  MAXCYCLE notes, the Workflow Builder, `mace run`, batch duplicates) now put
  "an" before one read with a vowel sound: an ELASTIC, an EOS, an OPT, an SP;
  a QHA, a CPHF, a FREQ.
- **opt2d12 refuses `--calc-type EOS` with another module's settings.** With
  `elastic_settings` `"mode": "ELASTCON"` (from `--elastic-settings` or a
  `--config-file`), `--calc-type EOS` wrote an EOS deck and dropped the
  ELASTCON block without a word (QHA and CPHF the same). The workflow spec
  and the GUI already refused this; opt2d12 now does too, and names the
  `--calc-type` that matches the block.
- **A recovered EXTERNAL deck keeps its geometry.** The SCF and SHRINK fixes
  of `mace recover` (and of the queue manager's automatic recovery) write a
  new deck, `<name>_recovery_<time>.d12`, and its job script stages
  `<that name>.ext` as fort.34; nothing put one there, so the recovered job
  of a deck that reads its geometry from fort.34 (EXTERNAL, DLVINPUT) stopped
  with no geometry. The file the failed job staged (its `.ext`, or what its
  own job script copied) now goes along as the new deck's `.ext`, and
  `mace recover --dry-run` lists that copy.
- **The k axis of a phonon fort.25 is the path's true distance.** A
  FREQCALC BANDS run writes each BAND block's DK as the segment's length,
  not the step between two points that a PROPERTIES run writes there (on
  diamond, 0.937968, 0.468984, 0.663243 and 0.812304 bohr⁻¹ are Γ-X, X-W,
  W-L and L-Γ). MACE stepped by the whole DK, as CRYSTAL's own
  PHONBANDS.DAT does, so the phonon band plot (GUI and `mace plotting`)
  ran to 141.2 instead of 2.882 bohr⁻¹. Each line holds NSUB points, and
  every block after the first drops its start, so a point now lies at
  DK/(NSUB − 1) steps, the first point of a later block one step in. The
  Γ-L acoustic velocities of `phonon_sound_velocities` used DK/48 for a
  step of DK/49 and were 2% low (diamond's LA [111]: 18.45 → 18.83 km/s).
  Electronic fort.25 files are unchanged: all 76 BAND files of the test
  corpus convert byte for byte as before.
- **A molecule's or polymer's `cell_dipole` is CRYSTAL's printed dipole.**
  A density cube coarser than about 0.15 bohr gave wrong dipoles (EC 5.90
  for 5.34 D, LiFSI-1DEC 4.97 for 7.38 D and 4.13 for 8.42 D). The parent
  SCF's DIPOLE MOMENT is now stored when its `.out` is beside the run (or in
  a folder beside it); otherwise the cube's dipole is kept only on a grid of
  at most 0.16 bohr with a nuclear-cusp correction of at most 0.1 e, and
  skipped with the reason otherwise. The details name the source. Slabs
  keep their dipole from the vacuum potential step.
- **`debye_temperature_sound_k` of a SCELPHONO run used two different
  cells.** It divided the supercell's atoms by the primitive cell's volume,
  which doubled the temperature of a 2×2×2 supercell (diamond: 6300 → 3150
  K). It now takes the atom count and volume of the cell the run computed.
- **The k step of a BAND.DAT is exact.** Masses and Fermi velocities took the
  median of the k column's differences, which its 5 significant figures
  quantize. The step now comes from each segment's end points: graphene's
  v_F goes from 1.006 to 1.016 × 10⁶ m/s, and band effective masses (and
  the `mace tau` relaxation times and mobilities that use them) move with
  the step (0.2% for a typical segment of the test corpus, up to 3.7% on
  short ones) and now match the fort.25 of the same run.
- **A band edge on a flat band is named at the high-symmetry point it ties
  with.** When a band is flat to the file's precision, the VBM, CBM or direct
  gap took the first tied k point (SOD's CBM: "0.99 of H–Γ"); a path vertex
  within 0.05 mHa of the edge is now preferred (Γ). The energies are
  unchanged.
- **A functional change on a UHF parent keeps spin polarization.** With no
  SPIN in the step, a B3LYP deck from a UHF parent came out closed shell,
  titled "SPIN off", and an odd-electron UHF parent was refused; it now
  keeps SPIN (`scf_modifications` `"SPIN": false` still turns it off).
- **A SPINLOCK on a closed-shell step is refused.** opt2d12 dropped it from
  the deck while its log said it was set; opt2d12 and the workflow spec now
  stop and ask for `"SPIN": true` with it.
- **Log DOS is not filled across the band gap.** The filled total drew a
  wedge over the gap on a log DOS axis (`mace plotting --log-dos` and the
  GUI's Log Y / Log DOS); the log total is now drawn unfilled.
- **`mace completion` moves a FREQ run's copied-back files.**
  `<job>_IRSPEC.DAT`, `<job>_RAMSPEC.DAT`, `<job>.PHONBANDS.DAT` and
  `<job>.PHONDOS.DAT` now go with their run, like its `.f25`.
- **The CLI planner checks SCF answers when they are given.** FMIXING 150 or
  TOLDEE 0 is asked again instead of stopping the step's deck later.
- **ELASTIC, EOS, QHA and CPHF steps can use the GUESSP restart.** Their
  module block was read as part of the structure, and the restart was
  refused as "the symmetry or the atom list differs".
- **GUI: Open in an Analyze Structures batch summary opens the structure.**
  It raised an error and did nothing.
- **GUI: a workflow's ELASTIC, EOS, QHA or CPHF step writes PRINT by
  default**, as `mace opt2d12`'s questions, the workflow planner and
  Calculation Setup do (PIEZOCP, QHA and CPHF have no PRINT). Untick it to
  leave it out.
- **GUI: a TAU step's emptied Fallback τ or Strains field is the default
  again.** It was sent as 0 fs or no strains, and the step was refused.
- **GUI: polyhedra follow every edit.** Moving an atom in the middle of the
  list or replacing an element kept the old polyhedra, and without boundary
  atoms a center at a fraction between 0.9999 and 1 lost its polyhedron.
- **GUI: the Analysis tab clears a picked channel's highlight** when the
  row, the scope or the document changes, and deleting a batch result
  removes its 3D surfaces even when its structure is not in front.
- **GUI: the pore surfaces no longer slow the 3D view.** 3Dmol drew each
  translucent pore mesh twice per frame (a depth pre-pass that adds nothing
  to a surface drawn without writing depth) and rebuilt every overlay mesh
  on each redraw (a hover, a click, a zoom step). The pores skip that
  pre-pass, and they, isosurfaces and polyhedra keep their mesh until it
  changes: a 344 000-triangle pore surface rotates at about 14 frames/s
  instead of 7 (headless Firefox, software WebGL).
- **GUI: a QHA run's mode Grüneisen tile is the value materials.db stores**
  (`qha_gamma_mode_300k`, the row nearest 300 K), not the highest
  temperature's.
- **GUI: the Rotate tool's Picked atom is the document's own.** In another
  document it took the first document's atom number.
- **GUI: the mechanics plots' ELATE and piezoelectric colors and the window's
  title bar before the page loads follow the theme** (light and dark); the
  Analyze Structures fields are named by their labels for screen readers.
- **GUI: Extract registers the one run, not its whole folder tree.** It ran
  `--register` on the output's folder, recursively, holding the database
  while it scanned. The new `mace analyze --extract-properties --output-file
  RUN --register --register-output-only` records that output only; the
  CLI's `--register` alone is unchanged.
- **GUI: the Properties tab finds the right run.** A job log named like an
  output (`slurm-123.out`, `X-123.out`) is no longer taken for a CRYSTAL
  run; a run the database records relative to its own folder (the
  examples' `materials.db`) is found, by `mace analyze --extract-properties`
  too; an output outside the served folder is never used, and no answer
  names an absolute path. A malformed BAND.DAT header and a file that is not
  a database answer with a message instead of a server error.
- **GUI: Save to Database in the Relaxation Time dialog reports a locked or
  read-only database** and keeps the fit (it was a server error).
- **`mace gui --open` with a snap browser** (`/snap/bin/chromium`) keeps its
  app profile in `~/snap/<name>/common` (a snap may not write `~/.cache`),
  and opens a tab when the app window fails to start.
- **`mace gui connect` and `mace-gui-connect.ps1` quote the key in their
  ssh-add hints** for the shell shown, so a key under a user folder with a
  space (Windows) works as printed.
- **`mace mlip setup` works for a module Python on a cluster** (MSU HPCC). It
  now says to upgrade pip first (the module's pip 22.3 discarded current
  wheels and the torch install failed), to run pip with PYTHONPATH unset (the
  module's PYTHONPATH made pip skip packages that MACE, which runs the
  environment without PYTHONPATH, then lacked) and that the environment needs
  its Python module loaded; it gives the size (about 1.5 GB, 46,000 files).
- **A recorded ML environment that does not start is not shown as ready.** A
  probe made on a dev node was reused on the gateway, where the environment's
  python cannot find `libpython3.11.so` (the cache now keys on
  `LD_LIBRARY_PATH`), and a failed probe's hint said to set up an environment;
  it now names the recorded interpreter and, for a missing shared library,
  says to load its module.
- **An ML environment made from a module Python starts wherever MACE runs.**
  Its python finds `libpython3.x.so` only through the `LD_LIBRARY_PATH` its
  module sets, so an environment made on a dev node did not start from a
  shell without that module (the gateway, a GUI server started elsewhere),
  and an OrbMol-v2/ORB-v3 environment built from the Python 3.12 module did
  not start under MACE on the 3.11 module ("error while loading shared
  libraries: libpython3.12.so.1.0"). `mace mlip install`, `mace mlip setup
  --python` and the GUI's Use an Existing Python… now find the folders of
  the libraries the interpreter and its standard library's extension modules
  need (libpython beside the interpreter's real path or its venv's `home`;
  the toolchain's, such as the 3.11 module's OpenSSL 1.1 `libssl`, on the
  module's `LD_LIBRARY_PATH`) and record them with the interpreter in
  `mlip.json` (`library_path`); the probe, the ML
  worker, the gated-weights download and pip in a repair put it in front of
  that child's `LD_LIBRARY_PATH` only. This holds for the default environment
  and every `venv-<name>`; an environment recorded before records its
  libpython folder at the first probe that needs it, a library MACE cannot
  find is named with the hint to record the environment once where its
  module is loaded, and `mace mlip install --python` takes a module's
  interpreter whose module is not loaded.
- **A molecule from a plain XYZ runs with MACE-MP, MACE-MPA-0 and the other
  ML potentials.** `mace calc sp water.xyz` with MACE-MPA-0 failed with
  "bigforce: 1625 eV/Å" while the same molecule in a 15 Å box ran: a file with
  no cell reached the model with pbc on and an all-zero cell, because the
  vacuum box built for slabs, polymers and molecules kept a missing cell
  vector at zero length, and mace-torch takes a zero cell for a 1 Å cube, so
  the molecule met its own images. A molecule (no pbc) now reaches MACE-MP,
  MACE-OFF, ORB-v3, OrbMol-v2 and UMA as a molecule, with pbc off (a plain
  XYZ's zero cell, a MOLECULE run's drawing box unused), in `mace calc`,
  `mace preopt` and the GUI's Calculators and Clean.
  CHGNet and MatterSim, which always build a 3D crystal, get a copy in a box
  with 20 Å of vacuum around the atoms, now also for a file with no cell (a
  missing cell vector takes the direction normal to the others), as every ML
  model, xtb and DFTB+ get for a slab or polymer along its open axes.
- **GUI: the Calculation menu groups the calculation types, and grays what
  the file in front cannot have.** Mechanical Properties Deck and Phonopy
  Displacements were two one-off entries, and the first never said it needs a
  finished run. The menu now has **Regular Calculations** (opt2d12's menu: 1
  SP, 2 OPT, 3 FREQ, 4 ELASTIC, 5 EOS, 6 QHA, 7 CPHF and 8 Finite-displacement
  phonons with phonopy, opt2d12's choice 8 as in the CLI) and **Properties
  Calculations** (opt2d3's menu: 1 BAND ... 7 ORBITALS), each a submenu that
  opens on hover, click or ArrowRight (and to the left at the window's right
  edge); an entry opens Setup at that type. Calculation Setup shows the same
  two groups and numbers (the properties were unnumbered while SP to CPHF
  carried their CLI numbers), and lists every type for every file instead of
  hiding some. In both, a type that needs a finished OPT or SP output (the
  modules, phonopy and every opt2d3 property, as the workflow's step
  prerequisites say) is grayed on a CIF, a deck, a FREQ run or an optimization
  without `OPT END - CONVERGED`, with the reason as its tooltip, and cannot be
  picked. One table holds the groups, numbers and requirements
  (`SETUP_CALC_GROUPS` beside the workflow's `CALC_TYPES`).
- **opt2d12's ELASTIC, EOS, QHA and CPHF decks refuse a parent that is not a
  finished OPT or SP run,** as its phonopy set (choice 8) does and with its
  reasons (abnormal termination, last SCF not converged, optimization not
  converged, a FREQCALC run), before anything is asked: they were written from
  any output, and Setup's ELASTIC, EOS, QHA and CPHF the same. An ELASTIC, EOS
  or QHA run's own output and a RESTART still serve as the parent; a workflow
  step's deck is not checked again.
- **GUI: Run Analysis › Cell highlights the choice you make.** Switching
  between Absolute and % from first redrew the plot but left Absolute
  highlighted (the segment kept its first `aria-checked`); the selected
  button is now the highlighted one, and a tab or document switch shows the
  remembered choice.
- **A SLAB, POLYMER or MOLECULE deck in a group other than 1 is refused in
  words every reader can follow, and `mace preopt` reads a CRYSTAL .out.**
  `mace preopt graphene_opt.d12` (layer group 80) said "MACE GUI reads 3D
  (CRYSTAL) decks ..." and told you to open the .out, which `mace preopt`
  did not read. The GUI, `mace preopt` and `mace calc` now say which group
  the deck is in, that MACE expands these decks only in group 1, and which
  file to use: the .out beside it, or `xz -dk` for a compressed one.
  `mace preopt` takes a CRYSTAL .out (its last geometry, read as the GUI
  and `mace calc` read it), keeping a slab's, polymer's or molecule's pbc.

## [1.1.5] - 2026-10-15

A preview of this release was tagged `v1.1.5-preview` on 2026-10-08. The
final 1.1.5 is that preview plus the fixes listed first, under "Since the
preview".

### Since the preview

#### Upgrading from the preview

- **Upgrade in place while jobs are running.** The queue lock is now
  `.queue_locks/queue_state.lock`, one lock for every callback mode. Jobs
  still pinned to an older separate install take the old per-mode locks,
  which do not exclude the new one, until they finish; upgrading the
  install they use (in place) avoids that. Old `queue_manager_<mode>.lock`
  files are ignored and safe to delete.
- **Completion callbacks wait for `mace manager` sweeps.** A job's
  completion callback now takes the same queue lock as `mace manager`
  (every mode, interactive sweeps included) and gives up after 60 s: it
  then records only its own job's result and leaves the follow-up steps to
  the next sweep or callback (it says so). A long interactive `mace
  manager` session can therefore delay follow-ups until the next sweep;
  job array tasks keep retrying for up to 15 minutes.
- **`mace completion --remove-zombie-jobs` is stricter.** Only a
  calculation's own SLURM logs (`<name>-<id>.o`, `<name>_<id>.o`,
  `<name>.o<id>`, `<name>-<A>_<T>.o`) are read, and a job is canceled only
  when SLURM confirms its name and folder; anything else is listed as not
  canceled. Cancel those by hand if they really are stuck.
- **The max-jobs limit counts all your queued jobs.** `--max-jobs` and
  `--reserve` now apply to every running and pending job you have in the
  queue (each array task counted), including jobs MACE did not submit; an
  old `crystal_job_status.json` in your home or temp folder no longer
  matters.
- **Calculations stuck "submitted" by long-ended jobs.** The next sweep
  records them failed with the job's real end state. Those whose job ended
  more than 3 days ago (`MACE_RECOVER_MAX_AGE_DAYS`) are not resubmitted
  automatically; MACE prints one line for each, and `mace recover` prepares
  their retry (their error is classified as for any failed job; a job
  SLURM ended OUT_OF_MEMORY or TIMEOUT before writing its `.out` counts as
  a memory or walltime error).
- **Job scripts an older MACE wrote are written again.** A `<name>.sh`
  that MACE 1.0.0 to the 1.1.5 preview wrote with its default resources
  and nobody changed is now recognized: `mace submit` (with or without
  `--track`, `--walltime`, `-i`, `--progress`, `--array`) says "<name>.sh
  was written by an older MACE; regenerating it with 1.1.5's fixes" and
  writes it again, instead of reusing it without the 1.1.5 job-script
  fixes (or, with those options, stopping as if it had been edited). For a
  properties script that means 8 cores, not 28 (see below). A script
  edited by hand, or written with other resources (`-i`, a site setting),
  is still yours: it is reused as written, or stops a submission with
  resource options until you add `--overwrite-sh`.
- **A workflow step's job script keeps the plan's cores and memory.**
  `mace submit --walltime` (or node exclusion, or `--track` without
  options) on a step folder used to write its `<name>.sh` again from the
  plain template, dropping the cores and memory the plan had set. Now
  only the walltime (or exclusion) is set in that script; use `-i` or
  `--overwrite-sh` to size it again.
- **Queue lock in a folder shared by several users.** The lock file
  `.queue_locks/queue_state.lock` was created readable only (0644) for
  everyone but its creator, whose sweeps then failed to take it. It is now
  created 0666 less your umask (group-writable under the usual shared-folder
  umask 002). A sweep that cannot write an existing one prints one line and
  uses the owner-token lock instead; since that does not exclude a sweep
  holding the file, have its owner run `chmod g+w` on it.
- **Properties jobs ask for 8 cores, not 28.** BAND, DOSS, TRANSPORT and
  CHARGE+POTENTIAL scripts now carry `--ntasks=8` (memory unchanged:
  `--mem` is a total). To keep 28, set `ntasks = 28` under
  `[resources.properties]` in `~/.config/mace/site.toml`; a `[resources]`
  ntasks, `MACE_SLURM_NTASKS`, a typed answer and the sizes stored in an
  existing workflow plan still win. New planner and quick-start BAND/DOSS
  steps ask for `--mem=80G` (was 48G), the same as `mace submit`.
- **Edited or older job scripts.** With `-i`, `--walltime` or an
  `--exclude-*` option, `mace submit` rewrites a script MACE wrote; one
  edited by hand or written before 1.1.5 now stops the submission. Add
  `--overwrite-sh` to replace it. `--track` keeps an edited `.sh` and
  honors `-i`.
- **`mace submit` exits 1 when any job was not submitted** (also with
  `--nosubmit` when a script cannot be written). Check wrappers that test
  its exit status.
- **Some decks are refused.** Deck names with spaces or shell characters
  are refused, and so is a `.d3` whose `.f9` is missing or empty.
- **Generated scripts quote their paths,** so they differ byte for byte from
  older ones; jobs already queued keep their old scripts.
- **Copy-back is narrower.** fort.9 and properties outputs are copied back
  only when this run wrote them.
- **`-i` walltimes are capped** at the partition's MaxTime.
- **Lattice vectors of 40 Å or more get k = 1.** Regenerate decks for
  molecules or clusters in a box.
- **opt2d3 changes.** It refuses BAND, DOSS and TRANSPORT for a molecule
  (workflow plans with such a step stop there), picks collision-safe
  names, uses the output's own `.f9` first, and the static oC k-path
  changed.
- **Re-extract your database.** Several stored values changed (see Fixed:
  slab areas, TRANSPORT ZT and κ, final-geometry keys, summary counts, and
  others). Run `mace analyze --extract-properties <folder> --db-path <db>`
  without `--skip-unchanged` (or untick "Only new and changed files" in the
  GUI). A full run replaces stale rows of tracked calculations; rows filed
  under old untracked ids and rows of failed runs stay.
- **Workflows.** Workflow ids gain a 4-hex suffix
  (`workflow_20250618_160317_3fa9`; check scripts that parse ids),
  `auto_progression: false` is obeyed, d12 steps use the plan's
  `expert_config_file` when a plan carries one (the planner writes it only
  for D3 steps), isolated workflows copy their templates into
  `.mace_context_<id>/workflow_scripts/`, and a plan's archive or
  export-and-delete action runs when its last step finishes.
- **Error type names changed:** `convergence_error`, `timeout_error`,
  `disk_space_error`, `geometry_error` (old names are mapped).
  Out-of-memory and Fermi-level errors are now recoverable.
- **MSU-only flags are hidden off MSU HPCC.**
- **GUI Setup and Batch Setup stop on an unrecognized CLI question**
  instead of sending Enter (a chosen VBH functional is now really
  applied). Batch Setup prefixes same-named parents (`A_`, `B_`).
- **`mace/workflow/submitcrystal23.sh` and `mace/workflow/submit_prop.sh`
  are gone.** They were symbolic links to the generators in
  `mace/submission/`, which every MACE reader now uses directly. A script
  or alias of your own that names the `mace/workflow/` path must name
  `mace/submission/submitcrystal23.sh` (or `submit_prop.sh`) instead; the
  generators on your PATH are unchanged, and edits you made through the
  links were made to the `mace/submission/` files already.
- **No `-A mendoza_q` where SLURM accounting cannot be read, off MSU
  HPCC.** On a cluster other than MSU HPCC whose SLURM accounting MACE
  cannot read (no `sacctmgr`, or one that lists nothing for you), new job
  scripts now carry no `#SBATCH -A` line, so SLURM charges your default
  account. If such a cluster accepted the built-in `mendoza_q` and you want
  to keep writing it, set `MACE_SLURM_ACCOUNT=mendoza_q` or `[slurm]
  account` in site.toml. Job scripts already written (`<job>.sh` beside a
  deck, reused unless you regenerate them) and workflows planned before the
  upgrade (the account stored in `workflow_configs/*.json`, the copies in
  `workflow_scripts/`) keep the line they have; regenerate the scripts or
  plan the workflow again to drop it. MSU HPCC and hosts without SLURM are
  unchanged.
- **The scripts' dry runs print comment lines.** `mace-gui-connect.sh
  --dry-run` and `mace-gui-connect.ps1 -DryRun` now start with a `# hop ...`
  line, and the `.ps1` adds `ssh --% ...` (the same command, to paste into
  PowerShell) after a `#` line. A script that reads their output one
  argument per line should skip lines starting with `# `.

#### Added

- **Docs: how to set the default cores per job.** `docs/cli.md` ("Change the
  default cores per job") shows that `ntasks` under `[resources]` in the site
  config (or `MACE_SLURM_NTASKS`) sets the job size everywhere MACE offers or
  writes one: the planner, `mace submit`, job arrays, `--progress` plans and
  the GUI.
- **Docs: SSH key setup for `mace gui connect`.** `docs/ssh-setup.md` walks
  through a key with a passphrase, loading it into an agent (Linux, the macOS
  Keychain, the Windows OpenSSH Authentication Agent service, MobaXterm's
  MobAgent, VS Code), an `~/.ssh/config` for the gateway and the dev nodes
  (with connection sharing for 2FA on Linux and macOS), how each maps to
  `--gateway`, `--hop` and `--ssh-option`, and a troubleshooting table.
  Linked from docs/gui.md and the README.

#### Changed

- **Built-in cores for properties jobs: 8 (was 28).** On MSU HPCC, real
  BAND and DOSS jobs on 28 cores kept 0.4-0.9 cores busy (1-3%), and a
  work-based sizing of 160+ measured properties runs (BAND, DOSS,
  CHARGE+POTENTIAL) asked for 8 or fewer for most of them (12-19 only for
  the largest slabs). Pproperties does spread k-points over its ranks, so
  the default is not 1. The number now lives in one place
  (`PROPERTIES_NTASKS` in `mace/workflow/common/constants.py`): the
  `submit_prop.sh` template, `mace site` and `mace site --init`, the
  planner's offer, `mace submit`, quick start and workflow plans all take
  it from there. The total memory stays `--mem=80G` (the planner and quick
  start now use it too; see Fixed); measured properties peaks stay under
  0.6 GB per rank. CRYSTAL jobs (OPT, SP, FREQ) keep 32 cores, byte for
  byte.

#### Fixed

- **`mace submit -i`, `--walltime` and `--exclude` work from a read-only
  install.** Their temporary job-script generator
  (`submitcrystal23_custom_<pid>.sh`, `submit_prop_custom_<pid>.sh`) was
  written into the install's `mace/submission/` folder, so on a group or
  site-wide install the submit stopped with "Permission denied", and a
  checkout collected the files of runs running side by side. It now goes to
  a private folder in your temporary folder (`$TMPDIR`, else `/tmp`), one
  per generator, removed when the run ends. The job scripts it writes are
  unchanged, still pinned to the install.
- **The VS Code Remote-SSH notes cover the integrated browser and
  stopping.** Ctrl+click on the sign-in link can open VS Code's own browser:
  the docs name the setting that sends `localhost` links to your default
  browser (`workbench.browser.openLocalhostLinks`) and how to get a fresh
  link, and say that closing the tab leaves the server running until Sign
  Out and Stop Server or Ctrl+C.
- **A SLAB, POLYMER or MOLECULE deck opens its run's output.** The
  viewer draws 3D decks only, so clicking such a `.d12` (the example
  folder's `graphene_slab_sp.d12` on first click) gave an error. When the
  `.out` of the same name sits next to it, the GUI now opens that output
  and says why; without one the message is as before.
- **The built-in account stays at MSU HPCC.** Where SLURM accounting
  could not be read (no `sacctmgr`, or one that lists nothing for you),
  MACE kept MSU HPCC's `mendoza_q`, so on any other cluster with SLURM
  every job script (`mace submit`, workflow steps and their
  `workflow_scripts/` copies, array tasks, recovery resubmissions, the
  GUI's Submit, `mace run`) got `#SBATCH -A mendoza_q # or general`, which
  that cluster may reject. The built-in account (and the planner's MSU
  fallback `general`) is now kept there only on MSU HPCC and on a host
  without SLURM (a workstation); elsewhere the scripts get no account line
  and SLURM charges your default account. `mace site`, `mace site check`,
  the warning MACE prints once and the GUI's Submit preview say "no account
  line (SLURM's default account); set yours with MACE_SLURM_ACCOUNT or
  site.toml". An account you set yourself is always written, members of
  `mendoza_q` still get it, and MSU HPCC's job scripts are unchanged byte
  for byte.
- **A recovered workflow step is resubmitted from its own folder.** The
  queue manager looked for a workflow step's folder by the material's name
  (`step_*/A`), but a later step's folder is named after its calculation
  (`step_002_SP/A_sp`). A recovered step after the first was copied into
  and run from the OPT step's folder (`step_001_OPT/A`), or, from a
  completion callback, from the folder of the job whose callback ran, or
  from the current folder with "Could not find workflow directory for A,
  using current directory". Recovery now uses the folder recorded for the
  failed calculation, and the warning, where no folder is found, names the
  folder it submits from.
- **`mace-gui-connect.ps1` runs on Windows PowerShell 5.1.** It read
  `ssh -V` with `2>&1` while `$ErrorActionPreference` was `Stop`, which
  PowerShell 5.1 turns into a terminating error (ssh prints its version on
  stderr), so every real run stopped at once. ssh now runs as a process
  whose output the script reads itself, nothing in the script redirects a
  native command's stderr, and an error message or a failed browser start
  no longer ends the script early.
- **Profile paths with backslashes read correctly in the connect
  scripts.** Both scripts decoded TOML escapes one after the other, so a
  saved `C:\\Users\\me\\tmp` came back as `C:\Users\me`, a tab, and
  `mp`. They now decode every escape in one pass, as Python does, and the
  PowerShell script reads `connect.toml` as UTF-8.
- **A `--dir` that does not exist on the node is named.** `mace gui
  connect` (and both scripts) said the node "did not find the mace
  command" when the remote `cd` failed; they now say "The folder <dir> does
  not exist on <node>". The stderr reader no longer writes to the console
  after the session ends, which could abort Python at exit ("could not
  acquire lock for <stderr> at interpreter shutdown").
- **First use of a node through the gateway explains the host-key
  question.** With `--hop jump`, ssh asks once whether to trust the node's
  key; the waiting note now mentions that question, and when ssh reports
  "Host key verification failed" MACE prints the line to run once (`ssh -J
  <gateway> <node> true`) or suggests `--hop nested`. Keys are never
  trusted automatically, and `--hop auto` does not switch hops on a
  host-key failure. With `-J` the gateway's key is checked on your computer
  too: the message names the gateway (`ssh <gateway> true`) or the node
  when ssh's own message names it, and otherwise gives both lines, the
  gateway's first. ssh prompts written to stderr now show before you
  answer them.
- **`mace gui connect --dry-run` prints a PowerShell line on Windows.**
  Its POSIX-quoted line cannot be pasted into PowerShell; on Windows each
  command now also comes as `ssh --% ...`, and each form says which shell
  it is for.
- **Killing `mace gui connect` on Windows ends its ssh.** A Python killed
  from Task Manager left `ssh.exe` holding the tunnel; ssh now runs in a
  Windows job object that closes with Python.
- **Stopping MACE GUI no longer fails on a cut-off reply.** A stop shuts
  the server down while it answers, and on a busy machine the reply could
  end early. `mace gui --slurm` then exited with code 1 (an IncompleteRead
  traceback) instead of reporting that MACE GUI stopped. The control calls
  of `mace gui --managed`/`--slurm`, `mace gui connect` and `mace gui
  login-url` now treat a cut-off reply as no answer.
- **`mace-gui-connect.sh` shows the link at once in MobaXterm.** Under
  MobaXterm the link appeared only after Enter was pressed. The script now
  takes ssh's output from a file it follows instead of a FIFO, and its
  check that the tunnel answers gives up on a silent connection after 3 s
  (20 s in all, as `mace gui connect`) instead of waiting for good.
- **No "stty: standard input: Inappropriate ioctl for device" before the
  link.** A node's login profile prints it when `bash -l` runs without a
  terminal; `mace gui connect` and `mace-gui-connect.sh` drop exactly that
  line until the server is ready (it stays in their failure diagnosis).
- **No "channel N: open failed: connect failed: Connection refused"
  before the link.** With the jump hop the tunnel's local port listens as
  soon as ssh connects, so a connection that arrives before the server
  listens (a browser tab left from an earlier session) made ssh print it.
  `mace gui connect` and `mace-gui-connect.sh` hide exactly that line until
  the tunnel answers, and show it when the tunnel never does.
- **The scripts' `--dry-run` names the hop.** `mace-gui-connect.sh
  --dry-run` and `mace-gui-connect.ps1 -DryRun` start with a `# hop jump`,
  `# hop nested` or `# no hop` line, as `mace gui connect --dry-run` does;
  the arguments follow one per line.
- **The MobaXterm notes cover its own keys.** MobaXterm asks the host-key
  questions again and, with the jump hop, the node's password, until a key
  is set up in its own `~/.ssh`; docs/gui.md shows how to use the Windows
  key there.
- **The MobaSSHTunnel recipe works.** docs/gui.md told MobaXterm users to
  make one tunnel from the gateway to the node's port, but `mace gui`
  listens only on the node's `127.0.0.1`, so the browser kept loading. The
  section now uses the `ssh -N -J ...` line `mace gui` prints (in
  MobaXterm's local terminal) or two chained MobaSSHTunnel tunnels ending
  at `127.0.0.1`, and explains a browser that keeps loading. The printed
  hint says the tunnel must end at the node's `127.0.0.1`.
- **The tunnel hint can be pasted.** `mace gui` printed `you@<gateway>`,
  which bash reads as a redirect ("bash: gateway: No such file or
  directory"). It now prints `LOGIN_HOST` and says to replace it, or the
  real login host from `--gateway`, `MACE_GUI_GATEWAY` or the new `[gui]`
  `gateway` key of `site.toml` (which a cluster's `/etc/mace/site.toml`
  can set for everyone). It also gives the line that exports the
  standalone script for a computer without MACE (MobaXterm, Git Bash,
  PowerShell), and the GUI's Connecting dialog shows the same.
- **`mace gui` never draws through X11 forwarding.** MobaXterm sets
  `DISPLAY` on the node. The server and its workers now always use
  matplotlib's Agg backend (jobs submitted from the GUI keep your login
  environment), and `--open` starts no browser on the node through a
  forwarded display; it says to use the tunnel.
- **A profile saved on Windows reads in MobaXterm.** Python on Windows
  wrote `connect.toml` with CRLF line ends, and `mace-gui-connect.sh` then
  never found its `[defaults]` profile ("pass --gateway ... or save a
  profile"). The script now ignores a line's trailing CR everywhere, and
  `mace gui connect --save` writes LF line ends on every system (Python and
  the PowerShell script read both).
- **MobaXterm, Cygwin and Git Bash find a profile saved on Windows.**
  `mace-gui-connect.sh` reads `%APPDATA%\mace\connect.toml` when its own
  `~/.config/mace/connect.toml` is missing, and says so; under Git Bash it
  turns off MSYS path conversion, so `//` and `/c/` paths reach ssh as
  written.
- **Windows checkouts and zip files no longer break workflow plans.** The
  workflow planner and executor read their job-script templates through
  two symbolic links, which Windows extraction (or git without symlink
  support) turns into one-line text files that were copied as the
  template. They now read `mace/submission/` directly.
- **The connect documentation covers Windows.** `mace gui connect` runs
  natively on Windows (`python <MACE>\mace_cli gui connect`, since
  Anaconda has no `py` launcher); the profile's permissions on Windows, the
  dry-run quoting per shell, first-use host keys, MobaXterm's own profile
  and `~/.ssh`, picking a personal port on a shared dev node, and the
  PowerShell script's differences (no `--slurm`, `-Hop auto` works as
  `jump`) are described.

- **Submit no longer reports a false preview mismatch.** It could say the
  run's job scripts differ from the preview when the scripts' trailing
  checksum happened to look like a Unix time, because only one side was
  normalized. The comparison now ignores that checksum.

- **FREQ "Custom settings" writes the IR/Raman spectrum it asks for.** A
  Yes to "Generate IR/Raman spectrum plot?" wrote no IRSPEC or RAMSPEC
  block, and the spectrum questions were never asked. They now are, and
  each answer becomes its CRYSTAL23 keyword: the spectral range (RANGE),
  the step size (LENSTEP, replacing a "resolution" nothing read), a
  Gaussian line shape (GAUSS for IRSPEC, VOIGT 0 for RAMSPEC), the FWHM
  (DAMPFAC), and the Raman temperature and laser (RAMANEXP T, nm). An
  answer at CRYSTAL's default writes nothing. With IR and Raman both
  chosen, both plots are offered. The questions no CRYSTAL input or MACE
  tool reads (a Raman laser and temperature outside RAMANEXP, absolute
  Raman units, CSV/JCAMP-DX output) are gone, and the RAMANEXP temperature
  is kept apart from THERMO's TEMP. The predefined FREQ templates write the
  same decks as before.
- **Setup and Batch Setup accept a CIF spglib cannot reduce.** A P1 CIF, or
  a slab or molecule in a box, makes `mace cif2d12` ask "Use the 'reduced'
  structure anyway?", a question Setup did not know, so it stopped and
  wrote no deck. Setup now keeps the CLI's default (Yes; every atom is kept
  either way).
- **TRANSPORT Setup works on an output with a Fermi energy.** `mace opt2d3`
  then asks for the chemical potential range relative to it ("Minimum μ
  (eV below Fermi)"), which Setup did not recognize, so Setup and Batch
  Setup stopped without a deck. The CLI's defaults (-2 to 2 eV) are kept.
- **Setup knows the rest of the CLIs' questions on its routes.** A check of
  every question in the CLIs' source found more that Setup could reach but
  did not recognize, each stopping the run: a FREQ template's "Other
  questions" (spectral and temperature ranges, supercell, phonon band path
  and k-point density, INS) and Custom settings (supercell expansion,
  INTERPHESS, phonon bands and DOS, CPHF, restart checkpoint); cif2d12's
  tolerance search after "Use original CIF space group"; a basis set
  missing an element (Setup now shows the CLI's refusal); opt2d12 on a
  parent whose functional MACE cannot identify (Enter keeps the CLI's
  HSE06); and opt2d3's POTC point count. The FREQ template answer no longer
  also answers the phonon band path's "Select template" menu.
- **An EXTERNAL deck redraws when its geometry file changes.** The GUI's
  cache was keyed on the deck file alone, so after its `.ext` (or the
  run's `.out`) was added or changed the viewer kept the old drawing or the
  old error until the deck itself changed.
- **A deck with a non-standard origin (IFSO > 1) is drawn as CRYSTAL builds
  it.** The GUI (and `mace preopt`) ignored the IX IY IZ origin-shift
  record, so the space group's operations were applied about the wrong
  point and a different structure was drawn. They now act about the shifted
  origin (IX IY IZ / 24 of the cell vectors), matching CRYSTAL23's TESTGEOM
  output; the deck's own frame is kept.
- **An EXTERNAL deck opens in `mace gui`, and `mace submit` / `mace
  preflight` say when its fort.34 is missing.** A deck whose geometry is
  `EXTERNAL` (CRYSTAL reads fort.34 at run time) showed "not found:
  'cell_parameters'". The GUI now draws it from the file its job would stage
  as fort.34 (`<deck>.ext`, or what the deck's own `.sh` copies there), else
  from the run's `.out`, labeled "geometry from <file>"; with neither it says
  what to put where. `mace submit` (and the GUI's submit preview) warns
  before such a deck goes to the queue without that file, and `mace
  preflight` names it and stages what a hand-written job script copies.
  A deck the reader cannot follow now gets a plain reason (a 400, not "not
  found"); decks with the space group as a symbol (IFLAG 1) or in
  rhombohedral axes (IFHR 1) draw correctly, and a geometry edited after the
  atoms (SUPERCEL, ATOMSUBS, ...) is labeled as drawn before the edits.
- **Properties jobs get one memory default on every path.** Workflow quick
  start stored the properties memory as `memory_per_cpu: "80G"`, which the
  executor ignores for `submit_prop.sh`, so those jobs got `--mem=48G`; the
  planner offered 48G for BAND and DOSS (80G x 0.6, also applied to a
  site's own `[resources.properties] mem`), while `mace submit` and the
  template use 80G. Quick start, the planner, workflow steps and `mace
  submit` now all write the same total, `--mem=80G` (`PROPERTIES_MEMORY` in
  `mace/workflow/common/constants.py`), and a site's `[resources.properties]`
  `mem` or `mem_per_cpu` is written as set.
- **The job-efficiency report says what CPU efficiency cannot show.** MPI
  libraries such as Intel MPI keep waiting ranks busy, so CPU efficiency near
  100% does not show that every core did useful work. `mace cluster job` and
  the GUI's Job document now say so once, right after the CPU line (once per
  `--follow`, not every refresh), and suggest comparing run times at different
  core counts; the numbers and the "You could request fewer cores" hint are
  unchanged.
- **The run view's ENERGY ALONG THE RUN is one continuous curve across
  FINALRUN restarts.** An optimization CRYSTAL restarted with FINALRUN was
  drawn as separate pieces, each relative to its own segment's point, with
  the line broken at every restart. By default the card now connects every
  optimization point and takes ΔE relative to the run's first or final
  point; the restarts stay marked by dotted lines. **Segments: Separate**
  (the card, Run Analysis › Plot Options, and Settings › Plots) brings back
  the per-segment view, remembered per document. Copy TSV gains a segment
  column and, like Open as Plot, follows the choice. The same data in the
  terminal: `mace analyze --convergence FILE.out --energy [--segments
  separate] [--relative-to first] [--unit eV]`.
- **The OPT compare view's Displacement map and arrows show something when
  only the cell relaxes.** Displacements were measured relative to the cell
  (the change of fractional coordinates), so an optimization whose atoms sit
  on special positions (AB graphite, rock salt) while the cell shrinks drew
  no arrows and a 0.0000 Å to 0.0000 Å scale. A new **Δr** choice offers
  **With cell change** (r_final − r_initial in Å, the cell change included,
  the mean shift removed, the nearest periodic image), the default when the
  cell changed, and **Relative to the cell** (the old measure), remembered
  in this browser. When the atoms did not move the legend says so and gives
  the cell's change (a, b, c, V in Å and %); the scale reads in Å or pm
  with three significant figures (one value when every atom moved the
  same), the arrow note says how far 1 Å drawn moved, the Arrow × slider
  reaches past ×200 for small relaxations, and arrows are skipped only when
  their drawn length is under 0.01 Å.
- **A click on an IR or Raman peak opens the mode under the pointer.** The
  plot took the mode from plotly's last hover, which plotly computes at most
  every 50 ms, so a quick click right after moving could open a neighbor the
  pointer passed on the way (on a LiFSI-DEC spectrum, mode 55 instead of the
  strong mode 54 1.5 cm⁻¹ away). The mode now comes from the marker nearest
  the click itself (within 10 px).
- **`mace gui connect` no longer asks for the node's password when the
  gateway's key is set in `~/.ssh/config`.** With the jump hop (`ssh -J`),
  the node hop logs in from your computer with the settings ssh has for the
  node's name, so an `IdentityFile` in the gateway's `Host` block (e.g.
  `Host hpcc` with `~/.ssh/id_ed25519_hpcc`) did not reach it: without an
  agent holding that key, the node got only the default key files, and ssh
  asked for the node's password. The gateway's `IdentityFile`,
  `IdentityAgent` and `IdentitiesOnly` are now passed for the node hop too
  (`--dry-run` shows them), and a refused node points to the new
  troubleshooting entry (docs/gui.md, "the node asks for a password"). The
  standalone scripts do the same.
- **`mace gui connect --mace ~/...` finds MACE on the node.** An unquoted
  `~` is expanded by your own shell, so `--mace ~/mace/mace_cli` reached the
  node as `/home/you/mace/mace_cli`, which is not there when the node's home
  is elsewhere ("did not find the mace command"). A `--mace`, `--dir`,
  `--root` or `--conda` value (or a saved profile value) under this
  computer's home folder is now sent as `~/...` and expanded on the node,
  with a note; quote the `~` to pass a path as is. When the mace command is
  still not found, the message names the rewritten path. `--conda` takes a
  `~/...` path too. The standalone scripts do the same.
- **Stop Server in the GUI tells every open tab that its running tasks were
  canceled.** The server now waits (5 s at most) for each canceled task to end
  and for its event to reach the tabs before it exits; before, the tabs could
  keep showing the task as running.
- **`mace gui --slurm` no longer leaves its ssh tunnel running.** The tunnel
  (and anything it started) now ends with the session however it ends: Stop,
  Ctrl+C, SIGTERM, a hang-up, an error, or, on Linux, the session being
  killed. Once the GUI is ready, a hang-up or SIGTERM leaves the job
  running, to reattach to; before that, the session cancels the job it
  submitted.
- **`mace gui connect` explains a key that ssh could not use.** When ssh
  ends with "Permission denied (publickey)" or cannot unlock a key with a
  passphrase, it now says to load the key with `ssh-agent` and `ssh-add` (on
  Windows the OpenSSH Authentication Agent service), or to use an
  `~/.ssh/config` Host alias as the gateway. A gateway that looks like an
  email address (`netid@university.edu`) gets a warning naming the profile
  file and the `--gateway ... --save` fix; it still connects. The standalone
  scripts do the same.
- **GUI: a middle click in a 3D viewer no longer pastes on Linux.** The
  primary-selection paste it also sends opened Import from Clipboard with
  whatever text was last selected (or pasted copied atoms into the open
  structure); the middle button now only pans or zooms there. Ctrl+V and a
  middle click on a text field paste as before.
- **GUI: no drop-down, menu or button cut off or hidden at everyday zoom
  levels.** Drop-downs with a fixed height cut their text's descenders (the
  vertical padding left too little room for Linux's DejaVu Sans), segmented
  buttons wrapped inside their fixed height ("Upper Left"), the Inspector's
  Supercell/Transform/Edit Cell row pushed its first button out of sight, and
  Calculation Setup squeezed its drop-downs in the narrow Inspector. Menus,
  plot menus, the Plot Options popover and the periodic table now open in one
  overlay layer above every panel (a plot's popover was clipped by its panel
  and covered by the bottom panel), stay inside the window, and follow one
  z-index scale (`--z-*` in `css/tokens.css`), with notices below menus. At
  narrow widths the main toolbar scrolls sideways rather than wrapping: at
  110% on a 1280 px wide window, for example, Setup is reached by scrolling
  the toolbar.
- **Stopping the GUI no longer leaves a half-started worker behind.** A task
  dispatched while the server stopped could start a pool worker that the
  exiting server never finished starting, which printed an `EOFError`
  traceback; the pool now takes nothing new once it is stopping.
- **Auto pre-optimization classifies a structure about ten times faster.**
  The dimensionality scan now checks the bond network once per bond length
  instead of after every bond: 0.4 s instead of 5 s for a 128-atom slab.
- **A middle click on a toolbar button or tab no longer pastes either.** As
  in the 3D viewer, the primary selection a middle click brings on Linux is
  dropped anywhere outside a text field.
- **All-caps element symbols in CIFs are read as the right element.** `BI`
  was read as boron, `CL` as carbon and `SN4+` as sulfur, and a lower-case
  `bi` failed. cif2d12, the GUI and `mace preopt` now take the two-letter
  element when the first two letters name one, and prefer the type symbol over
  the label.
- **POSCAR species lines are read in any case.** `BI S` or `bi s` no longer
  stops the GUI with a `KeyError`.
- **cif2d12's manual CIF reader works again.** When ase cannot read a CIF,
  the fallback reader stopped with `NameError`; it now reads the atoms (a
  label such as `C1A` is carbon) and drops uncertainties from cell values.
- **cif2d12 writes the CIF's asymmetric unit when it keeps the CIF's space
  group over spglib's.** When spglib found a different group (an R-3c or
  P63/mmc CIF written to 6 decimals reads as a lower one) and the CIF's group
  was kept, as batch mode always does, the deck listed every atom of the cell
  under that group (30 for R-3c Ag2Br3), so each atom CRYSTAL generated was a
  copy it had to fold back, and the GUI could not open the deck. It now lists
  the CIF's own atom records (2), which CRYSTAL expands to the same 30 atoms.
- **The GUI shows the same Fd-3m structure cif2d12 writes.** A CIF of
  diamond at (1/8, 1/8, 1/8) with no symmetry operators listed opened as 16
  overlapping atoms (ase's origin choice 1); it now opens in origin choice 2,
  as cif2d12 writes the deck, with 8.
- **`mace preopt` reads such an Fd-3m CIF the same way.** It pre-optimized
  the 16 overlapping atoms and wrote them back under Fd-3m; it now starts
  from the 8-atom diamond cif2d12 and the GUI read.
- **Job efficiency in plain numbers.** The Job view and `mace cluster job`
  now say, for example, "CPU efficiency 62% (used about 20 of 32 cores on
  average)" and "Memory peak 9.4 GiB of 64 GiB requested (15%)", also for a
  running job (from `sstat`) instead of "Not measured by SLURM". CPU time is
  summed over all job steps, not taken from the largest one, and a per-node
  `ReqMem` is counted correctly. A running job's `extern` step, for which
  sstat reports an impossible CPU time, is left out (and listed in the
  details), and an OUT_OF_MEMORY job is advised to ask for more memory.
- **GUI: clicks and selections land under the pointer at any UI scale.** At a
  scale other than 100 %, picking atoms, box and lasso selections, right-click
  menus, plot hover and splitter drags landed off from the pointer in current
  Chrome, Edge, Brave and Firefox.
- **GUI: a clear message instead of a blank 3D view without WebGL.** The
  message now says first that the 3D view needs WebGL and to turn on hardware
  acceleration in the browser's settings, then reload. It also shows when the
  browser passes the WebGL check but gives the 3D view no context, which left
  the panel blank before.
- **GUI: the 3D view is sharp at a UI scale above 100 %.** The 3D canvas was
  drawn at 100 % and stretched, so atoms and labels looked soft at 110-150 %.
  It now draws at the screen's full resolution; clicks and selections still
  land under the pointer.
- **Two workflows in one folder no longer share job-script templates.** The
  templates each later step is built from were kept only in the folder's
  `workflow_scripts/`, named by step (`submitcrystal23_sp_2.sh`), so a second
  workflow planned in the same folder overwrote the first one's, and the first
  workflow's later steps ran with the second one's cores, memory and walltime.
  An isolated (or hybrid) workflow now also keeps its own copy in
  `.mace_context_<id>/workflow_scripts/` and its steps are built from that.
  A workflow planned before this keeps using `workflow_scripts/`; when a new
  workflow is planned in its folder it first gets a copy of the templates it
  uses, so it keeps its resources. Shared-mode workflows are unchanged.
- **"Archive workflow context after completion" waits for the last step.**
  The planner's archive (and export-and-delete) option acted right after the
  first jobs were submitted: the running jobs' `MACE_CONTEXT_DIR` pointed at
  a folder that was gone, their callbacks fell back to a database in the job
  folder, and the workflow stopped after its first step. The job callback
  now carries out the action, under the queue lock, once every step of the
  workflow has finished (completed, or failed with nothing resubmitted) and
  the completed ones have been through progression. Exported databases are
  copied through SQLite, so the latest results are in them.
- **An incomplete copy of a workflow's own templates costs no step its
  resources.** A copy into `.mace_context_<id>/workflow_scripts/` that failed
  part way (over quota, say) left the folder with templates missing, and the
  engine then looked nowhere else: those steps got the generic job script
  instead of the plan's cores, memory and walltime. The copy made for an
  older workflow is now made aside and renamed into place whole, and a step
  whose template is missing from the workflow's own copy uses the folder's
  `workflow_scripts/` one (with a line saying so) before the generic script.
- **A d12 step's own expert configuration in the plan is used.** BAND, DOSS
  and the other D3 steps built their deck from the plan step's
  `expert_config_file`; the SP (the first one too), OPTn, SPn and FREQ steps
  ignored it and ran with the parent's method or the step's other settings.
  The planner writes `expert_config_file` only for D3 steps, so plans made
  by the planner are unchanged; this affects plans whose d12 steps carry the
  key (written by hand, or by tools to come such as the GUI planner). Those
  steps now take the same order as the D3 steps: the step's
  `expert_config_file` first (a path from another machine is looked up by
  name in `workflow_configs/expert_<type>_configs/`), then what they used
  before. For OPT2/SP2/FREQ-style steps the key, when present, now takes
  precedence over the per-material
  `{material}_{type}_expert_config.json` lookup. A step without one is
  unchanged and keeps the parent's settings.
- **A plan's `auto_progression: false` is followed.** `mace workflow` printed
  "Auto progression: disabled" and every job's completion callback submitted
  the next steps anyway. With it off, the callback now records the completed
  step, submits nothing and prints how to continue: `mace engine --action
  process` (with the workflow's database), which submits the next steps.
- **A workflow started from CIFs keeps one plan.** The CIF conversion saves
  the plan with the generated decks as `workflow_plan_<id>_updated.json`,
  which also matched `workflow_plan_*.json`: the workflow progress report then
  found two plans and showed no planned sequence, and the template store took
  the copy instead of the plan. Both, the GUI's batch view and the database
  rebuild now skip the copy.
- **Workflows started in the same second no longer share an id.** A
  workflow id was the start time to the second (`workflow_20261014_120000`),
  so two launches in one second (two `mace submit --progress` runs, a script
  starting several plans) wrote the same plan file and used one context. Ids
  now end in four random hex digits (`workflow_20261014_120000_3fa9`), and
  each new id is checked before use: a suffix drawn again in the same second,
  or an id whose plan file or context already exists in the folder, is
  replaced by a new draw, and the id is reserved in the workflow folder
  (`workflow_configs/.workflow_ids/<id>`, created atomically) so two
  processes starting at the same moment never get the same one. The plan
  file, context folder and output folder names follow the id as before.
  `mace workflow --quick-start` names its plan file and runs the workflow with
  one id (they matched only when both were made in the same second, otherwise
  the folder got a second plan file). Existing workflows keep their ids.
- **The 3D views turn about the unit cell's center, and show it while they
  turn.** A view turns about the point at its center, and the default view
  centered the projected outline of the drawing, so a crystal turned about a
  point that moved with the atoms and boundary atoms drawn. The default view
  (and Reset View) now centers the cell: its middle for a crystal (the middle
  of what is drawn for a larger display range), the in-plane cell center at
  the slab's mid-height for a slab, and the middle of the atoms for a
  molecule. This holds in the structure view, the comparison, the mode and
  volume views and the slab preview; edits keep the view as before, and a pan
  carries the center along. While a drag turns a view (right-drag in the
  structure view, left-drag in the others) a small crosshair marks the center
  and goes away on release. View › Center Rotation on Unit Cell and Center
  Rotation on Selection (also in the viewport's menu and the command palette)
  move the center without changing the zoom or the orientation.
- **The toolbar's display options work in the mode view of a FREQ output.**
  Show Unit Cell, Show Bonds, labels, boundary atoms, the display range
  (supercells), the atom style, the projection, View Along, the 90° turns and
  Reset View were gray there. Every periodic image of an atom now moves as the
  atom does (the modes are at Γ); for a phonon-dispersion output the view keeps
  one cell and the range says why. Bonds come from the rest geometry in every
  frame, so they no longer flicker as atoms swing past the bond cutoff; labels
  sit at the rest positions. The Inspector's 2×2×2 box follows the display
  range. Every 3D view now starts in the projection Settings › Viewport set
  (the mode, volume and comparison views drew in perspective until it was
  changed), and a refit of the mode or comparison view lands where the first
  one did. The comparison of a run's steps follows Show Unit Cell, Show Bonds
  and the atom style too. Options that cannot apply say why in their tooltip
  (editing tools in the mode view, labels and ranges in the comparison, the
  structure options in a volume, which has its own in the Inspector).
- **The mode view no longer shows scrollbars or zooms in and out while it
  plays or turns.** The structure views' 280 px minimum height applied to the
  mode view's 3D view too, so where less room was left under its head (a
  bottom panel, a UI scale of 110 % or more) its panel scrolled; a scrollbar
  took room from the 3D view, which resized it, which took the scrollbar away
  again, and the view pumped on every frame. The mode and volume views now
  fill exactly the room they have, their panels never scroll, the mode view's
  head wraps instead of widening the panel, and every 3D canvas is a block
  clipped to its viewer.
- **Band plots no longer join the two sides of a k-path break.** At a
  discontinuity such as `A|L` or `M|H`, the `mace gui` band plot drew a
  near-vertical line from the last band energy at A to the first at L.
  CRYSTAL does not repeat the k-point at a break (the tick's point ends one
  panel and the next point is already one step along the path), and the gap
  was only inserted where an x value repeated, so real BAND.DAT files never
  got one. The gap now goes after the tick's point in both layouts; the
  `A|L` label is unchanged. `mace plotting --band` already drew each segment
  on its own and is unaffected.
- **A non-magnetic spin-polarized band structure is drawn once, not as a
  solid red line over the blue one.** With SPIN on, CRYSTAL writes beta bands
  that differ from alpha only in the last printed digit (graphite: at most
  2.7 meV), and `mace gui` drew them dotted over the solid alpha set. Where
  bands are degenerate (graphite's L-H valence pair, the flat Γ-A bands) the
  dotted copies run out of phase and fill each other's gaps, so those regions
  looked solid pink. Bands that agree within 10 meV everywhere are now drawn
  once, labeled "α = β (non-magnetic)" with the largest difference in the
  note under the title; a magnetic run keeps both sets, now with beta drawn
  under alpha. `mace plotting --band` draws such a run (and a closed-shell
  run, which also writes two equal blocks) as one set too, with the legend
  "Spin ↑ = ↓ (non-magnetic)" or "Bands" instead of a dashed copy on top.
- **Both spins of a spin-polarized DOS are filled and listed in the
  legend.** In the `mace gui` DOS panel only the spin-up total had a shaded
  fill; the mirrored spin-down total (dotted, on the left) had none, and the
  legend listed only the "↑" entries. The spin-down total is now filled too,
  lighter and hatched so the two sides read apart in light and dark themes,
  the legend lists each projection once (a click hides both its spins) plus
  a key, "↑ solid, right" and "↓ dotted, left", and the note under the title
  says which side is which. `mace
  plotting --dos` already filled both sides.
- **A wide energy range no longer collapses the DOS panel.** When the DOSS
  energy window cuts through bands, CRYSTAL puts a large value in the
  second record of each spin block (graphite: 133 states/eV in one bin, under
  2 elsewhere; about four states, those below the window). With the plot's
  energy range widened past the window edge (for example -10 to +10 eV
  around a window starting at -7 eV), that bin drew a long horizontal line
  across the DOS panel and set its axis to about ±130 states/eV, squashing
  every curve onto zero. `mace gui` and `mace plotting --dos` now leave that
  edge bin out (only when it is a clear spike: three times its neighbor and
  above every value inside the window), the GUI shades the energies outside
  the computed DOS window on the DOS panel and says so in the note under the
  title, and the DOS axis keeps fitting the data within the visible range.
- **The GUI's Open Editors list no longer squeezes the file tree.** Every
  open document added a row to the explorer's Open Editors section with no
  limit, so with many documents open the file tree shrank to nothing. Each
  explorer section (Open Editors, Files, Materials.db, Recent) now scrolls
  inside its own share of the explorer, the file tree keeps at least about
  five rows (a third of a short explorer), and the active editor's row stays
  in view. Open Editors and Files now fold from their header like Recent and
  Materials.db (click, Enter or Space), and the folds are remembered with
  your profile. The section is also no longer redrawn under the pointer or
  keyboard focus every time the profile syncs.
- **k-path tick labels no longer overlap, and `mace plotting --band` puts
  each one at its own k.** Seekpath's path for a base-centered orthorhombic
  cell (oC2/oA2, e.g. slipped AB graphite: Γ-Y-F₀|Δ₀-Γ-Z-B₀|G₀-T-Y|Γ-S-R-Z-T)
  has segments much shorter than the rest when ζ is close to 1/2 (Y-F₀ and
  B₀|G₀-T, 14 times shorter than Γ-Y here). That is the standard path, not a
  generation error, but the labels of those ticks ran into each other: the
  `mace gui` band plot printed "YF₀|Δ₀" and "B₀|G₀T" on top of each other and
  turned the axis labels sideways. A label too close to its neighbor now
  drops to a second row (the plot makes room below), the labels stay
  upright, ticks at the same k merge into one "A|B" label, and the layout is
  redone when you zoom along k. `mace plotting --band` spread each segment's
  labels evenly along it, so on Γ-Y-F₀ the Y label sat half-way instead of
  next to F₀ (and on graphite's Γ-M-K-Γ-A-L-H-A every inner label was off);
  labels now sit at the BAND.DAT tick positions, a crowded label drops a row
  the same way, and the "Wave Vector" title is left out when it does (the
  axes keep their fixed place so band and DOS figures still line up).
  The three breaks of this path get gaps like any other.
- **Two queue callbacks no longer run at once.** The queue lock counted as
  expired after 5 minutes even while its holder was still running, so a
  waiting callback broke in, and the first holder's release then deleted the
  new holder's lock file, letting a third one in. It is now an OS lock (a
  POSIX record lock, held until its holder finishes or exits, with no
  expiry) on a lock file that is never deleted; it works across the nodes of
  a cluster on NFS and GPFS (checked on MSU HPCC's home and scratch). The
  lock is also one lock for every callback mode: before, completion
  callbacks and `mace manager --callback-mode full_check` / `status_check`
  each took their own lock and both could resubmit the same failed job
  through recovery. On a filesystem without working locks MACE falls back
  to an owner-token file with a heartbeat that is deleted only by its owner;
  `MACE_QUEUE_LOCK=token` forces that (for Lustre mounted with <!-- british-ok: Lustre is a file system -->
  `localflock`). The lock file is now `.queue_locks/queue_state.lock`; old
  `queue_manager_<mode>.lock` files are ignored and can be deleted.
- **`mace completion --remove-zombie-jobs` no longer cancels another
  calculation's job.** The job id was read from any `*<name>*.o` log in the
  folder, so a finished `si` took `si_sp-19000002.o` (a healthy job still
  running) as its own and canceled it; with several logs the first one the
  folder listed won. Now only the calculation's own logs count
  (`<name>-<id>.o`, as MACE's job scripts write them, `<name>_<id>.o`,
  `<name>.o<id>` and a job array task's `<name>-<A>_<T>.o`), the newest
  wins, and before anything is canceled SLURM (squeue, else scontrol) must
  confirm the job: its name is the calculation's and it runs in the
  calculation's folder, or, for an array task, MACE's record of that array
  lists this calculation as that task. A job SLURM does not confirm is
  listed as not canceled, with the reason. The prompts are unchanged.
- **The max-jobs limit counts the jobs really in the queue.** `mace manager`
  (`--callback-mode submit_new` and `full_check`) counted the entries of
  `crystal_job_status.json`, which are never removed and were also read
  from your home folder and the temp folder: an old file with 220 entries
  stopped every new submission ("Queue nearly full (220/250)") with an
  empty queue, while a really full queue did not stop anything. It now
  counts your running and pending jobs in squeue (each job array task
  counted, all your jobs, as SLURM counts them against its limit), or, when
  squeue does not answer, the database's submitted and running
  calculations. The status file is still written, and `--status` still
  shows it, but it no longer limits submission.
- **A job killed for memory before writing its output is recorded as
  failed.** The queue check asked sacct for a job's state without `-P`, and
  sacct cuts the State column at 10 characters: OUT_OF_MEMORY came back as
  `OUT_OF_ME+`, which MACE did not take as an end state, so the calculation
  stayed "submitted" forever and its recovery never ran. sacct is now asked
  for parsable output (as job array tasks already were), and the state is
  read whole (`CANCELLED by 1234` reads CANCELLED). OUT_OF_MEMORY,
  NODE_FAIL, PREEMPTED, BOOT_FAIL, DEADLINE and TIMEOUT all count as end
  states.
- **Jobs that ended days ago are not resubmitted on their own.** With the
  sacct fix above, a calculation left "submitted" by a job that ended long
  ago (OUT_OF_MEMORY, NODE_FAIL, ...) is now recorded failed on the next
  sweep. When sacct says that job ended more than 3 days ago, MACE records
  the failure with the real state and classifies its error (so `mace
  recover` finds it) but does not start its recovery; it
  prints one line per job ("job 123 (name) ended OUT_OF_MEMORY on <date>;
  not resubmitted automatically - run `mace recover --db <db>` to retry").
  Jobs that ended more recently are recovered as before. Set
  `MACE_RECOVER_MAX_AGE_DAYS` to change the 3 days.
- **Batch Setup keeps parents with the same file name apart.** Two parents
  named alike in different subfolders (`A/mat.out` and `B/mat.out`, or two
  `mat.cif`) wrote the same settings file and the same deck in the batch
  folder, so the second overwrote the first. Their settings files, CIF copies
  and decks now start with their subfolder's name (`A_...`, `B_...`), and
  `commands.sh` renames the follow-up decks the same way. Files whose names
  would still clash (`x.out` and `x.log` in one folder) are refused before
  anything is written.
- **IR spectra from IRSPEC.DAT have the right column names.** The GUI called
  the file's second column "transmittance"; it is the wavelength in nm
  (CRYSTAL23 manual, p.453). The third column is the raw absorbance, and a
  periodic run's file has the classical and two Rayleigh absorbances and a
  reflectance per inequivalent direction after it, which the plot now offers
  as components (the y axis says Reflectance when one is shown). The data
  export names every column and adds `wavelength_nm`. RAMSPEC.DAT's columns
  were already right.
- **Comparing molecules no longer shows atoms that did not move.** A
  molecule's cell is only its bounding box, and Compare measured each atom
  in fractions of each structure's own box (a CIF of the EC molecule in a
  40 Å box against its MOLECULE output: 2.4 Å "displacements" and a −93 %
  cell). A molecule, or two structures that differ in periodicity, is now
  compared in Cartesian coordinates once the rigid translation and rotation
  are taken out, with no cell table; the atom pairing works about each
  structure's center too. Crystals, slabs and polymers compare as before.
- **Build › Supercell works on slabs and polymers.** It refused every
  structure that is not periodic in 3D ("Supercells are built from 3D
  cells"), so a SLAB or POLYMER output could not be repeated. It now repeats
  along the periodic directions: the dialog keeps n at 1 along the others,
  and a matrix that would repeat or mix in a non-periodic direction is
  refused with the reason (a molecule has nothing to repeat). Atoms are no
  longer wrapped along a non-periodic direction, which would have split a
  slab whose atoms sit outside its nominal cell. Opening the Matrix tab now
  carries the n1 × n2 × n3 values over; it left the matrix empty.
- **No BAND, DOSS or TRANSPORT deck for a molecule.** `mace opt2d3` (and so
  Setup and Batch Setup) wrote a BAND deck with a triclinic k-path for a
  MOLECULE output, which CRYSTAL does not run: the CRYSTAL23 manual says BAND
  "does not run for molecules" (p.309) and DOSS "do not run for molecules"
  (p.320), and BOLTZTRA's transport comes from the bands. `opt2d3` now stops
  before asking anything, says why and writes no deck; Batch Setup's scan
  marks a molecule not eligible for these three, and Setup shows the reason.
  CHARGE and POTENTIAL still work for molecules. Slabs and polymers keep
  their in-plane and along-chain k-paths.
- **A keybinding row's Reset no longer binds a key twice.** Reset gave the
  command its default keys back even when another command had been given one
  of them since, so one key ran two commands with no warning. It now asks
  first, as recording a key does: Replace takes the key back from the other
  command, Cancel leaves both as they are.
- **A crashed or out-of-memory-killed run no longer reads as "still
  running" for 10 minutes.** An output that ended with CRYSTAL's fatal
  `ERROR ****` banner, or with the MPI launcher's "BAD TERMINATION … KILLED
  BY SIGNAL: 9" (an out-of-memory kill) or an `MPI_Abort`, had none of the
  end markers MACE looked for, so the GUI showed it live (and Batch Setup
  "still running") until it was 10 minutes old. These lines now end a run
  at once, everywhere MACE decides whether an output is live. None of them
  appears mid-run in any output of the test corpus.
- **A volume slice outside the grid is refused with the valid range.**
  `api/volume/slice` with a plane index past the grid's last plane failed
  as a server error (500); a negative or non-numeric index did too. The
  index is now checked against the cube's header before anything runs, and
  answered with 400 and "index runs from 0 to N". The volume view resets a
  stored plane that does not fit the grid it opens.
- **A molecule's output is known by CRYSTAL's own banner.** CRYSTAL23 prints
  "MOLECULAR CALCULATION" (every molecule output in the test corpus), but the
  GUI looked for "MOLECULE CALCULATION". Molecules were still found through
  the later "DIMENSIONALITY OF THE SYSTEM 0" line, so a finished output read
  the same, but a molecule's output still being written, cut before that
  line, read as a 3D crystal. The workflow planner's stand-in outputs wrote
  the same wrong banner, so `opt2d3` took a planned molecule for a crystal;
  now it refuses a BAND, DOSS or TRANSPORT step for it, as it does for a
  real molecule output.
- **Decks of the same name in different folders no longer share a scratch
  directory.** The job scripts ran CRYSTAL in `$SCRATCH/crys23/<deck name>`
  (properties: `crys23/prop/<deck name>`), so `x.d12` in two folders used one
  directory: at the same time they overwrote each other's `INPUT` and
  `fort.9`, and one after the other the second restarted from the first
  one's `OPTINFO.DAT` or `fort.20`. The directory now records the folder whose
  deck uses it (`.mace_submit_dir`), and a deck of the same name from another
  folder runs in `$SCRATCH/crys23/.mace_by_dir/<checksum>/<deck name>`. A deck
  rerun from its own folder keeps its directory, so OPTGEOM RESTART and GUESSP
  restarts work as before; a directory without a record (an earlier MACE, or a
  `fort.20` you staged by hand) belongs to the first deck that runs in it.
  The `OPTINFO.DAT`, `fort.20` and `fort.9` a rerun brings over from the
  directory its last run used are taken only when that directory is still
  this folder's (or has no record), never from one a same-named deck in
  another folder has claimed since; each run writes its claim again, so a
  purged scratch is reclaimed by the next run.
  Jobs already queued run their old script and are unchanged.
- **A properties job runs on its own `.f9` and copies back only what it
  wrote.** Its scratch directory was never emptied, the `.f9` was copied
  there unchecked and every result file was copied back unconditionally: with
  `<name>.f9` missing, Pproperties ran on the `fort.9` an earlier run left,
  and a run that failed copied the earlier run's `BAND.DAT`, `fort.25`,
  `DOSS.DAT`, ... back as its own result. The directory is now emptied before
  staging, the job stops at once with the reason in `<name>.out` when
  `<name>.f9` is missing or empty, and only files this run wrote come back
  (`fort.9` only when Pproperties rewrote it). The SCF job script likewise
  copies `fort.9` back only when CRYSTAL wrote it in this run, so an old one
  left in scratch no longer replaces `<name>.f9`. `mace submit` refuses a
  `.d3` whose `.f9` is missing or empty and says which (`--nosubmit` still
  writes its job script).
- **`mace submit` exits 1 when a job was not submitted.** Without
  `--track` it printed "Submission complete" and exited 0 even when every
  `sbatch` call failed. It now ends with how many jobs were not submitted
  ("none of the 2 job(s) was submitted", "1 of 3 job(s) not submitted") and
  exits 1, also when only some failed or a job script could not be written
  (with `--nosubmit`: "Script generation incomplete"), so scripts that run
  `mace submit` can tell. A folder with both kinds of decks submits both and
  exits 1 if either part failed. `--track` already exited 1.
- **Job folders and scratch directories with a space in their path work.**
  The job scripts expanded `$DIR` and `$scratch` unquoted (`cp $DIR/$JOB.d12
  $scratch/$JOB/INPUT`, `cd $scratch/$JOB`, `>& $DIR/${JOB}.out`), so a deck
  in `my calcs/` staged nothing, CRYSTAL wrote no output and the copy-back
  failed. Every expansion in the generated scripts is quoted now, the CRYSTAL
  launch line included (`mpirun -n "$SLURM_NTASKS"
  "$EBROOTCRYSTAL/bin/Pcrystal"`; shellcheck reports no SC2086 or SC2164),
  and the job stops with a message when it cannot enter its scratch
  directory instead of running CRYSTAL elsewhere (after CRYSTAL, a failed
  `cd` back to the submit folder is reported and the steps that follow use
  full paths). The site settings' launcher still replaces the older
  unquoted launch line in a template copied by an earlier MACE. A deck *name* with
  a space or a shell character (`si (copy).d12`) cannot be a SLURM job name
  or the script's `JOB` variable: `mace submit` now refuses it up front, says
  to rename it and exits 1 (it wrote a broken script and still reported
  success), and the generators refuse such a name too. The site settings'
  `[mpi]`/`[crystal]` launch lines still apply to a template copied into a
  workflow folder by an earlier MACE.
- **`mace submit -i` keeps to the partition's time limit it announces.**
  Where the default partition allows less than the template's 7 days, MACE
  said "partition short allows at most 2-00:00:00" but only the plain path
  applied it: `-i` (and `--exclude-nodes`, `--walltime`, which write the
  `-t` line themselves) still asked for 7 days, and SLURM rejected or held
  the job. The default walltime, the one `-i` offers and the one you accept
  there are now capped to the partition's MaxTime on every path. A walltime
  you give (`--walltime`, or typed at the `-i` prompt) is written as given,
  with a warning when the partition allows less, also with `--track`.
- **`--walltime`, `-i` and the node-exclusion options no longer miss an
  existing job script.** `mace submit` reuses an existing `<name>.sh` unless
  `--overwrite-sh` is given, and the options went only into a newly written
  script: a reused one ran with its old resources and nothing said so. Job
  scripts now end with a line holding the `cksum` of the lines above it. With
  resource options, a script MACE wrote and nobody changed since is written
  again with them; a script that was edited (or written before 1.1.5) stops
  the submission before anything is queued (and before the `-i` prompts),
  naming the scripts and `--overwrite-sh`. Without resource options existing
  scripts are reused as before.
  again with them; a script that was edited (or that an older MACE wrote
  with other than its default resources) stops the submission before
  anything is queued (and before the `-i` prompts), naming the scripts and
  `--overwrite-sh`. A script an older MACE (1.0.0 to the 1.1.5 preview)
  wrote with its default resources, unchanged since, is recognized and
  written again (with or without options). A script MACE wrote from a
  customized template (a workflow plan's `workflow_scripts/` copy with the
  plan's cores and memory, or `-i`) is not written again from the plain
  template under `--walltime` or node exclusion: only the walltime or
  exclusion asked for is set in it, so it keeps its cores and memory (`-i`
  still writes it again with the resources you type). Without resource
  options other existing scripts are reused as before.

- **`mace submit --track` honors `-i` and keeps an edited job script.** The
  tracked path regenerated `<name>.sh` from the template every time: `-i` was
  ignored and a hand-edited script was silently replaced. It now follows the
  untracked path's rules: `-i` asks for the resources and the tracked jobs
  get them; an edited `<name>.sh` is submitted as written (MACE adds only the
  line that points its completion step at the database); a script MACE wrote
  and nobody changed is written again as before (so is one an older MACE
  wrote with its default resources), except one written from a customized
  template (a workflow plan's copy, `-i`), which is submitted with its own
  cores and memory (`--walltime` set in it); and with `-i`, `--walltime`,
  `--progress` or `--array` an edited script stops the submission before
  anything is recorded or queued. `--overwrite-sh` replaces any script.
  (`-i` with `--progress` says it is not applied: the plan sets the
  resources.)
- **The final energies of a multi-point geometry optimization count D3 and
  gCP once.** From the second point of an OPT on (and from the first point
  of a restarted one), CRYSTAL's `TOTAL ENERGY(DFT)` line already includes
  the dispersion and gCP corrections, and the extractor added them again:
  `total_energy_corrected_au` was low by D3 + gCP (Ti11O14 by 0.63 AU, a
  4LG 3c OPT by 0.094 AU), `total_energy_au` held the corrected energy, and
  `total_energy_plus_d3_au` was point 1's. The corrected total is now the
  `OPT END` energy, and the plain and D3-only totals are it minus the final
  corrections. 52 outputs of the test corpus change (every multi-point OPT
  with D3 or gCP); one-point OPTs and SPs do not.
- **A multi-point geometry optimization no longer stores its first
  geometry's SCF values as the run's.** CRYSTAL prints an OPT's SCF in full
  only at point 1; the extractor took the gap kind (`direct_band_gap`,
  `indirect_band_gap`, `band_gap_type`), `fermi_energy` from the EFERMI
  lines and the `+++ ENERGIES IN A.U. +++` components (kinetic, e-e, e-n,
  n-n, exchange, correlation) from there (Ti8O13: 0.76 eV indirect at point
  1 against 1.04 eV at the end). Only what follows the last optimization
  point counts now: the gap and Fermi energy CRYSTAL prints after OPT END,
  and a final geometry printed as conducting (FERMI ENERGY after OPT END)
  after gapped cycles at point 1 has `band_gap` 0. Point-1-only values are
  no longer stored for these runs. 51 multi-point OPTs of the test corpus
  change; one-point OPTs and SPs do not.
- **A spin-polarized geometry optimization stores its `band_gap`.** With
  CRYSTAL's `ALPHA BAND GAP` / `BETA BAND GAP` summary after OPT END, only
  the two channel gaps were stored, and the classification took the alpha
  one. `band_gap` is now the gap the rest of the extractor already used
  (the fundamental gap of the final geometry's SCF when CRYSTAL printed its
  band edges, else the smaller channel), and the classification uses it
  (Ti11O14: 0.1403 eV, not alpha's 0.1826). 87 OPTs of the test corpus gain
  a `band_gap`; 6 change `classification_band_gap`.
- **The final geometry of a slab or molecule optimization is stored.** The
  final cell was read only from a PRIMITIVE CELL line with `VOLUME=` and a
  density, and the final atoms only under an `X/A Y/B Z/C` header, as a 3D
  cell prints them. A slab prints no volume and `X/A Y/B Z(ANGSTROM)`, a
  molecule `X(ANGSTROM) Y(ANGSTROM) Z(ANGSTROM)`, so neither got
  `final_primitive_*` or `final_atomic_positions`, and a slab's
  `primitive_*` kept the input cell (with its area as
  `primitive_cell_volume`). Both are read now, and the new
  `final_atomic_position_axes` names the Cartesian columns of such a table.
  9 slab and 66 molecule OPTs of the test corpus change; 3D runs do not.
- **A slab's cell area is stored as `primitive_cell_area` (Å²), not as a
  volume.** CRYSTAL heads the cell measure VOLUME in every output, but for
  a slab it is the area of the 2D cell (and for a polymer the length of
  its cell), and the extractor stored it as `primitive_cell_volume` and
  `initial_primitive_cell_volume` in Å³. For dimensionality 2 these are now
  `primitive_cell_area` / `initial_primitive_cell_area` (Å²), for
  dimensionality 1 `..._cell_length` (Å); `primitive_cell_volume` is kept
  for 3D only. A slab OPT's final cell, which CRYSTAL prints without its
  area, gets `final_primitive_cell_area` = a·b·sin γ (a polymer's
  `final_primitive_cell_length` = a), and `primitive_cell_area` is the final
  one, as the other `primitive_*` values are. The completeness check and the
  unit tables know the new names. 27 slab outputs of the test corpus change
  (8 OPT, 19 SP).
- **`mace database --db-path PATH` uses PATH.** The option was in the help
  but never read: every action opened the workflow context's database or
  `materials.db` in the current folder (creating an empty one there). Every
  action now reads (or, for `clean`, changes) the given file, and a path with
  no database is an error ("No database at ...") rather than a new empty
  database.
- **No more `final_final_*` and `initial_initial_*` properties.** The
  extractor prefixed the final and initial geometry's keys again when they
  already carried the prefix, so every OPT stored its atoms twice
  (`final_atomic_positions` and `final_final_atomic_positions`, and
  `initial_initial_atomic_positions` in place of `initial_atomic_positions`),
  and an export carried the doubled tables (13,500-character cells). The
  keys keep their one prefix now; an OPT's initial atoms are
  `initial_atomic_positions`. An existing database's doubled rows are left
  out of exports like the other structure tables. 193 outputs of the test
  corpus lose the doubled keys, with the same values under the single names.
- **The electronic ZT of a TRANSPORT run uses the electronic thermal
  conductivity, and is named as electrons-only.** KAPPA.dat holds
  CRYSTAL's zero-field coefficient κ₀ (its header's "K coefficient",
  CRYSTAL23 manual Eq. 14.3), not κₑ; κₑ = κ₀ −
  T·σ·S². `transport_zt_max` was PF·T/κ₀, which can never reach 1; it is
  conductivity, and is named as electrons-only.** KAPPA.dat holds what the
  CRYSTAL23 manual calls κₑ (Eq. 14.3; the file's header says "K
  coefficient"): the zero-field coefficient κ₀, measured with no electric
  field. MACE derives the electronic thermal conductivity at zero current,
  κₑ = κ₀ − T·σ·S², from it. `transport_zt_max` was PF·T/κ₀, which can never reach 1; it is
  now PF·T/κₑ = x/(1 − x) with x = PF·T/κ₀ (C1-RCSR-bcu-f: 0.935 → 14.42;
  afi 0.951 → 19.55; ana 0.928 → 12.88). κ₀ and κₑ at the ZT peak are
  stored as `transport_kappa0_at_zt_max` and
  `transport_kappa_electronic_at_zt_max` (W/(m·K)). A point where T·σ·S² ≥
  κ₀ is left out with a warning, and a run with no usable KAPPA.dat point
  stores no `transport_zt_max` (was 0). This ZTₑ counts the electrons
  only: the lattice thermal conductivity is left out, so it is an upper
  bound on the material's ZT that grows without limit as T·σ·S² approaches
  κ₀ (values of 10-20 near a band edge are expected, not an error). It is
  now also stored as `transport_zt_electronic_max`; `transport_zt_max`
  keeps the same value under its old name. The Database view explains these
  properties on hover, `transport_power_factor_max` shows its unit
  (W/(m·K²), was "dimensionless"), and the GUI's transport plot labels
  KAPPA.dat as κ₀. docs/cli.md (`mace analyze`) describes them. 3
  TRANSPORT outputs of the test corpus change.
- **`num_imaginary_frequencies` counts imaginary modes as the GUI's run
  analysis does.** It counted every printed row with a negative frequency:
  a molecule's rigid-body modes (-0.007 cm⁻¹), noise of a few cm⁻¹, and a
  degenerate row once. Both now use one rule
  (`mace/utils/imaginary_modes.py`): without the 3 (periodic), 6
  (molecule) or 5 (linear molecule) modes closest to zero, each mode of a
  degenerate row, and only those of at least 20 cm⁻¹. The run analysis'
  own fallback when the dimensionality is unknown now also recognizes a
  molecule from its `DIMENSIONALITY OF THE SYSTEM    0` line. 65 FREQ
  outputs of the test corpus change (e.g. 2 to 0 for a molecule with a
  -11 cm⁻¹ mode, 1 to 3 for a triply degenerate -164 cm⁻¹ mode).
- **The advanced BAND/DOSS analysis reads wrapped DOSS.DAT rows and gives
  a BAND.DAT's gap.** It read each physical line of a DOSS.DAT as an energy
  point, but CRYSTAL wraps a record with many projections over several
  lines and repeats the energy grid per spin: a 1002-point file read as
  4008 points, and a molecule's `band_gap_advanced_ev` came out as
  68.76 eV (true 7.84). It now uses the extractor's own DOSS.DAT parser.
  A gap read off a DOS is not the material's (CRYSTAL puts E_F on a
  molecule's broadened HOMO peak, and a DOSS band range leaves states out),
  so a DOSS.DAT alone stores no `band_gap_advanced_*` and no
  `electronic_classification_advanced`. A BAND.DAT alone stored a gap of 0
  and "unknown"; its gap now comes from the band edges, taken by band
  rather than by the sign of each eigenvalue (a valence-band top a few
  micro-Hartree above E_F made a 7.8 eV gap 0.16 eV): it matches
  `band_dat_band_gap_ev` within 0.01 eV for all 72 corpus outputs that
  have one. The effective masses, which start from these band edges, now
  take the hole mass from the valence band and the electron mass from the
  conduction band. A hole mass without an electron mass no longer fails
  the analysis. 156 BAND/DOSS outputs of the test corpus change.
- **A database build records the formula and dimensionality the output
  shows.** Every material the build registered was stored as a CRYSTAL (a
  molecule too), and its formula was counted from the .d12's atom lines, which
  hold the asymmetric unit only: TiPbO3 was stored as TiPbO2, TiO (space group
  189, 3 Ti + 3 O in the cell) as Ti2O, and a material with no .d12 beside its
  output as "Unknown". The formula is now the reduced formula of the cell
  CRYSTAL prints (a molecule's whole formula), read with the same structure
  reader as the GUI's structure view, the cell formula is kept in the
  material's metadata (`cell_formula`), and the dimensionality is MOLECULE,
  POLYMER, SLAB or CRYSTAL as the output says. A deck is only the fallback, for
  an output with no geometry, and is expanded by its space group first. In an
  existing database the next build corrects a formula MACE took from a deck's
  atom lines and a CRYSTAL it wrote for a molecule, polymer or slab; a formula
  set any other way (typed by hand) is left as it is.
- **A database build no longer files properties under materials it has no
  row for, and its summary counts what it did.** With Register on, the build
  still extracted every `.out` it saw: failed runs (which it rightly does not
  register) and MACE's `X_temp.out` copy of a run whose `X.out` sits beside
  it got their properties under a material id taken from the file name, with
  no materials row, so the Database view could not open them (the material
  page answered 404) and an export left them out; the `_temp` copy was also
  registered in place of the run's own output. Such outputs are now listed as
  Skipped (a new class in the preview and in `--dry-run`) and not extracted,
  the populate scan registers `X.out` rather than its copy (with the
  `X_temp.d12` deck), an older record of the copy is matched to `X.out`, and
  an output a build extracts with Register off gets a materials row (formula
  and dimensionality from the output). With Register off a failed or
  unfinished output is still extracted (as `mace analyze --extract-properties`
  without the build options does), under its own materials row; only a build
  that registers skips it. A skipped output's line says why ("a copy of
  X.out", "the same run as ...", "a failed or unfinished run with no
  calculation record"), as `--dry-run` does. Outputs extracted again
  although unchanged (a build without `--skip-unchanged`) are counted as
  "N re-extracted" in the summary, which read "0 new, 0 changed" after
  re-extracting 11. The CLI's last line and the GUI's
  notification are now the same sentence from one function, for example
  "Database updated: 11 new, 0 changed, 0 failed outputs; 8 materials (8
  new); 5 skipped"; the notification used to count files as "new" (11 for a
  folder of 5 materials) and the CLI counted the orphaned ids as materials.
  Rows an earlier build filed for failed runs stay in an existing database
  (a build deletes nothing); they are not shown, as before.
- **A CIF with no `_chemical_formula_sum` gets its formula from its atom
  sites.** The fallback read the word after the `_atom_site_type_symbol`
  header, which is the next loop tag, so such a CIF got the formula
  "_atom_site_fract_x". The atom-site loop is now read row by row (the type
  symbol, else the label; charges such as `O2-` dropped).
- **The Database view's CSV and JSON export keeps text-valued properties.**
  The GUI's export read only the numeric column, so a property stored as text
  (e.g. `electronic_classification`) came out empty, where `mace database
  --action export` wrote it; the GUI's export also kept the large structure
  fields the CLI leaves out, and where two calculations of a material gave
  one property the two exports could pick different values. Both now take
  their values from one function, and a test compares every cell of the two
  CSV files, not only their headers.
- **The Database view finds a calculation's files after the project folder
  was moved or copied.** A database keeps the absolute paths of the folder it
  was built in; after a move (or with a copy opened from another folder) the
  material page said "Not in this folder" for every input and output. When
  the recorded path is not in the served folder, the file is now looked for
  under the database's folder by the end of the recorded path
  (`/old/project/OPT/x.out` -> `OPT/x.out` beside the database), and a bare
  file name under the recorded work folder found the same way. The database
  is not changed.
- **The Create Database dialog's command shows the backup it will run.**
  For a new database the command at the bottom of the dialog left out
  `--backup --keep-backups N` while the build ran with them when Back up the
  database first was ticked (the default), so the copied command was not the
  one that ran. The dialog now sends the tick and the command follows it.
- **Registering a copy of a run whose SLURM job id is already recorded no
  longer leaves a half-made calculation.** The same run in two folders (its
  `.out`, `.d12` and `-<job>.o`) made the second registration stop with
  "UNIQUE constraint failed: calculations.slurm_job_id" after the
  calculation row was written: the row stayed `pending` with no output file
  and the build filed the copy's properties under it. An identical copy
  (same job id, same size and content) is now the same calculation: not
  registered again and not extracted (Skipped); a different output with the
  job id is registered without it, with a warning; and a registration that
  fails part-way takes its row back out. In an existing database the next
  build completes such a left-behind row with its output (no job id); no row
  is deleted.
- **Extracting without Register files a material's outputs under one id,
  the one a registration gives.** Without `--register`, an output's rows went
  under its file name with one suffix stripped: `1_dia_opt_rev1` for the OPT,
  `1_dia_opt_rev1_sp_B3LYP-D3-D3_optimized` for its SP and
  `2_dia2_opt_rev1_freq_B3LYP-D3-D3_optimized` for a FREQ, where `--register`
  (and the workflow) file them under `1_dia` and `2_dia2`. Untracked rows now
  use the same function as the registration. In an existing database, rows
  an earlier untracked extraction filed under the old ids stay where they are
  (nothing is deleted); a new extraction writes under the new id.
- **Two different structures whose outputs have the same name in different
  folders are two materials.** `A/mat_opt.out` (diamond) and `B/mat_opt.out`
  (TiO) both map to the material id "mat", so a database build (CLI or GUI)
  filed both runs under one material. When a new calculation's structure
  clearly differs from the material its id names (another reduced formula,
  or the same formula in another space group, read from the outputs), it now
  gets the id plus its folder, as Batch Setup names same-name parents
  ("mat_B"; a short hash of the folder is added if that id holds yet another
  structure), and the build says so. The same structure in another folder,
  such as a copied project, stays the same material. A calculation already
  recorded keeps its material: rows an earlier build merged stay where they
  are.
- **`mace submit` lists MSU HPCC's node options only on MSU HPCC.** The
  help of every cluster showed `--exclude-amd20` and `--exclude-mendoza`.
  Where MSU HPCC's node choices do not apply (another SLURM cluster), the
  help no longer lists them, and `--exclude-amd20` is still accepted but
  warns and excludes nothing, as `--exclude-mendoza` already did. On MSU
  HPCC the help and the job scripts are unchanged.
- **No developer machine paths in code that runs for users.**
  `setup_mace.py --update-templates` looked for (and would have rewritten)
  one developer's checkout path in the job-script templates; the templates
  find `MACE_HOME` at run time, so it now only checks that they are there.
  The unused `code/OldSLURMTemplates/submitcrystal23_env_aware.sh` names a
  placeholder instead of that path. A test keeps such paths out.
- **Setup no longer answers a CLI question it does not know.** Calculation
  Setup (and Batch Setup) runs `mace convert`, `opt2d12` and `opt2d3` and
  answers their questions; a question no answer named got Enter, the CLI's
  default. So a reworded prompt turned a GUI answer into a default without
  notice, and the deck changed. Enter now goes only to the questions Setup
  knows are meant to keep their default; any other question stops Setup
  with "did not ask what Setup expected" and quotes it. A question with no
  default to keep (opt2d3's custom band "Path:", for one) stops the same
  way instead of being sent empty answers. Choosing an LDA functional (VBH)
  in Setup now sets it; the question went unrecognized and SVWN was kept. A
  new test runs every Setup route through the real CLI and fails on any
  question nothing matched.
- **`mace gui --slurm` leaves no tunnel behind when it is killed.** The ssh
  tunnel to the job's node runs in a process group of its own, so killing
  the session with SIGKILL (`kill -9`, an out-of-memory kill) skipped its
  cleanup: on Linux only the ssh itself was told to stop, and only when the
  tunnel was opened from the main thread; an ssh wrapper's other processes
  (a ProxyCommand, for one) kept running, and on other systems nothing
  stopped. The tunnel now runs under a small guard that ends its whole
  process group within a second of the session's death, from any thread
  and on any POSIX system.
- **The Jobs table's header no longer lets rows show above it.** Scrolled,
  the sticky header stopped at the panel's top padding, so a strip of rows
  stayed visible above it, and its bottom line scrolled away with the
  first row. The header now sticks to the panel's very top, keeps its line,
  takes the theme's surface color (light, dark or any theme built on the
  tokens) and paints above the rows, the pinned actions column too, while
  staying below menus.
- **The Explorer lists new files without a reload.** A file that appeared
  in the folder from outside the GUI (a job writing its `.out`, a copy from
  a shell) showed only after reloading the page, or for a page with an open
  document, after switching back to it. The server now notices a file added
  to or removed from any folder the Explorer lists within about 2 seconds,
  with one stat of each folder (up to 500 folders, within the Explorer's
  depth; no file is read), and the page lists the folder again. Polling
  rather than inotify, so jobs writing from other nodes of a cluster's
  shared filesystem are seen too.
- **A lattice vector of 40 Å or longer gets one k-point, not 12.**
  The k-point rule gives each direction the smallest shrinking factor k
  with 40 < k·L < 80 Å, but its search started at k = 2, so a vector that
  already reaches 40 Å never matched and fell back to 12: a cluster in a
  44 × 44 × 48 Å box (`mace convert`, an `opt2d12` deck without a parent
  SHRINK, the workflow dummy files) was written with `SHRINK 0 24 /
  12 12 12`. Such a vector now gets k = 1, and the factor never grows with
  the length. In the test corpus 131 of 261 CIFs, all molecules or
  clusters in a vacuum box, change from `0 24 / 12 12 12` to `0 2 / 1 1 1`
  when converted as CRYSTAL; every deck of a cell under 40 Å is
  byte-identical. The dimensionality is not changed for you: convert such a
  structure as MOLECULE to drop the periodic images altogether.
- **The completion checker, the recovery detector and the queue manager
  now agree on why a run failed.** Each had its own error patterns:
  the completion checker had no OOM or Fermi patterns and filed an OOM kill
  (`KILLED BY SIGNAL: 9`) and a diverged SCF (`ERROR **** ZERO **** FERMI
  ENERGY NOT IN INTERVAL`) as "Segmentation fault/runtime error"; the
  detector took the first matching line, so mpirun's BAD TERMINATION banner
  printed above `KILLED BY SIGNAL: 9` made an OOM kill a `system_error`
  with no recovery, and it called a NEIGHB stop (atoms too close) a basis
  set linear dependence. All three now read one table
  (`mace/utils/crystal_errors.py`) in one priority order: an OOM kill
  first, then CRYSTAL's own errors, then the generic MPI/SLURM lines. On
  the 707 corpus outputs, the 4 failed runs now classify the same way
  everywhere (OOM kill and segfault-then-kill: memory; Fermi stop: SCF
  convergence; NEIGHB: geometry), and the other 703 classify as before.
  The detector now reports the queue manager's error type names
  (`convergence_error`, `timeout_error`, `disk_space_error`,
  `geometry_error`; older names stored in the database are still mapped),
  `ANISOTROPIC SHRINKING FACTOR` now reaches the SHRINK recovery, and an
  error with no automatic recovery says why.
- **`mace opt2d3` takes the output's own wavefunction and no longer lets
  two outputs share a deck name.** `X_opt_sp.out` is named `X_opt_*`, and
  the wavefunction search tried `fort.9` and `X_opt.f9` (the
  optimization's) before `X_opt_sp.f9`, so its BAND/DOSS deck could run on
  the wrong wavefunction; the output's own `.f9`/`.f98` is now tried first.
  `X.out` and `X_sp.out` side by side both wrote `X_band.d3` (and
  `X_band.f9`), the second over the first (the `X_sp`/`X_opt` pair was
  already kept apart); and `X_opt_sp.out` took the `X_opt_*` name that
  `X_opt.out` keeps when it collides. Beside another output with (or
  making) the same name, each output keeps its whole name; alone, the name
  is as before.
- **The static k-path of a C-centered orthorhombic cell is in CRYSTAL's
  basis and for that cell.** With `--static-kpath` (or `MACE_STATIC_KPATH=1`)
  every C-centered orthorhombic cell got SeeK-path's oC1 path ("oS1") with
  the numbers SeeK-path writes in its own standard cell and a C₀/Σ₀
  parameter for some other cell, behind a warning. Read in CRYSTAL's
  primitive basis those points name other points and can lie outside the
  first Brillouin zone. The variant is now SeeK-path's (oC1 when a ≤ b,
  else oC2; oC1 for the groups that do not tell a from b, as spglib
  standardizes them), and its points are evaluated for the cell and moved
  to CRYSTAL's basis, as for the other centered lattices: the static deck
  is the deck the seekpath library writes. The oC2 entries' labels now
  name their segments. A corpus test checks that every point of the path
  opt2d3 writes, library and static route, lies in the first zone of the
  cell CRYSTAL runs. (BAND decks written before 1.1.4 also had the library
  route's points in SeeK-path's cell, for any lattice whose standard cell
  differs from CRYSTAL's, graphite AB slip's Y, F₀ and Δ₀ among them; 1.1.4
  fixed that route: write such decks again.)
- **The band + DOS plot's legends no longer cover the data.** One legend
  spanned both panels in two rows inside the plot, over the top bands, the
  y tick labels and the DOS curves, and listed every projection twice
  (↑ and ↓). The band legend (α/β, or "α = β (non-magnetic)") now sits
  above the band panel and the DOS legend to the right of the DOS panel, in
  margins sized to the legends as drawn at any window size and UI scale
  (PNG/SVG exports too); each projection is listed once, with one spin key
  ("↑ solid, right", "↓ dotted, left") for a spin-polarized DOS. The
  subtitle is one short line, the rest of its guidance in a help tooltip.
  `mace plotting --band/--dos` (and so the Publication Figure) puts its
  legend right of the axes and their labels, the figure widening when it
  needs the room, the axes keeping their size so band and DOS figures still
  line up; the DOS band-gap note heads the legend instead of a box over the
  curves.
- GUI split view: when a document was slow to open to the side and you
  moved the focus to the left group meanwhile, the right group took the
  focus (and the Inspector) back once the document was in. The focus now
  stays where you put it.
- GUI: dragging a document tab selected the tab text. In Chromium, the next
  drag from that tab then started the browser's own drag, which canceled
  the drag onto the right half that splits the editor. Tabs no longer
  select text or start a native drag.
- **A task started as the GUI stops no longer starts a worker.** When the
  first pool task was dispatched while the server was stopping, it built a
  fresh process pool and started a worker the exiting server then left half
  started. The stop now marks the tasks stopping first; a pool is never
  built after that and a new task is refused ("The server is stopping.").
- **A slab compared with its own CIF no longer shows a wrapped atom as a
  move.** Two ends that differ in periodicity were compared in Cartesian
  coordinates with no periodic image at all, so an atom wrapped by +a in
  one of them showed up to 7 Å of displacement (and RMSD). Along the axes
  periodic in both ends each atom is now taken at its nearest image.
- **`mace gui connect` takes a literal absolute path under your home
  folder.** A path under this computer's home folder was always sent as
  `~/...`, so a node that has the very same absolute path (a shared file
  system mounted at the same place) could not be given it. A leading `//`
  now marks a literal path (`--dir //home/you/runs` is sent as
  `/home/you/runs`, never rewritten); the bash and PowerShell connect scripts
  do the same, and docs/ssh-setup.md says so.
- **GUI: a click on an IR or Raman peak opens that peak's mode at any UI
  scale.** Above 100 % the click was measured in screen px against the
  plot's own px, so it opened the mode of a marker up and to the left of
  the pointer (or none).
- **GUI: menus, a plot's Units/Export menus and Plot Options, and the
  periodic table follow the UI scale.** They open in a layer outside the
  zoomed window shell, so above 100 % they stayed at 100 % (the plot's menus
  had been scaled before they moved there). The layer now takes the UI
  scale; each still opens next to its button and flips to stay inside the
  window.
- **GUI: the Compare view of an optimization fits a 1280x800 window again.**
  Its longer legend (the arrows' scale and the cell's change, each on a row
  of its own) and a 240 px floor under the 3D view made the tab scroll by
  about 90 px at 100 % UI scale (over 200 px at 110 %), hiding the Frame
  slider and Edit This Step. The legend is now one wrapping line with the
  cell's change cut to one line (its whole text as the tooltip), the
  toolbar is tighter, and the 3D view gives way first, down to 150 px. At
  110 % the tab may still scroll a little at that window size; the Frame
  slider and Edit This Step are reached by scrolling it.
- **GUI: Run Analysis' Cell plot keeps its data area at high UI scale.** At
  125 % in a 900 px window, the legend's eight entries became one entry per
  row and then moved to a column right of the volume axis. That left the
  plots 86 x 220 px of a 463 x 300 px figure (seen with plotly 7.1). Plotly
  wraps a legend that does not fit on one row into a grid as wide as its
  widest entry, here the FINALRUN restart key. Each entry is now its own legend group, so the rows wrap as wide as
  the entries are: four rows above the plot, and the plots take 265 x 112 px.
  The legend fit also judges rows at the right margin they will have, not
  the wider one a column left behind.
- **GUI: the Submit dialog's site details pass the `dlitem` accessibility
  check.** Each term and value sat in a `<div>` inside the `<dl>`, which
  axe-core (as bundled with axe-selenium-python) reports as a serious
  violation. The `<dt>`/`<dd>` pairs are now direct children of the `<dl>`,
  which is the two-column grid itself. No other GUI markup uses `<dt>`/`<dd>`.

#### Testing

- A symlinked `test/` corpus is ignored by git (`/test` in `.gitignore`).
- The GUI database-build browser tests (`tests/gui/test_db_build_e2e.py`)
  pass alone and in any order; each builds the database it needs.
- The database-build CLI tests (`tests/test_db_build_cli.py`) compare
  against the base tree knowing that the doubled geometry keys
  (`final_final_*`, `initial_initial_*`) are now stored once under their
  single prefix. They run only with the `test/` corpus, so CI never saw
  them fail.
- The corpus deck test (`test_every_corpus_deck_opens_or_says_why`)
  accepts a SLAB, POLYMER or MOLECULE deck that now opens the `.out` of
  its run, and checks that the `.out` it names exists.
- `tests/fake_slurm.py`'s sacct cuts the State column as SLURM's does, and
  its fake jobs no longer leave a GUI server running.
- **No plot's legend, label or note covers its data any more.** The same
  rule now holds for every plot, GUI and CLI. The IR/Raman spectra drew
  their legend in two rows over the curves and the peak wavenumbers over
  the peaks: the legend is now a column right of the plot and the peak
  labels sit on an axis above it (a weaker peak too close to a stronger one
  goes unlabeled). Run Analysis wrote the thresholds, TOLDEE, SCF
  MAXCYCLE, the FINALRUN restarts and the reason the optimization stopped
  as text on the plot; each is now a legend entry with its line style.
  Transport and Compare Convergence legends sit above the plot. A legend
  too tall for the pane moves to a scrolling column, and the margins follow
  the legends at any window size and UI scale. The 2D map's corner labels
  stay inside the plane, clear of the tick labels, and every plot's
  subtitle is one line, its full text in the help tooltip. `mace plotting
  --ir/--raman` and the DOS's band-edge composition notes moved their
  legend and notes right of the axes too.
- **The GUI's Submit preview of a properties (.d3) job matches the real
  submit again.** The preview copies a folder into a scratch mirror with an
  empty stand-in for each .f9, and since `mace submit` refuses a .d3 whose
  .f9 is empty, the preview reported "b.f9 is empty ... Not submitted" for
  a job the real submit sends. The stand-in now keeps the real .f9 empty or
  not, so the preview refuses exactly what the real run refuses.
- **A job recovered from an SCF error keeps the resources set in its job
  script.** Recovery writes a fixed `*_recovery_*` deck and generated that
  deck's job script from the template, so the ntasks, memory, walltime,
  partition, exclude and account changed in the original `<job>.sh` were
  lost on resubmission. The new script now takes the original's `#SBATCH`
  resource lines (job name and output stay the recovery deck's); an
  out-of-memory recovery still raises the memory from the value set there.
  When the original is not a job script MACE can read, the template's
  resources are used and one line says so.
- **The GUI's Setup shows the wavefunction opt2d3 copies.** Since opt2d3
  looks for the output's own `<stem>.f9` first, and names an output's files
  after its whole stem when another output beside it has the same name, the
  Setup panel could name a different .f9 (`X.f9` for `X_sp.out`) than the
  command it prints would copy. It now follows the same search.
- The mode view's size test (`tests/gui/test_freq_view_size_e2e.py`) also
  plays in a headless Chromium that never gives the page focus (Chrome for
  Testing 140).

### The 1.1.5 preview (2026-10-08)

Everything since 1.1.4. New: **the MACE GUI (`mace gui`)**, the folder's
structures, optimizations, plots and `materials.db` in your browser, with a
structure editor, builders and Calculation Setup that saves the JSON the CLI
reads, on your machine or on a cluster node through an ssh tunnel; pre-optimized
starting geometries (`mace preopt`, `mace mlip`; CRYSTAL still optimizes); a new
logo; charged systems and ion clusters (fragments found
by connectivity, CHEMOD/DOPING/spin planned for you, per-fragment Mulliken
charges), `mace defects` (defect deck sets and formation energies, with the 3D
charged-cell offset and image-charge corrections measured on CRYSTAL23),
`mace phonopy` (finite-displacement phonons through phonopy 4.x), SLURM job
arrays for many decks at once (`mace submit --array`, `mace workflow --array`),
and one basis file per family with an opt-in TZVP-REV2 2022 update and the SOC
basis records.
**Band paths from an OPT parent now use the optimized cell** (they used the
initial cell), static band paths compute their lattice-dependent points for the
cell, and long-axis cells keep the band-path ISS at most 999; regenerate BAND
decks made from OPT parents. Also fixed: the bundled Pu basis record, the BAND
gap of doped runs, ECP Mulliken net charges, odd-electron and charged-parent
decks, 1.1.1 plans' functional names, piped answers to interactive runs, and
several menu and job-script fixes. Workflow BAND steps now write the deck
opt2d3 writes for the same choices (NSUB 1000; a default step is opt2d3's
Enter-through label path), opt2d12 children of a
SUPERCEL/SUPERCON parent are the supercell in P1, and the bundled La-Lu and
Ac-Es basis records are neutral. Several of these change generated decks -
see Fixed below. Coming from 1.1.1-1.1.4, read Upgrading first.

### Upgrading from 1.1.1-1.1.4

- **Refresh the band gaps of existing databases.** Earlier versions could
  store `indirect_band_gap`, `direct_band_gap` and `band_gap_type` from an
  earlier SCF cycle (cycle 0 of an SP) instead of the converged one, a
  `band_gap` from the last gapped cycle of a run that ended conducting, and,
  for a spin-polarized run, one channel's gap instead of the fundamental gap
  across both channels (see Fixed). Run `mace analyze --extract-properties
  <folder> --db-path <materials.db>` again on the folders of a database to
  replace them; the rows of an extraction are rewritten, so a stale gap is
  removed.
- **What to install.** seekpath 2.1 or newer is now required; everything
  else new is optional (phonopy for `mace phonopy`, xtb and an ML Python
  environment for `mace preopt` and Clean, a browser on your computer for the
  GUI). No shell startup file is needed: every new setting lives in an
  optional file under `~/.config/mace/` or an optional environment variable.
  INSTALLATION.md, "What MACE needs", lists each requirement, how MACE finds
  it and what changed since 1.1.4, including every new environment variable.
- **`mace --help` lists the commands in groups.** The usage line and the
  positional entry now read `COMMAND` instead of listing every command; a
  mistyped command's error now reads `argument COMMAND: invalid choice: 'x'
  ...` (was `argument command: ...`; the `invalid choice: 'x'` part and exit
  code 2 are unchanged). `mace help` (an error before) now prints the help;
  `mace help gui` prints the GUI group, not `mace gui --help`. No command,
  option or per-command help changed.
- **`mace cluster` is a new command; no existing command changes.** It keeps a
  small cache in `~/.cache/mace/cluster/<cluster>/` (about 20 files, counted
  against a home file quota) and reads optional `[cluster]`, `[quota]`,
  `[scan]` and `[devnodes]` tables of `~/.config/mace/site.toml`. Once a day
  it looks up a `quota` alias in your login profile (`bash -lc`, 20 s at most).
  With the GUI open on a cluster it asks SLURM for your jobs once per
  `cluster.pollSeconds` (60 s) while a cluster view is visible or a job of
  the folder is queued.
- **Site settings for job scripts.** With no `~/.config/mace/site.toml` and
  no `MACE_SLURM_*`/`MACE_CRYSTAL_MODULE` in the environment, every job script
  keeps its bytes on MSU HPCC for a member of `mendoza_q`, and wherever SLURM
  and modules cannot be asked (a workstation); a `site.toml` written by `mace
  site --init` changes nothing until you uncomment a line. On any other
  cluster the built-in values are checked first: an account you are not a
  member of is left out (SLURM charges your default account), Python modules
  that do not load are replaced by the Python that runs MACE, the completion
  step's `--max-jobs/--reserve` follow your MaxSubmitJobs, and the default
  walltime is lowered to your partition's MaxTime; MACE says each once, and
  `mace site` lists them. MSU's development-node names and node-exclusion
  choices appear only on MSU HPCC. If the CRYSTAL module MACE was built for
  is not available, job scripts now load the best CRYSTAL 23.x module that has
  Pcrystal and Pproperties (it used to fail with `bin/Pcrystal: No such file
  or directory`), a lower-case `crystal/...` modulefile too; a notice and a
  `# MACE:` line in the script say so. MACE
  never switches to another CRYSTAL major version on its own: set
  `crystal_maximum` (or `crystal`) in `~/.config/mace/site.toml` to allow one.
  Pin a module with `MACE_CRYSTAL_MODULE=<module>`, or keep the old line with
  `MACE_CRYSTAL_MODULE=none`. An invalid value in the file or in those
  variables now stops generation with exit code 2 instead of writing a broken
  script. Completion callbacks reuse the module their parent job loaded and
  never probe modules.
- **Site settings need Python 3.11 to be read.** On an older Python with a
  site settings file present, MACE now stops with exit code 2 (it ignored the
  file and wrote the built-in values); MACE already requires 3.11. A
  `~/.config/mace/site.toml` that group or others can write gets a warning
  (its values still apply); `MACE_SITE_CONFIG=none` now also ignores group
  files. A `[resources]`, `[mpi]`, `[paths]` or `[crystal]` table you put in
  site.toml by hand earlier ("unknown keys ignored") now applies.
- **`mace run` off MSU HPCC is no longer capped at 1h55m per deck** where the
  node sets no CPU-time limit (`ulimit -t`); the 30-minute default per deck
  stays. On MSU HPCC the cap is unchanged; `[local_run] max_time` sets it.
- **Workflows on a cluster with a MaxSubmitJobs below 1000** get queue limits
  that fit it at plan time (`--max-jobs 190 --reserve 10` for 200), said once.
- **Workflows planned before you set an account or modules in site.toml keep
  the account and module stored in their plan** (`workflow_configs/*.json`),
  including plans made by MACE 1.1.4, which store `mendoza_q` explicitly. Plan
  again to use the new settings. The planner's account prompt now defaults to
  the site account. A quick-start plan without a stored account (1.1.4's
  `mace submit --progress`) gets the site account when its steps are built.
- **Submitting from the GUI writes only what `mace submit` writes**, plus, for
  a tracked submit, one backup of the folder's `materials.db` in `backups/`
  (the newest three are kept) and File History copies of the files it
  replaces. Batch Setup writes a `batch_*/` folder only when you click
  Write. Jobs the GUI submits get the environment `mace gui` was started
  with, as from that shell.

- **`mace gui` is new; nothing else changes.** It needs no new packages: it
  uses ase, spglib and plotly from `requirements.txt`, and shows an install
  hint if your install is missing one. Plain `mace` commands do not load it.
- **It writes only what docs/gui.md lists:** files you save in `--dir`
  (structures, CIF, settings JSON, Calculation Setup's files and the decks you
  ask for), `~/.config/mace/gui.json`, `~/.cache/mace/gui`, temporary files
  under `$TMPDIR` (removed at exit), a 0600 state file holding its token while
  it runs (`$XDG_RUNTIME_DIR/mace-gui-<port>.json`, removed at exit), and,
  only when you use them, `~/.config/mace/connect.toml` (`mace gui connect`
  profiles) and `~/.cache/mace/modules.json` (the xtb module search).
  `materials.db` is opened read-only unless you run Create or Update Database
  from a Folder (below); no schema changes.
- **It listens only on 127.0.0.1.** Another address needs `--host` together
  with `--insecure-network`, because the token then travels unencrypted; the
  ssh tunnel it prints is the supported way to reach it from a laptop. The
  token is random unless you set one (`MACE_GUI_TOKEN` or `--token`), which
  must be at least 16 characters, each a letter, a digit or `. _ ~ -`.
- **Choose your own port on shared nodes** (`export MACE_GUI_PORT=8xxx`):
  browser drafts are kept per port (everything else in the GUI profile follows
  you to any port).
- **GUI defaults to GPU 0** for its GPU features (none yet) and for
  `--open --gpu`'s help; a pre-release GUI's stored GPU 1 falls back to GPU 0
  once: pick it again in Settings › Advanced or set `MACE_GUI_GPU=1`. Shift+A,
  Shift+P and the Boundary Atoms checkbox now change the open document only
  (the defaults stay in Settings › Viewport). A pre-release GUI's
  `gui.json` becomes the version-2 profile on its first save (a copy is kept
  as `gui.json.v1.bak`); a pre-release GUI writing it afterwards keeps only the
  settings.
- **The printed link signs in once** (`?login=`): the same URL from the
  browser's history signs nobody in. `mace gui login-url` prints a new link,
  and the sign-in page takes the token; the token works only there and in an
  `X-Mace-Token` header, never in a URL or a cookie. A pre-release `?token=`
  link or bookmark shows the sign-in page. A session ends after 12 hours
  without keyboard or mouse input (Settings › Server › Sign out after: Never
  restores the old behavior); tasks are not affected. When stdout is not a
  terminal, the token is in the state file (`.json`, not the earlier `.url`
  file): read `base` from it and use `mace gui login-url`.
- **`mace gui --open` no longer starts a browser on an ssh node without a
  display** (a text browser would take over the terminal); it says so.
- **MACE GUI never reads credential or secret files** (`.ssh/...`,
  `.config/gh/...`, `.config/gcloud/...`, `.netrc`, `.gnupg`, `.aws`,
  `.azure`, `.kube`, `.docker`, `.git-credentials`, `.pgpass`, `.pypirc`,
  `.npmrc`, `.vault-token`, `.env` and `.env.*`, shell and interpreter
  histories, ssh private keys `id_rsa`/`id_ed25519`/...), even when it serves
  your home folder: they are not listed and show as "hidden for safety". It
  never writes into a hidden folder.
- **xtb may now be found through your cluster's module system** where GFN-FF
  said "not found": when xtb is not on PATH, MACE loads the newest xtb module
  6.7 or newer for xtb's own process (`MACE_XTB` still wins;
  `MACE_XTB_MODULE=<module>` pins one, `MACE_XTB_MODULE=none` turns the search
  off). The wrapper of the earlier HPCC notes keeps working.
- **New environment variables:** `MACE_GUI_ROOTS`, `MACE_GUI_MANAGED_TIMEOUT`,
  `MACE_GUI_MANAGED_GRACE`, `MACE_GUI_SESSION_IDLE_HOURS`,
  `MACE_GUI_SESSION_MAX_DAYS`, `MACE_GUI_IDLE_STOP_HOURS` and
  `MACE_XTB_MODULE`; new gui.json keys
  `session.idleHours`, `session.maxDays` and `server.idleStopHours`.
- **The README header is now an SVG logo;** the ANSI banner in the terminal is
  unchanged.
- **`mace preopt` and `mace mlip` are new.** xtb and the ML environment are
  optional and external; nothing new is required. `mace mlip fetch` is the
  only MACE command that downloads; the weights go to
  `$XDG_DATA_HOME/mace-tool/mlip/` (or `MACE_MLIP_DIR`), apart from
  mace-torch's own `~/.cache/mace`. A pre-optimized geometry is a starting
  point only: run a CRYSTAL OPT from it before SP/FREQ/BAND/DOSS.
  `mace preopt` refuses a .d12 whose records edit its geometry (SUPERCEL,
  ATOMREMO, ATOMSUBS, GHOSTS, ...): pre-optimize the expanded structure (the
  .out of a run, or a CIF exported from it).
- **A CIF from `mace preopt`** (or saved from the GUI after a GFN-FF/ML
  Clean) carries one `# mace-preopt:` comment line; every other save is
  unchanged. `mace convert` prints one stderr warning for such a CIF when the
  deck is not an OPT; its prompts, defaults and decks are unchanged.
- **`mace gui` checks in the background at start what Clean can offer:** a
  short `xtb --version` when xtb is found, and an import probe of the ML
  interpreter only when one is recorded (up to 20 s, cached for 7 days in
  `$XDG_CACHE_HOME/mace/preopt/`). Startup does not wait for it. Its
  temporary files, and those of every GFN-FF/ML run, go under
  `<tmp>/mace-preopt-<uid>/`, which stays as an empty directory.

- **Install seekpath 2.1 or newer; it is now required** (`pip install -r
  requirements.txt`, or `pip install --upgrade seekpath`). seekpath 2.0.x
  lacked the rotation matrix the CRYSTAL-basis path needs and silently gave
  the static path; it now counts as missing. Without it, a SeeK-path band path of a 3D cell
  (opt2d3 format 4, a configuration or plan step with `seekpath_full`,
  including Basic and quick-start BAND steps planned before 1.1.5 that stored
  the SeeK-path format) and an opt2d12 SeeK-path phonon dispersion now stop
  with the install command and no deck, where they used to write the static
  HPKOT table path with a note. On MSU HPCC the workflow callback generates
  decks with the module Python, so install it there: on a dev node (e.g.
  `ssh dev-amd20`), `module load Python/3.11.3-GCCcore-12.3.0
  Python-bundle-PyPI/2023.06-GCCcore-12.3.0`, then `pip install --user
  seekpath` (INSTALLATION.md, "HPC / SLURM clusters"). To keep the static
  path, pass `--static-kpath` to `mace opt2d3` / `mace opt2d12`, or set
  `MACE_STATIC_KPATH=1` (for a workflow, in the environment its jobs
  inherit). Slab and polymer paths, the default label path and the k-point
  vector, literature and custom paths are unaffected.
- **Workflows planned before 1.1.2 produce mixed decks.** The plan's SP
  basis, tolerance and functional overrides and its FREQ settings
  (tolerances, NUMDERIV, IR/Raman) now apply, but only to steps generated
  after the upgrade. Finish such workflows on the old version or re-plan
  them.
- **1.1.1 plans with a custom functional** stored prose names (HSEsol-3C,
  HF-3C, M06-2X, HF, ...). They are now rewritten to the CRYSTAL23 keyword
  when the plan is loaded, with a warning. A -D3 suffix CRYSTAL23 has no
  parameters for is dropped, and an unknown name stops that step. Nothing to
  do unless a step is refused; then re-plan it.
- **`workflow_scripts/` is a snapshot** taken when the workflow is planned.
  A template copied before 1.1.3 that the plan names is now rebuilt from the
  plan (current generator, the plan's resources and directives) when the
  engine uses it; the old copy is kept as `<name>.pre-1.1.3`. A template the
  plan does not name is left alone, with a warning: re-plan, or copy the
  current `mace/submission/submitcrystal23.sh` and `submit_prop.sh` into it,
  to get the empty-`$SCRATCH` guard and `.f20` staging.
- **`mace submit` reuses existing `<job>.sh` files.** Scripts generated
  before 1.1.3 lack the scratch guard and GUESSP staging; regenerate them
  with `mace submit --overwrite-sh` (MACE now warns when it reuses one).
- **Job scripts and `workflow_scripts/` copies written by 1.1.3-1.1.4 are
  reused without a warning** and lack this release's job-script changes:
  two-component GUESSP handling (a 2c job's own `.f9` is no longer staged as
  fort.20), keeping a hand-staged `fort.20`, staging `<job>.ext` as fort.34
  (`mace phonopy` decks) and the `.mace_scratch` cleanup. For TWOCOMPON
  GUESSP restarts, hand-staged densities and phonopy decks, regenerate them
  with `mace submit --overwrite-sh`, or re-plan the workflow.
- **GUESSP from a hand-staged density** can go next to the deck as
  `<job>.f20`, or into the scratch directory as `fort.20`.
- **`<submit dir>/.mace_scratch` is now removed** after a run that ended
  normally. Do not keep files of your own there.
- **Piped answer files must be regenerated.** opt2d12 now asks for the
  integration grid, asks "Keep the basis set from the original D12? [Y/n]"
  before the basis menus when the parent deck has an external (EXTERNAL)
  basis and the functional is not a 3c method (the menus follow only on
  "n"; an internal-basis parent, a 3c functional and --shared-settings get
  the basis menus as before, with no new question), takes LEVSHIFT as one "LEVSHIFT ISHIFT
  ILOCK" answer (was value, then cycles; a single value is now asked again),
  and asks for the MAXTRADIUS value and the HISTDIIS size. opt2d3 ECHG
  offers order 0-1 (was 0-2) and adds "Number of points along the B-A
  segment"; a `--config-file` run without a terminal needs
  `map_points`/`map_coord_type` in the config. The planner's SP "Use tight
  convergence?" and OPT "Use tighter convergence?" questions are 0-3 level
  menus (y/yes and n/no are still taken, with a note). Shifted answers can
  land in other questions. Three invalid answers in a row to any question
  now stop a piped run, and a piped opt2d12 run lists every setting that
  differs from the parent deck, but a shifted answer that is valid for the
  question it lands on cannot be caught; use `--save-options` and
  `--config-file` instead of piping.
- **Planner and quick-start FREQ steps no longer write NUMDERIV 2.** New
  plans use CRYSTAL's default; plans saved before 1.1.2 keep 2. Set NUMDERIV
  2 to compare with older runs.
- **FREQ children of a FREQ parent with IR/Raman intensities.** A piped
  opt2d12 answer file for such a child (the parent's FREQCALC block has
  intensity or spectrum settings) now meets "Select template (0-8) [0]": a
  blank answer keeps the parent's settings (was Basic), "1" still picks
  Basic, and the questions that followed the template are not asked after
  "0". A parent with only NUMDERIV gets the menu as before. In the planner's
  Advanced FREQ level, a blank "Select calculation type" now keeps the
  parent's intensities ("1" is an explicit none).
- **Planner phonon dispersion steps.** "Use Fourier interpolation
  (INTERPHESS)?" now defaults to no (blank was yes), and a band structure
  step stores opt2d12's automatic BANDS path. Plans saved before 1.1.5 keep
  the INTERPHESS 2 2 2 and the deck with no BANDS path they stored; re-plan
  such steps.
- **opt2d12 templates saved by 1.1.1** do not record a "no" to MAXTRADIUS or
  SPINLOCK, so they now pick up the parent's values. Re-save the template
  if that is not wanted.
- **Re-organizing sorts previously misfiled SP/FREQ outputs** into
  `completesp/` and `completefreq/` (1.1.1 put them in `complete/`).
  The same scan corrects the `calc_type` of a record an older MACE typed
  from its file name (an SP named `*_OPT_*` recorded as OPT); workflow types
  (OPT2, SP2, ...) are left as they are, and `calc_id` keeps its old name.
- **`mace/database/utils/populate_completed_jobs.py` was removed.** Use
  `mace/database/populate_completed_jobs.py`.
- **Stale property rows.** Re-extracting a calculation now removes the rows
  it no longer produces (1.1.1's band fields on DOSS runs, optimization rows
  on OPTGEOM-titled SP runs, doped BAND gaps). Rows stored without a
  calc_id cannot be attributed to one output: `mace analyze
  --extract-properties` removes those of a material when it re-extracted
  every output of that material it can see. With `--material-id`, or when
  `--filter-type`/`--calc-type` left one of the material's outputs out, they
  are kept; rebuild the database to clean those.
- **Workflow BAND steps planned before 1.1.5.** Plans store the BAND
  settings they were made with: a planner BAND step keeps the NSUB 10000 it
  stored (new plans and the engine default use opt2d3's 1000), and a step set
  in the planner's Advanced menu keeps keys opt2d3 does not read ("labels"
  writes k-point vectors; literature, SeeK-path and custom paths write a deck
  with no path, NLINE 0). Basic and quick-start BAND steps keep the k-point
  vector or SeeK-path format they stored (new plans and the engine default
  write opt2d3's Enter-through label path), and Basic, Advanced and
  quick-start FREQ steps keep the Very tight tolerances they stored, which
  replace a FREQ parent's own. Re-plan such BAND and FREQ steps.
- **Regenerate opt2d12 children of SUPERCEL/SUPERCON parents** (e.g. defect
  supercells). They were the host's space group with the supercell's cell
  and asymmetric atoms, not the parent's crystal.
- **Regenerate decks with La-Lu on the bundled triplezeta/doublezeta records,
  or Ac-Es on any bundled family.** Their shell charges did not add up to a
  neutral atom, and CRYSTAL stopped with INPBAS "UNIT CELL NOT NEUTRAL".
- **Basis sets are one file per family.** Old `basis_sets/<family>/` paths
  still work, including at the custom-path prompt. Outside tools that read
  the per-element files must use `basis_library.read_record`.
- **Job arrays change nothing unless you ask for them** (`--array`, or a
  plan's `job_arrays` key): without them the job scripts, the sbatch calls and
  the database rows are what 1.1.4 wrote. What does change for everyone:
  - The planner's custom SLURM directive menu no longer has option 5
    (`--array=1-10`), and an `--array`/`-a` directive is refused; the other
    options keep their numbers. A piped answer stream that chose 5 now stops
    as out of step. A plan that holds an `--array` directive has it dropped
    with a warning: it made every job of that step ten copies of one
    material in one scratch directory.
  - Queue counts (`mace manager --status`, the monitor's queue health) count
    each pending task of any job array, yours from other tools included, as
    SLURM counts them against MaxSubmitJobs, so they can be higher than
    before.
  - MACE's own squeue and sacct calls set `SLURM_BITSTR_LEN=0` (in their own
    environment only) so array task lists print in full.
  - `mace run` also refuses a deck that is a queued or running task of a MACE
    job array, as it refuses a same-named job.
  - A database written by 1.1.5 with job array rows (`A_T` job ids) should be
    read by 1.1.5: an older MACE does not expand the pending task lists of
    squeue and keeps such rows as they are.
- **materials.db on a cluster file system uses SQLite's rollback journal.**
  SQLite's WAL mode is not safe when processes on different nodes share a
  database on NFS, GPFS, Lustre or BeeGFS, which is how completion callbacks, <!-- british-ok: Lustre is a file system -->
  the login node and the GUI use it. The first write by 1.1.5 to such a
  database switches it out of WAL when nothing else has it open (the `-wal`
  and `-shm` files go away); on a local disk nothing changes. A 1.1.4 process
  switches it back on its next write, without losing data: upgrade every MACE
  install that writes the same database. On mounts without cluster-wide locks
  (Lustre `localflock`/`noflock`, NFS `nolock`, BeeGFS by default) MACE's <!-- british-ok: Lustre is a file system -->
  writers also take turns through `<db>.mace-writer.lock` and say so once.
  `MACE_DB_JOURNAL=wal|delete` and `MACE_DB_LOCKING=trust|degraded` override
  this; set them in `~/.bashrc` (jobs inherit them) or not at all. FUSE
  mounts count as network file systems too (sshfs, automounted research
  storage, and `fuseblk` disks such as NTFS or exFAT USB drives): a database
  there gets the rollback journal and the writer lock file.
- **A busy database no longer re-runs a completion callback.** A "database is
  locked" error after the callback had submitted a follow-up used to re-run
  the whole callback (without its lock on the plain path), which could submit
  the follow-up twice. Now the job records its own row and leaves the rest to
  the next sweep (`mace manager --callback-mode completion`). Any other error
  raised after a submission no longer falls back to an unlocked re-run either;
  an error before any submission keeps that fallback. A callback that
  waited 60 s for the queue lock also records its own row instead of nothing.
- **`mace analyze --extract-properties` files a tracked calculation's rows
  under that calculation's material.** Rows an earlier extraction filed under
  a material id guessed from the file name are moved (by UPDATE, never
  deleted) on the next extraction, and an "Unknown" placeholder material gets
  its formula and space group. A query by the file-name id for a tracked
  calculation then finds nothing. Untracked outputs keep their file-name ids.
  The new flags `--register`, `--dry-run [--json]`, `--skip-unchanged`,
  `--backup [--keep-backups N]` and `--progress-json` are opt-in; `--backup`
  writes `<db dir>/backups/materials_backup_YYYYMMDD_HHMMSS.db` (and the
  structures.db beside it) and keeps 3.
- **The GUI's energy card now plots point 1 with CRYSTAL's D3/gCP correction**
  (see Fixed); runs with a dispersion or gCP correction show different (correct)
  first steps. Its run cache is rebuilt once.
- **The GUI never writes over outputs and keeps what it replaces.** Save,
  Save As and Calculation Setup refuse a calculation output, a wavefunction, a
  data file, a database, a MACE job script or the deck of a queued job (409,
  with the reason); before any other replace the current version goes to File
  History in `~/.local/state/mace/gui/history/` (up to 500 MB of inputs and
  1000 MB of output copies by default; `MACE_GUI_HISTORY_DIR` moves it). A
  write is refused when that copy cannot be made.
- The Settings "Energy unit" (Units and numbers) is now used by plots.

### Added

- **Two editor groups side by side in the GUI** (View › Editor Groups › Split
  Editor Right, Ctrl+\\; Open to the Side; drag a tab across): any two
  documents, every kind, either group editable; Link Cameras turns two 3D
  views together; a spectrum's peak opens its mode in the other group, and
  Color Density by Potential, Volume Difference and Compare the Two Groups'
  Structures take the other group's document. The Inspector follows the
  focused group and each group has its own bottom panel (its atoms, timeline
  or modes). The split comes back per folder.
- **MACE GUI as a SLURM job: `mace gui --slurm` and `mace gui connect
  --slurm`.** One small batch job (`mace-gui`; 2 CPUs, 4G and 4 hours by
  default, partition/account/QOS/constraint from the flags, the connect
  profile or your site settings, never one cluster's built-in values) runs
  the server on a compute node; MACE waits while it is pending (Ctrl+C
  cancels that job only), forwards a port to the job's node, and reattaches
  to it later. The job ends, and its allocation is released, when the server
  stops: Ctrl+C, Sign Out and Stop Server, 1 hour without use, or 60 s before
  the time limit (warnings at 15 and 5 minutes; the status bar shows the
  job). Every SLURM read goes through the shared rate-limited cache. See
  docs/gui.md#run-it-as-a-slurm-job.
- **The Submit dialog's Site row shows every resolved site value** (job size,
  MPI launch, scratch, QOS, constraint, executables, each with its source) and
  has a **Check** button that runs `mace site check` (sbatch --test-only only).
- **`mace --help` lists the commands in groups** - automated workflows,
  monitoring, manual calculations, results, special systems and structure
  tools, GUI, setup - with a note on which command shows your jobs and a
  Quick start that begins with the GUI and includes `mace site` for a new
  cluster. `mace help GROUP` prints one group and `mace help COMMAND` a
  command's help; docs/cli.md starts with the same groups.
- **`mace cluster`: cluster status and job progress (SLURM), read-only.**
  Nodes by CPU type or partition with free cores, memory and GPUs in the
  partitions your accounts may use; `fit` (where a request could start now)
  and `--predict` (`sbatch --test-only`, nothing submitted); reservations;
  storage and file-count quotas from the site's own tool, lfs, mmlsquota,
  quota or df, warned at 80/90 %; `files`, a throttled scan of where your
  files are with cleanup commands to copy (never deletes); your association
  and QOS limits, use and fairshare, and `--check-submit` advice before a big
  batch; `job ID`, with efficiency only when SLURM measured it, progress and
  a nested ETA (total, stage, inner loop) from the live output for
  optimizations, single points and frequencies (CRYSTAL's stop rules and its
  default FINALRUN restart for optimizations; the IR/Raman CPHF stages and
  FREQINFO.DAT restarts for frequencies, never extrapolated from the central
  point), backtested on the test corpus with family-grouped held-out scores,
  and what happens if it times out; `estimate`, a runtime range and walltime
  suggestion from similar finished runs; `devnodes --pick`. Every query is
  cached and rate-limited (one node query per minute, shared by all your MACE
  windows); standard library only, so it runs on a cluster's bare module
  Python. See docs/cli.md#mace-cluster.
- **The GUI's Cluster view and Job documents** (the same data): Overview,
  Nodes, Will It Start?, Storage (with the scan), Limits and, where a module
  system exists, Software (the CRYSTAL and xtb modules MACE would load) tabs; a Job
  document that follows a running job's progress; a status-bar chip when
  storage is nearly full; optional browser notifications when your jobs
  finish (Settings › Cluster). One server-side poller asks SLURM for your
  jobs, at most once a minute.
- **MACE on any SLURM cluster: the rest of the job script in site.toml, group
  settings, and `mace site check`.** New optional keys change only their own
  lines: the job size (`[resources] ntasks, nodes, cpus_per_task, mem_per_cpu`
  or `mem`, `[resources.properties]` for Pproperties jobs; `mace submit -i`,
  `--walltime` and the planner offer them as defaults), how CRYSTAL starts
  (`[mpi] launcher = "srun"`, `srun_mpi`, `env`), CRYSTAL from a directory
  instead of a module (`[crystal] bin_dir`, `scf = "MPPcrystal"`), `[modules]
  purge = false`, `[slurm] qos`, `constraint` and `extra` directives, a shared
  scratch candidate (`[paths] scratch`, never guessed) and `[local_run]
  max_time`, each with a `MACE_*` variable. Admins and labs can share settings
  in `/etc/mace/site.toml`, `$XDG_CONFIG_DIRS/mace/site.toml` or the files
  `MACE_SITE_GROUP_CONFIG` names; each person's site.toml overrides them per
  key, and a group file others can modify is refused. Values that reach a line
  bash runs are checked to be data only, in the file and again when a
  workflow plan is replayed. `mace site` shows every value with its file (and
  a group file's owner) and whether the job size fits a node (`sinfo`);
  `mace site check` tests account, partition, QOS, job size, CRYSTAL, MPI,
  the completion Python and scratch, and asks `sbatch --test-only` about a
  generated job script. sbatch refusals for QOS, node size, features and time
  limits now get a one-line hint naming the key. With none of the new keys
  set, every job script keeps its bytes. MACE submits with SLURM only; PBS,
  Torque and LSF are planned for MACE 1.2 or later.
- **Site settings for the job scripts MACE generates (account, partition,
  modules), `mace site`, and a CRYSTAL module fallback within the same major
  version.** `~/.config/mace/site.toml` (or `MACE_SLURM_ACCOUNT`,
  `MACE_SLURM_PARTITION`, `MACE_CRYSTAL_MODULE`) sets what `mace submit`,
  `mace run`, job arrays, workflows and completion callbacks write into job
  scripts; `mace site` shows each value and its source, checks the account
  against your SLURM associations, and `--init` writes a commented template.
  `mace run` and `mace preflight` probe the module the scripts load. With
  no setting, MACE works out of the box on any SLURM cluster: it checks the
  built-in account (`sacctmgr`), Python modules (a module probe), queue
  limits (`scontrol show assoc_mgr`) and the partition's MaxTime, caches the
  answers for a day, and writes only what applies; `[queue] max_jobs,
  reserve` set the limits. See docs/cli.md, "Site settings", and
  INSTALLATION.md, "Using MACE on another cluster".
- **Submit, Run on This Node, Jobs and Batch Setup in the GUI.** Submit…
  previews the exact `mace submit` command in a copy of the folder (read-only
  SLURM queries reach the cluster, state changes are only recorded), shows
  the resources, the files it and the jobs will write, the site settings and
  every conflict (a finished output, a deck already queued, an account that
  is not yours), and submits only on its own button; Run on This Node does
  the same with `mace run`. Jobs lists your own jobs (arrays grouped, the
  folder or all), follows them, reports jobs that leave the queue, and
  cancels single jobs and array tasks only. Batch Setup sets up decks for a
  folder's CIFs or for completed runs that need a follow-up, each follow-up
  keeping its parent's settings, and writes a `batch_*/` folder with the
  CLI's settings files, the decks and a `commands.sh` that re-creates them.
  See docs/gui.md, "Submit and Jobs" and "Batch Setup".
- **The MACE GUI: `mace gui [--dir DIR] [--open]`.** A local browser app,
  served by a standard-library server bound to 127.0.0.1 with a session
  token, for the calculations in a folder: an explorer, document tabs, a
  structure viewer and editor with symmetry (Sym/P1, undo, `.bak` on the
  first overwrite, drafts), builders (supercell, slab, point defects,
  transform, symmetrize), Clean Geometry (springs, GFN-FF, ML potentials or
  Auto, run out of process, the spring result kept as the fallback), the
  OPT trajectory before/after, BAND/DOS, IR/Raman and FREQ-mode documents,
  Compare, coordination polyhedra, SVG/PNG export, the `materials.db`
  browser, and Calculation Setup, which asks the CLI's own questions and
  saves the JSON settings file `mace convert`/`opt2d12`/`opt2d3` read (the
  same deck as the manual route). On a cluster it runs on a dev node and
  prints the `ssh -N -J ... -L` line for your laptop (`export
  MACE_GUI_GATEWAY=<login host>` fills in its gateway); the 3D views draw on
  the laptop's GPU. No new dependencies. See docs/gui.md and try
  `examples/gui`.
- **GUI viewer: per-document Range & boundary and Rendering.** Each structure
  document has its own display range (fractional from/to per axis, e.g. Cell
  + 10% = −0.1 to 1.1), boundary atoms, bonded atoms outside the range (one
  shell, or whole discrete molecules; chains, layers and 3D networks are
  found by the rank of their bond cycles and never grown), polyhedra, atom
  size and bond radius, and its own look (presets Default, Flat, Publication
  and Presentation; depth cueing, light strength and direction, ambient
  light, ambient occlusion, outline, background). Settings › Viewport holds
  the defaults, which every document follows until it changes a value; Save
  as Default and Reset per group. View only: nothing reaches decks, CIFs or
  the settings JSON.
- **The GUI profile on the server.** Layout, Recent files, remembered choices
  and each document's view options are kept in `~/.config/mace/gui.json` and
  `gui-docprefs.json` next to it (not only in the browser), so they come back
  on a new tunnel port, in another browser and on another computer sharing
  your home; the first paint uses them too, and a change made just before
  closing the tab is saved. Only unsaved drafts, Zen Mode, plot options and
  the overwrite question stay per browser. Two servers saving at once keep both
  changes (a file lock and a read-back check).
- **GUI: Settings › Advanced exports, imports and resets the whole profile**
  (you choose the parts; Recent files and per-document options are off by
  default when exporting; a reset keeps a copy first, the newest 3), and a
  browser without WebGL gets an explanation in the viewport instead of a blank
  canvas, with the rest of the GUI working.
- **GUI: a way out of Zen Mode** (a chip at the top right, Esc, the viewport
  menu), and the browser tab names the folder ("MgO.cif — project — MACE");
  the menu bar shortens paths under `$SCRATCH`, `$WORK` or `$PSCRATCH` too.
- **CI: a headless browser smoke job** (`gui-smoke`: Firefox and Chromium with
  software WebGL on the example folder), which fails, never skips, without a
  browser.
- **`mace gui connect`: start MACE GUI on a cluster node and open it in your
  computer's browser with one ssh session.** It logs in through the gateway
  (`--hop jump`, `--hop nested` for nodes that accept logins only from the
  login node, or `auto`), starts `mace gui --managed` in the folder you name,
  forwards a free local port and opens a one-time sign-in link; Ctrl+C stops
  the server, and a dropped connection stops it unless GUI tasks still run, in
  which case `mace gui connect` again reattaches. Profiles in
  `~/.config/mace/connect.toml`; it needs only Python 3 and ssh on your
  computer. `scripts/mace-gui-connect.sh` and `scripts/mace-gui-connect.ps1`
  do the same without MACE (Linux, macOS, MobaXterm, Windows PowerShell), read
  the same profiles, and `--export-script bash|powershell` fills one in. The
  server's own hint now names the exact node and prints the connect line; in
  a VS Code terminal it says to Ctrl+click the link.
- **File › Open Folder…** switches the served folder within your home and
  scratch folders (`--root`, `MACE_GUI_ROOTS`; `--root none` turns it off),
  refusing hidden and credential folders; other tabs follow.
- **File › Sign Out and Stop Server…** ends the session and stops the server
  cleanly (Stop When Tasks Finish waits for running tasks, Cancel Stop undoes
  it); **one-time sign-in links**, session expiry after a time without input,
  an optional idle stop, and `mace gui login-url` (for a server started by
  `mace gui connect`, run it where `mace gui connect` runs: the link uses the
  forwarded port; on the node it says so).
- **Help › Copy Diagnostics and Report a Problem…** (and `mace gui
  diagnostics`): a bug report with versions, OS, browser, packages, settings,
  recent errors and log lines, with paths, file and folder names, tokens, user
  and host names removed.
- **CPU-time limits per process** (`ulimit -t`, common on dev nodes) are
  detected: MACE GUI restarts its ML worker and pool workers before they reach
  the limit, a worker the kernel kills anyway fails only its own task, and the
  server warns and stops itself cleanly near the limit.
- **GFN-FF finds an xtb module by itself** (`mace/utils/envmodules.py`): the
  newest suitable version of the machine's Lmod or Tcl modules, loaded for
  xtb's process only and remembered for 7 days; provenance names the module.
- **The GUI opens everything the CLI reads or writes.** Files are recognized
  by content: CRYSTAL and properties outputs (calculation type from the CLI's
  own classifier: all 161 FREQ and 118 OPT outputs of the test corpus right),
  SLURM job logs (opened as text linked to their calculation, never parsed for
  geometry), molecule outputs (no PRIMITIVE CELL block: 132 FREQ, 66 OPT and 67
  SP runs that did not open before), cube files including CRYSTAL's raw
  `*_CUBE.DAT` and `_WAN_CUBE.DAT` names, fort.25, BOLTZTRA data, restart data,
  wave functions, scripts and molecular formats. New documents: a properties
  output's summary with its data files; a **Volume** viewer for cubes
  (isosurfaces, ± lobes, slices, integrated density, a density colored by its
  potential with the CLI's range and colors, differences of grids and Save
  Result As); transport plots; 2D charge-density and potential maps from
  fort.25 as contour plots; Compare Convergence of several runs. FREQ
  outputs open as Normal modes, with arrows that move with the atoms while the
  mode plays; IR/Raman peaks are clickable and open their mode, and a FREQ
  output with no SPEC.DAT gets a spectrum broadened from its modes with
  CRYSTAL's DAMPFAC width (FWHM 8 cm⁻¹). Notices close on their own (info) or
  stay with a close button (errors), count repeats, and land in a notification
  history. Export Image takes a printed size at a DPI (written into the PNG)
  and SVG shading. Setup writes SLAB, POLYMER and MOLECULE decks, orienting the
  cell first so the CLI's coordinate writer gets the orientation it handles.
  The CLI is unchanged. See docs/gui.md, "What each file opens as", "Volumes"
  and "Molecules, slabs and polymers".
- **Pre-optimized starting geometries: `mace preopt INPUT.cif|INPUT.d12
  --method springs|gfnff|mlip:<id>|auto`**, written as `<stem>_preopt.cif` in
  the input's own space group and setting, with a provenance
  `<stem>_preopt.json`. Springs are the default; GFN-FF runs through an
  external xtb 6.7+; the ML potentials (MACE-MPA-0 from ACEsuit's mace-torch,
  which is unrelated to this MACE, and CHGNet 0.3.0) run out of process in
  their own environment. Every run makes the spring result first and keeps it
  when GFN-FF/ML is refused, fails, or is rejected (energy rose, volume moved
  over 10 %, a close contact, a space-group change, not converged). A raised
  space group is never accepted, since CRYSTAL OPT would keep it;
  `--symmetrize TOL` is the explicit way to raise it. The result is a starting
  geometry only: the method of the calculation is untouched and CRYSTAL still
  optimizes. See docs/preopt.md.
- **`mace mlip list|setup|fetch`:** the ML models, their licenses and status;
  instructions for an ML environment (MACE creates none) and recording one;
  the weights download, shown and confirmed first, sha256-verified.
- `mace convert` and the GUI's Setup warn (and change nothing else) when a
  geometry pre-optimized with GFN-FF or an ML potential is used for anything
  but an OPT.
- **A MACE logo** (docs/logo/, with its usage guide), drawn from the
  terminal banner: the README header and the GUI's favicon, menu bar, About
  and welcome screen use it.
- **SLURM job arrays (opt-in): `mace submit --array [--max-running N]`.**
  Many decks at once go to SLURM as job arrays instead of one job each. Every
  deck keeps the job script the default path writes; decks whose scripts ask
  for exactly the same resources share one array (one task per deck), and a
  deck with a request of its own goes in as a normal job (nothing is rounded
  up or down; a `#SBATCH` line that also names the job keeps its resources in
  the array's request). `--max-running N` limits the running tasks of each array
  (`--array=0-M%N`). Works with `--track`, `--progress`, `--walltime`, `-i`,
  `--nosubmit` (writes the array and prints its sbatch line) and mixed
  .d12/.d3 folders. `mace workflow --quick-start/--execute/--interactive
  --array [--max-running N]` and `mace submit --progress ... --array` write
  `"job_arrays": {"first_step": true, "max_running": N}` into the plan: the
  first wave goes in as arrays and each task's own callback chains that
  material's later steps as normal jobs. Tasks are `<array id>_<task>`;
  status, completion, timeout restart, FINALRUN-loop recovery, early-failure
  cancel, zombie removal and the database all address the single task, and a
  bare array id is never canceled. The arrays of a submission are submitted
  held and released after their rows are written; a refused array removes the
  rest; a submission larger than the free MaxSubmitJobs slots is refused up
  front. A task canceled while pending (SLURM keeps no record of it) is marked
  canceled after about 10 minutes of finding nothing of it on two status
  checks. Each array's manifest, wrapper and per-task logs are in
  `.mace_arrays/` (folder names with spaces work). Callbacks of array tasks
  wait up to 15 minutes (inside their walltime) for the queue lock, and record
  their own result if they cannot get it. See DOCUMENTATION.md, "Job arrays".
- **`mace run`: run decks on the node you are on, without SLURM.** For a
  MATDUMP, BAND/DOSS/POTC, a small SP or a quick rerun on an HPCC dev node.
  Each deck runs through the job script `mace submit` would submit (written to
  `.mace_local/<job>.sh`, run under `bash --login`), so staging, the per-job
  scratch directory and the copy-back names are a SLURM job's; the log is
  `<job>-local.o` and no completion callback runs. `.d12` decks run first, then
  each `.d3` after the SCF opt2d3 named it after, with that SCF's new `.f9`
  copied in. `-n` ranks (default 4, at most 16), `--timeout`
  (default 30m, below the dev nodes' 2 h CPU-time limit), `--dry-run` and
  `--track`. Ctrl-C, a hang-up or the timeout stops every CRYSTAL process of
  the run. Refused on the login gateway, inside a SLURM job, without a loadable
  CRYSTAL module, and for a job name another run already has - on any node,
  through a claim file in `$SCRATCH/.mace_run/` (on HPCC the same name started
  on dev-amd20 and dev-intel18 shared one scratch directory, and one run
  died). A stopped deck's `.out` ends with a `mace run: STOPPED` line, so
  `mace completion` lists it as timed out or stopped, not as a crash. Measured on
  dev-amd20: the diamond SP energy matched the SLURM run's to every printed
  digit. See DOCUMENTATION.md, "Run on a dev node".
- **Opt-in TZVP-REV2 2022 update: `full.basis.triplezeta.rev2022`.** The
  bundled triplezeta set carries pob-TZVP 2018 for Rb-I and ERD small-core
  2017 for La-Lu. The new family replaces those with the newer sets from
  crystal.unito.it: X_POB_TZVP_rev2 for Rb-Mo and Ru-I (Laun & Bredow, JCC
  2022, DOI 10.1002/jcc.26839) and X_pob_TZVP_rev2 for La-Lu (Seidler, Laun &
  Bredow, JCC 2023, DOI 10.1002/jcc.27097). Tc keeps the ERD 2017 all-electron
  record, because the site has no Tc_POB_TZVP_rev2. Every other record is
  byte-identical to `full.basis.triplezeta`.
  - **Core treatment.** Rb-I keep the ECPs of pob-TZVP 2018 (the same ZNUC).
    Ce-Lu keep a 28-electron core with 4f in the valence, as ERD has.
    **La changes:** its rev2 ECP has ZNUC 11, a 46-electron core, where ERD
    has ZNUC 29. With this family each La atom carries 18 fewer electrons,
    which shows in the Mulliken `NO. OF ELECTRONS`.
  - **How to choose it.** Pick external basis menu option `4: TZVP-REV2 (2022
    update: Rb-I, La-Lu)`, or put `"external_basis_family": "tz-rev2022"` in a
    configuration file. In code, use `mace_config.DEFAULT_TZ_REV2022_PATH` or
    `get_basis_path("tz-rev2022")`. Options 1-3 are unchanged and 2 is still
    the default. Decks are named `..._full.basis.triplezeta.rev2022.d12`, and
    the workflow executor keeps such a child on this family even when
    `MACE_TZ_BASIS_PATH` or `MACE_BASIS_DIR` is set.
  - **Provenance.** Each record keeps its URL, retrieval date, page checksum,
    DOI as printed and core. `basis_sets/fetch_unito.py` and `build_library.py
    --fetch` rebuild the family.
  - **Status.** Untested in CRYSTAL. The Rb-I records should reproduce
    CRYSTAL23's internal `BASISSET POB-TZVP-REV2` energies exactly.
- **POB-TZVP-REV2 SOC basis records (data only).** X_pob_TZVP_rev2_SOC for
  Rb-Mo, Ru-I, Cs, Ba and Hf-Bi, from crystal.unito.it. Each is the rev2
  valence shells (checked numerically) on CRYSTAL's internal STUTSC library
  (manual p.84), for two-component SOC runs (pp.169-175).
  - Read them with `basis_library.soc_basis_record(z)`. They are never offered
    as an ordinary external basis: there is no menu entry, path or
    configuration key for them.
  - Untested in CRYSTAL.
- **Charged systems and ion clusters** (opt-in; see "Charged systems and ion
  clusters" in `Crystal_d12/README.md`). `cif2d12` (`--ion-charges auto`,
  `--net-charge`, `--site-states`, `--chemod`, `--fragment-bond-scale`,
  `--spinlock`, `--spinlock-cycles`, or the same keys in an options/config
  file), `opt2d12` (the same flags, recomputed from the optimized geometry)
  and a new `mace ions` command for existing decks write `CHEMOD` (starting
  shell charges), `DOPING` (the net charge), `CHARGED` and, for an odd
  electron count, `SPIN` + `SPINLOCK`. Ions are found by connectivity
  (covalent radii), so atom order does not matter: Li+, Na+, K+, Mg2+, Ca2+,
  Zn2+, FSI-, TFSI-, OTf-, ClO4-, NO3-, PF6-, BF4-; anything else is neutral,
  except that a molecule that cannot be closed-shell neutral by its bonds
  (CO3, SO4, OH, a carboxylate: an anion outside the table) stops auto mode
  until `net_charge` is given, so Li2CO3 is not written with `DOPING -2`.
  On the 65 Li/FSI/solvent clusters of the test corpus it finds the same
  ions in any atom order (the group's script assumed a fixed order and left
  two clusters without records). The records follow what was measured on
  CRYSTAL23: with an internal BASISSET the count comes from `DOPING` and
  `CHEMOD` only shapes the guess; with an explicit basis a non-neutral
  `CHEMOD` + `CHARGED` sets the count and `DOPING` is not added (both
  together counted the charge twice). An odd count in a molecule is never
  written closed shell (a periodic cell may be, with a warning: a half-filled
  band); RHF/HF-3c and `GHOSTS` + `DOPING` with an odd count are refused; an
  odd-electron open-shell deck with an HSE-type screened hybrid gets a
  warning in every dimensionality, also in opt2d12 children (measured:
  HSEsol-3c, HSE06 and HSEsol crash at SCF cycle 1-3 on any odd-electron
  open-shell system, 0D and 3D, while PBE0/PBEsol0 converge; the functional
  is never changed); and
  `CHEMOD` needs a deck without symmetry (CRYSTAL stops: "SHELL CHARGES NOT
  COMPATIBLE WITH SYMMETRY"). Shell charges for SOLDEF2MSVP, POB-TZVP-REV2
  and POB-DZVP-REV2 (H B C N O F Na Mg P S Cl K Ca Zn Li) were measured on
  HPCC; other internal libraries need explicit `site_states`. New example
  config `ion_cluster_molecule.json` (P1, every atom written, so a cluster
  CIF that declares a space group is not reduced).
- **Per-fragment Mulliken charges of charged runs.** Property extraction adds
  `electron_count` and `fragment_charges` (each molecule/ion's charge, spin,
  formal charge and deviation, an ion more than 0.5 e from its formal charge
  flagged) when a run was charged (Mulliken count different from the sum of
  valence charges, a renormalized guess other than after a GUESSP restart,
  or "UNIT CELL NOT NEUTRAL"), and the
  extractor prints them as a Fragments section;
  `mace analyze --extract-properties <dir> --fragments` (or
  `MACE_FRAGMENT_CHARGES=1`) computes them for every run. Neutral runs get
  no new properties otherwise.
- **`mace defects`: point-defect deck sets and their analysis (new command;
  nothing existing changes).** `mace defects build HOST.d12` writes a pristine
  supercell deck (SUPERCEL/SUPERCON, 3D or 2D including CRYSTAL + SLABCUT
  hosts) and one single-point deck per charge state for a vacancy (ATOMREMO),
  ghost vacancy (GHOSTS), substitution (ATOMSUBS) or interstitial (ATOMINSE,
  untested on HPCC), by editing the host deck's text: method, basis, grids and
  tolerances stay byte for byte. Charge is `DOPING = -q`; odd electron counts
  (or `--spin-state q=NSPIN`, parity-checked, p.128) get SPIN/UHF and
  `SPINLOCK NSPIN 30`, and every choice is printed. The records sit where the
  decks run on HPCC had them, and those decks (MgO V_O q=0/+1/+2, ghost q=0/+2,
  the explicit-basis odd-ghost recipe, fractional-DOPING decks, hBN V_N 3x3 to
  6x6) are reproduced byte for byte. Refused with the reason: OPT/FREQ hosts
  (build from an SP), KEEPSYMM in block 1, charged hosts, host spin locks
  (unless `--host-spin keep`), odd ghost states with an internal basis
  (measured to abort or collapse), GHOSTS on ECP atoms (p.82), and more (see
  `docs/defects/README.md`). Supercell labels come from CRYSTAL's output: a set
  without one writes the pristine deck and finishes with `--resume DIR` as soon
  as the running pristine output shows its geometry. `mace defects potc DIR`
  stages POTC runs (with copies of the `.f9`) into `DIR/potc`. `mace defects
  analyze DIR` checks the Mulliken electron count (DOPING applied) and the
  final spin, and reports formation energies and transition levels, all
  unrelaxed. 3D charged states get the offset measured on CRYSTAL23 (MgO, LiF,
  Si): `E(q) + q*(C(q)+C(0))/2` with `C = 2*E_sph/N` from the output's
  `EXT EL-SPHEROPOLE` term and N = header electron count + DOPING, and, with
  `--eps VALUE` or `--eps-from` a CPHF (eps_inf) or FREQCALC INTCPHF output
  (`--eps-static`: eps_0), the Lany-Zunger-scaled Makov-Payne image-charge
  term with the Ewald Madelung potential of the actual supercell. On the
  measured MgO V_O runs (53 to 249 atoms, eps_inf 2.865) this gives eps(+/0)
  2.85-2.88 eV and eps(2+/+) -0.09 to -0.19 eV. Without a dielectric constant
  charged states are labeled "uncorrected for image charges"; every report
  names the corrections it applied. `--calibrate` adds restricted
  fractional-DOPING decks as an optional cross-check (`analyze --offset
  calibration` uses them instead). 2D sets use an A + B/L fit over the sizes.
  Energies are SCF + D3 + gCP for -D3 and 3c methods (CRYSTAL's
  `TOTAL ENERGY + DISP + GCP` line, not the bare `SCF ENDED` value): those
  terms do not cancel between a defect cell and the pristine cell, so chemical
  potentials must include them too, and a job whose terms differ from the
  pristine's is excluded. Potential alignment is reported, and applied only
  with `--apply-alignment` (measured to worsen the agreement between charged
  cells of different size). A worked MgO V_O deck set is in
  `docs/defects/MgO_VO` (not run).
- **`mace phonopy generate` / `mace phonopy collect`: finite-displacement phonons with
  phonopy** (optional dependency, `phonopy<5`). `generate` reads a finished 3D OPT or
  SP parent and writes one EXTERNAL deck per displaced supercell, named after the
  parent and the supercell, with its geometry in `<job>.ext`. The deck has the layout
  phonopy's own CRYSTAL writer gives it, measured to give forces on CRYSTAL23: the
  parent's basis and SCF block (phonopy's TEMPLATE, also written to `TEMPLATE` for an
  explicit basis; never with an END, which stops CRYSTAL before GRADCAL with no
  forces), then TOLDEE (at least 10), GRADCAL and END. The basis and SCF block are
  kept byte for byte apart from the printed edits (GUESSP dropped, buffers for large
  cells, SHRINK divided by the supercell size - rounded up where it does not divide -
  unless `--keep-shrink` or a non-diagonal `--dim`). `--cry-sym` (opt-in) writes each
  displaced cell's symmetry into its `.ext` as phonopy's CRY_SYM does - the same
  frequencies for diamond at about a third of the core hours, measured on CRYSTAL23 -
  with phonopy's caveat that some space groups (e.g. R-3m) do not work. Parents it
  cannot reproduce in a P1 supercell (non-3D, charged, spin-locked, magnetic without a
  lock, ghosts, unknown SCF keywords, unconverged) are refused with the reason.
  `collect` checks every output - including that CRYSTAL ran the displaced geometry it
  was given - names any output whose forces phonopy cannot read, and stops unless
  FORCE_SETS was really written (phonopy's `phonopy-init -f` exits 0 when it fails)
  before writing band, mesh, DOS and thermal properties, with optional non-analytical
  correction from a Gamma FREQCALC with INTENS + INTCPHF. Submit the decks with a
  plain `mace submit DIR`, never `--track`, with the walltime `generate` prints: it
  grows with k-points x atoms^3 and carries a 1.5x margin (3 h for a 2x2x2 hybrid-DFT
  diamond, 30 h for 3x3x3, which measured on CRYSTAL23 did not finish its SCF in 2 h).
- The CRYSTAL job script copies `<job>.ext` to `fort.34` when that file exists next to
  the deck (EXTERNAL geometry). No existing deck has one, so their jobs are unchanged.
- `mace preflight` checks an EXTERNAL deck when its geometry sits next to it as
  `<stem>.ext`, staging it as fort.34 the way the job script does.

- **Run Analysis in the GUI**: a run card (how the run stopped, in the words
  of `mace check` and the CRYSTAL23 manual, and the run's details), and a plot
  document with the energy per CRYSTAL optimization point by FINALRUN segment,
  the four convergence criteria against their thresholds (with where each
  threshold came from), SCF cycles, the cell along the run and distances or
  angles tracked across frames; Compare Runs; Problems rows from the output
  (warning stops, SCF not converged, CRYSTAL warnings, non-default tolerances,
  imaginary modes beyond numerical noise). See docs/gui.md › Analyzing a run.
- **`mace analyze --convergence FILE.out [--json]`**: the same per-point table
  in a terminal (SCF cycles, printed DE, the four criteria against their
  thresholds, FINALRUN segments, how the run stopped, threshold sources).
- **Plot options on every GUI plot**: Log Y/X, units (eV, meV, Ha, kJ/mol,
  kcal/mol; cm⁻¹, meV, THz), relative to, per cell/atom/formula unit, ranges,
  line width, Export (PNG, SVG, CSV, Copy as TSV), remembered per plot.
- **Create or Update Database from a Folder** (GUI): the
  `mace analyze --extract-properties … --register` command it shows, with a
  preview of new, changed, unchanged, untracked, unreadable and incomplete
  outputs, a backup first, progress and Cancel. Raman intensities of FREQ
  runs (`raman_intensities`) and the space-group number CRYSTAL23 prints as a
  symbol (`space_group_number`) are now extracted too.
- **Live runs and live databases in the GUI**: outputs a job is still writing
  update every 15 s (never shown as broken), the text view follows the tail,
  and the Database view reloads when jobs record results, keeping its sort
  and selection; a busy database says so and retries.
- **File History** (Explorer › Show File History…, File: Show History): Open,
  Compare with Current and Restore for every file the GUI replaced, and Undo
  on the save toast.
- **The Atoms, Coordination and Measurements panels of a run** show the frame
  on screen, read-only (Edit This Step to change it).

### Changed

- **The documentation is reorganized.** The README is a short front page:
  what MACE is, how to install it, a GUI quick start, then the command line,
  a feature tour and links. docs/cli.md now has a reference section for every
  command with all of its options (a test keeps it in step with each
  command's `--help`); docs/gui.md is the GUI guide; docs/citations.md lists
  what to cite (CRYSTAL23, SeeK-path, spglib, ASE, phonopy, the defect
  corrections, 3Dmol.js and the pre-optimization methods); INSTALLATION.md
  lists every requirement. The repository tree and workflow isolation moved
  from the README to DOCUMENTATION.md. A test checks every relative link and
  anchor in the Markdown files.
- **seekpath is a required dependency** (`requirements.txt`, `seekpath>=2.1,<3`;
  an older seekpath counts as missing, and `setup_mace.py` checks for it).
  A SeeK-path band path of a 3D cell is
  computed from the structure and written in CRYSTAL's reciprocal basis; the
  static HPKOT tables hold SeeK-path's numbers in SeeK-path's standard cell,
  which for many lattices is not CRYSTAL's (axis order, reduction, centering
  vectors), so a deck written from them can visit or name other points.
  - Without seekpath, a 3D SeeK-path BAND deck (opt2d3, workflow `seekpath_full`
    configurations) or SeeK-path phonon dispersion (opt2d12) stops with the
    install command, the MSU HPCC module-Python instructions and the opt-in;
    opt2d3 and opt2d12 exit non-zero when no deck was written.
  - `--static-kpath` (opt2d3, opt2d12) or `MACE_STATIC_KPATH=1` writes the
    static path as before, with a note.
  - With seekpath installed, a library error for a 3D cell (or an output it
    cannot read the cell from) stops that deck the same way, with the error
    and the opt-in, and opt2d12 checks before writing; it used to print "seekpath library failed (...), falling back to
    static data" and write the static path. With the opt-in it still falls
    back (with that warning), and a polymer's path, which does not need
    seekpath, still falls back.
  - Slabs and polymers do not need seekpath and print no install message (a
    polymer printed "Install 'seekpath'"); label, k-point vector, literature
    and custom paths do not use it. Importing the k-path modules stays silent.
  - CI installs seekpath in every job (`requirements-test.txt`).

- **The bundled external basis sets are one file per family.**
  - `Crystal_d12/basis_sets/full.basis.triplezeta/`, `full.basis.doublezeta/`
    and `stuttgart/` (about 300 per-element files) are now
    `full.basis.triplezeta.lib`, `full.basis.doublezeta.lib` and
    `stuttgart.lib`, read by `Crystal_d12/basis_library.py`.
  - The old directory paths still work everywhere MACE takes a basis path,
    including `mace_config.DEFAULT_TZ_PATH`, configuration files that name
    them and the custom-path prompt (menu option 3). Any other directory is
    still read from disk.
  - Every record is returned byte for byte: tests pin all records and the
    decks written from them. No deck changes, apart from the Pu, La-Lu and
    Ac-Es fixes below; five stuttgart records CRYSTAL cannot read are refused.
  - **Custom tooling** that opened `basis_sets/<family>/<n>` directly should
    call `basis_library.read_record(path, n)` instead, or
    `basis_library.load_family(name)`.
  - Each record now states where it came from (`basis_sets/PROVENANCE.md`).
    The records were matched exactly against crystal.unito.it and checked
    against basissetexchange.org: H-Br, Cs, Ba and Hf-Bi are pob-TZVP-rev2,
    Rb-I are pob-TZVP 2018, and DZ H-Br and Rb-I are pob-DZVP-rev2 and
    pob-DZVP 2018. Unmatched records say "unverified".
  - `python mace_config.py` (`ensure_paths_exist`) reports the three `.lib`
    files under the same names. This is diagnostic output only.
- **Workflow BAND steps use NSUB 1000, as opt2d3** (engine default, planner
  Basic and Advanced, quick-start), instead of 10000. DOSS keeps its 10000
  energy points. Deck change: NSUB only.
- **Default workflow BAND steps write opt2d3's Enter-through deck**: the
  automatic path as high-symmetry labels (format 1, ISS 0). The engine
  default and the planner's Basic BAND wrote k-point vectors, and
  quick-start / `--progress` the SeeK-path vectors, so the same parent got a
  different path, title and NLINE record by route; the decks now match opt2d3
  byte for byte (checked on 13 lattices and a slab). Deck change: path
  records, NLINE, ISS and title. Vectors, literature and SeeK-path paths are
  formats 2-4 in the planner's Advanced BAND menu.
- opt2d3's k-point-vector and literature BAND titles name the path
  ("V-Y-GAMMA-X" instead of "in-plane path" on slabs) and the "Literature"
  source, as the same configuration replayed from a file (a workflow step or
  a saved Expert config) titles it. Only the title line changes; a
  literature request with no literature path is titled "default".
- opt2d12 runs answered through a pipe list every setting that differs from
  the parent deck (functional, basis, grid, TOLINTEG, TOLDEE, LEVSHIFT,
  HISTDIIS, MAXTRADIUS), so an answer file written for an older MACE cannot
  change a deck silently. The deck is unchanged.
- The phonopy walltime suggestion carries a 1.5x margin (diamond 2x2x2
  hybrid 2 h -> 3 h, 3x3x3 20 h -> 30 h); lighter methods and `--cry-sym`
  are not shortened, since a job killed at its walltime leaves no forces.
- The workflow engine no longer prints raw DEBUG dumps (FREQ settings,
  workflow id/settings/sequence, sequence position).
- The defects README states the POTC sign convention the alignment assumes
  (unverified), and the phonopy docs explain the phonopy/CRYSTAL mass offset
  (about 1 cm-1 at 540 cm-1 for Si) and why an internal-basis set has no
  TEMPLATE (phonopy's writer puts ENDGEOM before it).
- INSTALLATION.md says to install the module-Python dependencies on a
  development or compute node: an MSU HPCC gateway node refuses
  `module load Python/3.11.3-GCCcore-12.3.0` (the module the job scripts
  load), while the same load works on dev-amd20. Job scripts are unchanged;
  they run on compute nodes.
- The stuttgart library's description says which records are unverified (117
  of 119) and which CRYSTAL cannot read.
- Tests: the bundled MgO defect outputs
  `tests/data/supercell_parents/rg_q0.out.gz` and `rs_qm1.out.gz` are now
  trimmed excerpts (about 500 lines each) with no MPI start-up lines,
  process counts, run dates, timings or per-node CPU times;
  `tests/test_supercell_parent_excerpts.py` keeps such lines out. So is
  the rod group 4 polymer parent `tests/data/low_dim_groups/polyyne_rg4.out`
  (now without its SCF cycles and timings, about 410 lines).

- **MACE uses American spelling throughout**: messages, prompts, help text,
  comments, docstrings and documentation now read "optimization", "canceled",
  "centered", "neighbors", "behavior" and so on, and a test keeps British
  spellings from coming back. Unchanged on purpose: the stored job status
  `cancelled`, the saved-config keys `unrecognised_functional` and
  `unrecognised_functional_source`, CRYSTAL and SLURM text (`CANCELLED`), and
  the UniTO basis-set URLs named after British element names. Decks are
  byte-identical.

### Fixed

- **`mace` works through a symbolic link to `mace_cli`** (for example
  `~/bin/mace`) without `MACE_HOME`: `convert`, `opt2d12`, `opt2d3`, `opt2cif`
  and `ions` looked for their tools next to the link and stopped with "No
  module named ...". Since 1.0.0.
- **GUI: the activity bar and the theme, settings and search buttons work.**
  They had no click handler. Every visible command button is now tested with
  real clicks.
- **GUI: no atom is cut off by the clipping planes** after a range change, a
  pan or a zoom (the planes followed only the first fit: 637 of 900 atoms of
  a 3×3×3 AgTe cell were clipped), and depth cueing is subtle (15%) instead of
  3Dmol's default fog over most of the cell.
- **`mace preopt --device cuda:N` stays within the job's GPUs.** Inside a job
  with `CUDA_VISIBLE_DEVICES` set (SLURM, a site wrapper), N now counts within
  that list (`3,5` and `cuda:1` give GPU 5); an N outside it, or a cuda device
  in a job without GPUs, is refused before the worker starts.
- **The GUI's energy card put an optimization's first point on the wrong
  energy surface.** CRYSTAL prints point 1's `TOTAL ENERGY(DFT)` without its
  D3/gCP correction and compares later points with the corrected value, so
  most real runs (117 of 118 test optimizations) showed a spurious drop of
  hundreds of meV at step 1. The card now uses CRYSTAL's corrected value
  (and the OPT END energy for the final frame).
- **The GUI's Database view could read a database mid-write.** It fell back to
  an "immutable" read on any open error, including a busy database and the
  hot journal a killed writer leaves; it now decides by SQLite's error code,
  answers "busy" and retries, and reads a snapshot only of a database in a
  folder it cannot write.
- **Extracted properties of tracked calculations were invisible in the
  database** (filed under file-name material ids no materials row had).
- **MACE never cancels a whole job array when its database cannot be read.**
  The check that refuses `scancel <array id>` gave up silently on a database
  error, so a bare array id that no nearby `.mace_arrays/*/submitted.json`
  named went through and canceled every task. Now SLURM is asked instead
  (`squeue -r`, then `scontrol show job`): an array id is refused, a plain
  job SLURM lists cancels as before, and when SLURM cannot answer either the
  cancel is refused with the reason ("could not check whether <id> is a job
  array ..."). Affects the queue manager's cancels and the GUI's Jobs panel.
- **Security: MACE GUI could read secret files outside its credential
  list.** Serving your home folder, the read, preview and download routes
  blocked only `.ssh`, `.gnupg`, `.aws`, `.kube`, `.docker`, `.config/gh`,
  `.netrc`, `.git-credentials` and `.pgpass`, so `api/text?path=.pypirc` (or
  `.npmrc`, `.env`, `.bash_history`, an `id_rsa` outside `.ssh`, ...) returned
  the file. Those are now hidden for safety too, wherever they are and also
  through a symbolic link (the list is in the Security section of
  docs/gui.md).

- **squeue lines of job arrays are read whole.** squeue folds an array's
  pending tasks into one token, and once the pending set has a gap the
  brackets hold commas (`A_[2,4-5%2]`, measured). Every queue check split the
  line on each comma, so the token was cut in two and the state read from the
  wrong field; such lines (from any array in your queue) were miscounted.
  They are split outside the brackets now, and a task list SLURM printed cut
  short changes nothing.
- **A task number is no longer read as a job id.** The `.o` lookup of
  `mace completion --remove-zombie-jobs` took `X-<array>_<task>.o` for job
  `<task>` when the task number had six digits; it now reads `<array>_<task>`,
  and the scan of finished outputs records it too.
- **A job that wrote no output never takes another deck's.** When a tracked
  job left the queue without its own `.out`, the check took the first `.out`
  of its directory, so in a folder of many decks (`mace submit DIR --array`,
  whose recovery resubmissions are normal jobs, or `--track DIR`) a restart
  canceled while pending was recorded as completed with another material's
  output and properties (found in the HPCC array test). An output that has a
  deck of its own next to it (`X.out` beside `X.d12`/`X.d3`) is now never
  used for another calculation; the job is recorded as ended without output.
- **The planner's `--array=1-10` directive preset is gone** (see Upgrading).
  It turned every job of the step into ten copies of one material sharing a
  scratch directory, on the `mace submit --progress interactive` route.
- **A job script run outside SLURM no longer runs in `/`.** `bash job.sh`
  left `DIR` (`$SLURM_SUBMIT_DIR`) empty: the script copied from and to `/`,
  never ran CRYSTAL, exited 0 and ran the completion callback from the home
  directory. It now stops with exit 1 and says to use sbatch or `mace run`.
- **`mace convert --help` works without ase.** It stopped with
  ModuleNotFoundError before printing anything; a conversion without ase now
  says to install it.
- **A workflow FREQ step keeps a FREQ parent's SCF tolerances.** The
  planner's Basic, Advanced and Expert-fallback FREQ steps and the
  quick-start FREQ step wrote Very tight (9 9 9 11 38 / 11) into the plan as
  if the user had chosen it, replacing a FREQ parent's tolerances. They now
  leave the choice to opt2d12: Very tight after an OPT parent (as before, and
  as the manual opt2d12 route gives), the parent's own after a FREQ parent.
  Tolerances set in the plan still win.
- **A FREQ child of a FREQ parent keeps the parent's IR/Raman
  intensities** (INTENS, INTCPHF, INTRAMAN, IRSPEC/RAMSPEC) on every route,
  when it runs in the parent's Gamma-point mode. opt2d12's interactive FREQ
  template menu now defaults to "0: Keep the parent's FREQCALC settings"
  when the parent has intensity or spectrum settings (it defaulted to "Basic
  frequencies only", writing NOINTENS); a parent with only NUMDERIV gets the
  usual questions, its NUMDERIV the default answer. The workflow's Basic and
  quick-start FREQ steps no longer write "no intensities" into the plan, the
  Advanced level's blank answer keeps the parent's, and a config that names
  no intensity setting keeps the parent's when its FREQ mode is the
  parent's. A config that names NUMDERIV alone therefore no longer drops the
  parent's intensities, and a phonon dispersion config gets none (NOINTENS),
  as opt2d12's phonon templates write.
- **The workflow's phonon band structure step writes opt2d12's deck.** The
  planner's Advanced FREQ phonon route (full dispersion, band structure) on
  default answers wrote INTERPHESS 2 2 2 and no BANDS path. It now writes
  what opt2d12's "6: Phonon band structure" template writes on default
  answers: SCELPHONO 2x2x2, NOINTENS, DISPERSION and the automatic
  high-symmetry BANDS label path, with no INTERPHESS (checked byte for byte
  on the corpus AgCl FREQ parent). Deck change: BANDS records instead of
  INTERPHESS, and the title names the path.
- **The workflow's phonon DOS steps write opt2d12's deck.** The planner's
  Advanced FREQ phonon route with output type "2: Phonon density of
  states" or "3: Both band structure and DOS" stored only a label nothing
  reads, so the deck was `FREQCALC / NOINTENS / DISPERSION / ENDFREQ`: no
  PDOS, and no BANDS for "both". On default answers DOS now writes what
  opt2d12's "7: Phonon density of states" writes (PDOS `2000.0 200`,
  atom-projected), and "both" what opt2d12's custom dispersion route
  without INTERPHESS writes: template 6's BANDS path, then that PDOS. An
  output type not on the menu, which says it defaults to the band
  structure, now writes its BANDS path too. Deck change: re-plan phonon
  DOS steps.
- The planner's Expert FREQ fallback (used when the interactive opt2d12 run
  fails) wrote IR + Raman intensities through CPHF while saying "using
  advanced settings". It now writes what opt2d12's interactive FREQ route
  gives on default answers (Gamma-point frequencies, no intensities, or a
  FREQ parent's own) and says so.
- **The default BAND deck for a triclinic parent or any slab** (opt2d3
  Enter-through, and so the workflow default) is now integer k-point
  coordinates, with ISS taken from the parent's shrink. This is the deck
  opt2d3's k-point vector format writes. CRYSTAL23 rejects label input
  there: triclinic stopped with "K-POINTS NOT CODIFIED" and slabs with
  "FORMAT ERROR IN INPUT DECK". A label path that MACE cannot express for
  the lattice now writes no deck, where it used to write placeholder
  records.
- **The phonon band structure deck for a triclinic (P-1/P1) parent**
  (opt2d12's "6: Phonon band structure" on default answers, and so the
  planner's phonon band structure step) writes its BANDS path as integer
  coordinates (`BANDS / 16 100 / 9 / 8 8 0 0 8 0 ...`) instead of the
  ISS 0 label records (`V Y`, `Y GAMMA`, ...) CRYSTAL23 does not codify for
  a triclinic lattice. Deck change: regenerate triclinic phonon band decks.
- **A polymer's BAND deck runs along the chain** (opt2d3 Enter-through, and
  so the workflow default): Gamma -> X, `1 2 NSUB ... / 0 0 0  1 0 0`,
  whatever space group the polymer's symbol maps to. A polymer whose
  corresponding space group MACE maps (rod groups 28, 51) got an ISS = 0
  label deck, which CRYSTAL23 stops with "BANDE **** FORMAT ERROR IN INPUT
  DECK" (a polymer takes no label records). One whose symbol it does not map
  (rod groups 1 and 4) got the triclinic 3D path with I2/I3 != 0, against
  manual p.310 note 3: CRYSTAL ran it as five copies of Gamma-X under
  meaningless labels. The k-point vector, literature and SeeK-path formats
  keep their segments along the chain (I2 = I3 = J2 = J3 = 0), or fall back
  to Gamma -> X. Measured on CRYSTAL23 for rod groups 1, 4 and 28. Deck
  change: regenerate polymer BAND decks.
- **opt2d12 writes the phonon band structure (template 6) for a slab.** It
  asked every question and then refused, saying a slab has no space group
  to take the path from. A slab now gets SCELPHONO as a 2x2 matrix (`2 0 /
  0 2`, manual p.73; the 3x3 matrix aborts) and BANDS records of 4 integers
  (I1 I2 J1 J2), the in-plane part of the corresponding space group's path
  as opt2d3 cuts it. CRYSTAL23 takes no BANDS labels for a slab (INPFREQ
  FORMAT ERROR) and reads only 4 integers of each record, so 6-integer
  records went to other k points. Measured on an hBN monolayer: `12 100 / 2
  / 6 0 0 0 / 0 0 4 4` ran as M-Gamma-K and the P1 slab path as
  V-Y-Gamma-X. WANG (3D only, manual p.234), INTERPHESS, PDOS and INS are
  still refused for a slab (not run on CRYSTAL23), as is a slab from
  cif2d12 (no output to read the corresponding space group from) and a
  polymer dispersion (not run). opt2d12 now refuses a dispersion as soon as
  the FREQ template is chosen, before the method, basis and SCF questions.
- opt2d12's "6: Phonon band structure" FREQ template no longer carries
  one run's answers into the next run in the same process: the
  template's BANDS settings were shared, so after a default label-path run
  a later run lost the k-point density question and wrote the earlier
  run's segment count. Each run now starts from the template itself.
- The advanced electronic analysis in property extraction reads only the
  output's own BAND.DAT / DOSS.DAT: `<stem>.BAND.DAT`, else the same
  parent's `_band` / `_doss` run. It took the first such file in the
  output's directory, which could belong to another calculation. Two equally
  good matches are now skipped and named in `advanced_analysis_note`, not
  guessed between.
- **opt2d12 `--config-file` reads legacy functional spellings** ("HSEsol-3C",
  "PBEh-3C", "M06-2X", "HF", ...) as workflow plans do: the CRYSTAL23 keyword
  is written and a 3c method gets its basis. This covers the planner's Expert
  configs under `workflow_configs/expert_*_configs`, which the engine hands to
  opt2d12. "M06-2X" reached the deck, which CRYSTAL23 rejects, and
  "HSEsol-3C" kept the parent's explicit basis as "BASISSET / EXTERNAL". An
  unknown name now writes nothing and says why.
- The workflow planner's free-text questions (the sequence builder's "Next
  calculation", the Advanced BAND custom path and "Use all bands?", and the
  SLURM directives) refuse answers that cannot be meant for them (an unknown
  calculation type, a path that is not k-point labels, a directive that is
  not an sbatch option, anything but yes/no) and stop a piped run after
  three in a row. These and the planner's shared yes/no, menu and number
  questions stop with a message, not an EOFError traceback, when piped
  answers run out.
- opt2d12's FREQ menus ask again on an answer that is not on the menu. The
  template menu took any other answer (e.g. "9") as "Custom settings", the
  FREQCALC/ANHARM, mode and supercell questions took it as their first or
  last entry, and the phonon band-path crystal-system and template menus fell
  back to their first entry without saying so.
- The workflow planner's number prompts (queue limits, BAND/DOSS points,
  DOSS projection type and energy range, TRANSPORT chemical potentials,
  temperatures and relaxation time, CHARGE+POTENTIAL grid, FREQ supercell,
  k-point count, CPHF settings, peak widths, dielectric constant and the
  temperature list) ask again on an answer that is not a number instead of
  ending `mace workflow` with a ValueError. Counts must now be at least 1
  (0 allowed for reserve slots, recovery attempts and DOSS projection type
  0-4); absolute chemical potentials have no default and are asked again
  when left blank.
- Band and phonon paths for a slab no longer print "Install 'seekpath'":
  the library is not used for a slab on purpose (it would standardize the
  vacuum axis; manual p.310 note 3), so the advice changed nothing. A slab
  now gets one line saying the static in-plane path is used; a 3D cell
  without the library still gets the install hint. The path is unchanged.
- opt2d12's log names the basis the deck is written with. From an
  external-basis parent it printed "Using external basis set from original
  D12 file" (and "Preserving external basis settings") before the config
  chose the method, so HF-3c children logged that and then "Basis set:
  MINIX", and DFT-3c children (PBEH3C, HSESOL3C, ...) logged it although the
  deck says BASISSET <3c basis>. The line is now printed once, only when the
  deck carries the parent's external basis. The legacy workflow executor
  likewise logs "Basis set: <3c basis> (required by <functional>; the
  parent's basis is not used)" for a 3c step. Log only: decks are unchanged.
- **opt2d12 no longer writes SP or OPT decks from a phonon-supercell
  (SCELPHONO) parent** (a dispersion or a Gamma-only SCELPHONO FREQ; the
  refusal says "phonon supercell (SCELPHONO)"). The parent's output geometry
  is the SCELPHONO supercell (manual sec. 4.21 p.73-74); measured on HPCC
  (MgO, SCELPHONO 2x2x2 + DISPERSION) the SP deck written from it was a
  space-group-225 cell with a = 5.95 A and 5 asymmetric atoms instead of
  MgO. Such children are now refused like FREQ children, with the advice to
  make them from the OPT or SP output the dispersion run started from. Deck
  change: these decks are no longer written.
- The job script no longer stages a job's own two-component `.f9` for a
  GUESSP inside a TWOCOMPON block. There GUESSP means GUESSPNOSO (manual
  p.173): the 2c-SCF starts from a one-component matrix of an unrestricted
  run without symmetry. GUESSP, GUESSPNOSO and 2NDVARIAT inside TWOCOMPON now
  use only an explicitly staged `$JOB.f20` (with a note of the p.173
  requirement); with none, a bare GUESSP is dropped from the scratch copy
  (cold start), and GUESSPNOSO/2NDVARIAT are left as written with a warning
  (CRYSTAL stops without fort.20, measured). A GUESSP at the top level of a
  deck with a TWOCOMPON block gets the same handling, as CRYSTAL reads it like
  GUESSPNOSO too (measured on HPCC, Bi2 slab, PBE0+SOC: the deck's own 2c
  `.f9` as fort.20 stops with "io error Read_real_1d", a 1c matrix computed
  with symmetry with "SYMMETRY INCOMPATIBILITY"); the OPTGEOM RESTART of such
  a deck no longer keeps its own 2c fort.20 either. A one-component
  `$JOB.f20` staged for a top-level GUESSP is used with a warning: that
  measured run read it, then diverged where the cold start converged in 12
  cycles. A GUESSP in a one-component deck is handled as before.
- `opt2d3 --config-file` finds the shipped example configs by bare name
  (`band_auto_everything.json`) from any directory, and a relative
  `.../Crystal_d3/example_configs/<name>` written against another working
  directory, and prints the file it loaded. A configuration that cannot be
  loaded now ends opt2d3 with exit status 1 instead of 0 with no deck.
- **SeeK-path band paths use the computed geometry: the optimized cell after
  an optimization, the supercell after SUPERCEL.** With the seekpath library,
  `opt2d3` (and the workflow BAND step, and `opt2d12` phonon-dispersion paths)
  read the cell from the first "PRIMITIVE CELL" lattice parameters and the
  atoms from the first atom list of the parent output. For an OPT parent that
  is the initial geometry, so the path's lattice-dependent points (and, when
  the cell changed enough, the lattice variant, tI1 or tI2 say) were those of
  the starting cell. After SUPERCEL the cell was the input primitive cell
  while the atoms were the supercell's (FREQ `..._supercel222.out`: 16 atoms
  in a 2.507 A cell instead of the 5.013 A supercell). Cell and atoms now come
  from one computed geometry block: the one after the last FINAL OPTIMIZED
  GEOMETRY, otherwise the first (GEOMETRY FOR WAVE FUNCTION, the cell fort.9
  holds). **K-paths are in the basis of the computed cell**: a BAND deck from
  a SUPERCEL output is in the supercell's reciprocal basis (folded bands).
  Outputs whose geometry input edits the cell (SUPERCEL, ATOMSUBS, ATOMREMO,
  ELASTIC, ...) change the same way. An atom count that does not match the
  one CRYSTAL prints, or an output without such a block, is read as before
  with a warning. An optimization that ended unconverged (OPT END - FAILED)
  prints no final geometry; its last printed point is used, the geometry its
  fort.9 holds (a killed run keeps the first).
- **Static band paths (without the seekpath library) use the computed cell
  too.** The static route took the conventional cell of the input echo: an
  optimization's starting cell chose the lattice variant (tI1 or tI2, oF1 or
  oF3, hR1 or hR2) and the oA parameter. It now takes the CRYSTALLOGRAPHIC
  CELL printed with the final optimized geometry. A SUPERCEL output's static
  path is mapped to the supercell's reciprocal basis, f_super = E f_prim with
  E the printed EXPANSION MATRIX OF PRIMITIVE CELL (rows), as the library
  route gives it; before, it was written in the primitive cell's basis while
  BAND ran on the supercell. An R cell given in rhombohedral axes (CRYSTAL
  echoes it as a = b = c, alpha = beta = gamma) is read in hexagonal axes.
  `opt2d12` now writes the child of a SUPERCEL parent as the supercell in P1
  (below), and its phonon-dispersion path is that cell's own. Single-point
  outputs without SUPERCEL or geometry editing are unchanged.
- **Static band paths compute their lattice-dependent points for the cell.**
  Without the seekpath library the static paths of body-centered tetragonal
  (tI1, tI2), rhombohedral (hR1, hR2), face-centered orthorhombic (oF1) and
  C-centered monoclinic (mS1, SeeK-path's mC1) lattices held the
  lattice-dependent points of one particular cell (tI1's Z at 0.341718 for
  every crystal), so their segments ended off the special points of any
  other cell. Those points are now evaluated for the cell CRYSTAL prints
  with SeeK-path's HPKOT formulas (new `Crystal_d3/hpkot_static.py`, numpy
  only; transcribed from SeeK-path, MIT, Hinuma et al. 2017) and given in
  CRYSTAL's reciprocal basis, with the ISS the library route chooses: the
  static and library routes write the same BAND path for the 30 centered
  corpus outputs; for about 1% of random cells the ISS chosen can differ.
  The warning and the "install seekpath" note are gone for these paths.
  Cells not in SeeK-path's setting (oF axes not in a < b < c, a C-centered
  monoclinic cell whose a-c mesh SeeK-path reduces) or of another variant
  (oF2/oF3, mC2/mC3) keep the old entry with a warning that gives the
  reason; aP, mP, oP, oI, oS and oC paths still warn as before. Paths
  written without an output file are unchanged.
- **Band-path ISS stays at most 999 for long-axis cells.** When no ISS up to
  999 placed the lattice-dependent points within half a k-point spacing (at
  10000 points), both the seekpath library route and the new static
  computed-point route wrote the points exactly, with ISS up to ~10**6 (a
  C2/m cell of 9.7 x 3.7 x 20.8 A: ISS 959108 with the library, 588382
  statically). fort.25 writes the segment ends as fixed-width integers (6I3
  in App. D p.447; 6I5 measured), so such ends overflowed there. ISS is now
  the one up to 999 that moves the points least (990 for that cell, a move
  of 8.6e-4 1/A, 0.13 of the k-point spacing at NSUB 1000), with a warning
  giving the move. Deck change: the ISS and segment-end integers of BAND
  paths for such cells only; cells that fitted before are unchanged.
  Untested on CRYSTAL.
- **The bundled Pu basis record (`294`, triplezeta and doublezeta) declared
  11 shells but holds 9.** CRYSTAL would have read the next atom's records,
  or `99 0`, as Pu's missing shells. It now says `294 9`, as the source set
  does. That alone did not make Pu decks run: its f-shell charge was also 3
  short of neutral (see the Ac-Es fix below). **Deck change:** any deck with
  Pu and a bundled external basis. Untested in CRYSTAL.
- **The BAND gap of a doped run used the wrong band.** Without CRYSTAL's
  "TOP OF VALENCE BANDS" line the occupied-band count was the header's
  "N. OF ELECTRONS PER CELL" // 2. It now comes from the Mulliken
  "NO. OF ELECTRONS" count (never the ALPHA-BETA print, which is the spin) of
  the BAND .out or its SCF parent beside it; an odd or fractional count
  leaves the BAND gap unset instead of wrong.
- **Mulliken net charges of pseudopotential (ECP) atoms.** The net charge
  was the Mulliken Z column minus the population; for an ECP atom that
  column holds CRYSTAL's label (282 for Pb) and the population counts valence
  electrons only, so Pb came out near +261. It is now measured against the
  pseudopotential's NUCLEAR CHARGE. An ECP atom (Mulliken Z 200 + Z) whose
  valence charge the .out does not give is flagged with no charge, rather
  than measured against Z (the 21 ECP outputs of the test corpus all give
  it). Newly extracted rows change for ECP atoms; rows already in a database
  are not migrated (re-extract to update).
- **Derived decks keep a charged parent's electron count when the basis set
  changes.** An explicit-basis parent carries its charge in `CHEMOD` +
  `CHARGED`; a child with an internal BASISSET got the same records, which
  there only reshape the guess, so it ran neutral. The charge is now written
  as `DOPING`. `CHEMOD` is copied only when the child loads the same basis
  set (it was copied whenever the atom counts matched, although its shell
  charges are per shell of the parent's basis). When the basis changes and
  the parent's records are exactly what MACE's ion charges write for it, the
  equivalent `CHEMOD` is worked out again for the child's basis (net charge
  as `DOPING`, or `CHARGED` in an explicit basis); any other `CHEMOD` is
  dropped with a warning that gives the reason. `DOPING` is always kept,
  with a warning when the atom count changed. Deck change for such children.
- **A derived deck with an odd electron count is no longer written closed
  shell.** It gets the parent's `SPIN`/`SPINLOCK`, or opt2d12 refuses it
  with the reason.
- **opt2d12 kept no charge records when the parent deck failed to parse,**
  although the file was there; they are now carried from its text. **With
  no parent deck at all**, a charged parent's `DOPING` is recovered from the
  .out's Mulliken count; without a Mulliken print a warning says the charge
  state cannot be recovered when the .out shows a sign of a charged run
  (CHEMOD, CHARGED, "UNIT CELL NOT NEUTRAL", a renormalized guess), and an
  informational note says so otherwise (a neutral FREQ parent is not warned
  about). Deck change for such children.
- **A failed run's message says what CRYSTAL printed.** The queue manager
  reported "Calculation failed with unknown error" for any error it had no
  pattern for; it now quotes CRYSTAL's `ERROR ****` line, and for an .out
  that ends in `MPI_Abort` with no error text says that Pcrystal can hide an
  input error such as INPBAS "UNIT CELL NOT NEUTRAL" (measured on CRYSTAL23:
  only a serial run prints it). The error type, and so recovery, is
  unchanged; such outputs were and are never counted as finished (pinned on
  the real outputs).
- **An END after `CHEMOD` in a library-basis deck is caught.** After
  `BASISSET <library>` the lines are already block 3, so an `END` closing
  `CHEMOD` ends the input there and CRYSTAL23 silently drops the DFT block
  (the run falls back to HF; measured on CRYSTAL23). MACE never wrote it;
  `mace ions` now refuses a deck that has one (also with `--replace`, which
  used to strip `CHEMOD` and keep the stray `END`), and opt2d12 warns that
  such a parent ran HF. A `CHEMOD` record whose atom labels stand on lines of
  their own, the shell charges on the next line (as CRYSTAL also reads it),
  is now read, carried and stripped whole; it used to be cut after one line
  per atom, which hid that `END` from the check.
- `mace submit DIR` with a relative directory (or `sub/deck.d12`) submitted nothing:
  every deck failed with "Failed to generate/find script". Absolute paths were fine.
- **cif2d12 / `mace convert` custom setup shows the functional menus again.**
  Since 1.1.2 every CIF was treated as a parent whose functional could not be
  identified. The category and functional menus were replaced by a free-text
  prompt that rejected menu numbers, and blank answers wrote HSE06 without
  D3. Blank answers write HSE06-D3 again, as in 1.1.1 and as the defaults
  banner says. opt2d12 parents keep the replacement prompt.
- **Workflow planner convergence menus accept yes/no again.** The SP and OPT
  convergence questions became 0-3 menus, and any other answer was quietly
  taken as 0 (keep the previous step's values). y/yes and n/no now mean
  what they did in 1.1.1. SP: y/yes is Very tight (TOLINTEG 9 9 9 11 38,
  TOLDEE 11), n/no keeps the previous step's tolerances. OPT: y/yes is
  TOLDEG 1.5e-5, TOLDEX 6e-5, TOLDEE 8, MAXCYCLE 1000; n/no is TOLDEG 3e-5,
  TOLDEX 1.2e-4, TOLDEE 7, MAXCYCLE 800. A note is printed for both, and
  any other answer is asked again.
- **Answers piped into interactive cif2d12 and opt2d3 runs are read again.**
  cif2d12 ignored a piped answer to the space-group mismatch question, and
  opt2d3 ECHG refused with "no terminal to ask". If the pipe runs out, the
  question takes the unattended choice (cif2d12) or the run writes no deck
  and exits 1 (opt2d3), with no traceback. `--batch` and `--config-file` runs
  are unchanged.
- **Out-of-step piped answers stop the run.** With no terminal, three invalid
  answers in a row to any question (yes/no, numbered menus, numbers,
  opt2d3, the planner and plotting) now stop the run with an error; at a
  terminal the question still asks until answered.
  Before, the next blank answer took the default and the run carried on with
  answers out of step. In the planner this covers its number, memory,
  walltime and level menus too, and an off-menu Advanced BAND path option or
  path format is asked again (it was taken as a custom path, or as labels).
- **A fort.20 staged by hand for GUESSP is kept.** Copying a density matrix
  into the job's scratch directory as fort.20 was how GUESSP restarts were
  done in 1.1.1. Since 1.1.2 the job script stripped GUESSP when there was
  no `<job>.f20`/`.f9` next to the deck, or copied the job's own old `.f9`
  over it. A non-empty fort.20 in scratch is now used unless the job's `.f9`
  is newer (then it was left by an earlier run of the same job). The same
  applies in the TWOCOMPON branch.
- **The `.mace_scratch` fallback is cleaned up.** When `$SCRATCH` is
  unusable, CRYSTAL runs in `<submit dir>/.mace_scratch`, which was never
  removed. Its job directory is now removed after a run that reached
  CRYSTAL's normal end; a run that did not keeps it for an OPTGEOM restart.
  Any scratch fallback is now also noted in `<job>.out`.
- **A job script from before 1.1.3 is no longer reused silently.** `mace
  submit` warns when a MACE-written `<job>.sh` has no scratch guard, with the
  `--overwrite-sh` hint; the script is not changed. A workflow's
  `workflow_scripts/` template from before 1.1.3 that the plan names is
  rebuilt from the plan, the way a fresh execution of the plan writes it
  (the old copy kept as `<name>.pre-1.1.3`), so later steps get the scratch
  guard and RESTART/GUESSP staging; one the plan does not name is warned
  about, with the re-plan hint.
- **Decks are written through a symlink and keep their permissions.** The
  atomic deck write replaced a symlinked deck with a regular file (the link
  target kept the old deck) and gave every deck the umask's mode. The link
  target is now written and the deck's mode kept, as in 1.1.1; `mace ions`
  uses the same writer.
- `mace <command> -h` (and a help flag after other arguments, or after
  `--no-banner`) shows that command's help instead of the general usage.
- `mace submit DIR` on a mixed .d12/.d3 directory stops with a message (exit
  1) instead of an EOFError traceback when stdin has no answer.
- `mace convert` without `--batch` stops with a message pointing at
  `--batch`, instead of an EOFError traceback, when stdin ends before the
  setup questions are answered.
- opt2d12's free-text LEVSHIFT ("ISHIFT ILOCK") and HISTDIIS-size answers
  are asked again on bad input instead of quietly taking the default (which
  pushed the rest of a piped answer file one more question out of step).
  Deck change: an ILOCK other than 0/1, a single LEVSHIFT value or a
  non-positive HISTDIIS size is no longer written or replaced.
- The planner's optimization-type menu asks again on an off-menu answer
  instead of silently keeping the previous type, and its CHARGE+POTENTIAL
  output-type question asks again instead of crashing with a KeyError.
- `mace submit --interactive` accepts walltimes like 12:00:00, 2:00:00 and
  12:00, which its own prompt gives as examples (they were refused and the
  default used).
- opt2d3 runs answered through a pipe read their later questions there too
  (missing-wavefunction "Continue anyway?", each file's ECHG map plane and
  POTC points with shared settings), as in 1.1.1, instead of refusing for
  want of a terminal. Runs given a `--config-file` still never ask.
- `opt2d3 --batch --config-file` takes the calculation type from the config
  instead of asking for it first; with none anywhere it exits 1 naming
  `--calc-type`.
- opt2d12's grid menu marks the parent's grid as the default instead of
  always labeling XLGRID. The default itself is unchanged.
- **The HSE-type odd-electron crash is no longer resubmitted with more
  memory.** A DIIS NaN at SCF cycle 1-3, then ranks killed by signal 11/6/9,
  on an odd-electron open-shell run with HSEsol-3c, HSE06 or HSEsol is
  reported as `screened_hybrid_odd_error`, which names PBE0/PBEsol0 as what
  converged and keeps the functional. A closed-shell out-of-memory kill is
  still `memory_error`.
- A job squeue still lists as COMPLETED is classified from its .out; a run
  whose ranks were killed (SLURM records OOM and segfault kills as
  COMPLETED) is no longer marked completed.
- Re-extracting untracked outputs (no calculation record) also removes the
  rows an older extractor wrote and the current one no longer produces (e.g.
  1.1.1's band fields of DOSS runs), when the run re-extracts every output
  of that material it can see; a database rebuild is no longer needed for
  that.
- Re-organizing (the populate scan) corrects the calc type of a record an
  older MACE typed from its file name (e.g. an SP named `*_OPT_*` recorded
  as OPT); workflow-numbered types are left as they are.
- **Workflow BAND steps write the deck opt2d3 writes for the same choices.**
  The planner's Advanced BAND menu stored keys opt2d3 does not read:
  "labels" gave k-point vectors, and literature, SeeK-path and custom paths
  gave a deck with no path (NLINE 0). It now writes the keys opt2d3 saves,
  asks for a custom path at planning time instead of promising it "during
  execution", and stores a band range as first and last band. Checked on the
  59 periodic SP parents of the test corpus, with and without seekpath: the
  engine default, planner Basic, quick-start and Advanced formats 1-4 are
  byte-identical to opt2d3's decks for the same choices.
- Interactive opt2d3 reads a slab's "CORRESPONDING SPACE GROUP N." line. It
  wrote the P1 (triclinic) path for slab outputs that print only that line;
  the config route already read it.
- Workflow D3 steps use a plan's per-material Expert configurations; the
  engine ignored them and ran its own default deck. A config file planned on
  another machine is found again under this run's `workflow_configs`.
- Workflow FREQ steps keep a FREQ parent's NUMDERIV when the plan names
  none, as opt2d12 does. At the planner prompt a blank answer means "the
  parent's, else none" and 0 means no keyword.
- The legacy WorkflowExecutor step generator passes its step config (and an
  Expert plan's saved config) as `--config-file` with `--non-interactive`;
  it used `--options-file`, which opt2d12 only writes to, so nothing was
  applied and no deck was written.
- **opt2d12 writes the child of a SUPERCEL/SUPERCON parent as the supercell
  it computed**, every atom in P1 in CRYSTAL's order, instead of the host's
  space group with the supercell's cell and asymmetric atoms (the diamond
  2x2x2 SP child was SG 227, a = 5.01 A, 5 atoms). The parent's DOPING,
  CHEMOD and GHOSTS are kept, and SHRINK is written in the P1 form (same
  mesh). The workflow engine goes through the same code.
- Decks derived from a GHOSTS parent keep its ghost atoms: opt2d12 copies
  GHOSTS when the child lists the same atoms (ghosts are not counted in the
  electron parity), and opt2d3 DOSS projects the ghosts' basis functions on
  their own (`<El>_GHOST`) instead of under their element.
- opt2d12 `--calc-type` (and `--opt-type`) win over a `--config-file`: a
  config without `calculation_type` no longer turns `--calc-type SP` into an
  OPT deck.
- Without the seekpath library, centrosymmetric C-centered groups (C2/m,
  C2/c, Cmcm, ...) get SeeK-path's path (9 and 11 segments) instead of the
  primed Cc / Cmc2_1 path (18 and 22); the static k-path table has no
  duplicate keys, and aP1's labels name its segments. An orthorhombic F cell
  gets the oF variant SeeK-path takes (1/a^2 vs 1/b^2 + 1/c^2), not the
  shortest-axis guess, and a centrosymmetric oF2 cell the time-reversal
  path.
- **The bundled La-Lu (ERD, full.basis.triplezeta/doublezeta) and Ac-Es (all
  three families) basis records have neutral formal shell charges;** every
  La-Lu or Ac-Es deck on them stopped with INPBAS "UNIT CELL NOT NEUTRAL".
  La-Lu: +2 on the first empty s/sp shell and +1 on the first empty d,
  keeping the published 4f count (the site prints an Ln3+ guess); Ac-Es: the
  site's f charge restored. Exponents and coefficients are unchanged.
  Untested in CRYSTAL.
- Basis records CRYSTAL cannot read (stuttgart 204, 219, 220, 227, 294) are
  refused on every deck path, naming the record, instead of being copied
  into decks.
- A walltime-killed two-component OPT whose TWOCOMPON block asks for
  GUESSP/GUESSPNOSO/2NDVARIAT is no longer restarted from its own
  two-component fort.20 (io error Read_real_1d), and the job script drops
  GUESSROTM (and its angles) with the TWOCOMPON GUESSP it drops for want of
  a one-component matrix. Refreshed old job scripts get the same staging.
- CHEMOD records with the label on its own line and integer charges are read
  correctly (labels, and the charge an explicit-basis CHEMOD sets).
- The static k-path of an optimized SUPERCEL cell is the host's path in the
  supercell basis, as for its SP.
- The custom-labels BAND menu lists the labels for the output's own lattice
  (it always showed cubic P), and the shrink fallback (no SHRINK in deck or
  output) uses the computed cell.
- Computed geometry blocks of SLAB and POLYMER outputs are recognized.
- opt2d3 no longer overwrites X_sp's deck with X_opt's when both are in one
  directory: they are written as `X_sp_<type>.d3` and `X_opt_<type>.d3`; a
  lone output keeps the short name.
- The seekpath-missing note is no longer printed on every import.
- An opt2d12 `--config-file` whose top-level `functional` is a 3c method
  (HSESOL3C, PBEH3C, ...) and that names no basis gets the method's own
  basis. On a parent with an explicit basis the deck said "BASISSET /
  EXTERNAL (from original D12)", which CRYSTAL cannot read. A functional
  under `method_modifications`, and a config that names its basis, already
  worked.
- Charged-system setup refuses when the parent .out lists other shells than
  MACE's table for an internal library, and the CHEMOD-with-symmetry refusal
  names the orbit-wide CHEMOD and MODISYMM alternatives.
- opt2d3 reads the electron count CRYSTAL prints.
- `mace defects analyze` says when a `--site-label` sits on the wrong
  element instead of reporting DOPING not applied; an ECP site's electron
  count is given as its parity only; and a warning is printed when the
  image-charge term is applied to a far-from-cubic supercell.
- A Mulliken atom with a second all-electron basis (label Z + 1000) is
  measured against Z instead of being flagged as an ECP of unknown valence;
  CRYSTAL takes an ECP only on Z + 200 or Z + 300 (manual p.25).
- A SPINLOCK, ATOMSPIN, BETALOCK or DOPING phonopy parent is refused once,
  not twice.
- `basis_library` loads a family from `MACE_HOME` in a `copy_dependencies`
  job directory.
- The test suite writes no bytecode, so it never writes into the test
  corpus.
- The opt2d12 tests that answer prompts through a runner import the
  checkout under test; they imported whichever `mace` PYTHONPATH named.
- **A job's completion callback runs the MACE that submitted it.** Job
  scripts run under `bash --login`, which re-reads `~/.bashrc`; an
  `export MACE_HOME=...` there (with PYTHONPATH, as `setup_mace.py
  --add-to-path` writes it) decided which install's queue manager and
  `mace` package ran the job's follow-up and recovery steps, so a second
  install (a side-by-side test, a shared group copy) had its callbacks run
  by the one the dotfile names, silently. Job scripts now set MACE_HOME and
  PYTHONPATH to the generating install after the login shell has started,
  and say so in the job log when the login shell named another; `mace` and
  the queue manager export their own install to the workflow's generator
  copies. Job scripts and `workflow_scripts/` copies written before 1.1.5
  are not pinned; regenerate them with `mace submit --overwrite-sh`, or
  re-plan the workflow.
- The input-settings queries (`python -m mace.database.query.queries`) and
  `settings_extractor.query_calculation_settings` read the extracted deck
  settings from `input_settings_json`, where they are stored; they read
  `settings_json` (the job's workflow metadata), so a stored extraction was
  never shown and calculations with only workflow metadata were listed.
  Databases from before that column still have theirs read from
  `settings_json`.
- Importing `mace.utils.show_properties` no longer opens (and creates) a
  `materials.db` in the current directory; the query runs only when the
  script is run.
- `setup_mace.py --update-templates` checks the job-script templates in
  `mace/submission/` and reports each one; it looked in the removed
  `code/Job_Scripts/` and silently did nothing. Its `--help` examples name
  `setup_mace.py` (they named `setup_crystal_tools.py`).
- The install docs (README, INSTALLATION, the Crystal_d12 and Crystal_d3
  READMEs) require Python 3.11 or newer, the oldest version CI tests; they
  said 3.6+ or 3.7+, which nothing tests.
- `pytest.ini` no longer says the Crystal_d12 menu tests run separately;
  every test is under `tests/`.
- **Automatic workflow steps after the first ran nothing.** The engine kept
  a step's script generator as `<job>.sh` and ran `bash <job>.sh <job>`,
  so the generator overwrote the file bash was reading. The submitted
  script stopped after the module loads (no CRYSTAL run, no completion
  callback) and each follow-up ended in seconds with no `.out`; the first
  step of `mace workflow --execute` and quick-start did the same. The
  generator now runs from a separate copy (broken since 1.1.2).
- A job that left the queue without writing its `.out` (canceled while
  pending, killed before CRYSTAL started) stayed `submitted` for good, so
  its workflow could neither finish nor recover. Once sacct reports the
  job ended, the record is marked failed with that reason (`no_output`).
  `mace monitor --status` also counts submitted calculations, which it
  left out of the totals.
- **`mace submit --progress` split a workflow over two databases.** It
  recorded the submissions in `./materials.db`, but the plan's job scripts
  export the workflow context, so the completion callback recorded the step
  again in `.mace_context_<id>/materials.db`, filed its properties in
  `./materials.db` under the second record's id, and left the first record
  `submitted`. The submissions are now recorded in the context database,
  as `mace workflow --execute` records its first step, and the queue
  manager gives property extraction, settings extraction, the workflow
  engine and error recovery the database it opened rather than the
  `materials.db` default.
- `mace manager --d12-dir DIR` submitted nothing: with no `--callback-mode`
  it ran the job-script completion callback, which outside a workflow only
  records status. It now runs a full cycle (update the records, catch early
  failures, submit the decks in `DIR`), and the manager is built once.
- Jobs the queue manager submitted outside its database's directory
  (`mace manager --organize`, or `--d12-dir` elsewhere) had completion
  callbacks that opened a new `materials.db` in the job directory, so the
  manager's records stayed `submitted` with no properties. The job script
  now exports `MACE_DB_PATH`, and the callback passes it as `--db-path`.
  Job scripts written before this release do not carry it; regenerate
  them, or run `mace manager --callback-mode status_check` from the
  database's directory to bring the records up to date.
- `mace submit DIR` and `mace submit DIR/x.d3` with a relative path
  failed for D3 decks ("Failed to generate/find script") and submitted
  nothing, as the D12 path did before 1.1.5; the D3 path now resolves the
  directory first too.
- `mace analyze --extract-properties` filed every property a second time
  with no calculation id: it matched an output to its calculation by the
  exact path string, and a scan passes relative paths where the database
  holds resolved ones. It now compares the resolved paths and, in an
  in-place directory with several calculations, picks the one whose deck
  has the output's name. In a workflow directory it stores into the
  context database `mace database` and `mace monitor` read (not
  `./materials.db`), and "Materials processed" counts the materials (it
  always printed 0).
- `mace database --action export` (CSV, JSON) left out every property
  unless `--include-property` named some; it now includes them all by
  default, as intended.
- `mace database --action export --format excel` without openpyxl wrote
  CSV text into the `.xlsx` file and reported success; it now stops with
  the install hint and writes nothing.
- The DOSS step a quick-start, `--progress` or Basic plan chooses (and the
  engine's default) was described as total DOS in a -20..20 eV window, but
  the writer reads neither of those keys and wrote opt2d3's Enter-through
  deck (projected by element and orbital type, all bands). The plan now
  carries opt2d3's Enter-through answers, so it says what the deck holds.
  Decks are unchanged.
- Messages: the engine no longer warns that every shipped job-script
  template "will cause submission issues", the queue manager no longer
  says "Could not extract job ID" before submitting the generated script,
  workflow execution no longer says the workflow "completed synchronously"
  when only its first step is submitted, `mace database --action stats`
  suggests `--action export --format csv --output FILE` (not
  `--export-csv`), and `mace submit --help` lists `--walltime`.
- With the whole script submitted (above), follow-up steps ran CRYSTAL and
  then stopped with "syntax error: unexpected end of file" before their
  completion callback: the engine replaced the template's callback section
  from `# ADDED` up to the `fi` in the word "file" of a comment. A template
  that already carries the current callback is now left as it is.
- **An optimization FINALRUN keeps re-starting is recognized and
  recovered.** Measured on CRYSTAL23 (Si, B3LYP-D3, TOLINTEG 7 7 7 7 14):
  after each FINALRUN re-start the energy jumped alternately down and up by
  about 2.2E-4 Ha and the run converged to the other of two states, forever
  within one job (SPIN plays no part; FINALRUN 3 loops too, FINALRUN 0/2
  converge falsely). Three or more such alternating re-starts are now a
  `finalrun_loop` error, whether the job reached MAXCYCLE, was killed at its
  walltime (it is not sent to the timeout recovery: more time only loops
  longer) or is still running. The recovery starts a fresh optimization from
  the lowest-energy geometry reached with TOLINTEG one preset level up
  (Standard 7 7 7 7 14 -> Tight 8 8 8 9 24 -> Very tight 9 9 9 11 38; no
  value is ever lowered) and every other setting kept; the deck is kept as
  `<JOB>.d12.orig`, the output as `<JOB>.out.finalrunloop<N>`
  (`recovery_config.yaml`: `finalrun_loop`, max_retries 2). A deck already at
  Very tight is not resubmitted.
  A job still running in such a loop is canceled and recovered at once by
  the next check of running jobs: a `mace manager` cycle, a status or
  early-failure check, or the completion callback of any other job in the
  database. A lone job has no such check while it runs; killed at its
  walltime it runs no completion callback, and the next `mace manager` or
  callback recovers it.
- **"* OPT END - FAILED *" is an unconverged optimization**, not a
  segmentation fault/runtime error. `mace completion` sorted an optimization that
  reached its OPTGEOM MAXCYCLE into `potential` because of the MPI_Abort that
  follows; it now has its own `opt_unconverged` category, and the queue
  manager recovers it (`opt_unconverged_error`) with a fresh optimization
  from the best geometry reached instead of leaving it as an unknown error.
- `export` in the interactive database explorer (`mace database --action
  interactive`) failed every time with "unexpected keyword argument
  'material_ids'"; it now writes the materials of the last query.
- `mace manager` (a full_check cycle) printed its "Database Stats" line
  twice; it prints it once.
- `d12_writer.write_optimization_block` stopped with ModuleNotFoundError: it
  imported its OPTGEOM writer from `d12_calc_opt`, which does not exist. It
  now uses the one in `d12_calc_basic`. No generator calls it, so no deck
  changes.
- **`mace opt2d3 --help` names `mace opt2d3`.** The help of the commands
  handed to a script's own options (convert, opt2d12, opt2d3, opt2cif,
  completion) began `usage: CRYSTALOptToD3.py ...`, the script's file name;
  it now reads `usage: mace opt2d3 ...`, and opt2cif's examples say
  `mace opt2cif`. Run directly, a script keeps its own name.
- **`mace convert|opt2d12|opt2d3|opt2cif|completion --help` show the
  examples.** mace_cli held hand-written help for these commands that was
  never printed, since `--help` goes to the script's own options; the
  examples and notes in it (convert reads a directory, opt2d12/opt2d3 take
  no positional file, completion's status categories) are now in the
  scripts' help, and the unreachable copies are gone. A command now has
  either mace_cli's help or the script's, never both.
- **`mace ions --help` has examples**, as `mace phonopy` and `mace defects`
  do: an ion cluster from cif2d12 decks with `--ion-charges auto -o DIR`, an
  explicit `--net-charge`, `--site-states`, and `--parent-out` to check the
  shell counts, plus a pointer to "Charged systems and ion clusters" in
  `Crystal_d12/README.md`.
- **opt2d3 BAND path method 4 with all segments of one kind writes the
  path.** "Fractional coordinates", not mixed, all coordinates stopped with
  UnboundLocalError ('Path') before asking for the segments; all coordinates
  and all labels both stored their segments where the writer of a manual path
  does not read, so the deck would have been an empty BAND (0 segments). The
  segments given are now written, as the mixed route writes them, and a shrink
  raised to reach a point (1/4 needs a multiple of 4) is the shrink of every
  segment and of the BAND line.
- **`mace completion` no longer lists every properties run it cannot type as
  a band structure.** A finished run whose `.d3` drives none of BAND, DOSS,
  TRANSPORT or CHARGE+POTENTIAL (a matrix dump, BASISSET with print codes
  60/64, for one) was listed as "Band structure (D3 BAND)" and organized into
  `completeband/`; it is now "Other properties (D3)", in
  `completeproperties/`, and the queue manager's scan of finished outputs
  records its type as PROPERTIES. A `.d3` whose file name names a properties
  type keeps that type.
- **A BAND or DOSS run no longer rewrites the material's formula.** Its
  completion read the `.d3` as a geometry: a BAND header such as
  `4 0 1000 1 37 1 0` read as atomic number 4 plus three coordinates, so the
  formula became `Be` (`NeBO` for a DOSS deck), and any formula of one or two
  characters (Si, C2, Cu) set by the OPT or SP was replaced by it, on
  `mace submit --progress` and `mace run --track` alike. A formula is now
  read only from a deck's CRYSTAL/SLAB/POLYMER/MOLECULE geometry block, a
  short formula is no longer taken as a wrong one, and a material first
  recorded by a properties run (formula `Unknown`) gets its formula from the
  next SCF deck.
- **opt2d3 DOSS and TRANSPORT keep the parent's k-mesh without its
  `.d12`.** With only the `.out` and `.f9` in the directory, the NEWK line
  fell back to `8 16` (`12 24` for slabs and polymers) without a word, though
  the `.out` prints the SCF mesh (`SHRINK. FACT.(MONKH.) 10 10 10`, Gilat
  20): an SP on SHRINK 10 20 got a DOSS deck on 8 16, where the deck with the
  `.d12` beside it, and the workflow's, had `10 20`. The mesh is now read
  from the `.out` when there is no `.d12`, giving the same deck; only when
  neither has one is the default used, and opt2d3 says so. Decks made with
  the `.d12` present do not change.
- **`mace submit --track` names only this run's jobs in its `Job ID(s):`
  line.** It listed every job the folder's `crystal_job_status.json`
  remembers, so a second tracked submission in a folder also named the
  earlier jobs (copied into `scancel`, it would cancel them too).
- **GUI: Submit refuses a walltime that is not a SLURM time** (`30`,
  `2:00:00`, `1-00`, `1-00:00:00` and the like) before anything runs, and a
  deck whose earlier submission sbatch refused is no longer called "already
  queued".
- **GUI: a server keeps answering after the terminal that started it closed**
  (a plain `ssh node mace gui ...` without a tty): File > Open Folder lost its
  reply on the dead pipe.
- **GUI: the Jobs panel opens a job's Job document** (progress, ETA) with
  Details or a double-click; an ended job's document shows its name, size,
  node and output from `sacct`, and `mace gui connect --slurm` names the
  job's node instead of the node ssh reached.
- **GUI: Run Analysis Export > PNG/SVG saves the file, and Copy Image to
  Clipboard copies.** Both turned the image into a file with a request the
  page's security policy refuses, so nothing was saved and the copy always
  failed.
- **GUI: Calculation Setup ignores views that hold no file of their own**
  (a file opened as text, Run Analysis, Compare with Input). It treated them
  as an unsaved structure or an output to follow and showed "no path given".
- **GUI: the FREQ modes view stays inside its editor group.** A long output
  name widened it past its panel: the molecule sat off center, and in a split
  group it was off screen.
- **opt2d3 copies the wavefunction only for a deck it writes.** A run that
  ended without a deck (`< /dev/null`, "The input ended before every question
  was answered") still left `<base>_band.f9` / `<base>_doss.f9`, a full copy
  of the `.f9`, in the directory. The copy is now made after the deck is
  written.
- **`mace ions` (and the CHEMOD carry of opt2d12) refuses decks that reorder
  or rebuild the atoms.** It kept its own list of 17 geometry records and
  missed ATOMORDE, which reorders the atoms after the geometry is read, so
  CHEMOD labels taken from the deck order pointed at other atoms; FULLE,
  NANOMULTI, HYDROSUB, CLUSTSIZE, NANORODS, NANOCRYSTAL and WULFF were
  missed too, and PRIMITIV (a properties keyword) was refused. It now reads
  the one table `mace preopt` uses, on the first word of each line; records
  that keep every atom in place (ELASTIC, BREAKELAS, ATOMROT, MOLEXP,
  MOLSPLIT, USESAED, POINTCHG, GHOSTS) are still accepted. Decks without
  these records are written as before.
- **Decks with a non-standard origin (IFSO > 1) work in `mace ions` and
  opt2d12.** The origin-shift record after the space group was read as the
  cell, so `mace ions` refused valid decks with confusing errors and the
  opt2d12 child of a CHEMOD parent lost its CHEMOD; the child also kept
  `0 0 2` without the shift record, a deck CRYSTAL misreads. The record is
  now skipped where the atoms are counted and carried into the child.
- **`mace preflight` tests the CRYSTAL build the job scripts use.** Its
  module probe always ran `module purge` and ignored `[modules] purge =
  false`, so it could load another build than `mace run` and the job
  scripts; it now uses the same probe as `mace run`, and runs none when
  CRYSTAL comes from `[crystal] bin_dir`. When `bin_dir` has no serial
  `crystal`, preflight and the GUI say so instead of using a `crystal`
  found elsewhere.
- **A whitespace-only `SLURM_JOB_ID` no longer counts as a SLURM
  allocation.** A second definition of `outside_allocation_env` replaced the
  first and dropped every `SLURM_*` variable for it.
- **GUI pre-optimizations in two threads with the same method keep their own
  calculator.** The tier's factory went through a shared table that each run
  set and cleared, so one run could use the other's (another charge or
  backend) or silently fall back to the springs.
- **`mace recover` says what it does: it prepares fixed inputs and job
  scripts and submits nothing.** The command list, `docs/cli.md` and the
  help promised a resubmission, and the action printed a `resubmit_delay`
  that nothing applies. It now ends with the exact `mace submit` (or
  `sbatch`, for a bumped job script) command for each prepared recovery;
  a recovery prepared but never submitted is reused when the action runs
  again and no longer counts toward `max_retries`. The queue manager still
  resubmits tracked runs itself.
- **The workflow planner's "Memory per CPU" takes `<n>G` or `<n>M` (optional
  B) only.** A bare number became gigabytes per CPU (`4096` wrote
  `--mem-per-cpu=4096G`, a job SLURM can never schedule) and `4K` was
  accepted; both are now asked again, as `mace submit -i` does. Valid answers
  give the same `#SBATCH` line as before.
- **GUI: Submit loads the database safety helpers without the database
  package**, as every other GUI page does (no change in behavior).
- **Stored band gaps come from the converged SCF (a correction to stored
  data).** The extractor took the last DIRECT and the last INDIRECT gap line
  separately, so an SP whose cycle 0 printed an indirect gap of 3.4768 eV and
  that converged to a direct gap of 4.3946 eV was stored with
  `indirect_band_gap` 3.4768 and `band_gap_type` "indirect"; 24 of the 244
  SP/OPT outputs of the test corpus had a wrong type or a stale gap. Only
  the last SCF counts now: its gap kind and value per spin channel, the
  last ALPHA/BETA summary rather than the first, and a run that ended
  conducting stores `band_gap` 0 and no gap kind instead of the last gapped
  cycle's value. A spin-polarized run's `band_gap` (without CRYSTAL's
  ALPHA/BETA summary) and its direct/indirect gap are now the fundamental
  gap of the converged SCF, min(CBM) - max(VBM) over both spin channels
  from its TOP OF VALENCE / BOTTOM OF VIRTUAL BANDS lines, instead of the
  last channel's gap (1.1.4) or the smaller channel gap: when the
  valence-band top is in one channel and the conduction-band bottom in the
  other, the gap is smaller than both (the FSI radical: 3.0356 eV, beta
  HOMO to alpha LUMO, not 3.3875 or 8.7278), and edges that overlap store
  0 with no gap kind. Direct or indirect follows the k points of the VBM
  and CBM. `alpha_band_gap` and `beta_band_gap` keep CRYSTAL's per-channel
  values; when CRYSTAL prints that summary, the gap used by the derived
  estimates is the same fundamental gap. A two-channel run without the
  summary is now stored with `spin_polarized` true (it was false).
  Re-extract existing databases (see Upgrading).
- **`mace cluster job` and the Job document show a started job as running.**
  scontrol and squeue answers are cached for a minute, so about a minute
  after a job started it showed "PENDING (Priority), Elapsed 0 s" next to
  its live SCF progress. When the job's output was written after SLURM was
  asked, MACE asks again; within the 15 s refresh floor the output wins and
  the job is shown as running with a note instead of an elapsed time.
- **The Copy Diagnostics / Sign Out smoke test no longer fails at random**
  (tests only): a menu closes when the browser window loses focus, which a
  busy machine with several headless browsers caused between the click and
  the wait; the test opens the menu again and runs in Firefox too.
- **Tests that compare with an older tree use the 1.1.5 base commit**, so
  they run in a public clone instead of skipping (tests only).

### Known limitations (planned for MACE 1.1.6)

- The plot gallery (many outputs in panes, cycled, with a caption table) is
  not in 1.1.5; the split view compares two documents side by side, and
  Compare Runs overlays convergence.
- A database update that a dev node's CPU-time limit stops does not continue
  by itself; start it again with "Only new and changed files" (or `mace
  analyze ... --skip-unchanged`) and it continues where it stopped.
- GUI preferences are per user (`~/.config/mace/gui.json`); per-folder
  overrides (`.mace/gui.json` in a project) are not there yet.
- `mace gui connect --slurm` is not in the standalone `scripts/` connect
  scripts.
- The job ETA (`mace cluster job`, the GUI's Job document) covers
  optimizations, single points and frequencies. The IR/Raman CPHF/CPKS stages
  and tensors have no time estimate yet (a running one says how long it has
  run, and the total reads "at least ... left"); a FREQ preoptimization has
  no inner levels; properties runs (band, DOS, transport and the other
  properties blocks) show which block runs without a time; EOS, ELASTCON,
  anharmonic and phonon-dispersion runs get no dedicated estimate; job
  arrays and workflows get no total. The estimate was backtested on a corpus
  where every run converged and none used SMEAR, so it can be too short for
  an SCF that stalls or a metallic system and too long for a GUESSP restart
  (flagged). Planned for 1.1.6: CPHF stage timing, properties blocks,
  EOS/ELASTCON, anharmonic and dispersion runs, and totals for arrays and
  workflows (see `docs/cli.md`).
- `mace recover` prepares fixed inputs and job scripts but does not submit
  them; only the queue manager resubmits tracked runs, and `resubmit_delay`
  is read but not applied. A standalone resubmission from `mace recover` is
  planned for 1.1.6.
- The FREQ templates are defined twice (`Crystal_d12/d12_constants.py` and
  `Crystal_d12/d12_calc_freq.py`); 1.1.6 keeps one.
- The consolidation proposed in `PATHFINDER-2026-10-08/03-unified-proposal.md`
  (U0-U8: dead code, one SLURM client, one site/CRYSTAL resolution, shared
  prompt validators, one deck-records toolkit, fast `.out` facts, library
  code out of `mace/gui`, workflow/queue control flow, CLI/GUI hygiene) is
  planned for 1.1.6.

### Testing

- 7752 tests (3322 in 1.1.4). On the final tree: 7683 passed (67 skipped,
  2 xfailed) on Python 3.12 with the test/ corpus, ase, plotly and selenium;
  6857 passed (891 skipped) on Python 3.12 without the corpus; 5841 passed
  (927 skipped) on Python 3.11 with CI's packages plus selenium; 6414 passed
  (786 skipped) on Python 3.12 with ase, spglib and phonopy but neither plotly
  nor selenium; the GUI smoke tests (`-m guismoke`) pass with the browsers
  required. Run in parallel groups on a busy workstation, a few browser and
  process tests (a keyboard activation, a pool worker check after a hangup
  or Ctrl+C, a local-run cancel) missed their deadline and passed when rerun
  alone. A test runner that starts pytest in the background of a script must
  give it the default Ctrl+C handling (a shell's background job ignores
  SIGINT, and the children inherit that), or the Ctrl+C tests fail. No test
  writes into the read-only test/ corpus (a WAL database there is read
  through a copy).
- The GUI's browser tests (`pytest -m gui`) drive headless Firefox through
  `mace_cli gui`, drawing WebGL in software (llvmpipe), never on a GPU. They
  are opt-in: `pip install -r requirements-gui-test.txt` (selenium,
  axe-selenium-python); without selenium they skip, as in CI, where the GUI's
  API and CLI tests run. Both CI jobs now stop after 30 minutes.
- Release gates through the real entry point: the access rules (token, Host,
  session path and cookie scope, POST header, no test route without the test
  hooks), the start-up rules (`--host`, `--token`, `MACE_GUI_TOKEN`,
  `MACE_GUI_PORT`, the URL file), the connection limits, SIGTERM and a
  hangup (also of a real terminal), writes that refuse symbolic links, the
  help, that plain commands import no GUI code, the Python children's
  environment, no pool worker left after SIGTERM, Ctrl+C, a hangup or
  SIGKILL of the server, and a deck written with a single pool worker.
- Accessibility: axe-core finds no serious or critical WCAG 2 A/AA violation
  on the main screens and dialogs in light and dark; a keyboard walkthrough,
  Esc and focus return on every dialog, reduced motion, and the tokens'
  contrast are tested.
- Wall time with CI's packages plus selenium (Python 3.11, nice 10): 4 min
  59 s before the GUI, 6 min 47 s after.
- The performance budgets stay opt-in (`MACE_GUI_BENCH=1 pytest -m guibench
  tests/gui/bench`). Measured by hand while the GUI was developed: over an ssh
  tunnel from a workstation to an MSU HPCC dev node (2026-10-04, the module
  Python 3.11.3 with plotly 6.1.2 and ase 3.25), API calls took 5-75 ms, a
  deck preview about 0.9 s, 3Dmol.js (0.5 MB) about 60 ms and plotly.js (4.6
  MB) about 100 ms, and the server stopped leaving nothing running; on a
  two-GPU workstation (GPU0 driving the display), `mace gui --open --gpu 1`
  moved Firefox 156's processes from GPU0 to GPU1 (nvidia-smi). The browser
  keys that only real key presses reach (Alt+Left/Right, F5 with a modified
  document, the developer-tool keys) are checked under Xvfb
  (`tests/gui/test_browser_keys_xvfb.py`, opt-in); a check on a desktop
  session is still to do.

*Fittingly, 1.1.5 shares its number with element 115, moscovium (Mc). Any
resemblance to a certain meteorite-powered Pack-a-Punch machine is purely
coincidental.*

## [1.1.4] - 2026-10-02

Everything since 1.1.3. **Band and phonon-dispersion paths made with the SeeK-path
library were written in SeeK-path's cell, not CRYSTAL's, since 1.0.0:**
C-centered (oC) and A-centered (oA) orthorhombic paths went through wrong
k-points, and triclinic, some monoclinic and non-standard orthorhombic paths had
wrong labels or segments. They are now converted to CRYSTAL's reciprocal basis;
regenerate affected BAND and phonon paths. Decks derived from a charged or
ionic parent now keep its `CHEMOD`, `CHARGED` and `DOPING`; before, SP and FREQ
children ran a different charge state. Also: SeeK-path-consistent static paths
for more lattices, in-plane band paths for slabs, smaller band-path ISS, HF-3c
and HFsol-3c configs write their MINIX/SOLMINIX basis, and several menu,
workflow-state and job-script fixes. Several of these change generated decks -
see Fixed below.

### Fixed

- **SeeK-path band and phonon-dispersion paths are written in CRYSTAL's
  reciprocal basis.** Since 1.0.0 the seekpath-library route (BAND `.d3`
  decks from `opt2d3`, phonon-dispersion paths in FREQ `.d12` decks from
  `opt2d12`, and the workflow steps that run them) copied SeeK-path's point
  coordinates unchanged. Those are fractions of the reciprocal vectors of
  SeeK-path's standardized primitive cell; BAND reads them as fractions of
  the reciprocal vectors of CRYSTAL's primitive cell (manual p.309), which is
  often a different cell. The points are now converted (f = N^-1 f_SeeK-path,
  with SeeK-path's cell = N times CRYSTAL's), keeping their labels and
  Cartesian positions; SeeK-path's own numbers are kept where every segment
  is already a symmetry image of the right one, so those decks are
  unchanged. Affected: **C-centered orthorhombic (oC)** and **A-centered
  orthorhombic (oA, groups 38-41)** cells, whose points and segments were
  wrong; **triclinic (aP)** cells, whose labels named other points;
  **primitive orthorhombic (oP)** cells of groups whose setting does not fix
  the axes (Pmmm, for one) when not given in a < b < c order; and any other
  cell CRYSTAL holds in a setting SeeK-path standardizes differently (in the
  test corpus a cubic cF1 cell given in a non-standard primitive cell, and
  two P2/m and P2_1/m cells whose Gamma-A and E-Z segments ran to another
  copy of A and E). Without the library, the static oA paths (added in this
  release cycle) are converted the same way and take the cell's own
  lattice-dependent parameter; the static paths of other lattices whose
  standard cell CRYSTAL's can differ from (aP, mP, mC, oP, oC, oF, oI) now
  warn. Band-structure and phonon-dispersion decks made for such cells
  should be regenerated.

- **A deck derived from a charged or ionic parent keeps its charge state.**
  `opt2d12` wrote SP, FREQ and other children without the parent's `CHEMOD`
  (per-atom starting shell charges, e.g. Li+ and FSI-), `CHARGED` and `DOPING`
  (net electrons added or removed) records, so the child of a +1 Li/FSI/EC
  cluster ran as a neutral one with a different electron count. They are now
  copied from the parent deck: `CHEMOD`/`CHARGED` after the basis set and
  `DOPING` in the SCF block, as in decks CRYSTAL23 runs. `CHEMOD` names atoms by
  position, so it is only copied when the child lists the same number of atoms;
  otherwise the deck is written with a warning to add it by hand.

- **An opt2d12 config with `"method": "HF"` and HF3C or HFSOL3C writes MINIX
  or SOLMINIX.** It kept the parent's basis: an external-basis parent gave
  `BASISSET / EXTERNAL (from original D12) / HF3C / END`, which is not input,
  and an internal one `BASISSET / POB-TZVP-REV2 / HF3C`. The manual defines
  HF-3c for a pure HF calculation in MINIX and HFSOL-3c in SOLMINIX (sec.
  5.3.1 p. 158, 5.4.1 p. 162); such decks now read `BASISSET / MINIX / HF3C /
  END` (layout p. 159, run on CRYSTAL23), with plain atomic numbers (47, not
  the external basis's 247).
- **HF-3c on a structure with metal atoms prints a caution** (opt2d12 and
  cif2d12). The manual (p. 158) says HF-3c was designed for organic systems,
  is carefully tested for molecular crystals, and that inorganic crystals and
  metals are less well tested; an AgCl HF3C/MINIX run diverged on CRYSTAL23.
  The deck is still written.
- **opt2d12 refuses a FREQ deck from a phonon-dispersion (SCELPHONO) FREQ
  run.** The child repeated the parent's SCELPHONO on the parent's geometry,
  which is already the SCELPHONO supercell (manual pp. 73-74), so the
  supercell would be expanded again.
- **Out-of-range answers are asked again** at the OPT convergence-level menu
  (it fell through to Custom), the FREQ IR-method menu (KeyError) and the FREQ
  NUMDERIV menu (ValueError on a non-number; 3 was written although NUMDERIV
  takes 1 or 2, manual p. 218).
- **The planner's BAND prompt asks for the total number of k-points along
  the path** (NSUB, manual p. 309), not "points per k-path segment". The
  default (10000) is unchanged.
- **The workflow state records the step that completed.** After an OPT whose
  planned next step was FREQ it could record another calculation's type.
- **The job script does not stage an empty `<job>.f20` for GUESSP;** it
  falls back to the job's own non-empty `.f9`, or drops GUESSP as before.
- **`guessp_restart` is documented as applied by the workflow engine only;**
  the executor's older step generator, which normal workflows no longer
  reach, now says it writes its decks without GUESSP.
- **Primitive hexagonal groups get SeeK-path's hP1/hP2 split.** Without the
  seekpath library every primitive trigonal and hexagonal group got the hP1
  path, whose last segment K-H_2 only hP1 groups need. SeeK-path (2.2.2,
  HPKOT) uses hP2 for 150, 152, 154, 156, 158, 164, 165 and 168-194; those
  groups (P321, P-3m1, P6_3/mmc, P6/mmm, ...) now get the hP2 path, one
  segment shorter. 143-145, 147, 149, 151, 153, 157, 159, 162 and 163 keep
  hP1.
- **The static face-centered cubic SeeK-path paths are SeeK-path's.** Without
  the seekpath library, the cF1 entry held Setyawan-Curtarolo's 9-segment
  path (Gamma-X-W-K-Gamma-L-U-W|L-K|U-X) and the cF2 entry a 9-segment path
  with a primed K' in a centrosymmetric group, both titled "SeeKPath". They
  now hold SeeK-path's cF1 (Gamma-X-U|K-Gamma-L-W-X-W_2, 7 segments) and cF2
  (Gamma-X-U|K-Gamma-L-W-X, 6 segments), and the cF1_noinv title gets the
  "|" between U and K that its segments already had.
- **Face-centered cubic groups get SeeK-path's cF1/cF2 split.** Without the
  seekpath library the split was reversed for 202, 203 and 225-228: Fm-3m,
  Fm-3c, Fd-3m (diamond, Si) and Fd-3c got cF1, and Fm-3 and Fd-3 got cF2.
  SeeK-path uses cF1 below 207 (196, 202, 203) and cF2 from 207 (209, 210,
  216, 219, 225-228), so Fm-3m and Fd-3m decks lose the X-W_2 segment and
  F23 decks gain it.
- **Body-centered cubic groups are all cI1.** The static lookup called 199,
  204, 206, 211, 214, 217 and 220 "cI2", a lattice SeeK-path (HPKOT) does not
  have, backed by table entries copied from cI1's. Those entries are removed
  and every body-centered cubic group is cI1. The decks are unchanged (the
  paths were identical).
- **The static rhombohedral SeeK-path paths are SeeK-path's.** Without the
  seekpath library, R-3, R-3m and R-3c (148, 166, 167) got Setyawan-
  Curtarolo's rhombohedral paths under a "SeeKPath" title, with points
  (B, B1, Q, P1, X, Z) SeeK-path does not have: 11 segments for hR1, 10 for
  hR2. They now get SeeK-path's hR1 path (Gamma-T-H_2|H_0-L-Gamma-S_0|S_2-F-
  Gamma, 7 segments) and hR2 path (Gamma-L-T-P_0|P_2-Gamma-F, 5 segments),
  with the same representative values for the lattice-dependent points
  H, S and P as the non-centrosymmetric entries.
- **Rhombohedral groups get SeeK-path's hR1/hR2 choice.** Without the
  seekpath library the static lookup took hR1 for c/a < sqrt(6) (hexagonal
  axes), so typical rhombohedral crystals (c/a 2.5-7; AgBr R-3c, Bi2Se3,
  corundum) got the hR2 path and flat cells got hR1. SeeK-path (HPKOT) takes
  hR1 for c/a > sqrt(3/2), i.e. a rhombohedral angle below 90 degrees, and
  hR2 otherwise; a cell given in rhombohedral axes is now read by its angle.
  Rhombohedral decks from outputs with c/a above sqrt(6) or below sqrt(3/2)
  change path.
- **A-centered orthorhombic groups get SeeK-path's oA paths.** Without the
  seekpath library, Amm2, Aem2, Ama2 and Aea2 (38-41) fell through to the
  primitive orthorhombic oP1 path. They now get SeeK-path's oA1 (b < c) or
  oA2 (b > c) path with its primed copy, and the title marks the jumps
  C_0|SIGMA_0 and A_0|E_0 (F_0|DELTA_0, B_0|G_0) that the segments make.
- **`opt2d3` reads a slab's symmetry.** A SLAB output names its symmetry as
  a plane group and the corresponding space group ("TWO-SIDED PLANE GROUP
  N. 80 : P 6/M M M", "CORRESPONDING SPACE GROUP N. 191"; manual App. A.2,
  p.421), not on the "SPACE GROUP ... :" line `opt2d3` reads, so every slab
  was taken as space group 1 (P1) and, without the seekpath library, got the
  triclinic band path. It now takes the corresponding space group and the
  plane group's lattice letter.
- **A slab's band path stays in the plane of the slab.** `opt2d3` BAND wrote
  a 3D path for a SLAB parent: with the seekpath library, SeeK-path's path
  for the slab's 500 A box, e.g. graphene's hP2 path with nine segments, six
  of them at or towards kz = 1/2. A slab is periodic in a and b only, and
  BAND takes I3 = J3 = 0 in 2D (manual p.310, note 3). The path of the
  corresponding space group is now cut to its segments in the kz = 0 plane
  (graphene: Gamma-M-K-Gamma), in coordinate and label mode, and the title
  names the segments kept. For a slab the seekpath library is not used:
  it standardizes the 3D box and can turn the vacuum axis into a or b (an
  oblique slab becomes mP with b along the normal), so its coordinates would
  not be in CRYSTAL's slab cell; the static path is. If no segment of a path
  lies in the plane (the literature path of a C-centered rectangular slab),
  the in-plane SeeK-path path is written instead. The `opt2d12` SeeK-path
  phonon band path of a slab is cut the same way. Polymers (1D) are not
  changed. Untested on CRYSTAL.
- **SeeK-path band paths keep ISS within three digits.** With the seekpath
  library, ISS was the largest denominator of every SeeK-path point - also
  points not on the path - after rounding lattice-dependent coordinates to a
  denominator below 10**6, so decks carried ISS up to ~10**6 (median about
  6*10**4 over representative cells of all 230 groups). CRYSTAL runs them
  (the k-point density depends only on NSUB, manual p.309 note 4), but
  fort.25 writes the segment ends with format 6I3 (App. D, p.447), so ends
  of 1000 and more printed as asterisks. Now the points SeeK-path fixes by
  fractions (its points.txt) set ISS to their lowest common denominator,
  from 4 (cubic P 4, cI 4, cF 8, hexagonal 6, previously 16 or 18), and are
  written exactly; lattice-dependent points are written as k/ISS with ISS at
  most 999, a multiple of that denominator, choosing the ISS that moves them
  least, provided no point moves by more than half the k-point spacing of
  the path at 10000 points (the workflow's NSUB). Over all 230 groups and
  about 4800 representative cells the largest move is 1.2e-4 of a reciprocal
  lattice vector (3.7e-4 1/A with 2*pi, at most 0.42 of the k-point spacing
  at 10000 points); MACE's old round trip of these decks already moved points
  by up to 1.2e-4. Whether a point is lattice-dependent now comes from
  SeeK-path's definitions, not from its value being within 1e-6 of a small
  fraction. NSUB is unchanged. The `opt2d12` SeeK-path phonon path now
  starts from the library's ISS, as `opt2d3` does, instead of rescaling the
  library's points to the band shrink. Untested on CRYSTAL.

## [1.1.3] - 2026-10-01

Everything since 1.1.2. Band paths are written with exact high-symmetry points
and follow SeeK-path for more lattices (cubic, hexagonal, monoclinic, centered);
`opt2d12` FREQ decks repeat their FREQ parent's FREQCALC settings and
Hartree-Fock parents stay Hartree-Fock; the DOSS example configs now give decks
CRYSTAL runs; a P1 deck from a CIF without symmetry operators holds the right
atoms; and workflow steps can optionally restart their SCF from the previous
step's density matrix (off by default). Several of these change the content of
generated decks - see Fixed below.

### Added

- **Workflow steps can restart their SCF from the previous step's density
  matrix (opt-in).** With `"guessp_restart": true` under `execution_settings`
  in the workflow plan JSON, an SP, FREQ or OPTn step the engine builds from a
  completed OPT or SP gets the predecessor's `.f9` copied to `<job>.f20` in its
  directory (the job script stages that as fort.20) and a GUESSP record before
  SCFDIR. The manual (GUESSP, pp. 114-115) requires the same symmetry and the
  same atoms, basis functions and shells in the same order, and CRYSTAL does
  not check this, so the engine only does it when both decks have the same
  symmetry records, atom list, basis set and spin treatment (UHF/ROHF/SPIN);
  the lattice, coordinates and functional may differ. It is not done when the
  follow-up sets ATOMSPIN (p. 99: "does not work with GUESSP") or either deck
  is two-component, when the predecessor left no non-empty `.f9`, or when the
  step's job script predates the `.f20` staging; the engine prints why. The
  setting is off by default, and without it the engine writes exactly what it
  wrote before. Untested on CRYSTAL.

### Fixed

- **The Crystal_d12 README says where the phonon SeeK-path path gets its
  inversion.** It still said the phonon path had only the space-group number,
  and kept a known issue about the output text being taken for a file name.
  Since that fix the parent output reaches the SeeK-path helpers as a file
  (`d12_calc_freq._output_as_file`), and inversion and cell parameters come
  from it (`d3_kpoints.detect_inversion_from_crystal_output`); the number is
  the fallback when there is no output.
- **`opt2d12 --config-file` writes Hartree-Fock decks from an HF config.** A
  config with `"method": "HF"` and a null functional (the form
  `quick_screen.json` had) stopped every file with `argument of type
  'NoneType' is not iterable`, and one naming only the method, or its flavor
  as `hf_method`, kept the parent's DFT functional. opt2d12 now reads the
  flavor from `hf_method` or `functional`, RHF when neither names one, as
  cif2d12 does, and refuses an HF config that names a DFT functional.
- **"Proceed with spglib space group" writes spglib's cell with spglib's
  group.** When a CIF's group and spglib's disagree, option 2 declared
  spglib's group number but kept the CIF's cell and atoms, so CRYSTAL applied
  the group's standard operators to a cell in another setting: rock salt given
  as its 60-degree primitive cell became an Fm-3m cube with a = 3.99 A instead
  of 5.64 A. The deck now carries spglib's standardized conventional cell and
  its asymmetric unit, in the origin the deck declares for two-origin groups.
- **A P1 deck from an Fd-3m CIF holds the structure the CIF describes.** A
  CIF with no symmetry-operator loop is expanded by ASE in origin choice 1, but
  the converter reads Fd-3m atoms at (1/8, 1/8, 1/8) as origin choice 2 - as
  the symmetrized deck ("0 0 0") and CRYSTAL's own diamond example do. The
  P1 deck of such a diamond CIF therefore held 16 atoms 1.26 A apart instead
  of diamond's 8. The P1 expansion now uses the origin the symmetrized deck
  declares for Fd-3m, and for any two-origin group when origin_setting is
  STANDARD. CIFs that list their operators are expanded as before.
- **P2/c and P2_1/c keep the primitive monoclinic SeeK-path.** Without the
  seekpath library, a band or phonon path built from a CRYSTAL output reads
  the cell parameters, and with them space groups 13 and 14 were sent to the
  C-centered monoclinic path (mS1), whose points belong to another Brillouin
  zone; the split between P and C was taken at group 11. They now get mP1,
  as SeeK-path does and as they already did without cell parameters.
- **Simple cubic groups 207-230 get SeeK-path's cP2 path.** Without the
  seekpath library every primitive cubic group took the cP1 path, whose last
  segment M-X_1 belongs to groups 195-206 only. P432, P-43m, Pm-3m and the
  other groups 207-230 now take cP2 (cP2_noinv when non-centrosymmetric), as
  SeeK-path does.
- **Static SeeK-path titles name the segments the deck writes.** Without the
  seekpath library, the title labels of the P-1 (aP3), C-centered monoclinic
  (mS1: C2, Cm, C2/m, ...), F-orthorhombic (oF1-oF3: Fmmm, Fddd), I-tetragonal
  (tI1/tI2: I4/m, I4/mmm, ...) and non-centrosymmetric F-cubic (F-43m, F23, ...)
  paths ran on where SeeK-path's path jumps, so the title had more edges than
  the deck had segments and band-plot nodes were misnamed. They now follow
  SeeK-path's path, with a "|" at each jump. The P-1 aP2 path also called
  (1/2, 1/2, 0) and (1/2, 0, 1/2) N and M; SeeK-path names them V and U. The
  coordinates are unchanged.
- **Static SeeK-path titles of the other centered lattices name their
  segments too.** The same run-on labels were in the paths used for the
  non-centrosymmetric rhombohedral groups (R3, R32, R3m, R3c: hR1/hR2),
  body-centered tetragonal groups (I4, I-4, I422, I4mm, I-42d, ...: tI1/tI2)
  and face-centered orthorhombic groups (F222, Fmm2, Fdd2: oF1/oF3), and for
  every body-centered orthorhombic group (Immm, Imm2, I222, ...: oI1) and
  every C-centered orthorhombic group (Cmcm, Cmc2_1, Cmmm, ...: oS1). They
  now follow SeeK-path's path with a "|" at each jump; the tI2 path without
  inversion also named its point G as Gamma. The coordinates are unchanged.
- **Hexagonal K and H points are written exactly in BAND and phonon paths.**
  Coordinate paths are written in units of 1/shrink, and K = (1/3, 1/3, 0) is
  only a whole number of steps when the shrink is a multiple of 3; at the usual
  16 it was rounded to 5/16. Quarter points had the same problem at a shrink
  such as 6 or 990. The shrink is now raised to the next common multiple of the
  points' denominators (16 becomes 18 for hexagonal paths), the way a shrink
  too small for the path was already raised.
- **The DOSS example configs give decks CRYSTAL runs.** Decks written from
  `doss_total_only.json`, `doss_orbital_projections.json` and
  `doss_element_orbital_auto.json` (and any DOSS deck with "print integrated
  DOS" switched on) stopped in CRYSTAL with "DOSS FORMAT ERROR IN INPUT DECK":
  the printing-option count was 1 but no printing-option record followed. That
  record (`105 -1`) is now written. `doss_total_only.json` also asked for bands
  0 to 999, which CRYSTAL refuses ("BAND RANGE NOT ALLOWED"); a band range is
  now kept within 1 to the number of AOs. The examples now write `DOSS.DAT`
  (they asked for no file at all), and "Total DOS only" gives a total DOS
  instead of per-orbital projections. All three examples were run on HPCC.
- **An `opt2d12` phonon deck with a SeeK-path band path is written.** The
  SeeK-path helpers read a `.out` file, but `opt2d12` passed them the parent's
  output text, so every such deck stopped with `OSError: File name too long`.
  They now read the same text from a temporary file, and the path matches what
  the `.out` itself gives.
- **The DAT-file and population-analysis processors open the materials
  database.** `process_calculation_dat_files` and
  `process_material_population_analysis` (`mace/utils`) imported
  `MaterialDatabase` from `material_database`, a module that no longer exists,
  and stopped with ModuleNotFoundError; they now use `mace.database.materials`.
- **Space-group tables match the International Tables and CRYSTAL.** Pbcn
  (60) was listed with two origin choices, and its "alternate origin" code
  `0 1 0` is CRYSTAL's rhombohedral-axes flag: a cif2d12 deck asked for that
  origin carried it. It now writes `0 0 0` for Pbcn with any origin option;
  every other group's origin handling is unchanged, and the list is now
  exactly the ITA two-origin groups. The spelling table maps group 90 as
  CRYSTAL prints it ("P 4 21 2", not "P 42 1 2"), maps P-42c to 112 (not
  114), and has no duplicate key; every lookup already reached the right
  number through another table, so no other deck changes.
- **`copy_dependencies.py` copies the files it lists.** Its list still used
  the names from before the scripts moved into the `mace` package, and it
  looked for `Crystal_d12/` and `Crystal_d3/` inside `mace/`, so it reported
  most files missing and copied none of the converters. It now copies each
  file from where it lives, under its current name, together with the
  modules the copied converters import (`d12_config.py`, `menu_nav.py`,
  `spglib_compat.py`, `seekpath_interface.py`). It no longer tries to copy
  `recovery_config.yaml`, which the recovery engine reads from `mace/config/`.
- **Documentation examples and paths that did not work.** The D3 batch
  example passed `--config-file doss_orbital_projections.json`, which is
  opened as given and not looked up in `example_configs/`; it now gives the
  full `$MACE_HOME/Crystal_d3/example_configs/` path. DOCUMENTATION.md listed
  three of the six `--calc-type` values of `opt2d3`, pointed at
  `Band_Alignment/` and `Post_Processing_Scripts/` without their `code/`
  prefix, and referred to a `d12creation.py` that no longer exists. It now
  also documents applying one `opt2d12` template to many structures.
- **The standard-library `queue` module is no longer replaced by
  `mace/queue`.** `mace_cli` puts `mace/` itself on `sys.path`, where the
  `mace/queue` package shadows the standard module, so the first bare
  `import queue` in the process registered `mace/queue` under that name.
  Removing an unused `import queue` from `mace/workflow/executor.py` did not
  stop this, because `pyarrow`, which `mace.database` imports, runs its own
  `import queue`. Importing `mace` now loads the standard `queue` with
  `mace/` hidden from `sys.path`, before anything else can, and `mace_cli`
  imports the job-queue package as `mace.queue` rather than `queue`.
- **A cif2d12 SLAB deck lists each atom once, at its own height.** A SLAB
  record takes the symmetry-unique atoms, with z in Angstrom from the layer
  group's origin (CRYSTAL23 manual p. 21). Handed a whole cell - which batch
  mode keeps when spglib and the CIF disagree, or with `write_only_unique`
  off - the converter wrote every atom with z = c times fractional z: a Bi2
  bilayer (P-3m1, layer group 72) got its inversion image as a second Bi at
  z = 19.10 A instead of -0.90 A, and CRYSTAL built a four-atom slab 38 A
  thick. Atoms the layer group generates from an earlier one are now left
  out, using the CIF's own operators when they match the named group's in
  number and kind (otherwise the atoms are written as given, with a
  warning). For a layer group with an operation that reverses z, the whole
  layer is moved by one offset so that the operation's plane - at
  fractional z = 0 or 1/2 in the cell - is at z = 0; the layer stays in one
  piece, even when it is centered on z = 1/2 or straddles z = 0/1, and every
  z distance in it is the cell's own. A polar-layer-group slab keeps its
  c times z heights; when it straddles z = 0/1, the atoms just below z = 1
  are written one cell lower, next to the rest of the layer.
- **The static orthorhombic-P path without inversion names its segments
  in order.** Without the seekpath library, `oP1_noinv` listed the labels
  Y-T before X-U (and Y'-T' before X'-U') while its coordinates, like
  SeeK-path's path, run X-U first, so those segments carried each other's
  labels.
- **Non-centrosymmetric structures with a 2-fold axis get the
  non-centrosymmetric SeeK-path path.** Without the seekpath library, the
  band and phonon paths read inversion from the CRYSTAL output, and the
  SYMMOPS check matched a run of six matrix elements that a 2-fold axis
  along z (and, in the hexagonal frame, an in-plane 2-fold or -6) shares
  with the inversion. Every such group - in the
  primitive lattices 16-19, 25-34, 75-78, 81, 89-96, 99-106, 111-118,
  149-154, 168-174, 177-190, 195, 198, 207, 208, 212, 213, 215 and 218 - was
  called centrosymmetric and got the path without primed points. An operator
  now counts as an inversion only when its whole rotation part is -I, and a
  SYMMOPS table without one means no inversion. The space-group-number check
  no longer reads a digit out of a symbol ("P N N 2" as group 2).
- **The static SeeK-path band paths go through the zone-boundary points.**
  Without the seekpath library, band and phonon paths come from a table in
  `d3_kpoints` that defines several lattices twice; the definitions that
  win had every coordinate doubled (body-centered cubic x4, hexagonal x6), so
  simple cubic X was (0, 1, 0) - a reciprocal lattice vector, the same point
  as Gamma - where SeeK-path and CRYSTAL23 (manual Tables 14.1-14.2,
  pp. 311-312) have (0, 1/2, 0). The paths for aP, cP, cI, hP, mP, oP, tP,
  tI and mC2 (and the aP and mC2 non-centrosymmetric ones) now use SeeK-path's
  coordinates: e.g. every centrosymmetric primitive cubic, tetragonal,
  orthorhombic, monoclinic and hexagonal group, Im-3m, Ia-3d and I4/mmm.
- **`get_auto_phonon_path` returns a path in the labels and vectors
  formats.** Both stopped with NameError, because `d12_calc_freq` checked
  `get_crystal_system_from_space_group` without importing it from
  `d3_kpoints`. Nothing calls the function today, so no deck changes.
- **An `opt2d12` SeeK-path phonon deck's title names the path it writes.**
  The title took its labels from the space-group number alone, while the
  BANDS path is chosen from the parent's output, whose lattice parameters
  and symmetry operators pick the SeeK-path variant. For AgBr in R-3c the
  title listed an 11-segment path over the 10-segment one written, and
  every such title called its path "default". The title now reads the same
  output, so it lists the written path's labels and says "SeeKPath (w.I)",
  "SeeKPath (no.I)" or "Literature" as the path was chosen.
- **The workflow planner loads without `d12_constants`.** When
  `d12_constants` or `DummyFileCreator` could not be imported, the planner
  reported it with `ui.warn` before `ui` was defined, so the import stopped
  with NameError instead of using its built-in fallbacks. `ui` is now set up
  first.
- **A mistyped answer to a D3 yes/no question is asked again.** In the
  interactive `opt2d3` setup, an answer other than y/yes/n/no (or Enter)
  counted as "no", even where the default was "yes", and the question moved
  on. It now prints "Please respond with 'yes' or 'no' (or 'y' or 'n')." and
  asks again, as the D12 tools do. Every recognized answer, and end of input,
  behave as before.
- **An `opt2d12` FREQ deck repeats its FREQ parent's FREQCALC settings.** Only
  NUMDERIV was read from the parent's FREQCALC block, so the child of a parent
  that asked for IR intensities (`INTENS / INTCPHF / ENDCPHF`), Raman
  intensities or IR/Raman spectra was written with `NOINTENS`. The whole block
  is read now, and a FREQ child written without questions (`--non-interactive`,
  or a `--config-file` without FREQ settings of its own) repeats it; RESTART
  is not repeated, as it restarts the parent's own run from the FREQINFO.DAT
  that run wrote (manual sec. 8.2, p. 219). A record the writer never writes
  (e.g. NOUSESYMM) is reported in the parse as `freq_unparsed`. The
  interactive questions still default only NUMDERIV to the parent's.
- **A Hartree-Fock parent deck reads back as Hartree-Fock.** `CrystalInputParser`
  gave no functional for a deck with no Hamiltonian keyword (CRYSTAL's default
  RHF, manual p. 123) or with `HF3C` / `HFSOL3C` (manual sec. 5.3.1, pp. 158,
  162), so such a deck was written back with a DFT block. It now reads them as
  the functionals `RHF`, `HF3C` and `HFSOL3C` (method HF), as the deck writer
  takes them, and reads SMEAR under the writer's `smearing` key as well. For
  `opt2d12`: an RHF parent's `.out` already names RHF, and SMEAR still comes
  from the `.out`, so those children are unchanged; an HF-3c or HFsol-3c
  parent's child now gets that functional, where the `.out` could give RHF and
  drop the correction (untested: no HF-3c run to hand).
- **A deck MACE wrote reads back as the same deck.** `CrystalInputParser`,
  which reads the parent deck for `opt2d12`, kept coordinates only as floats
  (`1.250000000000E-01` came back as `0.125`) and stripped the spacing of an
  EXTERNAL basis' records. It now also keeps the title, each atom record's
  coordinates and last word, and the EXTERNAL basis records as written.
  Parsing a deck and writing it back with `opt2d12`'s writer now gives the
  same deck byte for byte for all 811 decks `cif2d12` writes in the new
  round-trip test (CRYSTAL, SLAB, POLYMER and MOLECULE; internal and EXTERNAL
  basis; SP, OPT and FREQ; 80 before), for `opt2d12`'s own children of the
  real runs in `tests/data`, and for 324 of the 401 real decks of the test
  corpus apart from their title, which is `./<name>` (an older MACE took it
  from the path). The other 77 hold records the writer never writes, or in
  another order: they were edited after MACE wrote them (SUPERCEL, a RESTART
  that recovery adds to OPTGEOM, GUESSP below MAXCYCLE, RAMSPEC ahead of
  IRSPEC) or written by hand. The new keys never reach `opt2d12`'s settings,
  so its decks are unchanged.

### Removed

- Five standalone scripts that nothing runs, imports or documents:
  `mace/workflow/status.py`, `mace/workflow/callback.py` and
  `mace/workflow/check_workflows.py` (superseded by `mace status` and the
  queue manager's completion callback), `mace/utils/scf_settings_extractor.py`
  and `mace/utils/analyze_script_dependencies.py`.
- The phonon fallback k-path tables `SPACEGROUP_TO_PATH` and
  `HIGH_SYMMETRY_PATHS` (`Crystal_d12/d12_constants.py`). They gave one path
  per crystal system whatever the lattice centering (C2/m the primitive
  monoclinic path, Fmmm and Immm the primitive orthorhombic one, I4/mmm the
  primitive tetragonal one, R-3m the hexagonal one), and their only reader was
  a fallback in `d12_calc_freq.get_auto_phonon_path`, a function nothing in
  MACE calls. Its coordinate paths now all come from the centering-aware
  band-path code that its "vectors" format already used. No deck changes.

### Testing

- Tests for paths that had none: the workflow plan JSON from planner to
  executor to a job's callback (save, load, validation, queue settings),
  `mace status` and `mace completion` on real outputs (categories, zombie
  jobs, moving files, the workflow's isolated database), 'b' to go back
  through the real OPT/SP/FREQ and opt2d3 questionnaires, and the timeout
  RESTART recovery on the committed PbTiO3 and Ag2Br3 runs, end to end with
  sbatch/squeue/sacct/scontrol stand-ins on PATH.
- The corpus sweeps that skip without `test/` (deck geometry rebuild,
  EXTERNAL basis blocks, TESTPDIM insertion, outputs typed by their deck,
  settings extraction, aggregation keys, timeout RESTART) also run over the
  real decks and outputs committed under `tests/data`, which now include the
  two original ECP OPT decks (`tests/data/samples/ecp_decks`).
- Three known bugs are pinned as expected failures: at the OPT
  convergence-level menu an answer outside 1-4 is taken as Custom, and in
  the FREQ menu an answer outside 1-3 for the IR method (KeyError) or a
  non-number for NUMDERIV (ValueError) stops the questionnaire.
- CI has a second job with ase, spglib and seekpath installed
  (`requirements-optional.txt`), so the tests that need them run there.

## [1.1.2] - 2026-09-29

Everything since 1.1.1. Decks MACE derives from a finished calculation now keep
the parent's method and settings; `opt2d12` prompts default to the parent's
values and a saved template can be applied to many structures at once; OPT jobs
that run out of walltime continue from their last step (`OPTGEOM RESTART`, with
a fallback when the restart itself aborts); calculation types are read from a
file's records rather than its name; and a series of CRYSTAL23-conformance,
job-script and recovery fixes. Several of these change the content of generated
decks - see Fixed and Changed below.

Conformance work traced from a user report: every hybrid lead perovskite died
with `ERROR **** LoadBa **** UNIT CELL NOT NEUTRAL` under HSE-3c, on cells that
are neutral. Auditing that one bug against the CRYSTAL23 manual turned up a
family of others. Every behavioral change below was run through
CRYSTAL/23-intel-2023a on real hardware, not just reasoned from the manual.

### Fixed

- **A POLYMER or SLAB deck made from a `.out` alone keeps the parent's rod or
  layer group.** `opt2d12` wrote whatever space group it had as the group
  record. With the parent `.d12` present that was the parent's own record, so
  every existing child was right (checked: all 162 SP/OPT/FREQ children of the
  27 slab decks in `test/`). From the `.out` alone it was not: a POLYMER
  output's "CORRESPONDING SPACE GROUP : P 65" line was read as 3D space group
  170 and written as the rod group, which CRYSTAL refuses (rod groups run
  1-99, layer groups 1-80), and one inside the range names a different group.
  A SLAB fell back to P1 instead of its layer group. The child now takes the
  group from the parent deck or the `.out`'s own "TWO-SIDED PLANE GROUP N." /
  "POLYMER GROUP N." line, never from a 3D analysis, and a group outside the
  range is refused before any deck is written.
- **A SLAB deck's k-point mesh keeps its layer group's symmetry.** A mesh
  `opt2d12` generates (a child made from the `.out` alone) or `cif2d12` writes
  comes from the conventional a and b, and was only equalized for 3D decks. In
  a centered-rectangular layer group the two primitive directions are
  equivalent, so graphene in layer group 47 got `SHRINK 0 36 / 18 10 1` and
  CRYSTAL stopped with "SHRINK BREAKS SYMMETRY". Square, hexagonal and
  centered-rectangular layer groups (CRYSTAL numbers the last 10, 13, 16, 22,
  26, 35, 36, 47, 48) now get one factor for both in-plane directions; oblique
  and primitive rectangular groups and POLYMER meshes are unchanged, and a
  child made with the parent `.d12` still takes the parent's own SHRINK.
  Checked with real SCF runs of CRYSTAL/23 on HPCC: layer group 47 from
  `opt2d12` and from `cif2d12` (refused before, converged now), 37 (18 10 1
  kept) and 80, and rod groups 28 and 51.
- **The example configs load in `mace convert --batch --options_file`.** None
  of the eight `Crystal_d12/example_configs/*.json` did: they wrap their
  settings in `{"version", "type", "configuration"}` and spell them the
  opt2d12 way (`functional`, `dispersion`, `scf_settings`), and every run
  stopped with `KeyError: 'dimensionality'`. The loader now unwraps the file
  and maps those names onto cif2d12's. What a config leaves out gets the
  interactive defaults (3D `CRYSTAL`, the CIF's space group written as its
  asymmetric unit, INTERNAL basis), and a file that cannot describe a deck
  (no functional, an unknown method, calculation type or symmetry setting)
  is refused with the reason and a non-zero exit. Each config was converted
  from real CIFs and checked by CRYSTAL23 (`mace preflight`).
  A flat options file saved by `--save_options` or the workflow planner
  writes the same decks as before - checked byte for byte on all 168 corpus
  CIFs with 18 such files - with one deliberate exception: a lowercase
  `"calculation_type": "opt"` used to fail the comparison with `"OPT"` and
  silently write a single point with `_opt_` in its name; it is now read as
  OPT, so the deck gets its OPTGEOM block and the name reads `_OPT_`. The
  basis set is written exactly as the file spells it (`DEF2-MSVP` stays
  `DEF2-MSVP`), and a 3c method paired with another basis is written as
  asked with a warning: CRYSTAL23 runs HSE-3c on POB-TZVP-REV2, which the
  lead perovskites need because its internal def2-mSVP has no Pb.
  `phonon_bands.json` now names the 2x2x2 `SCELPHONO` supercell that
  `FREQCALC DISPERSION` needs (without it CRYSTAL23 stops with
  `MAKE SUPERCELL WITH SCELPHONO`) and writes its phonon band path as
  k-point coordinates, since CRYSTAL23 rejects the label form there
  (`FORMAT ERROR IN FREQCALC INPUT DECK`).
- **`mace opt2d12 --config-file` reads the example configs too.** It also
  took the wrapper for the settings and crashed. `quick_screen.json` now names
  its HF flavor (`"functional": "RHF"`) so both converters read it the same
  way.
- **`d12_from_config.py` runs.** It passed the input file as an argument
  neither converter accepts, and did not recognize a CRYSTAL output that
  starts with MPI start-up lines. It also reports a file for which no deck
  was written as a failure (and exits non-zero) instead of "Successfully".
- **`mace convert --batch` exits non-zero when it writes nothing.** A refused
  options file, or a batch in which every CIF is refused (e.g. HF-3c's MINIX
  on a Pb structure), printed the reason and exited 0, so the workflow
  executor - which only checks the exit status - carried on with no decks.
- **The built-in `3c_composite` template uses def2-mSVP**, the basis PBEh-3c
  is defined on, instead of MINIX (HF-3c's). The basis now comes from the
  `basis_requirements` table rather than a second copy; a configuration that
  names a 3c method and no basis gets that basis.
- **cif2d12 FREQ decks follow the lattice centering for the phonon path.** The
  automatic phonon-dispersion path read the centering only from a CRYSTAL
  output, so every deck made from a CIF got the primitive path: Fd-3m
  diamond got the simple-cubic M-G-R-X-G where opt2d12 writes X-G-L-W-G for
  the same structure. cif2d12 now takes the letter from the space group
  symbol and writes the same path as opt2d12.
- **Phonon dispersion is refused off a 3D crystal, and no partial deck is
  left.** `opt2d12 --config-file phonon_bands.json` on a SLAB parent crashed
  in the title (no space group to take the path from) and left a 0-byte
  deck; on a MOLECULE it wrote `SCELPHONO` + `DISPERSION`, which CRYSTAL23
  stops with `SUPERCELL OPTION NOT ALLOWED FOR MOLECULES`. The 3x3
  `SCELPHONO` matrix both converters write is also rejected for a SLAB
  (`THE SUPERCELL IS OF ZERO VOLUME`; a slab takes 2x2), and the automatic
  path needs a 3D space group. Both converters now refuse dispersion for a
  MOLECULE, SLAB or POLYMER with the reason, and
  write every deck to a hidden part file that is renamed into place only when
  complete, so an abort or a crash never leaves a 0-byte or truncated deck.
- **`opt2d12 --output-dir` holds the deck when `--out-file` is an absolute
  path.** The new name was built from the parent's full path, and joining an
  absolute path onto the output directory discards the directory, so the
  deck was written next to the parent (into the test corpus, for one run).
- **`mace convert --batch` never reads the terminal.** On a structure whose
  atoms are all symmetry-unique (every P1 CIF), the symmetry step asked "Use
  the 'reduced' structure anyway?", hit end of input and reported "Error
  during symmetry analysis" before carrying on - 85 of the 168 corpus CIFs.
  Batch mode now takes symmetry from the options file (`symmetry_handling`,
  `write_only_unique`, `symmetry_tolerance`, now documented) and gives every
  question an interactive run would ask the prompt's own default, so the
  decks are byte-for-byte the ones written before, without the error. A CIF
  with no space group is skipped with a message instead of prompting, and a
  batch run without spglib says so once at the start.
- **A walltime-killed geometry optimization continues where it stopped.**
  When an OPT runs out of time after at least one optimization step, the
  recovery adds `RESTART` to the OPTGEOM block of the same deck, so the new job
  picks up the earlier steps from OPTINFO.DAT in the same scratch directory
  (CRYSTAL23 manual 7.4.3) and uses the killed run's last density matrix as
  the SCF guess. A job killed in its first SCF has no OPTINFO.DAT and starts
  over as before. The job script checks for OPTINFO.DAT again on the compute
  node and falls back to a fresh start if it is missing. The killed run's
  output is kept as `<job>.out.timeout1`, `.timeout2`, ...
- **A RESTART rerun that aborts continues as a fresh optimization from the
  best geometry reached.** Measured on HPCC: the rerun re-evaluates the
  lowest-energy point, sees almost no energy change, shrinks the trust radius
  to zero and dies in `MPI_Abort` (`ERROR **** BFGS_ **** PXK TOO SMALL` only
  in the scratch `fort.87`; SLURM says COMPLETED). This is now recognized
  (error type `opt_trust_radius_error`, up to `max_retries` 2) and the same
  deck is resubmitted without `RESTART`, starting from the lowest-energy
  point reached by the runs of that deck (energies from runs that started
  from another geometry are not comparable: CRYSTAL fixes its integral
  screening at the starting geometry). Only the cell parameters and atom coordinates
  change - read from the geometry CRYSTAL prints at every optimization point,
  in the deck's own frame - and the deck as it was is kept first as
  `<job>.d12.orig` (then `.orig2`, ...; a backup is never overwritten). The
  aborted output is kept as `<job>.out.optabort1`, ... A timed-out OPT whose
  scratch directory has lost OPTINFO.DAT starts from its best point the same
  way instead of from the beginning. Only 3D decks given by space group are
  rewritten; for anything else the job is not resubmitted.
- **CRYSTAL's own error is read from the scratch `fort.87`** when the `.out`
  ends without CRYSTAL's normal end, so such aborts get a real error type (or
  `crystal_error` with CRYSTAL's message) instead of `unknown_error`.
- **Per-error `max_retries` is enforced** across the job's recovery lineage,
  on top of the overall limit of recovery attempts (the built-in default for
  timeouts is now 2, as in `recovery_config.yaml`).
- **Job scripts written before the RESTART staging existed get it on
  recovery.** A workflow copies the job-script generator into
  `workflow_scripts/` when it is planned, so the job scripts of a workflow
  planned before this release run a RESTART deck without checking for
  OPTINFO.DAT. The timeout recovery adds the current staging to the copy of
  the script it resubmits (the original is left alone), unless the script
  handles `fort.20` in some other way. Such a workflow's later steps are still
  first submitted with the old scripts; re-plan it to update them.
- **An empty `<job>.f9` is no longer staged as the GUESSP guess.** A run
  CRYSTAL aborts during an optimization still copies its (empty) fort.9 back.
- **The doubled walltime stays within the queue's limit.** It is checked with
  SLURM when the job is resubmitted (`sbatch --test-only`, plus the MaxTime of
  the partition the job runs in): 7 days on the general partitions and
  mendoza_q, 14 days for jobs submitted with `-A mendoza_q_long`. A job is
  never moved to another partition or account. A job already at the limit is
  resubmitted at the same walltime only when it can get further than last
  time - an OPT continuing with RESTART or from its best point. Anything else
  (an SP or FREQ, an OPT killed in its first SCF) would time out again, so it
  is not resubmitted and the log says so. `max_walltime` is used only when
  SLURM cannot be reached.
- **Timeouts are recognized at all.** SLURM writes the time-limit notice to
  the job's `-o` log and leaves the `.out` cut off mid-line, so a timed-out job
  was classified as an unknown error and never recovered. SLURM's TIMEOUT
  state, or that notice in the job's log, now marks it as a timeout.

- **The calculation type is read from a file's records, not its name or
  title.** `_opt` matched `_optimized`, so the queue manager typed every
  chained deck (`X_opt_..._optimized_sp_..._optimized`) submitted without an
  explicit type as an OPT; on the corpus that was every SP and FREQ deck and
  most BAND, DOSS, CHARGE+POTENTIAL and TRANSPORT decks. Keywords in a deck or
  output title (`..._BULK_OPTGEOM_...`) no longer make a run look like an OPT,
  CHARGE+POTENTIAL decks (ECH3/POT3) are no longer typed BAND, the recovery
  detector no longer reports FREQ and properties outputs as SP, DOSS outputs
  are no longer stored with band-structure fields, and `mace analyze
  --filter-type` matches outputs again. A deck's own records decide (OPTGEOM,
  FREQCALC, the properties keywords); a name is only a tie-break.
- **Generated SP, FREQ and OPT2 decks keep the parent's settings.** Decks the
  workflow engine derives from a finished calculation were quietly changing
  the method. Found by regenerating decks from real parents through every
  engine path and comparing them keyword by keyword with the parent:
  - the functional was guessed by substring, so PBE0, PBEsol, PBESOL0, PBEh-3c
    and LC-wPBE parents became PBE, UHF became RHF, and the no-plan SP path
    turned HF parents into HSE06-D3;
  - an HSEsol-3c SP parent produced FREQ/SP/OPT2 decks labeled `HSESOL3C-D3`
    (3c methods already contain D3 and gCP), or crashed before writing one;
  - the two-number `SHRINK IS ISP` form, the most common in practice, was
    regenerated from the cell (`5 10` became `7 14`, some meshes coarser), and
    anisotropic meshes such as `30 30 10` were flattened;
  - FMIXING, MAXCYCLE, BROYDEN, LEVSHIFT, SPINLOCK and BIPOSIZE/EXCHSIZE were
    reset to defaults, and OPT2 decks lost MAXTRADIUS or gained tolerances the
    parent never set;
  - a plan's FREQ tolerances and SP overrides were never applied;
  - with no plan, SP decks reset tolerances to Standard, added or dropped D3,
    and replaced the parent's own EXTERNAL basis with the library copy.

  The tolerance, basis, D3, SCF and SPINLOCK prompts now default to the
  parent's value; an explicit answer or plan setting still wins.
  A saved `--config-file` applied to a different material still gets a
  k-mesh from its own cell.

- **`opt2d12` prompts default to the parent's settings.** Pressing Enter now
  keeps what the parent had: OPT type and convergence (including tolerances
  that match no preset), MAXTRADIUS, level shifting, HISTDIIS, GUESSP, the
  DFT grid (now actually asked), CVOLOPT, and ITATOCEL/INTREDUN types.
  Answering "yes" to level shifting on a parent without it now takes effect,
  and a "no" to MAXTRADIUS survives `--save-options`/`--config-file`.
- **Parent functionals are kept exactly or flagged.** Functionals written as
  EXCHANGE/CORRELAT/HYBRID records were reduced to the exchange name, so a
  PBE0 written that way became PBE. Those records, range-separation records
  (SR-OMEGA, SR-HYB, ...), LSRSH-PBE's value line and a separate DFTD3 or
  GRIMME block are now carried over verbatim. A parent functional CRYSTAL23
  does not accept (e.g. B2PLYP, SCAN-D3) now prompts for a replacement, with
  HSE06 as the default; paths that cannot ask print a warning.
- **Deck titles are no longer read as keywords.** A title such as
  `..._BULK_OPTGEOM_...` made an SP parent look like an OPT and moved its SCF
  settings into the child's OPTGEOM block.
- **An OPT in an SP-first plan is built from the SP.** The engine's CIF
  re-conversion for this case passed flags NewCifToD12 has never accepted
  and always failed; it has been removed. An OPT planned after BAND, DOSS, TRANSPORT or
  CHARGE+POTENTIAL is built from the last OPT or SP; after TRANSPORT and
  CHARGE+POTENTIAL the workflow used to stop.
- **A FREQ parent's NUMDERIV is kept** in a follow-up FREQ deck, and is the
  default at the NUMDERIV prompt.

- **Basis-set coverage is measured, not assumed.** CRYSTAL counts neutrality as
  basis-set shell charges against nuclear charge, and its internal def2-mSVP
  library is broken for Pb. MACE emitted those decks silently because the
  compatibility check guarded on `basis_set in INTERNAL_BASIS_SETS` and the 3c
  sets have no entry there, so the element loop never ran. Coverage for every
  element 1-99 across all 12 internal basis sets was measured by running
  CRYSTAL23 on one-atom cells; raw results and the scanner live in
  `tests/basis_coverage/`. The hand-written ranges were wrong in the dangerous
  direction - POB-TZVP-REV2 claimed He, Ne, Ar and Tc. External sets are now
  checked for the file the run would actually read, since `read_basis_file`
  returns `""` for a missing one and silently drops that basis block.
- **An EXTERNAL basis is no longer truncated.** The basis block is terminated by
  its own `99 0` record, but the parser matched that as a *substring*. Basis and
  ECP data are columns of numbers and `99 0` occurs inside them constantly:
  lead's ECP line `12.296303 281.285499 0` ends `...499 0`, so the parser stopped
  mid-ECP and dropped Pb and every element after it. CRYSTAL rejected the result
  with `ERROR **** INPBAS **** FORMAT ERROR IN INPUT DECK`. Measured over the
  corpus, 13 of 106 EXTERNAL decks truncated this way, every one Pb-bearing;
  all 106 now extract byte-for-byte. This is why OPT steps succeeded while every
  SP failed - OPT decks come from a CIF, SP decks are regenerated from the OPT's
  D12 through this parser.
- **Deck-breaking keyword errors.** `functional_keyword_map` rewrote three
  correct CRYSTAL keywords into strings that appear nowhere in the manual: VBH,
  PWGGA and WCGGA became VBHLYP, PW91GGA and WCGGAPBE. BROYDEN was written bare,
  without the W0/IMIX/ISTART record it requires. `OPT_TYPES` offered INTONLY and
  ITATOCELL, neither a CRYSTAL keyword; both are now ATOMONLY. The planner
  emitted prose spellings (HF-3C, M06-2X) where the input keywords are HF3C and
  M062X, offered "HF" which is not a Hamiltonian, and appended `-D3` to any
  functional rather than the ten the manual parametrizes.
- **Silently wrong geometry.** Rhombohedral cells written with IFHR=1 emitted
  `a c` where the manual requires `a alpha`, so alpha was read as 5.13 degrees
  instead of 55.29 - a collapsed cell, no error raised. SLAB decks always wrote
  three cell parameters instead of the minimal set, so CRYSTAL consumed `b` as
  the atom count.
- **SLAB and POLYMER group numbers.** The record after SLAB is a *layer* group
  (Appendix A.2, IGR 1-80) and after POLYMER a *rod* group (A.3, IGR 1-99), but
  the converter wrote the 3D space-group number into both. A hexagonal slab
  (space group 191) made CRYSTAL MPI_Abort having written no `fort.87` at all,
  so MACE's own error classification saw nothing. POLYMER failed more quietly,
  since a wrong number is usually inside 1-99 and simply builds a different
  chain. The reverse map is deliberately partial - 45 of 230 space groups for
  layer groups, 75 for rod groups - and refuses rather than guesses where the
  appendix row is not in the International Tables first setting or where several
  candidate orientations exist.
- **Slabs whose symmetry axis is off the in-plane origin are refused.** Every
  layer group the map can produce except P1 carries a rotation axis along z that
  CRYSTAL places at the in-plane origin before expanding the asymmetric unit
  about it. A structure whose axis sits elsewhere expands into a different slab
  and runs to completion looking correct. This is a necessary condition, not a
  sufficient one; `mace preflight` remains the authoritative check.
- **Silently wrong properties.** Four BAND fallback paths wrote fractional
  k-points where CRYSTAL expects integers in units of 1/ISS, aborting the read or
  collapsing the path to GAMMA. IRSPEC was suppressed whenever no dielectric
  tensor was supplied, so IR spectra were never generated at all. SCELPHONO was
  written inside FREQCALC rather than the geometry block, and with three values
  where a nine-real expansion matrix is required. POTC's ICA was off by one.
- **HF plus an external basis never closed the geometry block**, so every
  RHF/UHF deck built from a CIF aborted immediately.
- **The workflow dropped a configured node exclusion.** The planner collects one
  and writes it into the scripts it generates, but Phase 0 regenerates every
  script from the plan at execution time and discarded it - nothing in the
  resource mapping matched `--exclude`. Workflow jobs therefore ran with no
  exclusion while `mace submit`, which honors the same setting, kept it. Only an
  explicitly configured exclusion is written; with none, the template is
  unchanged.
- **Unattended runs no longer die on a prompt.** Three `stdin.isatty()` sites
  were unguarded, including the missing-element prompt - which, now that the
  compatibility check actually fires, would have hit `EOFError` mid-sweep. The
  batch symmetry-mismatch path likewise reaches an explicit logged decision
  instead of surfacing as "Error during symmetry analysis".
- **Documentation version drift.** The README banner still said 1.1.0. The
  single-source version test only scanned `.py` files and `mace_cli`, so a
  version written in prose had nothing holding it to the package; it is now
  pinned. Historical "NEW in v1.1.0" notes and the v1.0.0 Zenodo citation are
  deliberately left alone.
- **A job no longer runs CRYSTAL on an empty INPUT when `$SCRATCH` is empty.**
  On some nodes (agx-000) `$SCRATCH` is empty inside the job even under
  `bash --login`, so the scratch directory became `/crys23`, nothing could be
  staged there and CRYSTAL stopped with `END OF DATA IN INPUT DECK` (reproduced
  on HPCC with the old script). The OPT/SP/FREQ and properties job scripts now
  check the scratch directory before staging into it and otherwise use, in
  order, `/mnt/scratch/$USER` (what HPCC sets `$SCRATCH` to, so the same
  directory), `.mace_scratch/` in the submit directory, then `$TMPDIR`, saying
  which in the job log. With none writable the job stops before CRYSTAL runs,
  and `<job>.out` then holds only that error (the previous output is kept as
  `<job>.out.prev<N>`, or overwritten where it cannot be moved), so an earlier
  run's results or error are never read as this one's. The stop is classified
  as `scratch_error` (`scratch` in `mace check`) and is not recovered
  automatically: every fallback, the shared submit directory included, was
  unwritable, so a resubmission would stop the same way. The directory used is
  recorded as `.<job>.scratch` in the submit directory; the recovery reads it
  to find OPTINFO.DAT and fort.87, and a RESTART rerun that lands in a
  different directory takes OPTINFO.DAT, fort.20 and fort.9 together from
  whichever directory has the newer OPTINFO.DAT.
  When `$SCRATCH` is empty where the recovery runs, it now rebuilds it the same
  way instead of treating the scratch directory as unknown.
- **`recovery_config.yaml` is read.** The recovery engine only looked for the
  file in the directory it ran in, so the one shipped in `mace/config` never
  applied. It now uses an explicit `--config` file, else `recovery_config.yaml`
  in the current directory, else the shipped one. A file is merged into the
  built-in defaults key by key, where it used to replace the whole
  `error_recovery` section (so a partial file silently dropped every recovery it
  did not mention). An entry naming a handler that does not exist is reported;
  for an error type MACE recovers, the built-in handler is used with the
  entry's other settings, so its `max_retries` still counts and
  `manual_escalation` means `max_retries: 0` - a file can never switch on a
  recovery it switched off. The shipped file named five handlers that do not
  exist; it now lists exactly the recoveries MACE performs, with the built-in
  values. With no `recovery_config.yaml` in the job directory (the usual case)
  every recovery runs as before. An older copy of the shipped file in a job
  directory (the legacy `copy_dependencies` put one there) still keeps
  disk-space clean-up off (`max_retries: 0`), but is now merged instead of
  replacing the section, so the recoveries it does not mention - the newer
  optimization fresh start for a collapsed step size - are no longer dropped.
- **`opt2d12 --directory DIR --config-file T` no longer asks, or stops, per
  file.** It asked "Apply these settings from config file? [Y/n]" for every
  file; with nothing on stdin each file logged "EOF when reading a line", no
  deck was written, and the run exited 0. A single `--out-file` with nothing on
  stdin (or a closed one) failed the same way. See Added for the batch run.
- **A saved `opt2d12` template applies to other structures.** Settings saved
  with `--save-options` from a parent with an EXTERNAL basis stored the marker
  "EXTERNAL (from original D12)" as the basis; applied with `--config-file` to
  any internal-basis parent the deck failed with "External basis set path not
  configured properly" (78 of the 118 `test/OPT` parents with the report's
  Ag1Br1 template). That marker now means "each structure's own parent basis":
  an external-basis parent keeps its own basis records, an internal one its
  named basis. A template that names an internal basis (POB-TZVP-REV2) or an
  external basis directory still applies it to every file. Templates saved by
  earlier versions load and follow the same rule.
- **A deck that moves an external-basis parent to an internal basis writes
  plain atomic numbers.** The parent numbers ECP atoms by its basis (silver
  247); under BASISSET the deck now writes 47, and the basis-coverage check,
  which skipped every such deck, runs on it (an HSESOL3C template on the five
  lead parents in `test/OPT` is now refused: SOLDEF2MSVP has no Pb).
- **A template from a P1 structure no longer writes every atom of a symmetric
  one.** Its "write all atoms" was applied as is, so an HSESOL3C template saved
  from a molecule wrote diamond's two carbons under space group 227 (31 of 118
  `test/OPT` decks). A structure with symmetry is written as its asymmetric
  unit.
- **A lone `opt2d12 --out-file X.out` uses the `X.d12` beside it.** Without
  `--d12-file` it ran from the `.out` alone, with or without `--config-file`
  (a shell glob that matched one file did the same), so the parent deck's
  settings were silently replaced by what the `.out` shows: Ag1Br1's external
  ECP basis became POB-TZVP-REV2, while the log said the parent's basis was
  kept. It is now paired like each file of a batch; a file with no `.d12`
  beside it says it is converted from the `.out` alone.
- **`opt2d12` never answers the basis-coverage question for you.** With
  `--yes`, `--non-interactive` or a `--config-file` batch, a basis that lacks
  an element (SOLDEF2MSVP and Pb) still asked "Do you want to continue
  anyway?" at a terminal, and Enter wrote a deck CRYSTAL rejects. That file
  now fails with the reason, the same with a terminal as without. With stdin
  closed (`<&-`) opt2d12 crashed with AttributeError where it checked for a
  terminal; it is treated as nobody to ask.

### Added

- **The `.d12` parser reads the whole geometry input**: the space, layer, rod
  or point group record, CRYSTAL's IFHR (rhombohedral axes) flag, the cell
  record expanded to a, b, c, alpha, beta, gamma, and every atom (atomic
  number and coordinates). It used to stop at the space group. Every CRYSTAL
  and SLAB deck in `test/` (137) is rebuilt from the parse, record for record,
  by MACE's own deck writer. `opt2d12` still takes a child's geometry from the
  `.out`: its decks are byte-identical to before for all 1458 SP/OPT/FREQ
  children of the `test/OPT` and `test/SP` parents. A deck that names its
  space group by symbol (IFLAG = 1) is read too, in the spaced form CRYSTAL
  takes ("F M 3 M", "P 21/C", "P -4 21 M", "R -3 C"); a spelling CRYSTAL23
  refuses or misreads ("FM3M", "F M -3 M", "P -4 2 1 M") is reported in the
  parse as `geometry_unparsed` instead of silently leaving the geometry out.
- **`mace preflight`** - runs CRYSTAL over a copy of a deck with a TESTPDIM
  record inserted. TESTPDIM stops after the whole input is read and symmetry
  analyzed, which is late enough to catch a bad group, a bad lattice record, or a
  basis set with no functions for one of the elements. Measured at about a second
  per deck, against a queue wait to learn the same thing. A run that produced no
  `fort.87` *and* no success marker counts as a failure, because that is exactly
  how the hexagonal slab died.
- **One `opt2d12` template for many structures.** `--config-file` applies to
  every file of `--directory DIR` or of several `--out-file` paths (a shell
  glob such as `opts/*.out`; each `.out` is paired with the `.d12` of the same
  name beside it). Before any file it prints the plan (config, file count,
  output directory, the settings it applies) and, at a terminal only, asks
  once "Apply to all N files? [Y/n]"; `-y`/`--yes` skips that, and with no
  terminal nothing is asked. A single file still asks at a terminal, and a
  piped "y" works as before. Each file gets a status line and the run ends
  with "N written, M failed" and each failure's reason; it exits non-zero if
  any file failed or none was written (as does any `--directory` run now,
  with or without a config; files are taken in name order). Nothing is asked
  per file: a question a file would need (a basis without one of its
  elements) fails that file instead. A path given twice is converted once,
  and two inputs whose decks would have the same name in the same directory
  (`dupA/X.out` and `dupB/X.out` with one `--output-dir`) both fail rather
  than one overwriting the other. A parent optimization CRYSTAL never finished
  (no OPT END: killed, out of time) or stopped unconverged at the cycle limit
  ("OPT END - FAILED", which prints no final geometry) is still converted, from
  its starting geometry, and flagged on its line and in the summary: "N
  written (K from unfinished or failed optimizations), M failed". On the 118 `test/OPT` parents the batch
  decks are byte-identical to the single-file config path run once per file,
  for templates saved from an internal-basis, an external-basis and an
  HSESOL3C parent.
- **SLABCUT**, opt-in via `options['slabcut']`. The manual builds a slab from the
  3D structure and derives the layer group itself, sidestepping the orientation
  ambiguity that forces a refusal above. It needs two runs - a SLABINFO probe to
  number the atomic layers, then the real cut.
- **GUESSP SCF restart.** Every run already saved its converged density matrix as
  `$JOB.f9` and nothing ever read one back. CRYSTAL reads the guess from
  `fort.20`, so the job script now stages one. Measured on the same MgO cell,
  functional and basis: cold start -275.14904353964 AU in 11 cycles against
  -275.14904354956 AU in 5. It is opt-in - a staged matrix is only a valid guess
  for the same geometry *and* basis set. Where no matrix exists the script strips
  the GUESSP record from the scratch copy, because CRYSTAL does not fall back to
  the atomic guess; it stops with
  `ERROR **** GUESSP **** COPY OF WAVEFUNCTION FILE fort.20 CAN NOT BE FOUND`.
- **A stale node-exclusion warning.** `MENDOZA_NODES` is a hardcoded list and the
  partition is not static. A retired node leaves a harmless dead entry, but a
  *renamed* node silently stops being excluded while the menu still reports that
  it is. The exclusion menu now checks the list against `sinfo` and says
  something only when there is drift, staying silent off-cluster or when the
  check fails.
- **ECHG map planes can come from a config** instead of only interactive
  prompts, so an ECHG deck is reachable from a workflow at all.

### Changed

- **One set of convergence presets.** The planner, `opt2d12`, `cif2d12` and
  the quick-start plan share `opt2d12`'s Standard / Tight / Very tight tiers
  for OPT convergence and SCF tolerances. The planner's default OPT is now
  Standard (TOLDEG 0.0003, TOLDEX 0.0012), which it previously set 10 times
  tighter; planner steps with no settings of their own inherit the parent's.
  The planner's ATOMSONLY is corrected to ATOMONLY.
- **FREQ decks default to Very tight SCF tolerances** (TOLINTEG 9 9 9 11 38,
  TOLDEE 11) on every path unless a value is given.
- **NUMDERIV is written only when asked for.**
- **The basis-set menu asks the measured tables.** For any structure with max
  Z > 36 it previously offered only POB-DZVP and POB-TZVP, neither of which
  carries Pb, while filtering out POB-TZVP-REV2, which does - the menu was itself
  a cause of the reported failure. It now falls back to an external set when
  nothing internal covers the structure.
- **VBH, PWGGA and WCGGA are emitted as EXCHANGE/CORRELAT pairs**, which is how
  CRYSTAL exposes them; there is no standalone keyword. The pairings are the
  manual's own. The input parser reads such pairs back to the single name MACE
  uses - the same gap already existed for PBESOL and SOGGA, whose decks never
  round-tripped either.
- **The SPINLOCK prompt no longer claims -1 gives an antiferromagnetic guess.**
  It does not: SPINLOCK locks the cell total n_alpha - n_beta. The manual's AFM
  recipe needs ATOMSPIN, which MACE does not implement.
- **`FUNCTIONAL_KEYWORD_MAP` is deleted** rather than corrected. It was imported
  in one place and never read there, and half its entries were wrong in ways that
  would have been silent - LC-wPBE and LC-BLYP, both range-separated hybrids,
  were mapped onto Wu-Cohen exchange records.
- **`opt2d12 --save-options` stores settings, not a structure.** The template
  no longer holds the parent's atoms, optimization log, external basis records
  or k-point mesh (the report's template drops from 90 KB to about 1 KB). No
  opt2d12 question sets the mesh, so the stored one was always the parent's,
  and it made every other structure's mesh be regenerated from its cell
  (Ag1Cl3's SHRINK 8 16 became 9 18). Each structure now keeps its own
  parent's SHRINK, also with a template saved earlier: a config's `k_points`
  is not applied. To give every file one mesh on purpose, write
  `"k_points_for_all_files": "8 16"` (or `"8 8 8"`, or one number) into the
  config by hand; it is written exactly as given.
- The interactive CIF-converter banner credits its author only; the trailing
  tool-attribution clause is gone, and a test keeps it that way.

### Testing

771 tests at the start of this work, 1074 now, with the regression tests
asserting against real decks under `test/` rather than fixtures wherever one
exists.

## [1.1.1] - 2026-08-18

Verified end-to-end on MSU HPCC (SLURM + CRYSTAL23): a bare submission runs only
what was submitted, and a `--progress full_electronic` run drove
OPT → SP → BAND + DOSS to completion inside its own plan directory.

### Changed

- **A manual submission no longer starts a workflow.** Every job script MACE
  writes ends with the queue-manager completion callback; outside a workflow
  that callback used to adopt every untracked `.d12`/`.d3` in the directory
  tree and then progress the completed job from built-in defaults (OPT → SP,
  SP → BAND + DOSS) inside a synthesized `workflow_outputs/workflow_<time>/`
  directory. A hand-run `mace submit` now runs exactly what was submitted;
  progression requires a plan. `MACE_PLANLESS_PROGRESSION=1` restores the old
  behavior. `mace manager` and `--callback-mode submit_new` are unchanged —
  keeping the queue fed is what they are for.

### Added

- `mace submit --progress TEMPLATE|interactive` — plan the steps that should
  follow decks you built by hand, then run them as each job completes. Writes
  a real workflow plan (no CIF conversion: the existing decks are the starting
  point) and stamps each submission with its workflow ID, so progression
  follows the plan rather than defaults. `interactive` uses the planner's own
  step prompts. Implies `--track`. A deck may enter the sequence at any step.
- `mace submit --walltime TIME` — override the SLURM time limit for a
  submission instead of taking the per-calc-type defaults (OPT 7 days, SP 3
  days). Short jobs queue sooner, which matters for test and QA runs. Applies
  to the manual D12/D3 submitters, the tracked path, and every step of a
  `--progress` plan.
- Short flags for `mace workflow`: `-i/--interactive`, `-e/--execute`,
  `-q/--quick-start`, `-s/--status`, `-T/--show-templates`, `-c/--cif-dir`,
  `-d/--d12-dir`, `-w/--workflow`, `-W/--work-dir`, `-D/--db-path`,
  `-j/--max-jobs`.

### Fixed

- **`mace opt2d12 --calc-type X --non-interactive` no longer dies with EOFError**
  when nothing is on stdin - the form MACE's own help documents. It walked the
  interactive settings flow (the workflow engine drives that flow with scripted
  answers) and crashed at the first prompt. When no answers are available it
  now keeps the settings extracted from the source calculation. The engine's
  generated decks are byte-identical before and after.
- **`mace opt2d12 --output-dir` is honored.** It was parsed and the directory
  created, but the path never reached the writer, so decks always landed in the
  current directory. The deck's CRYSTAL title line still carries only the file
  name.

- **Follow-up steps could be orphaned from their workflow.** In an isolated
  context the completion callback re-registers a finished job from its output
  file, and that scan recorded no workflow metadata. Progression still found
  the plan (it falls back to `$MACE_WORKFLOW_ID`), but the output-directory
  resolver read the same empty settings and minted a fresh
  `workflow_<timestamp>` directory with no plan file — so the step it generated
  was stamped with a dead id, and when that step finished no plan could be
  found and the chain stopped. The resolver now uses the same environment
  fallback, and the scan stamps the workflow id onto the records it creates.
  Previously masked: the old no-plan branch emitted default BAND + DOSS
  regardless, so the chain looked correct while the id was already wrong.
- `WORKFLOW_TEMPLATES` was missing `opt_sp_freq`, which the CLI already
  accepted.
- **Template BAND steps used a lower-quality k-path than the interactive
  planner.** `seekpath_full` is the only flag that makes the D3 generator take
  the SeeK-path (HPKOT) branch, and the quick-start / `--progress <template>`
  BAND config never set it — so those BANDs fell back to the built-in
  extended-Bravais tables while the planner's expert config got the full path.
  Wrong paths only for non-cubic lattices, and silent either way. The flag is
  now requested unconditionally: plans are built on a login node while the D3
  is generated later on a compute node, so probing for the library at plan time
  would test the wrong machine, and `get_seekpath_full_kpath` already degrades
  seekpath → literature → static on its own. Verified on HPCC (diamond):
  `default - X-GAMMA-L-W-GAMMA` (4 segments) became
  `SeeKPath (w.I) - GAMMA-X-U-|-K-GAMMA-L-W-X` (6 segments).

## [1.1.0] - 2026-07-12

Changes since 1.0.5.

### Added

#### Themed terminal UI (visual layer)
- `mace/utils/ui.py` rich-based facade: status lines, tables, progress bars,
  spinners, live dashboards, themed startup banner
- Selectable color themes (`--theme <name>`, `--save-theme`, `MACE_THEME`)
- Fully optional: degrades to plain text without `rich`; honors `NO_COLOR` and
  `TERM=dumb`; user text is never interpreted as markup (injection-safe)

### Fixed
- **d12/d3 generation** — an aborted D12 creation no longer leaves a truncated deck reported as success; TOLINTEG extraction preserves custom tolerances on pure-DFT outputs; batch mode re-prompts on invalid input.
- **Database** — TRANSPORT and CHARGE+POTENTIAL outputs use the canonical material ID (no duplicate rows), and transport statistics count Seebeck entries only.
- **Plotting/UX polish** — missing/unreadable spectra files give clean errors instead of tracebacks; `mace plotting` propagates its exit status; malformed `--iso` is a usage error; plain-mode (no-rich) output preserves bracketed text verbatim.
- **HPC QA campaign (release wave)** — ~18 workflow/queue/recovery fixes from an end-to-end SLURM test campaign. Highlights: one workflow mints ONE workflow id (fixes the nested-DB split-brain between engine and queue manager); job-state checks confirm via `sacct` before failing jobs missing from `squeue`; recovery attempt caps count the whole lineage, so resubmission chains stay bounded; TRANSPORT d3 decks emit `NEWK` before `BOLTZTRA` and get their properties terminator `END`; CIF conversion without spglib writes the CIF's asymmetric unit instead of the expanded cell; plotting pins a headless matplotlib backend (`Agg`) for compute nodes.

### Changed
- **Repo hygiene** — internal planning/audit docs untracked (kept on disk), generated artifacts gitignored, unused legacy modules removed (legacy queue manager, portable SLURM generator, contextual executor/planner variants, installer/env-helper utilities); PyPDF2 dropped as a dependency (nothing imports it).
- **Formula ordering** for newly extracted formulas follows a revised element convention (e.g. `TiPbO3` vs the older `PbO3Ti`); previously stored rows are unaffected. `fermi_energy` rows written by v1.1.0 carry the correct `Hartree` unit label (older rows said `eV` while storing Hartree values).

## [1.0.5] - 2026-06-14

Changes since 1.0.0. Tagged retroactively: 1.0.5 was the version `mace --version`
reported at this point, but it was never separately announced, so its changes
were first described in the 1.1.0 notes. 1.0.1 through 1.0.4 were never released.

### Added

#### Plotting subsystem (`mace plotting`)
One command for publication-ready plots from CRYSTAL outputs, with content-based
file detection, per-kind flags (`--band --dos --structure --cube --freq --ir
--raman --all`), an interactive menu, and `-o` output routing:

#### Deep property extraction
The materials database now stores the full scientific results of each calculation
type, not just scalar summaries — as compact JSON plus flat, queryable scalar rows
in the existing `properties` table (no schema change):

#### Queue / submission
- In-place submission for manual `mace submit` (no forced reorganization);
  `--organize` restores the copy-into-folders layout
- `completion` command surfaced in `mace --help`; all command help audited
  against the real parsers (fabricated flags removed)

### Fixed
- **FREQ extractor** previously parsed vibrational data into a discarded local variable; frequencies/IR/Raman now actually persist (fixed the units-anchor `(CM**-1)` and mode-range parse bugs).
- **Error-recovery chain** — previously-dead paths called nonexistent DB/manager APIs (errors swallowed): max-recovery-attempts, recovered-job resubmission, and workflow-engine step submission now work end-to-end; the timeout handler parses the `-t 7-00:00:00` day form and never shrinks walltime; the memory handler preserves `--mem-per-cpu` vs `--mem`; recovered resubmissions record the bumped script so repeated failures escalate cumulatively.
- **d12/d3 generation correctness** — SPINLOCK parse + round-trip (a configured spin lock survives OPT continuation and JSON-config reuse); origin-setting preservation; k-point table fixes (C-/I-centered orthorhombic assignments, duplicate table key); DOSS Fermi-window unit consistency.
- **JSON config save/apply round-trips** for `opt2d12` / `opt2d3` (settings no longer drift through a save→load cycle); invalid interactive calc-type choices re-prompt instead of silently defaulting to BAND.
- **Database correctness** — canonical material-ID derivation, NULL-safe dedup on re-extraction, pressure unit-conversion table (kbar/Mbar swap, atm factor), enthalpy H = G + TS, full-precision Hartree↔eV constants (single source: `mace/constants.py`), pyarrow import-order crash guard.

### Changed
- **Repo hygiene** — development and internal artifacts kept out of the repository; ad-hoc validation scripts centralized under `tests/`.
- **CI** — GitHub Actions runs the self-contained test suite on a fresh clone (data-dependent tests skip without the local `test/` corpus).

## [1.0.0] - 2026-02-12

### Added

#### Core Framework
- **MACE CLI** (`mace_cli`) - Unified command-line interface for all MACE functionality
- **Workflow Manager** - Complete end-to-end workflow planning and execution system
- **Material Tracking Database** - SQLite + ASE integration for calculation history and provenance
- **Enhanced Queue Manager** - Intelligent SLURM job scheduling with material tracking
- **Error Recovery System** - Automated detection and fixing of common CRYSTAL errors

#### Input Generation
- **NewCifToD12.py** - CIF to CRYSTAL D12 input file conversion
- **CRYSTALOptToD12.py** - Generate inputs from optimized structures
- **CRYSTALOptToD3.py** - Unified D3 generation with basic/advanced/expert modes

#### Band Structure
- **Seekpath Integration** - Accurate k-path generation using the seekpath library (HPKOT methodology)
- Support for all 26 extended Bravais lattice types (cF1, cF2, hR1, hR2, mC1, etc.)
- Proper handling of parametric k-points for non-cubic lattices
- Automatic SHRINK factor calculation for exact integer k-point coordinates

#### Property Calculations
- Band structure (BAND) input generation with automatic k-path detection
- Density of states (DOSS) with orbital resolution
- Transport properties (Boltzmann transport calculations)
- Charge density and electrostatic potential analysis

#### Workflow Features
- Interactive workflow planning with three customization levels (Basic/Advanced/Expert)
- Pre-defined workflow templates (basic_opt, opt_sp, full_electronic, double_opt, complete)
- Workflow isolation for running multiple workflows in the same directory
- JSON-based configuration persistence for reproducibility

#### File Management
- Complete file storage with settings extraction from D12/D3 files
- SHA256 checksums for file integrity verification
- Organized storage by calculation ID with metadata preservation

#### Monitoring
- Real-time calculation monitoring dashboard
- Completion status checking with `mace completion`
- Zombie job detection and cleanup

### Dependencies
- numpy >= 1.21.0
- matplotlib >= 3.5.0
- ase >= 3.22.0
- spglib >= 1.16.0
- PyPDF2 >= 2.0.0
- pyyaml >= 6.0
- pandas >= 1.3.0
- seekpath (optional, recommended for accurate band structure k-paths)

---

## Roadmap (not yet scheduled)

### Planned
- PyPI package distribution
- Additional workflow templates
- Enhanced visualization tools
