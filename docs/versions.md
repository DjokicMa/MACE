# Code versions

MACE writes and reads inputs for CRYSTAL, Quantum ESPRESSO and LAMMPS. Each code has one
**reference** build: the build MACE is developed and tested on. Older
builds get a feature-by-feature verdict from recorded feature checks, and a build that was not
checked is offered with a note, never refused as a whole.

| Code | Reference | Oldest build MACE runs |
|---|---|---|
| CRYSTAL | CRYSTAL 23 v1.0.1 | no floor |
| Quantum ESPRESSO | QE 7.4.1 | no floor |
| LAMMPS | LAMMPS 2Aug2023_update2 | no floor |

## What the statuses mean

- **validated**: MACE runs and tests the feature on that build (the reference, or a build the
  table names with a committed run of the feature); no note.
- **checked**: a feature check ran the feature on that build and MACE read the same results as
  on the reference, or a recorded difference (the table's note); offered with a note.
- **untested**: nothing ran the feature on that build; offered with a note.

A row's status can change with the version: "untested; checked from 17; validated from 23"
means untested before CRYSTAL 17, checked on CRYSTAL 17 and validated from CRYSTAL 23 on. A row
with a **Needs** version is refused on an older build ("QHA needs CRYSTAL 17; this site runs
CRYSTAL 14"); a row with **Build needs** is refused on a build whose recorded feature list lacks
them ("UFF4MOF needs a LAMMPS build with pkg:EXTRA-MOLECULE"). Only LAMMPS's `lmp -h` records a
feature list; without one, MACE assumes the reference build. The note on an older build reads
"QHA on CRYSTAL 17 v1.0.2 is checked (MACE validates it on CRYSTAL 23 v1.0.1)". A feature with
no row gets no verdict and no note.

The `keyword:` rows are information: no refusal or note follows from them. They name input
keywords whose meaning changed between versions.

## Which version is installed

MACE uses, per code, the first of:

1. the version you pin: `"pinned": {"crystal": "17 v1.0.2"}` in `site_detected.json` beside your
   site.toml (`mace site check` never rewrites it);
2. the version the parent calculation's output prints in its banner, for a follow-up step;
3. the version `mace site check` detected and stored in `site_detected.json` (from a module name,
   or LAMMPS's `lmp -h`, which also lists the build's packages and styles).

`mace codes` shows the installed version ([`mace codes`](cli.md#mace-codes),
[`mace site check`](cli.md#mace-site)). A module name without a release, such as
`CRYSTAL/23-intel-2023a`, reads as "23": that is not the reference build "23 v1.0.1", so a
feature MACE has no CRYSTAL 23 run of carries the "untested" note there; the features the table
marks "validated from 23" do not.

`mace codes CODE` shows what the installed build runs, feature by feature: each row of the code's
table with its status there (validated, checked or untested), or "needs CRYSTAL 23" where the
installed version is older than the row needs, or "not in this build" where the recorded build
lacks a package the row needs. With no installed version known, every status is the reference
version's. `mace codes` counts them on each code's "Features:" line.

When no version is known (no pinned or detected version and no parent output), MACE assumes the
reference and every offer carries one note: "the installed CRYSTAL version is unknown: MACE
assumes the reference CRYSTAL 23 v1.0.1". Nothing is refused for an unknown version. Setup's
code pane shows that note once, as the pane's note; a workflow plan check and the banner of a
follow-up from another code's run print it with their other notes.

A choice offered with a note for the installed version shows it beside the choice in the
dimensionality, ensemble and model lists of `mace convert --code` and in `mace next --list`, as
the choice's tooltip in Setup, and as the choice's `note` in the MCP tools.

CRYSTAL's own Setup questions and GUI pane show no version refusals in 1.2.0; they appear in the
planner, between workflow steps, in `mace next` and in listings.

## How the tables are made

The tables are generated, not written by hand: `tests/tools/gen_version_tables.py` writes
`mace/codes/<code>/versions.json` from the recorded checks in the repository, and a test fails
when a table differs from what its sources give.

| Source | What it gives |
|---|---|
| `tests/data/crystal17/VERDICTS.json` | CRYSTAL 17 v1.0.2 runs of the example suite's decks, each read by every MACE reader and compared with the CRYSTAL 23 output of the same deck |
| `tests/data/code_versions/manual_rows.json` | what the CRYSTAL17 and CRYSTAL23 manuals mark as new (page and sentence), the committed reference outputs that show a feature ran on the reference build, and the rows the tables carried before |
| `tests/data/qe/MANIFEST.json` | the Quantum ESPRESSO runs recorded on builds other than the reference |

One rule per CRYSTAL17 verdict:

| Verdict | Row |
|---|---|
| supported | `calc_type:<type>`: untested; checked from 17; validated from 23 |
| difference | the same, with the difference as the note |
| refused | the feature the refusing input names, needing CRYSTAL 23: every refused deck stops on `BASISSET SOLDEF2MSVP`, the basis of the sol-3c composite methods (HFSOL3C, PBESOL03C, HSESOL3C) |
| untested | no row (the deck it starts from stopped) |

A feature several sources give gets one row; the verdict's note comes first.

## Coverage

- **CRYSTAL 17**: the example suite on CRYSTAL 17 v1.0.2 (the lines under the CRYSTAL table). The
  calculation types were checked on diamond; the other suite materials use the sol-3c basis, so
  their decks stop on CRYSTAL 17 or start from one that did (one, a framework's TRANSPORT deck,
  has no SCF deck in the suite). `PHONON_BAND` and `PHONON_DOS` are calculation types the
  database records; no selection names them, so their rows are information.
- **CRYSTAL 14**: no CRYSTAL 14 build was run. The rows that need CRYSTAL 17 are what the CRYSTAL17
  manual marks as new with respect to CRYSTAL14; every other feature with a row is untested there.
  The manual also marks D3, gCP and ROHF as new, but the checks read only a calculation type,
  method, dimensionality, ensemble and spin mode, so none of the three has a row: a -D3 deck
  written for a CRYSTAL 14 site gets no refusal or note.
- **CRYSTAL 23**: features MACE ran on CRYSTAL 23 v1.0.1 are validated from 23 on; the others with a
  row keep the "untested" note on a module-only "23".
- **Quantum ESPRESSO 7.2, 7.3 and 7.3.1**: single points and relaxations ran on each of these builds on
  0D to 3D structures, magnetic and HSE06 cases included, and read the same as on 7.4.1
  (`tests/data/qe/versions/`), so `calc_type:SP` and `calc_type:OPT` are checked there and on their patch
  builds (QE 7.4 is untested); another feature with a row is untested there. The checks ran PBE and HSE06
  with the collinear spin mode only, so every functional and spin mode QE offers that no check ran has a row,
  untested before 7.4.1. QE's optimization types and charged cells have no version axis, so they carry no note.
- **LAMMPS**: older builds are refused per feature from their own `lmp -h` list (the **Build needs**
  column), as `mace site check` records it.

## CRYSTAL

<!-- versions:crystal begin (generated by tests/tools/gen_version_tables.py) -->
Reference: CRYSTAL 23 v1.0.1. Floor: none.

| Feature | Needs | Status | Build needs | Note |
|---|---|---|---|---|
| `calc_type:BAND` | - | untested; checked from 17; validated from 23 | - | - |
| `calc_type:CHARGE+POTENTIAL` | - | untested; checked from 17; validated from 23 | - | - |
| `calc_type:COOP` | - | untested; validated from 23 | - | not checked on CRYSTAL 17 |
| `calc_type:CPHF` | - | untested; checked from 17; validated from 23 | - | CRYSTAL17 does not print the exchange and correlation energies |
| `calc_type:DOSS` | - | untested; checked from 17; validated from 23 | - | - |
| `calc_type:ELASTIC` | - | untested; checked from 17; validated from 23 | - | CRYSTAL17 does not print the exchange and correlation energies |
| `calc_type:EOS` | - | untested; checked from 17; validated from 23 | - | CRYSTAL17 does not print the exchange and correlation energies |
| `calc_type:FREQ` | - | untested; checked from 17; validated from 23 | - | - |
| `calc_type:OPT` | - | untested; checked from 17; validated from 23 | - | - |
| `calc_type:ORBITALS` | - | untested; checked from 17; validated from 23 | - | - |
| `calc_type:PHONON_BAND` | - | untested; checked from 17; validated from 23 | - | the supercell's SCF energy differs by 2.27e-8 Ha |
| `calc_type:PHONON_DOS` | CRYSTAL 17 | untested; checked from 17; validated from 23 | - | the supercell's SCF energy differs by 2.27e-8 Ha |
| `calc_type:QHA` | CRYSTAL 17 | untested; checked from 17; validated from 23 | - | CRYSTAL17 prints the Grueneisen-model table without its volume column |
| `calc_type:SP` | - | untested; checked from 17; validated from 23 | - | CRYSTAL17 does not print the exchange and correlation energies |
| `calc_type:SPOLBP` | - | untested; validated from 23 | - | not checked on CRYSTAL 17 |
| `calc_type:TRANSPORT` | CRYSTAL 17 | untested; checked from 17; validated from 23 | - | CRYSTAL 17 added electronic transport properties |
| `calc_type:XFAC` | - | untested; validated from 23 | - | not checked on CRYSTAL 17 |
| `method:B1B95` | CRYSTAL 23 | untested | - | CRYSTAL 23 added the B1B95 functional |
| `method:CAM-B3LYP` | CRYSTAL 17 | untested | - | CRYSTAL 17 added the CAM-B3LYP range-separated hybrid |
| `method:HF3C` | CRYSTAL 17 | untested | - | CRYSTAL 17 added the HF-3c and PBEh-3c composite methods |
| `method:HFSOL3C` | CRYSTAL 23 | untested | - | CRYSTAL 23 added the sol-3c composite methods and their basis sets |
| `method:HSESOL3C` | CRYSTAL 23 | untested; validated from 23 | - | CRYSTAL 23 added the sol-3c composite methods and their basis sets |
| `method:LC-BLYP` | CRYSTAL 17 | untested | - | CRYSTAL 17 added the LC-BLYP range-separated hybrid |
| `method:MN15` | CRYSTAL 23 | untested | - | CRYSTAL 23 added the MN15 functional |
| `method:MN15L` | CRYSTAL 23 | untested | - | CRYSTAL 23 added the MN15L functional |
| `method:PBEH3C` | CRYSTAL 17 | untested | - | CRYSTAL 17 added the HF-3c and PBEh-3c composite methods |
| `method:PBESOL03C` | CRYSTAL 23 | untested | - | CRYSTAL 23 added the sol-3c composite methods and their basis sets |
| `method:PW6B95` | CRYSTAL 23 | untested | - | CRYSTAL 23 added the PW6B95 functional |
| `method:PWB6K` | CRYSTAL 23 | untested | - | CRYSTAL 23 added the PWB6K functional |
| `method:SC-BLYP` | CRYSTAL 17 | untested | - | CRYSTAL 17 added the SC-BLYP range-separated hybrid |
| `method:SCAN` | CRYSTAL 23 | untested | - | CRYSTAL 23 added the SCAN functional |
| `method:SCAN0` | CRYSTAL 23 | untested | - | CRYSTAL 23 added the SCAN0 functional |
| `method:mPW1B1K` | CRYSTAL 23 | untested | - | CRYSTAL 23 added the mPW1B1K functional |
| `method:mPW1B95` | CRYSTAL 23 | untested | - | CRYSTAL 23 added the mPW1B95 functional |
| `method:r2SCAN` | CRYSTAL 23 | untested | - | CRYSTAL 23 added the r2SCAN functional |
| `method:r2SCAN0` | CRYSTAL 23 | untested | - | CRYSTAL 23 added the r2SCAN0 functional |
| `method:r2SCAN50` | CRYSTAL 23 | untested | - | CRYSTAL 23 added the r2SCAN50 functional |
| `method:r2SCANh` | CRYSTAL 23 | untested | - | CRYSTAL 23 added the r2SCANh functional |
| `method:revM06` | CRYSTAL 23 | untested | - | CRYSTAL 23 added the revM06 functional |
| `method:revM06L` | CRYSTAL 23 | untested | - | CRYSTAL 23 added the revM06L functional |
| `spin_mode:2c` | CRYSTAL 23 | untested; validated from 23 | - | CRYSTAL 23 added two-component spin-orbit coupling |

- Checked on CRYSTAL 17 v1.0.2: 7 calculation types of the example suite read the same and 7 with a recorded difference; 27 of its decks stop on BASISSET SOLDEF2MSVP; 22 are untested (the deck they start from stopped).
- Difference on CRYSTAL 17, CPHF (diamond): CRYSTAL17 does not print the exchange and correlation energies; the CPHF tensors and the energy the same.
- Difference on CRYSTAL 17, ELASTIC (diamond): CRYSTAL17 does not print the exchange and correlation energies, and prints the PPAN request where CRYSTAL23 prints a FREQCALC line; the elastic constants and moduli the same.
- Difference on CRYSTAL 17, EOS (diamond): CRYSTAL17 does not print the exchange and correlation energies; the EOS points and fits the same.
- Difference on CRYSTAL 17, PHONON_BAND (diamond): the supercell's SCF energy differs by 2.27e-8 Ha, beyond the check's 1e-10 (TOLDEE 11), a numerical difference of the two versions that MACE reads as printed; frequencies within 0.12 cm⁻¹ (rule 1 cm⁻¹) and every value read the same way.
- Difference on CRYSTAL 17, PHONON_DOS (diamond): the supercell's SCF energy differs by 2.27e-8 Ha, beyond the check's 1e-10 (TOLDEE 11), a numerical difference of the two versions that MACE reads as printed; frequencies within 0.12 cm⁻¹ (rule 1 cm⁻¹) and every value read the same way.
- Difference on CRYSTAL 17, QHA (diamond): CRYSTAL17 prints the Grueneisen-model table without its volume column; the mode Grueneisen parameter, the zero-pressure table, bulk moduli and heat capacities the same within 3e-3 GPa and 6e-6.
- Difference on CRYSTAL 17, SP (diamond): CRYSTAL17 does not print the exchange and correlation energies; everything else the same (energy -76.217187741037 against -76.217187741034 Ha, TOLDEE 7).
<!-- versions:crystal end -->

## Quantum ESPRESSO

<!-- versions:qe begin (generated by tests/tools/gen_version_tables.py) -->
Reference: QE 7.4.1. Floor: none.

| Feature | Needs | Status | Build needs | Note |
|---|---|---|---|---|
| `calc_type:OPT` | - | untested; checked from 7.2; checked from 7.3; checked from 7.3.1; validated from 7.4.1 | - | - |
| `calc_type:SP` | - | untested; checked from 7.2; checked from 7.3; checked from 7.3.1; validated from 7.4.1 | - | - |
| `keyword:diagonalization=ppcg` | - | untested | - | the ppcg diagonalization ends support in QE 7.5 (INPUT_PW 7.5) |
| `keyword:starting_magnetization>=1` | QE 7.3 | untested | - | starting_magnetization of 1 or more is a moment from QE 7.3 on |
| `method:B3LYP` | - | untested; validated from 7.4.1 | - | - |
| `method:BLYP` | - | untested; validated from 7.4.1 | - | - |
| `method:HSEsol` | - | untested; validated from 7.4.1 | `libxc` | HSEsol runs in pw.x through libxc |
| `method:PBE0` | - | untested; validated from 7.4.1 | - | - |
| `method:PBESOL` | - | untested; validated from 7.4.1 | - | - |
| `method:PBESOL0` | - | untested; validated from 7.4.1 | `libxc` | PBESOL0 runs in pw.x through libxc |
| `method:PWGGA` | - | untested; validated from 7.4.1 | - | - |
| `method:SCAN` | - | untested; validated from 7.4.1 | `libxc` | SCAN runs in pw.x through libxc |
| `method:SCAN0` | - | untested; validated from 7.4.1 | `libxc` | SCAN0 runs in pw.x through libxc |
| `method:SOGGA` | - | untested; validated from 7.4.1 | - | - |
| `method:SVWN` | - | untested; validated from 7.4.1 | `libxc` | SVWN runs in pw.x through libxc |
| `method:TB09` | - | untested; validated from 7.4.1 | `libxc` | TB09 runs in pw.x through libxc |
| `method:WCGGA` | - | untested; validated from 7.4.1 | `libxc` | WCGGA runs in pw.x through libxc |
| `method:optB88-vdW` | - | untested; validated from 7.4.1 | - | - |
| `method:r2SCAN` | - | untested; validated from 7.4.1 | `libxc` | r2SCAN runs in pw.x through libxc |
| `method:rVV10` | - | untested; validated from 7.4.1 | - | - |
| `method:vdW-DF` | - | untested; validated from 7.4.1 | - | - |
| `method:vdW-DF-cx` | - | untested; validated from 7.4.1 | - | - |
| `method:vdW-DF2` | - | untested; validated from 7.4.1 | - | - |
| `spin_mode:closed` | - | untested; validated from 7.4.1 | - | - |

- Checked on QE 7.2: version detection from the pw.x banner (diamond PBE SCF).
- Checked on QE 7.3: version detection from the pw.x banner (diamond PBE SCF).
- Checked on QE 7.3.1: version detection from the pw.x banner (diamond PBE SCF).
- Checked on QE 7.2: an antiferromagnetic NiO PBE SCF ran to completion and was read.
<!-- versions:qe end -->

## LAMMPS

<!-- versions:lammps begin (generated by tests/tools/gen_version_tables.py) -->
Reference: LAMMPS 2Aug2023_update2. Floor: none.

| Feature | Needs | Status | Build needs | Note |
|---|---|---|---|---|
| `keyword:thermo_colname` | LAMMPS 4May2022 | untested; validated from 2Aug2023_update2 | - | MACE names its thermo columns with thermo_modify colname (LAMMPS 4May2022) |
| `method:UFF` | - | untested | `pkg:EXTRA-MOLECULE`, `pkg:MOLECULE` | UFF runs on LAMMPS's MOLECULE and EXTRA-MOLECULE styles |
| `method:UFF4MOF` | - | untested; validated from 2Aug2023_update2 | `pkg:EXTRA-MOLECULE`, `pkg:MOLECULE` | UFF4MOF runs on LAMMPS's MOLECULE and EXTRA-MOLECULE styles |
<!-- versions:lammps end -->
