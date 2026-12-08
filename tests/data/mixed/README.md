# Mixed-code workflow fixtures (MACE 1.2.0 development)

Read by `tests/test_mixed_code_e2e.py`. `MANIFEST.json` gives every file's size and sha256 (each file at most
64 KiB, the folder at most 1 MB).

## The GUI builder's spec (case 9)

- `gui_spec_v2.json`: the version 2 spec the GUI's New Workflow builder wrote for a CIF start CRYSTAL OPT → Quantum
  ESPRESSO SP → CRYSTAL BAND, captured from a GUI server on HPCC (2026-11-14). Rewritten for the test in one place:
  its `inputs.files`, which named the capture's own `MgO.cif`, names the test's `in/diamond.cif`.
- `gui_check_refused.json`: the check the builder ran on that spec (the `workflow/defaults` task: `mace workflow
  --spec SPEC --json`'s error and the verdict of each edge, BAND after the QE SP refused with its fix), stored as
  the builder returned it.

## The development-node chain (case 7): `smoke-water/`

One water molecule run LAMMPS → Quantum ESPRESSO → CRYSTAL23 through MACE on an MSU HPCC development node
(`dev-amd20`, 2026-11-16), each input written by MACE and each code run by `mace run --track`:

    mace convert --code lammps --batch --calc-type MD --md-steps 400 --md-seed 20261116 water.cif
    mace run --track -n 4 --timeout 0:29:00 --scratch <scratch> water_md_lmp_nvt298p15K_UFF4MOF.lmp
    mace next --batch --code qe --calc-type OPT --frame last --method-functional=PBE --method-dispersion=D3BJ water_md_lmp_nvt298p15K_UFF4MOF.log
    mace run --track -n 4 --timeout 0:29:00 --scratch <scratch> water_dft_qe_opt_PBE-D3_pdnc04.pwi
    mace next --batch --code crystal --calc-type SP water_dft_qe_opt_PBE-D3_pdnc04.pwo
    mace run --track -n 4 --timeout 0:29:00 --scratch <scratch> water_sp.d12

`water.cif` is ASE's `molecule("H2O")` centered in a cubic P1 cell with 7.5 Å of vacuum. The modules were MACE's
own choice on that cluster: LAMMPS 2 Aug 2023 Update 2 (`LAMMPS (2 Aug 2023 - Update 2)`), Quantum ESPRESSO 7.4.1
(`Program PWSCF v.7.4.1`, the PseudoDojo NC SR PBE v0.4.1 table, `ecutwfc = 96` from its hints) and CRYSTAL23
1.0.1. The results: 400 NVT steps at 298.15 K, 5 s; the relaxation of the last frame (frame 40) `bfgs converged in 6
scf cycles and 5 bfgs steps`, `Final energy = -35.4346829213 Ry`, 13 min 38 s on 4 ranks (`PWSCF : 659.79s CPU 813.73s WALL`); the SP `TOTAL ENERGY + DISP
(AU) -7.6366394747131E+01`, PBE-D3 POB-TZVP-REV2 (the closest match of the QE run's method).

Kept: the inputs, the MACE records (`*.mace.json`, `*.pseudo.sha256`, `water_sp.handoff/`), the LAMMPS log,
trajectory and final frame, the `.pwo` and its XML (gzipped), the CRYSTAL output (xz). Trim: the scratch prefix of
absolute paths reads `<scratch>`. `stored.json` is what the run's own `materials.db` recorded for the three runs.
`MANIFEST.json` gives every file's size and sha256 and, for a trimmed one, its untrimmed size and sha256.
