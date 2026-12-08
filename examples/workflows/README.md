# MACE example workflows

Workflow specs (`mace workflow --spec`), one JSON file each. Input paths are relative to the spec file.

## mixed_lammps_qe_crystal.json

Three codes in one workflow, on the example suite's diamond (`../suite/2-dense-3d/diamond/OPT/diamond_opt.cif`):

1. `MD_1`, LAMMPS: molecular dynamics at 298.15 K (UFF4MOF, NVT with a Langevin thermostat, 1 ps), MACE's LAMMPS defaults.
2. `OPT_2`, Quantum ESPRESSO: an optimization of the MD run's last frame (`handoff.frame: "last"`), HSE06-D3(BJ),
   atoms only (MACE's QE defaults). The frame is the MD supercell; `handoff.md_supercell: "use"` runs QE on it
   (`"stop"` ends the workflow there instead).
3. `SP_3`, CRYSTAL: a single point at that geometry (no `code` key: CRYSTAL), MACE's CRYSTAL defaults.

It needs CRYSTAL23, Quantum ESPRESSO (`pw.x`) and LAMMPS with its EXTRA-MOLECULE package, and SLURM (or MACE's local
queue). Run it from a copy of the examples folder, so the workflow's folders are not written into the install (the
spec names `../suite/...`, so the copy keeps `workflows/` and `suite/` side by side):

```
cp -r "$(mace examples path)/.." ~/mace_examples && cd ~/mace_examples/workflows
mace workflow --spec mixed_lammps_qe_crystal.json               # check it: steps, codes and each edge's verdict
mace workflow --spec mixed_lammps_qe_crystal.json --write-plan  # write the plan, then start it
mace workflow --execute workflow_configs/workflow_plan_<id>.json
```

In the GUI, the workflow builder (Calculation › New Workflow…) makes the same spec: Steps MD (LAMMPS), OPT (Quantum ESPRESSO)
and SP (CRYSTAL), and on the MD to OPT edge the last frame and the supercell answered "use".

## Inputs of one name

Every input runs under a name of its own, and its material, step folders and jobs carry it. Two structure files
of one name (`rocksalt/NiO.cif` and `highP/NiO.cif`, or `NiO_bulk.cif` and `NiO_slab.cif`) run as `NiO_rocksalt`
and `NiO_highP` (`NiO-bulk` and `NiO-slab`); `mace workflow --spec` shows the names before anything is written. To
choose a structure file's name yourself, give its entry a `name`:

```
"inputs": {"type": "cif", "files": [{"file": "rocksalt/NiO.cif", "name": "NiO-rs"}, "highP/NiO.cif"]}
```

Two decks of one material and one calculation type (`NiO_PBE.d12`, `NiO_HSE06.d12`) run as `NiO-PBE` and
`NiO-HSE06`. An OPT deck and an SP deck of one material (`NiO_opt.d12`, `NiO_sp.d12`) are two steps of it, and a
workflow starts a material once: list the OPT deck, and the workflow makes its SP step from the optimized structure.
