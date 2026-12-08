# Real pw.x runs through MACE on MSU HPCC (MACE 1.2.0 development validation, 2026-11-13)

Every folder here is one run made through MACE itself, not a hand-written pw.x command: the input written by
`mace convert --code qe --batch <structure> ...` (or a hand-written input where named), run by
`mace run --track -n 8 <input>` on a development node (`dev-amd20`; the EC set on `dev-amd24`) or submitted by
`mace submit --track --exclude-amd20 <input>` to SLURM (a buy-in account, 8 tasks, 30 min), with
`QuantumESPRESSO/7.4.1-foss-2023b` (`Program PWSCF v.7.4.1`), MPI only (`OMP_NUM_THREADS=1`), pools as MACE chose
them (`-nk 2` for the GGA runs, `-nk 1` for the hybrids). The code was MACE at `71e0c646e`. The pseudopotentials are
MACE's bundled PseudoDojo NC SR PBE v0.4.1 table (`pseudodojo-nc-sr-pbe-0.4`); no UPF file is stored here, only the
`<name>.pseudo.sha256` lists MACE wrote.

What each folder keeps (names as MACE wrote them):

- `<name>.pwi`: the input pw.x ran; `<name>.mace.json` and `<name>.pseudo.sha256`: MACE's sidecar and checksum list;
- `<name>.pwo`: pw.x's output, with MACE's job-script lines (`MACE: <n> files in <scratch>/...`) at the end;
- `<name>.xml.gz`: `data-file-schema.xml` as the job script copied it back, gzipped (left out where the archive is
  over 64 KiB; `MANIFEST.json` gives its size and sha256);
- `*.prev1`: a failed attempt that `mace recover --prepare-only` kept, beside the recovered attempt.

The independent reference for the EC 0D runs is a CRYSTAL23 all-electron PBE SP of the same molecule (MOLECULE,
aug-cc-pVTZ from the Basis Set Exchange without its g functions, XXLGRID, TOLINTEG 9 9 9 11 38, TOLDEE 10), run
through `mace run --track --scratch .mace_scratch`; its output is not stored here (the committed CRYSTAL outputs are
counted by tests/test_code_versions.py). It printed `TOP OF VALENCE BANDS - BAND 23; K 1; EIG -2.5733173E-01 AU` and
`BOTTOM OF VIRTUAL BANDS - BAND 24; K 1; EIG -3.1291911E-02 AU` (HOMO -7.0024 eV, LUMO -0.8515 eV), against pw.x's
HOMO -7.0042 eV and LUMO -0.9048 eV in `ec_0d_mt_vac20`.

Trims (the rules of the earlier fixture set in `tests/data/qe/`): an output over 24 KiB loses the eigenvalue listing
of every SCF but the last, each replaced by one line `MACE fixture trim: <n> lines removed (eigenvalue listing of an
earlier SCF)`; the scratch prefix of the absolute paths reads `<scratch>`; nothing else is changed. `MANIFEST.json`
gives per file its size here, the untrimmed size and sha256 and the trim.

| folder | run | MACE result |
|---|---|---|
| `d_sp` | diamond SP, PBE-D3(BJ), 82 Ry, k 12³ | completed, `!` -24.10386714 Ry |
| `d_relax` | diamond relax (atom 2 displaced), PBE-D3(BJ), 90 Ry | `bfgs converged`, -24.1039326409 Ry |
| `d_vcrelax` | diamond vc-relax, same start | `bfgs converged`, final SCF -24.10399966 Ry |
| `d_hse06_sp` | diamond HSE06-D3(BJ) SP, k 4³ | `!!` -23.75215049 Ry |
| `hbn_vcrelax_2dxy` | hBN monolayer vc-relax, `cell_dofree='2Dxy'`, `assume_isolated='2D'` | a 2.507535 Å, c 20 Å kept |
| `pa_sp`, `pa_relax` | trans-polyacetylene (1D, 20 Å vacuum) SP and relax, PBE-D3(BJ) | completed |
| `br4_p1bar_sp` | Br4, space group P-1, SP, PBE-D3(BJ), 292 k points | completed |
| `fe_fm_sp` | bcc Fe SP, PBE, MACE's default starting magnetization | total 2.29 μB per cell |
| `nio_afm_hand` | NiO AFM-II, hand-written input (Ni1/Ni2 ±), run through `mace run --track` | ±1.3806 μB on Ni |
| `nio_afm_follow` | MACE's follow-up SP of `nio_afm_hand` (`mace convert --code qe <its .pwo>`) | ±1.3825 μB on Ni |
| `ec_0d_mt_vac20`, `_vac10`, `_vac30` | ethylene carbonate 0D SP, `assume_isolated='martyna-tuckerman'`, 20/10/30 Å vacuum | -139.97123760 / -139.97123236 / -139.97122531 Ry |
| `ec_0d_none_vac20` | the same molecule and box, `assume_isolated='none'` | -139.97143040 Ry |
| `fail_scf_maxstep` | Fe SP with `electron_maxstep = 4`, then the recovered attempt (`mixing_beta = 0.3`) | `SCF_NOT_CONVERGED` twice |
| `fail_scf_in_relax` | diamond relax with `electron_maxstep = 2`, and its recovered attempt | `SCF_NOT_CONVERGED` twice |
| `fail_walltime_sp` | diamond HSE06 SP stopped by MACE's watchdog (`mace run --timeout 2m`) | `WALLTIME_CLEAN` |
| `fail_walltime_opt` | diamond vc-relax stopped by the watchdog (`.prev1`), then continued from its last geometry | `WALLTIME_CLEAN`, then converged |
| `pseudo_changed` | a user pseudopotential file changed after the input was written | `PSEUDO_CHANGED`, pw.x not run |
