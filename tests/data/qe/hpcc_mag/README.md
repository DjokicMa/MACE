# Real pw.x runs of NiO with site-keyed and magnetic-CIF moments (MACE 1.2.0 development validation, MSU HPCC, 2026-11-16)

Each folder is one run made through MACE: the input written by `mace convert --code qe --batch <structure> --calc-type
SP --method-functional PBE --method-dispersion none ...`, run by `mace run --track -n 8 <input>` on `dev-amd20` with
`QuantumESPRESSO/7.4.1-foss-2023b` (`Program PWSCF v.7.4.1`) and MACE's bundled PseudoDojo NC SR PBE v0.4.1 table (no
UPF stored: only the `<name>.pseudo.sha256` MACE wrote). Trims as `tests/data/qe/hpcc/README.md` describes; the
XML of the two AFM runs is left out (over 64 KiB gzipped; `MANIFEST.json` gives its size and sha256).

| folder | structure and flags | MACE result |
|---|---|---|
| `nio_afm_label` | `tests/data/mcif/NiO_afm.cif`, `--qe-starting-magnetization Ni1=0.6 --qe-starting-magnetization Ni2=-0.6`: 4 atoms, species Ni1, Ni2, O, k 12³ | `!` -737.18119699 Ry (the hand-written run's follow-up `nio_afm_follow`: -737.18119701 Ry); Ni ±1.3824 μB; total magnetization -0.00 μB/cell |
| `nio_fm_label` | the same CIF, `Ni1=0.6`, `Ni2=0.6`: 2 atoms, one Ni species | `!` -368.57110207 Ry; total magnetization 1.85 μB/cell; per formula unit 265 meV above the AFM run |
| `nio_afm_mcif` | `tests/data/mcif/NiO_afm_R-3m.mcif`, no moment flag (the file's ±1.9 μB as ±1.9/18) | `!` -737.18119699 Ry; Ni ±1.3825 μB |

The stored rows (energies, total and absolute magnetization) equal the GUI's (`api/properties/run`, 48 rows each, 0
mismatches).
