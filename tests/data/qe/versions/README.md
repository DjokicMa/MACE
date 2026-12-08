# Quantum ESPRESSO 7.3.1, 7.3 and 7.2 checked against 7.4.1

Test data for `tests/test_qe_version_outputs.py` and the source `tests/tools/gen_version_tables.py` reads for
the QE version table (decision 50: "the newest version on HPCC is the 100% reference … older versions get
feature checks derived from it … the per-code version table consulted by `offer()` is generated from those
checks, not guessed"). `VERDICTS.json` has one row per (feature, case, build), with its rules in `about`;
`MANIFEST.json` gives the size and sha256 of every file, and of each run's own file before the forms below.

## How the runs were made

- **Inputs:** written once by MACE (`mace convert --code qe --batch <structure> …`) with a site file naming
  the reference build, and run unchanged on every build: each `<build>/<case>/<stem>.pwi` is byte-identical
  to `7.4.1/<case>/<stem>.pwi`. Writing them again with a site file naming 7.3.1, 7.3 or 7.2 gave the same
  inputs byte for byte.
- **Runs:** `mace run --track -n 4 <input>` on the MSU HPCC development nodes, 4 MPI ranks, MPI only, one
  site file per build (`[modules] qe`), 2026-11-24. Builds: `QuantumESPRESSO/7.4.1-foss-2023b` (the reference,
  the twins), `7.3.1-foss-2023a`, `7.3-foss-2023a` and `7.2-foss-2022b`. The pseudopotentials are MACE's
  bundled PseudoDojo NC SR PBE v0.4.1 table; no UPF file is stored here, only the `.pseudo.sha256` lists.
- **Cases** (`<case>`): `d_sp` diamond PBE-D3(BJ) SP; `d_relax` diamond relax (atom 2 displaced); `d_vcrelax`
  the same as vc-relax; `d_hse` diamond HSE06-D3(BJ) SP, k 4³; `hbn_vc` hBN monolayer vc-relax with
  `cell_dofree='2Dxy'` and `assume_isolated='2D'`; `pa_sp` trans-polyacetylene (1D) SP; `ec_0d` ethylene
  carbonate (0D) SP with the Martyna-Tuckerman correction; `fe_sp` bcc Fe ferromagnetic SP; `nio_follow`
  MACE's follow-up SP of an antiferromagnetic NiO run (`mace convert --code qe <its .pwo>`).
- **Approval:** Marcus Djokic, 2026-10-28 (decision 36): "i approve"; 2026-10-08: "I give full permission to
  run real job tests".

## Forms

Per case: `<stem>.pwi` (the input), `<stem>.pwo.xz` (pw.x's whole output with the lines MACE's job script
adds, xz-compressed, nothing trimmed), `<stem>.mace.json` and `<stem>.pseudo.sha256` (MACE's sidecar and
checksum list), and `<stem>.xml.gz` (`data-file-schema.xml`, gzipped) where the gzip is at most 32 KiB, so
that the folder stays under 1 MB (`MANIFEST.json` `xml_left_out` lists the others). One change to the text:
the scratch prefix of absolute paths reads `<scratch>`.
