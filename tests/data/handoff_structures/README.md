# CRYSTAL23 runs of the NiO AFM deck (PX-B, `tests/test_handoff_structures.py`)

What: the deck `CrystalBackend.write_input` writes from Quantum ESPRESSO's `F11_nio_afm_741` final structure
(`mace/codes/crystal/handoff_in.py` and `atomspin.py`, commit `a7b326a09`), and CRYSTAL23's own output for it,
the source the tests check the ATOMSPIN atom order and the spin pattern against.

Where and how: HPCC dev node dev-amd20, 2026-11-11, module `CRYSTAL/23-intel-2023a` (the module MACE's job
script loads), the serial `$EBROOTCRYSTAL/bin/crystal` reading the deck on stdin, no SLURM (decision 36).

- `nio_afm.d12`: the deck as written on the HPCC (byte for byte).
  sha256 420a7f0ae0c2ca09b92a6d2b55fa9ef15a8b10cb17310fe7d842b7a60a172992
- `nio_afm_testgeom.out`: `crystal < probe.d12` (timeout 300 s, 3 s, rc 0), where the probe is the deck up to its
  atom list followed by `TESTGEOM` and `END` (manual p. 78; a probe, never a product deck). Whole output, not
  trimmed: it is the geometry section ("1 T 28 NI", "2 T 28 NI", "3 T 8 O", "4 F 8 O").
  sha256 1cb03d9427016e1828cc35b28d3e6a467a00290d4bfa2b4bcb57b20f318d26e2
- `nio_afm_scf_start.out`: `crystal < nio_afm.d12` (timeout 900 s; it reached SCF cycle 4 and the time limit
  ended it, rc 124), lines 1-559 of its 729 kept (through "CYC   0") plus one `MACE fixture trim` line; it prints
  "ATOMIC SPINS SET TO (ATOM, AT. N., SPIN)" "1 28 1 2 28-1 3 8 0 4 8 0" and no new-symmetry stop.
  sha256 c70b5398531504bf7a6506e74b314883f69d79eb1f51fb02ade3f279ccab5f79 (the whole output: sha256
  a8169eff78224673c4fcad9b32b743f13ae48e18f881e39e7667ca138fd89a96, 43742 bytes)

Copied with `scp`; sha256 checked on both sides. Never regenerate these files with another Python or by hand.

# CRYSTAL23 run of a DOPING deck (FIX-P1a, `tests/test_handoff_structures.py`, `mace/calculators/chargespin.py`)

What: a hand-written rock-salt MgO single point (2 atoms, PBE, SPIN, POB-TZVP-REV2) with `DOPING 1.0` (manual p. 103:
one electron added after the first diagonalization) and `PPAN`, the source the test checks the doped electron count
against: the SCF header keeps the count before the doping ("N. OF ELECTRONS PER CELL    20", line 303) and the
Mulliken analysis counts it ("ALPHA+BETA ELECTRONS" / "MULLIKEN POPULATION ANALYSIS - NO. OF ELECTRONS   21.000000",
lines 708-709), so the cell's net charge is 20 - 21 = -1.

Where and how: HPCC dev node dev-intel18, 2026-11-12, module `CRYSTAL/23-intel-2023a`, the serial
`$EBROOTCRYSTAL/bin/crystal` reading the deck on stdin (timeout 1800 s; 31 s, rc 0; SCF ENDED in 9 cycles), no SLURM
(decision 36; Marcus 2026-10-28 "i approve"), in one named scratch folder removed by its exact path afterwards.

- `mgo_doping.d12`: the deck as run (byte for byte).
  sha256 5485393772c3c1179a89a4bf70182768ee147b4ebc6a1b76a71fb072b0ca8131
- `mgo_doping.out`: the whole output, not trimmed (782 lines, 47943 bytes).
  sha256 89d71022690d364f8f23f2dc89b60c49e3e2bea8a37ffd230e560592bc98513c

Copied with `scp`; sha256 checked on both sides.

# The MgO (001) slab off its layer group's origin (F456-178, `tests/test_fix_p456k_symmetry.py`)

- `mgo_001_slab.extxyz`: the example suite's `examples/suite/builder/cell/mgo-001-slab/Mg8O8_slab.extxyz` (MACE's
  Builder: `cell.standardize` conventional, then `cell.slab` 001, 4 layers; its build record beside it there), byte
  for byte from the suite at INT-P456 `b8a8fa80c`. In layer group 64 (P 4/nmm) but shifted in the plane against
  the group's origin as CRYSTAL reads it.
  sha256 2810e0df7df86e7b2de0533a0da1a62771b491591f88ae081f26e29a51987361
