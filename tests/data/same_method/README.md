# One method written in several ways: CRYSTAL23 energies

CRYSTAL23 v1.0.1 runs (`Pcrystal`, 2 processes) of one N2 molecule (1.10 Å) and one CO2 molecule (1.16 Å), basis set
POB-TZVP-REV2, XLGRID, TOLINTEG 8 8 8 8 16, TOLDEE 9. `energies.tsv` has every single point: what stands between the
basis set and TOLINTEG in its deck, the SCF energy and the total with dispersion. Runs with one energy are one method.
Fourteen single points and the two geometry optimizations are here whole, each output with its deck.

- HSE06-D3 and HSE06 with DFTD3 VERSION 4 give one energy. VERSION 3 (zero damping) and ABC (three-body) do not.
- N2 has two atoms, so its three-body term is zero: ABC changes the method and not the energy there.
- A DFTD3 block wins over the functional's `-D3`: HSE06-D3 with VERSION 3 has the energy of HSE06 with VERSION 3.
- PBE, PBEXC and the pair are one functional; so are PBE0, the PBE pair with HYBRID 25 and PBE with HYBRID 25.
- With DFTD3 VERSION 4 they are not: PBE with HYBRID 25 (pair or keyword) gets PBE's D3 parameters, PBE0 its own
  (`co2_pbe0_v4`, `co2_pbe0_pair_v4`: 0.17 mHa apart; both outputs echo the title of `co2_hse06_v4`).
- SR-OMEGA, NONLOCAL and the LSRSH-PBE record change the functional, not CRYSTAL's ENERGY EXPRESSION line.
- `pbe_v2s6` writes out the value VERSION 2 has for PBE anyway (S6 0.75): the same energy.
- An optimization does not print the D3 module's table, so its output does not show a three-body term.

`qe/`: Quantum ESPRESSO 7.4.1 (`pw.x`, 1 process) on fcc Pt with the fully relativistic PseudoDojo file
`Pt_std_PBEsol-FR.upf` (not here), 60 Ry, 4 x 4 x 4 k points. `pt_plain` and `pt_noncolin` (`noncolin`) give
-261.81283037 Ry, `pt_soc` (`noncolin` and `lspinorb`) -261.55248725 Ry: spin-orbit coupling is another method,
noncollinear spins alone are not. In a run without `lspinorb`, `pw.x` averages the file's two spin-orbit channels.
