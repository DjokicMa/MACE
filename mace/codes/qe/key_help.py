"""MACE's sentence for each pw.x key a user can set by its own name (the O rows of ``mace.codes.qe.keys``).

Edit the sentences here, then run ``tests/tools/qe_keys.py --source INPUT_PW.def``, which copies them into ``keys.py``
and stops at a missing or unknown key. They are MACE's own words: INPUT_PW is GPL-2 text, so take the facts from it
(the lines ``tests/tools/qe_keys.py`` parses), never a sentence; ``tests/test_qe_key_help.py`` compares the two. At
most 20 words, the unit named, no default (the help text adds INPUT_PW's). No imports.
"""

KEY_HELP = {
    # &CONTROL
    "title": "a title for the run, printed in the pw.x output",
    "verbosity": "how much pw.x prints: high gives more detail than low",
    "dt": "time step of molecular or damped dynamics and first step of FIRE, in Rydberg time units (0.048378 fs each)",
    # &SYSTEM
    "nosym_evc": "turn symmetry off, but add k points until the mesh keeps the symmetry of the lattice",
    "no_t_rev": "leave out the magnetic symmetry operations that combine a rotation with time reversal",
    "force_symmorphic": "leave out symmetry operations that include a fractional translation",
    "sci_vb": "energy added to the valence bands during the SCF (scissor correction), in eV",
    "sci_cb": "energy added to the conduction bands during the SCF (scissor correction), in eV",
    "ecfixed": "plane-wave energy, in Ry, around which the qcutz step sits; for stresses and variable-cell runs",
    "qcutz": "height, in Ry, of the energy step added to plane waves above ecfixed; 0 adds nothing",
    "q2sigma": "width, in Ry, of the energy step that qcutz adds at ecfixed; smaller is sharper",
    "ace": "compute exact exchange with the compressed (ACE) operator; without it, hybrid functionals run much slower",
    "localization_thr": "above 0, exact exchange uses localized (SCDM) orbitals and skips pairs that overlap less than "
                        "this",
    "ensemble_energies": "after each SCF, also compute a set of perturbed exchange-correlation energies; needs a BEEF "
                         "functional and libbeef",
    "esm_bc": "what surrounds a slab under ESM: vacuum (bc1), metal (bc2), vacuum and metal (bc3), or periodic images "
              "(pbc)",
    "esm_w": "how far beyond the cell edge the ESM region starts, in bohr; negative values start it inside",
    "esm_efield": "electric field between the two metal electrodes of esm_bc = bc2, in Ry/bohr",
    "esm_nfit": "how many z-grid points ESM fits with a polynomial at the cell edge",
    "london_s6": "factor that scales the whole Grimme D2 dispersion energy; the default suits PBE",
    "london_c6": "C6 dispersion coefficient per atom type for Grimme D2, in Ry*bohr^6; unset types keep Grimme's 2006 "
                 "values",
    "london_rvdw": "van der Waals radius per atom type for Grimme D2, in bohr; unset types keep Grimme's 2006 values",
    "london_rcut": "distance, in bohr, beyond which Grimme D2 ignores a pair of atoms",
    "ts_vdw_econv_thr": "convergence threshold of the Tkatchenko-Scheffler dispersion energy, in Hartree; a larger "
                        "value gains little",
    "ts_vdw_isolated": "treat the system as an isolated molecule in the Tkatchenko-Scheffler or many-body dispersion "
                       "energy",
    "xdm": "old switch for the XDM dispersion correction; the same as vdw_corr = 'xdm'",
    "xdm_a1": "XDM damping parameter a1 (no unit), given together with xdm_a2; pw.x knows both for PBE, BLYP and other "
              "common functionals",
    "xdm_a2": "XDM damping parameter a2, in angstrom, given together with xdm_a1; pw.x knows both for PBE, BLYP and "
              "other common functionals",
    # &ELECTRONS
    "adaptive_thr": "with a hybrid functional, start with a loose SCF threshold and tighten it as exact exchange "
                    "converges",
    "conv_thr_init": "with adaptive_thr, how tightly (in Ry) the SCF converges before exact exchange is first added",
    "conv_thr_multi": "with adaptive_thr, the SCF threshold is this times the estimated exchange error (dexx), at least "
                      "conv_thr",
    "diago_thr_init": "eigenvalue error, in Ry, the diagonalization first accepts; unset, pw.x chooses it from how the "
                      "run starts",
    "diago_cg_maxiter": "most iterations allowed in a conjugate-gradient (cg) diagonalization",
    "diago_ppcg_maxiter": "most iterations allowed in a ppcg diagonalization",
    "diago_david_ndim": "Davidson workspace, in sets of wavefunctions (2 or more); 4 may save iterations but needs more "
                        "memory",
    "diago_rmm_ndim": "RMM-DIIS workspace, in sets of wavefunctions (2 or more)",
    "diago_rmm_conv": "repeat RMM-DIIS until it converges instead of running it once",
    "diago_gs_nblock": "size of the blocks in which RMM-DIIS does its Gram-Schmidt orthogonalization",
    "diago_full_acc": "converge empty bands as tightly as occupied ones; total energy and forces should not change",
    "tqr": "add ultrasoft and PAW augmentation charges in real space: faster but less accurate, so test it first",
    "real_space": "apply the nonlocal pseudopotential in real space: faster but less accurate, so test it first",
    # &IONS
    "remove_rigid_rot": "cancel the net torque that periodic images put on an isolated molecule; the energy then no "
                        "longer matches the forces",
    "refold_pos": "move atoms that leave the cell back inside at every step of molecular or damped dynamics",
    "tgdiis_step": "whether a G-DIIS step (bfgs_ndim above 1) is taken in full or cut to the trust radius",
    "w_1": "BFGS line search: how much the energy must fall for a step to be accepted (first Wolfe condition)",
    "w_2": "BFGS line search: how far the slope must drop for a longer next step (second Wolfe condition)",
    "fire_alpha_init": "how strongly FIRE first turns the velocities toward the forces (mixing factor alpha); 0.1 to "
                       "0.3 is usual",
    "fire_falpha": "after fire_nmin downhill steps in a row, each further one multiplies FIRE's mixing factor alpha by "
                   "this",
    "fire_nmin": "downhill steps (P > 0) in a row that FIRE waits for before it lengthens dt",
    "fire_f_inc": "FIRE multiplies dt by this when it lengthens the time step",
    "fire_f_dec": "FIRE multiplies dt by this when it shortens the time step",
    "fire_dtmax": "longest time step FIRE may reach, as a multiple of dt",
}
