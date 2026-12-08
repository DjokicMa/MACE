"""The material ids F456-05 (FIX-P456a1) moves: a run's final structure (``<run>.final.cif``, written by QE and LAMMPS)
takes its run's id where the name without the ``.final`` mark is in MACE's naming grammar. Read by the two "no name
changes its id" guards (``test_core_naming_codes``, ``test_p8a2_naming``) as data, so a mistake in the rule shows.

None is a 1.1.6 name: QL-EX wrote these suite files in 1.1.7. ``graphene_sp.final.cif`` (a run name outside the
grammar) keeps ``graphene_sp.final`` on purpose: its run's id (``graphene``) is a recorded open row of FIX-P456a1,
not a missing line here."""

#: suite name -> (the id before F456-05, the id after it: the run record's ``material_id``)
FINAL_ID_MOVES = {
    "EC_dft_qe_opt_HSE06-D3_pdnc04.final.cif": ("EC_dft_qe", "EC"),
    "EC_dft_qe_sp_HSE06-D3_pdnc04.final.cif": ("EC_dft_qe", "EC"),
    "NiO_afm_R-3m_dft_qe_sp_PBE_pdnc04.final.cif": ("NiO_afm_R-3m_dft_qe", "NiO_afm_R-3m"),
    "CrI3_dft_qe_sp_PBE_pdnc04_AFM-1.final.cif": ("CrI3_dft_qe", "CrI3"),
    "CrI3_dft_qe_sp_PBE_pdnc04_FM.final.cif": ("CrI3_dft_qe", "CrI3"),
    "NiO_dft_qe_sp_PBE_pdnc04_AFM-1.final.cif": ("NiO_dft_qe", "NiO"),
    "NiO_dft_qe_sp_PBE_pdnc04_AFM-2.final.cif": ("NiO_dft_qe", "NiO"),
    "NiO_dft_qe_sp_PBE_pdnc04_FM.final.cif": ("NiO_dft_qe", "NiO"),
    "NiO_dft_qe_sp_PBE_pdnc04_NM.final.cif": ("NiO_dft_qe", "NiO"),
    "SOD_ff_lmp_opt_UFF4MOF.final.cif": ("SOD_ff_lmp", "SOD"),
    "SOD_ff_lmp_sp_UFF4MOF.final.cif": ("SOD_ff_lmp", "SOD"),
    "diamond_dft_qe_opt_HSE06-D3_pdnc04.final.cif": ("diamond_dft_qe", "diamond"),
    "diamond_dft_qe_sp_HSE06-D3_pdnc04.final.cif": ("diamond_dft_qe", "diamond"),
    "diamond_ff_lmp_opt_UFF4MOF.final.cif": ("diamond_ff_lmp", "diamond"),
    "diamond_ff_lmp_sp_UFF4MOF.final.cif": ("diamond_ff_lmp", "diamond"),
    "hBN_dft_qe_opt_HSE06-D3_pdnc04.final.cif": ("hBN_dft_qe", "hBN"),
    "hBN_dft_qe_sp_HSE06-D3_pdnc04.final.cif": ("hBN_dft_qe", "hBN"),
    "polyacetylene_dft_qe_opt_HSE06-D3_pdnc04.final.cif": ("polyacetylene_dft_qe", "polyacetylene"),
    "polyacetylene_dft_qe_sp_HSE06-D3_pdnc04.final.cif": ("polyacetylene_dft_qe", "polyacetylene"),
}
