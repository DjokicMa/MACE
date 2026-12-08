"""How a database key is shown: its label (plotly markup, ``<sub>``/``<sup>``,
for the GUI; :func:`plain` for CSV and the terminal), its group, unit,
precision, and whether it is a derived property (which one, at which
version). Derived keys take their Output declaration; the extractor's own
keys their property_keys entry, with a label for the common ones and a
readable form of the name for the rest.

Standard library only (the GUI's server imports it).
"""
from __future__ import annotations

import html
import re
from typing import Any, Dict, List, Optional

from mace.utils import property_keys

# category -> display group, in the order the Properties tab lists them
GROUPS = {
    "energy": "Energy", "electronic": "Electronic", "band_structure": "Band structure",
    "density_of_states": "Density of states", "thermodynamics": "Thermodynamics", "frequency": "Vibrations",
    "mechanical": "Mechanical", "transport": "Transport", "lattice": "Lattice", "structural": "Structure",
    "crystallographic": "Symmetry", "population_analysis": "Populations", "optimization": "Optimization",
    "charge_potential": "Charge and potential", "orbitals": "Orbitals", "scf_settings": "SCF settings",
    "computational": "Run", "dynamics": "Molecular dynamics", "polarization": "Polarization", "other": "Other",
}

#: the words of a cell row whose code stores the cell as run under ``primitive_*`` (its capabilities module's
#: ``STORED_CELL = "as run"``: LAMMPS, QE); CRYSTAL prints the primitive cell, so its rows keep "(primitive)"
AS_RUN_WORDS = (("(primitive", "(cell as run"), ("the primitive cell", "the cell as run"))
_STORED_CELL: Dict[str, str] = {}


def cell_as_run(code) -> bool:
    """Whether a registered code's stored cell (``primitive_*``) is the cell as run, by the ``STORED_CELL`` its
    capabilities module (``mace/codes/<code>/capabilities.py``) declares; False for none or an unknown code."""
    if not isinstance(code, str) or not code:
        return False
    if code not in _STORED_CELL:
        import importlib
        from mace import codes
        try:
            codes.entry(code)
            mod = importlib.import_module(f"mace.codes.{code}.capabilities")
        except (codes.UnknownCode, ImportError):        # a code without a record stores the primitive cell
            mod = None
        _STORED_CELL[code] = getattr(mod, "STORED_CELL", "primitive")
    return _STORED_CELL[code] == "as run"


def as_run(label: str) -> str:
    """A cell row's label for a code that stores the cell as run: "a (primitive)" -> "a (cell as run)"."""
    for old, new in AS_RUN_WORDS:
        label = label.replace(old, new)
    return label


# labels of the extractor's most-read keys (the rest: label_of_name)
LABELS = {
    "total_energy": "E<sub>total</sub> without D3/gCP/SRB",
    "total_energy_corrected": "E<sub>total</sub> (final, corrections included)",
    "total_energy_plus_d3": "E<sub>total</sub> + D3", "d3_dispersion_energy": "E<sub>D3</sub>",
    "gcp_energy": "E<sub>gCP</sub>", "srb_energy": "E<sub>SRB</sub>", "band_gap": "Band gap", "direct_band_gap": "Direct gap",
    "indirect_band_gap": "Indirect gap", "fermi_energy": "E<sub>F</sub>",
    "zero_point_energy": "Zero-point energy E<sub>0</sub>", "electronic_energy": "E<sub>L</sub> (electronic)",
    "thermal_energy": "E<sub>T</sub> (thermal)", "pv_term": "PV", "entropy_term": "TS",
    "free_energy_correction": "E<sub>T</sub> + PV − TS", "gibbs_free_energy": "Gibbs free energy G",
    "enthalpy": "Enthalpy H = G + TS", "entropy": "Entropy S", "heat_capacity": "Heat capacity C<sub>v</sub>",
    "thermodynamic_temperature": "T (thermodynamics)", "thermodynamic_pressure": "P (thermodynamics)",
    "primitive_cell_volume": "V<sub>cell</sub> (primitive)", "crystallographic_cell_volume": "V<sub>cell</sub> (conventional)",
    "density": "Density ρ", "bulk_modulus_hill": "Bulk modulus B<sub>H</sub>",
    "bulk_modulus_voigt": "Bulk modulus B<sub>V</sub>", "bulk_modulus_reuss": "Bulk modulus B<sub>R</sub>",
    "shear_modulus_hill": "Shear modulus G<sub>H</sub>", "shear_modulus_voigt": "Shear modulus G<sub>V</sub>",
    "shear_modulus_reuss": "Shear modulus G<sub>R</sub>", "youngs_modulus": "Young's modulus E",
    "poisson_ratio": "Poisson's ratio ν", "elastic_anisotropy_universal": "Anisotropy A<sup>U</sup>",
    "debye_temperature_elastic": "Debye temperature Θ<sub>D</sub>",
    "transport_seebeck_max": "|S|<sub>max</sub>", "transport_power_factor_max_avg": "PF<sub>max</sub> (average)",
    "transport_zt_electronic_max_avg": "ZT<sub>e,max</sub> (average, upper bound)", "transport_zt_total_max_avg": "ZT<sub>max</sub> (average)",
    "dielectric_constant_electronic": "ε<sub>∞</sub>", "refractive_index_electronic": "n",
    "lowest_frequency": "Lowest frequency", "highest_frequency": "Highest frequency",
    "cpu_time_total": "CPU time", "wall_time": "Wall time",
    "scf_cycles_overflow": "SCF cycles above 999",
    # the quasi-harmonic values at a temperature (298.15 K as every MACE default, 300 K kept beside it)
    "qha_volume_298k": "QHA volume V (298.15 K)", "qha_volume_300k": "QHA volume V (300 K)",
    "qha_bulk_modulus_298k": "QHA bulk modulus B (298.15 K)", "qha_bulk_modulus_300k": "QHA bulk modulus B (300 K)",
    "qha_thermal_expansion_298k": "QHA thermal expansion α (298.15 K)",
    "qha_thermal_expansion_300k": "QHA thermal expansion α (300 K)",
    # the quick estimate beside the accurate m_c / m_d (effective_masses) and the DOSS run's rough DOS mass
    "real_electron_effective_mass": "Effective mass, quick estimate: electrons (one band along the path)",
    "real_hole_effective_mass": "Effective mass, quick estimate: holes (one band along the path)",
    "real_average_effective_mass": "Effective mass, quick estimate: mean of electrons and holes (one band along "
                                   "the path)",
    # QE's own keys (mace.codes.qe.extract; property_keys._QE_KEYS)
    "qe_total_magnetization_mub": "Total magnetization M<sub>tot</sub>",
    "qe_absolute_magnetization_mub": "Absolute magnetization M<sub>abs</sub>",
    "qe_site_magnetic_moments": "Magnetic moment per atom",
    "qe_final_max_force_ev_per_a": "F<sub>max</sub> (final structure)", "qe_final_pressure_gpa": "Pressure P (final)",
    "qe_final_stress_gpa": "Stress σ (final)", "qe_basis_drift_mev_per_atom": "Basis drift ΔE per atom (vc-relax)",
    "qe_ecutwfc_ry": "Wavefunction cutoff E<sub>cut</sub><sup>wfc</sup>",
    "qe_ecutrho_ry": "Charge-density cutoff E<sub>cut</sub><sup>ρ</sup>",
    "qe_kpoint_grid": "k-point grid", "qe_kpoints_irreducible": "Irreducible k points",
    "qe_sym_ops": "Symmetry operations", "qe_unvalidated_features": "Unvalidated input features",
    "qe_notes": "Reader notes", "qe_exx_outer_iterations": "EXX outer iterations",
    "qe_exx_dexx": "EXX dexx per outer iteration", "qe_exx_est_exchange_err": "EXX dexx (last outer iteration)",
    "qe_exx_converged": "EXX converged", "qe_scf_inner_cycles": "SCF cycles of the last inner loop",
    "band_gap_note": "Note on the band gap", "alpha_band_gap_note": "Note on the alpha band gap",
    "beta_band_gap_note": "Note on the beta band gap",
    # LAMMPS's own keys (mace.codes.lammps.extract; property_keys._LAMMPS_KEYS); energies per input cell
    "ff_total_energy_ev": "E<sub>pot</sub> (force field)", "ff_energy_per_atom_ev": "E<sub>pot</sub> per atom (force field)",
    "ff_bond_energy_ev": "E<sub>bond</sub>", "ff_angle_energy_ev": "E<sub>angle</sub>",
    "ff_torsion_energy_ev": "E<sub>torsion</sub>", "ff_inversion_energy_ev": "E<sub>inversion</sub>",
    "ff_vdw_energy_ev": "E<sub>vdW</sub>", "ff_max_force_ev_per_a": "F<sub>max</sub> (final structure)",
    "ff_forces_ev_per_a": "Force per input atom", "ff_copy_force_spread_ev_per_a": "Copy force spread (largest)",
    "ff_fold_deviation_a": "Fold deviation (largest)",
    "ff_box_relax_max_dev_bar": "Box relaxation: largest stress deviation", "ff_pressure_gpa": "Pressure P",
    "ff_stress_gpa": "Stress σ", "ff_stress_2d_gpa_a": "In-plane stress σ<sub>2D</sub> (per area)",
    "ff_supercell": "Simulated supercell", "ff_atom_types": "UFF atom types",
    "lammps_stop_criterion": "Minimization stop criterion", "md_thermo_series": "Thermo series (per frame)",
}

# labels of every other key the example suite's database holds (DB-15: no shown label is the key's name), by key
LABELS.update({
    # structure and lattice
    "atomic_positions": "Atomic positions (final)", "atomic_position_axes": "Axes of the atomic positions",
    "initial_atomic_positions": "Atomic positions (input)", "atoms_in_unit_cell": "Atoms in the primitive cell",
    "initial_atoms_count": "Atoms (input)", "primitive_a": "a (primitive)", "primitive_b": "b (primitive)",
    "primitive_c": "c (primitive)", "primitive_alpha": "α (primitive)", "primitive_beta": "β (primitive)",
    "primitive_gamma": "γ (primitive)", "primitive_cell_area": "A<sub>cell</sub> (slab)",
    "primitive_cell_length": "L<sub>cell</sub> (polymer)", "initial_primitive_a": "a (primitive, input)",
    "initial_primitive_b": "b (primitive, input)", "initial_primitive_c": "c (primitive, input)",
    "initial_primitive_alpha": "α (primitive, input)", "initial_primitive_beta": "β (primitive, input)",
    "initial_primitive_gamma": "γ (primitive, input)", "initial_primitive_cell_volume": "V<sub>cell</sub> (primitive, input)",
    "initial_primitive_cell_area": "A<sub>cell</sub> (slab, input)",
    "initial_primitive_cell_length": "L<sub>cell</sub> (polymer, input)",
    "initial_density": "Density ρ (input)", "crystallographic_a": "a (conventional)",
    "crystallographic_b": "b (conventional)", "crystallographic_c": "c (conventional)",
    "crystallographic_alpha": "α (conventional)", "crystallographic_beta": "β (conventional)",
    "crystallographic_gamma": "γ (conventional)", "crystal_system": "Crystal system", "centering_code": "Centering code",
    "space_group_number": "Space group", "layer_group_number": "Layer group", "layer_group_symbol": "Layer group symbol",
    "point_group_number": "Point group", "point_group_symbol": "Point group symbol",
    "rod_group_number": "Rod group", "rod_group_symbol": "Rod group symbol",
    "neighbor_analysis": "Neighbors (input geometry)", "final_neighbor_analysis": "Neighbors (final geometry)",
    "max_bond_distance_ang": "Longest neighbor distance (input)", "min_bond_distance_ang": "Shortest neighbor distance (input)",
    "final_max_bond_distance_ang": "Longest neighbor distance (final)",
    "final_min_bond_distance_ang": "Shortest neighbor distance (final)",
    "max_coordination_number": "Largest shell count (input)", "final_max_coordination_number": "Largest shell count (final)",
    "total_coordination_shells": "Neighbor shells (input)", "final_total_coordination_shells": "Neighbor shells (final)",
    # energy terms of the last SCF
    "kinetic_energy": "Kinetic energy", "exchange_energy": "Exchange energy", "correlation_energy": "Correlation energy",
    "electron_electron_energy": "Electron-electron energy", "electron_nuclear_energy": "Electron-nuclear energy",
    "nuclear_nuclear_energy": "Nuclear-nuclear energy",
    # electronic
    "alpha_band_gap": "Band gap, α spin", "beta_band_gap": "Band gap, β spin", "band_gap_type": "Gap type",
    "spin_polarized": "Spin-polarized", "magnetic_classification": "Magnetism",
    "classification_gap_source": "Source of the classification gap",
    "band_gap_mesh_note": "k mesh of the band gap",
    "fermi_energy_note": "Note on E<sub>F</sub>", "dielectric_cphf": "Dielectric response (CPHF)",
    "hyperpolarizability_beta": "Hyperpolarizability β", "calculation_type": "Calculation type",
    # band structure
    "band_structure": "Band structure", "band_dat_cbm_ev": "CBM from E<sub>F</sub> (BAND.DAT)",
    "band_dat_vbm_ev": "VBM from E<sub>F</sub> (BAND.DAT)", "band_dat_exists": "BAND.DAT present",
    "band_dat_kpath_labels": "k-path labels (BAND.DAT)",
    "band_dat_num_bands": "Bands in BAND.DAT", "band_dat_num_kpoints": "k points per spin (BAND.DAT)",
    "band_dat_num_panels": "Path segments (BAND.DAT)", "band_dat_num_spins": "Spin blocks (BAND.DAT)",
    "band_dat_size": "BAND.DAT size", "band_dat_metallic": "Metallic (BAND.DAT)",
    "band_direct_gap_ev": "Direct gap along the path",
    "band_fundamental_gap_ev": "Fundamental gap along the path", "band_gap_is_direct": "Gap is direct",
    "band_cbm_kpoint_index": "CBM k point (index)", "band_vbm_kpoint_index": "VBM k point (index)",
    "band_end": "Last band written", "band_file_analyzed": "Band file read", "band_kpath_label_string": "k path",
    "band_structure_k_points": "k points read", "band_structure_k_range_max": "k-path length",
    "total_bands": "Bands written", "total_kpoints": "k points along the path",
    "effective_mass_calculation_method": "Effective-mass method",
    # density of states
    "dos_structure": "Density of states", "dos_at_fermi_alpha": "DOS at E<sub>F</sub>, α spin",
    "dos_at_fermi_beta": "DOS at E<sub>F</sub>, β spin", "dos_at_fermi_total": "DOS at E<sub>F</sub>",
    "dos_band_gap_from_dos_ev": "Gap from the DOS (estimate)", "dos_integrated_states_to_fermi": "States up to E<sub>F</sub>",
    "dos_is_metallic": "States at E<sub>F</sub>", "dos_mean": "Mean DOS", "dos_num_projections": "Projected DOS columns",
    "dos_threshold": "Metal threshold (DOS at E<sub>F</sub>)", "doss_dat_energy_max": "Highest energy (DOSS.DAT)",
    "doss_dat_energy_min": "Lowest energy (DOSS.DAT)", "doss_dat_exists": "DOSS.DAT present",
    "doss_dat_num_energy_points": "Energy points per spin (DOSS.DAT)", "doss_dat_num_spins": "Spin blocks (DOSS.DAT)",
    "doss_dat_size": "DOSS.DAT size", "doss_file_analyzed": "DOS file read",
    # charge and potential, orbitals
    "charge_potential": "Charge and potential grids", "chargepot_computed_properties": "Grids computed",
    "chargepot_grid_dims": "Grid points per axis", "chargepot_grid_files": "Grid files",
    "chargepot_grid_points": "Grid points", "chargepot_has_ech3": "Charge density grid (ECH3)",
    "chargepot_has_pot3": "Potential grid (POT3)", "chargepot_num_grid_files": "Grid files (count)",
    "chargepot_scf_total_energy": "E<sub>SCF</sub> of the grids", "orbitals": "Orbitals",
    "orbitals_dimensionality": "Dimensionality (orbitals run)", "orbitals_files": "Molden files",
    "orbitals_gap": "HOMO-LUMO gap (orbitals run)", "orbitals_homo_band": "HOMO level",
    "orbitals_homo_energy": "E<sub>HOMO</sub>", "orbitals_kpoints": "k points (orbitals)",
    "orbitals_lumo_band": "LUMO level", "orbitals_lumo_energy": "E<sub>LUMO</sub>", "orbitals_nbf": "Basis functions",
    "orbitals_num_files": "Molden files (count)", "orbitals_num_kpoints": "k points written",
    "orbitals_self_check": "Molden self-check", "orbitals_spin_polarized": "α and β orbitals",
    "orbitals_total_bytes": "Molden files size", "orbitals_usable_kpoints": "k points MACE can draw",
    # populations
    "mulliken_alpha_plus_beta": "Mulliken charge populations (α + β)",
    "mulliken_alpha_minus_beta": "Mulliken spin populations (α − β)",
    "overlap_population_alpha_plus_beta": "Overlap populations (α + β)",
    "overlap_population_alpha_minus_beta": "Overlap populations (α − β)",
    "processed_atomic_charges": "Net atomic charges", "processed_bonding_analysis": "Bonds from overlap populations",
    "processed_chemical_summary": "Charge and bond summary", "processed_coordination_environments": "Coordination environments",
    "processed_magnetic_info": "Spin moments",
    # optimization and run
    "final_gradient_norm": "Gradient norm (last)", "optimization_converged": "Optimization converged",
    "optimization_cycles": "Optimization cycles", "scf_cycles": "SCF cycles", "extraction_provenance": "Extraction record",
    # structure factors (XFAC) and the polarization chain (POLARI, then SPOLBP)
    "xfac_num_reflections": "Reflections computed", "spolbp_part": "Run of the polarization chain",
    "coop_num_interactions": "Interactions computed",
    # SCF settings (the CRYSTAL keyword each one is, as the deck names it)
    "scf_biposize": "BIPOSIZE", "scf_diis": "DIIS", "scf_exchsize": "EXCHSIZE", "scf_fmixing_percentage": "FMIXING (%)",
    "scf_gilat_shrink": "Gilat shrink", "scf_levshift_enabled": "LEVSHIFT on", "scf_maxcycle": "MAXCYCLE",
    "scf_ppan": "PPAN", "scf_shrink_k1": "SHRINK, 1st", "scf_shrink_k2": "SHRINK, 2nd", "scf_shrink_k3": "SHRINK, 3rd",
    "scf_toldee": "TOLDEE", "scf_tolinteg": "TOLINTEG",
    # vibrations
    "vibrational_frequencies": "Vibrational modes", "vibrational_temperatures": "Vibrational temperatures",
    "raman_intensities": "Raman intensities", "num_imaginary_frequencies": "Imaginary modes",
    "num_missing_vibrations": "Missing vibrations", "missing_vibrations_note": "Missing vibrations (note)",
    "num_raman_modes": "Raman modes", "num_vibrational_modes": "Mode rows", "num_vibrational_modes_total": "Modes",
    "symmetry_allowed_dof": "Symmetry-allowed degrees of freedom", "has_force_constants": "Force constants printed",
    "has_frequency_data": "FREQ output", "has_normal_mode_displacements": "Normal modes printed",
    "has_band_structure": "BAND output", "has_dos": "DOSS output", "has_transport": "TRANSPORT output",
    # mechanical
    "elastic_tensor": "Elastic tensor C", "elastic_compliance_tensor": "Compliance tensor S = C<sup>−1</sup>",
    "elastic_2d_moduli": "In-plane moduli (slab)", "elastic_born_stable": "Mechanically stable (Born)",
    "elastic_min_eigenvalue": "Smallest eigenvalue of C", "elastic_seismic_velocities": "Wave velocities (Christoffel)",
    "eos_bulk_modulus": "Bulk modulus B<sub>0</sub> (EOS)", "eos_bulk_modulus_prime": "B<sub>0</sub>′ (EOS)",
    "eos_equilibrium_volume": "V<sub>0</sub> (EOS)", "eos_fits": "EOS fits", "eos_points": "EOS points E(V)",
    "qha_thermal_properties": "QHA properties against T", "sound_velocity_mean": "Mean sound velocity",
    # transport
    "transport": "Transport summary", "transport_carrier_type": "Carrier type at |S|<sub>max</sub>",
    "transport_data_available": "SEEBECK data present", "transport_kappa0_at_zt_max": "κ<sub>0</sub> at ZT<sub>e,max</sub>",
    "transport_kappa_electronic_at_zt_max": "κ<sub>e</sub> at ZT<sub>e,max</sub>",
    "transport_n_data_points": "SEEBECK rows", "transport_n_temperatures": "Temperatures",
    "transport_power_factor_best_axis": "Axis of PF<sub>max</sub>", "transport_power_factor_max_xx": "PF<sub>max</sub> (xx)",
    "transport_power_factor_max_yy": "PF<sub>max</sub> (yy)", "transport_power_factor_max_zz": "PF<sub>max</sub> (zz)",
    "transport_tensor_average": "Tensor average", "transport_zt_electronic_best_axis": "Axis of ZT<sub>e,max</sub>",
    # the electronic ZT leaves the lattice's κ out: an upper bound of the material's ZT
    "transport_zt_electronic_max_xx": "ZT<sub>e,max</sub> (xx, upper bound)",
    "transport_zt_electronic_max_yy": "ZT<sub>e,max</sub> (yy, upper bound)",
    "transport_zt_electronic_max_zz": "ZT<sub>e,max</sub> (zz, upper bound)",
    # the Builder's machine-learned pre-screen (its own keys; the screen calculation's rows)
    "mlip_energy_per_atom": "E<sub>MLIP</sub> per atom", "mlip_rank": "MLIP rank", "mlip_volume_change": "ΔV<sub>MLIP</sub> (%)",
    "mlip_max_force": "F<sub>max, MLIP</sub>", "screen_deduped_as": "Deduplicated by",
})

#: category values shown in words (the stored value is unchanged)
ENUMS = {
    "magnetic_classification": {"non_magnetic": "Non-magnetic", "spin_polarized": "Spin-polarized"},
    "electronic_classification": {"metal": "Metal", "semiconductor": "Semiconductor", "insulator": "Insulator"},
    "band_gap_type": {"direct": "Direct", "indirect": "Indirect"},
    "classification_gap_source": {"scf": "SCF", "band_structure": "Band structure"},
}
#: stored units shown with their symbol
UNIT_SYMBOLS = {"degrees": "°", "degree": "°", "1/K": "K⁻¹", "Hartree": "Ha", "seconds": "s", "m_e": "mₑ"}


#: a stored note's symbol in words (the stored text is unchanged): "E_F derived: ..." reads "Fermi energy derived: ..."
_E_F_FIRST, _E_F = re.compile(r"^E_F\b"), re.compile(r"\bE_F\b")


def text_words(value: str) -> str:
    """A stored text value as shown: E_F in words ("Fermi energy" at the start, "the Fermi energy" after it), as the
    Fermi level notes of mace.codes.crystal.properties.fermi_level write it."""
    return _E_F.sub("the Fermi energy", _E_F_FIRST.sub("Fermi energy", value))


def enum_text(name: str, value: Any) -> Optional[str]:
    """A category value in words (``ENUMS``), or None when the key has no words for it."""
    return (ENUMS.get(stem_of(name)) or ENUMS.get(name) or {}).get(value) if isinstance(value, str) else None


# display groups of extractor keys shown with a derived property's group
GROUP_OF = {f"real_{c}_effective_mass": "Effective masses" for c in ("electron", "hole", "average")}
# a force field run's largest final force: a force of any run (an MD run is no optimization)
GROUP_OF["ff_max_force_ev_per_a"] = "Forces"

# unit suffixes a key name carries (the unit is shown on its own)
_SUFFIXES = ("_kj_mol", "_j_mol_k", "_mhartree_cell_k", "_mev_cell_k", "_uv_per_k", "_per_k", "_km_s",
             "_cm2_vs", "_gpa", "_ang3", "_ang", "_mpa", "_au", "_ev", "_cm", "_fs", "_s", "_k")


def stem_of(name: str) -> str:
    """The name without its unit suffix (``gibbs_free_energy_kj_mol`` -> ``gibbs_free_energy``)."""
    for suf in _SUFFIXES:
        if name.endswith(suf) and len(name) > len(suf) + 1:
            return name[: -len(suf)]
    return name


def label_of_name(name: str) -> str:
    s = stem_of(name).replace("_", " ").strip()
    return s[:1].upper() + s[1:]


def plain(label: str) -> str:
    """A label without markup, for CSV and the terminal: ``m<sub>c</sub>`` ->
    ``m_c``, ``Å<sup>3</sup>`` -> ``Å^3``."""
    s = re.sub(r"<sub>(.*?)</sub>", lambda m: "_" + m.group(1), label or "")
    s = re.sub(r"<sup>(.*?)</sup>", lambda m: "^" + m.group(1), s)
    s = re.sub(r"<[^>]+>", "", s)
    return html.unescape(s)


def _homo(name: str, dimensionality) -> bool:
    """A molecule's Fermi energy: its HOMO (fermi_level.fermi_label of the material's dimensionality)."""
    if dimensionality is None or stem_of(name) != "fermi_energy":
        return False
    from mace.codes.crystal.properties import fermi_level
    return fermi_level.fermi_label(dimensionality) == "HOMO"


def describe(name: str, dimensionality=None) -> Dict[str, Any]:
    """{name, label, label_plain, unit, type, category, group, precision,
    description, derived (the property name or None), version, source, blob}.
    ``dimensionality`` (0 or the database's "MOLECULE"): a molecule's Fermi energy is labeled "HOMO"."""
    from mace.properties import registry
    k = property_keys.key(name)
    out = registry.output_of(name)
    prop = registry.owner_of(name)
    homo = _homo(name, dimensionality)
    if out is not None and prop is not None:
        label = "HOMO" if homo else (out.label or label_of_name(name))
        cat = out.category or prop.category
        return {"name": name, "label": label, "label_plain": plain(label), "unit": out.unit, "type": out.type,
                "category": cat, "group": out.group or prop.group or GROUPS.get(cat, cat),
                "precision": out.precision, "description": out.description or prop.description,
                "derived": prop.name, "version": prop.version, "source": prop.source,
                "interactive": prop.interactive, "blob": out.blob}
    cat = k.category if k else "other"
    label = "HOMO" if homo else (LABELS.get(stem_of(name)) or LABELS.get(name) or label_of_name(name))
    return {"name": name, "label": label, "label_plain": plain(label), "unit": k.unit if k else "",
            "type": k.type if k else "", "category": cat,
            "group": GROUP_OF.get(name) or GROUPS.get(cat, cat.replace("_", " ").title()),
            "precision": 6, "description": k.description if k else "", "derived": None, "version": None,
            "source": "", "interactive": False, "blob": property_keys.is_blob(name)}


#: the display groups in the order every surface lists them (the Properties tab, the CLI, Compare): ``GROUPS``' values
#: with the derived properties' own groups at their places (reference energies after Energy, effective masses after
#: the density of states, the relaxation time after Transport); a group not named sorts last
GROUP_ORDER = ("Energy", "Reference energies", "Electronic", "Band structure", "Density of states", "Effective masses",
               "Thermodynamics", "Vibrations", "Mechanical", "Transport", "Relaxation time", "Lattice", "Structure",
               "Symmetry", "Populations", "Optimization", "Forces", "Charge and potential", "Orbitals", "SCF settings",
               "Run", "Molecular dynamics", "Polarization", "Other")
#: the rows of a group in their own order (a, b, c, α, β, γ, then the cell's size: the final primitive cell, then the
#: input's, then the conventional cell); a row not named follows them by name
GROUP_ROWS = {"Lattice": tuple(f"{pre}{p}" for pre in ("primitive_", "initial_primitive_", "crystallographic_",
                                                        "initial_crystallographic_")
                               for p in ("a", "b", "c", "alpha", "beta", "gamma", "cell_volume", "cell_area",
                                         "cell_length"))}


def group_order(group: str) -> int:
    return GROUP_ORDER.index(group) if group in GROUP_ORDER else len(GROUP_ORDER)


def _row_order(group: str, name: str):
    own = GROUP_ROWS.get(group) or ()
    return (own.index(name), "") if name in own else (len(own), name)


def format_value(value: Any, precision: int = 6, decimals: Optional[int] = None) -> str:
    """A value as the Properties tab and the CSV show it: a float to
    ``precision`` significant digits, or to ``decimals`` decimals (an energy
    at CRYSTAL's printed precision: mace/properties/units.display_decimals;
    the GUI formats a converted value the same way, prop_units.js), JSON as a
    short summary."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float) and decimals is not None:
        return f"{value:.{max(0, int(decimals))}f}"
    if isinstance(value, float):
        return f"{value:.{max(1, int(precision))}g}"
    if isinstance(value, (list, dict)):
        n = len(value)
        if not n:
            return "no items"
        return f"{'list' if isinstance(value, list) else 'table'} of {n} item{'s' if n != 1 else ''}"
    return str(value)


def rows_sorted(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The one order of property rows: the group (``GROUP_ORDER``), then the group's own row order
    (``GROUP_ROWS``), then the name."""
    return sorted(rows, key=lambda r: (group_order(r.get("group", "")), r.get("group", ""),
                                       _row_order(r.get("group", ""), r.get("name", ""))))


def unit_text(unit: Optional[str]) -> str:
    """The unit as shown (none for dimensionless, category, boolean, JSON)."""
    return "" if unit in (None, "", "dimensionless", "category", "code", "boolean", "JSON", "number") \
        else UNIT_SYMBOLS.get(unit, unit)
