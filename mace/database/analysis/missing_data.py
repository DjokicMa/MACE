"""
Missing Data Analysis
=====================
Analyze missing properties and suggest calculations to run.
"""

from typing import List, Dict, Set, Optional, Tuple, Any
from collections import defaultdict
import json


class MissingDataAnalyzer:
    """Analyzes missing properties across materials to guide calculations."""
    
    # Expected properties per calculation type. These names must match what
    # CrystalPropertyExtractor actually writes (verified against real test/
    # outputs); the previous lists used names the extractor never emits
    # (total_energy vs total_energy_au, freq_* vs zero_point_energy_au, ...) so
    # every material was reported as missing nearly everything. "required" holds
    # only properties the extractor emits for *any* system of that type (a
    # molecule has no lattice, a metal has no band gap, so those are optional);
    # this keeps completeness scores meaningful.
    CALC_TYPE_PROPERTIES = {
        'OPT': {
            'required': ['total_energy_au', 'optimization_cycles'],
            'optional': ['total_energy_ev', 'total_energy_plus_d3_au', 'optimization_converged',
                         'final_gradient_norm', 'primitive_a', 'primitive_b',
                         'primitive_c', 'primitive_alpha', 'primitive_beta',
                         'primitive_gamma', 'primitive_cell_volume',
                         'primitive_cell_area', 'primitive_cell_length',
                         'density', 'atoms_in_unit_cell']
        },
        'SP': {
            # electronic_classification is only emitted when a band gap is found, so it
            # is absent for metals and most bulk SP runs (the gap comes from BAND/DOSS
            # post-processing). Keeping it required false-flagged every metal SP as
            # incomplete -- exactly the bug this table was meant to fix. total_energy_au
            # is the only reliable SP required property.
            'required': ['total_energy_au'],
            'optional': ['total_energy_ev', 'electronic_classification', 'band_gap',
                         'direct_band_gap', 'indirect_band_gap',
                         'fermi_energy_au', 'spin_polarized']
        },
        'FREQ': {
            'required': ['has_frequency_data'],
            'optional': ['zero_point_energy_au', 'zero_point_energy_ev', 'zero_point_energy_kj_mol',
                         'entropy_j_mol_k', 'heat_capacity_j_mol_k', 'vibrational_temperatures',
                         'has_force_constants', 'has_normal_mode_displacements',
                         'thermodynamic_temperature_k']
        },
        'BAND': {
            'required': ['has_band_structure'],
            'optional': ['total_bands', 'total_kpoints', 'fermi_energy_au',
                         'band_fundamental_gap_ev', 'band_structure_k_points', 'band_dat_num_bands',
                         'band_dat_num_kpoints', 'band_dat_metallic',
                         'electronic_classification']
        },
        'DOSS': {
            'required': ['has_dos'],
            'optional': ['dos_is_metallic', 'dos_band_gap_from_dos_ev', 'dos_at_fermi_total',
                         'doss_dat_num_energy_points', 'fermi_energy_au', 'band_gap']
        },
        # v1.1.0: the extractor parses BoltzTraP transport summaries and ECH3/
        # POT3 grid statistics. Required keys are the unconditionally-emitted
        # markers (booleans persist as 0/1 rows); everything data-dependent
        # (e.g. PF/ZT need SIGMA.dat) stays optional.
        'TRANSPORT': {
            'required': ['transport_data_available'],
            'optional': ['transport_n_temperatures', 'transport_n_data_points',
                         'transport_seebeck_max_uv_per_k', 'transport_power_factor_max_avg',
                         'transport_zt_electronic_max_avg', 'transport_zt_electronic_best_axis',
                         'transport_carrier_type',
                         'transport_kappa0_at_zt_max', 'transport_kappa_electronic_at_zt_max',
                         'transport_zt_total_max_avg',   # only with --kappa-lattice
                         'band_gap', 'electronic_classification']
        },
        'CHARGE+POTENTIAL': {
            'required': ['chargepot_has_ech3', 'chargepot_has_pot3'],
            'optional': ['chargepot_grid_dims', 'chargepot_grid_points',
                         'chargepot_computed_properties', 'chargepot_grid_files',
                         'chargepot_num_grid_files', 'chargepot_scf_total_energy_au',
                         'chargepot_density_matrix', 'deformation_electrons_moved',   # a PATO run only
                         'spin_polarized']
        },
        # 1.1.6: the extractor indexes the ORBITALS Molden files (a run that
        # wrote none is not complete, so the file count is always there)
        'ORBITALS': {
            'required': ['orbitals_num_files'],
            'optional': ['orbitals_num_kpoints', 'orbitals_usable_kpoints', 'orbitals_files',
                         'orbitals_total_bytes', 'orbitals_nbf', 'orbitals_dimensionality',
                         'orbitals_kpoints', 'orbitals_self_check', 'orbitals_homo_band',
                         'orbitals_lumo_band', 'orbitals_homo_energy_au',
                         'orbitals_lumo_energy_au', 'orbitals_gap_ev',
                         'orbitals_spin_polarized']
        },
        # 1.1.7: a COOP/COHP run's curves are read from its fort.25 (<run>.f25)
        'COOP': {
            'required': ['coop_num_interactions'],
            'optional': ['bonding_populations', 'icoop_max', 'icohp_min_ev']
        },
        # 1.1.7: an XFAC run's structure factors are the .out's own table
        'XFAC': {
            'required': ['xfac_num_reflections'],
            'optional': ['structure_factors', 'xfac_f000', 'xfac_strongest_hkl']
        },
        # 1.1.7: a SPOLBP run's polarization (its two POLARI runs have no result of their own)
        'SPOLBP': {
            'required': ['spolbp_part'],
            'optional': ['spontaneous_polarization', 'polarization_z_c_m2', 'polarization_modulus_c_m2']
        }
    }

    # The keys of the lists above that a material has only at some
    # dimensionalities (its stored dimensionality: 3 a crystal, 2 a slab,
    # 1 a polymer, 0 a molecule), as the extractor writes them: a slab has an
    # area and no volume, a polymer a length, a molecule no cell at all
    DIMENSIONAL = {
        'primitive_a': (1, 2, 3), 'primitive_alpha': (1, 2, 3), 'primitive_beta': (1, 2, 3),
        'primitive_gamma': (1, 2, 3), 'primitive_b': (2, 3), 'primitive_c': (3,),
        'primitive_cell_volume': (3,), 'primitive_cell_area': (2,), 'primitive_cell_length': (1,),
        'density': (3,),
    }

    # A material that holds one of these does not miss the other (a gap is
    # direct or indirect)
    EITHER_OF = (('direct_band_gap', 'indirect_band_gap'),)

    # Property-name prefix -> calculation types that can produce it. Used as a
    # secondary hint for suggested calculations (missing_by_calc_type is primary).
    PROPERTY_DEPENDENCIES = {
        'band_gap': ['SP'],
        'fermi_energy': ['SP', 'BAND', 'DOSS'],
        'zero_point_energy': ['FREQ'],
        'vibrational': ['FREQ'],
        'doss_dat': ['DOSS'],
        'band_structure': ['BAND'],
        'orbitals': ['ORBITALS'],
        'bonding_populations': ['COOP'],
        'coop': ['COOP'],
    }
    
    def __init__(self, db):
        """
        Initialize with database connection.
        
        Args:
            db: MaterialDatabase instance
        """
        self.db = db

    @staticmethod
    def _dimensionality(material: Dict) -> Optional[int]:
        """The material's stored dimensionality as a number (materials.dimensionality
        holds the label: mace.core.dimensionality.DIM_LABELS); None when unknown."""
        from mace.core.dimensionality import DIM_LABELS
        value = material.get('dimensionality')
        if isinstance(value, int) and value in DIM_LABELS:
            return value
        return {label: n for n, label in DIM_LABELS.items()}.get(str(value or '').upper())
        
    def analyze_missing_data(self, material_ids: List[str] = None,
                           target_properties: List[str] = None) -> Dict[str, Any]:
        """
        Analyze missing properties across materials.
        
        Args:
            material_ids: List of materials to analyze (None = all)
            target_properties: Specific properties to check (None = all known)
            
        Returns:
            Analysis results with missing data summary and recommendations
        """
        # Get materials to analyze
        if material_ids:
            materials = [self.db.get_material(mid) for mid in material_ids 
                        if self.db.get_material(mid)]
        else:
            materials = self.db.get_all_materials()
            
        if not materials:
            return {'error': 'No materials found to analyze'}
            
        results = {
            'summary': {
                'total_materials': len(materials),
                'materials_analyzed': []
            },
            'missing_by_material': {},
            'missing_by_property': defaultdict(list),
            'recommendations': {},
            'completeness_scores': {}
        }
        
        # Analyze each material
        run_types = set()           # every type the runs hold (Calculation Coverage)
        for material in materials:
            mat_id = material['material_id']
            results['summary']['materials_analyzed'].append(mat_id)
            
            # Get existing properties
            properties = self.db.get_material_properties(mat_id)
            existing_props = {p['property_name'] for p in properties}
            
            # Get calculation history (its runs, not its machine-learned pre-screens)
            from mace.core.displaced_rows import own_runs
            from mace.core.screen_rows import runs
            calculations = runs(self.db.get_material_calculations(mat_id))
            # (a displaced supercell's single point is not the material's SP)
            completed_calcs = {c['calc_type'] for c in own_runs(calculations)
                             if c.get('status') == 'completed'}
            run_types.update(c['calc_type'] for c in calculations if c.get('calc_type'))
            
            # Analyze missing properties
            missing_analysis = self._analyze_material_missing(
                mat_id, existing_props, completed_calcs, target_properties,
                dimensionality=self._dimensionality(material)
            )
            
            results['missing_by_material'][mat_id] = missing_analysis
            
            # Update missing by property
            for prop in missing_analysis['missing_properties']:
                results['missing_by_property'][prop].append(mat_id)
                
            # Calculate completeness score
            total_expected = len(missing_analysis['expected_properties'])
            if total_expected > 0:
                # Only count properties that are actually expected
                matching_props = existing_props.intersection(set(missing_analysis['expected_properties']))
                completeness = len(matching_props) / total_expected
            else:
                completeness = 1.0
            results['completeness_scores'][mat_id] = completeness
            
        results['summary']['calculation_types'] = sorted(run_types)

        # Generate recommendations
        self._generate_recommendations(results)
        
        # Add statistics
        self._add_statistics(results)
        
        return results
        
    def _analyze_material_missing(self, material_id: str, 
                                existing_props: Set[str],
                                completed_calcs: Set[str],
                                target_properties: List[str] = None,
                                dimensionality: Optional[int] = None) -> Dict:
        """Analyze missing properties for a single material (a key of
        DIMENSIONAL is expected only at its dimensionalities, when the
        material's is known)."""
        analysis = {
            'existing_properties': sorted(existing_props),
            'completed_calculations': sorted(completed_calcs),
            'expected_properties': set(),
            'missing_properties': set(),
            'missing_by_calc_type': defaultdict(list),
            'suggested_calculations': []
        }
        
        # Determine expected properties based on completed calculations
        for calc_type in completed_calcs:
            if calc_type in self.CALC_TYPE_PROPERTIES:
                expected = self.CALC_TYPE_PROPERTIES[calc_type]
                analysis['expected_properties'].update(expected['required'])
                analysis['expected_properties'].update(expected['optional'])
        if dimensionality is not None:
            analysis['expected_properties'] = {
                p for p in analysis['expected_properties']
                if dimensionality in self.DIMENSIONAL.get(p, (dimensionality,))}
        for pair in self.EITHER_OF:
            if existing_props.intersection(pair):
                analysis['expected_properties'] -= set(pair) - existing_props
                
        # If target properties specified, focus on those
        if target_properties:
            analysis['expected_properties'] = analysis['expected_properties'].intersection(
                set(target_properties)
            )
            
        # Find missing properties
        analysis['missing_properties'] = analysis['expected_properties'] - existing_props
        
        # Categorize missing by calculation type
        for prop in analysis['missing_properties']:
            for calc_type, props_dict in self.CALC_TYPE_PROPERTIES.items():
                all_props = props_dict['required'] + props_dict['optional']
                if prop in all_props:
                    analysis['missing_by_calc_type'][calc_type].append(prop)
                    
        # Suggest calculations to get missing properties
        suggested_calcs = set()
        for prop in analysis['missing_properties']:
            # Check if property has known dependencies. Match the FULL dependency
            # key (or one of its variants), NOT just its first underscore token --
            # 'band_gap'.split('_')[0] == 'band' used to match every band_* property
            # and over-suggest SP/BAND/DOSS/TRANSPORT. Also skip already-completed
            # calc types so a finished SP isn't recommended again.
            for dep_name, dep_calcs in self.PROPERTY_DEPENDENCIES.items():
                if prop == dep_name or prop.startswith(dep_name + '_'):
                    suggested_calcs.update(c for c in dep_calcs if c not in completed_calcs)
                    
        # Also check direct calc type mapping
        for calc_type, missing_props in analysis['missing_by_calc_type'].items():
            if missing_props and calc_type not in completed_calcs:
                suggested_calcs.add(calc_type)
                
        analysis['suggested_calculations'] = sorted(suggested_calcs)
        
        # Convert sets to sorted lists for JSON serialization
        analysis['expected_properties'] = sorted(analysis['expected_properties'])
        analysis['missing_properties'] = sorted(analysis['missing_properties'])
        
        return analysis
        
    def _generate_recommendations(self, results: Dict):
        """Generate actionable recommendations based on missing data analysis."""
        recommendations = {
            'global': [],
            'by_material': {},
            'by_calculation_type': defaultdict(list)
        }
        
        # Global recommendations
        total_mats = results['summary']['total_materials']
        
        # Find most commonly missing properties
        missing_counts = [(prop, len(mats)) for prop, mats 
                         in results['missing_by_property'].items()]
        missing_counts.sort(key=lambda x: x[1], reverse=True)
        
        if missing_counts:
            top_missing = missing_counts[:5]
            recommendations['global'].append({
                'priority': 'high',
                'message': f"Most commonly missing properties across {total_mats} materials:",
                'details': [f"{prop}: missing in {count} materials ({count/total_mats*100:.1f}%)" 
                           for prop, count in top_missing]
            })
            
        # Find materials with lowest completeness
        sorted_completeness = sorted(results['completeness_scores'].items(), 
                                   key=lambda x: x[1])
        incomplete_mats = [(m, s) for m, s in sorted_completeness if s < 0.5]
        
        if incomplete_mats:
            recommendations['global'].append({
                'priority': 'medium',
                'message': f"Materials with less than 50% property completeness ({len(incomplete_mats)} found):",
                'details': [f"{mat}: {score*100:.1f}% complete" 
                           for mat, score in incomplete_mats[:10]]
            })
            
        # Per-material recommendations
        for mat_id, analysis in results['missing_by_material'].items():
            mat_recs = []
            
            # Suggest calculations
            if analysis['suggested_calculations']:
                mat_recs.append({
                    'priority': 'high',
                    'message': f"Run these calculations to obtain missing properties:",
                    'calculations': analysis['suggested_calculations']
                })
                
            # Check for incomplete calculations
            missing_by_calc = analysis['missing_by_calc_type']
            for calc_type in analysis['completed_calculations']:
                if calc_type in missing_by_calc and missing_by_calc[calc_type]:
                    mat_recs.append({
                        'priority': 'medium',
                        'message': f"{calc_type} calculation may have failed to extract properties:",
                        'missing_properties': missing_by_calc[calc_type]
                    })
                    
            if mat_recs:
                recommendations['by_material'][mat_id] = mat_recs
                
        # By calculation type recommendations
        calc_type_missing = defaultdict(set)
        for mat_id, analysis in results['missing_by_material'].items():
            for calc_type, props in analysis['missing_by_calc_type'].items():
                if props:
                    calc_type_missing[calc_type].add(mat_id)
                    
        for calc_type, materials in calc_type_missing.items():
            if len(materials) >= 0.1 * total_mats:  # If affects >10% of materials
                recommendations['by_calculation_type'][calc_type] = {
                    'priority': 'high',
                    'message': f"{calc_type} properties missing for {len(materials)} materials",
                    'action': f"Consider running {calc_type} calculations for these materials"
                }
                
        results['recommendations'] = recommendations
        
    def _add_statistics(self, results: Dict):
        """Add summary statistics to results."""
        stats = {
            'average_completeness': 0.0,
            'property_coverage': {},
            'calculation_coverage': {}
        }
        
        # Average completeness
        if results['completeness_scores']:
            stats['average_completeness'] = sum(results['completeness_scores'].values()) / len(results['completeness_scores'])
            
        # Property coverage
        all_props = set()
        for analysis in results['missing_by_material'].values():
            all_props.update(analysis['expected_properties'])
            
        for prop in all_props:
            missing_count = len(results['missing_by_property'].get(prop, []))
            present_count = results['summary']['total_materials'] - missing_count
            stats['property_coverage'][prop] = {
                'present': present_count,
                'missing': missing_count,
                'coverage': present_count / results['summary']['total_materials'] if results['summary']['total_materials'] > 0 else 0
            }
            
        # Calculation coverage
        calc_counts = defaultdict(int)
        for analysis in results['missing_by_material'].values():
            for calc_type in analysis['completed_calculations']:
                calc_counts[calc_type] += 1
                
        # the table's types and every other type the runs hold
        for calc_type in list(self.CALC_TYPE_PROPERTIES) + [
                t for t in results['summary'].get('calculation_types', []) if t not in self.CALC_TYPE_PROPERTIES]:
            count = calc_counts.get(calc_type, 0)
            stats['calculation_coverage'][calc_type] = {
                'completed': count,
                'coverage': count / results['summary']['total_materials'] if results['summary']['total_materials'] > 0 else 0
            }
            
        results['statistics'] = stats
        
    def format_missing_data_report(self, analysis_results: Dict, 
                                  detail_level: str = 'summary') -> str:
        """
        Format missing data analysis as readable report.
        
        Args:
            analysis_results: Results from analyze_missing_data()
            detail_level: 'summary', 'detailed', or 'full'
            
        Returns:
            Formatted report string
        """
        lines = []
        
        # Header
        lines.append("=== Missing Data Analysis Report ===")
        lines.append(f"Materials analyzed: {analysis_results['summary']['total_materials']}")
        lines.append(f"Average completeness: {analysis_results['statistics']['average_completeness']*100:.1f}%")
        lines.append("")
        
        # Global recommendations
        if analysis_results['recommendations']['global']:
            lines.append("=== Key Findings ===")
            for rec in analysis_results['recommendations']['global']:
                lines.append(f"\n[{rec['priority'].upper()}] {rec['message']}")
                if 'details' in rec:
                    for detail in rec['details']:
                        lines.append(f"  - {detail}")
            lines.append("")
            
        # Property coverage summary
        lines.append("=== Property Coverage ===")
        prop_coverage = analysis_results['statistics']['property_coverage']
        sorted_props = sorted(prop_coverage.items(), 
                            key=lambda x: x[1]['coverage'], reverse=True)
        
        if detail_level in ['detailed', 'full']:
            for prop, coverage in sorted_props[:20]:  # Top 20
                lines.append(f"{prop:30} {coverage['coverage']*100:5.1f}% "
                           f"({coverage['present']}/{analysis_results['summary']['total_materials']})")
        else:
            # Just show summary
            fully_covered = sum(1 for p, c in sorted_props if c['coverage'] == 1.0)
            partially_covered = sum(1 for p, c in sorted_props if 0 < c['coverage'] < 1.0)
            not_covered = sum(1 for p, c in sorted_props if c['coverage'] == 0)
            
            lines.append(f"Fully covered properties: {fully_covered}")
            lines.append(f"Partially covered properties: {partially_covered}")
            lines.append(f"Not covered properties: {not_covered}")
            
        lines.append("")
        
        # Calculation coverage
        lines.append("=== Calculation Coverage ===")
        calc_coverage = analysis_results['statistics']['calculation_coverage']
        for calc_type, coverage in sorted(calc_coverage.items()):
            lines.append(f"{calc_type:15} {coverage['coverage']*100:5.1f}% "
                       f"({coverage['completed']}/{analysis_results['summary']['total_materials']})")
        lines.append("")
        
        # Material-specific details (if requested)
        if detail_level == 'full':
            lines.append("=== Material Details ===")
            for mat_id, analysis in analysis_results['missing_by_material'].items():
                if analysis['missing_properties']:  # Only show materials with missing data
                    lines.append(f"\n{mat_id}:")
                    lines.append(f"  Completeness: {analysis_results['completeness_scores'][mat_id]*100:.1f}%")
                    lines.append(f"  Missing properties: {', '.join(analysis['missing_properties'][:10])}")
                    if len(analysis['missing_properties']) > 10:
                        lines.append(f"  ... and {len(analysis['missing_properties'])-10} more")
                    if analysis['suggested_calculations']:
                        lines.append(f"  Suggested calculations: {', '.join(analysis['suggested_calculations'])}")
                        
        # Recommendations summary
        if detail_level in ['detailed', 'full']:
            mat_recs = analysis_results['recommendations']['by_material']
            if mat_recs:
                lines.append("\n=== Top Material Recommendations ===")
                for mat_id, recs in list(mat_recs.items())[:5]:  # Top 5
                    lines.append(f"\n{mat_id}:")
                    for rec in recs:
                        lines.append(f"  [{rec['priority']}] {rec['message']}")
                        if 'calculations' in rec:
                            lines.append(f"    Calculations: {', '.join(rec['calculations'])}")
                            
        return "\n".join(lines)


def analyze_missing_data(db, material_ids: List[str] = None,
                       target_properties: List[str] = None,
                       output_format: str = 'report',
                       detail_level: str = 'summary') -> str:
    """
    Convenience function to analyze missing data.
    
    Args:
        db: MaterialDatabase instance
        material_ids: List of materials to analyze (None = all)
        target_properties: Specific properties to check (None = all)
        output_format: 'report', 'json', or 'dict'
        detail_level: For report format - 'summary', 'detailed', or 'full'
        
    Returns:
        Formatted analysis results
    """
    analyzer = MissingDataAnalyzer(db)
    results = analyzer.analyze_missing_data(material_ids, target_properties)
    
    if output_format == 'report':
        return analyzer.format_missing_data_report(results, detail_level)
    elif output_format == 'json':
        return json.dumps(results, indent=2, default=str)
    else:  # dict
        return results