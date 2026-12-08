"""The MD averages of a force-field MD run (contracts/LAMMPS.md LK35, PLX-7, PLX-20): the one computation of the
``md_*`` values the store path keeps and the GUI shows.

The thermo series comes from the run's code through its dynamics facet (``thermo_series``); this module never
reads a log. The equilibrated frames are the ones MSER keeps on the potential energy, with the run's own batch
size and fewest batches (``md.analysis.mser_batch``, ``md.analysis.mser_min_batches``; every value the user set
takes effect, decision 58). Means are over the kept frames; the spread is the population standard deviation; the
energy drift is over the kept frames too, with a note under a thermostat (``_md_thermostat``, the run's own intent).
Per-cell values are per input cell: the simulated supercell holds
``_md_cell_copies`` copies of ``_md_input_atoms`` atoms, both given by the store path from the run record.

Standard library at import; the code registry and ``mace.core`` are imported inside the function.
"""
from __future__ import annotations

import statistics
from pathlib import Path

from mace.properties.registry import Output, Skip, derived

DRIFT_HELP = ("total energy of the last thermo row minus the first row kept after the equilibration rows (the rows "
              "the means use), per atom; under a Langevin or Nosé-Hoover thermostat this is the thermostat's "
              "energy exchange, not an integration error")
#: md_etotal_drift_ev_per_atom_note of a run under a thermostat
DRIFT_NOTE = "with a thermostat this measures warm-up, not conservation"

#: the two MSER settings as the setup form names them (UX_AUDIT_QE_LAMMPS.md §3.2, Advanced → Analysis)
_SETTINGS = (("_md_mser_batch", "MSER batch size", "md.analysis.mser_batch"),
             ("_md_mser_min_batches", "Fewest batches for equilibration", "md.analysis.mser_min_batches"))


@derived("thermo", calc_types=("MD",), codes=("lammps",), category="dynamics", group="Molecular dynamics",
         version="1", requires=("_md_cell_copies", "_md_input_atoms", "_md_mser_batch", "_md_mser_min_batches"),
         description="MD averages over the equilibrated frames (MSER), the energy drift, frame count and "
                     "simulated time",
         source="the code's dynamics facet (thermo_series) and the run record's md.analysis options",
         outputs=(
             Output("md_mean_temperature_k", "K", label="⟨T⟩",
                    description="mean temperature over the equilibrated frames"),
             Output("md_std_temperature_k", "K", label="σ<sub>T</sub>",
                    description="population standard deviation of the temperature over the equilibrated frames"),
             Output("md_mean_potential_energy_ev_per_atom", "eV/atom", label="⟨E<sub>pot</sub>⟩ per atom",
                    description="mean potential energy per atom over the equilibrated frames"),
             Output("md_etotal_drift_ev_per_atom", "eV/atom", label="E<sub>tot</sub> drift per atom (after equilibration)",
                    description=DRIFT_HELP),
             Output("md_etotal_drift_ev_per_atom_note", "category", "text", label="Note on the E<sub>tot</sub> drift",
                    description="why the E_tot drift is no conservation check: the run had a thermostat"),
             Output("md_mean_pressure_gpa", "GPa", label="⟨P⟩",
                    description="mean pressure over the equilibrated frames (3D)"),
             Output("md_mean_volume_a3", "Å³", label="⟨V⟩ per input cell",
                    description="mean volume per input cell over the equilibrated frames (3D)"),
             Output("md_mean_density_g_cm3", "g/cm³", label="⟨ρ⟩",
                    description="mean density over the equilibrated frames (3D)"),
             Output("md_frames_count", "dimensionless", "int", label="Thermo frames",
                    description="rows of the MD thermo series"),
             Output("md_equilibration_discarded_count", "dimensionless", "int", label="Frames discarded",
                    description="leading thermo rows MSER discarded as equilibration"),
             Output("md_equilibration_found", "boolean", "bool", label="Equilibration found",
                    description="MSER found where the run equilibrated (else every frame is averaged)"),
             Output("md_simulated_time_ps", "ps", label="Simulated time",
                    description="time of the last thermo row minus the first"),
         ))
def thermo(ctx):
    from mace import codes
    from mace.codes.base import has_facet
    from mace.core.run import RunHandle
    from mace.core.trajectory import mser_cut
    for name, label, key in _SETTINGS:
        value = ctx.value(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise Skip("%s (%s) must be at least 1 (it is %s)" % (label, key, value))
    if not ctx.code:
        raise Skip("the run's code is not named: the MD averages need its dynamics facet")
    backend = codes.get(ctx.code)
    if not has_facet(backend, "dynamics"):
        raise Skip("the run's code (%s) has no dynamics facet" % ctx.code)
    out = Path(ctx.output_file)
    handle = RunHandle(material_id=ctx.material_id or out.stem, code=ctx.code, work_dir=str(out.parent),
                       job_name=out.stem)
    try:
        summary = backend.thermo_series(handle)
    except ValueError as exc:                   # no MD thermo block (it never returns an empty series)
        raise Skip(str(exc)) from None
    series, times = summary.series, summary.time_ps
    atoms = ctx.value("_md_cell_copies") * ctx.value("_md_input_atoms")
    pe = series.get("potential_energy_ev")
    cut = mser_cut(pe, batch=ctx.value("_md_mser_batch"), min_batches=ctx.value("_md_mser_min_batches")) \
        if pe else None
    start = cut or 0

    def mean(key, scale=1.0):
        values = series.get(key)
        return statistics.fmean(values[start:]) / scale if values else None

    temps = series.get("temperature_k")
    kept_t = temps[start:] if temps else ()
    etot = series.get("energy_ev")
    got = {
        "md_mean_temperature_k": statistics.fmean(kept_t) if kept_t else None,
        "md_std_temperature_k": statistics.pstdev(kept_t) if kept_t else None,
        "md_mean_potential_energy_ev_per_atom": mean("potential_energy_ev", atoms),
        "md_etotal_drift_ev_per_atom": (etot[-1] - etot[start]) / atoms if etot and start < len(etot) else None,
        "md_etotal_drift_ev_per_atom_note": DRIFT_NOTE if etot and ctx.value("_md_thermostat") else None,
        "md_mean_pressure_gpa": mean("pressure_gpa"),
        "md_mean_volume_a3": mean("volume_a3", ctx.value("_md_cell_copies")),
        "md_mean_density_g_cm3": mean("density_g_cm3"),
        "md_frames_count": len(times),
        "md_equilibration_discarded_count": start,
        "md_equilibration_found": cut is not None,
        "md_simulated_time_ps": times[-1] - times[0] if times else None,
    }
    return {k: v for k, v in got.items() if v is not None}
