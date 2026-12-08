"""PL-E2E: the LAMMPS single-point and minimization chains (contracts/LAMMPS.md test row "SP and OPT paths"), split
from ``tests/test_lammps_e2e.py`` for time; the chain, its replay rule and the checks are that file's (``Chain``,
``check_completed``).

Dimensionality: SP on a molecule (EC), a chain (polyacetylene) and a bulk crystal (diamond); the 2D single point is
n/a here because PL-HP1 kept no hBN single-point log (``h2-hBN-sp`` holds only ``job_final.lammpstrj``,
tests/data/lammps/MANIFEST.json), so the layer runs as OPT here and as MD in the other file. OPT on EC,
polyacetylene, hBN and SOD (``h3-diamond-opt`` kept no ``job_final.data``).

V2: the numbers cite the fixture line LAMMPS printed or a hand calculation; the other stored values are compared
with ``extract`` of the same run (differential).
"""
import pytest

from test_lammps_e2e import DIMS, Chain, check_completed

from mace import codes


def _rel(a, b, tol=1e-12):
    return abs(a - b) <= tol * max(abs(a), abs(b))


@pytest.mark.parametrize("sid", ["EC", "polyacetylene", "diamond"])
def test_sp_chain(sid, tmp_path):
    from test_codes_lammps_read import ROWS
    rid = "h2-%s-sp" % sid
    c = Chain(tmp_path).convert(sid, "SP", "%s-sp" % sid).submit().replay(rid)
    c.callback("COMPLETED")
    assert ROWS[rid]["observed_class"] == "COMPLETED" and codes.get("lammps").classify(c.out)[0] == "completed"
    values = check_completed(c, "SP")
    assert values["atoms_in_unit_cell"] == c.sidecar["lammps"]["n_input_atoms"]
    assert c.name + ".final.extxyz" in {p.name for p in c.work.iterdir()}
    if sid == "diamond":
        # h2-diamond-sp/job.log:73: pe 58.2194295757589 eV and press 256040.400203689 bar for the 5 5 5 supercell
        # (golden_inputs/diamond-sp/job.mace.json multiplicity 125): per input cell 58.2194295757589 / 125
        assert _rel(values["ff_total_energy_ev"], 0.465755436606071)
        assert _rel(values["ff_total_energy_ev"], 58.2194295757589 / 125)
        assert _rel(values["ff_pressure_gpa"], 256040.400203689 * 1e-4)          # bar -> GPa: 25.6040400203689
        assert c.name + ".final.cif" in {p.name for p in c.work.iterdir()}       # 3D with ASE
    elif sid == "EC":
        # h2-EC-sp/job.log:98: pe 1.31018881534069 eV, supercell 1 1 1 (golden_inputs/EC-sp/job.mace.json)
        assert _rel(values["ff_total_energy_ev"], 1.31018881534069)
    if DIMS[sid] in (0, 1):
        assert "ff_pressure_gpa" not in values and "ff_stress_2d_gpa_a" not in values      # LC4


#: "Stopping criterion = force tolerance" in each row's log (gunzipped for EC): h3-EC-opt/job.log.gz:112,
#: h3-polyacetylene-opt/job.log:96, h3-hBN-opt/job.log:93, h3-SOD-opt/job.log:86
@pytest.mark.parametrize("sid", ["EC", "polyacetylene", "hBN", "SOD"])
def test_opt_chain(sid, tmp_path):
    from test_codes_lammps_read import ROWS
    rid = "h3-%s-opt" % sid
    c = Chain(tmp_path).convert(sid, "OPT", "%s-opt" % sid).submit().replay(rid)
    c.callback("COMPLETED")
    lammps = codes.get("lammps")
    assert ROWS[rid]["observed_class"] == "MIN_CONVERGED"
    assert lammps.classify(c.out) == ("completed", "MIN_CONVERGED")
    values = check_completed(c, "OPT")
    assert values["lammps_stop_criterion"] == "force tolerance" and values["optimization_converged"] is True
    if sid == "EC":
        assert values["optimization_cycles"] == 34          # h3-EC-opt/job.log.gz:118 "Iterations, ... = 34 68"
    # the final structure, folded onto the input cell (no supercell_copies), stored and written
    final = lammps.final_structure(c.out)
    n_input = c.sidecar["lammps"]["n_input_atoms"]
    assert "supercell_copies" not in dict(final.provenance or ())
    assert len(final.positions) == n_input == values["atoms_in_unit_cell"]
    assert c.name + ".final.extxyz" in {p.name for p in c.work.iterdir()}
    if DIMS[sid] == 2:
        assert "ff_pressure_gpa" not in values and values.get("ff_stress_2d_gpa_a") is not None   # LC4
    elif DIMS[sid] == 3:
        assert values.get("ff_pressure_gpa") is not None
    else:
        assert "ff_pressure_gpa" not in values
