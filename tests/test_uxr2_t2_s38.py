"""S-38 (U-270, the modules' half): correlate needs at least 5 materials per pair by default (1.1.6: 3). The
command line passes its own --min-samples (5, t1's half); this is the default of the module, which the
interactive explorer's ``correlate`` and a Python caller get. Through mace_cli's explorer on a copy of the example
suite's database; the pair's count is read by sqlite.
"""
import inspect

from test_bld_screen import suite_db  # noqa: F401  (the module fixture of the example suite)
from test_uxr2_t2_rows import db, db_cli, rows  # noqa: F401


def test_the_module_defaults_are_5():
    from mace.database.analysis import correlation
    for fn in (correlation.calculate_property_correlations, correlation.PropertyCorrelation.calculate_correlations):
        assert inspect.signature(fn).parameters["min_samples"].default == 5, fn


def test_the_explorer_s_correlate_needs_5_materials(db):
    # a numeric key on 3 or 4 materials, each with a different value, beside the total energy
    found = rows(db, "SELECT property_name, COUNT(DISTINCT material_id) n FROM properties WHERE property_name IN "
                     "(SELECT property_name FROM properties WHERE typeof(property_value) = 'real' GROUP BY 1 "
                     "HAVING COUNT(DISTINCT property_value) > 1) GROUP BY 1 HAVING n BETWEEN 3 AND 4 "
                     "ORDER BY 1 LIMIT 1")
    assert found
    key, n = found[0]
    (both,) = rows(db, "SELECT COUNT(DISTINCT a.material_id) FROM properties a JOIN properties b ON "
                       "a.material_id = b.material_id WHERE a.property_name = ? AND "
                       "b.property_name = 'total_energy_au'", (key,))[0]
    assert 3 <= both <= 4
    p = db_cli(db, "--action", "interactive", stdin=f"correlate {key} total_energy_au\nexit\n")
    assert p.returncode == 0 and "Traceback" not in p.stdout + p.stderr, p.stdout[-2000:] + p.stderr[-2000:]
    assert f"{key} vs total_energy_au: too few materials with both ({both}; at least 5 needed)" in p.stdout, \
        p.stdout[-2000:]
