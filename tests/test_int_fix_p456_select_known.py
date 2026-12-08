"""The value rule (``mace.properties.select``) walks a derived property's stored key by the same calculation types in
every process.

A derived property's output key (``mechanics_derived``, written by ELASTIC, QHA and FREQ runs) is known to
``mace.utils.property_keys`` only once ``mace.properties.registry`` has loaded the definitions. ``select.type_order``
read the key's category without loading them, so a process that had not drawn the Database view yet (``mace database
--action export``) walked the default order and took the FREQ run's value, while the GUI server, which had, took the
QHA run's: the CLI and GUI exports of one database disagreed (found while building F456-213 on the example suite:
polyacetylene's ``mechanics_derived``). The rule now loads the definitions before it reads a category.
"""
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROBE = ("import json; from mace.properties import select; "
         "print(json.dumps([select.type_order('mechanics_derived'), select.is_thermo('mechanics_derived')]))")


def test_a_fresh_process_walks_a_derived_key_as_one_that_loaded_the_definitions():
    fresh = subprocess.run([sys.executable, "-c", PROBE], cwd=str(REPO), capture_output=True, text=True, timeout=120)
    assert fresh.returncode == 0, fresh.stderr
    from mace.properties import registry, select
    registry.load()
    assert json.loads(fresh.stdout) == [select.type_order("mechanics_derived"), select.is_thermo("mechanics_derived")]
    assert select.type_order("mechanics_derived")[0] != "OPT"     # the key's own types come first, not the default walk
