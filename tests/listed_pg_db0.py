"""Calls of the PG-DB0 listed-change pins (tests/data/listed_changes/PG-DB0-*.json): each takes the case's text."""
import json
import os
import tempfile
from pathlib import Path


def run_dates(text: str, name: str = "run.out") -> dict:
    """mace.database.run_record.run_dates of an output holding ``text``."""
    from mace.database import run_record
    with tempfile.TemporaryDirectory(dir=os.environ.get("MACE_TEST_TMP")) as d:
        out = Path(d) / name
        out.write_text(text)
        got = run_record.run_dates(out)
    return {k: got[k] for k in ("started_at", "completed_at")}


def phonon_subtype(text: str) -> object:
    from mace.database import run_record
    with tempfile.TemporaryDirectory(dir=os.environ.get("MACE_TEST_TMP")) as d:
        out = Path(d) / "run.out"
        out.write_text(text)
        return run_record.phonon_subtype(out)


def cli_cell(text: str, value=None, unit=None, dimensionality=None) -> list:
    """(label, value, unit) of stored key ``text`` as mace database --action properties prints it."""
    from mace.properties import rows
    return list(rows.cell(text, value, None, unit, dimensionality=dimensionality))


def latex_header(text: str) -> str:
    """The LaTeX export's header row for the records of JSON ``text``."""
    from mace.utils.db_export_formats import ExportFormatter
    out = ExportFormatter().render(json.loads(text), "latex").decode()
    return next(line for line in out.splitlines() if "Formula" in line)
