"""The Database view's routes send a failed run's class and message (FIX-P456c: DBV-SPEC §12.1 WO-4 (4), §3.3, §3.5).

``db/x/calc`` (``db_routes.calc_doc``) sent ``error_type`` only and the Calculations view (``db.calculations_page``)
neither: the Calculation page and the view could show the word "failed" but never why. Now ``calc_doc`` sends
``error_message`` and ``recorded`` (a row the folder build made: "MACE did not track this run"), and each
Calculations view row its ``error_type`` and ``error_message``. The rows are a real build's (the failed QE run of
tests/test_db_build_failed_runs.py)."""
from pathlib import Path

from test_db_build_failed_runs import _build, _qe_failed, _rows


class _St:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def resolve(self, rel):
        return (self.root / rel).resolve()

    def rel(self, p):
        return Path(p).resolve().relative_to(self.root).as_posix()


def test_the_routes_send_the_class_and_the_message(tmp_path):
    from mace.gui import db as gui_db
    from mace.gui import db_routes
    folder = tmp_path / "qe"
    _qe_failed(folder)
    _build(tmp_path, folder)
    (row,) = _rows(folder)
    doc = db_routes.calc_doc(_St(folder), folder / "materials.db", row["calc_id"])["calc"]
    assert (doc["status"], doc["error_type"], doc["error_message"], doc["recorded"]) == \
        ("failed", "SCF_NOT_CONVERGED", "QE reported SCF_NOT_CONVERGED in job.pwo", True)
    page = gui_db.calculations_page(folder / "materials.db", gui_db.Filters(), limit=50)
    (r,) = [x for x in page["rows"] if x["calc_id"] == row["calc_id"]]
    assert (r["status"], r["error_type"], r["error_message"]) == \
        ("failed", "SCF_NOT_CONVERGED", "QE reported SCF_NOT_CONVERGED in job.pwo")
