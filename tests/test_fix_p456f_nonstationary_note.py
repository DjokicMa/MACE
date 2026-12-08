"""F456-158 (FIX-P456f part f3; contracts/MIXED.md §2.5 ``freq_geometry``: "direct (recorded
flags_json.nonstationary = true, flagged in plots and the GUI)"): every plot of a FREQ run that used its parent's
geometry as it is carries one sentence, ``mace.workflow.status.NONSTATIONARY_NOTE``, read by one function,
``status.plot_note`` (the hand-off record beside the output, which wins, else the run's materials.db row).

The record is the product's own: ``mace next --batch --code crystal --calc-type FREQ --freq-geometry direct`` on a
finished QE run (``tests/test_cli_next.py``'s route) writes it; it is set beside the example suite's real CRYSTAL23
diamond FREQ run (``examples/suite/2-dense-3d/diamond/FREQ``: its .out, IRSPEC.DAT and RAMSPEC.DAT). Through
``mace_cli`` as a subprocess: ``mace plotting --freq`` says the sentence and puts it on the saved page; ``--list-modes``
says it; ``--ir`` and ``--raman`` say it and draw it into the saved figure. The same run without the record has none
of it (guard)."""
import html
import json
import lzma
import shutil

import pytest

from conftest import REPO_ROOT
from mace.workflow import status
from test_cli_code_qe import child_env, mace
from test_cli_next import _qe_parent, _run

NOTE = status.NONSTATIONARY_NOTE
SUITE = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "FREQ"
FILES = ("diamond_freq.out", "diamond_freq_IRSPEC.DAT", "diamond_freq_RAMSPEC.DAT")


def _run_folder(folder):
    folder.mkdir(parents=True)
    shutil.copyfile(SUITE / "diamond_freq.d12", folder / "diamond_freq.d12")
    for name in FILES:
        (folder / name).write_bytes(lzma.decompress((SUITE / f"{name}.xz").read_bytes()))
    return folder / "diamond_freq.out"


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("f3_nonstationary")
    out = _qe_parent(tmp)
    env = child_env(tmp)
    direct = _run(env, tmp / "direct", "next", "--batch", "--code", "crystal", "--calc-type", "FREQ",
                  "--freq-geometry", "direct", str(out))
    assert direct.returncode == 0, direct.stderr[-3000:]
    (record,) = (tmp / "direct").glob("*.handoff/handoff.json")
    assert json.loads(record.read_text())["flags"] == {"nonstationary": True}
    flagged = _run_folder(tmp / "flagged")
    (flagged.parent / "diamond_freq.handoff").mkdir()
    shutil.copyfile(record, flagged.parent / "diamond_freq.handoff" / "handoff.json")
    plain = _run_folder(tmp / "plain")
    return {"tmp": tmp, "env": env, "flagged": flagged, "plain": plain}


def test_the_record_beside_the_output_flags_it(runs):
    assert status.plot_note(runs["flagged"], db="none") == NOTE
    assert status.plot_note(runs["plain"], db="none") is None
    assert "imaginary modes" in NOTE and "--freq-geometry direct" in NOTE


def _db_row(folder, flags):
    from mace.database.materials import MaterialDatabase
    db = MaterialDatabase(str(folder / "materials.db"))
    db.create_material("diamond", "C2")
    calc_id = db.create_calculation("diamond", "FREQ", input_file=str(folder / "diamond_freq.d12"), work_dir=str(folder))
    db.store_run_columns(calc_id, flags_json=json.dumps(flags))
    return folder / "materials.db"


def test_the_database_row_flags_it_and_the_record_wins(tmp_path):
    # no record: the run's row says it
    only_db = _run_folder(tmp_path / "db")
    _db_row(only_db.parent, {"nonstationary": True})
    assert status.plot_note(only_db) == NOTE
    # a record without the flag (a reoptimized FREQ's) and a row that says nonstationary: the record wins
    rec = _run_folder(tmp_path / "rec")
    (rec.parent / "diamond_freq.handoff").mkdir()
    (rec.parent / "diamond_freq.handoff" / "handoff.json").write_text(json.dumps({"flags": {}}))
    _db_row(rec.parent, {"nonstationary": True})
    assert status.plot_note(rec) is None
    # a record with the flag and a row without it: the record wins
    rec2 = _run_folder(tmp_path / "rec2")
    (rec2.parent / "diamond_freq.handoff").mkdir()
    (rec2.parent / "diamond_freq.handoff" / "handoff.json").write_text(json.dumps({"flags": {"nonstationary": True}}))
    _db_row(rec2.parent, {"nonstationary": False})
    assert status.plot_note(rec2) == NOTE


def _plot(runs, *args):
    proc = mace(runs["env"], "plotting", *args, cwd=runs["tmp"])
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return proc.stdout


@pytest.mark.parametrize("which", ["flagged", "plain"])
def test_mace_plotting_freq_says_it_and_puts_it_on_the_page(runs, which):
    pytest.importorskip("plotly")
    out = runs[which]
    said = _plot(runs, "--freq", str(out), "-o", str(runs["tmp"] / f"freq-{which}"))
    pages = sorted((runs["tmp"] / f"freq-{which}").rglob("*.html"))
    assert pages, said
    listed = _plot(runs, "--freq", str(out), "--list-modes")
    if which == "flagged":
        assert f"Note: {out.name}: {NOTE}" in said and f"Note: {out.name}: {NOTE}" in listed
        for page in pages:
            text = page.read_text(encoding="utf-8")
            body = text.index(">", text.lower().index("<body")) + 1
            assert text[body:].startswith('<div role="note"') and f"Note: {html.escape(NOTE)}</div>" in text[body:body + 600]
    else:
        assert NOTE not in said and NOTE not in listed
        assert all('<div role="note"' not in p.read_text(encoding="utf-8") for p in pages)


@pytest.mark.parametrize("which", ["flagged", "plain"])
@pytest.mark.parametrize("kind", ["ir", "raman"])
def test_mace_plotting_spectra_say_it_and_draw_it_into_the_figure(runs, which, kind):
    folder = runs[which].parent
    spec = folder / ("diamond_freq_IRSPEC.DAT" if kind == "ir" else "diamond_freq_RAMSPEC.DAT")
    dest = runs["tmp"] / f"{kind}-{which}"
    said = _plot(runs, f"--{kind}", str(spec), "--format", "svg", "-o", str(dest))
    (svg,) = sorted(dest.glob("*.svg"))
    text = svg.read_text(encoding="utf-8")        # matplotlib writes each text as a comment beside its glyphs
    if which == "flagged":
        assert f"Note: {NOTE}" in said
        assert "Note: This frequency run used its parent's geometry" in text and "frequencies are expected." in text
    else:
        assert NOTE not in said and "Note: This frequency run" not in text
