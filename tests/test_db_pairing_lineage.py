"""Runs paired and rows made through the database's record:

15. a BAND and a DOSS whose rows share their SP parent pair wherever their folders are (the GUI's partner and
    `mace plotting`'s default pairing, one rule); an electronic BAND never pairs with a phonon DOS; the folder rules
    still come first;
16. transport and normal-mode plots drawn from the database when the files are gone equal those drawn from the files
    (every transport quantity of a 3D, 2D and 1D run; the modes of a 3D and a 0D run), in the GUI's readers and in
    `mace plotting` (one reader);
17. one calculations row for another code's run: the queue callback's row (``register_run``, a replayed QE run) and
    the folder build's row of the same run (``store_code_run``) hold the same columns and values, but for the ones
    a run's place and time give (listed below).
"""
import json
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))


def rows(db: Path, sql: str, args=()) -> list:
    with sqlite3.connect(str(db)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, args)]


# --- 15 --------------------------------------------------------------------------------------------------------------

def _runs_apart(tmp_path):
    """diamond's SP, BAND, DOSS and PHONON_DOS runs copied into folders no folder rule links (runs/a/..., runs/b/...),
    built into runs/materials.db, the BAND, DOSS and phonon DOS rows given the SP as their recorded parent (as a
    workflow records it)."""
    from mace import examples_suite as ES
    import test_db_record as T
    ES.copy_suite(tmp_path / "suite")
    src = tmp_path / "suite" / "2-dense-3d" / "diamond"
    places = {"SP": "runs/a/first", "BAND": "runs/a/second/bands-here", "DOSS": "runs/b/elsewhere/dos-here",
              "PHONON_DOS": "runs/c/phonons"}
    for kind, dest in places.items():
        shutil.copytree(src / kind, tmp_path / dest)
    T.build(tmp_path, "runs", "runs/materials.db")
    db = tmp_path / "runs" / "materials.db"
    by_file = {Path(r["output_file"]).name: r["calc_id"] for r in rows(db, "SELECT calc_id, output_file FROM calculations")}
    with sqlite3.connect(str(db)) as conn:
        for name in ("diamond_band.out", "diamond_doss.out", "diamond_phonon_dos.out"):
            conn.execute("UPDATE calculations SET prerequisite_calc_id = ?, geometry_source_calc_id = NULL, "
                         "flags_json = '{}' WHERE calc_id = ?", (by_file["diamond_sp.out"], by_file[name]))
    return tmp_path / places["BAND"] / "diamond_band.BAND.DAT", tmp_path / places["DOSS"] / "diamond_doss.DOSS.DAT", \
        tmp_path / places["PHONON_DOS"] / "diamond_phonon_dos.f25"


def test_a_band_and_a_dos_of_one_parent_pair_anywhere(tmp_path):
    from mace.gui import results
    from mace.plotting import bandos_cli
    band, dos, phonon_dos = _runs_apart(tmp_path)
    assert band.is_file() and dos.is_file() and phonon_dos.is_file()
    assert results.partner(band, "band") == dos                       # the GUI's band + DOS figure
    assert results.partner(dos, "dos") == band
    assert bandos_cli.pair_of(band.resolve()) == (band.resolve(), dos)  # mace plotting --band's default pairing
    assert phonon_dos not in results.partners(band, "band")            # electronic bands never with phonons
    assert not results.pair_check(band, dos)["error"]


def test_the_folder_rules_come_first(tmp_path):
    from mace import examples_suite as ES
    from mace.gui import results
    import test_db_record as T
    ES.copy_suite(tmp_path / "suite")
    T.build(tmp_path, "suite/2-dense-3d/diamond", "suite/2-dense-3d/diamond/materials.db")
    band = tmp_path / "suite" / "2-dense-3d" / "diamond" / "BAND" / "diamond_band.BAND.DAT"
    # the sibling DOSS folder (rule 3), as without the database
    assert results.partner(band, "band") == band.parent.parent / "DOSS" / "diamond_doss.DOSS.DAT"


# --- 16 --------------------------------------------------------------------------------------------------------------

def _built(tmp_path, *folders):
    """The example suite copied to tmp_path/s and ``folders`` of it extracted into s/materials.db: (suite, db)."""
    from mace import examples_suite as ES
    import test_db_record as T
    ES.copy_suite(tmp_path / "s")
    for f in folders:
        T.cli(tmp_path, "analyze", "--extract-properties", f"s/{f}", "--db-path", "s/materials.db", "--register")
    return tmp_path / "s", tmp_path / "s" / "materials.db"


def _move(files, to: Path):
    to.mkdir(exist_ok=True)
    for f in files:
        shutil.move(str(f), str(to / f.name))


#: every quantity the transport plot draws (mace/utils/transport_plot.py QUANTITIES: the five files' and the six
#: derived from them)
QUANTITIES = ("SEEBECK", "SIGMA", "SIGMAS", "KAPPA", "TDF", "pf", "kappa_e", "zt", "lorenz", "sigma_tau", "pf_tau")
#: the suite's transport runs, a 3D, a 2D and a 1D one, each with its five .dat files (examples/suite/MANIFEST.json)
TRANSPORT_RUNS = ("2-dense-3d/diamond/TRANSPORT/diamond_transport", "3-slab-2d/hBN/TRANSPORT/hBN_transport",
                  "4-polymer-1d/polyacetylene/TRANSPORT/polyacetylene_transport")


def test_transport_from_the_database_equals_the_files(tmp_path):
    from mace.gui import results
    from mace.utils import transport_plot as TP
    s, db = _built(tmp_path, *(r.rsplit("/", 1)[0] for r in TRANSPORT_RUNS))
    for k, run in enumerate(TRANSPORT_RUNS):
        seebeck = s / f"{run}.SEEBECK.DAT"
        from_file = {q: results.transport_data(seebeck, q, db=str(db)) for q in QUANTITIES}
        assert all("source" not in d for d in from_file.values())
        dats = sorted(f for f in seebeck.parent.iterdir() if f.suffix.lower() == ".dat")
        assert [f.name.split(".")[1] for f in dats] == ["KAPPA", "SEEBECK", "SIGMA", "SIGMAS", "TDF"], run
        _move(dats, tmp_path / f"gone{k}")
        for q in QUANTITIES:
            got = results.transport_data(seebeck, q, db=str(db))
            # the same numbers, notes (the k-mesh one included) and availability; the file's header line is not stored
            assert got == {**from_file[q], "header": None, "source": "database"}, (run, q)
        # without a database ("none", mace plotting --db none) the files are gone: nothing to draw
        with pytest.raises((OSError, TP.TransportError)):
            results.transport_data(seebeck, db="none")
        # the .out and .d3 gone too: the stored numbers still draw; tau (RELAXTIM is in the .out and the .d3) is named
        # as missing, so sigma/tau is refused with the reason
        _move([seebeck.with_name(seebeck.name.split(".")[0] + ext) for ext in (".out", ".d3")], tmp_path / f"gone{k}")
        got = results.transport_data(seebeck, db=str(db))
        assert got["source"] == "database" and got["tau_run_fs"] is None
        for c in ["avg"] + from_file["SEEBECK"]["components"]:
            assert [b[c] for b in got["blocks"]] == [b[c] for b in from_file["SEEBECK"]["blocks"]], (run, c)
        assert got["available"]["sigma_tau"].startswith("needs the run's relaxation time")
        with pytest.raises(TP.TransportError, match="relaxation time"):
            results.transport_data(seebeck, "sigma_tau", db=str(db))


def test_mace_plotting_draws_transport_from_the_database(tmp_path, monkeypatch):
    """`mace plotting --transport` and the GUI (results.transport_data) are one reader: the figure's data and curves."""
    from mace.gui import results
    from mace.plotting.handlers import transport as H
    from mace.utils import transport_plot as TP
    import test_db_record as T
    s, db = _built(tmp_path, "2-dense-3d/diamond/TRANSPORT")
    seebeck = s / f"{TRANSPORT_RUNS[0]}.SEEBECK.DAT"
    _move(sorted(f for f in seebeck.parent.iterdir() if f.suffix.lower() == ".dat"), tmp_path / "gone")
    want = results.transport_data(seebeck, "zt", db=str(db))
    drawn = []
    monkeypatch.setattr(H, "render", lambda data, curves, prefix, config: drawn.append((data, curves)) or [])
    monkeypatch.setattr(results, "ARRAY_DB", str(db))
    H.plot_transport([str(seebeck)], {**H.configure_transport(interactive=False), "quantity": "zt"}, str(tmp_path))
    assert drawn == [(want, TP.traces(want))]
    p = T.cli(tmp_path, "plotting", "--transport", str(seebeck), "--db", str(db), "--format", "svg", "-o",
              str(tmp_path / "figs"))
    assert "from the database (the run's files are not here)" in p.stdout, p.stdout
    figs = [f.name for f in (tmp_path / "figs").iterdir()]
    assert len(figs) == 1 and figs[0].startswith("diamond_transport.SEEBECK_") and figs[0].endswith("K.svg"), figs


#: the suite's FREQ runs at Gamma, a 3D and a 0D one
FREQ_RUNS = ("2-dense-3d/diamond/FREQ/diamond_freq.out", "5-molecule-0d/EC/FREQ/EC_freq.out")


def test_modes_from_the_database_equal_the_output(tmp_path, capsys):
    import numpy as np
    from mace.gui import freq
    from mace.plotting.engines.vibmode_viewer import Crystal23FreqParser
    import test_db_record as T
    s, db = _built(tmp_path, *(r.rsplit("/", 1)[0] for r in FREQ_RUNS))
    for k, run in enumerate(FREQ_RUNS):
        out = s / run
        from_file = freq.read_modes(out, db=str(db))
        assert from_file["source"] == "file" and len(from_file["modes"]) == 3 * len(Crystal23FreqParser(str(out)).atoms)
        capsys.readouterr()
        Crystal23FreqParser(str(out)).list_modes()
        table = capsys.readouterr().out
        _move([out], tmp_path / f"gone{k}")
        got = freq.read_modes(out, db=str(db))
        assert got["source"] == "database"
        assert got["modes"] == from_file["modes"], run
        assert sorted(got["displacements"]) == sorted(from_file["displacements"])
        for m, d in from_file["displacements"].items():
            assert np.array_equal(got["displacements"][m], d), (run, m)
        # the viewer's one mode (angstrom): the same displacement; whether the output printed classical amplitudes
        # is in its text, not in the arrays
        top = from_file["modes"][-1]["mode"]
        assert {**freq.mode_payload(got, top), "classical": None} == {**freq.mode_payload(from_file, top), "classical": None}
        # mace plotting --freq --list-modes: the engine's table of the stored rows
        p = T.cli(tmp_path, "plotting", "--freq", str(out), "--list-modes", "--db", str(db))
        assert "(from the database)" in p.stdout and table.strip() in p.stdout, p.stdout
        with pytest.raises(FileNotFoundError):
            freq.read_modes(out, db="none")


# --- 17 --------------------------------------------------------------------------------------------------------------

#: the columns a run's place and time give: its ids, its dates, the queue's job, its paths (the callback's run folder
#: and the copy the folder build reads), the row's own bookkeeping
DIFFER = {"calc_id", "created_at", "started_at", "completed_at", "submitted_at", "updated_at", "slurm_job_id",
          "slurm_state", "job_script", "input_file", "output_file", "work_dir", "exit_code"}


def test_the_callback_and_the_folder_build_make_one_row(tmp_path_factory):
    test_qe_e2e = pytest.importorskip("test_qe_e2e")
    test_qe_e2e._ase()
    import test_db_record as T
    c, calc_id = test_qe_e2e.chain(tmp_path_factory.mktemp("callback_row"), "vcrelax_3d")
    (cb,) = rows(c.db, "SELECT * FROM calculations WHERE calc_id = ?", (calc_id,))
    root = tmp_path_factory.mktemp("folder_row")
    run = root / "runs" / c.work.name
    shutil.copytree(c.work, run, ignore=shutil.ignore_patterns("materials.db*", "structures.db", ".mace_*"))
    T.build(root, "runs", "runs/materials.db")
    got = [r for r in rows(root / "runs" / "materials.db", "SELECT * FROM calculations")
           if Path(r["output_file"] or "").name == Path(cb["output_file"]).name]
    assert len(got) == 1, got
    fb = got[0]
    assert set(cb) == set(fb)
    diff = {k: (cb[k], fb[k]) for k in cb if k not in DIFFER and cb[k] != fb[k]}
    assert not diff, json.dumps(diff, indent=1, default=str)
