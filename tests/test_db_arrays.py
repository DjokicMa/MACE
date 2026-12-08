"""materials.db's full arrays (mace.database.arrays; gate DBA, option a).

Extraction stores, per run, what the GUI's readers read from its files (band structure, DOS,
fort.25, final geometry, optimization history, transport tables, phonon bands and DOS, normal
modes, IR/Raman spectra, SCF cycles) in property_arrays, losslessly compressed; the GUI's
band_data/dos_data and `mace plotting` draw a run whose files are gone from it.

The expected values are the files themselves: every printed token re-read here with float()
(this file's own tokenizer, _numbers) and the GUI readers' own arrays on the same files, compared
bit for bit (V2). The suite is `mace examples copy` (examples/suite) built with
`mace analyze --extract-properties` through mace_cli.
"""
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from helpers import REPO_ROOT

MACE_CLI = REPO_ROOT / "mace_cli"
TEST_DATA = REPO_ROOT / "test"
# mace/constants.py HARTREE_TO_EV, CODATA 2018 (the readers' Hartree)
H = 27.211386245988


def _env(tmp, site_text=None):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
    site = Path(tmp) / "site.toml"
    if site_text is not None:
        site.write_text(site_text)
    env.update(MACE_SITE_CONFIG=str(site), MACE_FOLDER_SETTINGS="none", NO_COLOR="1", MPLBACKEND="Agg")
    return env


def _cli(args, cwd, env, timeout=1200):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *map(str, args)], cwd=str(cwd), env=env,
                          capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)


def _bits(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64)).view(np.uint64)


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and bool(np.array_equal(_bits(a), _bits(b)))


def _numbers(path):
    """Every data line of a CRYSTAL .DAT as float(token) (comment lines start with # @ &)."""
    rows = []
    for line in Path(path).read_text(errors="replace").splitlines():
        if not line.strip() or line.lstrip()[:1] in "#@&":
            continue
        rows.append([float(t) for t in line.split()])
    return rows


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    base = tmp_path_factory.mktemp("dba")
    env = _env(base)
    r = _cli(["examples", "copy", base / "suite"], REPO_ROOT, env)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    root = base / "suite"
    r = _cli(["analyze", "--extract-properties", root, "--db-path", root / "materials.db"], base, env)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    return root, root / "materials.db"


def _calc(db, out):
    from mace.utils import db_build
    with sqlite3.connect(db) as conn:
        return db_build.calc_for_output(conn, Path(out), Path(db).parent)


def _stored(db, out, name, printed=False):
    from mace.database import arrays
    with sqlite3.connect(db) as conn:
        cid = _calc(db, out)
        row = conn.execute("SELECT data FROM property_arrays WHERE calc_id = ? AND property_name = ?",
                           (cid, name)).fetchone()
    assert row is not None, f"no {name} row for {Path(out).name}"
    return arrays.decode(row[0], printed=printed), arrays.header(row[0])


def _rows(db, out):
    with sqlite3.connect(db) as conn:
        return {r[0]: r[1:] for r in conn.execute(
            "SELECT property_name, bound, precision, codec, dtype, shape, sha256 FROM property_arrays "
            "WHERE calc_id = ?", (_calc(db, out),))}


# ------------------------------------------------------------------ (1) the codec
TOKENS = ["0.000000", "-0.000000", "1.234500", "-12.5", "0.12345E+02", "-0.10000E-04", "3", "-7.25D+01", "299.792458",
          "0.99999999999999E+00", "-0.1401298E-12", "123456789.123"]


def test_codec_round_trips_printed_tokens_bit_for_bit():
    from mace.database import arrays
    vals = np.array([float(t.replace("D", "E")) for t in TOKENS])
    for a in (vals, vals.reshape(3, 4), np.tile(vals, (5, 1))):
        blob, precision = arrays.encode(a)
        assert precision == "qdec"
        assert _same(arrays.decode(blob), a)
        assert np.signbit(arrays.decode(blob).ravel()[1])          # "-0.000000" keeps its sign
    h = arrays.header(blob)
    assert h["c"] == "lzma-6" and h["f"] == "delta" and h["p"] == "qdec" and h["shape"] == [5, 12]
    assert bytes(blob[:4]) == b"MDA1"


def test_codec_falls_back_to_float64_and_keeps_ints_specials_and_attributes():
    from mace.database import arrays
    # a 1e-80 step: no decimal with at most 22 places holds it next to 1.0, so the array is float64
    a = np.array([1.0, 1.0 + 0.0, 1e-80, 2.5])
    blob, precision = arrays.encode(a)
    assert precision == "float64" and _same(arrays.decode(blob), a)
    # values computed, not printed (0.1 * 3): qdec where a decimal gives them back, else float64
    b = np.array([0.1 * 3, 1 / 3.0])
    blob, precision = arrays.encode(b)
    assert _same(arrays.decode(blob), b)
    ints = np.array([[6, 6], [8, 1]])
    blob, precision = arrays.encode(ints, attrs={"labels": ["Γ", "X"]})
    back = arrays.decode(blob)
    assert back.dtype == np.int64 and (back == ints).all() and arrays.header(blob)["attrs"] == {"labels": ["Γ", "X"]}
    sp = np.array([1.5, np.nan, -np.inf, 2.25])
    assert _same(arrays.decode(arrays.encode(sp)[0]), sp)
    assert arrays.sha256_of(a) == arrays.sha256_of(arrays.decode(arrays.encode(a)[0]))


def test_codec_recovers_the_printed_values_under_the_readers_conversion():
    from mace.database import arrays
    printed = np.array([[-0.81234, 0.10000, 0.0], [-0.81201, 0.10021, -0.0]])
    shift, vac = 0.0123, 4.5
    v = ((printed * H) + shift) + vac                              # read_band_data's order
    blob, precision = arrays.encode(v, (("mul", H), ("add", shift), ("add", vac)))
    assert precision == "qdec" and arrays.header(blob)["ops"]
    assert _same(arrays.decode(blob), v)
    assert np.array_equal(arrays.decode(blob, printed=True), printed)


# ------------------------------------------------------------------ (2) per class on the suite
def test_band_and_dos_rows_equal_the_files_and_the_gui_readers(suite):
    from mace.database import arrays
    from mace.gui import results
    root, db = suite
    out = root / "2-dense-3d/diamond/BAND/diamond_band.out"
    dat = out.with_name("diamond_band.BAND.DAT")
    rows = _rows(db, out)
    names = {e.name for e in arrays.collect(out)}
    assert set(rows) == names == {"band_k", "band_energies", "band_ticks"}
    assert all(r[0] == "band" and r[2] == arrays.CODEC for r in rows.values())
    raw = results.band_raw(dat)
    k, e = _stored(db, out, "band_k")[0], _stored(db, out, "band_energies")[0]
    assert k.shape[1] == e.shape[1] == 2                          # a spin-polarized run: alpha and beta
    for got, key in ((k[:, 0], "E"), (k[:, 1], "Eb"), (e[:, 0], "B"), (e[:, 1], "Bb"),
                     (_stored(db, out, "band_ticks")[0], "ticks")):
        assert _same(got, raw[key]), key
    # the printed tokens (NKPT k points per spin block, k then NBND energies): what qdec keeps
    nums = np.array(_numbers(dat))
    nk = len(raw["E"])
    printed = _stored(db, out, "band_energies", printed=True)[0]
    assert np.array_equal(printed[:, 0], nums[:nk, 1:]) and np.array_equal(printed[:, 1], nums[nk:2 * nk, 1:])
    assert np.array_equal(k[:, 0], nums[:nk, 0])
    assert rows["band_energies"][1] == "qdec"

    out = root / "2-dense-3d/diamond/DOSS/diamond_doss.out"
    dat = out.with_name("diamond_doss.DOSS.DAT")
    raw = results.dos_raw(dat)
    energy, _ = _stored(db, out, "dos_energy")
    values, head = _stored(db, out, "dos_values")
    assert _same(energy, raw["cols"][0]) and _same(values, np.asarray(raw["cols"][1:], float).T)
    nums = np.array(_numbers(dat))
    assert np.array_equal(_stored(db, out, "dos_energy", printed=True)[0], nums[:, 0])
    assert np.array_equal(_stored(db, out, "dos_values", printed=True)[0], nums[:, 1:])
    assert head["attrs"]["labels"] == raw["labels"] and head["attrs"]["file"] == dat.name


def test_geometry_and_optimization_history(suite):
    pytest.importorskip("ase")                         # the GUI's structure reader (no geometry rows without it)
    from mace.gui import structures
    from mace.utils import out_convergence as oc
    root, db = suite
    out = root / "2-dense-3d/diamond/OPT/diamond_opt.out"
    s = structures.read_out_frames(out)["frames"][-1]["structure"]
    assert _same(_stored(db, out, "geometry_cell")[0], s["cell"])
    assert _same(_stored(db, out, "geometry_cart")[0], s["cart"])
    assert list(_stored(db, out, "geometry_numbers")[0]) == list(s["numbers"])
    hist, head = _stored(db, out, "opt_history")
    pts = oc.parse(out)["points"]
    cols = head["attrs"]["columns"]
    assert hist.shape == (len(pts), len(cols))
    for row, p in zip(hist, pts):
        for c, v in zip(cols, row):
            want = (p.get("cell") or {}).get(c) if c in ("a", "b", "c", "alpha", "beta", "gamma", "volume") else p.get(c)
            assert (np.isnan(v) if want is None else _same(v, want)), (c, v, want)
    # the OPT END line of diamond_opt.out: "OPT END - CONVERGED * E(AU): -7.621718773781E+01 POINTS 4"
    assert len(pts) == 4 and head["attrs"]["end"] == "all_criteria"


def test_every_suite_run_stores_what_its_readers_read(suite):
    """One row per array collect() finds, each decoding to the reader's values bit for bit."""
    from mace.database import arrays
    root, db = suite
    total = 0
    for out in sorted(root.glob("*/*/*/*.out")):
        entries = arrays.collect(out, say=lambda *_: None)
        rows = _rows(db, out)
        assert set(rows) == {e.name for e in entries}, out.name
        for e in entries:
            got, _ = _stored(db, out, e.name)
            assert (_same(got, e.values) if np.asarray(e.values).dtype.kind == "f"
                    else np.array_equal(got, e.values)), (out.name, e.name)
            total += 1
    assert total > 100          # the suite holds every class (the geometry rows need ASE)


# ------------------------------------------------------------------ (3) a corpus spot check
def _corpus_runs(folder, tail):
    if not TEST_DATA.is_dir():
        pytest.skip("test/ data corpus not present (gitignored)")
    outs = [p for p in sorted((TEST_DATA / folder).glob("*.out"))
            if tail is None or p.with_name(p.stem + tail).is_file()]
    if not outs:
        pytest.skip(f"no test/{folder} output with its {tail}")
    return outs[:3]


@pytest.mark.parametrize("folder,tail", [("BAND", ".BAND.DAT"), ("DOSS", ".DOSS.DAT"), ("OPT", None)])
def test_corpus_spot_check(tmp_path, monkeypatch, folder, tail):
    from mace.database import arrays
    from mace.utils.property_extractor import CrystalPropertyExtractor
    monkeypatch.setenv("MACE_SITE_CONFIG", str(tmp_path / "site.toml"))
    for out in _corpus_runs(folder, tail):
        run = tmp_path / out.stem
        run.mkdir()
        for f in out.parent.glob(out.stem + ".*"):          # a symlink farm: the corpus is never written
            (run / f.name).symlink_to(f)
        x = CrystalPropertyExtractor(db_path=str(tmp_path / f"{out.stem}.db"))
        props = x.extract_all_properties(run / out.name)
        x.save_properties_to_database(props)
        mid = props["_metadata"]["material_id"]
        entries = arrays.collect(run / out.name, say=lambda *_: None)
        assert entries or folder == "OPT"
        with sqlite3.connect(tmp_path / f"{out.stem}.db") as conn:
            for e in entries:
                got = arrays.load(conn, None, e.name, mid)
                assert got is not None and (_same(got.values, e.values) if got.values.dtype.kind == "f"
                                            else np.array_equal(got.values, e.values)), (out.name, e.name)
        if folder == "BAND":                                  # the printed energies, re-read here
            nums = _numbers(run / (out.stem + tail))
            band = next(e for e in entries if e.name == "band_energies")
            k = len(band.values)
            with sqlite3.connect(tmp_path / f"{out.stem}.db") as conn:
                blob = conn.execute("SELECT data FROM property_arrays WHERE property_name = 'band_energies'").fetchone()[0]
            if all(len(r) == len(nums[0]) for r in nums[:k]):  # unwrapped rows (NBND below 1000)
                assert np.array_equal(arrays.decode(blob, printed=True)[:, 0], np.array(nums[:k])[:, 1:])


# ------------------------------------------------------------------ (4) the switches
def _small(root, tmp):
    run = tmp / "dia"
    for sub in ("BAND", "DOSS"):
        shutil.copytree(root / "2-dense-3d/diamond" / sub, run / sub)
    return run


def _bounds(db):
    with sqlite3.connect(db) as conn:
        return {r[0] for r in conn.execute("SELECT DISTINCT bound FROM property_arrays")}


def test_site_key_and_flag_choose_the_classes(suite, tmp_path):
    root, db = suite
    import importlib.util
    # the final structure's rows: CRYSTAL's structure reader needs ASE; the QE and LAMMPS runs' own readers do not
    # (mace/codes/qe/extract.py, mace/codes/lammps/extract.py: facts.final_structure)
    with sqlite3.connect(db) as conn:
        geo = {r[0] for r in conn.execute("SELECT DISTINCT ifnull(c.code, 'crystal') FROM property_arrays p JOIN "
                                          "calculations c ON c.calc_id = p.calc_id WHERE p.bound = 'geometry'")}
    assert geo == ({"crystal"} if importlib.util.find_spec("ase") else set()) | {"qe", "lammps"}, geo
    geometry = {"geometry"}
    assert _bounds(db) == {"band", "dos", "opt_history", "transport", "phonon", "modes", "spectra", "scf",
                           "cube", "trajectory", "coop", "map", "xfac"} | geometry   # cube: the suite's CHARGE+POTENTIAL runs;
    # map: their 2D potential maps (POTM); xfac: the XFAC runs
    # trajectory: the suite's LAMMPS runs (their dumps) and Quantum ESPRESSO relaxations
    run = _small(root, tmp_path)
    env = _env(tmp_path, '[database]\narrays = ["band"]\n')
    r = _cli(["analyze", "--extract-properties", run, "--db-path", run / "m.db"], tmp_path, env)
    assert r.returncode == 0, r.stderr[-2000:]
    assert _bounds(run / "m.db") == {"band"}
    r = _cli(["analyze", "--extract-properties", run, "--db-path", run / "n.db", "--arrays", "none"], tmp_path, env)
    assert r.returncode == 0 and _bounds(run / "n.db") == set()
    r = _cli(["analyze", "--extract-properties", run, "--db-path", run / "o.db", "--arrays", "dos,band"], tmp_path, env)
    assert r.returncode == 0 and _bounds(run / "o.db") == {"band", "dos"}
    r = _cli(["analyze", "--extract-properties", run, "--db-path", run / "p.db", "--arrays", "cubes"], tmp_path, env)
    assert r.returncode == 2 and "unknown array class cubes" in r.stderr


def test_site_value_check_matches_the_classes(tmp_path, monkeypatch):
    from mace.database import arrays
    from mace.submission import site
    cfg = tmp_path / "site.toml"
    monkeypatch.setenv("MACE_SITE_CONFIG", str(cfg))
    cfg.write_text('[database]\narrays = ["nope"]\n')
    with pytest.raises(site.SiteConfigError) as e:
        site.load()
    assert "list of " + ", ".join(arrays.CLASSES) in str(e.value)        # the same ten names, in order
    for text, want in (('"all"', arrays.CLASSES), ('[]', ()), ('"none"', ()), ('"spectra,band"', ("band", "spectra")),
                       (json.dumps(list(arrays.CLASSES)), arrays.CLASSES)):
        cfg.write_text(f"[database]\narrays = {text}\n")
        assert site.load().db_arrays == want
        assert arrays.enabled_classes() == want
    cfg.write_text("")
    assert site.load().db_arrays is None and arrays.enabled_classes() == arrays.CLASSES


def test_mace_site_set_writes_the_key(tmp_path):
    env = _env(tmp_path)
    r = _cli(["site", "set", "database.arrays", "band,dos"], tmp_path, env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "arrays" in (tmp_path / "site.toml").read_text()
    r = subprocess.run([sys.executable, "-c", "from mace.submission import site; print(site.load().db_arrays)"],
                       cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=120)
    assert r.stdout.strip() == "('band', 'dos')", r.stderr


# ------------------------------------------------------------------ (5) the completion callback
def test_the_callback_stores_the_same_rows(suite, tmp_path, monkeypatch):
    root, db = suite
    monkeypatch.setenv("MACE_SITE_CONFIG", str(tmp_path / "site.toml"))
    run = tmp_path / "BAND"
    shutil.copytree(root / "2-dense-3d/diamond/BAND", run)
    out = run / "diamond_band.out"
    cdb = tmp_path / "cb.db"
    r = _cli(["analyze", "--extract-properties", "--output-file", out, "--db-path", cdb, "--register",
              "--arrays", "none"], tmp_path, _env(tmp_path))
    assert r.returncode == 0 and _bounds(cdb) == set()
    with sqlite3.connect(cdb) as conn:
        cid, mid = conn.execute("SELECT calc_id, material_id FROM calculations").fetchone()
    from mace.queue.manager import EnhancedCrystalQueueManager
    qm = EnhancedCrystalQueueManager.__new__(EnhancedCrystalQueueManager)
    qm.db_path = str(cdb)
    qm.extract_and_store_properties({"calc_id": cid, "material_id": mid, "output_file": str(out)})
    with sqlite3.connect(cdb) as conn:
        got = {r[0]: r[1:] for r in conn.execute("SELECT property_name, bound, precision, sha256 FROM property_arrays")}
    want = {k: (v[0], v[1], v[5]) for k, v in _rows(db, root / "2-dense-3d/diamond/BAND/diamond_band.out").items()}
    assert got == want


# ------------------------------------------------------------------ (6) GUI (API) and CLI without the files
def _payload(fn, path, **kw):
    return json.loads(json.dumps(fn(path, **kw)))


def test_gui_payloads_and_mace_plotting_from_the_database(suite, tmp_path):
    from mace.gui import results
    root, db = suite
    band = root / "2-dense-3d/diamond/BAND/diamond_band.BAND.DAT"
    dos = root / "2-dense-3d/diamond/DOSS/diamond_doss.DOSS.DAT"
    phon = root / "2-dense-3d/diamond/PHONON_BAND/diamond_phonon_band.f25"
    want = {"band": _payload(results.band_data, band), "bandw": _payload(results.band_data, band, window=(-4.0, 4.0)),
            "dos": _payload(results.dos_data, dos), "phon": _payload(results.band_data, phon)}
    env = _env(tmp_path)
    plotly = __import__("importlib").util.find_spec("plotly") is not None
    if plotly:
        r = _cli(["plotting", "--band", band, "--format", "html", "-o", tmp_path / "file"], tmp_path, env)
        assert r.returncode == 0, r.stdout[-2000:]
    gone = [band, dos, phon]
    for p in gone:
        p.rename(p.with_name(p.name + ".gone"))
    try:
        got = {"band": _payload(results.band_data, band), "bandw": _payload(results.band_data, band, window=(-4.0, 4.0)),
               "dos": _payload(results.dos_data, dos), "phon": _payload(results.band_data, phon)}
        for k in want:
            assert got[k].pop("source") == "database", k
            if k == "phon":
                want[k].pop("source")                       # "f25" when read from the file
            assert got[k] == want[k], k
        assert results.band_data(band, db=db)["source"] == "database"
        from mace.database import arrays
        assert arrays.stored_partner(band, "band") == dos and arrays.stored_partner(dos, "dos") == band
        other = arrays.stored_partner(phon, "band")              # never an electronic DOS for a phonon run
        assert other is None or "PHONON" in str(other)
        with pytest.raises(FileNotFoundError):
            results.band_data(band, db="none")
        if plotly:
            r = _cli(["plotting", "--band", band, "--format", "html", "-o", tmp_path / "db"], tmp_path, env)
            assert r.returncode == 0, r.stdout[-2000:]
            uuid = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
            a, b = (sorted((tmp_path / d).glob("*.html")) for d in ("file", "db"))
            assert [p.name for p in a] == [p.name for p in b] and a
            for x, y in zip(a, b):
                assert uuid.sub("U", x.read_text()) == uuid.sub("U", y.read_text())
            r = _cli(["plotting", "--band", band, "--format", "html", "-o", tmp_path / "off", "--db", "none"],
                     tmp_path, env)
            assert r.returncode != 0 and "no such file" in r.stderr
    finally:
        for p in gone:
            p.with_name(p.name + ".gone").rename(p)


# ------------------------------------------------------------------ (7) class E
def test_class_e_rows_equal_their_readers(suite):
    from mace.gui import results
    from mace.plotting.engines.vibmode_viewer import Crystal23FreqParser
    from mace.plotting.handlers.spectra_api import read_spectrum
    from mace.utils import out_convergence as oc
    from mace.utils import transport_plot as TP
    root, db = suite
    tr = root / "2-dense-3d/diamond/TRANSPORT/diamond_transport.out"
    for q in ("SEEBECK", "SIGMA", "SIGMAS", "KAPPA"):
        d = TP.read_tensor(tr.with_name(f"diamond_transport.{q}.DAT"))
        rows = [[b["T"], mu, n] + [b["diag"][a][i] for a in d["axes"]]
                for b in d["blocks"] for i, (mu, n) in enumerate(zip(b["mu"], b["n"]))]
        got, head = _stored(db, tr, f"transport_{q.lower()}")
        assert _same(got, rows) and head["attrs"]["unit"] == d["unit"], q
    tdf = TP.read_tdf(tr.with_name("diamond_transport.TDF.DAT"))
    got, _ = _stored(db, tr, "transport_tdf")
    assert _same(got[:, 0], tdf["energy"])

    ph = root / "2-dense-3d/diamond/PHONON_BAND/diamond_phonon_band.out"
    raw = results.f25_raw(ph.with_name("diamond_phonon_band.f25"), "band")
    assert _same(_stored(db, ph, "phonon_band_energies")[0][:, 0], raw["B"])
    pd = root / "2-dense-3d/diamond/PHONON_DOS/diamond_phonon_dos.out"
    raw = results.f25_raw(pd.with_name("diamond_phonon_dos.f25"), "dos")
    assert _same(_stored(db, pd, "phonon_dos_values")[0], np.asarray(raw["cols"][1:], float).T)

    fr = root / "2-dense-3d/diamond/FREQ/diamond_freq.out"
    p = Crystal23FreqParser(str(fr))
    table, head = _stored(db, fr, "modes_table")
    assert _same(table[:, 1], [m["freq"] for m in p.modes]) and head["attrs"]["irreps"] == [m["irrep"] for m in p.modes]
    disp, head = _stored(db, fr, "modes_displacements")
    assert _same(disp, [p.displacements[k] for k in head["attrs"]["modes"]])
    for kind in ("IRSPEC", "RAMSPEC"):
        f = fr.with_name(f"diamond_freq_{kind}.DAT")
        got, _ = _stored(db, fr, "spectra_ir" if kind == "IRSPEC" else "spectra_raman")
        assert _same(got, read_spectrum(str(f))) and np.array_equal(got, np.array(_numbers(f)))

    opt = root / "2-dense-3d/diamond/OPT/diamond_opt.out"
    blocks = [b for b in oc.parse(opt)["scf"]["detail"] if b.get("cycles")]
    got, _ = _stored(db, opt, "scf_history")
    want = [c.get("detot") for b in blocks for c in b["cycles"]]
    assert len(got) == len(want) and all(_same(g, w) for g, w in zip(got[:, 4], want) if w is not None)


def test_mace_plotting_draws_a_spectrum_whose_file_is_gone(suite, tmp_path):
    from mace.database import arrays
    from mace.plotting.handlers.spectra_api import read_spectrum
    root, db = suite
    f = root / "2-dense-3d/diamond/FREQ/diamond_freq_IRSPEC.DAT"
    want = read_spectrum(str(f))
    env = _env(tmp_path)
    f.rename(f.with_name(f.name + ".gone"))
    try:
        assert _same(arrays.stored_spectrum(f), want) and arrays.stored_spectrum(f, "none") is None
        r = _cli(["plotting", "--ir", f, "--format", "svg", "-o", tmp_path / "ir"], tmp_path, env)
        assert r.returncode == 0 and list((tmp_path / "ir").glob("*.svg")), r.stdout[-2000:]
    finally:
        f.with_name(f.name + ".gone").rename(f)


# ------------------------------------------------------------------ (8) the readers of 1.1.6 and 1.1.7
def test_property_readers_do_not_see_the_arrays(suite, tmp_path):
    from mace.database import MaterialDatabase
    from mace.gui import db as gui_db
    root, db = suite
    bare = tmp_path / "bare.db"
    shutil.copy(db, bare)
    with sqlite3.connect(bare) as conn:
        assert conn.execute("SELECT count(*) FROM property_arrays").fetchone()[0] > 0
        conn.execute("DELETE FROM property_arrays")
    with sqlite3.connect(db) as conn:
        mids = [r[0] for r in conn.execute("SELECT material_id FROM materials ORDER BY material_id")]
    assert mids
    for mid in mids:
        a = MaterialDatabase(str(db)).get_material_properties(mid)
        b = MaterialDatabase(str(bare)).get_material_properties(mid)
        assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)
        assert json.dumps(gui_db.material(db, mid), sort_keys=True, default=str) == \
            json.dumps(gui_db.material(bare, mid), sort_keys=True, default=str).replace(str(bare), str(db))


# ------------------------------------------------------------------ (9) FABLE-CODE-2 #3: the DOSS gate
def test_an_output_that_mentions_doss_keeps_its_type(suite, tmp_path):
    from mace.utils.property_extractor import CrystalPropertyExtractor
    root, _ = suite
    for sub in ("BAND", "DOSS"):
        shutil.copytree(root / "2-dense-3d/diamond" / sub, tmp_path / sub)
    band = tmp_path / "BAND/diamond_band.out"
    text = band.read_text()
    # diamond_band.out prints "N. OF SCF CYCLES 6 FERMI ENERGY -0.100E+01" (its line 105): a Fermi row
    assert "FERMI ENERGY" in text and "doss" not in text.lower()
    band.write_text(text + " COMMENT see the doss run of this material\n")
    x = CrystalPropertyExtractor(db_path=None, enable_tracking=False)
    assert x.extract_all_properties(band).get("calculation_type") == "BAND"
    assert x.extract_all_properties(tmp_path / "DOSS/diamond_doss.out").get("calculation_type") == "DOSS"


# ------------------------------------------------------------------ (10) QHA at 298.15 K
def test_qha_values_at_298_15_k(suite):
    from mace.properties import inventory
    from mace.utils.property_extractor import CrystalPropertyExtractor
    root, _ = suite
    out = root / "2-dense-3d/diamond/QHA/diamond_qha.out"
    props = CrystalPropertyExtractor(db_path=None, enable_tracking=False).extract_all_properties(out)
    # diamond_qha.out, THERMAL PROPERTIES FROM HELMHOLTZ FREE ENERGY (its line 8522 on):
    #    T (K)    V (Ang^3)    Bt (GPa)     ALPHA (1/K)
    #   294.08      11.2263      458.899     0.50281E-07
    #   300.00      11.2263      458.895    -0.89198E-21
    # by hand: w = (298.15 - 294.08) / (300.00 - 294.08) = 4.07 / 5.92 = 0.6875;
    # V = 11.2263; Bt = 458.899 - 0.004 * 0.6875 = 458.89625; ALPHA = 0.50281E-07 * 0.3125 - 0.89198E-21 * 0.6875
    w = (298.15 - 294.08) / (300.00 - 294.08)
    assert w == pytest.approx(0.6875, abs=1e-12)
    assert props["qha_volume_298k_ang3"] == pytest.approx(11.2263, abs=1e-12)
    assert props["qha_bulk_modulus_298k_gpa"] == pytest.approx(458.89625, abs=1e-9)
    # the expansion from the Grüneisen table (UXR2-aa row 13, S-11): its rows 294.08 K 0.39257E-06, 300.00 K 0.43112E-06
    assert props["qha_thermal_expansion_298k_per_k"] == pytest.approx(0.39257e-6 * 0.3125 + 0.43112e-6 * 0.6875,
                                                                      rel=1e-9)
    # the 300 K keys hold the printed 300.00 K row, as before
    assert props["qha_volume_300k_ang3"] == 11.2263 and props["qha_bulk_modulus_300k_gpa"] == 458.895
    assert props["qha_thermal_expansion_300k_per_k"] == 0.43112e-06
    names = {r["name"]: r for r in inventory.stored()}
    for k in ("qha_volume_298k_ang3", "qha_bulk_modulus_298k_gpa", "qha_thermal_expansion_298k_per_k"):
        assert list(names[k]["calc_types"]) == ["QHA"], k


def test_a_grid_that_does_not_bracket_298_15_k_gives_none(suite):
    from mace.utils.property_extractor import CrystalPropertyExtractor
    root, _ = suite
    text = (root / "2-dense-3d/diamond/QHA/diamond_qha.out").read_text()
    # the same table cut at 294.08 K: 10-294.08 K does not reach 298.15 K
    cut = re.sub(r"(?m)^\s+300\.00\s+.*\n", "", text)
    x = CrystalPropertyExtractor(db_path=None, enable_tracking=False)
    props = x._extract_mechanical_properties(cut)
    assert not any(k.endswith("_298k_ang3") or "_298k_" in k for k in props if not k.startswith("_"))
    assert "do not bracket 298.15 K" in props["_qha_298k_note"]


# ------------------------------------------------------------------ (11) array names are not property keys
def test_array_names_are_not_property_keys():
    from mace.database import arrays
    from mace.properties import inventory
    from mace.utils import property_keys
    assert not set(arrays.NAMES) & set(property_keys.KEYS)
    assert not set(arrays.NAMES) & {r["name"] for r in inventory.stored()}
    assert {c for c, _ in arrays.NAMES.values()} == set(arrays.CLASSES)


# ------------------------------------------------------------------ (12) what the site settings load
def test_site_does_not_load_the_codec():
    # the [database] value check compares names only: neither the codec module nor numpy is imported
    code = ("import sys, mace.submission.site; "
            "print(sorted(m for m in ('mace.database.arrays', 'numpy') if m in sys.modules))")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "[]", r.stdout + r.stderr
