"""CRYSTAL17 outputs read as CRYSTAL23's (decision 50: CRYSTAL17 support is per feature, from checks).

tests/data/crystal17/ holds CRYSTAL17 1.0.2 outputs of the example suite's decks, run unchanged (its
README.md: module, build, banner, nodes, dates, each deck's suite path and sha256). Every reader MACE runs
on a CRYSTAL output reads each of them and its CRYSTAL23 twin, the suite's output of the same deck in
examples/suite/, both staged as the suite stages them (one run per folder, .xz unpacked):

    extract        CrystalPropertyExtractor(enable_tracking=False).extract_all_properties (golden item 6)
    final_energy   mace.properties.headline.final_energy of that dict
    backend        CrystalBackend: classify, calc_kind_of_output, facts, final_structure,
                   dimensionality_of (dimensionality.of_output), fermi; intent_from_input or
                   calc_kind_of_input on the deck beside the output
    detect         golden item 7: the calc_detection predicates, categorize_output_file, crystal_errors,
                   CrystalErrorDetector.analyze_output_file and out_convergence.parse
    structures     golden item 13's readers (CIF converter, recovery, d3_bz, ion_fragments; the GUI's
                   read_out_frames needs ase)
    band, dos      golden item 17's readers of a BAND.DAT/DOSS.DAT/fort.25 (ipBANDS/ipDOS,
                   DatFileProcessor, AdvancedElectronicAnalyzer, mace.transport.mass, mace.plotting.f25,
                   mace.gui.results band_data/dos_data), phonon fort.25 files included
    transport      mace.gui.results.transport_data of each BOLTZTRA .DAT and transport_zt
    spectra        mace.gui.spectra.read of IRSPEC.DAT/RAMSPEC.DAT

Numbers compare equal within the print precision (relative 1e-6, absolute 1e-9); everything else exactly,
after the staged folder is taken out of path strings. Each difference is recorded in
tests/data/crystal17/VERDICTS.json with its reason, on the output's row (a value CRYSTAL17 does not print,
the numerical difference of the two versions) or for every row (the banner, timings, rank counts): a
difference the table does not record fails, and so does a recorded one that is gone. The decks CRYSTAL17
refuses (their 3c basis) are read as failed runs, with the class and recovery the CRYSTAL line gets.

The seven CRYSTAL17 outputs of the gitignored test/ corpus (diamond OPT, carbon allotrope TRANSPORT) are
read when the corpus is present; without it they skip, and the tests/data/crystal17/ cases carry the
coverage.
"""
import contextlib
import io
import json
import lzma
import math
import os
import re
import shutil
import sys
from pathlib import Path, PurePath

import pytest

from helpers import REPO_ROOT, require_corpus

DATA = REPO_ROOT / "tests" / "data" / "crystal17"
SUITE = REPO_ROOT / "examples" / "suite"
VERDICTS_PATH = DATA / "VERDICTS.json"
REL_TOL, ABS_TOL = 1e-6, 1e-9
SKIP_STAGE = (".f9", ".f98")


def _verdicts():
    return json.loads(VERDICTS_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- staging

def stage(folder: Path, dst: Path) -> Path:
    """The run folder's files in ``dst``, .xz unpacked (as the suite and golden item 6 stage them)."""
    dst.mkdir(parents=True)
    for f in sorted(folder.iterdir()):
        if not f.is_file() or f.suffix in SKIP_STAGE:
            continue
        if f.name.endswith(".xz"):
            (dst / f.name[:-3]).write_bytes(lzma.decompress(f.read_bytes()))
        else:
            shutil.copyfile(f, dst / f.name)
    return dst


# ---------------------------------------------------------------- plain values

def plain(value, root=None):
    """``value`` as plain JSON: numpy arrays and scalars as lists and numbers, paths and dataclasses
    as text and dicts, ``root`` (the staged folder) taken out of every string."""
    import dataclasses
    if value is None or isinstance(value, bool):
        return value
    if type(value).__module__.split(".")[0] == "numpy" and hasattr(value, "tolist"):
        return plain(value.tolist(), root)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, (str, PurePath)):
        text = str(value)
        if root is not None:
            text = text.replace(str(root) + os.sep, "").replace(str(root), ".")
        return text
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: plain(getattr(value, f.name), root) for f in dataclasses.fields(value)}
    if hasattr(value, "value") and type(value).__module__.startswith("mace") and hasattr(type(value), "__members__"):
        return plain(value.value, root)
    if isinstance(value, dict):
        return {str(k): plain(v, root) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v, root) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((plain(v, root) for v in value), key=lambda v: json.dumps(v, sort_keys=True))
    return plain(repr(value), root)


def guarded(fn, *args, **kwargs):
    """``fn``'s result, or ``{"error": "<Type>: <message>"}``: a reader that raises is a reading too."""
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - every failure of a reader is compared
        return {"error": "%s: %s" % (type(exc).__name__, exc)}


# ---------------------------------------------------------------- the readers

def _extract(out):
    from mace.codes.crystal.properties.extractor import CrystalPropertyExtractor
    data = CrystalPropertyExtractor(enable_tracking=False).extract_all_properties(out)
    meta = data.get("_metadata")
    if isinstance(meta, dict):
        meta.pop("extracted_at", None)
    return data


def _backend(out, text):
    from mace.codes.crystal.backend import CrystalBackend
    b = CrystalBackend()
    got = {"classify": guarded(b.classify, out),
           "calc_kind_of_output": guarded(b.calc_kind_of_output, out, text),
           "dimensionality_of": guarded(b.dimensionality_of, out),
           "fermi": guarded(b.fermi, out)}
    facts = guarded(b.facts, out)
    got["facts"] = facts if isinstance(facts, dict) else {
        k: getattr(facts, k) for k in ("outcome", "calc_kind", "error_class", "energy_ev", "scf_cycles")}
    st = guarded(b.final_structure, out)
    got["final_structure"] = st if st is None or isinstance(st, dict) else {
        k: getattr(st, k, None) for k in ("numbers", "positions", "lattice", "pbc", "charge")}
    from mace.codes.crystal import dimensionality
    got["of_output"] = guarded(dimensionality.of_output, out)
    for deck in (out.with_suffix(".d12"), out.with_suffix(".d3")):
        if deck.is_file():
            dtext = deck.read_text(errors="replace")
            got["calc_kind_of_input"] = guarded(b.calc_kind_of_input, deck, dtext)
            if deck.suffix == ".d12":
                intent = guarded(b.intent_from_input, deck)
                got["intent_from_input"] = intent if isinstance(intent, dict) else {
                    "method": None if intent.method is None else str(intent.method),
                    "spin_mode": intent.spin_mode,
                    "kmesh": None if intent.kmesh is None else {"grid": intent.kmesh.grid, "gilat": intent.kmesh.gilat}}
    return got


def _detect(out, text, work):
    from corpus_golden import item_07

    class Ctx:
        workdir = work
    work.mkdir(exist_ok=True)
    from mace.utils import out_convergence
    return {"detect": guarded(item_07._detect, out, text),
            "errors": guarded(item_07._errors, Ctx, out, text),
            "convergence": guarded(out_convergence.parse, out)}


def _structures(out, with_ase):
    from corpus_golden import item_13
    got = {name: guarded(fn, out) for name, fn in (("cif", item_13.read_cif), ("recovery", item_13.read_recovery),
                                                   ("bz", item_13.read_bz), ("ions", item_13.read_ions))}
    if with_ase:
        got["gui"] = guarded(item_13.read_gui, out)
    return got


def _band_dat(path):
    from mace.gui import results
    from mace.transport import mass
    from mace.utils.advanced_electronic_analyzer import AdvancedElectronicAnalyzer
    from mace.utils.dat_file_processor import DatFileProcessor
    from mace.utils.dat_text import read_text
    ipb, _ = results._plotters()
    names = ("E", "BANDS", "Ebeta", "BANDSbeta", "x_labels", "maxV", "kpoint_indices", "n_panels")
    proc = DatFileProcessor()
    an = AdvancedElectronicAnalyzer()
    return {"ipbands": guarded(lambda: dict(zip(names, ipb.read_band_data(str(path))))),
            "datproc_parse": guarded(lambda: proc._parse_band_dat_content(read_text(path))),
            "datproc_process": guarded(proc.process_band_dat_file, Path(path)),
            "aea": guarded(lambda: dict(zip(("Ev_max", "Ec_min", "k_points", "energies"), an.read_band_data(Path(path))))),
            "mass": guarded(mass.read_band, path),
            "results": guarded(results.band_data, path)}


def _dos_dat(path):
    from mace.gui import results
    from mace.transport import mass
    from mace.utils.advanced_electronic_analyzer import AdvancedElectronicAnalyzer
    from mace.utils.dat_file_processor import DatFileProcessor
    from mace.utils.dat_text import read_text
    _, ipd = results._plotters()
    proc = DatFileProcessor()

    def ipdos():
        nproj, _ = ipd.read_doss_header(str(path))
        return {"header": ipd.read_doss_header(str(path)), "points": ipd.read_doss_points(str(path)),
                "columns": ipd.read_doss_columns(str(path), (nproj if nproj is not None else 1) + 1)}
    return {"ipdos": guarded(ipdos),
            "datproc_parse": guarded(lambda: proc._parse_doss_dat_content(read_text(path))),
            "datproc_process": guarded(proc.process_doss_dat_file, Path(path)),
            "aea": guarded(lambda: dict(zip(("E", "g"), AdvancedElectronicAnalyzer().read_dos_data(Path(path))))),
            "mass": guarded(lambda: dict(zip(("E", "g"), mass.read_dos(path)))),
            "results": guarded(results.dos_data, path)}


def _f25(path):
    from mace.gui import results
    from mace.plotting import f25
    band = f25.sniff_kind(path) == "BAND"
    got = {"blocks": guarded(f25.read_blocks, path),
           "dat_text": guarded(f25.band_dat_text if band else f25.doss_dat_text, path),
           "results": guarded(results.band_data if band else results.dos_data, path)}
    return got


def _transport(dats):
    from mace.gui import results
    got = {p.name.split(".")[-2]: guarded(results.transport_data, p) for p in dats}
    sigma = [p for p in dats if p.name.upper().endswith(".SIGMA.DAT")]
    if sigma:
        got["zt"] = guarded(results.transport_zt, sigma[0])
    return got


def _spectra(files):
    from mace.gui import spectra
    return {p.name.rsplit("_", 1)[-1]: guarded(spectra.read, p) for p in files}


def readings(out: Path, work: Path, with_ase: bool) -> dict:
    """Every reader's reading of the output ``out`` (in its staged run folder) and of the files beside it."""
    folder = out.parent
    text = out.read_text(errors="replace")
    got = {"extract": guarded(_extract, out)}
    got["final_energy"] = guarded(lambda: __import__("mace.properties.headline", fromlist=["x"]).final_energy(
        got["extract"] if isinstance(got["extract"], dict) else {}))
    got["backend"] = _backend(out, text)
    got.update(_detect(out, text, work))
    got["structures"] = _structures(out, with_ase)
    names = sorted(p.name for p in folder.iterdir() if p.is_file())
    for name in names:
        p = folder / name
        up = name.upper()
        if up.endswith(".BAND.DAT"):
            got["band:" + name] = _band_dat(p)
        elif up.endswith(".DOSS.DAT"):
            got["dos:" + name] = _dos_dat(p)
        elif name.endswith(".f25"):
            got["f25:" + name] = _f25(p)
    dats = [folder / n for n in names if n.upper().endswith((".SIGMA.DAT", ".SEEBECK.DAT", ".SIGMAS.DAT",
                                                              ".KAPPA.DAT", ".TDF.DAT"))]
    if dats:
        got["transport"] = _transport(dats)
    spec = [folder / n for n in names if n.upper().endswith(("_IRSPEC.DAT", "_RAMSPEC.DAT"))]
    if spec:
        got["spectra"] = _spectra(spec)
    return plain(got, folder)


# ---------------------------------------------------------------- comparison

def _same_number(a, b):
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= ABS_TOL + REL_TOL * max(abs(a), abs(b))


def differences(a, b, path=""):
    """{(path, kind)}: kind "only_crystal17", "only_crystal23" or "value"; list indices are written []."""
    out = set()
    num = (int, float)
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) | set(b):
            p = f"{path}.{k}" if path else str(k)
            if k not in b:
                out.add((p, "only_crystal17"))
            elif k not in a:
                out.add((p, "only_crystal23"))
            else:
                out |= differences(a[k], b[k], p)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.add((path + "[]", "length"))
        for x, y in zip(a, b):
            out |= differences(x, y, path + "[]")
    elif (isinstance(a, num) and not isinstance(a, bool)) and (isinstance(b, num) and not isinstance(b, bool)):
        if not _same_number(float(a), float(b)):
            out.add((path, "value"))
    elif a != b:
        out.add((path, "value"))
    return out


def recorded(row, common, with_ase=True):
    """The (path pattern, kind) pairs the table allows for ``row``: its own and the common ones (an entry
    of a reader that needs ase only where ase is installed)."""
    return [(d["path"], d["kind"]) for d in common + row.get("differences", [])
            if with_ase or d.get("needs") != "ase"]


def matches(pattern, path):
    """``path`` matches ``pattern``, whose only wildcard is ``*`` (any text, dots and [] included)."""
    return re.fullmatch(".*".join(re.escape(part) for part in pattern.split("*")), path) is not None


def unexplained(found, allowed):
    """Found differences no recorded pattern covers, and recorded patterns no found difference matches."""
    left = sorted(f for f in found if not any(f[1] == k and matches(p, f[0]) for p, k in allowed))
    unused = sorted({(p, k) for p, k in allowed if not any(f[1] == k and matches(p, f[0]) for f in found)})
    return left, unused


def _has_ase():
    try:
        import ase  # noqa: F401
    except ImportError:
        return False
    return True


def compare_row(row, tmp: Path, with_ase: bool):
    c17_folder = DATA / Path(row["output"]).parent
    twin_rel = Path(row["twin"])
    c17 = stage(c17_folder, tmp / "c17") / Path(row["output"]).name
    c23 = stage(REPO_ROOT / twin_rel.parent, tmp / "c23") / twin_rel.name
    a = readings(c17, tmp / "w17", with_ase)
    b = readings(c23, tmp / "w23", with_ase)
    return a, b, differences(a, b)


_PAIRS = {}


def pair(row, factory):
    """compare_row of ``row``, once per test process (two tests read the same pair)."""
    if row["output"] not in _PAIRS:
        _PAIRS[row["output"]] = compare_row(row, factory.mktemp("pair"), _has_ase())
    return _PAIRS[row["output"]]


# ---------------------------------------------------------------- tests

ROWS =[r for r in _verdicts()["rows"] if r.get("twin")] if VERDICTS_PATH.is_file() else []


@pytest.mark.parametrize("row", ROWS, ids=[r["output"] for r in ROWS])
def test_crystal17_output_reads_as_its_crystal23_twin(row, tmp_path_factory):
    table = _verdicts()
    with_ase = _has_ase()
    _, _, found = pair(row, tmp_path_factory)
    common = table["common"] + ([] if with_ase else table.get("common_without_ase", []))
    left, unused = unexplained(found, recorded(row, common, with_ase))
    common_patterns = {(d["path"], d["kind"]) for d in table["common"] + table.get("common_without_ase", [])}
    unused = [u for u in unused if u not in common_patterns]     # a common difference need not show on every row
    assert not left, f"{row['output']}: differences VERDICTS.json does not record: {left}"
    assert not unused, f"{row['output']}: recorded differences that are gone: {unused}"


def _toldee(deck: Path):
    """The SCF TOLDEE exponent of a .d12 (the record after the keyword), or None."""
    lines = [ln.strip() for ln in deck.read_text(errors="replace").splitlines()]
    for i, ln in enumerate(lines[:-1]):
        if ln.upper() == "TOLDEE":
            return int(lines[i + 1].split()[0])
    return None


def _max_abs(a, b):
    """The largest |a - b| over two equal-shaped nested lists of numbers."""
    if isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b)
        return max((_max_abs(x, y) for x, y in zip(a, b)), default=0.0)
    return abs(float(a) - float(b))


@pytest.mark.parametrize("row", ROWS, ids=[r["output"] for r in ROWS])
def test_crystal17_run_matches_by_the_check_rule(row, tmp_path_factory):
    """The run check's rule: both runs end normally; the final energy within 10 x 10^-TOLDEE (the deck's
    TOLDEE), the final structure within 1e-4 Angstrom and the frequencies within 1 cm^-1."""
    a, b, _ = pair(row, tmp_path_factory)
    assert a["backend"]["classify"] == b["backend"]["classify"] == ["completed", None]
    deck = DATA / Path(row["output"]).with_suffix(".d12")
    toldee = _toldee(deck) if deck.is_file() else None
    ea, eb = a["final_energy"][0], b["final_energy"][0]
    assert (ea is None) == (eb is None)
    beyond = row.get("beyond_rule", {}).get("energy_au")
    if ea is not None:
        assert toldee is not None
        if beyond:          # a recorded difference: the printed values, further apart than the rule
            assert (ea, eb) == (pytest.approx(beyond["crystal17"], abs=1e-9), pytest.approx(beyond["crystal23"], abs=1e-9))
            assert abs(ea - eb) > 10 * 10.0 ** -toldee
        else:
            assert abs(ea - eb) <= 10 * 10.0 ** -toldee, (ea, eb, toldee)
    else:
        assert not beyond
    sa, sb = a["backend"]["final_structure"], b["backend"]["final_structure"]
    assert (sa is None) == (sb is None)
    if sa is not None:
        assert sa["numbers"] == sb["numbers"] and sa["pbc"] == sb["pbc"]
        assert _max_abs(sa["positions"], sb["positions"]) <= 1e-4
        assert _max_abs(sa["lattice"], sb["lattice"]) <= 1e-4
    fa = [m["frequency_cm"] for m in a["extract"].get("vibrational_frequencies") or []]
    fb = [m["frequency_cm"] for m in b["extract"].get("vibrational_frequencies") or []]
    assert len(fa) == len(fb)
    if fa:
        assert _max_abs(fa, fb) <= 1.0


@pytest.mark.parametrize("row", ROWS, ids=[r["output"] for r in ROWS])
def test_verdict_matches_its_differences(row):
    """"supported" only with numerical differences (within the print precision or the check's rule:
    energy within 10 x 10^-TOLDEE, geometry 1e-4 Angstrom, frequencies 1 cm^-1); "difference" with at
    least one other, each with its reason."""
    other = [d for d in row.get("differences", []) if d["class"] != "numerical"] + list(row.get("beyond_rule", {}))
    for name, b in row.get("beyond_rule", {}).items():
        assert b.get("reason", "").strip(), f"{row['output']}: beyond_rule {name} has no reason"
    if row["verdict"] == "supported":
        assert not other, f"{row['output']}: 'supported' with recorded differences {other}"
    else:
        assert row["verdict"] == "difference" and other, f"{row['output']}: verdict {row['verdict']!r}"
    for d in row.get("differences", []):
        assert d["class"] in CLASSES, d
        assert d.get("reason", "").strip(), f"{row['output']}: {d['path']} has no reason"


CLASSES = ("run", "numerical", "not_printed", "misread")
VERDICT_NAMES = ("supported", "difference", "refused", "untested")


def test_table_schema():
    table = _verdicts()
    assert table["schema"] == 1
    for d in table["common"] + table.get("common_without_ase", []):
        assert d["class"] == "run" and d["reason"].strip(), d
    seen = set()
    for row in table["rows"]:
        key = (row["feature"], row["material"], row.get("output"), row.get("deck"))
        assert key not in seen, key
        seen.add(key)
        assert row["verdict"] in VERDICT_NAMES and row["reason"].strip() or row["verdict"] == "supported", row
        if row.get("output"):
            out = DATA / row["output"]
            assert out.is_file() or Path(str(out) + ".xz").is_file(), row["output"]
        if row.get("twin"):
            twin = REPO_ROOT / row["twin"]
            assert twin.is_file() or Path(str(twin) + ".xz").is_file(), row["twin"]
        if row.get("deck"):
            assert (REPO_ROOT / row["deck"]).is_file(), row["deck"]
        if row["verdict"] == "refused":
            assert row["crystal17_line"].strip(), row


REFUSED = [r for r in _verdicts()["rows"] if r["verdict"] == "refused" and r.get("output")] \
    if VERDICTS_PATH.is_file() else []


@pytest.mark.parametrize("row", REFUSED, ids=[r["output"] for r in REFUSED])
def test_refused_deck_reads_as_a_failed_run_never_retried(row, tmp_path):
    """CRYSTAL17 stops on the 3c basis at input. MACE reads the run as failed, by the MPI abort the error
    line causes (the runtime class): queue manager error type system_error, which has no automatic
    recovery (a retry cannot add the basis to this CRYSTAL version)."""
    from mace.codes.crystal.backend import CrystalBackend
    from mace.codes.crystal.recovery import crystal_errors
    out = stage(DATA / Path(row["output"]).parent, tmp_path / "run") / Path(row["output"]).name
    text = out.read_text()
    assert row["crystal17_line"] in text
    assert CrystalBackend().classify(out) == ("failed", "potential")
    m = crystal_errors.classify(text)
    assert (m.cls.key, m.error_type, m.pattern) == ("runtime", "system_error", "abort(1) on node")
    assert m.cls.no_recovery, "the runtime class has an automatic recovery"
    import yaml
    config = yaml.safe_load((REPO_ROOT / "mace" / "config" / "recovery_config.yaml").read_text())
    assert "system_error" not in json.dumps(config), "recovery_config.yaml gained a system_error handler"


def test_manifest_and_size():
    """Every file of tests/data/crystal17/ is in MANIFEST.json with its sha256; no wavefunction; at most 3 MB."""
    import hashlib
    manifest = json.loads((DATA / "MANIFEST.json").read_text(encoding="utf-8"))
    files = {p.relative_to(DATA).as_posix() for p in DATA.rglob("*") if p.is_file()}
    listed = set(manifest["files"])
    data = files - {"MANIFEST.json", "README.md", "VERDICTS.json"}
    assert data == listed, (sorted(data - listed), sorted(listed - data))
    for rel, entry in manifest["files"].items():
        assert hashlib.sha256((DATA / rel).read_bytes()).hexdigest() == entry["sha256"], rel
    assert not [f for f in files if f.endswith((".f9", ".f98", ".f9.xz"))]
    assert sum((DATA / f).stat().st_size for f in files) <= 3 * 1024 * 1024


def test_crystal17_freq_dielectric_constants(tmp_path):
    """CRYSTAL17 prints the header of the vibrational contributions' sum as 'SUM TENSOR OF THE VIBRATIONAL
    CONTRIBUTIONS TO THE' STATIC DIELECTRIC TENSOR' (a stray apostrophe): the Born-charge reader reads it, so
    a CRYSTAL17 FREQ run stores its static and high-frequency dielectric constants (listed change PV-3)."""
    out = stage(DATA / "2-dense-3d/diamond/FREQ", tmp_path / "run") / "diamond_freq.out"
    props = guarded(_extract, out)
    # the CRYSTAL23 twin's values (examples/suite diamond_freq.out): eps_inf 5.3901, the same eps_0 (no
    # infrared-active mode in diamond)
    assert props.get("dielectric_constant_electronic_freq") == pytest.approx(5.3901, abs=1e-4)
    assert props.get("dielectric_constant_static") == pytest.approx(5.3901, abs=1e-4)


def test_crystal17_qha_gruneisen_table(tmp_path):
    """CRYSTAL17 prints the QHA Grueneisen-model table without its volume column (four numbers a row): the
    QHA reader reads it from its own header, not a later five-column table, so the mode Grueneisen
    parameter at 298.15 and 300 K is stored (listed change PV-4)."""
    out = stage(DATA / "2-dense-3d/diamond/QHA", tmp_path / "run") / "diamond_qha.out"
    props = guarded(_extract, out)
    g = props.get("qha_thermal_properties", {}).get("gruneisen") or {}
    # the CRYSTAL17 output's own rows: '    10.00     0.16984E-86       0.919        0.0000' (the first) and
    # '   300.00     0.43112E-06       0.919        0.0002' (the last)
    assert g.get("temperature_k", [None])[0] == 10.0 and g.get("temperature_k", [None])[-1] == 300.0
    assert g.get("gamma", [None])[-1] == 0.919
    assert props.get("qha_gamma_mode_300k") == 0.919


CORPUS_ROWS =_verdicts().get("corpus", []) if VERDICTS_PATH.is_file() else []


@pytest.mark.parametrize("row", CORPUS_ROWS, ids=[r["output"] for r in CORPUS_ROWS])
def test_corpus_crystal17_output(row, tmp_path):
    """A CRYSTAL17 output of the test/ corpus: its class, kind, dimensionality and final energy (the
    values the output prints, quoted in the row), and every reader runs."""
    corpus = require_corpus()
    out = corpus / row["output"]
    if not out.is_file():
        pytest.skip(f"test/{row['output']} not in this corpus")
    text = out.read_text(errors="replace")
    assert row["banner"] in text
    got = readings(out, tmp_path / "w", _has_ase())
    assert got["backend"]["classify"] == row["classify"]
    assert got["backend"]["calc_kind_of_output"] == row["calc_kind"]
    assert got["backend"]["of_output"][0] == row["dimensionality"]
    if row.get("final_energy_au") is not None:
        assert got["final_energy"][0] == pytest.approx(row["final_energy_au"], abs=1e-9)
    errors = [k for k, v in _flat_errors(got)]
    assert errors == row.get("reader_errors", []), errors
    for key in row.get("absent", []):
        assert key not in got["extract"], key


def _flat_errors(value, path=""):
    if isinstance(value, dict):
        if set(value) == {"error"}:
            return [(path, value["error"])]
        return [e for k, v in value.items() for e in _flat_errors(v, f"{path}.{k}" if path else k)]
    return []


if __name__ == "__main__":
    # python tests/test_crystal17_outputs.py [output ...]: each row's differences the table does not record
    # and its recorded ones that are gone (all rows with a twin when none is named)
    import tempfile
    table = _verdicts()
    ase_ok = _has_ase()
    common = table["common"] + ([] if ase_ok else table.get("common_without_ase", []))
    for row in ROWS:
        if sys.argv[1:] and row["output"] not in sys.argv[1:]:
            continue
        with tempfile.TemporaryDirectory() as t:
            _, _, found = compare_row(row, Path(t), ase_ok)
        left, unused = unexplained(found, recorded(row, common, ase_ok))
        print("==", row["output"])
        for p, k in left:
            print("   new  %-14s %s" % (k, p))
        for p, k in unused:
            print("   gone %-14s %s" % (k, p))
