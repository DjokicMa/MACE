"""Golden item 7: how every corpus and suite file is classified.

Case kinds (ids from case_id_from_path):

    out     <rel>@out  one CRYSTAL output, read in place (corpus) or from a
            decompressed copy with its same-stem siblings (suite):
            detect.json       the mace.utils.calc_detection output predicates,
                              calc_type_from_filename and
                              completion_checker.categorize_output_file;
            errors.json       crystal_errors.classify and the dict of
                              CrystalErrorDetector.analyze_output_file
                              (analyzed_at dropped; tracking off, no database);
            convergence.json  out_convergence.parse with its default sibling
                              lookups (the .d12 and SCFOUT.LOG beside it).
    deck    <rel>@deck one .d12 or .d3: deck.json (records, calc types, the
            two-component and spin-orbit predicates, the file-name type and,
            for .d3, completion_checker._detect_calc_type_from_d3).
    static  tables@static  CALC_TYPE_TO_BUCKET, ERROR_PATTERNS, ERROR_CLASSES,
            the detector's pattern table and out_convergence.VERSION.

Nothing here walks a folder: every function takes one file (the detector is
built with an empty work folder, its CrystalFileManager is never asked to
scan; unused.db is asserted absent). The case lists are sorted by str.
Nothing is written into test/ (corpus cases run under bwrap --ro-bind).
"""
import dataclasses
import lzma
import os
import shutil
from pathlib import Path, PurePath

from corpus_golden.run import Case, case_id_from_path

ITEM = 7
TITLE = "calculation type, bucket, error class and convergence facts of every output and deck"
MASKS = ("iso_datetime",)
ENV = {"MACE_FOLDER_SETTINGS": "none"}
TIMEOUT = 300
CORPUS = True

CORPUS_DIRS = ("BAND", "DOSS", "ECH3POT3", "FAILED_QA", "FREQ", "OPT", "SP", "TRANSPORT")
SUITE = Path("examples") / "suite"
SUITE_MTIME_NS = 946684800 * 10**9            # 2000-01-01T00:00:00Z


# ---------------------------------------------------------------- cases

def _suite_files(repo: Path):
    """(rel path without .xz, kind) of every suite output and deck, sorted."""
    got = []
    root = repo / SUITE
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        name = p.name[:-3] if p.name.endswith(".xz") else p.name
        rel = p.relative_to(root).with_name(name).as_posix()
        if name.endswith(".out"):
            got.append((rel, "out"))
        elif name.endswith((".d12", ".d3")):
            got.append((rel, "deck"))
    return sorted(set(got), key=lambda t: (t[0], t[1]))


def cases(ctx):
    out = [Case("tables@static", "repo", {"kind": "static"})]
    for rel, kind in _suite_files(ctx.repo):
        out.append(Case(case_id_from_path("suite/" + rel, kind), "repo", {"kind": kind, "suite": rel}))
    if ctx.corpus is not None:
        for folder in CORPUS_DIRS:
            d = ctx.corpus / folder
            if not d.is_dir():
                continue
            for name in sorted(os.listdir(str(d)), key=str):
                if not (d / name).is_file():
                    continue
                if name.endswith(".out"):
                    kind = "out"
                elif name.endswith((".d12", ".d3")):
                    kind = "deck"
                else:
                    continue
                out.append(Case(case_id_from_path("%s/%s" % (folder, name), kind), "corpus",
                                {"kind": kind, "folder": folder, "name": name}))
    return out


# ---------------------------------------------------------------- JSON-plain values

def _plain(value):
    """Plain JSON; numpy scalars via .item(), Path -> str, sets sorted,
    tuples -> lists; any other type raises."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if type(value).__module__.split(".")[0] == "numpy" and hasattr(value, "tolist"):
        return _plain(value.tolist())
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, PurePath):
        return str(value)
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            k = key if isinstance(key, str) else str(key)
            if k in out:
                raise ValueError("two keys become %r" % k)
            out[k] = _plain(item)
        return out
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return [_plain(v) for v in sorted(value, key=lambda v: (str(type(v)), str(v)))]
    raise TypeError("not JSON-plain: %s" % type(value).__name__)


# ---------------------------------------------------------------- inputs

def _require_read_only(corpus: Path):
    if os.statvfs(str(corpus)).f_flag & os.ST_RDONLY:
        return
    if shutil.which("bwrap"):
        raise RuntimeError("test/ is writable: start corpus runs under `bwrap --dev-bind / / --ro-bind "
                           "<repo>/test <repo>/test --` so a product write into the corpus fails")


def _suite_copy(ctx, rel: str) -> Path:
    """The suite file rel and its same-stem siblings, decompressed into
    workdir/s/<rel folder>/ with a fixed mtime; the copied target."""
    src = ctx.repo / SUITE / rel
    stem = Path(rel).name.rsplit(".", 1)[0]
    folder = src.parent
    dst = ctx.workdir / "s" / Path(rel).parent
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(folder.iterdir(), key=lambda p: p.name):
        name = p.name[:-3] if p.name.endswith(".xz") else p.name
        if not p.is_file() or not (name == Path(rel).name or name.startswith(stem + ".")
                                   or name.startswith(stem + "_")):
            continue
        target = dst / name
        if target.exists():
            raise FileExistsError("two suite files materialize as %s" % target)
        target.write_bytes(lzma.decompress(p.read_bytes()) if p.name.endswith(".xz") else p.read_bytes())
        os.utime(str(target), ns=(SUITE_MTIME_NS, SUITE_MTIME_NS))
    return dst / Path(rel).name


def _input(case, ctx) -> Path:
    if case.source == "corpus":
        _require_read_only(ctx.corpus)
        return ctx.corpus / case.params["folder"] / case.params["name"]
    return _suite_copy(ctx, case.params["suite"])


# ---------------------------------------------------------------- produce

def _read(path: Path) -> str:
    with open(str(path), "r", errors="ignore") as fh:
        return fh.read()


def _detect(path: Path, text: str):
    from mace import completion_checker as cc
    from mace.utils import calc_detection as cd
    block = cd.two_component_block(text)
    data = {
        "is_optimization_output": cd.is_optimization_output(text),
        "mechanics_output_type": cd.mechanics_output_type(text),
        "mechanics_reference_problem": cd.mechanics_reference_problem(text),
        "is_cphf_output": cd.is_cphf_output(text),
        "is_frequency_output": cd.is_frequency_output(text),
        "is_transport_output": cd.is_transport_output(text),
        "is_orbitals_output": cd.is_orbitals_output(text),
        "is_band_output": cd.is_band_output(text),
        "is_doss_output": cd.is_doss_output(text),
        "is_charge_potential_output": cd.is_charge_potential_output(text),
        "is_two_component_output": cd.is_two_component_output(text),
        "two_component_block": None if block is None else sorted(block),
        "calc_type_from_filename": cd.calc_type_from_filename(path.name),
        "categorize_output_file": cc.categorize_output_file(str(path)),
    }
    return _plain(data)


def _errors(ctx, path: Path, text: str):
    from mace.recovery.detector import CrystalErrorDetector
    from mace.utils import crystal_errors
    m = crystal_errors.classify(text)
    cls = None if m is None else {"key": m.cls.key, "pattern": m.pattern, "line": m.line}
    db = ctx.workdir / "unused.db"
    det = CrystalErrorDetector(base_dir=str(ctx.workdir), db_path=str(db), enable_tracking=False)
    result = dict(det.analyze_output_file(path))
    result.pop("analyzed_at", None)
    if db.exists():
        raise RuntimeError("the detector created %s with tracking off" % db)
    return _plain({"classify": cls, "detector": result})


def _produce_out(case, ctx):
    path = _input(case, ctx)
    text = _read(path)
    from mace.utils import out_convergence
    return {"detect.json": _detect(path, text),
            "errors.json": _errors(ctx, path, text),
            "convergence.json": _plain(out_convergence.parse(path))}


def _produce_deck(case, ctx):
    path = _input(case, ctx)
    text = _read(path)
    from mace import completion_checker as cc
    from mace.utils import calc_detection as cd
    records = cd.deck_records_for(path, text)
    is_d3 = path.suffix.lower() == ".d3"
    data = {
        "records": sorted(records),
        "calc_type": cd.d3_calc_type(records) if is_d3 else cd.d12_calc_type(records),
        "is_two_component_deck": cd.is_two_component_deck(text),
        "is_spin_orbit_deck": cd.is_spin_orbit_deck(text),
        "two_component_guess": cd.two_component_guess(text),
        "calc_type_from_filename": cd.calc_type_from_filename(path.name),
        "completion_checker_d3": cc._detect_calc_type_from_d3(path) if is_d3 else None,
    }
    return {"deck.json": _plain(data)}


def _produce_static(case, ctx):
    from mace import completion_checker as cc
    from mace.recovery.detector import CrystalErrorDetector
    from mace.utils import crystal_errors, out_convergence
    det = CrystalErrorDetector(base_dir=str(ctx.workdir), db_path=str(ctx.workdir / "unused.db"),
                               enable_tracking=False)
    data = {
        "CALC_TYPE_TO_BUCKET": cc.CALC_TYPE_TO_BUCKET,
        "ERROR_PATTERNS": cc.ERROR_PATTERNS,
        "ERROR_CLASSES": [dataclasses.asdict(c) for c in crystal_errors.ERROR_CLASSES],
        "detector_error_patterns": det.error_patterns,
        "out_convergence_VERSION": out_convergence.VERSION,
    }
    return {"tables.json": _plain(data)}


def produce(case, ctx):
    kind = case.params["kind"]
    if kind == "out":
        return _produce_out(case, ctx)
    if kind == "deck":
        return _produce_deck(case, ctx)
    if kind == "static":
        return _produce_static(case, ctx)
    raise ValueError("unknown case kind %r" % kind)
