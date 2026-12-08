"""Golden item 17: the band and DOS arrays of every reader, bit for bit.

PF-2a rewrites float parsing in Plotting/ipBANDS_V2.read_band_data, DatFileProcessor's BAND/DOSS
parsers and AdvancedElectronicAnalyzer.read_band_data/read_dos_data, and promises bit-identical
float64 arrays. This item hashes the float64 bytes, dtype and shape of every array each reader and
each consumer returns, for every BAND and DOSS file (DAT and fort.25) of the corpus and the repo.
Nothing is rounded and no `-0.0` is folded (see pin()).

Case kinds (ids from case_id_from_path, rel path + "@" + kind):

    band     a BAND.DAT or a BAND fort.25 (kind from the folder)
    dos      a DOSS.DAT or a DOSS fort.25
    phonon   a phonon fort.25 (the electronic readers do not apply)

Artifacts (each only when the reader applies to the file's form):

    ipbands.json   Plotting/ipBANDS_V2.read_band_data (the 8-tuple by name)       band DAT
    ipdos.json     Plotting/ipDOS_V2 read_doss_header/points/columns              dos DAT
    datproc.json   DatFileProcessor._parse_*_dat_content and process_*_dat_file   DAT
    datproc.derived.json  dos DAT only: process_doss_dat_file's dos_analysis, rounded (below)
    aea.json       AdvancedElectronicAnalyzer.read_band_data / read_dos_data      DAT
    mass.json      mace.transport.mass.read_band (BandPath) / read_dos            band, dos
    f25.json       mace.plotting.f25.read_blocks and band_dat_text/doss_dat_text  f25
    results.json   mace.gui.results.band_data / dos_data (the GUI's whole payload) all
    staged.json    repo cases: the decompressed file names

Defaults are the GUI's; process_band_dat_file gets no num_occupied_bands (the extractor passes
it, so its gap path is item 6's). A reader that raises gives {"error": "<Type>: <message>"}:
a truncated or odd file is a result.

Platform independence. The parse arrays do not depend on the numerics stack: float(str),
elementwise IEEE `*`, `+`, `-`, min/max and pairwise sums only. No linalg, `@` or transcendental
feeds a pinned value (mass.read_band's reciprocal/norm reach only `notes`, through %.4f). So the artifacts are compared exactly under
numpy 1.26/MKL and numpy 2/OpenBLAS (checked on the whole item under both). The one exception found:
dos_analysis["total_states"] is np.trapz (numpy 1.26) or np.trapezoid (numpy 2), and the two differ in
the last bits for 9 DOSS.DAT files, so dos_analysis (a derived value, not a parse array) is split
into datproc.derived.json and recorded with item 2's round_floats (9 decimals, then a negative zero
fixed) applied to the JSON text. Every other artifact is exact: no tolerance, no `requires`. If a payload holds the folder `_from_f25` makes (mace-f25-<random>), pin() replaces that
exact pattern with @F25TMP@.

Corpus cases are read in place (never copied; the largest file is 48.6 MB) and refuse a writable
test/ when bwrap exists: start corpus runs under `bwrap --dev-bind / / --ro-bind <repo>/test
<repo>/test --`. Repo cases decompress the file and its run's same-stem siblings into workdir/run.
"""
import dataclasses
import hashlib
import lzma
import os
import re
import shutil
from pathlib import Path, PurePath

from corpus_golden.run import Case, case_id_from_path

ITEM = 17
TITLE = "band and DOS arrays of every reader and the GUI's data, per BAND/DOSS file"
MASKS = ()
ENV = {}
TIMEOUT = 1800
CORPUS = True

SUITE = Path("examples") / "suite"
DATA = Path("tests") / "data"
# (kind, form) groups of the repo cases and how many each must hold (a missing file raises)
EXPECTED_REPO = {("band", "dat"): 6, ("band", "f25"): 5, ("dos", "dat"): 7, ("dos", "f25"): 1,
                 ("phonon", "f25"): 8}
EXPECTED_CORPUS = {("band", "dat"): 76, ("band", "f25"): 76, ("dos", "dat"): 80, ("dos", "f25"): 80}
_F25TMP = re.compile(r"mace-f25-[A-Za-z0-9_]+")


# ---------------------------------------------------------------- cases

def _case(rel: str, kind: str, form: str, source: str) -> Case:
    prefix = {"corpus": "", "suite": "suite/", "data": "data/"}[source]
    return Case(case_id_from_path(prefix + rel, kind),
                "corpus" if source == "corpus" else "repo",
                {"kind": kind, "form": form, "src": source, "rel": rel})


def _repo_cases(repo: Path):
    out = []
    suite = repo / SUITE
    for pattern, kind, form in (
            ("*/*/BAND/*.BAND.DAT.xz", "band", "dat"), ("*/*/BAND/*.f25.xz", "band", "f25"),
            ("*/*/DOSS/*.DOSS.DAT.xz", "dos", "dat"), ("*/*/DOSS/*.f25.xz", "dos", "f25"),
            ("*/*/PHONON_BAND/*.f25", "phonon", "f25"), ("*/*/PHONON_DOS/*.f25", "phonon", "f25")):
        for p in sorted(suite.glob(pattern), key=str):
            out.append(_case(p.relative_to(suite).as_posix(), kind, form, "suite"))
    for rel, kind, form in (("f25/dia_phonon_f25.fort.25", "phonon", "f25"),
                            ("spin_fe/fe_band.BAND.DAT", "band", "dat"),
                            ("spin_fe/fe_doss.DOSS.DAT", "dos", "dat")):
        if not (repo / DATA / rel).is_file():
            raise FileNotFoundError(str(repo / DATA / rel))
        out.append(_case(rel, kind, form, "data"))
    return out


def _corpus_cases(corpus: Path):
    out = []
    for folder, kind, tag in (("BAND", "band", ".BAND.DAT"), ("DOSS", "dos", ".DOSS.DAT")):
        names = sorted(os.listdir(str(corpus / folder)), key=str)
        for name in names:
            if name.endswith(tag):
                out.append(_case("%s/%s" % (folder, name), kind, "dat", "corpus"))
            elif name.endswith(".f25"):
                out.append(_case("%s/%s" % (folder, name), kind, "f25", "corpus"))
    return out


def _count(cs):
    count = {}
    for c in cs:
        key = (c.params["kind"], c.params["form"])
        count[key] = count.get(key, 0) + 1
    return count


def cases(ctx):
    got = _repo_cases(ctx.repo)
    if _count(got) != EXPECTED_REPO:
        raise RuntimeError("repo band/DOS files changed: %r != %r" % (_count(got), EXPECTED_REPO))
    # an empty test/ (the folder a bind leaves in a worktree) is no corpus
    if ctx.corpus is not None and (ctx.corpus / "BAND").is_dir() and (ctx.corpus / "DOSS").is_dir():
        more = _corpus_cases(ctx.corpus)
        if _count(more) != EXPECTED_CORPUS:
            raise RuntimeError("corpus band/DOS files changed: %r != %r" % (_count(more), EXPECTED_CORPUS))
        got = more + got
    seen = set()
    for c in got:
        if c.id in seen:
            raise RuntimeError("duplicate case id %s" % c.id)
        seen.add(c.id)
    return got


# ---------------------------------------------------------------- pin

def _sha(a) -> str:
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<")).tobytes()).hexdigest()


def _leaf_types(x, acc):
    """The Python types of every leaf of a (nested) list or tuple; numpy scalars by their .item()."""
    import numpy as np
    if isinstance(x, (list, tuple)):
        for e in x:
            _leaf_types(e, acc)
    else:
        if isinstance(x, np.generic):
            x = x.item()
        acc.add(type(x))
    return acc


def _none_to_nan(x):
    if isinstance(x, (list, tuple)):
        return [_none_to_nan(e) for e in x]
    return float("nan") if x is None else x


def _plain_list(x):
    import numpy as np
    if isinstance(x, (list, tuple)):
        return [_plain_list(e) for e in x]
    if isinstance(x, np.generic):
        x = x.item()
    return pin(x) if isinstance(x, str) else x


def pin(obj):
    """The canonical, hashable form of a reader's return value (see the module docstring).

    ndarray -> {dtype, shape, sha256 of the little-endian bytes}; a list whose leaves are all float
    -> the same with "list": true; floats and None (a path break of results._with_breaks) -> None
    as nan, "list": true, "nulls": true; float -> float.hex (keeps -0.0, inf, nan); numpy scalars
    via .item(); Path -> str; dict with sorted keys; dataclass by field name. A dtype is recorded as
    returned: a float32 or int array is never converted to float64.
    """
    import numpy as np
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in "biufc":
            return {"dtype": obj.dtype.str, "shape": list(obj.shape), "sha256": _sha(obj)}
        return pin(obj.tolist())
    if isinstance(obj, np.generic):
        return pin(obj.item())
    if isinstance(obj, bool) or obj is None or isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return float.hex(obj)
    if isinstance(obj, str):
        return _F25TMP.sub("@F25TMP@", obj)
    if isinstance(obj, PurePath):
        return pin(str(obj))
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: pin(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        out = {}
        for key in sorted(obj, key=str):
            k = key if isinstance(key, str) else str(key)
            if k in out:
                raise ValueError("two keys become %r" % k)
            out[k] = pin(obj[key])
        return out
    if isinstance(obj, (list, tuple)):
        types = _leaf_types(obj, set())
        if types == {float}:
            try:
                arr = np.asarray(obj, dtype="<f8")
            except ValueError:                     # ragged
                return [pin(e) for e in obj]
            return {"dtype": arr.dtype.str, "shape": list(arr.shape), "sha256": _sha(arr), "list": True}
        if types == {float, type(None)}:
            try:
                arr = np.asarray(_none_to_nan(obj), dtype="<f8")
            except ValueError:
                return [pin(e) for e in obj]
            return {"dtype": arr.dtype.str, "shape": list(arr.shape), "sha256": _sha(arr), "list": True,
                    "nulls": True}
        if types <= {int, str, bool, type(None)}:
            return _plain_list(obj)
        return [pin(e) for e in obj]
    raise TypeError("cannot pin %s" % type(obj).__name__)


def _call(fn, *args, **kwargs):
    """fn's pinned result, or its error: an odd file is a result, not an item error."""
    try:
        return pin(fn(*args, **kwargs))
    except Exception as exc:
        return {"error": pin("%s: %s" % (type(exc).__name__, exc))}


# ---------------------------------------------------------------- inputs

def _require_read_only(corpus: Path):
    if os.statvfs(str(corpus)).f_flag & os.ST_RDONLY:
        return
    if shutil.which("bwrap"):
        raise RuntimeError("test/ is writable: start corpus runs under `bwrap --dev-bind / / --ro-bind "
                           "<repo>/test <repo>/test --` so a product write into the corpus fails")


def _stage(case, ctx):
    """(the file to read, decompressed names or None): corpus in place, repo copies under workdir/run."""
    rel = case.params["rel"]
    if case.source == "corpus":
        _require_read_only(ctx.corpus)
        return ctx.corpus / rel, None
    src = ctx.repo / (SUITE if case.params["src"] == "suite" else DATA) / rel
    stem = src.name.split(".")[0]
    dst = ctx.workdir / "run"
    dst.mkdir(parents=True, exist_ok=True)
    names = []
    for p in sorted(src.parent.iterdir(), key=lambda p: p.name):
        name = p.name[:-3] if p.name.endswith(".xz") else p.name
        if not p.is_file() or not name.startswith(stem + "."):
            continue
        target = dst / name
        if target.exists():
            raise FileExistsError("two files stage as %s" % target)
        target.write_bytes(lzma.decompress(p.read_bytes()) if p.name.endswith(".xz") else p.read_bytes())
        names.append(name)
    target = src.name[:-3] if src.name.endswith(".xz") else src.name
    return dst / target, sorted(names)


# ---------------------------------------------------------------- readers

def _plotters():
    from mace.gui import results
    return results._plotters()


def _ipbands(path):
    ipb, _ = _plotters()
    names = ("E", "BANDS", "Ebeta", "BANDSbeta", "x_labels", "maxV", "kpoint_indices", "n_panels")
    return dict(zip(names, ipb.read_band_data(str(path))))


def _ipdos(path):
    _, ipd = _plotters()
    out = {"header": _call(ipd.read_doss_header, str(path)), "points": _call(ipd.read_doss_points, str(path))}
    nproj, _nspin = ipd.read_doss_header(str(path))
    out["columns"] = _call(ipd.read_doss_columns, str(path), (nproj if nproj is not None else 1) + 1)
    return out


def _datproc_band(path):
    from mace.utils.dat_file_processor import DatFileProcessor
    from mace.utils.dat_text import read_text
    proc = DatFileProcessor()
    return {"parse": _call(lambda: proc._parse_band_dat_content(read_text(path))),
            "process": _call(proc.process_band_dat_file, Path(path))}


def _fixed(obj):
    """dos_analysis as JSON-plain values with every float as fixed-point text (17 decimals), so that
    round_floats (applied to the artifact's text by normalize()) can reach every one of them."""
    import numpy as np
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        return format(obj, ".17f")
    if isinstance(obj, dict):
        return {str(k): _fixed(obj[k]) for k in sorted(obj, key=str)}
    if isinstance(obj, (list, tuple)):
        return [_fixed(e) for e in obj]
    return pin(obj)


def _datproc_doss(path):
    """(datproc.json, datproc.derived.json): the derived dos_analysis is split off, see normalize()."""
    from mace.utils.dat_file_processor import DatFileProcessor
    from mace.utils.dat_text import read_text
    proc = DatFileProcessor()
    main = {"parse": _call(lambda: proc._parse_doss_dat_content(read_text(path)))}
    try:
        raw = dict(proc.process_doss_dat_file(Path(path)))
    except Exception as exc:
        main["process"] = {"error": pin("%s: %s" % (type(exc).__name__, exc))}
        return main, {"error": pin("%s: %s" % (type(exc).__name__, exc))}
    analysis = raw.pop("dos_analysis", None)
    main["process"] = pin(raw)
    return main, {"dos_analysis": _fixed(analysis)}


def _aea_band(path):
    from mace.utils.advanced_electronic_analyzer import AdvancedElectronicAnalyzer
    an = AdvancedElectronicAnalyzer()
    names = ("Ev_max", "Ec_min", "k_points", "energies")
    res = dict(zip(names, an.read_band_data(Path(path))))
    res["layout"] = getattr(an, "_band_layout", None)
    return res


def _aea_dos(path):
    from mace.utils.advanced_electronic_analyzer import AdvancedElectronicAnalyzer
    E, g = AdvancedElectronicAnalyzer().read_dos_data(Path(path))
    return {"E": E, "g": g}


def _mass_band(path):
    from mace.transport import mass
    return mass.read_band(path)


def _mass_dos(path):
    from mace.transport import mass
    E, g = mass.read_dos(path)
    return {"E": E, "g": g}


def _text_pin(text):
    return {"sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "length": len(text)}


def _which(path, kind):
    from mace.plotting import f25
    if kind == "phonon":
        return "band" if f25.sniff_kind(path) == "BAND" else "dos"
    return kind


def _f25(path, kind):
    from mace.plotting import f25
    out = {"blocks": _call(f25.read_blocks, path)}
    if _which(path, kind) == "band":
        out["dat_text"] = _call(lambda: _text_pin(f25.band_dat_text(path)))
    else:
        out["dat_text"] = _call(lambda: _text_pin(f25.doss_dat_text(path)))
    return out


def _results(path, kind):
    from mace.gui import results
    return results.band_data(path) if _which(path, kind) == "band" else results.dos_data(path)


# ---------------------------------------------------------------- produce

def normalize(name, text, ctx):
    """datproc.derived.json only: item 2's round_floats (every float with 10 or more fractional digits
    rounded to 9, then a negative zero fixed) applied to the JSON text."""
    if name.endswith(".derived.json"):
        from corpus_golden.item_02 import round_floats
        return round_floats(text)
    return text


def produce(case, ctx):
    kind, form = case.params["kind"], case.params["form"]
    path, staged = _stage(case, ctx)
    arts = {}
    if staged is not None:
        arts["staged.json"] = staged
    if form == "dat":
        if kind == "band":
            arts["ipbands.json"] = _call(_ipbands, path)
            arts["datproc.json"] = _call(_datproc_band, path)
            arts["aea.json"] = _call(_aea_band, path)
            arts["mass.json"] = _call(_mass_band, path)
        else:
            arts["ipdos.json"] = _call(_ipdos, path)
            try:
                arts["datproc.json"], arts["datproc.derived.json"] = _datproc_doss(path)
            except Exception as exc:
                arts["datproc.json"] = {"error": pin("%s: %s" % (type(exc).__name__, exc))}
            arts["aea.json"] = _call(_aea_dos, path)
            arts["mass.json"] = _call(_mass_dos, path)
    else:
        arts["f25.json"] = _call(_f25, path, kind)
        if kind == "band":
            arts["mass.json"] = _call(_mass_band, path)
        elif kind == "dos":
            arts["mass.json"] = _call(_mass_dos, path)
    arts["results.json"] = _call(_results, path, kind)
    return arts
