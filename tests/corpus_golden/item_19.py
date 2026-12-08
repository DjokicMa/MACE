"""Golden item 19: the GUI's payloads for outputs and result files (closes review gap G5).

Three kinds, each the payload a GUI route returns, produced by the function the
route calls, in a child process (the real path is a subprocess; the child puts
ctx.repo first on sys.path and records mace.__file__ in the work folder, and
produce() refuses a mace outside ctx.repo):

    readout   mace.gui.structures.read_out(path) at its default frame -1
              (/api/structure for a .out): cell, symmetry, space group, bonds,
              labels and the dimensionality word. Every output.
    outsum    mace.gui.outindex.summary(outindex.build(path, size=<stat size>,
              live=False), rel) (/api/out/summary; the route's "file" key, the
              file's mtime_ns and size, is left out). The route's _out_index
              passes size from the file's stat and live=_out_live(path); for a
              staged file (fixed old mtime) and for a corpus output (finished
              runs, old mtimes) _out_live is False, so live=False is passed
              (checked in both trees at step 0). Every output.
    results   the BAND and TRANSPORT payloads, one case per file the route
              receives, with the route's default query values: transport_data
              (path, None, None, None, inside=...) for each TRANSPORT data file
              (/api/transport); bz_data(path, inside=...) and kpath_info(path,
              inside=...) for each BAND .BAND.DAT, fort.25 and .d3 deck
              (/api/bz, /api/kpath). `inside` is the server's "under the GUI
              root": here, under the staged (or corpus) folder.

Not frozen here: band_data and dos_data (golden item 17 pins mace.gui.results
band_data/dos_data exactly for every BAND/DOSS file); filekind.props_payload
(needs a server state and lists sibling files; owner P8-H, which changes the tab
choice) and the JS tab chooser.

A producer that raises freezes {"error": "<Class>: <message>"}: a truncated or
odd file is a result. Floats are rounded to 12 and then 9 decimals (pin(): ase
and numpy builds and CPUs differ in the last digits, as in item 13; the first
rounding keeps a printed 9-decimal midpoint on one side); no structure, label, symmetry
or energy value is masked. Repo outputs are staged by item 6's _suite_copy (a
decompressed copy, fixed mtime); corpus files are read in place under the
read-only test/ (item 6's _require_read_only and _snapshot guard).

Captured on a tree whose product equals bbf7f2de, checked at the tip.
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from corpus_golden import item_06 as I6
from corpus_golden.run import Case, case_id_from_path

ITEM = 19
TITLE = "GUI payloads: read_out, /api/out/summary, bz, kpath and transport data"
MASKS = ()
ENV = {"MACE_FOLDER_SETTINGS": "none"}
TIMEOUT = 600
CORPUS = True

SUITE = I6.SUITE
DECIMALS = 9
# Rounded first to NOISE_DECIMALS: the CPU's last-bit noise (below 1e-12) of a value CRYSTAL printed on a 9-decimal
# midpoint (-0.0003567975) put it on either side, and one rounding then pinned it two ways (K2-PIN-ROUND)
NOISE_DECIMALS = 12
# The suite outputs that run without the corpus (CI mode: the pure tests stay near 60 s on one
# worker, each case costing one child process): one calculation folder per archetype (SCF,
# geometry, a band run that prints no geometry, vibrations, transport). The other suite outputs
# keep their repo staging but carry source "corpus": they run with MACE_GOLDEN_CORPUS=1, as at
# INT, and are listed (and their manifest lines kept) either way.
CI_FOLDERS = ("SP", "OPT", "BAND", "FREQ", "TRANSPORT")
TRANSPORT_KINDS = ("SEEBECK", "SIGMAS", "SIGMA", "KAPPA", "TDF")

DRIVER = '''import sys; sys.path.insert(0, %(repo)r)
import mace; open(%(seen)r, "w").write(mace.__file__)
import json, os
from pathlib import Path
spec = json.loads(%(spec)r)
path = Path(spec["path"])
root = os.path.realpath(spec["root"])
def inside(f):
    r = os.path.realpath(str(f))
    return r == root or r.startswith(root + os.sep)
def _default(obj):
    import numpy as np
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)
def run(fn):
    try:
        return fn()
    except Exception as exc:
        return {"error": "%%s: %%s" %% (type(exc).__name__, exc)}
kind = spec["kind"]
if kind == "readout":
    from mace.gui import structures
    out = run(lambda: structures.read_out(path))
elif kind == "outsum":
    from mace.gui import outindex
    out = run(lambda: outindex.summary(outindex.build(path, size=os.stat(str(path)).st_size, live=False), spec["rel"]))
elif spec["what"] == "transport":
    from mace.gui import results
    out = {"transport": run(lambda: results.transport_data(path, None, None, None, inside=inside))}
else:
    from mace.gui import results
    out = {"bz": run(lambda: results.bz_data(path, inside=inside)),
           "kpath": run(lambda: results.kpath_info(path, inside=inside))}
open(%(dest)r, "w").write(json.dumps(out, sort_keys=True, default=_default))
'''


def build_driver(spec, repo, seen, dest):
    """The child's script; it begins with the sys.path line, before any mace import."""
    return DRIVER % {"repo": str(repo), "seen": str(seen), "dest": str(dest),
                     "spec": json.dumps(spec, sort_keys=True)}


def pin(obj):
    """Every float rounded to 12 decimals and then to 9 (-0.0 as 0.0), recursively; other leaves as given.

    The first step is absolute: it absorbs noise of up to 5e-13 around a 9-decimal midpoint whatever the value's
    size, which is about 4 ulp at 745 (a cell volume in cubic angstroms) and many more below 1; a larger change of a value
    within 5e-13 of a midpoint can still move its pin (F456-V2F-8)."""
    if isinstance(obj, float):
        return obj if not math.isfinite(obj) else round(round(obj, NOISE_DECIMALS), DECIMALS) + 0.0
    if isinstance(obj, dict):
        return {k: pin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [pin(v) for v in obj]
    return obj


def strip_paths(obj, prefixes):
    """Absolute staged or corpus paths inside any string replaced by their tokens."""
    if isinstance(obj, str):
        for prefix, token in prefixes:
            obj = obj.replace(prefix, token)
        return obj
    if isinstance(obj, dict):
        return {strip_paths(k, prefixes): strip_paths(v, prefixes) for k, v in obj.items()}
    if isinstance(obj, list):
        return [strip_paths(v, prefixes) for v in obj]
    return obj


# ---------------------------------------------------------------- cases

def _bare(name):
    return name[:-3] if name.endswith(".xz") else name


def _is_transport(name):
    low = _bare(name).lower()
    return any(low.endswith(".%s.dat" % k.lower()) for k in TRANSPORT_KINDS)


def _is_band(name):
    n = _bare(name)
    return n.endswith(".BAND.DAT") or n.endswith(".f25") or n.endswith(".d3")


def _need(kind, what, calc):
    """outsum and readout import mace.gui.structures (ase, then spglib for readout); the BAND-path
    payloads need ase too (the zone view); numerics as item 6's rule says by calculation folder."""
    need = set(I6._requires([calc]))
    if kind != "results" or what == "bandpath":
        need.add("ase")
    if kind == "readout":
        need.add("spglib")
    return tuple(sorted(need))


def _case(src, material, rel, kind, what=None):
    """src repo|corpus (where the files are staged from); material "<arche>/<mat>" (repo) or the
    folder (corpus); rel inside it. Case.source is "repo" only for the CI_FOLDERS outputs."""
    ident = ("suite/%s/%s" % (material, rel)) if src == "repo" else "%s/%s" % (material, rel)
    params = {"kind": kind, "src": src, "material": material, "rel": rel}
    if what:
        params["what"] = what
    calc = rel.split("/")[0] if src == "repo" else material
    in_ci = src == "repo" and (kind == "results" or rel.split("/")[0] in CI_FOLDERS)
    return Case(case_id_from_path(ident, kind), "repo" if in_ci else "corpus", params, _need(kind, what, calc))


def cases(ctx):
    out = []
    suite = ctx.repo / SUITE
    for arche in sorted((p for p in suite.iterdir() if p.is_dir()), key=lambda p: p.name):
        for mat in sorted((p for p in arche.iterdir() if p.is_dir()), key=lambda p: p.name):
            material = "%s/%s" % (arche.name, mat.name)
            for rel in I6._suite_outputs(mat):
                out.append(_case("repo", material, rel, "readout"))
                out.append(_case("repo", material, rel, "outsum"))
            for p in sorted(mat.rglob("*"), key=lambda p: p.relative_to(mat).as_posix()):
                rel = p.relative_to(mat).as_posix()
                if not p.is_file():
                    continue
                if rel.startswith("TRANSPORT/") and _is_transport(p.name):
                    out.append(_case("repo", material, _bare(rel), "results", "transport"))
                elif rel.startswith("BAND/") and _is_band(p.name):
                    out.append(_case("repo", material, _bare(rel), "results", "bandpath"))
    if ctx.corpus is not None:
        for folder, outs in I6._corpus_folders(ctx.corpus):
            for name in outs:
                out.append(_case("corpus", folder, name, "readout"))
                out.append(_case("corpus", folder, name, "outsum"))
        for folder, test, what in (("TRANSPORT", _is_transport, "transport"), ("BAND", _is_band, "bandpath")):
            d = ctx.corpus / folder
            if d.is_dir():
                for name in sorted(os.listdir(str(d))):
                    if test(name) and (d / name).is_file():
                        out.append(_case("corpus", folder, name, "results", what))
    ids = [c.id for c in out]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ValueError("duplicate case ids: %s" % ", ".join(dup))
    return out


# ---------------------------------------------------------------- produce

def produce(case, ctx):
    p = case.params
    guard = None
    if p["src"] == "corpus":
        I6._require_read_only(ctx.corpus)
        root = Path(os.path.realpath(str(ctx.corpus))) / p["material"]
        targets = sorted(q for q in root.iterdir() if q.is_file() and not I6._farm_skip(q.name))
        guard = (root.parent, targets, [p["material"]])
        before = I6._snapshot(*guard)
        rel = "%s/%s" % (p["material"], p["rel"])
    else:
        root = I6._suite_copy(ctx, p["material"])
        rel = p["rel"]
    path = root / p["rel"]
    if not path.is_file():
        raise FileNotFoundError(str(path))
    spec = {"kind": p["kind"], "what": p.get("what", ""), "path": str(path), "root": str(root), "rel": rel}
    seen, dest = ctx.workdir / "mace_path.txt", ctx.workdir / "payload.json"
    proc = subprocess.run([sys.executable, "-c", build_driver(spec, ctx.repo, seen, dest)], env=dict(ctx.env),
                          cwd=str(root), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          timeout=TIMEOUT - 60)
    (ctx.workdir / "child.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr, encoding="utf-8")
    if not seen.is_file():
        raise RuntimeError("the child did not import mace (exit %d): %s" % (proc.returncode, proc.stderr[-2000:]))
    mace_file = os.path.realpath(seen.read_text(encoding="utf-8"))
    repo = os.path.realpath(str(ctx.repo))
    if not mace_file.startswith(repo + os.sep):
        raise RuntimeError("mace was imported from %s, not from %s" % (mace_file, repo))
    if not dest.is_file():
        raise RuntimeError("no payload (exit %d): %s" % (proc.returncode, proc.stderr[-2000:]))
    if guard is not None and I6._snapshot(*guard) != before:
        raise RuntimeError("the corpus changed during the case (a write through a link or into test/)")
    prefixes = []
    for base in ((root, ctx.workdir) if p["src"] == "repo" else (ctx.workdir,)):
        for lit in (str(base), os.path.realpath(str(base))):
            prefixes.append((lit, "@WORK@"))
    if ctx.corpus is not None:
        for lit in (str(ctx.corpus), os.path.realpath(str(ctx.corpus))):
            prefixes.append((lit, "@CORPUS@"))
    prefixes.sort(key=lambda x: -len(x[0]))
    payload = json.loads(dest.read_text(encoding="utf-8"))
    return {"payload.json": strip_paths(pin(payload), prefixes)}
