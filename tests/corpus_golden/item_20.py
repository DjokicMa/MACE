"""Golden item 20: `mace preopt` and `mace calc` end to end, through mace_cli.

Item 11 records preopt.core.vacuum_axes and calculators.tasks.periodicity as
detector verdicts; it does not record what the two commands write. P4-C1's
--vacuum-threshold plumbing changes the cell a 2D slab is written with, so this
item freezes the files each command writes and its --json report, run as a
subprocess (the real invocation path), with the backends that need no optional
install (springs, UFF and EQeq are built in; ML backends and xTB stay out).

    preopt   preopt <input> --method springs --steps 200 --time-limit 120 --threads 1 --json -o out
    sp       calc sp <input> -b uff --threads 1 --json -o out
    opt      calc opt <input> -b uff --steps 20 --threads 1 --json -o out
    charges  calc charges <input> --threads 1 --json -o out

springs stops at the first of fmax, the step limit and the time limit, so a
result that stopped on time would depend on the machine: produce() reads the
springs attempt's `steps` and `converged` from the report and fails the case,
as a staging error and never as a frozen result, unless converged is true or
steps is STEPS or STEPS + 1 (the count when the step limit stops it).

Inputs: the six suite CIFs (3D, 2D, 1D, 0D) and, with the corpus, the corpus
CIFs on which calculators.tasks.periodicity (5 A) and the number of periodic
axes of gui.structures.dimensionality_hint (8 A) disagreed when item 11 was
captured (CORPUS_CIFS). Staging copies the input into <work>/in, never in
place. The child is `<python> <repo>/mace_cli <argv>` with PYTHONPATH set to
ctx.repo in this item's child environment only, so that mace_cli imports the
tree under test; a one-line probe with the same environment records
mace.__file__ and produce() refuses a mace outside ctx.repo.

Artifacts: report.json (the --json stdout), files.json (the sorted names the
command wrote under -o), one <name>.json per written file (structures parsed
by this item without product code; JSON files normalized; a .traj is binary
and pinned by name only, its last frame is the written structure) and rc.json.
stdout progress lines and stderr are not pinned.

Normalization: every float rounded to 8 decimals; MASKED_KEYS (times, versions,
thread counts) replaced by a token; PROVENANCE_ADDITIONS dropped (P2-G added
them to the provenance of mace calc and mace preopt runs after bbf7f2de);
SIGNED_ZERO: the sign of a printed zero charge sum ("-0.0000 e" or "+0.0000 e"
becomes "0.0000 e"), which numpy 1.x and 2.x builds print differently.
Never masked: a cell, pbc, position, energy, force, charge or dimensionality
word; a charge sum that is not a printed zero keeps its sign and digits.

Not frozen: the ML and xTB backends (not installed here), preopt's --relax-cell
(the path that reads vacuum_axes) and its non-springs methods.

Captured on a tree whose product equals bbf7f2de, checked at the tip.
"""
import os
import re
import shutil
import subprocess
import sys
import lzma
from pathlib import Path

from corpus_golden import item_06 as I6
from corpus_golden import item_13 as I13
from corpus_golden.run import Case, case_id_from_path

ITEM = 20
TITLE = "mace preopt and mace calc end to end: written structures and --json reports"
MASKS = ()
ENV = dict(I13.ENV)
TIMEOUT = 600
CORPUS = True

STEPS = 200                    # the springs step limit that must bind or be beaten by convergence
STEP_LIMIT_COUNTS = (STEPS, STEPS + 1)    # clean() counts the step that hits max_steps (201 in the trial)
OPT_STEPS = 20

KINDS = ("preopt", "sp", "opt", "charges")

# The suite CIFs: 3D (SOD, diamond), 2D (4LG_AA, hBN), 1D (polyacetylene), 0D (EC).
SUITE_CIFS = (
    "1-porous/SOD/structure/SOD.cif",
    "2-dense-3d/diamond/OPT/diamond_opt.cif",
    "3-slab-2d/4LG_AA/OPT/4LG_AA_opt.cif",
    "3-slab-2d/hBN/structure/hBN.cif",
    "4-polymer-1d/polyacetylene/structure/polyacetylene.cif",
    "5-molecule-0d/EC/OPT/EC_opt.cif",
)

# Corpus CIFs on which tasks.periodicity (5 A) and the periodic axes of
# gui.structures.dimensionality_hint (8 A) disagree: found once on the
# bbf7f2de tree by reading every test/**/*.cif with ase.io.read (261 files:
# 168 under CIFs, 73 under OPT, 20 under SP). All six are 4-layer graphene
# slabs (periodicity 2, hint 3, vacuum gap 7.5 A). The seventh disagreement
# item 11 counted is the repo's polyacetylene.cif (1 against 2).
CORPUS_CIFS = (
    "SP/4LG_FSI_2x2_AA_graphene_opt_sp.cif",
    "SP/4LG_FSI_2x2_ABAB_graphene_opt_sp.cif",
    "SP/4LG_FSI_2x2_ABAB_opt_HSESOL3C_Attempt2_SLAB_graphene.cif",
    "SP/4LG_FSI_TopBottom_2x2_ABAB_SLAB_OPT_graphene.cif",
    "SP/4LG_FSI_TopMiddleBottom_2x2_ABAB_graphene_opt_sp.cif",
    "SP/4LG_FSI_TopMiddle_2x2_ABAB_graphene_opt_sp.cif",
)

# Keys whose values are times, versions or thread counts: key -> why masked.
MASKED_KEYS = {
    "seconds": "wall time of the run",
    "utc": "the report's timestamp (written by mace calc)",
    "mace_version": "the version string moves with every release",
    "threads": "thread count: the machine's, not the result's",
}
MASK_TOKEN = "@MASKED@"

# The printed sign of a zero charge sum ("charges sum {:+.4f} e", calculators/tasks.py): numpy 1.x
# and 2.x builds sum the same charges to -0.0 or +0.0 (audit W3, REV-W9 minor 7). Only the zero
# itself loses its sign; every other printed number, and every charge value, stays as written.
SIGNED_ZERO = (re.compile(r"[-+]0\.0000 e"), "0.0000 e")

# Keys P2-G (W7) added to the provenance JSON of `mace calc` (uff, eqeq) and
# `mace preopt` (non-springs) runs: method_descriptor, method_fingerprint and
# calculation (briefs/W07/P2-G.handoff.md "Provenance"; SPEC section 6 P2 row,
# inert additions). They exist at the tip and not at bbf7f2de, so they are
# dropped wherever a JSON artifact holds them, and nothing else is.
PROVENANCE_ADDITIONS = ("method_descriptor", "method_fingerprint", "calculation")

# (input, kind) pairs whose output differs in the last digits between numpy 1.x and 2.x builds
# (an eighth-decimal digit of a polyacetylene position): found by running every case under the
# numpy 2.5 / ase 3.29 CI-mirror venv against the numpy 1.x capture. They take item 6's numerics rule
# ("numpy<2"); the rounding is not loosened. Four charges cases differed only in the sign of a zero
# charge sum and run everywhere now that SIGNED_ZERO pins that representation.
NUMPY1_ONLY = (
    ("suite/4-polymer-1d/polyacetylene/structure/polyacetylene.cif", "charges"),
    ("suite/4-polymer-1d/polyacetylene/structure/polyacetylene.cif", "sp"),
)

STRUCTURE_SUFFIXES = (".cif", ".xyz", ".extxyz")
BINARY_SUFFIXES = (".traj",)


def argv_for(kind, rel_input, outdir="out"):
    """The mace_cli argv (after the program) for a kind."""
    if kind == "preopt":
        return ["preopt", rel_input, "--method", "springs", "--steps", str(STEPS), "--time-limit", "120",
                "--threads", "1", "--json", "-o", outdir]
    if kind == "sp":
        return ["calc", "sp", rel_input, "-b", "uff", "--threads", "1", "--json", "-o", outdir]
    if kind == "opt":
        return ["calc", "opt", rel_input, "-b", "uff", "--steps", str(OPT_STEPS), "--threads", "1", "--json",
                "-o", outdir]
    if kind == "charges":
        return ["calc", "charges", rel_input, "--threads", "1", "--json", "-o", outdir]
    raise ValueError("unknown kind %r" % kind)


# ---------------------------------------------------------------- cases

def _needs(src, kind):
    return ("ase", "numpy<2") if (src, kind) in NUMPY1_ONLY else ("ase",)


def cases(ctx):
    out = []
    suite = ctx.repo / I6.SUITE
    for rel in SUITE_CIFS:
        if not any((suite / (rel + ext)).is_file() for ext in ("", ".xz")):
            raise FileNotFoundError("suite CIF missing: %s" % rel)
        for kind in KINDS:
            out.append(Case(case_id_from_path("suite/" + rel, kind), "repo",
                            {"kind": kind, "src": "suite/" + rel}, _needs("suite/" + rel, kind)))
    if ctx.corpus is not None:
        for rel in CORPUS_CIFS:
            if not (ctx.corpus / rel).is_file():
                raise FileNotFoundError("corpus CIF missing: %s" % rel)
            for kind in KINDS:
                out.append(Case(case_id_from_path(rel, kind), "corpus", {"kind": kind, "src": rel}, _needs(rel, kind)))
    ids = [c.id for c in out]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ValueError("duplicate case ids: %s" % ", ".join(dup))
    return out


# ---------------------------------------------------------------- normalization

def round_floats(value, ndigits=8):
    """Every float rounded to `ndigits`, -0.0 as 0.0 (the rounding absorbs only last-digit library noise)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return round(value, ndigits) + 0.0
    if isinstance(value, dict):
        return {k: round_floats(v, ndigits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [round_floats(v, ndigits) for v in value]
    return value


def strip_paths(text, table):
    for literal, token in table:
        text = text.replace(literal, token)
    return text


def mask_signed_zero(text):
    pattern, plain = SIGNED_ZERO
    return pattern.sub(plain, text)


def normalize_json(value, table=()):
    """Drop the P2-G provenance additions, mask times, versions and thread counts, strip paths, round floats."""
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k in PROVENANCE_ADDITIONS:
                continue
            out[k] = MASK_TOKEN if k in MASKED_KEYS else normalize_json(v, table)
        return out
    if isinstance(value, (list, tuple)):
        return [normalize_json(v, table) for v in value]
    if isinstance(value, str):
        return mask_signed_zero(strip_paths(value, table))
    return round_floats(value)


def path_table(ctx):
    forms = [(ctx.workdir, "@WORK@"), (ctx.repo, "@REPO@")]
    if ctx.corpus is not None:
        forms.append((ctx.corpus, "@CORPUS@"))
    pairs = {}
    for path, token in forms:
        for form in (str(path), os.path.realpath(str(path))):
            form = form.rstrip("/")
            if len(form) > 1:
                pairs.setdefault(form, token)
    return sorted(pairs.items(), key=lambda kv: (-len(kv[0]), kv[0]))


# ---------------------------------------------------------------- structure parsers (no product code)

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def _unquote(token):
    token = token.strip()
    if len(token) >= 2 and token[0] == token[-1] and token[0] in "'\"":
        return token[1:-1]
    return token


def _cif_number(token):
    """A CIF number without its standard uncertainty: 1.234(5) is 1.234."""
    return float(re.sub(r"\(\d+\)$", "", token))


def parse_cif(text):
    """cell parameters, symmetry, atom rows and header comments of a CIF, as written by MACE."""
    lines = text.splitlines()
    comments = [ln for ln in lines if ln.startswith("#")]
    tags = {}
    loops = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("loop_"):
            heads = []
            i += 1
            while i < len(lines) and lines[i].strip().startswith("_"):
                heads.append(lines[i].strip())
                i += 1
            rows = []
            while i < len(lines):
                ln = lines[i].strip()
                if not ln or ln.startswith(("_", "loop_", "data_", "#")):
                    break
                rows.append(ln)
                i += 1
            loops.append((heads, rows))
            continue
        if line.startswith("_"):
            parts = line.split(None, 1)
            if len(parts) == 2:
                tags[parts[0]] = _unquote(parts[1])
        i += 1
    cell = [_cif_number(tags["_cell_length_" + c]) for c in "abc"]
    cell += [_cif_number(tags["_cell_angle_" + c]) for c in ("alpha", "beta", "gamma")]
    symbols, positions, occupancy, labels = [], [], [], []
    nsym = 0
    for heads, rows in loops:
        if "_atom_site_label" in heads:
            col = {h: n for n, h in enumerate(heads)}
            for row in rows:
                f = row.split()
                labels.append(f[col["_atom_site_label"]])
                symbols.append(f[col.get("_atom_site_type_symbol", col["_atom_site_label"])])
                positions.append([_cif_number(f[col["_atom_site_fract_" + a]]) for a in "xyz"])
                if "_atom_site_occupancy" in col:
                    occupancy.append(_cif_number(f[col["_atom_site_occupancy"]]))
        if any(h in heads for h in ("_space_group_symop_operation_xyz", "_symmetry_equiv_pos_as_xyz")):
            nsym = len(rows)
    return {"format": "cif", "cell_kind": "parameters", "cell": cell, "pbc": None,
            "space_group": {"name": tags.get("_symmetry_space_group_name_H-M"),
                            "number": tags.get("_symmetry_Int_Tables_number"), "symops": nsym},
            "labels": labels, "symbols": symbols, "position_kind": "fractional", "positions": positions,
            "occupancy": occupancy, "comments": comments}


def parse_xyz(text):
    """plain xyz and extxyz (first frame): cell vectors and pbc from the comment line, Cartesian rows."""
    lines = text.splitlines()
    n = int(lines[0].split()[0])
    comment = lines[1]
    cell, pbc = None, None
    m = re.search(r'Lattice="([^"]*)"', comment, re.I)
    if m:
        cell = [float(x) for x in m.group(1).split()]
    m = re.search(r'pbc="([^"]*)"', comment, re.I)
    if m:
        pbc = [t.upper() in ("T", "TRUE", "1") for t in m.group(1).split()]
    symbols, positions = [], []
    for ln in lines[2:2 + n]:
        f = ln.split()
        symbols.append(f[0])
        positions.append([float(x) for x in f[1:4]])
    return {"format": "xyz", "cell_kind": "vectors", "cell": cell, "pbc": pbc, "symbols": symbols,
            "position_kind": "cartesian", "positions": positions, "comment": comment}


def parse_structure(name, text):
    if name.lower().endswith(".cif"):
        return parse_cif(text)
    return parse_xyz(text)


# ---------------------------------------------------------------- staging and the child

def _stage_input(case, ctx):
    """Copy the case's input into <work>/in; the corpus is read, never written. Returns (path, guard)."""
    src = case.params["src"]
    dst_dir = ctx.workdir / "in"
    dst_dir.mkdir(parents=True, exist_ok=True)
    guard = None
    if case.source == "corpus":
        I6._require_read_only(ctx.corpus)
        root = Path(os.path.realpath(str(ctx.corpus)))
        source = root / src
        folder = src.split("/")[0]
        guard = (root, [source], [folder])
        before = I6._snapshot(*guard)
        dst = dst_dir / source.name
        shutil.copyfile(str(source), str(dst))
        return dst, (guard, before)
    suite_rel = src[len("suite/"):]
    source = ctx.repo / I6.SUITE / suite_rel
    if not source.is_file():
        source = source.with_name(source.name + ".xz")
    name = source.name[:-3] if source.name.endswith(".xz") else source.name
    dst = dst_dir / name
    if source.name.endswith(".xz"):
        dst.write_bytes(lzma.decompress(source.read_bytes()))
    else:
        shutil.copyfile(str(source), str(dst))
    return dst, None


def child_env(ctx):
    env = dict(ctx.env)
    env["PYTHONPATH"] = str(ctx.repo)
    return env


def _check_mace_file(ctx, env):
    proc = subprocess.run([sys.executable, "-c", "import mace; print(mace.__file__)"], env=env,
                          cwd=str(ctx.workdir), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          timeout=120)
    seen = os.path.realpath(proc.stdout.strip())
    repo = os.path.realpath(str(ctx.repo))
    if proc.returncode != 0 or not seen.startswith(repo + os.sep):
        raise RuntimeError("mace was imported from %r, not from %s (exit %d): %s"
                           % (proc.stdout.strip(), repo, proc.returncode, proc.stderr[-1000:]))
    (ctx.workdir / "mace_path.txt").write_text(seen, encoding="utf-8")


def parse_report(stdout):
    """The --json report: the whole stdout, or from the first line that opens an object."""
    import json
    try:
        return json.loads(stdout)
    except ValueError:
        pass
    lines = stdout.splitlines()
    for n, ln in enumerate(lines):
        if ln.startswith("{"):
            try:
                return json.loads("\n".join(lines[n:]))
            except ValueError:
                continue
    return None


def check_springs_bound(report):
    """A frozen springs result must not be one the time limit cut short."""
    for att in report.get("attempts") or []:
        if att.get("method") == "springs" and att.get("status") == "ok":
            if not att.get("converged") and att.get("steps") not in STEP_LIMIT_COUNTS:
                raise RuntimeError("springs stopped at %r steps without converging (time limit?): "
                                   "the result would depend on the machine" % (att.get("steps"),))
            return
    raise RuntimeError("no successful springs attempt in the report")


# ---------------------------------------------------------------- produce

def produce(case, ctx):
    import json
    kind = case.params["kind"]
    table = path_table(ctx)
    infile, guard = _stage_input(case, ctx)
    env = child_env(ctx)
    _check_mace_file(ctx, env)
    outdir = ctx.workdir / "out"
    argv = argv_for(kind, "in/" + infile.name, "out")
    proc = subprocess.run([sys.executable, str(ctx.repo / "mace_cli"), *argv], env=env, cwd=str(ctx.workdir),
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=TIMEOUT - 60)
    (ctx.workdir / "child.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr, encoding="utf-8")
    if guard is not None and I6._snapshot(*guard[0]) != guard[1]:
        raise RuntimeError("the corpus changed during the case (a write through a link or into test/)")
    report = parse_report(proc.stdout)
    if report is None:
        raise RuntimeError("no --json report on stdout (exit %d): %s" % (proc.returncode, proc.stderr[-1500:]))
    if kind == "preopt":
        check_springs_bound(report)
    arts = {"report.json": normalize_json(report, table), "rc.json": {"rc": proc.returncode}}
    names = sorted(p.relative_to(outdir).as_posix() for p in outdir.rglob("*") if p.is_file()) \
        if outdir.is_dir() else []
    arts["files.json"] = names
    used = {"report", "files", "rc"}
    for rel in names:
        stem = re.sub(r"[^A-Za-z0-9_.-]", "_", rel)
        art = stem if stem.endswith(".json") else stem + ".json"
        if art in arts or stem in used:
            raise RuntimeError("two written files map to the artifact %s" % art)
        low = rel.lower()
        path = outdir / rel
        if low.endswith(BINARY_SUFFIXES):
            continue
        text = path.read_text(encoding="utf-8")
        if low.endswith(STRUCTURE_SUFFIXES):
            arts[art] = normalize_json(parse_structure(rel, strip_paths(text, table)), table)
        elif low.endswith(".json"):
            arts[art] = normalize_json(json.loads(text), table)
        else:
            arts[art] = mask_signed_zero(strip_paths(text, table))
    return arts
