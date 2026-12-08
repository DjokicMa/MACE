"""Golden item 2: the decks `mace opt2d12` writes from an SCF output.

Every SCF parent output (test/OPT, test/SP and the suite's OPT/SP outputs) is
run through `mace opt2d12 --calc-type T --non-interactive` for each of the
eight calculation types, with each type's defaults. The parent's own deck
(beside the output) supplies its settings. A non-zero exit is recorded, not
raised. PHONOPY needs phonopy (`requires`), so those cases run only where it
is installed.
"""
import hashlib
import json
import lzma
import os
import re
import shutil
import subprocess
import sys
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

from corpus_golden.run import Case, case_id_from_path, check_child

ITEM = 2
TITLE = "out -> d12 (SP, OPT, FREQ, ELASTIC, EOS, QHA, CPHF, PHONOPY)"
MASKS = ()
ENV = {"MACE_FOLDER_SETTINGS": "none"}
TIMEOUT = 600
CORPUS = True

CALC_TYPES = ("SP", "OPT", "FREQ", "ELASTIC", "EOS", "QHA", "CPHF", "PHONOPY")
CORPUS_DIRS = ("OPT", "SP")
SUITE = "examples/suite"


def cases(ctx):
    out = []
    for sub in CORPUS_DIRS:
        folder = Path(ctx.corpus) / sub if ctx.corpus else None
        if folder is None or not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.out")):
            rel = sub + "/" + path.name
            for t in CALC_TYPES:
                out.append(Case(case_id_from_path(rel, t), "corpus",
                                {"path": rel, "calc": t, "xz": False},
                                ("phonopy",) if t == "PHONOPY" else ()))
    suite = Path(ctx.repo) / SUITE
    for path in sorted(suite.glob("*/*/*/*.out.xz")):
        rel = path.relative_to(suite).as_posix()
        if path.parent.name not in CORPUS_DIRS:
            continue
        for t in CALC_TYPES:
            out.append(Case(case_id_from_path("suite/" + rel[:-3], t), "repo",
                            {"path": SUITE + "/" + rel, "calc": t, "xz": True},
                            ("phonopy",) if t == "PHONOPY" else ()))
    return out


# Whether a coordinate that is exactly zero prints as "0.000000000000" or
# "-0.000000000000" depends on the numpy/spglib build (numpy 1.26 + spglib 2.6
# vs numpy 2.5 + spglib 2.8 on the same input). The one pinned representation
# is the positive zero, the "-" becoming a space so the column width stays.
_NEG_ZERO = re.compile(r"(?<![\d.])-(0\.0+)(?!\d)")


def _nz(text):
    return _NEG_ZERO.sub(r" \1", text)


_LONG_FLOAT = re.compile(r"(?<![\w.])(-?\d+)\.(\d{10,})(?![\w.])")


def round_floats(text):
    """Every float literal with 10 or more fractional digits, rounded to 9 and kept at its column width.

    The last digits of PHONOPY's displaced coordinates and force constants differ between numpy/BLAS
    builds (about 1e-12), so the .ext hashes and phonopy_disp.yaml are pinned at 9 decimals. The
    residual risk is a value within about 1e-12 of a rounding boundary: it shows as `changed`, so it
    can never hide a change. A negative zero is then fixed by _nz. Integers and floats with fewer
    than 10 decimals are untouched.
    """
    def fix(m):
        whole, frac = m.group(1), m.group(2)
        val = format(Decimal(whole + "." + frac).quantize(Decimal("0.000000001"), rounding=ROUND_HALF_EVEN), "f")
        width = len(m.group(0))
        return val.rjust(width)
    return _nz(_LONG_FLOAT.sub(fix, text))


def written_size(path, ctx):
    """The size files.json records for a written file.

    mace_phonopy.json holds the absolute paths of the parent files, so its size depends on the folder: none.
    phonopy_disp.yaml names the phonopy release in its header ("version: 4.10.0" is one byte longer than
    "version: 4.8.6"), so its size is that of its normalized text (the version masked, as in its artifact); a
    changed displacement set still changes it. Every other file: its size on disk.
    """
    if path.name == "mace_phonopy.json":
        return None
    if path.name == "phonopy_disp.yaml":
        return len(normalize(path.name, path.read_text(encoding="utf-8", errors="replace"), ctx).encode("utf-8"))
    return path.stat().st_size


def produce(case, ctx):
    p = case.params
    if p["xz"]:
        src = Path(ctx.repo) / p["path"]
        stem = src.name[:-len(".out.xz")]
        with lzma.open(src) as fh:
            (ctx.workdir / (stem + ".out")).write_bytes(fh.read())
        deck = src.with_name(stem + ".d12")
        if deck.exists():
            shutil.copyfile(deck, ctx.workdir / (stem + ".d12"))
    else:
        src = Path(ctx.corpus) / p["path"]
        stem = src.name[:-len(".out")]
        shutil.copyfile(src, ctx.workdir / (stem + ".out"))
        deck = src.with_name(stem + ".d12")
        if deck.exists():
            shutil.copyfile(deck, ctx.workdir / (stem + ".d12"))
    cmd = [sys.executable, str(Path(ctx.repo) / "mace_cli"), "--no-banner", "opt2d12",
           "--out-file", stem + ".out", "--calc-type", p["calc"], "--non-interactive",
           "--output-dir", "out"]
    proc = check_child(subprocess.run(cmd, cwd=str(ctx.workdir), env=dict(os.environ), stdin=subprocess.DEVNULL,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600), "mace opt2d12")
    outdir = ctx.workdir / "out"
    files = sorted(f for f in outdir.rglob("*") if f.is_file()) if outdir.is_dir() else []
    written = {f.relative_to(outdir).as_posix(): written_size(f, ctx) for f in files}
    arts = {"files.json": {"rc": proc.returncode, "written": written}}
    if proc.returncode:
        # why it failed is part of the result (paths are normalized)
        for key, data, n in (("stderr", proc.stderr, 6), ("stdout_tail", proc.stdout, 3)):
            arts["files.json"][key] = data.decode("utf-8", errors="replace").rstrip().splitlines()[-n:]
    decks = [f for f in files if f.suffix == ".d12"]
    if p["calc"] != "PHONOPY":
        if len(decks) == 1:
            arts["deck.d12"] = decks[0].read_text(encoding="utf-8", errors="replace")
        else:
            for i, f in enumerate(decks, 1):
                arts["deck_%02d.d12" % i] = f.read_text(encoding="utf-8", errors="replace")
        return arts
    texts = {}
    for f in files:
        if f.suffix in (".d12", ".ext"):
            text = f.read_text(encoding="utf-8", errors="replace")
            for bad in (str(ctx.workdir), str(ctx.repo), os.environ.get("HOME", "")):
                if bad and bad in text:
                    raise RuntimeError("%s contains %s" % (f.name, bad))
            texts[f.relative_to(outdir).as_posix()] = hashlib.sha256(round_floats(text).encode("utf-8")).hexdigest()
    arts["set.json"] = dict(sorted(texts.items()))
    if decks:
        arts["first.d12"] = decks[0].read_text(encoding="utf-8", errors="replace")
    for f in files:
        if f.name == "phonopy_disp.yaml":
            arts["phonopy_disp.yaml"] = round_floats(f.read_text(encoding="utf-8", errors="replace"))
        elif f.name == "mace_phonopy.json":
            arts["mace_phonopy.json"] = json.loads(f.read_text(encoding="utf-8"))
    return arts


def _mask_versions(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "mace_version":
                obj[k] = "@MACE_VERSION@"
            elif k == "phonopy_version":
                obj[k] = "@PHONOPY_VERSION@"
            else:
                _mask_versions(v)
    elif isinstance(obj, list):
        for v in obj:
            _mask_versions(v)


def normalize(name, text, ctx):
    if name == "mace_phonopy.json":
        obj = json.loads(text)
        _mask_versions(obj)
        return json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=False) + "\n"
    if name == "phonopy_disp.yaml":
        text = re.sub(r"(?m)^(phonopy:\n(?:  .*\n)*?  version: ).*$", r"\1@PHONOPY_VERSION@", text)
    if name.endswith((".d12", ".yaml")):
        return _nz(text)
    return text
