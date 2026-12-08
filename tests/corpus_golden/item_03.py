"""Golden item 3: the d3 decks `mace opt2d3` writes from an SCF output.

Parents: every *.out directly in test/OPT and test/SP that has a .f9 beside it
(corpus) and the 13 example-suite OPT/SP outputs (repo). Fourteen variants each:
BAND in four k-path modes (default, seekpath config, labels config, static path
with seekpath blocked), DOSS, TRANSPORT at three k presets, CHARGE+POTENTIAL,
ORBITALS, COOP (bonding populations, the default interactions) and CHARGE with
the difference density (two decks: the SCF density's and PATO's), XFAC (the
generated reflections) and POTENTIAL as a 2D map (POTM, a plane in fractional units). The wavefunction is a placeholder (opt2d3 only needs the file to
exist; checked once against real .f9 files when this item was written). SPOLBP
has one case per example-suite pair (each SPOLBP folder's two SP outputs: the
reference is the one named *_ref or *_l0, as build_suite.py names them), with
--reference and a placeholder wavefunction beside both outputs. A
non-zero exit is a result, recorded in files.json with the last stderr and
stdout lines.
"""
import json
import lzma
import os
import shutil
import subprocess
import sys

from corpus_golden.run import Case, case_id_from_path, check_child

ITEM = 3
TITLE = ("out -> d3 (BAND k-path modes, DOSS, TRANSPORT presets, CHARGE+POTENTIAL, ORBITALS, COOP, CHARGE difference, "
         "XFAC, POTM, SPOLBP)")
MASKS = ()
ENV = {"MACE_FOLDER_SETTINGS": "none"}
TIMEOUT = 300
CORPUS = True

_CFG = "mace/codes/crystal/d3/example_configs/"
VARIANTS = {
    "BAND_auto": ["-t", "BAND"],
    "BAND_seekpath": ["-t", "BAND", "-c", _CFG + "band_auto_everything.json"],
    "BAND_labels": ["-t", "BAND", "-c", _CFG + "band_high_symmetry.json"],
    "BAND_static": ["-t", "BAND", "--static-kpath"],
    "DOSS": ["-t", "DOSS"],
    "TRANSPORT_screening": ["-t", "TRANSPORT", "--transport-k", "screening"],
    "TRANSPORT_standard": ["-t", "TRANSPORT", "--transport-k", "standard"],
    "TRANSPORT_fine": ["-t", "TRANSPORT", "--transport-k", "fine"],
    "CHARGE+POTENTIAL": ["-t", "CHARGE+POTENTIAL"],
    "ORBITALS": ["-t", "ORBITALS"],
    "COOP": ["-t", "COOP"],
    "CHARGE_difference": ["-t", "CHARGE", "-c", _CFG + "charge_density_difference.json"],
    "XFAC": ["-t", "XFAC"],
    "POTENTIAL_potm": ["-t", "POTENTIAL", "-c", _CFG + "potential_map.json"],
}

# COOP's default interactions are the structure's bonded pairs, read with ASE (d3_coop.bonded_pairs)
NEEDS = {"COOP": ("ase",)}

# the static HPKOT path is written only when seekpath is missing (d3_kpoints.py)
_BLOCKED = ("import sys, runpy; sys.modules['seekpath'] = None; sys.path.insert(0, sys.argv[1]); "
            "sys.argv = sys.argv[2:]; runpy.run_path(sys.argv[0], run_name='__main__')")


def cases(ctx):
    out = []
    parents = []
    if ctx.corpus is not None:
        for sub in ("OPT", "SP"):
            for p in sorted((ctx.corpus / sub).glob("*.out")):
                if p.with_suffix(".f9").is_file():
                    parents.append(("corpus", "%s/%s" % (sub, p.name), "%s/%s" % (sub, p.name)))
    suite = ctx.repo / "examples" / "suite"
    for p in sorted(suite.glob("*/*/*/*.out.xz")):
        if p.parent.name in ("OPT", "SP"):
            rel = "suite/" + str(p.relative_to(suite))[:-3]
            parents.append(("repo", rel, str(p.relative_to(ctx.repo))))
    for source, rel, src in parents:
        for variant in VARIANTS:
            out.append(Case(case_id_from_path(rel, variant), source,
                            {"src": src, "variant": variant}, NEEDS.get(variant, ())))
    for folder in sorted(suite.glob("*/*/SPOLBP")):
        outs = sorted(folder.glob("*_sp.out.xz"))
        refs = [p for p in outs if p.name[:-len("_sp.out.xz")].endswith(("_ref", "_l0"))]
        if len(outs) == 2 and len(refs) == 1:
            p = outs[0] if outs[1] == refs[0] else outs[1]
            rel = "suite/" + str(p.relative_to(suite))[:-3]
            out.append(Case(case_id_from_path(rel, "SPOLBP"), "repo",
                            {"src": str(p.relative_to(ctx.repo)), "variant": "SPOLBP",
                             "ref": str(refs[0].relative_to(ctx.repo))}))
    return out


def _stage(srcpath, workdir):
    """Copy the SCF output (and its .d12) into workdir with a placeholder wavefunction; returns the stem."""
    stem = srcpath.name
    stem = stem[:-7] if stem.endswith(".out.xz") else stem[:-4]
    out_file = workdir / (stem + ".out")
    if srcpath.name.endswith(".xz"):
        with lzma.open(srcpath, "rb") as fin, open(out_file, "wb") as fout:
            shutil.copyfileobj(fin, fout)
    else:
        shutil.copyfile(srcpath, out_file)
    d12 = srcpath.parent / (stem + ".d12")
    if d12.is_file():
        shutil.copyfile(d12, workdir / (stem + ".d12"))
    (workdir / (stem + ".f9")).write_text("fort9 placeholder\n")
    return stem


def produce(case, ctx):
    src = case.params["src"]
    variant = case.params["variant"]
    srcpath = (ctx.corpus / src) if case.source == "corpus" else (ctx.repo / src)
    stem = _stage(srcpath, ctx.workdir)
    args = []
    if variant == "SPOLBP":
        args = ["-t", "SPOLBP", "--reference", _stage(ctx.repo / case.params["ref"], ctx.workdir) + ".out"]
    for a in VARIANTS.get(variant, ()):
        args.append(str(ctx.repo / a) if a.endswith(".json") else a)
    cli = str(ctx.repo / "mace_cli")
    tail = ["--no-banner", "opt2d3", "-i", stem + ".out", "--non-interactive", "-o", "out"] + args
    if variant == "BAND_static":
        cmd = [sys.executable, "-c", _BLOCKED, str(ctx.repo), cli] + tail
    else:
        cmd = [sys.executable, cli] + tail
    proc = check_child(subprocess.run(cmd, cwd=str(ctx.workdir), env=dict(os.environ), stdin=subprocess.DEVNULL,
                                      capture_output=True, text=True, timeout=TIMEOUT), "mace opt2d3")
    outdir = ctx.workdir / "out"
    names = sorted(p.name for p in outdir.iterdir()) if outdir.is_dir() else []
    arts = {}
    decks = [n for n in names if n.endswith(".d3")]
    for i, n in enumerate(decks, 1):
        arts["deck.d3" if len(decks) == 1 else "deck_%02d.d3" % i] = (outdir / n).read_text(errors="replace")
    # a folder's size is the filesystem's (4096 on ext4, 60 on tmpfs): none, as item_02.written_size
    arts["files.json"] = {"rc": proc.returncode,
                          "written": [[n, None if (outdir / n).is_dir() else (outdir / n).stat().st_size]
                                      for n in names]}
    if proc.returncode:
        # why it refused is part of the result, so a crash and a refusal differ (paths are normalized)
        for key, data, n in (("stderr", proc.stderr, 6), ("stdout_tail", proc.stdout, 3)):
            arts["files.json"][key] = data.rstrip().splitlines()[-n:]
    return arts
