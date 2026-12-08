#!/usr/bin/env python3
"""A stub CRYSTAL for the container test clusters: installed as Pcrystal (and Pproperties) under
``$EBROOTCRYSTAL/bin/`` in their images, it replays a real CRYSTAL23 output of the repository's example suite instead
of computing anything.

Run as the job script runs Pcrystal (``mpirun ... "$EBROOTCRYSTAL/bin/Pcrystal" >& "$DIR/${JOB}.out"`` in the
scratch folder holding the deck as ``INPUT``), it:
* reads the deck (``INPUT``, or the path given) and picks the output by its calculation type: a deck with OPTGEOM
  replays the diamond optimization, any other 3D CRYSTAL deck the diamond single point
  (examples/suite/2-dense-3d/diamond/{OPT,SP}); a deck of another type or dimensionality, a missing or empty deck,
  and every Pproperties run exit 2 with a message on stderr and nothing on stdout;
* writes that output, decompressed with lzma, byte for byte to stdout;
* writes ``fort.9`` in the working folder when the replayed run converged an SCF (CRYSTAL writes the wave function at
  the end of the SCF) and ``fort.34`` when that output reports it ("INFORMATION **** fort.34 **** GEOMETRY OUTPUT
  FILE"); both are short placeholders, not a wave function or a geometry;
* appends what it did and every SLURM variable a MACE job script reads (the scheduler compatibility block's names)
  to ``$MACE_STUB_LOG``, default ``stub_crystal.log`` in ``$SLURM_SUBMIT_DIR`` (else the working folder), never to
  the output.
Stdlib only; the repository is found from this file (``MACE_STUB_ROOT`` overrides it).
"""
import argparse
import lzma
import os
import sys
import time
from pathlib import Path

# the variables of the scheduler compatibility block (mace.submission.scheduler.compat.MAPPED, CODES K3)
MAPPED = ("SLURM_SUBMIT_DIR", "SLURM_JOB_ID", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK", "SLURM_ARRAY_TASK_ID",
          "SLURM_JOB_NAME", "SLURM_ARRAY_JOB_ID")
SUITE = Path("examples") / "suite" / "2-dense-3d" / "diamond"
OUTPUTS = {"SP": SUITE / "SP" / "diamond_sp.out.xz", "OPT": SUITE / "OPT" / "diamond_opt.out.xz"}
# keywords of calculation types the stub has no output for (their blocks would change what CRYSTAL prints)
OTHER_TYPES = ("FREQCALC", "ELASTCON", "ELAPIEZO", "PIEZOCON", "PHOTOELA", "EOS", "QHA", "CPHF", "CPKS",
               "SCANMODE", "TESTPDIM", "TEST")
GEOMETRIES = ("CRYSTAL", "SLAB", "POLYMER", "HELIX", "MOLECULE", "EXTERNAL", "DLVINPUT")
SCF_DONE = b"== SCF ENDED - CONVERGENCE"
FORT34_DONE = b"INFORMATION **** fort.34 **** GEOMETRY OUTPUT FILE"
EXIT_UNKNOWN = 2


class Unknown(Exception):
    pass


def root() -> Path:
    return Path(os.environ.get("MACE_STUB_ROOT") or Path(__file__).resolve().parent.parent.parent)


def calc_type(text: str) -> str:
    """"SP" or "OPT" for a 3D CRYSTAL deck; Unknown otherwise."""
    lines = [l.strip().upper() for l in text.splitlines()]
    words = [l for l in lines if l]
    if len(lines) < 2 or not words:
        raise Unknown("the deck is empty or has no geometry line")
    geometry = lines[1]
    if geometry not in GEOMETRIES:
        raise Unknown(f"line 2 of the deck is {lines[1][:40]!r}, not a CRYSTAL geometry keyword")
    if geometry != "CRYSTAL":
        raise Unknown(f"no recorded output for a {geometry} deck (the replayed runs are 3D CRYSTAL)")
    other = [w for w in OTHER_TYPES if w in words]
    if other:
        raise Unknown(f"no recorded output for a {other[0]} run")
    return "OPT" if "OPTGEOM" in words else "SP"


def log(lines) -> None:
    path = os.environ.get("MACE_STUB_LOG") or os.path.join(os.environ.get("SLURM_SUBMIT_DIR") or os.getcwd(),
                                                            "stub_crystal.log")
    try:
        with open(path, "a") as fh:
            fh.write("".join(line + "\n" for line in lines))
    except OSError as exc:
        sys.stderr.write(f"stub_crystal: cannot write the log {path}: {exc}\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="stub_crystal", description=__doc__.split("\n\n")[0])
    ap.add_argument("--program", default=Path(sys.argv[0]).name,
                    help="the CRYSTAL program this stub stands for (default: the name it was called by)")
    ap.add_argument("deck", nargs="?", default="INPUT", help="the deck (default: INPUT in the working folder)")
    args = ap.parse_args(argv)
    head = [f"stub_crystal {time.strftime('%Y-%m-%d %H:%M:%S')} program={args.program} cwd={os.getcwd()} "
            f"deck={args.deck}"]
    head += [f"{name}={os.environ[name]}" if name in os.environ else f"{name} (unset)" for name in MAPPED]
    try:
        if args.program == "Pproperties":
            raise Unknown("no recorded Pproperties output: the stub replays Pcrystal SP and OPT runs only")
        try:
            text = Path(args.deck).read_text(errors="replace")
        except OSError as exc:
            raise Unknown(f"cannot read the deck {args.deck} ({exc.strerror or exc}); the job script stages it "
                          "as INPUT") from None
        kind = calc_type(text)
    except Unknown as exc:
        log(head + [f"refused: {exc}"])
        sys.stderr.write(f"stub_crystal: {exc}\n")
        return EXIT_UNKNOWN
    source = root() / OUTPUTS[kind]
    data = lzma.decompress(source.read_bytes())
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()
    wrote = []
    if SCF_DONE in data:
        Path("fort.9").write_bytes(b"stub_crystal: placeholder fort.9, not a wave function\n")
        wrote.append("fort.9")
    if FORT34_DONE in data:
        Path("fort.34").write_bytes(b"stub_crystal: placeholder fort.34, not a geometry\n")
        wrote.append("fort.34")
    log(head + [f"replayed calc={kind} output={OUTPUTS[kind].as_posix()} bytes={len(data)} "
                f"wrote={','.join(wrote) or 'none'}"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
