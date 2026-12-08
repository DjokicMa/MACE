"""LAMMPS's recovery table (contracts/LAMMPS.md LK31): ``LammpsBackend.recovery_handlers()``.

``WALLTIME_HARD`` of a minimization (once): the last complete frame of ``<job>.lammpstrj`` (``read.dump_frames``;
from the run directory ``.<job>.scratch`` names, LC7, else from the run folder) becomes the new ``<job>.data``: the
old data text with only the periodic box lines taken from the frame (``read._dump_box``, the Howto_triclinic rule)
and the ``Atoms # full`` rows' ``x y z`` as dumped with the image flags ``ix iy iz`` appended; every other line
stays byte-identical, and the same ``<job>.lmp`` reads it. On a non-periodic axis (the sidecar's ``periodicity``)
the input's own ``lo hi`` line is kept, since LAMMPS ``read_data`` needs the atoms of a non-periodic dimension
inside it (doc read_data); a frame that left it is a stop. ``<job>.{lmp,data,log,screen,lammpstrj}`` become
``.prev<N>`` first, and the killed attempt's log, screen output and dump in the run directory are copied to the
same ``.prev<N>`` names; the dispatcher removes the run directory afterwards. A single point or MD run that ran out
of time asks for a longer walltime; every other class is never retried in 1.1.7 (LK31).
"""
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List

CODE = "lammps"
SUFFIXES = (".lmp", ".data", ".log", ".screen", ".lammpstrj")
RUN_DIR_FILES = (".log", ".screen", ".lammpstrj")
WALLTIME_STOP = "raise the walltime (mace submit --walltime) and resubmit"
STOPS = {
    "INPUT_ERROR": "LAMMPS refused the input: correct it and submit it again",
    "BOND_MISSING": "a bond broke (Bond atoms missing): a smaller timestep or another force field is the user's choice",
    "LOST_ATOMS": "atoms were lost: a smaller timestep or another force field is the user's choice",
    "MEMORY": "the run ran out of memory: raise the memory or the node count in the job script and resubmit",
    "CRASHED": "LAMMPS crashed: read its log and screen output",
    "MIN_MAXITER": "the minimization reached its iteration limit: raise it and submit again",
    "MIN_STOPPED": "the minimization stopped: read its log",
    "MIN_LINESEARCH": "the line search failed: read its log",
    "UNKNOWN_END": "the run ended without a verdict: read its log",
    "no_output": "the job wrote no output: read its SLURM log (<job>-<id>.o)",
}
_MINIMIZE = re.compile(r"(?m)^[ \t]*minimize[ \t]+\S")
_AXES = (("xlo", "xhi"), ("ylo", "yhi"), ("zlo", "zhi"))


def _new_data(text: str, frame: Dict, pbc):
    """(the data text with the frame's box on the periodic axes and its positions, None), or (None, a stop)."""
    from mace.codes.lammps.write import _fmt
    box = frame["box"]
    atoms = frame["atoms"]
    lines = text.split("\n")
    out: List[str] = []
    keep_lo_hi = {}
    i = 0
    while i < len(lines):
        line = lines[i]
        tokens = line.split("#")[0].split()
        if len(tokens) == 4 and tuple(tokens[2:]) in _AXES:
            axis = _AXES.index(tuple(tokens[2:]))
            if pbc[axis]:
                lo, hi = tokens[2:]
                line = "%s %s %s %s" % (_fmt(box[lo]), _fmt(box[hi]), lo, hi)
            else:
                keep_lo_hi[axis] = (float(tokens[0]), float(tokens[1]))
        elif len(tokens) == 6 and tokens[3:] == ["xy", "xz", "yz"]:
            line = "%s %s %s xy xz yz" % (_fmt(box["xy"]), _fmt(box["xz"]), _fmt(box["yz"]))
        elif tokens[:1] == ["Velocities"]:
            return None, "the data file has a Velocities section: restart it by hand"
        elif tokens[:1] == ["Atoms"]:
            out.append(line)
            i += 1
            while i < len(lines) and not lines[i].strip():
                out.append(lines[i])
                i += 1
            while i < len(lines) and lines[i].strip():
                t = lines[i].split("#")[0].split()
                a = atoms.get(int(t[0]))
                if a is None or not all(k in a for k in ("x", "y", "z", "ix", "iy", "iz")):
                    return None, "the saved frame has no position or image flags of atom %s" % t[0]
                for axis, (lo, hi) in keep_lo_hi.items():
                    v = float(a["xyz"[axis]])
                    if not lo <= v <= hi:
                        return None, "the minimization left its non-periodic box: restart it by hand"
                out.append(" ".join(t[:4] + [a["x"], a["y"], a["z"], a["ix"], a["iy"], a["iz"]]))
                i += 1
            continue
        out.append(line)
        i += 1
    return "\n".join(out), None


def _walltime(run, facts, attempt, *, options):
    from mace.codes import recovery_table as rt
    from mace.codes.lammps import read
    work, job = Path(run.work_dir), run.job_name
    lmp, data = work / (job + ".lmp"), work / (job + ".data")
    lmp_text = lmp.read_text()
    if not _MINIMIZE.search(lmp_text):
        return rt.CodeRecovery(stop=WALLTIME_STOP)
    notes: List[str] = []
    script = work / (job + ".sh")
    try:
        from mace.submission.local_run import NO_SCRATCH_LINE
        in_place = script.is_file() and NO_SCRATCH_LINE in script.read_text(errors="replace").splitlines()
    except OSError:
        in_place = False
    run_dir = None if in_place else rt.scratch_run_dir(work, job, notes)
    dump = run_dir / (job + ".lammpstrj") if run_dir is not None and (run_dir / (job + ".lammpstrj")).is_file() \
        else work / (job + ".lammpstrj")
    frames = read.dump_frames(dump.read_text(errors="replace")) if dump.is_file() else []
    if not frames:
        return rt.CodeRecovery(stop="no saved minimization frame to restart from")
    frame = frames[-1]
    try:
        pbc = read.Frame(read.sidecar_of(lmp)).pbc
    except (ValueError, KeyError) as e:
        return rt.CodeRecovery(stop="the run record cannot be read: %s" % e)
    new, stop = _new_data(data.read_text(), frame, pbc)
    if stop is not None:
        return rt.CodeRecovery(stop=stop)
    n = rt.prev_index(work, job, SUFFIXES)
    rt.rename_prev(work, job, SUFFIXES, n)
    if run_dir is not None:
        for suffix in RUN_DIR_FILES:
            src = run_dir / (job + suffix)
            if src.is_file():
                shutil.copyfile(src, work / (job + suffix + ".prev%d" % n))
    data.write_text(new)
    lmp.write_text(lmp_text)
    b = frame["box"]
    entry = {"attempt": attempt, "class": facts.error_class or "WALLTIME_HARD", "action": "frame_restart",
             "from": dump.name + ".prev%d" % n if dump.parent == work else str(dump), "prev": n,
             "timestep": frame["timestep"], "box": {k: b[k] for k in sorted(b)}}
    if notes:
        entry["notes"] = notes
    rt.record(work / (job + ".mace.json"), CODE, entry)
    return rt.CodeRecovery(input=lmp, change=entry, remove=(run_dir,) if run_dir is not None else (), prev=n)


def _table():
    # the rows, built when the table is asked for: importing this module loads only the standard library
    # (CODES §1 L6; mace.codes.recovery_table is not a module a code package loads at import)
    from mace.codes import recovery_table as rt
    return (
        rt.CodeHandler("lammps_frame_restart", ("WALLTIME_HARD",), 1,
                       "the minimization goes on from its last saved frame, once", _walltime),
    )


def handlers() -> Dict[str, Any]:
    return {cls: h for h in _table() for cls in h.classes}
