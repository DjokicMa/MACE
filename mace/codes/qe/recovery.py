"""Quantum ESPRESSO's recovery table (contracts/QE.md Q13): ``QEBackend.recovery_handlers()``.

Each handler edits the ``.pwi`` text (Q13's changes only, plus the new geometry; never a re-render through
``write.py``), renames ``<job>.{pwi,pwo,xml}`` to ``.prev<N>`` (QE.md Q1) and writes the new ``<job>.pwi``:

- ``SCF_NOT_CONVERGED`` (once): ``mixing_beta`` = min(the input's value, 0.3) in ``&ELECTRONS``; the input's value
  defaults to INPUT_PW's 0.7 (``mixing_beta`` "Default: 0.7D0", ``schema.py``); ``electron_maxstep`` is never
  touched (X9).
- ``DIAG_FAILED`` (once): ``diagonalization = 'cg'``.
- ``OPT_MAXSTEP``, ``OPT_BFGS_FAILED`` (twice for the row) and ``WALLTIME_CLEAN``, ``WALLTIME_HARD`` of a relax
  (twice): the last geometry (``read._Run(out).geometry()``: the XML, else the last stdout cards) as
  ``ATOMIC_POSITIONS crystal`` (``.15g``) with each atom's label and ``if_pos`` columns kept by index, and for a
  vc-relax ``CELL_PARAMETERS angstrom`` (an ``ibrav`` input becomes ``ibrav = 0``); the run directory a walltime
  kill leaves (``.<job>.scratch``) is removed afterwards by the dispatcher.
- A single point that ran out of time asks for a longer walltime; ``INPUT_ERROR``, ``PSEUDO_CHANGED``, ``MEMORY``,
  ``EXX_NOT_CONVERGED``, ``UNKNOWN_END`` and ``no_output`` are never retried (Q13).
"""
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

CODE = "qe"
SUFFIXES = (".pwi", ".pwo", ".xml")
MIXING_BETA_DEFAULT = 0.7          # INPUT_PW mixing_beta "Default: 0.7D0" (schema.py)
WALLTIME_STOP = "raise the walltime (mace submit --walltime) and resubmit"
STOPS = {
    "INPUT_ERROR": "pw.x refused the input: correct it and submit it again",
    "PSEUDO_CHANGED": "a pseudopotential file changed since the input was written: write the input again",
    "MEMORY": "the run ran out of memory: raise the memory or the node count in the job script and resubmit",
    "EXX_NOT_CONVERGED": "MACE has no automatic fix for an EXX loop that does not converge in this release",
    "UNKNOWN_END": "the run ended without a verdict: read its output",
    "no_output": "the job wrote no output: read its SLURM log (<job>-<id>.o)",
}
_CARDS = ("ATOMIC_SPECIES", "ATOMIC_POSITIONS", "K_POINTS", "CELL_PARAMETERS", "OCCUPATIONS", "CONSTRAINTS",
          "ATOMIC_FORCES", "ADDITIONAL_K_POINTS", "SOLVENTS", "HUBBARD", "ATOMIC_VELOCITIES")
_CELL_KEYS = re.compile(r"^\s*(celldm\s*\(\s*\d\s*\)|a|b|c|cosab|cosac|cosbc)\s*=", re.I)


# --- the input text -------------------------------------------------------------------------------------------------

def _block(text: str, name: str):
    """(start, end) of the namelist ``&name`` ... ``/`` lines, or None."""
    m = re.search(r"(?im)^[ \t]*&%s\b.*?^[ \t]*/[ \t]*$" % name, text, re.S)
    return (m.start(), m.end()) if m else None


def _get(text: str, name: str, key: str) -> Optional[str]:
    span = _block(text, name)
    if span is None:
        return None
    m = re.search(r"(?im)(?:^|,)[ \t]*%s[ \t]*=[ \t]*([^,\n!]+)" % re.escape(key), text[span[0]:span[1]])
    return m.group(1).strip() if m else None


def _set(text: str, name: str, key: str, value: str) -> str:
    """``key = value`` in namelist ``name``: the value replaced in place, else a line inserted before its ``/``
    (the namelist appended after ``&SYSTEM`` when the input has none)."""
    span = _block(text, name)
    if span is None:
        sys_span = _block(text, "system")
        at = sys_span[1] if sys_span else 0
        return text[:at] + "\n&%s\n  %s = %s\n/" % (name.upper(), key, value) + text[at:]
    body = text[span[0]:span[1]]
    m = re.search(r"(?im)((?:^|,)[ \t]*%s[ \t]*=[ \t]*)([^,\n!]+?)([ \t]*(?=,|!|$))" % re.escape(key), body)
    if m:
        body = body[:m.start(2)] + value + body[m.end(2):]
    else:
        close = body.rstrip().rfind("\n")
        body = body[:close + 1] + "  %s = %s\n" % (key, value) + body[close + 1:]
    return text[:span[0]] + body + text[span[1]:]


def _number(text: Optional[str]) -> Optional[float]:
    if text is None:
        return None
    try:
        return float(text.strip().lower().replace("d", "e"))
    except ValueError:
        return None


def _word(text: Optional[str]) -> Optional[str]:
    return text.strip().strip("'\"").strip().lower() if text else None


def _card(lines: List[str], name: str):
    """(header index, end index) of card ``name``, or None."""
    at = next((i for i, l in enumerate(lines) if l.strip().upper().startswith(name)), None)
    if at is None:
        return None
    end = at + 1
    while end < len(lines) and not any(lines[end].strip().upper().startswith(c) for c in _CARDS) \
            and not lines[end].strip().startswith("&"):
        end += 1
    while end > at + 1 and not lines[end - 1].strip():
        end -= 1
    return at, end


def _inv3(m):
    a, b, c = m
    det = (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
           + a[2] * (b[0] * c[1] - b[1] * c[0]))
    if abs(det) < 1e-12:
        raise ValueError("the cell is singular")
    return [[(b[1] * c[2] - b[2] * c[1]) / det, (a[2] * c[1] - a[1] * c[2]) / det, (a[1] * b[2] - a[2] * b[1]) / det],
            [(b[2] * c[0] - b[0] * c[2]) / det, (a[0] * c[2] - a[2] * c[0]) / det, (a[2] * b[0] - a[0] * b[2]) / det],
            [(b[0] * c[1] - b[1] * c[0]) / det, (a[1] * c[0] - a[0] * c[1]) / det, (a[0] * b[1] - a[1] * b[0]) / det]]


# --- the handlers ---------------------------------------------------------------------------------------------------

def _paths(run):
    work = Path(run.work_dir)
    return work, work / (run.job_name + ".pwi"), work / (run.job_name + ".pwo")


def _finish(run, cls: str, attempt: int, action: str, new_text: str, change: Dict[str, Any], remove=()):
    """Rename the attempt's files to .prev<N>, write the new input, record the change in the sidecar."""
    from mace.codes import recovery_table as rt
    work, inp, _ = _paths(run)
    n = rt.prev_index(work, run.job_name, SUFFIXES)
    rt.rename_prev(work, run.job_name, SUFFIXES, n)
    inp.write_text(new_text)
    entry = dict(change, attempt=attempt, action=action, prev=n, **{"class": cls, "from": inp.name + ".prev%d" % n})
    rt.record(work / (run.job_name + ".mace.json"), CODE, entry)
    return rt.CodeRecovery(input=inp, change=entry, remove=tuple(remove), prev=n)


def _scf(run, facts, attempt, *, options):
    from mace.codes import recovery_table as rt
    _, inp, _ = _paths(run)
    text = inp.read_text()
    current = _number(_get(text, "electrons", "mixing_beta"))
    current = MIXING_BETA_DEFAULT if current is None else current
    target = float(options.get("mixing_beta", 0.3))
    if current <= target:
        return rt.CodeRecovery(stop="mixing_beta is already %g: MACE has no further automatic fix for this SCF"
                                    % current)
    from mace.codes.qe.write import _value_text
    new = _set(text, "electrons", "mixing_beta", _value_text(target))
    return _finish(run, facts.error_class or "SCF_NOT_CONVERGED", attempt, "mixing_beta", new,
                   {"mixing_beta": [current, target]})


def _diag(run, facts, attempt, *, options):
    from mace.codes import recovery_table as rt
    _, inp, _ = _paths(run)
    text = inp.read_text()
    want = str(options.get("diagonalization", "cg"))
    current = _word(_get(text, "electrons", "diagonalization")) or "david"
    if current == want.lower():
        return rt.CodeRecovery(stop="diagonalization is already '%s': MACE has no further automatic fix" % current)
    from mace.codes.qe.write import _value_text
    new = _set(text, "electrons", "diagonalization", _value_text(want))
    return _finish(run, facts.error_class or "DIAG_FAILED", attempt, "diagonalization", new,
                   {"diagonalization": [current, want]})


def _geometry_text(text: str, out: Path) -> Any:
    """(new input text, change) from the last geometry of ``out``, or a stop string."""
    from mace.codes.qe import read
    from mace.codes.qe.write import _coord
    calc = _word(_get(text, "control", "calculation")) or "scf"
    vc = calc == "vc-relax"
    if vc and _word(_get(text, "cell", "cell_dofree")) == "ibrav":
        return "a restart of an ibrav-constrained vc-relax is not automatic"
    r = read._Run(out)
    if r.root is None and not any(l.startswith("ATOMIC_POSITIONS") for l in r.text.splitlines()):
        return "the run wrote no geometry to restart from"
    geo = r.geometry()
    if geo is None:
        return "the run wrote no geometry to restart from"
    _labels, pos, cell, _ = geo
    lines = text.splitlines()
    span = _card(lines, "ATOMIC_POSITIONS")
    if span is None:
        return "the input has no ATOMIC_POSITIONS card"
    old = [l.split() for l in lines[span[0] + 1:span[1]] if l.strip()]
    if len(old) != len(pos):
        return "the output has %d atoms and the input %d: restart it by hand" % (len(pos), len(old))
    inv = _inv3(cell)
    rows = []
    for words, p in zip(old, pos):
        frac = [sum(p[k] * inv[k][j] for k in range(3)) for j in range(3)]
        rows.append("  " + " ".join([words[0]] + [_coord(x) for x in frac] + words[4:]))
    lines[span[0]:span[1]] = ["ATOMIC_POSITIONS crystal"] + rows
    change: Dict[str, Any] = {"geometry": "last" if r.root is None else "xml", "calculation": calc}
    if vc:
        cell_rows = ["  " + " ".join(_coord(x) for x in row) for row in cell]
        cspan = _card(lines, "CELL_PARAMETERS")
        if cspan is not None:
            lines[cspan[0]:cspan[1]] = ["CELL_PARAMETERS angstrom"] + cell_rows
        else:
            at = _card(lines, "ATOMIC_POSITIONS")[0]
            lines[at:at] = ["CELL_PARAMETERS angstrom"] + cell_rows
        new = "\n".join(lines) + ("\n" if text.endswith("\n") else "")
        ibrav = _get(new, "system", "ibrav")
        if ibrav is not None and _number(ibrav) not in (0.0, None):
            new = _set(new, "system", "ibrav", "0")
            s, e = _block(new, "system")
            body = "\n".join(l for l in new[s:e].split("\n") if not _CELL_KEYS.match(l))
            new = new[:s] + body + new[e:]
            change["ibrav"] = [ibrav, 0]
        return new, change
    return "\n".join(lines) + ("\n" if text.endswith("\n") else ""), change


def _restart(action):
    def fn(run, facts, attempt, *, options):
        from mace.codes import recovery_table as rt
        work, inp, out = _paths(run)
        text = inp.read_text()
        calc = _word(_get(text, "control", "calculation")) or "scf"
        walltime = (facts.error_class or "").startswith("WALLTIME")
        if calc not in ("relax", "vc-relax"):
            return rt.CodeRecovery(stop=WALLTIME_STOP if walltime else "only a relax restarts from its geometry")
        got = _geometry_text(text, out)
        if isinstance(got, str):
            return rt.CodeRecovery(stop=got)
        new, change = got
        notes: List[str] = []
        remove = ()
        if walltime:
            found = rt.scratch_run_dir(work, run.job_name, notes)
            remove = (found,) if found is not None else ()
        if notes:
            change["notes"] = notes
        return _finish(run, facts.error_class or action, attempt, action, new, change, remove)
    return fn


def _table():
    # the rows, built when the table is asked for: importing this module loads only the standard library
    # (CODES §1 L6; mace.codes.recovery_table is not a module a code package loads at import)
    from mace.codes import recovery_table as rt
    return (
        rt.CodeHandler("qe_mixing", ("SCF_NOT_CONVERGED",), 1, "a smaller mixing_beta ({mixing_beta:g} at most), once",
                       _scf, {"mixing_beta": 0.3}),
        rt.CodeHandler("qe_cg", ("DIAG_FAILED",), 1, "diagonalization = '{diagonalization}', once", _diag,
                       {"diagonalization": "cg"}),
        rt.CodeHandler("qe_relax_restart", ("OPT_MAXSTEP", "OPT_BFGS_FAILED"), 2,
                       "a new relax from the last geometry, at most twice", _restart("relax_restart")),
        rt.CodeHandler("qe_walltime_restart", ("WALLTIME_CLEAN", "WALLTIME_HARD"), 2,
                       "the relax goes on from its last geometry, at most twice", _restart("walltime_restart")),
    )


def handlers() -> Dict[str, Any]:
    return {cls: h for h in _table() for cls in h.classes}
