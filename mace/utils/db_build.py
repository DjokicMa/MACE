"""Building or updating a materials database from a folder of outputs
(`mace analyze --extract-properties DIR --register --dry-run ...`, and the
GUI's "Create or Update Database from a Folder", which runs that command).
PLAN_analysis C9.

Change detection works only through tracked calculations
(``calculations.output_file``): each successful extraction of a tracked
calculation writes one row of the existing ``files`` table with
``file_type = 'output_extracted'``, the output's size and
``checksum = "mtime_ns=<n>;head_tail_sha1=<sha1 of the first and last
64 KiB>"``. A later run classifies each output as

* ``new``: no calculation, or a calculation with no ``output_extracted`` row;
* ``changed``: the size or the head/tail hash differs (an mtime alone never
  decides: ``cp -p``/``rsync -t`` copies keep it, and a ``touch`` changes
  nothing that matters);
* ``unchanged``;
* ``not tracked (always re-extracted)``: no calculation row and no
  ``--register``;
* ``unreadable``: an OS error, or not a CRYSTAL output;
* ``incomplete``: ``categorize_output_file`` (another code: its own
  classifier) says it is still running or failed: a calculation record has it
  (listed, and extracted as before), or, with ``--register``, the build
  records it as one failed row with its class and message and no values
  (``populate_completed_jobs.record_unfinished_run``);
* ``skipped``: not extracted by a build: MACE's ``X_temp.out`` copy of the run
  whose ``X.out`` is beside it, or a run a build cannot store (the reason says
  why).

A build that stops before its end (a CPU-time limit, a kill, a cancel, a
lost session) loses nothing it committed: each output's rows and its
``output_extracted`` row are written together, per file. The next build with
``--skip-unchanged`` classifies what was done as ``unchanged`` and goes on
with the rest. ``begin_build``/``end_build`` keep a marker beside the
database (``.<name>.building``) from a build's start to its end, so that next
build says it is continuing one that stopped: "Resumed: N of M already done".

Nothing else here writes; the read-only database connection never creates a file.
"""
from __future__ import annotations

import hashlib
import os
import re
import sqlite3
from pathlib import Path
from urllib.parse import quote
from typing import Any, Dict, Iterable, List, Optional, Tuple

EXTRACTED = "output_extracted"
EDGE = 64 * 1024
CLASSES = ("new", "changed", "unchanged", "not tracked (always re-extracted)", "unreadable", "incomplete",
           "skipped")
NOT_TRACKED = "not tracked (always re-extracted)"
SKIPPED = "skipped"
_BANNER = re.compile(rb"\*\s+CRYSTAL\d{2}\b")


def is_crystal_output(path: Path) -> bool:
    """CRYSTAL's banner (``*  CRYSTAL23  *``, also 14/17) in the first 64 KB;
    a job log or any other .out has none."""
    with open(path, "rb") as fh:
        head = fh.read(EDGE)
    return bool(_BANNER.search(head))


def fingerprint(path: Path) -> Tuple[int, int, str]:
    """(size, mtime_ns, sha1 of the first and last 64 KiB)."""
    st = os.stat(path)
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        h.update(fh.read(EDGE))
        if st.st_size > EDGE:
            fh.seek(max(EDGE, st.st_size - EDGE))
            h.update(fh.read(EDGE))
    return st.st_size, st.st_mtime_ns, h.hexdigest()


def same_output(a: Path, b: Path) -> bool:
    """Two outputs with the same size and the same first and last 64 KiB
    (the change detection's fingerprint): copies of one run."""
    try:
        fa, fb = fingerprint(Path(a)), fingerprint(Path(b))
    except OSError:
        return False
    return fa[0] == fb[0] and fa[2] == fb[2]


def checksum_text(fp: Tuple[int, int, str]) -> str:
    return f"mtime_ns={fp[1]};head_tail_sha1={fp[2]}"


def parse_checksum(text: Optional[str]) -> Dict[str, str]:
    out = {}
    for part in (text or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def companion_mark(output_file: Path) -> str:
    """The state of the file another code's store reads beside its output, for change detection (D11, WO-8):
    a QE run's ``<name>.xml`` (``mace/codes/qe/read.py``, the copied-back XML its band gaps come from), as
    ``<size>:<head/tail sha1>``; "" when there is none. A build that read the run before its XML was copied
    back reads it again once the XML is there."""
    p = Path(output_file)
    if p.suffix != ".pwo":
        return ""
    x = p.with_suffix(".xml")
    try:
        size, _mtime, sha = fingerprint(x)
    except OSError:
        return ""
    return f"{size}:{sha}"


def material_id_from_filename(output_file: Path) -> str:
    """The id an untracked output's rows are filed under: the one its
    registration would give (materials.create_material_id_from_file, which
    the populate scan and the workflow use). A local one-suffix strip gave
    "1_dia_opt_rev1" for an OPT and "1_dia_opt_rev1_sp_..._optimized" for its
    SP, where a registration files both under "1_dia"."""
    from mace.database.materials import create_material_id_from_file
    return create_material_id_from_file(Path(output_file).name)


def temp_copy_of(path: Path) -> Optional[Path]:
    """``X.out`` when ``path`` is MACE's ``X_temp.out`` and ``X.out`` is
    beside it (the run's output kept under its deck's ``_temp`` name), else
    None. A lone ``X_temp.out`` is the run's only output and counts."""
    p = Path(path)
    if not p.stem.endswith("_temp"):
        return None
    run = p.with_name(p.stem[:-len("_temp")] + p.suffix)
    return run if run.is_file() else None


def file_candidates(name, db_dir: Path, work_dir=None) -> List[Path]:
    """Where a calculation's recorded input or output can be now, in order:
    the recorded path (a relative one under the database's folder, then
    under the recorded work_dir), then - for a project folder moved or copied
    with its database, whose records keep the old absolute paths - the end of
    the recorded path under the database's folder, longest first
    (``/old/proj/OPT/x.out`` -> ``<db dir>/OPT/x.out``), and a bare name
    under the recorded work_dir found that way. The caller takes the first
    that exists (and is where it may look)."""
    if not name:
        return []
    db_dir = Path(db_dir)
    out: List[Path] = []

    def tails(p: Path) -> List[Path]:
        parts = [x for x in p.parts if x not in (p.anchor, "")]
        return [db_dir.joinpath(*parts[k:]) for k in range(len(parts))]

    name_p = Path(str(name))
    if name_p.is_absolute():
        out.append(name_p)
        out += tails(name_p)
    else:
        out.append(db_dir / name_p)
        if work_dir:
            wd = Path(str(work_dir))
            out.append(wd / name_p)
            if wd.is_absolute():
                out += [t / name_p for t in tails(wd)]
    seen, uniq = set(), []
    for c in out:
        if str(c) not in seen:
            seen.add(str(c))
            uniq.append(c)
    return uniq


def spellings(path: Path) -> List[str]:
    forms = {str(path), os.path.abspath(str(path))}
    try:
        forms.add(str(Path(path).resolve()))
    except OSError:
        pass
    return sorted(forms)


def _relative_spellings(path: Path, base: Optional[Path]) -> List[str]:
    """``path`` relative to ``base`` (the database's folder), as a database may record it."""
    if base is None:
        return []
    try:
        rel = os.path.relpath(str(Path(path).resolve()), str(Path(base).resolve()))
    except (OSError, ValueError):
        return []
    return sorted({rel, Path(rel).as_posix(), os.path.join(".", rel)})


def calc_for_output(conn, output_file: Path, base: Optional[Path] = None, *, named_only: bool = False
                    ) -> Optional[str]:
    """The calc_id recorded for this output: by its path (every spelling),
    else in its directory by the input deck's name, else the directory's only
    calculation (not with ``named_only``: a parent record's lookup, where that
    one may be the child itself). ``conn`` is any sqlite3 connection to the
    database; ``base``: its folder, for paths recorded relative to it
    (examples/gui/materials.db)."""
    output_file = Path(output_file)
    outs = spellings(output_file) + _relative_spellings(output_file, base)
    dirs = spellings(output_file.parent) + _relative_spellings(output_file.parent, base)
    # X.out of a run an earlier scan recorded by its X_temp.out copy
    temp = output_file.with_name(output_file.stem + "_temp" + output_file.suffix)
    if temp.is_file():
        outs += spellings(temp) + _relative_spellings(temp, base)
    marks = ",".join("?" * len(outs))
    row = conn.execute(
        f"SELECT calc_id FROM calculations WHERE output_file IN ({marks}) "
        "ORDER BY created_at DESC LIMIT 1", outs).fetchone()
    if row:
        return row[0]
    marks = ",".join("?" * len(dirs))
    # a machine-learned pre-screen's folder holds no run of its own
    from mace.core.screen_rows import runs_sql
    rows = conn.execute(
        f"SELECT calc_id, input_file, output_file FROM calculations WHERE work_dir IN ({marks}) AND {runs_sql(conn)} "
        "ORDER BY created_at DESC", dirs).fetchall()
    named = [r[0] for r in rows if r[1] and Path(r[1]).stem == output_file.stem]
    if not named and temp.is_file():
        named = [r[0] for r in rows if r[1] and Path(r[1]).stem == temp.stem]
    if named or named_only:
        return named[0] if named else None
    # the directory's only calculation, unless it records another run's output (as record_unfinished_run
    # narrows it): its output's stem is this one's, or MACE's _temp form of it (a second, different output of
    # the folder extracted without Register was filed on the tracked run's row)
    if len(rows) == 1 and (not rows[0][2] or _stems_agree(Path(rows[0][2]).stem, output_file.stem)):
        return rows[0][0]
    return None


def _stems_agree(a: str, b: str) -> bool:
    return a == b or a == b + "_temp" or b == a + "_temp"


def source_material(conn, output_file: Path, base: Optional[Path] = None) -> Optional[str]:
    """The material whose source file is ``output_file`` (every spelling): where an output no calculation
    records keeps its identity, the material row its extraction made (``extractor._ensure_material``), so a
    second extraction of the same file files its rows there again. None when there is none."""
    forms = spellings(Path(output_file)) + _relative_spellings(Path(output_file), base)
    row = conn.execute(f"SELECT material_id FROM materials WHERE source_file IN ({','.join('?' * len(forms))}) "
                       "ORDER BY created_at, material_id LIMIT 1", forms).fetchone()
    return row[0] if row else None


def untracked_material_id(conn, output_file: Path, base: Optional[Path] = None) -> str:
    """The material an output no calculation records is filed under: the one whose source file it is
    (``source_material``), else the id of its file name (``material_id_from_filename``)."""
    try:
        got = source_material(conn, output_file, base)
    except sqlite3.Error:
        got = None
    return got or material_id_from_filename(output_file)


def open_ro(db_path) -> Optional[sqlite3.Connection]:
    """A read-only connection, or None when the database does not exist."""
    p = Path(db_path)
    if not p.is_file():
        return None
    # the path is quoted: a "#" or "?" in a folder name would otherwise end the
    # path and open (or create) another file read-write
    conn = sqlite3.connect(f"file:{quote(str(p.resolve()))}?mode=ro", uri=True, timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("SELECT 1 FROM calculations LIMIT 1")
    except sqlite3.Error:
        conn.close()
        return None
    return conn


def has_tracked(db_path) -> bool:
    conn = open_ro(db_path)
    if conn is None:
        return False
    try:
        return bool(conn.execute("SELECT 1 FROM calculations LIMIT 1").fetchone())
    finally:
        conn.close()


def extracted_row(conn, calc_id: str) -> Optional[Tuple[Any, ...]]:
    return conn.execute(
        "SELECT file_id, file_size, checksum FROM files WHERE calc_id = ? AND file_type = ? "
        "ORDER BY file_id DESC LIMIT 1", (calc_id, EXTRACTED)).fetchone()


def _calc_type(path: Path) -> Optional[str]:
    from mace.completion_checker import determine_completed_subtype
    with open(path, "r", errors="ignore") as f:
        lines = f.readlines()
    return determine_completed_subtype(Path(path), lines, has_opt_end=any("OPT END" in ln for ln in lines))


def _quiet():
    """The completion checker and the populate scan print as they go: kept
    off stdout (JSON lines go there)."""
    import contextlib
    import io
    return contextlib.redirect_stdout(io.StringIO())


def other_code(path: Path):
    """The registered code other than the default one whose ``claims_output`` takes ``path`` (a QE ``.pwo``, a
    LAMMPS log), else None: the default code's outputs (CRYSTAL's banner) are never asked about."""
    from mace import codes
    try:
        if is_crystal_output(path):
            return None
    except OSError:
        return None
    try:
        backend = codes.for_output(Path(path))
    except codes.CodeUnavailable:       # the default code cannot load (a missing optional package): no other code
        return None
    return None if backend.name == codes.code_or_default(None) else backend


def code_input_of(backend, out: Path) -> Optional[Path]:
    """The input beside ``out`` whose output ``out`` is (``backend.output_for``), or None."""
    out = Path(out)
    try:
        suffixes = list(dict.fromkeys(backend.capabilities.input_suffixes.values()))
    except AttributeError:
        return None
    for suffix in suffixes:
        inp = out.with_name(out.stem + suffix)
        if inp.is_file() and Path(backend.output_for(inp)).name == out.name:
            return inp
    return None


def _sidecar_material(inp: Optional[Path]) -> Optional[str]:
    import json
    if inp is None:
        return None
    try:
        data = json.loads(Path(inp).with_suffix(".mace.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    mid = data.get("material_id") if isinstance(data, dict) else None
    return mid if isinstance(mid, str) and mid else None


def _classify_code_run(p: Path, backend, conn, registering: bool) -> Dict[str, Any]:
    """``classify``'s row of another code's output: its code, the run's kind and material (the run record's),
    new/changed/unchanged by its calculation's extraction record, else new when the build registers it; a run
    that did not complete, or one without registration, is skipped with the reason."""
    from mace import codes
    row: Dict[str, Any] = {"file": str(p), "class": None, "material_id": None, "calc_type": None, "calc_id": None,
                           "size": None, "code": backend.name}
    label = codes.entry(backend.name).label
    try:
        fp = fingerprint(p)
        outcome = backend.classify(p)[0]
    except OSError as e:
        row.update({"class": "unreadable", "reason": e.strerror or str(e)})
        return row
    row["size"] = fp[0]
    inp = code_input_of(backend, p)
    try:
        text = Path(inp).read_text(errors="replace") if inp else ""
        row["calc_type"] = (backend.calc_kind_of_input(inp, text) if inp else None) or \
            backend.calc_kind_of_output(p, p.read_text(errors="replace"))
    except OSError:
        pass
    calc_id = calc_for_output(conn, p) if conn is not None else None
    if calc_id is not None:
        mat = conn.execute("SELECT material_id, calc_type FROM calculations WHERE calc_id = ?", (calc_id,)).fetchone()
        row.update(calc_id=calc_id, material_id=mat[0] if mat else None)
        row["calc_type"] = row["calc_type"] or (mat[1] if mat else None)
        ex = extracted_row(conn, calc_id)
        if ex is None:
            row["class"] = "new"
        else:
            stored = parse_checksum(ex[2])
            row["class"] = "changed" if (ex[1] != fp[0] or stored.get("head_tail_sha1") != fp[2]
                                         or stored.get("with", "") != companion_mark(p)) else "unchanged"
        return row
    row["material_id"] = _sidecar_material(inp)
    from mace.database.populate_completed_jobs import MAY_BE_RUNNING, may_be_running
    if outcome != "completed" and registering and may_be_running(p, outcome):
        row.update({"class": SKIPPED, "reason": MAY_BE_RUNNING})
    elif outcome != "completed" and registering and inp is not None:
        # a registering build records it: one failed row, with its class and message (WO-4)
        row.update({"class": "incomplete", "reason": f"a {label} run that did not complete ({outcome}): "
                                                      "recorded as failed"})
    elif outcome != "completed" and registering:
        row.update({"class": SKIPPED, "reason": f"no {label} input beside it names the run"})
    elif outcome != "completed":
        row.update({"class": SKIPPED, "reason": f"a {label} run that did not complete ({outcome}), with no "
                                                 "calculation record"})
    elif not registering:
        row.update({"class": SKIPPED, "reason": f"a {label} run is stored on its calculation record: build with "
                                                 "--register"})
    elif inp is None:
        row.update({"class": SKIPPED, "reason": f"no {label} input beside it names the run"})
    else:
        row["class"] = "new"
    return row


def _recorded_run(conn, calc_id: str) -> bool:
    """True for a row the folder build recorded for a run that did not complete (``run_mode`` "recorded")."""
    import json
    r = conn.execute("SELECT settings_json FROM calculations WHERE calc_id = ?", (calc_id,)).fetchone()
    try:
        settings = json.loads(r[0] or "{}") if r else {}
    except (TypeError, ValueError):
        return False
    return isinstance(settings, dict) and settings.get("run_mode") == "recorded"


def classify(outputs: Iterable[Path], db_path, register: bool = False,
             scan_dir: Optional[Path] = None, registering: Optional[bool] = None, include_hidden: bool = False) -> List[Dict[str, Any]]:
    """One row per output: {file, class, material_id, calc_type, calc_id,
    size}. With ``register`` the outputs the populate scan would register
    count as tracked (their calculation would be created first).
    ``registering`` (default: ``register``) says the build registers, after
    which a failed or unfinished output with no calculation is skipped."""
    if registering is None:
        registering = register
    from mace.completion_checker import categorize_output_file
    outputs = [Path(p) for p in outputs]
    would = {}
    if register and scan_dir is not None:
        from mace.database.populate_completed_jobs import scan_for_completed_calculations
        with _quiet():
            for info in scan_for_completed_calculations(Path(scan_dir), include_hidden=include_hidden):
                for sp in spellings(Path(info["output_file"])):
                    would[sp] = info
    conn = open_ro(db_path)
    rows = []
    first_of_job: Dict[str, Path] = {}     # job id -> the output registered with it in this scan
    try:
        for p in outputs:
            row: Dict[str, Any] = {"file": str(p), "class": None, "material_id": None, "calc_type": None,
                                   "calc_id": None, "size": None}
            backend = other_code(p)
            if backend is not None:
                # another code's run (a QE .pwo, a LAMMPS log): its own reader decides
                rows.append(_classify_code_run(p, backend, conn, register or registering))
                continue
            try:
                if not is_crystal_output(p):
                    row["class"] = "unreadable"
                    row["reason"] = "not a CRYSTAL output"
                    cid = calc_for_output(conn, p) if (registering and conn is not None) else None
                    if registering and (cid is None or _recorded_run(conn, cid)):
                        # D9 (WO-8): a registering build extracted it into rows with no calculation. A run
                        # that stopped before CRYSTAL's banner with its deck beside it is recorded as failed
                        # (again on a later build: the same row); any other such file is skipped
                        if p.with_suffix(".d12").is_file() and p.stat().st_size:
                            row.update({"class": "incomplete", "material_id": material_id_from_filename(p),
                                        "calc_id": cid,
                                        "reason": "a run that stopped before CRYSTAL's banner: recorded as failed"})
                        else:
                            row["class"] = SKIPPED
                    rows.append(row)
                    continue
                fp = fingerprint(p)
                row["size"] = fp[0]
                with _quiet():
                    category, _ = categorize_output_file(p)
                complete = category.startswith("complete")
                try:
                    row["calc_type"] = _calc_type(p) if complete else None
                except OSError:
                    row["calc_type"] = None
            except OSError as e:
                row["class"] = "unreadable"
                row["reason"] = e.strerror or str(e)
                rows.append(row)
                continue
            calc_id = calc_for_output(conn, p) if conn is not None else None
            if calc_id is not None:
                mat = conn.execute("SELECT material_id, calc_type FROM calculations WHERE calc_id = ?",
                                   (calc_id,)).fetchone()
                row["calc_id"] = calc_id
                row["material_id"] = mat[0] if mat else None
                row["calc_type"] = row["calc_type"] or (mat[1] if mat else None)
                ex = extracted_row(conn, calc_id)
                if ex is None:
                    cls = "new"
                else:
                    stored = parse_checksum(ex[2])
                    cls = "changed" if (ex[1] != fp[0] or stored.get("head_tail_sha1") != fp[2]) else "unchanged"
            elif any(sp in would for sp in spellings(p)):
                info = next(would[sp] for sp in spellings(p) if sp in would)
                row["material_id"] = info["material_id"]
                row["calc_type"] = row["calc_type"] or info["calc_type"]
                cls = "new"
            else:
                row["material_id"] = material_id_from_filename(p)
                cls = NOT_TRACKED
            if not complete and cls != "unchanged":
                cls = "incomplete"
            copy_of = temp_copy_of(p)
            if copy_of is not None:
                cls = SKIPPED
                row["reason"] = f"a copy of {copy_of.name}"
            elif cls == "incomplete" and row["calc_id"] is None and registering:
                # registering records it as one failed row, with its class and
                # message and no values (WO-4; never rows without a
                # calculation). Register off, it is extracted as a plain run
                # extracts it (with a materials row).
                from mace.database.populate_completed_jobs import MAY_BE_RUNNING, may_be_running
                if may_be_running(p, category):
                    cls = SKIPPED
                    row["reason"] = MAY_BE_RUNNING
                else:
                    row["reason"] = "a failed or unfinished run: recorded as failed"
            elif row["calc_id"] is None and complete:
                twin = _recorded_copy(conn, p, first_of_job, cls == "new")
                if twin is not None:
                    cls = SKIPPED
                    row["reason"] = f"the same run as {twin} (same SLURM job and content)"
            row["class"] = cls
            rows.append(row)
    finally:
        if conn is not None:
            conn.close()
    return rows


def _recorded_copy(conn, p: Path, first_of_job: Dict[str, Path], registering: bool) -> Optional[str]:
    """The output a calculation records (or this scan registers first) with
    the same SLURM job id as ``p`` and the same content, in another folder:
    ``p`` is a copy of that run, which the populate scan does not register
    again (populate_completed_jobs._check_job_id). None otherwise."""
    from mace.database.populate_completed_jobs import slurm_job_id_for
    try:
        job = slurm_job_id_for(p)
    except OSError:
        return None
    if not job:
        return None
    other = None
    if conn is not None:
        r = conn.execute("SELECT output_file FROM calculations WHERE slurm_job_id = ?", (job,)).fetchone()
        if r and r[0]:
            other = Path(r[0])
    if other is None:
        other = first_of_job.get(job)
        if other is None:
            if registering:
                first_of_job[job] = p
            return None
    if set(spellings(other)) & set(spellings(p)) or spellings(other.parent) == spellings(p.parent):
        return None
    return str(other) if same_output(other, p) else None


def counts(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    out = {c: 0 for c in CLASSES}
    for r in rows:
        out[r["class"]] = out.get(r["class"], 0) + 1
    return out


def summarize(files: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The per-file progress records of a build (``--progress-json`` lines)
    counted for its summary: extracted outputs by class (``new`` counts the
    untracked and incomplete ones too), the outputs nothing was extracted
    from, and the skipped ones. A failed or unfinished run the build recorded
    (status ``recorded``: a new row, no values) counts as new. The CLI and the
    GUI both count with this."""
    by_class: Dict[str, int] = {}
    for x in files:
        if x.get("status") in ("extracted", "recorded"):
            k = x.get("class") or "extracted"
            by_class[k] = by_class.get(k, 0) + 1
    return {"new": sum(v for k, v in by_class.items() if k in ("new", NOT_TRACKED, "incomplete", "extracted")),
            "changed": by_class.get("changed", 0),
            # extracted again though unchanged (a build without --skip-unchanged)
            "reextracted": by_class.get("unchanged", 0),
            "failed": [x.get("rel") or x.get("file") for x in files if x.get("status") in ("failed", "no properties")],
            "skipped": sum(1 for x in files if x.get("status") == "skipped" and x.get("class") == SKIPPED)}


def summary_message(done: Dict[str, Any]) -> str:
    """The one-line summary of a build, from its ``done`` record (the CLI
    prints it, the GUI shows it in its notification). "could not be read"
    counts the outputs nothing was extracted from; a failed run the build
    recorded (a new or changed row, no values) is said after the new count."""
    n_failed = done.get("failed_outputs", 0)
    reext = f", {done['reextracted']} re-extracted" if done.get("reextracted") else ""
    runs = done.get("failed_runs", 0)
    recorded = (f" ({runs} failed run{'' if runs == 1 else 's'}: recorded, no values to extract)" if runs else "")
    n_mat = done.get('materials', 0)
    msg = (f"Database updated: {done.get('new', 0)} new{recorded}, {done.get('changed', 0)} changed{reext}, "
           f"{n_failed} could not be read; {n_mat} material{'' if n_mat == 1 else 's'} "
           f"({done.get('materials_new', 0)} new)")
    if done.get("skipped_outputs"):
        msg += f"; {done['skipped_outputs']} skipped"
    n_xz = done.get("compressed_outputs", 0)
    if n_xz:
        msg += (f". Skipped {n_xz} compressed output{'' if n_xz == 1 else 's'} (.xz). mace examples hydrate "
                "unpacks the example suite; elsewhere unpack them first.")
    r = done.get("resumed")
    if isinstance(r, dict):
        msg = f"{resumed_message(r.get('already', 0), r.get('total', 0))}. {msg}"
    return msg


def compressed_outputs(folder) -> int:
    """The outputs under ``folder`` a build cannot read because they are
    compressed and not unpacked beside: a ``.out.xz`` or ``.pwo.xz``, and a
    LAMMPS log whose folder holds a ``.data.xz`` with no unpacked copy."""
    folder = Path(folder)
    if not folder.is_dir():
        return 0
    from mace.codes.outputs import walk_visible
    n = sum(1 for p in walk_visible(folder, ("*.out.xz", "*.pwo.xz")) if not p.with_suffix("").exists())
    packed = {p.parent for p in walk_visible(folder, "*.data.xz") if not p.with_suffix("").exists()}
    from mace.codes import outputs as code_outputs
    return n + sum(1 for d in packed for r in code_outputs.scan(d, recursive=False) if r.path.suffix == ".log")


def build_marker(db_path) -> Path:
    """The marker of a build in progress, beside the database (hidden)."""
    p = Path(db_path)
    return p.resolve().parent / f".{p.name}.building"


def begin_build(db_path, folder, n_outputs: int) -> Optional[Dict[str, Any]]:
    """Mark a build as started; the marker of an earlier build that never
    ended (None when the last one ended, or there was none). Best effort: a
    marker that cannot be written only loses the "Resumed" message."""
    import json
    from datetime import datetime
    m = build_marker(db_path)
    prev = None
    try:
        prev = json.loads(m.read_text())
        if not isinstance(prev, dict):
            prev = {}
    except FileNotFoundError:
        prev = None
    except (OSError, ValueError):
        prev = {}
    try:
        m.write_text(json.dumps({"started": datetime.now().isoformat(timespec="seconds"), "pid": os.getpid(),
                                 "folder": str(folder), "outputs": int(n_outputs)}) + "\n")
    except OSError:
        pass
    return prev


def end_build(db_path) -> None:
    """The build reached its end: no marker."""
    try:
        build_marker(db_path).unlink()
    except OSError:
        pass


def resumed_message(already: int, total: int) -> str:
    return f"Resumed: {already} of {total} already done"


def record_extracted(db, calc_id: str, output_file: Path) -> None:
    """Write or update the calculation's ``output_extracted`` files row
    (``db`` is a MaterialDatabase). created_at stays as first written."""
    from datetime import datetime
    p = Path(output_file)
    fp = fingerprint(p)
    path = str(p.resolve())
    mark = companion_mark(p)
    text = checksum_text(fp) + (f";with={mark}" if mark else "")
    with db._get_connection() as conn:
        ex = extracted_row(conn, calc_id)
        if ex is None:
            conn.execute("INSERT INTO files (calc_id, file_type, file_name, file_path, file_size, created_at, checksum) "
                         "VALUES (?, ?, ?, ?, ?, ?, ?)",
                         (calc_id, EXTRACTED, p.name, path, fp[0], datetime.now().isoformat(), text))
        else:
            conn.execute("UPDATE files SET file_name = ?, file_path = ?, file_size = ?, checksum = ? WHERE file_id = ?",
                         (p.name, path, fp[0], text, ex[0]))


def table(rows: List[Dict[str, Any]]) -> str:
    """The human --dry-run listing."""
    out = []
    for c in CLASSES:
        sel = [r for r in rows if r["class"] == c]
        if not sel:
            continue
        out.append(f"{c} ({len(sel)}):")
        for r in sel:
            extra = f"  [{r.get('reason')}]" if r.get("reason") else ""
            code = f"  code {r['code']}" if r.get("code") else ""
            out.append(f"  {Path(r['file']).name}  material {r['material_id'] or '-'}  type {r['calc_type'] or '-'}"
                       f"{code}{extra}")
    return "\n".join(out)
