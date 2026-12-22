#!/usr/bin/env python3
"""
Module to populate database with completed calculations found in workflow output directories.
This is crucial for workflow progression in isolated context mode.
"""

import contextlib
import os
import re
import sys
import weakref
from pathlib import Path
from typing import Dict, List, Optional
import json
from datetime import datetime

from mace import completion_checker
from mace.completion_checker import CALC_TYPE_TO_BUCKET
from mace.database.materials import create_material_id_from_file


_BUCKET_TO_CALC_TYPE = {bucket: calc_type
                        for calc_type, bucket in CALC_TYPE_TO_BUCKET.items()}


def _completed_calc_type(category: str) -> str:
    """The calculation type behind a completion checker 'complete*' bucket."""
    return _BUCKET_TO_CALC_TYPE.get(category, 'OPT')


def _db_folder(db) -> Optional[Path]:
    """The database's folder (a record may store its paths relative to it,
    as examples/gui/materials.db does); None for a db without a path."""
    path = getattr(db, 'db_path', None)
    return Path(path).resolve().parent if path else None


def _recorded_path(db, path) -> Optional[str]:
    """A path as a record stores it, in the one form scanned paths are
    compared in: a relative one taken from the database's folder, then
    os.path.realpath. None for no path."""
    if not path:
        return None
    p = Path(path)
    if not p.is_absolute():
        base = _db_folder(db)
        if base is not None:
            p = base / p
    return os.path.realpath(str(p))


def _same_path(db, recorded, scanned) -> bool:
    """True when a recorded path and a scanned one (as the scan names it)
    are the same file or folder. A plain string comparison missed a record
    relative to the database's folder, and the same output was registered
    twice."""
    return bool(recorded and scanned) and \
        _recorded_path(db, recorded) == os.path.realpath(str(scanned).rstrip('/') or '/')


def _recorded_forms(db, path) -> List[str]:
    """Every spelling a record may store a scanned ``path`` in (as given,
    absolute, real, relative to the database's folder), for SQL lookups."""
    from mace.utils.db_build import spellings
    forms = set(spellings(Path(path)))
    base = _db_folder(db)
    if base is not None:
        try:
            rel = os.path.relpath(os.path.realpath(str(path)), str(base))
        except ValueError:      # another drive (Windows)
            rel = None
        if rel:
            forms |= {rel, Path(rel).as_posix(), os.path.join('.', rel)}
    return sorted(forms)


def relativize(db) -> int:
    """Record the paths of ``db`` relative to its folder where they are inside it (``mace analyze
    --relative-paths``, the example database): the calculations' output, input and folder, the output their
    settings name, the files table and the materials' source files. A copied or moved folder then finds every
    file again (``MaterialDatabase.resolve_path``); a path outside the folder stays absolute. Returns the number of
    values changed."""
    base = _db_folder(db)
    if base is None:
        return 0

    def rel(value):
        if not value or not os.path.isabs(str(value)):
            return value
        for form in (os.path.abspath(str(value)), os.path.realpath(str(value))):
            try:
                r = Path(form).relative_to(base)
            except ValueError:
                continue
            return r.as_posix() if r.parts else "."
        return value
    changed = 0
    with db._get_connection() as conn:
        for calc_id, inp, out, wd, settings in conn.execute(
                "SELECT calc_id, input_file, output_file, work_dir, settings_json FROM calculations").fetchall():
            try:
                s = json.loads(settings) if settings else None
            except ValueError:
                s = None
            new_s = settings
            if isinstance(s, dict) and s.get('output_file') and rel(s['output_file']) != s['output_file']:
                s['output_file'] = rel(s['output_file'])
                new_s = json.dumps(s)
            new = (rel(inp), rel(out), rel(wd), new_s)
            if new != (inp, out, wd, settings):
                changed += sum(a != b for a, b in zip(new, (inp, out, wd, settings)))
                conn.execute("UPDATE calculations SET input_file = ?, output_file = ?, work_dir = ?, settings_json = ? "
                             "WHERE calc_id = ?", (*new, calc_id))
        for file_id, path in conn.execute("SELECT file_id, file_path FROM files").fetchall():
            if rel(path) != path:
                changed += 1
                conn.execute("UPDATE files SET file_path = ? WHERE file_id = ?", (rel(path), file_id))
        for mid, src in conn.execute("SELECT material_id, source_file FROM materials").fetchall():
            if rel(src) != src:
                changed += 1
                conn.execute("UPDATE materials SET source_file = ? WHERE material_id = ?", (rel(src), mid))
    return changed


def _is_temp_copy_of(existing_out, new_out) -> bool:
    """True when ``existing_out`` is MACE's ``X_temp.out`` copy of ``new_out``."""
    from mace.utils.db_build import temp_copy_of
    run = temp_copy_of(Path(existing_out))
    return run is not None and os.path.samefile(run, new_out)


def scan_for_completed_calculations(base_dir: Path, files: Optional[List[Path]] = None,
                                    include_hidden: bool = False) -> List[Dict]:
    """
    Scan directory for completed CRYSTAL calculations.
    
    Args:
        base_dir: Base directory to scan
        files: Only these outputs (no walk of base_dir): one run's Extract
        include_hidden: also outputs in hidden folders and with hidden names (outputs.walk_visible)
        
    Returns:
        List of calculation info dictionaries
    """
    completed_calcs = []
    
    # Look for .out files
    # sorted (the full path as text): the first of two same-named structures keeps the plain id
    from mace.codes.outputs import walk_visible
    for out_file in (walk_visible(base_dir, "*.out", include_hidden=include_hidden) if files is None
                     else [Path(f) for f in files]):
        # Skip if file is empty or doesn't exist
        if not out_file.exists() or out_file.stat().st_size == 0:
            continue
        # MACE's X_temp.out beside the run's X.out is a copy of the same run:
        # registered once, by X.out (the second record was a duplicate)
        from mace.utils.db_build import temp_copy_of
        if temp_copy_of(out_file) is not None:
            continue
        # a TAU step's strained single points are recorded by their own rows
        # (mace/workflow/tau_step.py): never as single points of a structure
        if re.match(r"step_\d+_TAU\d*$", out_file.parent.parent.name):
            continue
            
        # Check if calculation completed — same validated detector as the
        # rest of the pipeline. The old test was `"TERMINATION" in content`,
        # which the MPI "BAD TERMINATION" failure banner itself satisfies:
        # an OOM-killed SP (0-byte fort.9) was adopted as completed and
        # BAND/DOSS were fanned out from its empty wavefunction.
        # (looked up on the module at call time, so a patched checker
        # applies to this scan too, not only to the first import's binding)
        try:
            category, _ = completion_checker.categorize_output_file(out_file)
            if not category.startswith('complete'):
                continue
                    
            # Derive the material id with the SAME canonical function the workflow
            # engine/executor use (create_material_id_from_file). A local
            # trailing-suffix strip loop diverged from canonical for numbered and
            # continuation filenames (e.g. 'mat_opt2.out' -> 'mat_opt2', and
            # 'mat_opt_B3LYP-D3_optimized.out' -> the whole stem) instead of 'mat',
            # so scanned OPT->SP continuations were re-registered as brand-new
            # materials, silently duplicating material rows on every workflow scan.
            material_name = create_material_id_from_file(out_file.name)

            # The calculation type is the completion checker's own verdict
            # (the bucket it just sorted the file into), so this scan and
            # `mace check` agree. The old file-name substring test recorded a
            # name without a type token ("X.freq.out", "X_SLAB_OPT_FSI.out") as
            # OPT, and "X_opt_..._sp_..._optimized_freq_guessp" as SP because
            # "_sp" came before "_freq" in its test order.
            calc_type = _completed_calc_type(category)

            # A workflow step's folder records its material in
            # .workflow_metadata.json (the engine's row is under it): a module
            # step's diamond_elastic.out is a calculation of "diamond", never a
            # material "diamond_elastic". A module step's file also names the
            # step (ELASTIC, EOS, QHA, CPHF), so the scan matches the engine's row.
            meta_file = out_file.parent / '.workflow_metadata.json'
            if meta_file.is_file():
                try:
                    meta = json.loads(meta_file.read_text())
                except (OSError, ValueError):
                    meta = None
                if isinstance(meta, dict) and isinstance(meta.get('material_id'), str) and meta['material_id']:
                    material_name = meta['material_id']
                    step_type = meta.get('calc_type')
                    if meta.get('calc_id') and isinstance(step_type, str):
                        from mace.core.calc_types import kinds
                        modules = {k.name for k in kinds(domains={"electronic"}) if k.stage == "module"}
                        if re.sub(r"\d+$", "", step_type) in modules:
                            calc_type = step_type

            # Look for corresponding input file. Use the actual output stem (NOT
            # the canonical material id, which strips calc/functional tokens) so the
            # sibling .d12 is still found for continuation filenames.
            d12_file = out_file.with_suffix('.d12')
            if not d12_file.exists():
                d12_file = out_file.parent / f"{out_file.stem}.d12"
            if not d12_file.exists():
                d12_file = out_file.parent / f"{out_file.stem}_temp.d12"   # the deck MACE ran it from
            # a properties run's input is its .d3 (BAND, DOSS, TRANSPORT, ...): its row records it as its input
            d3_file = None if d12_file.exists() else next(
                (p for p in (out_file.with_suffix('.d3'), out_file.with_suffix('.D3')) if p.is_file()), None)

            calc_info = {
                'material_id': material_name,
                'calc_type': calc_type,
                'output_file': str(out_file),
                'input_file': str(d12_file) if d12_file.exists() else None,
                'work_dir': str(out_file.parent),
                'completed': True,
                'has_termination': True
            }
            if d3_file is not None:
                calc_info['properties_input'] = str(d3_file)

            job_id = slurm_job_id_for(out_file)
            if job_id:
                calc_info['slurm_job_id'] = job_id

            completed_calcs.append(calc_info)
            
        except Exception as e:
            print(f"  Error scanning {out_file}: {e}")
            continue
            
    return completed_calcs


def slurm_job_id_for(out_file: Path) -> Optional[str]:
    """The SLURM job id of an output, read only from its own job logs beside it (classify.find_slurm_job_id's
    rule, four forms): <name>-<id>.o (MACE's job scripts), <name>_<id>.o, <name>.o<id>, and a job array task's
    <name>-<A>_<T>.o (the id A_T); with several, the log whose job wrote the output wins (its completion
    callback is the first at or after the end the output prints), else the newest (the newest log when an
    array task log is among them, else the highest job id). A log of another run whose name starts with
    this one's (NiO2-123.o beside NiO.out) is never read: a prefix glob gave NiO the other run's job id. The
    run MACE started from its ``X_temp.d12`` copy logs as ``X_temp-<id>.o``: that log is the run's own too."""
    from mace.completion_checker import find_slurm_job_id
    out_file = Path(out_file)
    return (find_slurm_job_id(out_file)
            or find_slurm_job_id(out_file.with_name(out_file.stem + "_temp" + out_file.suffix)) or None)


def _job_owner(db, job_id: str) -> Optional[Dict]:
    """The calculation that has this SLURM job id, or None."""
    with db._get_connection() as conn:
        row = conn.execute("SELECT calc_id, output_file, work_dir FROM calculations WHERE slurm_job_id = ?",
                           (job_id,)).fetchone()
    return dict(row) if row else None


def _check_job_id(db, calc_info: Dict) -> Optional[str]:
    """The job id is unique in the calculations table. When another
    calculation (another folder, its own output) already has this output's
    job id: an identical output is a copy of that run - 'copy' (not
    registered again); a different one is registered without the job id
    (with a warning) - 'drop'. None otherwise."""
    job = calc_info.get('slurm_job_id')
    if not job:
        return None
    owner = _job_owner(db, job)
    if not owner or not owner.get('output_file'):
        return None
    from mace.utils.db_build import same_output
    out = calc_info.get('output_file')
    if not out or _same_path(db, owner['output_file'], out):
        return None
    if _same_path(db, owner.get('work_dir'), calc_info.get('work_dir')):
        return None      # the same folder: the usual record matching below decides
    from mace.properties.reference import may_compare
    theirs = Path(_recorded_path(db, owner['output_file']))
    if may_compare(theirs) and same_output(theirs, Path(out)):
        print(f"  {out} is the same run as {owner['output_file']} (SLURM job {job}): not registered again")
        return 'copy'
    print(f"  ⚠️  SLURM job {job} is already recorded for {owner['output_file']}; "
          f"{out} is registered without the job id")
    return 'drop'


def _complete_left_pending(db, calc_info: Dict) -> None:
    """The row an earlier scan left for this copy when its job id clashed
    (created, then the status update failed): 'pending', no output file, no
    job id, the copy's folder and deck. It gets the copy as its output and
    the completed status (without the job id, which the run's first record
    has); nothing is deleted."""
    stem = Path(calc_info['output_file']).stem
    base = str(calc_info.get('calc_type') or '').rstrip('0123456789')
    work_dir = str(calc_info.get('work_dir') or '').rstrip('/')
    dirs = _recorded_forms(db, work_dir) if work_dir else ['']
    with db._get_connection() as conn:
        rows = conn.execute(
            "SELECT calc_id, calc_type, input_file FROM calculations WHERE status = 'pending' "
            "AND output_file IS NULL AND slurm_job_id IS NULL "
            f"AND rtrim(work_dir, '/') IN ({','.join('?' * len(dirs))})", dirs).fetchall()
    for r in rows:
        if str(r['calc_type'] or '').rstrip('0123456789') == base and r['input_file'] \
                and Path(r['input_file']).stem == stem:
            db.update_calculation_status(r['calc_id'], 'completed', output_file=calc_info['output_file'])
            print(f"  Completed {r['calc_id']}: the row an earlier scan left pending for {calc_info['output_file']}")


def _same_stem(input_file, output_file) -> bool:
    """Whether a row's input names the run of ``output_file``: the two stems are equal, or one is the other's
    ``_temp`` form (the deck MACE ran it from, ``X_temp.d12``; the copy ``X_temp.out``). A row with no input is
    not asked (nothing names its run)."""
    if not input_file:
        return True
    if not output_file:
        return False
    a, b = Path(input_file).stem, Path(output_file).stem
    return a == b or a == b + "_temp" or b == a + "_temp"


def _structure_key(output_file, input_file=None) -> Optional[tuple]:
    """(reduced formula, space group) of a run, from its output (the deck
    as fallback); None when neither gives a formula."""
    try:
        from mace.utils.formula_extractor import material_info, extract_space_group_from_output
        info = material_info(output_file=output_file, d12_file=input_file)
        if not info.get('formula'):
            return None
        sg = extract_space_group_from_output(output_file) if output_file and Path(output_file).is_file() else None
        return (info['formula'], int(sg) if sg else None)
    except Exception:
        return None


def _material_structure(db, material_id: str, cache: Dict) -> Optional[tuple]:
    """(reduced formula, space group) of an existing material, from the
    first of its calculations whose output can be read (never the row's
    formula, which may be typed by hand); None when none can.

    A known structure is cached for the build; an unknown one is not: the
    material can get a calculation with a readable structure later in the
    same build (one first recorded from a BAND output, then an SP), and a
    cached None let every later calculation of another structure join it."""
    if cache.get(material_id) is not None:
        return cache[material_id]
    key = None
    from mace.core.screen_rows import runs_sql     # a machine-learned pre-screen's output is its index, not a run
    with db._get_connection() as conn:
        calcs = conn.execute("SELECT output_file, input_file FROM calculations WHERE material_id = ? "
                             f"AND output_file IS NOT NULL AND {runs_sql(conn)} ORDER BY created_at",
                             (material_id,)).fetchall()
    for out, inp in calcs:
        if out and Path(out).is_file():
            key = _structure_key(out, inp if inp and Path(inp).is_file() else None)
            if key:
                break
    if key is not None:
        cache[material_id] = key
    return key


def _differs(a: Optional[tuple], b: Optional[tuple]) -> bool:
    """Clearly different structures: another reduced formula, or the same
    formula in another space group (both known)."""
    if not a or not b:
        return False
    if a[0] != b[0]:
        return True
    return bool(a[1] and b[1] and a[1] != b[1])


def _recorded_material(db, output_file: str) -> Optional[str]:
    """The material of a calculation that already records this output."""
    outs = _recorded_forms(db, output_file)
    with db._get_connection() as conn:
        r = conn.execute(f"SELECT material_id FROM calculations WHERE output_file IN ({','.join('?' * len(outs))}) "
                         "ORDER BY created_at LIMIT 1", outs).fetchone()
    return r[0] if r else None


def _proven_hashed_id(db, material_id: str, folder: str, mine: tuple, cache: Dict) -> Optional[str]:
    """An existing material "<material_id>_<folder>_<6 hex>" that an older MACE
    named with a hash of the folder's absolute path, proven to be this
    calculation's: one of its outputs lies in a folder of that name whose path
    (resolved or as recorded) hashes to the suffix, and it holds the same
    structure. None when there is none or none can be proven (outputs moved or
    gone, or a look-alike id whose suffix only happens to be hex)."""
    import hashlib
    prefix = f"{material_id}_{folder}_"
    form = re.compile(re.escape(prefix) + r"[0-9a-f]{6}")
    with db._get_connection() as conn:
        # substr/length, not GLOB or LIKE: an id may hold their wildcards
        olds = [r[0] for r in conn.execute(
            "SELECT material_id FROM materials WHERE substr(material_id, 1, ?) = ? "
            "AND length(material_id) = ? ORDER BY material_id", (len(prefix), prefix, len(prefix) + 6))]
    for old in olds:
        if not form.fullmatch(old):
            continue
        with db._get_connection() as conn:
            outs = [r[0] for r in conn.execute("SELECT output_file FROM calculations WHERE material_id = ? "
                                               "AND output_file IS NOT NULL", (old,))]
        located = False
        for o in outs:
            parent = Path(o).parent
            if (re.sub(r'[^A-Za-z0-9_-]+', '_', parent.name) or 'run') != folder:
                continue
            if old[-6:] in {hashlib.sha1(str(p).encode()).hexdigest()[:6] for p in (parent.resolve(), parent)}:
                located = True
                break
        if located and _material_structure(db, old, cache) == tuple(mine):
            return old
    return None


def spolbp_reference_material(db, out) -> Optional[str]:
    """The material of a SPOLBP chain's λ = 0 POLARI run (``<base>_spolbp_ref.out``, R456-B-9): it runs on the
    reference structure's wavefunction (opt2d3 copies the reference's .f9), so it is a run of the reference, not of
    the structure its name gives. Rule: the SP output in its folder whose final geometry is the geometry the run
    prints (``run_record``'s properties-run match, the one the build's parent inference uses), when exactly one
    other than the name's own matches; that output's material (its record's, else the id of its name). None for
    any other run, or when no single SP matches (the name's material stays)."""
    out = Path(out)
    if not out.stem.endswith("_spolbp_ref"):
        return None
    from mace.database import run_record as R
    printed = R._printed_geometry(out)
    if printed is None:
        return None
    own = create_material_id_from_file(out.name)
    matches = []
    for sp in sorted(out.parent.glob("*.out"), key=str):
        if sp == out or "_spolbp" in sp.stem:
            continue
        with contextlib.redirect_stdout(__import__('io').StringIO()):
            category, _ = completion_checker.categorize_output_file(sp)
        if not category.startswith('complete') or _completed_calc_type(category) != 'SP':
            continue
        if R._same_cartesian(printed, R._structure_geometry({"output_file": str(sp)}, R._default_code())):
            matches.append(_recorded_material(db, str(sp)) or build_name(db, sp) or create_material_id_from_file(sp.name))
    others = [m for m in dict.fromkeys(matches) if m != own]
    return others[0] if len(others) == 1 and own not in matches else None


def _magnetic_study(calc_info: Dict):
    """(study, ordering) of a scanned run whose input a magnetic study lists or a pointer file names
    (``mace.magnetic.study.find``), else None."""
    inp = calc_info.get('input_file')
    if not inp:
        return None
    from mace.magnetic import study
    return study.find(inp)


def _magnetic_study_material(db, calc_info: Dict, material_id: str, resolve, cache: Dict) -> Optional[str]:
    """The material of a run of a magnetic study: the study's ``material`` when the run's reduced formula is the
    material's (a run of another formula is recorded as any other run, with a warning); the material its file name
    gives when the study is known only by a pointer file (the study's by construction). None for a run outside a
    study."""
    found = _magnetic_study(calc_info)
    if found is None:
        return None
    name = found[0].get('material')
    if not name:
        return material_id
    target = resolve(name)
    out = calc_info.get('output_file')
    mine = _structure_key(out, calc_info.get('input_file'))
    if db.get_material(target):
        theirs = _material_structure(db, target, cache)
        if not theirs or not mine or theirs[0] == mine[0]:
            return target
        print(f"  ⚠️  {out}: a magnetic study of {target} ({theirs[0]}) lists it, but it is {mine[0]}; "
              f"recorded as any other run")
        return None
    return target if target == material_id else None


# --- the build's names (N-23): every scanned output not yet recorded, named by one pass before any row is made --

#: db -> {real path of a scanned output: (material id, the new material's metadata or None)}: the pass's answers
_BUILD_NAMES = weakref.WeakKeyDictionary()


def _build_names(db) -> Dict:
    try:
        return _BUILD_NAMES.setdefault(db, {})
    except TypeError:       # a db that takes no weak reference keeps no pass: each output is a group of its own
        return {}


def build_name(db, out) -> Optional[str]:
    """The material the build's pass (``name_scanned_runs``) gave a scanned output, or None."""
    got = _build_names(db).get(os.path.realpath(str(out)))
    return got[0] if got else None


def _source_material(db, out) -> Optional[str]:
    """The material whose source file is the output ``out`` (``db_build.source_material``), or None."""
    from mace.utils.db_build import source_material
    if not hasattr(db, '_get_connection'):
        return None
    with db._get_connection() as conn:
        return source_material(conn, Path(out), _db_folder(db))


def _waiting_row_material(db, info: Dict) -> Optional[str]:
    """The material of the row a submission left for this run (``populate_database``'s folder-and-type join: the
    same folder and base type, its own output not on disk, its input's stem the output's, not completed), or None:
    the build completes that row, so the run is that row's material's, never split off it. A completed row whose
    output was deleted waits for nothing."""
    out, work_dir = info.get('output_file'), str(info.get('work_dir') or '').rstrip('/')
    if not out or not work_dir or not hasattr(db, '_get_connection'):
        return None
    base = str(info.get('calc_type') or '').rstrip('0123456789')
    dirs = _recorded_forms(db, work_dir)
    with db._get_connection() as conn:
        rows = conn.execute("SELECT material_id, calc_type, input_file, output_file, status FROM calculations "
                            f"WHERE rtrim(work_dir, '/') IN ({','.join('?' * len(dirs))}) "
                            "ORDER BY created_at", dirs).fetchall()
    for mid, calc_type, inp, recorded, status in rows:
        own = _recorded_path(db, recorded)
        if status != 'completed' and str(calc_type or '').rstrip('0123456789') == base \
                and not (own and os.path.isfile(own)) and _same_stem(inp, out):
            return mid
    return None


def untracked_material(db, out) -> Optional[str]:
    """The material of an output no calculation records (an extraction without Register): the build's pass's
    answer (row 1's rule over every output of the name), else the material whose source file it is (an earlier
    extraction's: so extracting one file again changes nothing); None for neither (the caller takes the id of
    its file name)."""
    return build_name(db, out) or _source_material(db, out)


def build_metadata(db, out) -> Optional[Dict]:
    """The ``metadata_json`` the pass gives the new material of a scanned output (``inputs``, ``split_from``), or
    None."""
    got = _build_names(db).get(os.path.realpath(str(out)))
    return got[1] if got else None


def _workflow_folder(info: Dict) -> bool:
    """A workflow's own folder: a step's ``.workflow_metadata.json`` names the run's material, a magnetic-order
    branch ``step_<n>_<TYPE>/<core>_<type><n>_f<i>/`` holds the pointer ``magnetic_ordering.json`` (MAG-SPEC
    §12.3: the study folder ``step_<n>_<TYPE>/<run name>/`` beside them holds no job)."""
    folder = Path(info['output_file']).parent
    return (folder / '.workflow_metadata.json').is_file() or (folder / 'magnetic_ordering.json').is_file()


def _filed_material(db, info: Dict, cache: Dict) -> Optional[str]:
    """The material a run's magnetic study (test 0, MAG-g's rule) or its workflow's folder files it under; such a
    run is never renamed by the pass (C2N-36, C3M-14). None for any other run (a run a study lists that is of
    another formula too: it is named as any other run)."""
    import io
    resolve = getattr(db, 'resolve_material_id', None) or (lambda mid: mid)
    with contextlib.redirect_stdout(io.StringIO()):     # distinct_material_id prints the study's warning once
        study_material = _magnetic_study_material(db, info, resolve(info['material_id']), resolve, cache)
    if study_material is not None:
        return study_material
    return resolve(info['material_id']) if _workflow_folder(info) else None


def _input_of(info: Dict) -> Optional[str]:
    return info.get('input_file') or info.get('properties_input')


def _asked_path(info: Dict) -> Path:
    """The path a run is asked by (``names_join``'s tests 2 and 3 read it): its input, else the deck beside its
    output it would have (none exists: the tests read the output)."""
    inp = _input_of(info)
    return Path(inp) if inp else Path(info['output_file']).with_suffix('.d12')


def _runs_as_material(db, members: List[Dict]):
    """Scanned runs not yet recorded, asked as one material (``names_join._Material``): their inputs and outputs,
    nothing stored."""
    from mace.database import names_join
    m = names_join._Material.__new__(names_join._Material)
    m.db, m.id, m.source, m.metadata = db, None, None, {}
    m.calcs = [{'calc_id': str(i), 'input_file': _input_of(info), 'output_file': info['output_file'],
                'code': info.get('code')} for i, info in enumerate(members)]
    m.stored = lambda prefix: iter(())
    return m


def _test_met(m, info: Dict, clock) -> Optional[int]:
    """``material_for``'s tests 2 to 4 of one scanned run against ``m``: the number of the first one met, else
    None (one side unreadable: not met)."""
    from mace.database import names_join as J
    out, inp, code = Path(info['output_file']), _input_of(info), info.get('code')
    return J._ask(m, _asked_path(info), lambda: J._start(Path(inp) if inp else None, out, code), clock,
                  lambda: J._read(out, "final", code))


def _classes(db, members: List[Dict], filed: List[List[Dict]], undecided: Optional[Dict] = None) -> List[List[Dict]]:
    """A group's members (sorted by path) split into classes, after the classes its study or workflow filed
    (``filed``, first): a member joins the first class one of whose runs it meets by tests 2 to 4 (an OPT
    output and its SP: test 3), else starts its own. The order is the paths', so the classes are the same
    whatever order the files were made or found in. ``undecided`` gets {class a member started: (the first class
    it could not be compared with, its question's clock)}."""
    from mace.database import names_join as J
    classes: List[List[Dict]] = [list(c) for c in filed]
    formula = {}

    def formula_of(info):
        key = os.path.realpath(str(info['output_file']))
        if key not in formula:
            got = _structure_key(info['output_file'], info.get('input_file'))
            formula[key] = got[0] if got else None
        return formula[key]
    for info in members:
        clock = J._Clock()
        against = None
        for k, cls in enumerate(classes):
            # outputs that print two formulas are never one material, whatever their decks hold
            a, b = formula_of(info), formula_of(cls[0])
            if a and b and a != b:
                continue
            if _test_met(_runs_as_material(db, cls), info, clock) is not None:
                cls.append(info)
                break
            if clock.timed_out and against is None:
                against = k
        else:
            if against is not None and undecided is not None:
                undecided[len(classes)] = (against, clock)
            classes.append([info])
    return classes


def _note(db, info: Dict, first, new: str, clock) -> str:
    """T-N6 (the structures compared) or T-N7 (they could not be), as ``names_join.material_for`` prints them,
    against ``first``: (material id, its runs in this build or None for the database's rows)."""
    from mace.database import names_join as J
    out, inp = Path(info['output_file']), _input_of(info)
    path = Path(inp) if inp else out
    mine = J._start(Path(inp) if inp else None, out, info.get('code'))
    first_id, runs = first
    m = _runs_as_material(db, runs) if runs else J._Material(db, first_id)
    theirs = next(m.ends(), None) or next(m.others(), None)
    if theirs is None and m.not_opened():
        return J.note_not_opened(path, first_id, new)
    if mine is None or theirs is None or clock.timed_out:
        return J.note_not_compared(path, first_id, new, clock)
    return J.note_differs(path, first_id, theirs, mine, new)


def _class_ids(db, name: str, classes: List[List[Dict]], filed: List[str], cache: Dict,
               undecided: Optional[Dict] = None) -> List[tuple]:
    """(material id, the new material's metadata or None) per class of the group ``name``; the first
    ``len(filed)`` classes are the materials ``filed`` their study or workflow gave. A class proven the same as
    a material of the name (every spelling, through its aliases) or one split off it joins it; the split-offs
    include today's two forms ``<name>_<folder>`` (``_`` kept, as built before 1.2.0, and the cleaned form:
    C2N-212), and each material is compared by what the database stores first, so a moved tree joins its
    materials (C2N-213). The rest: one class and no material of the name: ``name``; else ``names`` run names
    over the classes' first runs (``NiO_A``, ``NiO_B``), each new material recording ``split_from``. Prints
    T-N6/T-N7 against the name's material, or the table (T-N1) for a group no material of the name existed for;
    then T-N7 for each class ``_classes`` started on a pair it could not compare (``undecided``). A new material
    made after a pair was not compared stores ``not_compared``."""
    from mace.core import names
    from mace.database import names_join as J
    undecided = undecided or {}
    resolve = getattr(db, 'resolve_material_id', None)
    if resolve is None:                     # a db without aliases (not a MaterialDatabase): no split-offs
        have = [name] if db.get_material(name) else []
    else:
        have = J._spellings(db, name)
    answers: List[Optional[tuple]] = [(mid, None) for mid in filed] + [None] * (len(classes) - len(filed))
    asked = [(mid, classes[k]) for k, mid in enumerate(filed)] + [(mid, None) for mid in have if mid not in filed]
    # the class's asked members' clocks, one that could not compare a pair kept: its note is T-N7, never T-N6
    clocks: Dict[int, object] = {}
    for k in range(len(filed), len(classes)):
        cls = classes[k]
        cands = [mid for mid in have if mid not in filed]
        if resolve is not None:
            for info in cls:
                cands += [mid for mid in J._split_offs(db, name, _asked_path(info)) if mid not in cands + filed]
        asked += [(mid, None) for mid in cands if mid not in [a[0] for a in asked]]
        for info in cls:
            clock = J._Clock()
            mid = next((mid for mid in cands if _test_met(J._Material(db, mid), info, clock) is not None), None)
            if k not in clocks or (clock.timed_out and not clocks[k].timed_out):
                clocks[k] = clock
            if mid is not None:
                answers[k] = (mid, None)
                break
    new = [k for k, a in enumerate(answers) if a is None]
    if not new:
        return answers
    if not asked and len(classes) == 1:
        return [(name, None)]
    taken = {names.fold(t) for t in J._taken(db)} | {names.fold(a[0]) for a in answers if a}
    firsts = {k: classes[k][0] for k in new}
    run_names, kind = names._distinct([(firsts[k]['output_file'], name) for k in new], taken, True)
    for k in new:
        info = firsts[k]
        mid = run_names[info['output_file']]
        # an alias stands for its material: the pass never names an id without a materials row
        target = resolve(mid) if resolve is not None else mid
        if target != mid:
            answers[k] = (target, None)
            continue
        if have and getattr(db, 'add_material_alias', None) is not None:
            # an older MACE named a split-off with a hash of the folder's path: kept, the new form its alias
            from mace.core.identity import short_hash
            mine = _structure_key(info['output_file'], info.get('input_file'))
            folder = re.sub(r'[^A-Za-z0-9_-]+', '_', Path(info['output_file']).parent.name) or 'run'
            old = _proven_hashed_id(db, have[0], folder, mine, cache) if mine else None
            if old:
                # the structure that made it different, not the folder's path
                key_text = f"{mine[0]}|{'' if mine[1] is None else mine[1]}"
                cand = f"{have[0]}_{folder}_{short_hash(key_text, 6)}"
                db.add_material_alias(cand, old, "1.1.7: location-independent fallback id; the database keeps the "
                                                 "old id")
                print(f"  {info['output_file']}: material {old} keeps its id (an older MACE's); recorded the "
                      f"alias {cand}")
                answers[k] = (old, None)
                continue
        inputs = [{"path": p, "sha256": J._sha256(p)} for p in [_input_of(info)] if p]
        answers[k] = (mid, {"inputs": inputs, "split_from": name} if inputs else {"split_from": name})
        clock = clocks.get(k) or J._Clock()
        if asked and clock.timed_out:
            answers[k][1]["not_compared"] = clock.record(asked[0][0])
        elif k in undecided:
            j, clock_j = undecided[k]
            answers[k][1]["not_compared"] = clock_j.record(answers[j][0])
        if asked:
            print(f"  {_note(db, info, asked[0], mid, clock)}")
    if not asked:
        _print_table(name, classes, answers, kind)
    for k in sorted(set(undecided) & set(new)):
        j, clock_j = undecided[k]
        if answers[k][1] is not None and not (asked and clocks.get(k) is not None and clocks[k].timed_out):
            # the class it could not be compared with: its runs in this build
            print(f"  {_note(db, firsts[k], (answers[j][0], classes[j]), answers[k][0], clock_j)}")
    return answers


def _print_table(name: str, classes: List[List[Dict]], answers: List[tuple], kind: str) -> None:
    """T-N1 for a group the pass named and no material of the name existed for: ``Inputs: <n> files.`` and the
    table File, Runs as, Why (paths relative to the working folder)."""
    from mace.core import names
    members = [(info, answers[k][0]) for k, cls in enumerate(classes) for info in cls]
    why = (names.WHY_REST if kind == "rest" else names.WHY_FOLDER).format(k=len(members), name=name)
    plan = names.NamePlan(rows=[names.NameRow(path=info['output_file'], name=name, key=names.fold(name),
                                              run_name=mid, why=why) for info, mid in members])
    plan.rows.sort(key=lambda r: (names.fold(r.run_name), r.path))
    from mace.utils import ui
    cols = ui._terminal_columns(sys.stdout)          # the lines are printed two columns in
    for line in names.table(plan, relative_to=os.getcwd(), width=None if cols is None else cols - 2):
        print(f"  {line}")


def name_scanned_runs(db, infos: List[Dict], *, fresh: bool = False) -> Dict:
    """The pass before the build makes a row (N-23): the scanned runs not yet recorded (a completed CRYSTAL
    output, a failed or unfinished one, another code's run), from all three creators, grouped by name without
    case. Taken out first and never renamed: a SPOLBP chain's λ = 0 run (``spolbp_reference_material``, asked
    ahead of the pass) and the runs a magnetic study or a workflow's folder files (``_filed_material``: they stand
    in their group as the classes of their materials). Each group, sorted by path, is split into classes
    (``_classes``) and the classes named (``_class_ids``); ``distinct_material_id`` and the creators read the
    answers. ``fresh``: forget an earlier build's answers first. Returns the answers."""
    from mace.core import names
    store = _build_names(db)
    if fresh:
        store.clear()
    groups: Dict[str, Dict[str, Dict]] = {}
    for info in infos:
        out = info.get('output_file')
        if not out or not info.get('material_id') or os.path.realpath(str(out)) in store:
            continue
        if _recorded_material(db, out) or Path(out).stem.endswith("_spolbp_ref"):
            continue
        source = _source_material(db, out) or _waiting_row_material(db, info)
        if source:                  # an earlier extraction's material, or the row a submission left for this run
            store[os.path.realpath(str(out))] = (source, None)
            continue
        groups.setdefault(names.fold(info['material_id']), {})[os.path.realpath(str(out))] = info
    cache: Dict = {}
    for key in sorted(groups):
        members = sorted(groups[key].values(), key=lambda i: str(i['output_file']))
        filed: Dict[str, List[Dict]] = {}
        free = []
        for info in members:
            mid = _filed_material(db, info, cache)
            if mid is None:
                free.append(info)
            else:
                filed.setdefault(mid, []).append(info)
        for mid, runs in filed.items():
            if db.get_material(mid):
                continue
            # a study's material made in this build: its first run's formula, as MAG-g's rule asks once the
            # material exists (a listed run of another formula is named as any other run)
            first = _structure_key(runs[0]['output_file'], runs[0].get('input_file'))
            for info in list(runs[1:]):
                mine = None if _workflow_folder(info) else _structure_key(info['output_file'], info.get('input_file'))
                if first and mine and first[0] != mine[0]:
                    runs.remove(info)
                    free.append(info)
        free.sort(key=lambda i: str(i['output_file']))
        if not free:
            continue
        ids = sorted(filed)
        undecided: Dict = {}
        classes = _classes(db, free, [filed[mid] for mid in ids], undecided)
        for k, (cls, answer) in enumerate(zip(classes, _class_ids(db, free[0]['material_id'], classes, ids, cache,
                                                                  undecided))):
            for info in cls:
                if k >= len(ids) or info in free:
                    store[os.path.realpath(str(info['output_file']))] = answer
    return store


def distinct_material_id(db, calc_info: Dict, cache: Dict) -> str:
    """The material a scanned calculation belongs to: the build's pass's answer (``name_scanned_runs``; a run
    the pass has not seen is a group of its own). Outputs of one name are one material when tests 2 to 4 show
    one structure; different structures become ``mat_A``, ``mat_B`` whatever order they are found in, and a run
    that cannot be shown to be one is kept apart. A calculation already recorded keeps its material: existing
    rows are never renamed. A SPOLBP chain's λ = 0 run is its reference structure's (asked first); a run of a
    magnetic study is the study's material; a workflow step's is its workflow's."""
    material_id = calc_info['material_id']
    out = calc_info.get('output_file')
    if not out:
        return material_id
    recorded = _recorded_material(db, out)
    if recorded:
        return recorded
    reference = spolbp_reference_material(db, out)
    if reference:
        return reference
    # a db without aliases (not a MaterialDatabase) works as before
    resolve = getattr(db, 'resolve_material_id', None) or (lambda mid: mid)
    # a run of a magnetic study is a calculation of the study's material, whatever space group its ordering leaves
    # (MAG-SPEC §5.3): asked before the structure comparison below
    study_material = _magnetic_study_material(db, calc_info, resolve(material_id), resolve, cache)
    if study_material is not None:
        return study_material
    if _workflow_folder(calc_info):
        return resolve(material_id)
    answer = build_name(db, out)
    if answer is None:
        answer = name_scanned_runs(db, [calc_info]).get(os.path.realpath(str(out)), (material_id,))[0]
    return answer


def _correct_calc_type(db, existing: Dict, scanned_type: str) -> None:
    """Give a record the type its output shows, when an older scan typed it
    from the file name (1.1.1 recorded an SP named "X_SLAB_OPT_FSI.out" as
    OPT). Only a plain base type the scan itself writes is corrected: numbered
    types (OPT2, SP2, ...) come from the workflow engine, which knows what it
    ran. The calc_id keeps its old name - other tables refer to it."""
    old = existing.get('calc_type')
    if old not in CALC_TYPE_TO_BUCKET or old == scanned_type:
        return
    try:
        with db._get_connection() as conn:
            conn.execute("UPDATE calculations SET calc_type = ? WHERE calc_id = ?",
                         (scanned_type, existing['calc_id']))
        print(f"  Corrected {existing['calc_id']}: calc type {old} -> {scanned_type} (from its output)")
    except Exception as e:
        print(f"  Could not correct the calc type of {existing['calc_id']}: {e}")


def _stale_for_array_task(existing: Dict, calc_info: Dict) -> bool:
    """True when ``existing`` is a job array task (slurm_job_id A_T) and the
    scanned output is not its own output written after its submission: the
    tasks of an array often share one directory, and a resubmitted deck
    keeps the output of its last run until the task writes a new one."""
    job_id = str(existing.get('slurm_job_id') or '')
    if not re.match(r'^\d+_\d+$', job_id):
        return False
    out = calc_info.get('output_file')
    stem = Path(existing['input_file']).stem if existing.get('input_file') else None
    if not out or not stem or Path(out).stem != stem:
        return True
    submitted = existing.get('submitted_at')
    if not submitted:
        return False
    try:
        return Path(out).stat().st_mtime < datetime.fromisoformat(submitted).timestamp() - 2
    except (OSError, ValueError):
        return True


def _transaction(db):
    """db.transaction() of a MaterialDatabase; no transaction for another db."""
    transaction = getattr(db, 'transaction', None)
    return transaction() if callable(transaction) else contextlib.nullcontext()


def _record_new_run(db, calc_id: str, calc_info: Dict) -> None:
    """What the output tells of a calculation this scan created (mace.database.run_record): its start and end
    as the output prints them (never the scan's clock), and a phonon run's kind as calc_subtype (a FREQ
    printing its phonon bands or DOS). Set after the row exists, never in its calc_id."""
    out = calc_info.get('output_file')
    if not out or not hasattr(db, '_get_connection'):
        return
    from mace.database import run_record
    run_record.store_dates(db, calc_id, out)
    sub = run_record.phonon_subtype(out) if calc_info.get('calc_type') == 'FREQ' else None
    if sub:
        with db._get_connection() as conn:
            conn.execute("UPDATE calculations SET calc_subtype = ? WHERE calc_id = ? AND calc_subtype IS NULL",
                         (sub, calc_id))


def populate_database(completed_calcs: List[Dict], db) -> int:
    """
    Populate database with completed calculations.
    
    Args:
        completed_calcs: List of calculation info from scan_for_completed_calculations
        db: MaterialDatabase instance
        
    Returns:
        Number of calculations added
    """
    added_count = 0
    structures: Dict = {}       # material id -> (formula, space group), for distinct_material_id
    # every output of one name named together, before the first row (a pass the caller ran keeps its answers)
    name_scanned_runs(db, completed_calcs)

    for calc_info in completed_calcs:
        # one transaction per calculation (each db call inside is a savepoint
        # of it): a commit per calculation instead of one per call. The try
        # inside catches every error, so what was written before one is kept
        # and committed, as when each call committed on its own.
        with _transaction(db):
            try:
                duplicate = _check_job_id(db, calc_info)
                if duplicate == 'copy':
                    _complete_left_pending(db, calc_info)
                    continue
                if duplicate == 'drop':
                    calc_info = dict(calc_info, slurm_job_id=None)
                material_id = distinct_material_id(db, calc_info, structures)
                calc_info = dict(calc_info, material_id=material_id)
                calc_type = calc_info['calc_type']
            
                # Check if material exists, create if not
                material = db.get_material(material_id)
                if not material:
                    # Create material with minimal info; the dimensionality is
                    # the one CRYSTAL prints (a molecule was stored as CRYSTAL)
                    print(f"  Creating material: {material_id}")
                    dimensionality = None
                    if calc_info.get('output_file'):
                        try:
                            from mace.utils.formula_extractor import output_dimensionality
                            dimensionality = output_dimensionality(calc_info['output_file'])
                        except Exception:
                            dimensionality = None
                    # a material the pass split off a name records it (split_from) and its input
                    meta = build_metadata(db, calc_info['output_file']) if calc_info.get('output_file') else None
                    db.create_material(
                        material_id=material_id,
                        formula="Unknown",  # Will be updated later from output
                        # Will be updated later; a slab, chain or molecule has none
                        space_group=1 if dimensionality in (None, "CRYSTAL") else None,
                        dimensionality=dimensionality or "CRYSTAL",
                        source_type="d12",
                        source_file=calc_info.get('input_file', 'unknown'),
                        **({'metadata': meta} if meta else {})
                    )
                
                # Create calculation ID
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S%f")[:-3]
                calc_id = f"{material_id}_{calc_type}_{timestamp}"
            
                # Check if this calculation already exists (by output file)
                try:
                    existing_calcs = db.get_material_calculations(material_id)
                except AttributeError:
                    # Fallback for older database interface
                    existing_calcs = []
                    all_calcs = db.get_all_calculations()
                    for calc in all_calcs:
                        if calc.get('material_id') == material_id:
                            existing_calcs.append(calc)
            
                already_exists = False
                for existing in existing_calcs:
                    # Match by output file, or -- for records whose stored output_file
                    # (a submission-time guess set by the executor) differs from the
                    # actual scanned filename -- by work_dir + base calc type. The scan
                    # always emits a BASE calc type (OPT/SP/BAND/...), while the engine
                    # persists NUMBERED steps (OPT2/SP2/BAND3), so compare on the
                    # digit-stripped base or a second OPT/SP would dedup-miss.
                    same_output = _same_path(db, existing.get('output_file'), calc_info.get('output_file'))
                    # The folder match holds only while the record's own output
                    # is not another file on disk: a second job's output in the
                    # same folder is a calculation of its own (test/SP's
                    # 4LG_FSI_2x2_ABAB rerun was skipped, its properties stored
                    # without a calculation). A record of MACE's X_temp.out
                    # copy (1.1.5) is the same job as the X.out beside it.
                    existing_out = _recorded_path(db, existing.get('output_file'))
                    new_out = calc_info.get('output_file')
                    same_workdir = (
                        _same_path(db, existing.get('work_dir'), calc_info.get('work_dir'))
                        and str(existing.get('calc_type') or '').rstrip('0123456789')
                            == str(calc_info.get('calc_type') or '').rstrip('0123456789')
                        # the row's own run: its input's stem is the output's (or MACE's _temp form of it),
                        # never another deck of the folder (NiO_sp_HSE06.d12 beside NiO_sp_PBE.out)
                        and _same_stem(existing.get('input_file'), new_out)
                        and (not existing_out or not os.path.isfile(existing_out)
                             or (bool(new_out) and os.path.isfile(new_out)
                                 and (os.path.samefile(existing_out, new_out)
                                      or _is_temp_copy_of(existing_out, new_out))))
                    )
                    if same_output or same_workdir:
                        already_exists = True
                        if _stale_for_array_task(existing, calc_info):
                            # A job array task is judged from its own output
                            # written after its submission, never an older one.
                            break
                        _correct_calc_type(db, existing, calc_type)
                        # Update status to completed if needed
                        if existing.get('status') != 'completed':
                            job = calc_info.get('slurm_job_id')
                            owner = _job_owner(db, job) if job else None
                            if owner and owner['calc_id'] != existing['calc_id']:
                                job = None      # another calculation has it (unique)
                            db.update_calculation_status(
                                existing['calc_id'],
                                'completed',
                                slurm_job_id=job,
                                output_file=calc_info.get('output_file')
                            )
                            print(f"  Updated {existing['calc_id']} to completed status")
                        break
                    
                if not already_exists:
                    # Create new calculation record
                    calc_id = db.create_calculation(
                        material_id=material_id,
                        calc_type=calc_type,
                        input_file=calc_info.get('input_file') or calc_info.get('properties_input'),
                        work_dir=calc_info.get('work_dir')
                    )
                
                    # Update with completion info; output_file MUST be stored on
                    # the record — the dedup check above compares against it, so
                    # leaving it NULL re-added every calculation on each scan.
                    # A failed update takes the new row back out: a 'pending' row
                    # with no output file was left behind, and the build filed
                    # the output's properties under it.
                    try:
                        db.update_calculation_status(
                            calc_id,
                            'completed',
                            slurm_job_id=calc_info.get('slurm_job_id'),
                            output_file=calc_info.get('output_file')
                        )
                    except Exception:
                        with db._get_connection() as conn:
                            conn.execute("DELETE FROM calculations WHERE calc_id = ?", (calc_id,))
                        raise
                    _record_new_run(db, calc_id, calc_info)
                    # a deck mace next wrote from another code's run: its parent, as the queue records it
                    from mace.codes.next import store_deck_lineage
                    store_deck_lineage(db, calc_id, calc_info.get('input_file'))

                    # Also keep the output file path in the settings JSON
                    if calc_info.get('output_file'):
                        try:
                            # Get current settings
                            current_calc = db.get_calculation(calc_id)
                            if current_calc:
                                import json
                                settings = json.loads(current_calc.get('settings_json') or '{}')
                                settings['output_file'] = calc_info.get('output_file')
                                # Carry the workflow the job belongs to. This scan runs
                                # from the completion callback, where the job script has
                                # exported the authoritative id; without it the record
                                # looks workflow-less and progression cannot resolve the
                                # plan or the output directory from it.
                                env_wfid = os.environ.get('MACE_WORKFLOW_ID')
                                if env_wfid and not settings.get('workflow_id'):
                                    settings['workflow_id'] = env_wfid
                                # a run of a magnetic study: a copy of its study link for display (the study
                                # and pointer files stay the authority)
                                found = _magnetic_study(calc_info)
                                if found is not None:
                                    st, o = found
                                    settings['magnetic'] = {
                                        'study': st.get('study'), 'id': o.get('id'), 'class': o.get('class'),
                                        'fingerprint': o.get('fingerprint'), 'multiple': o.get('multiple'),
                                        'parent_space_group': (st.get('parent') or {}).get('space_group')}
                                db.update_calculation_settings(calc_id, settings)
                        except Exception as e:
                            print(f"  Failed to update output file in settings: {e}")

                    added_count += 1
                    print(f"  Added completed calculation: {calc_id}")
                
            except Exception as e:
                print(f"  Error adding calculation to database: {e}")
                continue
            
    return added_count


def scanned_runs(output_files, completed: List[Dict]) -> List[Dict]:
    """The runs a folder build's pass names (``name_scanned_runs``): the completed CRYSTAL outputs the scan gave
    (``completed``), and of the build's other outputs a CRYSTAL run that did not complete (as
    ``record_unfinished_run`` names it) and another code's run whose input has no run record (named by its file,
    as its record would be; a run record names its material itself)."""
    from mace.utils import db_build
    have = {os.path.realpath(str(c['output_file'])) for c in completed if c.get('output_file')}
    infos = list(completed)
    for f in output_files:
        f = Path(f).resolve()
        if str(f) in have or db_build.temp_copy_of(f) is not None or re.match(r"step_\d+_TAU\d*$", f.parent.parent.name):
            continue
        backend = db_build.other_code(f)
        if backend is not None:
            inp = db_build.code_input_of(backend, f)
            if inp is not None and db_build._sidecar_material(inp) is None:
                infos.append({'material_id': create_material_id_from_file(inp.name), 'output_file': str(f),
                              'input_file': str(inp), 'work_dir': str(f.parent), 'code': backend.name})
            continue
        try:
            with contextlib.redirect_stdout(__import__('io').StringIO()):
                verdict, _ = completion_checker.categorize_output_file(f)
        except Exception:  # boundary: an output the checker cannot read is named when its recorder reads it
            continue
        if not verdict.startswith('complete') and not may_be_running(f, verdict):
            infos.append(_crystal_unfinished_row(f))
    return infos


def _code_run_material(db, out, inp, material_id: str, metadata):
    """Another code's run: the pass's material when the pass named it otherwise than its file's name (a structure
    split off the name, or a material of the name it was proven to be), with that material's metadata; else its
    run record's."""
    got = build_name(db, out)
    if got and got != create_material_id_from_file(Path(inp).name):
        return got, build_metadata(db, out) or metadata
    return material_id, metadata


def store_code_run(db, out, backend, *, register: bool = True) -> Dict:
    """Another code's run (a QE ``.pwo``, a LAMMPS log) into ``db`` the way the queue callback stores it: on
    its calculation row (created first when ``register`` and the output records none: the code, the material
    of its run record - the sidecar beside its input, made first for a hand-written input where the code makes
    one - the formula, the dimensionality its final structure has, the record's run columns and settings),
    then the backend's ``store_run``, then the dates its output gives (mace.database.run_record). Returns
    ``{"status": "extracted"|"skipped"|"failed", "calc_id", "material_id", "stored", "reason"}``. The row's
    material, run columns and settings are ``run_record.code_run_row``'s, as the queue's ``register_run``."""
    from mace import codes
    from mace.core.refusal import RefusedError
    from mace.database import run_record
    from mace.utils import db_build
    out = Path(out).resolve()
    label = codes.entry(backend.name).label
    result = {"status": "skipped", "calc_id": None, "material_id": None, "stored": 0, "reason": None}
    with db._get_connection() as conn:
        calc_id = db_build.calc_for_output(conn, out, _db_folder(db))
    created = False
    if calc_id is None:
        if not register:
            result["reason"] = f"a {label} run is stored on its calculation record: build with --register"
            return result
        if backend.classify(out)[0] != "completed":
            # a failed or unfinished run: its row, with its class and message, and no values (one recorder)
            return record_unfinished_run(db, out, backend) or result
        inp = db_build.code_input_of(backend, out)
        if inp is None:
            result["reason"] = f"no {label} input beside it names the run"
            return result
        try:
            # the row the queue's register_run makes for the same run (one helper)
            with db._get_connection() as conn:      # the parent its record names, checked in this database
                rec = run_record.code_run_row(backend, inp, need_sidecar=True, verify_pseudo=False, conn=conn)
        except (RefusedError, ValueError) as e:     # a hand-written input's run record refused (QC13), or unread
            result["reason"] = str(e)
            return result
        except OSError as e:                        # a file its record reads is missing (WO-3: a LAMMPS .data)
            result["reason"] = _missing_file_reason(e)
            return result
        material_id, formula, metadata = rec["material_id"], rec["formula"], rec["metadata"]
        columns, settings, calc_subtype = rec["columns"], rec["settings"], rec["calc_subtype"]
        material_id, metadata = _code_run_material(db, out, inp, material_id, metadata)
        if not db.get_material(material_id):
            from mace.core.dimensionality import DIM_LABELS
            final = backend.final_structure(out)
            dim = DIM_LABELS.get(sum(1 for x in final.pbc if x)) if final is not None else None
            db.create_material(material_id=material_id, formula=formula,
                               dimensionality=dim or rec.get("dimensionality") or 'CRYSTAL',
                               source_type=inp.suffix.lstrip('.'), source_file=str(inp), metadata=metadata)
        text = inp.read_text(errors='replace')
        calc_type = backend.calc_kind_of_input(inp, text) or backend.calc_kind_of_output(
            out, out.read_text(errors='replace')) or 'SP'
        calc_id = db.create_calculation(material_id=material_id, calc_type=calc_type, calc_subtype=calc_subtype,
                                        input_file=str(inp), work_dir=str(out.parent), settings=settings or None)
        db.store_run_columns(calc_id, **columns)
        run_record.store_edge(db, calc_id, rec["edge"])
        db.update_calculation_status(calc_id, 'completed', output_file=str(out))
        created = True
    row = db.get_calculation(calc_id)
    result.update(calc_id=calc_id, material_id=row['material_id'])
    recorded = _settings_of(row).get('run_mode') == RECORDED
    if recorded and backend.classify(out)[0] != "completed":
        # a run a build recorded as failed, read again: the same row brought up to date, never a second one
        return record_unfinished_run(db, out, backend) or result
    try:
        with run_record.recording(backend):         # a run without its pseudopotential files (U-300)
            stored = backend.store_run(db, out, material_id=row['material_id'], calc_id=calc_id)
    except (RefusedError, OSError) as e:
        if created:                             # the row exists for its stored rows: none were written
            with db._get_connection() as conn:
                conn.execute("DELETE FROM calculations WHERE calc_id = ?", (calc_id,))
            result["calc_id"] = None
        if isinstance(e, OSError):              # WO-3: skipped with the reason, the build goes on
            result.update(status="skipped", reason=_missing_file_reason(e))
        else:
            result.update(status="failed", reason=str(e))
        return result
    if recorded and row.get('status') != 'completed':
        # the recorded failure, run again to its normal end: the same row, now completed
        db.update_calculation_status(calc_id, 'completed', output_file=str(out))
        with db._get_connection() as conn:
            conn.execute("UPDATE calculations SET error_type = NULL, error_message = NULL WHERE calc_id = ?",
                         (calc_id,))
    run_record.store_dates(db, calc_id, out)
    notes = list(stored.get('notes') or [])
    if stored.get('input_edit'):
        # the input was changed after MACE wrote it (LIV D6): the line its store returns, printed by the build
        notes.insert(0, stored['input_edit'])
    result.update(status="extracted", stored=len(stored.get('stored') or []), notes=notes)
    return result


def _missing_file_reason(e: OSError) -> str:
    """A skipped run's reason for an ``OSError`` reading one of its files (WO-3: a LAMMPS run whose ``.data``
    file is not beside its log)."""
    name = Path(e.filename).name if getattr(e, 'filename', None) else None
    if isinstance(e, FileNotFoundError) and name and name.endswith('.data'):
        return f"its data file {name} is not beside the run"
    if name:
        return f"{name} cannot be read: {e.strerror or e}"
    return f"one of its files cannot be read: {e}"


#: ``settings_json.run_mode`` of a row the folder build made for a run that did not complete (DBV-SPEC §4.6):
#: no recovery, drain, budget move or plan acts on it, and a rerun to its normal end completes the same row
RECORDED = "recorded"


def _settings_of(row) -> Dict:
    try:
        settings = json.loads((row or {}).get('settings_json') or '{}')
    except (TypeError, ValueError):
        return {}
    return settings if isinstance(settings, dict) else {}


def _crystal_unfinished_row(out: Path) -> Dict:
    """What the scan (``scan_for_completed_calculations``) gives a CRYSTAL run it registers, for one that did not
    complete: the material (the workflow folder's, else the canonical id of the name), its deck (the .d12, else
    the .d3 of a properties run) and the deck's calculation type (else the name's)."""
    material_id = create_material_id_from_file(out.name)
    meta_file = out.parent / '.workflow_metadata.json'
    if meta_file.is_file():
        try:
            meta = json.loads(meta_file.read_text())
        except (OSError, ValueError):
            meta = None
        if isinstance(meta, dict) and isinstance(meta.get('material_id'), str) and meta['material_id']:
            material_id = meta['material_id']
    deck = next((p for p in (out.with_suffix('.d12'), out.parent / f"{out.stem}_temp.d12", out.with_suffix('.d3'),
                             out.with_suffix('.D3')) if p.is_file()), None)
    from mace.submission.site import deck_calc_type
    calc_type = deck_calc_type(deck) if deck is not None else None
    if not calc_type:
        from mace.utils.calc_detection import calc_type_from_filename
        calc_type = calc_type_from_filename(out)
    if not calc_type or calc_type == 'SCF':
        calc_type = 'SP'
    return {'material_id': material_id, 'calc_type': calc_type, 'output_file': str(out),
            'input_file': str(deck) if deck is not None else None, 'work_dir': str(out.parent)}


#: an output with no verdict (still written, or stopped without a word) changed within this many seconds is not
#: recorded: its run may still be going (a limit, not a setting: DBV-SPEC §4.6)
RUNNING_WINDOW_S = 3600
MAY_BE_RUNNING = "an output with no verdict, changed in the last 60 minutes: it may still be running"


def may_be_running(out, verdict: str) -> bool:
    """True for an output with no verdict (CRYSTAL's ``ongoing``/``unknown``, another code's ``running``/
    ``unknown``) written to within ``RUNNING_WINDOW_S``."""
    if verdict not in ("ongoing", "unknown", "running"):
        return False
    try:
        return (datetime.now().timestamp() - Path(out).stat().st_mtime) < RUNNING_WINDOW_S
    except OSError:
        return False


def record_unfinished_run(db, out, backend=None) -> Optional[Dict]:
    """A run of any code (CRYSTAL, a QE ``.pwo``, a LAMMPS log) that did not complete, recorded by the folder
    build (round 145; DBV-SPEC §12.1 WO-4 (1)): one calculation row, status ``failed``, with the class and the
    message the queue gives the same output (``analyze_calculation_error``: the code's own classifier), the
    dates the output gives, ``settings_json.run_mode = "recorded"`` and no values. A second build of the same
    output brings the same row up to date. Returns ``{"status": "recorded", "calc_id", "material_id",
    "error_type", "error_message", "stored": 0, "reason"}``; ``{"status": "skipped", ..., "reason"}`` when the
    run cannot be recorded; None when ``out`` completed or a calculation MACE ran records it (the build reads
    those as before)."""
    import io
    from mace import codes
    from mace.core.refusal import RefusedError
    from mace.database import run_record
    from mace.queue.manager import EnhancedCrystalQueueManager
    from mace.utils import db_build
    out = Path(out).resolve()
    if backend is None:
        backend = db_build.other_code(out)
    if backend is not None:
        verdict = backend.classify(out)[0]
        if verdict == "completed":
            return None
        label = codes.entry(backend.name).label
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            verdict, _ = completion_checker.categorize_output_file(out)
        if verdict.startswith('complete'):
            return None
        label = "CRYSTAL"
    result = {"status": "skipped", "calc_id": None, "material_id": None, "stored": 0, "reason": None,
              "error_type": None, "error_message": None}
    if may_be_running(out, verdict):
        result["reason"] = MAY_BE_RUNNING
        return result
    with db._get_connection() as conn:
        calc_id = db_build.calc_for_output(conn, out, _db_folder(db))
    if calc_id is not None:
        row = db.get_calculation(calc_id) or {}
        if row.get('output_file') and not _same_path(db, row['output_file'], str(out)):
            calc_id = None                  # the folder's only calculation, of another output: not this run's
        elif _settings_of(row).get('run_mode') != RECORDED:
            return None                     # a run MACE submitted or ran: its own record, read as before
    if calc_id is None and backend is not None:
        inp = db_build.code_input_of(backend, out)
        if inp is None:
            result["reason"] = f"no {label} input beside it names the run"
            return result
        try:
            # the row the queue's register_run makes (one helper), as for a completed run; a hand-written
            # input with no run record gets one read from the input (from_input: nothing is written)
            with db._get_connection() as conn:      # the parent its record names, checked in this database
                rec = run_record.code_run_row(backend, inp, need_sidecar=True, verify_pseudo=False,
                                              from_input=True, conn=conn)
        except (RefusedError, ValueError) as e:
            result["reason"] = str(e)
            return result
        except OSError as e:
            result["reason"] = _missing_file_reason(e)
            return result
        material_id, metadata = _code_run_material(db, out, inp, rec["material_id"], rec["metadata"])
        if not db.get_material(material_id):
            # the dimensionality the run declared (its run record's), never CRYSTAL for another code's slab
            db.create_material(material_id=material_id, formula=rec["formula"],
                               dimensionality=rec.get("dimensionality") or 'CRYSTAL',
                               source_type=inp.suffix.lstrip('.'), source_file=str(inp), metadata=metadata)
        text = inp.read_text(errors='replace')
        calc_type = backend.calc_kind_of_input(inp, text) or backend.calc_kind_of_output(
            out, out.read_text(errors='replace')) or 'SP'
        calc_id = db.create_calculation(material_id=material_id, calc_type=calc_type, calc_subtype=rec["calc_subtype"],
                                        input_file=str(inp), work_dir=str(out.parent),
                                        settings={**(rec["settings"] or {}), 'run_mode': RECORDED})
        db.store_run_columns(calc_id, **rec["columns"])
        run_record.store_edge(db, calc_id, rec["edge"])
        row = db.get_calculation(calc_id) or {}
    elif calc_id is None:
        info = _crystal_unfinished_row(out)
        material_id = distinct_material_id(db, info, {})
        placeholder = not db.get_material(material_id)
        if placeholder:
            try:
                from mace.utils.formula_extractor import output_dimensionality
                dimensionality = output_dimensionality(str(out))
            except (OSError, ValueError, IndexError):     # a run that stopped before its geometry
                dimensionality = None
            meta = build_metadata(db, out)
            db.create_material(material_id=material_id, formula="Unknown",   # a slab, chain or molecule: no group
                               space_group=1 if dimensionality in (None, "CRYSTAL") else None,
                               dimensionality=dimensionality or "CRYSTAL", source_type="d12",
                               source_file=info['input_file'] or 'unknown', **({'metadata': meta} if meta else {}))
        calc_id = db.create_calculation(material_id=material_id, calc_type=info['calc_type'],
                                        input_file=info['input_file'], work_dir=info['work_dir'],
                                        settings={'run_mode': RECORDED, 'output_file': str(out)})
        from mace.codes.next import store_deck_lineage      # the parent its deck's record names: it never completes
        store_deck_lineage(db, calc_id, info['input_file'])
        if placeholder:
            # no extraction follows a recorded run, so the placeholder gets its formula, space group and
            # dimensionality here, from the cell the output printed: the extractor's own fill of a placeholder
            from mace.codes.crystal.properties.extractor import CrystalPropertyExtractor
            filler = CrystalPropertyExtractor.__new__(CrystalPropertyExtractor)
            filler._db = db                 # the build's database (the extractor's lazy db reads it)
            filler._fill_placeholder_material(material_id, {}, out, calc_id)
        row = db.get_calculation(calc_id) or {}
    # the class and the message the queue gives the same output, never an empty message
    view = dict(row, output_file=str(out), slurm_state=None)
    error_type, message = EnhancedCrystalQueueManager.__new__(
        EnhancedCrystalQueueManager).analyze_calculation_error(view)
    error_type = error_type or 'UNKNOWN_END'
    message = (message or '').strip() or "No verdict in the output; it may have been stopped"
    db.update_calculation_status(calc_id, 'failed', output_file=str(out), error_type=error_type,
                                 error_message=message)
    run_record.store_dates(db, calc_id, out)
    result.update(status="recorded", calc_id=calc_id, material_id=row.get('material_id'), error_type=error_type,
                  error_message=message, reason=f"recorded as failed ({error_type}): {message}")
    return result


def main():
    """CLI interface for testing."""
    import argparse
    from mace.database.materials import MaterialDatabase
    
    parser = argparse.ArgumentParser(description="Populate database with completed calculations")
    parser.add_argument("scan_dir", help="Directory to scan for completed calculations")
    parser.add_argument("--db", default="materials.db", help="Database path")
    parser.add_argument("--include-hidden", action="store_true", help="Also read hidden folders and file names")
    
    args = parser.parse_args()
    
    # Initialize database
    db = MaterialDatabase(args.db)
    
    # Scan for completed calculations
    print(f"Scanning {args.scan_dir} for completed calculations...")
    completed_calcs = scan_for_completed_calculations(Path(args.scan_dir), include_hidden=args.include_hidden)
    print(f"Found {len(completed_calcs)} completed calculations")
    
    if completed_calcs:
        # Populate database
        added = populate_database(completed_calcs, db)
        print(f"Added {added} new calculations to database")
        
        # Show summary
        from mace.core.screen_rows import runs     # calculation runs, not machine-learned pre-screens
        materials = db.get_all_materials()
        calcs = runs(db.get_all_calculations())
        print(f"\nDatabase now contains:")
        print(f"  - {len(materials)} materials")
        print(f"  - {len(calcs)} calculations")


if __name__ == "__main__":
    main()