"""Hand-written pw.x inputs (contracts/QE.md QC13; third-round ruling B13 "b"): the one code path that gives an
input without a MACE sidecar its two sidecars, before it runs.

- ``ensure_sidecar(inp, *, periodicity=None, write=True)``: ``(sidecar, checksums)``. A ``<name>.mace.json``
  already beside the input is read as it is; otherwise one is made from the input (material id from the input
  file name, periodicity from ``assume_isolated`` and the cell or ``periodicity``, the intent from
  ``QEBackend.intent_from_input``: the pseudopotentials' method when the input names none,
  ``run.qe.foreign_input = true`` and the features MACE has not validated) and,
  with ``write``, written with ``<name>.pseudo.sha256`` (the UPF files ``ATOMIC_SPECIES`` names). A file that
  is not in the pseudopotential folder is refused before anything runs; so is a list with no file. The input
  itself is never rewritten. ``mace run`` calls it (``runtime.local_generation_env``); ``mace submit`` and the
  ingest of a sidecar-less output call the same function.
- ``pseudo_folder(inp)``: where pw.x reads the UPF files of ``inp``: its ``pseudo_dir`` (relative to the input's
  folder), else ``$ESPRESSO_PSEUDO``, else ``$HOME/espresso/pseudo/`` (INPUT_PW ``pseudo_dir``);
- ``run_layout(inp)``: the job script's generation-time folders for ``inp`` (``runtime.generation_env``).
- ``input_state(inp, sidecar)``: None (the record holds no ``run.inputs``: written before the hashes, no claim),
  ``"unchanged"`` or ``"hand_edited"`` (a file MACE wrote changed since; LIV-SPEC work order D6). On
  ``hand_edited`` ``ensure_sidecar`` rebuilds the record from the text (``run.input_edit``, the new
  ``run.inputs``, the flag ``hand_edited``); ``edit_line`` is the line ``mace run``, ``mace submit`` and ingest
  print for such a record. LAMMPS uses the same ``input_state`` (``codes/lammps/runtime.py``).
"""
import hashlib
import contextlib
import contextvars
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MATERIAL_ID_NOTE = "material id from the input file name (hand-written input)"
_PERIODICITY = {(True, True, True): 3, (True, True, False): 2, (False, False, False): 0}
HAND_EDITED = "hand_edited"
EDIT_LINE = "{name}: hand-edited (changed after MACE wrote it); stored with the settings its text gives"


class ForeignInputError(ValueError):
    """A hand-written input that cannot be run as it is (the message says why)."""


def _parsed(inp: Path):
    from mace.codes.qe import read
    return read.parse_input(Path(inp))


def _control(parsed) -> Dict[str, Any]:
    return dict(parsed.namelists.get("control", {}))


def pseudo_folder(inp: Path, parsed=None) -> Path:
    """The folder pw.x reads the UPF files of ``inp`` from: ``pseudo_dir`` (a relative one from the input's
    folder), else ``$ESPRESSO_PSEUDO``, else ``$HOME/espresso/pseudo/``."""
    inp = Path(inp)
    parsed = parsed if parsed is not None else _parsed(inp)
    pd = _control(parsed).get("pseudo_dir")
    if isinstance(pd, str) and pd.strip():
        p = Path(os.path.expanduser(pd.strip()))
        return Path(os.path.normpath(p if p.is_absolute() else inp.parent.resolve() / p))
    env = os.environ.get("ESPRESSO_PSEUDO")
    if env:
        return Path(os.path.normpath(os.path.expanduser(env)))
    return Path.home() / "espresso" / "pseudo"


def _relative(value: Any, default: str) -> str:
    if not isinstance(value, str) or not value.strip():
        return default
    v = os.path.normpath(value.strip())
    return v if v != "." or default == "." else default


def run_layout(inp: Path, parsed=None) -> Dict[str, str]:
    """``pseudo_src`` (the absolute pseudopotential folder), ``pseudo_run`` (where the job script stages the
    files: a relative ``pseudo_dir``, else ``pseudo``), ``outdir`` (the input's, default ``.``: INPUT_PW's
    ``'./'``) and ``prefix`` (default ``pwscf``) of ``inp``."""
    parsed = parsed if parsed is not None else _parsed(inp)
    c = _control(parsed)
    pd = c.get("pseudo_dir")
    rel = isinstance(pd, str) and pd.strip() and not os.path.isabs(os.path.expanduser(pd.strip()))
    return {"pseudo_src": str(pseudo_folder(inp, parsed)),
            "pseudo_run": _relative(pd, "pseudo") if rel else "pseudo",
            "outdir": os.path.normpath(c["outdir"].strip()) if isinstance(c.get("outdir"), str)
            and c["outdir"].strip() else ".",
            "prefix": c["prefix"].strip() if isinstance(c.get("prefix"), str) and c["prefix"].strip() else "pwscf"}


def mace_written(sidecar: Any) -> bool:
    """True for a sidecar MACE's writer made (not one made here for a hand-written input)."""
    qe = ((sidecar or {}).get("run") or {}).get("qe") or {}
    return not qe.get("foreign_input")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def input_file(inp: Path, entry: Any) -> Optional[Path]:
    """The file a ``run.inputs`` entry names, beside ``inp`` under ``inp``'s own name (``<job>.pwi`` main,
    ``<job>.lmp`` main and ``<job>.data`` data: the record follows a copied or renamed input), else None."""
    if not isinstance(entry, dict) or not isinstance(entry.get("file"), str):
        return None
    return Path(inp).with_suffix(Path(entry["file"]).suffix)


def edited_files(inp: Path, sidecar: Any) -> Optional[List[str]]:
    """The files of the record's ``run.inputs`` (beside ``inp``) whose bytes no longer have the recorded sha256;
    None when the record holds no ``run.inputs``. A listed file that is gone raises ``OSError``."""
    run = sidecar.get("run") if isinstance(sidecar, dict) else None
    inputs = run.get("inputs") if isinstance(run, dict) else None
    if not isinstance(inputs, list) or not inputs:
        return None
    files = [(input_file(inp, e), e) for e in inputs]
    return [p.name for p, e in files if p is not None and file_sha256(p) != e.get("sha256")]


def input_state(inp: Path, sidecar: Any) -> Optional[str]:
    """None (no ``run.inputs``: the record makes no claim), ``"unchanged"`` or ``"hand_edited"``."""
    changed = edited_files(inp, sidecar)
    if changed is None:
        return None
    return HAND_EDITED if changed else "unchanged"


def hand_edited(sidecar: Any) -> bool:
    """The record says its input was edited after MACE wrote it (``run.input_edit``)."""
    run = sidecar.get("run") if isinstance(sidecar, dict) else None
    edit = run.get("input_edit") if isinstance(run, dict) else None
    return isinstance(edit, dict) and edit.get("state") == HAND_EDITED


def edit_line(inp: Path, sidecar: Any) -> Optional[str]:
    """The one line ``mace run``, ``mace submit`` and ingest print for a hand-edited input, else None."""
    return EDIT_LINE.format(name=Path(inp).name) if hand_edited(sidecar) else None


def _species_files(parsed) -> List[Tuple[str, str]]:
    seen, out = set(), []
    for label, (_mass, name) in parsed.species.items():
        if name not in seen:
            seen.add(name)
            out.append((label, name))
    return out


def _read_checksums(path: Path) -> List[Tuple[str, str]]:
    out = []
    for line in path.read_text().splitlines():
        words = line.split(None, 1)
        if len(words) == 2:
            out.append((words[0], words[1].strip().lstrip("*")))
    return out


def _sidecar(inp: Path, parsed, files: Dict[str, Any], periodicity: Optional[int]) -> Dict[str, Any]:
    from mace.codes.base import has_facet
    from mace.codes.qe.backend import QEBackend
    from mace.codes.qe.read import intent_from_input
    from mace.core.identity import canonical_json, material_id_from_file
    backend = QEBackend()
    if has_facet(backend, "electronic"):
        intent = backend.intent_from_input(inp)     # without input_dft: the method its pseudopotentials give
    else:
        intent = intent_from_input(inp)
    if periodicity is None:
        periodicity = _PERIODICITY.get(tuple(parsed.pbc), 3)
    c = _control(parsed)
    sysnl = dict(parsed.namelists.get("system", {}))
    kmesh = None
    if intent.kmesh is not None:
        kmesh = {"grid": list(intent.kmesh.grid), "shift": list(intent.kmesh.shift), "rule": intent.kmesh.rule,
                 "notes": [], "n_irr": None}
    return {"schema": 1, "material_id": material_id_from_file(str(inp)), "material_id_note": MATERIAL_ID_NOTE,
            "periodicity": periodicity,
            "run": {"code": "qe", "code_version": None, "flags_json": "{}", "geometry_source_calc_id": None,
                    "kmesh": kmesh,
                    "method_json": None if intent.method is None else canonical_json(intent.method.to_dict()),
                    "options": {}, "pseudo": {"files": files, "source": "user"},
                    "qe": {"foreign_input": True, "unvalidated_features": list(parsed.unvalidated_features),
                           "calculation": str(c.get("calculation", "scf")),
                           "assume_isolated": str(sysnl.get("assume_isolated", "none")),
                           "nspin": sysnl.get("nspin", 1), "notes": list(parsed.notes)}}}


#: the note of a run record made with ``missing_pseudo="record"`` (U-300: a folder build of a run whose
#: pseudopotential files are not in its pseudopotential folder)
PSEUDO_NOT_VERIFIED = "pseudopotential files not found: not verified"

_RECORDING = contextvars.ContextVar("mace_qe_foreign_recording", default=False)


@contextlib.contextmanager
def recording():
    """Inside it every ``ensure_sidecar`` reads ``missing_pseudo="record"``: a folder build records a run whose
    pseudopotential files are not there, through every reader of its run record (U-300)."""
    token = _RECORDING.set(True)
    try:
        yield
    finally:
        _RECORDING.reset(token)


def ensure_sidecar(inp: Path, *, periodicity: Optional[int] = None, write: bool = True,
                   missing_pseudo: str = "refuse") -> Tuple[Dict[str, Any], List[Tuple[str, str]]]:
    """``(sidecar, checksums)`` of the pw.x input ``inp``; ``checksums`` holds ``(sha256, file)`` pairs.

    Beside a MACE sidecar nothing is written: the sidecar and ``<name>.pseudo.sha256`` are read, unless the record
    says the input changed since MACE wrote it (``input_state``): then the record is rebuilt from the input
    (``_rebuilt``) and, with ``write``, written. Without one, both are made from the input and, with ``write``,
    written (an existing ``.pseudo.sha256`` is kept only with an existing sidecar). Raises ``ForeignInputError``
    for an input that cannot run: an unreadable structure, no file in ``ATOMIC_SPECIES``, or a file that is not
    in the pseudopotential folder. With ``missing_pseudo="record"`` (the folder build, U-300) a file that is not
    there is listed in the record as not found, with the note ``PSEUDO_NOT_VERIFIED``, and nothing is raised for
    it; a record made so is checked again by the default ``"refuse"`` (``mace run``, ``mace submit``)."""
    inp = Path(inp)
    if _RECORDING.get():
        missing_pseudo = "record"
    side, sums = inp.with_suffix(".mace.json"), inp.with_suffix(".pseudo.sha256")
    if side.is_file():
        try:
            data = json.loads(side.read_text())
        except ValueError as exc:
            raise ForeignInputError(f"{side.name} is not readable JSON ({exc}); nothing was run")
        if not isinstance(data, dict):
            raise ForeignInputError(f"{side.name} is not a MACE sidecar; nothing was run")
        if input_state(inp, data) != HAND_EDITED:
            if missing_pseudo == "refuse" and _not_verified(data):
                # a record a folder build made without the files: the run still needs them (QC13)
                parsed = _parsed(inp)
                _user_files(inp, parsed, _named(inp, parsed))
            return data, (_read_checksums(sums) if sums.is_file() else [])
        sidecar, checksums, new_sums = _rebuilt(inp, data, periodicity)
        if write:
            if new_sums:
                sums.write_text("".join(f"{sha}  {name}\n" for sha, name in checksums))
            side.write_text(json.dumps(sidecar, sort_keys=True, separators=(",", ":")) + "\n")
        return sidecar, checksums
    parsed = _parsed(inp)
    named = _named(inp, parsed)
    files, checksums = _user_files(inp, parsed, named, missing_pseudo)
    sidecar = _sidecar(inp, parsed, files, periodicity)
    if any(isinstance(v, dict) and v.get("found") is False for v in files.values()):
        sidecar["run"]["pseudo"]["note"] = PSEUDO_NOT_VERIFIED
    if write:
        sums.write_text("".join(f"{sha}  {name}\n" for sha, name in checksums))
        side.write_text(json.dumps(sidecar, sort_keys=True, separators=(",", ":")) + "\n")
    return sidecar, checksums


def _named(inp: Path, parsed) -> List[Tuple[str, str]]:
    if parsed.refusal is not None:
        raise ForeignInputError(f"{inp.name}: {parsed.refusal}")
    named = _species_files(parsed)
    if not named:
        raise ForeignInputError(f"{inp.name} names no pseudopotential file in ATOMIC_SPECIES: there is nothing "
                                "to check before pw.x runs; nothing was run")
    return named


def _not_verified(data) -> bool:
    """Whether a run record lists a pseudopotential file as not found (``missing_pseudo="record"``)."""
    run = data.get("run") if isinstance(data, dict) else None
    pseudo = run.get("pseudo") if isinstance(run, dict) else None
    files = pseudo.get("files") if isinstance(pseudo, dict) else None
    return isinstance(files, dict) and any(isinstance(v, dict) and v.get("found") is False for v in files.values())


def _user_files(inp: Path, parsed, named, missing_pseudo: str = "refuse") -> Tuple[Dict[str, Any], List[Tuple[str, str]]]:
    """The hand-written path's pseudopotential record of ``named`` (the files in ``pseudo_folder``) and checksums;
    with ``missing_pseudo="record"`` a file that is not there is recorded as ``{"file", "found": False}``."""
    from mace.codes.qe import pseudo_files
    from mace.core.refusal import RefusedError
    folder = pseudo_folder(inp, parsed)
    absent = {}
    for label, name in named:
        if not (folder / name).is_file():
            if missing_pseudo != "record":
                raise ForeignInputError(f"{name} named in ATOMIC_SPECIES is not in\n  {folder}")
            absent[label] = {"file": name, "found": False}
    present = [(label, name) for label, name in named if label not in absent]
    try:
        described = pseudo_files.describe({label: folder / name for label, name in present}, source="user") \
            if present else {}
    except RefusedError as exc:
        raise ForeignInputError(str(exc))
    files = {label: {"file": pf.file, "pseudo_type": pf.pseudo_type, "sha256": pf.sha256,
                     "z_valence": pf.z_valence} for label, pf in described.items()}
    files.update(absent)
    return files, [(file_sha256(folder / name), name) for _label, name in present]


def _rebuilt(inp: Path, old: Dict[str, Any], periodicity: Optional[int]):
    """``(record, checksums, new checksums file)`` of a MACE input edited after MACE wrote it (work order D6): the
    record the hand-written path makes from the text (``_sidecar``: method, k-mesh, periodicity and unvalidated
    features as ``QEBackend.intent_from_input`` reads them), keeping the old record's material id, parent, geometry
    source and recovery history. The old per-option map is dropped (it described a text that no longer exists).
    The pseudopotential record stays the old one when every file the text names is in it (the job script stages
    it as before); else the files are checked and described as for a hand-written input."""
    from mace.core.identity import canonical_json
    parsed = _parsed(inp)
    named = _named(inp, parsed)
    old_run = old.get("run") if isinstance(old.get("run"), dict) else {}
    old_qe = old_run.get("qe") if isinstance(old_run.get("qe"), dict) else {}
    pseudo = old_run.get("pseudo") if isinstance(old_run.get("pseudo"), dict) else {}
    by_name = {v.get("file"): v for v in (pseudo.get("files") or {}).values() if isinstance(v, dict)}
    sysnl = dict(parsed.namelists.get("system", {}))
    if periodicity is None and str(sysnl.get("assume_isolated", "none")) == old_qe.get("assume_isolated", "none") \
            and isinstance(old.get("periodicity"), int):
        periodicity = old["periodicity"]            # the text says what it said: a 1D cell stays 1D
    kept = all(name in by_name for _label, name in named)
    if kept:
        files = {label: by_name[name] for label, name in named}
        sums = inp.with_suffix(".pseudo.sha256")
        checksums = _read_checksums(sums) if sums.is_file() else []
    else:
        files, checksums = _user_files(inp, parsed, named)
    sidecar = _sidecar(inp, parsed, files, periodicity)
    run = sidecar["run"]
    if kept:
        run["pseudo"] = {**pseudo, "files": files}
        run["qe"].pop("foreign_input")                  # MACE's input, edited: not a hand-written one
    for key in ("material_id", "material_id_note"):
        if old.get(key) is not None:
            sidecar[key] = old[key]
        else:
            sidecar.pop(key, None)
    for key in ("parent", "geometry_source_calc_id"):
        if old_run.get(key) is not None:
            run[key] = old_run[key]
    if old_qe.get("recovery"):
        run["qe"]["recovery"] = old_qe["recovery"]
    try:
        charge = float(sysnl.get("tot_charge", 0))
        run["charge"] = int(charge) if charge.is_integer() else charge
    except (TypeError, ValueError):
        pass
    run["flags_json"] = canonical_json({HAND_EDITED: True})
    run["input_edit"] = {"state": HAND_EDITED, "files": edited_files(inp, old)}
    run["inputs"] = [{"file": inp.name, "role": "main", "sha256": file_sha256(inp)}]
    return sidecar, checksums, not kept
