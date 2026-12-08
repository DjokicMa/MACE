"""The one lookup of QE pseudopotential files: a user folder or a family manifest (contracts/QE.md Q16).

``find`` applies the file rule (per element exactly one file matching ``^<El>([._-].*)?\\.(upf|UPF)$``)
to a folder in one pass and returns every R11/R12 refusal at once, without hashing. ``describe``
reads each found file once for its sha256, its valence charge (the ``z_valence`` attribute of
``<PP_HEADER>``, UPF v2, as pw.x reads it) and its ``pseudo_type``. ``from_manifest`` does the same
for a family's files listed in its manifest, checking every sha256. The writer, the run record and
the family installer call these functions and never re-implement the rule.

Standard library plus ``mace.core.refusal``; imports nothing else from MACE.
"""
import dataclasses
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from mace.core.refusal import Refusal, RefusedError

# Reason strings (contracts/QE.md Q18; R10 as QC16 supersedes it, R12 as FIX-QE PQX-7 supersedes it).
R10 = ("no Quantum ESPRESSO pseudopotential family is available: MACE's bundled families failed their checksum; "
       "reinstall MACE, or set pseudo_dir in the qe table of site.toml")
R11 = "{label} has no pseudopotential for {element}"
R12 = "the user pseudopotential folder holds more than one file for {element}: keep one"
R26 = "the pseudopotential file {file} gives no z_valence in its PP_HEADER"

USER = "user"                                     # PseudoFile.source of a user folder's files
USER_LABEL = "the user pseudopotential folder"    # the {label} of R11 for a user folder

_ELEMENT = re.compile(r"[A-Z][a-z]{0,2}")
_HEADER = re.compile(rb"<PP_HEADER\b([^>]*)>")
_ATTRIBUTE = re.compile(r"""([A-Za-z_][\w.-]*)\s*=\s*(?:"([^"]*)"|'([^']*)')""")


@dataclasses.dataclass(frozen=True)
class PseudoFile:
    """One element's pseudopotential file as a run stages and records it."""
    element: str                  # "Fe"
    file: str                     # the file name ATOMIC_SPECIES names: "Fe_std.upf"
    path: Path                    # where it is read from
    sha256: str                   # hex digest of the file's bytes
    z_valence: float              # valence charge (starting_magnetization = m / z_valence)
    pseudo_type: Optional[str]    # <PP_HEADER pseudo_type>: "NC", "US", "PAW", ...; None when absent
    source: str                   # "user" or the family id


def _refusal(reason: str, element: Optional[str]) -> Refusal:
    return Refusal(reason, axis="method", value=element, code="qe", category="model")


def _elements(elements: Iterable[str]) -> List[str]:
    out: List[str] = []
    for el in elements:
        if not isinstance(el, str) or not _ELEMENT.fullmatch(el):
            raise ValueError(f"an element symbol is needed (e.g. 'Fe'), got {el!r}")
        if el not in out:
            out.append(el)
    return out


def file_pattern(element: str) -> "re.Pattern[str]":
    """The file rule for one element: ``<El>``, then nothing or ``.``/``_``/``-`` and anything, then
    ``.upf`` or ``.UPF`` (case-sensitive: ``F`` never takes ``Fe.upf``)."""
    return re.compile(r"^%s([._-].*)?\.(upf|UPF)$" % re.escape(element))


def find(folder, elements: Iterable[str], *, label: str = USER_LABEL
         ) -> Tuple[Dict[str, Path], Tuple[Refusal, ...]]:
    """Each element's one file in ``folder`` and every refusal, in one pass over the folder (M5).

    An element with no matching file is refused with R11 (``label`` names the folder, by default
    the user folder), one with more than one with R12; neither is hashed or read. A folder that does
    not exist holds no file, so every element is refused with R11."""
    els = _elements(elements)
    folder = Path(folder)
    names = sorted(p.name for p in folder.iterdir() if p.is_file()) if folder.is_dir() else []
    found: Dict[str, Path] = {}
    refusals: List[Refusal] = []
    for el in els:
        pattern = file_pattern(el)
        hits = [n for n in names if pattern.match(n)]
        if not hits:
            refusals.append(_refusal(R11.format(label=label, element=el), el))
        elif len(hits) > 1:
            refusals.append(_refusal(R12.format(element=el), el))
        else:
            found[el] = folder / hits[0]
    return found, tuple(refusals)


def _number(text: str) -> Optional[float]:
    try:
        value = float(text.strip().replace("d", "e").replace("D", "E"))
    except ValueError:
        return None
    return value if math.isfinite(value) and value > 0 else None


def header_attributes(data: bytes) -> Dict[str, str]:
    """The attributes of the first ``<PP_HEADER ...>`` tag (UPF v2), stripped; {} without one."""
    m = _HEADER.search(data)
    if not m:
        return {}
    text = m.group(1).decode("utf-8", errors="replace")
    return {k: (v1 or v2).strip() for k, v1, v2 in _ATTRIBUTE.findall(text)}


def _pseudo_file(element: str, path: Path, data: bytes, source: str,
                 z_valence: Optional[float] = None) -> Tuple[Optional[PseudoFile], Optional[Refusal]]:
    attrs = header_attributes(data)
    z = z_valence if z_valence is not None else _number(attrs.get("z_valence", ""))
    if z is None:
        return None, _refusal(R26.format(file=path.name), element)
    return PseudoFile(element=element, file=path.name, path=path, sha256=hashlib.sha256(data).hexdigest(),
                      z_valence=z, pseudo_type=attrs.get("pseudo_type") or None, source=source), None


def _source(source: str) -> str:
    if not isinstance(source, str) or not source:
        raise ValueError(f"source must be 'user' or a family id, got {source!r}")
    return source


def describe(paths: Mapping[str, Path], *, source: str) -> Dict[str, PseudoFile]:
    """``PseudoFile`` per element of ``paths`` (``find``'s map), each file read once.

    A file whose ``<PP_HEADER>`` gives no readable, positive ``z_valence`` is refused with R26 naming
    the file, never guessed; every such file is named in one ``RefusedError``."""
    source = _source(source)
    out: Dict[str, PseudoFile] = {}
    refusals: List[Refusal] = []
    for el, path in paths.items():
        path = Path(path)
        pf, refusal = _pseudo_file(el, path, path.read_bytes(), source)
        if refusal is not None:
            refusals.append(refusal)
        else:
            out[el] = pf
    if refusals:
        raise RefusedError(refusals)
    return out


def from_manifest(manifest_path, root, elements: Sequence[str], *,
                  label: Optional[str] = None) -> Dict[str, PseudoFile]:
    """``PseudoFile`` per element from a family manifest (QC16: ``family``, ``elements: {El: {file,
    sha256, z_valence}}``) and the family's files under ``root``.

    A missing or unreadable manifest, a listed file that is missing, outside ``root`` or whose
    sha256 differs is R10; an element the manifest does not list is R11 (``label``, by default the
    manifest's ``family``). ``z_valence`` comes from the manifest, else from the file's header (R26
    when neither gives one); ``pseudo_type`` from the header. Every refusal is raised at once in one
    ``RefusedError``."""
    els = _elements(elements)
    try:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        table = manifest["elements"]
        family = manifest["family"]
        if not isinstance(table, dict) or not isinstance(family, str) or not family:
            raise ValueError("malformed manifest")
    except (OSError, ValueError, KeyError, TypeError):
        raise RefusedError([_refusal(R10, None)]) from None
    root = Path(root)
    base = root.resolve()
    out: Dict[str, PseudoFile] = {}
    refusals: List[Refusal] = []
    for el in els:
        entry = table.get(el)
        if not isinstance(entry, dict) or not isinstance(entry.get("file"), str):
            refusals.append(_refusal(R11.format(label=label or family, element=el), el))
            continue
        path = root / entry["file"]
        try:
            inside = path.resolve().is_relative_to(base)
            data = path.read_bytes() if inside else None
        except OSError:
            data = None
        if data is None or hashlib.sha256(data).hexdigest() != str(entry.get("sha256", "")).lower():
            refusals.append(_refusal(R10, el))
            continue
        z = entry.get("z_valence")
        z = _number(str(z)) if isinstance(z, (int, float, str)) and not isinstance(z, bool) else None
        pf, refusal = _pseudo_file(el, path, data, family, z)
        if refusal is not None:
            refusals.append(refusal)
        else:
            out[el] = pf
    if refusals:
        raise RefusedError(refusals)
    return out
