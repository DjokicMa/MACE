"""QE's pseudopotential library (contracts/QE.md Q16, QC16; PQ-D): the PseudoDojo tables MACE bundles, their
first-use unpacking, the family a run derives, its run record and QE's model policy.

**Families.** MACE ships the PseudoDojo norm-conserving scalar-relativistic tables (ONCVPSP, standard accuracy,
UPF; CC BY 4.0, ``data/pseudo/NOTICE.txt``) as one ``data/pseudo/<family>.tar.xz`` each, with a manifest
``data/<family>.json`` (``family``, ``version``, ``label``, ``xc``, ``source``, ``retrieved``, ``license``,
``license_url``, ``citation``, ``notice``, ``tarball``, ``tar_sha256``, ``elements: {El: {file, sha256, z_valence,
hints}}``; ``tests/tools/qe_pseudo_bundle.py`` writes them): PBE v0.4.1 (the PBE default), PBEsol v0.4.1 (the PBEsol
default) and PBE v0.5 (selectable, not yet checked in pw.x). Other tables install from a downloaded tarball
(``install_from_tarball``) into the same layout. ``user`` is the folder of ``[qe] pseudo_dir``.

**Where.** ``pseudo_root()``: ``MACE_QE_PSEUDO_ROOT``, else ``[qe] pseudo_root``, else ``$XDG_DATA_HOME/mace/pseudo``
(when set), else ``~/.local/share/mace/pseudo``;
a family unpacks into ``<pseudo_root>/<family without its version>/<version>/`` (read-only, with ``LICENSE.txt``,
``MANIFEST.json`` and the dated acceptance ``ACCEPTED.json``). The site keys are read through the site loader only.

**Which family.** ``derive``: the run's ``qe.pseudo_family``; else ``[qe] default_pseudo_family``; else the bundled
default for the functional (``default_family``: PBESOL, PBESOL0, HSEsol -> PBEsol, every other name -> PBE); the user
folder only when the run or the site names ``user``, or when no bundled family is intact and ``[qe] pseudo_dir`` is
set; else R10.

Standard library at import; ``lzma`` and ``tarfile`` only when a family is unpacked or installed; ``mace.codes.base``,
``mace.codes.qe.pseudo_files``, ``mace.submission.site`` and ``mace.utils.license_ack`` inside the functions.
"""
import hashlib
import io
import json
import os
import re
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

CODE = "qe"
DATA = Path(__file__).resolve().parent / "data"
NOTICE_FILE = DATA / "pseudo" / "NOTICE.txt"
BUNDLED = ("pseudodojo-nc-sr-pbe-0.4", "pseudodojo-nc-sr-pbesol-0.4", "pseudodojo-nc-sr-pbe-0.5")
#: the bundled default per xc (QC16 with the tenth round: v0.4.1 for PBE until v0.5 is checked in pw.x)
DEFAULTS = {"PBE": "pseudodojo-nc-sr-pbe-0.4", "PBEsol": "pseudodojo-nc-sr-pbesol-0.4"}
#: the functionals whose base is PBEsol (Q16 "Derivation"); every other name takes the PBE table
PBESOL_NAMES = frozenset({"PBESOL", "PBESOL0", "HSESOL"})
USER = "user"
TOKENS = {"0.4.1": "pdnc04", "0.5": "pdnc05"}       # core/naming.py BASIS_TOKENS
LICENSE = "CC-BY-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/legalcode"
PSEUDO_LICENSES = frozenset({LICENSE})                # licenses MACE treats as commercial-safe for a table
ROOT_ENV = "MACE_QE_PSEUDO_ROOT"
PSEUDO_ROOT = "~/.local/share/mace/pseudo"
ACCEPTED = "ACCEPTED.json"
LICENSE_TXT = "LICENSE.txt"
MANIFEST = "MANIFEST.json"
HOWS = ("first_use", "unpack", "tarball")
KIND = "planewave+pp"
USER_LABEL = "your own folder (pseudo_dir)"

R_NOT_BUNDLED = ("{label} is not bundled with this MACE: install it from a downloaded tarball "
                 "(mace qe pseudo install --from-tarball)")
R_UNKNOWN = ("{family} is not a known Quantum ESPRESSO pseudopotential family: name a bundled or installed family, "
             "or user")
R_NO_LZMA = ("this Python has no lzma module, so MACE cannot unpack its bundled pseudopotentials: set pseudo_dir in "
             "the qe table of site.toml")
R_SITE = "the qe table of site.toml has a value MACE cannot use: correct it or remove it"
R_INSTALL = "the tarball {name} does not match the {family} manifest: nothing was installed"
R_INSTALL_MANIFEST = "no manifest describes the tarball {name}: put {family}.json beside it"
R_INSTALLED = "{label} is installed already: remove {folder} first to install it again"
R_ROOT = "the pseudopotential root {root} is not an absolute folder: set MACE_QE_PSEUDO_ROOT or pseudo_root"
R_ROOT_WRITE = ("MACE cannot write into the pseudopotential root {root} ({error}): make it writable, or set "
                "MACE_QE_PSEUDO_ROOT or pseudo_root to a folder it can write")
R_USER_NO_FOLDER = ("qe.pseudo_family is user but no pseudo_dir is set: set pseudo_dir in the qe table of site.toml, "
                    "or choose a bundled family")
R_UNPACKED = ("the unpacked {label} folder {folder} has a changed or missing file: make it writable and remove it; "
              "MACE then unpacks it again")
R_INSTALLED_CHANGED = ("the installed {label} folder {folder} has a changed or missing file: make it writable, remove "
                       "it, reinstall it from its tarball")
R_INSTALL_LICENSE = "the {family} manifest names no license: MACE installs only a table whose license it can record"
#: the writer's default ecutrho for ultrasoft/PAW files (QE_PARITY E8-E9, quoting INPUT_PW ecutrho: default
#: "4 * ecutwfc", NC "stick to the default", US "8 to 12 times"); norm-conserving files keep 4 × ecutwfc
NOTE_DUAL_US_PAW = "8 × ecutwfc: ultrasoft/PAW pseudopotentials need a denser charge grid (INPUT_PW ecutrho)"

_VERSION_SUFFIX = re.compile(r"-\d+(?:\.\d+)*$")
#: one unpack or install at a time in this process (the threaded GUI server; REV-W17 finding 18); another process
#: has its own part folder and the os.replace race below
_PLACE_LOCK = threading.RLock()
_FAMILY = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _refusal(reason: str, value: Any = None):
    from mace.core.refusal import Refusal
    return Refusal(reason, axis="method", value=value, code=CODE, category="model")


def _refused(reason: str, value: Any = None):
    from mace.core.refusal import RefusedError
    return RefusedError([_refusal(reason, value)])


def _r10():
    from mace.codes.qe import pseudo_files
    return _refused(pseudo_files.R10)


# --- site values and the root --------------------------------------------------------------------------------

def site_values() -> Dict[str, Any]:
    """QE's site keys (``runtime.site_values`` over the site loader; QE.md Q15). Raises ``RefusedError`` (R_SITE)
    when a site file holds a value MACE cannot use."""
    from mace.codes.qe import runtime
    from mace.submission import site
    try:
        return runtime.site_values(site.load())
    except site.SiteConfigError:
        raise _refused(R_SITE) from None


def pseudo_root(values: Optional[Mapping[str, Any]] = None) -> Path:
    """Where families unpack and install: ``MACE_QE_PSEUDO_ROOT``, else ``[qe] pseudo_root``, else
    ``runtime.default_pseudo_root()`` (``$XDG_DATA_HOME/mace/pseudo``, else ``~/.local/share/mace/pseudo``; ``~``
    expanded; absolute only, else ``RefusedError``)."""
    env = (os.environ.get(ROOT_ENV) or "").strip()
    if env:
        raw = env
    else:
        from mace.codes.qe import runtime
        values = site_values() if values is None else values
        raw = values.get("pseudo_root") or runtime.default_pseudo_root()
    root = os.path.expanduser(str(raw))
    if not os.path.isabs(root):
        raise _refused(R_ROOT.format(root=raw))
    return Path(root)


def user_folder(values: Optional[Mapping[str, Any]] = None) -> Optional[Path]:
    """``[qe] pseudo_dir`` (``~`` expanded), or None."""
    values = site_values() if values is None else values
    v = values.get("pseudo_dir")
    return Path(os.path.expanduser(v)) if isinstance(v, str) and v else None


# --- manifests -----------------------------------------------------------------------------------------------

_MANIFESTS: Dict[Tuple[str, int, int], Any] = {}     # (path, mtime_ns, size) -> parsed manifest


def _read_manifest(path: Path) -> Optional[Dict[str, Any]]:
    try:
        st = os.stat(path)
        key = (str(path), st.st_mtime_ns, st.st_size)
        if key in _MANIFESTS:
            return _MANIFESTS[key]
        man = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    ok = (isinstance(man, dict) and all(isinstance(man.get(k), str) and _FAMILY.fullmatch(man[k])
                                        and not man[k].startswith(".") for k in ("family", "version"))
          and isinstance(man.get("elements"), dict))
    _MANIFESTS[key] = man if ok else None
    return _MANIFESTS[key]


def bundled_manifest_path(family: str) -> Optional[Path]:
    """The bundled manifest of ``family``, or None."""
    if family not in BUNDLED:
        return None
    path = DATA / ("%s.json" % family)
    return path if path.is_file() else None


def bundled_manifest(family: str) -> Optional[Dict[str, Any]]:
    path = bundled_manifest_path(family)
    man = _read_manifest(path) if path is not None else None
    return man if man is not None and man["family"] == family else None


def family_base(family: str) -> str:
    """The family id without its version: ``pseudodojo-nc-sr-pbe-0.4`` -> ``pseudodojo-nc-sr-pbe``."""
    return _VERSION_SUFFIX.sub("", family) or family


def target_folder(manifest: Mapping[str, Any], root: Optional[Path] = None) -> Path:
    """``<pseudo_root>/<family without its version>/<version>/``."""
    root = pseudo_root() if root is None else root
    version, base = str(manifest["version"]), family_base(str(manifest["family"]))
    if not all(_FAMILY.fullmatch(x) and not x.startswith(".") for x in (version, base)):
        raise _r10()
    return root / base / version


def installed(root: Optional[Path] = None) -> Dict[str, Tuple[Path, Dict[str, Any]]]:
    """family -> (folder, manifest) of every family unpacked or installed under the root (its ``MANIFEST.json``)."""
    root = pseudo_root() if root is None else root
    out: Dict[str, Tuple[Path, Dict[str, Any]]] = {}
    if not root.is_dir():
        return out
    for base in sorted(p for p in root.iterdir() if p.is_dir() and ".part-" not in p.name):
        for folder in sorted(p for p in base.iterdir() if p.is_dir() and ".part-" not in p.name):
            man = _read_manifest(folder / MANIFEST)
            if man is not None and man["family"] not in out and target_folder(man, root) == folder:
                out[man["family"]] = (folder, man)
    return out


def manifest_of(family: str, root: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """The manifest of a bundled or installed ``family``, or None."""
    man = bundled_manifest(family)
    if man is not None:
        return man
    hit = installed(root).get(family)
    return hit[1] if hit else None


def manifest_paths() -> Tuple[Path, ...]:
    """Every manifest MACE knows: the bundled ones, then those of families installed from a tarball."""
    from mace.core.refusal import RefusedError
    out = [p for p in (bundled_manifest_path(f) for f in BUNDLED) if p is not None]
    try:
        extra = installed()
    except RefusedError:
        extra = {}
    out += [folder / MANIFEST for fam, (folder, _) in extra.items() if fam not in BUNDLED]
    return tuple(out)


def label_of(family: str, root: Optional[Path] = None) -> str:
    man = bundled_manifest(family) or (installed(root).get(family) or (None, None))[1]
    if man is not None and isinstance(man.get("label"), str):
        return man["label"]
    from mace.codes.qe import schema
    return dict(zip(schema.PSEUDO_FAMILIES, schema.PSEUDO_LABELS)).get(family, family)


def notice() -> str:
    """The notice shipped with the bundled tables (CC BY 4.0, credit, repackaging, the two citations)."""
    return NOTICE_FILE.read_text(encoding="utf-8")


def statement() -> str:
    """The notice's first line: the license statement every bundled family's license record carries."""
    return notice().splitlines()[0].strip()


def family_statement(man: Mapping[str, Any]) -> str:
    """The license statement of a family: the bundled notice's for a bundled (PseudoDojo) family, else its own
    manifest's ``statement``, else one built from its manifest's ``license`` and ``license_url``."""
    if man.get("family") in BUNDLED:
        return statement()
    if isinstance(man.get("statement"), str) and man["statement"].strip():
        return man["statement"].strip()
    url = str(man.get("license_url") or "")
    lic = man.get("license") or "no stated license"
    return "%s is licensed under %s%s" % (man.get("label", man.get("family")), lic, " (%s)" % url if url else "")


def family_notice(man: Mapping[str, Any]) -> str:
    """The notice of a family (its ``LICENSE.txt``): the bundled PseudoDojo notice for a bundled family, else one
    written from the family's own manifest (statement, license, source, citations; REV-W17 finding 19)."""
    if man.get("family") in BUNDLED:
        return notice()
    lines = [family_statement(man), "License: %s%s" % (man.get("license") or "none stated",
                                                       ", %s" % man["license_url"] if man.get("license_url") else "")]
    if man.get("source"):
        lines.append("Source: %s" % json.dumps(man["source"], sort_keys=True))
    for doi in man.get("citation") or ():
        lines.append("Cite: doi:%s" % doi)
    return "\n".join(lines) + "\n"


def cite(family: Optional[str] = None) -> Dict[str, Any]:
    """The citations (DOIs) and the notice of ``family`` (default: the bundled tables)."""
    man = manifest_of(family) if family else bundled_manifest(BUNDLED[0])
    if family and man is None:
        raise _refused(R_UNKNOWN.format(family=family))
    citation = tuple(man.get("citation") or ()) if man else ()
    return {"family": family, "citation": citation, "notice": family_notice(man) if man else notice(),
            "license": (man or {}).get("license", LICENSE), "license_url": (man or {}).get("license_url", LICENSE_URL)}


# --- derivation ----------------------------------------------------------------------------------------------

def default_family(functional: Optional[str]) -> str:
    """The bundled default for ``functional`` (a pure table by name; Q16 "Derivation")."""
    name = str(functional or "").strip().upper()
    return DEFAULTS["PBEsol"] if name in PBESOL_NAMES else DEFAULTS["PBE"]


def _intact(family: str) -> bool:
    """A bundled family whose manifest and archive are present (no hashing: the unpack checks every byte)."""
    man = bundled_manifest(family)
    if man is None:
        return False
    tarball = man.get("tarball") or {}
    path = DATA / str(tarball.get("file", ""))
    try:
        return path.is_file() and path.stat().st_size == int(tarball.get("size", -1))
    except (OSError, TypeError, ValueError):
        return False


def derive(family: Optional[str], functional: Optional[str], values: Optional[Mapping[str, Any]] = None
           ) -> Tuple[str, str]:
    """``(family id, how)`` for a run: ``how`` is ``"run"`` (``qe.pseudo_family``), ``"site"``
    (``[qe] default_pseudo_family``), ``"functional"`` (the bundled default) or ``"user folder"``. Raises
    ``RefusedError`` with R10 when nothing is available."""
    if family not in (None, ""):
        return str(family), "run"
    values = site_values() if values is None else values
    site_family = values.get("default_pseudo_family")
    if site_family not in (None, ""):
        return str(site_family), "site"
    fam = default_family(functional)
    if _intact(fam):
        return fam, "functional"
    if user_folder(values) is not None:
        return USER, "user folder"
    raise _r10()


def _check_named(family: str, root: Optional[Path] = None) -> Dict[str, Any]:
    """The manifest of a named family, else the refusal that names why it cannot be used."""
    man = manifest_of(family, root)
    if man is not None:
        return man
    from mace.codes.qe import schema
    if family in schema.PSEUDO_FAMILIES or family in BUNDLED:
        raise _refused(R_NOT_BUNDLED.format(label=label_of(family, root)), family)
    raise _refused(R_UNKNOWN.format(family=family), family)


# --- unpack and install --------------------------------------------------------------------------------------

def _discard(folder: Path) -> None:
    """Remove a flat part folder by its exact path (its files and itself)."""
    if not folder.is_dir():
        return
    os.chmod(folder, 0o700)
    for child in folder.iterdir():
        child.unlink()
    folder.rmdir()


def _remove_if_empty(folder: Path) -> None:
    try:
        folder.rmdir()
    except OSError:                    # another process placed something there meanwhile: keep it
        pass


def _lzma():
    try:
        import lzma
    except ImportError:
        raise _refused(R_NO_LZMA) from None
    return lzma


def _place(manifest: Mapping[str, Any], archive: bytes, how: str, root: Optional[Path],
           refusal: Callable[[], Exception]) -> Tuple[Path, bool]:
    """Check ``archive`` against ``manifest`` member by member, write the files into a part folder of this call
    beside the target, add ``LICENSE.txt`` (the family's notice), ``MANIFEST.json`` and ``ACCEPTED.json``, make
    everything read-only and move it in place, one call at a time in this process. ``(target, placed)``; ``placed``
    is False when another call or process placed it first. Any mismatch keeps nothing and raises ``refusal()``; a
    root MACE cannot write raises R_ROOT_WRITE."""
    target = target_folder(manifest, root)
    if target.is_dir():
        return target, False
    with _PLACE_LOCK:
        try:
            return _place_unlocked(manifest, archive, how, target, refusal)
        except OSError as exc:
            shown = root if root is not None else target.parent.parent
            raise _refused(R_ROOT_WRITE.format(root=shown, error=exc.strerror or type(exc).__name__)) from None


def _place_unlocked(manifest: Mapping[str, Any], archive: bytes, how: str, target: Path,
                    refusal: Callable[[], Exception]) -> Tuple[Path, bool]:
    import tarfile
    import tempfile
    from mace.utils import license_ack
    if target.is_dir():
        return target, False
    tb = manifest.get("tarball") or {}
    if hashlib.sha256(archive).hexdigest() != str(tb.get("sha256", "")).lower() or len(archive) != tb.get("size"):
        raise refusal()
    expected = {}
    for el, entry in manifest["elements"].items():
        name = entry.get("file") if isinstance(entry, dict) else None
        if not isinstance(name, str) or "/" in name or name in (MANIFEST, LICENSE_TXT, ACCEPTED) or name in expected:
            raise refusal()
        expected[name] = str(entry.get("sha256", "")).lower()
    made_base = not target.parent.exists()
    target.parent.mkdir(parents=True, exist_ok=True)
    # this call's own part folder: never a folder another call or process made
    part = Path(tempfile.mkdtemp(dir=str(target.parent), prefix=target.name + ".part-"))
    done = False
    try:
        seen = set()
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:*") as tar:
            for info in tar:
                name = info.name
                if not info.isreg() or "/" in name or name not in expected or name in seen:
                    raise refusal()
                data = tar.extractfile(info).read()
                if hashlib.sha256(data).hexdigest() != expected[name]:
                    raise refusal()
                (part / name).write_bytes(data)
                seen.add(name)
        if seen != set(expected):
            raise refusal()
        (part / LICENSE_TXT).write_text(family_notice(manifest), encoding="utf-8")
        (part / MANIFEST).write_text(json.dumps(dict(manifest), indent=1, sort_keys=True) + "\n", encoding="utf-8")
        license_ack.record(manifest["family"], how, license=str(manifest.get("license", LICENSE)),
                           statement=family_statement(manifest), directory=part, filename=ACCEPTED)
        for child in part.iterdir():
            os.chmod(child, 0o444)
        os.chmod(part, 0o555)
        done = True
    except tarfile.TarError:
        raise refusal() from None
    finally:
        if not done:
            _discard(part)
            if made_base:
                _remove_if_empty(target.parent)
    try:
        os.replace(part, target)
    except OSError:
        if not target.is_dir():
            _discard(part)
            raise
        _discard(part)                 # a concurrent first use placed it: use theirs
        return target, False
    return target, True


def ensure_unpacked(family: str, *, how: str = "first_use", root: Optional[Path] = None,
                    out: Optional[Callable[[str], Any]] = None) -> Tuple[Path, Optional[str]]:
    """The folder of a bundled or installed ``family``, unpacking a bundled one on its first use (QC16).
    ``(folder, notice)``: the notice text when this call unpacked it (then also given to ``out``), else None.
    Raises ``RefusedError``: R10 on any checksum or member mismatch (nothing is kept), R_NO_LZMA without
    ``lzma``, R_NOT_BUNDLED / R_UNKNOWN for a family MACE does not have."""
    if how not in HOWS:
        raise ValueError("how must be one of %s, got %r" % (", ".join(HOWS), how))
    root = pseudo_root() if root is None else root
    man = bundled_manifest(family)
    if man is None:
        hit = installed(root).get(family)
        if hit is not None:
            return hit[0], None
        _check_named(family, root)
    target = target_folder(man, root)
    if target.is_dir():
        return target, None
    _lzma()                                    # tarfile opens the xz archive with it
    try:
        archive = (DATA / str(man["tarball"]["file"])).read_bytes()
    except (OSError, KeyError, TypeError):
        raise _r10() from None
    folder, placed = _place(man, archive, how, root, _r10)
    if not placed:
        return folder, None
    text = notice()
    if out is not None:
        out(text)
    return folder, text


def install_from_tarball(family: str, path, *, manifest=None, root: Optional[Path] = None,
                         out: Optional[Callable[[str], Any]] = None) -> Tuple[Path, str]:
    """Install ``family`` from a downloaded tarball (QE_PARITY E3; Q16's install minus the download): the
    tarball's sha256 and size against its manifest (``manifest``: a path; else the bundled manifest of a known
    family; else ``<family>.json`` beside the tarball), then every member, into the read-only family folder with
    ``ACCEPTED.json`` (``how="tarball"``). ``(folder, notice)``; a mismatch keeps nothing (``RefusedError``)."""
    path = Path(path)
    if manifest is not None:
        man = _read_manifest(Path(manifest))
    else:
        man = bundled_manifest(family) or _read_manifest(path.parent / ("%s.json" % family))
    if man is None or man["family"] != family:
        raise _refused(R_INSTALL_MANIFEST.format(name=path.name, family=family), family)
    if not isinstance(man.get("license"), str) or not man["license"].strip():
        raise _refused(R_INSTALL_LICENSE.format(family=family), family)
    root = pseudo_root() if root is None else root
    target = target_folder(man, root)
    if target.is_dir():
        raise _refused(R_INSTALLED.format(label=man.get("label", family), folder=target), family)
    try:
        archive = path.read_bytes()
    except OSError:
        raise _refused(R_INSTALL.format(name=path.name, family=family), family) from None
    if path.name.endswith((".xz", ".txz")):
        _lzma()
    folder, _ = _place(man, archive, "tarball", root,
                       lambda: _refused(R_INSTALL.format(name=path.name, family=family), family))
    text = family_notice(man)
    if out is not None:
        out(text)
    return folder, text


# --- the run: resolve, record, token, folder ------------------------------------------------------------------

def _file_entry(pf) -> Dict[str, Any]:
    return {"file": pf.file, "sha256": pf.sha256, "z_valence": pf.z_valence, "pseudo_type": pf.pseudo_type}


def resolve(calc, *, family: Optional[str], functional: Optional[str], elements: Sequence[str],
            user_folder: Optional[Path] = None, values: Optional[Mapping[str, Any]] = None):
    """The pseudopotential files of a run: ``(files, refusals, record, notes)``.

    ``family`` is the run's ``qe.pseudo_family`` (None: derived, ``derive``); ``user_folder`` the ``[qe]
    pseudo_dir`` folder (the writer's ``_user_pseudo_folder``). A user-folder run records ``{"source": "user",
    "files": …}``; a family run records ``source`` ``"manifest"``, ``family``, ``version``, ``label``,
    ``license``, ``citation``, ``files`` and ``folder`` (the writer adds the hints it used). A bundled family is
    unpacked on its first use and its notice is one of the notes."""
    from mace.codes.qe import pseudo_files
    from mace.core.refusal import RefusedError
    files: Dict[str, Any] = {}
    notes: List[str] = []
    try:
        if values is None:
            values = site_values()
        fam, _how = derive(family, functional, values)
    except RefusedError as exc:
        return files, list(exc.refusals), {}, notes
    if fam == USER:
        if user_folder is None:
            return files, [_refusal(R_USER_NO_FOLDER, USER)], {}, notes
        found, refs = pseudo_files.find(user_folder, elements)
        if refs:
            return files, list(refs), {}, notes
        try:
            files = pseudo_files.describe(found, source=pseudo_files.USER)
        except RefusedError as exc:
            return {}, list(exc.refusals), {}, notes
        return files, [], {"source": pseudo_files.USER,
                           "files": {el: _file_entry(pf) for el, pf in files.items()}}, notes
    man, folder = None, None
    try:
        root = pseudo_root(values)
        man = _check_named(fam, root)
        folder, text = ensure_unpacked(fam, root=root)
        mpath = bundled_manifest_path(fam) or folder / MANIFEST
        files = pseudo_files.from_manifest(mpath, folder, elements, label=man.get("label"))
    except RefusedError as exc:
        return {}, _unpacked_refusals(exc.refusals, man, fam, folder), {}, notes
    if text:
        notes.append(first_use_note(man, folder))
    record = {"source": "manifest", "family": fam, "version": man["version"], "label": man.get("label", fam),
              "license": man.get("license", LICENSE), "citation": list(man.get("citation") or ()),
              "files": {el: _file_entry(pf) for el, pf in files.items()}, "folder": str(folder)}
    return files, [], record, notes


def _unpacked_refusals(refusals, man, family: str, folder: Optional[Path]) -> List[Any]:
    """``from_manifest``'s R10 for a file of an already unpacked or installed folder is that folder's changed or
    missing file, which a reinstall of MACE does not repair: R_UNPACKED (bundled) or R_INSTALLED_CHANGED; one
    refusal for the folder, every other refusal as it is."""
    from mace.codes.qe import pseudo_files
    if folder is None or not any(r.reason == pseudo_files.R10 for r in refusals):
        return list(refusals)
    label = (man or {}).get("label", family)
    text = (R_UNPACKED if family in BUNDLED else R_INSTALLED_CHANGED).format(label=label, folder=folder)
    out, done = [], False
    for r in refusals:
        if r.reason != pseudo_files.R10:
            out.append(r)
        elif not done:
            out.append(_refusal(text, family))
            done = True
    return out


def first_use_note(manifest: Mapping[str, Any], folder: Path) -> str:
    """The run note of a family's first use: what was unpacked where, under which license, and what to cite."""
    cites = " and ".join("doi:" + d for d in (manifest.get("citation") or ()))
    return ("%s was unpacked on first use into %s (%s, PseudoDojo project, pseudo-dojo.org; notice in %s): cite %s"
            % (manifest.get("label", manifest["family"]), folder, manifest.get("license", LICENSE), LICENSE_TXT,
               cites))


def name_token(record: Mapping[str, Any]) -> Optional[str]:
    """The basis token of a run (``core/naming.py`` ``BASIS_TOKENS``): ``pdnc04`` for v0.4.1, ``pdnc05`` for v0.5;
    a user folder only when every file's sha256 matches one manifest; else None."""
    if not isinstance(record, Mapping):
        return None
    if record.get("source") == "manifest":
        return TOKENS.get(str(record.get("version")))
    files = record.get("files") or {}
    if record.get("source") != USER or not files:
        return None
    for path in manifest_paths():
        man = _read_manifest(path)
        if man is None:
            continue
        table = man["elements"]
        if all(isinstance(table.get(el), dict) and str(table[el].get("sha256", "")).lower() == str(f.get("sha256"))
               for el, f in files.items()):
            return TOKENS.get(str(man["version"]))
    return None


def source_folder(record: Mapping[str, Any]) -> Optional[str]:
    """The folder a run's job script copies its files from (``MACE_QE_PSEUDO_SRC``), resolved on this host from
    the run's record: a family's unpacked folder (unpacked here on first use), the ``[qe] pseudo_dir`` folder of a
    user run; None when the record names neither."""
    if not isinstance(record, Mapping):
        return None
    if record.get("source") == "manifest" and isinstance(record.get("family"), str):
        folder, _ = ensure_unpacked(record["family"])
        return str(folder)
    if record.get("source") == USER:
        folder = user_folder()
        return str(folder) if folder is not None else None
    return None


def list_families(values: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
    """Bundled and installed families with their state and license, and the user folder as its path and file
    count (never its file names: CODES M4)."""
    values = site_values() if values is None else values
    root = pseudo_root(values)
    have = installed(root)
    out: List[Dict[str, Any]] = []
    for fam in BUNDLED:
        man = bundled_manifest(fam)
        if man is None:
            continue
        out.append({"family": fam, "label": man.get("label", fam), "version": man["version"], "xc": man.get("xc"),
                    "state": "unpacked" if fam in have else "bundled", "license": man.get("license", LICENSE),
                    "default": fam in DEFAULTS.values(), "folder": str(have[fam][0]) if fam in have else None,
                    "elements": len(man["elements"])})
    for fam, (folder, man) in have.items():
        if fam in BUNDLED:
            continue
        out.append({"family": fam, "label": man.get("label", fam), "version": man["version"], "xc": man.get("xc"),
                    "state": "installed", "license": man.get("license"), "default": False, "folder": str(folder),
                    "elements": len(man["elements"])})
    folder = user_folder(values)
    if folder is not None:
        count = sum(1 for p in folder.iterdir() if p.is_file()) if folder.is_dir() else 0
        out.append({"family": USER, "label": USER_LABEL, "state": "user", "folder": str(folder), "files": count,
                    "default": False})
    return out


# --- QE's model policy (CODES §5) -----------------------------------------------------------------------------

def _license_record(man: Mapping[str, Any]):
    from mace.codes.base import LicenseRecord
    lic = str(man.get("license") or "")
    bundled = man.get("family") in BUNDLED
    return LicenseRecord(component=man["family"], license=lic or "none stated",
                         url=str(man.get("license_url") or ""),
                         commercial=True if lic in PSEUDO_LICENSES else None, ack_required=False,
                         statement=family_statement(man),
                         source="bundled" if bundled else "upstream", citation=tuple(man.get("citation") or ()))


def _run_family(calc) -> Optional[str]:
    opts = (getattr(calc, "settings", None) or {}).get("options") or {}
    entry = opts.get("qe.pseudo_family")
    value = entry.get("value") if isinstance(entry, Mapping) else None
    return value if isinstance(value, str) and value else None


class Policy:
    """``ModelPolicy`` of QE (``kind="planewave+pp"``; CODES §5 M1-M5) over the families above."""
    kind = KIND

    def describe(self, calc) -> Dict[str, Any]:
        """The family a run of ``calc`` would use (family, version, label, license, citation, source); no unpack."""
        from mace.core.refusal import RefusedError
        try:
            values = site_values()
            fam, how = derive(_run_family(calc), getattr(getattr(calc, "method", None), "name", None), values)
        except RefusedError as exc:
            return {"source": None, "reason": exc.refusals[0].reason}
        if fam == USER:
            folder = user_folder(values)
            return {"family": USER, "source": USER, "label": USER_LABEL, "derived": how,
                    "folder": str(folder) if folder is not None else None}
        man = manifest_of(fam)
        if man is None:
            return {"family": fam, "source": None, "derived": how}
        return {"family": fam, "version": man["version"], "label": man.get("label", fam), "source": "manifest",
                "license": man.get("license"), "citation": tuple(man.get("citation") or ()), "derived": how}

    def refusals(self, structure, calc) -> List[Any]:
        """Every element of ``structure`` the run's family lacks, one R11 each in one pass (M5): presence only
        (the manifest's element keys, ``pseudo_files.find`` for the user folder), no hashing, no unpacking."""
        from mace.codes import schema as _schema
        from mace.codes.qe import pseudo_files
        from mace.core.refusal import RefusedError
        elements: List[str] = []
        for z in getattr(structure, "numbers", ()) or ():
            if 1 <= int(z) <= len(_schema._SYMBOLS) and _schema._SYMBOLS[int(z) - 1] not in elements:
                elements.append(_schema._SYMBOLS[int(z) - 1])
        try:
            values = site_values()
            fam, _ = derive(_run_family(calc), getattr(getattr(calc, "method", None), "name", None), values)
            if fam == USER:
                folder = user_folder(values)
                if folder is None:
                    return [_refusal(R_USER_NO_FOLDER, USER)]
                return list(pseudo_files.find(folder, elements)[1])
            man = _check_named(fam, pseudo_root(values))
        except RefusedError as exc:
            return list(exc.refusals)
        label = man.get("label", fam)
        return [_refusal(pseudo_files.R11.format(label=label, element=el), el)
                for el in elements if not isinstance(man["elements"].get(el), dict)]

    def licenses(self) -> List[Any]:
        """One record per bundled family, then one per family installed from a tarball."""
        out = [_license_record(m) for m in (bundled_manifest(f) for f in BUNDLED) if m is not None]
        from mace.core.refusal import RefusedError
        try:
            extra = installed()
        except RefusedError:
            extra = {}
        out += [_license_record(man) for fam, (_, man) in extra.items() if fam not in BUNDLED]
        return out

    def model_choices(self) -> List[Any]:
        """One ``ModelChoice`` per family (M2: ``default`` only for the two commercial-safe bundled defaults), then
        the user folder (``commercial=None``, ``source="user"``; ``installed`` when ``[qe] pseudo_dir`` is set)."""
        from mace.codes.base import LicenseRecord, ModelChoice
        from mace.core.refusal import RefusedError
        out = []
        for lic in self.licenses():
            man = manifest_of(lic.component) or {}
            out.append(ModelChoice(lic.component, man.get("label", lic.component), lic,
                                   default=lic.component in DEFAULTS.values() and lic.commercial is True))
        try:
            have_user = user_folder() is not None
        except RefusedError:
            have_user = False
        out.append(ModelChoice(USER, USER_LABEL, LicenseRecord(component=USER, license="as found", commercial=None,
                                                               source="user"), installed=have_user))
        return out

    def choices(self, selection, ctx) -> List[Any]:
        """``license_choice`` of each ``model_choices`` entry (the one place M2 is applied)."""
        from mace.codes.base import license_choice
        return [license_choice(mc, ctx, how="mace qe pseudo install") for mc in self.model_choices()]
