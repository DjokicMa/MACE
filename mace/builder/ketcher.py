"""The molecule sketcher (BUILDER §15.2, PB-S2): ``molecule.sketch`` (a drawn or pasted molfile, or one line of
SMILES, to a 3D molecule) and ``mace build setup ketcher``, which fetches Ketcher's standalone build once.

Ketcher (Apache-2.0, github.com/epam/ketcher; Indigo inside it, compiled to WebAssembly) is never bundled: the
setup downloads the pinned release archive, checks its size and SHA-256 before anything is unpacked, keeps the
editor's files with two MACE host files (``HOST_PAGE``, ``HOST_SCRIPT``) and writes the bundle manifest
(``mace.builder.assets/1``) last, then moves the folder into ``<data dir>/ketcher``. The GUI serves that folder
to a sandboxed frame (``sandbox="allow-scripts"``, no ``allow-same-origin``) at the asset path, under the asset
policy; the molfile crosses only by ``postMessage`` (the protocol in ``HOST_SCRIPT``). The kind itself does not
need Ketcher (K1b-C6): a typed or pasted molfile or SMILES builds the same molecule.

Area module (BK4): standard library and guarded ``mace.builder`` modules at module level; RDKit and the molecule
functions are imported inside ``from_sketch``.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, List, Mapping, Optional

from . import deps
from .base import NOCTX, Built

BUILDER_AREA = True

__all__ = ["ASSET_SCHEMA", "VERSION", "ARCHIVE", "URL", "BYTES", "SHA256", "TOOL", "HOST_PAGE", "HOST_SCRIPT", "FRAME_QUERY",
           "PROTOCOL", "LICENSE_LINE", "R_SKETCH_EMPTY", "folder", "installed_version", "finish_bundle", "setup",
           "from_sketch"]

TOOL = "ketcher"
#: the bundle manifest's schema: the asset route's ASSET_SCHEMA (mace/gui/builder_routes.py; a test compares them)
ASSET_SCHEMA = "mace.builder.assets/1"
#: the pin (BUILDER_LICENSES.md, the Ketcher row): the GitHub release v3.18.0 (2026-09-02) of epam/ketcher; the
#: SHA-256 was taken from one download on 2026-11-16 (35,057,618 bytes, as the row says). A later release is
#: not taken: a new pin is a new MACE release.
VERSION = "3.18.0"
ARCHIVE = f"ketcher-standalone-{VERSION}.zip"
URL = f"https://github.com/epam/ketcher/releases/download/v{VERSION}/{ARCHIVE}"
BYTES = 35_057_618
UNPACKED_MB = 32                              # the kept files (31.5 MB) and the host files
SHA256 = "484e7f10a0e74808ae5f43f0e6448db6f4d884bdd2189aa271108474167a3e7e"
#: the archive's own manifest.json (a web-app manifest the host page does not link) sits where the bundle
#: manifest must, and popup, duo and closable are Ketcher's other demo pages (about 29 MB each): left out
SKIPPED = re.compile(r"^(manifest\.json|serve\.json|iframe\.html|(popup|duo|closable)\.html"
                     r"|static/(js|css)/(popup|duo|closable)\.[0-9a-f]+\.(js|css|js\.LICENSE\.txt))$")
HOST_PAGE = "mace_host.html"
HOST_SCRIPT = "mace_host.js"
#: the frame's query (read by Ketcher's own page code): small molecules only, and no control that needs a
#: download, a popup, full screen or an outside service, which the sandbox refuses
FRAME_QUERY = ("disableMacromoleculesEditor=true&hiddenControls=save,miew,recognize,fullscreen,help,arrows,"
               "reaction-plus,reaction-mapping-tools,images")
PROTOCOL = "sketch/1"
#: the longest molfile (or SMILES) a sketch takes: the spec's max_length and the frame's message cap
MAX_TEXT = 200_000
URL_ENV = "MACE_KETCHER_URL"                 # tests only, with MACE_BUILDER_TEST_HOOKS=1
UA = "mace-tool-builder-setup"               # no user or host name in any header
TIMEOUT_S = 60.0                             # s per read; MACE_BUILDER_FETCH_TIMEOUT overrides

LICENSE_LINE = (f"Ketcher {VERSION}, Apache License 2.0 (github.com/epam/ketcher); it contains Indigo (Apache "
                "License 2.0), compiled to WebAssembly")
SETUP_ASK = "Download? [y/N] "
SETUP_NO_TTY = "the setup downloads {mb} MB: run it again with --yes to go ahead"
SETUP_DECLINED = "Nothing was downloaded."
R_SKETCH_EMPTY = "The sketch has no atoms; draw a molecule or paste a molfile or SMILES"
KEY = "sketch.molfile"
UNREADABLE_HEAD = "RDKit could not read this "     # molecule.R_MOL_1's head
_TITLE = "Sketch a molecule"

# The frame's document: Ketcher's own entry files ({head}) after the host script, which must run first.
HOST_PAGE_TEXT = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Ketcher</title>
<script src="mace_host.js"></script>
{head}
<style>html, body, #root {{ height: 100%; margin: 0; }}</style>
</head>
<body><div id="root"></div></body>
</html>
"""
HOST_SCRIPT_TEXT = r"""// MACE's host script for Ketcher in the Builder's sandboxed frame (an opaque origin): it runs before Ketcher.
// Stand-ins: an opaque origin has no localStorage or sessionStorage (Ketcher 3.18.0 stops at start without
// them) and no cookie; in-memory ones are supplied, so nothing is kept after the frame closes.
// Protocol "sketch/1", molfile (or SMILES) text only, at most MAX characters; anything else is dropped:
//   parent -> frame {mace, op: "get" | "set" | "clear", id, molfile?}
//   frame -> parent {mace, op: "ready" | "molfile" | "changed" | "error", id?, molfile?, message?}
(function () {
  "use strict";
  var P = "sketch/1", MAX = 200000, ed = null, held;
  function post(m) { m.mace = P; window.parent.postMessage(m, "*"); }
  function text(e) { return String((e && e.message) || e || "error").slice(0, 200); }
  function memory() {
    var m = new Map();
    return { get length() { return m.size; },
      key: function (i) { var k = Array.from(m.keys())[i]; return k === undefined ? null : k; },
      getItem: function (k) { k = String(k); return m.has(k) ? m.get(k) : null; },
      setItem: function (k, v) { m.set(String(k), String(v)); },
      removeItem: function (k) { m.delete(String(k)); }, clear: function () { m.clear(); } };
  }
  ["localStorage", "sessionStorage"].forEach(function (name) {
    var ok = false;
    try { ok = !!window[name]; } catch (e) { ok = false; }
    if (!ok) Object.defineProperty(window, name, { value: memory(), configurable: true });
  });
  try { void document.cookie; } catch (e) {
    Object.defineProperty(document, "cookie", { get: function () { return ""; }, set: function () {}, configurable: true });
  }
  document.addEventListener("securitypolicyviolation", function (e) {
    post({ op: "error", message: ("policy: " + e.violatedDirective + " blocked " + (e.blockedURI || "inline")).slice(0, 200) });
  });
  window.addEventListener("error", function (e) { post({ op: "error", message: text(e) }); });
  window.addEventListener("unhandledrejection", function (e) { post({ op: "error", message: text(e.reason) }); });
  function start(k) {
    ed = k;
    try { k.editor.subscribe("change", function () { post({ op: "changed" }); }); } catch (e) { post({ op: "error", message: text(e) }); }
    post({ op: "ready" });
  }
  // Ketcher sets window.ketcher once its editor is up (its onInit)
  Object.defineProperty(window, "ketcher", { configurable: true, get: function () { return held; },
    set: function (v) { held = v; if (v && !ed) start(v); } });
  function answer(id, p) {
    Promise.resolve(p).then(function (t) {
      post(typeof t === "string" ? { op: "molfile", id: id, molfile: t.slice(0, MAX) } : { op: "changed", id: id });
    }, function (e) { post({ op: "error", id: id, message: text(e) }); });
  }
  window.addEventListener("message", function (ev) {
    var m = ev.data;
    if (ev.source !== window.parent || !m || typeof m !== "object" || m.mace !== P || !ed) return;
    if (m.op === "get") answer(m.id, ed.getMolfile());
    else if (m.op === "set" && typeof m.molfile === "string" && m.molfile.length <= MAX) {
      answer(m.id, ed.setMolecule(m.molfile).then(function () { return null; }));
    } else if (m.op === "clear") {
      answer(m.id, Promise.resolve(ed.editor.clear ? ed.editor.clear() : ed.setMolecule("")).then(function () { return null; }));
    }
  });
})();
"""


def folder() -> Path:
    """Where the bundle lives: ``<data dir>/ketcher`` (deps' asset probe looks for its manifest there)."""
    return deps._data_dir() / deps.COMPONENTS[TOOL].target


def installed_version(where: Optional[Path] = None) -> Optional[str]:
    """The version of the bundle in ``where`` (default ``folder()``) when its manifest is a Ketcher bundle
    manifest; None otherwise."""
    try:
        man = json.loads(((where or folder()) / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(man, dict) and man.get("schema") == ASSET_SCHEMA and man.get("tool") == TOOL:
        return str(man.get("version") or "")
    return None


# --- the setup ---------------------------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _timeout() -> float:
    raw = os.environ.get("MACE_BUILDER_FETCH_TIMEOUT", "")
    try:
        value = float(raw) if raw else TIMEOUT_S
    except ValueError:
        value = TIMEOUT_S
    return value if value > 0 else TIMEOUT_S


def _url() -> str:
    seam = os.environ.get(URL_ENV, "").strip()
    return seam if seam and os.environ.get("MACE_BUILDER_TEST_HOOKS") == "1" else URL


def _open(url: str, timeout: float):
    """The one network call (tests replace it): MACE's generic user agent and nothing else in the request."""
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=timeout)


def _download(url: str, dest: Path, say: Callable[[str], None]) -> None:
    """``url`` into ``dest``, at most the pinned size + 1 %; raises ValueError with the reason."""
    cap = BYTES + BYTES // 100
    got = 0
    with _open(url, _timeout()) as answer, open(dest, "wb") as fh:
        while True:
            chunk = answer.read(1 << 20)
            if not chunk:
                break
            got += len(chunk)
            if got > cap:
                raise ValueError(f"the download passed {cap:,} bytes, more than Ketcher {VERSION}'s {BYTES:,}")
            fh.write(chunk)
    say(f"Downloaded {got:,} bytes")


def _member_ok(info: zipfile.ZipInfo) -> bool:
    """The asset route's path rules for an archive member: relative, no '..', no backslash, no link."""
    name = info.filename
    if not name or name.startswith("/") or "\\" in name or "\x00" in name or re.match(r"^[A-Za-z]:", name):
        return False
    parts = PurePosixPath(name.rstrip("/")).parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        return False
    mode = (info.external_attr >> 16) & 0o170000
    return mode not in (stat.S_IFLNK, stat.S_IFCHR, stat.S_IFBLK, stat.S_IFIFO, stat.S_IFSOCK)


def _unpack(archive: Path, into: Path) -> int:
    """Every member checked first (nothing is written when one fails), then the kept files written."""
    with zipfile.ZipFile(archive) as zf:
        members = zf.infolist()
        bad = [m.filename for m in members if not _member_ok(m)]
        if bad:
            raise ValueError(f"the archive has a member outside its folder or a link: {bad[0]!r}")
        n = 0
        for m in members:
            if m.is_dir() or SKIPPED.match(m.filename):
                continue
            target = into.joinpath(*PurePosixPath(m.filename).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            n += 1
    return n


def finish_bundle(where: Path, version: str = VERSION) -> Dict[str, Any]:
    """Write the host page (from the bundle's ``asset-manifest.json`` entry points), the host script and then
    the bundle manifest into ``where``, an unpacked Ketcher build; returns the manifest. The test stub is
    finished the same way."""
    try:
        entries = json.loads((where / "asset-manifest.json").read_text(encoding="utf-8")).get("entrypoints")
    except (OSError, ValueError, AttributeError):
        entries = None
    if not (isinstance(entries, list) and entries and all(isinstance(e, str) for e in entries)):
        raise ValueError("the archive has no asset-manifest.json entry points")
    head: List[str] = []
    for e in entries:
        rel = e[2:] if e.startswith("./") else e
        if not (where / rel).is_file() or not re.match(r"^[A-Za-z0-9_./-]+$", rel):
            raise ValueError(f"the entry point {e!r} is not a file of the archive")
        if rel.endswith(".css"):
            head.append(f'<link rel="stylesheet" href="{rel}">')
        elif rel.endswith(".js"):
            head.append(f'<script defer src="{rel}"></script>')
    (where / HOST_PAGE).write_text(HOST_PAGE_TEXT.format(head="\n".join(head)), encoding="utf-8")
    (where / HOST_SCRIPT).write_text(HOST_SCRIPT_TEXT, encoding="utf-8")
    files = {p.relative_to(where).as_posix(): _sha256(p) for p in sorted(where.rglob("*"))
             if p.is_file() and p.relative_to(where).as_posix() != "manifest.json"}
    man = {"schema": ASSET_SCHEMA, "tool": TOOL, "version": version, "host": HOST_PAGE, "files": files}
    (where / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return man


def _changed_files(where: Path) -> List[str]:
    """The bundle's files that are missing or differ from their manifest hash (the asset route's check)."""
    try:
        files = json.loads((where / "manifest.json").read_text(encoding="utf-8")).get("files") or {}
    except (OSError, ValueError, AttributeError):
        return ["manifest.json"]
    out = []
    for rel, digest in sorted(files.items()):
        try:
            ok = _sha256(where / rel) == str(digest).lower()
        except OSError:
            ok = False
        if not ok:
            out.append(rel)
    return out


def _size_mb(where: Path) -> float:
    return sum(p.stat().st_size for p in where.rglob("*") if p.is_file()) / 1e6


def setup(*, yes: bool = False, accept_academic: bool = False, tty: bool = False,
          ask: Optional[Callable[[str], str]] = None, out: Callable[[str], None] = print) -> int:
    """BK25: ``mace build setup ketcher`` and the GUI's Set Up Ketcher…. Shows the license line, the size and
    the destination; asks once on a terminal without ``yes``; downloads the pinned archive, checks its size
    and SHA-256 before unpacking, unpacks into a temporary sibling folder, writes the host files and the
    manifest last, then moves the folder into place (an interrupted setup leaves no manifest). Ketcher is
    Apache-2.0, so no acknowledgment is asked (``accept_academic`` is ignored). Returns 0 done (or already
    set up), 1 failed, 2 declined or no terminal without ``yes``."""
    say = lambda text="": out(str(text) + "\n")          # noqa: E731 (the hooks' out() writes what it is given)
    dest = folder()
    say(LICENSE_LINE)
    if installed_version(dest) == VERSION:
        bad = _changed_files(dest)
        if not bad:
            say(f"Ketcher {VERSION} is already set up in {dest}.")
            return 0
        say(f"{dest / bad[0]} does not match the bundle manifest ({len(bad)} file{'s' if len(bad) != 1 else ''}): "
            "Ketcher is set up again.")
    mb = round(BYTES / 1e6)
    say(f"The setup downloads {URL} ({mb} MB; about {UNPACKED_MB} MB once unpacked) into {dest}")
    from mace.preopt.mlip_install import quota_lines              # the plan's quota lines
    say("\n".join(quota_lines(dest, UNPACKED_MB, None)))           # no file count is known for the bundle
    if not yes:
        if not (tty and ask is not None):
            say(SETUP_NO_TTY.format(mb=mb))
            return 2
        if str(ask(SETUP_ASK) or "").strip().lower() not in ("y", "yes"):
            say(SETUP_DECLINED)
            return 2
    dest.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".ketcher-setup-", dir=str(dest.parent)))
    try:
        archive, bundle = work / ARCHIVE, work / TOOL
        bundle.mkdir()
        _download(_url(), archive, say)
        size, digest = archive.stat().st_size, _sha256(archive)
        if size != BYTES or digest != SHA256:
            raise ValueError(f"the download is {size:,} bytes with SHA-256 {digest}; Ketcher {VERSION}'s archive is "
                             f"{BYTES:,} bytes with SHA-256 {SHA256}")
        say(f"Checked: {size:,} bytes, SHA-256 {digest}")
        n = _unpack(archive, bundle)
        archive.unlink()
        man = finish_bundle(bundle)
        old = None
        if dest.exists():
            old = work / "previous"
            os.replace(dest, old)
        os.replace(bundle, dest)
        say(f"Ketcher {VERSION} is set up in {dest}: {n} files of the archive, {len(man['files'])} with MACE's "
            f"host files, {_size_mb(dest):.0f} MB.")
        return 0
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        say(f"Setting up Ketcher stopped: {exc}. Nothing was installed.")
        return 1
    finally:
        shutil.rmtree(work, ignore_errors=True)


# --- the kind ------------------------------------------------------------------------------------------------

def _one_line(text: str) -> bool:
    return "\n" not in text.strip() and "\r" not in text.strip()


def _rlabels_to_maps(mol: Any) -> None:
    """An R-group atom (``R#`` with ``M  RGP``, RDKit's ``_MolFileRLabel``) keeps its number as the attachment
    point's: R2 becomes ``*2`` (molecule's rule numbers unmapped dummies from 1 in atom order)."""
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 0 and a.GetAtomMapNum() == 0 and a.HasProp("_MolFileRLabel"):
            n = a.GetUnsignedProp("_MolFileRLabel")
            if n > 0:
                a.SetAtomMapNum(int(n))


def _on_the_field(exc: Any) -> Any:
    """R-mol-1 and the empty sketch name the sketch's field (the GUI shows them under the sketch, B9)."""
    from mace.core.refusal import RefusedError
    return RefusedError([dataclasses.replace(r, axis=KEY) if not r.axis and (r.reason == R_SKETCH_EMPTY or
                         r.reason.startswith(UNREADABLE_HEAD)) else r for r in exc.refusals])


def from_sketch(source: Optional[Any], values: Mapping[str, Any], *, ctx: Any = NOCTX,
                seed: Optional[int] = None) -> Built:
    """``molecule.sketch``: the molfile (V2000 or V3000) of the sketch, or one line of SMILES, read as
    ``molecule.from_file`` and ``molecule.from_smiles`` read theirs (R-mol-1 with "molfile" or "SMILES");
    attachment points (``R#``, ``*``, ``[*:n]``) become H placeholders labeled ``*n``; then hydrogens, a new
    seeded embedding (a sketch is flat), the force field and MACE Clean (``sketch.*``)."""
    from mace.core.refusal import RefusedError
    try:
        return _from_sketch(values, ctx, seed)
    except RefusedError as exc:
        raise _on_the_field(exc) from None


def _from_sketch(values: Mapping[str, Any], ctx: Any, seed: Optional[int]) -> Built:
    from . import molecule
    text = str(values.get(KEY) or "")
    if not text.strip():
        raise molecule._refuse(R_SKETCH_EMPTY)
    with deps.require("rdkit", _TITLE):
        if _one_line(text):
            smiles = {"smiles.text": text.strip(), **{f"smiles.{k}": values[f"sketch.{k}"]
                                                      for k in ("hydrogens", "forcefield", "clean")
                                                      if f"sketch.{k}" in values}}
            return molecule.from_smiles(None, smiles, ctx=ctx, seed=seed)
        from rdkit import Chem
        with molecule._rdkit_log() as lines:
            # sanitized while read, so the drawn stereo (wedges, a double bond's sides) is perceived from the 2D
            # coordinates before they are replaced
            mol = Chem.MolFromMolBlock(text, sanitize=True, removeHs=False)
            if mol is None:
                raise molecule._unreadable("molfile", lines)
            if mol.GetNumAtoms() == 0:
                raise molecule._refuse(R_SKETCH_EMPTY)
            mol = Chem.RWMol(molecule._sanitized(mol, "molfile", lines))
            _rlabels_to_maps(mol)
            places = molecule._placeholders_read(mol, "molfile", lines)
        return molecule._finish(mol.GetMol(), places, values, "sketch", seed=seed, embed_new=True, ctx=ctx)
