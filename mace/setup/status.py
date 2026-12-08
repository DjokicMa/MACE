"""What MACE can use on this machine and what is missing: one row per item of the five pages of Settings > Install
and set up (``rows``), the rows ``mace setup list`` prints and MCP ``install_status`` returns.

Each row is asked of its owner and computed nowhere else: the ML potentials of ``mace.preopt.registry`` with
``mace.preopt.detect``; the Builder's components of ``mace.builder.deps`` (the state, and the action from
``deps.how``) with their licenses from ``mace.builder.licenses``; the optional-only lines of
``requirements-optional.txt``; the visible codes of ``mace.codes.listing.rows``, the xtb and DFTB+ programs, Zeo++,
ffmpeg and the QE pseudopotential families; the Materials Project key and the Hugging Face sign-in (present or absent:
no row carries a key's value), the dated acknowledgments and the license acceptances. Academic-only models are listed
only when asked (``academic``); one the user acknowledged is always listed on the ``access`` page.

``attempts.json`` (``<config dir>/setup/``) keeps the installs that ``mace setup install`` and the GUI started, so a
row reads "failed" or "installing" outside the process that ran them (``attempt``). ``withdraw`` takes back a dated
acknowledgment; nothing it served is deleted.

Standard library only at import: every owner is imported inside the function that asks it, so ``mace --help`` and
``mace setup --help`` import none of them, and no row imports one of the optional packages (their state is
``importlib.util.find_spec``'s).
"""
from __future__ import annotations

import datetime
import importlib.util
import json
import os
import re
import shutil
import socket
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

PAGES = ("mlip", "builder", "python", "programs", "access")
PAGE_LABELS = {"mlip": "ML potentials", "builder": "Builder tools", "python": "Python packages",
               "programs": "Programs and codes", "access": "Data access and licenses"}
STATES = ("found", "missing", "installing", "failed", "not_here", "needs_ack")
STATE_WORDS = {"found": "found", "missing": "not found", "installing": "installing", "failed": "failed",
               "not_here": "not installable here", "needs_ack": "needs your acknowledgment"}
ACTION_KINDS = ("install", "setup", "acknowledge", "acksetup", "withdraw", "mlip", "copy", "link", "site", "none")
#: (page, group) -> the group's heading, in the order a page shows its groups
GROUPS = {
    ("mlip", "models"): "Models", ("mlip", "environments"): "Environments",
    ("builder", "packages"): "Python packages", ("builder", "environments"): "Environments",
    ("builder", "downloads"): "Downloads", ("builder", "programs"): "Programs", ("builder", "access"): "Data access",
    ("python", "phonons"): "Phonons", ("python", "export"): "Export", ("python", "isosurfaces"): "Isosurfaces",
    ("python", "mcp"): "MCP", ("python", "builder"): "Builder",
    ("programs", "codes"): "Codes", ("programs", "programs"): "Programs",
    ("programs", "pseudopotentials"): "Quantum ESPRESSO pseudopotential families",
    ("access", "keys"): "Keys and sign-ins", ("access", "acknowledgments"): "Acknowledgments",
    ("access", "accepted"): "Licenses accepted",
}

REQUIREMENTS = Path(__file__).resolve().parents[2] / "requirements-optional.txt"
REQUIRED = REQUIREMENTS.with_name("requirements.txt")
#: the first comment line of requirements-optional.txt's Builder block (every line under it is a Builder package)
BUILDER_BLOCK = "# The Builder"
#: the group of each optional-only line outside the Builder block, by its normalized name
PY_GROUPS = {"phonopy": "phonons", "openpyxl": "export", "scikit-image": "isosurfaces", "mcp": "mcp"}
#: the module a line's package is imported as, where it is not its name
PY_IMPORT = {"scikit-image": "skimage"}
PY_USED_BY = {"phonopy": ["mace opt2d12 --calc-type PHONOPY", "mace analyze phonopy"],
              "openpyxl": ["mace database --action export --format excel", "the GUI's Database export"],
              "scikit-image": ["mace plotting --cube", "mace plotting --orbitals"], "mcp": ["mace mcp"]}
#: the names of the Builder components that are not a Python package's (theirs is their distribution name)
LABELS = {"ketcher": "Ketcher", "epinet": "EPINET", "pormake": "PORMAKE", "mattergen": "MatterGen",
          "enumlib": "enumlib", "crystalnets": "CrystalNets.jl", "3dna": "3DNA", "dssr": "DSSR",
          "materials-project": "Materials Project API key",
          "materials-project-nc": "Materials Project non-commercial data"}
SCOPE_WORDS = {"preopt": "mace preopt and Clean", "calc": "mace calc"}
#: a model's results are tagged with these words once its academic use is acknowledged (preopt's own tag)
MODEL_TAG = "(academic license)"

CONDA_WORDS = ("conda-forge's build: run it in a terminal; MACE does not run conda, because a conda install cannot be "
               "undone from here.")
NOT_CHECKED = "not checked yet: Check runs mace site check"
NOT_FOUND_CODE = "not found: set its module or folder, then Check"
FFMPEG_WORDS = "put ffmpeg on the PATH mace gui starts with, or set MACE_FFMPEG"
KEY_SET = "Set in the environment mace gui started from."
HF_FOUND = "hf auth login, or HF_TOKEN"
HF_MISSING = "run hf auth login, or set HF_TOKEN, where MACE runs"
STOPPED = "the install stopped before it ended (MACE was stopped?)"
NO_REQUIREMENTS = "not available here: requirements-optional.txt is not in this MACE"
ACADEMIC_COUNT = "{n} academic-only {models} not listed (opt-in): mace setup list --academic lists them."


# ---------------------------------------------------------------- the row
def _action(kind: str = "none", label: str = "", command: str = "", where: str = "", link: str = "",
            tool: str = "") -> Dict[str, str]:
    return {"kind": kind, "label": label, "command": command, "where": where, "link": link, "tool": tool}


def _row(page: str, group: str, item: str, label: str, state: str, *, used_by: Sequence[str] = (),
         version: Optional[str] = None, where: str = "", license: str = "", verdict: str = "default",
         academic: bool = False, reason: str = "", action: Optional[Dict[str, str]] = None,
         since: Optional[str] = None) -> Dict[str, Any]:
    return {"page": page, "group": group, "id": item, "label": label, "used_by": list(used_by), "state": state,
            "version": version, "where": where, "license": license, "verdict": verdict, "academic": bool(academic),
            "reason": reason, "action": action or _action(), "since": since}


def normalized(name: str) -> str:
    """A distribution's row id: lower case, every run of "-", "_" and "." one "-" (PeptideBuilder -> peptidebuilder)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def redact(text: str) -> str:
    """``text`` with the secret of every ``scheme://user:secret@`` taken out (an index URL can carry a token)."""
    return re.sub(r"([A-Za-z][A-Za-z0-9+.-]*://)[^/\s:@]+:[^/\s@]+@", r"\1***@", str(text or ""))


def _day(stamp: Any) -> Optional[str]:
    return str(stamp)[:10] if stamp else None


# ---------------------------------------------------------------- requirements-optional.txt
_LINE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*(.*?)\s*$")
_PAREN = re.compile(r"\(([^()]*)\)")


def _names(text: str) -> set:
    out = set()
    for line in text.splitlines():
        m = _LINE.match(line.strip())
        if m and not line.lstrip().startswith(("#", "-")):
            out.add(normalized(m.group(1)))
    return out


def python_items(text: Optional[str] = None, required: Optional[str] = None) -> Optional[List[Dict[str, Any]]]:
    """The optional-only lines of requirements-optional.txt (its lines minus requirements.txt's), in file order:
    ``{"id", "dist", "spec", "license", "group"}``. ``license`` is the parenthesized words of the nearest comment line
    above the line that has some; ``group`` is "builder" under the Builder block's comment, else ``PY_GROUPS``' (None for a line no
    group names). None when requirements-optional.txt is not in this MACE."""
    if text is None:
        try:
            text = REQUIREMENTS.read_text(encoding="utf-8")
        except OSError:
            return None
    if required is None:
        try:
            required = REQUIRED.read_text(encoding="utf-8")
        except OSError:
            required = ""
    skip = _names(required)
    out: List[Dict[str, Any]] = []
    comment: List[str] = []
    builder = False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("#"):
            builder = builder or line.startswith(BUILDER_BLOCK)
            comment.append(line.lstrip("# "))
            continue
        m = _LINE.match(line)
        if not line or line.startswith("-") or not m:
            comment = []
            continue
        dist, spec = m.group(1), m.group(2)
        item = normalized(dist)
        found = next((m for m in map(_PAREN.search, reversed(comment)) if m), None)
        comment = []
        if item in skip:
            continue
        out.append({"id": item, "dist": dist, "spec": spec, "license": found.group(1) if found else "",
                    "group": "builder" if builder else PY_GROUPS.get(item)})
    return out


# ---------------------------------------------------------------- attempts.json
def attempts_path() -> Path:
    from mace.utils import license_ack
    return license_ack.config_dir() / "setup" / "attempts.json"


def read_attempts() -> Dict[str, Dict[str, Any]]:
    try:
        data = json.loads(attempts_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in data.items() if isinstance(v, dict)} if isinstance(data, dict) else {}


def record_attempt(item: str, state: Optional[str], *, reason: str = "", log: str = "") -> None:
    """Keep ``item``'s attempt (``installing``, ``failed`` or ``done``; None forgets it) in attempts.json."""
    data = read_attempts()
    if state is None:
        data.pop(item, None)
    else:
        data[item] = {"state": state, "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                      "reason": redact(reason), "pid": os.getpid(), "host": socket.gethostname(), "log": str(log or "")}
    p = attempts_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, p)


class attempt:
    """``with attempt(items, log=...):`` around an install of ``items``: "installing" while it runs, then "done", or
    "failed" with the error's words (the error goes on, a cancel too)."""

    def __init__(self, items: Sequence[str], *, log: str = "") -> None:
        self.items, self.log = list(items), log

    def __enter__(self) -> "attempt":
        for item in self.items:
            record_attempt(item, "installing", log=self.log)
        return self

    def __exit__(self, kind, exc, tb) -> bool:
        for item in self.items:
            if kind is None:
                record_attempt(item, "done", log=self.log)
            else:
                record_attempt(item, "failed", reason=str(exc) or kind.__name__, log=self.log)
        return False


def _overlay(row: Dict[str, Any], attempts: Mapping[str, Dict[str, Any]], running: Mapping[str, Any],
             recheck: bool) -> None:
    """The live task (``running``) or the recorded attempt over a row's probed state."""
    live = running.get(row["id"])
    if live is not None:
        live = live if isinstance(live, dict) else {}
        row.update(state="installing", reason=f"since {live.get('since', '')}".strip(),
                   where=str(live.get("last") or ""), action=_action("none", "Cancel"))
        return
    rec = attempts.get(row["id"])
    if not rec or rec.get("state") not in ("installing", "failed"):
        return
    if recheck and row["state"] == "found":
        record_attempt(row["id"], None)
        return
    if rec["state"] == "installing":
        from mace.gui.registry import pid_alive
        if rec.get("host") == socket.gethostname() and pid_alive(rec.get("pid")):
            row.update(state="installing", reason=f"since {rec.get('utc', '')}",
                       action=_action("none", command=row["action"].get("command", "")))
            return
        reason = STOPPED
    else:
        reason = rec.get("reason") or "the install failed"
    row.update(state="failed", reason=reason, since=None,
               where=f"the log: {rec['log']}" if rec.get("log") else row["where"])


# ---------------------------------------------------------------- the pages
def rows(pages: Optional[Sequence[str]] = None, *, recheck: bool = False, running: Optional[Mapping[str, Any]] = None,
         academic: bool = False) -> List[Dict[str, Any]]:
    """Every row of ``pages`` (all five by default, in ``PAGES`` order). ``recheck`` forgets the owners' caches;
    ``running`` maps an item id to its live task (the GUI); ``academic`` also lists the academic-only models. A page
    whose owner cannot be imported is one row, "not available here: <the import error>"."""
    want = [p for p in PAGES if pages is None or p in pages]
    bad = [p for p in (pages or ()) if p not in PAGES]
    if bad:
        raise ValueError(f"no page {bad[0]!r}: the pages are {', '.join(PAGES)}")
    ctx: Dict[str, Any] = {"recheck": recheck, "running": dict(running or {}), "academic": academic,
                           "attempts": read_attempts()}
    if recheck:
        _forget()
    out: List[Dict[str, Any]] = []
    for page in want:
        try:
            out += _PAGE[page](ctx)
        except ImportError as exc:
            out.append(_row(page, "", "unavailable", PAGE_LABELS[page], "not_here",
                            reason=f"not available here: {exc}"))
    return out


def academic_hidden(pages: Optional[Sequence[str]] = None, academic: bool = False) -> int:
    """How many academic-only models the ``mlip`` page leaves out (0 when it is not asked for, or with ``academic``)."""
    if academic or (pages is not None and "mlip" not in pages):
        return 0
    from mace.preopt import registry
    return sum(1 for m in registry.load(scope=None, include_academic=True) if m.get("academic"))


def academic_line(n: int) -> str:
    return ACADEMIC_COUNT.format(n=n, models="model is" if n == 1 else "models are") if n else ""


def listing(pages: Optional[Sequence[str]] = None, *, recheck: bool = False, academic: bool = False) -> Dict[str, Any]:
    """The JSON of ``mace setup list --json`` and of MCP ``install_status``."""
    shown = [p for p in PAGES if pages is None or p in pages]
    n = academic_hidden(pages, academic)
    return {"schema": "mace.setup.list/1", "pages": [{"id": p, "label": PAGE_LABELS[p]} for p in shown],
            "rows": rows(pages, recheck=recheck, academic=academic), "academic_not_listed": n,
            "notes": [academic_line(n)] if n else []}


def _forget() -> None:
    from mace.builder import deps
    deps.reset()
    try:
        from mace.analysis import zeopp
        zeopp._CACHE.clear()                  # Zeo++ is found again (its cache is keyed by PATH, not by the disk)
    except ImportError:
        pass


def _builder(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """The Builder's kinds as the rows need them, once per ``rows`` call: the titles of the kinds that name each
    component, and the first acknowledgment and key refusal each licensed component gives a kind here."""
    if "builder" not in ctx:
        from mace import builder
        from mace.builder import deps, licenses
        users: Dict[str, List[str]] = {}
        acks: Dict[str, Any] = {}
        keys: Dict[str, Any] = {}
        for k in builder.default_registry().kinds():
            for c in k.components:
                users.setdefault(c, []).append(k.title)
            for r in licenses.gate(k):
                route = deps.how([r])[0]["route"]
                (acks if route == "acknowledge" else keys).setdefault(r.value, r)
        ctx["builder"] = {"users": users, "acks": acks, "keys": keys}
    return ctx["builder"]


def _python_route(dist: str):
    """``(state, kind, command, where)`` of a missing Python package for the Python that runs MACE (``deps._pip``):
    the installer where this Python can be written; conda-forge's line to copy for its builds in a writable conda
    environment (MACE runs no conda); the user folder's line to copy, or no line, where it cannot be written."""
    from mace.builder import deps
    command, where = deps._pip([dist])
    if deps._conda_env() and dist.lower() in deps.CONDA_FORGE:
        return "missing", "copy", command, CONDA_WORDS
    if not command:
        return "not_here", "none", "", where
    if where.startswith(deps.WHERE_USER):
        return "not_here", "copy", command, where
    return "missing", "install", command, where


def _site_folder(module: str) -> str:
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        return ""
    if spec is None:
        return ""
    if spec.submodule_search_locations:
        return os.path.dirname(list(spec.submodule_search_locations)[0])
    return os.path.dirname(spec.origin or "")


def _version(dist: str) -> Optional[str]:
    import importlib.metadata
    try:
        return importlib.metadata.version(dist)
    except (importlib.metadata.PackageNotFoundError, OSError, ValueError):
        return None


def _builder_rows(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    from mace.builder import deps, licenses
    b = _builder(ctx)
    out: List[Dict[str, Any]] = []
    order = {"packages": 0, "environments": 1, "downloads": 2, "programs": 3}
    for name, p in deps.COMPONENTS.items():
        if p.kind == "data":
            continue
        group = ("packages" if p.kind == "python" or (p.kind == "program" and p.dist) else
                 {"env": "environments", "asset": "downloads"}.get(p.kind, "programs"))
        used = b["users"].get(name, [])
        title = used[0] if used else LABELS.get(name, p.dist or name)
        ok = deps.status(name)[0]
        lic = licenses.COMPONENTS.get(licenses.licensed_as(name)) or licenses.COMPONENTS.get(name)
        ack = b["acks"].get(licenses.licensed_as(name))
        label = p.dist if group == "packages" else LABELS.get(name, name)
        row = _row("builder", group, name, label, "found" if ok and ack is None else "missing", used_by=used,
                   license=lic.license if lic else "", verdict=lic.verdict if lic else "default",
                   academic=bool(lic and lic.verdict == "opt-in" and not lic.commercial))
        if ok:
            row["version"] = _version(p.dist) if group == "packages" else None
            row["where"] = (shutil.which(p.target) or "" if p.kind == "program" else
                            _site_folder(p.target) if p.kind == "python" else "")
        refusal = None if ok else deps.refusal(name, title)
        if ack is not None:
            h = deps.how([ack])[0]
            row.update(state="needs_ack", reason=ack.reason,
                       action=_action("acknowledge" if ok else "acksetup",
                                      "Acknowledge…" if ok else "Acknowledge and Download…",
                                      h["command"], h["where"], h["link"], h["tool"]))
        elif refusal is not None:
            h = deps.how([refusal])[0]
            row["reason"] = refusal.reason
            if h["route"] == "pip":
                state, kind, _, where = _python_route(p.dist)
                row.update(state=state, action=_action(kind, "Install…" if kind == "install" else "How to Install",
                                                       h["command"], h["where"] if kind != "copy" or
                                                       where != CONDA_WORDS else where))
            elif h["route"] in ("program", "julia"):
                row["action"] = _action("copy" if h["command"] else "link", "How to Install", h["command"],
                                        h["where"], h["link"])
            elif h["route"] == "setup":
                row["action"] = _action("setup", f"Set Up {LABELS.get(name, name)}…", h["command"], h["where"],
                                        h["link"], h["tool"])
            else:
                row["action"] = _action("none", "", h["command"], h["where"], h["link"], h["tool"])
        if group == "packages":
            _overlay(row, ctx["attempts"], ctx["running"], ctx["recheck"])
        elif name in ctx["running"]:
            _overlay(row, {}, ctx["running"], ctx["recheck"])
        out.append(row)
    out.sort(key=lambda r: order[r["group"]])
    out += _builder_access_rows(ctx)
    return out


def _builder_access_rows(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The two Data access rows of the Builder tools page: the Materials Project key (its place is the Data access
    page) and the acknowledgment of its non-commercial data (the Builder's setup records it)."""
    from mace.builder import deps, licenses
    b = _builder(ctx)
    out = []
    c = licenses.COMPONENTS["materials-project"]
    key = b["keys"].get("materials-project")
    have = bool(os.environ.get(c.key_required or "MP_API_KEY", "").strip())
    out.append(_row("builder", "access", "materials-project", LABELS["materials-project"],
                    "found" if have else "missing", used_by=b["users"].get("materials-project", []),
                    license=c.license, verdict=c.verdict, where=KEY_SET if have else "",
                    reason="" if have else (key.reason if key is not None else deps.WHERE_KEY),
                    action=_action("link", PAGE_LABELS["access"], "", "" if have else deps.WHERE_KEY,
                                   "access:materials-project-key")))
    name = "materials-project-nc"
    c = licenses.COMPONENTS[name]
    rec = licenses.acknowledgment(name)
    ack = b["acks"].get(name)
    row = _row("builder", "access", name, LABELS[name], "found" if rec else "needs_ack",
               used_by=b["users"].get(name, []), license=c.license, verdict=c.verdict, academic=not c.commercial,
               since=_day(rec.get("acknowledged_utc")) if rec else None)
    if rec:
        row["where"] = f"acknowledged {_day(rec.get('acknowledged_utc'))} ({rec.get('how', '')})"
        row["action"] = _action("link", PAGE_LABELS["access"], link=f"access:{name}")
    elif ack is not None:
        h = deps.how([ack])[0]
        row.update(reason=ack.reason, action=_action("acknowledge", "Acknowledge…", h["command"], h["where"],
                                                     h["link"], h["tool"]))
    else:
        row["reason"] = licenses.NEEDS_ACK.format(what=LABELS[name], how=licenses.ACK_HOW.format(tool=name))
        row["action"] = _action("acknowledge", "Acknowledge…", f"mace build setup {name} --accept-academic-license",
                                tool=name)
    out.append(row)
    return out


def _python_rows(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    items = python_items()
    if items is None:
        return [_row("python", "", "requirements-optional", "requirements-optional.txt", "not_here",
                     reason=NO_REQUIREMENTS)]
    from mace.builder import deps, licenses
    by_dist = {normalized(p.dist): name for name, p in deps.COMPONENTS.items()
               if p.dist and p.kind in ("python", "program")}
    users = _builder(ctx)["users"] if any(i["id"] in by_dist for i in items) else {}
    out = []
    for it in items:
        comp = by_dist.get(it["id"])
        if comp is not None:
            ok = deps.status(comp)[0]
            lic = licenses.COMPONENTS.get(comp)
            license, verdict, used = (lic.license, lic.verdict, users.get(comp, [])) if lic else (it["license"],
                                                                                              "default", [])
            module = deps.COMPONENTS[comp].target
        else:
            module = PY_IMPORT.get(it["id"], it["id"])
            try:
                ok = importlib.util.find_spec(module) is not None
            except (ImportError, ValueError):
                ok = False
            license, verdict, used = it["license"], "default", PY_USED_BY.get(it["id"], [])
        row = _row("python", it["group"] or "", it["id"], it["dist"], "found" if ok else "missing", used_by=used,
                   license=license, verdict=verdict)
        if ok:
            row["version"] = _version(it["dist"])
            row["where"] = (shutil.which(module) or "" if comp is not None and deps.COMPONENTS[comp].kind == "program"
                            else _site_folder(module))
        else:
            state, kind, command, where = _python_route(it["dist"])
            row["state"] = state
            row["reason"] = (deps.refusal(comp, used[0] if used else it["dist"]).reason if comp is not None else
                             deps.MISSING_PACKAGE.format(kind=used[0] if used else it["dist"], package=it["dist"],
                                                         hint=f"pip install {it['dist']}"))
            if kind == "install":
                row["action"] = _action("install", "Install…", f"mace setup install python {it['id']}")
            else:
                row["action"] = _action(kind, "How to Install" if command else "", command, where)
        _overlay(row, ctx["attempts"], ctx["running"], ctx["recheck"])
        out.append(row)
    return out


def _mlip_rows(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    from mace.preopt import detect, registry
    out = []
    probed = set()
    models = registry.load(scope=None, include_academic=ctx["academic"])
    for m in models:
        py = detect.configured_python(m)
        st = detect.mlip_status(m, recheck=ctx["recheck"] and py not in probed, timeout=detect.PROBE_TIMEOUT_GUI)
        probed.add(py)
        status = st["status"]
        state = {"ready": "found", "needs_ack": "needs_ack", "import_failed": "failed"}.get(status, "missing")
        hint = st.get("hint", "")
        commands = [hint] if hint.startswith("mace ") and ";" not in hint else detect.hint_commands(hint)
        w = m.get("weights") or {}
        out.append(_row("mlip", "models", m["id"], m["label"], state,
                        used_by=[SCOPE_WORDS.get(s, s) for s in m.get("scopes", registry.SCOPES)],
                        where=st.get("weights_path") or "",
                        license=w.get("license", ""), verdict="opt-in" if m.get("academic") else "default",
                        academic=bool(m.get("academic")),
                        reason="" if state == "found" else (st.get("reason") or detect.status_words(status)),
                        action=_action("none") if state == "found" else
                        _action("mlip", PAGE_LABELS["mlip"], commands[0] if commands else "", st.get("hint", ""))))
    for env in sorted({detect.env_name(m) for m in models}, key=lambda e: (e != detect.DEFAULT_ENV, e)):
        py, source = detect.python_source(env)
        hint = detect.setup_hint({})
        commands = detect.hint_commands(hint)
        out.append(_row("mlip", "environments", f"env-{env}", f"ML environment ({env})",
                        "found" if py else "missing", where=f"{py} ({source})" if py else "",
                        reason="" if py else f"no ML environment is set up (MACE looks in {detect.default_env_dir(env)})",
                        action=_action("none") if py else _action("mlip", PAGE_LABELS["mlip"],
                                                                  commands[0] if commands else "", hint)))
    return out


def _conda_line(commands: Sequence[str]) -> str:
    """The conda line of an owner's commands, only in a writable conda environment (one runnable line per field)."""
    from mace.builder import deps
    if not deps._conda_env():
        return ""
    return next((c for c in commands if c.startswith("conda ")), "")


def _url(text: str) -> str:
    m = re.search(r"https?://\S+?(?=[\s,;)]|$)", text or "")
    return m.group(0) if m else ""


def _programs_rows(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    from mace.codes import listing, versions
    out = []
    record = versions.stored()
    checked = isinstance(record.get("codes"), dict)
    # the day of mace site check's record: versions.store writes detected_at in UTC, so it is the UTC day
    stamp = record.get("detected_at")
    day = _day(stamp) if isinstance(stamp, str) and re.match(r"\d{4}-\d{2}-\d{2}", stamp) else None
    for r in listing.rows():
        inst = r.get("installed_version")
        if inst:
            where = f"module {inst['module']}" if inst.get("module") else str(inst.get("source") or "")
            since = day if inst.get("source") != "reported" else None      # a pinned version was never checked
            if since:
                where = "; ".join(w for w in (where, f"checked {since} (mace site check)") if w)
            out.append(_row("programs", "codes", r["name"], r["product_name"], "found", version=inst.get("version"),
                            where=where, action=_action("site", "Check", "mace site check"), since=since))
        else:
            out.append(_row("programs", "codes", r["name"], r["product_name"], "missing",
                            reason=NOT_FOUND_CODE if checked else NOT_CHECKED,
                            action=_action("site", "Check", "mace site check")))
    out += _program_rows(ctx)
    from mace.codes.qe import pseudo
    for fam in pseudo.list_families():
        where = (fam.get("folder") or "") if fam["state"] != "bundled" else "bundled (unpacks on first use)"
        if fam["state"] == "user":
            where = f"{fam['folder']} ({fam.get('files', 0)} {'file' if fam.get('files') == 1 else 'files'})"
        out.append(_row("programs", "pseudopotentials", fam["family"], fam["label"], "found",
                        version=fam.get("version"), where=where, license=fam.get("license") or ""))
    return out


def _program_rows(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    from mace.preopt import detect
    out = []
    st = detect.xtb_status(recheck=ctx["recheck"])
    if st["status"] == "ready":
        version = ".".join(str(x) for x in st["version"]) if isinstance(st.get("version"), (tuple, list)) else \
            st.get("version")
        where = st.get("path") or ""
        out.append(_row("programs", "programs", "xtb", "xtb", "found", version=version and str(version),
                        where=f"module {st['module']}" if st.get("module") else where))
    else:
        hint = detect.xtb_hint(st)
        line = _conda_line(detect.hint_commands(hint))
        out.append(_row("programs", "programs", "xtb", "xtb", "missing", reason=st.get("reason") or "",
                        action=_action("copy" if line else "none", "How to Install", line, hint)))
    from mace.calculators import registry as calc
    be = calc.get("dftb")
    prog = be.status(method="gfn2", recheck=ctx["recheck"])
    if prog.get("available"):
        out.append(_row("programs", "programs", "dftb", "DFTB+", "found", version=prog.get("version"),
                        where=f"module {prog['module']}" if prog.get("module") else str(prog.get("source") or "")))
    else:
        line = _conda_line(prog.get("commands") or [])
        out.append(_row("programs", "programs", "dftb", "DFTB+", "missing", reason=prog.get("reason") or "",
                        action=_action("copy" if line else "none", "How to Install", line, prog.get("hint", ""))))
    skf = be.status(method="skf")
    if skf.get("available"):
        from mace.calculators import dftb
        out.append(_row("programs", "programs", "dftb-skf", "DFTB+ Slater-Koster set", "found",
                        where=str(dftb.skf_dir() or "")))
    else:
        out.append(_row("programs", "programs", "dftb-skf", "DFTB+ Slater-Koster set", "missing",
                        reason=skf.get("reason") or "",
                        action=_action("none", "", "", skf.get("hint", ""), _url(skf.get("hint", "")))))
    from mace.analysis import zeopp
    path = zeopp.find()
    out.append(_row("programs", "programs", "zeopp", "Zeo++", "found" if path else "missing", where=path or "",
                    reason="" if path else zeopp.INSTALL_HINT,
                    action=_action() if path else _action("link", "", "", zeopp.INSTALL_HINT,
                                                          _url(zeopp.INSTALL_HINT))))
    from mace.gui import animexport
    path = animexport.ffmpeg_path()
    out.append(_row("programs", "programs", "ffmpeg", "ffmpeg", "found" if path else "missing", where=path or "",
                    used_by=["WebM and MP4 export"], reason="" if path else f"not found: {FFMPEG_WORDS}",
                    action=_action() if path else _action("none", "", "", FFMPEG_WORDS)))
    return out


def _hf_signed_in() -> bool:
    """A Hugging Face token is set (HF_TOKEN, or the older HUGGING_FACE_HUB_TOKEN) or saved where huggingface_hub
    keeps it (``constants.HF_TOKEN_PATH``: HF_TOKEN_PATH, else ``<HF_HOME>/token``, HF_HOME defaulting to
    ``$XDG_CACHE_HOME/huggingface``): whether, never what. huggingface_hub is not imported."""
    if (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip():
        return True
    def place(p):
        return os.path.expandvars(os.path.expanduser(p))
    home = place(os.environ.get("HF_HOME") or os.path.join(os.environ.get("XDG_CACHE_HOME") or
                                                           os.path.join(os.path.expanduser("~"), ".cache"),
                                                           "huggingface"))
    return os.path.isfile(place(os.environ.get("HF_TOKEN_PATH") or os.path.join(home, "token")))


def _access_rows(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    from mace.builder import deps, licenses
    out = []
    c = licenses.COMPONENTS["materials-project"]
    have = bool(os.environ.get(c.key_required or "MP_API_KEY", "").strip())
    out.append(_row("access", "keys", "materials-project-key", LABELS["materials-project"],
                    "found" if have else "missing", license=c.license, verdict=c.verdict,
                    where=KEY_SET if have else "", reason="" if have else deps.WHERE_KEY,
                    action=_action() if have else _action("none", "", "", deps.WHERE_KEY)))
    hf = _hf_signed_in()
    out.append(_row("access", "keys", "hugging-face", "Hugging Face sign-in", "found" if hf else "missing",
                    where=HF_FOUND if hf else "", reason="" if hf else HF_MISSING,
                    action=_action() if hf else _action("copy", "How to Sign In", "hf auth login", HF_MISSING)))
    b = _builder(ctx)
    for name, comp in licenses.COMPONENTS.items():
        if not comp.ack_required:
            continue
        rec = licenses.acknowledgment(name)
        label = comp.label or LABELS.get(name, name)
        if rec:
            out.append(_ack_row(name, label, comp.license, rec, comp.tag))
        elif name in b["acks"]:
            h = deps.how([b["acks"][name]])[0]
            out.append(_row("access", "acknowledgments", name, label, "needs_ack", license=comp.license,
                            verdict=comp.verdict, academic=True, reason=b["acks"][name].reason,
                            action=_action("link", PAGE_LABELS["builder"], h["command"], h["where"],
                                           f"builder:{_builder_row_of(name)}", h["tool"])))
    from mace.preopt import detect, registry
    models = registry.load(scope=None, include_academic=True)
    for m in models:
        if not m.get("academic"):
            continue
        rec = detect.academic_ack(m)
        lic = (m.get("weights") or {}).get("license", "")
        if rec:
            out.append(_ack_row(m["id"], m["label"], lic, rec, MODEL_TAG))
        elif ctx["academic"]:
            out.append(_row("access", "acknowledgments", m["id"], m["label"], "needs_ack", license=lic,
                            verdict="opt-in", academic=True, reason=detect.status_words("needs_ack"),
                            action=_action("link", PAGE_LABELS["mlip"],
                                           f"mace mlip fetch {m['id']} --accept-academic-license",
                                           link=f"mlip:{m['id']}")))
    for m in models:
        if m.get("academic") and not (ctx["academic"] or detect.academic_ack(m)):
            continue
        try:
            rec = json.loads((detect.record_dir(m) / "ACCEPTED.json").read_text())
        except (OSError, ValueError):
            continue
        if isinstance(rec, dict) and rec.get("id") == m["id"] and rec.get("accepted_utc"):
            out.append(_accepted_row(m["id"], m["label"], str(rec.get("license") or ""), rec["accepted_utc"]))
    from mace.codes.qe import pseudo
    from mace.utils import license_ack
    for fam, (folder, man) in pseudo.installed().items():
        rec = license_ack.read(fam, directory=folder, filename=pseudo.ACCEPTED)
        if rec:
            out.append(_accepted_row(fam, str(man.get("label") or fam), str(rec.get("license") or ""),
                                     rec["acknowledged_utc"]))
    return out


def _builder_row_of(name: str) -> str:
    """The Builder tools row whose button acknowledges ``name`` (3DNA's v2.4.8 build: the 3DNA row)."""
    from mace.builder import licenses
    return next((k for k, (_, _, other) in licenses.BY_BUILD.items() if other == name), name)


def _ack_row(item: str, label: str, license: str, rec: Mapping[str, Any], tag: str) -> Dict[str, Any]:
    day = _day(rec.get("acknowledged_utc"))
    return _row("access", "acknowledgments", item, label, "found", license=license, verdict="opt-in", academic=True,
                where=f"acknowledged {day} ({rec.get('how', '')})", since=day,
                action=_action("withdraw", "Withdraw…", f"mace setup acknowledgments --withdraw {item}"))


def _accepted_row(item: str, label: str, license: str, stamp: Any) -> Dict[str, Any]:
    day = _day(stamp)
    return _row("access", "accepted", f"accepted-{item}", label, "found", license=license,
                where=f"accepted {day} ({license})", since=day)


_PAGE = {"mlip": _mlip_rows, "builder": _builder_rows, "python": _python_rows, "programs": _programs_rows,
         "access": _access_rows}


# ---------------------------------------------------------------- withdrawal
def _ack_target(item: str) -> Optional[Dict[str, Any]]:
    """What withdrawing ``item`` (an acknowledged component or academic model) touches, or None for anything else."""
    from mace.builder import deps, licenses
    from mace.utils import license_ack
    comp = licenses.COMPONENTS.get(item)
    if comp is not None and comp.ack_required:
        probe = deps.COMPONENTS.get(item)
        folder = deps._data_dir() / probe.target if probe is not None and probe.kind == "asset" else None
        return {"id": item, "label": comp.label or LABELS.get(item, item), "license": comp.license,
                "record": licenses.acknowledgment(item), "directory": license_ack.ack_dir(),
                "filename": f"{item}.json", "folder": folder, "tag": comp.tag}
    from mace.preopt import detect, registry
    m = registry.get(item, scope=None)
    if m is not None and m.get("academic"):
        return {"id": item, "label": m["label"], "license": (m.get("weights") or {}).get("license", ""),
                "record": detect.academic_ack(m), "directory": detect.record_dir(m), "filename": "ACADEMIC.json",
                "folder": detect.record_dir(m), "tag": MODEL_TAG}
    return None


def _size(folder: Optional[Path]) -> int:
    total = 0
    if folder is None or not folder.is_dir():
        return 0
    for base, _, files in os.walk(folder):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(base, f))
            except OSError:
                pass
    return total


def size_text(n: int) -> str:
    return f"{n / 1e6:.4g} MB" if n >= 1e5 else f"{n / 1e3:.4g} kB"


def withdraw_info(item: str) -> Dict[str, Any]:
    """What withdrawing ``item``'s acknowledgment does, said before it is done: ``{"id", "label", "license", "date",
    "folder", "size", "tag", "text"}``. Raises ``ValueError`` (in words) for an item with no acknowledgment."""
    t = _ack_target(item)
    if item.startswith("accepted-"):
        raise ValueError(f"{item[len('accepted-'):]}: a license acceptance is a record of what you accepted; it is "
                         "not withdrawn here")
    if t is None or t["record"] is None:
        raise ValueError(f"{item} has no acknowledgment to withdraw (mace setup acknowledgments lists them)")
    folder = t["folder"] if t["folder"] is not None and t["folder"].is_dir() else None
    size = _size(folder)
    date = _day(t["record"].get("acknowledged_utc"))
    kept = (f" What is downloaded stays in {folder} ({size_text(size)}); MACE deletes nothing." if folder is not None
            else " MACE deletes nothing.")
    text = (f"Withdraw your acknowledgment of {t['label']} ({t['license']}, given {date})? MACE then refuses it again "
            f"until you acknowledge it again, which runs its setup again.{kept} Results you already made keep their "
            f"\"{t['tag']}\" tag and date.")
    return {"id": item, "label": t["label"], "license": t["license"], "date": date,
            "folder": str(folder) if folder is not None else None, "size": size, "tag": t["tag"], "text": text}


def withdraw(item: str) -> Dict[str, Any]:
    """Take back ``item``'s acknowledgment: its record is renamed ``<stem>.withdrawn.json`` with ``withdrawn_utc``
    (``license_ack.withdraw``), so MACE refuses it again at once; nothing downloaded is deleted and results already
    made keep their tag. Returns ``withdraw_info``'s answer plus ``"record"`` (the renamed file) and ``"done"`` (the
    sentence that says it is done)."""
    info = withdraw_info(item)
    from mace.utils import license_ack
    t = _ack_target(item)
    path = license_ack.withdraw(item, directory=t["directory"], filename=t["filename"])
    return {**info, "record": str(path), "done": f"Withdrawn. {info['label']} needs your acknowledgment again."}
