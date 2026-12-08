"""The one dated academic/non-commercial acknowledgment helper (BUILDER §10.3, CODES M3).

Moved from ``mace/preopt/fetch.py`` (critique 33): preopt's model acknowledgment and the Builder's
component acknowledgments (DSSR, EPINET, Materials Project non-commercial data) use this module.
With the default texts the prompts, outputs and record files are byte-identical to what preopt
wrote before the move (BK78). Standard library only (BUILDER BK3).
"""
from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

__all__ = ["ACADEMIC_WORD", "ACADEMIC_STATEMENT", "DEFAULT_TEXTS", "now_utc", "consent", "record", "read",
           "withdraw", "config_dir", "ack_dir", "component_texts"]

ACADEMIC_WORD = "ACADEMIC"
ACADEMIC_STATEMENT = ("I will use this model for academic, non-commercial work only, under its license "
                      "({license}); MACE tags every result made with it \"(academic license)\".")

#: The texts ``consent`` shows; ``{label}``, ``{license}``, ``{url}``, ``{word}`` and ``{statement}``
#: are filled in. These are preopt's texts, byte for byte (BK78).
DEFAULT_TEXTS: Mapping[str, str] = {
    "banner": ("\n{label} is for ACADEMIC, NON-COMMERCIAL USE ONLY: its weights are under the {license} "
               "({url}). It is never a default, never chosen by auto, and "
               "every result made with it is tagged \"(academic license)\".\n"),
    "no_flag": ("Not fetched: pass --accept-academic-license to acknowledge academic, non-commercial use "
                "(in the GUI: tick the acknowledgment under the license text).\n"),
    "prompt": "Type {word} to confirm: {statement}\n> ",
    "not_confirmed": "Not confirmed: nothing was downloaded.\n",
    "need_yes": "stdin is not a terminal: pass --yes with --accept-academic-license.\n",
    "statement": ACADEMIC_STATEMENT,
}


def now_utc() -> str:
    """The acknowledgment time stamp, ``%Y-%m-%dT%H:%M:%SZ`` in UTC."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def component_texts(noun: str, tag: str) -> Dict[str, str]:
    """The texts for a non-model component (BK79): "this model" becomes "this <noun>" ("program",
    "data"), "its weights are" becomes "it is", and the result tag replaces "(academic license)"."""
    out = {}
    for key, text in DEFAULT_TEXTS.items():
        text = text.replace("this model", "this " + noun).replace("its weights are under", "it is under")
        out[key] = text.replace("\"(academic license)\"", "\"" + tag + "\"")
    return out


def consent(*, label: str, license: str, url: str, accept: bool, yes: bool, ask, tty: bool, out,
            texts: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """How the user acknowledged academic, non-commercial use (``typed`` or ``flag``), or None.

    ``accept`` is the ``--accept-academic-license`` flag; on a terminal the user also types
    ``ACADEMIC``; without a terminal ``yes`` is needed. ``ask`` reads the typed answer (``input``
    when None) and ``out`` writes each text."""
    t = dict(DEFAULT_TEXTS)
    t.update(texts or {})
    statement = t["statement"].format(license=license)
    out(t["banner"].format(label=label, license=license, url=url))
    if not accept:
        out(t["no_flag"])
        return None
    if tty:
        answer = (ask or input)(t["prompt"].format(word=ACADEMIC_WORD, statement=statement)).strip()
        if answer != ACADEMIC_WORD:
            out(t["not_confirmed"])
            return None
        return "typed"
    if not yes:
        out(t["need_yes"])
        return None
    return "flag"


def record(component: str, how: str, *, license: str, statement: str, directory: Path,
           filename: str = "ACADEMIC.json") -> Path:
    """Write the dated acknowledgment ``{id, license, how, acknowledged_utc, statement}`` and return
    its path (the format preopt's ACADEMIC.json has always had: indent 2, no trailing newline)."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    rec = {"id": component, "license": license, "how": how, "acknowledged_utc": now_utc(),
           "statement": statement}
    (d / filename).write_text(json.dumps(rec, indent=2))
    return d / filename


def read(component: str, *, directory: Path, filename: str = "ACADEMIC.json") -> Optional[Dict[str, Any]]:
    """The recorded acknowledgment of ``component``, or None (no file, unreadable, another id, or
    no time stamp)."""
    try:
        rec = json.loads((Path(directory) / filename).read_text())
    except (OSError, ValueError):
        return None
    if isinstance(rec, dict) and rec.get("id") == component and rec.get("acknowledged_utc"):
        return rec
    return None


def withdraw(component: str, *, directory: Path, filename: str = "ACADEMIC.json") -> Optional[Path]:
    """Take back the recorded acknowledgment of ``component``: the record becomes ``<stem>.withdrawn.json`` in the
    same folder with ``withdrawn_utc`` added (the history stays; a later withdrawal replaces it), so ``read``
    returns None. Returns that file, or None when there was no acknowledgment to take back."""
    rec = read(component, directory=directory, filename=filename)
    if rec is None:
        return None
    d = Path(directory)
    kept = d / (Path(filename).stem + ".withdrawn.json")
    kept.write_text(json.dumps({**rec, "withdrawn_utc": now_utc()}, indent=2))
    (d / filename).unlink()
    return kept


def config_dir() -> Path:
    """MACE's config dir: ``MACE_CONFIG_DIR``, else ``$XDG_CONFIG_HOME/mace``, else ``~/.config/mace``
    (the rule of ``mace.analysis.rcsr.config_dir``)."""
    base = os.environ.get("MACE_CONFIG_DIR") or os.path.join(os.environ.get("XDG_CONFIG_HOME") or
                                                             os.path.expanduser("~/.config"), "mace")
    return Path(base)


def ack_dir() -> Path:
    """Where non-model components record their acknowledgment (``<component>.json``, BK79)."""
    return config_dir() / "licenses"
