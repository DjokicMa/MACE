"""Normalization for the golden harness: path placeholders, named masks,
canonical JSON and hashing.

Paths are always replaced (@CORPUS@, @TMP@ for the case's work folder,
@REPO@, @PY@, @HOME@, @MPLCONFIG@), the way tests/test_site_g_goldens.py does.
Everything else is opt-in per item through MASKS. Whitespace is never stripped
or reflowed (job scripts carry significant trailing spaces) and numbers are
never masked broadly: pin an input rather than mask an output.
"""
import hashlib
import json
import os
import re
import socket
from typing import Dict, List, Optional, Pattern, Sequence, Tuple

# name -> (pattern, replacement); an item opts in by naming them in its MASKS.
MASKS: Dict[str, Tuple[Pattern, str]] = {
    "iso_datetime": (re.compile(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)?"),
                     "@DATETIME@"),
    # CRYSTAL's "DATE 29 05 2024 TIME 10:17:45.3" (the spacing around it is kept)
    "crystal_date": (re.compile(r"(DATE\s+)\d{1,2}\s+\d{1,2}\s+\d{4}(\s+TIME\s+)\d{1,2}:\d\d:\d\d(?:\.\d+)?"),
                     r"\1@DATE@\2@TIME@"),
    "slurm_jobid": (re.compile(r"(Submitted batch job |SLURM_JOB_ID=)\d+"), r"\1@JOBID@"),
    # the job script's checksum line covers the paths replaced above
    "cksum": (re.compile(r"(cksum of the lines above: )\d+ \d+"), r"\1@CKSUM@"),
    # the module-discovery comment and SLURM's node name; the machine's own
    # name is masked too (whole words only, see normalize_text)
    "host": (re.compile(r"(?<=does not load on )\S+(?=; using)|(?<=SLURMD_NODENAME=)\S+"), "@HOST@"),
}

_MIN_HOST = 4


def path_table(*, corpus, workdir, repo, python, home, mplconfig=None, prefixes=()) -> List[Tuple[str, str]]:
    """(literal, token) pairs, each path as given and as its realpath, longest
    literal first, so nested paths get the most specific token (the corpus
    symlink's target inside the checkout -> @CORPUS@, HOME=<workdir>/home ->
    @HOME@). On equal literals the earlier token below wins. ``prefixes``
    (sys.prefix, sys.base_prefix: site-packages in tracebacks, warnings and
    module paths) become @PYPREFIX@; a one-component prefix such as /usr is
    left alone, it would rewrite ordinary system paths."""
    pairs = {}
    entries = [(corpus, "@CORPUS@"), (home, "@HOME@"), (mplconfig, "@MPLCONFIG@"),
               (workdir, "@TMP@"), (repo, "@REPO@"), (python, "@PY@")]
    entries += [(p, "@PYPREFIX@") for p in prefixes]
    for path, token in entries:
        if not path:
            continue
        for form in (str(path), os.path.realpath(str(path))):
            form = form.rstrip("/")
            if len(form) > 1 and (token != "@PYPREFIX@" or form.count("/") >= 2):
                pairs.setdefault(form, token)
    return sorted(pairs.items(), key=lambda kv: (-len(kv[0]), kv[0]))


def normalize_text(text: str, table, masks: Sequence[str] = (), *, hostname: Optional[str] = None) -> str:
    """Replace the table's paths (one pass, longest literal first), then apply
    the named masks in order. ``hostname`` defaults to socket.gethostname()
    (only the "host" mask uses it)."""
    if table:
        lookup = dict(table)
        pattern = re.compile("|".join(re.escape(lit) for lit, _ in table))
        text = pattern.sub(lambda m: lookup[m.group(0)], text)
    for name in masks:
        try:
            pattern, repl = MASKS[name]
        except KeyError:
            raise ValueError("unknown mask %r (known: %s)" % (name, ", ".join(sorted(MASKS)))) from None
        text = pattern.sub(repl, text)
        if name == "host":
            host = socket.gethostname() if hostname is None else hostname
            # a short name would mask ordinary words; a longer one only as a whole word
            if host and len(host) >= _MIN_HOST:
                text = re.sub(r"\b" + re.escape(host) + r"\b", "@HOST@", text)
    return text


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=False) + "\n"


def digest(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
