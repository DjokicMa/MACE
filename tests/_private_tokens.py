"""Private names the tracked tree must not hold, kept here only as SHA-256 digests (so a guard does not carry the
name it guards against).

* ``ACCOUNT_SHA256``: the SLURM account built into MACE 1.1.6, lower case. A token is folded to lower case before
  it is hashed, so any spelling of the account is found.
* ``LOGIN_SHA256``: the owner's HPCC login, lower case. A token is hashed as written: the project's public home
  (its GitHub address, in mixed case) is not the login and stays.

``contains_private(text)`` splits ``text`` into tokens of letters, digits, ``_``, ``.`` and ``-`` and hashes each
contiguous run of a token's parts split at ``_``, ``.`` and ``-`` (so ``x_q_long``, ``x_q.sh`` and a login inside a
path or an address are found: ``/mnt/scratch/<login>/run`` and ``<login>@host`` hold it as a token of their own).
Only runs of a digest's length are hashed (the length of a name is kept beside its digest, so a scan of the whole
tree stays fast). ``digests`` replaces the two: {digest: (fold to lower case first, length)}.

Recorded data follows one rule before it is committed (tests/data/README.md): the account, a partition of that
name, the login, home and scratch paths become placeholders (``lab_q``, ``lab_q_long``, ``user``,
``/mnt/scratch/user/...``)."""
import functools
import hashlib
import re
from typing import Dict, Iterator, List, Optional, Tuple

ACCOUNT_SHA256 = "1907167338c9dea6e8b758e9ffe7e4dbe3e0fafc90314c4f1b4a65fcaf7158e3"
LOGIN_SHA256 = "f2ba223803b152c7b15c241470edd7fa197df57eae0c597d2e4cdd18775135dd"
ACCOUNT_ONLY = {ACCOUNT_SHA256: (True, 9)}
LOGIN_ONLY = {LOGIN_SHA256: (False, 8)}
DIGESTS = {**ACCOUNT_ONLY, **LOGIN_ONLY}
# the login in any case (the guards whose patterns were case-insensitive before)
LOGIN_ANY_CASE = {LOGIN_SHA256: (True, 8)}
# the two developers' home folders (/home/<name>) that runtime code must not name, as written
HOME_SHA256 = ("d7ae9de750a5640adf6e724d72643767faa73bca2941781dae9d276ff2d4b4ca",
               "04541407173aaf05bae3177ccb57f1663e17c1e30b9519417d0c406796b7fa72")
HOME_RE = re.compile(r"/home/([A-Za-z0-9_.-]+)")

TOKEN_RE = re.compile(r"[A-Za-z0-9_.-]+")
SEP_RE = re.compile(r"([_.-])")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def decoy(name: str, fold: bool = True) -> Dict[str, Tuple[bool, int]]:
    """``digests`` for a planted test name."""
    return {sha256(name.lower() if fold else name): (fold, len(name))}


def pieces(token: str) -> Iterator[str]:
    """Every contiguous run of ``token``'s parts (split at ``_``, ``.``, ``-``), joined as written."""
    parts = SEP_RE.split(token)          # [part, sep, part, sep, ...]
    for i in range(0, len(parts), 2):
        for j in range(i, len(parts), 2):
            run = "".join(parts[i:j + 1])
            if run:
                yield run


@functools.lru_cache(maxsize=None)
def _token_hits(token: str, digests: Tuple[Tuple[str, Tuple[bool, int]], ...]) -> Tuple[str, ...]:
    lengths = {n for _d, (_f, n) in digests}
    out = []
    for run in pieces(token):
        if len(run) not in lengths:
            continue
        exact, low = sha256(run), sha256(run.lower())
        out += [d for d, (fold, n) in digests if len(run) == n and (low if fold else exact) == d]
    return tuple(out)


def hits(text: str, digests: Optional[Dict[str, Tuple[bool, int]]] = None) -> List[Tuple[str, str]]:
    """(digest, token) for each token of ``text`` that holds one of ``digests``."""
    key = tuple(sorted((DIGESTS if digests is None else digests).items()))
    shortest = min(n for _d, (_f, n) in key)
    return [(d, token) for token in set(TOKEN_RE.findall(text)) if len(token) >= shortest
            for d in _token_hits(token, key)]


def names_a_home(text: str) -> bool:
    """``text`` holds ``/home/<name>...`` whose name starts with one of HOME_SHA256's folders."""
    return any(sha256(name[:i]) in HOME_SHA256 for name in HOME_RE.findall(text) for i in range(1, len(name) + 1))


def contains_private(text: str, digests: Optional[Dict[str, Tuple[bool, int]]] = None) -> bool:
    return bool(hits(text, digests))


def lines_with(text: str, digests: Optional[Dict[str, Tuple[bool, int]]] = None) -> List[int]:
    """The 1-based numbers of the lines of ``text`` that hold one of ``digests``."""
    return [i for i, line in enumerate(text.splitlines(), 1) if contains_private(line, digests)]
