"""The naming tokens setting: which parts new file names write (CORE contract §13 N5; SPEC §5.7).

Where the value comes from, first set wins:

1. ``--name-tokens`` (``mace_cli`` checks it and carries it to child processes as ``MACE_NAME_TOKENS``);
2. the profile key ``naming.tokens`` (``~/.config/mace/gui.json``, ``mace.gui.settings``);
3. ``[naming] tokens`` in ``site.toml`` (and the group files, ``mace.submission.site.load_tables``);
4. ``legacy``: each code's own names (CRYSTAL's 1.1.6 names).

Values: ``legacy``, ``full``, ``auto`` or a comma list of slots (``material,calc,method``). A bad flag
value is an error (``ValueError("N5: ...")``); a bad profile or ``site.toml`` value is said once on
stderr and the next setting is used, as a bad site key keeps its built-in value. In 1.1.7 no CRYSTAL
generator writes grammar names (N6), so the setting changes no output yet.
"""
import os
import sys
from typing import Mapping, Optional

from mace.core import naming

FLAG_ENV = "MACE_NAME_TOKENS"
ORIGINS = {"flag": "--name-tokens", "profile": "profile", "site": "site.toml", "default": "default"}
_WARNED = set()


def _warn(where: str, why: str) -> None:
    text = "naming tokens in %s: %s; using the next setting" % (where, why)
    if text not in _WARNED:
        _WARNED.add(text)
        print(text, file=sys.stderr)


def _profile_value():
    from mace.gui import settings
    return settings.load_profile()["settings"].get("naming.tokens"), "%s (naming.tokens)" % settings.path()


def _site_value(env):
    from mace.submission import site
    tables, _path, _text = site.load_tables(env)
    table = tables.get("naming")
    return (table.get("tokens") if isinstance(table, dict) else None), "site.toml ([naming] tokens)"


def policy(*, env: Optional[Mapping[str, str]] = None) -> naming.TokenPolicy:
    """The naming tokens policy in force: the flag carrier ``MACE_NAME_TOKENS`` of ``env`` (default
    ``os.environ``; empty is unset), else the profile, else ``site.toml`` read with ``env``, else
    ``legacy``. Only the sources above the one that wins are read."""
    env = os.environ if env is None else env
    flag = env.get(FLAG_ENV) or None
    if flag is not None:
        return naming.token_policy(None, None, flag)
    for kind, read in (("profile", _profile_value), ("site", lambda: _site_value(env))):
        value, where = read()
        if value is None:
            continue
        profile, site_value = (value, None) if kind == "profile" else (None, value)
        try:
            return naming.token_policy(profile, site_value, None)
        except (ValueError, TypeError) as exc:
            _warn(where, str(exc))
    return naming.token_policy(None, None, None)


def describe(p: naming.TokenPolicy) -> str:
    """One line for a policy, e.g. ``legacy (default)``, ``full (site.toml)``,
    ``material,calc (--name-tokens; material is always written (added))``."""
    value = ",".join(p.slots) if p.mode == "list" else p.mode
    return "%s (%s)" % (value, "; ".join((ORIGINS.get(p.origin, p.origin),) + tuple(p.notes)))
