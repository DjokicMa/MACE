"""Read as...: the setting a CIF's coordinates are in, named by the user (``cif_setting``).

One name on every route: the options key and plan key ``cif_setting``, the flag ``--cif-setting``, the MCP
argument ``cif_setting``, the GUI's Build > Transform Cell... > Read this file as... and Setup's row "Setting
the CIF's coordinates are in". The values are the names of the setting tool (:func:`mace.utils.setting
.setting_values`: ``standard``, a choice code such as ``cab`` or ``b2``, ``origin1``, ``origin2``,
``hexagonal``, ``rhombohedral``); the reader (:func:`mace.utils.cif_symbols.read_cif`) is given the Hall entry
the name means. A file that lists its symmetry operators is never re-read against them. spglib and ase are
imported inside the functions."""

from pathlib import Path

KEY = "cif_setting"
#: where a user says it, in the user's words (the refusals name these)
WHERE = "--cif-setting, the Setup row \"Setting the CIF's coordinates are in\" or cif_setting in an options file or plan"

LINE = "Read as {name} (cif_setting {value}): {n} atoms."
UNKNOWN = "cif_setting {value!r} is not a setting of No. {number}; valid: {valid}"
NOT_A_CIF = "cif_setting is for a CIF file; {name} is not one"
NO_GROUP = "cif_setting: {name} names no space group above 1, so there is no setting to choose"
#: a structure that does not come from a CIF the user gave (mace next, a later workflow step): one sentence on
#: every route, ``what`` = the run file or the step
FROM_A_RUN = ("cif_setting is read where a CIF file is read: {what} comes from a finished run, as the run left "
              "it; set it on the workflow's first step, or convert the CIF with " + WHERE)
BOTH_ORIGINS = ("cif_setting {value} and origin_setting {origin} name two different origins; "
                "set one of them")


class ReadAsRefused(ValueError):
    """A ``cif_setting`` that cannot be used for this file (the sentence says why)."""


def _value(value):
    return str(value).strip()


def given(options):
    """The ``cif_setting`` of an options dict, or None when it is not set."""
    value = (options or {}).get(KEY)
    if value is None or _value(value) in ("", "none", "None", "AUTO", "auto"):
        return None
    return _value(value)


def _block(path):
    from ase.io.cif import parse_cif
    blocks = [b for b in parse_cif(str(path)) if b.has_structure()]
    return blocks[-1] if blocks else None


def _lists_operators(block):
    from mace.utils import cif_symbols
    tags = cif_symbols._operator_tags(block)
    return bool(tags) and not cif_symbols._only_identity(block, tags)


def entry(path, value):
    """(space-group number, Hall number) that ``value`` names for the CIF ``path``; :class:`ReadAsRefused`
    when ``path`` is no CIF, names no group above 1, lists its operators, or ``value`` is no setting of
    its group (the sentence lists the valid ones)."""
    from mace.utils import setting
    path = Path(path)
    if path.suffix.lower() != ".cif":
        raise ReadAsRefused(NOT_A_CIF.format(name=path.name) if path.suffix.lower() != ".mcif"
                            else "%s: %s" % (path.name, setting.LISTS_OPERATORS))
    block = _block(path)
    number = setting.block_number(block) if block is not None else None
    if number is None or number == 1:
        raise ReadAsRefused(NO_GROUP.format(name=path.name))
    if _lists_operators(block):
        raise ReadAsRefused("%s: %s" % (path.name, setting.LISTS_OPERATORS))
    try:
        hall = setting.target_hall(number, _value(value))
    except ValueError:
        raise ReadAsRefused(UNKNOWN.format(value=_value(value), number=number,
                                           valid=", ".join(v for v, _l in setting.setting_values(number))))
    return number, hall


def name(number, hall):
    """The setting in words ("P b n m", "F d -3 m, origin choice 1")."""
    from mace.utils import setting
    return setting.setting_name(number, hall)


def origin_setting(number, hall):
    """``origin_setting``'s word for a two-origin entry (ALTERNATE = origin choice 1, STANDARD = 2), else None:
    the converter reads those through its origin logic (one path)."""
    from mace.utils import setting
    choice = [e[1] for e in setting.hall_settings(number) if e[0] == hall][0]
    return {"1": "ALTERNATE", "2": "STANDARD"}.get(choice)


def read_atoms(path, value):
    """ase Atoms of the CIF ``path`` read in the setting ``value`` names (the shared reader, given the Hall
    entry), and the line for the user. The reader's own refusal (two atoms too close: these coordinates are
    not in that setting) is raised as it is (a ValueError)."""
    import warnings
    from mace.utils import cif_symbols
    number, hall = entry(path, value)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        atoms = cif_symbols.read_cif(str(path), setting=str(hall))
    atoms.info["read_as"] = {"value": _value(value), "number": number, "hall": hall, "name": name(number, hall)}
    return atoms, LINE.format(name=name(number, hall), value=_value(value), n=len(atoms))


def fingerprint(atoms, digits=4):
    """The atoms as a comparable set: sorted (number, fractional position mod 1)."""
    import numpy as np
    frac = np.round(np.mod(atoms.get_scaled_positions(wrap=False), 1.0), digits) % 1.0
    return (tuple(np.round(atoms.cell.cellpar(), digits)),
            tuple(sorted((int(z), tuple(float(v) for v in f)) for z, f in zip(atoms.numbers, frac))))


def choices(path, now=None):
    """The rows of Read this file as... for the CIF ``path``: [{value, label, fits, reason, now}], the
    settings whose reading gives no two atoms closer than 0.5 A first; ``now`` marks the row whose atoms
    equal ``now`` (the reading the document holds). [] when the file has no setting to choose (the reason
    is :func:`refusal`'s)."""
    from mace.utils import setting
    try:
        number, _hall = entry(path, "standard")
    except ReadAsRefused:
        return []
    held = fingerprint(now) if now is not None else None
    rows = []
    for value, label, _hall in setting.setting_choices(number):
        try:
            atoms, _line = read_atoms(path, value)
            rows.append({"value": value, "label": label, "fits": True, "reason": None,
                         "now": held is not None and fingerprint(atoms) == held})
        except ValueError as exc:
            rows.append({"value": value, "label": label, "fits": False, "reason": str(exc), "now": False})
    return [r for r in rows if r["fits"]] + [r for r in rows if not r["fits"]]


def refusal(path):
    """Why Read as... cannot be used for ``path``, or None when it can."""
    try:
        entry(path, "standard")
    except ReadAsRefused as exc:
        return str(exc)
    return None
