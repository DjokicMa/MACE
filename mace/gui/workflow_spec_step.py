"""A workflow step opened from a spec (Open Workflow Spec…, a clone): its settings as the builder's form holds them.

``of_entry`` reads a spec's step entry into the draft's fields (``answers``, ``soc``, ``module``, ``tau``,
``relaxation_time``), so the form shows what the spec writes. The step's ``kept`` holds the spec's entry itself and
``seed``, those fields as they were read:

* while the fields are still the seed's, ``workflow_build.spec_files`` writes the entry back unchanged (``untouched``);
* once one is changed, only the spec keys that field sets are replaced; every other key stays the spec's (``merged``).

A menu cannot name every value a spec can hold (TOLINTEG 9 9 9 9 20 is none of the levels). Such a menu shows the entry
``SPEC_VALUE``, labeled with the value (``values_shown``); it is never sent to the CLI: ``left`` gives its spec keys, and
``applied`` puts them into the settings the CLI saved, for the projected deck."""
from __future__ import annotations

import copy
import json
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

SPEC_VALUE = "From the spec"
SEEDED = ("answers", "soc", "module", "tau", "relaxation_time")
KMESH = "k_points_for_all_files"
SOC = ("soc", "soc_ecp", "soc_basis", "smear")
SOC_GUESS = "soc_guess"
SOC_KEPT = (SOC_GUESS, "soc_fmixing")      # no choice in the builder (a restart; the SOC deck's own mixing): kept while SOC is on
_SCF = "scf_modifications"
_FREQ = ("frequency_settings",)
_OPT = ("optimization_settings",)
#: a later SCF step's spec keys (a path into the overrides) and the form's fields that set each
KEYS: Tuple[Tuple[Tuple[str, ...], Tuple[str, ...]], ...] = (
    (("method_modifications",), ("method", "functional", "dispersion")),
    (("dispersion_form",), ("dispersion_form",)),
    (("gcp",), ("gcp",)),
    (("basis_modifications",), ("basis_set",)),
    (("tolerance_modifications",), ("tolerance",)),
    ((_SCF, "TOLDEE"), ("tolerance",)),
    (("grid_modifications",), ("dft_grid",)),
    (("kpoint_modifications",), (KMESH,)),
    ((_SCF, "MAXCYCLE"), ("maxcycle",)),
    ((_SCF, "FMIXING"), ("fmixing",)),
    ((_SCF, "METHOD"), ("scf_method",)),
    ((_SCF, "LEVSHIFT"), ("levshift", "levshift_values")),
    ((_SCF, "SMEAR"), ("smearing", "smear_width")),
    ((_SCF, "SPIN"), ("spin",)),
    ((_SCF, "SPINLOCK"), ("spinlock",)),
    ((_SCF, "PPAN"), ("ppan",)),
    ((_SCF, "SCFDIR"), ("scf_direct",)),
    ((_SCF, "HISTDIIS"), ("histdiis", "histdiis_size")),
    ((_SCF, "BIPOSIZE"), ("memory_sizes", "biposize")),
    ((_SCF, "EXCHSIZE"), ("memory_sizes", "exchsize")),
    (("optimization_type",), ("opt_type",)),
    (_OPT, ("opt_type", "opt_convergence")),
    (_FREQ, ("freq_template", "numderiv", "ir", "phonon_supercell")),
)


def _d12():
    from mace.codes.crystal.d12 import d12_constants
    return d12_constants


def _known(name: str) -> str:
    """The functional as the menu spells it (a spec may write it in any case)."""
    names = [f for c in _d12().FUNCTIONAL_CATEGORIES.values() for f in c["functionals"]]
    return next((f for f in names if f.upper() == name.upper()), name)


def _get(d: Any, path: Tuple[str, ...]) -> Tuple[bool, Any]:
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return False, None
        d = d[p]
    return True, d


def _put(d: Dict[str, Any], path: Tuple[str, ...], value: Any) -> None:
    for p in path[:-1]:
        d = d.setdefault(p, {})
    d[path[-1]] = copy.deepcopy(value)


def _pop(d: Dict[str, Any], path: Tuple[str, ...]) -> None:
    if len(path) > 1:
        inner = d.get(path[0])
        if isinstance(inner, dict):
            _pop(inner, path[1:])
            if not inner:
                d.pop(path[0])
        return
    d.pop(path[0], None)


# ------------------------------------------------------------------ the spec's entry -> the form
def _scf_answers(mods: Mapping[str, Any]) -> Dict[str, Any]:
    a: Dict[str, Any] = {}
    yes = lambda on: "Yes" if on else "No"                                                     # noqa: E731
    for key, field in (("MAXCYCLE", "maxcycle"), ("FMIXING", "fmixing"), ("SPINLOCK", "spinlock")):
        if mods.get(key) is not None:
            a[field] = str(mods[key])
    for key, field in (("SPIN", "spin"), ("PPAN", "ppan"), ("SCFDIR", "scf_direct")):
        if key in mods:
            a[field] = yes(mods[key])
    if "METHOD" in mods:
        a["scf_method"] = {"DIIS": "DIIS", "BROYDEN": "Broyden"}.get(str(mods["METHOD"]).strip().upper(), SPEC_VALUE)
    if "LEVSHIFT" in mods:
        lv = mods["LEVSHIFT"]
        a["levshift"] = yes(lv)
        if lv:
            a["levshift_values"] = " ".join(str(x) for x in lv)
    if "SMEAR" in mods:
        a["smearing"] = yes(mods["SMEAR"])
        if mods["SMEAR"]:
            a["smear_width"] = str(mods["SMEAR"])
    if "HISTDIIS" in mods:
        a["histdiis"] = yes(mods["HISTDIIS"])
        if mods["HISTDIIS"]:
            a["histdiis_size"] = str(mods["HISTDIIS"])
    if "BIPOSIZE" in mods or "EXCHSIZE" in mods:
        a["memory_sizes"] = "Yes"
        for key in ("BIPOSIZE", "EXCHSIZE"):
            if key in mods:
                a[key.lower()] = str(mods[key])
    return a


def _level_of(settings: Mapping[str, Any]) -> str:
    """The convergence level an optimization_settings names and holds the values of, else SPEC_VALUE."""
    C = _d12()
    s = {str(k).lower(): v for k, v in settings.items() if str(k).lower() != "type"}
    for level, p in C.OPT_CONVERGENCE_PRESETS.items():
        if str(s.get("convergence", "")).lower() == p["name"].lower():
            want = {**C.opt_convergence(level), "convergence": s["convergence"]}
            return p["name"] if s == want else SPEC_VALUE       # the name alone writes none of its values
    return SPEC_VALUE


def _method_answers(mm: Mapping[str, Any]) -> Dict[str, Any]:
    from . import setup as gui_setup
    raw = str(mm.get("new_functional") or "").strip()
    a: Dict[str, Any] = {}
    if raw:
        name = _known(re.sub(r"-D3$", "", raw, flags=re.I))
        if name in gui_setup.hf_methods():
            return {"method": gui_setup.HF_METHOD_LABEL, "functional": name}
        a["functional"] = name
        # the engine reads use_dispersion with a new functional only, and a name's own -D3 stays whatever it says
        if raw.upper().endswith("-D3"):
            a["dispersion"] = "Yes"
        elif mm.get("use_dispersion") is not None:
            a["dispersion"] = "Yes" if mm["use_dispersion"] else "No"
    return a


def later_answers(ov: Mapping[str, Any], calc: str) -> Dict[str, Any]:
    """A later SCF step's overrides as its form's answers."""
    from . import setup as gui_setup
    C = _d12()
    a: Dict[str, Any] = {}
    get = lambda k: ov[k] if isinstance(ov.get(k), dict) else {}                               # noqa: E731
    a.update(_method_answers(get("method_modifications")))
    if ov.get("dispersion_form") is not None:
        a["dispersion_form"] = C.DISPERSION_FORMS.get(str(ov["dispersion_form"]), (SPEC_VALUE,))[0]
    if ov.get("gcp") is not None:
        a["gcp"] = C.GCP_OPTIONS.get(str(ov["gcp"]), SPEC_VALUE)
    bm = get("basis_modifications")
    if bm.get("new_basis"):
        if bm.get("basis_set_type") == "EXTERNAL":
            from mace.codes.crystal.d12 import basis_library as BL
            label = BL.family_label(str(bm["new_basis"]))
            a["basis_set"] = label if label in gui_setup.external_basis_labels() else SPEC_VALUE
        else:
            a["basis_set"] = str(bm["new_basis"])
    scf = get(_SCF)
    tol = (get("tolerance_modifications").get("custom_tolerances")) or {}
    if tol or "TOLDEE" in scf:
        a["tolerance"] = (None if "TOLDEE" in scf else gui_setup.preset_named(tol, calc)) or SPEC_VALUE
        if a["tolerance"] == "Loose" and calc == "FREQ":
            a["tolerance"] = SPEC_VALUE                    # a frequency deck's menu has no Loose
    if get("grid_modifications").get("new_grid"):
        a["dft_grid"] = str(ov["grid_modifications"]["new_grid"])
    if get("kpoint_modifications").get("new_k_points"):
        mesh = ov["kpoint_modifications"]["new_k_points"]
        a[KMESH] = C.k_mesh_text(mesh) or str(mesh)            # a list or one number, as the CLI reads it
    a.update(_scf_answers(scf))
    opt = get("optimization_settings")
    kind = opt.get("type") or ov.get("optimization_type")          # the deck takes the one inside the settings
    if kind:
        a["opt_type"] = str(kind).upper() if str(kind).upper() in C.OPT_TYPES.values() else SPEC_VALUE
    if set(opt) - {"type"}:
        a["opt_convergence"] = _level_of(opt)
    fs = get("frequency_settings")
    if fs:
        a["freq_template"] = SPEC_VALUE
        if "numderiv" in fs:
            a["numderiv"] = SPEC_VALUE
        if isinstance(fs.get("intensities"), bool):
            a["ir"] = "Yes" if fs["intensities"] else "No"
    return a


def of_entry(entry: Mapping[str, Any], calc: str, kind: str, first_cif: bool) -> Dict[str, Any]:
    """The draft fields (``SEEDED``) of a CRYSTAL step's spec entry; ``kind``: the step's form (d12, d3, tau, module).
    A CIF start's first step and a step with a settings file keep their spec settings as the form's starting values
    (``workflow_build.step_form``), so only the fields outside them are read here."""
    ov = entry.get("overrides") if isinstance(entry.get("overrides"), dict) else {}
    out: Dict[str, Any] = {}
    if kind == "d12" and ov.get("soc") is True:
        out["soc"] = {k: copy.deepcopy(ov[k]) for k in SOC if ov.get(k) not in (None, "")}
    if kind == "d12" and not first_cif and not entry.get("settings_file"):
        a = later_answers(ov, calc)
        if a:
            out["answers"] = a
    elif kind == "module" and isinstance(ov.get("elastic_settings"), dict):
        m = {str(k).lower(): copy.deepcopy(v) for k, v in ov["elastic_settings"].items()}      # as normalize reads them
        if not m.get("print"):
            m["print"] = False                             # the form's PRINT is on unless it says no
        out["module"] = m
    elif kind == "tau" and ov:
        out["tau"] = copy.deepcopy(dict(ov))
    if ov.get("relaxation_time") is not None:
        out["relaxation_time"] = ov["relaxation_time"]
    return out


# ------------------------------------------------------------------ is it still the spec's?
def _plain_module(m: Any) -> Dict[str, Any]:
    return {k: v for k, v in (m or {}).items() if not (k == "print" and not v)}


def _no_print(m: Mapping[str, Any], calc: str) -> bool:
    return str(m.get("mode") or calc).upper() in ("PIEZOCP", "QHA", "CPHF")


def _fields_of(s: Mapping[str, Any], calc: str) -> Dict[str, Any]:
    """The step's settings, comparable: empty ones left out."""
    soc = s.get("soc") if isinstance(s.get("soc"), dict) and s["soc"].get("soc") is True else {}
    mod = _plain_module(s.get("module"))
    if _no_print(mod, calc):
        mod.pop("print", None)
    rt = s.get("relaxation_time")
    return {"answers": {k: str(v) for k, v in (s.get("answers") or {}).items()
                        if v not in (None, "") and not str(k).startswith("magnetic.")},
            "soc": {k: v for k, v in soc.items() if v not in (None, "")}, "module": mod,
            "tau": dict(s.get("tau") or {}), "relaxation_time": None if rt in (None, "", "default") else rt,
            "patches": dict(s.get("patches") or {}),
            # the file a changed properties form made: the page sends it without the form's answers
            "settings_text": s.get("settings_text") or None}


def seed_of(s: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    kept = s.get("kept")
    seed = kept.get("seed") if isinstance(kept, dict) else None
    return seed if isinstance(seed, dict) else None


def changed_fields(s: Mapping[str, Any], calc: str) -> List[str]:
    """Which of the step's settings are no longer the spec's (``answers``, ``soc``, ...)."""
    seed = seed_of(s)
    if seed is None:
        return []
    now, was = _fields_of(s, calc), _fields_of(seed, calc)
    if calc in ("ELASTIC", "EOS", "QHA", "CPHF") and not (seed.get("module") or {}):
        # the page always posts a module step's PRINT; without a spec block it is the form's own default
        if set(now["module"]) <= {"print"}:
            now["module"] = {}
    return [k for k in now if now[k] != was[k]]


def untouched(s: Mapping[str, Any], calc: str) -> bool:
    """Whether the spec's entry of this step is written back as it is."""
    return isinstance(s.get("kept"), dict) and bool(s["kept"]) and not changed_fields(s, calc)


# ------------------------------------------------------------------ the values no menu names
def spec_overrides(s: Mapping[str, Any]) -> Dict[str, Any]:
    entry = (s.get("kept") or {}).get("entry") if isinstance(s.get("kept"), dict) else None
    ov = entry.get("overrides") if isinstance(entry, dict) else None
    return ov if isinstance(ov, dict) else {}


def cli_answers(answers: Mapping[str, Any], s: Mapping[str, Any] = {}) -> Dict[str, Any]:
    """The answers the CLI is asked with: a value only the spec names is not one of its choices, and with the spec's
    frequency settings its IR row is part of those (asked alone, it would add the IR template's own keys)."""
    out = {k: v for k, v in (answers or {}).items() if v != SPEC_VALUE}
    if (answers or {}).get("freq_template") == SPEC_VALUE and out.get("ir") == ((seed_of(s) or {}).get("answers")
                                                                              or {}).get("ir"):
        out.pop("ir", None)
    return out


def _freq_left(fs: Mapping[str, Any], answers: Mapping[str, Any]) -> Dict[str, Any]:
    """The spec's frequency settings without the keys whose own row was changed."""
    out = copy.deepcopy(dict(fs))
    if "numderiv" in out and answers.get("numderiv") != SPEC_VALUE:
        out.pop("numderiv")
    if isinstance(fs.get("intensities"), bool) and answers.get("ir") != ("Yes" if fs["intensities"] else "No"):
        out.pop("intensities")
    if answers.get("phonon_supercell") not in (None, ""):
        out.pop("scelphono", None)
    return out


def left(ov: Mapping[str, Any], answers: Mapping[str, Any], soc_on: bool = False) -> Dict[str, Any]:
    """The spec keys whose menu still shows SPEC_VALUE, and with SOC on its SOC keys no row sets."""
    out: Dict[str, Any] = {k: ov[k] for k in SOC_KEPT if soc_on and ov.get(k) is not None}
    for path, fields in KEYS:
        has, value = _get(ov, path)
        if not has or not any(answers.get(f) == SPEC_VALUE for f in fields):
            continue
        if path == _FREQ:
            if answers.get("freq_template") != SPEC_VALUE:
                if answers.get("numderiv") == SPEC_VALUE and "numderiv" in value:
                    out["frequency_settings"] = {"numderiv": value["numderiv"]}
                continue
            value = _freq_left(value, answers)
        elif path == _OPT:
            if answers.get("opt_convergence") != SPEC_VALUE:
                continue
            value = {k: v for k, v in value.items() if k != "type"}
        _put(out, path, value)
    for key in ("BIPOSIZE", "EXCHSIZE"):
        # one buffer size set alone: the CLI's question asks both, the spec writes the one
        if answers.get("memory_sizes") == "Yes" and answers.get(key.lower()) in (None, "") \
                and ({"BIPOSIZE", "EXCHSIZE"} & set(ov.get(_SCF) or {})):
            _put(out, (_SCF, key), None)
    return out


def applied(data: Dict[str, Any], keys: Mapping[str, Any]) -> Dict[str, Any]:
    """The CLI's saved settings ``data`` with the spec keys ``left`` put in, as opt2d12 reads them."""
    data = copy.deepcopy(data)
    tol = dict((keys.get("tolerance_modifications") or {}).get("custom_tolerances") or {})
    scf = keys.get(_SCF) or {}
    if "TOLDEE" in scf:
        tol["TOLDEE"] = scf["TOLDEE"]
    if tol:
        data["tolerances"] = {**(data.get("tolerances") or {}), **tol}
    if "METHOD" in scf:
        data["scf_settings"] = {**(data.get("scf_settings") or {}), "method": scf["METHOD"]}
        data["scf_method"] = scf["METHOD"]
    for key in ("BIPOSIZE", "EXCHSIZE"):
        if key in scf and scf[key] is None:
            data["scf_settings"] = {k: v for k, v in (data.get("scf_settings") or {}).items() if k != key.lower()}
    bm = keys.get("basis_modifications") or {}
    if bm.get("new_basis"):
        data["basis_set_type"] = bm.get("basis_set_type", "INTERNAL")
        data["basis_set"] = bm["new_basis"]
        if data["basis_set_type"] == "EXTERNAL":
            data["basis_set_path"] = bm["new_basis"]
    for k in ("dispersion_form", "gcp", "optimization_type") + SOC_KEPT:
        if keys.get(k) is not None:
            data[k] = keys[k]
    if keys.get("optimization_settings"):
        data["optimization_settings"] = {**(data.get("optimization_settings") or {}), **keys["optimization_settings"]}
    if keys.get("frequency_settings"):
        data["freq_settings"] = {**(data.get("freq_settings") or {}), **keys["frequency_settings"]}
    return data


def _words(settings: Mapping[str, Any]) -> str:
    return ", ".join(f"{k} {json.dumps(v) if isinstance(v, (dict, list, bool)) else v}" for k, v in settings.items())


def values_shown(ov: Mapping[str, Any], seed: Mapping[str, Any]) -> Dict[str, str]:
    """{field: the value in words} of the menus that show SPEC_VALUE for this spec."""
    from . import setup as gui_setup
    a, out = seed.get("answers") or {}, {}
    for f in (k for k, v in a.items() if v == SPEC_VALUE):
        if f == "tolerance":
            tol = dict((ov.get("tolerance_modifications") or {}).get("custom_tolerances") or {})
            if "TOLDEE" in (ov.get(_SCF) or {}):
                tol["TOLDEE"] = ov[_SCF]["TOLDEE"]
            out[f] = ", ".join(f"{k}: {tol[k]}" for k in ("TOLINTEG", "TOLDEE") if k in tol)
        elif f == "basis_set":
            out[f] = str(ov["basis_modifications"]["new_basis"])
        elif f == "scf_method":
            out[f] = str(ov[_SCF]["METHOD"])
        elif f == "opt_type":
            out[f] = str((ov.get("optimization_settings") or {}).get("type") or ov.get("optimization_type"))
        elif f == "opt_convergence":
            out[f] = _words({k: v for k, v in ov["optimization_settings"].items() if k != "type"})
        elif f == "freq_template":
            fs = {k: v for k, v in ov["frequency_settings"].items() if k not in ("numderiv", "intensities")}
            out[f] = _words(fs) or "the settings below"
        elif f == "numderiv":
            n = ov["frequency_settings"]["numderiv"]
            out[f] = gui_setup.NUMDERIV_SHOWN.get(str(n), str(n)) if n is not None else gui_setup.NUMDERIV_SHOWN["0"]
        else:
            out[f] = str(ov.get(f))
    return out


#: a CIF start's first step: the conversion settings each of these menus sets (all of them, when it is changed)
FIRST_KEYS = {"tolerance": (("tolerances",),), "scf_method": (("scf_method",), ("scf_settings", "method")),
              "opt_type": (("optimization_type",), ("optimization_settings", "type")),
              "opt_convergence": tuple(("optimization_settings", k) for k in ("convergence", "toldeg", "toldex", "toldee", "maxcycle"))}


def first_values(cfg: Mapping[str, Any], shown: Mapping[str, Any], calc: str) -> Dict[str, str]:
    """{field: the value in words} of the conversion settings ``cfg`` that the first step's menus (``shown``) do not
    show: the deck has a value no menu entry names."""
    from . import setup as gui_setup
    C, out = _d12(), {}
    tol = cfg.get("tolerances") if isinstance(cfg.get("tolerances"), dict) else {}
    if tol and shown.get("tolerance") and gui_setup.preset_named(tol, calc) != shown["tolerance"]:
        out["tolerance"] = ", ".join(f"{k}: {tol[k]}" for k in ("TOLINTEG", "TOLDEE") if k in tol)
    method = (cfg.get("scf_settings") or {}).get("method") or cfg.get("scf_method")
    if cfg.get("scf_method") and str(cfg["scf_method"]).upper() not in ("DIIS", "BROYDEN"):
        method = cfg["scf_method"]
    if method and shown.get("scf_method") and str(method).upper() != str(shown["scf_method"]).upper():
        out["scf_method"] = str(method)
    opt = cfg.get("optimization_settings") if isinstance(cfg.get("optimization_settings"), dict) else {}
    if opt.get("type") and shown.get("opt_type") and str(opt["type"]).upper() != str(shown["opt_type"]).upper():
        out["opt_type"] = str(opt["type"])
    nums = {k: opt[k] for k in ("toldeg", "toldex", "toldee", "maxcycle") if k in opt}
    level = next((n for n, p in C.OPT_CONVERGENCE_PRESETS.items() if p["name"] == shown.get("opt_convergence")), None)
    if level is not None:
        want = C.opt_convergence(level)
        has = {**C.opt_convergence("1"), **nums}                  # what is not named is Standard's in the deck
        if has != want:
            out["opt_convergence"] = _words(has)
    return out


# ------------------------------------------------------------------ one setting changed: the others stay the spec's
def merged(ov: Mapping[str, Any], seed: Mapping[str, Any], s: Mapping[str, Any],
           form: Mapping[str, Any]) -> Dict[str, Any]:
    """A later SCF step's overrides: ``form``, what the step's fields write now, with every key whose fields are still
    the spec's taken from the spec ``ov`` word for word."""
    was = {k: str(v) for k, v in (seed.get("answers") or {}).items()}
    now = {k: str(v) for k, v in (s.get("answers") or {}).items() if v not in (None, "")}
    moved = {f for f in set(was) | set(now) if was.get(f) != now.get(f)}
    out = copy.deepcopy(dict(form))
    for path, fields in KEYS:
        has, value = _get(ov, path)
        if not has:
            if not moved & set(fields):
                _pop(out, path)                            # nothing the spec or a change here sets
            continue
        if not moved & set(fields):
            _put(out, path, value)
        elif path == _FREQ and now.get("freq_template") == SPEC_VALUE:
            rest = _freq_left(value, now)
            mine = (form.get("frequency_settings") or {})
            for key, f in (("numderiv", "numderiv"), ("intensities", "ir"), ("ir_method", "ir"), ("scelphono", "phonon_supercell")):
                if f in now and f in moved and key in mine:
                    rest[key] = mine[key]
            _put(out, path, rest)
        elif path == _OPT and "opt_convergence" not in moved:
            rest = {k: v for k, v in value.items() if k != "type"}
            kind = form.get("optimization_type")
            if kind and "type" in value:
                rest["type"] = kind
            _put(out, path, rest)
        elif all(now.get(f) in (None, SPEC_VALUE) for f in fields):
            _pop(out, path)                                # back to the parent's
    known = {p[0] for p, _ in KEYS} | set(SOC) | set(SOC_KEPT)
    for k, v in ov.items():
        if k not in known:
            out[k] = copy.deepcopy(v)
    soc_on = isinstance(s.get("soc"), dict) and s["soc"].get("soc") is True
    out.update({k: ov[k] for k in SOC_KEPT if soc_on and ov.get(k) is not None})
    return out


def first_overrides(ov: Mapping[str, Any], s: Mapping[str, Any], form: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """A CIF start's first step: the spec's conversion overrides with the form's changes over them; its SOC keys are
    the switch's (off: none)."""
    from mace.workflow.spec import _merge
    out = copy.deepcopy(dict(ov))
    seed = seed_of(s) or {}
    if (seed.get("soc") or {}) != (s.get("soc") or {}):
        for k in SOC + (SOC_KEPT if not (s.get("soc") or {}).get("soc") else ()):
            out.pop(k, None)
    _merge(out, copy.deepcopy(dict(form or {})))
    return out


def difference(new: Mapping[str, Any], old: Mapping[str, Any], own: Tuple[str, ...] = ()) -> Dict[str, Any]:
    """The keys of ``new`` whose value is another in ``old`` (inside an object, only its own differing keys), and the
    dotted keys ``own`` whatever ``old`` has."""
    out: Dict[str, Any] = {}
    for k, v in new.items():
        if k in old and old[k] == v:
            continue
        both = isinstance(v, dict) and isinstance(old.get(k), dict)
        out[k] = difference(v, old[k]) if both else copy.deepcopy(v)
    for key in own:
        has, v = _get(new, tuple(key.split(".")))
        if has:
            _put(out, tuple(key.split(".")), v)
    return out


def _conf(data: Dict[str, Any]) -> Dict[str, Any]:
    return data["configuration"] if isinstance(data.get("configuration"), dict) else data


def merged_file(text: str, was: Optional[str], now: Optional[str], own: Tuple[str, ...] = ()) -> str:
    """An opt2d3 settings file with the changes of the form's answers: what differs between the CLI's own settings for
    them (``now``) and for the file's values of the same fields (``was``)."""
    from mace.workflow.spec import _merge
    data = json.loads(text)
    new, old, mine = _conf(json.loads(now or "{}")), _conf(json.loads(was or "{}")), _conf(data)
    for k in set(old) - set(new):
        mine.pop(k, None)
    _merge(mine, difference(new, old, own))
    return json.dumps(data, indent=2) + "\n"


# ------------------------------------------------------------------ the form's words
def labels(entry: Mapping[str, Any], seed: Mapping[str, Any]) -> List[str]:
    """What the spec sets on this step, named as the form names it."""
    from . import setup as gui_setup
    names = {KMESH: "k-point mesh"}
    out = [names.get(f) or (gui_setup.FIELD[f].label if f in gui_setup.FIELD else f) for f in seed.get("answers") or {}]
    if seed.get("soc"):
        out.append("Spin-orbit coupling")
    if seed.get("module"):
        out.append("the module's settings")
    if seed.get("tau"):
        out.append("the TAU options")
    if seed.get("relaxation_time") is not None:
        out.append("Relaxation time")
    if entry.get("overrides") and (not out or set(seed) == {"soc"}):
        of = {k: f.label for f in reversed(gui_setup.FIELDS) for k in f.keys if "." not in k}
        of.update({"tolerances": gui_setup.FIELD["tolerance"].label, "scf_settings": "SCF settings",
                   "optimization_settings": gui_setup.FIELD["opt_convergence"].label,
                   **{k: "k-point mesh" for k in ("k_points", KMESH, "shrink")},
                   **{k: gui_setup.FIELD["basis_set"].label for k in ("basis_set_type", "basis_set_path")}})
        out += [of.get(k) or str(k) for k in entry["overrides"] if k not in SOC and k not in SOC_KEPT]
    if entry.get("settings_file"):
        out.append(f"the settings file {entry['settings_file']}")
    return list(dict.fromkeys(out))


def not_in_form(entry: Mapping[str, Any]) -> Dict[str, Any]:
    """The spec's keys of a later SCF step no field of the form shows (written back with the step)."""
    ov = entry.get("overrides") if isinstance(entry.get("overrides"), dict) else {}
    shown = {p[0] for p, _ in KEYS} | set(SOC)
    return {k: v for k, v in ov.items() if k not in shown}
