"""Adapters for the FIX-R3 listed-change pins (tests/data/listed_changes/{B1-temperature,C12-npt-times,
C8-quickstart,M1-3c-dispersion}.json).

Each pin case calls ``adapter(text, *args, **kwargs)`` (tests/test_listed_changes.py):

    temperature_default
                    text = a site: "mace calc md", "mace calc freq", "mace tau estimate", "mace tau fit",
                    "dpt.<function>", "tau step", "gui tau estimate", "calc panel md", "tau dialog estimate",
                    "tau dialog fit", "dos analysis"; returns the temperature (K) the site uses when none
                    is given
    relaxtim        text = the dimensionality; args = m*, E1, C: the RELAXTIM block dpt.estimate writes at
                    its default temperature
    npt_times       text = a route: "calcspec" (the defaults), "cli <flags>" (mace calc md's parser),
                    "gui <json body>" (the GUI calc route), "mcp" (the flags calc_run passes on),
                    "provenance <task>" (the settings a mace calc run records); returns taut and taup
    quick_start     text = the input type ("cif" or "d12"): the method keys of the CIF conversion the
                    quick-start plan writes (None for a deck start, which keeps the user's decks)
    family          text = a dispersion name: mace.core.methods.dispersion_family
    closest_dispersion
                    text = the parent's dispersion; args = the child's supported names: the dispersion
                    the ladder's ME4 step keeps and its substitution (step, reason), child "QE"
    crystal_dispersion
                    CRYSTAL's capability record: its dispersion names, and whether CRYSTAL offers each
                    method of args with that method's own dispersion (kwargs dispersion: another one)
"""
import inspect
import json
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
JS = REPO_ROOT / "mace" / "gui" / "static" / "js" / "lazy"
_FIELDS = {"calc panel md": ("calc_panel.js", "temperature"), "tau dialog estimate": ("tau_dialog.js", "temperature"),
           "tau dialog fit": ("tau_dialog.js", "f_temperature")}


def _js_value(name, key):
    text = (JS / name).read_text(encoding="utf-8")
    m = re.search(r'<input[^>]*data-k="%s"[^>]*>' % re.escape(key), text)
    return float(re.search(r'value="([^"]+)"', m.group(0)).group(1))


def temperature_default(text):
    if text.startswith("mace calc "):
        from mace.calculators import cli
        return cli._parser().parse_args([text.split()[-1], "x.cif", "-b", "uff"]).temperature
    if text == "mace tau estimate":
        from mace.transport import cli
        return cli._parser().parse_args(["estimate"]).temperature
    if text == "mace tau fit":
        from mace.transport import cli
        return cli._parser().parse_args(["fit", "x.out", "--carrier", "electron"]).temperature
    if text.startswith("dpt."):
        from mace.transport import dpt
        return inspect.signature(getattr(dpt, text[4:])).parameters["temperature_k"].default
    if text == "tau step":
        from mace.workflow import tau_step
        return tau_step.check_options({})["temperature"]
    if text == "gui tau estimate":
        from mace.gui import mechanics_routes
        return mechanics_routes.estimate({"m_star": 0.3, "e1": 5.0, "c": 100.0})["result"]["temperature_k"]
    if text in _FIELDS:
        return _js_value(*_FIELDS[text])
    if text == "dos analysis":
        from mace.properties.defs import dos_analysis
        return dos_analysis.TEMPERATURE_K
    raise ValueError("unknown site %r" % text)


def relaxtim(text, m_star, e1, c):
    from mace.transport import dpt
    return dpt.estimate(int(text), m_star, e1, c)["relaxtim"]


def npt_times(text):
    route, _, rest = text.partition(" ")
    if route == "calcspec":
        from mace.calculators.base import CalcSpec
        s = CalcSpec(backend="uff", task="md")
    elif route == "cli":
        from mace.calculators import cli
        s = cli._parser().parse_args(["md", "x.cif", "-b", "uff", *rest.split()])
    elif route == "gui":
        from mace.gui import calc_routes
        s = calc_routes._spec(json.loads(rest))[0]
    elif route == "mcp":
        from mace.mcp_server.tools import wrappers
        return {k: "--" + k in wrappers._CALC_VALUE_OPTIONS for k in ("taut", "taup")}
    elif route == "provenance":
        from mace.calculators.base import CalcSpec
        settings = {k: v for k, v in CalcSpec(backend="uff", task=rest).as_dict().items()
                    if k not in ("backend", "method", "task")}
        return {k: settings.get(k) for k in ("taut", "taup")}
    else:
        raise ValueError("unknown route %r" % text)
    return {"taut": s.taut, "taup": s.taup}


def quick_start(text):
    from mace.run_mace import create_quick_workflow_plan
    with tempfile.TemporaryDirectory() as tmp:
        start = Path(tmp) / ("A." + text)
        start.write_text("data_A\n" if text == "cif" else "A\n")
        plan = create_quick_workflow_plan(Path(tmp), [start], text, ["OPT", "SP"],
                                          SimpleNamespace(max_jobs=None, work_dir=tmp))
    cfg = plan["cif_conversion_config"]
    return None if cfg is None else {k: cfg[k] for k in ("method", "dft_functional", "use_dispersion")}


def family(text):
    from mace.core.methods import dispersion_family
    return dispersion_family(text)


def closest_dispersion(text, *supported):
    from mace.core.methods import _dispersion
    kept, sub = _dispersion(text, frozenset(supported), "QE")
    if sub is None:
        return {"dispersion": kept, "step": None, "reason": None}
    return {"dispersion": kept, "step": sub.step, "reason": sub.reason}


def crystal_dispersion(text, *methods, dispersion=None):
    from mace import codes
    from mace.codes.base import OfferContext, Refusal, offer
    from mace.core.intent import Intent
    from mace.methods import descriptor
    out = {"dispersion": sorted(codes.get("crystal").capabilities.dispersion)}
    for n in methods:
        ctx = OfferContext(dispersion=dispersion) if dispersion else None
        got = offer("crystal", "SP", None, Intent(method=descriptor(n)), ctx=ctx)
        out[n] = not isinstance(got, Refusal)
    return out
