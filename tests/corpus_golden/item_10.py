"""Golden item 10: the Setup schema and Setup's tables, as JSON text in the
order the GUI receives them (key order kept: no key may be added, removed or
reordered, contracts/CODES.md §12).

    schema@json             setup.schema(), cli_hash replaced by @CLI_HASH@
                            (clirun.cli_hash hashes the CLI sources' sizes
                            and mtimes: it differs per checkout)
    calc_groups@json        setup.calc_groups()
    setup_calc_groups@json  mace.workflow.common.constants.SETUP_CALC_GROUPS
    site_known@json         mace.submission.site.KNOWN (sets as sorted lists)
    setup_tables@json       GATES, DEFAULT_RULES, KNOWN_QUESTIONS,
                            known_questions(mode), FIELDS, PATCH_FIELDS, the
                            SOC, charge and static k-path tables, the method
                            labels, clirun.CLI_SOURCES (it changes at P3M-B)

Every artifact is a string, json.dumps(obj, indent=1, ensure_ascii=False)
plus a newline, never sorted (the harness keeps strings as given).
"""
from corpus_golden.run import Case

ITEM = 10
TITLE = "Setup schema, calculation groups, site keys and Setup's tables"
MASKS = ()
ENV = {"MACE_FOLDER_SETTINGS": "none", "PYTHONWARNINGS": "ignore"}
TIMEOUT = 300
CORPUS = False

CLI_HASH_TOKEN = "@CLI_HASH@"
NAMES = ("schema", "calc_groups", "setup_calc_groups", "site_known", "setup_tables")


def cases(ctx):
    return [Case(f"{n}@json", "repo", {"name": n}) for n in NAMES]


def _text(obj):
    import json
    return json.dumps(obj, indent=1, ensure_ascii=False) + "\n"


def schema_masked():
    """setup.schema() with its cli_hash value replaced (the key must be there, exactly once)."""
    import json
    from mace.gui import setup as G
    s = G.schema()
    if "cli_hash" not in s:
        raise KeyError("setup.schema() has no cli_hash")
    s["cli_hash"] = CLI_HASH_TOKEN
    text = _text(s)
    if text.count('"cli_hash"') != 1 or not s:
        raise ValueError("schema: cli_hash is not there exactly once")
    json.loads(text)
    return text


def tables():
    from mace.gui import clirun
    from mace.gui import setup as G
    fields = [[f.id, {"label": f.label, "match": f.match, "keys": list(f.keys), "gates": list(f.gates),
                      "modes": list(f.modes), "calcs": list(f.calcs) if f.calcs else None, "section": f.section,
                      "kind": f.kind, "unit": f.unit}] for f in G.FIELDS]
    return {
        "MODES": list(G.MODES),
        "CALC_TYPES": {k: list(v) for k, v in G.CALC_TYPES.items()},
        "DEFAULT_CALC": dict(G.DEFAULT_CALC),
        "GATES": {m: [[name, rule] for name, rule in g.items()] for m, g in G.GATES.items()},
        "DEFAULT_RULES": {m: list(r) for m, r in G.DEFAULT_RULES.items()},
        "KNOWN_QUESTIONS": {m: list(k) for m, k in G.KNOWN_QUESTIONS.items()},
        "known_questions": {m: G.known_questions(m) for m in G.MODES},
        "FIELDS": fields,
        "PATCH_FIELDS": {k: {**v, "modes": list(v["modes"])} for k, v in G.PATCH_FIELDS.items()},
        "SOC_KEYS": list(G.SOC_KEYS), "SOC_MODES": list(G.SOC_MODES), "SOC_CALCS": list(G.SOC_CALCS),
        "DERIVED_BY_CLI": dict(G.DERIVED_BY_CLI),
        "PRESET_FIELDS": list(G.PRESET_FIELDS),
        "METHOD_Q": G.METHOD_Q, "HF_METHOD_LABEL": G.HF_METHOD_LABEL, "DFT_METHOD_LABEL": G.DFT_METHOD_LABEL,
        "KEEP_BASIS": G.KEEP_BASIS,
        "CHARGE_FLAGS": [list(f) for f in G.CHARGE_FLAGS], "CHARGE_MODES": list(G.CHARGE_MODES),
        "STATIC_KPATH_SWITCH": G.STATIC_KPATH_SWITCH, "STATIC_KPATH_MODES": list(G.STATIC_KPATH_MODES),
        "CLI_SOURCES": list(clirun.CLI_SOURCES),
    }


def produce(case, ctx):
    name = case.params["name"]
    if name == "schema":
        return {"schema.json": schema_masked()}
    if name == "calc_groups":
        from mace.gui import setup as G
        return {"calc_groups.json": _text(G.calc_groups())}
    if name == "setup_calc_groups":
        from mace.workflow.common import constants as WC
        return {"setup_calc_groups.json": _text(WC.SETUP_CALC_GROUPS)}
    if name == "site_known":
        from mace.submission import site
        return {"site_known.json": _text({k: sorted(v) for k, v in site.KNOWN.items()})}
    return {"setup_tables.json": _text(tables())}
