"""The case of the PL-G-thermo-registry listed-change pin (tests/data/listed_changes/PL-G-thermo-registry.json):
the registered derived property ``text`` as plain JSON (the fields golden item 6's registry.json records)."""


def registered(text):
    from mace.properties import registry
    p = registry.get(text)
    if p is None:
        return None
    return {"name": p.name, "codes": list(p.codes), "calc_types": list(p.calc_types), "category": p.category,
            "group": p.group, "version": p.version, "requires": list(p.requires),
            "outputs": sorted(o.name for o in p.outputs)}
