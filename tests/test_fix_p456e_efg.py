"""FIX-P456e (e2), F456-140 (FIX-P3R's EFG-7, EFG-10, EFG-11; EFG-6 waits for the contract fixer's text).

- EFG-10: a single-atom field (``attach.atom``, ``defect.site``: ``max_items=1``) says "takes one atom number from 1",
  not "atom numbers from 1, comma-separated"; a several-atom field keeps its sentence (FIX-P3f's pin of
  ``groups.sites``).
- EFG-7: ``cli.listed_manifest`` returns a new manifest and leaves the one given as it was; the GUI's form route
  filters with the same test (``cli.is_academic_label``).
- EFG-11: the kind titles the cell, nano and enumerate-groups modules show in their refusals are the kinds' own.

Sources (V2): the titles are the registry's (``mace build list``'s); the sentences are the reviewer's
(REVIEW-FIX-P3-efg finding 10).
"""
import copy

import pytest


def _coerce(kind_id, key, raw, source="gui"):
    from mace import builder
    from mace.codes import schema
    spec = next(s for s in builder.specs(builder.get(kind_id)) if s.key == key)
    return schema.coerce(spec, raw, source=source)


@pytest.mark.parametrize("kind_id, key", [("fragment.attach", "attach.atom"), ("cell.defect", "defect.site")])
def test_a_single_atom_field_asks_for_one_atom_number(kind_id, key):
    with pytest.raises(ValueError) as exc:
        _coerce(kind_id, key, "H")
    assert str(exc.value) == f"'{key}' takes one atom number from 1, not 'H'"


def test_a_several_atom_field_keeps_its_sentence():
    with pytest.raises(ValueError) as exc:
        _coerce("enumerate.groups", "groups.sites", "7,H")
    assert str(exc.value) == "'groups.sites' takes atom numbers from 1, comma-separated, not 'H'"


def test_the_listing_filter_leaves_the_manifest_given_unchanged():
    from mace.builder import cli
    man = cli.registry().manifest(include_hidden=True)
    for k in man["kinds"]:                            # an academic entry the filter must drop
        for f in (k.get("form") or {}).get("fields", ()):
            if f.get("choices"):
                f["choices"] = list(f["choices"]) + [{"value": "x-acad", "label": "X " + cli.ACADEMIC_TAG}]
                break
    before = copy.deepcopy(man)
    out = cli.listed_manifest(man)
    assert man == before
    assert out is not man and "x-acad" not in str(out)
    assert "x-acad" in str(cli.listed_manifest(man, academic=True))


def test_the_form_route_and_the_listing_share_one_test():
    from mace.builder import cli, licenses
    from mace.gui import builder_routes
    labels = ["Plain", "X " + cli.ACADEMIC_TAG] + [f"Y {c.tag}" for c in licenses.COMPONENTS.values() if c.tag]
    assert [builder_routes._academic(x) for x in labels] == [cli.is_academic_label(x) for x in labels]
    assert [cli.is_academic_label(x) for x in labels] == [False] + [True] * (len(labels) - 1)


def test_the_modules_titles_are_the_kinds_titles():
    from mace import builder
    from mace.builder import cell, enumerate_groups, nano
    for mod, group in ((cell, "cell"), (nano, "nano")):
        for short, title in mod._TITLES.items():
            assert builder.get(f"{group}.{short}").title == title, (group, short)
    assert enumerate_groups.TITLE == builder.get("enumerate.groups").title
    assert set(cell._TITLES) >= {"supercell", "slab", "defect", "standardize", "symmetrize"}
    assert set(nano._TITLES) >= {"tube", "ribbon", "wire", "wulff", "cluster"}


def test_the_model_rows_line_names_the_default_model(tmp_path):
    """F456-139 (F3-53): the pre-screen's Model row, left empty, says which model runs: the registry's default of
    the pre-optimization scope (``preopt.registry.default_id``), not a bare "Not set"."""
    from mace.gui import builder_routes
    from mace.preopt import registry as models

    class _State:
        test_hooks = False

        def __init__(self, root):
            self.root = root

    class _Handler:
        def __init__(self, root):
            self.state = _State(root)

        def _json(self, obj, status=200):
            assert status == 200, obj
            return obj
    form = builder_routes._form(_Handler(tmp_path), "screen.mlip", {"values": {}})
    row = next(f for f in form["fields"] if f["key"] == "screen.model")
    label = models.get(models.default_id("preopt"))["label"]
    assert row["default"]["line"] == f"Not set: the pre-optimization default, {label}"
