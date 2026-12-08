"""UXR2-SF3b row 3: the plan text the byte comparison of ``test_uxr2_SF3b_plans_e2e.py`` reads, with the three values
a run stamps into every plan replaced by fixed placeholders, each found by its key after its own format is checked:
the plan's "created" (an ISO time, ``planner.py``), its "workflow_id" (``workflow_<YYYYmmdd>_<HHMMSS>_<4 hex>``,
``mace/workflow/context.py``) and, in the spec's "source" path, the folder's time-and-hex part
(``<label>_<YYYYmmdd>_<HHMMSS>_<4 hex>``, ``workflow_build.spec_folder_name``), that path read relative to the run's
folder; and the same workflow-id stamp written again as the ``spec_<stamp>`` folder of an "expert_config_file" path
(a properties step with answers: ``mace/workflow/spec.py`` ``spec_{workflow_id[len('workflow_'):]}``), replaced only
when it equals the plan's workflow id stamp. Nothing else is masked: any other differing byte stays a difference."""
import json
import re
from datetime import datetime

import pytest

STAMP = r"\d{8}_\d{6}_[0-9a-f]{4}"
CREATED = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?")
WORKFLOW_ID = re.compile(rf"workflow_{STAMP}")
SPEC_PATH = re.compile(rf"(?:[^/]+/)*workflow_configs/gui_specs/[^/]+_({STAMP})/spec\.json")
EXPERT_PATH = re.compile(rf"(?:[^/]+/)*workflow_configs/spec_({STAMP})/[^/]+")


def _values_of(o, key):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == key:
                yield v
            yield from _values_of(v, key)
    elif isinstance(o, list):
        for v in o:
            yield from _values_of(v, key)


def normalized_plan(text, root):
    """``text`` (the plan's JSON text as the Review shows it) with its three run stamps replaced; ``root`` is the
    run's folder, which the spec's path must start with."""
    plan = json.loads(text)
    created, wid, src = plan["created"], plan["workflow_id"], plan["spec"]["source"]
    assert CREATED.fullmatch(created), created
    datetime.fromisoformat(created)
    assert WORKFLOW_ID.fullmatch(wid), wid
    head = str(root).rstrip("/") + "/"
    assert src.startswith(head), (src, head)
    rel = src[len(head):]
    m = SPEC_PATH.fullmatch(rel)
    assert m, rel
    for key, was, now in (("created", created, "<time>"), ("workflow_id", wid, "workflow_<time>_<hex>"),
                          ("source", src, "<root>/" + rel[:m.start(1)] + "<time>_<hex>" + rel[m.end(1):])):
        old, new = f'"{key}": {json.dumps(was)}', f'"{key}": {json.dumps(now)}'
        assert text.count(old) == 1, (key, text.count(old))
        text = text.replace(old, new)
    # an expert settings file's folder: the workflow id's own stamp, written again
    paths = [v for v in _values_of(plan, "expert_config_file") if v is not None]
    for p in sorted(set(paths)):
        assert isinstance(p, str) and p.startswith(head), (p, head)
        rel = p[len(head):]
        m = EXPERT_PATH.fullmatch(rel)
        assert m and m.group(1) == wid[len("workflow_"):], (rel, wid)
        old, new = (f'"expert_config_file": {json.dumps(p)}',
                    f'"expert_config_file": {json.dumps("<root>/" + rel[:m.start(1)] + "<time>_<hex>" + rel[m.end(1):])}')
        assert text.count(old) == paths.count(p), ("expert_config_file", text.count(old), paths.count(p))
        text = text.replace(old, new)
    return text


def _plan(root, created, wid, folder, extra="HSE06", expert=None):
    return json.dumps({"created": created, "mode": "quick_start", "input_directory": f"{root}/cifs",
                       "workflow_id": wid, "step_configurations": {"OPT_1": {"source": "cif_conversion",
                                                                             "workflow_id": None},
                                                                   "BAND_3": {"expert_config_file": expert}},
                       "cif_conversion_config": {"dft_functional": extra},
                       "spec": {"source": f"{root}/cifs/workflow_configs/gui_specs/{folder}/spec.json"}}, indent=2)


def test_the_normalizer_masks_the_three_run_stamps_and_nothing_else():
    root = "/opt/w/tmp/bt/sf3b_plans0/proj"
    a = _plan(root, "2026-11-29T00:26:16.800716", "workflow_20261129_002616_a94d", "cifs-basic_opt_20261129_002615_1b74")
    b = _plan(root, "2026-11-29T00:28:25.471150", "workflow_20261129_002825_7be7", "cifs-basic_opt_20261129_002824_b198")
    assert a != b
    assert normalized_plan(a, root) == normalized_plan(b, root)
    # one more differing character (the functional) is still a difference
    c = _plan(root, "2026-11-29T00:28:25.471150", "workflow_20261129_002825_7be7", "cifs-basic_opt_20261129_002824_b198",
              extra="HSE07")
    assert normalized_plan(a, root) != normalized_plan(c, root)
    # so is the spec folder's label, and the rest of the plan's paths
    d = _plan(root, "2026-11-29T00:28:25.471150", "workflow_20261129_002825_7be7", "cifs-opt_sp_20261129_002824_b198")
    assert normalized_plan(a, root) != normalized_plan(d, root)
    # each value must have its own form
    for bad in (_plan(root, "yesterday", "workflow_20261129_002825_7be7", "cifs-basic_opt_20261129_002824_b198"),
                _plan(root, "2026-11-29T00:28:25", "workflow_20261129_002825_7bE7", "cifs-basic_opt_20261129_002824_b198"),
                _plan(root, "2026-11-29T00:28:25", "workflow_20261129_002825_7be7", "cifs-basic_opt_2026112_002824_b198")):
        with pytest.raises(AssertionError):
            normalized_plan(bad, root)
    with pytest.raises(AssertionError):
        normalized_plan(a, "/opt/w/tmp/bt/other/proj")


def test_the_expert_settings_folder_is_masked_only_as_the_workflow_ids_stamp():
    root = "/opt/w/tmp/bt/sf3b_plans0/proj"
    a = _plan(root, "2026-11-29T04:18:51.1", "workflow_20261129_041851_1511", "cifs-full_electronic_20261129_041850_aaaa",
              expert=f"{root}/cifs/workflow_configs/spec_20261129_041851_1511/BAND_3_config.json")
    b = _plan(root, "2026-11-29T04:21:53.2", "workflow_20261129_042153_2ba4", "cifs-full_electronic_20261129_042152_bbbb",
              expert=f"{root}/cifs/workflow_configs/spec_20261129_042153_2ba4/BAND_3_config.json")
    assert normalized_plan(a, root) == normalized_plan(b, root)
    # another step's file is still a difference
    c = _plan(root, "2026-11-29T04:21:53.2", "workflow_20261129_042153_2ba4", "cifs-full_electronic_20261129_042152_bbbb",
              expert=f"{root}/cifs/workflow_configs/spec_20261129_042153_2ba4/DOSS_4_config.json")
    assert normalized_plan(a, root) != normalized_plan(c, root)
    # a folder stamp that is not the plan's workflow id's fails
    d = _plan(root, "2026-11-29T04:21:53.2", "workflow_20261129_042153_2ba4", "cifs-full_electronic_20261129_042152_bbbb",
              expert=f"{root}/cifs/workflow_configs/spec_20261129_041851_1511/BAND_3_config.json")
    with pytest.raises(AssertionError):
        normalized_plan(d, root)
