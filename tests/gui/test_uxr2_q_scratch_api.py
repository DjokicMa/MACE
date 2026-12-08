"""U-206 (UXR-G3 G3-31): site/settings answers the [paths] scratch and scratch_fallback folders with where each comes
from, as `mace site` shows them, beside the DOS carrier temperature it already answered (none of its facts lost)."""
import pytest

import guiharness as H
import p4util as U


@pytest.fixture
def served(tmp_path):
    def run(text):
        site, home = tmp_path / "site.toml", tmp_path / "home"
        site.write_text(text)
        home.mkdir(exist_ok=True)
        root = tmp_path / "proj"
        root.mkdir(exist_ok=True)
        proc, base, _ = H.start_server(root, tmp_path / "xdg", MACE_GUI_NO_WARMUP="1", MACE_SITE_CONFIG=str(site), HOME=str(home))
        try:
            st, _, body = U.req(base, "api/site/settings")
        finally:
            proc.terminate()
            proc.wait(timeout=15)
        assert st == 200, body
        return body
    return run


def test_both_scratch_facts_with_value_and_source(served, tmp_path):
    work, spare = tmp_path / "work", tmp_path / "spare"
    body = served(f'[paths]\nscratch = "{work}"\nscratch_fallback = "{spare}"\n')
    assert body["scratch"] == {"value": str(work), "source": "site.toml"}, body["scratch"]
    assert body["scratch_fallback"] == {"value": str(spare), "source": "site.toml"}, body["scratch_fallback"]
    assert set(body["dos_temperature"]) == {"value", "source"}, body["dos_temperature"]


def test_unset_scratch_is_built_in(served):
    body = served("")
    assert body["scratch"] == {"value": None, "source": "built-in"}, body["scratch"]
    fb = body["scratch_fallback"]
    assert fb["source"] == "built-in" and isinstance(fb["value"], str) and fb["value"], fb
    assert body["dos_temperature"] == {"value": 298.15, "source": "default"}, body["dos_temperature"]


def test_no_fallback_is_an_empty_value(served):
    body = served('[paths]\nscratch_fallback = ""\n')
    assert body["scratch_fallback"] == {"value": "", "source": "site.toml"}, body["scratch_fallback"]
    assert body["scratch"]["value"] is None, body["scratch"]
