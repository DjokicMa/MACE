"""FIX-W12-AMD20 (1.1.7): no `mace submit` route writes an AMD20 node exclusion by default; an opt-in
node-type constraint for CRYSTAL jobs.

- 1.1.6 wrote MACE's default AMD20 exclusion (``#SBATCH --exclude=<the amr and nvf nodes>``) on MSU
  HPCC with --walltime, -i and --array --walltime. Marcus (twenty-first round): "Note the exclusion
  should just be for us in this lanes work, not for everyone or the default in the codebase". So no
  route writes one unless someone asks, and the menus' empty answer is "no exclusions".
- The opt-in: site.toml ``[crystal] node_features`` (empty by default, no shipped value), a positive
  list of SLURM node features joined by "|". When set, every CRYSTAL job script (.d12 and .d3, every
  route, --track through the queue manager) carries ``#SBATCH --constraint=<it>`` and no node-name
  exclusion. SLURM refuses a negation and the retired intel16 type, and places a bracket list on nodes
  that have none of its features (AMD20-CHK), so only the plain "|" form is taken.
- --exclude-amd20 writes that constraint when node_features is set; unset, it keeps writing the
  node-name --exclude= list and names the setting. --exclude-nodes writes --exclude= as given.

The feature lists here are MSU HPCC's, measured with `sbatch --test-only` on dev-amd20 (SLURM 26.05.3,
2026-11-01; .planning/1.1.7/briefs/W12/AMD20-CHK.md, and this WP's own --test-only lines, recorded in
the pin's evidence).
"""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import listed_fix_w12_amd20 as A
from conftest import REPO_ROOT

# the plain OR of the CPU node types CRYSTAL runs on at MSU HPCC: acm (amd22), agg/agx (amd24),
# skl/nvl (intel18), nif (intel21), from `sinfo -N -o "%N %f"` (AMD20-CHK 2026-11-01); placed on
# none of amr/nvf/ncc/nch/vim by `sbatch --test-only` (this WP's evidence, pin W12-amd20-default)
FEATURES = "amd22|amd24|intel18|intel21"
# one feature: `--constraint=amd22` placed on acm-037 (AMD20-CHK 2026-11-01)
ONE = "amd22"
NONE = {"exclude": None, "constraint": None, "tip": False}

# every route of 1.1.6's table (FIX-W11c hand-off, fake SLURM on MSU HPCC)
ROUTES = ["", "--walltime 1:00:00", "-i", "--track", "--track --walltime 1:00:00", "--array",
          "--array --walltime 1:00:00", "--array --track --walltime 1:00:00"]
KINDS = ["d12", "d3"]


def _site():
    from mace.submission import site
    return site


# ------------------------------------------------------------------ 1. nothing set: no route excludes

def test_the_runs_read_no_settings_file_of_the_person_running_them(tmp_path):
    """HOME and XDG are the test's own, and no group file is read, so a real ~/.config/mace/site.toml
    (where our lane sets node_features) never reaches these runs."""
    site = _site()
    env = A.env_for(tmp_path, SimpleNamespace(env={"PATH": "/usr/bin"}))
    assert Path(env["HOME"]).is_relative_to(tmp_path) and Path(env["XDG_CONFIG_HOME"]).is_relative_to(tmp_path)
    assert site.config_path(env).is_relative_to(tmp_path)
    s = site.load(env)
    assert not s.exists and s.group_paths == [] and s.node_features is None and s.constraint is None
    A.write_site_toml(env, FEATURES)
    assert site.load(env).node_features == FEATURES


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("route", ROUTES)
def test_no_route_writes_an_exclusion_by_default(route, kind):
    assert A.submit_lines(route, kind) == NONE


def test_the_defaults_carry_no_exclusion_on_msu_hpcc(monkeypatch):
    from mace.submission import crystal, properties
    from mace.utils.node_exclusion import NodeExclusionManager
    monkeypatch.setattr(NodeExclusionManager, "get_amd20_nodes", lambda self: ["amr-000", "nvf-000"])
    monkeypatch.setattr(_site(), "msu_choices", lambda env=None: True)
    assert crystal.get_default_d12_resources()["node_exclusion"] is None
    assert properties.get_default_d3_resources()["node_exclusion"] is None


@pytest.mark.parametrize("mod_name", ["crystal", "properties"])
def test_the_interactive_summary_no_longer_says_enabled_by_default(monkeypatch, capsys, mod_name):
    import importlib
    mod = importlib.import_module(f"mace.submission.{mod_name}")
    monkeypatch.setattr(_site(), "msu_choices", lambda env=None: True)
    monkeypatch.setattr("builtins.input", lambda *a: "")
    res = mod.configure_interactive_resources()
    out = capsys.readouterr().out
    assert res.get("node_exclusion") is None
    assert "ENABLED by default" not in out and "excluded by default" not in out
    assert "Node Exclusion: None" in out


# ------------------------------------------------------------------ 2. node_features set: the constraint

@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("route", ROUTES)
def test_node_features_writes_the_constraint_on_every_route(route, kind):
    assert A.submit_lines(route, kind, features=FEATURES) == {"exclude": None, "constraint": FEATURES,
                                                              "tip": False}


def test_one_feature_is_written_as_given():
    assert A.submit_lines("--walltime 1:00:00", "d12", features=ONE)["constraint"] == ONE


@pytest.mark.parametrize("account", [None, "lab_q"])
def test_the_constraint_goes_after_the_account_line_or_its_place(account):
    """After the -A line when an account is set, else right after the templates' account place (the marker)."""
    site = _site()
    s = site.Site(account=account)
    s.node_features = FEATURES
    text = site.TEMPLATES["scf"].read_text()
    new, changes, _ = site.customize_generator_text(text, "scf", s, None)
    lines = new.split("\n")
    want = f"echo '#SBATCH --constraint={FEATURES}' >> $1.sh"
    assert lines.count(want) == 1
    before = lines[lines.index(want) - 1]
    assert before == (f"echo '#SBATCH -A {account}' >> $1.sh" if account else site.ACCOUNT_MARKER)
    # idempotent, as every site value
    assert site.customize_generator_text(new, "scf", s, None)[0] == new


def test_a_workflow_plan_keeps_node_features_for_its_scripts():
    """A workflow plan stores the site values its scripts are rebuilt with (plan_site_keys); node_features
    is one of them, validated again on replay."""
    site = _site()
    s = site.Site()
    assert "node_features" not in site.plan_site_keys(s)
    s.node_features = FEATURES
    keys = site.plan_site_keys(s)
    assert keys["node_features"] == FEATURES
    text = site.customize_workflow_text(site.TEMPLATES["prop"].read_text(), keys)
    assert text.split("\n").count(f"echo '#SBATCH --constraint={FEATURES}' >> $1.sh") == 1
    with pytest.raises(site.SiteConfigError):
        site.customize_workflow_text(site.TEMPLATES["prop"].read_text(), {"node_features": "!amd20"})


# ------------------------------------------------------------------ 3. what node_features refuses

@pytest.mark.parametrize("value,why", [
    ("!amd20", "Invalid feature specification"),      # SLURM's answer to a negation (AMD20-CHK 2026-11-01)
    ("[amd22|amd24]", "bracket"),                     # placed on vim-000, which has neither (AMD20-CHK)
    ("amd22,amd24", "|"),
    ("amd22&amd24", "|"),
    ("amd22||amd24", "|"),
    ("intel16", "The intel16 cluster has been retired"),        # SLURM's refusal (AMD20-CHK 2026-11-01)
    ("amd22|intel16", "The intel16 cluster has been retired"),
    (["amd22"], "|"),
])
def test_refused_feature_lists(tmp_path, value, why):
    site = _site()
    with pytest.raises(site.SiteConfigError) as e:
        site._apply_toml(site.Site(), {"crystal": {"node_features": value}}, tmp_path / "site.toml")
    msg = str(e.value)
    assert "[crystal] node_features" in msg and why in msg and repr(value) in msg, msg


def test_an_empty_value_is_unset(tmp_path):
    site = _site()
    s = site.Site()
    site._apply_toml(s, {"crystal": {"node_features": ""}}, tmp_path / "site.toml")
    assert s.node_features is None and s.warnings == []


@pytest.mark.parametrize("how", ["file", "env"])
def test_both_constraints_are_refused_at_load(tmp_path, how):
    site = _site()
    env = A.env_for(tmp_path, SimpleNamespace(env={"PATH": "/usr/bin"}))
    if how == "file":
        A.write_site_toml(env, FEATURES, constraint="epyc")
    else:
        A.write_site_toml(env, FEATURES)
        env["MACE_SLURM_CONSTRAINT"] = "epyc"
    with pytest.raises(site.SiteConfigError) as e:
        site.load(env)
    msg = str(e.value)
    assert "[slurm] constraint" in msg and "[crystal] node_features" in msg and msg.count("\n") == 0, msg


def test_a_refused_value_stops_the_submission():
    got = A.submit_lines("", "d12", features="!amd20")
    assert got["rc"] == 2 and "[crystal] node_features" in got["tail"], got


# ------------------------------------------------------------------ 4. the explicit flags

@pytest.mark.parametrize("kind", KINDS)
def test_exclude_amd20_without_node_features_keeps_the_node_list_and_names_the_setting(kind):
    assert A.submit_lines("--exclude-amd20", kind) == {"exclude": A.AMD20, "constraint": None, "tip": True}


@pytest.mark.parametrize("kind", KINDS)
def test_exclude_amd20_with_node_features_writes_the_constraint(kind):
    assert A.submit_lines("--exclude-amd20", kind, features=FEATURES) == {"exclude": None, "constraint": FEATURES,
                                                                         "tip": False}


@pytest.mark.parametrize("features", [None, FEATURES])
@pytest.mark.parametrize("kind", KINDS)
def test_exclude_nodes_is_written_as_given(kind, features):
    assert A.submit_lines("--exclude-nodes nvf-000,skl-001", kind, features=features) == {
        "exclude": "nvf-000,skl-001", "constraint": features, "tip": False}


def test_the_submit_help_says_no_route_excludes_by_default():
    import os
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM", "NO_COLOR")}
    env["MACE_HOSTNAME"] = "dev-amd20.hpcc.msu.edu"
    r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "submit", "--help"], capture_output=True,
                       text=True, timeout=120, env=env)
    flat = " ".join(r.stdout.split())
    assert "No route excludes nodes by default" in flat, r.stdout[-2000:]
    assert "[crystal] node_features" in flat and "--exclude-nodes" in flat
    assert "writes MACE's default AMD20 node exclusion" not in flat


# ------------------------------------------------------------------ 5. the menus' default

def test_the_menus_default_to_no_exclusion():
    from mace.utils.node_exclusion import (DEFAULT_EXCLUSION_CHOICE, EXCLUSION_CHOICES, MANAGER_MENU,
                                           PLANNER_MENU, menu_choice, menu_default_answer)
    assert DEFAULT_EXCLUSION_CHOICE == "none"
    assert menu_default_answer(MANAGER_MENU) == menu_default_answer(PLANNER_MENU) == "1"
    assert menu_choice(MANAGER_MENU, "") == menu_choice(PLANNER_MENU, " ") == "none"
    # still offered, with its reason, and not marked as the one to pick
    assert "AMD20" in EXCLUSION_CHOICES["amd20"] and "memory issues with CRYSTAL23" in EXCLUSION_CHOICES["amd20"]
    assert "RECOMMENDED" not in EXCLUSION_CHOICES["amd20"].upper()


# ------------------------------------------------------------------ 6. the pin

PIN = REPO_ROOT / "tests" / "data" / "listed_changes" / "W12-amd20-default.json"


def test_the_pin_quotes_round_21_and_covers_the_routes_that_wrote_it():
    pin = json.loads(PIN.read_text(encoding="utf-8"))
    assert pin["approval"]["quote"] == ("Note the exclusion should just be for us in this lanes work, not for "
                                        "everyone or the default in the codebase")
    assert pin["approval"]["answered_at"] == "2026-11-01T20:02:07.883Z"
    routes = [c for c in pin["cases"] if c["call"] == "listed_fix_w12_amd20:submit_lines"]
    got = {(c["text"], c["kwargs"].get("kind")) for c in routes}
    assert got == {(r, k) for r in ("--walltime 1:00:00", "-i", "--array --walltime 1:00:00", "-i --array")
                   for k in KINDS}
    for c in routes:
        assert c["before"]["exclude"] == A.AMD20 and c["expect"] == NONE
    # the planner menu's empty answer (the queue manager's menu takes the same DEFAULT_EXCLUSION_CHOICE)
    menu = [c for c in pin["cases"] if c not in routes]
    assert [(c["call"], c["text"], c["before"]["choice"], c["expect"]["choice"]) for c in menu] == [
        ("listed_fix_w12_amd20:menu_default", "", "amd20", "none")]
