"""The account and node-exclusion site settings: each read, validated, shown, edited and replayed.

* ``[slurm] account = ""``: no account line, the user's own choice (``mace site set slurm.account ""``, the GUI's
  "No Account Line", the ``none`` answer of ``mace submit -i`` and the planner).
* ``[slurm] general_accounts``, ``detect_account`` (``MACE_ACCOUNT_DETECT``), ``exclude_group``,
  ``exclude_group_partition``; ``[scheduler] pbs_account_directive``, ``pbs_account_default``.

A key nobody sets changes no job script: the built-in group-nodes list is the one 1.1.6 excluded. Through the real
``mace_cli`` with ``tests/fake_slurm.py`` where a command is named; placeholder names only (``lab_q``, ``open_q``,
``grp_example``, ``node-001``)."""
import json
import tomllib

import pytest

from fake_slurm import FakeSlurm
from test_site_jobscript import _deck, _env, _mace

from mace.submission import site, site_edit
from mace.utils import node_exclusion as NE

# the exclude string of the group-nodes choice in 1.1.6 (tests/test_node_exclusion_registry.py)
BUILTIN_GROUP = "agg-[011-012],amr-[163,178-179]"
MSU = {"MACE_HOSTNAME": "dev-amd20.hpcc.msu.edu"}

KEYS = [  # (key, a valid value as typed, its TOML value, an invalid value as typed, words of the error)
    ("slurm.general_accounts", "open_q,site_q", ["open_q", "site_q"], "open q", "list of account names"),
    ("slurm.detect_account", "false", False, "maybe", "true or false"),
    ("slurm.exclude_group", "node-001,node-002", ["node-001", "node-002"], "node 1", "list of node names"),
    ("slurm.exclude_group_partition", "lab_q", "lab_q", "a b", "partition"),
    ("scheduler.pbs_account_directive", "project", "project", "-P", "PBS account line (account, project, group_list)"),
    ("scheduler.pbs_account_default", "env:PROJECT", "env:PROJECT", "PROJECT", "PBS account source"),
]


def _load(tmp_path, text, **env):
    cfg = tmp_path / "site.toml"
    cfg.write_text(text)
    return site.load({"MACE_SITE_CONFIG": str(cfg), "MACE_SITE_GROUP_CONFIG": "none", **env})


def _cfg_env(tmp_path, **extra):
    env = _env(tmp_path, **extra)
    env["MACE_SITE_CONFIG"] = str(tmp_path / "cfg" / "site.toml")
    return env


# ------------------------------------------------------------------ 1. each key
def test_the_keys_are_known_and_editable():
    assert {"general_accounts", "detect_account", "exclude_group", "exclude_group_partition"} <= site.KNOWN["slurm"]
    assert {"pbs_account_directive", "pbs_account_default"} <= site.KNOWN["scheduler"]
    valid = set(site_edit.valid_keys())
    assert {k for k, *_ in KEYS} <= valid
    for line in ('# general_accounts = ["open_q"]', "# detect_account = true", '# exclude_group = ["node-001", "node-002"]',
                 '# exclude_group_partition = ""', '# pbs_account_directive = "account"', '# pbs_account_default = ""',
                 '"" = no account line'):
        assert line in site.INIT_TEXT, line


def test_the_built_in_values(tmp_path):
    s = _load(tmp_path, "")
    assert (s.general_accounts, s.detect_account, s.exclude_group, s.exclude_group_partition) == ([], True, None, "")
    assert (s.scheduler_pbs_account_directive, s.scheduler_pbs_account_default) == ("account", "")


@pytest.mark.parametrize("key,typed,value,bad,words", KEYS, ids=[k for k, *_ in KEYS])
def test_each_key_valid_and_invalid(tmp_path, key, typed, value, bad, words):
    table, name = key.split(".")
    s = _load(tmp_path, f"[{table}]\n{name} = {json.dumps(value)}\n")
    attr = site_edit.ATTRS[(table, name)][0]
    assert getattr(s, attr) == value and s.sources[attr] == "site.toml"
    try:
        bad_value = site_edit.parse_value((table,), name, bad)
    except site_edit.EditError:              # a bool key refuses the typed word itself; the file holds it as text
        bad_value = bad
    with pytest.raises(site.SiteConfigError) as exc:
        _load(tmp_path, f"[{table}]\n{name} = {json.dumps(bad_value)}\n")
    msg = str(exc.value)
    assert str(tmp_path / "site.toml") in msg and f"[{table}] {name}" in msg and words in msg, msg


def test_empty_lists_are_values(tmp_path):
    s = _load(tmp_path, "[slurm]\ngeneral_accounts = []\nexclude_group = []\n")
    assert s.general_accounts == [] and s.exclude_group == []


def test_the_detection_switch_from_the_environment(tmp_path):
    assert _load(tmp_path, "[slurm]\ndetect_account = true\n", MACE_ACCOUNT_DETECT="0").detect_account is False
    assert _load(tmp_path, "", MACE_ACCOUNT_DETECT="1").sources["detect_account"] == "env MACE_ACCOUNT_DETECT"
    with pytest.raises(site.SiteConfigError, match="MACE_ACCOUNT_DETECT is not 0 or 1"):
        _load(tmp_path, "", MACE_ACCOUNT_DETECT="yes")


@pytest.mark.parametrize("key,typed,value,bad,words", KEYS, ids=[k for k, *_ in KEYS])
def test_set_show_unset_through_the_cli(tmp_path, key, typed, value, bad, words):
    env = _cfg_env(tmp_path)
    cfg = tmp_path / "cfg" / "site.toml"
    r = _mace(tmp_path, env, "site", "set", key, typed)
    assert r.returncode == 0, r.stdout + r.stderr
    table, name = key.split(".")
    assert tomllib.loads(cfg.read_text())[table][name] == value
    assert f"Set [{table}] {name}" in r.stdout and "Now: " in r.stdout
    shown = _mace(tmp_path, env, "site")
    assert shown.returncode == 0, shown.stdout + shown.stderr
    assert f"{name} = " in shown.stdout, shown.stdout
    j = json.loads(_mace(tmp_path, env, "site", "--json").stdout)
    row = {t["table"]: {k["key"]: k for k in t["keys"]} for t in j["tables"]}[table][name]
    assert row["set"] is True and row["value"] == value
    refused = _mace(tmp_path, env, "site", "set", key, bad)
    assert refused.returncode == 2 and words in refused.stderr, refused.stderr
    assert tomllib.loads(cfg.read_text())[table][name] == value
    r = _mace(tmp_path, env, "site", "unset", key)
    assert r.returncode == 0, r.stdout + r.stderr
    assert name not in tomllib.loads(cfg.read_text()).get(table, {})


def test_init_writes_the_commented_lines(tmp_path):
    env = _cfg_env(tmp_path)
    r = _mace(tmp_path, env, "site", "--init")
    assert r.returncode == 0, r.stdout + r.stderr
    text = (tmp_path / "cfg" / "site.toml").read_text()
    assert '# exclude_group = ["node-001", "node-002"]' in text and '# pbs_account_directive = "account"' in text
    assert tomllib.loads(text).get("slurm", {}) == {}           # every line commented out


# ------------------------------------------------------------------ 2. account = ""
def test_no_account_line_set_by_the_user(tmp_path):
    env = _cfg_env(tmp_path)
    r = _mace(tmp_path, env, "site", "set", "slurm.account", "")
    assert r.returncode == 0, r.stdout + r.stderr
    cfg = tmp_path / "cfg" / "site.toml"
    assert tomllib.loads(cfg.read_text())["slurm"]["account"] == ""
    assert "Now: no account line (SLURM charges your default account)  (site.toml)" in r.stdout
    s = site.load(env)
    assert site.resolve_account(s, env) == (None, "set", "")
    d = tmp_path / "decks"
    _deck(d, "m.d12")
    p = _mace(d, env, "submit", "--nosubmit", "m.d12")
    assert p.returncode == 0, p.stdout + p.stderr
    text = (d / "m.sh").read_text()
    assert "#SBATCH -A" not in text and "#SBATCH --ntasks=32" in text
    shown = _mace(tmp_path, env, "site").stdout
    assert f"Account:     (no account line: SLURM charges your default account)  (site.toml: {cfg})" in shown, shown
    assert "Account check: no #SBATCH -A line, as set; SLURM charges your default account" in shown, shown


def test_no_account_line_on_a_cluster_with_accounts(tmp_path):
    fake = FakeSlurm(tmp_path / "fs", {"assoc": ["lab_q", "open_q"], "default_account": "open_q"})
    env = _cfg_env(tmp_path, PATH=fake.env["PATH"], FAKE_SLURM_STATE=fake.env["FAKE_SLURM_STATE"],
                   FAKE_SLURM_LOG=fake.env["FAKE_SLURM_LOG"])
    (tmp_path / "cfg").mkdir()
    (tmp_path / "cfg" / "site.toml").write_text('[slurm]\naccount = ""\n')
    shown = _mace(tmp_path, env, "site", "check").stdout + _mace(tmp_path, env, "site").stdout
    assert "Account check: no #SBATCH -A line, as set; SLURM charges your default account (open_q)" in shown, shown


def test_a_bad_account_still_names_the_empty_choice(tmp_path):
    with pytest.raises(site.SiteConfigError, match=r'\[slurm\] account is not a valid account \(letters, digits, '
                                                   r'\. _ - only; "" = no account line\)'):
        _load(tmp_path, '[slurm]\naccount = "a b"\n')


@pytest.mark.parametrize("answer,line", [("none", None), ("NONE", None), ("grp_example", "#SBATCH -A grp_example")])
def test_interactive_account_answer_none(tmp_path, answer, line):
    env = _env(tmp_path, MACE_SLURM_ACCOUNT="grp_env")
    d = tmp_path / "decks"
    _deck(d, "m.d12")
    p = _mace(d, env, "submit", "-i", "--nosubmit", "m.d12", stdin=f"y\n\n\n\n{answer}\nn\n")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "Account [grp_env] (none: no account line): " in p.stdout
    text = (d / "m.sh").read_text()
    if line is None:
        assert "#SBATCH -A" not in text and "Account: (your SLURM default account)" in p.stdout
    else:
        assert line + "\n" in text


@pytest.mark.parametrize("answer,account", [("none", None), ("None", None), ("", "grp_example"),
                                            ("lab_q", "lab_q")])
def test_planner_account_answer_none(tmp_path, monkeypatch, answer, account):
    from mace.workflow import planner_resources
    # the SLURM account prompt: the site names its scheduler (common §5.3 b; `auto` takes MACE's local queue,
    # which uses no account, where its folder can be made)
    cfg = tmp_path / "site.toml"
    cfg.write_text('[scheduler]\nbackend = "slurm"\n')
    monkeypatch.setenv("MACE_SITE_CONFIG", str(cfg))
    prompts = []
    monkeypatch.setattr("builtins.input", lambda p="": prompts.append(p) or answer)
    ed = object.__new__(planner_resources.PlannerResourcesMixin)
    ed.get_safe_integer_input = lambda prompt, default, **_: default
    ed.get_safe_memory_input = lambda prompt, default, **_: default
    ed.get_safe_walltime_input = lambda prompt, default, **_: default
    res = ed.get_custom_resources({"ntasks": 32, "memory": "5G", "walltime": "1:00:00", "account": "grp_example"},
                                  "SP")
    assert res["account"] == account
    assert prompts == ["          Account [grp_example] (none: no account line): "]


# ------------------------------------------------------------------ 3. exclude_group and its partition
def _ne_env(tmp_path, text=None):
    env = {"MACE_SITE_GROUP_CONFIG": "none", "PATH": str(tmp_path / "nobin"), **MSU}
    if text is None:
        env["MACE_SITE_CONFIG"] = "none"
    else:
        (tmp_path / "site.toml").write_text(text)
        env["MACE_SITE_CONFIG"] = str(tmp_path / "site.toml")
    return env


def test_group_nodes_built_in_set_and_empty(tmp_path, monkeypatch):
    env = _ne_env(tmp_path)
    assert NE.group_nodes(env) == NE.NodeExclusionManager.MENDOZA_NODES
    assert NE.NodeExclusionManager().create_exclude_string(NE.group_nodes(env)) == BUILTIN_GROUP
    assert "mendoza" in NE.site_menu(NE.PLANNER_MENU, env) and "mendoza" in NE.site_menu(NE.MANAGER_MENU, env)
    env = _ne_env(tmp_path, '[slurm]\nexclude_group = ["node-001", "node-002"]\n')
    assert NE.group_nodes(env) == ["node-001", "node-002"]
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    m = NE.NodeExclusionManager()
    assert m.mendoza_exclude_string() == "node-[001-002]"
    assert "(node-[001-002])" in "\n".join(m.menu_lines(NE.site_menu(NE.PLANNER_MENU)))
    env = _ne_env(tmp_path, "[slurm]\nexclude_group = []\n")
    for menu in (NE.PLANNER_MENU, NE.MANAGER_MENU):
        got = NE.site_menu(menu, env)
        assert "mendoza" not in got and len(got) == len(menu) and got.index(None) == menu.index("mendoza")
    assert [g["kind"] for g in NE.submit_groups(env)] == ["amd20"]


def test_group_partition_setting_then_the_account(tmp_path):
    assert NE.group_partition(_ne_env(tmp_path, '[slurm]\nexclude_group_partition = "lab_q"\n')) == "lab_q"
    # no setting: the account a job resolves to here (a user's own account, as set)
    assert NE.group_partition(_ne_env(tmp_path, '[slurm]\naccount = "grp_example"\n')) == "grp_example"
    # no account line: no partition to check
    assert NE.group_partition(_ne_env(tmp_path, '[slurm]\naccount = ""\n')) is None


def test_drift_check_with_the_partition_key(tmp_path, monkeypatch):
    """sinfo -h -p <partition> -N -o %N (node_exclusion.query_partition_nodes); the answer is recorded here."""
    import subprocess
    calls = []

    class R:
        returncode, stdout = 0, "node-001\n"

    def run(cmd, **_):
        calls.append(cmd)
        return R()
    monkeypatch.setattr(subprocess, "run", run)
    for k, v in _ne_env(tmp_path, '[slurm]\nexclude_group = ["node-001", "node-002"]\n'
                                  'exclude_group_partition = "lab_q"\n').items():
        monkeypatch.setenv(k, v)
    m = NE.NodeExclusionManager()
    note = m.stale_exclusion_notice()
    assert calls == [["sinfo", "-h", "-p", "lab_q", "-N", "-o", "%N"]]
    assert note.startswith("Note: node-002 no longer in lab_q.") and "mace site set slurm.exclude_group" in note
    monkeypatch.setenv("MACE_SITE_CONFIG", str(tmp_path / "none.toml"))
    (tmp_path / "none.toml").write_text('[slurm]\naccount = ""\nexclude_group = ["node-001", "node-002"]\n')
    calls.clear()
    assert m.stale_exclusion_notice() is None and calls == []       # no partition: no check, no sinfo


def _exclude_line(text):
    return [l for l in text.splitlines() if "--exclude=" in l and not l.lstrip().startswith("#echo")]


@pytest.mark.parametrize("setting,expected", [
    (None, BUILTIN_GROUP),
    ('[slurm]\nexclude_group = ["agg-011", "agg-012", "amr-163", "amr-178", "amr-179"]\n', BUILTIN_GROUP),
    ('[slurm]\nexclude_group = ["node-001", "node-002"]\n', "node-[001-002]"),
])
def test_the_cli_group_switch_follows_the_setting(tmp_path, setting, expected):
    """mace submit --exclude-mendoza (the GUI's Submit runs it): the built-in list writes the bytes it wrote
    before; a set list is the one excluded."""
    outs = {}
    for case, text in (("default", None), ("case", setting)):
        root = tmp_path / case
        env = _cfg_env(root, **MSU)
        if text is not None:
            (root / "cfg").mkdir(parents=True)
            (root / "cfg" / "site.toml").write_text(text)
        d = root / "decks"
        _deck(d, "m.d12")
        p = _mace(d, env, "submit", "--nosubmit", "--exclude-mendoza", "m.d12")
        assert p.returncode == 0, p.stdout + p.stderr
        outs[case] = (d / "m.sh").read_text()
    assert _exclude_line(outs["default"]) == [f"#SBATCH --exclude={BUILTIN_GROUP}"], outs["default"]
    assert _exclude_line(outs["case"]) == [f"#SBATCH --exclude={expected}"]
    if expected == BUILTIN_GROUP:
        assert outs["case"] == outs["default"]
    else:
        strip = lambda t: [l for l in t.splitlines() if "--exclude=" not in l and "cksum of the lines" not in l]  # noqa: E731
        assert strip(outs["case"]) == strip(outs["default"])


# ------------------------------------------------------------------ plan replay
def test_the_plan_stores_and_replays_the_pbs_directive(tmp_path):
    s = _load(tmp_path, '[scheduler]\npbs_account_directive = "group_list"\n')
    keys = site.plan_site_keys(s)
    assert keys["pbs_account_directive"] == "group_list"
    assert "pbs_account_directive" not in site.plan_site_keys(_load(tmp_path, ""))
    blank = site.Site()
    site._replay_site_keys(blank, keys)
    assert blank.scheduler_pbs_account_directive == "group_list"
    with pytest.raises(site.SiteConfigError, match="workflow plan: pbs_account_directive"):
        site._replay_site_keys(site.Site(), {"pbs_account_directive": "-P"})
    # the exclusion list is not replayed: a plan stores its exclude string when it is made
    assert not {"exclude_group", "general_accounts"} & set(keys)
