"""Who is offered the group-nodes exclusion choice once no account is built in (brief PX-ACCT section 10; Marcus,
round 167 "2a": by partition): the list ([slurm] exclude_group, else the built-in five nodes on MSU HPCC) is not
empty, and the user set the list, or one of the user's SLURM accounts names a partition holding a listed node, or
SLURM cannot be asked. The GUI's Submit dialog (submit_groups) and the CLI menus (site_menu) answer the same.

The partitions come from one ``sinfo -h -N -n <nodes> -o "%N %P"`` (sinfo(1), slurm.schedmd.com/sinfo.html, read
2026-11-20: "-N, --Node Print information in a node-oriented format with one line per node and partition";
"%N List of node names"; "%P Partition name followed by "*" for the default partition"; "-h, --noheader"). The
fake prints that answer; names are placeholders.
"""
import pytest

from fake_slurm import FakeSlurm
from test_site_generic_cluster import MSU_HOST
from test_site_jobscript import _env

from mace.submission import site
from mace.utils import node_exclusion as ne

# the built-in list's nodes in the buy-in partition named after its account, one also in the default partition
SINFO = "agg-011 lab_q\nagg-012 lab_q\namr-163 lab_q\namr-163 short*\namr-178 lab_q\namr-179 lab_q\n"


@pytest.fixture(autouse=True)
def _fresh():
    site._MEMO.clear()
    site._SLURM_MEMO.clear()
    yield
    site._MEMO.clear()
    site._SLURM_MEMO.clear()


def _msu(tmp, assoc, toml=None, detect=True):
    fake = FakeSlurm(tmp / "fs", {"assoc": list(assoc), "default_account": assoc[0] if assoc else "",
                                  "sinfo": SINFO})
    env = _env(tmp, PATH=fake.env["PATH"], FAKE_SLURM_STATE=fake.env["FAKE_SLURM_STATE"],
               FAKE_SLURM_LOG=fake.env["FAKE_SLURM_LOG"], MACE_HOSTNAME=MSU_HOST)
    if detect:
        env.pop("MACE_ACCOUNT_DETECT", None)
    if toml is not None:
        d = tmp / "xdg" / "mace"
        d.mkdir(parents=True, exist_ok=True)
        (d / "site.toml").write_text(toml)
    return env, fake


def _offered(env):
    menu = ne.site_menu(ne.MANAGER_MENU, env)
    gui = [g["kind"] for g in ne.submit_groups(env)]
    assert ("mendoza" in menu) == ("mendoza" in gui), (menu, gui)      # GUI and CLI agree (a parity fix)
    return "mendoza" in menu


@pytest.mark.account_detect
def test_a_member_of_the_partitions_account_is_offered_the_choice(tmp_path):
    env, fake = _msu(tmp_path, ("lab_q", "open_q", "site_q"))
    assert _offered(env)
    (call,) = fake.calls("sinfo")
    assert call["argv"][1:] == ["-h", "-N", "-n", "agg-011,agg-012,amr-163,amr-178,amr-179", "-o", "%N %P"]


@pytest.mark.account_detect
def test_a_user_without_such_an_account_is_not(tmp_path):
    env, _ = _msu(tmp_path, ("open_q", "site_q"))
    assert not _offered(env)


@pytest.mark.account_detect
def test_a_list_the_user_set_is_offered(tmp_path):
    env, _ = _msu(tmp_path, ("open_q", "site_q"), toml='[slurm]\nexclude_group = ["agg-011"]\n')
    assert _offered(env)


@pytest.mark.account_detect
def test_an_empty_list_is_never_offered(tmp_path):
    env, _ = _msu(tmp_path, ("lab_q",), toml="[slurm]\nexclude_group = []\n")
    assert not _offered(env)


def test_where_slurm_cannot_be_asked_the_menus_stay(tmp_path):
    env = _env(tmp_path, PATH="/usr/bin:/bin", MACE_HOSTNAME="laptop")         # a workstation: no SLURM
    assert _offered(env)
    env2, _ = _msu(tmp_path / "off", ("open_q",), detect=False)                 # detection off: nothing read
    assert _offered(env2)


@pytest.mark.account_detect
def test_unreadable_accounting_keeps_the_menus(tmp_path):
    env, _ = _msu(tmp_path, ())
    assert _offered(env)
