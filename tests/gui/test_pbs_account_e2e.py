"""The Submit dialog's Site row on a PBS site names the account line MACE writes (Firefox, and Chromium with
MACE_GUI_BROWSER=chromium): with nothing set "Account none (no account line: the PBS site's default)"; with an
account and [scheduler] pbs_account_directive = "group_list" the account, its source and the line
(``#PBS -W group_list=<name>``, OpenPBS qsub(1B) and Torque 6.1.2 qsub ``-W group_list=``). The SLURM-only rows
(node exclusion, the ``sbatch --test-only`` check) stay hidden on PBS. The fake PBS is ``tests/fake_pbs.py``.

With MACE_PX_ACCT_SHOTS=<folder>, the dialog is also saved as PNG at 1280 x 800, 1920 x 1080 and 860 x 700, light
and dark, for each case, before anything is asserted (the before/after record of this row; nothing is compared)."""
import os
from pathlib import Path

import pytest

import guiharness as H
import p4util as U
import submit_util as SU
from fake_pbs import FakePbs
from test_scheduler_pbs import _env as pbs_env
from test_submit_codes_e2e import _dialog

pytestmark = pytest.mark.gui

SIZES = ((1280, 800), (1920, 1080), (860, 700))
CASES = {"nothing": "",
         "group_list": '[slurm]\naccount = "grp_example"\n[scheduler]\npbs_account_directive = "group_list"\n'}


def _shots(drv, label):
    out = os.environ.get("MACE_PX_ACCT_SHOTS")
    if not out:
        return
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    browser = os.environ.get("MACE_GUI_BROWSER", "firefox")
    for theme in ("light", "dark"):
        drv.execute_script(f"window.__mace.settings.set('theme', '{theme}')")
        for w, h in SIZES:
            H.set_viewport(drv, w, h)
            H.wait(drv, "return innerWidth === arguments[0] && innerHeight === arguments[1]", 10, w, h)
            drv.execute_script("const p = document.querySelector('#submit-dialog [data-part=site]');"
                               "p && p.scrollIntoView({block: 'center'})")
            drv.execute_async_script("const done = arguments[arguments.length - 1];"
                                     "requestAnimationFrame(() => requestAnimationFrame(() => done(true)))")
            drv.save_screenshot(str(folder / f"submit_{label}_{browser}_{theme}_{w}x{h}.png"))
    drv.execute_script("window.__mace.settings.set('theme', 'light')")
    H.set_viewport(drv, 1280, 800)


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_site_row_names_the_pbs_account_line(tmp_path, case):
    pytest.importorskip("selenium.webdriver")
    root = tmp_path / "proj"
    (root / "decks").mkdir(parents=True)
    (root / "decks" / "mat1_sp.d12").write_text(SU.SP_D12)
    fake = FakePbs(tmp_path / "fp")
    env = pbs_env(tmp_path, fake, site_text=CASES[case])
    for k in ("XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
        env.pop(k)
    a = U.start_app(tmp_path, root=root, **env)
    try:
        drv = a[0]
        _dialog(drv, "decks/mat1_sp.d12")
        drv.execute_script("document.querySelector('#submit-dialog input[name=sub-where][value=slurm]').click()")
        H.wait(drv, "const d = document.querySelector('#submit-dialog'); return d.querySelector('[data-part=command]')"
                    " && !d.querySelector('[data-part=previewing]') && !!d.querySelector('[data-part=site]')", 120)
        _shots(drv, case)
        site = drv.execute_script("return document.querySelector('#submit-dialog [data-part=site]').innerText")
        if case == "nothing":
            assert "Account none (no account line: the PBS site's default)" in site, site
        else:
            assert "Account grp_example (site.toml, #PBS -W group_list=grp_example)" in site, site
        assert "#PBS -A" not in site
        parts = drv.execute_script("""const d = document.querySelector('#submit-dialog');
            return {exclude: !!d.querySelector('fieldset.sub-ex'),
                    testOnly: d.querySelector('.dlg-body').innerText.includes('sbatch --test-only')}""")
        assert parts == {"exclude": False, "testOnly": False}, parts
        assert fake.calls("qsub") == []
        U.no_errors(drv)
    finally:
        U.stop_app(a)
