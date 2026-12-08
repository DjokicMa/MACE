"""U-170 (G3-22, G3b-21): one chip vocabulary and case. A file's chip reads the same on its Explorer row, its tab, Open
Editors, Recent and the status bar (the Explorer's: the kind, or an output's calculation type, "SP"); the Explorer's
filter counts appear once the files' details are in and do not change on an unchanged folder (a FREQ output joins
Properties by its index, read with the details). The real `mace gui` on a copy of examples/gui with a FREQ output
of the test/ corpus; MACE_GUI_BROWSER's browser."""
import shutil

import pytest

import guiharness as H
import p4util as U

pytest.importorskip("selenium.webdriver")

CHIPS = """const a = arguments[0], k = (el) => el ? [el.textContent.toUpperCase(), el.className] : null;
  const row = document.querySelector(`#file-list .file[data-path="${a}"] .kb`);
  const doc = window.__mace.doc();
  return {row: k(row), tab: k(document.querySelector('.doc-tab.active .kb')),
          editors: k(document.querySelector('#editors-rows .file.active .kb')),
          recent: k(document.querySelector(`.recent-row[data-recent="${a}"] .kb`)),
          status: document.querySelector('#st-doc') ? document.querySelector('#st-doc').textContent : ''}"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    freq = sorted((H.REPO_ROOT / "test" / "FREQ").glob("*.out"))
    if not freq:
        pytest.skip("test/ data corpus not present")
    tmp = tmp_path_factory.mktemp("chips")
    root = H.examples_copy(tmp)
    (root / "freq").mkdir()
    shutil.copy(freq[0], root / "freq" / "run_freq.out")
    a = U.start_app(tmp, root=root)
    try:
        yield a
    finally:
        U.stop_app(a)


def test_the_counts_do_not_move(tmp_path, app):
    drv = app[0]
    # a fresh page with no kept details: the first chips drawn, then 10 s later (a timer in the page)
    drv.execute_script("sessionStorage.clear()")
    drv.refresh()
    H.wait(drv, "return document.querySelectorAll('#kind-chips .kind-chip').length > 0", 30)
    first, later = drv.execute_async_script("""const done = arguments[0];
      const c = () => [...document.querySelectorAll('#kind-chips .kind-chip')].map((b) => b.textContent.trim());
      const first = c(); setTimeout(() => done([first, c()]), 10000);""")
    assert all(any(c.isdigit() for c in x) for x in later), later
    numbered = [x for x in first if any(c.isdigit() for c in x)]
    assert not numbered or first == later, (first, later)


@pytest.mark.parametrize("path,label", [("outputs/Si_sp.d12", "D12"), ("outputs/Si_sp.out", "SP"),
                                        ("structures/MgO.cif", "CIF")])
def test_one_chip_everywhere(app, path, label):
    drv = app[0]
    U.reset(drv)
    H.wait(drv, "return document.querySelector(`#file-list .file[data-path=\"${arguments[0]}\"] .kb`) && "
                "window.MACE.state.details && Object.keys(window.MACE.state.details).length > 0", 30, path)
    drv.execute_async_script("window.__mace.open(arguments[0]).then(() => arguments[1](), () => arguments[1]())", path)
    H.wait(drv, "return document.querySelector(`.recent-row[data-recent=\"${arguments[0]}\"] .kb`)", 20, path)
    c = drv.execute_script(CHIPS, path)
    assert c["row"][0] == label, c
    assert c["tab"] == c["row"] and c["editors"] == c["row"] and c["recent"] == c["row"], c
    assert c["status"].endswith(f"· {label}"), c["status"]
