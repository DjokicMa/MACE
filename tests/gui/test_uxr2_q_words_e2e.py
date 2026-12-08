"""U-208 (UXR-G3 G3-39, G3b-29): the Settings dialog's words, in Firefox and Chromium.

The three rows that do nothing yet (Bond coloring, Length unit, Heartbeat) are not drawn and not found. No help sentence
names an environment variable, a TOML key or prints a backtick: what a help said about where a value is stored and what
wins over it is the row's "stored" text, its label's tooltip and accessible description (aria-describedby; every such word of the help
before the pass is in it). A key is never a label (the Quantum ESPRESSO folders). Shortcuts read as this keyboard types
them ("Ctrl+Shift+D", "⌘" on a Mac); "Default: 298.15 K."; "Help › Check for Updates"; "Auto (N of this machine's M
cores)"; the GPU "not used by the GUI server"; "× the sum of the covalent radii"; the trash's default said once; the
Keyboard list's When column wraps instead of being cut."""
import re

import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

MACHINE = re.compile(r"MACE_[A-Z_]+|\[[a-z]+\] [a-z_]+|`")
# the helps before the pass that named a variable, a TOML key or printed a backtick (read with DUMP at e76f50aeb)
BEFORE_HELP = {
    "inspector.detail": "Remember per view: each kind of view keeps the Inspector's Basic | Advanced as you last picked it (unpicked: Basic, or the server's MACE_GUI_INSPECTOR_TIER). Always Basic or Always Advanced: every view opens that way; the Inspector's switch, View › Advanced Inspector and \"N more in Advanced\" still change the view on screen, until another view shows",
    "structure.dimVacuum": "Empty space between atom surfaces (gap minus covalent radii) that marks a molecule, slab or polymer, the rule of `mace calc` and `mace preopt`",
    "qeFunctional": "Calculation Setup's and mace convert --code qe's functional for an input made from a CIF; a follow-up keeps its parent's (MACE_SETUP_QE_FUNCTIONAL, [setup] qe_functional)",
    "lammpsForceField": "Calculation Setup's and mace convert --code lammps's force field for an input made from a CIF; a follow-up keeps its parent's (MACE_SETUP_LAMMPS_FORCE_FIELD, [setup] lammps_force_field)",
    "rejoin": "A molecule's or chain's atoms on the two sides of a cell boundary its run does not repeat (every code): touching joins them only when in contact, nearest always, off writes them as the file places them. Order: a flag or options file, then MACE_REJOIN, then this ([setup] rejoin)",
    "rejoinMargin": "Touching: in contact up to the two covalent radii plus this many Å; blank is 2.5 (MACE_REJOIN_MARGIN, [setup] rejoin_margin)",
    "properties.dos_temperature_k": "The temperature of the carrier concentrations MACE derives from a DOS at a temperature of your own (beside the 298.15 K and 300 K ones): site.toml's [properties] dos_temperature_k (mace site set). MACE_DOS_TEMPERATURE_K and mace analyze --dos-temperature win over it",
    "qe.pseudo_root": "Where pseudopotential families unpack and install (MACE_QE_PSEUDO_ROOT wins)",
}


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = G.start(tmp_path_factory.mktemp(f"uxr2q_words_{request.param}"), request.param)
    try:
        yield a
    finally:
        G.stop(a)


def close(drv):
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")


def test_no_machine_words_in_a_help_and_each_is_kept_where_it_is_stored(app):
    d = G.dump(app.drv)
    helps = {r[0]: (r[7], r[8]) for r in d["schema"] if not r[5]}
    helps.update({r[0]: (r[2], r[3]) for r in d["site"]})
    helps.update({f"{r[0]}.{r[1]}": (r[2], r[3]) for r in d["code"]})
    bad = {k: MACHINE.findall(h) for k, (h, _) in helps.items() if MACHINE.search(h)}
    assert bad == {}, bad
    for key, old in BEFORE_HELP.items():
        if key not in helps:
            continue
        stored = helps[key][1]
        for word in MACHINE.findall(old):
            if word == "`":
                continue
            assert word in stored, (key, word, stored)
        for quoted in re.findall(r"`([^`]+)`", old):
            assert quoted in stored, (key, quoted, stored)
    labels = [r[4] for r in d["code"]] + [r[9] for r in d["schema"]]
    assert not [x for x in labels if re.match(r"\[[a-z]+\] ", x or "")], labels


def test_the_stored_text_is_the_labels_tooltip_and_description(app):
    """The description is a hidden node the label's aria-describedby names (axe-core takes aria-description for
    an attribute that does not exist)."""
    drv = app.drv
    G.open_settings(drv, "mace")
    H.wait(drv, "return !!document.querySelector(\"#settings [data-row='site:qe.pseudo_root']\")", 60)
    got = drv.execute_script("""return ['rejoin', 'rejoinMargin', 'site:qe.pseudo_root'].map((k) => {
        const l = document.querySelector(`#settings [data-row='${k}'] > label, #settings [data-row='${k}'] > .lbl`);
        const d = document.getElementById(l.getAttribute('aria-describedby') || '');
        return [l.textContent, l.title, d ? d.textContent : null]; })""")
    assert got[0][1] == got[0][2] and "[setup] rejoin" in got[0][1] and "MACE_REJOIN" in got[0][1], got
    assert got[1][1] == got[1][2] and "[setup] rejoin_margin" in got[1][1], got
    assert got[2][0] == "Pseudopotential folder" and "[qe] pseudo_root" in got[2][1] and got[2][1] == got[2][2], got
    pane = drv.execute_script("return document.querySelector('#settings .set-pane').innerText")    # what is seen
    assert "(none)" not in pane and "mace site set" not in pane, pane
    close(drv)


def test_hidden_rows_are_neither_drawn_nor_found(app):
    drv = app.drv
    for sec, key in (("viewport", "bondColoring"), ("units", "lengthUnit"), ("advanced", "heartbeatSeconds")):
        G.open_settings(drv, sec)
        assert not drv.execute_script(f"return !!document.querySelector(\"#settings [data-row='{key}']\")"), key
    text = drv.execute_script("return document.querySelector('#settings .set-pane').textContent")
    assert "Not used in this version" not in text and "Stored for later" not in text
    G.open_settings(drv)
    drv.find_element("id", "set-search").send_keys("bond coloring")
    H.wait(drv, "return !!document.querySelector('#settings .set-pane')", 5)
    assert not drv.execute_script("return !!document.querySelector(\"#settings [data-row='bondColoring']\")")
    close(drv)


def test_the_words_a_user_reads(app):
    drv = app.drv
    mac = drv.execute_script("return /Mac|iPhone|iPad/.test(navigator.platform)")
    G.open_settings(drv, "files")
    files = drv.execute_script("return document.querySelector('#settings .set-pane').textContent")
    assert ("⇧⌘D" if mac else "Ctrl+Shift+D") in files and "Mod+" not in files, files
    trash = drv.execute_script("return [...document.querySelectorAll(\"#settings [data-row^='files.trash']\")].map((r) => r.textContent).join(' ')")
    assert trash.count("After 7 days, at start") == 1, trash
    assert "· MACE" not in trash and "$SCRATCH" not in trash, trash
    G.open_settings(drv, "mace")
    mace = drv.execute_script("return document.querySelector('#settings .set-pane').textContent")
    assert ("⌘Enter" if mac else "Ctrl+Enter") in mace, mace
    assert "Mod+" not in mace
    G.open_settings(drv, "server")
    server = drv.execute_script("return document.querySelector('#settings .set-pane').textContent")
    assert "Help › Check for Updates" in server and "▸" not in server, server
    G.open_settings(drv, "advanced")
    H.wait(drv, "const e = document.querySelector('[data-dyn=\"max_workers\"]'); return !!e && e.textContent.length > 0", 30)
    cpu = drv.execute_script("return document.querySelector('[data-dyn=\"max_workers\"]').textContent")
    assert re.match(r"Auto \(\d+ of this machine's \d+ cores\)", cpu) and "%" not in cpu, cpu
    gpu = drv.execute_script("return document.querySelector(\"#settings [data-row='gpu_device'] .set-help\").textContent")
    assert "not used by the GUI server" in gpu, gpu
    G.open_settings(drv, "viewport")
    unit = drv.execute_script("return document.querySelector(\"#settings [data-row='bondTolerance'] output\").textContent")
    assert unit.endswith("× the sum of the covalent radii"), unit
    G.open_settings(drv, "editor")
    editor = drv.execute_script("return document.querySelector('#settings .set-pane').textContent")
    assert "`" not in editor, editor
    close(drv)


def test_the_dos_temperature_says_its_default_plainly(app):
    drv = app.drv
    d = G.dump(drv)
    sec = next(r[1] for r in d["site"] if r[0] == "properties.dos_temperature_k")
    G.open_settings(drv, sec)
    row = "#settings [data-row='site:properties.dos_temperature_k'] .set-help"
    H.wait(drv, f"const h = document.querySelector(\"{row}\"); return !!h && !h.textContent.startsWith('…')", 60)
    text = drv.execute_script(f"return document.querySelector(\"{row}\").textContent")
    assert text.startswith("Default: 298.15 K. "), text
    close(drv)


def test_the_keyboard_lists_when_column_wraps(app):
    drv = app.drv
    G.open_settings(drv, "keyboard")
    H.wait(drv, "return document.querySelectorAll('#settings .km-when').length > 5", 30)
    got = drv.execute_script("""const cells = [...document.querySelectorAll('#settings .km-when')];
        return {nowrap: cells.filter((c) => getComputedStyle(c).whiteSpace === 'nowrap').length,
                cut: cells.filter((c) => c.textContent && c.scrollWidth > c.clientWidth + 1).map((c) => c.textContent)}""")
    assert got == {"nowrap": 0, "cut": []}, got
    close(drv)
    assert not H.errors(drv), H.errors(drv)
