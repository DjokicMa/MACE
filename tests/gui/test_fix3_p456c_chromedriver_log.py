"""F3-CHROME-DIAG (BARRIER-FIX2-P456 answer 3): a Chromium session that does not start names chromedriver's own log
and its last lines in the failure text. The one "session not created from chrome not reachable" of a -n 3 run kept
no driver log, so a port clash and a browser that died at its start could not be told apart. A stub chromedriver
that writes its log and exits at once stands in for a driver whose browser does not come up; no browser starts."""
import os
import re
import tempfile
from pathlib import Path

import pytest

import guiharness as H

pytestmark = [pytest.mark.gui,
              pytest.mark.skipif(os.name != "posix", reason="the stubs are POSIX shell scripts")]
pytest.importorskip("selenium.webdriver")

# chromedriver's arguments: --version, or --port=<n> and the harness's --log-path=<file>
DRIVER = """#!/bin/sh
case "$1" in --version) echo "ChromeDriver 140.0.7339.207 (stub)"; exit 0;; esac
log=
for a in "$@"; do case "$a" in --log-path=*) log="${a#--log-path=}";; esac; done
[ -n "$log" ] || exit 3
i=1
while [ $i -le 30 ]; do echo "stub chromedriver line $i" >> "$log"; i=$((i + 1)); done
echo "stub chromedriver: chrome not reachable" >> "$log"
exit 1
"""
BROWSER = """#!/bin/sh
echo "Google Chrome for Testing 140.0.7339.207"
"""


def _exe(path, text):
    path.write_text(text)
    path.chmod(0o755)
    return path


def test_a_failed_chromium_start_names_the_driver_log_and_its_last_lines(tmp_path, monkeypatch):
    monkeypatch.setenv("MACE_GUI_CHROMEDRIVER", str(_exe(tmp_path / "chromedriver", DRIVER)))
    monkeypatch.setenv("MACE_GUI_CHROME", str(_exe(tmp_path / "chrome", BROWSER)))
    monkeypatch.setenv(H.REQUIRE, "1")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))      # the log's folder lands in this test's folder
    with pytest.raises(pytest.fail.Exception) as failed:
        H.chromium()
    text = str(failed.value)
    assert "cannot start headless Chromium" in text, text
    m = re.search(r"chromedriver log (\S+), its last 20 lines:", text)
    assert m, text
    log = Path(m.group(1))
    assert log.is_file() and log.parent.parent == tmp_path, log
    # the stub's last line, and only the log's last 20 lines (line 12 on; 31 in all)
    assert text.rstrip().endswith("stub chromedriver: chrome not reachable"), text
    assert "stub chromedriver line 12\n" in text and "stub chromedriver line 11\n" not in text, text
