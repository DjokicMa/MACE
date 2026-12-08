"""Round 70 Q9 a (FIX-W20C): every multi-word flag of the setup commands reads in both spellings, ``--options-file``
and ``--options_file``, through one helper (``mace.utils.folder_settings.both_spellings``); help shows the hyphen form
(``mace convert``'s own flags were the underscore form before) and an abbreviation stays unambiguous. The folder
preset (``mace-folder.toml [setup]``) sees either spelling as the user's own file."""
import argparse
import json
import subprocess
import sys

import pytest

from helpers import REPO_ROOT, mace_env
from mace.utils import folder_settings as F

MACE_CLI = REPO_ROOT / "mace_cli"


def _parser():
    p = argparse.ArgumentParser(prog="t", exit_on_error=False)
    p.add_argument("--out-file")
    p.add_argument("--options-file")
    p.add_argument("--cif_dir")
    p.add_argument("--calc-type", "-t", "--calc_type", dest="calc_type")
    return F.both_spellings(p)


@pytest.mark.parametrize("argv, dest, value", [
    (["--out-file", "a"], "out_file", "a"), (["--out_file", "a"], "out_file", "a"),
    (["--out", "a"], "out_file", "a"),                      # an abbreviation: one flag, never "ambiguous"
    (["--options_file=b"], "options_file", "b"), (["--options_f", "b"], "options_file", "b"),
    (["--cif-dir", "c"], "cif_dir", "c"), (["--cif-d", "c"], "cif_dir", "c"), (["--cif_dir", "c"], "cif_dir", "c"),
    (["--calc_type", "SP"], "calc_type", "SP"), (["-t", "SP"], "calc_type", "SP"),
])
def test_either_spelling_reads_the_same_flag(argv, dest, value):
    assert getattr(_parser().parse_args(argv), dest) == value


def test_only_the_named_flags_and_nothing_after_the_separator():
    p = argparse.ArgumentParser(prog="t", add_help=False)
    p.add_argument("--options-file")
    p.add_argument("--other-flag")
    F.both_spellings(p, ("--options-file",))
    ns, rest = p.parse_known_args(["--options_file", "x", "--other_flag", "y", "--", "--options_file"])
    assert ns.options_file == "x" and ns.other_flag is None
    assert rest == ["--other_flag", "y", "--", "--options_file"]


def test_help_shows_one_spelling():
    p = argparse.ArgumentParser(prog="t")
    p.add_argument("--options-file")
    text = F.both_spellings(p).format_help()
    assert "--options-file" in text and "--options_file" not in text


# ---------------------------------------------------------------- every setup command, in a subprocess
def _run(tmp_path, *args):
    env = mace_env(tmp_path)
    env.pop("PYTHONPATH", None)
    site = tmp_path / "site.toml"
    site.write_text("", encoding="utf-8")
    env["MACE_SITE_CONFIG"] = str(site)
    env["MACE_FOLDER_SETTINGS"] = "none"
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(tmp_path), env=env,
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=170)


def _same(tmp_path, hyphen, underscore):
    a, b = _run(tmp_path, *hyphen), _run(tmp_path, *underscore)
    for proc in (a, b):
        assert "unrecognized arguments" not in proc.stderr and "ambiguous option" not in proc.stderr, proc.stderr
    assert (a.returncode, a.stdout) == (b.returncode, b.stdout), (a.stdout[-2000:], b.stdout[-2000:])
    return a


def test_convert_both_spellings(tmp_path):
    (tmp_path / "cifs").mkdir()
    (tmp_path / "opts.json").write_text("{}", encoding="utf-8")
    _same(tmp_path,
          ["convert", "--cif-dir", "cifs", "--output-dir", "out", "--batch", "--options-file", "opts.json"],
          ["convert", "--cif_dir", "cifs", "--output_dir", "out", "--batch", "--options_file", "opts.json"])


def test_opt2d12_both_spellings(tmp_path):
    _same(tmp_path,
          ["opt2d12", "--out-file", "missing.out", "--non-interactive", "--calc-type", "SP", "--output-dir", "o"],
          ["opt2d12", "--out_file", "missing.out", "--non_interactive", "--calc_type", "SP", "--output_dir", "o"])


def test_opt2d3_both_spellings(tmp_path):
    proc = _same(tmp_path, ["opt2d3", "--list-configs"], ["opt2d3", "--list_configs"])
    assert proc.returncode == 0, proc.stderr[-2000:]


def test_convert_code_both_spellings(tmp_path):
    from mace import codes
    other = next((n for n in codes.names() if n != codes.code_or_default(None)), None)
    if other is None:
        pytest.skip("no second code registered")
    # the saved form with no answers: --options-file refuses a file in any other form (F-PXH-3)
    (tmp_path / "opts.json").write_text('{"schema": "mace.convert-options/1", "values": {}}', encoding="utf-8")
    proc = _same(tmp_path,
                 ["convert", "--code", other, "--batch", "--options-file", "opts.json", "missing.cif"],
                 ["convert", "--code", other, "--batch", "--options_file", "opts.json", "missing.cif"])
    assert "Loaded options from opts.json" in proc.stdout + proc.stderr, proc.stdout + proc.stderr


# ---------------------------------------------------------------- the folder preset sees the user's file
def test_the_folder_preset_keeps_the_users_file_in_either_spelling(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv(F.ENV, raising=False)
    monkeypatch.setattr(F, "CWD_DISCOVERY", True)
    p = home / "p"
    (p / "presets").mkdir(parents=True)
    for n in ("sp.json", "cif.json"):
        (p / "presets" / n).write_text("{}")
    (p / F.FILENAME).write_text('[setup]\nopt2d12_config = "presets/sp.json"\ncif2d12_options = "presets/cif.json"\n')
    fs = F.load(p)
    for argv in (["--batch", "--options-file", "mine.json"], ["--batch", "--options_file", "mine.json"],
                 ["--batch", "--options-file=mine.json"], ["--batch", "--save-options"]):
        assert F.preset_args("convert", argv, fs) == (argv, None), argv
    assert F.preset_args("convert", ["--batch"], fs)[0][-2:] == ["--options_file", str(p / "presets" / "cif.json")]
    for argv in (["--config_file", "mine.json"], ["--config_file=mine.json"], ["--save_options"]):
        assert F.preset_args("opt2d12", argv, fs) == (argv, None), argv


def test_convert_batch_with_a_folder_preset_reads_the_users_file(tmp_path):
    """``mace convert --batch --options-file mine.json`` in a folder with a preset: "Loaded options from mine.json"
    (the preset is not appended after it)."""
    work = tmp_path / "work"
    (work / "presets").mkdir(parents=True)
    (work / "cifs").mkdir()
    (work / "presets" / "cif.json").write_text(json.dumps({"preset": True}), encoding="utf-8")
    (work / "mine.json").write_text("{}", encoding="utf-8")
    (work / F.FILENAME).write_text('[setup]\ncif2d12_options = "presets/cif.json"\n', encoding="utf-8")
    env = mace_env(tmp_path)
    env.pop("PYTHONPATH", None)
    env.pop("MACE_FOLDER_SETTINGS", None)
    site = tmp_path / "site.toml"
    site.write_text("", encoding="utf-8")
    env["MACE_SITE_CONFIG"] = str(site)
    env["HOME"] = str(tmp_path)
    def run(*flags):
        proc = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "convert", "--cif-dir", "cifs",
                               "--batch", *flags], cwd=str(work), env=env, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=170)
        return proc.stdout + proc.stderr
    out = run()                                     # the control: with no file named, the preset is used
    assert "cif2d12_options" in out, out[-3000:]
    for flag in ("--options-file", "--options_file"):
        out = run(flag, "mine.json")
        assert "presets/cif.json" not in out and "cif2d12_options" not in out, (flag, out[-3000:])


# ---------------------------------------------------------------- the listed-change pin's cases (FIX-W20C-flag-spellings)
def listed_parse(text, flags):
    """``text`` (a command line) read by a parser of ``flags`` through both_spellings: {dest: value}."""
    p = argparse.ArgumentParser(prog="t", add_help=False)
    for f in flags:
        p.add_argument(f)
    return dict(sorted(vars(F.both_spellings(p).parse_args(text.split())).items()))


def listed_help_flags(text, flags):
    """Which of ``flags`` the help of ``mace <text> --help`` shows."""
    proc = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *text.split(), "--help"], cwd=str(REPO_ROOT),
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=170)
    return [f for f in flags if f in proc.stdout.split("\nOther codes:\n")[0]]
