"""Adapters for tests/data/listed_changes/FIX-P1-ppan-follows-parent.json and FIX-P1-eckart-answer.json.

Both run the real route, ``mace_cli opt2d12`` on the committed parent tests/data/existing_calcs/dia_opt.{out,d12}
(the B3LYP-D3 diamond of the corpus's test/OPT/1_dia_opt_rev1), in a throwaway folder with an isolated site file:

* ``sp_scf_records(text)``: ``text`` replaces the parent deck's SCF records from SCFDIR to the final END (the
  deciding lines, with or without PPAN); ``--calc-type SP --non-interactive`` (nothing asked); the new deck's
  records from SCFDIR to its end.
* ``eckart_freqcalc(text)``: ``text`` is the answer typed at "Apply Eckart conditions (remove rot/trans)?" in
  ``--calc-type FREQ`` with the settings changed and the advanced frequency settings opened, answered by
  mace/gui/answer_driver.py (Enter for every other question); the new deck's FREQCALC ... ENDFREQ records.
* ``eckart_follow_up_default(text)``: ``text`` is a FREQCALC ... ENDFREQ block put in place of the parent's
  OPTGEOM block; the default the same walk's Eckart question shows ("[Y/n]" or "[y/N]").
* ``hf_config_hamiltonian(text)`` (FIX-P1-hf-options-file): ``text`` is a saved options file's settings (JSON);
  ``--config-file`` on the spin-polarized parent (its deck has SPIN), nothing asked; the new deck's Hartree-Fock
  Hamiltonian, "UHF" when the deck has the UHF keyword (CRYSTAL23 manual p. 131), else "RHF" (the default).
* ``cif2d12_hf_method(text)``: the same settings read by mace convert's options-file reader
  (d12_config.config_to_cif_options): its hf_method.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PARENT = REPO_ROOT / "tests" / "data" / "existing_calcs"
ECKART = "Apply Eckart conditions"


def _env(d):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
    env.update(MACE_SITE_CONFIG=str(d / "site.toml"), MACE_FOLDER_SETTINGS="none", NO_COLOR="1", MPLBACKEND="Agg")
    return env


def _records(path):
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]


def _child(d):
    new = [p for p in d.glob("*.d12") if p.name != "dia_opt.d12"]
    if len(new) != 1:
        raise RuntimeError(f"expected one new deck, found {[p.name for p in new]}")
    return new[0]


def _setup(d, lines):
    shutil.copy(PARENT / "dia_opt.out", d)
    (d / "dia_opt.d12").write_text("\n".join(lines) + "\n")


def sp_scf_records(text):
    parent = (PARENT / "dia_opt.d12").read_text().splitlines()
    i = parent.index("SCFDIR")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        _setup(d, parent[:i] + text.strip().splitlines())
        run = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "opt2d12", "--out-file", "dia_opt.out",
                              "--d12-file", "dia_opt.d12", "--calc-type", "SP", "--non-interactive"], cwd=d,
                             env=_env(d), capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
        if run.returncode != 0:
            raise RuntimeError((run.stdout + run.stderr)[-3000:])
        records = _records(_child(d))
        return records[records.index("SCFDIR"):]


def _freq_walk(d, rules):
    spec, transcript = d / "rules.json", d / "transcript.json"
    spec.write_text(json.dumps({"rules": [{"match": r"use these exact settings for the new calculation", "answer": "n"},
                                          {"match": r"Configure advanced frequency settings", "answer": "y"}, *rules],
                                "known": [r"[\s\S]"]}))
    run = subprocess.run([sys.executable, str(REPO_ROOT / "mace" / "gui" / "answer_driver.py"), str(spec),
                          str(transcript), str(REPO_ROOT / "mace_cli"), "opt2d12", "--out-file", "dia_opt.out",
                          "--d12-file", "dia_opt.d12", "--calc-type", "FREQ"], cwd=d, env=_env(d),
                         capture_output=True, text=True, timeout=300)
    record = json.loads(transcript.read_text()) if transcript.exists() else {}
    if run.returncode != 0 or record.get("error"):
        raise RuntimeError(str(record.get("error")) + (run.stdout + run.stderr)[-3000:])
    return record["questions"]


def eckart_freqcalc(text):
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        _setup(d, (PARENT / "dia_opt.d12").read_text().splitlines())
        _freq_walk(d, [{"match": ECKART, "answer": text.strip()}])
        records = _records(_child(d))
        return records[records.index("FREQCALC"):records.index("ENDFREQ") + 1]


def eckart_follow_up_default(text):
    parent = (PARENT / "dia_opt.d12").read_text().splitlines()
    i, j = parent.index("OPTGEOM"), parent.index("ENDOPT")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        _setup(d, parent[:i] + text.strip().splitlines() + parent[j + 1:])
        asked = [q for q in _freq_walk(d, []) if ECKART in q.get("prompt", "")]
        if not asked:
            raise RuntimeError("the Eckart question was not asked")
        return asked[0]["prompt"].rstrip()[-5:]


def hf_config_hamiltonian(text):
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        _setup(d, (PARENT / "dia_opt.d12").read_text().splitlines())
        (d / "c.json").write_text(json.dumps({"version": "1.0", "type": "d12_configuration",
                                              "configuration": json.loads(text)}))
        run = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "opt2d12", "--out-file", "dia_opt.out",
                              "--d12-file", "dia_opt.d12", "--config-file", "c.json"], cwd=d, env=_env(d),
                             capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
        if run.returncode != 0:
            raise RuntimeError((run.stdout + run.stderr)[-3000:])
        return "UHF" if "UHF" in _records(_child(d)) else "RHF"


def cif2d12_hf_method(text):
    import contextlib
    import io
    from mace.codes.crystal.d12.d12_config import config_to_cif_options
    with contextlib.redirect_stdout(io.StringIO()):
        return config_to_cif_options(json.loads(text))["hf_method"]
