"""U-416 and U-417: the release a deprecation names (UXR2-ad rows 11 and 12; round 227's texts).

- ``copy_dependencies.py`` says on stderr that it "is deprecated and will be removed in the MACE 1.2.0 full
  release" (S-44).
- An old property name is read with one line: "Note: the property '<old>' is called '<new>' since MACE 1.1.6; the
  old name is still read; use the new one"; ``ALIASES_UNTIL`` names no release.
- ``beta_band_gap``'s description says "of the run's summary", as ``alpha_band_gap``'s does.

The script runs as a subprocess, as a user runs it.
"""
import subprocess
import sys

from helpers import REPO_ROOT, mace_env

SCRIPT = REPO_ROOT / "mace" / "utils" / "copy_dependencies.py"


def test_copy_dependencies_names_the_full_release(tmp_path):
    target = tmp_path / "t"
    target.mkdir()
    r = subprocess.run([sys.executable, str(SCRIPT), str(target)], cwd=str(tmp_path), env=mace_env(tmp_path),
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
    assert r.stderr.splitlines()[0] == ("copy_dependencies is deprecated and will be removed in the MACE 1.2.0 "
                                        "full release; generators import the mace package"), r.stderr


def test_an_old_property_name_is_read_with_one_note():
    from mace.utils import property_keys as pk
    old, new = next(iter(pk.ALIASES.items()))
    said = []
    pk._warned.discard(old)                                      # once per process: this test's own first time
    assert pk.canonical(old, out=said.append) == new
    assert said == [f"Note: the property '{old}' is called '{new}' since MACE 1.1.6; the old name is still read; "
                    "use the new one"]
    assert not any(ch.isdigit() for ch in str(getattr(pk, "ALIASES_UNTIL", "")))


def test_the_beta_gap_is_described_as_the_alpha_gap():
    from mace.utils import property_keys as pk
    a, b = pk.key("alpha_band_gap").description, pk.key("beta_band_gap").description
    assert a.endswith("of the run's summary") and b.endswith("of the run's summary"), (a, b)
