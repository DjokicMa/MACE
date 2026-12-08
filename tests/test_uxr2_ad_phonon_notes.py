"""U-394 (round 232 item 4 (b)): each phonon example says its supercell is for speed and not converged (UXR2-ad
row 15).

The PHONON_BAND and PHONON_DOS notes of diamond (2 × 2 × 2), h-BN (2 × 2) and polyacetylene (the doubled cell)
end with one sentence, in the suite builder's table and in the manifest's cell notes alike; the files and their
checksums are not touched (a converged re-run is for the MACE 1.2.0 full release).
"""
import importlib.util
import json
import sys

import pytest

from helpers import REPO_ROOT

SUITE = REPO_ROOT / "examples" / "suite"
SENTENCE = {"diamond": "The 2 × 2 × 2 supercell keeps this example fast; it is not converged.",
            "hBN": "The 2 × 2 supercell keeps this example fast; it is not converged.",
            "polyacetylene": "The doubled cell keeps this example fast; it is not converged."}


def _build_suite():
    sys.path.insert(0, str(REPO_ROOT / "examples" / "gui"))
    spec = importlib.util.spec_from_file_location("build_suite", REPO_ROOT / "examples" / "gui" / "build_suite.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("entry", sorted(SENTENCE))
@pytest.mark.parametrize("kind", ["PHONON_BAND", "PHONON_DOS"])
def test_the_phonon_note_says_the_supercell_is_not_converged(entry, kind):
    man = json.loads((SUITE / "MANIFEST.json").read_text(encoding="utf-8"))
    cell = next(e for a in man["archetypes"] for e in a["entries"] if e["id"] == entry)["cells"][kind]
    assert cell["note"].endswith(". " + SENTENCE[entry]), cell["note"]
    assert _build_suite().RAN[entry][kind].endswith(". " + SENTENCE[entry])
