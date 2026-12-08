"""Builder labels and units (U-060 b, c): the nanoribbon's width counts unit cells across (no "ASE n" unit), the SQS
steps carry no "steps" unit, the SQS composition is labeled "Fractions" (its example stays in the help); and the
pre-screen's model choices carry the model tier's force threshold and step count, which the form shows before a run.

Sources of the expected values: the brief's words; the tier defaults from ``mace.preopt.core.TIER_DEFAULTS``
(read from the module, never retyped)."""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MACE_CLI = REPO / "mace_cli"


def _fields(kind_id):
    from mace.builder import default_registry
    man = default_registry().manifest()
    (k,) = [k for k in man["kinds"] if k["id"] == kind_id]
    return {f["key"]: f for f in k["form"]["fields"]}


def test_ribbon_width_counts_unit_cells_across():
    f = _fields("nano.ribbon")["ribbon.width"]
    assert f["label"] == "Width" and not f.get("units"), f
    assert "unit cells across" in f["help"].lower() and "ASE" not in f["help"]


def test_sqs_labels_and_units():
    fs = _fields("enumerate.sqs")
    assert fs["sqs.composition"]["label"] == "Fractions"
    assert "Cu=0.5" in fs["sqs.composition"]["help"]
    assert fs["sqs.steps"]["label"] == "Monte Carlo steps" and not fs["sqs.steps"].get("units")


def test_help_pages_have_no_ase_n_or_steps_unit(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR")}
    env.update(PYTHONDONTWRITEBYTECODE="1", COLUMNS="200")
    for kind, bad, good in (("nano.ribbon", "ASE n", "Unit cells across the ribbon"), ("enumerate.sqs", "(steps)", "")):
        p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "build", "run", kind, "--help"], cwd=tmp_path,
                           env=env, capture_output=True, text=True, timeout=300)
        assert p.returncode == 0, p.stderr
        assert bad not in p.stdout, (kind, p.stdout)
        assert good in " ".join(p.stdout.split()), (kind, p.stdout)


def test_model_choices_carry_the_tier_defaults():
    from mace.preopt.core import TIER_DEFAULTS
    tier = TIER_DEFAULTS["mlip"]
    f = _fields("screen.mlip")["screen.model"]
    assert f["choices"], f
    for c in f["choices"]:
        assert c["tier_defaults"] == {"screen.fmax": tier["fmax"], "screen.steps": tier["steps"]}, c
