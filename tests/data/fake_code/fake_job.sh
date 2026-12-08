#!/bin/bash
#SBATCH -J {job_name}
#SBATCH -n 1
#SBATCH -t 0:05:00
# The fake-SLURM job fragment of the development fakes (tests only; tests/fake_chain.py renders it).
# The test driver replaces {job_name}, {python}, {deck} and {repo}, submits the script with the fake
# sbatch (tests/fake_slurm.py, which only records it) and then runs it itself with bash.
#   <job>.py (fake_py, python-driven): the generated script runs under the interpreter the code's
#     environment() names, reading <job>.structure.json and writing <job>.out.json; MACE is never
#     imported in it.
#   <job>.json of fake_md or fake_mc: the code's own run_fake writes its output.
#   <job>.json of fake: <job>.out.json with the mark, the status, a notional energy (-1 eV per atom,
#     the rule of tests/fake_code.py's SCRIPT and of the devfakes' run_fake), the calculation and the
#     structure it was given as the final structure.
set -euo pipefail
cd "$(dirname "$0")"
JOB="{job_name}"
DECK="{deck}"
PYTHON="{python}"
REPO="{repo}"
case "$DECK" in
    *.py)
        "$PYTHON" "$DECK" "$JOB.structure.json" "$JOB.out.json"
        ;;
    *)
        "$PYTHON" -I - "$DECK" "$JOB.out.json" "$REPO" <<'PY'
import json
import sys

deck_path, out_path, repo = sys.argv[1:4]
with open(deck_path, encoding="utf-8") as fh:
    deck = json.load(fh)
code = deck["calc"]["code"]
if code in ("fake_md", "fake_mc"):
    sys.path.insert(0, repo)
    from importlib import import_module
    import_module("mace.codes.devfakes." + code).run_fake(deck_path)
    sys.exit(0)
structure = deck.get("structure") or {}
out = {"mace_fake_output": "fake", "status": "completed",
       "energy_ev": -1.0 * len(structure.get("numbers", [])),
       "calc": {"calc_type": deck["calc"]["calc_type"]},
       "final_structure": deck.get("structure")}
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(out, fh)
PY
        ;;
esac
