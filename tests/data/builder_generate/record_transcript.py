"""Record ``transcript.jsonl`` from the real MatterGen worker (run where ``mace build setup mattergen`` made the
environment, with MACE's own interpreter and the GPU chosen by ``MACE_GUI_GPU``):

    python tests/data/builder_generate/record_transcript.py tests/data/builder_generate/transcript.jsonl

It makes the requests ``tests/test_bld_generate.py`` part A makes, through ``mace.builder.generate`` with the worker
behind ``tee_worker.py``: the self-check and its description (the pins the tests' fake environment
carries), four structures from the base model (``BASE``) and two Li-O structures from the
chemical-system model (``CHEM``), each with its seed.
"""
import sys
import time
from pathlib import Path

from mace.builder import envs, generate

HERE = Path(__file__).resolve().parent
#: (values, seed) of each recorded run (test_bld_generate.py BASE and CHEM)
BASE = ({"mattergen.condition": "none", "mattergen.count": 4}, 7)
CHEM = ({"mattergen.condition": "chemical_system", "mattergen.elements": ("Li", "O"), "mattergen.guidance": 2.0,
         "mattergen.count": 2}, 3)


def main(out: str) -> int:
    if not envs.ready("mattergen"):
        print("the MatterGen environment is not set up (mace build setup mattergen)", file=sys.stderr)
        return 2
    real = [str(envs.python_of("mattergen")), "-I", str(envs.worker_path("mattergen"))]
    generate.WORKER_ARGV = [sys.executable, str(HERE / "tee_worker.py"), str(Path(out).resolve())] + real
    with envs.start("mattergen", generate.WORKER_ARGV) as w:     # the self-check on the GPU, then its numbers
        print(w.request({"op": "self_check"}).get("summary"))
        w.request({"op": "describe"})
    for values, seed in (BASE, CHEM):
        t0 = time.monotonic()
        got = list(generate.mattergen(None, values, seed=seed))
        print(f"{values['mattergen.condition']}: {[v['label'] for _, v in got]} in {time.monotonic() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
