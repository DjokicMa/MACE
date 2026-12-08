"""Record ``transcript.jsonl`` from the real PORMAKE worker (run where ``mace build setup pormake`` made the
environment, with MACE's own interpreter):

    python tests/data/builder_frameworks/record_transcript.py tests/data/builder_frameworks/transcript.jsonl

It runs the requests ``tests/test_bld_frameworks.py`` part A makes, through ``mace.builder.frameworks`` with the
worker behind ``tee_worker.py``: the topology tables, HKUST-1 (tbo, N10, N409), the four refused builds, the E41
swap and the recorded enumeration (``ENUM``).
"""
import sys
from pathlib import Path

from mace.builder import default_registry, envs, frameworks as fw
from mace.core.refusal import RefusedError

HERE = Path(__file__).resolve().parent
HKUST = {"framework.topology": "tbo", "framework.nodes": "N10, N409"}
REFUSED = ({"framework.topology": "tbo", "framework.nodes": "N10"},
           {"framework.topology": "tbo", "framework.nodes": "N409, N10"},
           {"framework.topology": "pcu", "framework.nodes": "N198"},
           {"framework.topology": "tbo", "framework.nodes": "N10, N99999"})
ENUM = {"framework.topologies": "pcu, cds",
        "framework.node_set": "N559, N628, N504, N533, N105, N106, N123, N5, N223, N4, N575, N448, N557, N3",
        "framework.edge_set": "E27, E44, E19, E38, none"}


def main(out: str) -> int:
    if not envs.ready("pormake"):
        print("the PORMAKE environment is not set up (mace build setup pormake)", file=sys.stderr)
        return 2
    real = [str(envs.python_of("pormake")), "-I", str(envs.worker_path("pormake"))]
    fw.WORKER_ARGV = [sys.executable, str(HERE / "tee_worker.py"), str(Path(out).resolve())] + real
    with envs.start("pormake", fw.WORKER_ARGV) as w:
        w.request({"op": "topologies"})
    reg = default_registry()
    hk = reg.run(reg.get("framework.build"), values=HKUST)
    print("HKUST-1:", hk.summary)
    for values in REFUSED:
        try:
            fw.build(None, values)
        except RefusedError as exc:
            print("refused:", exc.refusals[0].reason)
    sw = reg.run(reg.get("framework.swap_slot"), source=hk.structure,
                 values={"swap.slot": "edge:0-1", "swap.block": "E41"})
    print("swap:", sw.summary)
    n = sum(1 for _ in fw.enumerate(None, ENUM))
    print("enumerated:", n, "of", sum(1 for _ in fw.combinations(ENUM)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
