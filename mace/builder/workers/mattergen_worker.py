"""The MatterGen worker: a standalone script run in the MatterGen environment's interpreter (BUILDER BK5).

    python -I mattergen_worker.py

It never imports MACE (the environment has none) and imports only the standard library at module level; MatterGen
(MIT), torch and huggingface_hub are imported inside the functions. The model weights live in the environment's own
folder (``HF_HOME`` = ``<sys.prefix>/hf``), are downloaded by the self-check without a token
(``HF_HUB_DISABLE_IMPLICIT_TOKEN``, ``token=False``) and are read offline afterwards. MatterGen's structures are
built in memory; nothing is written outside the environment's folder (the weights, and the two files of
MatterGen's source its wheel lacks: ``SOURCE_FILES``).

Protocol 1: newline-delimited JSON on stdin and stdout. On start the worker prints
``{"op": "hello", "protocol": 1, "python": "3.12.2"}``; then one answer per request:

    {"op": "self_check"}  -> {"ok": true, "mattergen": "1.0.3", "summary": "...", "device": "cuda:0" | "none"}
                             (the checkpoints and ``SOURCE_FILES`` downloaded and their sha256 read;
                             with a GPU, the base model loaded and one structure sampled, each timed)
    {"op": "describe"}    -> {"ok": true, "mattergen", "torch", "cuda", "revision", "checkpoints": {name: {file:
                              sha256}}, "device", "load_seconds", "seconds_per_batch" (both null without a GPU),
                              "sample" (or null)}
    {"op": "generate", "n": k, "condition": "none" | "chemical_system", "elements": ["Li", "O"], "guidance": g,
     "seed": s, "device": "cuda:0"}
                          -> {"ok": true, "structures": [{"numbers", "positions", "cell"}, ...], "seconds",
                              "gpu_memory_mb" (torch's peak allocation on the device)}
    {"op": "quit"} or stdin EOF -> exit 0

A request that fails answers ``{"ok": false, "code": "no_gpu" | "error", "message": "..."}``. MatterGen prints its
configuration and progress, so file descriptor 1 is pointed at stderr (the worker's log) and the protocol has its
own copy of the real stdout.

Seeds: ``random``, NumPy (MatterGen draws the atom counts with ``np.random.choice``) and torch (the diffusion
sampler) are seeded with the request's seed before each batch. A GPU sample is still not reproducible bit for bit
across devices and versions, so MACE stores the result (replay ``stored``).
"""
import json
import os
import sys
import time

PROTOCOL = 1
MAX_LINE = 1024 * 1024
OUT = None          # the protocol stream: the original stdout (see claim_stdout)
REPO = "microsoft/mattergen"
#: the model revision and checkpoints (mace.builder.envs.MATTERGEN_REVISION / MATTERGEN_CHECKPOINTS; a test
#: keeps them equal)
REVISION = "5244495dd9a979ff71abc7548a0b14b9deb0069a"
CHECKPOINTS = ("mattergen_base", "chemical_system")
FILES = ("checkpoints/{name}/config.yaml", "checkpoints/{name}/checkpoints/last.ckpt")
#: two files of MatterGen 1.0.3 that its PyPI wheel lacks (it packs only .py files), from the v1.0.3 commit (MIT):
#: (path in the repository, where MatterGen reads it relative to site-packages, sha256). GemNet's scaling factors
#: (``gemnet/layers/scaling.py`` reads them) and the default sampling configuration
#: (``common/utils/globals.py``: ``DEFAULT_SAMPLING_CONFIG_PATH`` = ``<site-packages>/sampling_conf``)
SOURCE_URL = "https://raw.githubusercontent.com/microsoft/mattergen/842ffe735f7d06cec89d56aa23d9f001e1124b30/"
SOURCE_FILES = (
    ("mattergen/common/gemnet/gemnet-dT.json", "mattergen/common/gemnet/gemnet-dT.json",
     "867604ed6a605649241cd94d9604f25226fb1e362f332b7d1a9ae40d3f747e90"),
    ("sampling_conf/default.yaml", "sampling_conf/default.yaml",
     "88832cc2d18d3ad52a699d4d75b40b9b170cbc1064431b30d76bc2d7db1f025f"),
)
#: which checkpoint serves which condition
MODEL = {"none": "mattergen_base", "chemical_system": "chemical_system"}
STATE = {"generators": {}, "check": None}


def claim_stdout():
    """Keep the real stdout for the protocol only: file descriptor 1 and sys.stdout point at stderr."""
    global OUT
    OUT = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr


def send(obj):
    OUT.write(json.dumps(obj) + "\n")
    OUT.flush()


def hub_environment():
    """The weights in the environment's folder, no token sent, no telemetry, no progress bars on the protocol."""
    os.environ["HF_HOME"] = os.path.join(sys.prefix, "hf")
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ.pop("HF_TOKEN", None)
    os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
    os.environ["WANDB_MODE"] = "disabled"


class NoGpu(Exception):
    pass


def _version(dist):
    from importlib import metadata
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return "unknown"


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name, offline):
    """The checkpoint folder of ``name`` (``checkpoints/<name>``) at ``REVISION``; downloaded unless ``offline``."""
    from huggingface_hub import hf_hub_download
    paths = [hf_hub_download(REPO, f.format(name=name), revision=REVISION, token=False, local_files_only=offline)
             for f in FILES]
    return os.path.dirname(paths[0]), paths


def _site_packages():
    """The folder that holds the installed ``mattergen`` package (found without importing it)."""
    import importlib.util
    spec = importlib.util.find_spec("mattergen")
    return os.path.dirname(list(spec.submodule_search_locations)[0])


def complete_install():
    """``SOURCE_FILES`` where MatterGen reads them, each downloaded once from the v1.0.3 commit and checked against
    its sha256 (no account; a plain user agent). Returns ``{path in the repository: sha256}``."""
    import hashlib
    import urllib.request
    out = {}
    for rel, dest, sha in SOURCE_FILES:
        path = os.path.join(_site_packages(), dest)
        if not (os.path.isfile(path) and _sha256(path) == sha):
            req = urllib.request.Request(SOURCE_URL + rel, headers={"User-Agent": "mace-builder"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError("MatterGen's %s does not have the expected sha256" % rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path + ".part", "wb") as fh:
                fh.write(data)
            os.replace(path + ".part", path)
        out[rel] = sha
    return out


def generator(cond):
    """One MatterGen ``CrystalGenerator`` per checkpoint, loaded once (the element mask as ``mattergen-generate``
    sets it)."""
    gen = STATE["generators"].get(cond)
    if gen is not None:
        return gen
    from pathlib import Path
    from mattergen.common.utils.data_classes import MatterGenCheckpointInfo
    from mattergen.generator import CrystalGenerator
    folder, _ = fetch(MODEL[cond], offline=True)
    overrides = ["++lightning_module.diffusion_module.model.element_mask_func={_target_:"
                 "'mattergen.denoiser.mask_disallowed_elements',_partial_:True}"]
    info = MatterGenCheckpointInfo(model_path=Path(folder).resolve(), load_epoch="last", config_overrides=overrides)
    gen = CrystalGenerator(checkpoint_info=info, batch_size=1, num_batches=1, record_trajectories=False)
    STATE["generators"][cond] = gen
    return gen


def _seed(seed):
    import random
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sample(n, cond, elements, guidance, seed, device):
    """``n`` structures (MatterGen's own sampling loop, in memory: ``draw_samples_from_sampler`` without an
    output folder)."""
    import torch
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise NoGpu("torch sees no CUDA device (CUDA_VISIBLE_DEVICES=%r)" % os.environ.get("CUDA_VISIBLE_DEVICES"))
    from hydra.utils import instantiate
    from mattergen.generator import draw_samples_from_sampler
    gen = generator(cond)
    gen.properties_to_condition_on = {"chemical_system": "-".join(elements)} if cond == "chemical_system" else {}
    gen.diffusion_guidance_factor = float(guidance)
    _seed(int(seed))
    cfg = gen.load_sampling_config(batch_size=int(n), num_batches=1)
    loader = gen.get_condition_loader(cfg)
    sampler = instantiate(cfg.sampler_partial)(pl_module=gen.model)
    t0 = time.monotonic()
    structures = draw_samples_from_sampler(sampler=sampler, condition_loader=loader,
                                           properties_to_condition_on=gen.properties_to_condition_on,
                                           output_path=None, cfg=gen.cfg, record_trajectories=False)
    seconds = time.monotonic() - t0
    out = []
    for s in structures[:int(n)]:
        out.append({"numbers": [int(site.specie.Z) for site in s],
                    "positions": [[float(x) for x in site.coords] for site in s],
                    "cell": [[float(x) for x in row] for row in s.lattice.matrix]})
    return out, seconds


def self_check():
    """The checkpoints downloaded and hashed; with a visible GPU the base model loaded and one batch of one
    structure sampled, each timed (a batch takes about as long for one structure as for a few: the sampler's
    1,000 steps)."""
    import torch
    sums = {"source": complete_install()}
    for name in CHECKPOINTS:
        _, paths = fetch(name, offline=False)
        sums[name] = {FILES[i].format(name=name): _sha256(p) for i, p in enumerate(paths)}
    check = {"checkpoints": sums, "device": "none", "load_seconds": None, "seconds_per_batch": None, "sample": None}
    if torch.cuda.is_available():
        t0 = time.monotonic()
        generator("none").model
        load = time.monotonic() - t0
        out, seconds = sample(1, "none", [], 0.0, 0, "cuda:0")
        check.update(device="cuda:0", load_seconds=load, seconds_per_batch=seconds, sample=out[0])
        what = ("mattergen_base loaded on cuda:0 (%s) in %.0f s, one structure sampled in %.0f s, %d atoms"
                % (torch.cuda.get_device_name(0), load, seconds, len(out[0]["numbers"])))
    else:
        import mattergen.generator  # noqa: F401  (the import check without a GPU)
        what = "imports checked; no GPU visible, so no structure was made"
    STATE["check"] = check
    return {"ok": True, "mattergen": _version("mattergen"), "device": check["device"],
            "summary": "MatterGen %s: checkpoints %s downloaded; %s" % (_version("mattergen"), ", ".join(CHECKPOINTS),
                                                                         what)}


def describe():
    import torch
    check = STATE["check"] or {}
    return {"ok": True, "mattergen": _version("mattergen"), "torch": torch.__version__, "cuda": torch.version.cuda,
            "revision": REVISION, "checkpoints": check.get("checkpoints"), "device": check.get("device"),
            "load_seconds": check.get("load_seconds"), "seconds_per_batch": check.get("seconds_per_batch"),
            "sample": check.get("sample")}


def generate(msg):
    cond = str(msg.get("condition") or "none")
    if cond not in MODEL:
        return {"ok": False, "code": "error", "message": "unknown condition %r" % cond}
    os.environ["HF_HUB_OFFLINE"] = "1"
    out, seconds = sample(int(msg.get("n") or 1), cond, [str(e) for e in msg.get("elements") or []],
                          float(msg.get("guidance") or 0.0), int(msg.get("seed") or 0),
                          str(msg.get("device") or "cuda:0"))
    import torch
    peak = torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else 0.0
    return {"ok": True, "structures": out, "seconds": seconds, "gpu_memory_mb": round(peak)}


def answer(line):
    """(reply dict or None, quit?)"""
    try:
        msg = json.loads(line)
    except ValueError:
        return {"ok": False, "code": "error", "message": "not JSON"}, False
    op = msg.get("op") if isinstance(msg, dict) else None
    if op == "quit":
        return None, True
    try:
        if op == "self_check":
            return self_check(), False
        if op == "describe":
            return describe(), False
        if op == "generate":
            return generate(msg), False
        return {"ok": False, "code": "error", "message": "unknown op %r" % op}, False
    except NoGpu as exc:
        return {"ok": False, "code": "no_gpu", "message": str(exc)}, False
    except Exception as exc:  # boundary: one failed request is its answer; the worker serves the next one
        return {"ok": False, "code": "error",
                "message": (type(exc).__name__ + ": " + str(exc)).splitlines()[0][:300]}, False


def main():
    claim_stdout()
    hub_environment()
    send({"op": "hello", "protocol": PROTOCOL, "python": "%d.%d.%d" % sys.version_info[:3]})
    for line in sys.stdin:
        if len(line) > MAX_LINE:
            send({"ok": False, "code": "error", "message": "line too long"})
            continue
        if not line.strip():
            continue
        rep, quit_ = answer(line)
        if quit_:
            break
        send(rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
