"""The LAMMPS job script: submitlammps.sh on the shared prelude.sh (contracts/LAMMPS.md L12 LK32, LK33, LC6,
LC7, PLX-4, PLX-25; CODES §14 K1-K5; PL-E).

The blocks in order for the CPU and the GPU variant on the built-in site and on QE's fixture site (no purge, a
Python module list, srun); the modules around the launch; the prelude blocks as twins of CRYSTAL's template
lines; the K3 grep; the GPU device from [lammps] gpu_device and never a literal; the GPU variant chosen by
``gpus``; the resource precedence; the copy-back and the explicit-path removal; ``local_run.add_scratch`` on
a LAMMPS script; CRYSTAL's and QE's rendered scripts unchanged by a LAMMPS table; the backend's run-time
facets; a default site file imports no LAMMPS module.
"""
import re
import subprocess
import sys

import pytest

from conftest import REPO_ROOT
from test_submitqe_template import FIXTURE_SITE, BASE_SITE, _crystal_renders, bash_n, index_of
from test_submitqe_template import render as qe_render

from mace import codes
from mace.submission import generator_run, local_run, site

SUB = REPO_ROOT / "mace" / "submission"
TEMPLATE = SUB / "submitlammps.sh"
PRELUDE = SUB / "prelude.sh"
CRYSTAL_TEMPLATE = SUB / "submitcrystal23.sh"
# the built-in modules of LK33 (contracts/LAMMPS.md:433-434): the CPU build (PL.md:22) and the KOKKOS-CUDA
# build ([PL-HP1]: PL-HP1 confirms the name on HPCC)
CPU_MODULE = "LAMMPS/2Aug2023_update2-foss-2023a-kokkos"
GPU_MODULE = "LAMMPS/2Aug2023_update2-foss-2023a-kokkos-CUDA-12.1.1"
NOT_RUNNING = "Not running LAMMPS: its input could not be staged."      # LC7's @NOT_RUNNING@ (LAMMPS.md:557)

# [resources.lammps.MD] gpus = 2 and no ntasks: the GPU variant on 2 tasks (LK33: "ntasks = gpus unless set")
GPU_SITE = """\
[resources.lammps.MD]
gpus = 2
"""
# every LAMMPS key of LK33 set to a value other than its built-in one
LAMMPS_TABLES = """\
[lammps]
threads = 4
kokkos_cpu = true
gpu_device = 1
lmp = "lmp_mpi"
[modules]
lammps = ["LAMMPS/29Aug2024-foss-2023b-kokkos"]
lammps_gpu = ["CUDA/12.4.0", "LAMMPS/29Aug2024-foss-2023b-kokkos-CUDA-12.4.0"]
[resources.lammps]
mem_per_cpu = "3G"
[resources.lammps.MD]
gpus = 4
ntasks = 8
"""
# the precedence fixture (LK33 :440): [resources.lammps.<KIND>] > [resources.lammps] > [resources.<KIND>] >
# [resources] > the built-ins; each value differs from every other level's
PRECEDENCE_SITE = """\
[resources]
ntasks = 12
nodes = 2
mem_per_cpu = "1G"
walltime = "02:00:00"
[resources.OPT]
ntasks = 10
mem_per_cpu = "3G"
[resources.lammps]
mem_per_cpu = "5G"
[resources.lammps.OPT]
walltime = "06:00:00"
"""


def _env(tmp_path, site_text=None):
    env = {"MACE_HOME": str(REPO_ROOT), "HOME": str(tmp_path), "PATH": "/usr/bin:/bin"}
    if site_text is None:
        env["MACE_SITE_CONFIG"] = "none"
    else:
        p = tmp_path / f"site-{abs(hash(site_text)) % 10 ** 6}.toml"
        p.write_text(site_text)
        env["MACE_SITE_CONFIG"] = str(p)
    return env


def render(tmp_path, site_text=None, calc_type="SP", gen_env=None, job="job"):
    """(generator text, job script text) of a LAMMPS ``calc_type`` job on the site ``site_text`` (None:
    built-in), with the generation-time inputs ``runtime.site_generation_env`` gives (or ``gen_env``)."""
    from mace.codes.lammps import runtime
    env = _env(tmp_path, site_text)
    conf = site.load(env)
    text = site.expand_prelude(TEMPLATE.read_text(), generator=TEMPLATE, env=env)
    text, _, notes = site.customize_generator_text(text, "scf", conf, None, calc_type=calc_type, code="lammps")
    assert notes == []
    if gen_env is None:
        size = site.code_job_size(conf, codes.get("lammps"), "scf", calc_type)
        gen_env = runtime.site_generation_env(conf, size)
    work = tmp_path / f"gen-{calc_type}-{abs(hash((site_text, tuple(sorted(gen_env.items()))))) % 10 ** 8}"
    work.mkdir()
    gen = work / "gen.sh"
    gen.write_text(text)
    r = generator_run.run_script_generator(gen, job, work, env={**env, **gen_env})
    assert r.returncode == 0, r.stderr
    return text, (work / f"{job}.sh").read_text()


LAUNCH = 'lmp $MACE_LMP_FLAGS -in "$JOB.lmp" -log "$JOB.log" > "$JOB.screen" 2>&1'
# the first line of each block of LK32 (as LC7 supersedes it) in the rendered job script
BLOCK_STARTS = (
    ("1 header", lambda l: l == "#SBATCH -J job"),
    ("2 JOB/DIR", lambda l: l == "export scratch=$SCRATCH/lammps"),
    ("3 modules", lambda l: l.startswith("module load LAMMPS/")),
    ("4 install pin", lambda l: l.startswith("# MACE INSTALL. bash --login")),
    ("5 scratch guard", lambda l: l.startswith("# SCRATCH GUARD.")),
    ("6 run directory", lambda l: l.startswith('MACE_RUN="$scratch/$JOB/run-')),
    ("6 launch", lambda l: l.endswith(LAUNCH)),
    ("6 copy-back", lambda l: l.startswith("# COPY BACK AND CLEANUP.")),
    ("7 local run", lambda l: l.startswith("# LOCAL RUN.")),
    ("8 callback modules", lambda l: l.startswith("# CALLBACK MODULES.")),
    ("9 callback", lambda l: l.startswith("# First check if MACE_HOME")),
    ("10 marker", lambda l: l.startswith("# MACE-generated; cksum")),
)
GPU_BLOCK = ("5 GPU device", lambda l: l.startswith("# GPU DEVICE."))


@pytest.mark.parametrize("variant", ["cpu", "gpu"])
@pytest.mark.parametrize("site_text", [None, FIXTURE_SITE], ids=["builtin", "fixture"])
def test_the_blocks_in_order_and_the_modules_around_the_launch(tmp_path, site_text, variant):
    gpu = variant == "gpu"
    text = (site_text or "") + (GPU_SITE if gpu else "")
    gen, job = render(tmp_path, text or None, calc_type="MD" if gpu else "SP")
    bash_n(gen, tmp_path, "gen.sh")
    bash_n(job, tmp_path, "job.sh")
    lines = job.split("\n")
    starts = list(BLOCK_STARTS)
    if gpu:
        starts.insert(5, GPU_BLOCK)
    at = [index_of(lines, pred, name) for name, pred in starts]
    assert at == sorted(at) and len(set(at)) == len(starts), list(zip([n for n, _ in starts], at))
    assert not any(GPU_BLOCK[1](l) for l in lines) or gpu
    launch = next(i for (name, _), i in zip(starts, at) if name == "6 launch")
    loads = [i for i, l in enumerate(lines) if l.startswith("module load LAMMPS")]
    assert len(loads) == 1 and loads[0] < launch
    assert lines[loads[0]] == f"module load {GPU_MODULE if gpu else CPU_MODULE}"
    assert not any(l.startswith("module load Python") for l in lines[:launch])
    purge = "module purge" if site_text is None else site.PURGE_COMMENT
    python = list(site.DEFAULTS["python"]) if site_text is None else \
        ["Python/3.12.3-GCCcore-13.3.0", "SciPy-bundle/2024.05-gfbf-2024a"]
    assert lines[:launch].count(purge) == 1                    # block 3's purge (the PURGE_LINE rule)
    after = lines[launch:]
    p = index_of(after, lambda l: l == purge, "purge")
    py = [after.index(f"module load {m}") for m in python]
    q = index_of(after, lambda l: 'python "$QUEUE_MANAGER"' in l, "callback")
    assert p < min(py) and max(py) < q
    # LK32 block 6 flags (doc Speed_kokkos): none on the CPU, -k on g <gpus> -sf kk on the GPU
    assert ('MACE_LMP_FLAGS="-k on g 2 -sf kk"' if gpu else 'MACE_LMP_FLAGS=""') in lines
    assert ("#SBATCH --gpus=2" in lines) is gpu
    if gpu:
        assert "#SBATCH --ntasks=2" in lines                   # ntasks = gpus unless set (LK33)
    if site_text is not None:     # [mpi] launcher = "srun": mpirun only under mace run
        assert any(l == f'  srun --mpi=pmix {LAUNCH}' for l in lines)
        assert any(l == f'  mpirun -n "$SLURM_NTASKS" {LAUNCH}' for l in lines)
    else:
        assert f'mpirun -n "$SLURM_NTASKS" {LAUNCH}' in lines
    assert "-screen none" not in job                           # LC6


def _contiguous(lines, block):
    return any(lines[i:i + len(block)] == block for i in range(len(lines) - len(block) + 1))


def test_prelude_blocks_are_twins_of_the_crystal_template_lines(tmp_path):
    """Blocks 4, 7, 9, 10 equal submitcrystal23.sh:50-79, :485-492, :494-563 (the last line without the
    generator's ``' >> $1.sh``, PLX-25), :564-570; the scratch guard equals :81-134 after .out -> .log and the
    sentence of :132 -> LC7's (ranges re-measured after the SciPy-bundle line and the callback pre-check,
    each pinned by its first line)."""
    crys = CRYSTAL_TEMPLATE.read_text().split("\n")
    rng = lambda a, b: crys[a - 1:b]
    assert crys[49].startswith("# MACE INSTALL PIN") and crys[80].startswith("# SCRATCH GUARD.")
    assert crys[484].startswith("# LOCAL RUN.") and crys[493].startswith("# CALLBACK PRE-CHECK.")
    assert crys[563].startswith("# MACE MARKER") and crys[562] == "fi' >> $1.sh"
    sentence = "Not running CRYSTAL: it would read an empty INPUT."
    assert sentence in crys[131]
    gen = site.expand_prelude(TEMPLATE.read_text(), generator=TEMPLATE).split("\n")
    assert _contiguous(gen, rng(50, 79))
    assert _contiguous(gen, rng(485, 492))
    assert _contiguous(gen, rng(494, 562) + ["fi", "' >> $1.sh"])
    assert _contiguous(gen, rng(564, 570))
    guard = [l.replace("$JOB.out", "$JOB.log").replace(sentence, NOT_RUNNING) for l in rng(81, 134)]
    assert _contiguous(gen, guard)
    _, job = render(tmp_path)
    assert _contiguous(job.split("\n"), guard)              # the guard reaches the job script as written
    # the guard carries the first --scratch anchor; this template the second (P5-D)
    assert local_run.has_scratch_anchors("\n".join(gen))


def test_k3_reads_only_the_mapped_slurm_variables(tmp_path):
    """K3 (CODES §14; LK32): only $SLURM_SUBMIT_DIR, $SLURM_JOB_ID, $SLURM_NTASKS (and $SLURM_CPUS_PER_TASK in
    the srun form) of the mapped list, and MACE_LOCAL_RUN; no $PBS_ read."""
    mapped = {"SUBMIT_DIR", "JOB_ID", "NTASKS", "CPUS_PER_TASK"}
    texts = [render(tmp_path, s, calc_type=k)[1] for s, k in ((None, "SP"), (FIXTURE_SITE, "SP"),
                                                             (FIXTURE_SITE + GPU_SITE, "MD"), (LAMMPS_TABLES, "MD"))]
    for text in texts + [TEMPLATE.read_text(), PRELUDE.read_text()]:
        assert set(re.findall(r"\$\{?SLURM_([A-Z_]+)", text)) <= mapped
        assert "$PBS_" not in text and "${PBS_" not in text
        assert set(re.findall(r"\$\{?(MACE_LOCAL_[A-Z_]+)", text)) <= {"MACE_LOCAL_RUN"}
    for text in texts:            # the generation-time inputs are baked: the job itself reads none of them
        assert "MACE_LAMMPS_" not in text


def _device(job: str, local: bool) -> str:
    """CUDA_VISIBLE_DEVICES after the job script's GPU DEVICE line runs in bash (``MACE_LOCAL_RUN`` set or not)."""
    line = next(l for l in job.split("\n") if "CUDA_VISIBLE_DEVICES" in l and l.startswith("if "))
    env = {"PATH": "/usr/bin:/bin", **({"MACE_LOCAL_RUN": "1"} if local else {})}
    r = subprocess.run(["bash", "-c", line + '\necho "${CUDA_VISIBLE_DEVICES-unset}"'], env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def test_the_gpu_device_comes_from_the_setting_never_a_literal(tmp_path):
    """Decision 48 ("exactly default is 0 but use 1 on this machine only"), K5, LK32 block 5: the template has no
    device literal; [lammps] gpu_device = 1 exports 1 under mace run, no setting 0; under SLURM nothing."""
    assert "CUDA_VISIBLE_DEVICES=1" not in TEMPLATE.read_text()
    assert "CUDA_VISIBLE_DEVICES=0" not in TEMPLATE.read_text()
    _, default = render(tmp_path, GPU_SITE, calc_type="MD")
    _, one = render(tmp_path, GPU_SITE + "[lammps]\ngpu_device = 1\n", calc_type="MD")
    assert 'if [ -n "${MACE_LOCAL_RUN:-}" ]; then export CUDA_VISIBLE_DEVICES=0; fi' in default.split("\n")
    assert _device(default, local=True) == "0" and _device(one, local=True) == "1"
    assert _device(one, local=False) == "unset"               # under SLURM the scheduler assigns the GPUs
    _, cpu = render(tmp_path, "[lammps]\ngpu_device = 1\n", calc_type="SP")
    assert "CUDA_VISIBLE_DEVICES" not in cpu                  # the CPU variant has no GPU DEVICE block


def test_gpus_select_the_gpu_variant(tmp_path):
    """LK33: gpus >= 1 in [resources.lammps.MD] selects the GPU module ([modules] lammps_gpu), the flags
    -k on g <g> -sf kk (doc Speed_kokkos) and the #SBATCH --gpus=<g> header; ntasks = gpus unless set. The
    LAMMPS_TABLES fixture sets gpus 4 with ntasks 8, so --ntasks stays 8; its CPU-variant SP job gets
    [lammps] kokkos_cpu's -k on t <threads> -sf kk with threads 4."""
    _, md = render(tmp_path, LAMMPS_TABLES, calc_type="MD")
    lines = md.split("\n")
    for line in ("#SBATCH --gpus=4", "#SBATCH --ntasks=8", "#SBATCH --cpus-per-task=4", "#SBATCH --mem-per-cpu=3G",
                 "module load CUDA/12.4.0", "module load LAMMPS/29Aug2024-foss-2023b-kokkos-CUDA-12.4.0",
                 'MACE_LMP_FLAGS="-k on g 4 -sf kk"', "export OMP_NUM_THREADS=4",
                 'if [ -n "${MACE_LOCAL_RUN:-}" ]; then export CUDA_VISIBLE_DEVICES=1; fi'):
        assert line in lines, line
    assert not any(l.startswith("module load LAMMPS/29Aug2024-foss-2023b-kokkos") and "CUDA" not in l for l in lines)
    assert any(l.startswith('mpirun -n "$SLURM_NTASKS" "lmp_mpi" $MACE_LMP_FLAGS') for l in lines)
    _, sp = render(tmp_path, LAMMPS_TABLES, calc_type="SP")
    lines = sp.split("\n")
    for line in ("module load LAMMPS/29Aug2024-foss-2023b-kokkos", 'MACE_LMP_FLAGS="-k on t 4 -sf kk"',
                 "#SBATCH --ntasks=8", "#SBATCH --cpus-per-task=4"):
        assert line in lines, line
    assert not any("--gpus" in l or "CUDA" in l for l in lines)
    # [lammps] bin_dir without module lists: no module line, lmp from that folder
    _, bare = render(tmp_path, GPU_SITE + '[lammps]\nbin_dir = "/opt/lammps/bin"\n', calc_type="MD")
    assert not any(l.startswith("module load LAMMPS") for l in bare.split("\n"))
    assert any(l.startswith('mpirun -n "$SLURM_NTASKS" "/opt/lammps/bin/lmp" $MACE_LMP_FLAGS') for l in
               bare.split("\n"))
    _, bare = render(tmp_path, '[lammps]\nbin_dir = "/opt/lammps/bin"\n', calc_type="SP")
    assert "# MACE: no lammps module (lammps from [lammps] bin_dir of the site settings)" in bare.split("\n")
    assert not any(l.startswith("module load LAMMPS") for l in bare.split("\n"))


def test_resource_precedence_reaches_the_sbatch_lines(tmp_path):
    """LK33 :440 precedence [resources.lammps.<KIND>] > [resources.lammps] > [resources.<KIND>] > [resources] >
    the built-ins, each value of PRECEDENCE_SITE in the rendered #SBATCH lines (PLX-4's golden). Built-ins
    (LK33 :438): SP/OPT 8 tasks, 1 node, 1 CPU, 2G per CPU, 04:00:00; MD 16 tasks, 2G, 1-00:00:00."""
    _, builtin = render(tmp_path, None, calc_type="SP")
    for line in ("#SBATCH --ntasks=8", "#SBATCH -N 1", "#SBATCH --cpus-per-task=1", "#SBATCH --mem-per-cpu=2G",
                 "#SBATCH -t 04:00:00"):
        assert line in builtin.split("\n"), line
    _, md = render(tmp_path, None, calc_type="MD")
    for line in ("#SBATCH --ntasks=16", "#SBATCH --mem-per-cpu=2G", "#SBATCH -t 1-00:00:00"):
        assert line in md.split("\n"), line
    _, opt = render(tmp_path, PRECEDENCE_SITE, calc_type="OPT")
    for line in ("#SBATCH -t 06:00:00",           # [resources.lammps.OPT] over [resources]'s 02:00:00
                 "#SBATCH --mem-per-cpu=5G",      # [resources.lammps] over [resources.OPT]'s 3G
                 "#SBATCH --ntasks=10",           # [resources.OPT] over [resources]'s 12
                 "#SBATCH -N 2"):                 # [resources] over the built-in 1
        assert line in opt.split("\n"), line
    _, sp = render(tmp_path, PRECEDENCE_SITE, calc_type="SP")
    for line in ("#SBATCH -t 02:00:00", "#SBATCH --mem-per-cpu=5G", "#SBATCH --ntasks=12", "#SBATCH -N 2"):
        assert line in sp.split("\n"), line
    _, account = render(tmp_path, BASE_SITE, calc_type="SP")
    assert "#SBATCH -A chem_lab" in account.split("\n") and "#SBATCH -p short" in account.split("\n")


def test_copy_back_and_the_explicit_path_removal(tmp_path):
    """LC7: the run directory under $scratch/$JOB, $JOB.lmp and $JOB.data copied in, .log, .screen, .lammpstrj,
    _final.lammpstrj and _final.data copied back, the count line, the removal by its explicit path; no wildcard
    rm and no pkill -f (LK4's file list)."""
    _, job = render(tmp_path)
    lines = job.split("\n")
    assert 'MACE_RUN="$scratch/$JOB/run-${SLURM_JOB_ID:-local-$$}"' in lines
    assert 'echo "$MACE_RUN" > "$DIR/.$JOB.scratch"' in lines
    assert 'if ! cp "$DIR/$JOB.lmp" "$DIR/$JOB.data" "$MACE_RUN/"; then' in lines
    copy = index_of(lines, lambda l: l.startswith("for MACE_F in "), "copy-back")
    assert lines[copy] == ('for MACE_F in "$JOB.log" "$JOB.screen" "$JOB.lammpstrj" "${JOB}_final.lammpstrj" '
                           '"${JOB}_final.data"; do')
    assert '  echo "MACE: $MACE_N files in $MACE_RUN" >> "$DIR/$JOB.log"' in lines
    assert [l.strip() for l in lines].count('rm -rf "$MACE_RUN"') == 2    # a staging failure; the end of the run
    for text in (job, TEMPLATE.read_text()):
        assert "pkill -f" not in text
        for l in text.split("\n"):
            if re.search(r"\brm\b", l):
                assert "*" not in l, l


def test_add_scratch_on_a_lammps_script(tmp_path):
    """P5-D's --scratch insertion works on a rendered LAMMPS script; the chosen-directory cleanup reads the .log
    for LAMMPS's normal end (L11 COMPLETED, 'Total wall time:')."""
    from mace.codes.lammps import runtime
    _, job = render(tmp_path)
    script = tmp_path / "job.sh"
    script.write_text(job)
    chosen = str(tmp_path / "chosen")
    local_run.add_scratch(script, chosen, out=".log", finished=runtime.NORMAL_END)
    text = script.read_text()
    assert local_run.carries_scratch(text, chosen)
    assert '  if grep -q "Total wall time:" "$DIR/$JOB.log" 2>/dev/null; then' in text.split("\n")
    assert "$DIR/$JOB.out" not in text and "EEEEEEEEEE" not in text
    bash_n(text, tmp_path, "scratch.sh")


def test_generation_time_inputs_are_checked(tmp_path):
    from mace.codes.lammps import runtime
    assert runtime.generation_env(runtime.default_resources("scf", "MD")) == {
        "MACE_LAMMPS_GPUS": "0", "MACE_LAMMPS_GPU_DEVICE": "0", "MACE_LAMMPS_GPU_MODULES": GPU_MODULE,
        "MACE_LAMMPS_KOKKOS_THREADS": "0", "MACE_LAMMPS_GPU_TYPE": ""}       # [lammps] gpu_type unset: any type
    for bad in ({"gpus": -1}, {"gpus": 65}, {"gpus": True}):     # gpus 0 to 64 (brief PL-E §1.3 (a))
        with pytest.raises(ValueError):
            runtime.generation_env(bad)
    for kw in ({"gpu_device": -1}, {"kokkos_threads": -2}, {"gpu_modules": ["a b"]}, {"gpu_modules": ["x;y"]}):
        with pytest.raises(ValueError):
            runtime.generation_env({"gpus": 1}, **kw)
    gen = site.expand_prelude(TEMPLATE.read_text(), generator=TEMPLATE)
    work = tmp_path / "bad"
    work.mkdir()
    (work / "gen.sh").write_text(gen)
    for name, value in (("MACE_LAMMPS_GPUS", "x"), ("MACE_LAMMPS_GPU_DEVICE", "01"),
                        ("MACE_LAMMPS_KOKKOS_THREADS", "-1"), ("MACE_LAMMPS_GPU_MODULES", "a;b")):
        r = generator_run.run_script_generator(work / "gen.sh", "job", work, env={"PATH": "/usr/bin:/bin",
                                                                                   name: value})
        assert r.returncode != 0 and name in r.stderr


def test_shell_files_are_executable_and_parse():
    assert TEMPLATE.stat().st_mode & 0o111
    assert subprocess.run(["bash", "-n", str(TEMPLATE)]).returncode == 0


def test_crystal_and_qe_renders_unchanged_by_a_lammps_table(tmp_path):
    """K1: LAMMPS tables in the site file change no CRYSTAL or QE job script line; site.KNOWN keeps no LAMMPS
    key (golden item 10's site_known)."""
    for d in ("a", "b", "c", "d"):
        (tmp_path / d).mkdir()
    _, plain = _crystal_renders(_env(tmp_path / "a", BASE_SITE))
    conf, with_lammps = _crystal_renders(_env(tmp_path / "b", BASE_SITE + LAMMPS_TABLES))
    assert with_lammps == plain
    assert not any("unknown keys" in w for w in conf.warnings), conf.warnings
    assert conf.res_raw["lammps.MD"] == {"gpus": 4, "ntasks": 8}
    assert qe_render(tmp_path / "c", BASE_SITE)[1] == qe_render(tmp_path / "d", BASE_SITE + LAMMPS_TABLES)[1]
    assert "lammps" not in site.KNOWN
    assert not {"lammps", "lammps_gpu"} & site.KNOWN["modules"] and "lammps" not in site.KNOWN["resources"]


def test_gpus_only_in_a_code_level_of_a_code_with_gpus(tmp_path):
    """[resources] and CRYSTAL's levels take no gpus (an unknown key, as before); [resources.qe.MD] stays unknown
    (QE runs no MD); [resources.lammps.MD] is LAMMPS's own kind."""
    env = _env(tmp_path, "[resources]\ngpus = 1\n[resources.OPT]\ngpus = 1\n[resources.qe.MD]\nntasks = 4\n"
                         "[resources.lammps.MD]\nntasks = 4\n")
    conf = site.load(env)
    warning = next(w for w in conf.warnings if "unknown keys" in w)
    for key in ("resources.gpus", "resources.OPT.gpus", "resources.qe.MD"):
        assert key in warning, warning
    assert "resources.lammps.MD" not in warning and conf.res_raw["lammps.MD"] == {"ntasks": 4}
    # REV-W18 finding 6: the warned gpus is not applied either; a LAMMPS SP or OPT job stays a CPU job of the
    # built-in 8 tasks (LK33, contracts/LAMMPS.md:438: SP/OPT ntasks 8, gpus 0)
    for calc_type in ("SP", "OPT"):
        size = site.code_job_size(conf, codes.get("lammps"), "scf", calc_type)
        assert (size["gpus"], size["ntasks"]) == (0, 8), (calc_type, size)
    _, sp = render(tmp_path, "[resources]\ngpus = 1\n[resources.SP]\ngpus = 1\n", calc_type="SP")
    assert not any("--gpus" in l or "CUDA" in l or "-k on g" in l for l in sp.split("\n"))
    # a QE job size never takes gpus: QE's runtime has no GPU device
    conf = site.load(_env(tmp_path, "[resources.qe]\ngpus = 2\n"))
    size = site.code_job_size(conf, codes.get("qe"), "scf", "SP")
    assert "gpus" not in size and size["ntasks"] == 32      # QE's built-in (QE.md Q15)
    # REV-W18 finding 22: and the loader says so, as `mace site set resources.qe.gpus` refuses it
    # (site_edit._level_keys); LAMMPS's levels keep gpus
    conf = site.load(_env(tmp_path, "[resources.qe]\ngpus = 2\n[resources.qe.SP]\ngpus = 2\nntasks = 16\n"
                                    "[resources.lammps]\ngpus = 1\n"))
    warning = next(w for w in conf.warnings if "unknown keys" in w)
    assert "resources.qe.gpus" in warning and "resources.qe.SP.gpus" in warning, warning
    assert "resources.lammps" not in warning, warning
    assert "gpus" not in conf.res_raw.get("qe", {}) and conf.res_raw["qe.SP"] == {"ntasks": 16}
    assert conf.res_raw["lammps"] == {"gpus": 1}


def test_a_generic_ntasks_keeps_one_task_per_gpu(tmp_path):
    """REV-W18 finding 23, LK33 (contracts/LAMMPS.md:438 "gpus >= 1 selects the GPU variant, with ntasks = gpus
    unless set"): only LAMMPS's own levels ([resources.lammps], [resources.lammps.<KIND>]) set the ntasks of a
    GPU job; a [resources] or [resources.<TYPE>] ntasks, sized for CPU jobs, keeps one task per GPU."""
    lammps = codes.get("lammps")
    base = "[resources]\nntasks = 32\n[resources.SP]\nntasks = 24\n[resources.lammps]\ngpus = 2\n"

    def size(text, calc_type="SP"):
        v = site.code_job_size(site.load(_env(tmp_path, text)), lammps, "scf", calc_type)
        return v["gpus"], v["ntasks"]

    assert size(base) == (2, 2)
    assert size(base, "OPT") == (2, 2)
    assert size(base + "ntasks = 6\n") == (2, 6)                        # [resources.lammps] ntasks
    assert size(base + "[resources.lammps.SP]\nntasks = 4\n") == (2, 4)
    # no GPUs: the generic levels' ntasks, as before
    assert size("[resources]\nntasks = 32\n[resources.SP]\nntasks = 24\n") == (0, 24)
    assert size("[resources]\nntasks = 32\n", "OPT") == (0, 32)


def test_runtime_facets():
    """LK33 (contracts/LAMMPS.md:431-438): [modules] lammps LAMMPS/2Aug2023_update2-foss-2023a-kokkos, [lammps]
    lmp lmp, threads 1, gpu_device 0 (decision 48); the callback purges the LAMMPS toolchain (LK32); SP/OPT
    8 tasks, 2G per CPU, 04:00:00, MD 16 tasks, 1-00:00:00, no GPU; the same on every node type (X16)."""
    from mace.codes.lammps import runtime
    b = codes.get("lammps")
    rt = b.runtime(site.Site())
    assert rt.code == "lammps" and tuple(rt.modules) == (CPU_MODULE,)
    assert dict(rt.binaries) == {"lmp": "lmp"} and dict(rt.env) == {"OMP_NUM_THREADS": "1"}
    assert rt.gpu_device == 0 and rt.purge_before_callback is True
    assert b.job_template("scf") == TEMPLATE and b.scratch_subdir("scf") == "lammps"
    with pytest.raises(KeyError):
        b.job_template("prop")
    sp, opt, md = (b.default_resources("scf", k) for k in ("SP", "OPT", "MD"))
    assert (sp.ntasks, sp.nodes, sp.cpus_per_task, sp.mem_form, sp.mem, sp.walltime, sp.gpus) == \
        (8, 1, 1, "mem_per_cpu", "2G", "04:00:00", 0)
    assert (opt.ntasks, opt.walltime) == (8, "04:00:00")
    assert (md.ntasks, md.mem, md.walltime, md.gpus) == (16, "2G", "1-00:00:00", 0)
    assert b.default_resources("scf", "MD", "amd20") == md.__class__(**{**md.__dict__, "node_type": "amd20"})
    assert b.site_tables() == runtime.site_tables() == {
        "lammps": {"lmp", "bin_dir", "threads", "kokkos_cpu", "gpu_device", "gpu_type"},
        "modules": {"lammps", "lammps_gpu"}, "resources": {"lammps"}}
    assert runtime.NORMAL_END == "Total wall time:"          # L11 COMPLETED (contracts/LAMMPS.md:366)


@pytest.mark.parametrize("table,needle", [
    ("[lammps]\nthreads = 0\n", "[lammps] threads"),
    ("[lammps]\nkokkos_cpu = \"yes\"\n", "[lammps] kokkos_cpu"),
    ("[lammps]\ngpu_device = -1\n", "[lammps] gpu_device"),
    ("[lammps]\ngpu_type = \"a100 x\"\n", "[lammps] gpu_type"),
    ("[lammps]\nlmp = \"lmp;rm\"\n", "[lammps] lmp"),
    ("[modules]\nlammps_gpu = [\"a b\"]\n", "[modules] lammps_gpu"),
])
def test_site_values_name_the_bad_key(tmp_path, table, needle):
    conf = site.load(_env(tmp_path, table))
    with pytest.raises(site.SiteConfigError, match=re.escape(needle)):
        codes.get("lammps").runtime(conf)


F8C = """
import sys
from mace.submission import site
s = site.load()
assert not s.warnings, s.warnings
print(sorted(m for m in sys.modules if m.startswith("mace.codes.lammps")))
"""


def test_a_default_site_file_imports_no_lammps_module(tmp_path):
    """CRT-W16 F8c: loading a site file of core and CRYSTAL keys imports no mace.codes.lammps module."""
    env = _env(tmp_path, BASE_SITE + '[crystal]\nnode_features = "amd24"\n')
    env["PYTHONNOUSERSITE"] = "1"
    r = subprocess.run([sys.executable, "-c", F8C], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "[]"
