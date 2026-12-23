#!/usr/bin/env python3
"""
This script is in place to submit all .d12 input files in the current directory to CRYSTAL23
"""
import os, sys, math
import re
import subprocess
import linecache
import shutil
import itertools
from pathlib import Path
from types import SimpleNamespace

try:
    from mace.submission.preflight import misplaced_2c_guess_problem, restart_file_problem
except ImportError:  # run as submission.crystal (mace_cli's fallback path)
    from submission.preflight import misplaced_2c_guess_problem, restart_file_problem


def _budget():
    """mace.queue.budget (the user-wide queue budget)."""
    try:
        from mace.queue import budget
    except ImportError:          # pragma: no cover - run without the mace package
        return _NoBudget
    return budget


def _trust():
    """mace.queue.trust (the user's own folders and job scripts), or None without the mace package."""
    try:
        from mace.queue import trust
    except ImportError:          # pragma: no cover - run without the mace package
        return None
    return trust


def _link_refusal(path):
    """Why the job script at ``path`` is not written, or None: it is a link."""
    trust = _trust()
    return trust.links.refusal(path) if trust else None


def _wrote_script(path):
    trust = _trust()
    if trust:
        trust.wrote_script(path)


class _NotSubmitted(Exception):
    """The command stops before anything is written or submitted; the text says why."""


def _may_go_out(scripts, inputs, cwd=None):
    """Before anything is written or submitted: the job scripts that stay as they are may go out, and no link stands
    where the jobs write; else _NotSubmitted."""
    trust = _trust()
    why = trust and (trust.linked_outputs(inputs, cwd or os.getcwd()) or trust.scripts_problem(scripts, cwd or os.getcwd()))
    if why:
        raise _NotSubmitted(why)


class _NoBudget:
    """offer_reserve() without the mace package (a bare script run)."""
    @staticmethod
    def offer_reserve(named=False):
        return [], []


def _record(deck, job_id, code=None):
    """The default route's row of a job it submitted (mace.database.run_record.submitted: only when the
    command asked for it); nothing in a bare script run without the mace package."""
    try:
        from mace.database import run_record
    except ImportError:          # pragma: no cover - run without the mace package
        return
    run_record.submitted(deck, job_id, code=code)


def _budget_sbatch(argv):
    """sbatch from the current directory through the queue budget; a job
    that does not fit is listed for the reserve question (offer_reserve)."""
    b = _budget()
    if b is not _NoBudget:
        from mace.queue import trust
        no = trust.refusal()
        if no:
            return b.Outcome("failed", message=no, returncode=1)
    if b is _NoBudget:
        from types import SimpleNamespace
        r = subprocess.run(argv, capture_output=True, text=True)
        m = re.search(r"Submitted batch job (\d+)", r.stdout or "")
        if r.returncode == 0:
            _note_submission()
        return SimpleNamespace(held=False, submitted=r.returncode == 0, job_id=m.group(1) if m else None,
                               message=(r.stderr or "").strip())
    # the site's [scheduler] backend (mace.submission.scheduler; the slurm one is budget.sbatch); one that
    # cannot submit here is a failed submit with its reason, and nothing is run
    from mace.submission import scheduler
    try:
        backend = scheduler.for_site()
    except scheduler.SchedulerUnavailable as exc:
        return b.Outcome("failed", message=str(exc))
    return backend.submit(argv, os.getcwd(), quiet=True)


def _note_submission():
    """Count a successful sbatch (mace.queue.slurm_ids: the completion
    callback never re-runs after a submission)."""
    try:
        from mace.queue.slurm_ids import note_submission
    except ImportError:          # run as a bare script without the mace package
        return
    note_submission()


def extract_slurm_job_id(output):
    """Parse the SLURM job id ('Submitted batch job N') from sbatch stdout.

    Returns the id as a string, or None if absent. Mirrors the parsing in
    EnhancedCrystalQueueManager.submit_to_slurm so jobs submitted through this
    (untracked) path can still be tracked/recovered from the printed id.
    """
    if not output:
        return None
    match = re.search(r'Submitted batch job (\d+)', output)
    return match.group(1) if match else None

# Try to import node exclusion manager
try:
    from mace.utils.node_exclusion import NodeExclusionManager
    NODE_EXCLUSION_AVAILABLE = True
except ImportError:
    NODE_EXCLUSION_AVAILABLE = False

def get_default_amd20_exclusion():
    """Get default AMD20 node exclusion string (amr + nvf): MSU HPCC's
    node type, so only where its choices apply (site.msu_choices)."""
    if not NODE_EXCLUSION_AVAILABLE or not _site().msu_choices():
        return None
    try:
        manager = NodeExclusionManager()
        amd20_nodes = manager.get_amd20_nodes()
        if amd20_nodes:
            return manager.create_exclude_string(amd20_nodes)
    except Exception as e:
        print(f"Warning: Could not query AMD20 nodes: {e}")
    return None

def _site():
    """mace/submission/site.py (by path when run without the mace package)."""
    try:
        from mace.submission import site
    except ImportError:          # run as a bare script from mace/submission/
        import importlib.util
        spec = importlib.util.spec_from_file_location("mace_site", Path(__file__).with_name("site.py"))
        site = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(site)
    return site


def _site_account():
    """The SLURM account of this site (mace/submission/site.py): MACE_SLURM_ACCOUNT,
    ~/.config/mace/site.toml, else the built-in one."""
    return _site().account()


def _site_check():
    """Stop before anything is generated when a site setting is invalid."""
    site = _site()
    try:
        site.load()
    except site.SiteConfigError as exc:
        print(f"Error: {exc}")
        sys.exit(2)


def _site_generator(script_to_use, custom_script, data_folder, calc_type=None, auto=None):
    """The generator with this site's account, partition and modules
    (mace/submission/site.py). MACE's own temporary generator (the -i /
    walltime copy in a private temp folder, see temp_generator) is customized
    in place, so its install pin is unchanged; the shipped template gets a rewritten copy in the job
    folder, removed at exit, only when something differs. Copies of a
    template are used as written. ``calc_type``: the decks' type, when it
    has a [resources.<TYPE>] table of its own; ``auto``: their size-aware
    suggestion ([resources] auto)."""
    site = _site()
    site.update_account_record(site.safe_load())      # a submit route: a missing or day-old account entry is read
    try:
        if custom_script:
            site.customize_file_in_place(custom_script, "scf", calc_type=calc_type, auto=auto)
            return script_to_use
        path, cleanup, _ = site.generator_for(script_to_use, "scf", data_folder, calc_type=calc_type, auto=auto)
    except site.SiteConfigError as exc:
        print(f"Error: {exc}")
        sys.exit(2)
    import atexit
    atexit.register(cleanup)
    return path


_HINTS_SAID = set()


def _site_hint(stderr):
    """One line, once per run, after an sbatch rejection a site setting can
    fix (account, QOS, job size, constraint, time limit)."""
    hint = _site().sbatch_hint(stderr or "")
    if hint and hint not in _HINTS_SAID:
        _HINTS_SAID.add(hint)
        print(f"    {hint}")


def _site_resources(base, kind, calc_type=None, auto=None):
    """``base`` with the job size and walltime of the site settings
    ([resources], [resources.<TYPE>] for ``calc_type``, the size-aware
    suggestion ``auto`` below them), which the prompts then offer as their
    defaults; unchanged without settings."""
    site = _site()
    try:
        return site.overlay_resources(base, site.load_resolved(), kind, calc_type, auto)
    except site.SiteConfigError:
        return base


def _memory_label(resources):
    """(prompt label, key) of the memory form ``resources`` carries."""
    if 'memory' in resources and 'memory_per_cpu' not in resources:
        return ("Memory per node (total)" if resources.get('mem_form') else "Total memory"), 'memory'
    return "Memory per CPU", 'memory_per_cpu'


def _max_cores(default_ntasks):
    """The largest core count the prompt accepts: 128, or more when the site's
    job size or the cached node shape of this cluster says so (no SLURM call)."""
    return max(128, int(default_ntasks), _site().cached_node_cores() or 0)


def get_default_d12_resources(calc_type=None, auto=None):
    """Get default SLURM resources for D12 calculations (with the site's
    [resources] job size and walltime, when set; [resources.<TYPE>] too for
    ``calc_type``)"""
    return _site_resources({
        'ntasks': 32,
        'memory_per_cpu': '5G',
        'walltime': _site().default_walltime("scf", '7-00:00:00'),   # the partition's MaxTime when shorter
        'account': _site_account(),
        'node_exclusion': None  # no node exclusion by default (--exclude-*, [crystal] node_features)
    }, "scf", calc_type, auto)

def get_safe_integer_input(prompt, default, min_val=1, max_val=128):
    """Safely get integer input with validation"""
    while True:
        user_input = input(prompt).strip()
        if not user_input:
            return default
        try:
            value = int(user_input)
            if min_val <= value <= max_val:
                return value
            else:
                print(f"Please enter a value between {min_val} and {max_val}")
        except ValueError:
            print("Please enter a valid integer")

def get_safe_memory_input(prompt, default):
    """Safely get memory input with validation"""
    while True:
        user_input = input(prompt).strip()
        if not user_input:
            return default
        # Simple validation for memory format (e.g., 5G, 1024M)
        if re.match(r'^\d+[GM]B?$', user_input.upper()):
            return user_input.upper().rstrip('B')  # Remove trailing B if present
        else:
            print("Please enter memory in format like '5G' or '1024M'")

def get_safe_walltime_input(prompt, default):
    """Safely get walltime input with validation"""
    while True:
        user_input = input(prompt).strip()
        if not user_input:
            return default
        # Simple validation for walltime format (e.g., 7-00:00:00, 12:00:00)
        if re.match(r'^(\d+-\d{1,2}:\d{2}:\d{2}|\d{1,3}:\d{2}:\d{2}|\d{1,2}:\d{2})$', user_input):
            return user_input
        else:
            print("Please enter walltime in format like '7-00:00:00', '12:00:00', or '12:00'")

def configure_interactive_resources(calc_type=None, decks=(), auto=None):
    """Interactively configure SLURM resources for D12 calculations
    (``calc_type``: the decks' type, when it has site settings of its own;
    ``auto``: their size-aware suggestion)"""
    print("\n" + "="*60)
    print("INTERACTIVE SLURM RESOURCE CONFIGURATION")
    print("="*60)

    default_resources = get_default_d12_resources(calc_type, auto)
    conf = _site().safe_load()          # the account's words: the PBS line on a PBS site

    if auto:
        names = ", ".join(decks[:3]) + (", ..." if len(decks) > 3 else "")
        print(f"{calc_type} decks ({len(decks)}: {names}); defaults suggested from their size ([resources] auto):")
        print(f"  {auto['reason']}")
    elif calc_type:
        names = ", ".join(decks[:3]) + (", ..." if len(decks) > 3 else "")
        print(f"{calc_type} decks ({len(decks)}: {names}); defaults from [resources.{calc_type}]:")
    else:
        print("Default SLURM resources for CRYSTAL D12 calculations:")
    print(f"  • Cores (ntasks): {default_resources['ntasks']}")
    mem_label, mem_key = _memory_label(default_resources)
    print(f"  • {mem_label}: {default_resources[mem_key]}")
    print(f"  • Walltime: {default_resources['walltime']}")
    print(f"  • Account: {_site().account_shown(default_resources['account'], conf)}")

    # Show node exclusion default
    if default_resources.get('node_exclusion'):
        print(f"  • Node Exclusion: {default_resources['node_exclusion']}")
    else:
        print(f"  • Node Exclusion: None")
    node_features = _site().load().node_features
    if node_features:
        print(f"  • Node types: {node_features} ([crystal] node_features)")

    # Calculate total memory for display
    mem_str = default_resources.get('memory_per_cpu', '').upper()
    if mem_str.endswith('G'):
        mem_val = int(mem_str.rstrip('G'))
        total_mem = mem_val * default_resources['ntasks']
        print(f"  • Total Memory: {total_mem}G ({default_resources['ntasks']} cores × {default_resources['memory_per_cpu']})")

    print("\n📊 D12 Resource Notes:")
    print("  • OPT calculations: Time scales with system size and convergence difficulty")
    print("  • SP calculations: Usually faster than OPT, tight convergence may need +20-50% time")
    print("  • Memory: Increases significantly for large systems (>100 atoms)")
    print("  • Cores: CRYSTAL scales well up to 32-64 cores for most systems")

    modify = input("\nCustomize resources? (y/n) [n]: ").strip().lower()
    if modify not in ['y', 'yes']:
        return default_resources

    print("\nCustomizing SLURM resources:")
    resources = {}

    # Cores
    resources['ntasks'] = get_safe_integer_input(
        f"  Cores (ntasks) [{default_resources['ntasks']}]: ",
        default_resources['ntasks'], 1, _max_cores(default_resources['ntasks'])
    )

    # Memory per CPU (or per node, when the site settings say so)
    resources[mem_key] = get_safe_memory_input(
        f"  {mem_label} [{default_resources[mem_key]}]: ",
        default_resources[mem_key]
    )
    if default_resources.get('mem_form'):
        resources['mem_form'] = default_resources['mem_form']

    # Walltime
    resources['walltime'] = get_safe_walltime_input(
        f"  Walltime [{default_resources['walltime']}]: ",
        default_resources['walltime']
    )

    # Account (several SLURM accounts and none chosen, in a terminal: listed, and remembered when confirmed)
    choice = _site().account_question(conf)
    if choice:
        resources['account'] = _site().tui_account_answer(choice, default_resources['account'], "  ")
    else:
        new_account = input(f"  Account [{_site().account_label(default_resources['account'], conf)}] (none: no account line): ").strip()
        resources['account'] = (None if new_account.lower() == 'none' else new_account) if new_account else default_resources['account']
    _site().chosen_account(resources['account'])     # MACE's own for these scripts (say_script_account)

    # Node exclusion - none by default, allow customization
    if NODE_EXCLUSION_AVAILABLE:
        print("\nNode Exclusion (none by default)")
        exclude_choice = input("Change node exclusion? (y/n) [n]: ").strip().lower()
        if exclude_choice in ['y', 'yes']:
            resources['node_exclusion'] = prompt_node_exclusion()
        else:
            # Keep the default (no exclusion)
            resources['node_exclusion'] = default_resources.get('node_exclusion')
    else:
        resources['node_exclusion'] = None

    print(f"\nFinal resource configuration:")
    print(f"  • Cores: {resources['ntasks']}")
    print(f"  • {mem_label}: {resources[mem_key]}")
    print(f"  • Walltime: {resources['walltime']}")
    print(f"  • Account: {_site().account_shown(resources['account'], conf)}")
    if resources.get('node_exclusion'):
        print(f"  • Node Exclusion: {resources['node_exclusion']}")

    return resources

def prompt_node_exclusion():
    """Prompt user for node exclusion configuration - delegates to NodeExclusionManager"""
    if not NODE_EXCLUSION_AVAILABLE:
        return None

    node_manager = NodeExclusionManager()
    # Use the manager's interactive method which has all the updated logic
    return node_manager.interactive_node_exclusion()

def create_custom_slurm_script(script_path, resources, tag=""):
    """Create a customized SLURM script with user-specified resources"""

    # Read the original script
    with open(script_path, 'r') as f:
        content = f.read()

    # Apply resource customizations
    lines = content.split('\n')
    modified_lines = []

    # Track if we need to add node exclusion
    last_sbatch_line = -1

    for i, line in enumerate(lines):
        # Modify resource directives
        if line.startswith("echo '#SBATCH --ntasks="):
            modified_lines.append(f"echo '#SBATCH --ntasks={resources['ntasks']}' >> $1.sh")
            last_sbatch_line = len(modified_lines) - 1
        elif line.startswith("echo '#SBATCH -t "):
            modified_lines.append(f"echo '#SBATCH -t {resources['walltime']}' >> $1.sh")
            last_sbatch_line = len(modified_lines) - 1
        elif line.startswith("echo '#SBATCH --mem-per-cpu=") or line.startswith("echo '#SBATCH --mem="):
            # the site's memory form when it set one (site.memory_line), else this line's
            site_line = _site().memory_line(line, resources)
            if site_line:
                modified_lines.append(site_line)
            elif line.startswith("echo '#SBATCH --mem-per-cpu="):
                modified_lines.append(f"echo '#SBATCH --mem-per-cpu={resources['memory_per_cpu']}' >> $1.sh")
            else:
                modified_lines.append(line)
            last_sbatch_line = len(modified_lines) - 1
        elif line.startswith("echo '#SBATCH -A ") or line.rstrip() == _site().ACCOUNT_MARKER:
            # the template's account place (the marker) or a copy's line: the answer's -A line; None: no line and
            # no marker, so the site's account is not added later (customize_file_in_place)
            if resources.get('account'):
                modified_lines.append(f"echo '#SBATCH -A {resources['account']}' >> $1.sh")
            last_sbatch_line = len(modified_lines) - 1
        # Skip commented exclude line since we'll add our own if needed
        elif line.startswith("#echo '#SBATCH --exclude="):
            modified_lines.append(line)
            last_sbatch_line = len(modified_lines) - 1
        elif line.startswith("echo '#SBATCH"):
            modified_lines.append(line)
            last_sbatch_line = len(modified_lines) - 1
        else:
            modified_lines.append(line)

    # Add node exclusion if specified
    if resources.get('node_exclusion') and last_sbatch_line >= 0:
        exclude_line = f"echo '#SBATCH --exclude={resources['node_exclusion']}' >> $1.sh"
        modified_lines.insert(last_sbatch_line + 1, exclude_line)

    # The temporary generator goes to a private folder in the user's temp
    # folder, not beside the template: an install can be read-only (a group
    # or site-wide copy), and two runs must not share a file. It still pins
    # the job to this install (temp_generator).
    return _temp_generator().write(script_path, '\n'.join(modified_lines),
                                   f"submitcrystal23_custom_{os.getpid()}{tag}.sh")


def _temp_generator():
    try:
        from mace.submission import temp_generator
    except ImportError:  # run as a script from mace/submission/
        import temp_generator
    return temp_generator


def remove_custom_slurm_script(path):
    """Remove a generator create_custom_slurm_script wrote (and its folder);
    says so when it cannot."""
    _temp_generator().remove(path)

def _job_name_helpers():
    """(unusable_job_name, unusable_name_message) of job_script_age."""
    try:
        from mace.submission.job_script_age import unusable_job_name, unusable_name_message
    except ImportError:  # run as a script from mace/submission/
        from job_script_age import unusable_job_name, unusable_name_message
    return unusable_job_name, unusable_name_message


def _refuse_unusable_name(file_name):
    """Say why a deck whose name a job script cannot use is skipped (True)."""
    unusable, message = _job_name_helpers()
    if unusable(file_name.rsplit(".", 1)[0]):
        print(message(file_name))
        return True
    return False


def _reuse_conflicts(data_folder, names, overwrite_sh, resources_given, **kw):
    try:
        from mace.submission.job_script_age import reuse_conflicts
    except ImportError:  # run as a script from mace/submission/
        from job_script_age import reuse_conflicts
    return reuse_conflicts(data_folder, names, overwrite_sh, resources_given, **kw)


def _conflict_message(conflicts, options):
    try:
        from mace.submission.job_script_age import conflict_message
    except ImportError:  # run as a script from mace/submission/
        from job_script_age import conflict_message
    return conflict_message(conflicts, options)


def _remove_custom_scripts(paths):
    """Remove the temporary -i / walltime generators of this run."""
    for custom_script in paths:
        remove_custom_slurm_script(custom_script)


def check_existing_sh_file(data_folder, submit_name):
    """Check if corresponding .sh file already exists"""
    return Path(data_folder) / f"{submit_name}.sh"


# ------------------------------------------- inputs of one name (S-65)
#
# Every job script MACE writes copies its input by one line, cp "$DIR/$JOB.d12"
# (.d3, .pwi, .lmp: submitcrystal23.sh, submit_prop.sh, submitqe.sh,
# submitlammps.sh); `export JOB=` holds the stem alone, the same for NiO.d12,
# NiO.d3 and NiO.pwi. So the copy line tells whose script <name>.sh is.
INPUT_SUFFIXES = (".d12", ".d3", ".pwi", ".lmp")
_COPY_LINE = re.compile(r"""\bcp\s+(?:-\S+\s+)*["']?(?:\$\{?DIR\}?/)?\$\{?JOB\}?(\.[A-Za-z0-9]+)\b""")

PAIR_REFUSED = ("{a} and {b} would both write {out} in {folder}: neither is submitted. "
                "Submit {b} after {a} has finished, or rename it.")
OTHER_SCRIPT = ("{sh} is the job script of {other}, not of {inp}: {inp} is not submitted. Give --overwrite-sh "
                "to write it for {inp}, or rename one of them.")
OTHER_WRITTEN_AGAIN = "Writing {sh} again for {inp}: it was written for {other} (MACE wrote it; unchanged since)"


def _fold(name):
    try:
        from mace.core.names import fold
    except ImportError:  # run as a script from mace/submission/
        return name.casefold()
    return fold(name)


def same_name_inputs(inputs):
    """The groups of ``inputs`` (paths) that share a folder and a stem (compared without case, as every
    same-name rule): each would write <stem>.out and <stem>.sh there. Each group sorted .d12 first."""
    groups = {}
    for p in map(Path, inputs):
        groups.setdefault((os.path.abspath(p.parent), _fold(p.stem)), []).append(p)
    order = {s: i for i, s in enumerate(INPUT_SUFFIXES)}
    return [sorted(g, key=lambda q: (order.get(q.suffix.lower(), len(order)), q.name))
            for g in groups.values() if len(g) > 1]


def pair_refusal(group, folder):
    """T-N8 for a group of same_name_inputs, ``folder`` as the user gave it."""
    names = [p.name for p in group]
    return PAIR_REFUSED.format(a=", ".join(names[:-1]), b=names[-1], out=f"{group[0].stem}.out", folder=folder)


def script_input(sh, inp):
    """The input whose job script ``sh`` (<name>.sh) is, when it is not ``inp``'s: its copy line names
    another input of the name, or, with no copy line, another input of the name lies beside it. None
    when the script is ``inp``'s (or nobody else's)."""
    inp, sh = Path(inp), Path(sh)
    try:
        text = sh.read_text(errors="ignore")
    except OSError:
        return None
    copied = [s for s in _COPY_LINE.findall(text) if s.lower() in INPUT_SUFFIXES]
    if inp.suffix.lower() in (s.lower() for s in copied):
        return None
    if copied:
        return f"{inp.stem}{copied[0]}"
    beside = [s for s in INPUT_SUFFIXES if s != inp.suffix.lower() and (inp.parent / f"{inp.stem}{s}").exists()]
    return f"{inp.stem}{beside[0]}" if beside else None


def other_input_script(sh, inp):
    """What to do with an existing ``sh`` that may be another input's job script: (write it again, refusal).
    (False, None): it is ``inp``'s, as before. (True, None): MACE wrote it for another input and nobody
    changed it; it is written again (said here). (False, text): edited, refused with both names."""
    other = script_input(sh, inp)
    if other is None:
        return False, None
    try:
        from mace.submission.job_script_age import generated_unmodified
    except ImportError:  # run as a script from mace/submission/
        from job_script_age import generated_unmodified
    names = dict(sh=Path(sh).name, inp=Path(inp).name, other=other)
    if generated_unmodified(sh):
        print(f"  {OTHER_WRITTEN_AGAIN.format(**names)}")
        return True, None
    return False, OTHER_SCRIPT.format(**names)

def _warn_if_pre_guard(script_path):
    """Say so when the reused script was written by a MACE older than 1.1.3
    (no scratch guard, no GUESSP staging); it is left as it is."""
    try:
        from mace.submission.job_script_age import predates_scratch_guard, reused_script_warning
    except ImportError:  # run as a script from mace/submission/
        from job_script_age import predates_scratch_guard, reused_script_warning
    try:
        text = Path(script_path).read_text(errors='ignore')
    except OSError:
        return
    if predates_scratch_guard(text):
        print(reused_script_warning(Path(script_path).name))


def warn_missing_external_geometry(decks):
    """Say so, before anything is submitted, for each EXTERNAL / DLVINPUT deck
    whose fort.34 source is not there (the job would stop with no geometry)."""
    try:
        from mace.submission.external_geometry import missing_fort34_message
    except ImportError:  # run as a script from mace/submission/
        from external_geometry import missing_fort34_message
    for deck in decks:
        msg = missing_fort34_message(Path(deck))
        if msg:
            print(f"Warning: {msg}")


def _local_run():
    try:
        from mace.submission import local_run
    except ImportError:  # run as a script from mace/submission/
        import local_run
    return local_run


def _scratch_choice(value):
    """mace submit --scratch DIR resolved as mace run resolves it; exits 2 on a
    value the job script cannot use, before anything is written."""
    lr = _local_run()
    try:
        return lr.scratch_choice(value, Path(os.getcwd()))
    except lr.Refusal as exc:
        print(f"Error: {exc}")
        sys.exit(2)


def _scratch_refusal(script_path, scratch, generator=None):
    """The one-line refusal when the job script ``script_path`` does not put
    ``scratch`` first, else None: written by a generator that predates
    --scratch, or (``generator`` None) an existing script MACE kept."""
    try:
        text = Path(script_path).read_text(errors="ignore")
    except OSError:
        text = ""
    if _local_run().carries_scratch(text, scratch):
        return None
    name = Path(script_path).name
    if generator is None:
        return (f"Error: {name} was not written again, so --scratch would not reach it (add --overwrite-sh "
                f"to write it again); nothing was submitted")
    return f"Error: {name} was written by a generator that predates --scratch ({generator}); nothing was submitted"


def _refuse_without_scratch(script_path, scratch, generator=None):
    """Stop the submission (exit 2) when ``script_path`` lacks the --scratch choice."""
    refusal = _scratch_refusal(script_path, scratch, generator)
    if refusal:
        print(refusal)
        sys.exit(2)


def _add_scratch(script_path, scratch, generator):
    """Write the --scratch blocks into the job script ``generator`` has just
    written (the generators themselves are never changed for the flag); stop
    the submission (exit 2) when the script lacks their anchor lines."""
    try:
        _local_run().add_scratch(script_path, scratch)
    except ValueError:
        pass
    _refuse_without_scratch(script_path, scratch, generator)


def generate_or_use_script(script_to_use, submit_name, data_folder, overwrite_sh,
                           env=None, outcome=None, regenerate=False, scratch=None):
    """Generate .sh file or use existing one based on flags.

    env: the generator's environment (job arrays run it with an sbatch that
    refuses to submit); outcome: a dict that receives the generator's result;
    regenerate: write an existing <name>.sh again (MACE wrote it and nobody
    changed it, and resource options were given); scratch: the --scratch
    choice, written into the generated script (a script that cannot carry
    it stops the submission).
    """
    existing_sh = check_existing_sh_file(data_folder, submit_name)
    other = False
    if existing_sh.exists() and not overwrite_sh and not regenerate:
        # another input's script (NiO.sh written for NiO.d3) is never used for this deck
        other, refusal = other_input_script(existing_sh, Path(data_folder) / f"{submit_name}.d12")
        if refusal:
            print(f"  Error: {refusal}")
            return None, False

    if existing_sh.exists() and not overwrite_sh and not regenerate and not other:
        print(f"  Using existing script: {existing_sh.name}")
        _warn_if_pre_guard(existing_sh)
        if scratch:
            _refuse_without_scratch(existing_sh, scratch)
        _site().say_script_account(existing_sh)     # its own account line, or the pending note
        return existing_sh, False  # (script_path, was_generated)
    else:
        if existing_sh.exists() and overwrite_sh:
            print(f"  Overwriting existing script: {existing_sh.name}")
        elif existing_sh.exists() and not other:
            print(f"  Writing {existing_sh.name} again with the requested resources (MACE wrote it; unchanged since)")

        why = _link_refusal(existing_sh)
        if why:
            print(f"  Error: {why}")
            return None, False
        # Generate new script by running the submission script generator.
        # The generator only writes <name>.sh; actual submission happens in
        # main() (the trailing sbatch in the template is commented out).
        result = subprocess.run(
            ['bash', str(script_to_use), submit_name, '100'],
            capture_output=True, text=True, env=env
        )
        if outcome is not None:
            outcome['result'] = result

        if result.returncode == 0 and existing_sh.exists():
            if scratch:
                _add_scratch(existing_sh, scratch, script_to_use)
            _site().say_script_account(existing_sh)
            _wrote_script(existing_sh)
            return existing_sh, True  # (script_path, was_generated)
        else:
            if result.returncode != 0 and result.stderr:
                print(f"  Script generator error: {result.stderr.strip()}")
            return None, False


def submit_code_inputs(inputs, opts, backends=None):
    """mace submit of inputs another registered code reads (a .pwi; contracts/QE.md Q18, QC13; LAMMPS.md LK6),
    with or without --track; returns the exit status (2: refused before anything was submitted).

    Per input: the code's submission refusal (CODES G6), then its run-time ``foreign_inputs`` (a hand-written
    QE input gets its sidecars, QC13), then the job script: an existing <name>.sh is used as written unless
    ``opts.overwrite_sh`` (with ``opts.walltime`` one MACE wrote and nobody changed is written again, an
    edited one stops the submission, as for decks), else generated as mace run generates it (the prelude, the
    site's values for the code, the runtime's ``submit_generation_env`` for ``site.code_job_size``), with the
    node exclusion (``opts.exclude``) and the --scratch choice written into it.
    ``opts.nosubmit`` stops there; else sbatch through the queue budget, and with ``opts.track`` the row of
    ``manager.register_run`` (a failed sbatch records none). ``opts``: nosubmit, overwrite_sh, walltime,
    scratch, no_scratch (optional), exclude, track, db_path, parent_calc_id (optional: the run a workflow step's
    input was made from, whose material its row joins). ``backends``: the code of each input when the caller has read it
    (mace_cli's claimed_input, which never loads CRYSTAL), else codes.for_input's."""
    import json
    import socket
    from mace import codes
    from mace.core.refusal import RefusedError
    from mace.submission import job_script_age as age
    from mace.submission.generator_run import run_script_generator
    lr = _local_run()
    site = _site()

    def refuse(text):
        print(f"Error: {text}", file=sys.stderr)
        return 2

    here = [Path(p).absolute() for p in inputs]
    if not opts.nosubmit:
        # before anything is written, recorded or submitted (a script written again with --walltime stays out of it)
        try:
            _may_go_out([sh for p in here for sh in [p.with_suffix(".sh")] if sh.exists() and not opts.overwrite_sh
                         and not (opts.walltime and age.generated_unmodified(sh))], here)
        except _NotSubmitted as exc:
            return refuse(exc)
        if opts.track and os.path.islink(opts.db_path):
            from mace.queue import trust
            trust.consent(opts.db_path)
            if trust.linked_db(opts.db_path):
                return refuse(trust.linked_db(opts.db_path))
    items, edited = [], {}
    for n, path in enumerate(inputs):
        inp = Path(path).absolute()
        backend = backends[n] if backends else codes.for_input(inp)
        if backend is None:
            return refuse(f"{inp.name} is not an input of a registered code")
        refusal = codes.submission_refusal(backend.name)
        if refusal is not None:
            return refuse(refusal.reason)
        rt = lr._code_rt(backend)
        foreign = getattr(rt, "foreign_inputs", None)
        if foreign is not None:
            try:
                edited[inp] = foreign(inp)      # the "hand-edited" line of an input changed after MACE wrote it
            except ValueError as exc:
                return refuse(f"{inp.name}: {exc}")
        items.append((inp, backend, rt))

    scratch = None
    if getattr(opts, "no_scratch", False):
        if opts.scratch is not None:
            return refuse(lr.NO_SCRATCH_WITH_DIR)
        scratch = lr.NO_SCRATCH
    elif opts.scratch is not None:
        try:
            scratch = lr.scratch_choice(opts.scratch, Path(os.getcwd()))
        except lr.Refusal as exc:
            return refuse(exc)
    if scratch == lr.NO_SCRATCH:
        # in place only where the code's job template (its prelude expanded) has that branch or the scratch
        # guard that local_run.NO_SCRATCH_GUARD follows: the whole batch is refused at the first input whose
        # code has neither, before anything is written
        for inp, backend, _ in items:
            try:
                template = Path(backend.job_template("scf"))
                text = site.expand_prelude(template.read_text(errors="ignore"), generator=template)
            except NotImplementedError as exc:
                return refuse(exc)
            except (OSError, ValueError):
                text = ""
            if not lr.has_scratch_anchors(text, scratch):
                return refuse(lr.no_scratch_refusal(codes.entry(backend.name).label))
        print(f"Warning: {lr.NO_SCRATCH_WARNING}", file=sys.stderr)
    env = dict(os.environ, **site.allowed_step_env(getattr(opts, "env", None)))   # a workflow step's size
    if opts.walltime:
        env["MACE_SLURM_WALLTIME"] = opts.walltime      # the site layer's override: every kind and type
    try:
        conf = site.load(env)
        site.update_account_record(conf, env)         # a submit route: a missing or day-old account entry is read
        site.resolve(conf, env, lambda t: print(f"  {t}"))
    except site.SiteConfigError as exc:
        return refuse(exc)

    manager, host, known = None, socket.gethostname(), {}
    if opts.track:
        from mace.queue import trust
        from mace.queue.manager import EnhancedCrystalQueueManager
        trust.consent(opts.db_path)
        manager = EnhancedCrystalQueueManager(
            d12_dir=os.getcwd(), enable_tracking=True, organize_outputs=False,
            walltime_override=opts.walltime, db_path=str(opts.db_path))
        # the row of this input that is not final yet, read as register_run reads it (the newest one): a
        # mace run on another host, or one still running here, or a SLURM job still in the queue, stops the
        # submission; any other is taken over by this job (its status and settings below)
        snapshot = False
        for inp, _, _ in items:
            with manager.db._get_connection() as conn:
                hit = conn.execute(
                    "SELECT calc_id FROM calculations WHERE input_file = ? AND status IN "
                    "('pending', 'submitted', 'running') ORDER BY created_at DESC LIMIT 1", (str(inp),)).fetchone()
            row = manager.db.get_calculation(hit[0]) if hit else None
            if row is None:
                continue
            calc_id = row["calc_id"]
            try:
                settings = json.loads(row.get("settings_json") or "{}")
            except ValueError:
                settings = {}
            if settings.get("run_mode") == "local":
                pid, where = settings.get("pid"), settings.get("host")
                alive = where != host            # another host's run, or one with no host recorded
                if not alive and isinstance(pid, int) and os.name != "nt":
                    try:
                        os.kill(pid, 0)
                        alive = True
                    except ProcessLookupError:
                        pass
                    except PermissionError:
                        alive = True
                if alive:
                    run = f"a mace run on {where}" if where else "a mace run on an unrecorded host"
                    return refuse(f"{inp.name} is recorded as {run} (pid {pid}, {calc_id}): "
                                  f"let it end, or mark that calculation ended, before submitting it")
            elif row.get("slurm_job_id") and not site.slurm_in_use(env=env):
                # PBS or MACE's local queue: their own list through the scheduler interface, never squeue
                job_id = str(row["slurm_job_id"])
                from mace.recovery.resubmit import queue_rows
                if snapshot is False:
                    snapshot = queue_rows(env)
                if snapshot is None:
                    return refuse(f"{inp.name} is recorded as job {job_id} ({calc_id}), and the scheduler's queue "
                                  f"could not be read to see whether it is still queued: submit it again once it "
                                  f"answers")
                if job_id in {r["id"] for r in snapshot} | {r["id"].split("[")[0].split(".")[0] for r in snapshot}:
                    return refuse(f"{inp.name} is recorded as job {job_id} ({calc_id}), still in the queue: "
                                  f"let it end, or cancel it, before submitting it again")
            elif row.get("slurm_job_id"):
                job_id = str(row["slurm_job_id"])
                if snapshot is False:
                    snapshot = _budget().squeue_snapshot() if _budget() is not _NoBudget else None
                if snapshot is None:
                    return refuse(f"{inp.name} is recorded as SLURM job {job_id} ({calc_id}), and squeue could "
                                  f"not be read to see whether it is still queued: submit it again once squeue "
                                  f"answers")
                if job_id in {r[0] for r in snapshot.live} | snapshot.bases():
                    return refuse(f"{inp.name} is recorded as SLURM job {job_id} ({calc_id}), still in the queue: "
                                  f"let it end, or scancel it, before submitting it again")
            known[str(inp)] = row
            print(f"  {inp.name}: taking over {calc_id} (recorded as {row.get('status')}, not running)")

    failed, held_names, submitted_job_ids = 0, [], []
    for inp, backend, rt in items:
        name, folder = inp.stem, inp.parent
        sh = folder / f"{name}.sh"
        from mace.codes.input_kind import kind_or_refusal
        calc_type, why = kind_or_refusal(backend, inp, inp.read_text(errors="replace"))
        if why:
            return refuse(f"{inp.name}: {why}")
        print(f"\nProcessing: {inp.name} ({codes.entry(backend.name).label} {calc_type})")
        if edited.get(inp):
            print(f"  {edited[inp]}")
        generate = opts.overwrite_sh or not sh.exists()
        if not generate:
            # NiO.sh written for NiO.d12 is not this input's script
            generate, refusal = other_input_script(sh, inp)
            if refusal:
                return refuse(refusal)
        given = " / ".join(o for o, on in (("--walltime", opts.walltime), ("node exclusion", opts.exclude)) if on)
        if not generate and given:
            if not age.generated_unmodified(sh):
                print(age.conflict_message([name], given), file=sys.stderr)
                return 1
            generate = True
        if not generate:
            print(f"  Using existing script: {sh.name}")
            _warn_if_pre_guard(sh)
            if scratch and _scratch_refusal(sh, scratch):
                return refuse(_scratch_refusal(sh, scratch)[len("Error: "):])
        else:
            if _link_refusal(sh):
                return refuse(_link_refusal(sh))
            try:
                template = Path(backend.job_template("scf"))
            except NotImplementedError as exc:
                return refuse(exc)
            gen = getattr(rt, "submit_generation_env", None)
            if gen is None:
                return refuse(f"MACE cannot write {codes.entry(backend.name).label} job scripts for mace "
                              f"submit yet")
            text = site.expand_prelude(template.read_text(), generator=template, env=env)
            text, _, _ = site.customize_generator_text(text, "scf", conf, None, calc_type=calc_type,
                                                       code=backend.name)
            try:
                gen_env = gen(inp, site=conf, resources=site.code_job_size(conf, backend, "scf", calc_type))
            except ValueError as exc:
                return refuse(f"{inp.name}: {exc}")
            generator = folder / f".{template.stem}_site.{os.getpid()}.sh"
            fd = os.open(str(generator), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o700)
            with os.fdopen(fd, "w") as fh:
                fh.write(text)
            try:
                result = run_script_generator(generator, name, folder, env={**env, **gen_env})
            finally:
                try:
                    generator.unlink()
                except OSError:
                    pass
            if result.returncode != 0 or not sh.is_file():
                failed += 1
                print(f"  Error: the job script generator failed: {(result.stderr or result.stdout).strip()}")
                continue
            if opts.exclude:
                age.set_in_place(sh, exclude=opts.exclude)      # #SBATCH --exclude=, stamped again
            if scratch:
                try:
                    lr.add_scratch(sh, scratch, out=Path(backend.output_for(inp)).suffix,
                                   finished=rt.NORMAL_END)
                except ValueError:
                    return refuse(f"{sh.name} was written by a generator that predates --scratch ({template}); "
                                  f"nothing was submitted")
            _wrote_script(sh)
            print(f"  Wrote {sh.name}")
        site.say_script_account(sh)       # its own account line, or the pending note
        if opts.nosubmit:
            continue
        if manager is not None:
            manager._export_db_path(sh)       # the completion callback records into this database
        original_dir = os.getcwd()
        os.chdir(folder)
        try:
            print(f"  Submitting: {sh.name}")
            submit_result = _budget_sbatch(['sbatch', sh.name])   # _note_submission() inside
        finally:
            os.chdir(original_dir)
        if submit_result.held and manager is None:
            held_names.append(sh.name)
            print(f"  Not submitted now: {sh.name} ({submit_result.message})")
            continue
        if submit_result.held:
            # tracked: no row is written for a job MACE does not hold, and the reserve is for untracked jobs
            failed += 1
            print(f"  Not submitted: {sh.name}: the queue budget has no slot for it now ({submit_result.message}); "
                  f"submit it again when slots free up, or without --track to use the reserve")
            continue
        if not submit_result.submitted:
            failed += 1
            print(f"  Warning: Failed to submit {sh.name}")
            if submit_result.message:
                print(f"    {submit_result.message}")
            _site_hint(submit_result.message)
            continue
        job_id = submit_result.job_id
        if job_id:
            submitted_job_ids.append(job_id)
            print(f"  ✓ Submitted successfully (job {job_id})")
            try:                    # MACE's local queue took it: where it runs, at most how many cores
                from mace.submission.scheduler.local import queued_line
                if (note := queued_line(job_id)):
                    print(f"  {note}")
            except ImportError:     # a bare script run without the mace package
                pass
        else:
            print(f"  ✓ Submitted successfully")
        if manager is None:
            if job_id:
                _record(inp, job_id, code=backend.name)
            continue
        try:
            calc_id = manager.register_run(inp, work_dir=folder, slurm_job_id=job_id, status="submitted",
                                           parent=getattr(opts, "parent_calc_id", None))
        except RefusedError as exc:
            failed += 1
            print(f"  Warning: {inp.name} was submitted but not recorded: {exc}")
            continue
        row = known.get(str(inp))
        if row is not None and row["calc_id"] == calc_id:
            # the row this job takes over: submitted now, by this job, never the old run's pid or host
            try:
                settings = json.loads(row.get("settings_json") or "{}")
            except ValueError:
                settings = {}
            manager.db.update_calculation_settings(
                calc_id, {k: v for k, v in settings.items()
                          if k not in ("run_mode", "host", "pid", "ranks", "cpu_model")})
            manager.db.update_calculation_status(calc_id, "submitted", slurm_job_id=job_id)
            if job_id and row.get("slurm_job_id") and str(row["slurm_job_id"]) != str(job_id):
                # an earlier tracked job of this row (it left the queue): the row is this job's now
                # (update_calculation_status sets a job id only where none is recorded)
                with manager.db._get_connection() as conn:
                    conn.execute("UPDATE calculations SET slurm_job_id = ? WHERE calc_id = ?", (job_id, calc_id))
        print(f"  Recorded {calc_id} in {opts.db_path}")

    if held_names and not opts.nosubmit:
        # untracked: no row to hold them in; the reserve only after a yes
        more, left = _budget().offer_reserve(named=True)
        submitted_job_ids.extend(j for _, _, j in more if j)
        for name, cwd, j in more:
            got = next(((p, b) for p, b, _ in items if p.parent == Path(cwd) and p.stem == Path(name).stem), None)
            if j and got:
                _record(got[0], j, code=got[1].name)
        failed += len(left)
    if submitted_job_ids and not opts.nosubmit:
        print(f"\nSubmitted {len(submitted_job_ids)} job(s): {', '.join(submitted_job_ids)}")
    return _finish(opts.nosubmit, failed, len(items))


def main():
    """Main function to submit D12 files"""
    return _submit_main(_D12)


def _d12_array_kept(names, data_folder, nosubmit_mode):
    """The array's decks without those a two-component restart with no
    density matrix beside it would stop in CRYSTAL (said why). With
    --nosubmit only a 2c guess outside TWOCOMPON is left out: no matrix
    staged later fixes that."""
    kept = []
    for name in names:
        path = os.path.join(data_folder, name + ".d12")
        missing = (misplaced_2c_guess_problem(path) if nosubmit_mode
                   else restart_file_problem(path))
        if missing:
            print(f"  Not {'writing a script for' if nosubmit_mode else 'submitting'} "
                  f"{name}.d12: {missing}")
        else:
            kept.append(name)
    return kept


def _d12_refused(data_folder, file_name, submit_name, nosubmit_mode):
    """True (said why) for a .d12 the one-job-per-deck loop skips."""
    # A two-component restart (GUESSPSO/GUESSPNOSO) with no density
    # matrix beside it would stop in CRYSTAL: not submitted.
    missing = restart_file_problem(os.path.join(data_folder, file_name))
    if missing and not nosubmit_mode:
        print(f"  Not submitting {file_name}: {missing}")
        return True
    # A 2c guess outside TWOCOMPON stops CRYSTAL whatever is staged
    # later, so --nosubmit writes no script for it either.
    misplaced = misplaced_2c_guess_problem(os.path.join(data_folder, file_name))
    if misplaced and nosubmit_mode:
        print(f"  Not writing a script for {file_name}: {misplaced}")
        return True
    return False


def _submit_main(delta):
    """CRYSTAL's submit core: what main() here does for .d12 decks and
    properties.main() for .d3 decks. ``delta`` holds what the two kinds
    do differently (_D12 below, properties._D3)."""
    # Check for flags
    interactive_mode = '--interactive' in sys.argv
    if interactive_mode:
        sys.argv.remove('--interactive')

    nosubmit_mode = '--nosubmit' in sys.argv
    if nosubmit_mode:
        sys.argv.remove('--nosubmit')

    overwrite_sh = '--overwrite-sh' in sys.argv
    if overwrite_sh:
        sys.argv.remove('--overwrite-sh')

    # Check for node exclusion argument
    exclude_string = None
    if '--exclude-nodes' in sys.argv:
        idx = sys.argv.index('--exclude-nodes')
        if idx + 1 < len(sys.argv):
            exclude_string = sys.argv[idx + 1]
            sys.argv.pop(idx)  # Remove --exclude-nodes
            sys.argv.pop(idx)  # Remove the value

    # Walltime override (e.g. --walltime 2:00:00). Short jobs queue far sooner
    # than the 7-day default, which matters for test/QA runs.
    walltime_override = None
    if '--walltime' in sys.argv:
        idx = sys.argv.index('--walltime')
        if idx + 1 < len(sys.argv):
            walltime_override = sys.argv[idx + 1]
            sys.argv.pop(idx)
            sys.argv.pop(idx)

    # mace submit --scratch DIR (decision 29): a chosen directory (or the deck
    # folder's .mace_scratch) goes first in the job scripts' scratch list.
    # Resolved once, here, and refused (exit 2) before anything is written;
    # written into each generated script, never into a generator or the
    # environment.
    scratch = None
    if '--no-scratch' in sys.argv:
        # --no-scratch (Marcus, round 207): the decks run in their own folder, written into each generated
        # script (local_run.NO_SCRATCH_GUARD); the generators and the scripts without it are unchanged
        sys.argv.remove('--no-scratch')
        if '--scratch' in sys.argv:
            print(f"Error: {_local_run().NO_SCRATCH_WITH_DIR}")
            sys.exit(2)
        scratch = _local_run().NO_SCRATCH
        print(f"Warning: {_local_run().NO_SCRATCH_WARNING}")
    if '--scratch' in sys.argv:
        idx = sys.argv.index('--scratch')
        value = sys.argv[idx + 1] if idx + 1 < len(sys.argv) else ''
        del sys.argv[idx:idx + 2]
        scratch = _scratch_choice(value)

    # Job arrays (mace submit --array [--max-running N]): the decks' job
    # scripts are written as always, then submitted as SLURM job arrays.
    array_mode = '--array' in sys.argv
    if array_mode:
        sys.argv.remove('--array')
    max_running = None
    if '--max-running' in sys.argv:
        idx = sys.argv.index('--max-running')
        if idx + 1 < len(sys.argv):
            max_running = int(sys.argv[idx + 1])
            sys.argv.pop(idx)
            sys.argv.pop(idx)

    # mace submit DIR leaves out the decks of a pair of one name (it said
    # why before calling here: S-65); --leave <file name>, repeated
    leave = set()
    while '--leave' in sys.argv:
        idx = sys.argv.index('--leave')
        leave.update(sys.argv[idx + 1:idx + 2])
        del sys.argv[idx:idx + 2]

    _site_check()

    # Get the directory where this script is located
    script_dir = Path(__file__).parent
    submitcrystal_script = script_dir / delta.template

    # Check if the template exists
    if not submitcrystal_script.exists():
        print(f"Error: {delta.template} not found at {submitcrystal_script}")
        sys.exit(1)

    # Get target from command line or use current directory
    if len(sys.argv) > 1:
        target = sys.argv[1]
        if os.path.isfile(target) and target.endswith(delta.suffix):
            # Single file submission
            # Absolute: the loop below changes into this directory and then
            # looks for <data_folder>/<job>.sh, which a relative path would
            # resolve against the wrong directory.
            data_folder = os.path.dirname(os.path.abspath(target))
            data_files = [os.path.basename(target)]
        elif os.path.isdir(target):
            # Directory submission
            data_folder = os.path.abspath(target)
            data_files = os.listdir(data_folder)
        else:
            print(f"Error: {target} is not a valid {delta.label} file or directory")
            sys.exit(1)
    else:
        # No argument provided, use current directory
        data_folder = os.getcwd()
        data_files = os.listdir(data_folder)

    # The decks' folder's mace-folder.toml, not the working folder's: the
    # completion callback and follow-ups run in data_folder and read that one.
    _site().use_folder(data_folder)
    _site().say_warnings()

    # Count the decks
    d12_files = sorted(f for f in data_files if f.endswith(delta.suffix) and f not in leave)   # name order: array task numbers
    if not d12_files:
        print(f"No {delta.label} files found in {data_folder}")
        return

    # Resource options go into the job scripts MACE writes: an existing script
    # it wrote and nobody changed is written again with them, and one that was
    # edited is never replaced - reusing it would silently drop the options.
    given = [o for o, on in (("-i", interactive_mode), ("--walltime", walltime_override),
                             ("node exclusion", exclude_string),
                             ("--no-scratch" if scratch == _local_run().NO_SCRATCH else "--scratch", scratch)) if on]
    decks = [os.path.join(data_folder, f) for f in d12_files]
    try:
        if not nosubmit_mode:
            _may_go_out([], decks)
        regenerate, conflicts = _reuse_conflicts(data_folder, [f.rsplit(".", 1)[0] for f in d12_files],
                                                 overwrite_sh, bool(given), kind=delta.kind,
                                                 walltime=walltime_override, exclude=exclude_string,
                                                 interactive=bool(interactive_mode),
                                                 allow=None if nosubmit_mode else lambda stay: _may_go_out(stay, []))
    except _NotSubmitted as exc:
        print(f"Error: {exc}")
        return 1
    if conflicts:
        print(_conflict_message(conflicts, " / ".join(given)))
        return 1

    # One generator per group of decks: all decks in one group, unless the
    # site settings have [resources.<TYPE>] tables (OPT, SP, FREQ), whose
    # decks then get a generator (and -i prompts) of their own, or size-aware
    # suggestions ([resources] auto): one group per suggested job size.
    groups = _site().deck_groups(data_folder, d12_files, delta.kind)
    refusal = _site().piped_groups_refusal(groups) if interactive_mode else None
    if refusal:
        print(f"Error: {refusal}")
        return 1
    if delta.says_walltime and walltime_override and not interactive_mode:
        print(f"  Walltime override: {walltime_override}")
    custom_scripts = []
    generators = {}
    for number, (calc_type, auto, names) in enumerate(groups):
        # Configure resources if interactive mode
        custom_script = None
        tag = delta.tag(calc_type) if calc_type else ""
        if auto:
            tag += f"_{number}"
            if not interactive_mode:
                _site().say_suggestion(auto, names)
        if interactive_mode:
            resources = delta.configure_interactive_resources(calc_type, names, auto)
            # If exclude_string was provided via command line, use it
            if exclude_string and not resources.get('node_exclusion'):
                resources['node_exclusion'] = exclude_string
            if walltime_override:
                resources['walltime'] = walltime_override
            custom_script = delta.create_custom_slurm_script(submitcrystal_script, resources, tag)
        elif exclude_string or walltime_override:
            # Non-interactive mode but exclusion and/or walltime specified
            resources = delta.default_resources(calc_type, auto)
            if exclude_string:
                resources['node_exclusion'] = exclude_string
            if walltime_override:
                resources['walltime'] = walltime_override
            custom_script = delta.create_custom_slurm_script(submitcrystal_script, resources, tag)
        # a walltime given on the command line or typed at the prompt is
        # written as given; say so when the partition allows less
        if custom_script is not None:
            warning = _site().walltime_over_limit(resources.get('walltime'))
            if warning:
                print(f"  {warning}")
        if custom_script:
            custom_scripts.append(custom_script)
        # Use custom script if created, otherwise use original
        script_to_use = custom_script if custom_script else submitcrystal_script
        script_to_use = delta.site_generator(script_to_use, custom_script, data_folder, calc_type, auto)
        for name in names:
            generators[name] = generators[name.split(delta.suffix)[0]] = script_to_use

    if scratch:
        # Nothing is submitted when a deck's script could not carry --scratch:
        # a generator that predates it (a custom or older copy), or a script
        # kept and only set in place (a customized generator's, --walltime /
        # node exclusion). The scripts are checked again once written.
        refusal = None
        for name in d12_files:
            stem = name.split(delta.suffix)[0]
            sh = Path(data_folder) / f"{stem}.sh"
            if sh.exists() and not overwrite_sh and stem not in regenerate:
                refusal = _scratch_refusal(sh, scratch)
            elif not _local_run().has_scratch_anchors(Path(generators[name]).read_text(errors="ignore")):
                refusal = (f"Error: {stem}.sh would be written by a generator that predates --scratch "
                           f"({generators[name]}); nothing was submitted")
            if refusal:
                break
        if refusal:
            _remove_custom_scripts(custom_scripts)
            print(refusal)
            sys.exit(2)

    if nosubmit_mode:
        print(f"Found {len(d12_files)} {delta.label} file(s) to generate scripts for")
    else:
        print(f"Found {len(d12_files)} {delta.to_submit} file(s) to submit")
    delta.before_submit(data_folder, d12_files)

    if array_mode:
        from mace.submission.job_array import submit_untracked_arrays
        names = [f.split(delta.suffix)[0] for f in d12_files if not _refuse_unusable_name(f)]
        # the decks this kind refuses are left out of the array, as in the loop below
        names = delta.array_kept(names, data_folder, nosubmit_mode)
        refused = len(d12_files) - len(names)
        try:
            ids = submit_untracked_arrays(
                names, data_folder,
                lambda name, env=None, outcome=None: delta.generate_or_use_script(
                    generators[name], name, data_folder, overwrite_sh, env=env, outcome=outcome,
                    regenerate=name in regenerate, **({'scratch': scratch} if scratch else {})),
                nosubmit=nosubmit_mode, max_running=max_running, label=delta.suffix[1:])
        finally:
            _remove_custom_scripts(custom_scripts)
        if not nosubmit_mode:
            more, _left = _budget().offer_reserve(named=True)
            ids = list(ids or []) + [j for _, _, j in more if j]
            for name, cwd, j in more:
                if j:
                    _record(Path(cwd) / (Path(name).stem + delta.suffix), j)
        if ids:
            print(f"\nSubmitted {len(ids)} job(s): {', '.join(ids)}")
        if nosubmit_mode:
            failed = refused + sum(1 for n in names if not (Path(data_folder) / f"{n}.sh").exists())
        else:
            failed = refused + max(0, len(names) - len(ids))
        return _finish(nosubmit_mode, failed, len(names) + refused)

    submitted_job_ids = []
    held_names = []
    failed = 0
    try:
        # Process each deck
        for file_name in d12_files:
            submit_name = file_name.split(delta.suffix)[0]

            if nosubmit_mode:
                print(f"Generating script for: {file_name}")
            else:
                print(f"Processing: {file_name}")
            if _refuse_unusable_name(file_name):
                failed += 1
                continue

            # a deck of this kind known to fail (said why)
            if delta.refused(data_folder, file_name, submit_name, nosubmit_mode):
                failed += 1
                continue

            # Change to the directory containing the deck
            original_dir = os.getcwd()
            os.chdir(data_folder)

            # Generate or use existing script
            sh_script, was_generated = delta.generate_or_use_script(
                generators[file_name], submit_name, data_folder, overwrite_sh,
                regenerate=submit_name in regenerate, **({'scratch': scratch} if scratch else {})
            )

            if sh_script:
                if nosubmit_mode:
                    if was_generated:
                        print(f"  ✓ Generated script: {sh_script.name}")
                    else:
                        print(f"  ✓ Using existing script: {sh_script.name}")
                else:
                    # Submit the script
                    if sh_script.exists():
                        print(f"  Submitting: {sh_script.name}")
                        # through MACE's user-wide queue budget (mace/queue/budget.py)
                        submit_result = _budget_sbatch(['sbatch', sh_script.name])   # _note_submission() inside
                        if submit_result.held:
                            held_names.append(sh_script.name)
                            print(f"  Not submitted now: {sh_script.name} ({submit_result.message})")
                        elif not submit_result.submitted:
                            failed += 1
                            print(f"  Warning: Failed to submit {sh_script.name}")
                            if submit_result.message:
                                print(f"    {submit_result.message}")
                            _site_hint(submit_result.message)
                        else:
                            job_id = submit_result.job_id
                            if job_id:
                                submitted_job_ids.append(job_id)
                                print(f"  ✓ Submitted successfully (job {job_id})")
                                try:        # MACE's local queue took it: where it runs, at most how many cores
                                    from mace.submission.scheduler.local import queued_line
                                    if (note := queued_line(job_id)):
                                        print(f"  {note}")
                                except ImportError:     # a bare script run without the mace package
                                    pass
                                _record(os.path.join(data_folder, file_name), job_id)
                            else:
                                print(f"  ✓ Submitted successfully")
                    else:
                        failed += 1
                        print(f"  Error: Script {sh_script.name} not found")
            else:
                failed += 1
                print(f"  Error: Failed to generate/find script for {file_name}")

            # Return to original directory
            os.chdir(original_dir)

        if held_names and not nosubmit_mode:
            # untracked: no row to hold them in; the reserve only after a yes
            more, left = _budget().offer_reserve(named=True)
            submitted_job_ids.extend(j for _, _, j in more if j)
            for name, cwd, j in more:
                if j:
                    _record(Path(cwd) / (Path(name).stem + delta.suffix), j)
            failed += len(left)
        if submitted_job_ids and not nosubmit_mode:
            print(f"\nSubmitted {len(submitted_job_ids)} job(s): "
                  f"{', '.join(submitted_job_ids)}")

    finally:
        # Cleanup: Remove temporary custom script if created
        _remove_custom_scripts(custom_scripts)

    return _finish(nosubmit_mode, failed, len(d12_files))


def _finish(nosubmit_mode, failed, total):
    """The closing line of a run, and its exit status: 1 when any deck was
    not submitted (or, with --nosubmit, got no job script)."""
    if nosubmit_mode:
        if failed:
            print(f"\nScript generation incomplete: {failed} of {total} job script(s) not written (see above).")
            return 1
        print(f"\nScript generation complete. Scripts are ready for submission.")
        return 0
    if not failed:
        try:                # MACE's local queue: mace status lists it (mace monitor reads SLURM's queue)
            from mace.submission.scheduler.local import in_use
            tracker = "mace status" if in_use() else "mace monitor"
        except ImportError:  # a bare script run without the mace package
            tracker = "mace monitor"
        print(f"\nSubmission complete. Use '{tracker}' to track job status.")
        return 0
    if failed >= total:
        print(f"\nSubmission failed: none of the {total} job(s) was submitted (see above).")
    else:
        print(f"\nSubmission incomplete: {failed} of {total} job(s) not submitted (see above). "
              f"Use 'mace monitor' to track the others.")
    return 1


# What a .d12 submission does differently from a .d3 one (properties._D3).
# The functions are looked up when called, so a patch of one of this
# module's names reaches the core as it reached main().
_D12 = SimpleNamespace(
    suffix=".d12", label="D12", to_submit="D12", kind="scf", template="submitcrystal23.sh",
    says_walltime=True,
    tag=lambda calc_type: f"_{calc_type.lower()}",
    default_resources=lambda *a: get_default_d12_resources(*a),
    configure_interactive_resources=lambda *a: configure_interactive_resources(*a),
    create_custom_slurm_script=lambda *a: create_custom_slurm_script(*a),
    site_generator=lambda *a: _site_generator(*a),
    generate_or_use_script=lambda *a, **k: generate_or_use_script(*a, **k),
    before_submit=lambda data_folder, decks: warn_missing_external_geometry(
        Path(data_folder) / f for f in decks),
    array_kept=lambda *a: _d12_array_kept(*a),
    refused=lambda *a: _d12_refused(*a),
)

if __name__ == "__main__":
    sys.exit(main())
