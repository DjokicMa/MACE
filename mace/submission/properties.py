#!/usr/bin/env python3
"""
This script finds all .d3 files in the current directory and submits them for processing
by running submit_prop.sh with a parameter of 100 for each file.
"""
import os, sys, math
import re
import subprocess
import linecache
import shutil
import itertools
from pathlib import Path
from types import SimpleNamespace


# The submit helpers .d12 and .d3 decks share: one copy, in crystal.py.
# Each is importable from here as before, as the same object.
_SHARED = ("_budget", "_NoBudget", "_budget_sbatch", "_note_submission", "get_default_amd20_exclusion",
           "_site", "_site_account", "_site_check", "_site_hint", "_site_resources", "_memory_label",
           "_max_cores", "get_safe_integer_input", "prompt_node_exclusion", "_temp_generator",
           "remove_custom_slurm_script", "_job_name_helpers", "_refuse_unusable_name", "_reuse_conflicts",
           "_conflict_message", "_link_refusal", "_wrote_script", "_remove_custom_scripts", "check_existing_sh_file",
           "_finish", "_HINTS_SAID")
try:
    from mace.submission import crystal as _crystal
except ImportError:          # run as a bare script from mace/submission/
    import importlib.util
    _spec = importlib.util.spec_from_file_location("mace_crystal", Path(__file__).with_name("crystal.py"))
    _crystal = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_crystal)
globals().update({_name: getattr(_crystal, _name) for _name in _SHARED})
_submit_main = _crystal._submit_main      # CRYSTAL's submit core (main() below)


try:
    from mace.submission.crystal import extract_slurm_job_id
except ImportError:
    def extract_slurm_job_id(output):
        """Parse the SLURM job id ('Submitted batch job N') from sbatch stdout."""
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
            site.customize_file_in_place(custom_script, "prop", calc_type=calc_type, auto=auto)
            return script_to_use
        path, cleanup, _ = site.generator_for(script_to_use, "prop", data_folder, calc_type=calc_type, auto=auto)
    except site.SiteConfigError as exc:
        print(f"Error: {exc}")
        sys.exit(2)
    import atexit
    atexit.register(cleanup)
    return path


def get_default_d3_resources(calc_type=None, auto=None):
    """Get default SLURM resources for D3 calculations (with the site's
    [resources] job size and walltime, when set; [resources.<TYPE>] too for
    ``calc_type``)"""
    return _site_resources({
        'ntasks': _site().PROPERTIES_NTASKS,
        'memory': _site().PROPERTIES_MEMORY,
        'walltime': _site().default_walltime("prop", '2:00:00'),   # the partition's MaxTime when shorter
        'account': _site_account(),
        'node_exclusion': None  # no node exclusion by default (--exclude-*, [crystal] node_features)
    }, "prop", calc_type, auto)

def get_safe_memory_input(prompt, default):
    """Safely get memory input with validation"""
    while True:
        user_input = input(prompt).strip()
        if not user_input:
            return default
        # Simple validation for memory format (e.g., 80G, 1024M)
        if re.match(r'^\d+[GM]B?$', user_input.upper()):
            return user_input.upper().rstrip('B')  # Remove trailing B if present
        else:
            print("Please enter memory in format like '80G' or '1024M'")

def get_safe_walltime_input(prompt, default):
    """Safely get walltime input with validation"""
    while True:
        user_input = input(prompt).strip()
        if not user_input:
            return default
        # Simple validation for walltime format (e.g., 2:00:00, 12:00:00, 1-12:00:00)
        if re.match(r'^(\d+-\d{1,2}:\d{2}:\d{2}|\d{1,3}:\d{2}:\d{2}|\d{1,2}:\d{2})$', user_input):
            return user_input
        else:
            print("Please enter walltime in format like '2:00:00', '12:00:00', or '1-12:00:00'")

def configure_interactive_resources(calc_type=None, decks=(), auto=None):
    """Interactively configure SLURM resources for D3 calculations
    (``calc_type``: the decks' type, when it has site settings of its own;
    ``auto``: their size-aware suggestion)"""
    print("\n" + "="*60)
    print("INTERACTIVE SLURM RESOURCE CONFIGURATION")
    print("="*60)

    default_resources = get_default_d3_resources(calc_type, auto)
    conf = _site().safe_load()          # the account's words: the PBS line on a PBS site

    if auto:
        names = ", ".join(decks[:3]) + (", ..." if len(decks) > 3 else "")
        print(f"{calc_type} decks ({len(decks)}: {names}); defaults suggested from their size ([resources] auto):")
        print(f"  {auto['reason']}")
    elif calc_type:
        names = ", ".join(decks[:3]) + (", ..." if len(decks) > 3 else "")
        print(f"{calc_type} decks ({len(decks)}: {names}); defaults from [resources.{calc_type}]:")
    else:
        print("Default SLURM resources for CRYSTAL D3 property calculations:")
    print(f"  • Cores (ntasks): {default_resources['ntasks']}")
    mem_label, mem_key = _memory_label(default_resources)
    print(f"  • {'Total Memory' if mem_label == 'Total memory' else mem_label}: {default_resources[mem_key]}")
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

    # Calculate per-CPU memory for display
    mem_str = default_resources.get('memory', '').upper()
    if mem_str.endswith('G'):
        mem_val = int(mem_str.rstrip('G'))
        per_cpu_gb = mem_val // default_resources['ntasks']
        print(f"  • Memory per CPU: ~{per_cpu_gb}G ({default_resources['memory']} ÷ {default_resources['ntasks']} cores)")

    print("\n📊 D3 Resource Notes:")
    print("  • BAND calculations: Memory-intensive, especially for large k-point meshes")
    print("  • DOSS calculations: Moderate memory, time depends on energy range/resolution")
    print("  • TRANSPORT calculations: High memory for Boltzmann transport equations")
    print("  • CHARGE+POTENTIAL: High memory for charge density and potential maps")
    print("  • ORBITALS: As a NEWK on its mesh (Γ or IS 2); writes one Molden file per k point")
    print("  • COOP: As a DOSS on its NEWK mesh; COOP/COHP itself takes seconds")
    print("  • XFAC: Seconds, from the SCF's density matrix (no NEWK)")
    print("  • SPOLBP: Two NEWK + POLARI runs as a DOSS's NEWK, then seconds for SPOLBP")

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

    # Total Memory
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
    print(f"  • {'Total Memory' if mem_label == 'Total memory' else mem_label}: {resources[mem_key]}")
    print(f"  • Walltime: {resources['walltime']}")
    print(f"  • Account: {_site().account_shown(resources['account'], conf)}")
    if resources.get('node_exclusion'):
        print(f"  • Node Exclusion: {resources['node_exclusion']}")

    return resources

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
        elif line.startswith("echo '#SBATCH --mem=") or line.startswith("echo '#SBATCH --mem-per-cpu="):
            # the site's memory form when it set one (site.memory_line), else this line's
            site_line = _site().memory_line(line, resources)
            if site_line:
                modified_lines.append(site_line)
            elif line.startswith("echo '#SBATCH --mem="):
                modified_lines.append(f"echo '#SBATCH --mem={resources['memory']}' >> $1.sh")
            else:
                modified_lines.append(line)
            last_sbatch_line = len(modified_lines) - 1
        elif line.startswith("echo '#SBATCH -A ") or line.rstrip() == _site().ACCOUNT_MARKER:
            # the template's account place (the marker) or a copy's line: the answer's -A line; None: no line and
            # no marker, so the site's account is not added later (customize_file_in_place)
            if resources.get('account'):
                modified_lines.append(f"echo '#SBATCH -A {resources['account']}' >> $1.sh")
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
                                   f"submit_prop_custom_{os.getpid()}{tag}.sh")


def wavefunction_problem(data_folder, submit_name):
    """'missing' or 'empty' when <name>.f9, the wavefunction a properties job
    reads (its job script stages it as fort.9), is not usable; else None."""
    f9 = Path(data_folder) / f"{submit_name}.f9"
    try:
        return None if f9.stat().st_size > 0 else 'empty'
    except OSError:
        return 'missing'


def _refuse_without_wavefunction(data_folder, submit_name):
    """Say why a .d3 is not submitted when its .f9 is missing or empty, and
    return True; False when it can be submitted."""
    problem = wavefunction_problem(data_folder, submit_name)
    if not problem:
        return False
    print(f"  Error: {submit_name}.f9 is {problem} in {data_folder} - a properties job reads the "
          f"wavefunction of its SCF run from it. Copy that run's .f9 next to {submit_name}.d3 as "
          f"{submit_name}.f9 and submit again. Not submitted.")
    return True


def _refuse_orbitals_problem(data_folder, submit_name):
    """Say why an ORBITALS deck is not submitted when it is known to fail
    (ICAR and ILOC on one line, ILOC not 0, a two-component parent; as
    `mace preflight` checks it) and return True; False otherwise."""
    try:
        from mace.submission.preflight import is_orbitals_deck, orbitals_deck_problem, read_deck
    except ImportError:  # run as a script from mace/submission/
        from preflight import is_orbitals_deck, orbitals_deck_problem, read_deck
    deck = Path(data_folder) / f"{submit_name}.d3"
    try:
        text = read_deck(deck)
    except OSError:
        return False
    if not is_orbitals_deck(text):
        return False
    problem = orbitals_deck_problem(deck, text)
    if not problem:
        return False
    print(f"  Error: {submit_name}.d3: {problem}. Not submitted.")
    return True


def _refuse_spolbp_units(data_folder, submit_name):
    """SPOLBP's third deck reads the unit 27 of its two POLARI runs as units 28 and 29: copy <name>_ref.f27 and
    <name>_pol.f27 to <name>.f28 and <name>.f29 (the job script stages them) and return False; when one is not
    there, say which run is missing and return True."""
    try:
        from mace.codes.crystal.properties import spolbp
    except ImportError:  # run as a script from mace/submission/
        return False
    deck = Path(data_folder) / f"{submit_name}.d3"
    if not spolbp.is_spolbp_deck(deck):
        return False
    why = spolbp.stage_units(deck)
    if why is None:
        print(f"  {submit_name}_ref.f27 -> {submit_name}.f28, {submit_name}_pol.f27 -> {submit_name}.f29")
        return False
    print(f"  Error: {why}. Not submitted.")
    return True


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
        print(reused_script_warning(Path(script_path).name, properties=True))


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
        # another input's script (NiO.sh written for NiO.d12) is never used for this deck
        other, refusal = _crystal.other_input_script(existing_sh, Path(data_folder) / f"{submit_name}.d3")
        if refusal:
            print(f"  Error: {refusal}")
            return None, False

    if existing_sh.exists() and not overwrite_sh and not regenerate and not other:
        print(f"  Using existing script: {existing_sh.name}")
        _warn_if_pre_guard(existing_sh)
        if scratch:
            _crystal._refuse_without_scratch(existing_sh, scratch)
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
                _crystal._add_scratch(existing_sh, scratch, script_to_use)
            _site().say_script_account(existing_sh)
            _wrote_script(existing_sh)
            return existing_sh, True  # (script_path, was_generated)
        else:
            if result.returncode != 0 and result.stderr:
                print(f"  Script generator error: {result.stderr.strip()}")
            return None, False

def main():
    """Main function to submit D3 property files"""
    return _submit_main(_D3)


def _d3_array_kept(names, data_folder, nosubmit_mode):
    """The array's decks without those the loop would refuse (said why)."""
    if nosubmit_mode:
        return names
    # never queue a properties job without the wavefunction it reads
    return [n for n in names if not _refuse_without_wavefunction(data_folder, n)
            and not _refuse_orbitals_problem(data_folder, n) and not _refuse_spolbp_units(data_folder, n)]


def _d3_refused(data_folder, file_name, submit_name, nosubmit_mode):
    """True (said why) for a .d3 the one-job-per-deck loop skips."""
    # never queue a properties job without the wavefunction it reads
    if not nosubmit_mode and _refuse_without_wavefunction(data_folder, submit_name):
        return True
    # nor an ORBITALS deck known to fail (mace preflight's check)
    if not nosubmit_mode and _refuse_orbitals_problem(data_folder, submit_name):
        return True
    # nor SPOLBP's third deck before its two POLARI runs have written their unit 27
    if not nosubmit_mode and _refuse_spolbp_units(data_folder, submit_name):
        return True
    return False


# The D3 delta of CRYSTAL's submit core (crystal._submit_main; crystal._D12
# is the .d12 one). The functions are looked up when called, so a patch of
# one of this module's names reaches the core as it reached main().
_D3 = SimpleNamespace(
    suffix=".d3", label="D3", to_submit="D3 property", kind="prop", template="submit_prop.sh",
    says_walltime=False,
    tag=lambda calc_type: "_" + calc_type.lower().replace("+", "_"),
    default_resources=lambda *a: get_default_d3_resources(*a),
    configure_interactive_resources=lambda *a: configure_interactive_resources(*a),
    create_custom_slurm_script=lambda *a: create_custom_slurm_script(*a),
    site_generator=lambda *a: _site_generator(*a),
    generate_or_use_script=lambda *a, **k: generate_or_use_script(*a, **k),
    before_submit=lambda data_folder, decks: None,
    array_kept=lambda *a: _d3_array_kept(*a),
    refused=lambda *a: _d3_refused(*a),
)

if __name__ == "__main__":
    sys.exit(main())
