"""The workflow planner's SLURM script and resource questions (moved from planner.py by P4-F, 1.1.7).

WorkflowPlanner inherits PlannerResourcesMixin; mace.workflow.planner re-imports the module functions,
so every old name keeps resolving there. Bodies are byte-identical to planner.py's at the move.
"""
from typing import Any, Dict, List

from mace.utils import ui
from mace.utils.piped_answers import read_answer, stop_if_out_of_step
from mace.workflow.common.constants import PROPERTIES_MEMORY, PROPERTIES_NTASKS


def _site_plan_resources(calc_type=None):
    """account / module (/ partition / python_modules) for a new plan (mace/submission/site.py)."""
    from mace.submission import site
    try:
        return site.plan_resources(calc_type=calc_type)
    except site.SiteConfigError as exc:
        ui.err(f"Error: {exc}")
        raise SystemExit(2)


def _site_account():
    from mace.submission import site
    return site.account()


def _site_overlay(resources, kind, calc_type=None, auto=None):
    """``resources`` with the site's [resources] job size and walltime, and
    [resources.<TYPE>] for ``calc_type`` (site.overlay_resources); below
    them the size-aware suggestion ``auto``."""
    from mace.submission import site
    try:
        return site.overlay_resources(resources, site.load_resolved(), kind, calc_type, auto)
    except site.SiteConfigError:
        return resources


def _folder_walltime(kind):
    """The walltime a project folder's mace-folder.toml sets for ``kind``, or None."""
    from mace.submission import site
    try:
        return site.folder_walltime(site.load_resolved(), kind)
    except site.SiteConfigError:
        return None


def _fallback_account(name):
    """``name`` where it is one of the user's SLURM accounts or that cannot be told here, else None (name-free:
    site.is_member). Kept so the planner's old names still resolve (tests/test_planner_resources.py)."""
    from mace.submission import site
    return None if site.is_member(name) is False else name


def _account_label(resources):
    """The account a step's job script gets, as shown in the planner: the
    plan's own (None: the SLURM default account), else the site's."""
    from mace.submission import site
    conf = site.safe_load()             # the account's words: the PBS line on a PBS site
    if "account" in resources:
        return site.account_label(resources["account"], conf)
    return site.account_label(_site_account(), conf)


class PlannerResourcesMixin:
    """WorkflowPlanner's SLURM script and resource questions."""

    def configure_slurm_scripts(self, calc_type: str, step_num: int) -> Dict[str, Any]:
        """Configure and copy SLURM submission scripts for this calculation step"""
        ui.info(f"    Configuring SLURM scripts for {calc_type} step {step_num}")

        # Determine which scripts are needed
        scripts_needed = self.get_required_scripts(calc_type)

        slurm_config = {"scripts": {}, "resources": {}, "modules": {}}

        for script_name in scripts_needed:
            ui.info("      Setting up the job script templates...")
            script_config = self.setup_slurm_script(script_name, calc_type, step_num)
            slurm_config["scripts"][script_name] = script_config

        return slurm_config

    def get_required_scripts(self, calc_type: str) -> List[str]:
        """Determine which SLURM scripts are needed for a calculation type"""
        # Extract base calculation type (remove numbers)
        base_type = calc_type.rstrip("0123456789")

        if base_type in ["OPT", "SP", "FREQ"]:
            return ["submitcrystal23.sh"]
        elif base_type in ["BAND", "DOSS", "TRANSPORT", "CHARGE+POTENTIAL", "ORBITALS", "COOP", "XFAC", "SPOLBP"]:
            return ["submit_prop.sh"]
        else:
            return ["submitcrystal23.sh"]  # Default

    def setup_slurm_script(
        self, script_name: str, calc_type: str, step_num: int
    ) -> Dict[str, Any]:
        """Setup and customize a SLURM script for specific calculation"""

        # Get default resource settings based on script and calc type
        default_resources = self.get_default_resources(script_name, calc_type)

        ui.info(f"        Default resources for {calc_type}:")
        if getattr(self, "last_auto", None):
            ui.info(f"          Suggested from the inputs' size ([resources] auto): {self.last_auto['reason']}")
        ui.info(f"          Cores: {default_resources['ntasks']}")

        # Add calculation-specific resource explanations
        if calc_type.startswith("FREQ"):
            ui.info(f"          FREQ resource notes:")
            ui.info(f"            - Time scales with number of atoms (N_atoms × 2 displacements)")
            ui.info(f"            - Memory increases for CPHF/Raman calculations (~2-3x)")
            ui.info(f"            - Phonon dispersion needs more time (supercell calculations)")
        elif calc_type.startswith("SP"):
            ui.info(f"          SP resource notes:")
            ui.info(f"            - Single SCF calculation, typically faster than OPT")
            ui.info(f"            - Tight convergence may require +20-50% more iterations")

        # Display memory with clear indication of per-cpu vs total
        # This addresses user confusion about memory specifications in SLURM
        # submitcrystal23.sh uses --mem-per-cpu while submit_prop.sh uses --mem (total)
        if "memory_per_cpu" in default_resources:
            ui.info(f"          Memory per CPU: {default_resources['memory_per_cpu']}")
            # Try to calculate total memory
            mem_str = default_resources["memory_per_cpu"].upper()
            if mem_str.endswith("G") or mem_str.endswith("GB"):
                mem_val = int(mem_str.rstrip("GB"))
                total_mem_gb = mem_val * default_resources["ntasks"]
                ui.info(f"          Total Memory: {total_mem_gb}G ({default_resources['ntasks']} cores × {default_resources['memory_per_cpu']})")
            elif mem_str.endswith("M") or mem_str.endswith("MB"):
                mem_val = int(mem_str.rstrip("MB"))
                total_mem_mb = mem_val * default_resources["ntasks"]
                total_mem_gb = total_mem_mb // 1000
                ui.info(f"          Total Memory: ~{total_mem_gb}G ({default_resources['ntasks']} cores × {default_resources['memory_per_cpu']})")
        elif "memory" in default_resources:
            ui.info(f"          Total Memory: {default_resources['memory']}")
            # Try to calculate per-cpu memory
            mem_str = default_resources["memory"].upper()
            if mem_str.endswith("G") or mem_str.endswith("GB"):
                mem_val = int(mem_str.rstrip("GB"))
                per_cpu_gb = mem_val // default_resources["ntasks"]
                ui.info(f"          Memory per CPU: ~{per_cpu_gb}G ({default_resources['memory']} ÷ {default_resources['ntasks']} cores)")
            elif mem_str.endswith("M") or mem_str.endswith("MB"):
                mem_val = int(mem_str.rstrip("MB"))
                per_cpu_mb = mem_val // default_resources["ntasks"]
                per_cpu_gb = per_cpu_mb // 1000
                if per_cpu_gb > 0:
                    ui.info(f"          Memory per CPU: ~{per_cpu_gb}G ({default_resources['memory']} ÷ {default_resources['ntasks']} cores)")
                else:
                    ui.info(f"          Memory per CPU: ~{per_cpu_mb}M ({default_resources['memory']} ÷ {default_resources['ntasks']} cores)")
        else:
            ui.info(f"          Memory: N/A")

        ui.info(f"          Walltime: {default_resources['walltime']}")
        ui.info(f"          Account: {_account_label(default_resources)}")

        # the planner's one answer for every step (S-36): "no" takes the defaults without these questions; a
        # caller that kept no answer is asked per step
        ask = getattr(self, "resource_questions", True)

        # Ask user if they want to customize
        customize = ask and yes_no_prompt(
            f"        Customize resources for {calc_type} step {step_num}?", "no"
        )

        if customize:
            resources = self.get_custom_resources(default_resources, calc_type)
        else:
            resources = default_resources

        # Create script configuration
        script_config = {
            "source_script": script_name,
            "step_specific_name": f"{script_name.replace('.sh', '')}_{calc_type.lower()}_{step_num}.sh",
            "resources": resources,
            "customizations": [],
            "node_exclusion": None,
            "copy_to_workdir": True,
        }

        # Ask about node exclusion
        if self.node_manager and ask:
            exclude_nodes = yes_no_prompt(
                f"        Exclude specific nodes for {calc_type} jobs?", "no"
            )
            if exclude_nodes:
                exclude_str = self.prompt_node_exclusion()
                if exclude_str:
                    script_config["node_exclusion"] = exclude_str
                    ui.info(f"        Node exclusion configured: {exclude_str}")

        # Ask about additional customizations
        additional_custom = ask and yes_no_prompt(
            f"        Add custom SLURM directives for {calc_type}?", "no"
        )
        if additional_custom:
            customizations = self.get_additional_customizations(calc_type)
            script_config["customizations"] = customizations

        return script_config

    def get_default_resources(self, script_name: str, calc_type: str) -> Dict[str, Any]:
        """Get default resource settings for script and calculation type"""

        if script_name == "submitcrystal23.sh":
            # From the script analysis: 32 cores, 7 hours, 5G per core
            base_resources = {
                "ntasks": 32,
                "nodes": 1,
                "walltime": "7-00:00:00",
                "memory_per_cpu": "5G",
                "scratch_dir": "$SCRATCH/crys23",
                # account, CRYSTAL module (resolved once, now) and the site's
                # partition / Python modules: mace/submission/site.py
                **_site_plan_resources(calc_type),
            }
        elif script_name == "submit_prop.sh":
            # The properties built-ins (PROPERTIES_NTASKS cores, PROPERTIES_MEMORY
            # total), 2 hours
            base_resources = {
                "ntasks": PROPERTIES_NTASKS,
                "nodes": 1,
                "walltime": "2:00:00",
                "memory": PROPERTIES_MEMORY,
                "scratch_dir": "$SCRATCH/crys23/prop",
                # account, CRYSTAL module (resolved once, now) and the site's
                # partition / Python modules: mace/submission/site.py
                **_site_plan_resources(calc_type),
            }
        else:
            # Default fallback
            base_resources = {
                "ntasks": 16,
                "nodes": 1,
                "walltime": "4:00:00",
                "memory_per_cpu": "4G",
                # the account the site resolves (no name built in); None: no -A, the SLURM default
                "account": _site_account(),
                "account_source": "set" if _site_account() else "none",
            }

        # Apply calculation-specific scaling from workflows.yaml
        scaled_resources = self.apply_calc_type_scaling(base_resources, calc_type)
        # a project folder's walltime (mace-folder.toml [submit]) is a chosen value, never scaled
        if script_name in ("submitcrystal23.sh", "submit_prop.sh"):
            wt = _folder_walltime("scf" if script_name == "submitcrystal23.sh" else "prop")
            if wt:
                scaled_resources["walltime"] = wt

        # the site's [resources] job size and walltime ([resources.<TYPE>]
        # for this step's type), when set: the values as set, never scaled
        # (mace/submission/site.py)
        # Below them, when the site turned size-aware suggestions on for this
        # type ([resources] auto), the job size the plan's inputs suggest.
        self.last_auto = None
        if script_name in ("submitcrystal23.sh", "submit_prop.sh"):
            kind = "scf" if script_name == "submitcrystal23.sh" else "prop"
            self.last_auto = self._auto_suggestion(kind, calc_type)
            scaled_resources = _site_overlay(scaled_resources, kind, calc_type, self.last_auto)

        return scaled_resources

    def _auto_suggestion(self, kind: str, calc_type: str):
        """The size-aware suggestion for a ``calc_type`` step from the plan's
        inputs (``auto_inputs``: decks or CIFs), when the site turned them on;
        cached per type."""
        inputs = getattr(self, "auto_inputs", None)
        if not inputs:
            return None
        cache = self.__dict__.setdefault("_auto_cache", {})
        key = (kind, calc_type.rstrip("0123456789"))
        if key not in cache:
            from mace.submission import site
            basis = (getattr(self, "auto_cif_config", None) or {}).get("basis_set")
            cache[key] = site.auto_for_inputs(inputs, kind, key[1], basis=basis if isinstance(basis, str) else None)
        return cache[key]

    def apply_calc_type_scaling(
        self, resources: Dict[str, Any], calc_type: str
    ) -> Dict[str, Any]:
        """Apply calculation-type specific resource scaling"""

        # Extract base calculation type for scaling (handle numbered variants)
        base_type = calc_type.rstrip("0123456789")

        # Resource scaling based on workflows.yaml analysis
        scaling_rules = {
            "OPT": {"walltime_factor": 1.0, "memory_factor": 1.0},  # Standard - 7 days
            "SP": {
                "walltime_factor": 0.43,
                "memory_factor": 0.8,
            },  # 3 days (3/7 ≈ 0.43)
            "FREQ": {
                "walltime_factor": 1.0,
                "memory_factor": 1.5,
            },  # 7 days (N_atoms × 2 × OPT time)
            # properties: the built-in (or the site's) total memory as it is,
            # the one --mem every properties path writes
            "BAND": {
                "walltime_factor": 1.0,
                "memory_factor": 1.0,
            },
            "DOSS": {
                "walltime_factor": 1.0,
                "memory_factor": 1.0,
            },
            # the strained single points: the SP's job, 1.5x its walltime
            "TAU": {
                "walltime_factor": 0.645,
                "memory_factor": 0.8,
            },
            # opt2d12's modules: the OPT's week (each is many SCFs); strained
            # (ELASTIC) and displaced (QHA) cells lose the symmetry: FREQ's memory
            "ELASTIC": {"walltime_factor": 1.0, "memory_factor": 1.5},
            "EOS": {"walltime_factor": 1.0, "memory_factor": 1.0},
            "QHA": {"walltime_factor": 1.0, "memory_factor": 1.5},
            "CPHF": {"walltime_factor": 1.0, "memory_factor": 1.0},
        }

        # Use base type for lookup (so BAND2, BAND3 etc use BAND scaling)
        if base_type in scaling_rules:
            scaling = scaling_rules[base_type]
        elif (
            calc_type in scaling_rules
        ):  # Fallback for exact match (like OPT2 if explicitly defined)
            scaling = scaling_rules[calc_type]
        else:
            # No scaling if type not found
            return resources

        # Apply walltime scaling
        if "walltime" in resources:
            current_walltime = resources["walltime"]
            if "-" in current_walltime:
                # Format: D-HH:MM:SS
                days, time_part = current_walltime.split("-")
                hours = int(time_part.split(":")[0])
                total_hours = int(days) * 24 + hours
                new_total_hours = max(1, int(total_hours * scaling["walltime_factor"]))
                new_days = new_total_hours // 24
                new_hours = new_total_hours % 24
                resources["walltime"] = f"{new_days}-{new_hours:02d}:00:00"
            else:
                # Format: H:MM:SS (legacy)
                hours = int(current_walltime.split(":")[0])
                new_hours = max(1, int(hours * scaling["walltime_factor"]))
                resources["walltime"] = f"{new_hours}:00:00"

        # Apply memory scaling
        memory_factor = scaling["memory_factor"]
        if "memory_per_cpu" in resources:
            current_mem = resources["memory_per_cpu"]
            if current_mem.endswith("G"):
                mem_val = int(current_mem[:-1])
                new_mem = max(1, int(mem_val * memory_factor))
                resources["memory_per_cpu"] = f"{new_mem}G"
        elif "memory" in resources:
            current_mem = resources["memory"]
            if current_mem.endswith("G"):
                mem_val = int(current_mem[:-1])
                new_mem = max(1, int(mem_val * memory_factor))
                resources["memory"] = f"{new_mem}G"

        return resources

    def get_custom_resources(
        self, default_resources: Dict[str, Any], calc_type: str
    ) -> Dict[str, Any]:
        """Get custom resource settings from user"""
        resources = default_resources.copy()

        ui.info(f"        Customize resources for {calc_type}:")

        # Cores
        resources["ntasks"] = self.get_safe_integer_input(
            f"          Cores [{resources['ntasks']}]: ",
            default=resources["ntasks"],
            min_val=1,
            max_val=128,  # Adjust based on your cluster
        )

        # Memory
        if "memory_per_cpu" in resources:
            resources["memory_per_cpu"] = self.get_safe_memory_input(
                f"          Memory per CPU [{resources['memory_per_cpu']}]: ",
                default=resources["memory_per_cpu"],
            )
        elif "memory" in resources:
            resources["memory"] = self.get_safe_memory_input(
                f"          Total memory [{resources['memory']}]: ",
                default=resources["memory"],
            )

        # Walltime
        resources["walltime"] = self.get_safe_walltime_input(
            f"          Walltime [{resources['walltime']}]: ",
            default=resources["walltime"],
        )

        # Account (several SLURM accounts and none chosen, in a terminal: listed, and remembered when confirmed)
        from mace.submission import site

        choice = site.account_question(site.safe_load())
        if choice:
            resources["account"] = site.tui_account_answer(choice, resources.get("account"), " " * 10)
            resources["account_source"] = "set" if resources["account"] else "none"
            return resources
        new_account = input(
            f"          Account [{_account_label(resources)}] (none: no account line): "
        ).strip()
        if new_account:
            resources["account"] = None if new_account.lower() == "none" else new_account
            resources["account_source"] = "set" if resources["account"] else "none"

        return resources

    def get_additional_customizations(self, calc_type: str) -> List[Dict[str, str]]:
        """Get additional SLURM customizations from user"""
        customizations = []

        ui.info(f"        Additional SLURM directives for {calc_type}:")
        ui.info("        Enter SLURM directives (without #SBATCH). Press Enter when done.")

        # (5 was "--array=1-10": a 10-task array of copies of ONE material in
        # one scratch directory. Job arrays of many materials are `--array`
        # of mace submit / mace workflow; the other keys keep their numbers.)
        common_options = {
            "1": "--constraint=intel18",
            "2": "--exclude=node1,node2",
            "3": "--partition=gpu",
            "4": "--gres=gpu:1",
            "6": "Custom directive",
        }
        from mace.submission.job_array import ARRAY_DIRECTIVE_MESSAGE, is_array_directive
        from mace.utils.node_exclusion import msu_menus
        # intel18 is an MSU HPCC node feature: offered (and the example) only
        # there; the other numbers keep their meaning everywhere
        example = "--constraint=amd20"
        if not msu_menus():
            del common_options["1"]
            example = "--constraint=<feature>"

        ui.info("        Common options:")
        for key, option in common_options.items():
            ui.info(f"          {key}: {option}")
        ui.info("          Enter: Finish")

        # A directive is an sbatch option ("--constraint=amd20", "-C amd20");
        # anything else (an answer meant for another question) is asked again
        invalid = 0
        while True:
            prompt = "        Select option or enter custom directive: "
            choice = read_answer(prompt).strip()

            if not choice:
                break
            elif choice == "5" or is_array_directive(choice):
                # the old --array=1-10 preset, or a directive making one
                invalid += 1
                stop_if_out_of_step(invalid, prompt, "1-4, 6 or an sbatch option starting with -")
                ui.warn(f"        {ARRAY_DIRECTIVE_MESSAGE}")
            elif choice in common_options:
                if choice == "6":
                    while True:
                        prompt = "        Enter custom directive: "
                        custom = read_answer(prompt).strip()
                        if is_array_directive(custom):
                            invalid += 1
                            stop_if_out_of_step(invalid, prompt,
                                                "an sbatch option other than --array")
                            ui.warn(f"        {ARRAY_DIRECTIVE_MESSAGE}")
                            continue
                        if not custom or custom.startswith("-"):
                            break
                        invalid += 1
                        stop_if_out_of_step(invalid, prompt, "an sbatch option starting with -")
                        ui.warn(f"        A directive is an sbatch option, e.g. {example}")
                    if custom:
                        customizations.append(
                            {"directive": custom, "description": "Custom"}
                        )
                    invalid = 0
                else:
                    directive = common_options[choice]
                    customizations.append(
                        {"directive": directive, "description": f"Common: {directive}"}
                    )
            elif choice.startswith("-"):
                # Treat as custom directive
                customizations.append({"directive": choice, "description": "Custom"})
                invalid = 0
            else:
                invalid += 1
                stop_if_out_of_step(invalid, prompt, "1-6 or an sbatch option starting with -")
                ui.warn(f"        Enter 1-6, an sbatch option (e.g. {example}), "
                        "or press Enter to finish")

        return customizations


def yes_no_prompt(prompt: str, default: str = "yes") -> bool:
    """Get yes/no response from user with validation"""
    default_char = "Y/n" if default.lower() == "yes" else "y/N"

    invalid = 0
    while True:
        response = read_answer(f"{prompt} [{default_char}]: ").strip().lower()

        if not response:
            return default.lower() == "yes"

        if response in ["y", "yes", "true", "1"]:
            return True
        elif response in ["n", "no", "false", "0"]:
            return False
        else:
            invalid += 1
            stop_if_out_of_step(invalid, prompt, "yes or no")
            ui.warn(f"Invalid response '{response}'. Please enter yes/no (y/n).")
            continue
