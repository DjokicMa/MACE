"""P5-B: the single owners in mace/submission/site.py (1.1.7, phases/P5.md tasks 2-5).

- The templates' built-in job size has one Python home, site.TEMPLATE_RESOURCES and
  site.TEMPLATE_WALLTIME; site.RESOURCE_LINES (the same numbers as template text) is built from it.
- site.KNOWN (the site.toml keys MACE reads) is the core's tables plus CrystalSite().site_tables(),
  in the order it always had (golden item 10 pins it); importing site loads CRYSTAL's site module
  and nothing else of mace.codes.
- The template paths and names stay site.TEMPLATES'; the planner's defaults and script names stay
  byte for byte what they were at a5c55bbe.
- One memory rule (P5-mem, listed): site.memory_line, which every job-script editor asks first,
  writes a step's own memory key in its own form when the plan has no mem_form.

Every value below was recorded at a5c55bbe (P5-B step 0).
"""
import hashlib
import json
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

from mace.codes.crystal.site import CrystalSite
from mace.submission import site
from mace.workflow import planner_resources

PROPERTIES = ("BAND", "DOSS", "TRANSPORT", "CHARGE+POTENTIAL", "ORBITALS", "COOP", "XFAC", "SPOLBP")

# site.py:225-233 at a5c55bbe
RESOURCE_LINES_BASE = {
    "scf": {"cpus_per_task": "echo '#SBATCH --cpus-per-task=1' >> $1.sh",
            "ntasks": "echo '#SBATCH --ntasks=32' >> $1.sh",
            "nodes": "echo '#SBATCH -N 1' >> $1.sh",
            "memory": "echo '#SBATCH --mem-per-cpu=5G' >> $1.sh"},
    "prop": {"cpus_per_task": "echo '#SBATCH --cpus-per-task=1' >> $1.sh",
             "ntasks": "echo '#SBATCH --ntasks=8' >> $1.sh",
             "nodes": "echo '#SBATCH -N 1' >> $1.sh",
             "memory": "echo '#SBATCH --mem=80G' >> $1.sh"}}

# site.py:149-158 at a5c55bbe, in its order (and P5-E's [scheduler] after [workflow])
KNOWN_BASE = {"slurm": {"account", "partition", "qos", "constraint", "extra", "general_accounts", "detect_account",
                        "exclude_group", "exclude_group_partition"},                     # PX-ACCT: the account settings
              "modules": {"crystal", "crystal_minimum", "crystal_maximum", "python", "purge"},
              "queue": {"max_jobs", "reserve", "budget", "limit", "order", "followup_share", "sentinel",
                        "accounting_max_age_days"},                     # FIX-P456h: F456-64's age bound
              "local_run": {"gateway_message", "module_message", "max_time"},
              "resources": {"ntasks", "nodes", "cpus_per_task", "mem", "mem_per_cpu", "walltime", "auto",
                            "properties", "OPT", "SP", "FREQ", "ELASTIC", "EOS", "QHA", "CPHF",
                            "BAND", "DOSS", "TRANSPORT", "CHARGE+POTENTIAL", "ORBITALS", "COOP", "XFAC", "SPOLBP"},
              "mpi": {"launcher", "srun_mpi", "env"},
              "paths": {"scratch", "scratch_fallback"},
              "database": {"arrays"},                                         # the arrays materials.db stores
              "properties": {"dos_temperature_k"},                            # PG-DB0: the DOS carrier temperature
              "crystal": {"bin_dir", "scf", "properties", "node_features"},   # node_features: FIX-W12-AMD20
              "folders": {"allow", "partitions", "max_ntasks", "max_walltime"},
              "workflow": {"parent_search"},
              "scheduler": {"backend", "none", "pbs_variant", "pbs_account_directive", "pbs_account_default"}}      # P5-E: [scheduler] backend (README W19 §6.1 Q7 (a)); P5-I: [scheduler.none] cores

# the shipped templates (CODES §14 K1: edited only as an approved listed change; Marcus, round 78 R6: the SciPy-bundle module, the callback pre-check, the FREQ restart files; round 116 "7 a": the SPOLBP units; round 140 "2B": no built-in account, the marker line)
TEMPLATE_SHA256 = {"scf": "7e5919c612e8ee93165c748442554a72ca09811d9905201370ee520611eb2a47",
                   "prop": "f97b4c0f27007658b8df5c01b0527fd37bccbcd4432d9fbd5c5fbd1514c47de5"}

# what `import mace.submission.site` loads of mace.codes and mace.core (a5c55bbe: no mace.codes)
CODES_AFTER_SITE = ["mace.codes", "mace.codes.crystal", "mace.codes.crystal.site"]
CORE_AFTER_SITE_BASE = ["mace.core", "mace.core.calc_types"]

# planner_resources.get_default_resources at a5c55bbe, per (script, calculation type), without a site
# file and with SITE_TOML: the keys the templates' job size sets (FIELDS), in the plan's order (the
# account and module keys between them depend on the cluster)
DEFAULTS_BASE = {
    "nosite": {
        "submitcrystal23.sh|OPT": [["ntasks", 32], ["nodes", 1], ["walltime", "7-00:00:00"], ["memory_per_cpu", "5G"], ["scratch_dir", "$SCRATCH/crys23"]],
        "submitcrystal23.sh|SP": [["ntasks", 32], ["nodes", 1], ["walltime", "3-00:00:00"], ["memory_per_cpu", "4G"], ["scratch_dir", "$SCRATCH/crys23"]],
        "submitcrystal23.sh|FREQ": [["ntasks", 32], ["nodes", 1], ["walltime", "7-00:00:00"], ["memory_per_cpu", "7G"], ["scratch_dir", "$SCRATCH/crys23"]],
        "submitcrystal23.sh|ELASTIC": [["ntasks", 32], ["nodes", 1], ["walltime", "7-00:00:00"], ["memory_per_cpu", "7G"], ["scratch_dir", "$SCRATCH/crys23"]],
        "submitcrystal23.sh|EOS": [["ntasks", 32], ["nodes", 1], ["walltime", "7-00:00:00"], ["memory_per_cpu", "5G"], ["scratch_dir", "$SCRATCH/crys23"]],
        "submitcrystal23.sh|QHA": [["ntasks", 32], ["nodes", 1], ["walltime", "7-00:00:00"], ["memory_per_cpu", "7G"], ["scratch_dir", "$SCRATCH/crys23"]],
        "submitcrystal23.sh|CPHF": [["ntasks", 32], ["nodes", 1], ["walltime", "7-00:00:00"], ["memory_per_cpu", "5G"], ["scratch_dir", "$SCRATCH/crys23"]],
        "submitcrystal23.sh|BAND": [["ntasks", 32], ["nodes", 1], ["walltime", "7-00:00:00"], ["memory_per_cpu", "5G"], ["scratch_dir", "$SCRATCH/crys23"]],
        "submitcrystal23.sh|DOSS": [["ntasks", 32], ["nodes", 1], ["walltime", "7-00:00:00"], ["memory_per_cpu", "5G"], ["scratch_dir", "$SCRATCH/crys23"]],
        "submitcrystal23.sh|TRANSPORT": [["ntasks", 32], ["nodes", 1], ["walltime", "7-00:00:00"], ["memory_per_cpu", "5G"], ["scratch_dir", "$SCRATCH/crys23"]],
        "submitcrystal23.sh|CHARGE+POTENTIAL": [["ntasks", 32], ["nodes", 1], ["walltime", "7-00:00:00"], ["memory_per_cpu", "5G"], ["scratch_dir", "$SCRATCH/crys23"]],
        "submitcrystal23.sh|ORBITALS": [["ntasks", 32], ["nodes", 1], ["walltime", "7-00:00:00"], ["memory_per_cpu", "5G"], ["scratch_dir", "$SCRATCH/crys23"]],
        "submitcrystal23.sh|COOP": [["ntasks", 32], ["nodes", 1], ["walltime", "7-00:00:00"], ["memory_per_cpu", "5G"], ["scratch_dir", "$SCRATCH/crys23"]],
        "submitcrystal23.sh|XFAC": [["ntasks", 32], ["nodes", 1], ["walltime", "7-00:00:00"], ["memory_per_cpu", "5G"], ["scratch_dir", "$SCRATCH/crys23"]],
        "submitcrystal23.sh|SPOLBP": [["ntasks", 32], ["nodes", 1], ["walltime", "7-00:00:00"], ["memory_per_cpu", "5G"], ["scratch_dir", "$SCRATCH/crys23"]],
        "submitcrystal23.sh|TAU": [["ntasks", 32], ["nodes", 1], ["walltime", "4-12:00:00"], ["memory_per_cpu", "4G"], ["scratch_dir", "$SCRATCH/crys23"]],
        "submitcrystal23.sh|OPT2": [["ntasks", 32], ["nodes", 1], ["walltime", "7-00:00:00"], ["memory_per_cpu", "5G"], ["scratch_dir", "$SCRATCH/crys23"]],
        "submitcrystal23.sh|BAND3": [["ntasks", 32], ["nodes", 1], ["walltime", "7-00:00:00"], ["memory_per_cpu", "5G"], ["scratch_dir", "$SCRATCH/crys23"]],
        "submit_prop.sh|OPT": [["ntasks", 8], ["nodes", 1], ["walltime", "2:00:00"], ["memory", "80G"], ["scratch_dir", "$SCRATCH/crys23/prop"]],
        "submit_prop.sh|SP": [["ntasks", 8], ["nodes", 1], ["walltime", "1:00:00"], ["memory", "64G"], ["scratch_dir", "$SCRATCH/crys23/prop"]],
        "submit_prop.sh|FREQ": [["ntasks", 8], ["nodes", 1], ["walltime", "2:00:00"], ["memory", "120G"], ["scratch_dir", "$SCRATCH/crys23/prop"]],
        "submit_prop.sh|ELASTIC": [["ntasks", 8], ["nodes", 1], ["walltime", "2:00:00"], ["memory", "120G"], ["scratch_dir", "$SCRATCH/crys23/prop"]],
        "submit_prop.sh|EOS": [["ntasks", 8], ["nodes", 1], ["walltime", "2:00:00"], ["memory", "80G"], ["scratch_dir", "$SCRATCH/crys23/prop"]],
        "submit_prop.sh|QHA": [["ntasks", 8], ["nodes", 1], ["walltime", "2:00:00"], ["memory", "120G"], ["scratch_dir", "$SCRATCH/crys23/prop"]],
        "submit_prop.sh|CPHF": [["ntasks", 8], ["nodes", 1], ["walltime", "2:00:00"], ["memory", "80G"], ["scratch_dir", "$SCRATCH/crys23/prop"]],
        "submit_prop.sh|BAND": [["ntasks", 8], ["nodes", 1], ["walltime", "2:00:00"], ["memory", "80G"], ["scratch_dir", "$SCRATCH/crys23/prop"]],
        "submit_prop.sh|DOSS": [["ntasks", 8], ["nodes", 1], ["walltime", "2:00:00"], ["memory", "80G"], ["scratch_dir", "$SCRATCH/crys23/prop"]],
        "submit_prop.sh|TRANSPORT": [["ntasks", 8], ["nodes", 1], ["walltime", "2:00:00"], ["memory", "80G"], ["scratch_dir", "$SCRATCH/crys23/prop"]],
        "submit_prop.sh|CHARGE+POTENTIAL": [["ntasks", 8], ["nodes", 1], ["walltime", "2:00:00"], ["memory", "80G"], ["scratch_dir", "$SCRATCH/crys23/prop"]],
        "submit_prop.sh|ORBITALS": [["ntasks", 8], ["nodes", 1], ["walltime", "2:00:00"], ["memory", "80G"], ["scratch_dir", "$SCRATCH/crys23/prop"]],
        "submit_prop.sh|COOP": [["ntasks", 8], ["nodes", 1], ["walltime", "2:00:00"], ["memory", "80G"], ["scratch_dir", "$SCRATCH/crys23/prop"]],
        "submit_prop.sh|XFAC": [["ntasks", 8], ["nodes", 1], ["walltime", "2:00:00"], ["memory", "80G"], ["scratch_dir", "$SCRATCH/crys23/prop"]],
        "submit_prop.sh|SPOLBP": [["ntasks", 8], ["nodes", 1], ["walltime", "2:00:00"], ["memory", "80G"], ["scratch_dir", "$SCRATCH/crys23/prop"]],
        "submit_prop.sh|TAU": [["ntasks", 8], ["nodes", 1], ["walltime", "1:00:00"], ["memory", "64G"], ["scratch_dir", "$SCRATCH/crys23/prop"]],
        "submit_prop.sh|OPT2": [["ntasks", 8], ["nodes", 1], ["walltime", "2:00:00"], ["memory", "80G"], ["scratch_dir", "$SCRATCH/crys23/prop"]],
        "submit_prop.sh|BAND3": [["ntasks", 8], ["nodes", 1], ["walltime", "2:00:00"], ["memory", "80G"], ["scratch_dir", "$SCRATCH/crys23/prop"]],
        "other.sh|OPT": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
        "other.sh|SP": [["ntasks", 16], ["nodes", 1], ["walltime", "1:00:00"], ["memory_per_cpu", "3G"]],
        "other.sh|FREQ": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "6G"]],
        "other.sh|ELASTIC": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "6G"]],
        "other.sh|EOS": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
        "other.sh|QHA": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "6G"]],
        "other.sh|CPHF": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
        "other.sh|BAND": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
        "other.sh|DOSS": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
        "other.sh|TRANSPORT": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
        "other.sh|CHARGE+POTENTIAL": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
        "other.sh|ORBITALS": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
        "other.sh|COOP": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
        "other.sh|XFAC": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
        "other.sh|SPOLBP": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
        "other.sh|TAU": [["ntasks", 16], ["nodes", 1], ["walltime", "2:00:00"], ["memory_per_cpu", "3G"]],
        "other.sh|OPT2": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
        "other.sh|BAND3": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
    },
    "site": {
        "submitcrystal23.sh|OPT": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23"], ["memory_per_cpu", "2G"], ["mem_form", "mem_per_cpu"]],
        "submitcrystal23.sh|SP": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23"], ["memory_per_cpu", "2G"], ["mem_form", "mem_per_cpu"]],
        "submitcrystal23.sh|FREQ": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23"], ["memory_per_cpu", "2G"], ["mem_form", "mem_per_cpu"]],
        "submitcrystal23.sh|ELASTIC": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23"], ["memory_per_cpu", "2G"], ["mem_form", "mem_per_cpu"]],
        "submitcrystal23.sh|EOS": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23"], ["memory_per_cpu", "2G"], ["mem_form", "mem_per_cpu"]],
        "submitcrystal23.sh|QHA": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23"], ["memory_per_cpu", "2G"], ["mem_form", "mem_per_cpu"]],
        "submitcrystal23.sh|CPHF": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23"], ["memory_per_cpu", "2G"], ["mem_form", "mem_per_cpu"]],
        "submitcrystal23.sh|BAND": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23"], ["memory_per_cpu", "2G"], ["mem_form", "mem_per_cpu"]],
        "submitcrystal23.sh|DOSS": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23"], ["memory_per_cpu", "2G"], ["mem_form", "mem_per_cpu"]],
        "submitcrystal23.sh|TRANSPORT": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23"], ["memory_per_cpu", "2G"], ["mem_form", "mem_per_cpu"]],
        "submitcrystal23.sh|CHARGE+POTENTIAL": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23"], ["memory_per_cpu", "2G"], ["mem_form", "mem_per_cpu"]],
        "submitcrystal23.sh|ORBITALS": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23"], ["memory_per_cpu", "2G"], ["mem_form", "mem_per_cpu"]],
        "submitcrystal23.sh|COOP": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23"], ["memory_per_cpu", "2G"], ["mem_form", "mem_per_cpu"]],
        "submitcrystal23.sh|XFAC": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23"], ["memory_per_cpu", "2G"], ["mem_form", "mem_per_cpu"]],
        "submitcrystal23.sh|SPOLBP": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23"], ["memory_per_cpu", "2G"], ["mem_form", "mem_per_cpu"]],
        "submitcrystal23.sh|TAU": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23"], ["memory_per_cpu", "2G"], ["mem_form", "mem_per_cpu"]],
        "submitcrystal23.sh|OPT2": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23"], ["memory_per_cpu", "2G"], ["mem_form", "mem_per_cpu"]],
        "submitcrystal23.sh|BAND3": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23"], ["memory_per_cpu", "2G"], ["mem_form", "mem_per_cpu"]],
        "submit_prop.sh|OPT": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23/prop"], ["memory", "40G"], ["mem_form", "mem"]],
        "submit_prop.sh|SP": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23/prop"], ["memory", "40G"], ["mem_form", "mem"]],
        "submit_prop.sh|FREQ": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23/prop"], ["memory", "40G"], ["mem_form", "mem"]],
        "submit_prop.sh|ELASTIC": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23/prop"], ["memory", "40G"], ["mem_form", "mem"]],
        "submit_prop.sh|EOS": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23/prop"], ["memory", "40G"], ["mem_form", "mem"]],
        "submit_prop.sh|QHA": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23/prop"], ["memory", "40G"], ["mem_form", "mem"]],
        "submit_prop.sh|CPHF": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23/prop"], ["memory", "40G"], ["mem_form", "mem"]],
        "submit_prop.sh|BAND": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23/prop"], ["memory", "40G"], ["mem_form", "mem"]],
        "submit_prop.sh|DOSS": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23/prop"], ["memory", "40G"], ["mem_form", "mem"]],
        "submit_prop.sh|TRANSPORT": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23/prop"], ["memory", "40G"], ["mem_form", "mem"]],
        "submit_prop.sh|CHARGE+POTENTIAL": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23/prop"], ["memory", "40G"], ["mem_form", "mem"]],
        "submit_prop.sh|ORBITALS": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23/prop"], ["memory", "40G"], ["mem_form", "mem"]],
        "submit_prop.sh|COOP": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23/prop"], ["memory", "40G"], ["mem_form", "mem"]],
        "submit_prop.sh|XFAC": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23/prop"], ["memory", "40G"], ["mem_form", "mem"]],
        "submit_prop.sh|SPOLBP": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23/prop"], ["memory", "40G"], ["mem_form", "mem"]],
        "submit_prop.sh|TAU": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23/prop"], ["memory", "40G"], ["mem_form", "mem"]],
        "submit_prop.sh|OPT2": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23/prop"], ["memory", "40G"], ["mem_form", "mem"]],
        "submit_prop.sh|BAND3": [["ntasks", 16], ["nodes", 1], ["walltime", "1-00:00:00"], ["scratch_dir", "$SCRATCH/crys23/prop"], ["memory", "40G"], ["mem_form", "mem"]],
        "other.sh|OPT": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
        "other.sh|SP": [["ntasks", 16], ["nodes", 1], ["walltime", "1:00:00"], ["memory_per_cpu", "3G"]],
        "other.sh|FREQ": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "6G"]],
        "other.sh|ELASTIC": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "6G"]],
        "other.sh|EOS": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
        "other.sh|QHA": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "6G"]],
        "other.sh|CPHF": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
        "other.sh|BAND": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
        "other.sh|DOSS": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
        "other.sh|TRANSPORT": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
        "other.sh|CHARGE+POTENTIAL": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
        "other.sh|ORBITALS": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
        "other.sh|COOP": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
        "other.sh|XFAC": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
        "other.sh|SPOLBP": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
        "other.sh|TAU": [["ntasks", 16], ["nodes", 1], ["walltime", "2:00:00"], ["memory_per_cpu", "3G"]],
        "other.sh|OPT2": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
        "other.sh|BAND3": [["ntasks", 16], ["nodes", 1], ["walltime", "4:00:00"], ["memory_per_cpu", "4G"]],
    },
}
SITE_TOML = ('[resources]\nntasks = 16\nmem_per_cpu = "2G"\nwalltime = "1-00:00:00"\n'
             '[resources.properties]\nmem = "40G"\n')
TYPES = list(site.RESOURCE_TYPES) + ["TAU", "OPT2", "BAND3"]
FIELDS = ("ntasks", "nodes", "walltime", "memory", "memory_per_cpu", "scratch_dir", "mem_form")


# ---------------------------------------------------------------- part 2: the tables
def test_resource_lines_equal_base():
    assert site.RESOURCE_LINES == RESOURCE_LINES_BASE
    assert [list(v) for v in site.RESOURCE_LINES.values()] == [list(v) for v in RESOURCE_LINES_BASE.values()]


@pytest.mark.parametrize("kind", ["scf", "prop"])
def test_resource_lines_follow_template_resources(kind):
    r = site.TEMPLATE_RESOURCES[kind]
    flag = {"mem": "--mem=", "mem_per_cpu": "--mem-per-cpu="}[r["mem_form"]]
    assert site.RESOURCE_LINES[kind]["memory"] == f"echo '#SBATCH {flag}{r['mem']}' >> $1.sh"
    assert site.RESOURCE_LINES[kind]["ntasks"] == f"echo '#SBATCH --ntasks={r['ntasks']}' >> $1.sh"
    text = site.TEMPLATES[kind].read_text().splitlines()
    for line in site.RESOURCE_LINES[kind].values():
        assert text.count(line) == 1, line


class _Planner(planner_resources.PlannerResourcesMixin):
    pass


def _site_env(monkeypatch, tmp_path, text):
    for k in ("MACE_SITE_CONFIG", "MACE_SLURM_NTASKS", "MACE_SLURM_MEM", "MACE_SLURM_MEM_PER_CPU",
              "MACE_SLURM_WALLTIME", "MACE_SLURM_ACCOUNT", "MACE_SLURM_PARTITION"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("MACE_MODULES_NO_PROFILE", "1")
    if text is not None:
        (tmp_path / "xdg" / "mace").mkdir(parents=True)
        (tmp_path / "xdg" / "mace" / "site.toml").write_text(text)


@pytest.mark.parametrize("with_site", [False, True])
def test_planner_defaults_equal_base(monkeypatch, tmp_path, with_site):
    _site_env(monkeypatch, tmp_path, SITE_TOML if with_site else None)
    want = DEFAULTS_BASE["site" if with_site else "nosite"]
    p = _Planner()
    got = {}
    for script in ("submitcrystal23.sh", "submit_prop.sh", "other.sh"):
        for t in TYPES:
            got[f"{script}|{t}"] = [[k, v] for k, v in p.get_default_resources(script, t).items() if k in FIELDS]
    assert got == want


def test_required_scripts_equal_base():
    p = _Planner()
    for t in TYPES + ["X"]:
        base = t.rstrip("0123456789")
        want = ["submit_prop.sh"] if base in PROPERTIES else ["submitcrystal23.sh"]
        assert p.get_required_scripts(t) == want, t


# ---------------------------------------------------------------- part 3: KNOWN
def test_known_equals_base_in_order():
    assert site.KNOWN == KNOWN_BASE
    assert list(site.KNOWN) == list(KNOWN_BASE)
    assert all(type(v) is set for v in site.KNOWN.values())


def test_known_is_the_core_plus_crystal_site_tables():
    tables = CrystalSite().site_tables()
    for section, keys in tables.items():
        assert keys <= site.KNOWN[section] and keys is not site.KNOWN[section]
    assert tables["crystal"] == site.KNOWN["crystal"]
    assert tables["resources"] == set(site.RESOURCE_TYPES)


def test_site_tables_do_not_read_known(monkeypatch):
    """site.KNOWN is built from site_tables(), so site_tables() gives its [crystal] keys itself."""
    monkeypatch.setattr(site, "KNOWN", {})
    assert CrystalSite().site_tables()["crystal"] == {"bin_dir", "scf", "properties", "node_features"}


def test_import_site_loads_crystal_site_only():
    code = ("import sys; sys.path.insert(0, %r); import mace.submission.site; "
            "print(sorted(m for m in sys.modules if m.startswith('mace.codes'))); "
            "print(sorted(m for m in sys.modules if m.startswith('mace.core')))" % str(REPO_ROOT))
    r = subprocess.run([sys.executable, "-I", "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr
    codes, core = r.stdout.strip().splitlines()
    assert codes == repr(CODES_AFTER_SITE)
    assert core == repr(CORE_AFTER_SITE_BASE)


# ---------------------------------------------------------------- part 4: the template paths
def test_templates_unchanged():
    assert {k: v.relative_to(REPO_ROOT).as_posix() for k, v in site.TEMPLATES.items()} == {
        "scf": "mace/submission/submitcrystal23.sh", "prop": "mace/submission/submit_prop.sh"}
    assert {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in site.TEMPLATES.items()} == TEMPLATE_SHA256
    assert CrystalSite().job_template("scf") is site.TEMPLATES["scf"]


def test_planner_script_names_are_the_templates():
    p = _Planner()
    assert p.get_required_scripts("OPT") == [site.TEMPLATES["scf"].name]
    assert p.get_required_scripts("BAND") == [site.TEMPLATES["prop"].name]


# ---------------------------------------------------------------- part 1: one memory rule (P5-mem)
# site.memory_line: the directive every editor writes for a template's memory line. With mem_form
# it answers in that form; without it, a step holding exactly one memory key gets that key's form
# (P5-mem, tests/data/listed_changes/P5-mem.json); both or neither: None (the editor's own rule).
SCF_LINE = site.RESOURCE_LINES["scf"]["memory"]
PROP_LINE = site.RESOURCE_LINES["prop"]["memory"]
TOTAL, PER_CPU = "echo '#SBATCH --mem=9G' >> $1.sh", "echo '#SBATCH --mem-per-cpu=3G' >> $1.sh"
KEYS = {"memory": {"memory": "9G"}, "per_cpu": {"memory_per_cpu": "3G"},
        "both": {"memory": "9G", "memory_per_cpu": "3G"}, "neither": {}}
# (mem_form, keys) -> answer; a5c55bbe's answers except the four "absent + exactly one" cells
MEMORY_RULE = {("mem", "memory"): TOTAL, ("mem", "per_cpu"): None, ("mem", "both"): TOTAL, ("mem", "neither"): None,
               ("mem_per_cpu", "memory"): None, ("mem_per_cpu", "per_cpu"): PER_CPU,
               ("mem_per_cpu", "both"): PER_CPU, ("mem_per_cpu", "neither"): None,
               (None, "memory"): TOTAL, (None, "per_cpu"): PER_CPU, (None, "both"): None, (None, "neither"): None}


@pytest.mark.parametrize("line", [SCF_LINE, PROP_LINE])
@pytest.mark.parametrize("form,keys", sorted(MEMORY_RULE, key=str))
def test_memory_rule(line, form, keys):
    res = dict(KEYS[keys], ntasks=4)
    if form:
        res["mem_form"] = form
    assert site.memory_line(line, res) == MEMORY_RULE[(form, keys)]
    assert site.memory_line(line + "  ", res) == MEMORY_RULE[(form, keys)]


@pytest.mark.parametrize("res", list(KEYS.values()))
def test_memory_rule_other_lines(res):
    for line in ("echo '#SBATCH --ntasks=32' >> $1.sh", 'echo "#SBATCH --mem=80G" >> $1.sh', "#SBATCH --mem=80G"):
        assert site.memory_line(line, dict(res)) is None


# each editor on the shipped templates, for a step with the other key and no mem_form
STEPS = {"prop": ({"ntasks": 4, "walltime": "1:00:00", "memory_per_cpu": "3G"}, PER_CPU),
         "scf": ({"ntasks": 4, "walltime": "1:00:00", "memory": "9G"}, TOTAL)}


def _mem(text):
    return [l for l in text.splitlines() if l.startswith("echo '#SBATCH --mem")]


@pytest.mark.parametrize("kind", ["prop", "scf"])
def test_executor_writes_the_steps_memory(kind, tmp_path):
    from mace.workflow.executor import WorkflowExecutor
    ex = WorkflowExecutor.__new__(WorkflowExecutor)
    ex.work_dir, ex.isolation_mode = tmp_path, "isolated"
    res, want = STEPS[kind]
    out = ex.apply_script_customizations(site.TEMPLATES[kind].read_text(),
                                         {"resources": dict(res), "workflow_id": "workflow_20990101_000000"})
    assert _mem(out) == [want]


QUEUE = {"max_jobs": 950, "reserve_slots": 50, "max_submit_batch": 10, "max_recovery_attempts": 3}


@pytest.mark.parametrize("kind", ["prop", "scf"])
def test_planner_writes_the_steps_memory(kind, tmp_path):
    from mace.workflow.planner import WorkflowPlanner
    pl = WorkflowPlanner.__new__(WorkflowPlanner)
    pl.work_dir = tmp_path
    res, want = STEPS[kind]
    out = pl.apply_script_customizations(site.TEMPLATES[kind].read_text(),
                                         {"resources": dict(res), "workflow_id": "workflow_20990101_000000"}, QUEUE)
    assert _mem(out) == [want]


@pytest.mark.parametrize("kind", ["prop", "scf"])
def test_submit_i_writes_the_steps_memory(kind, tmp_path):
    """mace submit -i (.d3: properties.py, .d12: crystal.py) raised KeyError for these steps."""
    import shutil
    from mace.submission import crystal, properties
    mod = properties if kind == "prop" else crystal
    copy = tmp_path / site.TEMPLATES[kind].name
    shutil.copy(site.TEMPLATES[kind], copy)
    res, want = STEPS[kind]
    gen = mod.create_custom_slurm_script(str(copy), dict(res), "p5b")
    try:
        assert _mem(open(gen).read()) == [want]
    finally:
        mod.remove_custom_slurm_script(gen)


def _set_memory(step, key, value):
    slurm = step["slurm_config"]
    for t in [slurm.get("resources")] + [s.get("resources") for s in slurm.get("scripts", {}).values()]:
        if isinstance(t, dict):
            for k in ("memory", "memory_per_cpu", "mem_form"):
                t.pop(k, None)
            t[key] = value


def test_hand_edited_plan_through_workflow_execute(tmp_path):
    """The real path (P5-B step 0): `mace workflow --execute` on a plan whose BAND step was edited to
    memory_per_cpu 3G and whose OPT step to memory 9G, neither with mem_form. The BAND step's
    workflow_scripts/ template (every BAND job of the workflow is generated from it) and the OPT job
    submitted to (fake) SLURM carry them; at a5c55bbe they had --mem=80G and --mem-per-cpu=5G."""
    import shutil
    from fake_slurm import FakeSlurm
    from array_helpers import execute_plan
    from test_array_default_path_golden import _decks, _env, _mace
    fake = FakeSlurm(tmp_path)
    env = _env(tmp_path, fake)
    seed = tmp_path / "seed"
    _decks(seed / "decks", ["a_opt.d12"])
    p = _mace(seed, env, "workflow", "--quick-start", "--d12-dir", "decks", "--workflow", "full_electronic")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    (plan_file,) = (seed / "workflow_configs").glob("workflow_plan_*.json")
    plan = json.loads(plan_file.read_text())
    steps = plan["step_configurations"]
    (band,) = [k for k in steps if k.startswith("BAND")]
    (opt,) = [k for k in steps if k.startswith("OPT")]
    _set_memory(steps[band], "memory_per_cpu", "3G")
    _set_memory(steps[opt], "memory", "9G")
    run = tmp_path / "run"
    (run / "decks").mkdir(parents=True)
    shutil.copy(seed / "decks" / "a_opt.d12", run / "decks" / "a_opt.d12")
    plan.update(workflow_id="workflow_20991231_000003", input_directory=str(run / "decks"),
                input_files={"d12": [str(run / "decks" / "a_opt.d12")], "cif": []})
    (run / "plan.json").write_text(json.dumps(plan))
    before = len(fake.calls("sbatch"))
    p = execute_plan(run, env, "plan.json")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    name = steps[band]["slurm_config"]["scripts"]["submit_prop.sh"]["step_specific_name"]
    assert _mem((run / "workflow_scripts" / name).read_text()) == [PER_CPU]
    subs = fake.calls("sbatch")[before:]
    assert [l for c in subs for l in (c.get("script_text") or "").splitlines()
            if l.startswith("#SBATCH --mem")] == ["#SBATCH --mem=9G"]
