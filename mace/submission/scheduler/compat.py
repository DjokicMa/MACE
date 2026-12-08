"""The SLURM compatibility block (decision 55; contracts/CODES.md §14 K3).

Every job script MACE writes is a SLURM script whose body reads a few
``$SLURM_*`` variables (``DIR=$SLURM_SUBMIT_DIR``, ``mpirun -n "$SLURM_NTASKS"``,
the array wrapper's ``$SLURM_ARRAY_TASK_ID``). A backend that is not SLURM runs
that body unchanged after this block, which exports those variables from its
own values; a SLURM script itself never gets the block (K1: byte-identical).

``block(values, guard=None, cd=None)`` returns the lines: ``values`` maps each
name of ``MAPPED`` the backend knows to a ready shell word (the caller quotes a
literal with ``shlex.quote``; a word like ``"$PBS_O_WORKDIR"`` goes in as it
is), and a name not in ``values`` is not exported. ``cd`` (a shell word) first
enters that folder (``cd <word> || exit 1``); ``guard`` (a variable name) wraps
everything in ``if [ -n "${<guard>:-}" ]; then ... fi``. The local queue
(backend ``none``) writes it with literal values and no guard; the PBS backend
(MACE 1.1.7 P5-F) adds its own values, ``cd`` and guard. Stdlib only.
"""
from __future__ import annotations

from typing import Dict, List, Optional

# the $SLURM_* variables a MACE job script reads (CODES K3), and the array job id the array wrapper reads
MAPPED = ("SLURM_SUBMIT_DIR", "SLURM_JOB_ID", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK", "SLURM_ARRAY_TASK_ID",
          "SLURM_JOB_NAME", "SLURM_ARRAY_JOB_ID")
HEADER = "# MACE scheduler compatibility block: the SLURM variables the job script below reads"


def block(values: Dict[str, str], guard: Optional[str] = None, cd: Optional[str] = None) -> List[str]:
    """The block's lines (no trailing newlines), in ``MAPPED`` order."""
    unknown = sorted(set(values) - set(MAPPED))
    if unknown:
        raise ValueError("not a mapped SLURM variable: " + ", ".join(unknown))
    body = []
    if cd:
        body.append(f"cd {cd} || exit 1")
    body += [f"export {name}={values[name]}" for name in MAPPED if name in values]
    if guard:
        body = [f'if [ -n "${{{guard}:-}}" ]; then'] + ["  " + line for line in body] + ["fi"]
    return [HEADER] + body
