"""The scheduler interface (decision 51; contracts/CODES.md §14): the registry
of job-scheduler backends and the one a site uses.

``[scheduler] backend`` in site.toml (``mace site set scheduler.backend``)
names it: ``"auto"`` (the default) takes SLURM where its tools are found,
then PBS Pro / OpenPBS / Torque (``pbs``, where qsub, qstat and qdel are found
and are not SLURM's wrappers), else MACE's local queue (``none``) except on a
login or gateway node
(``local_run.gateway_reason``, another scheduler's tools on ``PATH``, a
``login*`` host name, or a SLURM config without loaded tools), where it stays
``slurm`` so the user gets today's messages; a registered name takes that
backend, and one that cannot act here raises ``SchedulerUnavailable`` with the
reason. Every generator writes a SLURM header (K2); ``render_backend`` names
the backend that turns it into its own at generation time (``pbs``: #PBS lines
and the compatibility block), and ``for_site`` picks submit, the queue reads,
cancel and release.
Stdlib only at module level: callers import this function-locally.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from mace.submission.scheduler.base import MEMBERS, Scheduler, SchedulerUnavailable
from mace.submission.scheduler.none import NoneScheduler
from mace.submission.scheduler.pbs import PbsScheduler
from mace.submission.scheduler.slurm import SlurmScheduler

AUTO = "auto"
_REGISTRY: Dict[str, Scheduler] = {}


def register(backend: Scheduler) -> Scheduler:
    """Add ``backend`` (an instance) under its ``name``; the registry order is the ``auto`` order."""
    missing = [m for m in MEMBERS if not hasattr(backend, m)]
    if missing or not backend.name or backend.name == AUTO:
        raise ValueError(f"not a scheduler backend: {backend!r} (missing {', '.join(missing) or 'a name'})")
    _REGISTRY[backend.name] = backend
    return backend


def names() -> Tuple[str, ...]:
    return tuple(_REGISTRY)


def get(name: str) -> Scheduler:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"no scheduler backend {name!r}; the backends are {', '.join(_REGISTRY)}") from None


def choices() -> List[str]:
    """The values [scheduler] backend takes."""
    return [AUTO, *_REGISTRY]


def for_site(site=None, env: Optional[Dict[str, str]] = None) -> Scheduler:
    """The backend of ``site`` (a ``mace.submission.site.Site``; None: the
    settings ``env`` gives, built-in ones when they cannot be read, as the
    queue reads always worked). ``env`` also gives the PATH ``available`` looks on."""
    if site is None:
        site = _load(env)
    name = getattr(site, "scheduler", AUTO) or AUTO
    if name == AUTO:
        for backend in _REGISTRY.values():
            if backend.available(env)[0]:
                return backend
        return _REGISTRY["slurm"]
    backend = get(name)
    ok, why = backend.available(env)
    if not ok:
        raise SchedulerUnavailable(why)
    return backend


def render_backend(site) -> Scheduler:
    """The backend whose job scripts ``site`` gets (site.customize_generator_text): an explicit [scheduler]
    backend without an availability check (writing a script needs no scheduler tool), ``auto``'s pick here."""
    name = getattr(site, "scheduler", AUTO) or AUTO
    if name == AUTO:
        return for_site(site)
    return get(name)


def queue_hint(site=None) -> Optional[str]:
    """The command a person types to list their jobs when the site's backend is not SLURM (the workflow's hints),
    "" for MACE's local queue, whose own command is internal (``local.user_command``; ``mace status`` lists its
    jobs), else None (the texts name squeue)."""
    try:
        backend = for_site(site)
    except SchedulerUnavailable:
        return None
    if backend.name == "slurm":
        return None
    from mace.submission.scheduler.local import user_command
    return getattr(backend, "queue_hint", None) or user_command(backend.own_jobs_argv("$USER", "%i")) or ""


def _load(env):
    from mace.submission import site as site_mod
    try:
        return site_mod.load(env)
    except site_mod.SiteConfigError:
        # `mace site check` and every submit report the invalid setting; a queue read keeps today's default
        return site_mod.Site()


register(SlurmScheduler())
register(PbsScheduler())
register(NoneScheduler())

__all__ = ["AUTO", "MEMBERS", "Scheduler", "SchedulerUnavailable", "choices", "for_site", "get", "names",
           "queue_hint", "register", "render_backend"]
