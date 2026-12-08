"""CRYSTAL's recovery handlers, keyed by the handler names ``recovery_config.yaml`` gives.

``recovery_handlers()`` is what ``CrystalBackend.recovery_handlers()`` returns and what
``ErrorRecoveryEngine.attempt_recovery`` looks a handler up in: each name maps to the engine's own
method of that name (the same function object, called as ``fn(engine, calc, error_config)``). The
handler bodies stay methods of ``ErrorRecoveryEngine`` (``mace/recovery/recovery.py``).

Imports: the standard library only at module level; ``ErrorRecoveryEngine`` is imported inside
``recovery_handlers()``, so ``HANDLER_NAMES`` (what ``ErrorRecoveryEngine.known_handlers()`` reads)
loads no recovery engine.
"""
from typing import Any, Callable, Dict

#: The handler names a recovery configuration may give, in recovery_config.yaml's order.
HANDLER_NAMES = ("fixk_handler", "memory_handler", "convergence_handler", "timeout_handler",
                 "opt_fresh_start_handler", "finalrun_loop_handler", "cleanup_handler")


def recovery_handlers() -> Dict[str, Callable[..., Any]]:
    """{handler name: ``ErrorRecoveryEngine``'s method of that name}."""
    from mace.recovery.recovery import ErrorRecoveryEngine
    return {name: getattr(ErrorRecoveryEngine, name) for name in HANDLER_NAMES}
