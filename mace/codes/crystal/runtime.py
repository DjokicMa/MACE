"""How CRYSTAL runs at a site: the one owner of its runtime names and probe (CODES contract §4, §14).

- ``SCRATCH_SUBDIR``: the scratch subfolders of a local run (``$SCRATCH/<subdir>/<job>``);
  ``BINARIES``: the parallel executables the job scripts start by default (``[crystal] scf`` and
  ``properties`` change them); ``SERIAL_BINARY``: the serial ``crystal`` that ``mace preflight`` runs;
- ``builtin_module()``: the built-in CRYSTAL module, ``mace.submission.site.DEFAULTS["crystal"][0]``;
- ``generators()``: the two job script templates, ``site.TEMPLATES``;
- ``site_resolution()``: the CRYSTAL module(s) the job script loads;
- ``crystal_root()``: where the job script's CRYSTAL comes from, ``(source, root)``;
- ``serial_crystal(explicit, module_root=...)``: the serial ``crystal`` a preflight runs;
- ``runtime(site)``: the ``Runtime`` record ``CrystalBackend.runtime`` returns.

``mace.submission.local_run`` and ``mace.submission.preflight`` keep their old names as aliases of
these. Stdlib only at module level: ``mace.submission.site`` and ``mace.codes.base`` are imported
inside the functions (CODES L6), and ``local_run`` imports this module only when a name is used, so
``mace --help`` loads none of it.
"""
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

SCRATCH_SUBDIR = {"scf": "crys23", "prop": "crys23/prop"}
BINARIES = {"scf": "Pcrystal", "prop": "Pproperties"}
SERIAL_BINARY = "crystal"


def _site_mod():
    from mace.submission import site
    return site


def builtin_module() -> str:
    """The CRYSTAL module the job script templates load when the site sets none."""
    return _site_mod().DEFAULTS["crystal"][0]


def generators() -> Dict[str, Path]:
    """The job script templates by stage ("scf", "prop"): ``site.TEMPLATES``."""
    return dict(_site_mod().TEMPLATES)


def site_resolution(conf: Any = None):
    """The CRYSTAL module(s) the job script loads (mace/submission/site.py),
    so this probe and the generated script load the same module. ``conf`` is a
    loaded ``site.Site``, or None for this machine's site settings."""
    site = _site_mod()
    try:
        return site.crystal_module() if conf is None else site.crystal_module(site=conf)
    except site.SiteConfigError:
        return site.Resolution([builtin_module()], "built-in")


def crystal_root() -> Tuple[str, Optional[str]]:
    """Where the job script's CRYSTAL will come from: (source, root).

    The script runs `module purge; module load CRYSTAL/...` and uses the
    $EBROOTCRYSTAL that sets, so where `module` exists the same load is
    probed here. Without `module` (a workstation, the test stubs) the script
    keeps the $EBROOTCRYSTAL it inherits.
    """
    conf = _site_mod().safe_load()
    return _crystal_root(conf, site_resolution())


def _crystal_root(conf, res) -> Tuple[str, Optional[str]]:
    if conf.crystal_bin_dir and not res.modules:
        # [crystal] bin_dir: the executables are there, no module to load
        return "site", conf.crystal_bin_dir
    loads = "".join(f"module load {m} >/dev/null 2>&1 || exit 4\n" for m in res.modules)
    script = ("type module >/dev/null 2>&1 || exit 3\n"
              + ("module purge >/dev/null 2>&1\n" if conf.module_purge else "")
              + loads
              + (_site_mod().ROOT_FROM_PATH_LINE + "\n" if res.root_from_path else "")
              + 'printf "\\nMACE_EBROOTCRYSTAL=%s\\n" "$EBROOTCRYSTAL"\n')
    try:
        proc = subprocess.run(["bash", "--login", "-c", script], stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return "environment", os.environ.get("EBROOTCRYSTAL") or None
    if proc.returncode == 3:
        return "environment", os.environ.get("EBROOTCRYSTAL") or None
    for line in reversed((proc.stdout or "").splitlines()):
        if line.startswith("MACE_EBROOTCRYSTAL="):
            return "module", line.split("=", 1)[1].strip() or None
    return "module", None


def _usable(path: Optional[str]) -> Optional[str]:
    if path and os.path.isfile(path) and os.access(path, os.X_OK):
        return path
    return None


def site_bin_dir_crystal() -> Optional[str]:
    """<[crystal] bin_dir>/crystal when the site settings name a directory."""
    try:
        d = _site_mod().safe_load().crystal_bin_dir
    except Exception:  # boundary: site settings that cannot be read name no bin_dir (as preflight had it)
        return None
    return os.path.join(d, SERIAL_BINARY) if d else None


def serial_crystal(explicit: Optional[str] = None, *,
                   module_root: Optional[Callable[[], Optional[str]]] = None) -> Optional[str]:
    """The serial ``crystal`` a preflight runs, or None.

    Search order: the explicit path; ``$MACE_CRYSTAL_BIN``; the site's
    ``[crystal] bin_dir`` (when set, its ``crystal`` or None: the job scripts
    run that build); ``<root>/bin`` of ``module_root()``, the root the job
    script's own ``module`` lines give (None skips it), so a CRYSTAL already
    loaded or on PATH does not stand in for the build the job runs; then
    ``$EBROOTCRYSTAL/bin`` and ``crystal`` on PATH, where the probe gives no
    root (no ``module`` command, or the load fails) or that build has no
    serial ``crystal``. Never cached, so the answer always reflects the
    current environment.
    """
    if explicit:
        return _usable(os.path.expanduser(explicit))

    found = _usable(os.environ.get("MACE_CRYSTAL_BIN"))
    if found:
        return found

    # [crystal] bin_dir of the site settings: the job scripts' CRYSTAL. Its
    # serial crystal or nothing - never a build found somewhere else.
    site_crystal = site_bin_dir_crystal()
    if site_crystal is not None:
        return _usable(site_crystal)

    # the job script's own module lines: the build the job runs
    root = module_root() if module_root is not None else None
    if root:
        found = _usable(os.path.join(root, "bin", SERIAL_BINARY))
        if found:
            return found

    root = os.environ.get("EBROOTCRYSTAL")
    if root:
        found = _usable(os.path.join(root, "bin", SERIAL_BINARY))
        if found:
            return found

    return _usable(shutil.which(SERIAL_BINARY))


def runtime(site: Any = None):
    """How CRYSTAL runs at ``site`` (a loaded ``site.Site``, or None for this machine's site settings).

    One ``crystal_root`` probe (at most one login shell, only where ``module``
    exists and ``[crystal] bin_dir`` is unset), not cached: ``modules`` are
    the job script's module lines; ``binaries`` the ``scf``/``prop``
    executables (``[crystal] scf``/``properties``) and the ``serial`` one,
    each under the CRYSTAL found (``<root>/bin``, or ``bin_dir`` itself), else
    the bare name; ``env`` the ``EBROOTCRYSTAL`` the job script sets (the
    module's root, or ``bin_dir`` without its ``/bin``), empty where the
    script keeps what it inherits or the load fails.
    """
    from mace.codes.base import Runtime
    if site is None:
        conf = _site_mod().safe_load()
        res = site_resolution()
    else:
        conf, res = site, site_resolution(site)
    source, root = _crystal_root(conf, res)
    names = dict(zip(("scf", "prop"), conf.binaries()))
    names["serial"] = SERIAL_BINARY
    bindir = (root if source == "site" else os.path.join(root, "bin")) if root else None
    binaries = {k: os.path.join(bindir, v) if bindir else v for k, v in names.items()}
    env: Dict[str, str] = {}
    if source == "module" and root:
        env["EBROOTCRYSTAL"] = root
    elif source == "site" and root.endswith("/bin") and len(root) > 4:
        env["EBROOTCRYSTAL"] = root[:-4]
    return Runtime(code="crystal", modules=tuple(res.modules), binaries=binaries, env=env)
