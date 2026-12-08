"""CRYSTAL's job fragment and site tables (CODES contract §4, §14; blueprint §4.7 (D)).

``CrystalSite`` is a mixin with no state, composed by ``CrystalBackend``. Every method delegates to
the tables MACE already uses for CRYSTAL jobs and returns their values unchanged (CODES §12 A4):

- ``job_template(stage)``: ``mace.submission.site.TEMPLATES[stage]``, the same ``Path`` (the two
  templates, ``submitcrystal23.sh`` and ``submit_prop.sh``, stay byte-identical, CODES §14 K1);
- ``scratch_subdir(stage)``: ``mace.submission.local_run.SCRATCH_SUBDIR[stage]``;
- ``default_resources(stage, kind, node_type)``: ``site.TEMPLATE_RESOURCES[stage]`` and
  ``site.TEMPLATE_WALLTIME[stage]`` as a ``Resources``;
- ``site_tables()``: fresh copies of the ``site.toml`` keys only CRYSTAL gives meaning to.

Stdlib only at module level; ``mace.submission`` and ``mace.codes.base`` are imported inside the
methods, so importing this module loads neither (CODES §12 A3, L6).
"""
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional, Set

if TYPE_CHECKING:
    from mace.codes.base import Resources


def _stage(stage: str, table: dict) -> str:
    if stage not in table:
        raise KeyError("unknown CRYSTAL job stage %r (stages: %s)" % (stage, ", ".join(table)))
    return stage


class CrystalSite:
    """The site side of ``CrystalBackend``: templates, scratch folders, default sizes, site keys."""

    def job_template(self, stage: str) -> Path:
        """The job script template of ``stage`` ("scf" or "prop"): ``site.TEMPLATES[stage]``."""
        from mace.submission import site
        return site.TEMPLATES[_stage(stage, site.TEMPLATES)]

    def scratch_subdir(self, stage: str) -> str:
        """The scratch subfolder a local run of ``stage`` uses: ``local_run.SCRATCH_SUBDIR[stage]``."""
        from mace.submission import local_run
        return local_run.SCRATCH_SUBDIR[_stage(stage, local_run.SCRATCH_SUBDIR)]

    def default_resources(self, stage: str, kind: str, node_type: Optional[str] = None) -> "Resources":
        """The template's built-in size of ``stage``. ``kind`` does not change it: the templates have one
        size per stage, and per-type sizes come from the site's ``[resources.<TYPE>]`` tables, which
        ``mace.submission.site`` resolves."""
        from mace.codes.base import Resources
        from mace.submission import site
        stage = _stage(stage, site.TEMPLATE_RESOURCES)
        return Resources(**site.TEMPLATE_RESOURCES[stage], walltime=site.TEMPLATE_WALLTIME[stage],
                         node_type=node_type)

    def site_tables(self) -> Dict[str, Set[str]]:
        """The ``site.toml`` keys only CRYSTAL gives meaning to, as fresh sets (a caller changing them
        never changes ``site.KNOWN``, which ``mace.submission.site`` builds from them and its own
        tables): the ``[crystal]`` table (``node_features``: the node types of CRYSTAL jobs), the CRYSTAL
        module keys of ``[modules]`` and the calculation
        types of ``[resources.<TYPE>]``. ``site`` calls this while it is imported, after it has set
        ``RESOURCE_TYPES``."""
        from mace.submission import site
        return {"crystal": {"bin_dir", "scf", "properties", "node_features"},
                "modules": {"crystal", "crystal_minimum", "crystal_maximum"},
                "resources": set(site.RESOURCE_TYPES)}
