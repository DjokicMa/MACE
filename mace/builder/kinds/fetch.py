"""The fetch kinds (BUILDER §15.3): a crystal from COD, OQMD or the Materials Project, a structure from the PDB
(RCSB) and a predicted protein from AlphaFold DB, each fetched by its id over HTTPS, and a search of the open
databases by elements.

The fetching and reading are ``mace.builder.fetch``'s (standard library HTTPS through one transport, BK76, BK110,
BK112). Every kind is a pool kind (data components are not inline-safe, BK14) with no estimate. ``fetch.mp`` asks
the Materials Project only for commercially usable data (``license=BY-C``); non-commercial data needs the separate
``fetch.mp_all`` and the dated acknowledgment of ``materials-project-nc`` (BK76, X1b-04). Guarded (BK3): standard
library, ``mace.core`` and ``mace.builder.base`` only; the target strings resolve when they are called (BK18).
Sections, ``advanced`` and labels follow the Builder UX contract (BUILDER_UX_AUDIT.md §4.0): what (the entry), then
how it is read (Advanced last).
"""
from mace.builder.base import BuilderKind, Placement
from mace.core.options import Constraints, OptionSpec

_FETCH = "mace.builder.fetch:"
_CATEGORY = "Build: Fetch"
_COMMON = dict(group="fetch", accepts=(), pool=True, estimate=None, seeded=False)

#: the citations shown and recorded with every result (BK17). OQMD's: verbatim from
#: https://oqmd.org/documentation/publications (read 2026-11-11), where oqmd.org/download sends its users ("please
#: reference this work as shown here"). The Materials Project's: its cite page answered 403 to a script on
#: 2026-11-11, so the text is the paper's Crossref record (doi:10.1063/1.4812323, read 2026-11-11)
OQMD_CITATIONS = (
    "Saal, J. E., Kirklin, S., Aykol, M., Meredig, B., and Wolverton, C. \"Materials Design and Discovery with "
    "High-Throughput Density Functional Theory: The Open Quantum Materials Database (OQMD)\", JOM 65, 1501-1509 "
    "(2013). doi:10.1007/s11837-013-0755-4",
    "Kirklin, S., Saal, J.E., Meredig, B., Thompson, A., Doak, J.W., Aykol, M., Rühl, S. and Wolverton, C. \"The "
    "Open Quantum Materials Database (OQMD): assessing the accuracy of DFT formation energies\", npj Computational "
    "Materials 1, 15010 (2015). doi:10.1038/npjcompumats.2015.10",
)
MP_CITATIONS = (
    "A. Jain, S. P. Ong, G. Hautier, W. Chen, W. D. Richards, S. Dacek, S. Cholia, D. Gunter, D. Skinner, G. Ceder "
    "and K. A. Persson, \"Commentary: The Materials Project: A materials genome approach to accelerating materials "
    "innovation\", APL Materials 1, 011002 (2013), doi:10.1063/1.4812323",
)


def _mp_id():
    return OptionSpec(key="mp.id", type="str", default=None, required=True, scope="builder", section="entry",
                      constraints=Constraints(max_length=32), check_fn=_FETCH + "check_mp_id", label="Material ID",
                      help="The Materials Project ID, mp- or mvc- and a number (mp-149 is silicon)")


KINDS = (
    BuilderKind(
        id="fetch.cod", title="Crystal from COD", fn=_FETCH + "cod", produces=(3,), components=("cod", "ase"),
        replay="exact", placement=Placement(_CATEGORY, order=10, when="always", menu_title="Crystal from COD…"),
        **_COMMON,
        params=(
            OptionSpec(key="cod.id", type="int", default=None, required=True, scope="builder", section="entry",
                       constraints=Constraints(min=1000000, max=9999999), label="COD ID",
                       help="The seven-digit number of the Crystallography Open Database entry"),
        ),
    ),
    BuilderKind(
        id="fetch.rcsb", title="Structure from the PDB", fn=_FETCH + "rcsb", produces=(0, 3),
        components=("rcsb", "ase"), replay="exact",
        placement=Placement(_CATEGORY, order=20, when="always", menu_title="Structure from the PDB…"), **_COMMON,
        params=(
            OptionSpec(key="rcsb.id", type="str", default=None, required=True, scope="builder", section="entry",
                       constraints=Constraints(max_length=12), check_fn=_FETCH + "check_rcsb_id", label="PDB ID",
                       help="The four-character PDB ID (1P9I), or its extended form pdb_ and eight characters"),
            OptionSpec(key="rcsb.waters", type="bool", default=False, scope="builder", section="structure",
                       label="Keep waters", help="Keep the entry's water molecules (HOH)"),
            OptionSpec(key="rcsb.crystal", type="bool", default=False, scope="builder", section="structure",
                       label="Crystal unit cell",
                       help="Fill the entry's unit cell with its space-group copies (3D); otherwise the deposited "
                            "molecules alone (0D)"),
            OptionSpec(key="rcsb.model", type="int", default=1, scope="builder", constraints=Constraints(min=1),
                       section="structure", advanced=True, label="Model",
                       help="The model to read, counted from 1 (NMR entries have several)"),
        ),
    ),
    BuilderKind(
        id="fetch.afdb", title="Predicted protein from AlphaFold DB", fn=_FETCH + "afdb", produces=(0,),
        components=("afdb",), replay="exact",
        placement=Placement(_CATEGORY, order=30, when="always", menu_title="Predicted Protein from AlphaFold DB…"),
        **_COMMON,
        params=(
            OptionSpec(key="afdb.uniprot", type="str", default=None, required=True, scope="builder", section="entry",
                       constraints=Constraints(max_length=16), label="UniProt accession",
                       help="The UniProt accession of the protein (P01542 is crambin)"),
            OptionSpec(key="afdb.version", type="int", default=None, scope="builder", constraints=Constraints(min=1),
                       section="entry", advanced=True, label="Model version",
                       help="The AlphaFold DB model version; empty uses the latest, which is recorded"),
        ),
    ),
    BuilderKind(
        id="fetch.oqmd", title="Crystal from OQMD", fn=_FETCH + "oqmd", produces=(3,), components=("oqmd",),
        replay="exact", citations=OQMD_CITATIONS,
        placement=Placement(_CATEGORY, order=40, when="always", menu_title="Crystal from OQMD…"), **_COMMON,
        params=(
            OptionSpec(key="oqmd.id", type="str", default=None, required=True, scope="builder", section="entry",
                       constraints=Constraints(max_length=32), check_fn=_FETCH + "check_oqmd_id", label="OQMD ID",
                       help="The entry's OPTIMADE ID in OQMD, as fetch.search lists it"),
        ),
    ),
    BuilderKind(
        id="fetch.mp", title="Crystal from Materials Project", fn=_FETCH + "mp", produces=(3,),
        components=("materials-project",), replay="exact", citations=MP_CITATIONS,
        placement=Placement(_CATEGORY, order=50, when="always", menu_title="Crystal from Materials Project…"),
        **_COMMON, params=(_mp_id(),),
    ),
    BuilderKind(
        id="fetch.mp_all", title="Crystal from Materials Project, including non-commercial data", fn=_FETCH + "mp_all",
        produces=(3,), components=("materials-project", "materials-project-nc"), replay="exact",
        citations=MP_CITATIONS,
        placement=Placement(_CATEGORY, order=60, when="always",
                            menu_title="Crystal from Materials Project, Including Non-Commercial Data…"),
        **_COMMON, params=(_mp_id(),),
    ),
    BuilderKind(
        id="fetch.search", title="Search open databases", fn=_FETCH + "search", produces=(),
        components=("cod", "oqmd", "rcsb"), replay="stored",
        placement=Placement(_CATEGORY, order=70, when="always", menu_title="Search Open Databases…"), **_COMMON,
        params=(
            # RCSB PDB has no element search (fetch.R_SEARCH): not listed; Structure from the PDB fetches by id
            OptionSpec(key="search.provider", type="choice", default="cod", choices=("cod", "oqmd"),
                       choice_labels=("COD", "OQMD"), scope="builder", section="search",
                       label="Database", help="The database to search; each row names the kind that fetches it"),
            OptionSpec(key="search.elements", type="elements", default=None, required=True, scope="builder",
                       constraints=Constraints(min_items=1), section="search", label="Elements",
                       help="The elements every entry found contains"),
            OptionSpec(key="search.exclusive", type="bool", default=True, scope="builder", section="search",
                       label="Only these elements", help="Leave out entries that contain any other element"),
            OptionSpec(key="search.limit", type="int", default=50, units="rows", scope="builder",
                       constraints=Constraints(min=1, max=500), section="search", advanced=True,
                       label="Maximum rows", help="Rows listed at most"),
        ),
    ),
)

#: X1b-04: the non-commercial acknowledgment of Materials Project data (``mace build setup materials-project-nc``)
SETUP = {"materials-project-nc": _FETCH + "setup_nc"}
