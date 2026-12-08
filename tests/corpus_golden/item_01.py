"""Golden item 1: CIF -> d12 (`mace convert`, Crystal_d12/NewCifToD12.py).

Variants (the variant names are roles, not deck or file names):
  defaults       interactive run answered with Enter only (300 newlines), on
                 every corpus CIF (test/CIFs, test/OPT, test/SP) and every
                 example-suite CIF; the saved cif2d12_options.json is recorded
  tpl-<name>     --batch with a built-in template of d12_config.py (7), on
                 one 3D, one 2D, one 1D and one 0D example-suite CIF
  cfg-<name>     --batch with a shipped Crystal_d12/example_configs file (9),
                 on the same four CIFs
  tpl-surface_slab, cfg-surface_slab
                 additionally on every corpus CIF whose name contains _SLAB_
  cfg-ion_cluster_molecule
                 additionally on every corpus CIF whose name contains _MOLECULE_
  ext-<family>   --batch with the settings of example_configs/standard_dft_opt.json
                 plus "external_basis_family" (dz, tz, rev2022), on the same four
                 CIFs; ext-tz also on one corpus CIF holding an ECP element (Ag)
Artifacts: deck.d12 (deck_NN.d12 when several), files.json (rc, written names
with sizes, the [ERROR] lines), options.json (defaults only).
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from corpus_golden.run import Case, case_id_from_path, check_child

ITEM = 1
TITLE = "CIF -> d12 (defaults, templates, example configs)"
MASKS = ()
ENV = {"MACE_FOLDER_SETTINGS": "none"}
TIMEOUT = 300
CORPUS = True

CORPUS_DIRS = ("CIFs", "OPT", "SP")
TEMPLATES = ("standard_dft_opt", "high_accuracy_sp", "3c_composite", "freq_analysis",
             "surface_slab", "metallic_system", "quick_screen")
CONFIGS = ("3c_composite", "freq_analysis", "high_accuracy_sp", "ion_cluster_molecule",
           "metallic_system", "phonon_bands", "quick_screen", "standard_dft_opt",
           "surface_slab")
# one CIF per dimensionality, from the example suite (path under examples/suite)
REPRESENTATIVES = (
    ("3d", "2-dense-3d/diamond/OPT/diamond_opt.cif"),
    ("2d", "3-slab-2d/hBN/structure/hBN.cif"),
    ("1d", "4-polymer-1d/polyacetylene/structure/polyacetylene.cif"),
    ("0d", "5-molecule-0d/EC/OPT/EC_opt.cif"),
)
# The bundled external basis families (golden gap G7). The settings are the
# "configuration" of Crystal_d12/example_configs/standard_dft_opt.json, copied
# here so each case writes its own options file; "external_basis_family" picks
# the family (d12_config.EXTERNAL_BASIS_FAMILIES).
EXT_FAMILIES = (("ext-dz", "dz"), ("ext-tz", "tz"), ("ext-rev2022", "rev2022"))
EXT_SETTINGS = {
    "calculation_type": "OPT", "optimization_type": "FULLOPTG", "method": "DFT",
    "functional": "B3LYP", "dispersion": True, "basis_set": "POB-TZVP-REV2",
    "basis_set_type": "INTERNAL", "dft_grid": "XLGRID",
    "tolerances": {"TOLINTEG": "7 7 7 7 14", "TOLDEE": 7},
    "optimization_settings": {"toldeg": 0.0003, "toldex": 0.0012, "toldee": 7, "maxcycle": 800},
    "scf_settings": {"method": "DIIS", "maxcycle": 800, "fmixing": 30},
    "spin_polarized": False,
}
# Ag is an ECP record in full.basis.triplezeta.lib; none of the four
# representatives holds an ECP element
EXT_ECP_CIF = "CIFs/Ag1Br1_sym_CRYSTAL_OPT_symm_PBE-D3_full.basis.triplezeta_opt_B3LYP-D3-D3_optimized.cif"


def _suite_cifs(repo):
    root = Path(repo) / "examples" / "suite"
    # a recipe section (the Builder's examples) is not walked: tests/test_bld_recipes_e2e.py rebuilds it (PB-T1)
    skip = tuple(s["folder"] + "/" for s in json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
                 .get("sections", {}).values() if s.get("kind") == "recipes")
    return sorted(r for r in (p.relative_to(root).as_posix() for p in root.rglob("*.cif")) if not r.startswith(skip))


def cases(ctx):
    out = []
    suite = _suite_cifs(ctx.repo)
    for rel in suite:
        out.append(Case(case_id_from_path("suite/" + rel, "defaults"), "repo",
                        {"root": "suite", "cif": rel, "variant": "defaults"}, ("ase",)))
    for dim, rel in REPRESENTATIVES:
        if rel not in suite:
            raise RuntimeError("missing representative CIF " + rel)
        for kind, names in (("tpl", TEMPLATES), ("cfg", CONFIGS)):
            for name in names:
                variant = "%s-%s" % (kind, name)
                out.append(Case(case_id_from_path("suite/" + rel, variant), "repo",
                                {"root": "suite", "cif": rel, "variant": variant,
                                 "kind": kind, "name": name}, ("ase",)))
        for variant, family in EXT_FAMILIES:
            out.append(Case(case_id_from_path("suite/" + rel, variant), "repo",
                            {"root": "suite", "cif": rel, "variant": variant,
                             "kind": "ext", "name": family}, ("ase",)))
    if ctx.corpus is not None:
        corpus = Path(ctx.corpus)
        out.append(Case(case_id_from_path(EXT_ECP_CIF, "ext-tz"), "corpus",
                        {"root": "corpus", "cif": EXT_ECP_CIF, "variant": "ext-tz",
                         "kind": "ext", "name": "tz"}, ("ase",)))
        for sub in CORPUS_DIRS:
            for p in sorted((corpus / sub).glob("*.cif")):
                rel = p.relative_to(corpus).as_posix()
                out.append(Case(case_id_from_path(rel, "defaults"), "corpus",
                                {"root": "corpus", "cif": rel, "variant": "defaults"}, ("ase",)))
        for sub in CORPUS_DIRS:
            for p in sorted((corpus / sub).glob("*.cif")):
                rel = p.relative_to(corpus).as_posix()
                extra = []
                if "_SLAB_" in p.name:
                    extra += [("tpl", "surface_slab"), ("cfg", "surface_slab")]
                if "_MOLECULE_" in p.name:
                    extra += [("cfg", "ion_cluster_molecule")]
                for kind, name in extra:
                    variant = "%s-%s" % (kind, name)
                    out.append(Case(case_id_from_path(rel, variant), "corpus",
                                    {"root": "corpus", "cif": rel, "variant": variant,
                                     "kind": kind, "name": name}, ("ase",)))
    return out


def _options_for(params, workdir, repo):
    kind = params.get("kind")
    if kind == "cfg":
        return str(Path(repo) / "mace" / "codes" / "crystal" / "d12" / "example_configs" / (params["name"] + ".json"))
    if kind == "tpl":
        from mace.codes.crystal.d12.d12_config import get_default_d12_configs
        path = Path(workdir) / "template_options.json"
        path.write_text(json.dumps(get_default_d12_configs()[params["name"]]), encoding="utf-8")
        return str(path)
    if kind == "ext":
        path = Path(workdir) / "ext_options.json"
        path.write_text(json.dumps(dict(EXT_SETTINGS, external_basis_family=params["name"])),
                        encoding="utf-8")
        return str(path)
    return None


def produce(case, ctx):
    params = case.params
    work = Path(ctx.workdir)
    base = Path(ctx.corpus) if params["root"] == "corpus" else Path(ctx.repo) / "examples" / "suite"
    src = base / params["cif"]
    if not src.is_file():
        raise RuntimeError("missing input " + str(src))
    cif_dir, out_dir = work / "cif", work / "out"
    cif_dir.mkdir()
    shutil.copyfile(src, cif_dir / "input.cif")
    cmd = [sys.executable, str(Path(ctx.repo) / "mace_cli"), "--no-banner", "convert"]
    opts = _options_for(params, work, ctx.repo)
    if opts:
        cmd += ["--batch", "--options_file", opts]
    cmd += ["--cif_dir", "cif", "--output_dir", "out"]
    feed = {"input": "\n" * 300} if opts is None else {"stdin": subprocess.DEVNULL}
    proc = check_child(subprocess.run(cmd, cwd=str(work), env=dict(os.environ), timeout=290,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, errors="replace", **feed), "mace convert")
    names = sorted(p.name for p in out_dir.iterdir()) if out_dir.is_dir() else []
    errors = [ln.strip() for ln in proc.stdout.splitlines() if ln.startswith("[ERROR]")]
    arts = {"files.json": {"rc": proc.returncode, "errors": errors,
                           "written": [[n, (out_dir / n).stat().st_size] for n in names]}}
    decks = [n for n in names if n.endswith(".d12")]
    for i, n in enumerate(decks):
        key = "deck.d12" if len(decks) == 1 else "deck_%02d.d12" % (i + 1)
        arts[key] = (out_dir / n).read_text(encoding="utf-8", errors="replace")
    saved = work / "cif2d12_options.json"
    if params["variant"] == "defaults" and saved.is_file():
        arts["options.json"] = json.loads(saved.read_text(encoding="utf-8"))
    return arts
