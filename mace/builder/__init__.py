"""The Builder registry (BUILDER §1.3): ``kinds``, ``get``, ``specs``, ``availability``, ``choices``,
``manifest``, ``setup_hooks``, ``run``.

Every surface (GUI route, ``mace build``, the generated MCP tools, ``rebuild``, class apply, the funnel)
runs a kind through ``run`` (BK7). ``mace --help`` and ``mace gui`` startup import no ``mace.builder``
module (BK1); importing this package adds only the standard library, what ``import mace`` loads,
``mace.core``, ``mace.utils.license_ack`` and guarded ``mace.builder`` modules (BK2). ``mace.codes.schema``
and the kind functions are imported inside functions.
"""
from __future__ import annotations

import dataclasses
import functools
import importlib
import inspect
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from mace.core.refusal import Choice, Refusal, RefusedError
from mace.core.selection import OfferContext, PartialSelection

from . import deps, licenses
from . import kinds as _kinds_pkg    # the discovery package; the name ``kinds`` is the registry function below
from .base import (COMMON_SPECS, DEFAULT_PANELS, GROUPS, GUI_BOX_VACUUM_A, NOCTX, BuilderKind, Built, KindError,
                   UnknownKind)

__all__ = ["Registry", "default_registry", "kinds", "get", "specs", "availability", "choices", "manifest",
           "setup_hooks", "run", "resolve", "panel_for", "arrays_kwargs", "LAZY_ROOT", "MANIFEST_SCHEMA"]

MANIFEST_SCHEMA = "mace.builder.manifest/1"
LAZY_ROOT = Path(__file__).resolve().parents[1] / "gui" / "static" / "js" / "lazy"


def resolve(target: str) -> Callable[..., Any]:
    """The function a ``"module:function"`` string names (BK18: resolved only when called)."""
    module, _, name = target.partition(":")
    fn = getattr(importlib.import_module(module), name, None)
    if fn is None:
        raise ImportError(f"{target}: {module} has no {name}")
    return fn


@functools.lru_cache(maxsize=1)
def _lazy_modules() -> frozenset:
    """The panel modules under js/lazy/, read once per process (BK109, PB-X1b fix X1b-26)."""
    root = Path(LAZY_ROOT)
    return frozenset(p.stem for p in root.glob("*.js")) if root.is_dir() else frozenset()


def _matches(kind: BuilderKind, rule: str) -> bool:
    if rule == "enumerates":
        return kind.enumerates
    if rule.startswith("group:"):
        return kind.group == rule[6:]
    if rule.startswith("when:"):
        return kind.placement is not None and kind.placement.when == rule[5:]
    return False


def panel_for(kind: BuilderKind) -> Optional[str]:
    """BK109: the declared panel, else the first DEFAULT_PANELS row the kind matches whose module exists,
    else None (the generic builder_dialog)."""
    if kind.panel:
        return kind.panel
    have = _lazy_modules()
    return next((mod for rule, mod in DEFAULT_PANELS if _matches(kind, rule) and mod in have), None)


def _listify(v: Any) -> Any:
    return [_listify(x) for x in v] if isinstance(v, (list, tuple)) else v


def arrays_kwargs(specs: Sequence[Any], values: Mapping[str, Any], fn: Callable[..., Any]) -> Dict[str, Any]:
    """BK103: the keyword arguments of a ``calling="arrays"`` function: each value under its key's last
    segment, after only these steps: a one-item ``atoms`` value -> its 0-based int, a one-item
    ``elements`` value -> its symbol, ``matrix3i``/``triple_i``/``vec3f`` -> lists; a key the function
    does not take is dropped."""
    params = inspect.signature(fn).parameters
    var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    by_key = {s.key: s for s in specs}
    out: Dict[str, Any] = {}
    for key, value in values.items():
        name = key.rsplit(".", 1)[-1]
        if not var_kw and name not in params:
            continue
        s = by_key.get(key)
        if s is not None:
            if s.type == "atoms" and s.constraints.max_items == 1:
                value = int(value[0])
            elif s.type == "elements" and s.constraints.max_items == 1:
                value = str(value[0])
            elif s.type in ("matrix3i", "triple_i", "vec3f"):
                value = _listify(value)
        out[name] = value
    return out


def _labels(periods: Sequence[int]) -> str:
    names = [deps.period_label(p) for p in sorted(periods, reverse=True)]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]


class Registry:
    """A set of kinds and setup hooks: the discovered one (``default_registry()``), or fake kinds in tests."""

    def __init__(self, kinds: Sequence[BuilderKind], setup: Optional[Mapping[str, str]] = None,
                 modules: Optional[Mapping[str, str]] = None):
        self._kinds = tuple(kinds)
        self._setup = dict(setup or {})
        self._modules = dict(modules or {})
        _kinds_pkg.check_unique(((k, self._modules.get(k.id, "?")) for k in self._kinds),
                     ((t, "?") for t in self._setup))
        self._by_name: Dict[str, BuilderKind] = {}
        for k in self._kinds:
            self._by_name[k.id] = k
            if k.alias:
                self._by_name[k.alias] = k
        self._checked: set = set()

    resolve = staticmethod(resolve)

    # -- listing -------------------------------------------------------------------------------------
    def kinds(self, *, include_hidden: bool = False) -> Tuple[BuilderKind, ...]:
        return tuple(k for k in self._kinds if include_hidden or not k.hidden)

    def get(self, kind_id: str) -> BuilderKind:
        k = self._by_name.get(kind_id)
        if k is None:
            # the three nearest ids, never the whole catalog (the CLI adds where the list is)
            from mace.utils import ui
            near = ui.nearest(str(kind_id), [x.id for x in self.kinds()])
            raise UnknownKind(f"unknown kind {kind_id!r}." + (f" Nearest: {', '.join(near)}." if near else ""))
        return k

    def specs(self, kind: BuilderKind) -> tuple:
        extra = []
        if kind.seeded:
            extra.append(COMMON_SPECS["seed"])
        if kind.enumerates:
            extra.append(COMMON_SPECS["jobs.max_candidates"])
        return tuple(kind.params) + tuple(extra)

    def setup_hooks(self) -> Dict[str, str]:
        return dict(self._setup)

    def availability(self, kind: BuilderKind, ctx: Optional[OfferContext] = None) -> Tuple[Refusal, ...]:
        """License gate first (an opt-in kind is grayed with NEEDS_ACK/NEEDS_KEY, BK17), then the deps
        probes, then the source periodicity when ``ctx.structure`` is set (BK13)."""
        out: List[Refusal] = list(licenses.gate(kind, ctx))
        for name in kind.components:
            r = deps.refusal(name, kind.title)
            if r is not None:
                out.append(r)
        s = getattr(ctx, "structure", None)
        if s is not None and kind.accepts and s.periodicity not in kind.accepts:
            out.append(Refusal(deps.WRONG_INPUT.format(kind=kind.title, accepted=_labels(kind.accepts),
                                                       actual=deps.period_label(s.periodicity)),
                               axis="source", value=s.periodicity, category="structure"))
        return tuple(out)

    def choices(self, selection: PartialSelection, ctx: Optional[OfferContext] = None) -> List[Choice]:
        out = []
        for k in self.kinds(include_hidden=bool(getattr(ctx, "include_hidden", False))):
            refs = self.availability(k, ctx)
            out.append(Choice(k.id, k.title, not refs, reason=refs[0].reason if refs else ""))
        return out

    def check_panels(self) -> List[str]:
        """BK11: every declared panel has its js/lazy/<panel>.js."""
        have = _lazy_modules()
        return [f"{k.id}: panel {k.panel} has no js/lazy/{k.panel}.js" for k in self._kinds
                if k.panel and k.panel not in have]

    def _entry(self, k: BuilderKind, ctx: Optional[OfferContext]) -> Dict[str, Any]:
        from mace.codes import schema
        refs = self.availability(k, ctx)
        comps = []
        for name in k.components:
            ok, reason = deps.status(name)
            c = licenses.COMPONENTS[name]
            comps.append({"name": name, "ok": ok, "reason": reason.replace("{kind}", k.title),
                          "verdict": c.verdict, "license": c.license})
        lic = [licenses.COMPONENTS[licenses.licensed_as(n)] for n in k.components]
        acks = [c for c in lic if c.ack_required]
        citations = list(k.citations) + [x for c in lic for x in c.citation if x not in k.citations]
        setup = next((n for n in k.components if n in self._setup
                      and (not deps.status(n)[0] or any(r.value == n for r in refs))), None)
        p = k.placement
        return {
            "id": k.id, "title": k.title, "group": k.group, "alias": k.alias,
            "accepts": list(k.accepts), "produces": list(k.produces), "enumerates": k.enumerates,
            "seeded": k.seeded, "gpu": k.gpu, "pool": k.pool, "replay": k.replay, "panel": panel_for(k),
            "placement": None if p is None else {"category": p.category, "order": p.order, "when": p.when,
                                                 "menu_title": p.menu_title or k.title + "…"},
            "action_ids": list(k.action_ids), "available": not refs,
            "refusals": [{**r.to_dict(), "how": h} for r, h in zip(refs, deps.how(refs))],
            "components": comps,
            "license": {"verdict": "opt-in" if any(c.verdict == "opt-in" for c in lic) else "default",
                        "tag": next((c.tag for c in acks), ""), "ack_required": bool(acks),
                        "acknowledged": bool(acks) and all(licenses.acknowledgment(c.component) for c in acks),
                        "citations": citations},
            "setup": setup,
            **({"one_of": [{"keys": list(ks), "hint": h} for ks, h in k.one_of]} if k.one_of else {}),
            "form": _model_defaults(self.specs(k), schema.to_form_json(
                self.specs(k), PartialSelection(extra={"kind": k.id}), host="builder")),
        }

    def manifest(self, *, include_hidden: bool = False, ctx: Optional[OfferContext] = None) -> Dict[str, Any]:
        """BK26: the one manifest (GUI route, ``mace build list --json``, MCP ``builder_list``)."""
        return {"schema": MANIFEST_SCHEMA,
                "groups": [{"id": g, "label": label, "order": i} for i, (g, label) in enumerate(GROUPS)],
                "kinds": [self._entry(k, ctx) for k in self.kinds(include_hidden=include_hidden)]}

    # -- running -------------------------------------------------------------------------------------
    def _validate_specs(self, kind: BuilderKind, specs: tuple) -> None:
        if kind.id not in self._checked:
            from mace.codes import schema
            schema.validate_specs(specs, host="builder", label="Builder")
            self._checked.add(kind.id)

    def _call_arrays(self, kind, fn, source, specs, values, ctx) -> Built:
        import numpy as np
        from mace.core.structure import Structure
        kw = arrays_kwargs(specs, values, fn)
        shift = np.zeros(3)
        if source is not None:
            deps.load("ase", kind.title)        # a missing or broken ase is the kind's refusal (BK82)
            atoms = source.to_ase(vacuum=GUI_BOX_VACUUM_A)
            if source.n_sites:          # the box centering on non-periodic axes, undone below (CORE I3)
                shift = np.asarray(atoms.positions[0], float) - np.asarray(source.positions[0], float)
            kw.update(cell=np.asarray(atoms.cell[:], float), frac=atoms.get_scaled_positions(wrap=False),
                      numbers=np.asarray(atoms.numbers), pbc=tuple(source.pbc))
        try:
            res = fn(ctx=ctx, **kw)
        except ValueError as exc:
            raise RefusedError([Refusal(str(exc), category="input")]) from None
        cell = np.asarray(res["cell"], float).reshape(3, 3)
        frac = np.asarray(res["frac"], float).reshape(-1, 3)
        pbc = tuple(bool(x) for x in res["pbc"])
        rows = [cell[i].tolist() if pbc[i] else None for i in range(3)]
        positions = frac @ cell - np.where(np.asarray(pbc), 0.0, shift)
        numbers = [int(z) for z in np.asarray(res["numbers"]).ravel()]
        names = {}
        if source is not None and source.labels and source.groups and source.n_sites and numbers \
                and len(numbers) % source.n_sites == 0:
            # chain, residue and atom names (BK110) follow an atom when the result is the source's atoms in their
            # order, repeated (a supercell's images): atom j is source atom j mod n moved by a lattice vector of the
            # source along its periodic axes and not at all along the others; any other result has no names
            n = source.n_sites
            src = np.asarray(source.positions, float)[np.arange(len(numbers)) % n]
            f = (positions - src) @ np.linalg.inv(np.asarray(atoms.cell[:], float))
            per = np.asarray(source.pbc)
            if (numbers == [int(source.numbers[j % n]) for j in range(len(numbers))]
                    and np.all(np.abs(f - np.where(per, np.round(f), 0.0)) <= 1e-6)):
                names = {"labels": tuple(source.labels[j % n] for j in range(len(numbers))),
                         "groups": tuple(source.groups[j % n] for j in range(len(numbers)))}
        structure = Structure.from_cell(numbers, positions.tolist(), rows, pbc=pbc, **names)
        return Built(structure=structure, summary=str(res.get("summary", "")))

    def run(self, kind: BuilderKind, *, source: Any = None, values: Mapping[str, Any] = (),
            source_ref: Optional[Mapping[str, Any]] = None, ctx: Any = NOCTX, surface: str = "plan",
            db: Any = None, variant: Optional[Mapping[str, Any]] = None) -> Built:
        """Validate (draw_seed=True), check availability, call the kind, check BK19, make the record.

        Raises ``RefusedError`` with every refusal before anything runs. The returned ``Built`` carries
        the record as ``structure.origin`` (and ``info["record"]``) and the resolved seed as
        ``info["seed"]`` (§2.3: the preview hands it back so preview and build are equal)."""
        from mace.codes import schema
        from . import record
        specs = self.specs(kind)
        self._validate_specs(kind, specs)
        if kind.accepts and source is None:
            raise RefusedError([Refusal(deps.NO_SOURCE.format(kind=kind.title), axis="source",
                                        category="structure")])
        offer = OfferContext(structure=source) if source is not None else None
        resolved, refusals = schema.validate_with_origins(specs, dict(values), PartialSelection(extra={"kind": kind.id}),
                                                          ctx=offer, source=surface, draw_seed=True)
        refusals = list(self.availability(kind, offer)) + list(refusals)
        if refusals:
            raise RefusedError(refusals)
        vals = {k: r.value for k, r in resolved.items() if r.value is not None}
        seed = vals.pop("seed", None) if kind.seeded else None
        fn = resolve(kind.fn)
        if kind.calling == "arrays":
            built = self._call_arrays(kind, fn, source, specs, vals, ctx)
        else:
            built = fn(source, vals, ctx=ctx, seed=seed)
        if not isinstance(built, Built):
            raise KindError(f"BK19: {kind.id}: the kind returned {type(built).__name__}, not Built")
        if kind.produces:
            if built.structure is None or built.structure.periodicity not in kind.produces:
                got = None if built.structure is None else built.structure.periodicity
                raise KindError(f"BK19: {kind.id}: the result's periodicity {got} is not in produces "
                                f"{kind.produces}")
        rec = record.make_record(kind, built, resolved, source_ref=source_ref, seed=seed, source=source,
                                 specs=specs, db=db, variant=variant)
        structure = None if built.structure is None else dataclasses.replace(built.structure, origin=rec)
        return dataclasses.replace(built, structure=structure, info={**dict(built.info), "seed": seed, "record": rec})


@functools.lru_cache(maxsize=1)
def default_registry() -> Registry:
    """The registry of every ``mace.builder.kinds`` module (discovered once per process)."""
    found, setup, modules = _kinds_pkg.discover()
    return Registry(found, setup, modules)


def kinds(*, include_hidden: bool = False) -> Tuple[BuilderKind, ...]:
    return default_registry().kinds(include_hidden=include_hidden)


def get(kind_id: str) -> BuilderKind:
    return default_registry().get(kind_id)


def specs(kind: BuilderKind) -> tuple:
    return default_registry().specs(kind)


def availability(kind: BuilderKind, ctx: Optional[OfferContext] = None) -> Tuple[Refusal, ...]:
    return default_registry().availability(kind, ctx)


def choices(selection: PartialSelection, ctx: Optional[OfferContext] = None) -> List[Choice]:
    return default_registry().choices(selection, ctx)


#: a model setting's choices (``mace.builder.licenses.model_choices``; ``cli.MODEL_CHOICES``)
_MODEL_CHOICES = "mace.builder.licenses:model_choices"


def _model_defaults(specs, form: Dict[str, Any]) -> Dict[str, Any]:
    """U-060: each choice of a model setting carries ``tier_defaults``, the values its model's tier takes for the
    kind's settings left empty for it (a ``screen.fmax`` or ``screen.steps`` without a default: the tier's ``fmax``,
    ``steps``; ``mace.preopt.core.defaults_for``), so a form names the value before anything runs."""
    models = {s.key for s in specs if s.choices_fn == _MODEL_CHOICES}
    if not models:
        return form
    from mace.preopt import core
    empty = [s for s in specs if s.default is None and s.type in ("int", "float")]
    for f in form.get("fields", ()):
        if f.get("key") not in models:
            continue
        for c in f.get("choices") or ():
            tier = core.defaults_for(f"mlip:{c.get('value')}")
            c["tier_defaults"] = {s.key: tier[s.key.rsplit(".", 1)[-1]] for s in empty
                                  if s.key.rsplit(".", 1)[-1] in tier}
    return form


def manifest(*, include_hidden: bool = False, ctx: Optional[OfferContext] = None) -> Dict[str, Any]:
    return default_registry().manifest(include_hidden=include_hidden, ctx=ctx)


def setup_hooks() -> Dict[str, str]:
    return default_registry().setup_hooks()


def run(kind: BuilderKind, **kw: Any) -> Built:
    return default_registry().run(kind, **kw)


# ``import mace.builder.kinds`` is done above, before ``def kinds``, so the attribute ``mace.builder.kinds``
# is the registry function (BUILDER §1.3); the package stays reachable as sys.modules["mace.builder.kinds"].
