"""``python -m mace.codes.devfakes ask <code> <calc>``: the option questions of a development fake code.

Asks the visible option specs of ``<code>`` for ``<calc>`` as the TUI does (``mace.codes.schema.ask``,
CODES §10.2), validates the answers (§10.1) and prints, after an empty line, one JSON line on stdout:
``code``, ``calc_type``, ``method_class``, ``typed`` (the keys the user typed) and ``values`` (every
resolved value, in the schema's JSON form). Only for the development fakes, which exist only when the
registry's development switch registered them (CODES §6 G4); never documented (SPEC decision 18).

Exit codes: 0 on success; 2 when the fakes are not registered, ``<code>`` is not one of them, the
calculation is refused or an answer is refused; the input that ends before every question is answered
stops the run with ``read_answer``'s message (exit 1).

Absolute imports only (it also runs by path); the standard library and ``mace.codes`` at module level,
``mace.codes.base`` and ``mace.codes.schema`` inside ``main``.
"""
import argparse
import json
import sys

from mace import codes

PROG = "python -m mace.codes.devfakes"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=PROG, description="Development fake codes: ask the option questions "
                                                           "of one and print the answers as JSON.")
    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("ask", help="ask the options of a development fake code for one calculation kind")
    ask.add_argument("code", help="a development fake code (fake, fake_md, fake_mc)")
    ask.add_argument("calc", help="the calculation kind (SP, OPT, MD, MC, ...)")
    ask.add_argument("--method-class", dest="method_class", default=None,
                     help="the method class (default: the first one the code offers)")
    ask.add_argument("--dimensionality", type=int, choices=(0, 1, 2, 3), default=None,
                     help="the periodicity of the structure (default: not given)")
    return parser


def _refuse(*reasons: str) -> int:
    for reason in reasons:
        print(reason, file=sys.stderr)
    return 2


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    from mace.codes import base, schema
    from mace.core.selection import PartialSelection

    dev = [n for n in codes.names() if codes.entry(n).dev]
    if not dev:
        return _refuse("development fake codes are not registered in this session")
    if args.code not in dev:
        return _refuse("%s is not a development fake code (they are: %s)" % (args.code, ", ".join(dev)))
    verdict = base.offer(args.code, args.calc, None, None)
    if isinstance(verdict, base.Refusal):
        return _refuse(verdict.reason)
    backend = codes.get(args.code)
    cls = args.method_class or next(k for k, (status, _) in backend.capabilities.method_classes.items()
                                    if status in ("supported", "experimental"))
    sel = PartialSelection(code=args.code, calc_type=args.calc, dimensionality=args.dimensionality,
                           extra={"method_class": cls})
    specs = schema.specs_for(sel)
    typed = schema.ask(specs, sel, label=backend.label)
    values, refusals = schema.validate(specs, typed, sel)
    if refusals:
        return _refuse(*(r.reason for r in refusals))
    print()                                # on a pipe, input() leaves the last prompt without a newline
    print(json.dumps({"code": args.code, "calc_type": args.calc, "method_class": cls,
                      "typed": schema._thaw(typed), "values": schema._thaw(values)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
