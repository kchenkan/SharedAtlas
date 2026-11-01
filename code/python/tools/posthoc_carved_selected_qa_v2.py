"""Isolated v2 binding of immutable v1 controller to literal constructor QA.

No v1 file or module globals are modified.  Every controller function is rebound
to a private globals dictionary.  Only the contract binding, process/module and
new report/config paths change; the implementation watch list includes both
frozen v1 code and this complete v2 adapter and its regression tests.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import CodeType, FunctionType

from sharedatlas import carved_lineage_qa_v2 as contract
from tools import posthoc_carved_selected_qa as previous


PREVIOUS_CONTROLLER_SHA256 = "d7e3b49afd0aaa2f3a50c0d217e5b0b0e2ccbc3bcbe59cc39e7dfb48c08e9986"
if hashlib.sha256(Path(previous.__file__).read_bytes()).hexdigest() != PREVIOUS_CONTROLLER_SHA256:
    raise RuntimeError("The reviewed, immutable v1 controller changed")

_LITERALS = {
    "build/experiments/guarded47d_carved_posthoc_v1": "build/experiments/guarded47d_carved_posthoc_v2",
    "configs/guarded47d_carved_posthoc_v1.json": "configs/guarded47d_carved_posthoc_v2.json",
}


def _new_code(code: CodeType) -> CodeType:
    return code.replace(co_consts=tuple(_new_code(value) if isinstance(value, CodeType)
        else _LITERALS.get(value, value) if isinstance(value, str) else value for value in code.co_consts))


_private = dict(vars(previous))
_private.update(__name__=__name__, __file__=__file__, contract=contract,
    MODULE="tools.posthoc_carved_selected_qa_v2",
    IMPLEMENTATIONS=(*previous.IMPLEMENTATIONS, "python/sharedatlas/carved_lineage_qa_v2.py",
        "python/tools/posthoc_carved_selected_qa_v2.py", "python/tests/test_carved_posthoc_v2.py"))
_clones = {}
for _name, _value in vars(previous).items():
    if isinstance(_value, FunctionType) and _value.__module__ == previous.__name__:
        _code = _new_code(_value.__code__) if _name in ("checked_config", "main") else _value.__code__
        _clone = FunctionType(_code, _private, _value.__name__, _value.__defaults__, _value.__closure__)
        _clone.__kwdefaults__ = _value.__kwdefaults__
        _clone.__annotations__ = _value.__annotations__
        _clone.__doc__ = _value.__doc__
        _clone.__module__ = __name__
        _clones[_name] = _clone
_private.update(_clones)
globals().update(_clones)

# Expose the same read-only dependencies used by existing controller tests.
ROOT = previous.ROOT
MODULE = _private["MODULE"]
IMPLEMENTATIONS = _private["IMPLEMENTATIONS"]
original = previous.original
subprocess = previous.subprocess

if __name__ == "__main__":
    _clones["main"]()
