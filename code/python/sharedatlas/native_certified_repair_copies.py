"""Source-bound private copies of the three lazy native-gutter repair paths.

No frozen source file or global export is modified.  A future, separately
frozen controller may install these returned functions only in its own fresh
algorithm process.  This module does not run any search or native command.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import inspect
from pathlib import Path
from types import ModuleType
from typing import Callable

from sharedatlas.native_raster_gate import (
    POLICY, finalize_candidate, pending_certificate,
)


BASE_SOURCE_SHA256 = "bf29d9fcd38e91b4af541e8cdcf5b83a0848157ead5316a0a6e6158169802b8f"
REPAIR_NAMES = ("axis_density_repair_candidates",
                "fixed_budget_axis_density_repair_candidates",
                "similarity_density_repair_candidates")


class _LazyGateTransformer(ast.NodeTransformer):
    def __init__(self, name: str):
        self.name = name
        self.pending_count = 0
        self.append_count = 0
        self.fixed_guard_count = 0

    def visit_Assign(self, node: ast.Assign):
        if (len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "validity_document"):
            if not isinstance(node.value, ast.Dict):
                raise ValueError("Expected the original analytic certificate assignment")
            keys = [key.value for key in node.value.keys if isinstance(key, ast.Constant)]
            if "minimum_gutter_px_lower_bound" not in keys or "certificate" not in keys:
                raise ValueError("Analytic certificate shape changed; review a new source version")
            self.pending_count += 1
            node.value = ast.Call(ast.Name("_native_pending_certificate", ast.Load()), [], [])
        return self.generic_visit(node)

    def visit_Expr(self, node: ast.Expr):
        call = node.value
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name) and call.func.value.id == "candidates"
                and call.func.attr == "append" and len(call.args) == 1
                and isinstance(call.args[0], ast.Name) and call.args[0].id == "candidate"):
            self.append_count += 1
            fixed = self.name == "fixed_budget_axis_density_repair_candidates"
            guard = "guard_pass" if fixed else "lambda c: dominance_guard_checks(methods, c) == (True, True)"
            gutter = "_native_fixed_gutter" if fixed else "gutter"
            fixed_canvas = "input_resolution" if fixed else "None"
            statement = ast.parse(f"""
candidate = _native_finalize_candidate(
    candidate, guard={guard}, certifier=_native_certifier, mesh=mesh,
    gutter={gutter}, uv=uv, document=document, quality_document=quality_document,
    quality=quality, validity=validity, transform=transform,
    fixed_input_resolution={fixed_canvas})
""").body[0]
            return [ast.copy_location(statement, node), node]
        return self.generic_visit(node)

    def visit_If(self, node: ast.If):
        # The original fixed guard tests numbers only, unlike dominance_guard.
        # Its early return must also reject unchecked/native-invalid candidates.
        if (self.name == "fixed_budget_axis_density_repair_candidates"
                and isinstance(node.test, ast.Call) and isinstance(node.test.func, ast.Name)
                and node.test.func.id == "guard_pass"):
            self.fixed_guard_count += 1
            node.test = ast.BoolOp(ast.And(), [
                ast.Compare(ast.Subscript(ast.Name("candidate", ast.Load()), ast.Constant("status"), ast.Load()),
                            [ast.Eq()], [ast.Constant("ok")]), node.test])
        return self.generic_visit(node)


def create_native_certified_repairs(pipeline: ModuleType, certifier: Callable,
                                    *, fixed_gutter: int = 4) -> dict[str, Callable]:
    """Return private generator copies, or fail on any unreviewed base source.

    The real document dimensions are validated even in fixed-budget mode.
    There is no new proposal, phase, threshold, padding or ordering parameter.
    The supplied certifier uses the existing outer session's native runner.
    Create these copies after installing the fresh process's instrumentation:
    their private globals capture those measured run/method-result helpers.
    The supplied certifier must likewise call that session's native runner,
    never an uninstrumented subprocess shortcut or an inner resource session.
    """
    if fixed_gutter != 4:
        raise ValueError("This isolated patch is frozen to the declared gutter=4 protocol")
    source_path = Path(pipeline.__file__).resolve()
    source_bytes = source_path.read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != BASE_SOURCE_SHA256:
        raise ValueError("Frozen search source SHA differs; do not patch an unreviewed version")
    parsed = ast.parse(source_bytes.decode("utf-8"), filename=str(source_path))
    originals = {node.name: node for node in parsed.body
                 if isinstance(node, ast.FunctionDef) and node.name in REPAIR_NAMES}
    if set(originals) != set(REPAIR_NAMES):
        raise ValueError("Missing reviewed repair generator")
    private_globals = dict(vars(pipeline))
    private_globals.update(_native_pending_certificate=pending_certificate,
                           _native_finalize_candidate=finalize_candidate,
                           _native_certifier=certifier, _native_fixed_gutter=fixed_gutter)
    new_module = ast.Module(body=[], type_ignores=[])
    bindings = {"native_raster_gate_policy": POLICY,
                "repair_base_source_sha256": BASE_SOURCE_SHA256,
                "native_raster_gate_module_sha256": hashlib.sha256(
                    Path(inspect.getfile(finalize_candidate)).read_bytes()).hexdigest(),
                "native_repair_provider_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    for name in REPAIR_NAMES:
        transformer = _LazyGateTransformer(name)
        function = transformer.visit(copy.deepcopy(originals[name]))
        if (transformer.pending_count != 1 or transformer.append_count != 1
                or transformer.fixed_guard_count != int(name == REPAIR_NAMES[1])):
            raise ValueError(f"Expected one certificate/accept point in {name}; review source before use")
        if (isinstance(function.body[0], ast.Expr) and isinstance(function.body[0].value, ast.Constant)
                and isinstance(function.body[0].value.value, str)):
            function.body[0].value.value = (
                "The original proposal search with actual native raster certification at its lazy acceptance point. "
                "Non-shrinking geometry alone does not certify the finite-resolution gutter; "
                "a rejected candidate continues the original unchanged proposal order."
            )
        # Preserve caller fingerprints and add the actual new implementation.
        fingerprint_statement = ast.parse(
            "implementation_fingerprints = {**implementation_fingerprints, **_native_provider_bindings}"
        ).body[0]
        function.body.insert(1 if isinstance(function.body[0], ast.Expr) and isinstance(
            function.body[0].value, ast.Constant) and isinstance(function.body[0].value.value, str) else 0,
            fingerprint_statement)
        new_module.body.append(function)
    private_globals["_native_provider_bindings"] = bindings
    # Future annotations preserve the original signatures without executing
    # annotations or copying a module's mutable globals back into the original.
    new_module.body.insert(0, ast.ImportFrom("__future__", [ast.alias("annotations")], 0))
    ast.fix_missing_locations(new_module)
    code = compile(new_module, str(Path(__file__).resolve()) + ":private-source-bound-copies", "exec")
    exec(code, private_globals)
    functions = {name: private_globals[name] for name in REPAIR_NAMES}
    for name, function in functions.items():
        function.__native_raster_patch__ = dict(bindings)
        if function is getattr(pipeline, name):
            raise AssertionError("Repair copy must not replace a frozen function")
    return functions
