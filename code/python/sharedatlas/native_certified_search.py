"""Isolated generator + final-selector native-g4 integration, not a runner.

Create this namespace *after* the enclosing performance/native/method-result
hooks are installed.  It copies their references without modifying the source
module, and never creates its own observer.  The certifier must call the same
outer session's measured native runner.  This module starts no experiment.
"""
from __future__ import annotations

import ast
import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import FunctionType, ModuleType
from typing import Callable

from sharedatlas.native_certified_repair_copies import (
    BASE_SOURCE_SHA256, create_native_certified_repairs,
)
from sharedatlas.native_raster_gate import (
    POLICY, NativeGateResult, finalize_candidate,
)


VERSION = "native-certified-generators-and-final-selectors-v2"
SELECTOR_NAMES = ("quality_guarded_selection", "fixed_budget_quality_selection")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def _coverage_evidence(result: NativeGateResult, estimate: int | None) -> dict:
    return {"authority": "actual native packed-UV certificate" if result.accepted else "not certified",
            "requested_gutter_px": 4, "native_status": result.status,
            "native_unique_covered_pixels": result.certificate.get("unique_covered_pixels") if result.certificate else None,
            "estimated_unique_covered_pixels": estimate,
            "retained_uv_precomputed_coverage_role": "non-authoritative estimate; never a final certificate",
            "cache_key": result.cache_key, "certificate": str(result.certificate_path),
            "binding": str(result.binding_path)}


def finalize_with_explicit_coverage(candidate: dict, **options) -> dict:
    """Keep the saved UV/proxy unchanged, while native row/quality wins.

    The original generator already saved its UV before this hook.  Rewriting
    that file to annotate a count would invalidate its full-artifact cache key.
    Therefore keep the old hint explicitly as an estimate, and store native
    authority in the candidate + quality metadata with its exact binding.
    Downstream geometric packing does not consume this UV count; every final
    selector below obtains coverage from the shared native certifier itself.
    """
    if options["gutter"] != 4:
        raise ValueError("The isolated corrected protocol retains gutter=4")
    transform = options["transform"]
    estimate = transform.get("precomputed_unique_covered_pixels")
    calls: list[NativeGateResult] = []
    certifier = options["certifier"]

    def observed_certifier(*args, **kwargs):
        result = certifier(*args, **kwargs)
        calls.append(result)
        return result

    candidate = finalize_candidate(candidate, **{**options, "certifier": observed_certifier})
    # Do not leave a native value in a row's transform while the saved UV has
    # its old estimate: the top-level authoritative field is separate.
    if estimate is None:
        transform.pop("precomputed_unique_covered_pixels", None)
    else:
        transform["precomputed_unique_covered_pixels"] = estimate
    if calls:
        evidence = _coverage_evidence(calls[-1], estimate)
    else:
        evidence = {"authority": "not certified", "native_status": "not_checked_original_guard_failed",
                    "estimated_unique_covered_pixels": estimate,
                    "retained_uv_precomputed_coverage_role": "non-authoritative estimate; never a final certificate"}
    candidate["coverage_evidence"] = evidence
    options["quality_document"]["storage"]["coverage_evidence"] = evidence
    _write(options["quality"], options["quality_document"])
    return candidate


class FinalSelectorBackstop:
    """Rank original eligible candidates using actual native coverage.

    Size: check every candidate in the lowest original texel group before
    scoring its native occupancy tie-break; advance to the next original
    group only when none passes.  Fixed: coverage is the primary key, so all
    materialized eligible rows must be checked.  No bound on an unverified
    occupancy proxy is assumed.  Shared-cache hits avoid repeated native work.
    """

    def __init__(self, *, certifier: Callable, mesh: Path, diagnostic_root: Path):
        self.certifier = certifier
        self.mesh = mesh
        self.diagnostic_root = diagnostic_root
        self.calls: list[dict] = []

    def _certified_copy(self, original: dict, *, mode: str, guard: Callable[[dict], bool]) -> tuple[dict | None, dict]:
        candidate = copy.deepcopy(original)
        trace = {"candidate_id": candidate.get("id"), "original_occupancy": candidate.get("occupancy"),
                 "original_texture_texels": candidate.get("texture_texels"), "mode": mode}
        try:
            uv = Path(candidate["provenance"]).parent/"uv.json"
            document = _load(uv)
            width, height = int(document["atlas_width"]), int(document["atlas_height"])
            actual_area = width * height
            allocation = int(candidate["texture_texels"])
            if mode == "size" and actual_area != allocation:
                raise ValueError("Selected size row must describe its actual UV-document allocation")
            if mode == "fixed" and (actual_area > allocation or width > int(candidate["atlas_width"])
                                    or height > int(candidate["atlas_height"])):
                raise ValueError("Actual cropped UV must fit the declared fixed allocation without scaling")
            result = self.certifier(uv, mesh=self.mesh, gutter=4)
            trace.update(status=result.status, cache_key=result.cache_key, cache_hit=result.cache_hit,
                         certificate=str(result.certificate_path), binding=str(result.binding_path), error=result.error)
            if not result.accepted:
                return None, trace
            certificate = result.certificate
            assert certificate is not None
            covered = int(certificate["unique_covered_pixels"])
            original_quality_path = Path(candidate["quality_metrics"]).resolve()
            original_quality_bytes = original_quality_path.read_bytes()
            quality = json.loads(original_quality_bytes.decode("utf-8"))
            old_estimate = quality["storage"].get("unique_covered_pixels")
            evidence = _coverage_evidence(result, old_estimate)
            quality["storage"].update(unique_covered_pixels=covered, occupancy=covered/actual_area,
                                      coverage_evidence=evidence)
            # Do not mutate baseline/legacy artifacts while checking a clone
            # (in particular a generated external-baseline fallback).
            # Raster cache identity intentionally excludes texture pixels.
            # Two same-UV candidates can have different RGB8/quality artifacts;
            # do not let one overwrite the other's authoritative metadata.
            quality_key = hashlib.sha256((result.cache_key+"\0"+str(original_quality_path)+"\0"
                +hashlib.sha256(original_quality_bytes).hexdigest()).encode()).hexdigest()
            quality_path = self.diagnostic_root/(quality_key[:24]+"_quality.json")
            _write(quality_path, quality)
            candidate.update(occupancy=covered/allocation, cropped_occupancy=covered/actual_area,
                             unique_covered_pixels=covered, minimum_gutter_px=certificate["minimum_gutter_px"],
                             coverage_evidence=evidence, validity=str(result.certificate_path),
                             quality_metrics=str(quality_path), native_raster_policy=POLICY,
                             native_raster_gate={"status": "valid", "cache_key": result.cache_key,
                                 "cache_hit": result.cache_hit, "certificate": str(result.certificate_path),
                                 "binding": str(result.binding_path)},
                             **{name: certificate[name] for name in (
                                 "flip_count", "degenerate_3d_count", "degenerate_uv_count",
                                 "geometric_self_overlap_pair_count", "inter_chart_overlap_pixels",
                                 "out_of_bounds_pixels")})
            trace.update(actual_occupancy=candidate["occupancy"], actual_unique_covered_pixels=covered,
                         original_guard_after_native_coverage=bool(guard(candidate)))
            return (candidate if trace["original_guard_after_native_coverage"] else None), trace
        except Exception as failure:
            trace.update(status="error", error=f"{type(failure).__name__}: {failure}")
            return None, trace

    def choose(self, eligible: list[dict], *, key: Callable, guard: Callable, mode: str) -> dict | None:
        if mode not in ("size", "fixed"):
            raise ValueError("Only the two declared modes are supported")
        # This exactly retains the old score order for attempts; final score
        # then uses native, not old proxy, occupancy.  No candidate is added.
        ordered = sorted(eligible, key=key)
        call = {"mode": mode, "eligible_ids_in_original_score_order": [row["id"] for row in ordered],
                "attempts": [], "selected_id": None}
        self.calls.append(call)
        if mode == "fixed":
            groups = [ordered]
        else:
            groups = []
            for candidate in ordered:
                if not groups or int(groups[-1][0]["texture_texels"]) != int(candidate["texture_texels"]):
                    groups.append([])
                groups[-1].append(candidate)
        selected = None
        for group in groups:
            certified = []
            for original in group:
                candidate, trace = self._certified_copy(original, mode=mode, guard=guard)
                call["attempts"].append(trace)
                if candidate is not None:
                    certified.append(candidate)
            if certified:
                selected = min(certified, key=key)
                call["selected_id"] = selected["id"]
                break
        _write(self.diagnostic_root/"selector_checks.json", {"version": VERSION, "calls": self.calls})
        return selected


class _SelectorTransformer(ast.NodeTransformer):
    def __init__(self, function: ast.FunctionDef, mode: str):
        self.mode = mode
        failures = [node for node in function.body if isinstance(node, ast.If)
                    and isinstance(node.test, ast.UnaryOp) and isinstance(node.test.op, ast.Not)
                    and isinstance(node.test.operand, ast.Name) and node.test.operand.id == "eligible"]
        eligible = [node for node in function.body if isinstance(node, ast.Assign)
                    and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == "eligible" and isinstance(node.value, ast.ListComp)]
        if len(failures) != 1 or len(eligible) != 1 or len(eligible[0].value.generators) != 1:
            raise ValueError("Original selector eligibility/failure shape changed")
        predicates = eligible[0].value.generators[0].ifs
        if len(predicates) != 1:
            raise ValueError("Original selector guard shape changed")
        self.failure_body = copy.deepcopy(failures[0].body)
        self.predicate = copy.deepcopy(predicates[0])
        self.selected_count = 0

    def visit_Assign(self, node: ast.Assign):
        if (len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "selected"):
            if not (isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == "min" and len(node.value.args) == 1
                    and isinstance(node.value.args[0], ast.Name) and node.value.args[0].id == "eligible"
                    and len(node.value.keywords) == 1 and node.value.keywords[0].arg == "key"
                    and isinstance(node.value.keywords[0].value, ast.Name)
                    and node.value.keywords[0].value.id == "score"):
                raise ValueError("Original selector ranking shape changed")
            self.selected_count += 1
            guard = ast.Lambda(ast.arguments(posonlyargs=[], args=[ast.arg("candidate")],
                kwonlyargs=[], kw_defaults=[], defaults=[]), self.predicate)
            node.value = ast.Call(ast.Name("_native_selector_choose", ast.Load()),
                [ast.Name("eligible", ast.Load())], [ast.keyword("key", ast.Name("score", ast.Load())),
                    ast.keyword("guard", guard), ast.keyword("mode", ast.Constant(self.mode))])
            failure = ast.If(ast.Compare(ast.Name("selected", ast.Load()), [ast.Is()], [ast.Constant(None)]),
                             self.failure_body, [])
            return [node, ast.copy_location(failure, node)]
        return self.generic_visit(node)


@dataclass
class CertifiedSearchNamespace:
    main: Callable
    generators: dict[str, Callable]
    selectors: dict[str, Callable]
    backstop: FinalSelectorBackstop
    implementation_bindings: dict[str, str]


def create_native_certified_search(pipeline: ModuleType, *, certifier: Callable,
                                   mesh: Path, diagnostic_root: Path) -> CertifiedSearchNamespace:
    """Clone main + five patched functions after all outer hooks are active.

    No module export is assigned and no on-disk code is edited.  ``main`` has
    the original code object but private globals containing the three gated
    generators and two final selectors.  Calls to the captured measured
    run/method_result helpers remain inside the *same* outer session.
    """
    source = Path(pipeline.__file__).read_bytes()
    if hashlib.sha256(source).hexdigest() != BASE_SOURCE_SHA256:
        raise ValueError("Refuse an unreviewed search source version")
    generators = create_native_certified_repairs(pipeline, certifier)
    bindings = {"native_certified_search_version": VERSION,
                "native_certified_search_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "repair_base_source_sha256": BASE_SOURCE_SHA256}
    generator_globals = next(iter(generators.values())).__globals__
    generator_globals["_native_finalize_candidate"] = finalize_with_explicit_coverage
    generator_globals["_native_provider_bindings"] = {**generator_globals["_native_provider_bindings"], **bindings}
    backstop = FinalSelectorBackstop(certifier=certifier, mesh=mesh, diagnostic_root=diagnostic_root)
    private_globals = dict(vars(pipeline))
    private_globals.update(generators)
    private_globals["_native_selector_choose"] = backstop.choose
    parsed = ast.parse(source.decode("utf-8"))
    functions = {node.name: node for node in parsed.body
                 if isinstance(node, ast.FunctionDef) and node.name in SELECTOR_NAMES}
    if set(functions) != set(SELECTOR_NAMES):
        raise ValueError("Missing original final selector")
    patched = []
    for name in SELECTOR_NAMES:
        transformer = _SelectorTransformer(functions[name], "size" if name == SELECTOR_NAMES[0] else "fixed")
        function = transformer.visit(copy.deepcopy(functions[name]))
        if transformer.selected_count != 1:
            raise ValueError("Expected exactly one final selection boundary")
        patched.append(function)
    module = ast.Module([ast.ImportFrom("__future__", [ast.alias("annotations")], 0), *patched], [])
    ast.fix_missing_locations(module)
    exec(compile(module, str(Path(__file__).resolve())+":private-final-selectors", "exec"), private_globals)
    main = FunctionType(pipeline.main.__code__, private_globals, pipeline.main.__name__,
                        pipeline.main.__defaults__, pipeline.main.__closure__)
    main.__kwdefaults__ = copy.copy(pipeline.main.__kwdefaults__)
    main.__annotations__ = dict(pipeline.main.__annotations__)
    selectors = {name: private_globals[name] for name in SELECTOR_NAMES}
    return CertifiedSearchNamespace(main, generators, selectors, backstop, bindings)
