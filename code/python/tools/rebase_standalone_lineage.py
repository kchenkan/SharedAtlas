"""Rebase stale standalone provenance links after a trusted parent refresh.

Standalone refinement provenance stores the exact SHA-256 of its parent
provenance.  A resumed base run may refresh only the parent's implementation
fingerprints while leaving its certified UV artifact unchanged.  Descendants
then retain a stale hash even though both ends of the lineage are standalone.

This tool updates such links only after the current parent chain audits cleanly
and the descendant's certified UV still matches its recorded hash.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from sharedatlas.run_sota_dataset import sha256
from sharedatlas.standalone_analysis import audit_provenance


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def provenance_depth(path: Path, chain: set[Path] | None = None) -> int:
    resolved = path.resolve()
    visited = set() if chain is None else set(chain)
    if resolved in visited:
        raise RuntimeError(f"cyclic provenance at {resolved}")
    visited.add(resolved)
    document = load_json(resolved)
    source_value = document.get("source_provenance")
    if not source_value:
        return 0
    source = Path(str(source_value)).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    return 1 + provenance_depth(source, visited)


def collect_provenance(documents: list[Path]) -> dict[Path, tuple[str, str]]:
    records: dict[Path, tuple[str, str]] = {}
    for document_path in documents:
        document = load_json(document_path)
        for asset in document.get("assets", []):
            asset_id = str(asset.get("id", ""))
            for method in asset.get("methods", []):
                value = method.get("provenance")
                if not value:
                    continue
                path = Path(str(value)).resolve()
                if path.is_file():
                    records[path] = (asset_id, str(method.get("id", "")))
    return records


def rebase(path: Path, *, asset_id: str, method_id: str) -> bool:
    document = load_json(path)
    source_value = document.get("source_provenance")
    if not source_value:
        return False
    source = Path(str(source_value)).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    expected = str(document.get("source_provenance_sha256", ""))
    actual = sha256(source)
    if expected == actual:
        return False
    if not expected:
        raise RuntimeError(f"{asset_id}: {method_id} has no parent hash")
    candidate_hash = str(document.get("candidate_uv_sha256", ""))
    candidate_uv = path.parent / "uv.json"
    if not candidate_hash or not candidate_uv.is_file():
        raise RuntimeError(
            f"{asset_id}: {method_id} cannot prove its certified UV is unchanged"
        )
    if sha256(candidate_uv) != candidate_hash:
        raise RuntimeError(f"{asset_id}: {method_id} certified UV hash mismatch")
    source_errors = audit_provenance(
        source,
        asset_id=asset_id,
        method_id=f"{method_id} current source",
    )
    if source_errors:
        raise RuntimeError("; ".join(source_errors))
    history = list(document.get("lineage_rebase_history", []))
    history.append(
        {
            "previous_source_provenance_sha256": expected,
            "current_source_provenance_sha256": actual,
            "reason": "trusted parent provenance refreshed; certified child UV unchanged",
        }
    )
    document["source_provenance_sha256"] = actual
    document["lineage_rebase_history"] = history
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--document", type=Path, action="append", required=True)
    args = parser.parse_args()
    documents = [path.resolve() for path in args.document]
    for path in documents:
        if not path.is_file():
            raise FileNotFoundError(path)
    records = collect_provenance(documents)
    ordered = sorted(
        records,
        key=lambda path: (provenance_depth(path), str(path).lower()),
    )
    changed = 0
    for path in ordered:
        asset_id, method_id = records[path]
        if rebase(path, asset_id=asset_id, method_id=method_id):
            changed += 1
            print(f"rebased {asset_id}: {method_id}", flush=True)
    print(f"rebased {changed} standalone provenance link(s)", flush=True)


if __name__ == "__main__":
    main()
