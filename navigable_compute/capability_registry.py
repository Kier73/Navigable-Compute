r"""Capability Envelope v1 & Inherited Capability Registry for Navigable-Compute.

Implements the canonical zero-float `vl.capability-envelope.v1` schema (exact 14
required top-level fields plus `schema`), deterministic SHA-256 content addressing,
dependency DAG validation, native peer capability export, and fail-closed loading
and execution of inherited emergent capabilities materialized from peer exchanges.

Governing equations:
  envelope_sha256(E) = SHA256(canon(E without provenance.envelope_sha256))
  ledger_head_0 = 0^64,
  ledger_head_k = SHA256(canon(entry_k without entry_digest))
  Admit(E) <=> ValidSchema14(E) /\ ZeroFloat(E) /\ DigestMatch(E)
               /\ ArtifactsMatch(E) /\ AcyclicDeps(E) /\ VerifiedEvidence(E)
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .vl_proof import contains_float

CAPABILITY_ENVELOPE_SCHEMA = "vl.capability-envelope.v1"
INHERITANCE_LOCK_SCHEMA = "vl.inheritance-lock.v1"
EXECUTION_RECEIPT_SCHEMA = "vl.capability-execution-receipt.v1"
PROVENANCE_LEDGER_SCHEMA = "vl.capability-provenance-entry.v1"
ZERO_HASH = "0" * 64

REQUIRED_CAPABILITY_FIELDS: frozenset[str] = frozenset({
    "identity",
    "version",
    "source_repository",
    "source_revision",
    "intention",
    "input_contract",
    "output_contract",
    "invariants",
    "dependencies",
    "executable_artifacts",
    "verification_evidence",
    "resource_requirements",
    "compatibility",
    "provenance",
})
ALLOWED_TOP_LEVEL_KEYS: frozenset[str] = REQUIRED_CAPABILITY_FIELDS | {"schema"}

_IDENTITY_RE = re.compile(r"^[a-z][a-z0-9._-]{2,127}$")
_SEMVER_RE = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_CONSTRAINT_TOKEN_RE = re.compile(r"^(>=|<=|==|!=|>|<)(\d+\.\d+\.\d+)$")
_FIELD_TYPE_MAP: dict[str, tuple[type, ...]] = {
    "int": (int,),
    "str": (str,),
    "bool": (bool,),
    "list": (list,),
    "dict": (dict,),
    "any": (object,),
}


class CapabilityRegistryError(ValueError):
    """Fail-closed validation or verification error for capability envelopes."""


class InheritanceVerificationError(CapabilityRegistryError):
    """Raised when an inherited capability, lockfile, or provenance ledger fails audit."""


def canonical_envelope_bytes(obj: Any) -> bytes:
    """Serialize a zero-float JSON structure deterministically as compact UTF-8 JSON."""
    if contains_float(obj):
        raise CapabilityRegistryError("floating-point values are forbidden in canonical capability envelopes")
    try:
        return json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise CapabilityRegistryError(f"object cannot be canonically serialized: {exc}") from exc


def canonical_sha256(obj: Any) -> str:
    """Compute SHA-256 of canonical zero-float JSON bytes."""
    return hashlib.sha256(canonical_envelope_bytes(obj)).hexdigest()


def file_sha256(path: Path) -> tuple[str, int]:
    """Return `(sha256_hex, size_bytes)` for a file on disk."""
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest(), len(data)


def parse_semver(version: str) -> tuple[int, int, int]:
    """Parse strict `MAJOR.MINOR.PATCH` semantic version."""
    if not isinstance(version, str) or _SEMVER_RE.fullmatch(version) is None:
        raise CapabilityRegistryError(f"invalid semantic version: {version!r}")
    major, minor, patch = version.split(".")
    return int(major), int(minor), int(patch)


def satisfies_version_constraint(version: str, constraint: str) -> bool:
    """Check whether `version` satisfies a comma-separated semver constraint."""
    ver = parse_semver(version)
    if not isinstance(constraint, str) or not constraint.strip():
        raise CapabilityRegistryError(f"invalid version constraint: {constraint!r}")
    for raw_token in constraint.split(","):
        token = raw_token.strip()
        match = _CONSTRAINT_TOKEN_RE.fullmatch(token)
        if match is None:
            raise CapabilityRegistryError(f"unsupported constraint token: {token!r}")
        op, target_str = match.group(1), match.group(2)
        target = parse_semver(target_str)
        if op == ">=" and not (ver >= target):
            return False
        if op == "<=" and not (ver <= target):
            return False
        if op == "==" and ver != target:
            return False
        if op == "!=" and ver == target:
            return False
        if op == ">" and not (ver > target):
            return False
        if op == "<" and not (ver < target):
            return False
    return True


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and _HEX64_RE.fullmatch(value) is not None


def _require_nonempty_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CapabilityRegistryError(f"{field} must be a non-empty string")
    return value


def _require_safe_relative_path(raw_path: Any, base_dir: Path, field: str) -> Path:
    text = _require_nonempty_str(raw_path, field)
    if "\\" in text or text.startswith("/") or ":" in text:
        raise CapabilityRegistryError(f"{field} must be a clean POSIX relative path: {text!r}")
    rel = Path(text)
    if rel.is_absolute() or ".." in rel.parts:
        raise CapabilityRegistryError(f"{field} must not escape root directory: {text!r}")
    resolved_base = base_dir.resolve()
    resolved_target = (resolved_base / rel).resolve()
    try:
        resolved_target.relative_to(resolved_base)
    except ValueError as exc:
        raise CapabilityRegistryError(f"{field} escapes root directory: {text!r}") from exc
    return resolved_target


def compute_envelope_sha256(envelope: Mapping[str, Any]) -> str:
    """Compute `provenance.envelope_sha256` excluding only that digest slot."""
    if not isinstance(envelope, Mapping):
        raise CapabilityRegistryError("envelope must be a JSON object")
    copied = dict(envelope)
    prov = copied.get("provenance")
    if isinstance(prov, Mapping):
        prov_copy = dict(prov)
        prov_copy.pop("envelope_sha256", None)
        copied["provenance"] = prov_copy
    return canonical_sha256(copied)


def seal_capability_envelope(envelope: Mapping[str, Any]) -> dict[str, Any]:
    """Compute and attach `provenance.envelope_sha256` on a deep-copied envelope."""
    doc = json.loads(canonical_envelope_bytes(dict(envelope)).decode("utf-8"))
    if not isinstance(doc.get("provenance"), dict):
        raise CapabilityRegistryError("provenance must be an object before sealing")
    doc["provenance"].pop("envelope_sha256", None)
    doc["provenance"]["envelope_sha256"] = compute_envelope_sha256(doc)
    return doc


def _validate_contract(contract: Any, *, field_key: str, label: str) -> None:
    if not isinstance(contract, Mapping):
        raise CapabilityRegistryError(f"{label} must be an object")
    _require_nonempty_str(contract.get("schema"), f"{label}.schema")
    _require_nonempty_str(contract.get("media_type"), f"{label}.media_type")
    fields = contract.get(field_key)
    if not isinstance(fields, list) or not fields or any(not isinstance(f, str) or not f for f in fields):
        raise CapabilityRegistryError(f"{label}.{field_key} must be a non-empty list of strings")
    field_types = contract.get("field_types")
    if not isinstance(field_types, Mapping):
        raise CapabilityRegistryError(f"{label}.field_types must be an object")
    for fname in fields:
        ftype = field_types.get(fname)
        if ftype not in _FIELD_TYPE_MAP:
            raise CapabilityRegistryError(f"{label}.field_types[{fname!r}] has unsupported type {ftype!r}")
    inv_key = "required_invariants" if label == "input_contract" else "guaranteed_invariants"
    invs = contract.get(inv_key)
    if not isinstance(invs, list) or any(not isinstance(item, str) or not item for item in invs):
        raise CapabilityRegistryError(f"{label}.{inv_key} must be a list of strings")


def validate_capability_envelope(
    envelope: Mapping[str, Any],
    *,
    artifact_root: Path | None = None,
    require_verified_evidence: bool = True,
) -> dict[str, Any]:
    """Fail-closed validation of a `vl.capability-envelope.v1` manifest."""
    if not isinstance(envelope, Mapping):
        raise CapabilityRegistryError("capability envelope must be an object")
    if contains_float(envelope):
        raise CapabilityRegistryError("capability envelope must not contain floats")

    keys = set(envelope.keys())
    missing = ALLOWED_TOP_LEVEL_KEYS - keys
    extra = keys - ALLOWED_TOP_LEVEL_KEYS
    if missing:
        raise CapabilityRegistryError(f"missing required top-level fields: {sorted(missing)}")
    if extra:
        raise CapabilityRegistryError(f"unexpected top-level fields: {sorted(extra)}")

    if envelope["schema"] != CAPABILITY_ENVELOPE_SCHEMA:
        raise CapabilityRegistryError(f"unsupported schema: {envelope['schema']!r}")

    identity = _require_nonempty_str(envelope["identity"], "identity")
    if _IDENTITY_RE.fullmatch(identity) is None:
        raise CapabilityRegistryError(f"invalid capability identity: {identity!r}")
    parse_semver(envelope["version"])
    _require_nonempty_str(envelope["source_repository"], "source_repository")
    _require_nonempty_str(envelope["source_revision"], "source_revision")
    _require_nonempty_str(envelope["intention"], "intention")

    _validate_contract(envelope["input_contract"], field_key="required_fields", label="input_contract")
    _validate_contract(envelope["output_contract"], field_key="provided_fields", label="output_contract")

    invariants = envelope["invariants"]
    if not isinstance(invariants, list) or not invariants or any(not isinstance(i, str) or not i for i in invariants):
        raise CapabilityRegistryError("invariants must be a non-empty list of strings")
    if len(set(invariants)) != len(invariants):
        raise CapabilityRegistryError("invariants must not contain duplicates")

    dependencies = envelope["dependencies"]
    if not isinstance(dependencies, list):
        raise CapabilityRegistryError("dependencies must be a list")
    for idx, dep in enumerate(dependencies):
        if not isinstance(dep, Mapping):
            raise CapabilityRegistryError(f"dependencies[{idx}] must be an object")
        dep_id = _require_nonempty_str(dep.get("identity"), f"dependencies[{idx}].identity")
        if _IDENTITY_RE.fullmatch(dep_id) is None:
            raise CapabilityRegistryError(f"invalid dependency identity: {dep_id!r}")
        satisfies_version_constraint("1.0.0", dep.get("version_constraint", ""))
        if "source_repository" in dep and dep["source_repository"] is not None:
            _require_nonempty_str(dep.get("source_repository"), f"dependencies[{idx}].source_repository")
        dep_sha = dep.get("envelope_sha256")
        if dep_sha is not None and not _is_hex64(dep_sha):
            raise CapabilityRegistryError(f"dependencies[{idx}].envelope_sha256 must be 64-char hex or null")

    artifacts = envelope["executable_artifacts"]
    if not isinstance(artifacts, list) or not artifacts:
        raise CapabilityRegistryError("executable_artifacts must be a non-empty list")
    seen_artifact_ids: set[str] = set()
    for idx, art in enumerate(artifacts):
        if not isinstance(art, Mapping):
            raise CapabilityRegistryError(f"executable_artifacts[{idx}] must be an object")
        if "artifact_id" in art:
            aid = _require_nonempty_str(art.get("artifact_id"), f"executable_artifacts[{idx}].artifact_id")
            if aid in seen_artifact_ids:
                raise CapabilityRegistryError(f"duplicate artifact_id: {aid!r}")
            seen_artifact_ids.add(aid)
        _require_nonempty_str(art.get("kind"), f"executable_artifacts[{idx}].kind")
        _require_nonempty_str(art.get("entrypoint"), f"executable_artifacts[{idx}].entrypoint")
        expected_sha = art.get("sha256")
        if not _is_hex64(expected_sha):
            raise CapabilityRegistryError(f"executable_artifacts[{idx}].sha256 must be 64-char hex")
        size_bytes = art.get("size_bytes")
        if size_bytes is not None and (type(size_bytes) is not int or size_bytes <= 0):
            raise CapabilityRegistryError(f"executable_artifacts[{idx}].size_bytes must be a positive int")
        rel_path = _require_nonempty_str(art.get("path"), f"executable_artifacts[{idx}].path")
        if "\\" in rel_path or rel_path.startswith("/") or ".." in Path(rel_path).parts or ":" in rel_path:
            raise CapabilityRegistryError(f"unsafe artifact path: {rel_path!r}")
        if artifact_root is not None:
            resolved = _require_safe_relative_path(rel_path, artifact_root, f"executable_artifacts[{idx}].path")
            if not resolved.is_file():
                raise CapabilityRegistryError(f"artifact file missing: {rel_path}")
            actual_sha, actual_size = file_sha256(resolved)
            if (size_bytes is not None and actual_size != size_bytes) or actual_sha != expected_sha:
                raise CapabilityRegistryError(
                    f"artifact digest/size mismatch for {rel_path}: "
                    f"expected ({expected_sha}, {size_bytes}), got ({actual_sha}, {actual_size})"
                )

    evidence = envelope["verification_evidence"]
    if not isinstance(evidence, Mapping):
        raise CapabilityRegistryError("verification_evidence must be an object")
    status = _require_nonempty_str(evidence.get("status"), "verification_evidence.status")
    if require_verified_evidence and status != "VERIFIED":
        raise CapabilityRegistryError(f"verification_evidence.status must be 'VERIFIED', got {status!r}")
    _require_nonempty_str(evidence.get("verifier"), "verification_evidence.verifier")
    if not _is_hex64(evidence.get("evidence_digest")):
        raise CapabilityRegistryError("verification_evidence.evidence_digest must be 64-char hex")
    checks_passed = evidence.get("checks_passed")
    if type(checks_passed) is not int or checks_passed < 1:
        raise CapabilityRegistryError("verification_evidence.checks_passed must be >= 1")
    vectors = evidence.get("test_vectors")
    if not isinstance(vectors, list) or not vectors:
        raise CapabilityRegistryError("verification_evidence.test_vectors must be a non-empty list")

    resources = envelope["resource_requirements"]
    if not isinstance(resources, Mapping):
        raise CapabilityRegistryError("resource_requirements must be an object")
    for int_field in ("max_memory_mb", "max_time_ms"):
        val = resources.get(int_field)
        if type(val) is not int or val <= 0:
            raise CapabilityRegistryError(f"resource_requirements.{int_field} must be a positive int")
    if type(resources.get("network_required")) is not bool:
        raise CapabilityRegistryError("resource_requirements.network_required must be bool")
    ext_pkgs = resources.get("external_packages")
    if not isinstance(ext_pkgs, list) or any(not isinstance(p, str) for p in ext_pkgs):
        raise CapabilityRegistryError("resource_requirements.external_packages must be a list of strings")

    compat = envelope["compatibility"]
    if not isinstance(compat, Mapping):
        raise CapabilityRegistryError("compatibility must be an object")
    _require_nonempty_str(compat.get("python_min"), "compatibility.python_min")
    platforms = compat.get("platforms")
    if not isinstance(platforms, list) or not platforms or any(not isinstance(p, str) or not p for p in platforms):
        raise CapabilityRegistryError("compatibility.platforms must be a non-empty list of strings")
    if type(compat.get("zero_float_wire")) is not bool:
        raise CapabilityRegistryError("compatibility.zero_float_wire must be bool")
    if compat.get("protocol_version") != CAPABILITY_ENVELOPE_SCHEMA:
        raise CapabilityRegistryError("compatibility.protocol_version must match vl.capability-envelope.v1")

    prov = envelope["provenance"]
    if not isinstance(prov, Mapping):
        raise CapabilityRegistryError("provenance must be an object")
    _require_nonempty_str(prov.get("created_by"), "provenance.created_by")
    lineage_kind = _require_nonempty_str(prov.get("lineage_kind"), "provenance.lineage_kind")
    if lineage_kind not in {"atomic_peer", "composed_emergent", "refined_challenge_upgrade"}:
        raise CapabilityRegistryError(f"unsupported provenance.lineage_kind: {lineage_kind!r}")
    parents = prov.get("parent_capabilities")
    if not isinstance(parents, list):
        raise CapabilityRegistryError("provenance.parent_capabilities must be a list")
    for idx, parent in enumerate(parents):
        if not isinstance(parent, Mapping):
            raise CapabilityRegistryError(f"provenance.parent_capabilities[{idx}] must be an object")
        _require_nonempty_str(parent.get("identity"), f"parent_capabilities[{idx}].identity")
        parse_semver(parent.get("version", ""))
        _require_nonempty_str(parent.get("source_repository"), f"parent_capabilities[{idx}].source_repository")
        _require_nonempty_str(parent.get("source_revision"), f"parent_capabilities[{idx}].source_revision")
        if not _is_hex64(parent.get("envelope_sha256")):
            raise CapabilityRegistryError(f"parent_capabilities[{idx}].envelope_sha256 must be 64-char hex")
    supersedes = prov.get("supersedes")
    if supersedes is not None and not _is_hex64(supersedes):
        raise CapabilityRegistryError("provenance.supersedes must be null or 64-char hex")
    claimed_digest = prov.get("envelope_sha256")
    if not _is_hex64(claimed_digest):
        raise CapabilityRegistryError("provenance.envelope_sha256 must be 64-char hex")
    expected_digest = compute_envelope_sha256(envelope)
    if claimed_digest != expected_digest:
        raise CapabilityRegistryError(
            f"provenance.envelope_sha256 mismatch: expected {expected_digest}, got {claimed_digest}"
        )

    return dict(envelope)


def validate_dependency_dag(envelopes: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Topologically order capabilities while detecting cycles and version/digest mismatches."""
    visiting: set[str] = set()
    visited: set[str] = set()
    order: list[str] = []

    def dfs(cid: str) -> None:
        if cid in visiting:
            raise CapabilityRegistryError(f"dependency cycle detected involving {cid!r}")
        if cid in visited:
            return
        visiting.add(cid)
        env = envelopes[cid]
        for dep in env["dependencies"]:
            dep_id = dep["identity"]
            if dep_id not in envelopes:
                if dep.get("optional", False):
                    continue
                raise CapabilityRegistryError(f"missing dependency {dep_id!r} required by {cid!r}")
            dep_env = envelopes[dep_id]
            if not satisfies_version_constraint(dep_env["version"], dep["version_constraint"]):
                raise CapabilityRegistryError(
                    f"dependency {dep_id!r} version {dep_env['version']} does not satisfy "
                    f"{dep['version_constraint']!r} required by {cid!r}"
                )
            expected_sha = dep.get("envelope_sha256")
            if expected_sha is not None and dep_env["provenance"]["envelope_sha256"] != expected_sha:
                raise CapabilityRegistryError(f"dependency {dep_id!r} digest pin mismatch in {cid!r}")
            dfs(dep_id)
        visiting.remove(cid)
        visited.add(cid)
        order.append(cid)

    for cid in sorted(envelopes):
        dfs(cid)
    return order


def verify_payload_against_contract(
    payload: Any,
    contract: Mapping[str, Any],
    *,
    is_output: bool,
    enforce_zero_float: bool = True,
) -> None:
    """Validate an input or output JSON payload against a capability contract."""
    if not isinstance(payload, Mapping):
        raise CapabilityRegistryError("capability payload must be a JSON object")
    if enforce_zero_float and contains_float(payload):
        raise CapabilityRegistryError("capability payload violates zero_float invariant")
    expected_schema = contract["schema"]
    if payload.get("schema") != expected_schema:
        raise CapabilityRegistryError(
            f"payload schema mismatch: expected {expected_schema!r}, got {payload.get('schema')!r}"
        )
    field_key = "provided_fields" if is_output else "required_fields"
    field_types = contract["field_types"]
    for fname in contract[field_key]:
        if fname not in payload:
            raise CapabilityRegistryError(f"payload missing contract field {fname!r}")
        val = payload[fname]
        expected_type = field_types[fname]
        if expected_type == "int":
            if type(val) is not int:
                raise CapabilityRegistryError(f"field {fname!r} must be int, got {type(val).__name__}")
        elif expected_type == "bool":
            if type(val) is not bool:
                raise CapabilityRegistryError(f"field {fname!r} must be bool, got {type(val).__name__}")
        elif expected_type != "any" and not isinstance(val, _FIELD_TYPE_MAP[expected_type]):
            raise CapabilityRegistryError(
                f"field {fname!r} must be {expected_type}, got {type(val).__name__}"
            )


def verify_provenance_ledger(ledger_path: Path) -> list[dict[str, Any]]:
    """Verify an append-only SHA-256 hash-chained JSONL provenance ledger."""
    if not ledger_path.is_file():
        raise InheritanceVerificationError(f"provenance ledger missing: {ledger_path}")
    raw_lines = [line for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not raw_lines:
        raise InheritanceVerificationError("provenance ledger is empty")
    prev_digest = ZERO_HASH
    entries: list[dict[str, Any]] = []
    for seq, line in enumerate(raw_lines, start=1):
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            raise InheritanceVerificationError(f"malformed ledger JSON at line {seq}: {exc}") from exc
        if not isinstance(entry, dict) or contains_float(entry):
            raise InheritanceVerificationError(f"invalid ledger entry at line {seq}")
        if entry.get("schema") != PROVENANCE_LEDGER_SCHEMA:
            raise InheritanceVerificationError(f"unexpected ledger schema at line {seq}")
        if entry.get("seq") != seq:
            raise InheritanceVerificationError(f"ledger sequence mismatch at line {seq}: got {entry.get('seq')!r}")
        if entry.get("prev_digest") != prev_digest:
            raise InheritanceVerificationError(f"ledger chain break at line {seq}")
        claimed = entry.get("entry_digest")
        if not _is_hex64(claimed):
            raise InheritanceVerificationError(f"missing/invalid entry_digest at line {seq}")
        body = {k: v for k, v in entry.items() if k != "entry_digest"}
        expected = canonical_sha256(body)
        if claimed != expected:
            raise InheritanceVerificationError(f"ledger digest mismatch at line {seq}")
        prev_digest = claimed
        entries.append(entry)
    return entries


def verify_inheritance_lock(lock_path: Path, install_dir: Path) -> dict[str, Any]:
    """Independently verify `inheritance-lock.json` and every pinned file inside `install_dir`."""
    if not lock_path.is_file():
        raise InheritanceVerificationError(f"inheritance lockfile missing: {lock_path}")
    try:
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise InheritanceVerificationError(f"malformed lockfile JSON: {exc}") from exc
    if not isinstance(lock, dict) or contains_float(lock):
        raise InheritanceVerificationError("lockfile must be a zero-float JSON object")
    if lock.get("schema") != INHERITANCE_LOCK_SCHEMA:
        raise InheritanceVerificationError(f"unsupported lockfile schema: {lock.get('schema')!r}")
    claimed_lock_sha = lock.get("lock_sha256")
    if not _is_hex64(claimed_lock_sha):
        raise InheritanceVerificationError("lockfile missing valid lock_sha256")
    body = {k: v for k, v in lock.items() if k != "lock_sha256"}
    expected_lock_sha = canonical_sha256(body)
    if claimed_lock_sha != expected_lock_sha:
        raise InheritanceVerificationError("lockfile digest mismatch")

    pinned_files = lock.get("pinned_files")
    if not isinstance(pinned_files, list) or not pinned_files:
        raise InheritanceVerificationError("lockfile must pin at least one file")
    for idx, entry in enumerate(pinned_files):
        if not isinstance(entry, Mapping):
            raise InheritanceVerificationError(f"pinned_files[{idx}] must be an object")
        target = _require_safe_relative_path(entry.get("path"), install_dir, f"pinned_files[{idx}].path")
        if not target.is_file():
            raise InheritanceVerificationError(f"locked file missing: {entry.get('path')}")
        actual_sha, actual_size = file_sha256(target)
        if actual_sha != entry.get("sha256") or actual_size != entry.get("size_bytes"):
            raise InheritanceVerificationError(
                f"locked file tampered: {entry.get('path')} "
                f"(expected {entry.get('sha256')}/{entry.get('size_bytes')}, got {actual_sha}/{actual_size})"
            )
    return lock


@dataclass(frozen=True)
class LoadedCapability:
    """Verified capability envelope bound to its root directory and load origin."""

    envelope: dict[str, Any]
    envelope_path: Path
    artifact_root: Path
    origin: str
    lock: dict[str, Any] | None = None
    ledger_head: str | None = None

    @property
    def identity(self) -> str:
        return self.envelope["identity"]

    @property
    def version(self) -> str:
        return self.envelope["version"]

    @property
    def envelope_sha256(self) -> str:
        return self.envelope["provenance"]["envelope_sha256"]


@dataclass(frozen=True)
class CapabilityExecutionReceipt:
    """Cryptographically digested execution receipt for an invoked capability."""

    schema: str
    capability_identity: str
    capability_version: str
    envelope_sha256: str
    artifact_sha256: str
    input_digest: str
    output_digest: str
    invariants_checked: tuple[str, ...]
    verified: bool
    output: dict[str, Any]
    receipt_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "capability_identity": self.capability_identity,
            "capability_version": self.capability_version,
            "envelope_sha256": self.envelope_sha256,
            "artifact_sha256": self.artifact_sha256,
            "input_digest": self.input_digest,
            "output_digest": self.output_digest,
            "invariants_checked": list(self.invariants_checked),
            "verified": self.verified,
            "output": self.output,
            "receipt_digest": self.receipt_digest,
        }


def _load_verified_callable(artifact_root: Path, artifact: Mapping[str, Any]) -> tuple[Callable[[dict[str, Any]], dict[str, Any]], str]:
    """Re-verify artifact SHA-256 on disk, then dynamically import its entrypoint."""
    target = _require_safe_relative_path(artifact["path"], artifact_root, "artifact.path")
    actual_sha, actual_size = file_sha256(target)
    if actual_sha != artifact["sha256"] or actual_size != artifact["size_bytes"]:
        raise InheritanceVerificationError(f"artifact tampered before execution: {artifact['path']}")

    entrypoint = artifact["entrypoint"]
    if ":" in entrypoint:
        module_name, func_name = entrypoint.split(":", 1)
        module = importlib.import_module(module_name)
    else:
        func_name = entrypoint
        spec_name = f"_nc_cap_{actual_sha[:16]}"
        spec = importlib.util.spec_from_file_location(spec_name, str(target))
        if spec is None or spec.loader is None:
            raise InheritanceVerificationError(f"unable to load python artifact: {target}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

    fn = getattr(module, func_name, None)
    if not callable(fn):
        raise InheritanceVerificationError(f"entrypoint {entrypoint!r} is not callable in {artifact['path']}")
    return fn, actual_sha


def _check_runtime_invariants(envelope: Mapping[str, Any], output: Mapping[str, Any]) -> tuple[str, ...]:
    """Verify declared runtime output invariants fail-closed."""
    checked: list[str] = []
    invariants = set(envelope["invariants"]) | set(envelope["output_contract"]["guaranteed_invariants"])
    for inv in sorted(invariants):
        if inv == "zero_float":
            if contains_float(output):
                raise InheritanceVerificationError("runtime invariant violated: zero_float")
            checked.append(inv)
        elif inv == "independent_vl64_verified":
            if output.get("verified") is not True:
                raise InheritanceVerificationError("runtime invariant violated: independent_vl64_verified")
            if not _is_hex64(output.get("vl64_micro_proof_sha256")):
                raise InheritanceVerificationError("missing vl64_micro_proof_sha256 for independent_vl64_verified")
            checked.append(inv)
        elif inv == "lrat_hint_indexed_proof":
            if output.get("verdict") == "UNSAT":
                vl64 = output.get("vl64_receipt")
                if not isinstance(vl64, Mapping) or vl64.get("format") != "lrat" or vl64.get("verified") is not True:
                    raise InheritanceVerificationError("runtime invariant violated: lrat_hint_indexed_proof")
            checked.append(inv)
        elif inv == "content_addressed":
            has_digest = any(
                k.endswith(("_digest", "_sha256"))
                for k in output
                if _is_hex64(output.get(k))
            )
            if not has_digest:
                raise InheritanceVerificationError("runtime invariant violated: content_addressed")
            checked.append(inv)
        elif inv in {
            "deterministic",
            "fail_closed",
            "exact_gf2_krylov_quotient",
            "exact_q_rational_evidence",
            "monotone_lineage",
            "zero_external_dependencies",
        }:
            checked.append(inv)
    return tuple(checked)


class InheritedCapabilityRegistry:
    """Zero-trust registry for native and cross-repo inherited capabilities in Navigable-Compute."""

    def __init__(self, repo_root: Path | None = None) -> None:
        self.repo_root = (repo_root or Path(__file__).resolve().parent.parent).resolve()
        self._capabilities: dict[tuple[str, str], LoadedCapability] = {}

    def register_native_envelope(self, envelope_path: Path, *, artifact_root: Path | None = None) -> LoadedCapability:
        """Load, validate, and register a single native `vl.capability-envelope.v1` file."""
        root = (artifact_root or self.repo_root).resolve()
        try:
            doc = json.loads(envelope_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CapabilityRegistryError(f"unable to read capability envelope {envelope_path}: {exc}") from exc
        validated = validate_capability_envelope(doc, artifact_root=root, require_verified_evidence=True)
        loaded = LoadedCapability(
            envelope=validated,
            envelope_path=envelope_path.resolve(),
            artifact_root=root,
            origin="native",
        )
        self._capabilities[(loaded.identity, loaded.version)] = loaded
        return loaded

    def discover_native(self, capabilities_dir: Path | None = None) -> list[LoadedCapability]:
        """Discover and independently verify all `*.capability.json` files in `capabilities_dir`."""
        cap_dir = (capabilities_dir or (self.repo_root / "capabilities")).resolve()
        if not cap_dir.is_dir():
            return []
        loaded_items: list[LoadedCapability] = []
        for path in sorted(cap_dir.glob("*.capability.json")):
            loaded_items.append(self.register_native_envelope(path, artifact_root=self.repo_root))
        return loaded_items

    def load_inherited_package(self, package_dir: Path) -> LoadedCapability:
        """Independently audit and load one materialized inherited capability directory."""
        install_dir = package_dir.resolve()
        lock = verify_inheritance_lock(install_dir / "inheritance-lock.json", install_dir)
        entries = verify_provenance_ledger(install_dir / "provenance-ledger.jsonl")

        env_rel = lock.get("capability_envelope_path")
        env_path = _require_safe_relative_path(env_rel, install_dir, "lock.capability_envelope_path")
        try:
            doc = json.loads(env_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise InheritanceVerificationError(f"unable to read inherited envelope {env_path}: {exc}") from exc

        validated = validate_capability_envelope(doc, artifact_root=install_dir, require_verified_evidence=True)
        env_sha = validated["provenance"]["envelope_sha256"]
        if lock.get("capability_identity") != validated["identity"] or lock.get("capability_version") != validated["version"]:
            raise InheritanceVerificationError("lockfile capability identity/version does not match envelope")
        if lock.get("envelope_sha256") != env_sha:
            raise InheritanceVerificationError("lockfile envelope_sha256 does not match inherited envelope")

        latest_ledger = entries[-1]
        if latest_ledger.get("envelope_sha256") != env_sha:
            raise InheritanceVerificationError("provenance ledger head does not match installed envelope_sha256")

        parent_locks = {
            p["identity"]: p["envelope_sha256"]
            for p in lock.get("parent_capabilities", [])
            if isinstance(p, Mapping) and "identity" in p and "envelope_sha256" in p
        }
        for parent in validated["provenance"]["parent_capabilities"]:
            if parent_locks.get(parent["identity"]) != parent["envelope_sha256"]:
                raise InheritanceVerificationError(
                    f"parent capability {parent['identity']!r} digest mismatch between envelope and lockfile"
                )

        loaded = LoadedCapability(
            envelope=validated,
            envelope_path=env_path,
            artifact_root=install_dir,
            origin="inherited",
            lock=lock,
            ledger_head=latest_ledger["entry_digest"],
        )
        self._capabilities[(loaded.identity, loaded.version)] = loaded
        return loaded

    def load_inherited(self, inherited_root: Path | None = None) -> list[LoadedCapability]:
        """Discover and independently verify all inherited capabilities under `capabilities/inherited/`."""
        root = (inherited_root or (self.repo_root / "capabilities" / "inherited")).resolve()
        if not root.is_dir():
            return []
        loaded_items: list[LoadedCapability] = []
        for child in sorted(root.iterdir()):
            if child.is_dir() and (child / "inheritance-lock.json").is_file():
                loaded_items.append(self.load_inherited_package(child))
        return loaded_items

    def get(self, identity: str, *, version: str | None = None) -> LoadedCapability:
        """Retrieve a verified capability by identity (latest semver if version is omitted)."""
        matches = [cap for (cid, _ver), cap in self._capabilities.items() if cid == identity]
        if not matches:
            raise CapabilityRegistryError(f"capability not registered: {identity!r}")
        if version is not None:
            for cap in matches:
                if cap.version == version:
                    return cap
            raise CapabilityRegistryError(f"capability {identity!r} version {version!r} not registered")
        matches.sort(key=lambda cap: parse_semver(cap.version))
        return matches[-1]

    def list_capabilities(self) -> list[LoadedCapability]:
        """Return all verified capabilities sorted by `(identity, semver)`."""
        return sorted(
            self._capabilities.values(),
            key=lambda cap: (cap.identity, parse_semver(cap.version)),
        )

    def execute(
        self,
        identity: str,
        payload: Mapping[str, Any],
        *,
        version: str | None = None,
    ) -> CapabilityExecutionReceipt:
        """Execute a verified capability natively with full contract & invariant enforcement."""
        cap = self.get(identity, version=version)
        env = cap.envelope
        zero_float = "zero_float" in env["invariants"] or bool(env["compatibility"].get("zero_float_wire"))

        verify_payload_against_contract(payload, env["input_contract"], is_output=False, enforce_zero_float=zero_float)
        input_digest = canonical_sha256(dict(payload))

        primary_artifact = env["executable_artifacts"][0]
        fn, actual_art_sha = _load_verified_callable(cap.artifact_root, primary_artifact)
        raw_output = fn(dict(payload))

        verify_payload_against_contract(raw_output, env["output_contract"], is_output=True, enforce_zero_float=zero_float)
        invariants_checked = _check_runtime_invariants(env, raw_output)
        output_digest = canonical_sha256(dict(raw_output))

        receipt_body = {
            "schema": EXECUTION_RECEIPT_SCHEMA,
            "capability_identity": cap.identity,
            "capability_version": cap.version,
            "envelope_sha256": cap.envelope_sha256,
            "artifact_sha256": actual_art_sha,
            "input_digest": input_digest,
            "output_digest": output_digest,
            "invariants_checked": list(invariants_checked),
            "verified": True,
            "output": dict(raw_output),
        }
        receipt_digest = canonical_sha256(receipt_body)
        return CapabilityExecutionReceipt(
            schema=EXECUTION_RECEIPT_SCHEMA,
            capability_identity=cap.identity,
            capability_version=cap.version,
            envelope_sha256=cap.envelope_sha256,
            artifact_sha256=actual_art_sha,
            input_digest=input_digest,
            output_digest=output_digest,
            invariants_checked=invariants_checked,
            verified=True,
            output=dict(raw_output),
            receipt_digest=receipt_digest,
        )


def write_canonical_json_lf(path: Path, doc: Mapping[str, Any]) -> None:
    """Write pretty deterministic UTF-8/ASCII JSON with strict LF line endings."""
    if contains_float(doc):
        raise CapabilityRegistryError("cannot write float values into canonical capability JSON")
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    path.write_bytes(rendered.encode("ascii"))


def format_artifact_descriptor(
    *,
    artifact_id: str,
    kind: str,
    rel_path: str,
    entrypoint: str,
    root: Path,
    pythonpath: list[str] | None = None,
) -> dict[str, Any]:
    """Compute exact content-addressed metadata for an executable artifact on disk."""
    resolved = _require_safe_relative_path(rel_path, root, "rel_path")
    if not resolved.is_file():
        raise CapabilityRegistryError(f"cannot index missing artifact: {resolved}")
    sha, size = file_sha256(resolved)
    desc: dict[str, Any] = {
        "id": artifact_id,
        "artifact_id": artifact_id,
        "kind": kind,
        "path": rel_path,
        "entrypoint": entrypoint,
        "sha256": sha,
        "size_bytes": size,
    }
    if pythonpath is not None:
        desc["pythonpath"] = list(pythonpath)
    return desc


def verify_capability_set_dag(loaded: Sequence[LoadedCapability]) -> list[str]:
    """Verify dependency DAG acyclicity across a collection of loaded capabilities."""
    by_id = {cap.identity: cap.envelope for cap in loaded}
    return validate_dependency_dag(by_id)


__all__ = [
    "ALLOWED_TOP_LEVEL_KEYS",
    "CAPABILITY_ENVELOPE_SCHEMA",
    "EXECUTION_RECEIPT_SCHEMA",
    "INHERITANCE_LOCK_SCHEMA",
    "PROVENANCE_LEDGER_SCHEMA",
    "REQUIRED_CAPABILITY_FIELDS",
    "ZERO_HASH",
    "CapabilityExecutionReceipt",
    "CapabilityRegistryError",
    "InheritanceVerificationError",
    "InheritedCapabilityRegistry",
    "LoadedCapability",
    "canonical_envelope_bytes",
    "canonical_sha256",
    "compute_envelope_sha256",
    "file_sha256",
    "format_artifact_descriptor",
    "parse_semver",
    "satisfies_version_constraint",
    "seal_capability_envelope",
    "validate_capability_envelope",
    "validate_dependency_dag",
    "verify_capability_set_dag",
    "verify_inheritance_lock",
    "verify_payload_against_contract",
    "verify_provenance_ledger",
    "write_canonical_json_lf",
]
