"""NCR-024: Canonical zero-float `vl.navigable-proof.v1` envelope for The Virtual Layer.

Implements The Virtual Layer integration contract (#43):
  1. Zero-float boundary (`contains_float == False` recursively across all fields).
  2. Domain-separated SHA-256 digest:
         nu = SHA256("vl.navigable-proof.v1" || 0x00 || canon(body_without_nu))
  3. Explicit epistemic status (`WITNESS_GROUNDED` for independently verified lanes,
     `PREFIX_GROUNDED` for deterministic algebraic recomputation; never `FITTED` or
     `HYPOTHESIS`).
  4. Zero external dependencies so standalone auditors (`audit.py` / `audit.mjs`) can
     verify envelopes without importing `navigable_compute`.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Any, Optional

VL_PROOF_SCHEMA = "vl.navigable-proof.v1"
VL_PROOF_MAX_BYTES = 2_000_000
VALID_EPISTEMIC_STATUSES = ("WITNESS_GROUNDED", "PREFIX_GROUNDED")
_REQUIRED_KEYS = frozenset({
    "schema",
    "lane",
    "epistemic_status",
    "independent_checker",
    "source_digest",
    "proof_digest",
    "coordinate",
    "summary",
    "payload",
    "envelope_digest",
})


def contains_float(value: Any) -> bool:
    """Return True if any float exists anywhere inside a JSON-compatible tree."""
    if isinstance(value, float):
        return True
    if isinstance(value, dict):
        return any(contains_float(k) or contains_float(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return any(contains_float(item) for item in value)
    return False


def _sanitize_zero_float(value: Any) -> Any:
    """Convert tuples/bytes to canonical JSON-safe zero-float primitives."""
    if isinstance(value, float):
        raise ValueError("float values are forbidden in vl.navigable-proof.v1")
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, (bytes, bytearray)):
        return value.hex()
    if isinstance(value, (list, tuple)):
        return [_sanitize_zero_float(item) for item in value]
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError("JSON object keys must be strings")
            out[k] = _sanitize_zero_float(v)
        return out
    raise ValueError(f"unsupported non-canonical value type: {type(value).__name__}")


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize obj as strict ASCII canonical JSON with zero floats."""
    if contains_float(obj):
        raise ValueError("float values are forbidden in canonical JSON")
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def domain_sha256(domain: str, body: dict[str, Any]) -> str:
    """Compute SHA256(domain || 0x00 || canon(body))."""
    if not isinstance(domain, str) or not domain.isascii() or not domain:
        raise ValueError("domain must be a non-empty ASCII string")
    raw = canonical_json_bytes(body)
    return sha256(domain.encode("ascii") + b"\x00" + raw).hexdigest()


def _is_hex64(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def _format_coordinate(coordinate: Optional[int | str]) -> Optional[str]:
    if coordinate is None:
        return None
    if isinstance(coordinate, bool):
        raise ValueError("coordinate cannot be bool")
    if isinstance(coordinate, int):
        if coordinate < 0:
            raise ValueError("coordinate must be non-negative")
        return str(coordinate)
    if isinstance(coordinate, str):
        if not coordinate or not coordinate.isascii() or not coordinate.isdecimal():
            raise ValueError("coordinate string must be canonical decimal")
        if len(coordinate) > 1 and coordinate[0] == "0":
            raise ValueError("coordinate string must not have leading zeros")
        return coordinate
    raise ValueError("coordinate must be int, canonical decimal str, or None")


def _pairs_unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in items:
        if k in out:
            raise ValueError("duplicate JSON object key")
        out[k] = v
    return out


def _reject_float_token(token: str) -> Any:
    raise ValueError(f"floating-point token forbidden in vl.navigable-proof.v1: {token}")


@dataclass(frozen=True)
class NavigableProofEnvelope:
    schema: str
    lane: str
    epistemic_status: str
    independent_checker: bool
    source_digest: str
    proof_digest: str
    coordinate: Optional[str]
    summary: dict[str, Any]
    payload: dict[str, Any]
    envelope_digest: str

    def body_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "lane": self.lane,
            "epistemic_status": self.epistemic_status,
            "independent_checker": self.independent_checker,
            "source_digest": self.source_digest,
            "proof_digest": self.proof_digest,
            "coordinate": self.coordinate,
            "summary": self.summary,
            "payload": self.payload,
        }

    def to_dict(self) -> dict[str, Any]:
        doc = self.body_dict()
        doc["envelope_digest"] = self.envelope_digest
        return doc

    def to_bytes(self) -> bytes:
        return encode_vl_proof(self)


def build_vl_proof(
    *,
    lane: str,
    independent_checker: bool,
    source_digest: str,
    proof_digest: str,
    summary: dict[str, Any],
    payload: dict[str, Any],
    coordinate: Optional[int | str] = None,
    epistemic_status: Optional[str] = None,
) -> NavigableProofEnvelope:
    """Construct a canonical zero-float `vl.navigable-proof.v1` envelope."""
    if not isinstance(lane, str) or not lane or not lane.isascii():
        raise ValueError("lane must be a non-empty ASCII string")
    if not isinstance(independent_checker, bool):
        raise ValueError("independent_checker must be bool")
    status = epistemic_status or (
        "WITNESS_GROUNDED" if independent_checker else "PREFIX_GROUNDED"
    )
    if status not in VALID_EPISTEMIC_STATUSES:
        raise ValueError(f"unadmitted epistemic_status: {status}")
    if status == "WITNESS_GROUNDED" and not independent_checker:
        raise ValueError("WITNESS_GROUNDED requires independent_checker=True")
    if not _is_hex64(source_digest):
        raise ValueError("source_digest must be a 64-char lowercase hex SHA-256")
    if not _is_hex64(proof_digest):
        raise ValueError("proof_digest must be a 64-char lowercase hex SHA-256")
    coord = _format_coordinate(coordinate)
    clean_summary = _sanitize_zero_float(summary)
    clean_payload = _sanitize_zero_float(payload)
    if not isinstance(clean_summary, dict) or not isinstance(clean_payload, dict):
        raise ValueError("summary and payload must be dicts")
    body = {
        "schema": VL_PROOF_SCHEMA,
        "lane": lane,
        "epistemic_status": status,
        "independent_checker": independent_checker,
        "source_digest": source_digest,
        "proof_digest": proof_digest,
        "coordinate": coord,
        "summary": clean_summary,
        "payload": clean_payload,
    }
    nu = domain_sha256(VL_PROOF_SCHEMA, body)
    return NavigableProofEnvelope(
        schema=VL_PROOF_SCHEMA,
        lane=lane,
        epistemic_status=status,
        independent_checker=independent_checker,
        source_digest=source_digest,
        proof_digest=proof_digest,
        coordinate=coord,
        summary=clean_summary,
        payload=clean_payload,
        envelope_digest=nu,
    )


def emit_vl_proof(
    realization: Any,
    *,
    source_digest: Optional[str] = None,
    coordinate: Optional[int | str] = None,
    summary: Optional[dict[str, Any]] = None,
    payload: Optional[dict[str, Any]] = None,
) -> NavigableProofEnvelope:
    """Emit a `vl.navigable-proof.v1` envelope from an architect Realization or LaneRealization."""
    lane = getattr(realization, "lane", None)
    independent = getattr(realization, "independent_checker", None)
    if not isinstance(lane, str) or not isinstance(independent, bool):
        raise TypeError("realization must expose string lane and bool independent_checker")

    # LaneRealization already carries canonical source_digest/proof_digest/summary/payload.
    if hasattr(realization, "source_digest") and hasattr(realization, "proof_digest"):
        src = source_digest or realization.source_digest
        prf = realization.proof_digest
        coord = coordinate if coordinate is not None else getattr(realization, "coordinate", None)
        sum_dict = summary if summary is not None else dict(realization.summary)
        pay_dict = payload if payload is not None else dict(realization.payload)
        return build_vl_proof(
            lane=lane,
            independent_checker=independent,
            source_digest=src,
            proof_digest=prf,
            coordinate=coord,
            summary=sum_dict,
            payload=pay_dict,
        )

    # Classic v0.1-v0.3 architect.Realization (exact-gf2-affine, finite-observer-quotient,
    # task-scoped-quotient, construct-additive-law).
    cert = realization.certificate
    program = realization.program
    prog_digest = (
        source_digest
        or getattr(cert, "program_sha256", None)
        or sha256(
            canonical_json_bytes({
                "size": program.size,
                "instructions": [
                    [ins.op, ins.a, ins.b] for ins in program.instructions
                ],
            })
        ).hexdigest()
    )
    cert_payload = {
        "program_size": program.size,
        "instruction_count": len(program.instructions),
        "initial_hex": realization.initial.hex(),
        "observations": list(realization.observations),
    }
    cert_summary: dict[str, Any] = {
        "program_size": program.size,
        "observation_count": len(realization.observations),
    }
    if hasattr(cert, "global_state_bits"):
        cert_summary["global_state_bits"] = cert.global_state_bits
    if hasattr(cert, "examined_states"):
        cert_summary["examined_states"] = cert.examined_states
    if hasattr(cert, "certificates"):
        cert_summary["component_classes"] = [c.classes for c in cert.certificates]
    if hasattr(cert, "compositions"):
        cert_summary["compositions"] = cert.compositions
    if hasattr(cert, "solution_count"):
        cert_summary["solution_count_decimal"] = str(cert.solution_count)

    proof_digest = (
        getattr(cert, "digest", None)
        or getattr(cert, "evidence_digest", None)
        or sha256(canonical_json_bytes(cert_payload)).hexdigest()
    )
    if not _is_hex64(proof_digest):
        proof_digest = sha256(canonical_json_bytes(cert_payload)).hexdigest()

    return build_vl_proof(
        lane=lane,
        independent_checker=independent,
        source_digest=prog_digest,
        proof_digest=proof_digest,
        coordinate=coordinate,
        summary=summary if summary is not None else cert_summary,
        payload=payload if payload is not None else cert_payload,
    )


def encode_vl_proof(envelope: NavigableProofEnvelope) -> bytes:
    """Encode a NavigableProofEnvelope to canonical zero-float JSON bytes."""
    if not isinstance(envelope, NavigableProofEnvelope):
        raise TypeError("NavigableProofEnvelope required")
    body = envelope.body_dict()
    expected = domain_sha256(VL_PROOF_SCHEMA, body)
    if envelope.envelope_digest != expected:
        raise ValueError("envelope_digest mismatch on encode")
    raw = canonical_json_bytes(envelope.to_dict())
    if len(raw) > VL_PROOF_MAX_BYTES:
        raise ValueError("vl.navigable-proof.v1 envelope exceeds size budget")
    return raw


def decode_vl_proof(raw: bytes) -> NavigableProofEnvelope:
    """Strictly decode and verify a canonical zero-float `vl.navigable-proof.v1` envelope."""
    if not isinstance(raw, bytes) or not 0 < len(raw) <= VL_PROOF_MAX_BYTES:
        raise ValueError("not bounded envelope bytes")
    try:
        doc = json.loads(
            raw.decode("ascii"),
            object_pairs_hook=_pairs_unique,
            parse_float=_reject_float_token,
            parse_constant=_reject_float_token,
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid JSON envelope") from exc
    if not isinstance(doc, dict) or set(doc) != _REQUIRED_KEYS:
        raise ValueError("invalid vl.navigable-proof.v1 key set")
    if canonical_json_bytes(doc) != raw:
        raise ValueError("noncanonical vl.navigable-proof.v1 encoding")
    if doc["schema"] != VL_PROOF_SCHEMA:
        raise ValueError("unsupported schema")
    if contains_float(doc):
        raise ValueError("float forbidden in vl.navigable-proof.v1")
    envelope = build_vl_proof(
        lane=doc["lane"],
        independent_checker=doc["independent_checker"],
        source_digest=doc["source_digest"],
        proof_digest=doc["proof_digest"],
        coordinate=doc["coordinate"],
        summary=doc["summary"],
        payload=doc["payload"],
        epistemic_status=doc["epistemic_status"],
    )
    if envelope.envelope_digest != doc["envelope_digest"]:
        raise ValueError("domain-separated envelope_digest mismatch")
    return envelope


def verify_vl_proof(raw: bytes) -> bool:
    """Return True iff raw is a valid, canonical, zero-float `vl.navigable-proof.v1` proof."""
    try:
        decode_vl_proof(raw)
        return True
    except (ValueError, TypeError):
        return False
