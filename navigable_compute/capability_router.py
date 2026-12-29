r"""Empirical Cost-Aware Capability Pipeline Router (`navigable_compute.capability_router`).

Generalizes NCR-020 (`route_policy.py`) and NCR-021 (`compiled_routing.py`) from
internal interpreter strategies to cross-repository `vl.capability-envelope.v1`
composition pipelines. When multiple verified capability pipelines satisfy the same
composite intention, this router benchmarks them empirically in motion using paired
order-rotated execution, enforces zero-trust semantic verdict agreement, computes
the exact integer Pareto frontier, and seals a zero-float canonical routing policy.

Governing Equations:
1. **Zero-Float Integer Cost Vector ($\mathbf{c}(\pi) \in \mathbb{Z}_{\ge 0}^5$):**
   $$\mathbf{c}(\pi) = \bigl(\text{proof\_steps}(\pi),\; \text{proof\_bytes}(\pi),\;
     \text{bytes\_observed}(\pi),\; \text{elapsed\_us}(\pi),\; \text{hop\_count}(\pi)\bigr).$$
2. **Paired Semantic Agreement (Routing Never Holds Semantic Authority):**
   $$\forall x \in \mathcal{B},\; \forall \pi_a, \pi_b \in \Pi_{\text{valid}}:\;
     \operatorname{verified}(\pi_a(x)) \land \operatorname{verdict}(\pi_a(x)) = \operatorname{verdict}(\pi_b(x)).$$
3. **Strict Pareto Dominance ($\prec_O$ on minimized objective coordinates $O$):**
   $$\pi_a \prec_O \pi_b \iff
     \bigl(\forall k \in O:\; c_k(\pi_a) \le c_k(\pi_b)\bigr) \;\land\;
     \bigl(\exists k \in O:\; c_k(\pi_a) < c_k(\pi_b)\bigr).$$
4. **Pareto Frontier & Invariant-Aware Optimal Selection:**
   $$\mathcal{F}_O(\Pi) = \{\pi \in \Pi_{\text{valid}} \mid \neg\exists \pi' \in \Pi_{\text{valid}}:\; \pi' \prec_O \pi\},$$
   $$\pi^* = \arg\min_{\pi \in \mathcal{F}_O(\Pi)} \bigl(-|I(\pi)|,\; c_{O[0]}(\pi),\; \dots,\; \text{id}(\pi)\bigr).$$
"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Any

from .capability_registry import canonical_envelope_bytes, canonical_sha256
from .vl_proof import contains_float

CAPABILITY_ROUTING_POLICY_SCHEMA = "nc.capability-routing-policy.v1"
CAPABILITY_PARETO_SELECTION_SCHEMA = "nc.capability-pareto-selection.v1"

ROUTER_STRATEGY_STATIC_SHORTEST = "static-shortest-hop"
ROUTER_STRATEGY_LATENCY_ONLY = "latency-only"
ROUTER_STRATEGY_PARETO_EMPIRICAL = "pareto-empirical-cost"
ROUTER_STRATEGY_ANTI_PARETO_WORST = "anti-pareto-worst-cost"

VALID_ROUTER_STRATEGIES: frozenset[str] = frozenset({
    ROUTER_STRATEGY_STATIC_SHORTEST,
    ROUTER_STRATEGY_LATENCY_ONLY,
    ROUTER_STRATEGY_PARETO_EMPIRICAL,
})

ALL_COST_OBJECTIVES: tuple[str, ...] = (
    "proof_steps",
    "proof_bytes",
    "bytes_observed",
    "elapsed_us",
    "hop_count",
)
DEFAULT_PARETO_OBJECTIVES: tuple[str, ...] = (
    "proof_steps",
    "proof_bytes",
    "bytes_observed",
    "hop_count",
    "elapsed_us",
)


class CapabilityRoutingError(ValueError):
    """Fail-closed error raised when candidate routing fails audit or semantic agreement."""


@dataclass(frozen=True)
class CapabilityCostVector:
    """Exact zero-float integer cost vector across proof, observation, latency, and hop axes."""

    proof_steps: int = 0
    proof_bytes: int = 0
    bytes_observed: int = 0
    elapsed_us: int = 0
    hop_count: int = 0

    def __post_init__(self) -> None:
        for field_name in ALL_COST_OBJECTIVES:
            val = getattr(self, field_name)
            if type(val) is not int or val < 0:
                raise CapabilityRoutingError(
                    f"cost axis {field_name!r} must be a non-negative integer, got {val!r}"
                )

    def value_for(self, objective: str) -> int:
        if objective not in ALL_COST_OBJECTIVES:
            raise CapabilityRoutingError(f"unknown cost objective: {objective!r}")
        return int(getattr(self, objective))

    def tuple_for(self, objectives: Sequence[str] = DEFAULT_PARETO_OBJECTIVES) -> tuple[int, ...]:
        return tuple(self.value_for(obj) for obj in objectives)

    def add(self, other: CapabilityCostVector, *, preserve_hop_count: bool = True) -> CapabilityCostVector:
        return CapabilityCostVector(
            proof_steps=self.proof_steps + other.proof_steps,
            proof_bytes=self.proof_bytes + other.proof_bytes,
            bytes_observed=self.bytes_observed + other.bytes_observed,
            elapsed_us=self.elapsed_us + other.elapsed_us,
            hop_count=max(self.hop_count, other.hop_count) if preserve_hop_count else (self.hop_count + other.hop_count),
        )

    def dominates(
        self,
        other: CapabilityCostVector,
        *,
        objectives: Sequence[str] = DEFAULT_PARETO_OBJECTIVES,
    ) -> bool:
        """Return True iff `self` <= `other` on every objective and strictly < on at least one."""
        a = self.tuple_for(objectives)
        b = other.tuple_for(objectives)
        return all(x <= y for x, y in zip(a, b, strict=True)) and any(
            x < y for x, y in zip(a, b, strict=True)
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "bytes_observed": self.bytes_observed,
            "elapsed_us": self.elapsed_us,
            "hop_count": self.hop_count,
            "proof_bytes": self.proof_bytes,
            "proof_steps": self.proof_steps,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CapabilityCostVector:
        if not isinstance(data, Mapping) or contains_float(data):
            raise CapabilityRoutingError("cost vector must be a zero-float mapping")
        return cls(
            proof_steps=data.get("proof_steps", 0),
            proof_bytes=data.get("proof_bytes", 0),
            bytes_observed=data.get("bytes_observed", 0),
            elapsed_us=data.get("elapsed_us", 0),
            hop_count=data.get("hop_count", 0),
        )


@dataclass(frozen=True)
class PipelineCandidate:
    """One verified contract-compatible capability pipeline offered to the empirical router."""

    pipeline_id: str
    stage_identities: tuple[str, ...]
    stage_versions: tuple[str, ...]
    invariants: tuple[str, ...]
    executor: Callable[[Mapping[str, Any]], Mapping[str, Any]]
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if type(self.pipeline_id) is not str or not self.pipeline_id.strip():
            raise CapabilityRoutingError("pipeline_id must be a non-empty string")
        if not self.stage_identities or len(self.stage_identities) != len(self.stage_versions):
            raise CapabilityRoutingError("stage_identities and stage_versions must be non-empty and equal length")
        if not callable(self.executor):
            raise CapabilityRoutingError("candidate executor must be callable")


@dataclass(frozen=True)
class PipelineBenchmarkRecord:
    """Zero-float empirical measurement record for one pipeline candidate."""

    pipeline_id: str
    stage_identities: tuple[str, ...]
    stage_versions: tuple[str, ...]
    invariants: tuple[str, ...]
    samples: int
    verified_samples: int
    total_cost: CapabilityCostVector
    per_sample_verdicts: tuple[str, ...]
    pareto_optimal: bool
    dominated_by: tuple[str, ...]
    rejected_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "dominated_by": list(self.dominated_by),
            "invariants": list(self.invariants),
            "pareto_optimal": self.pareto_optimal,
            "per_sample_verdicts": list(self.per_sample_verdicts),
            "pipeline_id": self.pipeline_id,
            "rejected_reason": self.rejected_reason,
            "samples": self.samples,
            "stage_identities": list(self.stage_identities),
            "stage_versions": list(self.stage_versions),
            "total_cost": self.total_cost.to_dict(),
            "verified_samples": self.verified_samples,
        }


@dataclass(frozen=True)
class ParetoSelectionResult:
    """Cryptographically digested empirical Pareto routing verdict across candidate pipelines."""

    schema: str
    intention: str
    strategy: str
    strategy_version: str
    objectives: tuple[str, ...]
    required_invariants: tuple[str, ...]
    selected_pipeline_id: str
    selected_record: PipelineBenchmarkRecord
    pareto_frontier_ids: tuple[str, ...]
    dominated_ids: tuple[str, ...]
    rejected_ids: tuple[str, ...]
    records: tuple[PipelineBenchmarkRecord, ...]
    semantic_agreement: bool
    sample_count: int
    policy_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "dominated_ids": list(self.dominated_ids),
            "intention": self.intention,
            "objectives": list(self.objectives),
            "pareto_frontier_ids": list(self.pareto_frontier_ids),
            "policy_digest": self.policy_digest,
            "records": [rec.to_dict() for rec in self.records],
            "rejected_ids": list(self.rejected_ids),
            "required_invariants": list(self.required_invariants),
            "sample_count": self.sample_count,
            "schema": self.schema,
            "selected_pipeline_id": self.selected_pipeline_id,
            "selected_record": self.selected_record.to_dict(),
            "semantic_agreement": self.semantic_agreement,
            "strategy": self.strategy,
            "strategy_version": self.strategy_version,
        }


def verify_pareto_selection(doc: Mapping[str, Any]) -> bool:
    """Independently verify a `nc.capability-pareto-selection.v1` digest and Pareto invariants."""
    if not isinstance(doc, Mapping) or contains_float(doc):
        return False
    if doc.get("schema") != CAPABILITY_PARETO_SELECTION_SCHEMA:
        return False
    claimed = doc.get("policy_digest")
    if type(claimed) is not str or len(claimed) != 64:
        return False
    body = {k: v for k, v in doc.items() if k != "policy_digest"}
    if canonical_sha256(body) != claimed:
        return False
    if doc.get("semantic_agreement") is not True:
        return False
    sel_id = doc.get("selected_pipeline_id")
    if doc.get("strategy") == ROUTER_STRATEGY_PARETO_EMPIRICAL:
        return sel_id in (doc.get("pareto_frontier_ids") or [])
    return True


@dataclass(frozen=True)
class ParetoPipelinePolicy:
    """Frozen, canonical zero-float compiled routing policy mapping intentions to selected pipelines."""

    actor: str
    segment: str
    strategy: str
    strategy_version: str
    entries: tuple[tuple[str, str, CapabilityCostVector], ...]
    policy_digest: str

    def choose(self, intention: str, *, default_pipeline_id: str | None = None) -> str | None:
        for key, pid, _cost in self.entries:
            if key == intention:
                return pid
        return default_pipeline_id

    def packet(self) -> bytes:
        body = {
            "actor": self.actor,
            "entries": [
                [key, pid, cost.to_dict()]
                for key, pid, cost in sorted(self.entries, key=lambda item: item[0])
            ],
            "policy_digest": self.policy_digest,
            "schema": CAPABILITY_ROUTING_POLICY_SCHEMA,
            "segment": self.segment,
            "strategy": self.strategy,
            "strategy_version": self.strategy_version,
        }
        return canonical_envelope_bytes(body)

    @classmethod
    def build(
        cls,
        *,
        actor: str,
        segment: str,
        strategy: str,
        strategy_version: str,
        selections: Sequence[ParetoSelectionResult],
    ) -> ParetoPipelinePolicy:
        if not actor or not segment:
            raise CapabilityRoutingError("actor and segment must be non-empty strings")
        by_intent: dict[str, tuple[str, CapabilityCostVector]] = {}
        for sel in selections:
            by_intent[sel.intention] = (sel.selected_pipeline_id, sel.selected_record.total_cost)
        sorted_entries = tuple((k, by_intent[k][0], by_intent[k][1]) for k in sorted(by_intent))
        body = {
            "actor": actor,
            "entries": [[k, pid, cost.to_dict()] for k, pid, cost in sorted_entries],
            "schema": CAPABILITY_ROUTING_POLICY_SCHEMA,
            "segment": segment,
            "strategy": strategy,
            "strategy_version": strategy_version,
        }
        digest = canonical_sha256(body)
        return cls(
            actor=actor,
            segment=segment,
            strategy=strategy,
            strategy_version=strategy_version,
            entries=sorted_entries,
            policy_digest=digest,
        )

    @classmethod
    def restore(cls, payload: bytes, *, actor: str, segment: str) -> ParetoPipelinePolicy:
        if type(payload) is not bytes or not (0 < len(payload) <= 1_000_000):
            raise CapabilityRoutingError("invalid policy packet size")
        try:
            doc = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CapabilityRoutingError(f"malformed policy JSON: {exc}") from exc
        if not isinstance(doc, dict) or contains_float(doc):
            raise CapabilityRoutingError("policy packet must be a zero-float JSON object")
        expected_keys = {"schema", "actor", "segment", "strategy", "strategy_version", "entries", "policy_digest"}
        if set(doc.keys()) != expected_keys or doc["schema"] != CAPABILITY_ROUTING_POLICY_SCHEMA:
            raise CapabilityRoutingError("policy packet schema mismatch")
        if doc["actor"] != actor or doc["segment"] != segment:
            raise CapabilityRoutingError("policy clock/actor scope mismatch")
        body = {k: v for k, v in doc.items() if k != "policy_digest"}
        if canonical_sha256(body) != doc["policy_digest"]:
            raise CapabilityRoutingError("policy packet digest mismatch")
        entries: list[tuple[str, str, CapabilityCostVector]] = []
        for row in doc["entries"]:
            if not isinstance(row, list) or len(row) != 3:
                raise CapabilityRoutingError("malformed policy entry")
            key, pid, raw_cost = row
            if type(key) is not str or type(pid) is not str:
                raise CapabilityRoutingError("policy entry keys must be strings")
            entries.append((key, pid, CapabilityCostVector.from_dict(raw_cost)))
        restored = cls(
            actor=actor,
            segment=segment,
            strategy=str(doc["strategy"]),
            strategy_version=str(doc["strategy_version"]),
            entries=tuple(entries),
            policy_digest=str(doc["policy_digest"]),
        )
        if restored.packet() != payload:
            raise CapabilityRoutingError("non-canonical policy packet")
        return restored


def extract_cost_from_output(
    output: Mapping[str, Any],
    *,
    elapsed_us: int,
    hop_count: int,
) -> CapabilityCostVector:
    """Extract an exact zero-float integer `CapabilityCostVector` from any verified capability output."""
    proof_steps = 0
    if type(output.get("proof_steps")) is int and output["proof_steps"] >= 0:
        proof_steps = int(output["proof_steps"])
    elif isinstance(output.get("vl64_receipt"), Mapping):
        vsteps = output["vl64_receipt"].get("steps")
        if type(vsteps) is int and vsteps >= 0:
            proof_steps = int(vsteps)
    elif isinstance(output.get("proof_verdict"), Mapping):
        pcc = output["proof_verdict"].get("proof_clause_count")
        if type(pcc) is int and pcc >= 0:
            proof_steps = int(pcc)

    proof_bytes = 0
    if type(output.get("proof_bytes")) is int and output["proof_bytes"] >= 0:
        proof_bytes = int(output["proof_bytes"])
    elif isinstance(output.get("proof_text"), str) and output["proof_text"]:
        proof_bytes = len(output["proof_text"].encode("utf-8"))
    elif isinstance(output.get("vl64_receipt"), Mapping):
        vr = output["vl64_receipt"]
        if type(vr.get("proof_bytes")) is int and vr["proof_bytes"] >= 0:
            proof_bytes = int(vr["proof_bytes"])
        else:
            # Canonical receipt footprint + step-weighted proxy when proof text is abstracted.
            proof_bytes = len(canonical_envelope_bytes(dict(vr)))
    else:
        proof_bytes = len(canonical_envelope_bytes(dict(output)))

    bytes_observed = 0
    for tel_key in ("observation_telemetry", "telemetry", "remote_observation"):
        tel = output.get(tel_key)
        if isinstance(tel, Mapping) and type(tel.get("bytes_observed")) is int and tel["bytes_observed"] >= 0:
            bytes_observed = int(tel["bytes_observed"])
            break
    if bytes_observed == 0 and type(output.get("bytes_observed")) is int and output["bytes_observed"] >= 0:
        bytes_observed = int(output["bytes_observed"])

    return CapabilityCostVector(
        proof_steps=proof_steps,
        proof_bytes=proof_bytes,
        bytes_observed=bytes_observed,
        elapsed_us=max(0, int(elapsed_us)),
        hop_count=max(1, int(hop_count)),
    )


def extract_semantic_verdict(output: Mapping[str, Any]) -> str:
    """Extract canonical semantic verdict token for cross-pipeline agreement auditing."""
    if isinstance(output.get("verdict"), str) and output["verdict"]:
        return str(output["verdict"])
    if isinstance(output.get("valid"), bool):
        return "VALID" if output["valid"] else "INVALID"
    if isinstance(output.get("status"), str) and output["status"]:
        return str(output["status"]).upper()
    return canonical_sha256(dict(output))


def is_output_verified(output: Mapping[str, Any]) -> bool:
    """Check whether a pipeline output asserts verified passage without floating-point leakage."""
    if not isinstance(output, Mapping) or contains_float(output):
        return False
    if "verified" in output:
        return output["verified"] is True
    if "valid" in output:
        return output["valid"] is True
    status = output.get("status")
    return isinstance(status, str) and status.lower() in {"verified", "pass", "passed", "certified"}


def compute_pareto_frontier(
    records: Sequence[PipelineBenchmarkRecord],
    *,
    objectives: Sequence[str] = DEFAULT_PARETO_OBJECTIVES,
) -> tuple[list[PipelineBenchmarkRecord], dict[str, tuple[str, ...]]]:
    """Partition verified records into non-dominated Pareto frontier and dominance map."""
    dom_map: dict[str, list[str]] = {r.pipeline_id: [] for r in records}
    for rec in records:
        for other in records:
            if other.pipeline_id == rec.pipeline_id:
                continue
            if other.total_cost.dominates(rec.total_cost, objectives=objectives):
                dom_map[rec.pipeline_id].append(other.pipeline_id)
    frontier = [rec for rec in records if not dom_map[rec.pipeline_id]]
    return frontier, {pid: tuple(sorted(doms)) for pid, doms in dom_map.items()}


class EmpiricalPipelineRouter:
    """Paired, order-rotated, zero-float empirical Pareto router for capability pipelines."""

    def __init__(
        self,
        *,
        actor: str = "navigable-compute.capability-router",
        segment: str = "empirical-pareto-v1",
        strategy_version: str = "1.1.0",
    ) -> None:
        if not actor or not segment:
            raise CapabilityRoutingError("actor and segment must be non-empty strings")
        self.actor = actor
        self.segment = segment
        self.strategy_version = strategy_version

    def evaluate_candidates(
        self,
        *,
        intention: str,
        candidates: Sequence[PipelineCandidate],
        benchmark_inputs: Sequence[Mapping[str, Any]],
        required_invariants: Sequence[str] = (),
        strategy: str = ROUTER_STRATEGY_PARETO_EMPIRICAL,
        objectives: Sequence[str] = DEFAULT_PARETO_OBJECTIVES,
        verify_fn: Callable[[Mapping[str, Any], Mapping[str, Any]], bool] | None = None,
        allow_anti_pareto_for_audit: bool = False,
    ) -> ParetoSelectionResult:
        """Benchmark all candidate pipelines in motion and select the winning verified pipeline."""
        if not intention or type(intention) is not str:
            raise CapabilityRoutingError("intention must be a non-empty string")
        if not candidates:
            raise CapabilityRoutingError("at least one candidate pipeline is required")
        if not benchmark_inputs:
            raise CapabilityRoutingError("benchmark_inputs must be non-empty")
        allowed_strats = (
            VALID_ROUTER_STRATEGIES | {ROUTER_STRATEGY_ANTI_PARETO_WORST}
            if allow_anti_pareto_for_audit
            else VALID_ROUTER_STRATEGIES
        )
        if strategy not in allowed_strats:
            raise CapabilityRoutingError(f"unsupported routing strategy: {strategy!r}")
        if not objectives or any(obj not in ALL_COST_OBJECTIVES for obj in objectives):
            raise CapabilityRoutingError(f"invalid cost objectives: {objectives!r}")

        req_invs = tuple(sorted(set(required_invariants)))
        req_inv_set = set(req_invs)

        # Separate invariant-admissible candidates from invariant-deficient ones fail-closed.
        admissible: list[PipelineCandidate] = []
        rejected_records: list[PipelineBenchmarkRecord] = []
        seen_ids: set[str] = set()
        for cand in candidates:
            if cand.pipeline_id in seen_ids:
                raise CapabilityRoutingError(f"duplicate candidate pipeline_id: {cand.pipeline_id!r}")
            seen_ids.add(cand.pipeline_id)
            missing_invs = sorted(req_inv_set - set(cand.invariants))
            if missing_invs:
                rejected_records.append(
                    PipelineBenchmarkRecord(
                        pipeline_id=cand.pipeline_id,
                        stage_identities=cand.stage_identities,
                        stage_versions=cand.stage_versions,
                        invariants=tuple(sorted(set(cand.invariants))),
                        samples=len(benchmark_inputs),
                        verified_samples=0,
                        total_cost=CapabilityCostVector(hop_count=len(cand.stage_identities)),
                        per_sample_verdicts=(),
                        pareto_optimal=False,
                        dominated_by=(),
                        rejected_reason=f"MISSING_INVARIANTS:{','.join(missing_invs)}",
                    )
                )
            else:
                admissible.append(cand)

        if not admissible:
            raise CapabilityRoutingError(
                f"no candidate pipeline satisfied required_invariants={list(req_invs)}"
            )

        # Paired order-rotated empirical execution (NCR-020 warm-cache debiasing).
        accum_cost: dict[str, CapabilityCostVector] = {
            c.pipeline_id: CapabilityCostVector(hop_count=len(c.stage_identities))
            for c in admissible
        }
        verdicts_by_cand: dict[str, list[str]] = {c.pipeline_id: [] for c in admissible}
        verified_counts: dict[str, int] = {c.pipeline_id: 0 for c in admissible}
        failed_reason: dict[str, str] = {}

        for sample_idx, inp in enumerate(benchmark_inputs):
            offset = sample_idx % len(admissible)
            ordered = admissible[offset:] + admissible[:offset]
            sample_verdicts: dict[str, str] = {}
            for cand in ordered:
                if cand.pipeline_id in failed_reason:
                    continue
                t0 = perf_counter_ns()
                try:
                    out = cand.executor(dict(inp))
                except Exception as exc:  # noqa: BLE001
                    failed_reason[cand.pipeline_id] = f"EXECUTION_ERROR:{type(exc).__name__}"
                    continue
                elapsed_us = max(1, (perf_counter_ns() - t0) // 1000)
                if not is_output_verified(out):
                    failed_reason[cand.pipeline_id] = "UNVERIFIED_OR_FLOAT_OUTPUT"
                    continue
                if verify_fn is not None and not verify_fn(inp, out):
                    failed_reason[cand.pipeline_id] = "INDEPENDENT_AUDIT_FAILED"
                    continue
                verdict = extract_semantic_verdict(out)
                sample_verdicts[cand.pipeline_id] = verdict
                verdicts_by_cand[cand.pipeline_id].append(verdict)
                verified_counts[cand.pipeline_id] += 1
                sample_cost = extract_cost_from_output(
                    out,
                    elapsed_us=elapsed_us,
                    hop_count=len(cand.stage_identities),
                )
                accum_cost[cand.pipeline_id] = accum_cost[cand.pipeline_id].add(
                    sample_cost,
                    preserve_hop_count=True,
                )

            # Enforce strict cross-pipeline semantic verdict agreement on every sample!
            distinct_verdicts = set(sample_verdicts.values())
            if len(distinct_verdicts) > 1:
                raise CapabilityRoutingError(
                    f"semantic verdict disagreement on sample #{sample_idx}: {sample_verdicts}"
                )

        # Build verified vs runtime-rejected records.
        verified_raw: list[PipelineBenchmarkRecord] = []
        for cand in admissible:
            pid = cand.pipeline_id
            if pid in failed_reason or verified_counts[pid] != len(benchmark_inputs):
                rejected_records.append(
                    PipelineBenchmarkRecord(
                        pipeline_id=pid,
                        stage_identities=cand.stage_identities,
                        stage_versions=cand.stage_versions,
                        invariants=tuple(sorted(set(cand.invariants))),
                        samples=len(benchmark_inputs),
                        verified_samples=verified_counts[pid],
                        total_cost=accum_cost[pid],
                        per_sample_verdicts=tuple(verdicts_by_cand[pid]),
                        pareto_optimal=False,
                        dominated_by=(),
                        rejected_reason=failed_reason.get(pid, "INCOMPLETE_VERIFICATION"),
                    )
                )
            else:
                verified_raw.append(
                    PipelineBenchmarkRecord(
                        pipeline_id=pid,
                        stage_identities=cand.stage_identities,
                        stage_versions=cand.stage_versions,
                        invariants=tuple(sorted(set(cand.invariants))),
                        samples=len(benchmark_inputs),
                        verified_samples=verified_counts[pid],
                        total_cost=accum_cost[pid],
                        per_sample_verdicts=tuple(verdicts_by_cand[pid]),
                        pareto_optimal=False,
                        dominated_by=(),
                        rejected_reason=None,
                    )
                )

        if not verified_raw:
            raise CapabilityRoutingError(
                f"all candidate pipelines failed verification: "
                f"{[(r.pipeline_id, r.rejected_reason) for r in rejected_records]}"
            )

        # Compute exact Pareto frontier on minimized integer cost objectives.
        frontier_raw, dom_map = compute_pareto_frontier(verified_raw, objectives=objectives)
        frontier_ids_set = {r.pipeline_id for r in frontier_raw}
        finalized_verified: list[PipelineBenchmarkRecord] = [
            PipelineBenchmarkRecord(
                pipeline_id=r.pipeline_id,
                stage_identities=r.stage_identities,
                stage_versions=r.stage_versions,
                invariants=r.invariants,
                samples=r.samples,
                verified_samples=r.verified_samples,
                total_cost=r.total_cost,
                per_sample_verdicts=r.per_sample_verdicts,
                pareto_optimal=(r.pipeline_id in frontier_ids_set),
                dominated_by=dom_map[r.pipeline_id],
                rejected_reason=None,
            )
            for r in sorted(verified_raw, key=lambda rec: rec.pipeline_id)
        ]
        frontier_final = [r for r in finalized_verified if r.pareto_optimal]
        dominated_final = [r for r in finalized_verified if not r.pareto_optimal]

        # Strategy-specific selection (static baseline vs empirical Pareto vs latency-only).
        if strategy == ROUTER_STRATEGY_STATIC_SHORTEST:
            selected = min(
                finalized_verified,
                key=lambda r: (r.total_cost.hop_count, r.pipeline_id),
            )
            eff_strategy_ver = "1.0.0"
        elif strategy == ROUTER_STRATEGY_LATENCY_ONLY:
            selected = min(
                finalized_verified,
                key=lambda r: (r.total_cost.elapsed_us, r.pipeline_id),
            )
            eff_strategy_ver = "1.0.1"
        elif strategy == ROUTER_STRATEGY_ANTI_PARETO_WORST:
            selected = max(
                finalized_verified,
                key=lambda r: (
                    r.total_cost.proof_steps,
                    r.total_cost.proof_bytes,
                    r.total_cost.bytes_observed,
                    r.total_cost.hop_count,
                    r.pipeline_id,
                ),
            )
            eff_strategy_ver = "1.2.0-adversarial"
        else:
            # Pareto-optimal selection: restrict strictly to Pareto frontier, then prefer
            # stronger verified invariants and lower exact integer costs across objectives!
            selected = min(
                frontier_final,
                key=lambda r: (
                    -len(r.invariants),
                    *r.total_cost.tuple_for(objectives),
                    r.pipeline_id,
                ),
            )
            eff_strategy_ver = self.strategy_version

        all_records = tuple(
            sorted([*finalized_verified, *rejected_records], key=lambda rec: rec.pipeline_id)
        )
        body = {
            "dominated_ids": [r.pipeline_id for r in dominated_final],
            "intention": intention,
            "objectives": list(objectives),
            "pareto_frontier_ids": [r.pipeline_id for r in frontier_final],
            "records": [r.to_dict() for r in all_records],
            "rejected_ids": sorted(r.pipeline_id for r in rejected_records),
            "required_invariants": list(req_invs),
            "sample_count": len(benchmark_inputs),
            "schema": CAPABILITY_PARETO_SELECTION_SCHEMA,
            "selected_pipeline_id": selected.pipeline_id,
            "selected_record": selected.to_dict(),
            "semantic_agreement": True,
            "strategy": strategy,
            "strategy_version": eff_strategy_ver,
        }
        policy_digest = canonical_sha256(body)
        return ParetoSelectionResult(
            schema=CAPABILITY_PARETO_SELECTION_SCHEMA,
            intention=intention,
            strategy=strategy,
            strategy_version=eff_strategy_ver,
            objectives=tuple(objectives),
            required_invariants=req_invs,
            selected_pipeline_id=selected.pipeline_id,
            selected_record=selected,
            pareto_frontier_ids=tuple(r.pipeline_id for r in frontier_final),
            dominated_ids=tuple(r.pipeline_id for r in dominated_final),
            rejected_ids=tuple(sorted(r.pipeline_id for r in rejected_records)),
            records=all_records,
            semantic_agreement=True,
            sample_count=len(benchmark_inputs),
            policy_digest=policy_digest,
        )


__all__ = [
    "ALL_COST_OBJECTIVES",
    "CAPABILITY_PARETO_SELECTION_SCHEMA",
    "CAPABILITY_ROUTING_POLICY_SCHEMA",
    "DEFAULT_PARETO_OBJECTIVES",
    "ROUTER_STRATEGY_ANTI_PARETO_WORST",
    "ROUTER_STRATEGY_LATENCY_ONLY",
    "ROUTER_STRATEGY_PARETO_EMPIRICAL",
    "ROUTER_STRATEGY_STATIC_SHORTEST",
    "VALID_ROUTER_STRATEGIES",
    "CapabilityCostVector",
    "CapabilityRoutingError",
    "EmpiricalPipelineRouter",
    "ParetoPipelinePolicy",
    "ParetoSelectionResult",
    "PipelineBenchmarkRecord",
    "PipelineCandidate",
    "compute_pareto_frontier",
    "extract_cost_from_output",
    "extract_semantic_verdict",
    "is_output_verified",
    "verify_pareto_selection",
]
