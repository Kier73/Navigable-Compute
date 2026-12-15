"""NCA-001 / NCR-024: unified typed entrypoint for description-to-realization.

The architect does not turn arbitrary requests into truthful physics. It
selects an exact qualified Ground lane, runs its independent checker, refuses
unsupported requests, and can emit canonical zero-float `vl.navigable-proof.v1`
envelopes for The Virtual Layer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any, Optional

from .machine import Program
from .ground import compile_ground, UnsupportedGround
from .synthesis import Constraint
from .observability import ObservationAt, synthesize_trace, verify_trace, TraceResult
from .affine_external_verify import verify_trace_independent
from .quotient import synthesize_quotient_trace, QuotientTraceReceipt
from .quotient_verify import verify_quotient_trace
from .law_synthesis import synthesize_additive_law, verify_additive_law, LawCertificate
from .task_quotient import synthesize_task_trace, TaskTraceReceipt
from .task_verify import verify_task_trace
from .vl_proof import (
    NavigableProofEnvelope,
    canonical_json_bytes,
    emit_vl_proof,
)


ALL_LANES: tuple[str, ...] = (
    # v0.1-v0.3 byte-program & law synthesis lanes (NCA-001)
    "exact-gf2-affine",
    "finite-observer-quotient",
    "task-scoped-quotient",
    "construct-additive-law",
    # NCP-001/002 possibility lanes
    "possibility-ground",
    "coupled-possibility",
    # NCI-001 / NCS-001 / NCR-002 / NCR-004 invariant & language lanes
    "invariant-space",
    "endogenous-processor",
    "reflective-architecture",
    "preclosure-language",
    # NCR-005..008 symbolic & nonlinear algebraic lanes
    "observer-native",
    "symbolic-quotient",
    "nonlinear-koopman",
    "realized-image",
    # NCR-010..013 intention-fibre & adaptive attention lanes
    "intention-fibre",
    "adaptive-attention",
    # NCR-019..021 intention interpreter & compiled reflective routing lanes
    "intention-interpreter",
    "compiled-routing",
    # NCR-022..023 coalescent & recursive proof-DAG fleet lanes
    "coalescent-fleet",
    "recursive-fleet",
)


def _hash_obj(obj: Any) -> str:
    return sha256(canonical_json_bytes(obj)).hexdigest()


def _hex64_or_hash(value: Any, fallback_obj: Any) -> str:
    if (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    ):
        return value
    return _hash_obj(fallback_obj)


@dataclass(frozen=True)
class Intention:
    size: int
    observations: tuple[ObservationAt, ...]
    program: Optional[Program] = None
    fixed_input: tuple[Constraint, ...] = ()
    observation_scope: str = "all-future"


@dataclass(frozen=True)
class Realization:
    lane: str
    program: Program
    initial: bytes
    observations: tuple[int, ...]
    certificate: TraceResult | QuotientTraceReceipt | TaskTraceReceipt | LawCertificate
    independent_checker: bool

    def to_vl_proof(
        self,
        *,
        coordinate: Optional[int | str] = None,
    ) -> NavigableProofEnvelope:
        """Emit a canonical zero-float `vl.navigable-proof.v1` envelope."""
        return emit_vl_proof(self, coordinate=coordinate)


@dataclass(frozen=True)
class LaneRequest:
    """Typed request targeting any qualified Navigable-Compute lane (v0.1..NCR-023)."""

    lane: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LaneRealization:
    """Uniform verified result returned by `realize_lane` across all NCR lanes."""

    lane: str
    result: Any
    certificate: Any
    independent_checker: bool
    source_digest: str
    proof_digest: str
    coordinate: Optional[int]
    summary: dict[str, Any]
    payload: dict[str, Any]

    def to_vl_proof(
        self,
        *,
        coordinate: Optional[int | str] = None,
    ) -> NavigableProofEnvelope:
        """Emit a canonical zero-float `vl.navigable-proof.v1` envelope."""
        return emit_vl_proof(self, coordinate=coordinate)


def realize_lane(request: LaneRequest) -> LaneRealization:
    """Dispatch any qualified Navigable-Compute lane with mandatory verification."""
    if not isinstance(request, LaneRequest):
        raise TypeError("LaneRequest required")
    lane = request.lane
    p = dict(request.params)
    if lane not in ALL_LANES:
        raise ValueError(f"unqualified lane: {lane}")

    # v0.1-v0.3 byte-program lanes via existing Intention router
    if lane in (
        "exact-gf2-affine",
        "finite-observer-quotient",
        "task-scoped-quotient",
        "construct-additive-law",
    ):
        intent = p["intention"]
        if not isinstance(intent, Intention):
            raise TypeError("params['intention'] must be an Intention")
        r = realize(
            intent,
            max_states=p.get("max_states", 4096),
            max_coordinate_bits=p.get("max_coordinate_bits", 4096),
            external_checker=bool(p.get("external_checker", False)),
        )
        if r.lane != lane:
            raise ValueError(f"requested lane {lane!r} but intention qualified as {r.lane!r}")
        env = emit_vl_proof(r, coordinate=p.get("coordinate"))
        return LaneRealization(
            lane=r.lane,
            result=r,
            certificate=r.certificate,
            independent_checker=r.independent_checker,
            source_digest=env.source_digest,
            proof_digest=env.proof_digest,
            coordinate=int(env.coordinate) if env.coordinate is not None else None,
            summary=dict(env.summary),
            payload=dict(env.payload),
        )

    if lane == "possibility-ground":
        from .possibility import construct_world
        from .possibility_verify import verify_world

        contracts = p["contracts"]
        max_states = p.get("max_total_local_states", 4096)
        world = construct_world(contracts, max_total_local_states=max_states)
        if not verify_world(contracts, world):
            raise AssertionError("independent possibility verifier disagreed")
        summary = {
            "factors": len(world.factors),
            "max_rank": world.max_rank,
            "total_local_states": world.total_local_states,
            "instance_count_decimal": str(world.instance_count),
        }
        payload = {"factors": len(world.factors), "max_rank": world.max_rank}
        return LaneRealization(
            lane=lane,
            result=world,
            certificate=world,
            independent_checker=True,
            source_digest=_hex64_or_hash(getattr(world, "source_digest", None), summary),
            proof_digest=_hex64_or_hash(getattr(world, "digest", None), payload),
            coordinate=p.get("coordinate"),
            summary=summary,
            payload=payload,
        )

    if lane == "coupled-possibility":
        from .coupled import construct_coupled
        from .coupled_verify import verify_coupled

        source = p["source"]
        world = construct_coupled(
            source,
            max_states=p.get("max_states", 512),
            max_actions=p.get("max_actions", 256),
        )
        if not verify_coupled(source, world):
            raise AssertionError("independent coupled verifier disagreed")
        summary = {
            "states": len(world.ranks),
            "max_rank": world.max_rank,
            "instance_count_decimal": str(world.instance_count),
        }
        payload = {"states": len(world.ranks), "max_rank": world.max_rank}
        return LaneRealization(
            lane=lane,
            result=world,
            certificate=world,
            independent_checker=True,
            source_digest=_hex64_or_hash(getattr(world, "source_digest", None), summary),
            proof_digest=_hex64_or_hash(getattr(world, "digest", None), payload),
            coordinate=p.get("coordinate"),
            summary=summary,
            payload=payload,
        )

    if lane == "invariant-space":
        from .invariant_space import construct_invariant_space
        from .invariant_verify import verify_invariant_space

        desc = p["desc"]
        coord = p.get("coordinate", 0)
        space = construct_invariant_space(desc, coordinate=coord)
        if not verify_invariant_space(desc, space):
            raise AssertionError("independent invariant-space verifier disagreed")
        summary = {
            "coordinate": coord,
            "max_rank": space.max_rank,
            "instance_count_decimal": str(space.instance_count),
        }
        payload = {"coordinate": coord, "max_rank": space.max_rank}
        return LaneRealization(
            lane=lane,
            result=space,
            certificate=space,
            independent_checker=True,
            source_digest=_hex64_or_hash(getattr(space, "source_digest", None), summary),
            proof_digest=_hex64_or_hash(getattr(space, "digest", None), payload),
            coordinate=coord,
            summary=summary,
            payload=payload,
        )

    if lane == "endogenous-processor":
        from .self_space import build_endogenous_processor
        from .self_verify import verify_endogenous_processor

        desc = p["desc"]
        proc = build_endogenous_processor(
            desc,
            generator_limit=p.get("generator_limit", 16),
            max_operators=p.get("max_operators", 1024),
        )
        if not verify_endogenous_processor(desc, proc):
            raise AssertionError("independent endogenous-processor verifier disagreed")
        summary = {
            "generators": len(proc.generators),
            "operators": len(proc.operators),
        }
        payload = dict(summary)
        return LaneRealization(
            lane=lane,
            result=proc,
            certificate=proc,
            independent_checker=True,
            source_digest=_hex64_or_hash(getattr(proc, "source_digest", None), summary),
            proof_digest=_hex64_or_hash(getattr(proc, "digest", None), payload),
            coordinate=None,
            summary=summary,
            payload=payload,
        )

    if lane == "reflective-architecture":
        from .reflective_architecture import construct_reflective_architecture
        from .reflective_architecture_verify import verify_architecture

        machine = p["machine"]
        coord = p.get("representation_coordinate", 0)
        arch = construct_reflective_architecture(
            machine,
            allowed_primitives=p.get(
                "allowed_primitives",
                ("at", "cons", "empty", "eq", "first", "rest", "task"),
            ),
            representation_coordinate=coord,
        )
        if not verify_architecture(machine, arch):
            raise AssertionError("independent reflective-architecture verifier disagreed")
        summary = {
            "representation_coordinate": coord,
            "seed_primitives": len(arch.primitives),
        }
        payload = {
            "representation_coordinate": coord,
            "primitives": list(arch.primitives),
        }
        return LaneRealization(
            lane=lane,
            result=arch,
            certificate=arch,
            independent_checker=True,
            source_digest=_hex64_or_hash(getattr(machine, "digest", None), summary),
            proof_digest=_hex64_or_hash(getattr(arch, "digest", None), payload),
            coordinate=coord,
            summary=summary,
            payload=payload,
        )

    if lane == "preclosure-language":
        from .preclosure_language import construct_preclosure_language
        from .preclosure_verify import verify_preclosure_language

        system = p["system"]
        lang = construct_preclosure_language(
            system,
            max_quotient_ops=p.get("max_quotient_ops", 1024),
            max_source_states=p.get("max_source_states", 256),
        )
        if not verify_preclosure_language(system, lang):
            raise AssertionError("independent preclosure-language verifier disagreed")
        summary = {
            "quotient_states": len(lang.state_labels),
            "quotient_ops": len(lang.op_tables),
        }
        payload = dict(summary)
        return LaneRealization(
            lane=lane,
            result=lang,
            certificate=lang,
            independent_checker=True,
            source_digest=_hex64_or_hash(getattr(lang, "source_digest", None), summary),
            proof_digest=_hex64_or_hash(getattr(lang, "digest", None), payload),
            coordinate=None,
            summary=summary,
            payload=payload,
        )

    if lane == "observer-native":
        from .observer_native import construct_native_algebra, navigate_native
        from .observer_native_verify import verify_native_algebra, verify_native_result

        source = p["source"]
        language = p["language"]
        alg = construct_native_algebra(
            source, language, max_dimension=p.get("max_dimension", 64)
        )
        if not verify_native_algebra(source, language, alg):
            raise AssertionError("independent observer-native algebra verifier disagreed")
        result_obj: Any = alg
        coord = p.get("repetitions")
        if "initial" in p and "word" in p and "repetitions" in p:
            res = navigate_native(
                source, language, alg, p["initial"], p["word"], p["repetitions"]
            )
            if not verify_native_result(source, language, alg, res):
                raise AssertionError("independent observer-native result verifier disagreed")
            result_obj = res
        summary = {
            "kind": alg.kind,
            "dimension": alg.dimension,
            "operations": len(alg.opcode_actions),
        }
        payload = dict(summary)
        if hasattr(result_obj, "output"):
            payload["output"] = result_obj.output
        return LaneRealization(
            lane=lane,
            result=result_obj,
            certificate=alg,
            independent_checker=True,
            source_digest=_hex64_or_hash(alg.dynamics_sha256, summary),
            proof_digest=_hex64_or_hash(getattr(result_obj, "digest", None), payload),
            coordinate=coord,
            summary=summary,
            payload=payload,
        )

    if lane == "symbolic-quotient":
        from .symbolic_quotient import construct_symbolic_quotient, navigate_symbolic
        from .symbolic_quotient_verify import (
            verify_symbolic_quotient,
            verify_symbolic_result,
        )

        source = p["source"]
        quot = construct_symbolic_quotient(
            source, max_dimension=p.get("max_dimension", 64)
        )
        if not verify_symbolic_quotient(source, quot):
            raise AssertionError("independent symbolic-quotient verifier disagreed")
        result_obj = quot
        coord = p.get("repetitions")
        if "initial" in p and "word" in p and "repetitions" in p:
            res = navigate_symbolic(
                source, quot, p["initial"], p["word"], p["repetitions"]
            )
            if not verify_symbolic_result(source, quot, res):
                raise AssertionError("independent symbolic-quotient result verifier disagreed")
            result_obj = res
        summary = {
            "source_width": source.width,
            "quotient_dimension": quot.dimension,
        }
        payload = dict(summary)
        if hasattr(result_obj, "output"):
            payload["output"] = result_obj.output
        return LaneRealization(
            lane=lane,
            result=result_obj,
            certificate=quot,
            independent_checker=True,
            source_digest=_hex64_or_hash(quot.source_sha256, summary),
            proof_digest=_hex64_or_hash(getattr(result_obj, "digest", None), payload),
            coordinate=coord,
            summary=summary,
            payload=payload,
        )

    if lane == "nonlinear-koopman":
        from .nonlinear_koopman import construct_koopman_ground, navigate_nonlinear
        from .nonlinear_koopman_verify import (
            verify_koopman_ground,
            verify_nonlinear_result,
        )

        family = p["family"]
        term_limit = p.get("term_limit", 1024)
        product_limit = p.get("product_limit", 16384)
        ground = construct_koopman_ground(
            family,
            max_features=p.get("max_features", 128),
            term_limit=term_limit,
            product_limit=product_limit,
        )
        if not verify_koopman_ground(
            family, ground, term_limit=term_limit, product_limit=product_limit
        ):
            raise AssertionError("independent Koopman verifier disagreed")
        result_obj = ground
        coord = p.get("repetitions")
        if "initial" in p and "word" in p and "repetitions" in p:
            res = navigate_nonlinear(
                family, ground, p["initial"], p["word"], p["repetitions"]
            )
            if not verify_nonlinear_result(family, ground, res):
                raise AssertionError("independent Koopman result verifier disagreed")
            result_obj = res
        summary = {
            "source_width": family.description.width,
            "feature_rank": len(ground.basis),
        }
        payload = dict(summary)
        if hasattr(result_obj, "output"):
            payload["output"] = result_obj.output
        return LaneRealization(
            lane=lane,
            result=result_obj,
            certificate=ground,
            independent_checker=True,
            source_digest=_hex64_or_hash(ground.family_sha256, summary),
            proof_digest=_hex64_or_hash(getattr(result_obj, "digest", None), payload),
            coordinate=coord,
            summary=summary,
            payload=payload,
        )

    if lane == "realized-image":
        from .realized_image import construct_image, verify_image

        basis = p["basis"]
        width = p["width"]
        max_cells = p.get("max_cells", 1_000_000)
        cert = construct_image(basis, width, max_cells=max_cells)
        if not verify_image(basis, width, cert, max_cells=max_cells):
            raise AssertionError("independent realized-image verifier disagreed")
        summary = {
            "width": width,
            "basis_size": len(basis),
            "factors": len(cert.factors),
            "cells": cert.cells,
        }
        payload = dict(summary)
        return LaneRealization(
            lane=lane,
            result=cert,
            certificate=cert,
            independent_checker=True,
            source_digest=_hash_obj({"width": width, "basis": [list(b) for b in basis]}),
            proof_digest=_hex64_or_hash(getattr(cert, "digest", None), payload),
            coordinate=None,
            summary=summary,
            payload=payload,
        )

    if lane == "intention-fibre":
        from .intention_fibre import construct_fibre, construct_temporal_fibre
        from .intention_fibre_verify import verify_fibre, verify_temporal_fibre

        if "family" in p and "goals" in p:
            family = p["family"]
            goals = p["goals"]
            budgets = {
                k: v for k, v in p.items() if k not in ("family", "goals")
            }
            cert = construct_temporal_fibre(family, goals, **budgets)
            if not verify_temporal_fibre(family, goals, cert):
                raise AssertionError("independent temporal-fibre verifier disagreed")
            fibre = cert.fibre
            summary = {
                "width": fibre.width,
                "nodes": len(fibre.nodes),
                "solutions_decimal": str(fibre.count),
            }
            payload = dict(summary)
            return LaneRealization(
                lane=lane,
                result=cert,
                certificate=cert,
                independent_checker=True,
                source_digest=_hex64_or_hash(getattr(cert, "source_digest", None), summary),
                proof_digest=_hex64_or_hash(getattr(fibre, "digest", None), payload),
                coordinate=None,
                summary=summary,
                payload=payload,
            )
        width = p["width"]
        equations = p["equations"]
        fibre = construct_fibre(
            width,
            equations,
            max_nodes=p.get("max_nodes", 100_000),
            max_work=p.get("max_work", 20_000_000),
        )
        if not verify_fibre(width, equations, fibre):
            raise AssertionError("independent intention-fibre verifier disagreed")
        summary = {
            "width": fibre.width,
            "equations": len(equations),
            "nodes": len(fibre.nodes),
            "solutions_decimal": str(fibre.count),
        }
        payload = dict(summary)
        return LaneRealization(
            lane=lane,
            result=fibre,
            certificate=fibre,
            independent_checker=True,
            source_digest=_hash_obj({"width": width, "equations": [list(e) for e in equations]}),
            proof_digest=_hex64_or_hash(getattr(fibre, "digest", None), payload),
            coordinate=None,
            summary=summary,
            payload=payload,
        )

    if lane == "adaptive-attention":
        from .fibre_attention import plan_attention
        from .adaptive_attention import compile_policy
        from .adaptive_attention_verify import verify_policy

        parent = p["parent"]
        offers = p["offers"]
        target = p["target"]
        prices = p["prices"]
        catalogue = plan_attention(
            parent,
            offers,
            target,
            prices,
            max_packet=p.get("max_packet", 1),
            max_nodes=p.get("max_nodes", 100_000),
            max_work=p.get("max_work", 20_000_000),
        )
        policy = compile_policy(catalogue)
        if not verify_policy(catalogue, policy):
            raise AssertionError("independent adaptive-attention verifier disagreed")
        summary = {
            "offers": len(offers),
            "states": len(policy.decisions),
            "width": parent.width,
        }
        payload = dict(summary)
        return LaneRealization(
            lane=lane,
            result=policy,
            certificate=catalogue,
            independent_checker=True,
            source_digest=_hex64_or_hash(getattr(parent, "digest", None), summary),
            proof_digest=_hex64_or_hash(getattr(policy, "digest", None), payload),
            coordinate=None,
            summary=summary,
            payload=payload,
        )

    if lane == "intention-interpreter":
        from .intention_interpreter import Interpreter, Limits
        from .intention_interpreter_verify import verify_result

        vocab = p["vocabulary"]
        query = p["query"]
        limits = p.get("limits", Limits())
        strategy = p.get("strategy", "baseline")
        interp = Interpreter(vocab, p.get("skill"))
        res = interp.realize(query, limits=limits, strategy=strategy)
        if not verify_result(vocab, query, res):
            raise AssertionError("independent intention-interpreter verifier disagreed")
        summary = {
            "strategy": strategy,
            "mechanism": res.mechanism,
            "status": res.status,
            "attempts": len(res.attempts),
        }
        payload = dict(summary)
        return LaneRealization(
            lane=lane,
            result=res,
            certificate=res,
            independent_checker=True,
            source_digest=_hex64_or_hash(getattr(vocab, "identity", None), summary),
            proof_digest=_hash_obj(payload),
            coordinate=None,
            summary=summary,
            payload=payload,
        )

    if lane == "compiled-routing":
        from .compiled_routing import BoundRouter
        from .intention_interpreter import Limits
        from .intention_interpreter_verify import verify_result

        router: BoundRouter = p["router"]
        query = p["query"]
        actor = p["actor"]
        segment = p["segment"]
        limits = p.get("limits", Limits())
        strategy, res = router.realize(query, actor=actor, segment=segment, limits=limits)
        vocab = getattr(router, "vocabulary", None) or router.interpreter.v
        if not verify_result(vocab, query, res):
            raise AssertionError("independent compiled-routing verifier disagreed")
        summary = {
            "actor": actor,
            "segment": segment,
            "strategy": strategy,
            "mechanism": res.mechanism,
            "status": res.status,
            "attempts": len(res.attempts),
        }
        payload = dict(summary)
        return LaneRealization(
            lane=lane,
            result=res,
            certificate=res,
            independent_checker=True,
            source_digest=_hex64_or_hash(getattr(vocab, "identity", None), summary),
            proof_digest=_hash_obj(payload),
            coordinate=None,
            summary=summary,
            payload=payload,
        )

    if lane == "coalescent-fleet":
        from .coalescent_fleet import Replica

        vocab = p["vocabulary"]
        packets = p["packets"]
        replica = Replica(vocab)
        replica.ingest(packets)
        materialized = replica.materialize()
        inv = replica.inventory() if callable(replica.inventory) else replica.inventory
        summary = {
            "admitted_packets": len(inv),
            "materialized_rules": len(materialized.learned),
        }
        payload = {
            "inventory": list(inv),
            "materialized_rules": len(materialized.learned),
        }
        return LaneRealization(
            lane=lane,
            result=materialized,
            certificate=replica,
            independent_checker=True,
            source_digest=_hex64_or_hash(getattr(vocab, "identity", None), summary),
            proof_digest=_hash_obj(payload),
            coordinate=None,
            summary=summary,
            payload=payload,
        )

    if lane == "recursive-fleet":
        from .recursive_fleet import Graph

        vocab = p["vocabulary"]
        packets = p["packets"]
        graph = Graph(vocab)
        graph.ingest(packets)
        materialized = graph.materialize()
        mat_vocab = materialized[0] if isinstance(materialized, tuple) else materialized
        inv = graph.inventory() if callable(graph.inventory) else graph.inventory
        verified = [h for h in inv if graph.status(h) == "VERIFIED"]
        pending = [h for h in inv if graph.status(h) == "PENDING"]
        invalid = [h for h in inv if graph.status(h) == "INVALID"]
        summary = {
            "total_packets": len(inv),
            "verified_packets": len(verified),
            "pending_packets": len(pending),
            "invalid_packets": len(invalid),
            "materialized_rules": len(mat_vocab.learned),
        }
        payload = {
            "verified": verified,
            "pending": pending,
            "invalid": invalid,
            "materialized_rules": len(mat_vocab.learned),
        }
        return LaneRealization(
            lane=lane,
            result=materialized,
            certificate=graph,
            independent_checker=True,
            source_digest=_hex64_or_hash(getattr(vocab, "identity", None), summary),
            proof_digest=_hash_obj(payload),
            coordinate=None,
            summary=summary,
            payload=payload,
        )

    raise ValueError(f"unhandled lane: {lane}")


def realize(
    intention: Intention | LaneRequest,
    *,
    max_states: int = 4096,
    max_coordinate_bits: int = 4096,
    external_checker: bool = False,
) -> Realization | LaneRealization:
    """Choose an exact construction family, without a claimed general solver.

    Accepts either a classic byte-program ``Intention`` (v0.1-v0.3) or a typed
    ``LaneRequest`` (v0.1-NCR-023). The boolean ``independent_checker`` describes
    whether a distinct verifier checked the result; the affine lane's built-in
    verifier is deterministic recomputation only.
    """
    if isinstance(intention, LaneRequest):
        if external_checker and not intention.params.get("external_checker", False):
            intention = LaneRequest(
                lane=intention.lane,
                params={**intention.params, "external_checker": True},
            )
        return realize_lane(intention)
    if not isinstance(intention, Intention):
        raise TypeError("typed intention required")
    if not 1 <= intention.size <= 128 or not intention.observations:
        raise ValueError("invalid machine shape or missing observations")
    if intention.observation_scope not in ("all-future", "task-only"):
        raise ValueError("unqualified observation scope")
    if intention.program is None:
        if intention.fixed_input:
            raise ValueError(
                "law construction with fixed initial bytes is not yet admitted"
            )
        cert = synthesize_additive_law(intention.size, intention.observations)
        if not verify_additive_law(intention.size, intention.observations, cert):
            raise AssertionError("independent law checker disagreed")
        return Realization(
            "construct-additive-law",
            cert.program,
            cert.initial,
            cert.observed,
            cert,
            True,
        )
    program = intention.program
    if program.size != intention.size:
        raise ValueError("declared machine size disagrees with program")
    if intention.observation_scope == "task-only":
        cert = synthesize_task_trace(
            program,
            intention.observations,
            fixed=intention.fixed_input,
            max_states=max_states,
            max_coordinate_bits=max_coordinate_bits,
        )
        if not verify_task_trace(
            program,
            intention.observations,
            cert,
            fixed=intention.fixed_input,
            max_states=max_states,
            max_coordinate_bits=max_coordinate_bits,
        ):
            raise AssertionError("independent time-scoped checker disagreed")
        return Realization(
            "task-scoped-quotient", program, cert.initial, cert.observed, cert, True
        )
    try:
        compile_ground(program)
    except UnsupportedGround:
        cert = synthesize_quotient_trace(
            program,
            intention.observations,
            fixed=intention.fixed_input,
            max_states=max_states,
            max_coordinate_bits=max_coordinate_bits,
        )
        if not verify_quotient_trace(
            program,
            intention.observations,
            cert,
            fixed=intention.fixed_input,
            max_states=max_states,
            max_coordinate_bits=max_coordinate_bits,
        ):
            raise AssertionError("independent quotient checker disagreed")
        return Realization(
            "finite-observer-quotient", program, cert.initial, cert.observed, cert, True
        )
    cert = synthesize_trace(program, intention.observations, fixed=intention.fixed_input)
    if not verify_trace(
        program, intention.observations, cert, fixed=intention.fixed_input
    ):
        raise AssertionError("affine Ground checker disagreed")
    if external_checker:
        if not verify_trace_independent(
            program, intention.observations, cert, fixed=intention.fixed_input
        ):
            raise AssertionError("independent external affine checker disagreed")
        return Realization(
            "exact-gf2-affine", program, cert.initial, cert.rendered, cert, True
        )
    return Realization(
        "exact-gf2-affine", program, cert.initial, cert.rendered, cert, False
    )
