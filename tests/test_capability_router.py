"""Tests for Navigable-Compute empirical cost-aware capability pipeline router."""
from __future__ import annotations

import copy
import unittest

from navigable_compute import (
    CAPABILITY_PARETO_SELECTION_SCHEMA,
    ROUTER_STRATEGY_PARETO_EMPIRICAL,
    ROUTER_STRATEGY_STATIC_SHORTEST,
    CapabilityCostVector,
    CapabilityRoutingError,
    EmpiricalPipelineRouter,
    ParetoPipelinePolicy,
    PipelineCandidate,
    verify_pareto_selection,
)


class CapabilityRouterTests(unittest.TestCase):
    def test_pareto_selection_dominates_naive_static_routing_zero_float(self) -> None:
        # Pipeline A (lexicographically first, raw RUP): higher proof steps & larger proof bytes.
        def run_a(inp: dict) -> dict:
            return {
                "verdict": "UNSAT",
                "verified": True,
                "proof_steps": 60 + inp["n"],
                "proof_bytes": 1800 + inp["n"] * 10,
                "bytes_observed": 65536,
            }

        # Pipeline B (trimmed LRAT + adaptive observation): strictly dominates A on proof/bytes!
        def run_b(inp: dict) -> dict:
            return {
                "verdict": "UNSAT",
                "verified": True,
                "proof_steps": 42 + inp["n"],
                "proof_bytes": 950 + inp["n"] * 4,
                "bytes_observed": 2400,
            }

        # Pipeline C (non-dominated trade-off: slightly more steps than B, but fewer observed bytes)
        def run_c(inp: dict) -> dict:
            return {
                "verdict": "UNSAT",
                "verified": True,
                "proof_steps": 48 + inp["n"],
                "proof_bytes": 1100 + inp["n"] * 5,
                "bytes_observed": 1200,
            }

        cands = [
            PipelineCandidate(
                pipeline_id="pipe-a-rup",
                stage_identities=("nc.enc", "ifs.rup", "vl64.ver"),
                stage_versions=("1.0.0", "1.0.0", "1.0.0"),
                invariants=("zero_float", "independent_vl64_verified"),
                executor=run_a,
            ),
            PipelineCandidate(
                pipeline_id="pipe-b-lrat",
                stage_identities=("nc.enc", "ifs.lrat", "vl64.ver"),
                stage_versions=("1.0.0", "1.1.0", "1.0.0"),
                invariants=("zero_float", "independent_vl64_verified", "lrat_hint_indexed_proof"),
                executor=run_b,
            ),
            PipelineCandidate(
                pipeline_id="pipe-c-compact-obs",
                stage_identities=("nc.enc", "ifs.mid", "vl64.ver"),
                stage_versions=("1.0.0", "1.0.5", "1.0.0"),
                invariants=("zero_float", "independent_vl64_verified"),
                executor=run_c,
            ),
        ]
        inputs = [{"n": 1}, {"n": 2}, {"n": 3}]
        router = EmpiricalPipelineRouter(actor="test-actor", segment="seg-1")

        # Static shortest-hop picks pipe-a-rup (lexicographically first at 3 hops).
        static_res = router.evaluate_candidates(
            intention="certify_affine",
            candidates=cands,
            benchmark_inputs=inputs,
            required_invariants=("zero_float", "independent_vl64_verified"),
            strategy=ROUTER_STRATEGY_STATIC_SHORTEST,
            objectives=("proof_steps", "proof_bytes", "bytes_observed", "hop_count"),
        )
        self.assertEqual(static_res.selected_pipeline_id, "pipe-a-rup")
        self.assertTrue(verify_pareto_selection(static_res.to_dict()))

        # Empirical Pareto router eliminates dominated pipe-a-rup and selects pipe-b-lrat!
        pareto_res = router.evaluate_candidates(
            intention="certify_affine",
            candidates=cands,
            benchmark_inputs=inputs,
            required_invariants=("zero_float", "independent_vl64_verified"),
            strategy=ROUTER_STRATEGY_PARETO_EMPIRICAL,
            objectives=("proof_steps", "proof_bytes", "bytes_observed", "hop_count"),
        )
        self.assertEqual(pareto_res.schema, CAPABILITY_PARETO_SELECTION_SCHEMA)
        self.assertEqual(pareto_res.selected_pipeline_id, "pipe-b-lrat")
        self.assertIn("pipe-a-rup", pareto_res.dominated_ids)
        self.assertEqual(set(pareto_res.pareto_frontier_ids), {"pipe-b-lrat", "pipe-c-compact-obs"})
        self.assertLess(
            pareto_res.selected_record.total_cost.proof_steps,
            static_res.selected_record.total_cost.proof_steps,
        )
        self.assertTrue(verify_pareto_selection(pareto_res.to_dict()))

        # Policy packet serialization & strict restore round-trip.
        policy = ParetoPipelinePolicy.build(
            actor="test-actor",
            segment="seg-1",
            strategy=ROUTER_STRATEGY_PARETO_EMPIRICAL,
            strategy_version="1.1.0",
            selections=[pareto_res],
        )
        pkt = policy.packet()
        restored = ParetoPipelinePolicy.restore(pkt, actor="test-actor", segment="seg-1")
        self.assertEqual(restored.policy_digest, policy.policy_digest)
        self.assertEqual(restored.choose("certify_affine"), "pipe-b-lrat")
        self.assertIsNone(restored.choose("unseen_intention"))

        # Scope mismatch or tampered digest refused fail-closed.
        with self.assertRaises(CapabilityRoutingError):
            ParetoPipelinePolicy.restore(pkt, actor="wrong-actor", segment="seg-1")
        tampered_doc = copy.deepcopy(pareto_res.to_dict())
        tampered_doc["selected_pipeline_id"] = "pipe-a-rup"
        self.assertFalse(verify_pareto_selection(tampered_doc))

    def test_fail_closed_on_verdict_disagreement_missing_invariants_and_float_output(self) -> None:
        router = EmpiricalPipelineRouter()
        inputs = [{"x": 1}]

        # 1. Semantic disagreement between two verified pipelines -> hard refusal!
        p_unsat = PipelineCandidate(
            "p-unsat", ("a",), ("1.0.0",), ("zero_float",),
            lambda _x: {"verdict": "UNSAT", "verified": True, "proof_steps": 5},
        )
        p_sat = PipelineCandidate(
            "p-sat", ("b",), ("1.0.0",), ("zero_float",),
            lambda _x: {"verdict": "SAT", "verified": True, "proof_steps": 1},
        )
        with self.assertRaises(CapabilityRoutingError):
            router.evaluate_candidates(
                intention="disagree",
                candidates=[p_unsat, p_sat],
                benchmark_inputs=inputs,
            )

        # 2. Candidate emitting float is rejected; honest zero-float candidate wins.
        p_float = PipelineCandidate(
            "p-float", ("f",), ("1.0.0",), ("zero_float",),
            lambda _x: {"verdict": "UNSAT", "verified": True, "proof_steps": 1, "score": 0.99},
        )
        res = router.evaluate_candidates(
            intention="float-filter",
            candidates=[p_float, p_unsat],
            benchmark_inputs=inputs,
            required_invariants=("zero_float",),
        )
        self.assertEqual(res.selected_pipeline_id, "p-unsat")
        self.assertEqual(res.rejected_ids, ("p-float",))

        # 3. Missing required invariant filters out fast unverified shortcut!
        p_shortcut = PipelineCandidate(
            "p-shortcut", ("s",), ("1.0.0",), ("zero_float",),
            lambda _x: {"verdict": "UNSAT", "verified": True, "proof_steps": 0},
        )
        p_verified = PipelineCandidate(
            "p-verified", ("v",), ("1.0.0",), ("zero_float", "independent_vl64_verified"),
            lambda _x: {"verdict": "UNSAT", "verified": True, "proof_steps": 12},
        )
        res_inv = router.evaluate_candidates(
            intention="inv-gate",
            candidates=[p_shortcut, p_verified],
            benchmark_inputs=inputs,
            required_invariants=("zero_float", "independent_vl64_verified"),
        )
        self.assertEqual(res_inv.selected_pipeline_id, "p-verified")
        self.assertEqual(res_inv.rejected_ids, ("p-shortcut",))

    def test_cost_vector_rejects_floats_and_negatives(self) -> None:
        with self.assertRaises(CapabilityRoutingError):
            CapabilityCostVector(proof_steps=-1)
        with self.assertRaises(CapabilityRoutingError):
            CapabilityCostVector(elapsed_us=1.5)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
