"""NCR-024 tests: NCR-005..024 package exports, all-lane architect, and vl.navigable-proof.v1."""
from hashlib import sha256
import json
import unittest

import navigable_compute as nc
from navigable_compute import (
    ALL_LANES,
    AffineMap,
    BoundRouter,
    CompiledPolicy,
    Intention,
    Instruction,
    LaneRequest,
    Limits,
    ObservationAt,
    Offer,
    PolynomialInvariants,
    Prices,
    Program,
    RouteTrainer,
    SymbolicSource,
    Truth,
    VL_PROOF_SCHEMA,
    Vocabulary,
    build_vl_proof,
    canonical_json_bytes,
    construct_fibre,
    construct_polynomial_laws,
    contains_float,
    decode_vl_proof,
    describe_recursive_proof,
    emit_vl_proof,
    encode_vl_proof,
    fleet_contribution,
    realize,
    realize_lane,
    verify_vl_proof,
)


class NCR024ExportsAndProofTests(unittest.TestCase):
    def test_all_exports_resolvable_and_ncr005_to_024_present(self):
        for name in nc.__all__:
            self.assertTrue(hasattr(nc, name), f"missing export: {name}")
        for expected in (
            "construct_native_algebra",
            "construct_symbolic_quotient",
            "construct_koopman_ground",
            "construct_image",
            "choose_portfolio",
            "construct_fibre",
            "refine_fibre",
            "plan_attention",
            "compile_policy",
            "ObservationMemory",
            "Vocabulary",
            "induce",
            "prove_cube",
            "Interpreter",
            "RoutePolicy",
            "CompiledPolicy",
            "BoundRouter",
            "FleetReplica",
            "RecursiveProofGraph",
            "ALL_LANES",
            "LaneRequest",
            "realize_lane",
            "VL_PROOF_SCHEMA",
            "emit_vl_proof",
            "verify_vl_proof",
        ):
            self.assertIn(expected, nc.__all__)

    def test_classic_lanes_emit_valid_domain_separated_vl_proof(self):
        cases = [
            (
                Intention(1, (ObservationAt(1024, 0, 1, 1),), Program(1, (Instruction("rotl", 0, 1),))),
                "exact-gf2-affine",
                "PREFIX_GROUNDED",
                1024,
            ),
            (
                Intention(1, (ObservationAt(10**45 + 7, 0, 1, 0),), Program(1, (Instruction("add_const", 0, 1),))),
                "finite-observer-quotient",
                "WITNESS_GROUNDED",
                10**45 + 7,
            ),
            (
                Intention(
                    1,
                    (ObservationAt(10**40 + 1, 0, 255, 0),),
                    Program(1, (Instruction("set", 0, 0),)),
                    observation_scope="task-only",
                ),
                "task-scoped-quotient",
                "WITNESS_GROUNDED",
                10**40 + 1,
            ),
            (
                Intention(1, (ObservationAt(10**60 + 1, 0, 255, 8), ObservationAt(10**60 + 2, 0, 255, 21))),
                "construct-additive-law",
                "WITNESS_GROUNDED",
                10**60 + 2,
            ),
        ]
        for intent, expected_lane, expected_status, coord in cases:
            r = realize(intent)
            self.assertEqual(r.lane, expected_lane)
            env = r.to_vl_proof(coordinate=coord)
            self.assertEqual(env.schema, VL_PROOF_SCHEMA)
            self.assertEqual(env.epistemic_status, expected_status)
            self.assertEqual(env.coordinate, str(coord))
            raw = encode_vl_proof(env)
            self.assertTrue(verify_vl_proof(raw))
            decoded = decode_vl_proof(raw)
            self.assertEqual(decoded, env)
            # Independent stdlib-only domain-separated SHA-256 verification
            doc = json.loads(raw.decode("ascii"))
            self.assertFalse(contains_float(doc))
            nu = doc.pop("envelope_digest")
            canon_body = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
            expected_nu = sha256(b"vl.navigable-proof.v1\x00" + canon_body).hexdigest()
            self.assertEqual(nu, expected_nu)

    def test_symbolic_quotient_and_koopman_lanes(self):
        # NCR-006 symbolic-quotient
        src = SymbolicSource(
            width=4,
            generators=(
                AffineMap(rows=(0b0010, 0b0100, 0b1000, 0b0001), bias=0),
            ),
            observer_rows=(0b1111,),
            origin="ncr024-test",
        )
        r_sym = realize(LaneRequest("symbolic-quotient", {
            "source": src,
            "initial": 0b0101,
            "word": (0,),
            "repetitions": 10**20 + 3,
        }))
        self.assertEqual(r_sym.lane, "symbolic-quotient")
        self.assertTrue(r_sym.independent_checker)
        raw_sym = r_sym.to_vl_proof().to_bytes()
        self.assertTrue(verify_vl_proof(raw_sym))

        # NCR-007 nonlinear-koopman
        inv = PolynomialInvariants(
            width=3,
            tiers=(0, 1, 2),
            symmetry=(0, 1, 2),
            allowed_inputs=((1, 2), (2,), ()),
            degree=2,
            observers=((1,), (3,)),
        )
        fam = construct_polynomial_laws(inv, (0,))
        r_koop = realize_lane(LaneRequest("nonlinear-koopman", {
            "family": fam,
            "initial": 0b101,
            "word": (0,),
            "repetitions": 5,
        }))
        self.assertEqual(r_koop.lane, "nonlinear-koopman")
        self.assertTrue(verify_vl_proof(r_koop.to_vl_proof().to_bytes()))

    def test_realized_image_fibre_and_attention_lanes(self):
        # NCR-008 realized-image
        r_img = realize_lane(LaneRequest("realized-image", {
            "basis": ((1,), (2,), (3,)),
            "width": 2,
        }))
        self.assertEqual(r_img.lane, "realized-image")
        self.assertTrue(verify_vl_proof(r_img.to_vl_proof().to_bytes()))

        # NCR-010 intention-fibre
        r_fib = realize_lane(LaneRequest("intention-fibre", {
            "width": 6,
            "equations": ((1, 2), (4, 8, 16)),
        }))
        self.assertEqual(r_fib.lane, "intention-fibre")
        self.assertTrue(verify_vl_proof(r_fib.to_vl_proof().to_bytes()))

        # NCR-012/013 adaptive-attention
        parent = construct_fibre(4, ())
        r_att = realize_lane(LaneRequest("adaptive-attention", {
            "parent": parent,
            "offers": (Offer("a", (1,), 1), Offer("b", (2,), 1)),
            "target": (1, 2),
            "prices": Prices(10),
            "max_packet": 2,
        }))
        self.assertEqual(r_att.lane, "adaptive-attention")
        self.assertTrue(verify_vl_proof(r_att.to_vl_proof().to_bytes()))

    def test_interpreter_compiled_routing_and_fleet_lanes(self):
        # Build an admitted 4-bit vocabulary + induced skill
        parent = construct_fibre(4, ((3,), (12,)))
        overlay = nc.refine_fibre(parent, ())
        vocab = Vocabulary(parent, (), overlay, context="ncr024-test")
        skill = nc.fleet_skill()

        # NCR-019 intention-interpreter
        q = Truth((3,))
        r_int = realize_lane(LaneRequest("intention-interpreter", {
            "vocabulary": vocab,
            "skill": skill,
            "query": q,
            "limits": Limits(),
            "strategy": "baseline",
        }))
        self.assertEqual(r_int.lane, "intention-interpreter")
        self.assertEqual(r_int.result.status, "ZERO")
        self.assertTrue(verify_vl_proof(r_int.to_vl_proof().to_bytes()))

        # NCR-020/021 compiled-routing
        interp = nc.Interpreter(vocab, skill)
        trainer = RouteTrainer(actor="test-actor", segment="seg-1")
        for _ in range(3):
            trainer.observe(interp, q)
        compiled = CompiledPolicy(trainer.freeze())
        router = compiled.bind(interp)
        r_cmp = realize_lane(LaneRequest("compiled-routing", {
            "router": router,
            "query": q,
            "actor": "test-actor",
            "segment": "seg-1",
        }))
        self.assertEqual(r_cmp.lane, "compiled-routing")
        self.assertEqual(r_cmp.result.status, "ZERO")
        self.assertTrue(verify_vl_proof(r_cmp.to_vl_proof().to_bytes()))

        # NCR-022 coalescent-fleet
        proof = vocab.reduce((3, 12))
        pkt_flat = fleet_contribution(vocab, "worker-a", "task-1", proof)
        r_fl = realize_lane(LaneRequest("coalescent-fleet", {
            "vocabulary": vocab,
            "packets": (pkt_flat,),
        }))
        self.assertEqual(r_fl.lane, "coalescent-fleet")
        self.assertEqual(r_fl.summary["admitted_packets"], 1)
        self.assertTrue(verify_vl_proof(r_fl.to_vl_proof().to_bytes()))

        # NCR-023 recursive-fleet
        pkt_rec = describe_recursive_proof(
            vocab, "worker-b", "task-2", (3, 12), [["base", 0, 0], ["base", 1, 0]]
        )
        r_rec = realize_lane(LaneRequest("recursive-fleet", {
            "vocabulary": vocab,
            "packets": (pkt_rec,),
        }))
        self.assertEqual(r_rec.lane, "recursive-fleet")
        self.assertEqual(r_rec.summary["verified_packets"], 1)
        self.assertTrue(verify_vl_proof(r_rec.to_vl_proof().to_bytes()))

    def test_vl_proof_negative_controls_and_zero_float_guard(self):
        zero_hash = "a" * 64
        # Reject floats on build
        with self.assertRaises(ValueError):
            build_vl_proof(
                lane="symbolic-quotient",
                independent_checker=True,
                source_digest=zero_hash,
                proof_digest=zero_hash,
                summary={"ratio": 0.5},
                payload={},
            )
        # Reject HYPOTHESIS / FITTED epistemic status
        for bad_status in ("HYPOTHESIS", "FITTED", "UNKNOWN"):
            with self.assertRaises(ValueError):
                build_vl_proof(
                    lane="symbolic-quotient",
                    independent_checker=True,
                    source_digest=zero_hash,
                    proof_digest=zero_hash,
                    summary={},
                    payload={},
                    epistemic_status=bad_status,
                )
        # Reject WITNESS_GROUNDED without independent_checker
        with self.assertRaises(ValueError):
            build_vl_proof(
                lane="exact-gf2-affine",
                independent_checker=False,
                source_digest=zero_hash,
                proof_digest=zero_hash,
                summary={},
                payload={},
                epistemic_status="WITNESS_GROUNDED",
            )
        # Reject unknown lane in architect
        with self.assertRaises(ValueError):
            realize_lane(LaneRequest("not-a-real-lane", {}))
        # Reject tampered digest, noncanonical spacing, and JSON floats on decode
        env = build_vl_proof(
            lane="symbolic-quotient",
            independent_checker=True,
            source_digest=zero_hash,
            proof_digest=zero_hash,
            summary={"dim": 3},
            payload={"ok": True},
        )
        raw = env.to_bytes()
        self.assertTrue(verify_vl_proof(raw))
        # Tamper digest
        bad = json.loads(raw.decode("ascii"))
        bad["envelope_digest"] = "0" * 64
        self.assertFalse(verify_vl_proof(canonical_json_bytes(bad)))
        # Noncanonical whitespace
        self.assertFalse(verify_vl_proof(raw + b" "))
        # Float literal in JSON
        float_raw = raw.replace(b'"dim":3', b'"dim":3.0')
        self.assertFalse(verify_vl_proof(float_raw))
        # Ensure ALL_LANES covers all 20 registered lanes
        self.assertEqual(len(ALL_LANES), 20)


if __name__ == "__main__":
    unittest.main()
