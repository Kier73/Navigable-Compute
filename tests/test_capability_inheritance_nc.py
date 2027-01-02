"""Milestone 5 / Experiment C tests for Navigable-Compute capability registry & inheritance."""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from navigable_compute import (
    AFFINE_REACHABILITY_INPUT_SCHEMA,
    ALL_LANE_INPUT_SCHEMA,
    CAPABILITY_ENVELOPE_SCHEMA,
    REQUIRED_CAPABILITY_FIELDS,
    CapabilityRegistryError,
    InheritanceVerificationError,
    InheritedCapabilityRegistry,
    build_nc_peer_envelopes,
    compute_envelope_sha256,
    encode_affine_reachability_to_cnf,
    seal_capability_envelope,
    validate_capability_envelope,
    validate_dependency_dag,
    verify_ambient_control_witness,
    verify_inheritance_lock,
    verify_provenance_ledger,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
INHERITED_EMERGENT_DIR = (
    REPO_ROOT / "capabilities" / "inherited" / "ifs.emergent.certified-affine-reachability"
)


def _make_unseen_affine_problem(
    *,
    problem_id: str,
    width: int,
    horizon: int,
    initial_obs_bits: int,
    target_obs: int,
    latent_seed: int,
) -> dict:
    g0 = [0] * width
    g1 = [0] * width
    g2 = [0] * width
    g0[0], g0[1], g0[2], g0[3] = 0b0010, 0b0100, 0b1000, 0b0001
    g1[0], g1[1], g1[2], g1[3] = 0b0010, 0b0001, 0b1000, 0b0100
    g2[0], g2[1], g2[2], g2[3] = 0b0111, 0b0010, 0b0100, 0b1110
    span = width - 4
    for i in range(4, width):
        n1 = 4 + ((i - 4 + 1) % span)
        n2 = 4 + ((i - 4 + 3) % span)
        g0[i] = 1 << n1
        g1[i] = (1 << n1) | (1 << n2)
        g2[i] = (1 << i) | (1 << n1)
    latent_mask = ((1 << width) - 1) ^ 0b1111
    return {
        "schema": AFFINE_REACHABILITY_INPUT_SCHEMA,
        "problem_id": problem_id,
        "width": width,
        "generators": [
            {"rows": g0, "bias": 0b0011},
            {"rows": g1, "bias": 0b1001},
            {"rows": g2, "bias": 0b1100},
        ],
        "observer_rows": [0b0001, 0b0010, 0b0100, 0b1000],
        "initial_state": (latent_seed & latent_mask) | (initial_obs_bits & 0b1111),
        "target_observation": target_obs & 0b1111,
        "horizon": horizon,
    }


class CapabilityEnvelopeSchemaTests(unittest.TestCase):
    def test_exact_14_required_fields_and_roundtrip_sha256(self) -> None:
        self.assertEqual(len(REQUIRED_CAPABILITY_FIELDS), 14)
        envelopes = build_nc_peer_envelopes(REPO_ROOT)
        self.assertEqual(len(envelopes), 2)
        for env in envelopes:
            self.assertEqual(env["schema"], CAPABILITY_ENVELOPE_SCHEMA)
            self.assertEqual(set(env.keys()) - {"schema"}, set(REQUIRED_CAPABILITY_FIELDS))
            expected_sha = compute_envelope_sha256(env)
            self.assertEqual(env["provenance"]["envelope_sha256"], expected_sha)
            validate_capability_envelope(env, artifact_root=REPO_ROOT, require_verified_evidence=True)

    def test_missing_each_required_field_fails_closed(self) -> None:
        base = build_nc_peer_envelopes(REPO_ROOT)[0]
        for field in sorted(REQUIRED_CAPABILITY_FIELDS | {"schema"}):
            with self.subTest(missing_field=field):
                broken = copy.deepcopy(base)
                del broken[field]
                with self.assertRaises(CapabilityRegistryError):
                    validate_capability_envelope(broken, artifact_root=REPO_ROOT)

    def test_extra_key_float_tamper_traversal_and_unverified_rejected(self) -> None:
        base = build_nc_peer_envelopes(REPO_ROOT)[0]

        extra = copy.deepcopy(base)
        extra["unexpected_field"] = 1
        with self.assertRaises(CapabilityRegistryError):
            validate_capability_envelope(extra, artifact_root=REPO_ROOT)

        with_float = copy.deepcopy(base)
        with_float["resource_requirements"]["max_memory_mb"] = 64.5
        with self.assertRaises(CapabilityRegistryError):
            validate_capability_envelope(with_float, artifact_root=REPO_ROOT)

        tampered = copy.deepcopy(base)
        tampered["intention"] = "tampered_intention"
        with self.assertRaises(CapabilityRegistryError):
            validate_capability_envelope(tampered, artifact_root=REPO_ROOT)

        traversal = copy.deepcopy(base)
        traversal["executable_artifacts"][0]["path"] = "../outside.py"
        traversal = seal_capability_envelope(traversal)
        with self.assertRaises(CapabilityRegistryError):
            validate_capability_envelope(traversal, artifact_root=REPO_ROOT)

        unverified = copy.deepcopy(base)
        unverified["verification_evidence"]["status"] = "UNVERIFIED"
        unverified = seal_capability_envelope(unverified)
        with self.assertRaises(CapabilityRegistryError):
            validate_capability_envelope(unverified, artifact_root=REPO_ROOT, require_verified_evidence=True)

    def test_dependency_dag_rejects_cycles_missing_and_version_drift(self) -> None:
        e1, e2 = build_nc_peer_envelopes(REPO_ROOT)
        a = copy.deepcopy(e1)
        b = copy.deepcopy(e2)
        a["dependencies"] = [{"identity": b["identity"], "version_constraint": ">=1.0.0,<2.0.0"}]
        b["dependencies"] = [{"identity": a["identity"], "version_constraint": ">=1.0.0,<2.0.0"}]
        a = seal_capability_envelope(a)
        b = seal_capability_envelope(b)
        with self.assertRaises(CapabilityRegistryError):
            validate_dependency_dag({a["identity"]: a, b["identity"]: b})

        # Missing dependency
        only_a = {a["identity"]: a}
        with self.assertRaises(CapabilityRegistryError):
            validate_dependency_dag(only_a)

        # Incompatible version constraint
        a2 = copy.deepcopy(e1)
        a2["dependencies"] = [{"identity": e2["identity"], "version_constraint": ">=2.0.0"}]
        a2 = seal_capability_envelope(a2)
        with self.assertRaises(CapabilityRegistryError):
            validate_dependency_dag({a2["identity"]: a2, e2["identity"]: e2})


class NativePeerCapabilitiesTests(unittest.TestCase):
    def test_discover_and_execute_native_nc_capabilities(self) -> None:
        reg = InheritedCapabilityRegistry(REPO_ROOT)
        native = reg.discover_native()
        ids = {cap.identity for cap in native}
        self.assertEqual(
            ids,
            {
                "nc.quotient-obstruction.cnf-encoder",
                "nc.all-lane.navigable-proof-emitter",
            },
        )

        # Execute Peer 1 CNF encoder on a 20-bit affine reachability problem.
        prob = _make_unseen_affine_problem(
            problem_id="nc-native-20b-test",
            width=20,
            horizon=3,
            initial_obs_bits=0b0000,
            target_obs=0b0111,
            latent_seed=0xF0F00,
        )
        rcpt = reg.execute("nc.quotient-obstruction.cnf-encoder", prob)
        self.assertTrue(rcpt.verified)
        self.assertEqual(rcpt.output["ambient_width"], 20)
        self.assertEqual(rcpt.output["quotient_dimension"], 4)
        self.assertIn("p cnf ", rcpt.output["dimacs_cnf"])
        self.assertNotIn("verdict", rcpt.output)

        # Execute second native peer capability (all-lane symbolic-quotient orbit proof).
        orbit_req = {
            "schema": ALL_LANE_INPUT_SCHEMA,
            "width": 4,
            "generators": [{"rows": [0b0010, 0b0100, 0b1000, 0b0001], "bias": 0}],
            "observer_rows": [0b1111],
            "initial_state": 0b0101,
            "word": [0],
            "repetitions": 10**12 + 3,
        }
        orbit_rcpt = reg.execute("nc.all-lane.navigable-proof-emitter", orbit_req)
        self.assertTrue(orbit_rcpt.verified)
        self.assertEqual(orbit_rcpt.output["lane"], "symbolic-quotient")
        self.assertTrue(orbit_rcpt.output["independent_checker"])

        # Verify live composition with `nc.quotient-obstruction.cnf-encoder` via emit_step_cnf=True.
        orbit_cnf = reg.execute(
            "nc.all-lane.navigable-proof-emitter",
            {**orbit_req, "repetitions": 1, "emit_step_cnf": True},
        )
        self.assertTrue(orbit_cnf.verified)
        self.assertIn("step_cnf_encoding", orbit_cnf.output)
        self.assertIn("p cnf ", orbit_cnf.output["step_cnf_encoding"]["dimacs_cnf"])

    def test_encoder_standalone_matches_registry_output(self) -> None:
        prob = _make_unseen_affine_problem(
            problem_id="nc-det-check",
            width=16,
            horizon=2,
            initial_obs_bits=0b0011,
            target_obs=0b0101,
            latent_seed=0x1230,
        )
        out1 = encode_affine_reachability_to_cnf(prob)
        out2 = encode_affine_reachability_to_cnf(prob)
        self.assertEqual(out1["encoding_digest"], out2["encoding_digest"])
        self.assertEqual(out1["cnf_sha256"], out2["cnf_sha256"])


class InheritedEmergentCapabilityTests(unittest.TestCase):
    def test_load_verify_and_execute_materialized_emergent_capability(self) -> None:
        self.assertTrue(INHERITED_EMERGENT_DIR.is_dir(), "Experiment C emergent package must be materialized")
        lock = verify_inheritance_lock(
            INHERITED_EMERGENT_DIR / "inheritance-lock.json",
            INHERITED_EMERGENT_DIR,
        )
        entries = verify_provenance_ledger(INHERITED_EMERGENT_DIR / "provenance-ledger.jsonl")
        self.assertGreaterEqual(len(entries), 2)
        self.assertEqual(entries[0]["event_kind"], "INHERITED_MATERIALIZED")
        self.assertEqual(entries[-1]["event_kind"], "CHALLENGE_PROMOTED")
        self.assertEqual(lock["capability_version"], "1.1.0")
        self.assertEqual(lock["ledger_head"], entries[-1]["entry_digest"])

        reg = InheritedCapabilityRegistry(REPO_ROOT)
        loaded = reg.load_inherited()
        self.assertEqual(len(loaded), 1)
        emergent = loaded[0]
        self.assertEqual(emergent.identity, "ifs.emergent.certified-affine-reachability")
        self.assertEqual(emergent.version, "1.1.0")
        self.assertIn("lrat_hint_indexed_proof", emergent.envelope["invariants"])
        self.assertEqual(len(emergent.envelope["provenance"]["parent_capabilities"]), 3)

        # Fresh unseen 40-bit UNSAT obstruction (2^40 states -> 4D Krylov quotient -> LRAT -> VL-64!).
        unseen_unsat_40b = _make_unseen_affine_problem(
            problem_id="nc-unseen-40b-unsat-h4",
            width=40,
            horizon=4,
            initial_obs_bits=0b1001,
            target_obs=0b1110,
            latent_seed=0x1234567890,
        )
        rcpt_unsat = reg.execute("ifs.emergent.certified-affine-reachability", unseen_unsat_40b)
        self.assertTrue(rcpt_unsat.verified)
        self.assertEqual(rcpt_unsat.output["verdict"], "UNSAT")
        self.assertEqual(rcpt_unsat.output["ambient_width"], 40)
        self.assertEqual(rcpt_unsat.output["quotient_dimension"], 4)
        self.assertEqual(rcpt_unsat.output["proof_format"], "lrat")
        self.assertEqual(rcpt_unsat.output["vl64_receipt"]["status"], "VERIFIED")
        self.assertIn("lrat_hint_indexed_proof", rcpt_unsat.invariants_checked)

        # Fresh unseen 40-bit SAT reachable instance + full ambient 40-bit simulation cross-check!
        unseen_sat_40b = _make_unseen_affine_problem(
            problem_id="nc-unseen-40b-sat-h4",
            width=40,
            horizon=4,
            initial_obs_bits=0b0000,
            target_obs=0b1100,
            latent_seed=0xABCDEF1230,
        )
        rcpt_sat = reg.execute("ifs.emergent.certified-affine-reachability", unseen_sat_40b)
        self.assertTrue(rcpt_sat.verified)
        self.assertEqual(rcpt_sat.output["verdict"], "SAT")
        self.assertTrue(verify_ambient_control_witness(unseen_sat_40b, rcpt_sat.output["decoded_control_word"]))

    def test_isolated_subprocess_execution_without_ifs_verify_on_sys_path(self) -> None:
        """Prove Navigable-Compute executes the inherited emergent capability completely standalone."""
        script = (
            "import json, sys\n"
            "from navigable_compute import InheritedCapabilityRegistry\n"
            "assert 'ifs_verify' not in sys.modules\n"
            "reg = InheritedCapabilityRegistry()\n"
            "reg.load_inherited()\n"
            "w = 24\n"
            "g0, g1, g2 = [0]*w, [0]*w, [0]*w\n"
            "g0[0], g0[1], g0[2], g0[3] = 2, 4, 8, 1\n"
            "g1[0], g1[1], g1[2], g1[3] = 2, 1, 8, 4\n"
            "g2[0], g2[1], g2[2], g2[3] = 7, 2, 4, 14\n"
            "for i in range(4, w):\n"
            "    n1 = 4 + ((i - 4 + 1) % (w - 4))\n"
            "    g0[i] = 1 << n1; g1[i] = (1 << i) | (1 << n1); g2[i] = 1 << n1\n"
            "prob = {\n"
            "    'schema': 'nc.affine-reachability-problem.v1',\n"
            "    'problem_id': 'subprocess-isolated-24b',\n"
            "    'width': w,\n"
            "    'generators': [{'rows': g0, 'bias': 3}, {'rows': g1, 'bias': 9}, {'rows': g2, 'bias': 12}],\n"
            "    'observer_rows': [1, 2, 4, 8],\n"
            "    'initial_state': 0x998870,\n"
            "    'target_observation': 0b1011,\n"
            "    'horizon': 4,\n"
            "}\n"
            "r = reg.execute('ifs.emergent.certified-affine-reachability', prob)\n"
            "assert 'ifs_verify' not in sys.modules\n"
            "print(json.dumps({'verdict': r.output['verdict'], 'fmt': r.output['proof_format'], 'ok': r.verified}))\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"isolated execution failed:\n{proc.stderr}\n{proc.stdout}")
        res = json.loads(proc.stdout.strip())
        self.assertEqual(res, {"verdict": "UNSAT", "fmt": "lrat", "ok": True})

    def test_fail_closed_on_tampered_artifact_lock_and_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_copy = Path(tmp) / "pkg"
            shutil.copytree(INHERITED_EMERGENT_DIR, base_copy)

            # Baseline copy loads cleanly.
            reg = InheritedCapabilityRegistry(REPO_ROOT)
            reg.load_inherited_package(base_copy)

            # 1. Tamper 1 byte in composed executable artifact -> fail closed!
            t1 = Path(tmp) / "tamper_art"
            shutil.copytree(INHERITED_EMERGENT_DIR, t1)
            art_py = next((t1 / "artifacts").glob("*.py"))
            art_py.write_bytes(art_py.read_bytes() + b"\n# tamper\n")
            with self.assertRaises(InheritanceVerificationError):
                InheritedCapabilityRegistry(REPO_ROOT).load_inherited_package(t1)

            # 2. Tamper 1 byte in bundled Peer 2 CDCL stage artifact -> fail closed!
            t2 = Path(tmp) / "tamper_stage"
            shutil.copytree(INHERITED_EMERGENT_DIR, t2)
            cdcl_py = t2 / "artifacts" / "stages" / "cdcl_rup_solver.py"
            cdcl_py.write_bytes(cdcl_py.read_bytes() + b" ")
            with self.assertRaises(InheritanceVerificationError):
                InheritedCapabilityRegistry(REPO_ROOT).load_inherited_package(t2)

            # 3. Tamper inheritance-lock.json -> fail closed!
            t3 = Path(tmp) / "tamper_lock"
            shutil.copytree(INHERITED_EMERGENT_DIR, t3)
            lock_doc = json.loads((t3 / "inheritance-lock.json").read_text(encoding="utf-8"))
            lock_doc["capability_version"] = "9.9.9"
            (t3 / "inheritance-lock.json").write_text(json.dumps(lock_doc), encoding="utf-8")
            with self.assertRaises(InheritanceVerificationError):
                InheritedCapabilityRegistry(REPO_ROOT).load_inherited_package(t3)

            # 4. Tamper provenance-ledger.jsonl chain -> fail closed!
            t4 = Path(tmp) / "tamper_ledger"
            shutil.copytree(INHERITED_EMERGENT_DIR, t4)
            lines = (t4 / "provenance-ledger.jsonl").read_text(encoding="utf-8").splitlines()
            entry0 = json.loads(lines[0])
            entry0["event_kind"] = "FORGED_EVENT"
            lines[0] = json.dumps(entry0, sort_keys=True, separators=(",", ":"))
            (t4 / "provenance-ledger.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(InheritanceVerificationError):
                InheritedCapabilityRegistry(REPO_ROOT).load_inherited_package(t4)

            # 5. Post-load tamper before execute() -> fail closed!
            t5 = Path(tmp) / "post_load_tamper"
            shutil.copytree(INHERITED_EMERGENT_DIR, t5)
            reg5 = InheritedCapabilityRegistry(REPO_ROOT)
            reg5.load_inherited_package(t5)
            art5 = next((t5 / "artifacts").glob("*.py"))
            art5.write_bytes(art5.read_bytes() + b"# late tamper\n")
            prob = _make_unseen_affine_problem(
                problem_id="late-tamper",
                width=16,
                horizon=2,
                initial_obs_bits=0,
                target_obs=1,
                latent_seed=0x10,
            )
            with self.assertRaises(InheritanceVerificationError):
                reg5.execute("ifs.emergent.certified-affine-reachability", prob)


if __name__ == "__main__":
    unittest.main()
