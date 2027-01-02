# Navigable-Compute

Navigable-Compute implements an intention-first symbolic byte-processor compiler, finite-field observer-quotient constructor, and zero-float proof-emitting capability suite (`NCR-001` through `NCR-024`).
It maps finite byte programs, binary-affine systems, and declarative invariant briefs to exact $\mathrm{GF}(2)$ affine quotients, CNF obstruction encodings, Lean 4 certificate packets, and `vl.navigable-proof.v1` envelopes using Python standard-library modules.

Part of the Virtual Layer (VL-E) stack. Sits between standalone algebraic specifications (capability root) and `In-Formation-Space-main`, `VL-Math`, and `The Virtual Layer` (downstream proof verification and capability exchange).

## Quick Start

Runtime: Python >= 3.10 (stdlib-only core; optional Lean 4 via `VL-Math` for NCR-006 certificate compilation).

```bash
# Run the full local test suite (observed: 264 passed, 26 subtests passed, 0 failed)
python -m pytest tests -q

# Run the targeted capability, router, symbolic-quotient, and NCR-024 proof suite
# (observed: 26 passed, 15 subtests passed, 0 failed)
python -m pytest tests/test_capability_inheritance_nc.py tests/test_capability_router.py tests/test_symbolic_quotient.py tests/test_ncr024_vl_proof.py -q
```

## Contracts and Invariants

- **Determinism:** All `realize` / `realize_lane` lanes, symbolic quotient reductions, CNF encoders, and `vl.navigable-proof.v1` envelopes emit canonical JSON with domain-separated SHA-256 digests.
- **Numeric policy:** Core quotient arithmetic, capability envelopes, and proof payloads are exact finite-field / integer structures with zero IEEE-754 floats on the wire (`zero_float_wire: true`).
- **Failure mode:** Unsupported opcodes (such as non-affine `add_const`), exceeded dimension or feature budgets, incompatible target constraints, invalid input types, and missing required capability dependencies fail closed with explicit errors or counterexample traps.
- **Data boundary:** Mathematical receipts bind only the declared finite machine and query inputs. They are not authenticated external host signatures, physical hardware attestations, or universal runtime speedups.

## Codebase Map

- `navigable_compute/`: Core stdlib package (`architect.py`, `symbolic_quotient.py`, `peer_capabilities.py`, `capability_registry.py`, `observability.py`, plus `NCR-001..024` / `NCI` / `NCS` / `NCP` / `NCQ` / `NCL` / `NCW` modules).
- `capabilities/`: Sealed envelopes (`nc.all-lane.navigable-proof-emitter`, `nc.quotient-obstruction.cnf-encoder`) and inherited `ifs.emergent.certified-affine-reachability` package.
- `tests/`: Standalone unit and regression test modules (264 tests across 39+ files).
- `integration/`: Cross-repo integration tests requiring sibling `Virtual-Ground-Interpreter-main` (`vgi`) and `E-CPU-main` (`mailcpu`) on `PYTHONPATH`.
- `*_demo.py`: Reproducible single-lane demonstrations (`demo.py`, `symbolic_quotient_demo.py`, `ncr006_lean_certificate_demo.py`, `nonlinear_koopman_demo.py`, `ground_network_demo.py`, etc.).

## Component Status

| Component | Status | Verification |
| --- | --- | --- |
| All-lane `architect.py` & `vl.navigable-proof.v1` (`NCR-024`) | Verified | `python -m pytest tests/test_ncr024_vl_proof.py -q` |
| Symbolic affine quotient & CNF encoder (`NCR-006`) | Verified | `python -m pytest tests/test_symbolic_quotient.py tests/test_capability_inheritance_nc.py -q` |
| Full local `tests/` suite (`NCR-001..024`, `NCI/NCS/NCP/NCQ/NCL`) | Verified | `python -m pytest tests -q` (264 passed, 26 subtests) |
| Peer & inherited capability envelopes (`capabilities/`) | Verified | Workspace dual-validator conformance audit (`EXIT 0`, `0` quarantined) |
| `integration/` cross-repo VGI/E-CPU tests | Optional | Requires sibling `vgi` and `mailcpu` on `PYTHONPATH` |

## Documentation

- [Theory, Scope, and Mathematical Foundations](docs/THEORY.md): architectural pipeline, observability chains, RH/Stepanov non-dependency note, safety boundaries, and honest speed bounds.
- [Milestone History and Verification Status](docs/STATUS.md): complete `v0.1` to `v1.0` and `NCR-001` to `NCR-024` ledger with demo commands.
- [Architecture Note](docs/architecture.md), [Reproducibility Record](docs/reproducibility.md), and [Research Frontier](docs/RESEARCH_FRONTIER.md).
- [NCR-024 Specification](docs/NCR-024.md), [NCR-006 Specification](docs/NCR-006.md), and [Temporal Ground Networks](docs/TEMPORAL_GROUND_NETWORK.md).
