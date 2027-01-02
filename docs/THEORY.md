# Navigable-Compute Theory, Scope, and Mathematical Foundations

This document preserves the conceptual framing, mathematical scope, RH/Stepanov research-premise clarification, linear observability discussion, honest speed bounds, and open frontier migrated from `README.md`.

## Core Premise

Navigable-Compute is an intention-first synthetic byte processor. Its objective is to construct an exact computational Ground from a finite byte program or invariant brief, navigate to a requested future logical coordinate via logarithmic operator composition without replaying every intermediate cycle, and synthesize initial byte states that satisfy an observer's declared masked observation:

$$\operatorname{observe}\bigl(P^N(x)\bigr) = \text{intended\_observation}.$$

## Architectural Pipeline

1. **Description:** Typed finite byte-program (or invariant brief) and desired partial observation.
2. **Ground:** Compile supported byte instructions to exact $\mathrm{GF}(2)$ affine relations or finite quotient transitions. Unsupported semantics fail closed.
3. **Lift:** Compose transitions by binary exponentiation (squaring) to address distant cycle counts $N$.
4. **Reverse construction:** Solve intended output constraints for an initial state using exact finite-field bitset Gaussian elimination without enumerating candidate initial states.
5. **Rendering:** Reconstruct only requested output bytes (with optional full-state evaluation).
6. **Temporal observability:** Combine constraints from multiple time coordinates, measure exact rank, and recover otherwise hidden byte state.
7. **Evidence:** Emit deterministic SHA-256 program-bound digests, algebraic witnesses, and small-cycle oracle conformance checks.

## Observability Chain (Classical Linear Observability)

`observability.py` adds observations at multiple logical time coordinates as independent linear equations on one starting state. It computes the exact constraint rank after each observation, rejects contradictory traces, and synthesizes an initial state satisfying the full trace. Observing one bit of a rotating byte at eight distinct coordinates recovers all eight input bits (rank increases from 1 to 8). Observing a byte forced to zero yields rank 0 regardless of observation count. This construction is classical linear observability rather than an automorphic theta lift; it illustrates that observation quality matters more than count.

## Relationship to the November 20 RH/GRH Claim

**Research premise, not a dependency:** Levent Alpöge reported (with Claude) an RH/GRH argument using a Stepanov-style multiplicity surrogate through iterated theta lifts (roughly $\sqrt{X}$ lifts for an arithmetic sum of length $X$). This repository treats that announcement purely as an architectural analogy: compose representations until a hard direct observation becomes an efficiently addressable constraint. No theorem or code is imported from that release, and no implication from RH to arbitrary computational speedups is claimed. All $\mathrm{GF}(2)$ affine and quotient transformations implemented here are standard finite algebra, not automorphic theta lifts.

Public references noted in the original documentation:
- `https://alpo.ge/remark.pdf` (author's note)
- `https://github.com/CocoSgt/riemann-hypothesis-lean` (public mirror; no code copied)
- Nearby prior art (not copied or imported): `In-Formation-Space` (`spectral-ground-navigation`, `theta_cayley_navigation`, `quadratic_transfer_grounds`, `observation-equivalence`), `Virtual-Ground-Interpreter` (formal Ground/witness vocabulary), `E-CPU` (authenticated distributed observer-host execution), and `VL-64` / `VL-I` (compact and general-purpose interpreter research).

## Scope, Safety, and Honest Speed Bounds

- **Supported exact affine opcodes:** `xor`, `xor_const`, `rotl`, `swap`, `copy`, `and_const`, `set`. The reference interpreter also implements `add_const` (mod 256), which `compile_ground()` refuses because carry propagation breaks $\mathrm{GF}(2)$ linearity.
- **Verification boundary:** `compile_ground()` checks algebraic translation against small-cycle exhaustive/randomized oracle tests; it is not an automatic universal Lean kernel proof (except where explicit NCR-006 Lean packets are exported and compiled by `VL-Math`).
- **Receipt boundary:** SHA-256 digests bind the declared program, coordinates, goal, and output; they are mathematical integrity digests, not external host signatures or physical attestations.
- **Complexity honesty:** Physical hardware still evaluates the Ground. $O(\log N)$ operator squaring applies only to admitted structural families and does not imply $O(\log N)$ total work or universal speedup. Ground compilation and reverse solving scale with state-bit count, and arbitrary nonlinear programs can grow as expensive as direct iteration. Incompatible target constraints fail closed instead of fabricating a state, and ambiguous input bits are counted explicitly.
- **Non-ISA boundary:** Observer requests target bytes and masks; this repository is not a complete ISA, OS, I/O scheduler, network protocol, or hardware replacement.

## Open Research Frontier

1. Extend beyond $\mathrm{GF}(2)$ affine programs to modular addition, carry, branching, and memory access via typed switching Grounds.
2. Make partial observation structurally cheaper than full-map compilation via backward slicing.
3. Expand source-supported formal proof certificates checked independently (e.g., Lean 4 in `VL-Math`).
4. Integrate finite-field metaplectic/Weil transfers as an additional admissible Ground family with rank-growth guardrails.
5. Connect mathematical receipts to authenticated `VGI`/`E-CPU` observer-host transport while preserving host authority boundaries.
6. Synthesize programs directly from intentional constraints alongside SMT and superoptimization baselines.
7. Study whether composition depth and independent observable constraints provide a computational analogue to multiplicity without conflating distinct mathematical constructions.

See also [architecture.md](architecture.md), [reproducibility.md](reproducibility.md), and [RESEARCH_FRONTIER.md](RESEARCH_FRONTIER.md).
