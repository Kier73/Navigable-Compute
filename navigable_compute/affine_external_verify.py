"""Independent external verifier for `exact-gf2-affine` traces (MT-4 / Section 8.3).

Deliberately imports ONLY `machine.execute` (never `ground.compile_ground` or
`synthesis.py` internals). Reconstructs the 1-cycle affine transition operator
$T(x) = M x \\oplus c$ empirically from black-box `machine.execute(program, ., 1)`
probes on $0$ and the $8n$ standard basis vectors, verifies affine linearity on a
probe pair, and checks every future observation at cycle $k$ via independent
binary matrix exponentiation over $\\mathbb{F}_2^{8n}$ (plus direct step-by-step
`machine.execute` cross-check whenever $k \\cdot |\\text{ops}| \\le 200\\,000$).
"""

from __future__ import annotations

from typing import Sequence

from .machine import AFFINE, Program, execute
from .observability import ObservationAt, TraceResult
from .synthesis import Constraint


def _bytes_to_int(buf: bytes) -> int:
    return int.from_bytes(buf, "little")


def _int_to_bytes(val: int, size: int) -> bytes:
    return val.to_bytes(size, "little")


def _mat_vec_gf2(cols: list[int], vec: int) -> int:
    """Compute M * vec over GF(2) where `cols[j]` is column j of M."""
    acc = 0
    v = vec
    while v:
        lsb = v & -v
        j = lsb.bit_length() - 1
        acc ^= cols[j]
        v ^= lsb
    return acc


def _compose_affine_gf2(
    cols_a: list[int], off_a: int, cols_b: list[int], off_b: int
) -> tuple[list[int], int]:
    """Compose (M_a, c_a) o (M_b, c_b) = (M_a M_b, M_a c_b ^ c_a) over GF(2)."""
    new_cols = [_mat_vec_gf2(cols_a, col) for col in cols_b]
    new_off = _mat_vec_gf2(cols_a, off_b) ^ off_a
    return new_cols, new_off


def _pow_affine_gf2(cols: list[int], off: int, cycles: int) -> tuple[list[int], int]:
    """Binary exponentiation of (M, c)^cycles in O(log cycles) compositions."""
    width = len(cols)
    res_cols = [1 << j for j in range(width)]
    res_off = 0
    base_cols = list(cols)
    base_off = off
    k = cycles
    while k > 0:
        if k & 1:
            res_cols, res_off = _compose_affine_gf2(base_cols, base_off, res_cols, res_off)
        k >>= 1
        if k:
            base_cols, base_off = _compose_affine_gf2(base_cols, base_off, base_cols, base_off)
    return res_cols, res_off


def _extract_affine_via_machine(program: Program) -> tuple[list[int], int] | None:
    """Reconstruct (M_cols, c) using ONLY `machine.execute` black-box probes."""
    if any(ins.op not in AFFINE for ins in program.instructions):
        return None
    size = program.size
    width = 8 * size
    zero_state = bytes(size)
    offset = _bytes_to_int(execute(program, zero_state, 1))

    cols: list[int] = []
    for bit in range(width):
        basis = _int_to_bytes(1 << bit, size)
        out = _bytes_to_int(execute(program, basis, 1))
        cols.append(out ^ offset)

    # Empirical affine linearity spot-check: T(x ^ y) ^ T(0) == T(x) ^ T(y)
    if width >= 2:
        x_int = ((1 << width) - 1) & 0x55555555555555555555555555555555
        y_int = ((1 << width) - 1) & 0x33333333333333333333333333333333
        tx = _bytes_to_int(execute(program, _int_to_bytes(x_int, size), 1))
        ty = _bytes_to_int(execute(program, _int_to_bytes(y_int, size), 1))
        txy = _bytes_to_int(execute(program, _int_to_bytes(x_int ^ y_int, size), 1))
        if (txy ^ offset) != (tx ^ ty):
            return None

    return cols, offset


def verify_trace_independent(
    program: Program,
    observations: Sequence[ObservationAt],
    result: TraceResult,
    *,
    fixed: Sequence[Constraint] = (),
    direct_replay_budget: int = 200_000,
) -> bool:
    """Independently verify an `exact-gf2-affine` `TraceResult` without `compile_ground`."""
    if not isinstance(result, TraceResult):
        return False
    if result.program_digest != program.digest or len(result.initial) != program.size:
        return False
    if len(result.rendered) != len(observations):
        return False

    # 1. Verify all fixed-input constraints directly on result.initial
    for c in fixed:
        if c.index < 0 or c.index >= program.size:
            return False
        if (result.initial[c.index] & c.mask) != c.value:
            return False

    # 2. Extract 1-cycle affine operator from black-box `machine.execute`
    extracted = _extract_affine_via_machine(program)
    if extracted is None:
        return False
    cols, off = extracted

    init_int = _bytes_to_int(result.initial)
    n_ops = len(program.instructions)

    # 3. Independently verify every observation at its declared cycle count
    for idx, obs in enumerate(observations):
        if obs.cycle < 0 or obs.address < 0 or obs.address >= program.size:
            return False
        pk_cols, pk_off = _pow_affine_gf2(cols, off, obs.cycle)
        state_int = _mat_vec_gf2(pk_cols, init_int) ^ pk_off
        state_bytes = _int_to_bytes(state_int, program.size)

        # Cross-check with direct sequential `machine.execute` when within budget
        if obs.cycle * n_ops <= direct_replay_budget:
            direct_bytes = execute(program, result.initial, obs.cycle, budget=direct_replay_budget)
            if direct_bytes != state_bytes:
                return False

        observed_byte = state_bytes[obs.address]
        if (observed_byte & obs.mask) != obs.value:
            return False
        if result.rendered[idx] != observed_byte:
            return False

    return True
