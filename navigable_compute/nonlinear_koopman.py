"""NCR-007: generate nonlinear Boolean processors from invariants, then lift observers.

All computations are exact in the Boolean polynomial ring
F_2[x_0,...,x_{n-1}]/(x_i^2-x_i). Generator laws are *constructed* from a
ranked dependency graph, preserved registers, symmetry and polynomial degree,
rather than provided as transition tables. Koopman pullback closure then gives
an exact linear observer processor without enumerating the 2**n source states.

This is stipulated finite mathematics, never external law admission or a claim
about an unrestricted or approximately learned nonlinear system.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import combinations
import json


SCHEMA = 'navigable-compute.invariant-polynomial-law-family.v0.1'
KOOPMAN_SCHEMA = 'navigable-compute.nonlinear-observer-koopman.v0.1'
RESULT_SCHEMA = 'navigable-compute.nonlinear-observer-result.v0.1'


class PolynomialBudget(ValueError):
    """Exact source/feature complexity exceeded an explicit computation budget."""


def canonical(document: dict) -> bytes:
    return json.dumps(document, ensure_ascii=True, sort_keys=True,
                      separators=(',', ':')).encode('ascii')


def _valid_polynomial(poly: object, width: int) -> bool:
    return (type(poly) is tuple and
            all(type(m) is int and 0 <= m < 1 << width for m in poly) and
            tuple(sorted(set(poly))) == poly)


def eval_poly(poly: tuple[int, ...], state: int) -> int:
    return sum((state & mask) == mask for mask in poly) & 1


def eval_observers(polys: tuple[tuple[int, ...], ...], state: int) -> int:
    return sum(eval_poly(poly, state) << i for i, poly in enumerate(polys))


def _permuted_mask(mask: int, symmetry: tuple[int, ...]) -> int:
    result = 0
    while mask:
        bit = mask & -mask
        result |= 1 << symmetry[bit.bit_length() - 1]
        mask ^= bit
    return result


@dataclass(frozen=True)
class PolynomialInvariants:
    width: int
    tiers: tuple[int, ...]                      # -1 is preserved, 0.. are drained
    symmetry: tuple[int, ...]                  # a single generating permutation
    allowed_inputs: tuple[tuple[int, ...], ...]  # directed causal/topological constraints
    degree: int                               # source nonlinear degree <= 3
    observers: tuple[tuple[int, ...], ...]      # ANF-polynomial output bits

    def __post_init__(self) -> None:
        n = self.width
        if type(n) is not int or n < 2:
            raise ValueError('require >= 2 implicitly represented source bits')
        if (type(self.tiers) is not tuple or len(self.tiers) != n or
            any(type(t) is not int or not -1 <= t <= 32 for t in self.tiers)):
            raise ValueError('invalid causal rank tiers')
        active = {t for t in self.tiers if t >= 0}
        if active and active != set(range(max(active) + 1)):
            raise ValueError('causal rank tiers must be contiguous')
        if (type(self.symmetry) is not tuple or len(self.symmetry) != n or
            any(type(v) is not int for v in self.symmetry) or
            set(self.symmetry) != set(range(n))):
            raise ValueError('symmetry must be a bit permutation')
        if any(self.tiers[i] != self.tiers[self.symmetry[i]] for i in range(n)):
            raise ValueError('symmetry must preserve causal ranks')
        if (type(self.allowed_inputs) is not tuple or len(self.allowed_inputs) != n or
            any(type(row) is not tuple or
                any(type(j) is not int or not 0 <= j < n for j in row) or
                row != tuple(sorted(set(row))) for row in self.allowed_inputs)):
            raise ValueError('invalid canonical causal input graph')
        for i, row in enumerate(self.allowed_inputs):
            if self.tiers[i] < 0 and row:
                raise ValueError('preserved registers cannot accept source writes')
            if any(self.tiers[j] <= self.tiers[i] or self.tiers[j] < 0 for j in row):
                raise ValueError('active rows can depend only on strictly higher active tiers')
            if tuple(sorted(self.symmetry[j] for j in row)) != self.allowed_inputs[self.symmetry[i]]:
                raise ValueError('declared symmetry does not preserve causal input topology')
        if type(self.degree) is not int or self.degree < 1:
            raise ValueError('degree must be a positive polynomial degree')
        if (type(self.observers) is not tuple or len(self.observers) < 1 or
            any(not _valid_polynomial(poly, n) for poly in self.observers)):
            raise ValueError('invalid exact Boolean observer polynomials')

    @property
    def drain_horizon(self) -> int:
        return max(self.tiers, default=-1) + 1

    def encode(self) -> dict:
        return {'width': self.width, 'tiers': list(self.tiers),
                'symmetry': list(self.symmetry),
                'allowed_inputs': [list(row) for row in self.allowed_inputs],
                'degree': self.degree,
                'observers': [[str(x) for x in row] for row in self.observers],
                'claim': 'rank-decreasing-topology-symmetry-conservation-invariants'}


def _templates(description: PolynomialInvariants, *, max_candidates: int = 8192):
    terms = []
    for i, inputs in enumerate(description.allowed_inputs):
        for d in range(1, min(len(inputs), description.degree) + 1):
            for group in combinations(inputs, d):
                mask = sum(1 << index for index in group)
                terms.append((i, mask))
                if len(terms) > max_candidates:
                    raise PolynomialBudget('candidate monomial budget exceeded')
    return tuple(sorted(terms))


def _coefficient_orbits(description: PolynomialInvariants):
    templates = set(_templates(description))
    visited = set()
    orbits = []
    for seed in sorted(templates):
        if seed in visited:
            continue
        orbit = []
        current = seed
        while current not in visited:
            if current not in templates:
                raise ValueError('symmetry does not preserve polynomial templates')
            visited.add(current)
            orbit.append(current)
            current = (description.symmetry[current[0]],
                       _permuted_mask(current[1], description.symmetry))
        if current != seed:
            raise AssertionError('invalid permutation-orbit partition')
        orbits.append(tuple(sorted(orbit)))
        if len(orbits) > 4096:
            raise PolynomialBudget('coefficient symmetry-orbit budget exceeded')
    return tuple(orbits)


@dataclass(frozen=True)
class BooleanOperator:
    rows: tuple[tuple[int, ...], ...]

    def apply(self, state: int) -> int:
        return eval_observers(self.rows, state)

    def encode(self) -> list[list[str]]:
        return [[str(mask) for mask in row] for row in self.rows]


@dataclass(frozen=True)
class PolynomialLawFamily:
    description: PolynomialInvariants
    coefficient_orbits: tuple[tuple[tuple[int, int], ...], ...]
    coordinates: tuple[int, ...]
    operators: tuple[BooleanOperator, ...]
    law_count_decimal: str
    digest: str

    def encode(self) -> dict:
        return {'schema': SCHEMA, 'description': self.description.encode(),
                'coefficient_orbits': [
                    [[i, str(mask)] for i,mask in orbit]
                    for orbit in self.coefficient_orbits],
                'coordinates': [str(k) for k in self.coordinates],
                'operators': [op.encode() for op in self.operators],
                'law_count_decimal': self.law_count_decimal,
                'drain_horizon': self.description.drain_horizon,
                'claim': 'symbolic-nonlinear-equivariant-draining-law-family'}

    def packet(self) -> dict:
        return {**self.encode(), 'sha256': self.digest}

    def project_observer(self, state: int) -> int:
        return eval_observers(self.description.observers, state)


def construct_polynomial_laws(description: PolynomialInvariants,
                              coordinates: tuple[int, ...]) -> PolynomialLawFamily:
    """Construct nonlinear law choices from invariant constraints only.

    Every symmetry orbit of permissible monomial coefficients is an
    independent Boolean choice. Neither source states nor source monoids are
    enumerated. All constructed laws preserve protected bits and drain active
    ranks within the declared horizon, for *every* source state and any word.
    """
    if not isinstance(description, PolynomialInvariants):
        raise TypeError('exact invariant specification required')
    orbits = _coefficient_orbits(description)
    dimension = len(orbits)
    if (type(coordinates) is not tuple or not 1 <= len(coordinates) <= 8 or
        any(type(x) is not int or x < 0 or x.bit_length() > dimension
            for x in coordinates)):
        raise ValueError('generator architecture coordinate outside qualified family')
    operators = []
    for coordinate in coordinates:
        rows = [({1 << i} if description.tiers[i] < 0 else set())
                for i in range(description.width)]
        for j, orbit in enumerate(orbits):
            if (coordinate >> j) & 1:
                for output, monomial in orbit:
                    rows[output].add(monomial)
        operators.append(BooleanOperator(tuple(tuple(sorted(row)) for row in rows)))
    proto = PolynomialLawFamily(description, orbits, coordinates,
                                tuple(operators), str(1 << dimension), '')
    return replace(proto, digest=sha256(canonical(proto.encode())).hexdigest())


def _multiply(left: tuple[int, ...], right: tuple[int, ...],
              term_limit: int, product_limit: int) -> tuple[int, ...]:
    if len(left) * len(right) > product_limit:
        raise PolynomialBudget('polynomial multiplication operation budget exceeded')
    product = set()
    for a in left:
        for b in right:
            value = a | b  # x_i**2 == x_i on Boolean states
            if value in product:
                product.remove(value)
            else:
                product.add(value)
    if len(product) > term_limit:
        raise PolynomialBudget('expanded Boolean polynomial term budget exceeded')
    return tuple(sorted(product))


def pullback(polynomial: tuple[int, ...], operator: BooleanOperator,
             *, term_limit: int = 1024,
             product_limit: int = 16384) -> tuple[int, ...]:
    """Exact ANF of f(T(x)); XOR is symmetric difference of monomial masks."""
    result = set()
    for mask in polynomial:
        term = (0,)  # multiplicative identity
        while mask:
            bit = mask & -mask
            term = _multiply(term, operator.rows[bit.bit_length()-1],
                             term_limit, product_limit)
            mask ^= bit
            if not term:
                break
        result.symmetric_difference_update(term)
        if len(result) > term_limit:
            raise PolynomialBudget('observer feature polynomial too large')
    return tuple(sorted(result))


def _pivot_reduce(poly: tuple[int, ...], pivots: dict[int, tuple[int, tuple[int, ...]]]):
    rest = set(poly)
    code = 0
    for pivot in sorted(pivots, reverse=True):
        if pivot in rest:
            index, row = pivots[pivot]
            rest.symmetric_difference_update(row)
            code ^= 1 << index
    return tuple(sorted(rest)), code


@dataclass(frozen=True)
class NonlinearKoopmanGround:
    family_sha256: str
    basis: tuple[tuple[int, ...], ...]
    operator_rows: tuple[tuple[int, ...], ...]
    observer_decoder: tuple[int, ...]
    digest: str

    @property
    def dimension(self) -> int:
        return len(self.basis)

    def encode(self) -> dict:
        return {'schema': KOOPMAN_SCHEMA, 'family_sha256': self.family_sha256,
                'basis': [[str(mask) for mask in row] for row in self.basis],
                'operator_rows': [[str(v) for v in row] for row in self.operator_rows],
                'observer_decoder': [str(x) for x in self.observer_decoder],
                'claim': 'least-pullback-invariant-observer-feature-linear-ground'}

    def packet(self) -> dict:
        return {**self.encode(), 'sha256': self.digest}

    def project(self, state: int) -> int:
        return eval_observers(self.basis, state)

    def read(self, encoded: int) -> int:
        return sum(((row & encoded).bit_count() & 1) << i
                   for i, row in enumerate(self.observer_decoder))


def construct_koopman_ground(family: PolynomialLawFamily, *,
                             max_features: int | None = None,
                             term_limit: int | None = None,
                             product_limit: int | None = None) -> NonlinearKoopmanGround:
    """Construct the LEAST GF(2)-linear pullback-invariant observer subspace.

    Unlike approximate Koopman truncations, a budget violation refuses
    instead of projecting a missing feature into the available span.
    """
    if not isinstance(family, PolynomialLawFamily):
        raise TypeError('constructed invariant law family required')
    if ((max_features is not None and (type(max_features) is not int or max_features < 0)) or
        (term_limit is not None and (type(term_limit) is not int or term_limit < 1)) or
        (product_limit is not None and (type(product_limit) is not int or product_limit < 1))):
        raise ValueError('invalid exact feature construction budgets')
    eff_term = term_limit if term_limit is not None else 10**9
    eff_prod = product_limit if product_limit is not None else 10**12
    pivots: dict[int, tuple[int, tuple[int, ...]]] = {}
    basis = []
    frontier = []
    def insert(poly: tuple[int, ...]):
        reduced, _ = _pivot_reduce(poly, pivots)
        if reduced:
            if len(reduced) > eff_term:
                raise PolynomialBudget('reduced feature exceeds term limit')
            if max_features is not None and len(basis) >= max_features:
                raise PolynomialBudget('observer requires more exact future features')
            index = len(basis)
            pivots[max(reduced)] = (index, reduced)
            basis.append(reduced)
            frontier.append(reduced)
    for obs in family.description.observers:
        insert(obs)
    # Each basis function is a *function of the full source state*, not a
    # sampled state. Closing all generator pullbacks preserves any word.
    while frontier:
        previous = tuple(frontier)
        frontier.clear()
        for row in previous:
            for operator in family.operators:
                insert(pullback(row, operator, term_limit=eff_term,
                                product_limit=eff_prod))
    output = []
    for operator in family.operators:
        rows = []
        for row in basis:
            reduced, code = _pivot_reduce(
                pullback(row,operator,term_limit=eff_term,
                         product_limit=eff_prod),pivots)
            if reduced:
                raise AssertionError('unclosed producer Koopman subspace')
            rows.append(code)
        output.append(tuple(rows))
    decoder = []
    for obs in family.description.observers:
        reduced, code = _pivot_reduce(obs,pivots)
        if reduced:
            raise AssertionError('observer not present in generated subspace')
        decoder.append(code)
    proto = NonlinearKoopmanGround(family.digest,tuple(basis),
                                  tuple(output),tuple(decoder),'')
    return replace(proto, digest=sha256(canonical(proto.encode())).hexdigest())


def _matrix_after(after: tuple[int, ...], before: tuple[int, ...]) -> tuple[int, ...]:
    result = []
    for row in after:
        value = 0
        while row:
            bit = row & -row
            value ^= before[bit.bit_length()-1]
            row ^= bit
        result.append(value)
    return tuple(result)


def _apply_matrix(rows: tuple[int, ...], state: int) -> int:
    return sum(((row & state).bit_count() & 1) << i for i, row in enumerate(rows))


@dataclass(frozen=True)
class NonlinearResult:
    family_sha256: str
    ground_sha256: str
    initial_decimal: str
    word: tuple[int, ...]
    repetitions_decimal: str
    initial_features_decimal: str
    result_features_decimal: str
    observed_decimal: str
    operator_products: int
    digest: str

    def encode(self) -> dict:
        return {'schema': RESULT_SCHEMA, 'family_sha256': self.family_sha256,
                'ground_sha256': self.ground_sha256,
                'initial_decimal': self.initial_decimal,
                'word': list(self.word), 'repetitions_decimal': self.repetitions_decimal,
                'initial_features_decimal': self.initial_features_decimal,
                'result_features_decimal': self.result_features_decimal,
                'observed_decimal': self.observed_decimal,
                'operator_products': self.operator_products,
                'claim': 'exact-nonlinear-source-observer-navigation;mathematical-only'}

    def packet(self) -> dict:
        return {**self.encode(), 'sha256': self.digest}


def navigate_nonlinear(family: PolynomialLawFamily, ground: NonlinearKoopmanGround,
                       initial: int, word: tuple[int, ...], repetitions: int) -> NonlinearResult:
    if not isinstance(family, PolynomialLawFamily) or not isinstance(ground, NonlinearKoopmanGround):
        raise ValueError('unqualified source or observer ground')
    if ground.family_sha256 != family.digest:
        raise ValueError('changed source law or observer scope')
    if type(initial) is not int or not 0 <= initial < 1 << family.description.width:
        raise ValueError('initial state is not a declared source bit vector')
    if (type(word) is not tuple or len(word) > 65536 or
        any(type(g) is not int or not 0 <= g < len(family.operators) for g in word)):
        raise ValueError('unknown or unbounded generator word')
    if type(repetitions) is not int or repetitions < 0 or repetitions.bit_length() > 4096:
        raise ValueError('invalid logical coordinate')
    dimension = ground.dimension
    identity = tuple(1 << i for i in range(dimension))
    word_operator = identity
    for g in word:
        word_operator = _matrix_after(ground.operator_rows[g],word_operator)
    result = identity
    products = 0
    power = word_operator
    remaining = repetitions
    while remaining:
        if remaining & 1:
            result = _matrix_after(power,result)
            products += 1
        remaining >>= 1
        if remaining:
            power = _matrix_after(power,power)
            products += 1
    start = ground.project(initial)
    end = _apply_matrix(result,start)
    observed = ground.read(end)
    proto = NonlinearResult(family.digest,ground.digest,str(initial),word,
                            str(repetitions),str(start),str(end),str(observed),
                            products,'')
    return replace(proto,digest=sha256(canonical(proto.encode())).hexdigest())


FACTORED_KOOPMAN_SCHEMA = 'navigable-compute.factored-nonlinear-koopman.v0.1'


def _dependency_closures_anf(rows: tuple[tuple[int, ...], ...]) -> list[frozenset[int]]:
    n = len(rows)
    direct: list[set[int]] = []
    for row in rows:
        vs: set[int] = set()
        for mask in row:
            bits = mask
            while bits:
                lsb = bits & -bits
                vs.add(lsb.bit_length() - 1)
                bits ^= lsb
        direct.append(vs)
    closures: list[frozenset[int]] = []
    for v in range(n):
        seen = {v}
        stack = [v]
        while stack:
            cur = stack.pop()
            for dep in direct[cur]:
                if dep not in seen:
                    seen.add(dep)
                    stack.append(dep)
        closures.append(frozenset(seen))
    return closures


def _remap_poly_subset(poly: tuple[int, ...], subset: tuple[int, ...]) -> tuple[int, ...]:
    pos = {v: idx for idx, v in enumerate(subset)}
    acc: set[int] = set()
    for mask in poly:
        bits = mask
        new_m = 0
        while bits:
            lsb = bits & -bits
            new_m |= 1 << pos[lsb.bit_length() - 1]
            bits ^= lsb
        if new_m in acc:
            acc.remove(new_m)
        else:
            acc.add(new_m)
    return tuple(sorted(acc))


@dataclass(frozen=True)
class FactoredKoopmanComponent:
    var_indices: tuple[int, ...]
    basis: tuple[tuple[int, ...], ...]
    operator_rows: tuple[tuple[int, ...], ...]
    observer_decoder: tuple[int, ...]

    @property
    def dimension(self) -> int:
        return len(self.basis)

    def project(self, state: int) -> int:
        local = 0
        for idx, v in enumerate(self.var_indices):
            if (state >> v) & 1:
                local |= 1 << idx
        return eval_observers(self.basis, local)

    def read(self, encoded: int) -> tuple[int, ...]:
        return tuple(((row & encoded).bit_count() & 1) for row in self.observer_decoder)


@dataclass(frozen=True)
class FactoredNonlinearKoopmanGround:
    """Exact multi-factor Koopman pullback decomposition across T-invariant closures."""

    width: int
    components: tuple[FactoredKoopmanComponent, ...]
    combinator_anf: tuple[int, ...]
    digest: str

    @property
    def factor_dimensions(self) -> tuple[int, ...]:
        return tuple(c.dimension for c in self.components)

    def navigate(self, initial: int, repetitions: int) -> int:
        if type(initial) is not int or not 0 <= initial < (1 << self.width):
            raise ValueError('initial state outside source bit width')
        if type(repetitions) is not int or repetitions < 0:
            raise ValueError('repetitions must be non-negative int')
        packed = 0
        cursor = 0
        for comp in self.components:
            dim = comp.dimension
            identity = tuple(1 << i for i in range(dim))
            res = identity
            power = comp.operator_rows[0]
            rem = repetitions
            while rem:
                if rem & 1:
                    res = _matrix_after(power, res)
                rem >>= 1
                if rem:
                    power = _matrix_after(power, power)
            end_feat = _apply_matrix(res, comp.project(initial))
            for bit in comp.read(end_feat):
                if bit:
                    packed |= 1 << cursor
                cursor += 1
        return eval_poly(self.combinator_anf, packed)


def construct_factored_koopman_ground(
    operator: BooleanOperator,
    observer: tuple[int, ...],
    *,
    max_factor_features: int | None = None,
    term_limit: int | None = None,
    product_limit: int | None = None,
) -> FactoredNonlinearKoopmanGround:
    """Factor a nonlinear Boolean operator + observer across invariant dependency closures
    (with optional `max_factor_features` budget; unbounded when `None`)."""
    if not isinstance(operator, BooleanOperator):
        raise TypeError('BooleanOperator required')
    width = len(operator.rows)
    if not _valid_polynomial(observer, width):
        raise ValueError('invalid observer ANF polynomial')
    if max_factor_features is not None and (type(max_factor_features) is not int or max_factor_features < 1):
        raise ValueError('max_factor_features must be a positive integer or None')
    eff_term = term_limit if term_limit is not None else 10**9
    eff_prod = product_limit if product_limit is not None else 10**12

    def _close_sub(sub_op: BooleanOperator, sub_obs: tuple[tuple[int, ...], ...]) -> tuple[
        tuple[tuple[int, ...], ...], tuple[int, ...], tuple[int, ...]
    ]:
        pivots: dict[int, tuple[int, tuple[int, ...]]] = {}
        basis: list[tuple[int, ...]] = []
        frontier: list[tuple[int, ...]] = []

        def _ins(p: tuple[int, ...]) -> None:
            red, _ = _pivot_reduce(p, pivots)
            if red:
                if len(red) > eff_term:
                    raise PolynomialBudget('reduced feature exceeds term limit')
                if max_factor_features is not None and len(basis) >= max_factor_features:
                    raise PolynomialBudget('factor Koopman closure exceeds max_factor_features')
                idx = len(basis)
                pivots[max(red)] = (idx, red)
                basis.append(red)
                frontier.append(red)

        for ob in sub_obs:
            _ins(ob)
        while frontier:
            prev = tuple(frontier)
            frontier.clear()
            for row in prev:
                _ins(pullback(row, sub_op, term_limit=eff_term, product_limit=eff_prod))
        if not basis:
            basis.append(())
        op_rows = []
        for row in basis:
            red, code = _pivot_reduce(
                pullback(row, sub_op, term_limit=eff_term, product_limit=eff_prod), pivots
            )
            if red:
                raise AssertionError('unclosed factor Koopman subspace')
            op_rows.append(code)
        dec = []
        for ob in sub_obs:
            red, code = _pivot_reduce(ob, pivots)
            if red:
                raise AssertionError('observer not in factor span')
            dec.append(code)
        return tuple(basis), tuple(op_rows), tuple(dec)

    closures = _dependency_closures_anf(operator.rows)
    obs_vars: set[int] = set()
    for m in observer:
        b = m
        while b:
            lsb = b & -b
            obs_vars.add(lsb.bit_length() - 1)
            b ^= lsb
    groups: dict[frozenset[int], list[int]] = {}
    for v in sorted(obs_vars):
        groups.setdefault(closures[v], []).append(v)
    ordered = sorted(groups.keys(), key=lambda s: (len(s), sorted(s)))
    if not ordered:
        comp = FactoredKoopmanComponent(tuple(range(width)), ((),), ((0,),), (0,))
        comb = (0,) if 0 in observer else ()
        dg = sha256(canonical({'schema': FACTORED_KOOPMAN_SCHEMA, 'width': width, 'comb': list(comb)})).hexdigest()
        return FactoredNonlinearKoopmanGround(width, (comp,), comb, dg)

    var_to_grp = {v: gi for gi, cs in enumerate(ordered) for v in groups[cs]}
    grp_obs: list[list[tuple[int, ...]]] = [[] for _ in ordered]
    grp_idx: list[dict[tuple[int, ...], int]] = [{} for _ in ordered]
    mon_refs: list[list[tuple[int, int]]] = []
    has_const = False
    for m in observer:
        if m == 0:
            has_const = True
            continue
        per_g: dict[int, int] = {}
        b = m
        while b:
            lsb = b & -b
            v = lsb.bit_length() - 1
            gi = var_to_grp[v]
            per_g[gi] = per_g.get(gi, 0) | lsb
            b ^= lsb
        refs: list[tuple[int, int]] = []
        for gi in sorted(per_g):
            sub_s = tuple(sorted(ordered[gi]))
            lp = _remap_poly_subset((per_g[gi],), sub_s)
            if lp not in grp_idx[gi]:
                grp_idx[gi][lp] = len(grp_obs[gi])
                grp_obs[gi].append(lp)
            refs.append((gi, grp_idx[gi][lp]))
        mon_refs.append(refs)

    comps: list[FactoredKoopmanComponent] = []
    ref_bit: dict[tuple[int, int], int] = {}
    cursor = 0
    for gi, cs in enumerate(ordered):
        sub_s = tuple(sorted(cs))
        sub_rows = tuple(_remap_poly_subset(operator.rows[v], sub_s) for v in sub_s)
        sub_op = BooleanOperator(sub_rows)
        basis, op_rows, dec = _close_sub(sub_op, tuple(grp_obs[gi]))
        comps.append(FactoredKoopmanComponent(sub_s, basis, (op_rows,), dec))
        for li in range(len(grp_obs[gi])):
            ref_bit[(gi, li)] = cursor
            cursor += 1
    comb_set: set[int] = {0} if has_const else set()
    for refs in mon_refs:
        cm = 0
        for ref in refs:
            cm |= 1 << ref_bit[ref]
        if cm in comb_set:
            comb_set.remove(cm)
        else:
            comb_set.add(cm)
    comb_tup = tuple(sorted(comb_set))
    payload = {
        'schema': FACTORED_KOOPMAN_SCHEMA,
        'width': width,
        'factor_dims': [c.dimension for c in comps],
        'combinator_anf': [str(m) for m in comb_tup],
    }
    return FactoredNonlinearKoopmanGround(
        width=width,
        components=tuple(comps),
        combinator_anf=comb_tup,
        digest=sha256(canonical(payload)).hexdigest(),
    )

