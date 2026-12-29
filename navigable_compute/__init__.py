"""Navigable-Compute: exact executable byte-state Grounds and intention synthesis."""
from .machine import Instruction, Program, execute, BudgetExceeded
from .ground import Ground, PowerResult, UnsupportedGround, compile_ground
from .synthesis import Constraint, SynthesisResult, Unrealizable, synthesize, verify
from .observability import ObservationAt, TraceResult, synthesize_trace, verify_trace, observability_profile

__all__ = ['Instruction','Program','execute','BudgetExceeded','Ground','PowerResult',
           'UnsupportedGround','compile_ground','Constraint','SynthesisResult',
           'Unrealizable','synthesize','verify','ObservationAt','TraceResult','synthesize_trace','verify_trace','observability_profile']

# Extended research lanes: observer-specific nonlinear quotients and
# constructive law inference. Explicitly bounded; no generic acceleration claim.
from .quotient import (QuotientBudgetExceeded, ComponentCertificate,
                       QuotientTraceReceipt, byte_components, build_component_quotient,
                       synthesize_quotient_trace, power_successor)
from .quotient_verify import verify_quotient_trace
from .law_synthesis import LawCertificate, synthesize_additive_law, verify_additive_law
from .architect import Intention, Realization, realize
__all__ += ['QuotientBudgetExceeded','ComponentCertificate','QuotientTraceReceipt',
            'byte_components','build_component_quotient','synthesize_quotient_trace',
            'power_successor','verify_quotient_trace','LawCertificate',
            'synthesize_additive_law','verify_additive_law','Intention','Realization','realize']

from .wire import encode_quotient,decode_quotient,encode_law,decode_law
__all__ += ['encode_quotient','decode_quotient','encode_law','decode_law']

from .task_quotient import TaskComponentCertificate,TaskTraceReceipt,synthesize_task_trace
from .task_verify import verify_task_trace
from .wire import encode_task,decode_task
__all__ += ['TaskComponentCertificate','TaskTraceReceipt','synthesize_task_trace',
            'verify_task_trace','encode_task','decode_task']


# Constructive possibility-space research (NCP/NCB-001).
from .possibility import (PossibilityAction,FactorContract,ConstructedFactor,
    ConstructedGround,ObstructionCertificate,NotRealizable,construct_world,
    navigate_instance,certify_nonrealizable)
from .possibility_verify import verify_world,verify_obstruction
from .brief import EffectCase,ActionSketch,GroundBrief,compile_brief,construct_from_briefs
from .brief_verify import verify_brief_world
__all__ += ['PossibilityAction','FactorContract','ConstructedFactor','ConstructedGround',
            'ObstructionCertificate','NotRealizable','construct_world',
            'navigate_instance','certify_nonrealizable','verify_world',
            'verify_obstruction','EffectCase','ActionSketch','GroundBrief',
            'compile_brief','construct_from_briefs','verify_brief_world']

# NCI-001: derive an entire admissible transformation family from invariants.
from .invariant_space import (InvariantDescription, InvariantTransformationSpace,
    InvariantObstruction, InvariantProduct, NoInvariantRealization,
    construct_invariant_space, navigate_invariant_instance,
    certify_invariant_obstruction, construct_invariant_product)
from .invariant_verify import (verify_invariant_space, verify_invariant_obstruction,
                               verify_invariant_product)
from .invariant_wire import (encode_invariant, decode_invariant,
                             encode_invariant_obstruction, decode_invariant_obstruction)
__all__ += ['InvariantDescription','InvariantTransformationSpace',
            'InvariantObstruction','InvariantProduct','NoInvariantRealization',
            'construct_invariant_space','navigate_invariant_instance',
            'certify_invariant_obstruction','construct_invariant_product',
            'verify_invariant_space','verify_invariant_obstruction','verify_invariant_product',
            'encode_invariant','decode_invariant',
            'encode_invariant_obstruction','decode_invariant_obstruction']

# NCS-001: task-generated finite operator vocabulary and executable algebra.
from .self_space import EndogenousProcessor, AlgebraBudgetExceeded, build_endogenous_processor
from .self_verify import verify_endogenous_processor
from .self_wire import encode_processor, decode_processor
__all__ += ['EndogenousProcessor','AlgebraBudgetExceeded','build_endogenous_processor',
            'verify_endogenous_processor','encode_processor','decode_processor']

# NCR-001: bounded same-language reflection with independent operational audit.
from .reflective_ground import reflect, compile_reflector, compile_task_program, host_run
from .reflective_verify import reference_run, verify_reflection
from .reflective_wire import encode_reflection, decode_reflection
__all__ += ['reflect','compile_reflector','compile_task_program','host_run',
            'reference_run','verify_reflection','encode_reflection','decode_reflection']

# NCR-002: construct and independently verify a reflective evaluator from a
# finite semantic contract, with Ground-scoped architecture coordinates.
from .reflective_architecture import (ReflectiveArchitecture,
    construct_reflective_architecture,architecture_run,encode_source)
from .reflective_architecture_verify import (verify_architecture,
    verify_architecture_execution)
from .reflective_architecture_wire import (encode_architecture,decode_architecture,
    encode_execution,decode_execution)
__all__ += ['ReflectiveArchitecture','construct_reflective_architecture',
            'architecture_run','encode_source','verify_architecture',
            'verify_architecture_execution','encode_architecture',
            'decode_architecture','encode_execution','decode_execution']


# NCR-003: construct an exact observer-generated instruction language by
# two-sided contextual equivalence of a task-generated semantic monoid.
from .semantic_language import (ObservationContract, SemanticLanguage,
                                derive_semantic_language)
from .semantic_language_verify import verify_semantic_language
from .semantic_language_wire import (encode_semantic_language,
                                     decode_semantic_language)
__all__ += ['ObservationContract','SemanticLanguage','derive_semantic_language',
            'verify_semantic_language','encode_semantic_language',
            'decode_semantic_language']

from .language_morphism import (LanguageProjection, NonRefinementWitness,
                                assess_language_projection)
from .language_morphism_verify import verify_language_relation
__all__ += ['LanguageProjection','NonRefinementWitness',
            'assess_language_projection','verify_language_relation']

# NCR-004: derive the exact observer language before source monoid closure;
# preserve semantics through monotone observation revisions.
from .preclosure_language import (GeneratorObservation, PreclosureLanguage,
    LanguageRevision, QuotientExplosion, generators_from_invariants,
    construct_preclosure_language, derive_language_revision)
from .preclosure_verify import verify_preclosure_language, verify_language_revision
from .preclosure_wire import (encode_preclosure, decode_preclosure,
    encode_revision, decode_revision)
__all__ += ['GeneratorObservation','PreclosureLanguage','LanguageRevision',
            'QuotientExplosion','generators_from_invariants',
            'construct_preclosure_language','derive_language_revision',
            'verify_preclosure_language','verify_language_revision',
            'encode_preclosure','decode_preclosure','encode_revision',
            'decode_revision']

# NCP-002: coupled possibility Grounds with shared resource constraints.
from .coupled import (CoupledNotRealizable, SharedResource, CoupledBrief,
    CoupledGround, construct_coupled, navigate_coupled, CoupledObstruction,
    certify_coupled_obstruction)
from .coupled_verify import verify_coupled, verify_coupled_obstruction
__all__ += ['CoupledNotRealizable','SharedResource','CoupledBrief','CoupledGround',
            'construct_coupled','navigate_coupled','CoupledObstruction',
            'certify_coupled_obstruction','verify_coupled','verify_coupled_obstruction']

# CGR-002: observed-epoch source admission.
from .observed_ground import (TransitionObservation, ObservedEpoch, IncompleteSource,
    SourceAdmission, admit_observed_epoch, navigate_observed)
__all__ += ['TransitionObservation','ObservedEpoch','IncompleteSource',
            'SourceAdmission','admit_observed_epoch','navigate_observed']

# Temporal Ground network.
from .ground_network import (Exhausted, Work, View, Edge, Route, Network,
    discover as discover_ground_network, select as select_ground_route,
    compose as compose_ground_routes)
from .ground_network_verify import (verify_edge, replay as replay_ground_network,
    lift_time, verify_selection, verify_realization, verify_composite)
__all__ += ['Exhausted','Work','View','Edge','Route','Network',
            'discover_ground_network','select_ground_route','compose_ground_routes',
            'verify_edge','replay_ground_network','lift_time','verify_selection',
            'verify_realization','verify_composite']

# NCR-005: observer-native coordinate algebra (character/Walsh & one-hot).
from .observer_native import (NativeAlgebra, NativeResult, construct_native_algebra,
    navigate_native)
from .observer_native_verify import verify_native_algebra, verify_native_result
from .observer_native_wire import encode_native, decode_native
__all__ += ['NativeAlgebra','NativeResult','construct_native_algebra',
            'navigate_native','verify_native_algebra','verify_native_result',
            'encode_native','decode_native']

# NCR-006: symbolic dual row-space GF(2) observer quotient.
from .symbolic_quotient import (AffineMap, SymbolicSource, SymbolicQuotient,
    SymbolicResult, construct_symbolic_quotient, navigate_symbolic,
    compose as compose_symbolic, word_operator)
from .symbolic_quotient_verify import verify_symbolic_quotient, verify_symbolic_result
from .symbolic_quotient_wire import encode_symbolic, decode_symbolic
__all__ += ['AffineMap','SymbolicSource','SymbolicQuotient','SymbolicResult',
            'construct_symbolic_quotient','navigate_symbolic','compose_symbolic',
            'word_operator','verify_symbolic_quotient','verify_symbolic_result',
            'encode_symbolic','decode_symbolic']

# NCR-007: invariant-generated nonlinear Boolean Koopman observer processors.
from .nonlinear_koopman import (PolynomialBudget, PolynomialInvariants,
    BooleanOperator, PolynomialLawFamily, NonlinearKoopmanGround, NonlinearResult,
    eval_poly, eval_observers, construct_polynomial_laws, pullback,
    construct_koopman_ground, navigate_nonlinear)
from .nonlinear_koopman_verify import (verify_polynomial_laws,
    verify_koopman_ground, verify_nonlinear_result)
from .nonlinear_koopman_wire import encode_nonlinear, decode_nonlinear
__all__ += ['PolynomialBudget','PolynomialInvariants','BooleanOperator',
            'PolynomialLawFamily','NonlinearKoopmanGround','NonlinearResult',
            'eval_poly','eval_observers','construct_polynomial_laws','pullback',
            'construct_koopman_ground','navigate_nonlinear','verify_polynomial_laws',
            'verify_koopman_ground','verify_nonlinear_result',
            'encode_nonlinear','decode_nonlinear']

# NCR-008: realized observer image factorization.
from .realized_image import (ImageBudget, Factor, ImageCertificate,
    construct_image, verify_image, pack as pack_image, unpack as unpack_image,
    packed_step)
__all__ += ['ImageBudget','Factor','ImageCertificate','construct_image',
            'verify_image','pack_image','unpack_image','packed_step']

# NCR-009: complexity-aware portfolio navigation.
from .complexity_navigation import (Candidate as ComplexityCandidate, Profile,
    Portfolio, choose as choose_portfolio)
__all__ += ['ComplexityCandidate','Profile','Portfolio','choose_portfolio']

# NCR-010: addressable inverse temporal intention fibres.
from .intention_fibre import (FibreBudget, Node as FibreNode, Fibre, Goal,
    TemporalFibre, construct_fibre, construct_temporal_fibre)
from .intention_fibre_verify import verify_fibre, verify_temporal_fibre
__all__ += ['FibreBudget','FibreNode','Fibre','Goal','TemporalFibre',
            'construct_fibre','construct_temporal_fibre','verify_fibre',
            'verify_temporal_fibre']

# NCR-011: adaptive coordinate ordering & persistent fibre refinement.
from .fibre_order import (OrderedFibre, Attempt as OrderAttempt, frontier_order,
    construct_ordered, verify_ordered, choose_ordered)
from .fibre_refinement import (OverlayNode, Refinement, refine as refine_fibre,
    observation_rows)
from .fibre_refinement_verify import verify_refinement
__all__ += ['OrderedFibre','OrderAttempt','frontier_order','construct_ordered',
            'verify_ordered','choose_ordered','OverlayNode','Refinement',
            'refine_fibre','observation_rows','verify_refinement']

# NCR-012: structural attention on persistent solution Grounds.
from .fibre_attention import (Offer, Prices, Outcome, Candidate as AttentionCandidate,
    Plan as AttentionPlan, plan_attention, select_outcome)
from .fibre_attention_verify import verify_attention
__all__ += ['Offer','Prices','Outcome','AttentionCandidate','AttentionPlan',
            'plan_attention','select_outcome','verify_attention']

# NCR-013: conditional attention policies & optional VGI evidence binding.
from .adaptive_attention import (Decision, Policy as AttentionPolicy, Session,
    View as AttentionView, Runtime as AttentionRuntime, compile_policy)
from .adaptive_attention_verify import verify_policy
from .attention_evidence import (EvidenceStep, evidence_policy, advance_vgi,
    verify_evidence_step)
__all__ += ['Decision','AttentionPolicy','Session','AttentionView',
            'AttentionRuntime','compile_policy','verify_policy','EvidenceStep',
            'evidence_policy','advance_vgi','verify_evidence_step']

# NCR-014: intent-neutral observation memory & optional E-CPU lineage sealing.
from .observation_memory import (Reading, Memory as ObservationMemory,
    restore as restore_observation_memory)
from .observation_memory_native import (seal as seal_observation_memory,
    recover as recover_observation_memory)
__all__ += ['Reading','ObservationMemory','restore_observation_memory',
            'seal_observation_memory','recover_observation_memory']

# NCR-015 / NCR-016: induced procedural vocabulary & symbolic induction.
from .procedural_vocabulary import Learned, Reduction, Vocabulary
from .procedural_vocabulary_verify import verify_reduction
__all__ += ['Learned','Reduction','Vocabulary','verify_reduction']

# NCR-017 / NCR-018: induced transversal motifs & factored cube proofs.
from .induced_transversal import (Example, Skill, Activation, induce,
    transversals, activate)
from .induced_transversal_verify import verify_example, verify_skill
from .intention_cofactor import CubeProof, prove_cube
from .intention_cofactor_verify import verify_cube
__all__ += ['Example','Skill','Activation','induce','transversals','activate',
            'verify_example','verify_skill','CubeProof','prove_cube','verify_cube']

# NCR-019: intention-formed heterogeneous proof interpreter.
from .intention_interpreter import (Truth, Cube, Limits, SpanProof, Witness,
    RewriteExact, Attempt as RouteAttempt, Result as InterpreterResult,
    catalogue_id, validate_request, combine_cofactors, Interpreter, route_order)
from .intention_interpreter_verify import verify_result
__all__ += ['Truth','Cube','Limits','SpanProof','Witness','RewriteExact',
            'RouteAttempt','InterpreterResult','catalogue_id','validate_request',
            'combine_cofactors','Interpreter','route_order','verify_result']

# NCR-020 / NCR-021: reflective cost-aware routing & compiled decision tables.
from .route_policy import (Stat, Policy as RoutePolicy, Trainer as RouteTrainer,
    offered as offered_routes, features as route_features,
    realize as realize_route_policy)
from .compiled_routing import CompiledPolicy, BoundRouter
__all__ += ['Stat','RoutePolicy','RouteTrainer','offered_routes','route_features',
            'realize_route_policy','CompiledPolicy','BoundRouter']

# NCR-022 / NCR-023: coalescent & recursive proof-DAG intelligence fleets.
from .coalescent_fleet import (contribution as fleet_contribution,
    admit as admit_fleet_contribution, Replica as FleetReplica)
from .fleet_worker import (Source as FleetSource, Task as FleetTask,
    vocabulary as fleet_vocabulary, skill as fleet_skill, fixture as fleet_fixture,
    intention as fleet_intention, run_task as run_fleet_task)
from .recursive_fleet import (describe as describe_recursive_proof,
    parse as parse_recursive_proof, Graph as RecursiveProofGraph)
__all__ += ['fleet_contribution','admit_fleet_contribution','FleetReplica',
            'FleetSource','FleetTask','fleet_vocabulary','fleet_skill',
            'fleet_fixture','fleet_intention','run_fleet_task',
            'describe_recursive_proof','parse_recursive_proof','RecursiveProofGraph']

# NCR-024: unified all-lane architect & canonical zero-float `vl.navigable-proof.v1`.
from .architect import ALL_LANES, LaneRequest, LaneRealization, realize_lane
from .vl_proof import (VL_PROOF_SCHEMA, VL_PROOF_MAX_BYTES, VALID_EPISTEMIC_STATUSES,
    NavigableProofEnvelope, contains_float, canonical_json_bytes, domain_sha256,
    build_vl_proof, emit_vl_proof, encode_vl_proof, decode_vl_proof, verify_vl_proof)
__all__ += ['ALL_LANES','LaneRequest','LaneRealization','realize_lane',
            'VL_PROOF_SCHEMA','VL_PROOF_MAX_BYTES','VALID_EPISTEMIC_STATUSES',
            'NavigableProofEnvelope','contains_float','canonical_json_bytes',
            'domain_sha256','build_vl_proof','emit_vl_proof','encode_vl_proof',
            'decode_vl_proof','verify_vl_proof']

# Milestone 5 / Experiment C: l.capability-envelope.v1 peer capabilities & inherited registry.
from .capability_registry import (
    ALLOWED_TOP_LEVEL_KEYS,
    CAPABILITY_ENVELOPE_SCHEMA,
    EXECUTION_RECEIPT_SCHEMA,
    INHERITANCE_LOCK_SCHEMA,
    PROVENANCE_LEDGER_SCHEMA,
    REQUIRED_CAPABILITY_FIELDS,
    CapabilityExecutionReceipt,
    CapabilityRegistryError,
    InheritanceVerificationError,
    InheritedCapabilityRegistry,
    LoadedCapability,
    compute_envelope_sha256,
    seal_capability_envelope,
    validate_capability_envelope,
    validate_dependency_dag,
    verify_inheritance_lock,
    verify_provenance_ledger,
)
from .peer_capabilities import (
    AFFINE_REACHABILITY_INPUT_SCHEMA,
    ALL_LANE_INPUT_SCHEMA,
    ALL_LANE_OUTPUT_SCHEMA,
    STRUCTURED_CNF_OUTPUT_SCHEMA,
    build_nc_peer_envelopes,
    emit_symbolic_orbit_proof,
    encode_affine_reachability_to_cnf,
    export_nc_peer_capabilities,
    verify_ambient_control_witness,
)
from .capability_router import (
    ALL_COST_OBJECTIVES,
    CAPABILITY_PARETO_SELECTION_SCHEMA,
    CAPABILITY_ROUTING_POLICY_SCHEMA,
    DEFAULT_PARETO_OBJECTIVES,
    ROUTER_STRATEGY_LATENCY_ONLY,
    ROUTER_STRATEGY_PARETO_EMPIRICAL,
    ROUTER_STRATEGY_STATIC_SHORTEST,
    CapabilityCostVector,
    CapabilityRoutingError,
    EmpiricalPipelineRouter,
    ParetoPipelinePolicy,
    ParetoSelectionResult,
    PipelineBenchmarkRecord,
    PipelineCandidate,
    compute_pareto_frontier,
    verify_pareto_selection,
)
__all__ += [
    'AFFINE_REACHABILITY_INPUT_SCHEMA',
    'ALL_COST_OBJECTIVES',
    'ALL_LANE_INPUT_SCHEMA',
    'ALL_LANE_OUTPUT_SCHEMA',
    'ALLOWED_TOP_LEVEL_KEYS',
    'CAPABILITY_ENVELOPE_SCHEMA',
    'CAPABILITY_PARETO_SELECTION_SCHEMA',
    'CAPABILITY_ROUTING_POLICY_SCHEMA',
    'DEFAULT_PARETO_OBJECTIVES',
    'EXECUTION_RECEIPT_SCHEMA',
    'INHERITANCE_LOCK_SCHEMA',
    'PROVENANCE_LEDGER_SCHEMA',
    'REQUIRED_CAPABILITY_FIELDS',
    'ROUTER_STRATEGY_LATENCY_ONLY',
    'ROUTER_STRATEGY_PARETO_EMPIRICAL',
    'ROUTER_STRATEGY_STATIC_SHORTEST',
    'STRUCTURED_CNF_OUTPUT_SCHEMA',
    'CapabilityCostVector',
    'CapabilityExecutionReceipt',
    'CapabilityRegistryError',
    'CapabilityRoutingError',
    'EmpiricalPipelineRouter',
    'InheritanceVerificationError',
    'InheritedCapabilityRegistry',
    'LoadedCapability',
    'ParetoPipelinePolicy',
    'ParetoSelectionResult',
    'PipelineBenchmarkRecord',
    'PipelineCandidate',
    'build_nc_peer_envelopes',
    'compute_envelope_sha256',
    'compute_pareto_frontier',
    'emit_symbolic_orbit_proof',
    'encode_affine_reachability_to_cnf',
    'export_nc_peer_capabilities',
    'seal_capability_envelope',
    'validate_capability_envelope',
    'validate_dependency_dag',
    'verify_ambient_control_witness',
    'verify_inheritance_lock',
    'verify_pareto_selection',
    'verify_provenance_ledger',
]
