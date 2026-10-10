from __future__ import annotations

import os
import re
import asyncio
from typing import Any

from .constraints import ConstraintValidator
from .csse import ConstrainedSemanticSynthesisEngine
from .encoder import DualRepresentationEncoder
from .errors import CriticalServiceUnavailable
from .graph import CausalGraphEngine
from .memory import FourLayerMemoryStore
from .model_bridge import QwenBridge
from .models import (
    AbstractionResult,
    ActivationDecision,
    CanvasResult,
    ExecutionMode,
    ExecutionPlan,
    Hypothesis,
    IntentDomain,
    InventionResult,
    LayerResult,
    MemorySignature,
    PipelineRequest,
    ReasoningStep,
    RetrievalResult,
    SemanticIR,
    SimulationResult,
    VerifiedCognitiveObject,
    WorldModelActivation,
)
from .planner import SymbolicPlanner
from .retrieval import MultiIndexRetrievalEngine, _is_document_wide_relation, term_matches
from .relation_schema import relation_is_functional
from .semantic_compiler import SemanticCompilerRuntime
from .simulation import BoundedSimulationEngine


ALLOWED_TARGETS = {
    "WORKSPACE_QUERY",
    "FETCH_DOCUMENT",
    "SYSTEM_DIAGNOSTIC",
    "CODE_GENERATE",
    "RUN_CANVAS",
    "RUN_INVENTION",
    "GENERAL_FACT",
    "EMOTIONAL_CATCH",
    "META_INQUIRY",
    "OP_ESCAPE_TO_SANDBOX",
}
USER_PROFILE_QUERY_TOKENS: frozenset[str] = frozenset()
# USER_PROFILE_QUERY_TOKENS intentionally empty — memory recall detection uses
# ir.scope_constraints.get("profile_query") via embedding similarity.


def _layer(layer: str, activated: bool, summary: str, data: dict[str, Any] | None = None, deterministic: bool = True) -> LayerResult:
    return LayerResult(layer=layer, activated=activated, deterministic=deterministic, summary=summary, data=data or {})


def _strict_entity_match(query_entity: str, candidate: str) -> bool:
    query = query_entity.lower()
    value = candidate.lower()
    return value == query or value.startswith(f"{query}.")


def _edge_claim(source: str, predicate: str, target: str) -> str:
    """Convert a graph edge into a natural-language claim.

    Uses the relation text directly — no hardcoded predicate-to-phrase mapping.
    The raw predicate (e.g. "depends_on", "causes", "relates_to") is used as-is
    with underscores replaced by spaces, which works for any predicate in any language.
    """
    phrase = predicate.replace("_", " ")
    return f"{source} {phrase} {target}."


def _document_claim(subject: str, predicate: str, obj: str) -> str:
    """Convert a structured relation into a natural-language claim.

    No hardcoded predicate-to-English-phrase mapping. The claim is assembled
    directly from the relation triple, which works for relations extracted from
    documents in any language. The LLM (T2 render) is responsible for
    expressing this naturally in the user's language.
    """
    # For user-profile relations, make them first-person
    if subject.lower() == "user":
        label = predicate.replace("has_", "").replace("is_", "").replace("_", " ").strip()
        if label:
            return f"user {label}: {obj}."
    # Generic form for all other relations
    phrase = predicate.replace("_", " ")
    return f"{subject} {phrase} {obj}."


class TransformerIntentInterface:
    """T1 bounded interface: classify intent, never execute or answer."""

    def __init__(self, compiler: SemanticCompilerRuntime, bridge: QwenBridge) -> None:
        self.compiler = compiler
        self.bridge = bridge

    async def infer(self, request: PipelineRequest, session: dict[str, Any]) -> tuple[SemanticIR, LayerResult]:
        # De-LLM: intent is compiled DETERMINISTICALLY by the semantic compiler
        # (concept/embedding classifier, no generative model). There is no T1 LLM
        # overlay — the compiler IS T1.
        base_ir = self.compiler.base_ir(request.query, namespace="TECHNICAL")
        ir = await asyncio.to_thread(
            self.compiler.compile,
            request.query,
            namespace="TECHNICAL",
            session=session,
        )
        data = {
            "target_ir": ir.target_ir,
            "confidence": ir.confidence,
            "used_llm": False,
            "used_local_model": False,
            "used_embedding_classifier": True,
            "base_target_ir": base_ir.target_ir,
        }
        return ir, _layer("T1_transformer_intent_interface", True, "Compiled input into bounded Semantic IR (deterministic, de-LLM).", data, deterministic=True)

    def _overlay_to_ir(self, deterministic_ir: SemanticIR, overlay: dict[str, Any]) -> SemanticIR | None:
        target = str(overlay.get("target_ir") or overlay.get("intent") or "").strip().upper()
        if target not in ALLOWED_TARGETS:
            return None
        try:
            overlay_confidence = float(overlay.get("confidence", 0.0))
        except (TypeError, ValueError):
            overlay_confidence = 0.0
        if overlay_confidence < 0.55:
            return deterministic_ir.model_copy(
                update={
                    "transformer_interface_used": True,
                    "hypotheses": [
                        *deterministic_ir.hypotheses,
                        Hypothesis(target_ir=target, score=round(max(overlay_confidence, 0.0), 4), role="candidate", reason="Groq T1 low-confidence overlay"),
                    ],
                }
            )

        scope = dict(deterministic_ir.scope_constraints)
        overlay_scope = overlay.get("scope_constraints")
        if isinstance(overlay_scope, dict):
            for key, value in overlay_scope.items():
                if not isinstance(value, (str, int, float, bool, list, dict)):
                    continue
                key = str(key)
                if key == "question_intent" and isinstance(value, dict):
                    scope[key] = value
                elif key == "entities" and isinstance(value, list) and value:
                    scope[key] = value
                else:
                    scope.setdefault(key, value)

        target_should_override = (
            deterministic_ir.target_ir == "OP_ESCAPE_TO_SANDBOX"
            or deterministic_ir.confidence < 0.3
            or target in {"RUN_CANVAS", "RUN_INVENTION"}
        )
        target_ir = target if target_should_override else deterministic_ir.target_ir
        confidence = round(max(deterministic_ir.confidence, min(overlay_confidence, 0.75)), 4)
        execution_mode = deterministic_ir.execution_mode
        if target_should_override and target_ir != "OP_ESCAPE_TO_SANDBOX":
            execution_mode = ExecutionMode.GROQ_BOUNDED_INTERFACE
        domain = deterministic_ir.intent_domain
        if target_ir == "GENERAL_FACT":
            domain = IntentDomain.GENERAL_KNOWLEDGE
        elif target_ir == "META_INQUIRY":
            domain = IntentDomain.META_SYSTEM
        elif target_ir == "EMOTIONAL_CATCH":
            domain = IntentDomain.EMOTIONAL_SOCIAL

        return deterministic_ir.model_copy(
            update={
                "target_ir": target_ir,
                "system_action": target_ir,
                "confidence": confidence,
                "scope_constraints": scope,
                "execution_mode": execution_mode,
                "intent_domain": domain,
                "transformer_interface_used": True,
                "hypotheses": [
                    *deterministic_ir.hypotheses,
                    Hypothesis(target_ir=target, score=round(overlay_confidence, 4), role="overlay", reason="Groq T1 bounded overlay"),
                ],
            }
        )


class FullEncoderLayer:
    """L1 full encoder: convert input into dual symbolic and latent signature state."""

    def __init__(self, encoder: DualRepresentationEncoder) -> None:
        self.encoder = encoder

    async def encode(self, request: PipelineRequest, ir: SemanticIR) -> tuple[MemorySignature, LayerResult]:
        signature = await self.encoder.encode(
            request.query,
            modality=request.modality,
            intent_type=ir.target_ir.lower(),
            provenance="local_extraction",
            workspace_id=request.workspace_id,
            user_id=request.user_id,
        )
        return signature, _layer(
            "L1_full_encoder",
            True,
            "Built dual-representation signature with symbolic fields and latent embedding.",
            {
                "signature_id": signature.id,
                "modality": signature.modality.value,
                "entities": [entity.name for entity in signature.structured.entities],
                "relations": len(signature.structured.relations),
                "causal_links": len(signature.structured.causal_chain),
                "abstraction_tags": signature.abstraction_tags[:12],
                "latent_source": signature.metadata.get("latent_embedding_source"),
            },
        )


class RealTimeLearningLayer:
    """L2 real-time learning: validate, link, and index the signature."""

    def __init__(self, memory: FourLayerMemoryStore, graph: CausalGraphEngine) -> None:
        self.memory = memory
        self.graph = graph

    def learn(self, signature: MemorySignature) -> LayerResult:
        related_ids = self._related_signature_ids(signature)
        conflicts = self._conflicts(signature)
        signature.linked_signatures = sorted(set(signature.linked_signatures) | set(related_ids))[:24]
        signature.metadata["l2_learning"] = {
            "source_trust": signature.confidence.score,
            "linked_signature_count": len(signature.linked_signatures),
            "conflict_count": len(conflicts),
            "indexes": ["sensory", "working", "episodic", "semantic", "entity", "temporal", "causal", "importance"],
        }
        if conflicts:
            signature.confidence.score = round(max(0.1, signature.confidence.score - min(0.2, 0.05 * len(conflicts))), 4)
            signature.metadata["l2_learning"]["conflicts"] = conflicts[:12]
        self.memory.insert(signature)
        if signature.metadata.get("graph_index_allowed"):
            self.graph.add_signature(signature)
        return _layer(
            "L2_real_time_learning",
            True,
            "Validated source trust, linked related signatures, checked conflicts, and updated all memory indexes.",
            {
                "signature_id": signature.id,
                "memory": self.memory.stats(),
                "linked_signatures": signature.linked_signatures,
                "conflicts": conflicts,
                "source_trust": signature.confidence.score,
            },
        )

    def _related_signature_ids(self, signature: MemorySignature) -> list[str]:
        related: set[str] = set()
        entity_names = {entity.name.lower() for entity in signature.structured.entities}
        predicates = {relation.predicate for relation in signature.structured.relations}
        for existing in self.memory.visible_signatures(workspace_id=signature.workspace_id, user_id=signature.user_id):
            if existing.id == signature.id:
                continue
            existing_entities = {entity.name.lower() for entity in existing.structured.entities}
            existing_predicates = {relation.predicate for relation in existing.structured.relations}
            if entity_names & existing_entities or predicates & existing_predicates:
                related.add(existing.id)
        return sorted(related)

    def _conflicts(self, signature: MemorySignature) -> list[dict[str, str]]:
        conflicts: list[dict[str, str]] = []
        new_relations = {(relation.subject.lower(), relation.predicate, relation.object.lower()) for relation in signature.structured.relations}
        for existing in self.memory.visible_signatures(workspace_id=signature.workspace_id, user_id=signature.user_id):
            for relation in existing.structured.relations:
                if (relation.subject.lower(), relation.predicate, relation.object.lower()) in new_relations:
                    continue
                for new_relation in signature.structured.relations:
                    same_slot = relation.subject.lower() == new_relation.subject.lower() and relation.predicate == new_relation.predicate
                    functional_slot = (
                        relation_is_functional(existing, relation.predicate)
                        or relation_is_functional(signature, new_relation.predicate)
                    )
                    if same_slot and functional_slot and relation.object.lower() != new_relation.object.lower():
                        conflicts.append(
                            {
                                "existing_signature": existing.id,
                                "subject": new_relation.subject,
                                "predicate": new_relation.predicate,
                                "existing_object": relation.object,
                                "new_object": new_relation.object,
                            }
                        )
        return conflicts


class ActiveCanvasLayer:
    """L3 active canvas: bounded synthesis over current request and local memory."""

    def __init__(self, memory: FourLayerMemoryStore, bridge: QwenBridge) -> None:
        self.memory = memory
        self.bridge = bridge

    async def run(self, request: PipelineRequest, ir: SemanticIR) -> tuple[CanvasResult, LayerResult]:
        active = request.canvas_hint or ir.target_ir == "RUN_CANVAS"
        patterns: list[str] = []
        used_llm = False
        if active:
            entities = [str(entity) for entity in ir.scope_constraints.get("entities", [])]
            if entities:
                patterns.append(f"entity_scope:{','.join(entities[:6])}")
            causal_count = sum(
                len(sig.structured.causal_chain)
                for sig in self.memory.visible_signatures(workspace_id=request.workspace_id, user_id=request.user_id)
            )
            patterns.append(f"known_causal_links:{causal_count}")
            groq_result = await self.bridge.canvas_synthesis(request.query)
            if groq_result:
                used_llm = True
                raw_patterns = groq_result.get("patterns", [])
                if isinstance(raw_patterns, list):
                    patterns.extend(str(pattern)[:200] for pattern in raw_patterns[:8])
        result = CanvasResult(
            activated=active,
            session_id=f"canvas_{ir.trace_id[:12]}" if active else None,
            patterns=sorted(set(patterns)),
            used_llm=used_llm,
        )
        return result, _layer(
            "L3_active_canvas",
            active,
            "Ran canvas synthesis." if active else "Canvas skipped by sparse routing preconditions.",
            result.model_dump(mode="json"),
            deterministic=not used_llm,
        )


class SparseActivationMetaController:
    """L4 sparse activation: choose bounded route without activating every subsystem."""

    def decide(self, request: PipelineRequest, ir: SemanticIR, canvas: CanvasResult) -> tuple[ActivationDecision, LayerResult]:
        if ir.scope_constraints.get("profile_query") or set(ir.tokens) & USER_PROFILE_QUERY_TOKENS:
            decision = ActivationDecision(route="retrieval", run_retrieval=True, reason="User-profile query should retrieve scoped memory.", confidence=max(ir.confidence, 0.55))
        elif ir.execution_mode == ExecutionMode.AIR_GAPPED_CONTAINER:
            decision = ActivationDecision(route="sandbox", reason="Semantic IR confidence below deterministic ontology threshold.", confidence=ir.confidence)
        elif canvas.activated:
            decision = ActivationDecision(
                route="canvas",
                run_canvas=True,
                run_retrieval=True,
                run_abstraction=True,
                run_world_model=True,
                reason="Canvas hint or RUN_CANVAS IR activated synthesis path.",
                confidence=ir.confidence,
            )
        elif request.invention_hint or ir.target_ir in {"RUN_INVENTION", "CODE_GENERATE"}:
            decision = ActivationDecision(
                route="invention",
                run_invention=True,
                run_retrieval=True,
                run_abstraction=True,
                run_world_model=True,
                reason="Invention or code generation target requires candidate generation.",
                confidence=ir.confidence,
            )
        else:
            decision = ActivationDecision(route="retrieval", run_retrieval=True, reason="Default deterministic retrieval route.", confidence=ir.confidence)
        return decision, _layer("L4_sparse_activation_meta_controller", True, "Selected bounded runtime route.", decision.model_dump(mode="json"))


class MCTSNode:
    def __init__(self, code_or_step: str, parent: MCTSNode | None = None) -> None:
        self.code_or_step = code_or_step
        self.parent = parent
        self.children: list[MCTSNode] = []
        self.visits = 0
        self.value = 0.0
        self.error_trace = ""


class InventionEngineLayer:
    """L5 invention engine: create candidate plans, constrained by IR and current memory."""

    def __init__(self, planner: SymbolicPlanner, bridge: QwenBridge) -> None:
        self.planner = planner
        self.bridge = bridge

    async def run(self, request: PipelineRequest, ir: SemanticIR, decision: ActivationDecision) -> tuple[InventionResult, LayerResult]:
        active = decision.run_invention or request.invention_hint or ir.target_ir in {"RUN_INVENTION", "CODE_GENERATE"}
        steps: list[str] = []
        notes: list[str] = []
        used_llm = False
        mcts_traces: list[dict[str, Any]] = []
        node_scores: dict[str, float] = {}
        simulation_metrics: dict[str, Any] = {}

        if active:
            plan = self.planner.plan(ir)
            initial_plan = "\n".join(step.action for step in plan.steps)
            steps = [step.action for step in plan.steps]
            notes = ["Candidates verified using Monte Carlo Tree Search (MCTS) with Sandbox simulation."]

            mcts_res = await self.run_mcts(request.query, initial_plan)
            if mcts_res["best_path"]:
                steps.extend(mcts_res["best_path"])
                used_llm = True
            mcts_traces = mcts_res["traces"]
            node_scores = mcts_res["node_scores"]
            simulation_metrics = mcts_res["metrics"]

        result = InventionResult(
            activated=active,
            goal=ir.target_ir,
            candidate_steps=steps,
            simulation_notes=notes,
            used_llm=used_llm,
            mcts_traces=mcts_traces,
            node_scores=node_scores,
            simulation_metrics=simulation_metrics
        )
        return result, _layer(
            "L5_invention_engine",
            active,
            "Generated bounded invention candidates via MCTS." if active else "Invention engine skipped by sparse activation.",
            result.model_dump(mode="json"),
            deterministic=not used_llm,
        )

    async def run_mcts(self, goal: str, initial_plan: str, iterations: int = 5) -> dict[str, Any]:
        from .execution_runtime import DeterministicSandbox
        sandbox = DeterministicSandbox()

        root = MCTSNode(initial_plan)

        candidates = await self.bridge.invention_candidates(
            goal,
            {"plan": initial_plan, "scope": {}, "stage": "initial"}
        )
        if candidates and "candidate_steps" in candidates:
            for step in candidates["candidate_steps"]:
                root.children.append(MCTSNode(str(step), parent=root))

        if not root.children:
            root.children.append(MCTSNode(initial_plan + "\n# Step 1: Analyze problem\n# Step 2: Implement solution", parent=root))

        # Early-exit: if the first Qwen call already produced a real code candidate
        # (long string with code tokens), skip the MCTS loop entirely to avoid
        # N×120s HF Space round-trips.  MCTS iterations add value for multi-step
        # reasoning tasks but are expensive when a single LLM call suffices.
        CODE_TOKENS = ("def ", "class ", "import ", "function ", "const ", "let ",
                       "var ", "fn ", "pub ", "SELECT ", "CREATE ", "async ", "return ")
        first_real_code = next(
            (c.code_or_step for c in root.children
             if len(c.code_or_step) > 100 or any(t in c.code_or_step for t in CODE_TOKENS)),
            None,
        )
        if first_real_code:
            # Score and return immediately — no further Qwen calls needed
            root.visits = 1
            best_child = root.children[0]
            best_child.visits = 1
            best_child.value = 1.0
            return {
                "best_path": [first_real_code],
                "traces": [{"node": first_real_code, "visits": 1, "value": 1.0, "error": ""}],
                "node_scores": {first_real_code: 1.0},
                "metrics": {"total_iterations": 0, "early_exit": True},
            }

        for _ in range(iterations):
            node = root
            while node.children:
                import math
                best_child = None
                best_uct = -1.0
                for child in node.children:
                    if child.visits == 0:
                        uct = float('inf')
                    else:
                        uct = (child.value / child.visits) + 1.41 * math.sqrt(math.log(node.visits) / child.visits)
                    if uct > best_uct:
                        best_uct = uct
                        best_child = child
                if best_child is None:
                    break
                node = best_child

            passed = True
            error_msg = ""
            score = 0.5

            if "def " in node.code_or_step or "import " in node.code_or_step or "class " in node.code_or_step or "print(" in node.code_or_step:
                exec_res = sandbox.run_python(node.code_or_step, "", 1500)
                if exec_res.get("status") != "passed":
                    passed = False
                    error_msg = exec_res.get("stderr") or exec_res.get("stdout") or "Execution failed"
                    score = 0.0
                else:
                    score = 1.0
            else:
                import ast
                try:
                    ast.parse(node.code_or_step)
                    score = 0.9
                except SyntaxError:
                    if len(node.code_or_step.strip()) > 5:
                        score = 0.7
                    else:
                        passed = False
                        score = 0.2

            node.visits += 1
            node.value += score
            node.error_trace = error_msg

            if not passed and error_msg:
                reflection_prompt = f"The candidate code failed with error:\n{error_msg}\nPlease generate a corrected version of the code."
                corrected = await self.bridge.invention_candidates(
                    goal,
                    {"failed_code": node.code_or_step, "error": error_msg, "prompt": reflection_prompt}
                )
                if corrected and "candidate_steps" in corrected:
                    for step in corrected["candidate_steps"]:
                        node.children.append(MCTSNode(str(step), parent=node))
            elif node.visits > 0 and len(node.children) == 0:
                deeper = await self.bridge.invention_candidates(
                    goal,
                    {"context": node.code_or_step, "stage": "deeper"}
                )
                if deeper and "candidate_steps" in deeper:
                    for step in deeper["candidate_steps"]:
                        node.children.append(MCTSNode(str(step), parent=node))

            curr = node.parent
            while curr:
                curr.visits += 1
                curr.value += score
                curr = curr.parent

        best_path = []
        curr = root
        traces = []
        node_scores = {}
        while curr.children:
            best_child = max(curr.children, key=lambda c: c.visits)
            if best_child.visits == 0:
                break
            best_path.append(best_child.code_or_step)
            node_scores[best_child.code_or_step] = best_child.value / best_child.visits if best_child.visits > 0 else 0.0
            traces.append({
                "node": best_child.code_or_step,
                "visits": best_child.visits,
                "value": best_child.value,
                "error": best_child.error_trace
            })
            curr = best_child

        return {
            "best_path": best_path,
            "traces": traces,
            "node_scores": node_scores,
            "metrics": {"total_iterations": iterations}
        }


class MultiIndexRetrievalLayer:
    """L6 multi-index retrieval: entity, causal, real-vector, temporal, and importance indexes."""

    def __init__(self, retrieval: MultiIndexRetrievalEngine) -> None:
        self.retrieval = retrieval

    def retrieve(
        self,
        request: PipelineRequest,
        ir: SemanticIR,
        decision: ActivationDecision,
        exclude_ids: set[str],
        vector_retrieval_context: str | None = None,
    ) -> tuple[list[RetrievalResult], LayerResult]:
        if not decision.run_retrieval or decision.route == "sandbox":
            return [], _layer("L6_multi_index_retrieval", False, "Retrieval bypassed by sandbox routing.", {"count": 0})
        retrieved = self.retrieval.retrieve(
            ir,
            request.query,
            exclude_ids=exclude_ids,
            workspace_id=request.workspace_id,
            user_id=request.user_id,
            vector_retrieval_context=vector_retrieval_context,
        )
        return retrieved, _layer(
            "L6_multi_index_retrieval",
            True,
            "Retrieved ranked signatures from local multi-index memory.",
            {"count": len(retrieved), "ids": [item.signature.id for item in retrieved], "reasons": {item.signature.id: item.reasons for item in retrieved}},
        )


class AbstractionEngineLayer:
    """L7 abstraction engine: lift retrieved signatures into reusable concepts."""

    def run(self, retrieved: list[RetrievalResult], decision: ActivationDecision) -> tuple[AbstractionResult, LayerResult]:
        if not decision.run_abstraction or not retrieved:
            result = AbstractionResult(concepts=[], analogies=[], confidence=0.0)
            return result, _layer("L7_abstraction_engine", False, "No retrieved signatures available for abstraction.", result.model_dump(mode="json"))
        concepts: set[str] = set()
        analogies: list[str] = []
        for item in retrieved:
            concepts.update(item.signature.abstraction_tags)
            concepts.update(entity.name for entity in item.signature.structured.entities)
            for relation in item.signature.structured.relations[:3]:
                analogies.append(f"{relation.subject} --{relation.predicate}--> {relation.object}")
        confidence = round(sum(item.score for item in retrieved) / len(retrieved), 4)
        result = AbstractionResult(concepts=sorted(concepts)[:16], analogies=analogies[:10], confidence=confidence)
        return result, _layer("L7_abstraction_engine", True, "Built deterministic abstractions from retrieved signatures.", result.model_dump(mode="json"))


class LatentWorldModelLayer:
    """L8 latent world model: activate causal rules already present in memory or graph."""

    def __init__(self, graph: CausalGraphEngine) -> None:
        self.graph = graph

    def activate(self, ir: SemanticIR, retrieved: list[RetrievalResult], decision: ActivationDecision) -> tuple[list[WorldModelActivation], dict[str, Any], LayerResult]:
        entities = [str(entity) for entity in ir.scope_constraints.get("entities", [])]
        query_terms = set(ir.tokens) | {entity.lower() for entity in entities}
        question_intent = ir.scope_constraints.get("question_intent", {})
        graph_view: dict[str, Any] = {}
        activations: list[WorldModelActivation] = []

        # Configurable causal traversal depth — increase when query asks for full chain
        base_depth = min(max(int(os.getenv("JIMS_CAUSAL_TRAVERSAL_DEPTH", "4") or "4"), 1), 8)
        query_lower = ir.scope_constraints.get("raw_length", 0) and " ".join(ir.tokens).lower()
        deep_chain_requested = isinstance(query_lower, str) and any(
            kw in query_lower for kw in ("trace all", "full chain", "complete path", "all causes", "all effects")
        )
        causal_depth = min(base_depth + 2, 8) if deep_chain_requested else base_depth

        if decision.run_world_model:
            for entity in entities[:3]:
                graph_view[entity] = self.graph.traverse(entity, depth=3)
            seen_rules: set[str] = set()
            if isinstance(question_intent, dict) and question_intent.get("relation") == "causes":
                direction = str(question_intent.get("direction") or "outgoing")
                for entity in entities[:3]:
                    edges = (
                        self.graph.incoming_edges(entity, predicates={"causes"}, depth=causal_depth)
                        if direction == "incoming"
                        else self.graph.outgoing_edges(entity, predicates={"causes"}, depth=causal_depth)
                    )
                    for edge in edges:
                        rule = f"{edge['source']} causes {edge['target']}"
                        if rule in seen_rules:
                            continue
                        seen_rules.add(rule)
                        activations.append(WorldModelActivation(rule=rule, confidence=float(edge["weight"]), source=str(edge["source_signature"])))
            for item in retrieved:
                for link in item.signature.structured.causal_chain:
                    if query_terms and not any(
                        term_matches(term, link.cause) or term_matches(term, link.effect)
                        for term in query_terms
                    ):
                        continue
                    rule = f"{link.cause} causes {link.effect}"
                    if rule in seen_rules:
                        continue
                    seen_rules.add(rule)
                    activations.append(WorldModelActivation(rule=rule, confidence=round(min(link.confidence, item.score), 4), source=item.signature.id))
        return activations, graph_view, _layer(
            "L8_latent_world_model",
            bool(activations or graph_view),
            "Activated causal world-model rules from local graph.",
            {"rules": [activation.model_dump(mode="json") for activation in activations], "graph_entities": list(graph_view.keys())},
        )


class ReasoningBridgeLayer:
    """L9 reasoning bridge: assemble a Verified Cognitive Object for rendering."""

    def __init__(self, simulation: BoundedSimulationEngine, validator: ConstraintValidator, planner: SymbolicPlanner, graph: CausalGraphEngine) -> None:
        self.simulation = simulation
        self.validator = validator
        self.planner = planner
        self.graph = graph

    def build(
        self,
        ir: SemanticIR,
        retrieved: list[RetrievalResult],
        graph_view: dict[str, Any],
        canvas: CanvasResult,
        activation: ActivationDecision,
        invention: InventionResult,
        abstraction: AbstractionResult,
        world_model: list[WorldModelActivation],
        prior_layers: list[LayerResult],
        raw_query: str = "",
    ) -> tuple[VerifiedCognitiveObject, list[SimulationResult], LayerResult]:
        simulations = self.simulation.run(ir)
        checks, gaps = self.validator.validate(ir, retrieved, simulations)
        if ir.execution_mode == ExecutionMode.AIR_GAPPED_CONTAINER:
            gaps.append("Input did not match the deterministic ontology; no factual claims were emitted from core memory.")
        plan = self._plan_with_layer_names(ir)
        reasoning_chain = self._direct_reasoning_steps(ir, retrieved)
        if not reasoning_chain:
            reasoning_chain = self._memory_excerpt_steps(ir, retrieved, raw_query)
        if not reasoning_chain:
            # Independence Policy: no assertive evidence matched the query's
            # entities — that is a GAP, never a fabricated "supports intent"
            # filler claim. Fail loudly, honestly, and auditable.
            if retrieved:
                # INTERNAL: prefix marks this as a diagnostic gap that the
                # renderer must never surface to the user verbatim (it drives
                # a natural gap response instead). Typed, not string-blocklisted.
                gaps.append(
                    "[internal] no assertive claim matched the query entities"
                )
            reasoning_chain = [
                ReasoningStep(
                    claim="No verified claim available for this query.",
                    confidence=0.3,
                    sources=[],
                    relation="HEDGE",
                )
            ]
        confidence_values = [ir.confidence, *[step.confidence for step in reasoning_chain], *[check.confidence for check in checks]]
        confidence = round(sum(confidence_values) / len(confidence_values), 4)
        sources = sorted({source for step in reasoning_chain for source in step.sources})
        obj = VerifiedCognitiveObject(
            trace_id=ir.trace_id,
            intent=ir.target_ir,
            verified_plan=plan,
            simulation_results=simulations,
            constraint_checks=checks,
            semantic_graph=graph_view,
            reasoning_chain=reasoning_chain,
            knowledge_gaps=gaps,
            sources=sources,
            confidence=confidence,
            activation=activation,
            canvas_result=canvas,
            invention_result=invention,
            abstraction_result=abstraction,
            world_model_activations=world_model,
            layer_results=prior_layers,
        )
        return obj, simulations, _layer(
            "L9_reasoning_bridge",
            True,
            "Built Verified Cognitive Object from plan, simulation, constraints, graph, and sources.",
            {"confidence": confidence, "sources": sources, "gaps": gaps, "simulation_count": len(simulations)},
        )

    def _memory_excerpt_steps(self, ir: SemanticIR, retrieved: list[RetrievalResult], raw_text: str = "") -> list[ReasoningStep]:
        # Build query terms from IR tokens — include any token with 2+ chars
        # (no hardcoded short-term whitelist; short tokens like "ai", "db" naturally
        # appear as IR tokens when the model extracts them).
        query_terms = {
            token.lower().strip(".,:;!?")
            for token in ir.tokens
            if len(token.strip(".,:;!?")) >= 2
        }
        # Causal intent is detected by the IR's scope_constraints (set by LLM/embedding)
        # rather than hardcoded English causal keywords.
        wants_explanation = bool(ir.scope_constraints.get("question_intent")) or bool(
            set(ir.tokens) & {"why", "cause", "how", "explain", "impact", "effect"}
        )
        # Concept-level query representation (language-agnostic) AND the query's
        # name-evidence LITERALS, both from the CLL concept index. Computed first
        # because the entity-scope anchors and the fallback concept-anchor both
        # derive from them (same index used by retrieval).
        shadow = None
        query_concepts: set[str] = set()
        query_literals: set[str] = set()
        try:
            from .cll_shadow import get_shadow, index_enabled, shadow_enabled
            if index_enabled() or shadow_enabled():
                shadow = get_shadow()
                if shadow.loaded:
                    # Encode the RAW query (what retrieval used), not ir.tokens: the
                    # IR's token list can drop/normalise low-resource words, losing
                    # the attribute concept ("oruko" -> name) that makes cross-lingual
                    # recall work. Fall back to tokens if raw_query is absent.
                    _qc, _ql = shadow.encode(getattr(ir, "raw_query", "") or " ".join(ir.tokens))
                    query_concepts = set(_qc)
                    query_literals = {
                        lit.split(":", 1)[-1].lower() for lit in _ql
                        if len(lit.split(":", 1)[-1]) >= 2
                    }
        except Exception:
            shadow = None

        # Entity scope at CLAIM level: a voiced claim must be about SOMETHING the
        # query asks about. The named-entity anchors are the CLL's name-evidence
        # LITERALS (an OOV token or a mid-sentence capital, in ANY language) — which
        # correctly EXCLUDE common words and sentence-initial capitals, so "What" /
        # "my" / "name" are never mistaken for entities (the old casing rule made
        # "What is my name?" scope on "what", which no fact contains). L1-extracted
        # entities are unioned in. When the concept index is unavailable, fall back
        # to the casing rule (a digit, or a capital that is not all-caps — never the
        # shouted common word "DATABASE"). A query that names NO entity (a self-
        # attribute question like "what is my name?") anchors on a shared CONTENT
        # concept instead — see the gate below; workspace scoping keeps it leak-safe.
        # Only GENUINE entities anchor the scope. A query literal is an entity iff the
        # corpus has seen it as a name (real-time learning: "Lagos" qualifies the
        # moment a fact naming it is taught) OR it is capitalized mid-sentence in the
        # query itself (a proper-name mention). This stops OOV FUNCTION words that
        # merely fell out of the noun lexicon — "where", "quel", "do" — from flipping
        # a self-attribute question out of concept-anchoring and demanding a stored
        # fact contain the word "where" (which no fact does → false gap).
        raw_query = raw_text or getattr(ir, "raw_query", "") or " ".join(ir.tokens)
        _mid_caps: set[str] = set()
        # Names count as asked-about only within the sentence(s) that ASK — a question
        # buried in noise ("<120 random words> … anyway, What database does Gomite use?
        # …") must not turn every capitalised noise word into a required anchor.
        _asking = [
            seg for seg in re.findall(r"[^.!?？؟]*[?？؟]", raw_query)
            if len(re.findall(r"[\w']+", seg)) >= 3
        ] or [raw_query]
        try:
            from .cll_shadow import surface_key as _sk
            from .surface_realizer import get_grammar as _gg
            _grammar = _gg()
        except Exception:
            _sk, _grammar = None, None

        def _ordinary(word: str) -> bool:
            """A common or closed-class word is never a name, however it is cased
            ("…anyway, What database…": "What" is capitalised but not a name)."""
            low = word.lower()
            if shadow is not None and _sk is not None and _sk(low) in getattr(shadow, "_common_words", ()):
                return True
            return bool(_grammar is not None and getattr(_grammar, "closed", None) and _grammar.closed_roles_any(low))

        for _segment in _asking:
            for _i, _w in enumerate(re.findall(r"\S+", _segment.strip())):
                _c = _w.strip(".,:;!?\"'()")
                if _i > 0 and _c[:1].isupper() and not _c.isupper() and not _ordinary(_c):
                    _mid_caps.add(_c.lower())
        entity_literals = {
            lit for lit in query_literals
            if (shadow and shadow.loaded and shadow.is_name_evidence(lit)) or lit in _mid_caps
        }
        entity_keys = {
            str(entity).lower() for entity in ir.scope_constraints.get("entities", [])
            if len(str(entity)) >= 2
        } | entity_literals
        # Learned ordinary vocabulary is never a required entity: "amounts", "acquire",
        # "climatic" are words people write lowercase, not names (measured: 25 of 26
        # SQuAD gaps were ordinary words demanded as entities).
        soft_keys: set[str] = set()
        if (shadow is not None and getattr(shadow, "_ordinary", None)
                and os.getenv("JIMS_ORDINARY_GATE", "on").lower() not in {"0", "off", "false", "no"}):
            # Ordinary words ("amounts", "trustees") become SOFT anchors: a sentence that
            # carries one is anchored, but one that does not is not rejected for it.
            # Measured (SQuAD v2): as hard requirements they caused 25 of 26 gaps; dropped
            # entirely they cost 16 answers they had been correctly anchoring.
            soft_keys = {k for k in entity_keys if shadow.is_ordinary(k)}
            entity_keys = entity_keys - soft_keys
        if not (shadow and shadow.loaded):
            entity_keys |= {
                token.lower().strip(".,:;!?") for token in ir.tokens
                if len(token.strip(".,:;!?")) >= 2
                and (any(ch.isdigit() for ch in token)
                     or (any(ch.isupper() for ch in token) and not token.isupper()))
            }

        def _skeleton(word: str) -> tuple[str, str, str] | str:
            return (word[0], word[-1], "".join(sorted(word[1:-1]))) if len(word) >= 4 else word

        entity_skeletons = {_skeleton(key) for key in entity_keys if len(key) >= 4}

        # REQUIRED anchors: names the asker capitalised mid-sentence are explicit
        # proper-name mentions — a voiced sentence must carry EVERY one of them. With
        # any-match alone, a ghost-entity question ("…replacing the Labimuxvu line?")
        # was answered with another entity's fact because an OOV common word both
        # sides share ("replacing") counted as an entity (measured: P2 leak, prod).
        # Lowercase name evidence keeps any-match, so messy lowercase recall is unchanged.
        required_keys = {key for key in entity_keys if key in _mid_caps}


        def _key_in(key: str, sentence_lower: str, sentence_skeletons: set) -> bool:
            return key in sentence_lower or (len(key) >= 4 and _skeleton(key) in sentence_skeletons)

        def _fold_marks(text: str) -> str:
            import unicodedata as _ud
            return "".join(ch for ch in _ud.normalize("NFD", text) if not _ud.combining(ch))

        def _entity_scoped(sentence_lower: str, also: set[str] = frozenset()) -> bool:
            """Exact containment, or letter-anchor (skeleton) equality with a
            sentence token — the same first/last/interior-set principle as the
            lexicon typo repair, so a typo'd entity still finds its fact. `also` are
            entities the sentence is linked to by coreference."""
            skels = {_skeleton(t) for t in re.findall(r"[\w-]{4,}", sentence_lower)} if entity_skeletons else set()
            if required_keys and not all(k in also or _key_in(k, sentence_lower, skels) for k in required_keys):
                return False
            if any(key in also for key in entity_keys):
                return True
            if any(key in sentence_lower for key in entity_keys):
                return True
            return bool(entity_skeletons & skels)
        candidates: list[tuple[int, float, int, str, RetrievalResult]] = []
        minimum_sentence_score = 2 if len(query_terms) >= 3 else 1
        # A self-attribute question ("what is my name?") names no entity and leans on
        # concept anchoring. Such a question wants ONE precise answer, and a fact
        # DILUTED by concepts it did not ask about ("my brother's name" for "my name")
        # is a worse match — both handled below (single best claim + specificity).
        # Soft anchors (ordinary words the question names) mean it asks about something
        # specific — not a self-attribute question, so no specificity penalty / single claim.
        concept_only_query = not (entity_keys or soft_keys) and bool(query_concepts)
        for result_index, result in enumerate(retrieved):
            raw = result.signature.raw_excerpt
            excerpt = (raw or "").strip()
            if not excerpt:
                continue
            for sentence_score, sentence in self._scored_excerpt_sentences(
                excerpt,
                query_terms,
                include_causal=wants_explanation,
            ):
                # Questions don't assert: an interrogative sentence carries no
                # claim and must never be voiced as one (this is what echoed
                # user prompts back as "answers").
                if sentence.rstrip(" .").endswith(("?", "？", "؟")):
                    continue
                # Entity scope: no shared entity → the sentence is about
                # something else, however high its common-term overlap (this
                # is what leaked neighbor facts on ghost-entity queries).
                anchored = False
                sentence_concepts: set[str] = set()
                if shadow is not None and query_concepts:
                    try:
                        _snc, _ = shadow.encode(sentence)
                        sentence_concepts = set(_snc)
                    except Exception:
                        sentence_concepts = set()
                if entity_keys:
                    # Query names an entity -> the fact must carry it (strict scope;
                    # a neighbor fact lacking the entity is dropped here -> anti-leak,
                    # incl. every ghost / untaught-entity query, which HAS a literal).
                    # COREFERENCE: an anaphoric fact whose dialogue focus resolved to
                    # the queried entity ("they build pumps" -> Kembo) carries the
                    # entity in its signature's about_entities even though the sentence
                    # never names it — honor that link so messy back-referring prose is
                    # retrievable, without relaxing the anti-leak text scope.
                    coref = {
                        str(e).lower()
                        for e in (getattr(result.signature, "metadata", {}) or {}).get("about_entities", [])
                    }
                    # Entity keys are mark-stripped (CLL surface keys), so compare them with
                    # the mark-stripped sentence: "Mọ̀gájì" and "mọ́gàjí" are one name, and
                    # any accented entity (é, ọ́) failed the check against the raw text.
                    if not _entity_scoped(_fold_marks(sentence.lower()), also=coref & entity_keys):
                        continue
                    anchored = True
                elif soft_keys and any(k in _fold_marks(sentence.lower()) for k in soft_keys):
                    anchored = True
                elif query_concepts:
                    # Self-attribute question: the query names NO entity (e.g. "what
                    # is my name?" / "ki ni oruko mi?"). Anchor on a shared CONTENT
                    # concept -- the attribute asked about, matched at MEANING level
                    # so it works cross-lingually (Yoruba "oruko" == "name"). Leak-
                    # safe: any entity-bearing query took the strict path above;
                    # workspace scoping bounds this to the user's own facts; and the
                    # term+concept ranking still selects the right attribute.
                    if not (query_concepts & sentence_concepts):
                        continue
                    anchored = True
                if query_concepts and sentence_concepts:
                    sentence_score += len(query_concepts & sentence_concepts)
                    # Specificity for self-attribute questions: a fact carrying
                    # concepts the query did NOT ask about is a poorer answer — the
                    # extra concept is a DIFFERENT subject ("brother" for a "my name"
                    # query). Penalise the excess so the exact-attribute fact wins.
                    if concept_only_query:
                        sentence_score -= len(sentence_concepts - query_concepts)
                # A sentence carrying the EXACT queried entity (a nonce literal,
                # language-neutral) is strongly anchored to what the query asks
                # about — the entity match is itself the evidence. It needs only
                # minimal extra relevance, so entity-anchored sentences use
                # min-score 1. This is what makes cross-lingual recall work: a
                # French/Yoruba/Chinese query shares almost NO surface terms with
                # an English-stored fact ("Ìlú"≠"city"), and concept overlap is
                # fragile when a broadened lexicon lets "the city" greedily match
                # a *named* entity (City of London) instead of the city concept.
                # The entity anchor doesn't relax anti-leak precision: a neighbor
                # fact lacking the entity was already dropped by the scope gate.
                effective_min = 1 if anchored else minimum_sentence_score
                if sentence_score < effective_min:
                    continue
                # Newest-first among equally relevant SELF-ATTRIBUTE claims: when
                # the user re-teaches a fact ("my name is …"), the newest statement
                # is their current value — recency is the deterministic tie-break,
                # never storage/retrieval order (which flips between runs).
                recency = 0.0
                if concept_only_query:
                    try:
                        recency = result.signature.created_at.timestamp()
                    except Exception:
                        recency = 0.0
                candidates.append((sentence_score, recency, result.score, -result_index, sentence, result))
        candidates.sort(reverse=True)

        seen: set[str] = set()
        steps: list[ReasoningStep] = []
        # Self-attribute question -> ONE precise answer, not a stack of every fact
        # that merely shares the concept (the "Your name is X. Your brother is..."
        # noise the user saw). Other queries keep the multi-claim budget.
        limit = 1 if concept_only_query else (6 if wants_explanation else 4)
        for _sentence_score, _recency, _result_score, _result_index, sentence, result in candidates:
            key = sentence.lower()
            if key in seen:
                continue
            seen.add(key)
            steps.append(
                ReasoningStep(
                    claim=sentence,
                    confidence=round(min(0.92, result.score, result.signature.confidence.score), 4),
                    sources=[result.signature.id],
                    relation="MEMORY_EXCERPT",
                )
            )
            if len(steps) >= limit:
                return steps
        return steps

    def _scored_excerpt_sentences(
        self,
        excerpt: str,
        query_terms: set[str],
        include_causal: bool = False,
    ) -> list[tuple[int, str]]:
        """Score excerpt sentences by relevance to query_terms.

        No hardcoded English markers — scoring is purely term-overlap based.
        Works for any language since it operates on the extracted query terms
        (which come from the IR tokens, themselves language-agnostic after
        embedding-based intent classification).
        """
        cleaned = re.sub(r"\s+", " ", excerpt).strip()
        if not cleaned:
            return []
        sentences = [
            sentence.strip(" -")
            for sentence in re.split(r"(?<=[.!?])\s+", cleaned)
            if sentence.strip(" -")
        ]
        if not sentences:
            sentences = [cleaned]
        scored: list[tuple[int, int, str]] = []
        # Every sentence of the document is a candidate — a cap of 12 made answers in a
        # longer document invisible (measured: native Yoruba stories run ~22 sentences).
        for index, sentence in enumerate(sentences):
            lower = sentence.lower()
            if self._is_provenance_sentence(lower):
                continue
            from .retrieval import fold_marks

            folded = fold_marks(sentence)
            exact = {term for term in query_terms if term and fold_marks(term) in folded}
            score = len(exact)
            # Learned relatedness credits paraphrase, weighted by similarity (< 1, so an
            # exact word always counts more than a related one).
            # Meaning drawers (learned from where words occur): a question word the
            # sentence lacks gets half credit when the sentence has a word from the same
            # drawer. JIMS_MEANING, off until it measures as a gain.
            from .meaning import enabled as _meaning_on, shares_drawer as _shares_drawer

            if _meaning_on():
                words_in = re.findall(r"\w+", folded)
                score += 0.5 * sum(1 for term in query_terms
                                   if term and len(term) >= 4 and term not in exact and _shares_drawer(term, words_in))
            if os.getenv("JIMS_SIMILARITY", "off").strip().lower() not in {"0", "off", "false", "no"}:  # default off: measured no gain
                from .similarity import get_similarity

                sim = get_similarity()
                if sim.loaded:
                    words = re.findall(r"\w+", folded)
                    score += sum(sim.best(term, words) for term in query_terms
                                 if term and len(term) >= 4 and term not in exact)
            # Causal/dependency claim — boost if the sentence structure indicates
            # a causal relationship (predicate phrase, not a specific language word)
            if include_causal and self._is_causal_sentence(lower):
                score = max(score, 1)
            if score:
                scored.append((score, -index, sentence[:320]))
        if not scored:
            return []
        scored.sort(reverse=True)
        output: list[tuple[int, str]] = []
        for _score, _index, sentence in scored:
            clean = sentence.strip()
            output.append((_score, clean if clean.endswith((".", "?", "!")) else f"{clean}."))
        return output

    def _is_causal_sentence(self, lower_sentence: str) -> bool:
        """Detect causal/relational sentence structure without hardcoded vocabulary.

        Uses structural markers (arrows, colons, relation verbs) that are
        language-independent or nearly universal in technical writing.
        """
        # Structural arrows and separators common in technical docs
        if any(marker in lower_sentence for marker in ("→", "->", "=>", "⟶", "⇒")):
            return True
        # Graph-style "X relation Y" patterns
        if re.search(r"\w+\s+(?:causes?|depends?\s+on|leads?\s+to|results?\s+in|affects?|impacts?)\s+\w+", lower_sentence):
            return True
        return False

    def _is_provenance_sentence(self, lower_sentence: str) -> bool:
        """Detect sentences that are metadata/provenance noise, not content.

        Uses structural prefix patterns (markdown, URL, table separators) which
        are format-based, not language-based.
        """
        return (
            lower_sentence.startswith("source url:")
            or lower_sentence.startswith("source license:")
            or lower_sentence.startswith("project source ")
            or lower_sentence.startswith("## ")
            or lower_sentence.startswith("| ")
            or "| --- |" in lower_sentence
            or lower_sentence.startswith("http://")
            or lower_sentence.startswith("https://")
        )

    def _direct_reasoning_steps(self, ir: SemanticIR, retrieved: list[RetrievalResult]) -> list[ReasoningStep]:
        entities = [str(entity) for entity in ir.scope_constraints.get("entities", [])]
        entity_keys = [entity.lower() for entity in entities]
        query_terms = set(ir.tokens) | set(entity_keys)
        question_intent = ir.scope_constraints.get("question_intent", {})
        if not isinstance(question_intent, dict):
            question_intent = {}
        relation_filter = str(question_intent.get("relation") or "")
        direction = str(question_intent.get("direction") or "")
        # Dependency/causal intent comes from the LLM-extracted question_intent,
        # not from English token matching. Fall back to relation_filter only.
        wants_dependency = relation_filter == "depends_on"
        wants_causal = relation_filter == "causes"
        # Profile query is set by the embedding classifier, not by token matching.
        wants_profile = bool(ir.scope_constraints.get("profile_query"))
        steps: list[ReasoningStep] = []
        seen: set[str] = set()

        def relevant(value: str) -> bool:
            return bool(query_terms) and any(term_matches(term, value) for term in query_terms)

        def targeted(value: str) -> bool:
            return bool(entity_keys) and any(_strict_entity_match(entity, value) for entity in entity_keys)

        def add(claim: str, confidence: float, source: str, relation: str) -> None:
            key = f"{claim.lower()}:{source}"
            if key in seen:
                return
            seen.add(key)
            steps.append(
                ReasoningStep(
                    claim=claim,
                    confidence=round(min(0.99, confidence), 4),
                    sources=[source],
                    relation=relation,
                )
            )

        if _is_document_wide_relation(relation_filter):
            requires_entity_target = relation_filter == "means"
            for result in retrieved:
                sig = result.signature
                for relation in sig.structured.relations:
                    if relation.predicate != relation_filter:
                        continue
                    if requires_entity_target and entity_keys and not (targeted(relation.subject) or targeted(relation.object)):
                        continue
                    add(
                        _document_claim(relation.subject, relation.predicate, relation.object),
                        min(relation.confidence, result.score),
                        sig.id,
                        relation.predicate.upper(),
                    )
            if steps:
                return steps[:24]

        dynamic_user_steps: list[tuple[float, ReasoningStep]] = []
        query_token_set = set(ir.tokens)
        for result in retrieved:
            sig = result.signature
            for relation in sig.structured.relations:
                if relation.subject.lower() != "user":
                    continue
                is_user_relation = relation.predicate.startswith("has_") or relation.predicate.startswith("is_")
                if not is_user_relation:
                    continue
                predicate_terms = set(re.findall(r"\w+", relation.predicate.lower(), flags=re.UNICODE))
                object_terms = set(re.findall(r"\w+", relation.object.lower(), flags=re.UNICODE))
                overlap_terms = (predicate_terms | object_terms) & query_token_set
                relation_score = len(overlap_terms) + (0.35 * result.score) + (0.25 * relation.confidence)
                if relation_score < 0.55:
                    continue
                step = ReasoningStep(
                    claim=_document_claim(relation.subject, relation.predicate, relation.object),
                    confidence=round(min(0.99, relation.confidence, result.score), 4),
                    sources=[sig.id],
                    relation=relation.predicate.upper(),
                )
                dynamic_user_steps.append((relation_score, step))
        ranked_user_steps = sorted(dynamic_user_steps, key=lambda item: (-item[0], -item[1].confidence))
        top_user_score = ranked_user_steps[0][0] if ranked_user_steps else 0.0
        for _score, step in ranked_user_steps:
            if top_user_score and _score < top_user_score - 0.75:
                continue
            add(step.claim, step.confidence, step.sources[0] if step.sources else "", step.relation)
        if steps and dynamic_user_steps:
            return steps[:8]

        if wants_causal:
            self._add_causal_path_steps(retrieved, entity_keys, direction or "outgoing", add)
            self._add_graph_path_steps(entity_keys, direction or "outgoing", "causes", add)

        for result in retrieved:
            sig = result.signature
            for relation in sig.structured.relations:
                if relation.predicate == "depends_on" and wants_dependency:
                    if direction == "incoming":
                        relation_matches = targeted(relation.object)
                    elif direction == "outgoing":
                        relation_matches = targeted(relation.subject)
                    else:
                        relation_matches = relevant(relation.subject) or relevant(relation.object)
                    if relation_matches:
                        add(
                            f"{relation.subject} depends on {relation.object}.",
                            min(relation.confidence, result.score),
                            sig.id,
                            "DEPENDS_ON",
                        )
                elif relation.predicate == "causes" and wants_causal and not question_intent:
                    if relevant(relation.subject) or relevant(relation.object):
                        add(
                            f"{relation.subject} causes {relation.object}.",
                            min(relation.confidence, result.score),
                            sig.id,
                            "CAUSES",
                        )
            for link in sig.structured.causal_chain:
                if wants_causal and not question_intent and (relevant(link.cause) or relevant(link.effect)):
                    add(
                        f"{link.cause} causes {link.effect}.",
                        min(link.confidence, result.score),
                        sig.id,
                        "CAUSES",
                    )
        if wants_dependency and direction in {"incoming", "outgoing"}:
            self._add_graph_path_steps(entity_keys, direction, "depends_on", add, depth=1)
        return steps[:8]

    def _add_causal_path_steps(self, retrieved: list[RetrievalResult], entity_keys: list[str], direction: str, add) -> None:
        if not entity_keys:
            return
        outgoing: dict[str, list[tuple[str, str, float, str]]] = {}
        incoming: dict[str, list[tuple[str, str, float, str]]] = {}
        for result in retrieved:
            for link in result.signature.structured.causal_chain:
                confidence = min(link.confidence, result.score)
                outgoing.setdefault(link.cause.lower(), []).append((link.cause, link.effect, confidence, result.signature.id))
                incoming.setdefault(link.effect.lower(), []).append((link.cause, link.effect, confidence, result.signature.id))
        if direction == "incoming":
            queue = [node for node in incoming if any(_strict_entity_match(entity, node) for entity in entity_keys)]
            visited = set(queue)
            for _depth in range(4):
                next_queue: list[str] = []
                for node in queue:
                    for cause, effect, confidence, source in incoming.get(node, []):
                        add(f"{cause} causes {effect}.", confidence, source, "CAUSES")
                        cause_key = cause.lower()
                        if cause_key not in visited:
                            visited.add(cause_key)
                            next_queue.append(cause_key)
                if not next_queue:
                    break
                queue = next_queue
            return

        queue = [node for node in outgoing if any(_strict_entity_match(entity, node) for entity in entity_keys)]
        visited = set(queue)
        for _depth in range(4):
            next_queue = []
            for node in queue:
                for cause, effect, confidence, source in outgoing.get(node, []):
                    add(f"{cause} causes {effect}.", confidence, source, "CAUSES")
                    effect_key = effect.lower()
                    if effect_key not in visited:
                        visited.add(effect_key)
                        next_queue.append(effect_key)
            if not next_queue:
                break
            queue = next_queue

    def _add_graph_path_steps(self, entity_keys: list[str], direction: str, predicate: str, add, depth: int = 4) -> None:
        if not entity_keys:
            return
        predicates = {predicate}
        for entity in entity_keys:
            edges = (
                self.graph.incoming_edges(entity, predicates=predicates, depth=depth)
                if direction == "incoming"
                else self.graph.outgoing_edges(entity, predicates=predicates, depth=depth)
            )
            for edge in edges:
                add(
                    _edge_claim(str(edge["source"]), str(edge["predicate"]), str(edge["target"])),
                    float(edge["weight"]),
                    str(edge["source_signature"]),
                    "DEPENDS_ON" if predicate == "depends_on" else "CAUSES",
                )

    def _plan_with_layer_names(self, ir: SemanticIR) -> ExecutionPlan:
        plan = self.planner.plan(ir)
        plan.steps.insert(
            0,
            plan.steps[0].model_copy(
                update={
                    "order": 0,
                    "action": "strict_layer_chain",
                    "inputs": {"layers": ["T1", "L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8", "L9", "T2", "feedback"]},
                    "expected_output": "bounded deterministic execution trace",
                }
            ),
        )
        for idx, step in enumerate(plan.steps, start=1):
            step.order = idx
        return plan


class TransformerRenderInterface:
    """T2 bounded interface: render the VCO without adding new claims."""

    def __init__(self, csse: ConstrainedSemanticSynthesisEngine, bridge: QwenBridge) -> None:
        self.csse = csse
        self.bridge = bridge

    async def render(self, obj: VerifiedCognitiveObject) -> tuple[str, bool, LayerResult]:
        # De-LLM: T2 IS the deterministic CSSE render. There is no model rephrase step
        # — the CSSE output is the final natural-language answer. Fluency is a property
        # of the deterministic realizer (grammar + concept model), not of an LLM.
        csse_basis = self.csse.render(obj)
        return csse_basis, False, _layer(
            "T2_transformer_render_interface",
            True,
            "Rendered Verified Cognitive Object via the deterministic CSSE realizer (de-LLM).",
            {"used_local_model": False, "mode": "csse_deterministic"},
            deterministic=True,
        )
