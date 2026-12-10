"""Explicit per-runtime bindings; every node is ordinary imported Python code."""

from uuid import uuid4
from src.agentic.config import AgenticConfig
from src.agentic.state import State
from src.agentic.schemas.outputs import (
    SCHEMAS,
    AnswerQualityAssessment,
    FaithfulnessAssessment,
    RAGAnswer,
    RouterDecision,
    V11RecoveryAssessment,
    V11SelectedAssessment,
    V12RecoveryAssessment,
    V12SpanAssessment,
)
from src.agentic.prompts import templates
import re
from src.agentic.tools.rag_adapter import RagAdapterNodes
from src.agentic.nodes.intent_router import IntentRouterNodes
from src.agentic.nodes.query_rewriter import QueryRewriterNodes
from src.agentic.nodes.answer_generator import AnswerGeneratorNodes
from src.agentic.utils.citations import CitationsNodes
from src.agentic.utils.evidence import EvidenceNodes
from src.agentic.utils.claim_validation import ClaimValidationNodes
from src.agentic.nodes.semantic_validator import SemanticValidatorNodes
from src.agentic.nodes.routing import RoutingNodes
from src.agentic.nodes.repair import RepairNodes
from src.agentic.nodes.quality_validator import QualityValidatorNodes
from src.agentic.nodes.final_response import FinalResponseNodes
from src.agentic.utils.metrics import MetricsNodes


FUNCTION_ALIASES = {
    '_v7_verify_claim_quote_anchors': '_verify_context_quote_anchors',
    '_v8_repair_answer_node': '_repair_answer_extractive',
    '_v9_repair_answer_node': '_repair_answer_actor_witness',
    '_v12_answer_catalogue': '_v15_answer_catalogue',
    '_v12_actor_recipient_problems': '_v13_actor_guard',
    '_v13_previous_catalogue': '_v12_original_answer_catalogue',
    '_v13_previous_actor_guard': '_v12_original_actor_recipient_problems',
    '_v13_previous_semantic_node': '_semantic_validation_answer_spans',
    '_v14_previous_repair_node': '_repair_answer_evidence_scope',
    '_v14_previous_semantic_node': '_semantic_validation_atomic_claims',
    '_v15_previous_answer_catalogue': '_v13_atomic_answer_catalogue',
    '_v15_previous_semantic_node': '_semantic_validation_duration',
    '_v15_previous_repair_node': '_repair_answer_bounded',
    '_previous_source_calendar_semantic_node': '_semantic_validation_claim_repair',
}


class AgentContext(
    RagAdapterNodes,
    IntentRouterNodes,
    QueryRewriterNodes,
    AnswerGeneratorNodes,
    CitationsNodes,
    EvidenceNodes,
    ClaimValidationNodes,
    SemanticValidatorNodes,
    RoutingNodes,
    RepairNodes,
    QualityValidatorNodes,
    FinalResponseNodes,
    MetricsNodes,
):
    """Own model bindings, tools and graph state without notebook globals."""

    def __init__(self, *, manager, rag, llm, book_id: str, config: AgenticConfig | None = None,
                 judge_llm=None):
        """Bind existing dependencies lazily when a runtime first needs its graph."""
        self.config = config or AgenticConfig()
        self.config.apply(self)
        self.manager, self.rag, self.SELECTED_BOOK_ID = manager, rag, book_id
        self.__name__ = "nateq_agent_context_" + uuid4().hex
        self.State = State
        for name, schema in SCHEMAS.items():
            setattr(self, name, schema)
        updates = {}
        if self.config.groq_model_name is not None:
            updates["model_name"] = self.config.groq_model_name
        if self.config.temperature is not None:
            updates["temperature"] = self.config.temperature
        self.llm = llm.model_copy(update=updates) if updates else llm
        # Semantic and quality judges may use another provider; generation never does.
        self.judge_llm = judge_llm if judge_llm is not None else self.llm
        if self.IDENTITY_QUOTE_CONFINEMENT:
            self.GENERATION_PROMPT = templates.GENERATION_PROMPT
        else:
            from src.generation.prompt import get_rag_system_instructions
            self.GENERATION_PROMPT = get_rag_system_instructions()
        self.QUALITY_JUDGE_PROMPT = templates.QUALITY_JUDGE_PROMPT
        self.REWRITER_PROMPT = templates.REWRITER_PROMPT
        self.ROUTER_PROMPT = templates.ROUTER_PROMPT
        self.SEMANTIC_VALIDATION_PROMPT = templates.SEMANTIC_VALIDATION_PROMPT
        self.V11_JUDGE_PROMPT = templates.V11_JUDGE_PROMPT
        self.V11_RECOVERY_PROMPT = templates.V11_RECOVERY_PROMPT
        self.V12_JUDGE_PROMPT = templates.V12_JUDGE_PROMPT
        self.V12_RECOVERY_PROMPT = templates.V12_RECOVERY_PROMPT
        self.structured_llm = self.llm.with_structured_output(
            RAGAnswer,
            method=self.config.structured_output_method,
            strict=self.config.structured_output_strict,
        )
        self.router_llm = self.llm.with_structured_output(
            RouterDecision,
            method=self.config.structured_output_method,
            strict=self.config.structured_output_strict,
        )
        self._NORMALIZED_FAST_REPLIES = {self._normalize_fast_text(key): reply for key, reply in self.FAST_CONVERSATIONAL_REPLIES.items()}
        if not 2000 <= self.SEMANTIC_JUDGE_MAX_TOKENS <= 3200:
            raise ValueError('NATEQ_SEMANTIC_OUTPUT_CAP must be between 2000 and 3200')
        self._semantic_judge_base = self.judge_llm.model_copy(
            update={
                'tags': self._role_tags('semantic_primary'),
                'max_tokens': self.SEMANTIC_JUDGE_MAX_TOKENS,
                'reasoning_effort': self.SEMANTIC_JUDGE_REASONING_EFFORT,
            },
        )
        self.semantic_llm = self._semantic_judge_base.with_structured_output(
            FaithfulnessAssessment,
            method=self.config.structured_output_method,
            strict=self.config.structured_output_strict,
        )
        self._semantic_rescue_base = self.judge_llm.model_copy(
            update={
                'tags': self._role_tags('semantic_rescue'),
                'max_tokens': self.SEMANTIC_JUDGE_RESCUE_MAX_TOKENS,
                'reasoning_effort': self.SEMANTIC_JUDGE_REASONING_EFFORT,
            },
        )
        self.semantic_rescue_llm = self._semantic_rescue_base.with_structured_output(
            FaithfulnessAssessment,
            method=self.config.structured_output_method,
            strict=self.config.structured_output_strict,
        )
        self._v11_primary_base = self.judge_llm.model_copy(
            update={
                'tags': self._role_tags('v11_primary'),
                'max_tokens': self.SEMANTIC_JUDGE_MAX_TOKENS,
                'reasoning_effort': self.SEMANTIC_JUDGE_REASONING_EFFORT,
            },
        )
        self._v11_recovery_base = self.judge_llm.model_copy(
            update={
                'tags': self._role_tags('v11_recovery'),
                'max_tokens': self.V11_RECOVERY_MAX_TOKENS,
                'reasoning_effort': self.SEMANTIC_JUDGE_REASONING_EFFORT,
            },
        )
        self.v11_judge_llm = self._v11_primary_base.with_structured_output(
            V11SelectedAssessment,
            method=self.config.structured_output_method,
            strict=self.config.structured_output_strict,
        )
        self.v11_recovery_llm = self._v11_recovery_base.with_structured_output(
            V11RecoveryAssessment,
            method=self.config.structured_output_method,
            strict=self.config.structured_output_strict,
        )
        self._v12_primary_base = self.judge_llm.model_copy(
            update={
                'tags': self._role_tags('v12_primary'),
                'max_tokens': self.SEMANTIC_JUDGE_MAX_TOKENS,
                'reasoning_effort': self.SEMANTIC_JUDGE_REASONING_EFFORT,
            },
        )
        self._v12_recovery_base = self.judge_llm.model_copy(
            update={
                'tags': self._role_tags('v12_recovery'),
                'max_tokens': self.V11_RECOVERY_MAX_TOKENS,
                'reasoning_effort': self.SEMANTIC_JUDGE_REASONING_EFFORT,
            },
        )
        self.v12_judge_llm = self._v12_primary_base.with_structured_output(
            V12SpanAssessment,
            method=self.config.structured_output_method,
            strict=self.config.structured_output_strict,
        )
        self.v12_recovery_llm = self._v12_recovery_base.with_structured_output(
            V12RecoveryAssessment,
            method=self.config.structured_output_method,
            strict=self.config.structured_output_strict,
        )
        self._V13_ACTION_CONJUNCTION = re.compile('\\s+(?=و(?:أرسل|ارسل|استولى|وزعه|وزّعه|عينه|عيّنه|استقبل|يستقبل|تلقى|تلقي|تربى|تربّى|ظهرت|وظهرت|وصفه|وصف|ساعد|عاد|طلب|منح|أعطى|اعطى|كتب|يكتب)\\b|(?:في|ضمن)\\s+(?:بيئة|ظروف|حالة)\\b|(?:بسبب|نتيجة|لأن|لأنه|حتى|حيث)\\b)')
        self._V13_PRIMARY_BOUNDARY = re.compile('\\[E\\d+\\]|[؛،.!؟](?=\\s|$)|\\n\\s*\\n')
        self._V15_NONFACTUAL_SPAN = re.compile('^(?:بحسب\\s+(?:الكتاب|المصدر|المصادر)|حسب\\s+(?:الكتاب|المصدر|المصادر)|وفق[ًاإا]*\\s+ل(?:لكتاب|لمصدر|لمصادر)|وفق[ًاإا]*\\s+ما\\s+(?:ورد|جاء)\\s+في\\s+(?:الكتاب|المصدر|المصادر))\\s*[,،:]?$')
        self._quality_judge_base = self.judge_llm.model_copy(
            update={
                'tags': self._role_tags('quality'),
                'max_tokens': self.QUALITY_JUDGE_MAX_TOKENS,
                'reasoning_effort': self.QUALITY_JUDGE_REASONING_EFFORT,
            },
        )
        self.quality_llm = self._quality_judge_base.with_structured_output(
            AnswerQualityAssessment,
            method=self.config.structured_output_method,
            strict=self.config.structured_output_strict,
        )
        from langchain_core.tools import tool
        self.search_lesson_material = tool(self.search_lesson_material)

    def _role_tags(self, role):
        """Keep the judge model's tags and add a role tag for token accounting."""
        return list(getattr(self.judge_llm, 'tags', None) or []) + ['nateq:' + role]

    source_faithfulness_contract = staticmethod(templates.source_faithfulness_contract)

    def __getattr__(self, name):
        """Expose captured legacy function aliases for compatible diagnostics only."""
        if name in FUNCTION_ALIASES:
            return getattr(self, FUNCTION_ALIASES[name])
        raise AttributeError(name)
