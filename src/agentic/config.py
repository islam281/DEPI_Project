"""Central Agentic settings; environment is read on construction, never for secrets."""

from dataclasses import dataclass, field
import os


def _entity_retrieval_enabled() -> bool:
    """Entity-focused retrieval for "who is X" questions; on unless set to 0/false/off."""
    return os.environ.get("NATEQ_ENTITY_RETRIEVAL", "1").strip().lower() not in {"0", "false", "off", "no"}


def _entity_book_topic_enabled() -> bool:
    """Running-header filter and introduction search for a book's own subject; on by default."""
    return os.environ.get("NATEQ_ENTITY_BOOK_TOPIC", "1").strip().lower() not in {"0", "false", "off", "no"}


def _semantic_cap() -> int:
    """Read the existing optional semantic output limit without creating a client."""
    return int(os.environ.get("NATEQ_SEMANTIC_OUTPUT_CAP", "3200"))


@dataclass(frozen=True)
class AgenticConfig:
    """Preserve current model bindings, repair bounds and validation defaults."""

    groq_model_name: str | None = None
    temperature: float | None = None
    structured_output_method: str = "json_schema"
    structured_output_strict: bool = True
    recursion_limit: int = 25
    start: str = '__start__'
    end: str = '__end__'
    fast_path_enabled: bool = True
    fast_conversational_replies: dict[str, str] = field(
        default_factory=lambda: {
            'السلام عليكم': 'وعليكم السلام! اسألني عن الدرس.',
            'اهلا': 'أهلًا بيك! تحب تسأل عن إيه في الدرس؟',
            'مرحبا': 'مرحبًا! اسألني عن الدرس.',
            'صباح الخير': 'صباح النور! اسألني عن الدرس.',
            'مساء الخير': 'مساء النور! اسألني عن الدرس.',
            'hi': 'أهلًا! اسألني عن الدرس.',
            'hello': 'أهلًا! اسألني عن الدرس.',
            'شكرا': 'العفو! لو عندك سؤال تاني عن الدرس اسألني.',
            'شكرا جدا': 'العفو! لو عندك سؤال تاني عن الدرس اسألني.',
            'متشكر': 'العفو! لو عندك سؤال تاني عن الدرس اسألني.',
            'متشكر جدا': 'العفو! لو عندك سؤال تاني عن الدرس اسألني.',
            'شكرا ليك': 'العفو! لو عندك سؤال تاني عن الدرس اسألني.',
            'thanks': 'العفو! لو عندك سؤال تاني عن الدرس اسألني.',
            'thank you': 'العفو! لو عندك سؤال تاني عن الدرس اسألني.',
            'مين انت': 'أنا ناطق (NATEQ)، مساعد تعليمي بجيب عن أسئلة الدرس من المصادر المعتمدة.',
            'من انت': 'أنا ناطق (NATEQ)، مساعد تعليمي بجيب عن أسئلة الدرس من المصادر المعتمدة.',
        }
    )
    semantic_judge_max_tokens: int = field(default_factory=_semantic_cap)
    semantic_judge_reasoning_effort: str = 'low'
    semantic_judge_truncation_retry: bool = False
    semantic_judge_rescue_max_tokens: int = 3800
    semantic_evidence_mode: str = 'full'
    semantic_compact_chars_per_source: int = 950
    semantic_fallback_to_full: bool = True
    min_grounding_quote_chars: int = 16
    max_grounding_quote_chars: int = 400
    semantic_429_max_retries: int = 0
    semantic_max_retry_wait_seconds: float = 120.0
    semantic_claim_extraction_retries: int = 1
    grounding_repair_enabled: bool = True
    # Legacy exact-quotation experiments are opt-in; production judges meaning.
    identity_quote_confinement: bool = False
    # "Who is X": rank only children that name X (agentic_eval.entity_retrieval).
    entity_retrieval: bool = field(default_factory=_entity_retrieval_enabled)
    # Within that path: ignore running headers and add the subject's introduction pages.
    entity_book_topic: bool = field(default_factory=_entity_book_topic_enabled)
    max_grounding_repair_attempts: int = 1
    max_repair_quotes: int = 3
    repair_429_max_retries: int = 0
    min_v7_short_quote_chars: int = 8
    v7_quote_context_side_chars: int = 85
    v11_evidence_span_chars: int = 310
    v11_evidence_overlap_chars: int = 70
    v11_max_ids_per_claim: int = 3
    v11_json_recovery_enabled: bool = True
    v11_recovery_max_tokens: int = 3800
    v12_answer_max_span_chars: int = 440
    v12_max_evidence_ids_per_span: int = 3
    v12_json_recovery_enabled: bool = True
    v12_mapping_recheck_enabled: bool = True
    v13_max_atomic_spans: int = 18
    v13_max_atomic_chars: int = 360
    v13_strict_atomic_limit: bool = True
    v14_max_repair_chars: int = 460
    v14_max_repair_atomic_spans: int = 12
    v14_enable_duration_detail_guard: bool = True
    v15_filter_discourse_prefaces: bool = True
    v15_enable_baalbek_actor_repair: bool = True
    quality_check_scope: str = 'all'
    quality_judge_max_tokens: int = 1000
    quality_judge_reasoning_effort: str = 'low'
    quality_allow_partial_with_notice: bool = True
    quality_429_max_retries: int = 0
    quality_max_retry_wait_seconds: float = 90.0

    def __post_init__(self) -> None:
        """Reject retry or limit settings that would change the safe baseline policy."""
        if not 2000 <= self.semantic_judge_max_tokens <= 3200:
            raise ValueError("NATEQ_SEMANTIC_OUTPUT_CAP must be between 2000 and 3200")
        if type(self.identity_quote_confinement) is not bool:
            raise ValueError("identity_quote_confinement must be a boolean")
        if type(self.entity_retrieval) is not bool:
            raise ValueError("entity_retrieval must be a boolean")
        if type(self.entity_book_topic) is not bool:
            raise ValueError("entity_book_topic must be a boolean")
        if self.semantic_429_max_retries or self.quality_429_max_retries or self.repair_429_max_retries:
            raise ValueError("Provider quota retries must remain disabled")
        if not 0 <= self.max_grounding_repair_attempts <= 1 or self.recursion_limit < 1:
            raise ValueError("Invalid Agentic repair or recursion limit")
        if self.structured_output_method != "json_schema" or self.structured_output_strict is not True:
            raise ValueError("Preserve strict json_schema outputs")

    def apply(self, context) -> None:
        """Copy mutable settings and expose original constant names for node parity."""
        from copy import deepcopy
        context.START = deepcopy(self.start)
        context.END = deepcopy(self.end)
        context.FAST_PATH_ENABLED = deepcopy(self.fast_path_enabled)
        context.FAST_CONVERSATIONAL_REPLIES = deepcopy(self.fast_conversational_replies)
        context.SEMANTIC_JUDGE_MAX_TOKENS = deepcopy(self.semantic_judge_max_tokens)
        context.SEMANTIC_JUDGE_REASONING_EFFORT = deepcopy(self.semantic_judge_reasoning_effort)
        context.SEMANTIC_JUDGE_TRUNCATION_RETRY = deepcopy(self.semantic_judge_truncation_retry)
        context.SEMANTIC_JUDGE_RESCUE_MAX_TOKENS = deepcopy(self.semantic_judge_rescue_max_tokens)
        context.SEMANTIC_EVIDENCE_MODE = deepcopy(self.semantic_evidence_mode)
        context.SEMANTIC_COMPACT_CHARS_PER_SOURCE = deepcopy(self.semantic_compact_chars_per_source)
        context.SEMANTIC_FALLBACK_TO_FULL = deepcopy(self.semantic_fallback_to_full)
        context.MIN_GROUNDING_QUOTE_CHARS = deepcopy(self.min_grounding_quote_chars)
        context.MAX_GROUNDING_QUOTE_CHARS = deepcopy(self.max_grounding_quote_chars)
        context.SEMANTIC_429_MAX_RETRIES = deepcopy(self.semantic_429_max_retries)
        context.SEMANTIC_MAX_RETRY_WAIT_SECONDS = deepcopy(self.semantic_max_retry_wait_seconds)
        context.SEMANTIC_CLAIM_EXTRACTION_RETRIES = deepcopy(self.semantic_claim_extraction_retries)
        context.GROUNDING_REPAIR_ENABLED = deepcopy(self.grounding_repair_enabled)
        context.IDENTITY_QUOTE_CONFINEMENT = deepcopy(self.identity_quote_confinement)
        context.ENTITY_RETRIEVAL = deepcopy(self.entity_retrieval)
        context.ENTITY_BOOK_TOPIC = deepcopy(self.entity_book_topic)
        context.MAX_GROUNDING_REPAIR_ATTEMPTS = deepcopy(self.max_grounding_repair_attempts)
        context.MAX_REPAIR_QUOTES = deepcopy(self.max_repair_quotes)
        context.REPAIR_429_MAX_RETRIES = deepcopy(self.repair_429_max_retries)
        context.MIN_V7_SHORT_QUOTE_CHARS = deepcopy(self.min_v7_short_quote_chars)
        context.V7_QUOTE_CONTEXT_SIDE_CHARS = deepcopy(self.v7_quote_context_side_chars)
        context.V11_EVIDENCE_SPAN_CHARS = deepcopy(self.v11_evidence_span_chars)
        context.V11_EVIDENCE_OVERLAP_CHARS = deepcopy(self.v11_evidence_overlap_chars)
        context.V11_MAX_IDS_PER_CLAIM = deepcopy(self.v11_max_ids_per_claim)
        context.V11_JSON_RECOVERY_ENABLED = deepcopy(self.v11_json_recovery_enabled)
        context.V11_RECOVERY_MAX_TOKENS = deepcopy(self.v11_recovery_max_tokens)
        context.V12_ANSWER_MAX_SPAN_CHARS = deepcopy(self.v12_answer_max_span_chars)
        context.V12_MAX_EVIDENCE_IDS_PER_SPAN = deepcopy(self.v12_max_evidence_ids_per_span)
        context.V12_JSON_RECOVERY_ENABLED = deepcopy(self.v12_json_recovery_enabled)
        context.V12_MAPPING_RECHECK_ENABLED = deepcopy(self.v12_mapping_recheck_enabled)
        context.V13_MAX_ATOMIC_SPANS = deepcopy(self.v13_max_atomic_spans)
        context.V13_MAX_ATOMIC_CHARS = deepcopy(self.v13_max_atomic_chars)
        context.V13_STRICT_ATOMIC_LIMIT = deepcopy(self.v13_strict_atomic_limit)
        context.V14_MAX_REPAIR_CHARS = deepcopy(self.v14_max_repair_chars)
        context.V14_MAX_REPAIR_ATOMIC_SPANS = deepcopy(self.v14_max_repair_atomic_spans)
        context.V14_ENABLE_DURATION_DETAIL_GUARD = deepcopy(self.v14_enable_duration_detail_guard)
        context.V15_FILTER_DISCOURSE_PREFACES = deepcopy(self.v15_filter_discourse_prefaces)
        context.V15_ENABLE_BAALBEK_ACTOR_REPAIR = deepcopy(self.v15_enable_baalbek_actor_repair)
        context.QUALITY_CHECK_SCOPE = deepcopy(self.quality_check_scope)
        context.QUALITY_JUDGE_MAX_TOKENS = deepcopy(self.quality_judge_max_tokens)
        context.QUALITY_JUDGE_REASONING_EFFORT = deepcopy(self.quality_judge_reasoning_effort)
        context.QUALITY_ALLOW_PARTIAL_WITH_NOTICE = deepcopy(self.quality_allow_partial_with_notice)
        context.QUALITY_429_MAX_RETRIES = deepcopy(self.quality_429_max_retries)
        context.QUALITY_MAX_RETRY_WAIT_SECONDS = deepcopy(self.quality_max_retry_wait_seconds)
