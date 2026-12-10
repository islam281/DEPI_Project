"""Original structured output schemas; preserve their JSON-schema metadata."""

from pydantic import BaseModel, ConfigDict, Field
from typing import Literal

class RAGAnswer(BaseModel):
    model_config = ConfigDict(extra='forbid')
    answer: str = Field(description='Arabic answer grounded in retrieved evidence')
    status: Literal['answered', 'insufficient_evidence']
    citations: list[str] = Field(description='References such as E1, E2')

class RouterDecision(BaseModel):
    model_config = ConfigDict(extra='forbid')
    intent: Literal['lesson', 'conversational', 'out_of_scope'] = Field(description='The route for this user turn')
    reason: str = Field(description='One concise reason for the decision')

class EvidenceQuote(BaseModel):
    model_config = ConfigDict(extra='forbid')
    reference: str = Field(description='One cited reference: E1, E2, ...')
    quote: str = Field(description='Exact short contiguous quote copied from that reference')

class ClaimAssessment(BaseModel):
    model_config = ConfigDict(extra='forbid')
    claim: str = Field(description='One factual assertion in the candidate answer')
    answer_quote: str = Field(description='EXACT contiguous substring copied from the candidate answer (not the question/evidence) which explicitly makes this claim')
    verdict: Literal['supported', 'unsupported', 'uncertain']
    evidence_refs: list[str] = Field(description='Only cited refs that entail this claim; [] otherwise')
    evidence_quotes: list[EvidenceQuote] = Field(description='One brief authentic quote per supported claim; [] otherwise')

class FaithfulnessAssessment(BaseModel):
    model_config = ConfigDict(extra='forbid')
    verdict: Literal['supported', 'unsupported', 'uncertain']
    claims: list[ClaimAssessment]

class V11SelectedClaim(BaseModel):
    model_config = ConfigDict(extra='forbid')
    claim: str = Field(description='One factual claim explicitly asserted by the answer')
    answer_quote: str = Field(description='One EXACT contiguous span from CANDIDATE ANSWER')
    verdict: Literal['supported', 'unsupported', 'uncertain']
    evidence_ids: list[str] = Field(description='Existing span IDs only; [] if not supported')

class V11SelectedAssessment(BaseModel):
    model_config = ConfigDict(extra='forbid')
    verdict: Literal['supported', 'unsupported', 'uncertain']
    claims: list[V11SelectedClaim]

class V11RecoveryClaim(BaseModel):
    model_config = ConfigDict(extra='forbid')
    answer_quote: str
    verdict: Literal['supported', 'unsupported', 'uncertain']
    evidence_id: str = Field(description='One listed evidence ID, or empty string')

class V11RecoveryAssessment(BaseModel):
    model_config = ConfigDict(extra='forbid')
    claims: list[V11RecoveryClaim]

class V12SpanDecision(BaseModel):
    model_config = ConfigDict(extra='forbid')
    answer_span_id: str = Field(description='One exact A-number ID from ANSWER SPANS')
    verdict: Literal['supported', 'unsupported', 'uncertain']
    evidence_ids: list[str] = Field(description='Existing E*:S* span IDs; [] unless supported')

class V12SpanAssessment(BaseModel):
    model_config = ConfigDict(extra='forbid')
    spans: list[V12SpanDecision]

class V12RecoveryDecision(BaseModel):
    model_config = ConfigDict(extra='forbid')
    answer_span_id: str
    verdict: Literal['supported', 'unsupported', 'uncertain']
    evidence_id: str = Field(description='One real E*:S* ID if supported; otherwise empty')

class V12RecoveryAssessment(BaseModel):
    model_config = ConfigDict(extra='forbid')
    spans: list[V12RecoveryDecision]

class AnswerQualityAssessment(BaseModel):
    model_config = ConfigDict(extra='forbid')
    relevance: Literal['relevant', 'irrelevant', 'uncertain']
    completeness: Literal['complete', 'partial', 'uncertain']
    missing_aspects: list[str] = Field(description='Only genuinely necessary unanswered aspects, at most 2')

SCHEMAS = {
    'RAGAnswer': RAGAnswer,
    'RouterDecision': RouterDecision,
    'EvidenceQuote': EvidenceQuote,
    'ClaimAssessment': ClaimAssessment,
    'FaithfulnessAssessment': FaithfulnessAssessment,
    'V11SelectedClaim': V11SelectedClaim,
    'V11SelectedAssessment': V11SelectedAssessment,
    'V11RecoveryClaim': V11RecoveryClaim,
    'V11RecoveryAssessment': V11RecoveryAssessment,
    'V12SpanDecision': V12SpanDecision,
    'V12SpanAssessment': V12SpanAssessment,
    'V12RecoveryDecision': V12RecoveryDecision,
    'V12RecoveryAssessment': V12RecoveryAssessment,
    'AnswerQualityAssessment': AnswerQualityAssessment,
}
