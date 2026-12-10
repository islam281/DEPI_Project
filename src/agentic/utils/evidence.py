"""Extracted v15 behavior; no notebook execution or client initialization."""

from langchain_core.messages import SystemMessage, HumanMessage
import re, unicodedata, time
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
from src.agentic.schemas.outputs import ClaimAssessment, EvidenceQuote, FaithfulnessAssessment, V11RecoveryAssessment, V11SelectedAssessment, V12RecoveryAssessment, V12SpanAssessment


class EvidenceNodes:
    'Existing v15 algorithms with explicit, per-agent runtime dependencies.'

    def _evidence_terms(self, text: str) -> set[str]:
        """Very lightweight lexical matching for extracting verbatim focus windows."""
        normalized = self._normalize_fast_text(text)
        stop = {"في", "من", "عن", "الى", "علي", "على", "هو", "هي", "كان", "كانت", "انه", "هذا", "هذه", "ذلك", "الذي", "التي", "متي", "متى", "اين", "أين"}
        return {token for token in normalized.split()
                if len(token) >= 3 and token not in stop}

    def _compact_cited_passage(self, text: str, question: str, answer: str,
                               max_chars: int = 950) -> tuple[str, bool]:
        """Extract up to two *verbatim* relevant windows; never synthesize evidence.

    If no lexical match is available, preserve the full passage to avoid
    silently dropping the only evidence. This heuristic needs evaluation.
    """
        if len(text) <= max_chars or max_chars < 600:
            return text, False

        answer_terms, question_terms = self._evidence_terms(answer), self._evidence_terms(question)
        if not answer_terms and not question_terms:
            return text, False

        window = max(250, min(440, (max_chars - 35) // 2))
        stride = max(80, window // 3)
        starts = list(range(0, len(text), stride))
        starts.append(max(0, len(text) - window))
        candidates = []
        for start in sorted(set(starts)):
            end = min(len(text), start + window)
            terms = self._evidence_terms(text[start:end])
            score = 3 * len(terms & answer_terms) + 2 * len(terms & question_terms)
            if score > 0:
                candidates.append((score, start, end))

        if not candidates:
            return text, False

        windows = []
        for _score, start, end in sorted(candidates, key=lambda v: (-v[0], v[1])):
            if all(end <= s + 30 or start >= e - 30 for s, e in windows):
                windows.append((start, end))
            if len(windows) == 2:
                break

        windows.sort()
        segments = [text[s:e] for s, e in windows]
        excerpt = "\n[... omitted from this citation excerpt ...]\n".join(segments)
        if len(excerpt) >= len(text):
            return text, False
        return excerpt, True

    def _normalize_anchor_text(self, text: str) -> str:
        'Preserve the existing v15 normalize anchor text behavior.'
        text = unicodedata.normalize("NFKC", str(text or ""))
        text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn" and ch != "ـ")
        text = " ".join(text.split())
        return text

    def _suspected_dispatch_vs_travel(self, claim_text: str, quote_text: str) -> bool:
        """Conservative lexical flag: sending an army != personally traveling/leading it.

    This catches a known Arabic agency-confusion pattern; NOT an Arabic parser.
    It may reject valid complex statements; those should receive human review.
    """
        claim_words = set(re.findall(r"\w+", self._normalize_anchor_text(claim_text)))
        quote_words = set(re.findall(r"\w+", self._normalize_anchor_text(quote_text)))
        person_movement = {"سافر", "ذهب", "سار", "توجه", "رافق", "قاد"}
        troop_dispatch = {"سير", "أرسل", "ارسل", "بعث"}
        military_words = {"عسكرا", "عسكر", "جيشا", "جيش", "جند", "قوات"}
        return bool(claim_words & person_movement and quote_words & troop_dispatch
                    and quote_words & military_words and not quote_words & person_movement)

    def _verify_original_quote_anchors(self, assessment, source_by_ref: dict, cited_refs: set[str]):
        """Check every claimed excerpt is truly present in the named retrieved source.

    Returns (consistent, problems, validated_quotes_for_claim), where the last
    element is a dict keyed by integer claim index. This cannot establish entailment.
    """
        problems: list[str] = []
        valid_by_claim: dict[int, list[dict]] = {}
        if not assessment.claims:
            problems.append("no_atomic_claims")

        for index, claim in enumerate(assessment.claims):
            refs = list(claim.evidence_refs or [])
            quotes = list(claim.evidence_quotes or [])
            validated = []
            if claim.verdict != "supported":
                if refs or quotes:
                    problems.append(f"claim_{index}_non_supported_has_evidence")
                valid_by_claim[index] = []
                continue
            if not refs or not quotes:
                problems.append(f"claim_{index}_missing_quote_or_reference")
            if set(refs) - cited_refs:
                problems.append(f"claim_{index}_uncited_reference")
            for j, quote_item in enumerate(quotes):
                ref = quote_item.reference
                quote = quote_item.quote
                if ref not in refs or ref not in cited_refs or ref not in source_by_ref:
                    problems.append(f"claim_{index}_quote_{j}_unknown_reference")
                    continue
                normalized_quote = self._normalize_anchor_text(quote)
                if (len(normalized_quote) < self.MIN_GROUNDING_QUOTE_CHARS
                        or len(normalized_quote) > self.MAX_GROUNDING_QUOTE_CHARS):
                    problems.append(f"claim_{index}_quote_{j}_invalid_length")
                    continue
                # Require a CONTIGUOUS excerpt; quote cannot stitch distant sentences.
                if normalized_quote not in self._normalize_anchor_text(source_by_ref[ref].get("content", "")):
                    problems.append(f"claim_{index}_quote_{j}_not_in_source")
                    continue
                validated.append({"reference": ref, "quote": str(quote).strip()})
                if self._suspected_dispatch_vs_travel(claim.claim, quote):
                    problems.append(f"claim_{index}_suspected_sender_traveler_confusion")
            if not validated:
                problems.append(f"claim_{index}_no_valid_source_quote")
            valid_by_claim[index] = validated

        # Check judge's own claimed summary agrees with the individual claim verdicts.
        verdicts = {c.verdict for c in assessment.claims}
        expected = ("unsupported" if "unsupported" in verdicts else
                    "uncertain" if "uncertain" in verdicts or not verdicts else "supported")
        if assessment.verdict != expected:
            problems.append("overall_verdict_mismatch")
        return not problems, problems, valid_by_claim

    def _semantic_fully_supported(self, assessment, source_by_ref, cited_refs):
        'Preserve the existing v15 semantic fully supported behavior.'
        consistent, _, _ = self._verify_claim_quote_anchors(assessment, source_by_ref, cited_refs)
        return bool(consistent and assessment.verdict == "supported"
                    and all(c.verdict == "supported" for c in assessment.claims))

    def _is_rate_limit_error(self, exc) -> bool:
        'Preserve the existing v15 is rate limit error behavior.'
        response = getattr(exc, "response", None)
        status = getattr(exc, "status_code", None)
        if status is None:
            status = getattr(response, "status_code", None)
        return status == 429 or type(exc).__name__ == "RateLimitError"

    def _retry_wait_seconds(self, exc, attempt_number: int) -> tuple[float, str]:
        """Honor Retry-After first, then token reset header or a bounded backoff."""
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", {}) or {}
        retry_after = headers.get("retry-after")
        if retry_after:
            seconds = self._parse_duration_seconds(str(retry_after))
            if seconds is None:
                try:
                    stamp = parsedate_to_datetime(str(retry_after))
                    if stamp.tzinfo is None:
                        stamp = stamp.replace(tzinfo=timezone.utc)
                    seconds = max(0.0, (stamp - datetime.now(timezone.utc)).total_seconds())
                except (ValueError, TypeError, OverflowError):
                    pass
            if seconds is not None:
                return round(seconds + 0.5, 2), "retry-after"

        reset = headers.get("x-ratelimit-reset-tokens")
        if reset:
            seconds = self._parse_duration_seconds(str(reset))
            if seconds is not None:
                return round(seconds + 0.5, 2), "x-ratelimit-reset-tokens"

        # Some SDK errors include a wait duration only in their error message.
        message = str(exc)
        found = re.search(r"(?:try again in|retry after)\s+((?:(?:\d+(?:\.\d+)?)[hms])+|\d+(?:\.\d+)?\s*(?:seconds?|secs?|s))", message, re.I)
        if found:
            token = re.sub(r"\s*(seconds?|secs?)", "s", found.group(1).replace(" ", ""), flags=re.I)
            seconds = self._parse_duration_seconds(token)
            if seconds is not None:
                return round(seconds + 0.5, 2), "error_message"

        return min(30.0, float(2**(attempt_number+2))), "exponential_backoff"

    def _is_truncated_json_error(self, exc) -> bool:
        """Only the precise Groq output-budget failure, not arbitrary 400s."""
        response = getattr(exc, "response", None)
        status = getattr(exc, "status_code", getattr(response, "status_code", None))
        body = getattr(exc, "body", None)
        payload = body.get("error", body) if isinstance(body, dict) else {}
        code = str(payload.get("code", "")) if isinstance(payload, dict) else ""
        message = str(payload.get("message", "")) if isinstance(payload, dict) else str(exc)
        return (status == 400 and code == "json_validate_failed"
                and ("max completion tokens" in message.lower()
                     or "max_completion_tokens" in message.lower()))

    def _invoke_semantic_with_rate_retries(self, messages, retry_stats: dict):
        """Retry 429 using provider wait; optional ONE truncation rescue only.

    Never resend a whole graph turn or retry unsupported claims.
    """
        allowed_429 = max(0, int(self.SEMANTIC_429_MAX_RETRIES))
        limit_429_count = 0
        rescued = False
        retry_stats.setdefault("structured_output_truncation_retry", 0)
        while True:
            retry_stats["judge_attempts"] += 1
            active_llm = self.semantic_rescue_llm if rescued else self.semantic_llm
            try:
                result = active_llm.invoke(messages)
                retry_stats["judge_calls_completed"] += 1
                return result
            except Exception as exc:
                retry_stats["last_error_type"] = type(exc).__name__
                if (self.SEMANTIC_JUDGE_TRUNCATION_RETRY and not rescued
                        and self._is_truncated_json_error(exc)):
                    rescued = True
                    retry_stats["structured_output_truncation_retry"] += 1
                    continue
                if self._is_rate_limit_error(exc) and limit_429_count < allowed_429:
                    limit_429_count += 1
                    wait, source = self._retry_wait_seconds(exc, limit_429_count)
                    if wait > self.SEMANTIC_MAX_RETRY_WAIT_SECONDS:
                        retry_stats["retry_aborted_long_wait"] = True
                        raise
                    retry_stats["rate_limit_retries"] += 1
                    retry_stats["retry_wait_seconds"] += wait
                    retry_stats["retry_wait_sources"].append(source)
                    time.sleep(wait)
                    continue
                raise

    def _safe_model_error_info(self, exc) -> dict:
        """Keep only a brief diagnostic; never expose API keys or entire model outputs."""
        response = getattr(exc, "response", None)
        status_code = getattr(exc, "status_code", None)
        if status_code is None:
            status_code = getattr(response, "status_code", None)
        body = getattr(exc, "body", None)
        if isinstance(body, dict):
            error_info = body.get("error", body)
            if not isinstance(error_info, dict):
                error_info = {}
        else:
            error_info = {}
        error_code = str(error_info.get("code") or "")[:100]
        message = str(error_info.get("message") or str(exc))
        # Structured-output BadRequestError may contain an entire failed generation.
        # Do not persist that payload in a CSV or evaluation log.
        for boundary in ("failed_generation", "Failed generation", "failed generation"):
            if boundary in message:
                message = message.split(boundary)[0] + boundary + " [payload omitted]"
        message = re.sub(r"(?i)gsk_[A-Za-z0-9_-]+", "[GROQ_KEY_REDACTED]", message)
        message = re.sub(r"(?i)bearer\s+[A-Za-z0-9_.-]+", "Bearer [REDACTED]", message)
        message = " ".join(message.split())[:350]
        category = ("structured_generation_error"
                    if "failed_generation" in str(exc).lower()
                    else "provider_bad_request" if status_code == 400 else "provider_error")
        return {"error_status_code": status_code, "provider_error_code": error_code,
                "error_category": category, "error_message_excerpt": message}

    def _v10_birth_asserted(self, text: str) -> bool:
        """Narrow Arabic birth predicate. «ولده» (his son) is NOT «وُلد» (was born)."""
        normalized = self._normalize_anchor_text(text)
        return bool(re.search(
            r"(?<![\u0621-\u064a])(?:ولد|مولد|مولده|ولاده|ولادته)(?![\u0621-\u064a])",
            normalized,
        ))

    def _v10_claim_answer_anchors(self, assessment, candidate_answer: str):
        """Check that every judge claim identifies a real span in the candidate.

    A present span alone is not entailment proof. Birth/action guards catch
    specific unsupported transformations; everything else remains the judge's
    responsibility, subject to separate cited-source verification.
    """
        problems = []
        answer = str(candidate_answer or "")
        if not getattr(assessment, "claims", None):
            problems.append("no_claims_extracted")
        for i, claim in enumerate(getattr(assessment, "claims", []) or []):
            quote = str(getattr(claim, "answer_quote", "") or "").strip()
            claim_text = str(getattr(claim, "claim", "") or "")
            if not quote:
                problems.append(f"claim_{i}_missing_answer_quote")
                continue
            if quote not in answer:
                problems.append(f"claim_{i}_answer_quote_not_in_answer")
                continue
            if len(self._normalize_anchor_text(quote)) < 8:
                problems.append(f"claim_{i}_answer_quote_too_short")
            if self._v10_birth_asserted(claim_text) and not self._v10_birth_asserted(quote):
                problems.append(f"claim_{i}_birth_not_asserted_in_answer_span")
            if self._suspected_dispatch_vs_travel(claim_text, quote):
                problems.append(f"claim_{i}_actor_action_mismatch_with_answer_span")
        return not problems, problems

    def _v7_normalized_with_offsets(self, text: str):
        """NFKC + remove diacritics + collapse spaces, retaining offsets into source."""
        normalized, offsets = [], []
        for idx, orig in enumerate(str(text or "")):
            for ch in unicodedata.normalize("NFKC", orig):
                if ch == "ـ" or unicodedata.category(ch) == "Mn":
                    continue
                if ch.isspace():
                    if normalized and normalized[-1] != " ":
                        normalized.append(" "); offsets.append(idx)
                else:
                    normalized.append(ch); offsets.append(idx)
        while normalized and normalized[-1] == " ":
            normalized.pop(); offsets.pop()
        return "".join(normalized), offsets

    def _v7_expand_verified_quote(self, source_text: str, quoted: str):
        """Return exact raw-source span if quote exists; no fuzzy/semantic matching."""
        src_norm, raw_offsets = self._v7_normalized_with_offsets(source_text)
        quote_norm = self._normalize_anchor_text(quoted)
        start = src_norm.find(quote_norm)
        if start < 0 or not raw_offsets:
            return None, "not_in_source"
        if len(quote_norm) > self.MAX_GROUNDING_QUOTE_CHARS:
            return None, "too_long"
        if len(quote_norm) >= self.MIN_GROUNDING_QUOTE_CHARS:
            return str(quoted).strip(), "exact"
        words = re.findall(r"[\u0621-\u064A]{2,}", quote_norm)
        if len(quote_norm) < self.MIN_V7_SHORT_QUOTE_CHARS or len(words) < 2:
            return None, "too_short_or_ambiguous"
        left = raw_offsets[start]
        right = raw_offsets[start + len(quote_norm) - 1] + 1
        # An expansion must remain a single, real, contiguous substring.
        begin = max(0, left - self.V7_QUOTE_CONTEXT_SIDE_CHARS)
        finish = min(len(source_text), right + self.V7_QUOTE_CONTEXT_SIDE_CHARS)
        expanded = str(source_text)[begin:finish].strip()
        if len(self._normalize_anchor_text(expanded)) > self.MAX_GROUNDING_QUOTE_CHARS:
            return None, "expanded_too_long"
        assert self._normalize_anchor_text(quoted) in self._normalize_anchor_text(expanded)
        return expanded, "context_expanded"

    def _verify_context_quote_anchors(self, assessment, source_by_ref: dict, cited_refs: set[str]):
        """v7: exact source-anchor integrity + conservative short-quote expansion."""
        problems: list[str] = []
        valid_by_claim: dict[int, list[dict]] = {}
        if not assessment.claims:
            problems.append("no_atomic_claims")

        for index, claim in enumerate(assessment.claims):
            refs, quotes = list(claim.evidence_refs or []), list(claim.evidence_quotes or [])
            validated = []
            if claim.verdict != "supported":
                if refs or quotes:
                    problems.append(f"claim_{index}_non_supported_has_evidence")
                valid_by_claim[index] = []
                continue
            if not refs or not quotes:
                problems.append(f"claim_{index}_missing_quote_or_reference")
            if set(refs) - cited_refs:
                problems.append(f"claim_{index}_uncited_reference")
            for j, item in enumerate(quotes):
                ref, original_quote = item.reference, str(item.quote or "")
                if ref not in refs or ref not in cited_refs or ref not in source_by_ref:
                    problems.append(f"claim_{index}_quote_{j}_unknown_reference")
                    continue
                expanded, method = self._v7_expand_verified_quote(
                    str(source_by_ref[ref].get("content") or ""), original_quote
                )
                if expanded is None:
                    problems.append(f"claim_{index}_quote_{j}_{method}")
                    continue
                if self._suspected_dispatch_vs_travel(claim.claim, expanded):
                    problems.append(f"claim_{index}_suspected_sender_traveler_confusion")
                    continue
                validated.append({"reference": ref, "quote": expanded, "anchor_method": method})
            if not validated:
                problems.append(f"claim_{index}_no_valid_source_quote")
            valid_by_claim[index] = validated

        verdicts = {c.verdict for c in assessment.claims}
        expected = ("unsupported" if "unsupported" in verdicts else
                    "uncertain" if "uncertain" in verdicts or not verdicts else "supported")
        if assessment.verdict != expected:
            problems.append("overall_verdict_mismatch")
        return not problems, problems, valid_by_claim

    def _v9_plain(self, text: str) -> str:
        """Normalize Arabic diacritics/spacing solely for narrow guard patterns."""
        value = self._normalize_fast_text(str(text or ""))
        return value.replace("ى", "ي")

    def _verify_claim_quote_anchors(self, assessment, source_by_ref: dict, cited_refs: set[str]):
        """v9: v7 source-integrity checks + narrowly targeted role-reversal guard."""
        consistent, problems, validated = self._verify_context_quote_anchors(
            assessment, source_by_ref, cited_refs
        )
        problems = list(problems)
        for i, claim in enumerate(assessment.claims):
            if claim.verdict != "supported":
                continue
            for entry in validated.get(i, []):
                issue = self._v9_actor_action_problem(
                    str(claim.claim), str(entry.get("quote") or "")
                )
                if issue:
                    problems.append(f"claim_{i}_{issue}")
        problems = list(dict.fromkeys(problems))
        return not problems, problems, validated

    def _v11_evidence_catalogue(self, source_by_ref: dict, cited_refs: set[str]):
        """Contiguous excerpts from the ACTUAL cited tool evidence. No model quotes."""
        width = int(self.V11_EVIDENCE_SPAN_CHARS)
        overlap = int(self.V11_EVIDENCE_OVERLAP_CHARS)
        if width < 100 or overlap < 0 or overlap >= width // 2:
            raise ValueError("Invalid v11 span width/overlap")
        catalogue = {}
        lines = []
        for ref in sorted(cited_refs, key=lambda r: (int(r[1:]) if r[1:].isdigit() else 99999, r)):
            source = source_by_ref.get(ref, {})
            content = str(source.get("content") or "")
            if not content.strip():
                continue
            start, index = 0, 0
            while start < len(content):
                end = min(len(content), start + width)
                # Prefer not to split in the middle of Arabic words, when possible.
                if end < len(content):
                    cut = max(content.rfind("\n", start + width // 2, end),
                              content.rfind(" ", start + width // 2, end),
                              content.rfind("،", start + width // 2, end))
                    if cut > start + width // 2:
                        end = cut + 1
                if end <= start:
                    end = min(len(content), start + width)
                quote = content[start:end].strip()
                if quote:
                    index += 1
                    span_id = f"{ref}:S{index:03d}"
                    catalogue[span_id] = {
                        "reference": ref, "quote": quote,
                        "page_number": source.get("page_number"),
                    }
                    # No invented ellipses. The complete source text is covered.
                    lines.append(f"[{span_id}] page={source.get('page_number', '?')}\n{quote}")
                    if quote not in content:
                        raise AssertionError("Evidence span is not a literal source substring")
                if end >= len(content):
                    break
                start = max(start + 1, end - overlap)
        return catalogue, "\n\n".join(lines)

    def _v11_normalize_primary(self, assessment: V11SelectedAssessment):
        'Preserve the existing v15 v11 normalize primary behavior.'
        return {
            "verdict": assessment.verdict,
            "claims": [c.model_dump() for c in assessment.claims],
        }

    def _v11_normalize_recovery(self, assessment: V11RecoveryAssessment):
        'Preserve the existing v15 v11 normalize recovery behavior.'
        raw_claims = []
        for claim in assessment.claims:
            raw_claims.append({
                "claim": claim.answer_quote,
                "answer_quote": claim.answer_quote,
                "verdict": claim.verdict,
                "evidence_ids": ([claim.evidence_id] if claim.evidence_id else []),
            })
        verdicts = {c["verdict"] for c in raw_claims}
        overall = ("unsupported" if "unsupported" in verdicts else
                   "uncertain" if "uncertain" in verdicts or not verdicts else "supported")
        return {"verdict": overall, "claims": raw_claims}

    def _v11_reconstruct_legacy(self, raw: dict, catalogue: dict):
        """Reconstitute existing claim audit types, strictly from trusted IDs."""
        errors = []
        claims = []
        for index, item in enumerate(raw.get("claims") or []):
            verdict = str(item.get("verdict") or "uncertain")
            ids = item.get("evidence_ids") or []
            if not isinstance(ids, list):
                errors.append(f"claim_{index}_ids_not_list")
                ids = []
            if len(ids) > self.V11_MAX_IDS_PER_CLAIM:
                errors.append(f"claim_{index}_too_many_evidence_ids")
            if verdict != "supported" and ids:
                errors.append(f"claim_{index}_non_supported_has_ids")
            if verdict == "supported" and not ids:
                errors.append(f"claim_{index}_supported_without_evidence_ids")
            if len(set(ids)) != len(ids):
                errors.append(f"claim_{index}_duplicate_evidence_ids")
            refs, quotes = [], []
            for evidence_id in ids[:self.V11_MAX_IDS_PER_CLAIM]:
                if not isinstance(evidence_id, str) or evidence_id not in catalogue:
                    errors.append(f"claim_{index}_unknown_evidence_id")
                    continue
                entry = catalogue[evidence_id]
                refs.append(entry["reference"])
                quotes.append(EvidenceQuote(reference=entry["reference"], quote=entry["quote"]))
            claims.append(ClaimAssessment(
                claim=str(item.get("claim") or ""),
                answer_quote=str(item.get("answer_quote") or ""),
                verdict=verdict,
                evidence_refs=list(dict.fromkeys(refs)),
                evidence_quotes=quotes,
            ))
        reconstructed = FaithfulnessAssessment(
            verdict=raw.get("verdict", "uncertain"), claims=claims
        )
        return reconstructed, list(dict.fromkeys(errors))

    def _v11_is_json_schema_400(self, exc) -> bool:
        'Preserve the existing v15 v11 is json schema 400 behavior.'
        response = getattr(exc, "response", None)
        status = getattr(exc, "status_code", getattr(response, "status_code", None))
        body = getattr(exc, "body", None)
        payload = body.get("error", body) if isinstance(body, dict) else {}
        code = str(payload.get("code") or "") if isinstance(payload, dict) else ""
        # Only this specific structured document failure gets a simplified-schema retry.
        return bool(status == 400 and code == "json_validate_failed")

    def _v11_call_with_429(self, model, messages, stats: dict):
        'Preserve the existing v15 v11 call with 429 behavior.'
        retries = 0
        while True:
            stats["judge_attempts"] += 1
            try:
                result = model.invoke(messages)
                stats["judge_calls_completed"] += 1
                return result
            except Exception as exc:
                if not self._is_rate_limit_error(exc) or retries >= int(self.SEMANTIC_429_MAX_RETRIES):
                    raise
                retries += 1
                delay, source = self._retry_wait_seconds(exc, retries)
                if delay > self.SEMANTIC_MAX_RETRY_WAIT_SECONDS:
                    stats["retry_aborted_long_wait"] = True
                    raise
                stats["rate_limit_retries"] += 1
                stats["retry_wait_seconds"] += delay
                stats["retry_wait_sources"].append(source)
                time.sleep(delay)

    def _v11_judge_evidence(self, answer: str, question: str, evidence_text: str,
                            *, correction: str = ""):
        'Preserve the existing v15 v11 judge evidence behavior.'
        prompt = self.V11_JUDGE_PROMPT
        if correction:
            prompt += "\nRECHECK ONLY CLAIM EXTRACTION. Earlier error: " + correction[:280]
        return [
            SystemMessage(content=prompt),
            HumanMessage(content=(f"LATEST USER QUESTION:\n{question}\n\n"
                                  f"CANDIDATE ANSWER:\n{answer}\n\n"
                                  f"CITABLE EVIDENCE SPAN IDS AND EXACT TEXT:\n{evidence_text}")),
        ]

    def _v12_original_answer_catalogue(self, answer: str):
        """Deterministically locate real answer text; preserve offsets and newlines.

    Source-style citations and the fixed 'ورد في المصادر' header are not claims.
    Every remaining meaningful answer span is mandatory for the judge.
    Splits may leave context ambiguous, in which case the judge must say uncertain.
    """
        answer = str(answer or "")
        result = {}
        parts = []
        start = 0
        # End a segment at the citation token, a sentence boundary, or semicolon.
        separators = re.compile(r"\[E\d+\]|[؛.!؟](?=\s|$)|\n\s*\n")
        for match in separators.finditer(answer):
            end = match.start() if match.group(0).startswith("[E") else match.end()
            if end > start:
                parts.append((start, end))
            start = match.end()
        if start < len(answer):
            parts.append((start, len(answer)))

        split_parts = []
        for p_start, p_end in parts:
            cursor = p_start
            while p_end - cursor > self.V12_ANSWER_MAX_SPAN_CHARS:
                boundary = min(cursor + self.V12_ANSWER_MAX_SPAN_CHARS, p_end)
                low = cursor + self.V12_ANSWER_MAX_SPAN_CHARS // 2
                cut = max((answer.rfind(sep, low, boundary) for sep in ("،", "\n", " ")), default=-1)
                end = cut + 1 if cut > low else boundary
                split_parts.append((cursor, end))
                cursor = end
            if cursor < p_end:
                split_parts.append((cursor, p_end))

        for p_start, p_end in split_parts:
            literal = answer[p_start:p_end].strip()
            # Presentation header; not a historical claim.
            literal = re.sub(r"^ورد\s+في\s+المصادر\s*:\s*", "", literal)
            literal = literal.strip()
            if not literal or literal in {"«", "»", "المصادر:"}:
                continue
            # Require enough language to carry a claim; discard stand-alone punctuation.
            plain = re.sub(r"[^\w\u0621-\u064A]", "", literal)
            if len(plain) < 7:
                continue
            # Finding literal after header trim must retain exact answer substring.
            at = answer.find(literal, p_start, p_end)
            if at < 0:
                raise AssertionError("Answer span lost literal backing")
            span_id = f"A{len(result) + 1:03d}"
            result[span_id] = {"quote": literal, "start": at, "end": at + len(literal)}
        prompt = "\n\n".join(f"[{key}]\n{value['quote']}" for key, value in result.items())
        return result, prompt

    def _v12_normalize_assessment(self, assessment: V12SpanAssessment):
        'Preserve the existing v15 v12 normalize assessment behavior.'
        return [item.model_dump() for item in assessment.spans]

    def _v12_normalize_recovery(self, assessment: V12RecoveryAssessment):
        'Preserve the existing v15 v12 normalize recovery behavior.'
        return [{"answer_span_id": c.answer_span_id,
                 "verdict": c.verdict,
                 "evidence_ids": [c.evidence_id] if c.evidence_id else []}
                for c in assessment.spans]

    def _v12_validate_selections(self, raw: list, answer_cat: dict, evidence_cat: dict):
        """Exact A-ID coverage + only real E-IDs + legacy evidence audit mapping."""
        problems = []
        seen = set()
        claims = []
        if len(raw) != len(answer_cat):
            problems.append("answer_span_count_mismatch")
        for i, item in enumerate(raw):
            aid = item.get("answer_span_id")
            verdict = item.get("verdict")
            ids = item.get("evidence_ids")
            if aid not in answer_cat:
                problems.append(f"decision_{i}_unknown_answer_span")
                continue
            if aid in seen:
                problems.append(f"decision_{i}_duplicate_answer_span")
                continue
            seen.add(aid)
            if verdict not in {"supported", "unsupported", "uncertain"}:
                problems.append(f"decision_{i}_invalid_verdict")
                continue
            if not isinstance(ids, list):
                problems.append(f"decision_{i}_evidence_ids_not_list")
                ids = []
            if len(ids) > self.V12_MAX_EVIDENCE_IDS_PER_SPAN:
                problems.append(f"decision_{i}_too_many_evidence_ids")
            if len(ids) != len(set(ids)):
                problems.append(f"decision_{i}_duplicate_evidence_ids")
            if verdict == "supported" and not ids:
                problems.append(f"decision_{i}_supported_without_evidence")
            if verdict != "supported" and ids:
                problems.append(f"decision_{i}_unsupported_has_evidence")
            refs, quotes = [], []
            for eid in ids:
                if eid not in evidence_cat:
                    problems.append(f"decision_{i}_unknown_evidence_id")
                    continue
                source = evidence_cat[eid]
                refs.append(source["reference"])
                quotes.append(EvidenceQuote(reference=source["reference"], quote=source["quote"]))
            answer_quote = answer_cat[aid]["quote"]
            claims.append(ClaimAssessment(
                claim=answer_quote, answer_quote=answer_quote,
                verdict=verdict,
                evidence_refs=list(dict.fromkeys(refs)), evidence_quotes=quotes))
        missing = sorted(set(answer_cat) - seen)
        if missing:
            problems.append("missing_answer_spans:" + ",".join(missing))
        verdicts = {c.verdict for c in claims}
        overall = ("unsupported" if "unsupported" in verdicts else
                   "uncertain" if "uncertain" in verdicts or not claims else "supported")
        reconstructed = FaithfulnessAssessment(verdict=overall, claims=claims)
        return reconstructed, list(dict.fromkeys(problems)), missing

    def _v12_semantic_plain(self, text: str):
        """Normalization for the narrow regression guards, not fuzzy grounding."""
        norm = unicodedata.normalize("NFKC", str(text or ""))
        norm = "".join(ch for ch in norm if unicodedata.category(ch) != "Mn" and ch != "ـ")
        norm = " ".join(norm.split())
        return norm.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ى", "ي")

    def _v12_messages(self, question: str, answer_spans: str, evidence_text: str,
                      correction: str = ""):
        'Preserve the existing v15 v12 messages behavior.'
        instruction = self.V12_JUDGE_PROMPT
        if correction:
            instruction += "\nINVALID ID/COVERAGE MAPPING FROM THE LAST ATTEMPT. " + correction[:260]
        return [SystemMessage(content=instruction),
                HumanMessage(content=f"USER QUESTION:\n{question}\n\n"
                                     f"ANSWER SPANS (classify EACH A ID):\n{answer_spans}\n\n"
                                     f"CITED SOURCE SPANS (E IDs):\n{evidence_text}")]

    def _v13_atomic_answer_catalogue(self, answer: str):
        """Find smaller *verbatim* spans; every fact must remain represented.

    Neither paraphrase nor pronoun/subject repair is performed here. The LLM
    reads all the spans together to resolve antecedents, and can say uncertain.
    Circumstantial qualifiers are separate spans so an unsupported modifier
    cannot hide inside a longer clause whose main predicate is supported.
    """
        answer = str(answer or "")
        base_ranges = []
        start = 0
        for match in self._V13_PRIMARY_BOUNDARY.finditer(answer):
            token = match.group(0)
            end = match.start() if token.startswith("[E") else match.end()
            if end > start:
                base_ranges.append((start, end))
            start = match.end()
        if start < len(answer):
            base_ranges.append((start, len(answer)))

        refined_ranges = []
        for left, right in base_ranges:
            cursor = left
            for separator in self._V13_ACTION_CONJUNCTION.finditer(answer, left, right):
                boundary = separator.end()  # Keep the action or qualifier in the next span.
                if boundary > cursor and boundary < right:
                    refined_ranges.append((cursor, boundary))
                    cursor = boundary
            if cursor < right:
                refined_ranges.append((cursor, right))

        catalogue = {}
        for left, right in refined_ranges:
            literal = answer[left:right].strip()
            literal = re.sub(r"^ورد\s+في\s+المصادر\s*:\s*", "", literal).strip()
            # Citation-only / punctuation-only fragments are not factual spans.
            if not literal or not re.sub(r"[^\w\u0621-\u064A]", "", literal):
                continue
            at = answer.find(literal, left, right)
            if at < 0:
                raise AssertionError("v13 answer span is not a verbatim substring")
            sid = f"A{len(catalogue)+1:03d}"
            catalogue[sid] = {"quote": literal, "start": at,
                              "end": at+len(literal), "chars": len(literal)}
        prompt = "\n\n".join(f"[{sid}]\n{part['quote']}"
                             for sid, part in catalogue.items())
        return catalogue, prompt

    def _v14_source_map(self, state):
        """Only current-turn RAG Tool results, never external/invented references."""
        return {s['reference']: s for s in (state.get('sources') or [])
                if isinstance(s, dict) and isinstance(s.get('reference'), str)
                and str(s.get('content') or '').strip()}

    def _v15_answer_catalogue(self, answer: str):
        """Preserve exact substring offsets; remove discourse-only standalone A spans.

    Bind a standalone topic or assertion/negation prefix to the following
    predicate without dropping its polarity. A standalone prefix remains an
    audited span when there is no following predicate.
    Audit appositive names/titles separately without deleting their wording.
    Never skip a person, action, date, place, alias, or other factual qualifier.
    Reindex A IDs after filtering because v12 requires exhaustive contiguous IDs.
    """
        original, _ = self._v13_atomic_answer_catalogue(answer)
        refined = []
        for entry in original.values():
            cursor = entry["start"]
            for boundary in re.finditer(
                r"\s+(?=(?:المعروف|المعروفة|الملقب|الملقبة)\s+ب)", entry["quote"],
            ):
                end = entry["start"] + boundary.start()
                quote = answer[cursor:end]
                refined.append({"quote": quote, "start": cursor, "end": end, "chars": len(quote)})
                cursor = entry["start"] + boundary.end()
            quote = answer[cursor:entry["end"]]
            refined.append({"quote": quote, "start": cursor, "end": entry["end"], "chars": len(quote)})
        result = {}
        for entry in refined:
            text = str(entry['quote']).strip()
            if self.V15_FILTER_DISCOURSE_PREFACES and self._V15_NONFACTUAL_SPAN.fullmatch(text):
                continue
            previous_id = next(reversed(result), None)
            previous = result.get(previous_id)
            topic_prefix = previous and re.fullmatch(
                r"(?:أما|اما)\s+[^،,:؛.!؟\n]{1,60}[،,:]", previous["quote"].strip(),
            )
            citation_tail = previous and re.fullmatch(r"[\s(\[،,.;:]*E\d+[\s)\]،,.;:]*", text)
            assertion_prefix = previous and re.fullmatch(
                r"(?:نعم|بلى|لا)\s*[،,:]", previous["quote"].strip(),
            )
            if topic_prefix or citation_tail or assertion_prefix:
                # Bind topics to predicates and citation tails to their preceding clause.
                # Every character remains present; no named actor or fact is exempted.
                end = entry["end"]
                quote = answer[previous["start"]:end]
                result[previous_id] = {**previous, "quote": quote, "end": end, "chars": len(quote)}
            else:
                sid = f'A{len(result) + 1:03d}'
                result[sid] = dict(entry)
        prompt = '\n\n'.join(f"[{sid}]\n{item['quote']}"
                             for sid, item in result.items())
        return result, prompt
