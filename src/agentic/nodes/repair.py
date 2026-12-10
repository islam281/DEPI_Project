"""Extracted v15 behavior; no notebook execution or client initialization."""

import re
from agentic_eval.generic_claim_guards import looks_like_heading_list, strip_layout_artifacts
from agentic_eval.source_claim_guards import (
    witnessed_calendar_label_omission, witnessed_parenthetical_year_omission,
)
from agentic_eval.minimal_qualifier_repair import omit_single_rejected_qualifier
from agentic_eval.identity_quote_policy import has_additional_identity_request, descriptive_identity_question
from src.agentic.state import State


class RepairNodes:
    'Existing v15 algorithms with explicit, per-agent runtime dependencies.'

    def _rewrite_reviewed_identity(self, state: State, source_map: dict):
        """Keep an accepted identity core once, then re-enter every validation gate."""
        from agentic_eval.identity_quote_policy import named_identity_subject
        from agentic_eval.accepted_identity_core import accepted_identity_core
        question = str(state.get("standalone_question") or state.get("question") or "")
        subject = named_identity_subject(question)
        audit = state.get("semantic_audit") or {}
        if (self.IDENTITY_QUOTE_CONFINEMENT or not self.GROUNDING_REPAIR_ENABLED
                or self.MAX_GROUNDING_REPAIR_ATTEMPTS < 1 or int(state.get("repair_attempts") or 0) != 0
                or subject is None or state.get("status") != "answered"
                or state.get("validation_passed") is not True or state.get("semantic_passed") is True
                or audit.get("reason") != "span_level_review_failed"
                or audit.get("verdict") not in {"unsupported", "uncertain"}
                or audit.get("verification_method") != "llm_as_judge_with_deterministic_guards"
                or not all(audit.get(key) is True for key in (
                    "schema_consistent", "answer_anchor_consistent", "quote_anchor_consistent",
                    "actor_recipient_consistent", "answer_span_coverage_complete"))):
            return None
        catalogue, _ = self._v15_answer_catalogue(str(state.get("answer") or ""))
        claims = audit.get("claims") or []
        if (len(claims) != len(catalogue)
                or {c.get("answer_quote") for c in claims} != {p["quote"] for p in catalogue.values()}
                or not any(c.get("verdict") == "supported" for c in claims)
                or not any(c.get("verdict") in {"unsupported", "uncertain"} for c in claims)):
            return None
        current = {}
        for ref, source in source_map.items():
            metadata = source.get("metadata") or {}
            ids = (source.get("book_id"), source.get("document_id"), metadata.get("book_id"), metadata.get("document_id"))
            if all(value is None or value == self.SELECTED_BOOK_ID for value in ids):
                current[ref] = source
        if not current:
            return None
        supported_refs = {ref for claim in claims if claim.get("verdict") == "supported"
                          for ref in (claim.get("evidence_refs") or [])}
        refs = supported_refs or set(state.get("citations") or [])
        if not refs or not refs <= set(current):
            return None
        candidate = accepted_identity_core(question, str(state.get("answer") or ""), catalogue, claims)
        if candidate is None or not self._v14_candidate_is_bounded(candidate):
            return {"repair_attempts": 1, "repair_audit": {"attempted": True, "attempts": 1,
                "mode": "accepted_identity_core_once", "result": "bounded_repair_rejected",
                "llm_generation_calls": 0, "question_relevance_passed": False}}
        result = self._v14_repair_payload(state, candidate, sorted(refs), "accepted_identity_core_once")
        result["repair_audit"].update(relevance_check="original_named_topic_preserved",
                                     removed_unsupported_spans=len(claims) - sum(c.get("verdict") == "supported" for c in claims))
        return result

    def _repair_question_kind(self, question: str) -> str:
        'Preserve the existing v15 repair question kind behavior.'
        text = self._normalize_fast_text(question)
        if text.startswith(("من هو ", "من هي ", "من كان ", "من تكون ")):
            return "general" if (has_additional_identity_request(question)
                                 or descriptive_identity_question(question)) else "identity"
        if text.startswith(("كيف كانت علاق", "ما علاق", "صف علاق")):
            return "relationship"
        if any(word in text for word in ("صفات", "صفاته", "شمايل", "اخلاق")):
            return "attributes"
        if any(word in text for word in ("نشا", "نشأة", "تربي", "طفول")):
            return "upbringing"
        return "general"

    def _identity_subject(self, question: str) -> str:
        'Preserve the existing v15 identity subject behavior.'
        text = re.sub(r"^\s*من\s+(?:هو|هي|كان|تكون)\s+", "", question).strip()
        return re.sub(r"[؟?!،.]+$", "", text).strip()

    def _office_identity_quotes(self, question: str, source_map: dict, allowed_refs: set[str]):
        """Propose literal office titles, including short names, from cited evidence.

        A title and the exact queried name must be adjacent in the same source.
        Normalize only for matching, then recover a contiguous original quote.
        This produces a candidate, never a grounding or quality approval.
        """
        if self._repair_question_kind(question) != "identity":
            return []
        entity = self._normalize_anchor_text(self._identity_subject(question))
        if not re.fullmatch(r"[\u0621-\u064A]{3,}(?:\s+[\u0621-\u064A]+){0,7}", entity):
            return []
        name = re.escape(entity).replace(r"\ ", r"\s+")
        pattern = re.compile(
            r"(?<!\w)(?:الإمام|الخليفة)(?:\s+(?:الفاطمي|العباسي))?\s+"
            + name + r"(?!\w)(?:\s+لدين\s+الله)?(?:\s+أمير\s+المؤمنين)?"
        )
        candidates = []
        for ref in sorted(allowed_refs):
            text = str(source_map.get(ref, {}).get("content") or "")
            plain, offsets = self._v7_normalized_with_offsets(text)
            for match in pattern.finditer(plain):
                preceding = plain[max(0, match.start() - 40):match.start()]
                if re.search(r"(?:ليس|ليست|لم\s+يكن|لا\s+يعد|غير)(?:\s+هو)?\s*$", preceding):
                    continue
                quote = text[offsets[match.start()]:offsets[match.end() - 1] + 1]
                if (self.MIN_GROUNDING_QUOTE_CHARS <= len(self._normalize_anchor_text(quote))
                        <= self.MAX_GROUNDING_QUOTE_CHARS):
                    candidates.append({"reference": ref, "quote": quote,
                                       "relevance_score": 100,
                                       "selection": "explicit_office_identity_title"})
        return candidates

    def _verbatim_identity_quotes(self, question: str, source_map: dict, allowed_refs: set[str]):
        """Source-only title/role anchors, extended with documented action if adjacent.

    A bare title plus name is weak on its own; when the same passage directly
    follows it with a documented action, that action is included. The extension
    is a CONTIGUOUS verbatim substring from the very same page; nothing here
    invents an identity or a relationship.
    """
        entity = self._identity_subject(question)
        if len(entity) < 6:
            return self._office_identity_quotes(question, source_map, allowed_refs)
        name_pattern = re.escape(entity).replace(r"\ ", r"\s+")
        prefixes = [
            r"(?:الملك\s+(?:العادل\s+)?)",
            r"(?:السلطان\s+)", r"(?:الأمير\s+)", r"(?:القائد\s+)",
            r"(?:أتابك\s+)", r"(?:الحاكم\s+)", r"(?:والي\s+)",
        ]
        pattern = re.compile(r"(?:" + "|".join(prefixes) + r")" + name_pattern)
        action_cues = ("وخصصه", "وقربه", "وقرّبه", "وولاه", "وولّاه", "وأعانه", "ونصره")
        candidates = []
        for ref in sorted(allowed_refs):
            text = str(source_map.get(ref, {}).get("content") or "")
            for match in pattern.finditer(text):
                title = match.group(0)
                choice = title
                kind, score = "explicit_identity_title_only", 100
                following = text[match.end(): min(len(text), match.end() + 160)]
                actions = [(following.find(cue), cue) for cue in action_cues if cue in following]
                if actions:
                    pos, cue = max(actions, key=lambda x: x[0])
                    # Include near-left context for the antecedent verb and keep
                    # the entire selected quote within the same source passage.
                    back_start = max(0, match.start() - 55)
                    verb_start = text.rfind("فقد", back_start, match.start())
                    left = verb_start if verb_start >= 0 else max(0, match.start() - 22)
                    # Never begin a displayed quote in the middle of a word.
                    if verb_start < 0 and left > 0:
                        while left < match.start() and not text[left - 1].isspace():
                            left += 1
                    right = match.end() + pos + len(cue)
                    passage = text[left:right].strip()
                    if (self.MIN_GROUNDING_QUOTE_CHARS <= len(self._normalize_anchor_text(passage))
                            <= min(self.MAX_GROUNDING_QUOTE_CHARS, 240)):
                        choice = passage
                        kind, score = "identity_title_plus_documented_action", 140
                if (self.MIN_GROUNDING_QUOTE_CHARS <= len(self._normalize_anchor_text(choice))
                        <= self.MAX_GROUNDING_QUOTE_CHARS
                        and self._normalize_anchor_text(choice) in self._normalize_anchor_text(text)):
                    candidates.append({"reference": ref, "quote": choice,
                                       "relevance_score": score, "selection": kind})
        return candidates or self._office_identity_quotes(question, source_map, allowed_refs)

    def _identity_detail_quotes(self, question: str, source_map: dict):
        """Find complementary name/office-action clauses, keeping original wording.

        These bounded lexical patterns rank candidate quotations only. They do
        not resolve pronouns, infer a biography, or approve any historical fact.
        """
        entity = self._normalize_anchor_text(self._identity_subject(question))
        if not entity or self._repair_question_kind(question) != "identity":
            return []
        name = r"(?<!\w)" + re.escape(entity).replace(r"\ ", r"\s+") + r"(?!\w)"
        details = []
        for reference, source in sorted(source_map.items()):
            text = str(source.get("content") or "")
            clauses = list(re.finditer(r"[^،.!؟؛]+(?:[،.!؟؛]|$)", text))
            for index, clause in enumerate(clauses):
                plain = self._normalize_anchor_text(clause.group(0))
                if re.search(name, plain) is None:
                    continue
                category = None
                if re.search(name + r"\s+(?:أبو|أبي|أبا|ابن|بن)\s+\S+", plain):
                    category = "explicit_name_context"
                elif (re.search(r"(?:ف|و)?أرسل\s+" + name + r"\s+", plain)
                      and re.search(r"\b(?:الوزارة|الخلافة|ولاه|أحضر)\b", plain)):
                    category = "explicit_office_action"
                if category is None:
                    continue
                start, end = clause.span()
                # Include a directly adjacent title/end-of-office predicate,
                # retaining its actor context rather than quoting it separately.
                if index + 1 < len(clauses):
                    following = self._normalize_anchor_text(clauses[index + 1].group(0))
                    if re.match(r"(?:وبه\s+ختم|ولقبه|ولقّبه)\b", following):
                        end = clauses[index + 1].end()
                header = re.match(r"\s*منتخبات\s*\n", text[start:end])
                if header:
                    start += header.end()
                quote = text[start:end].strip().rstrip("،").rstrip()
                if (self.MIN_GROUNDING_QUOTE_CHARS <= len(self._normalize_anchor_text(quote))
                        <= min(self.MAX_GROUNDING_QUOTE_CHARS, 260)):
                    details.append({"reference": reference, "quote": quote,
                                    "selection": category})
        return details

    def _complementary_identity_candidate(self, question: str, source_map: dict):
        """Pack a title and distinct context from current same-book retrieval.

        Whole quotations must fit the existing budget. New references are
        current retrieved references; every acceptance gate remains mandatory.
        """
        current = {}
        for reference, source in source_map.items():
            metadata = source.get("metadata") or {}
            identities = (source.get("book_id"), source.get("document_id"),
                          metadata.get("document_id"))
            if any(value is not None and value != self.SELECTED_BOOK_ID for value in identities):
                continue
            current[reference] = source
        titles = self._verbatim_identity_quotes(question, current, set(current))
        details = self._identity_detail_quotes(question, current)
        if not titles or not details:
            return None
        selected = [max(titles, key=lambda item: item["relevance_score"])]
        categories = set()
        for detail in sorted(details, key=lambda item: (
                item["selection"] != "explicit_name_context", len(item["quote"]), item["reference"])):
            if len(selected) >= self.MAX_REPAIR_QUOTES:
                break
            if detail["selection"] in categories:
                continue
            normalized = self._normalize_anchor_text(detail["quote"])
            if any(normalized == self._normalize_anchor_text(item["quote"]) for item in selected):
                continue
            trial = selected + [detail]
            answer = "ورد في المصادر:\n" + "\n".join(
                f'«{item["quote"]}» [{item["reference"]}]' for item in trial)
            if self._v14_candidate_is_bounded(answer):
                selected = trial
                categories.add(detail["selection"])
        if len(selected) < 2:
            return None
        return {"answer": "ورد في المصادر:\n" + "\n".join(
                    f'«{item["quote"]}» [{item["reference"]}]' for item in selected),
                "citations": list(dict.fromkeys(item["reference"] for item in selected)),
                "selected_quotes": selected}

    def _identity_prose_candidate(self, question: str, source_map: dict):
        """Render verified source predicates as prose before any acceptance check."""
        from agentic_eval.identity_quote_policy import named_identity_subject
        from agentic_eval.identity_prose import (
            source_bound_identity_prose, source_bound_postposed_identity,
        )
        subject = named_identity_subject(question)
        if subject is None:
            return None
        current = {}
        for reference, source in source_map.items():
            metadata = source.get("metadata") or {}
            identities = (source.get("book_id"), source.get("document_id"),
                          metadata.get("book_id"), metadata.get("document_id"))
            if all(value is None or value == self.SELECTED_BOOK_ID for value in identities):
                current[reference] = source
        proposal = source_bound_postposed_identity(subject, current)
        if proposal is not None:
            return proposal if self._v14_candidate_is_bounded(proposal["answer"]) else None
        evidence = self._complementary_identity_candidate(question, current)
        if evidence is not None:
            proposal = source_bound_identity_prose(
                subject, {reference: source_map[reference] for reference in evidence["citations"]})
        else:
            from agentic_eval.identity_roles import source_bound_office_identity
            proposal = source_bound_office_identity(subject, current)
        if proposal is None or not self._v14_candidate_is_bounded(proposal["answer"]):
            return None
        return proposal

    def _identity_quote_candidate(self, question: str, source_map: dict):
        """Fit complete named source sentences into the existing repair budget."""
        from agentic_eval.identity_quotes import identity_quote_candidates
        if self.MAX_REPAIR_QUOTES < 1:
            return None
        current = {}
        for reference, source in source_map.items():
            metadata = source.get("metadata") or {}
            identities = (source.get("book_id"), source.get("document_id"),
                          metadata.get("book_id"), metadata.get("document_id"))
            if all(value is None or value == self.SELECTED_BOOK_ID for value in identities):
                current[reference] = source
        selected = []
        for item in identity_quote_candidates(question, current):
            trial = selected + [item]
            answer = "ورد في المصادر:\n" + "\n".join(
                f'«{entry["quote"]}» [{entry["reference"]}]' for entry in trial)
            if self._v14_candidate_is_bounded(answer):
                selected = trial
            if len(selected) >= min(2, self.MAX_REPAIR_QUOTES):
                break
        if not selected:
            return None
        return {
            "answer": "ورد في المصادر:\n" + "\n".join(
                f'«{item["quote"]}» [{item["reference"]}]' for item in selected),
            "citations": list(dict.fromkeys(item["reference"] for item in selected)),
            "selected_quotes": selected,
        }

    def _repair_relevance_score(self, question: str, quote: str, kind: str) -> int:
        # Conservative lexical rank only. Revalidation still decides grounding.
        'Preserve the existing v15 repair relevance score behavior.'
        q_terms = self._evidence_terms(question)
        quote_terms = self._evidence_terms(quote)
        overlap = len(q_terms & quote_terms)
        t = self._normalize_fast_text(quote)
        score = overlap * 3
        if kind == "identity":
            return -100  # identity has separate title+action extraction
        if kind == "relationship":
            if any(k in t for k in ("الوحش", "خاف", "الاجتماع", "تحفا", "تحف", "مخاصم")):
                score += 7
        elif kind == "attributes":
            # Concrete observed traits/actions outrank chapter headings and
            # meta-introductions like "خصائصه وأوصافه".
            concrete_cues = ("ثابت", "صبر", "مصابر", "مصابرا", "مرابط", "جهاد",
                             "مواظب", "كرم", "حليم", "شجاع", "رحيم", "عادل")
            descriptive_cues = ("اخلاق", "شمائل", "صفات", "حسن الخلق")
            if any(k in t for k in concrete_cues):
                score += 14
            elif any(k in t for k in descriptive_cues):
                score += 4
            else:
                return -100
            if "خصائصه واوصافه" in t and not any(k in t for k in concrete_cues):
                score = min(score, 4)
        elif kind == "upbringing":
            if any(k in t for k in ("والده", "ترب", "نش", "ترعرع", "اقام")):
                score += 7
        elif kind == "general":
            if overlap < 1:
                return -100
        return score

    def _extractive_repair_candidate(self, audit: dict, source_map: dict,
                                      original_citations: set[str], question: str):
        """Choose question-relevant source-anchored phrases, fail closed if none.

    Identity queries get source EXPLICIT titles, not unrelated actions.
    Other questions use quotes from previously supported judge claims only.
    """
        kind = self._repair_question_kind(question)
        if kind == "identity":
            choices = self._verbatim_identity_quotes(question, source_map, original_citations)
        else:
            choices = []
            for index, claim in enumerate(audit.get("claims", [])):
                if not isinstance(claim, dict) or claim.get("verdict") != "supported":
                    continue
                claim_text = str(claim.get("claim", ""))
                # v7 uses only quotes that Python verified against the cited source.
                # Short genuine quotes are stored as expanded verbatim passages here.
                verified_entries = (audit.get("validated_quote_anchors") or {}).get(str(index), [])
                for entry in verified_entries:
                    if not isinstance(entry, dict):
                        continue
                    ref = entry.get("reference", "")
                    # Page footers and watermark lines are layout, not book text.
                    excerpt = strip_layout_artifacts(str(entry.get("quote") or "")).strip()
                    if ref not in original_citations or ref not in source_map:
                        continue
                    normalized = self._normalize_anchor_text(excerpt)
                    if not (self.MIN_GROUNDING_QUOTE_CHARS <= len(normalized) <= self.MAX_GROUNDING_QUOTE_CHARS):
                        continue
                    if normalized not in self._normalize_anchor_text(source_map[ref].get("content", "")):
                        continue
                    if self._suspected_dispatch_vs_travel(claim_text, excerpt):
                        continue
                    if looks_like_heading_list(excerpt):
                        continue  # A list of chapter headings is not an explanatory answer.
                    score = self._repair_relevance_score(question, excerpt, kind)
                    if score < 3:
                        continue
                    choices.append({"reference": ref, "quote": excerpt,
                                    "relevance_score": score, "selection": "supported_claim_anchor"})

        deduped = {}
        for c in choices:
            key = (c["reference"], self._normalize_anchor_text(c["quote"]))
            if key not in deduped or c["relevance_score"] > deduped[key]["relevance_score"]:
                deduped[key] = c
        ranked = sorted(deduped.values(), key=lambda c: (-c["relevance_score"], c["reference"], c["quote"]))
        if not ranked:
            return []
        # Identity: one useful passage is better than three repeated titles.
        # Never fill the answer with unrelated/duplicate snippets.
        if kind == "identity":
            return ranked[:1]
        # Attributes: take distinctive source-backed descriptors first, not
        # section heading fragments that happen to contain the word "صفات".
        best = ranked[0]["relevance_score"]
        minimum = max(3, best * (0.60 if kind == "attributes" else 0.40))
        return [c for c in ranked if c["relevance_score"] >= minimum][:self.MAX_REPAIR_QUOTES]

    def _repair_answer_extractive(self, state: State):
        'Preserve the existing v15 repair answer node behavior.'
        attempts = int(state.get("repair_attempts") or 0) + 1
        audit = state.get("semantic_audit") or {}
        refs = set(state.get("citations") or [])
        source_map = {s.get("reference"): s for s in (state.get("sources") or [])
                      if isinstance(s, dict) and isinstance(s.get("reference"), str)}
        question = str(state.get("standalone_question") or state.get("question") or "")
        diagnostics = {
            "attempted": True,
            "attempts": attempts,
            "mode": "question_aware_extractive_no_llm_v8",
            "question_kind": self._repair_question_kind(question),
            "previous_verdict": audit.get("verdict"),
            "initial_answer": state.get("answer") or "",
            "initial_citations": sorted(refs),
            "result": "pending",
            "question_relevance_passed": False,
        }
        if not refs or not refs.issubset(source_map):
            diagnostics["result"] = "no_valid_citations"
            return {"repair_attempts": attempts, "repair_audit": diagnostics}

        excerpts = self._extractive_repair_candidate(audit, source_map, refs, question)
        if not excerpts:
            diagnostics["result"] = "no_question_relevant_verified_quotes"
            return {"repair_attempts": attempts, "repair_audit": diagnostics}

        repaired = "ورد في المصادر:\n" + "\n".join(
            f'«{p["quote"]}» [{p["reference"]}]' for p in excerpts
        )
        citations = list(dict.fromkeys(p["reference"] for p in excerpts))
        diagnostics.update({
            "result": "candidate_generated",  # Evaluation runner compatibility.
            "question_relevance_passed": True,
            "revised_answer": repaired,
            "revised_status": "answered",
            "revised_citations": citations,
            "quoted_excerpts_count": len(excerpts),
            "selected_quotes": excerpts,
            "llm_generation_calls": 0,
        })
        return {
            "repair_attempts": attempts,
            "repair_audit": diagnostics,
            "answer": repaired,
            "status": "answered",
            "citations": citations,
            "validation_passed": False,
            "semantic_passed": False,
            "quality_passed": False,
            "quality_verdict": "not_run",
            "citation_audit": {},
            "semantic_audit": {},
            "quality_audit": {},
        }

    def _v9_find_source_witness(self, source_text: str, pattern: str) -> str | None:
        """Match normalized Arabic with raw offsets, returning an EXACT source span.

    This reuses v7 offset preservation. No paraphrased or stitched quotes.
    """
        source_text = str(source_text or "")
        normalized, offsets = self._v7_normalized_with_offsets(source_text)
        match = re.search(pattern, normalized)
        if not match or not offsets:
            return None
        excerpt = source_text[offsets[match.start()]:offsets[match.end()-1]+1]
        # For integrity, return only a verbatim, contiguous substring.
        return excerpt if excerpt and excerpt in source_text else None

    def _repair_answer_actor_witness(self, state: State):
        """Use the general extractive repair; no person-specific identity template."""
        return self._repair_answer_extractive(state)

    def _repair_answer_evidence_scope(self, state: State):
        """Use certified source quotes from the claim audit for every question kind.

    A former person-specific identity template was removed; identity questions
    use the same general extractive repair as other questions.
    """
        return self._repair_answer_actor_witness(state)

    def _v14_candidate_is_bounded(self, answer: str):
        'Preserve the existing v15 v14 candidate is bounded behavior.'
        spans, _ = self._v13_atomic_answer_catalogue(answer)
        return (bool(str(answer or '').strip())
                and len(answer) <= self.V14_MAX_REPAIR_CHARS
                and 0 < len(spans) <= self.V14_MAX_REPAIR_ATOMIC_SPANS
                and all(p['chars'] <= self.V13_MAX_ATOMIC_CHARS for p in spans.values()))

    def _v14_repair_payload(self, state: dict, answer: str, refs: list, mode: str,
                            witness_data: dict | None = None):
        'Preserve the existing v15 v14 repair payload behavior.'
        attempt = int(state.get('repair_attempts') or 0) + 1
        initial_refs = set(state.get('citations') or [])
        diag = {
            'attempted':True, 'attempts':attempt, 'mode':mode,
            'question_kind':self._repair_question_kind(str(state.get('standalone_question') or state.get('question') or '')),
            'previous_verdict':(state.get('semantic_audit') or {}).get('verdict'),
            'initial_answer':state.get('answer') or '',
            'initial_citations':sorted(initial_refs),
            'result':'candidate_generated', 'question_relevance_passed':True,
            'revised_answer':answer, 'revised_citations':refs,
            'newly_cited_retrieved_refs':sorted(set(refs) - initial_refs),
            'revised_status':'answered', 'llm_generation_calls':0,
            'revalidation_required':'structural_then_semantic_then_quality',
            'bounded_chars':len(answer),
            'bounded_atomic_spans':len(self._v13_atomic_answer_catalogue(answer)[0]),
            'witnesses':witness_data or {},
        }
        return {
            'repair_attempts':attempt, 'repair_audit':diag,
            'answer':answer, 'status':'answered', 'citations':refs,
            'validation_passed':False, 'semantic_passed':False,
            'quality_passed':False, 'quality_verdict':'not_run',
            'citation_audit':{}, 'semantic_audit':{}, 'quality_audit':{},
        }

    def _repair_answer_bounded(self, state: State):
        """Prefer verified compact witnesses; never truncate claims to meet budget."""
        source_map = self._v14_source_map(state)
        original_refs = set(state.get('citations') or [])
        original_answer = str(state.get('answer') or '')
        audit = state.get('semantic_audit') or {}

        if audit.get('reason') == 'unsupported_temporal_detail':
            changed, count = self._v14_remove_long_duration(original_answer)
            if (count == 1 and changed != original_answer
                    and original_refs and original_refs.issubset(source_map)
                    and self._v14_candidate_is_bounded(changed)):
                return self._v14_repair_payload(
                    state, changed, sorted(original_refs),
                    'bounded_temporal_qualifier_deletion_no_llm_v14',
                    {'removed':'unsupported long-duration qualifier'})
            return {'repair_attempts':int(state.get('repair_attempts') or 0)+1,
                    'repair_audit':{'attempted':True,'result':'duration_repair_not_safe',
                                    'question_relevance_passed':False}}

        # General source-quote repair for every question kind. If it produces unbounded quote dumps, fail safely rather than slicing
        # source text into partial/syntactically misleading statements.
        proposed = self._repair_answer_evidence_scope(state)
        if ((proposed.get('repair_audit') or {}).get('result') == 'candidate_generated'
                and not self._v14_candidate_is_bounded(str(proposed.get('answer') or ''))):
            a = dict(proposed.get('repair_audit') or {})
            a.update({'result':'bounded_repair_rejected',
                      'question_relevance_passed':False,
                      'rejected_answer_chars':len(str(proposed.get('answer') or '')),
                      'max_repair_chars':self.V14_MAX_REPAIR_CHARS,
                      'reason':'unsafe_to_truncate_evidence_or_claims'})
            # Preserve the PREVIOUS state answer (it was unsupported); final node
            # will present a safe fallback instead of the rejected verbose proposal.
            return {'repair_attempts':proposed.get('repair_attempts',
                                                 int(state.get('repair_attempts') or 0)+1),
                    'repair_audit':a}
        return proposed

    def _v15_minimal_qualifier_candidate(self, state: dict, source_map: dict):
        """Propose one modifier omission only after a complete consistent audit."""
        audit = state.get("semantic_audit") or {}
        required = (
            "schema_consistent", "answer_span_coverage_complete",
            "quote_anchor_consistent", "actor_recipient_consistent",
        )
        if not all(audit.get(key) is True for key in required):
            return None
        if audit.get("verdict") not in {"unsupported", "uncertain"}:
            return None
        answer = str(state.get("answer") or "")
        catalogue, _ = self._v15_answer_catalogue(answer)
        claims = audit.get("claims") or []
        proposal = omit_single_rejected_qualifier(answer, catalogue, claims)
        if proposal is None or not self._v14_candidate_is_bounded(proposal["answer"]):
            return None
        references = {
            reference for claim in claims if claim.get("verdict") == "supported"
            for reference in (claim.get("evidence_refs") or [])
        }
        original = set(state.get("citations") or [])
        if not references or not references <= original or not references <= set(source_map):
            return None
        return self._v14_repair_payload(
            state, proposal["answer"], sorted(references),
            "minimal_single_rejected_qualifier_omission_no_llm_v15",
            {key: value for key, value in proposal.items() if key != "answer"},
        )

    def repair_answer_node(self, state: State):
        """Use a single safe source-based edit; fallback to existing bounded repair.

    If the existing extractive repair exceeds its bound, select complete
    verified source quotations that fit instead of truncating any quotation.
    Missing coverage can still fail quality validation; no approval is implied.
    Narrow witnessed source-scope repairs address mixed parent/child rosters
    and a burial transfer omitted from the answer. Every edit is revalidated.
    An unsupported calendar label may be omitted only when the unchanged year
    phrase occurs in cited evidence. This candidate must pass every gate again.

    No repair writes fixed prose or uses rules tied to a particular book or
    person; every candidate is copied or minimally edited from current sources.
    No accepted answer is emitted here. The graph re-enters citation, semantic,
    and quality validators, which may reject the new candidate.
    """
        question = str(state.get('standalone_question') or state.get('question') or '')
        sources = self._v14_source_map(state)
        audit = state.get('semantic_audit') or {}
        rewrite = self._rewrite_reviewed_identity(state, sources)
        if rewrite is not None:
            return rewrite
        if (state.get("validation_passed") is True
                and audit.get("reason") == "named_identity_quote_required"):
            original = str(state.get("question") or "")
            identity_question = original if self._repair_question_kind(original) == "identity" else question
            proposal = self._identity_prose_candidate(identity_question, sources)
            if proposal is not None:
                return self._v14_repair_payload(
                    state, proposal["answer"], proposal["citations"],
                    "source_bound_identity_prose_no_llm",
                    {"source_witnesses": proposal["witnesses"]},
                )
            proposal = self._identity_quote_candidate(identity_question, sources)
            if proposal is not None:
                return self._v14_repair_payload(
                    state, proposal["answer"], proposal["citations"],
                    "complete_named_source_sentence_repair_no_llm",
                    {"selected_quotes": proposal["selected_quotes"]},
                )
        if (state.get("validation_passed") is True
                and audit.get("reason") == "source_scope_problem"):
            from agentic_eval.source_scope_guards import propose_source_scope_repair
            cited = set(state.get("citations") or [])
            if cited and cited.issubset(sources):
                proposal = propose_source_scope_repair(
                    str(state.get("answer") or ""), question,
                    {reference: sources[reference] for reference in cited},
                )
                if proposal is not None and self._v14_candidate_is_bounded(proposal["answer"]):
                    return self._v14_repair_payload(
                        state, proposal["answer"], proposal["citations"],
                        "source_scope_witness_repair_no_llm_v15",
                        proposal["source_scope_witness"],
                    )
        if (state.get("validation_passed") is True
                and audit.get("reason") == "unsupported_calendar_label"):
            cited = set(state.get("citations") or [])
            if cited and cited.issubset(sources):
                proposal = witnessed_calendar_label_omission(
                    str(state.get("answer") or ""), question,
                    {reference: sources[reference] for reference in cited},
                )
                if proposal is not None and self._v14_candidate_is_bounded(proposal["answer"]):
                    return self._v14_repair_payload(
                        state, proposal["answer"], sorted(cited),
                        "witnessed_single_calendar_label_omission_no_llm_v15",
                        {key: value for key, value in proposal.items() if key != "answer"},
                    )
                # A digit year in brackets after a source-worded year: delete the gloss only.
                proposal = witnessed_parenthetical_year_omission(
                    str(state.get("answer") or ""), question,
                    {reference: sources[reference] for reference in cited},
                )
                if proposal is not None and self._v14_candidate_is_bounded(proposal["answer"]):
                    return self._v14_repair_payload(
                        state, proposal["answer"], sorted(cited),
                        "witnessed_parenthetical_year_omission_no_llm",
                        {key: value for key, value in proposal.items() if key != "answer"},
                    )
        actor_ambiguity = audit.get('reason') == 'ambiguous_father_son_grant'
        if actor_ambiguity:
            # An ambiguous grant actor is not rewritten from a fixed template.
            return {'repair_attempts':int(state.get('repair_attempts') or 0)+1,
                    'repair_audit':{'attempted':True, 'result':'no_verified_father_son_witness',
                                    'question_relevance_passed':False}}
        qualifier = self._v15_minimal_qualifier_candidate(state, sources)
        if qualifier is not None:
            return qualifier
        proposed = self._repair_answer_bounded(state)
        if (proposed.get("repair_audit") or {}).get("result") == "bounded_repair_rejected":
            from agentic_eval.verified_quote_budget import pack_verified_quote_candidate
            packed = pack_verified_quote_candidate(
                state, proposed["repair_audit"], sources, self._v14_candidate_is_bounded,
            )
            if packed is not None:
                return self._v14_repair_payload(
                    state, packed["answer"], packed["citations"],
                    "whole_verified_quote_budget_repair_no_llm_v15",
                    {key: value for key, value in packed.items() if key not in {"answer", "citations"}},
                )
        return proposed
