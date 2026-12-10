"""Extracted v15 behavior; no notebook execution or client initialization.

Several guards below are BOOK-SPECIFIC rejection checks for previously observed
errors in the Salah al-Din book (names and places in their patterns). They only
reject or flag a candidate answer; none of them writes answer text. They are
kept so validation is not weakened, and are candidates for replacement by a
general actor/recipient check that works for every book.
"""

import re


class ClaimValidationNodes:
    'Existing v15 algorithms with explicit, per-agent runtime dependencies.'

    def _parse_duration_seconds(self, value: str) -> float | None:
        """Accept Groq header duration such as '2m59.56s', '7.66s', or '32'."""
        value = str(value).strip().lower()
        if not value:
            return None
        try:
            return max(0.0, float(value))
        except ValueError:
            pass
        match = re.fullmatch(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m)?(?:(\d+(?:\.\d+)?)s)?", value)
        if match and any(x is not None for x in match.groups()):
            h, m, s = (float(x or 0) for x in match.groups())
            return 3600*h + 60*m + s
        return None

    def _v9_actor_action_problem(self, claim_text: str, verified_quote: str) -> str | None:
        """Catch a *known* subject/object inversion in historical Arabic excerpts.

    In «فقدّمه الملك العادل نور الدين محمود بن زنكي», the post-verbal
    subject is نور الدين. The object «ـه» has a separate antecedent. The
    title «الملك العادل» belongs to نور الدين, not to a second actor.

    The function only flags explicit conflicting claims. If it returns None,
    semantic correctness has NOT been established. It intentionally avoids
    guessing ambiguous pronoun antecedents.
    """
        c, q = self._v9_plain(claim_text), self._v9_plain(verified_quote)
        subject = r"نور\s+الدين\s+محمود\s+بن\s+زنكي"
        # Arabic OCR may insert a space in «فقدَّمه», producing «فقد مه».
        source_has_vso = bool(re.search(
            r"(?:ف)?قد\s*مه\s+الملك\s+العادل\s+" + subject, q
        ))
        if not source_has_vso:
            return None

        # Bad L07 model judgment: «نور الدين تم تعيينه ... من قبل الملك العادل».
        actor_as_object = bool(re.search(
            subject + r".{0,110}(?:تم\s+تعيينه|تم\s+تقديمه|عينه|قدمه|اعطي)", c
        ))
        false_separate_king = ("الملك العادل" in c or "من قبل الملك" in c)
        if actor_as_object and false_separate_king:
            return "v9_nur_al_din_misread_as_object_of_al_malik_al_adil"

        # Direct reversal: claim names Salah al-Din as the one promoting Nur.
        salah_as_actor = bool(re.search(
            r"صلاح\s+الدين.{0,70}(?:قدم|قرب|عين|ولي).{0,55}" + subject, c
        ))
        if salah_as_actor:
            return "v9_salah_promoting_nur_reversal"
        return None

    def _v12_original_actor_recipient_problems(self, answer: str, source_by_ref: dict, question: str = ""):
        """Narrow regression guards for previously observed answer/evidence reversals.

    They run against ALL cited evidence (not an isolated selected window), and
    fail closed on the attested source relation. They are NOT a general parser.
    """
        a = self._v12_semantic_plain(answer)
        sources = self._v12_semantic_plain("\n".join(
            str(src.get("content") or "") for src in source_by_ref.values()))
        q = self._v12_semantic_plain(question)
        problems = []

        # L08: the book says «ويكتب علامته ... عن أن يكتب اسمه», not Salah's name.
        wrong_letter_name = re.search(
            r"نور الدين.{0,85}يكتب\s+اسم\s+صلاح الدين\s+علي\s+راس\s+الكتب", a)
        actual_mark = re.search(r"يكتب\s+علامته\s+علي\s+راس\s+الكتاب", sources)
        if wrong_letter_name and actual_mark:
            problems.append("actor_recipient_nur_mark_not_salah_name")

        # L08: candidate says Salah RECEIVED gifts; retrieved cited text says he SENT.
        wrong_gift_direction = re.search(
            r"صلاح الدين.{0,90}(?:يستقبل|استقبل|تلقي)\s+(?:هدايا|التحف|تحفا)", a)
        actual_sent_gifts = re.search(
            r"(?:ارسل|فأرسل)\s+تحفا\s+الي\s+نور الدين", sources)
        # If some cited evidence explicitly establishes receipt, do not override it.
        independent_receipt = re.search(
            r"(?:تلقي|استقبل|وصلت\s+الي)\s+صلاح الدين\s+(?:هدايا|تحفا|التحف)", sources)
        if wrong_gift_direction and actual_sent_gifts and not independent_receipt:
            problems.append("actor_recipient_salah_sent_not_received_gifts")

        # L11 only: a very explicit incorrect grant attribution, never infer from a
        # stand-alone unassigned verb «أُعطي» or later conquest of Baalbek.
        explicit_wrong_grant = re.search(
            r"(?:اعطي\s+صلاح الدين\s+بعلبك|منح\s+صلاح الدين\s+بعلبك|"
            r"نور الدين.{0,50}(?:منح|اعطي)\s+صلاح الدين\s+بعلبك)", a)
        father_grant = re.search(
            r"لوالده\s+الانتقال\s+الي\s+الشام.{0,45}اعطي\s+بعلبك", sources)
        if "بعلبك" in q and explicit_wrong_grant and father_grant:
            problems.append("actor_recipient_baalbek_granted_to_father_not_salah")
        return problems

    def _v13_historical_conflict_problems(self, answer: str, source_by_ref: dict,
                                          question: str = ""):
        """Conservative known-error checks; not a general historical fact checker.

    Checks match both a known incorrect *answer pattern* and the specific
    historically informative, currently cited source text when applicable.
    """
        a = self._v12_semantic_plain(answer)
        q = self._v12_semantic_plain(question)
        source = self._v12_semantic_plain("\n".join(
            str(rec.get("content") or "") for rec in source_by_ref.values()))
        problems = []
        # Gate only the established L07 entity; do not generalize the rule to others.
        nur_question = bool(re.search(r"نور\s+الدين\s+محمود", q))
        nur_answer = bool(re.search(r"نور\s+الدين\s+محمود\s+بن\s+زنكي", a))
        if not (nur_question and nur_answer):
            return problems

        # The observed L07 answer falsely put Nur al-Din in the Ayyubid hierarchy.
        if re.search(r"نور\s+الدين.{0,110}(?:قادة|قائد|امراء)\s+الدولة\s+الايوبية", a):
            problems.append("v13_nur_zengid_not_ayyubid_officer")

        # Actual cited page: "واستقر شاور في الوزارة، وتلقب بأمير الجيوش".
        shaw_title = bool(re.search(
            r"شاور.{0,110}وتلقب\s+بامير\s+الجيوش", source, flags=re.S))
        wrong_nur_title = bool(re.search(
            r"نور\s+الدين.{0,130}(?:سمي|لقب|يلقب|المسمي)\s+بامير\s+الجيوش", a))
        if shaw_title and wrong_nur_title:
            problems.append("v13_shawar_title_not_nur_title")

        # Current lesson labels Nur al-Din as the king: "الملك العادل نور الدين".
        king_is_nur = bool(re.search(
            r"الملك\s+العادل\s+نور\s+الدين\s+محمود", source))
        wrong_nur_appointed = bool(re.search(
            r"(?:عينه|عين\s+نور\s+الدين|ولاه|ولي\s+نور\s+الدين)\s+الملك\s+العادل|"
            r"الملك\s+العادل\s+(?:عين|ولي)\s+نور\s+الدين", a))
        if king_is_nur and wrong_nur_appointed:
            problems.append("v13_nur_not_appointed_by_his_own_epithet")
        return problems

    def _v13_actor_guard(self, answer: str, source_by_ref: dict, question: str = ""):
        'Preserve the existing v15 v13 actor guard behavior.'
        previous = self._v12_original_actor_recipient_problems(answer, source_by_ref, question)
        added = self._v13_historical_conflict_problems(answer, source_by_ref, question)
        return list(dict.fromkeys(previous + added))

    def _v14_duration_problem(self, answer: str, question: str, cited_sources: dict):
        """Narrow source-grounded L11 guard; not a generic duration verifier."""
        if not self.V14_ENABLE_DURATION_DETAIL_GUARD:
            return None
        question_n = self._v12_semantic_plain(question)
        answer_n = self._v12_semantic_plain(answer)
        if 'بعلبك' not in question_n or 'صلاح الدين' not in answer_n:
            return None
        if not re.search(r'(?:فتره|فترة|مدة|سنوات)\s+طويلة', answer_n):
            return None
        relevant = []
        for ref, source in cited_sources.items():
            text = self._v12_semantic_plain(source.get('content') or '')
            if 'بعلبك' not in text:
                continue
            for m in re.finditer('بعلبك', text):
                relevant.append(text[max(0,m.start()-155):m.end()+220])
        if not relevant:
            return None
        # Do not suppress a genuinely attested long duration if the nearby passage
        # explicitly describes one. If uncertain about such phrasing, let the LLM judge.
        # Explicit long duration must be attributed to Salah al-Din (or the son)
        # in this very passage. A father's long stay is NOT proof of son's duration.
        if any(re.search(
                r'(?:صلاح\s+الدين|ولده\s+المذكور).{0,90}'
                r'(?:اقام\s+بها\s+)?(?:فتره|فترة|مدة|سنوات)\s+طويلة', p)
                for p in relevant):
            return None
        if any(('اقام بها مدة' in p and ('فنقل ولده' in p or 'في خدمة والده' in p))
               for p in relevant):
            return 'unsupported_long_stay_in_baalbek_L11'
        return None

    def _v14_remove_long_duration(self, answer: str):
        """One local deletion; does NOT change factual nouns/verbs/actor identity."""
        pat = re.compile(r'\s+(?:فترة|مدة|سنوات)[\u064b-\u065f]*\s+طويلة[\u064b-\u065f]*')
        fixed, count = pat.subn('', str(answer or ''), count=1)
        return fixed.strip(), count

    def _v15_baalbek_witness(self, question: str, source_map: dict):
        """Detect father-grant, son-transfer and father-care in ONE cited excerpt.

    Book-specific REJECTION guard only (kept so validation is not weakened);
    it never writes an answer. Candidate for replacement by a general
    actor/recipient check.
    """
        if not self.V15_ENABLE_BAALBEK_ACTOR_REPAIR:
            return None
        q = self._v12_semantic_plain(question)
        if not ('صلاح الدين' in q and 'بعلبك' in q
                and self._repair_question_kind(question) == 'upbringing'):
            return None
        pattern = re.compile(
            r'لوالده\s+الانتقال\s+الي\s+الشام.{0,95}'
            r'اعطي\s+بعلبك.{0,140}'
            r'فنقل\s+ولده\s+المذكور\s+الي\s+بعلبك.{0,100}'
            r'اقام\s+بها\s+في\s+خدمة\s+والده', re.S)
        for ref, source in sorted(source_map.items()):
            text = self._v12_semantic_plain(source.get('content') or '')
            witness = pattern.search(text)
            if witness:
                return {'reference':ref, 'excerpt':witness.group(0)}
        return None

    def _v15_grant_ambiguity(self, answer: str, question: str, cited_map: dict):
        """Only flag the *unassigned* grant in an upbringing answer with father evidence."""
        a = self._v12_semantic_plain(answer)
        mentions = list(re.finditer(r'\bف?اعطي\s+بعلبك\b', a))
        if not mentions:
            return None
        for grant in mentions:
            # Explicit father immediately before the verb keeps the subject clear.
            # Do not reject the repaired sentence: "والد صلاح الدين أعطي بعلبك".
            left_clause = re.split(r'[،؛.!؟]', a[max(0,grant.start()-110):grant.start()])[-1]
            if re.search(r'(?:والد\s+صلاح\s+الدين|والده|ابو\s+صلاح\s+الدين)\s*$',
                         left_clause):
                continue
            if self._v15_baalbek_witness(question, cited_map):
                return 'ambiguous_father_son_baalbek_grant_v15'
        return None

    def _v15_upbringing_location_problem(self, answer: str, question: str, cited_map: dict):
        """Flag one known growth-location ambiguity using the current source order.

    This narrow regression guard applies only to the Baalbek upbringing
    question and an unqualified "ترعرع" answer without Mosul context. It
    requires an explicit Mosul/growth passage followed by the son's transfer
    to Baalbek in the SAME cited excerpt. It does not resolve arbitrary Arabic
    pronouns or establish historical truth beyond the provided passage.
    """
        question_text = self._v12_semantic_plain(question)
        answer_text = self._v12_semantic_plain(answer)
        if not (
            self._repair_question_kind(question) == "upbringing"
            and "صلاح الدين" in question_text
            and "بعلبك" in question_text
            and "ترعرع" in answer_text
            and "الموصل" not in answer_text
        ):
            return None

        chronology = re.compile(
            r"الموصل.{0,160}اقام\s+بها\s+الي\s+ان\s+ترعرع"
            r".{0,300}فنقل\s+ولده\s+المذكور\s+الي\s+بعلبك",
            re.S,
        )
        for reference, source in sorted(cited_map.items()):
            passage = self._v12_semantic_plain(source.get("content") or "")
            witness = chronology.search(passage)
            if witness:
                return {
                    "reference": reference,
                    "problem": "growth_location_requires_mosul_context",
                    "source_witness": witness.group(0),
                }
        return None
