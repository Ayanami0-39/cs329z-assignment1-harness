"""Part 1 pipeline implementations."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor

from cs329z_hw1.tooling import _loads_lenient
from cs329z_hw1.types import Email, LMCallable

# Workers for the per-email classification fan-out in daily_digest.
_DIGEST_WORKERS = 8

# Generic English words that disqualify a capitalized phrase as a search
# anchor. Topic names from the question itself are filtered dynamically in
# _entity_query (an entity made only of question words adds nothing beyond
# hop 0) instead of listing sample-specific names here.
_ENTITY_BLOCKED = {
    "all", "re", "the", "project", "plan", "weekend", "outside",
    "counsel", "pm",
}
_ENTITY_FIRST_STOP = {
    "in", "after", "before", "original", "early", "re", "fw", "fwd",
    "on", "at", "this", "next", "our", "if",
}


def _entity_query(emails, question: str) -> str:
    """Build a BM25 OR query from anchors found in evidence emails.

    Generic filters only: planted banner text (mostly uppercase phrases),
    contract prose (first word a stopword), and entities made entirely of
    words the question already contains (hop 0 already searched those).
    Identifier-like tokens (FAC-5518, ABX2, NP-15: uppercase letters with
    digits) are also anchors - they are rare and discriminate strongly.
    Several anchors are joined so the query matches whichever email carries
    the counterparty, not just the first name spotted.
    """
    question_tokens = set(re.findall(r"[a-z0-9]+", question.lower()))
    seen = []
    for email in emails:
        text = f"{email.get('subject', '')} {email.get('body', '')}"
        for match in re.findall(r"\b[A-Z][A-Za-z]+(?: [A-Z][A-Za-z]+){1,3}\b", text):
            tokens = set(re.findall(r"[a-z0-9]+", match.lower()))
            if tokens & _ENTITY_BLOCKED:
                continue
            if tokens and tokens <= question_tokens:
                continue
            letters = [c for c in match if c.isalpha()]
            if letters and sum(c.isupper() for c in letters) / len(letters) > 0.5:
                continue
            if match.split()[0].lower() in _ENTITY_FIRST_STOP:
                continue
            seen.append(match)
        # Identifier-like tokens (FAC-5518, ABX2, NP-15): uppercase letters
        # attached to digits. Space-separated forms (CC 10, CA 94105) are
        # excluded - they are mostly fragments and zip codes.
        for match in re.findall(r"\b[A-Z]{2,}-\d+\b|\b[A-Z]{2,}\d+\b", text):
            tokens = set(re.findall(r"[a-z0-9]+", match.lower()))
            if tokens and tokens <= question_tokens:
                continue
            seen.append(match)
    uniq = list(dict.fromkeys(seen))
    deduped = [e for e in uniq if not any(e != other and e in other for other in uniq)]
    return " ".join(deduped[:10])


def _extract_json_object(text: str):
    """Parse the first balanced JSON object in ``text``; None if there is none.

    Models often append prose after the JSON (or wrap it in fences); the prose
    must never leak into the answer.
    """
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except Exception:
                        break
        start = text.find("{", start + 1)
    return None


def _strip_code_fences(text: str) -> str:
    """Remove a wrapping ```/```json code fence, if any, before JSON parsing."""
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    return match.group(1) if match else text


def classify_priority(email: Email, lm: LMCallable) -> dict:
    """Classify one email; never raises, always returns a contract-valid dict."""
    # Prompt composition (transcribed from data/priority_rubric.md):
    #   1. task + judge from the recipient's (to field) point of view;
    #   2. one rule block per label: urgent needs BOTH an action asked of this
    #      recipient AND a deadline within two working days (implicit deadlines
    #      count; the sender's own schedule does not); normal is mail with no
    #      near deadline; ignore only mass/automated mail asking nothing;
    #   3. reply format: JSON {"category", "reason"}.
    prompt = (
        "Classify this email as exactly one of urgent, normal, or ignore, from the point of "
        "view of the recipient (the to field): what should they do with this message. "
        "Reply as JSON with keys category and reason. "
        "urgent: BOTH of these hold - the email asks this recipient to do something or reports "
        "a live problem they are responsible for, AND the action is needed by a deadline at most "
        "two working days away. Deadlines may be implicit: insistent capitalised pleas, "
        "'today', 'this afternoon', 'right now', the sender being blocked on the answer, or "
        "a live problem that is happening now (an outage, a failed payment, an escalation "
        "from a customer or manager) all imply same-day action. Working days are Monday to Friday, counted from the "
        "email's date given below. A date attached to something the sender will do or "
        "deliver (for example, 'the vendor visits our site Friday') is not a deadline for "
        "the recipient; a request without its own deadline is normal. Calm wording does not "
        "lower urgency, and the importance of the topic does not raise it: if only the sender's "
        "own meeting or deal is imminent and nothing is asked of the recipient, it is normal. "
        "normal: legitimate work or personal mail written for this recipient or a small group, "
        "with no deadline - status updates, FYIs, ordinary questions, "
        "replies, documents for review, direct requests addressed to this recipient, and "
        "meeting scheduling for later dates, even when the meeting is within two days. "
        "ignore: only mail that asks nothing of this recipient in particular - advertising, "
        "newsletters, large-list announcements, automated notifications."
    )
    # The email's date is included because the rubric counts working days from it.
    text = (
        f"{prompt}\n\nDate: {email.get('date', '')}\nSubject: {email.get('subject', '')}\n"
        f"From: {email.get('from', '')}\nTo: {email.get('to', [])}\n"
        f"Body:\n{email.get('body', '')}"
    )
    try:
        reply = lm([{"role": "system", "content": prompt}, {"role": "user", "content": text}])
    except Exception:
        return {"category": "unknown", "reason": "The model did not return a usable reply."}
    if not isinstance(reply, str) or not reply.strip():
        return {"category": "unknown", "reason": "The model returned no label."}

    category = None
    reason = ""
    # Stage 1: strict JSON parse (code fences stripped first, since some models
    # wrap the JSON in ```json ... ```). A well-formed dict fills in category
    # and reason; a missing/invalid label leaves category as None.
    try:
        obj = _loads_lenient(_strip_code_fences(reply.strip()))
        if isinstance(obj, dict):
            candidate = str(obj.get("category", "")).strip().lower()
            if candidate in ("urgent", "normal", "ignore"):
                category = candidate
            if isinstance(obj.get("reason"), str):
                reason = obj["reason"].strip()
    except Exception:
        pass
    # Stage 2 (fallback): the reply was not JSON, so scan it for label words.
    # Word boundaries keep words like "ignorable" or "nonurgent" from matching.
    # Accept only when exactly ONE label word appears: zero or two-plus labels
    # (e.g. the reason mentions "not urgent" next to a "normal" category) mean
    # the reply is ambiguous, and per the contract we return "unknown" instead
    # of guessing.
    if category is None:
        found = [
            word for word in ("urgent", "normal", "ignore")
            if re.search(rf"(?<![A-Za-z0-9]){word}(?![A-Za-z0-9])", reply, re.IGNORECASE)
        ]
        if len(found) == 1:
            category = found[0]
    # Neither stage produced a single unambiguous label.
    if category is None:
        return {"category": "unknown", "reason": reason or "The model stated no label."}
    # A JSON reply keeps its stated reason; a plain-text fallback falls back to
    # the whole reply as the reason.
    return {"category": category, "reason": reason or reply.strip()}


def daily_digest(emails: list[Email], lm: LMCallable) -> str:
    """Summarize one day's emails into a morning digest; never raises.

    Pipeline: classify every email concurrently (unknown -> normal, ignore
    dropped) -> dedupe by thread_id keeping the latest email -> urgent emails
    first -> one LLM call writes the digest.
    """
    # Empty day: the contract only asks for a string, so fall back to a fixed
    # sentence whatever the model does.
    if not emails:
        try:
            reply = lm([{"role": "user", "content": "Write a morning summary for an empty day. Return no more than 300 words."}])
            return reply.strip() if isinstance(reply, str) and reply.strip() else "No items today."
        except Exception:
            return "No items today."

    # Stage 1: classify every email concurrently, one short call each. This
    # keeps the per-day cost linear and makes Part 2's ~280-email days viable
    # (one call over the whole day would be slow and truncation-prone).
    def _classify(email: Email) -> tuple[Email, str]:
        result = classify_priority(email, lm)
        category = result["category"]
        # unknown means "no label stated": treat it as normal, never drop it.
        return email, "normal" if category == "unknown" else category

    with ThreadPoolExecutor(max_workers=_DIGEST_WORKERS) as pool:
        classified = list(pool.map(_classify, emails))

    # Stage 2: aggregate. ignore is dropped HERE, before the summary prompt, so
    # its content can never leak into the digest (the live must-not-mention
    # check). One email per thread_id - the latest by date. urgent first, then
    # chronological, so the summary prompt can demand they be named.
    by_thread: dict[str, Email] = {}
    urgency: dict[str, bool] = {}
    for email, category in classified:
        if category == "ignore":
            continue
        tid = str(email.get("thread_id") or email.get("id") or "")
        prev = by_thread.get(tid)
        if prev is None or str(email.get("date", "")) >= str(prev.get("date", "")):
            by_thread[tid] = email
            urgency[tid] = category == "urgent"
    retained = sorted(
        ((email, urgency[tid]) for tid, email in by_thread.items()),
        key=lambda pair: (not pair[1], str(pair[0].get("date", ""))),
    )
    if not retained:
        # Everything was classified ignore: a summary would only risk quoting
        # dropped mail, so return the fixed sentence without a call.
        return "No items to summarize."

    # Cap the summary input: a 250-email day would otherwise produce a prompt
    # too large for the summary model. All urgent emails are kept (they are
    # what the digest must name); the most recent normal emails fill the rest.
    _SUMMARY_CAP = 60
    urgent_pairs = [p for p in retained if p[1]]
    normal_pairs = [p for p in retained if not p[1]]
    if len(urgent_pairs) >= _SUMMARY_CAP:
        retained = urgent_pairs[:_SUMMARY_CAP]
    else:
        retained = urgent_pairs + normal_pairs[-(_SUMMARY_CAP - len(urgent_pairs)):]

    # Attempt 1: one call over the filtered, deduped, urgency-sorted subset
    # (id included so the digest can name them). <= 300 words is controlled by
    # the prompt, never by truncating the model's output.
    parts = []
    for email, urgent in retained:
        tag = "URGENT" if urgent else "NORMAL"
        parts.append(
            f"{tag} ID {email.get('id', '')}\nSubject: {email.get('subject', '')}\n"
            f"From: {email.get('from', '')}\nBody: {str(email.get('body', ''))[:600]}"
        )
    # Target 250 words: models overshoot soft word limits by 10-20%, so the
    # headroom keeps the final digest inside the 300-word contract.
    prompt = (
        "Write a morning digest of this day in at most 250 words. Begin by naming "
        "every URGENT email: give its company, project or site by name and what is "
        "needed - describing the event without the name does not count. Then cover "
        "the remaining NORMAL work items briefly. Skip advertising, vendor promotions "
        "and marketing copy entirely, even if a sender or product name appears. "
        "The input is already filtered; do not mention anything that is not in it."
    )
    candidates: list[str] = []
    try:
        reply = lm([
            {"role": "system", "content": prompt},
            {"role": "user", "content": "\n\n".join(parts)},
        ])
        if isinstance(reply, str) and reply.strip():
            candidates.append(reply.strip())
    except Exception as exc:
        # OutputTruncated carries the text written before the cut: keep it as a
        # candidate, since it usually already contains the digest.
        partial = getattr(exc, "text", "")
        if isinstance(partial, str) and partial.strip():
            candidates.append(partial.strip())

    # If every draft is over the 300-word contract, retry once with a compact
    # prompt (bodies trimmed to 400 chars, 120-word target). The rewrite is
    # still model-written - the limit is met by the prompt, never by cutting
    # the text.
    if not any(len(c.split()) <= 300 for c in candidates):
        compact_parts = []
        for email, urgent in retained:
            tag = "URGENT" if urgent else "NORMAL"
            body = str(email.get("body", ""))[:400]
            compact_parts.append(
                f"{tag} Subject: {email.get('subject', '')}\n"
                f"From: {email.get('from', '')}\nBody: {body}"
            )
        retry_prompt = (
            "Write a short morning digest in at most 120 words. Name every URGENT "
            "item and the company, project or site it concerns. Cover the NORMAL "
            "items briefly. Do not return an empty answer."
        )
        try:
            reply = lm([
                {"role": "system", "content": retry_prompt},
                {"role": "user", "content": "\n\n".join(compact_parts)},
            ])
            if isinstance(reply, str) and reply.strip():
                candidates.append(reply.strip())
        except Exception as exc:
            partial = getattr(exc, "text", "")
            if isinstance(partial, str) and partial.strip():
                candidates.append(partial.strip())

    if candidates:
        # Prefer a draft inside the 300-word contract; otherwise the shortest
        # draft. Never return a mechanically cut text.
        within = [c for c in candidates if len(c.split()) <= 300]
        pool = within or candidates
        return min(pool, key=lambda c: len(c.split()))
    # Nothing usable from either attempt: still non-empty per the contract.
    return "No items to summarize."


def email_qa(question: str, search, lm: LMCallable) -> dict:
    """Answer a question from the email archive; never raises.

    Contract: ``search`` is called at most 3 times (the hop budget); every id
    in ``support`` was returned by ``search`` during this call. Flow: hop 0
    searches the question; afterwards the model drives ({"search": query}),
    with an entity-derived query as fallback when it goes silent.
    """
    returned_ids = set()
    search_query = question
    # Keyword-only version of the question: the last-resort query when neither
    # the model nor entity extraction produced something usable.
    stopwords = {
        "what", "where", "which", "who", "when", "why", "how",
        "is", "are", "was", "were", "did", "does", "do",
        "the", "a", "an", "of", "for", "to", "in", "on", "at",
        "about", "during", "from", "with", "and", "that",
    }
    derived_terms = [word for word in re.findall(r"[A-Za-z0-9$.-]+", question) if word.lower() not in stopwords]
    derived_query = " ".join(derived_terms)
    prompt = (
        "Answer the question only from the supplied emails. "
        'Reply with JSON {"answer": string or null, "support": [email ids]}, or '
        'with {"search":"query"} if more evidence is needed.'
    )
    evidence_emails = []
    used_queries = set()
    # The hop loop: search() may run at most 3 times per question.
    for hop in range(3):
        if hop >= 1:
            # Escalation ladder: a repeated query returns the same results, so
            # substitute the next strategy - entities (the first evidence
            # names the person or vendor needed for hop two; one combined
            # query over several entities beats the first name spotted), then
            # bare keywords. If nothing new is left, answer from the evidence.
            entity_query = _entity_query(evidence_emails, question) if evidence_emails else ""
            if search_query.lower() in used_queries:
                if entity_query and entity_query.lower() not in used_queries:
                    search_query = entity_query
                elif derived_query.lower() not in used_queries:
                    search_query = derived_query
            if search_query.lower() in used_queries:
                break
        used_queries.add(search_query.lower())
        results = search(search_query, 30)
        evidence_emails.extend(results)
        for email in results:
            eid = email.get("id")
            if isinstance(eid, str):
                returned_ids.add(eid)
        # Show cumulative evidence (current hop first, then earlier hops,
        # deduped and capped) so the model can connect hop-one context with
        # hop-two documents instead of seeing each hop in isolation.
        shown = list(results)
        for email in reversed(evidence_emails[: len(evidence_emails) - len(results)]):
            if len(shown) >= 40:
                break
            if all(email.get("id") != s.get("id") for s in shown):
                shown.append(email)
        body = "\n\n".join(
            f"EMAIL ID: {e.get('id', '')}\nSubject: {e.get('subject', '')}\n"
            f"From: {e.get('from', '')}\nDate: {e.get('date', '')}\n{str(e.get('body', ''))[:1500]}"
            for e in shown
        ) or "No matching emails were found."
        try:
            reply = lm([
                {"role": "system", "content": prompt},
                {"role": "user", "content": f"Question: {question}\n\nEvidence:\n{body}"},
            ])
        except Exception:
            return {"answer": None, "support": []}
        if not isinstance(reply, str):
            continue
        obj = None
        try:
            obj = _loads_lenient(_strip_code_fences(reply.strip()))
        except Exception:
            # JSON followed by prose: extract the first balanced object so the
            # prose never becomes the answer and a {"search": ...} request is
            # still honored.
            candidate = _extract_json_object(reply)
            obj = candidate if isinstance(candidate, dict) else None
        # Not JSON at all: look for a plain "SEARCH: ..." / "query: ..." line
        # first; otherwise treat the whole text as a direct answer when there
        # is evidence, or mine long words as the next query when there is not.
        if obj is None:
            match = re.search(r"\b(?:SEARCH|query)\s*[:=]?\s*(.+)", reply, re.IGNORECASE | re.DOTALL)
            if match:
                search_query = match.group(1).strip().splitlines()[0][:200]
                continue
            plain = reply.strip()
            if plain and results:
                return {
                    "answer": plain,
                    "support": [eid for eid in returned_ids],
                }
            else:
                words = re.findall(r"\b[A-Za-z][A-Za-z0-9'-]{4,}\b", reply)
                candidate_words = [w for w in words if w.lower() not in {
                    "answer", "search", "query", "email", "emails", "based", "found", "could",
                }]
                if candidate_words:
                    search_query = " ".join(candidate_words[:8])
            continue
        # The model asked for another search: honor it on the next hop.
        if isinstance(obj, dict) and "search" in obj:
            search_query = str(obj["search"]).strip() or question
            continue
        # Alias keys for the same request.
        if isinstance(obj, dict):
            for key in ("query", "next_query"):
                if isinstance(obj.get(key), str) and obj[key].strip():
                    search_query = obj[key].strip()
                    break
            else:
                search_query = search_query
            if "query" in obj or "next_query" in obj:
                continue
        # A proper JSON answer. answer=null means "not in this evidence" -> keep
        # looping; a string answer is returned with only the ids search
        # actually returned (support is validated against returned_ids).
        if isinstance(obj, dict):
            answer = obj.get("answer")
            support = obj.get("support")
            valid_support = (
                [sid for sid in support if isinstance(sid, str) and sid in returned_ids]
                if isinstance(support, list)
                else []
            )
            if answer is None:
                continue
            if isinstance(answer, str):
                return {"answer": answer.strip(), "support": valid_support}
        # Last textual fallback: "answer: ..." / "final: ..." prefixes.
        match = re.search(r"(?:answer|final)\s*[:=]\s*(.+)", reply, re.IGNORECASE | re.DOTALL)
        if match:
            answer = match.group(1).strip()
            if answer:
                return {"answer": answer, "support": list(returned_ids)[:1]}
    # Hop budget exhausted without a usable answer: report None, with the ids
    # search returned (they are still legitimate support candidates).
    return {"answer": None, "support": list(returned_ids)}
