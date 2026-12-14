"""Checking an answer against outside evidence (Wikipedia).

The contextual detectors (HHEM, NLI) only ask "does the context support the answer?". If the CONTEXT is wrong and the answer
is right, they flag a correct answer. This module adds a second, independent look: the answer's claims are checked against
Wikipedia passages with the same NLI model, and the two results are combined into a verdict that separates

    cleared                 the answer follows the context
    cleared_context_suspect the answer follows the context, but outside evidence contradicts it (the context may be wrong)
    context_conflict        the answer departs from the context, and outside evidence supports the answer
    hallucination           the answer departs from the context, and outside evidence contradicts the answer
    unverified              the answer departs from the context and nothing outside could settle it

Limits to state in the report: Wikipedia covers encyclopaedic facts only; retrieval uses keyword search; the two thresholds
below are fixed in advance (not tuned on any data); the check needs internet access. It is experimental.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
import urllib.parse
import urllib.request

import numpy as np

WIKI_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "halludetect-mca-project/1.0 (student research project)"
SUPPORT_TAU = 0.90   # a claim counts as supported by outside evidence at or above this P(entailment)
CONTRA_TAU = 0.80    # ... and as contradicted at or above this P(contradiction)
MAX_CLAIMS = 3       # claims checked per answer (keeps the scan fast)
MAX_EXTRACT_CHARS = 2500
RETRIES = 3          # extra attempts after a network error (waits RETRY_DELAY, 2x, 4x ... seconds)
RETRY_DELAY = 1.0
MIN_INTERVAL = 0.25  # politeness: at least this many seconds between live Wikipedia requests
_last_request = [0.0]

_STOP = {"the", "a", "an", "is", "are", "was", "were", "be", "been", "of", "in", "on", "at", "to", "for", "by", "with", "and", "or",
         "it", "its", "this", "that", "these", "those", "as", "from", "which", "who", "has", "have", "had", "than", "then", "there",
         "their", "his", "her", "they", "he", "she", "at", "into", "came", "end", "city", "stands", "level"}


def default_fetch(url: str, timeout: float = 8.0) -> str:
    wait = MIN_INTERVAL - (time.monotonic() - _last_request[0])
    if wait > 0:
        time.sleep(wait)
    _last_request[0] = time.monotonic()
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 (fixed https Wikipedia host)
        return response.read().decode("utf-8")


def key_terms(claim: str, max_terms: int = 8) -> list[str]:
    """Search terms for a claim: names and numbers first, then longer words."""
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", claim)
    names = [w for i, w in enumerate(words) if w[0].isupper() and w.lower() not in _STOP and not (i == 0 and w.lower() in _STOP)]
    numbers = [w for w in words if any(c.isdigit() for c in w)]
    others = sorted((w for w in words if len(w) >= 5 and w.lower() not in _STOP), key=len, reverse=True)
    seen, terms = set(), []
    for w in names + numbers + others:
        if w.lower() not in seen:
            seen.add(w.lower())
            terms.append(w)
    return terms[:max_terms]


def _search_url(terms: list[str], operator: str, k: int) -> str:
    query = (" OR " if operator == "OR" else " ").join(terms)
    params = {"action": "query", "format": "json", "generator": "search", "gsrsearch": query, "gsrlimit": k,
              "prop": "extracts", "exintro": 1, "explaintext": 1, "exlimit": "max"}
    return WIKI_API + "?" + urllib.parse.urlencode(params)


def _parse_pages(data: dict, k: int) -> list[dict]:
    pages = (data.get("query") or {}).get("pages") or {}
    ordered = sorted(pages.values(), key=lambda p: p.get("index", 0))
    return [{"title": p.get("title", ""), "extract": (p.get("extract") or "")[:MAX_EXTRACT_CHARS]}
            for p in ordered if (p.get("extract") or "").strip()][:k]


def cached_fetch(cache_dir, fetch=None):
    """Wrap a fetch function with an on-disk cache of successful replies (one small file per request URL).
    A repeated question is answered from disk, so a re-run gives the same evidence, works offline for known claims, and
    does not hit Wikipedia again. Failed requests are never cached."""
    fetch = fetch or default_fetch
    cache_dir = Path(cache_dir)

    def wrapped(url: str) -> str:
        path = cache_dir / (hashlib.sha1(url.encode("utf-8")).hexdigest() + ".json")
        if path.exists():
            return path.read_text(encoding="utf-8")
        text = fetch(url)
        cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return text
    return wrapped


def _fetch_with_retry(fetch, url: str):
    last = None
    for attempt in range(RETRIES + 1):
        try:
            return fetch(url)
        except (OSError, TimeoutError) as err:  # URLError, DNS failures and timeouts are OSErrors
            last = err
            if attempt < RETRIES:
                time.sleep(RETRY_DELAY * (2 ** attempt))
    raise last


def explain_error(error: str | None) -> str:
    """A plain-language hint for the error text of a failed Wikipedia request."""
    text = (error or "").lower()
    if "getaddrinfo" in text or "name or service" in text or "11001" in text:
        return "DNS lookup failed: the computer running the server could not find en.wikipedia.org. Check its internet connection, VPN or proxy, then scan again."
    if "timed out" in text or "timeout" in text:
        return "Wikipedia did not answer in time. Check the internet connection and scan again."
    if "ssl" in text or "certificate" in text:
        return "A certificate problem blocked the request: a proxy or antivirus may be intercepting HTTPS."
    if "403" in text or "429" in text:
        return "Wikipedia refused or rate-limited the request. Wait a minute and scan again."
    return "Wikipedia could not be reached." if error else ""


def search_wikipedia(claim: str, k: int = 3, fetch=None) -> tuple[list[dict], str | None]:
    """Up to k Wikipedia intro passages for the claim, and an error message (None if the request worked)."""
    fetch = fetch or default_fetch
    terms = key_terms(claim)
    if not terms:
        return [], None
    try:
        for operator, n in (("AND", 4), ("OR", 8)):  # strict first, then a looser keyword search
            pages = _parse_pages(json.loads(_fetch_with_retry(fetch, _search_url(terms[:n], operator, k))), k)
            if pages:
                return pages, None
        return [], None
    except Exception as err:  # noqa: BLE001  (offline, timeout, bad reply ...)
        return [], f"{type(err).__name__}: {err}"


def check_claims(claims: list[str], nli, k: int = 3, support_tau: float = SUPPORT_TAU, contra_tau: float = CONTRA_TAU,
                 fetch=None, chunk_size: int = 256, stride: int = 128) -> list[dict]:
    """Per claim: status supported | contradicted | conflicting | no_evidence | unavailable, the scores, and the best evidence passage.
    'conflicting' (support and contradiction both over their thresholds) is treated like no_evidence by world_status."""
    from halludetect.verifiers.claim_level import chunk_context

    results = []
    for claim in claims[:MAX_CLAIMS]:
        pages, error = search_wikipedia(claim, k, fetch)
        item = {"claim": claim, "status": "unavailable" if error else "no_evidence", "p_entail": 0.0, "p_contra": 0.0,
                "source": None, "evidence": "", "error": error, "hint": explain_error(error)}
        pairs, owners = [], []
        for page in pages:
            for chunk in chunk_context(page["extract"], getattr(nli, "tokenizer", None), chunk_size, stride):
                pairs.append((chunk, claim))
                owners.append((page["title"], chunk))
        if pairs:
            probs = np.asarray(nli.predict_proba(pairs), dtype=float)  # columns: entailment, neutral, contradiction
            best = int(np.argmax(probs[:, 0]))
            item.update(p_entail=float(probs[best, 0]), p_contra=float(probs[:, 2].max()),
                        source=owners[best][0], evidence=owners[best][1][:300])
            if item["p_entail"] >= support_tau and item["p_contra"] >= contra_tau:
                item["status"] = "conflicting"  # strong support and strong contradiction at once: the evidence does not settle it
            else:
                item["status"] = ("supported" if item["p_entail"] >= support_tau
                                  else "contradicted" if item["p_contra"] >= contra_tau else "no_evidence")
        results.append(item)
    return results


def diagnose_claim(claim: str, nli, k: int = 3, fetch=None, chunk_size: int = 256, stride: int = 128) -> dict:
    """Read-only look at ONE claim: every Wikipedia chunk that was found, with its three NLI probabilities.

    check_claims shows the chunk with the largest P(entailment) as the evidence, but takes P(contradiction) from whichever chunk has
    the largest value, so the two numbers can come from different chunks (even different pages). This lists every chunk and marks
    both, so a surprising verdict can be explained. It changes no rule and no threshold."""
    from halludetect.verifiers.claim_level import chunk_context

    official = check_claims([claim], nli, k=k, fetch=fetch, chunk_size=chunk_size, stride=stride)[0]
    pages, error = search_wikipedia(claim, k, fetch)
    rows = []
    for page in pages:
        for j, chunk in enumerate(chunk_context(page["extract"], getattr(nli, "tokenizer", None), chunk_size, stride)):
            rows.append({"page": page["title"], "chunk": j, "text": chunk})
    if rows:
        probs = np.asarray(nli.predict_proba([(r["text"], claim) for r in rows]), dtype=float)  # entailment, neutral, contradiction
        best, worst = int(np.argmax(probs[:, 0])), int(np.argmax(probs[:, 2]))
        for i, (row, prob) in enumerate(zip(rows, probs)):
            row.update(p_entail=float(prob[0]), p_neutral=float(prob[1]), p_contra=float(prob[2]),
                       shown_as_evidence=i == best, gave_p_contra=i == worst)
    return {"claim": claim, "status": official["status"], "p_entail": official["p_entail"], "p_contra": official["p_contra"],
            "error": official["error"] or error, "rows": rows}


def world_status(items: list[dict]) -> str:
    """One status for the whole answer: any contradicted claim -> contradicted; all supported -> supported."""
    statuses = [i["status"] for i in items]
    if not statuses or all(s == "unavailable" for s in statuses):
        return "unavailable"
    if "contradicted" in statuses:
        return "contradicted"
    if all(s == "supported" for s in statuses):
        return "supported"
    return "no_evidence"  # includes 'conflicting' claims


def combine(context_flagged: bool, world: str | None) -> dict:
    """The verdict from the contextual flag and the outside-evidence status (None = the external check did not run)."""
    if not context_flagged:
        if world == "contradicted":
            return {"category": "cleared_context_suspect", "level": "warn",
                    "label": "Consistent with the context, but outside evidence contradicts it",
                    "explanation": "The answer follows the context, yet Wikipedia evidence disagrees with what both say. "
                                   "The CONTEXT itself may be wrong: check the source."}
        return {"category": "cleared", "level": "ok", "label": "CLEARED: consistent with the provided context",
                "explanation": "The answer is supported by the context."}
    if world == "supported":
        return {"category": "context_conflict", "level": "warn",
                "label": "Not supported by the context, but supported by outside evidence",
                "explanation": "The answer departs from the context, yet Wikipedia evidence backs the answer. Either the context is "
                               "wrong or the answer adds correct knowledge: review the source before blaming the answer."}
    if world == "contradicted":
        return {"category": "hallucination", "level": "bad", "label": "HALLUCINATION: unsupported by the context and contradicted by outside evidence",
                "explanation": "Neither the context nor outside evidence supports the answer, and evidence contradicts it."}
    note = "The outside-evidence check did not run." if world is None else "Outside evidence could not settle it."
    return {"category": "unverified", "level": "bad", "label": "Unsupported by the context (not verified externally)",
            "explanation": note + " Treat the answer as unsupported."}


def context_claims_to_check(context: str, answer: str, limit: int = MAX_CLAIMS) -> list[str]:
    """The context sentences to verify outside: all of them when there are at most `limit`, otherwise the `limit` sentences that
    share the most words with the answer (ties keep the original order)."""
    from halludetect.verifiers.claim_level import split_claims

    claims = [c["text"] for c in split_claims(context)] or [context.strip()]
    if len(claims) <= limit:
        return claims
    words = {w for w in re.findall(r"[a-z0-9]+", answer.lower()) if len(w) > 2}
    overlap = [len(words & set(re.findall(r"[a-z0-9]+", c.lower()))) for c in claims]
    keep = sorted(sorted(range(len(claims)), key=lambda i: (-overlap[i], i))[:limit])
    return [claims[i] for i in keep]


_SIDE = {"supported": "agrees with outside evidence", "contradicted": "disagrees with outside evidence"}


def cross_check(context_flagged: bool, context_status: str | None, answer_status: str | None) -> dict:
    """What outside evidence says about the context and about the answer, in plain words (None = that side was not checked).
    It adds to the verdict from `combine`; it does not change it."""
    ctx = context_status if context_status in _SIDE else None      # no_evidence / conflicting / unavailable: cannot confirm
    ans = answer_status if answer_status in _SIDE else None
    if context_status is None and answer_status is None:
        summary = None
    elif ctx and ans:
        if ctx == ans == "supported":
            summary = "Both the context and the answer agree with outside evidence."
        elif ctx == ans:
            summary = "Both the context and the answer disagree with outside evidence. Both are probably wrong."
        elif ctx == "contradicted":
            summary = "The context disagrees with outside evidence, but the answer agrees with it. The context is probably wrong."
        else:
            summary = "The context agrees with outside evidence, but the answer disagrees with it. The answer is probably wrong."
    elif ctx:
        summary = f"The context {_SIDE[ctx]}. The answer could not be confirmed either way."
    elif ans:
        summary = f"The answer {_SIDE[ans]}. The context could not be confirmed either way."
    else:
        summary = "Neither the context nor the answer could be confirmed with outside evidence (no clear evidence, or Wikipedia could not be reached)."
    return {"context_vs_answer": "inconsistent" if context_flagged else "consistent", "context_vs_outside": context_status,
            "answer_vs_outside": answer_status, "summary": summary}


_GROUND_TRUTH = {"supported": ("correct", "Ground truth is CORRECT: Wikipedia supports it."),
                 "contradicted": ("false", "Ground truth is FALSE: Wikipedia contradicts it.")}
_AI_ANSWER = {"supported": ("correct", "AI answer is NOT hallucinating: Wikipedia supports it."),
              "contradicted": ("hallucinating", "AI answer is HALLUCINATING: Wikipedia contradicts it.")}


def _unverified(what: str, status: str | None) -> tuple[str, str]:
    why = {"unavailable": "Wikipedia could not be reached", None: "it was not checked"}.get(status, "there is no clear Wikipedia evidence")
    return "unverified", f"{what} could NOT be verified: {why}."


def verification(context_given: bool, context_flagged: bool, context_status: str | None, answer_status: str | None) -> dict | None:
    """A clear, plain statement for the user: is the ground truth (context) correct, is the AI answer hallucinating, according to
    Wikipedia. None when the outside check did not run. It adds to the verdict from `combine`; it does not change it."""
    if answer_status is None:
        return None
    if context_given:
        gt_label, gt_text = _GROUND_TRUTH.get(context_status) or _unverified("Ground truth", context_status)
    else:
        gt_label, gt_text = "not_given", "No ground truth was given."
    ai_label, ai_text = _AI_ANSWER.get(answer_status) or _unverified("AI answer", answer_status)
    departs = " The answer departs from the context's wording but not from the facts." if context_flagged else ""
    conclusions = {
        ("false", "correct"): "The ground truth is wrong, but the AI answer is right. The AI is not hallucinating: fix the source.",
        ("correct", "hallucinating"): "The ground truth is right, but the AI answer is wrong. The AI is hallucinating.",
        ("false", "hallucinating"): "Both the ground truth and the AI answer are wrong." + ("" if context_flagged else " The AI repeated the ground truth's mistake."),
        ("correct", "correct"): "Both the ground truth and the AI answer are correct." + departs,
        ("unverified", "correct"): "The AI answer is supported by Wikipedia (not hallucinating). The ground truth could not be verified.",
        ("unverified", "hallucinating"): "The AI answer is contradicted by Wikipedia (hallucinating). The ground truth could not be verified.",
        ("correct", "unverified"): "The ground truth is correct. The AI answer could not be verified." + (" It departs from the ground truth, so check it." if context_flagged else ""),
        ("false", "unverified"): "The ground truth is false. The AI answer could not be verified." + ("" if context_flagged else " It follows the false ground truth, so treat it with care."),
        ("unverified", "unverified"): "Neither the ground truth nor the AI answer could be verified with Wikipedia.",
        ("not_given", "correct"): "No ground truth was given. The AI answer is supported by Wikipedia: it is not hallucinating.",
        ("not_given", "hallucinating"): "No ground truth was given. The AI answer is contradicted by Wikipedia: it is hallucinating.",
        ("not_given", "unverified"): "No ground truth was given, and the AI answer could not be verified with Wikipedia.",
    }
    return {"ground_truth": {"label": gt_label, "text": gt_text}, "ai_answer": {"label": ai_label, "text": ai_text},
            "conclusion": conclusions[(gt_label, ai_label)],
            "context_vs_answer": ("inconsistent" if context_flagged else "consistent") if context_given else None}


_ANSWER_VERDICTS = {
    "supported": ("answer_supported", "ok", "SUPPORTED by outside evidence",
                  "Wikipedia evidence supports the claims in the answer. No context was checked."),
    "contradicted": ("answer_contradicted", "bad", "LIKELY HALLUCINATION: contradicted by outside evidence",
                     "Wikipedia evidence contradicts at least one claim in the answer. No context was checked."),
    "no_evidence": ("answer_unverified", "warn", "NOT VERIFIED: no clear outside evidence",
                    "Wikipedia gave no clear evidence for or against the answer, so nothing can be said about it."),
    "unavailable": ("answer_unavailable", "warn", "NOT VERIFIED: Wikipedia could not be reached",
                    "The outside check could not run, so nothing can be said about the answer."),
}


def answer_verdict(status: str) -> dict:
    """The verdict when only outside evidence is available (no context was given)."""
    category, level, label, explanation = _ANSWER_VERDICTS[status]
    return {"category": category, "level": level, "label": label, "explanation": explanation}


def assess_answer_only(detector, answer: str, fetch=None) -> dict:
    """Fact-check an answer with outside evidence alone (no context: no contextual check and no consistency score)."""
    answer = (answer or "").strip()
    if not answer:
        raise ValueError("The answer is required.")
    if getattr(detector, "nli", None) is None:
        raise RuntimeError("The outside check needs the NLI model, which is not loaded.")
    from halludetect.verifiers.claim_level import split_claims

    claims = [c["text"] for c in split_claims(answer)] or [answer]
    items = check_claims(claims, detector.nli, fetch=fetch)
    status = world_status(items)
    return {"world": {"mode": "answer_only", "ran": True, "status": status, "claims": items}, "verdict": answer_verdict(status),
            "verification": verification(False, False, None, status)}


def assess(detector, context: str, answer: str, mode: str = "auto", fetch=None, primary: str = "hhem", check_context: bool = False) -> dict:
    """Contextual check + optional outside-evidence check. mode: 'off' | 'auto' (only when flagged) | 'always'.
    check_context=True also checks the context's own sentences against Wikipedia whenever the outside check runs."""
    if mode not in ("off", "auto", "always"):
        raise ValueError("mode must be 'off', 'auto' or 'always'")
    result = detector.verify(context, answer, primary=primary)
    flagged = bool(result["models"][result["primary_engine"]]["flagged"])
    run = mode == "always" or (mode == "auto" and flagged)
    status, items = None, []
    context_status, context_items = None, []
    if run:
        if getattr(detector, "nli", None) is None:
            status = "unavailable"
            context_status = "unavailable" if check_context else None
        else:
            from halludetect.verifiers.claim_level import split_claims

            claims = [c["text"] for c in split_claims(answer)] or [answer.strip()]
            items = check_claims(claims, detector.nli, fetch=fetch)
            status = world_status(items)
            if check_context:
                context_items = check_claims(context_claims_to_check(context, answer), detector.nli, fetch=fetch)
                context_status = world_status(context_items)
    return {**result, "world": {"mode": mode, "ran": run, "status": status, "claims": items},
            "world_context": {"ran": bool(run and check_context), "status": context_status, "claims": context_items},
            "cross_check": cross_check(flagged, context_status, status) if check_context else None,
            "verification": verification(True, flagged, context_status, status) if check_context else None,
            "verdict": combine(flagged, status)}
