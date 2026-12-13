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


def assess(detector, context: str, answer: str, mode: str = "auto", fetch=None, primary: str = "hhem") -> dict:
    """Contextual check + optional outside-evidence check. mode: 'off' | 'auto' (only when flagged) | 'always'."""
    if mode not in ("off", "auto", "always"):
        raise ValueError("mode must be 'off', 'auto' or 'always'")
    result = detector.verify(context, answer, primary=primary)
    flagged = bool(result["models"][result["primary_engine"]]["flagged"])
    run = mode == "always" or (mode == "auto" and flagged)
    status, items = None, []
    if run:
        if getattr(detector, "nli", None) is None:
            status = "unavailable"
        else:
            from halludetect.verifiers.claim_level import split_claims

            claims = [c["text"] for c in split_claims(answer)] or [answer.strip()]
            items = check_claims(claims, detector.nli, fetch=fetch)
            status = world_status(items)
    return {**result, "world": {"mode": mode, "ran": run, "status": status, "claims": items},
            "verdict": combine(flagged, status)}
