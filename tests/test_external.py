import json
import re

import numpy as np

from halludetect.eval.run_world_eval import read_suite, run_world_eval
import halludetect.external as external
from halludetect.external import (
    MAX_CLAIMS,
    assess,
    check_claims,
    combine,
    explain_error,
    key_terms,
    search_wikipedia,
    world_status,
)
from halludetect.config import REPO_ROOT


GENERIC = {"is", "the", "of", "a", "an", "city", "in", "at", "to"}


def content(text):
    return set(re.findall(r"\w+", text.lower())) - GENERIC


class TopicNLI:
    """Entails when every content word of the claim is in the chunk; contradicts when the claim is about the same thing but names
    something else; otherwise neutral."""

    tokenizer = None

    def predict_proba(self, pairs):
        rows = []
        for chunk, claim in pairs:
            c, w = content(chunk), content(claim)
            overlap = len(c & w) / max(len(w), 1)
            rows.append([0.97, 0.02, 0.01] if w <= c else [0.03, 0.07, 0.90] if overlap >= 0.5 else [0.10, 0.85, 0.05])
        return np.array(rows)


def wiki_reply(*pages):
    return json.dumps({"query": {"pages": {str(i): {"index": i, "title": t, "extract": e} for i, (t, e) in enumerate(pages, 1)}}})


CANBERRA = ("Canberra", "Canberra is the capital of Australia.")


def fetcher(reply):
    calls = []

    def fetch(url):
        calls.append(url)
        return reply(url) if callable(reply) else reply
    fetch.calls = calls
    return fetch


class StubDetector:
    """Flags an answer whose content words are not all in the context."""

    tau_source = "stub"
    load_errors = {}
    engines = ["hhem"]

    def __init__(self, nli=TopicNLI()):
        self.nli = nli

    def verify(self, context, answer, primary=None):
        score = 0.95 if content(answer) <= content(context) else 0.1
        return {"primary_engine": "hhem", "engines_agree": None, "warnings": [], "latency_ms": 1.0,
                "models": {"hhem": {"engine": "Stub", "model_name": "s", "score": score, "tau": 0.824, "flagged": score < 0.824}}}


def test_key_terms_put_names_and_numbers_first():
    terms = key_terms("Canberra is the capital city of Australia since 1913.")
    assert terms[:3] == ["Canberra", "Australia", "1913"] and "the" not in terms and "is" not in terms
    assert key_terms("is the of") == []


def test_search_parses_pages_and_falls_back_from_and_to_or():
    fetch = fetcher(lambda url: wiki_reply() if " OR " not in url.replace("+", " ") else wiki_reply(CANBERRA))
    pages, error = search_wikipedia("Canberra is the capital of Australia", fetch=fetch)
    assert error is None and pages[0]["title"] == "Canberra" and len(fetch.calls) == 2
    assert "api.php" in fetch.calls[0] and "generator=search" in fetch.calls[0]


def test_network_errors_are_reported_not_raised():
    external.RETRY_DELAY = 0
    def broken(url):
        raise OSError("offline")
    pages, error = search_wikipedia("Canberra is the capital of Australia", fetch=broken)
    assert pages == [] and "offline" in error
    item = check_claims(["Canberra is the capital of Australia."], TopicNLI(), fetch=broken)[0]
    assert item["status"] == "unavailable" and item["error"] and item["hint"]


def test_a_brief_network_drop_is_retried_and_other_errors_are_not():
    external.RETRY_DELAY = 0
    attempts = []

    def flaky(url):
        attempts.append(url)
        if len(attempts) < 3:
            raise OSError("getaddrinfo failed")
        return wiki_reply(CANBERRA)
    pages, error = search_wikipedia("Canberra is the capital of Australia", fetch=flaky)
    assert error is None and pages[0]["title"] == "Canberra" and len(attempts) == 3      # two failures, then success
    broken_json = []
    pages, error = search_wikipedia("Canberra is the capital of Australia", fetch=lambda url: (broken_json.append(1), "not json")[1])
    assert pages == [] and "JSONDecodeError" in error and len(broken_json) == 1          # a bad reply is not a network error


def test_error_hints_name_the_likely_cause():
    assert "DNS" in explain_error("URLError: <urlopen error [Errno 11001] getaddrinfo failed>")
    assert "in time" in explain_error("TimeoutError: timed out") and "certificate" in explain_error("SSLError: CERTIFICATE_VERIFY_FAILED")
    assert "rate-limited" in explain_error("HTTPError: HTTP Error 429") and explain_error(None) == ""


def test_claim_statuses_supported_contradicted_and_no_evidence():
    fetch = fetcher(wiki_reply(CANBERRA))
    out = check_claims(["Canberra is the capital of Australia.", "Sydney is the capital of Australia.", "Penguins swim in cold seas."],
                       TopicNLI(), fetch=fetch)
    assert [o["status"] for o in out] == ["supported", "contradicted", "no_evidence"]
    assert out[0]["source"] == "Canberra" and out[0]["p_entail"] > 0.9 and "capital" in out[0]["evidence"]
    assert len(check_claims(["a b c d e f"] * (MAX_CLAIMS + 4), TopicNLI(), fetch=fetch)) == MAX_CLAIMS


def test_world_status_aggregation():
    s = lambda *names: world_status([{"status": n} for n in names])
    assert s("supported", "supported") == "supported" and s("supported", "contradicted") == "contradicted"
    assert s("supported", "no_evidence") == "no_evidence" and s("unavailable") == "unavailable" and s() == "unavailable"


def test_verdict_matrix_separates_hallucination_from_a_wrong_context():
    assert combine(False, None)["category"] == "cleared" and combine(False, "supported")["category"] == "cleared"
    assert combine(False, "contradicted") == {**combine(False, "contradicted"), "category": "cleared_context_suspect", "level": "warn"}
    assert combine(True, "supported")["category"] == "context_conflict" and combine(True, "supported")["level"] == "warn"
    assert combine(True, "contradicted")["category"] == "hallucination" and combine(True, "contradicted")["level"] == "bad"
    for world in (None, "no_evidence", "unavailable"):
        assert combine(True, world)["category"] == "unverified"
    assert "did not run" in combine(True, None)["explanation"]


def test_assess_runs_the_outside_check_only_when_asked():
    fetch = fetcher(wiki_reply(CANBERRA))
    det = StubDetector()
    wrong_context = ("The capital of Australia is Sydney.", "Canberra is the capital of Australia.")
    out = assess(det, *wrong_context, mode="auto", fetch=fetch)             # answer departs from the context, evidence backs it
    assert out["world"]["ran"] and out["verdict"]["category"] == "context_conflict"
    assert assess(det, *wrong_context, mode="off", fetch=fetch)["verdict"]["category"] == "unverified"
    assert assess(det, *wrong_context, mode="off", fetch=fetch)["world"]["ran"] is False
    calls = len(fetch.calls)
    ok = assess(det, "Canberra is the capital of Australia.", "Canberra is the capital of Australia.", mode="auto", fetch=fetch)
    assert ok["verdict"]["category"] == "cleared" and not ok["world"]["ran"] and len(fetch.calls) == calls   # nothing fetched
    suspect = assess(det, "Sydney is the capital of Australia.", "Sydney is the capital of Australia.", mode="always", fetch=fetch)
    assert suspect["verdict"]["category"] == "cleared_context_suspect"
    hallucination = assess(det, "Canberra is the capital of Australia.", "Sydney is the capital of Australia.", mode="auto", fetch=fetch)
    assert hallucination["verdict"]["category"] == "hallucination"


def test_assess_without_an_nli_model_or_with_a_bad_mode():
    det = StubDetector(nli=None)
    assert assess(det, "Sydney is big.", "Canberra is big.", mode="auto")["world"]["status"] == "unavailable"
    try:
        assess(det, "a", "b", mode="sometimes")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_the_demonstration_suite_is_well_formed():
    cases = read_suite(REPO_ROOT / "data" / "sample" / "context_conflict_suite.jsonl")
    assert len(cases) == 24 and len({c["id"] for c in cases}) == 24
    for group in "ABCE":
        assert sum(c["group"] == group for c in cases) == 6
    assert all(c["context"].strip() and c["answer"].strip() and c["expected"] for c in cases)
    for c in cases:                                                        # every case differs from its sibling in the right way
        assert (c["group"] == "A") == (c["expected"] == ["cleared"])


def test_world_eval_runs_end_to_end_with_stand_ins(tmp_path):
    def reply(url):
        text = url.lower()
        if "canberra" in text or "australia" in text:
            return wiki_reply(CANBERRA)
        return wiki_reply()
    out = run_world_eval(StubDetector(), fetch=fetcher(reply), out_dir=tmp_path)
    assert (tmp_path / "world_check_suite.csv").exists() and (tmp_path / "world_check_summary.csv").exists()
    cases = out["cases"]
    assert len(cases) == 24 and set(out["summary"]["group"]) == {"A", "B", "C", "E", "ALL"}
    australia = cases[cases.id.str.endswith("1")].set_index("id")
    assert australia.loc["B1", "predicted"] == "context_conflict" and australia.loc["C1", "predicted"] == "hallucination"
    assert australia.loc["E1", "predicted"] == "cleared_context_suspect" and australia.loc["A1", "predicted"] in ("cleared", "unverified")
