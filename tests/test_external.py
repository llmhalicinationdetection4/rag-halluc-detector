import json
import re

import numpy as np

from halludetect.eval.run_world_eval import read_suite, run_world_diagnose, run_world_eval
import halludetect.external as external
from halludetect.external import (
    answer_verdict,
    assess_answer_only,
    MAX_CLAIMS,
    assess,
    check_claims,
    combine,
    context_claims_to_check,
    cross_check,
    diagnose_claim,
    explain_error,
    key_terms,
    search_wikipedia,
    verification,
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


class SplitEvidenceNLI:
    """Support from a chunk about 'Greater Sydney', contradiction from a chunk about Canberra: the evidence points both ways."""

    tokenizer = None

    def predict_proba(self, pairs):
        return np.array([[0.95, 0.03, 0.02] if "greater" in chunk.lower() else [0.02, 0.08, 0.90] for chunk, _ in pairs])


def test_support_and_contradiction_at_once_is_not_reported_as_support():
    reply = wiki_reply(("Greater Sydney", "Greater Sydney is the capital city of New South Wales."), CANBERRA)
    item = check_claims(["Sydney is the capital city of Australia."], SplitEvidenceNLI(), fetch=fetcher(reply))[0]
    assert item["p_entail"] >= 0.9 and item["p_contra"] >= 0.8 and item["status"] == "conflicting"
    assert world_status([item]) == "no_evidence" and combine(True, world_status([item]))["category"] == "unverified"
    det = StubDetector(nli=SplitEvidenceNLI())
    out = assess(det, "The capital of Australia is Canberra.", "Sydney is the capital city of Australia.", mode="auto", fetch=fetcher(reply))
    assert out["verdict"]["category"] == "unverified"                      # stays red instead of a misleading amber


def test_cached_fetch_answers_repeats_from_disk_and_never_caches_failures(tmp_path):
    calls = []

    def live(url):
        calls.append(url)
        return "reply for " + url
    fetch = external.cached_fetch(tmp_path / "wiki", live)
    assert fetch("u1") == "reply for u1" and fetch("u1") == "reply for u1" and fetch("u2") == "reply for u2"
    assert calls == ["u1", "u2"] and len(list((tmp_path / "wiki").glob("*.json"))) == 2

    def broken(url):
        raise OSError("offline")
    flaky = external.cached_fetch(tmp_path / "wiki2", broken)
    for _ in range(2):
        try:
            flaky("u3")
        except OSError:
            pass
    assert not (tmp_path / "wiki2").exists() or not list((tmp_path / "wiki2").glob("*.json"))   # nothing cached from a failure


def test_retries_wait_longer_each_time():
    delays = []

    class FakeTime:
        sleep = staticmethod(lambda d: delays.append(d))
        monotonic = staticmethod(lambda: 0.0)
    real_time, real_delay = external.time, external.RETRY_DELAY
    external.time, external.RETRY_DELAY = FakeTime, 1.0
    try:
        def broken(url):
            raise OSError("offline")
        pages, error = search_wikipedia("Canberra is the capital of Australia", fetch=broken)
    finally:
        external.time, external.RETRY_DELAY = real_time, real_delay
    assert pages == [] and "offline" in error and delays == [1.0, 2.0, 4.0]


def test_world_eval_reuses_cached_lookups_and_records_failures(tmp_path):
    real = external.default_fetch
    state = {"online": True, "calls": 0}

    def fake_wikipedia(url):
        state["calls"] += 1
        if not state["online"]:
            raise OSError("getaddrinfo failed")
        return wiki_reply(CANBERRA)
    external.default_fetch, external.RETRY_DELAY = fake_wikipedia, 0
    try:
        first = run_world_eval(StubDetector(), out_dir=tmp_path)
        calls_after_first = state["calls"]
        state["online"] = False                                           # a second run must not need the network
        second = run_world_eval(StubDetector(), out_dir=tmp_path)
    finally:
        external.default_fetch = real
    assert calls_after_first > 0 and state["calls"] == calls_after_first
    assert "world_error" in first["cases"].columns and first["cases"].world_error.isna().all()
    assert (second["cases"].predicted == first["cases"].predicted).all()
    assert (tmp_path / "cache" / "wikipedia").exists()


class KeywordNLI:
    """Chunks containing 'alpha' only partly support the claim; every other chunk strongly contradicts it."""

    tokenizer = None

    def predict_proba(self, pairs):
        return np.array([[0.30, 0.50, 0.20] if "alpha" in chunk else [0.02, 0.03, 0.95] for chunk, claim in pairs])


def test_diagnose_marks_the_chunk_shown_and_the_chunk_that_gave_the_contradiction():
    fetch = fetcher(wiki_reply(("Page A", "alpha passage"), ("Page B", "beta passage")))
    claim = "Water boils at 100 degrees."
    out = diagnose_claim(claim, KeywordNLI(), fetch=fetch)
    official = check_claims([claim], KeywordNLI(), fetch=fetch)[0]
    assert [r["page"] for r in out["rows"]] == ["Page A", "Page B"]
    assert [r["page"] for r in out["rows"] if r["shown_as_evidence"]] == ["Page A"]
    assert [r["page"] for r in out["rows"] if r["gave_p_contra"]] == ["Page B"]    # the two numbers come from different pages
    assert out["status"] == official["status"] == "contradicted" and official["source"] == "Page A"
    assert out["p_entail"] == official["p_entail"] == 0.30 and out["p_contra"] == official["p_contra"] == 0.95
    assert out["error"] is None and out["rows"][1]["p_neutral"] == 0.03


def test_diagnose_reports_no_page_and_network_errors_without_raising():
    external.RETRY_DELAY = 0
    none = diagnose_claim("Water boils at 100 degrees.", KeywordNLI(), fetch=fetcher(wiki_reply()))
    assert none["rows"] == [] and none["status"] == "no_evidence" and none["error"] is None

    def broken(url):
        raise OSError("offline")
    down = diagnose_claim("Water boils at 100 degrees.", KeywordNLI(), fetch=broken)
    assert down["rows"] == [] and down["status"] == "unavailable" and "offline" in down["error"]


def test_run_world_diagnose_saves_every_chunk_and_refuses_without_an_nli_model(tmp_path):
    fetch = fetcher(wiki_reply(("Page A", "alpha passage"), ("Page B", "beta passage")))
    out = run_world_diagnose("Water boils at 100 degrees.", StubDetector(nli=KeywordNLI()), fetch=fetch, out_dir=tmp_path)
    assert out["status"] == "contradicted"
    import pandas as pd

    df = pd.read_csv(tmp_path / "world_diagnose.csv")
    assert list(df.page) == ["Page A", "Page B"] and list(df.shown_as_evidence) == [True, False] and list(df.gave_p_contra) == [False, True]
    assert {"claim", "p_entail", "p_neutral", "p_contra", "text"} <= set(df.columns)
    try:
        run_world_diagnose("Water boils at 100 degrees.", StubDetector(nli=None), fetch=fetch, out_dir=tmp_path)
    except RuntimeError as err:
        assert "NLI" in str(err)
    else:
        raise AssertionError("expected a RuntimeError when no NLI model is loaded")


def test_context_claims_to_check_keeps_short_contexts_and_picks_the_sentences_closest_to_the_answer():
    short = "The capital of Australia is Sydney. It lies on the coast."
    assert context_claims_to_check(short, "Canberra is the capital of Australia.") == ["The capital of Australia is Sydney.", "It lies on the coast."]
    long = ("Alpha river is long. The capital of Australia is Sydney. Beta lake is deep. "
            "Gamma hill is steep. Australia has a capital city. Delta road is old.")
    picked = context_claims_to_check(long, "Canberra is the capital city of Australia.", limit=2)
    assert picked == ["The capital of Australia is Sydney.", "Australia has a capital city."]       # most shared words, original order
    assert context_claims_to_check("   ", "x") == [""]                                              # nothing to split: the whole text


def test_cross_check_says_in_plain_words_which_side_is_probably_wrong():
    assert "context is probably wrong" in cross_check(True, "contradicted", "supported")["summary"]
    assert "answer is probably wrong" in cross_check(True, "supported", "contradicted")["summary"]
    assert "Both are probably wrong" in cross_check(False, "contradicted", "contradicted")["summary"]
    assert cross_check(False, "supported", "supported")["summary"].startswith("Both the context and the answer agree")
    assert "answer could not be confirmed" in cross_check(False, "supported", "no_evidence")["summary"]
    assert "context could not be confirmed" in cross_check(True, "conflicting", "supported")["summary"]
    assert "Neither" in cross_check(True, "unavailable", "no_evidence")["summary"]
    none = cross_check(False, None, None)
    assert none["summary"] is None and none["context_vs_answer"] == "consistent" and cross_check(True, None, None)["context_vs_answer"] == "inconsistent"


def test_assess_can_verify_the_context_as_well_as_the_answer():
    fetch = fetcher(wiki_reply(CANBERRA))
    det = StubDetector()
    wrong_context = assess(det, "The capital of Australia is Sydney.", "Canberra is the capital of Australia.", mode="auto", fetch=fetch, check_context=True)
    assert wrong_context["verdict"]["category"] == "context_conflict"                                # the verdict is unchanged
    assert wrong_context["world_context"]["ran"] and wrong_context["world_context"]["status"] == "contradicted"
    assert wrong_context["cross_check"]["answer_vs_outside"] == "supported" and "context is probably wrong" in wrong_context["cross_check"]["summary"]
    wrong_answer = assess(det, "Canberra is the capital of Australia.", "Sydney is the capital of Australia.", mode="auto", fetch=fetch, check_context=True)
    assert wrong_answer["verdict"]["category"] == "hallucination" and "answer is probably wrong" in wrong_answer["cross_check"]["summary"]
    both_wrong = assess(det, "Sydney is the capital of Australia.", "Sydney is the capital of Australia.", mode="always", fetch=fetch, check_context=True)
    assert both_wrong["verdict"]["category"] == "cleared_context_suspect" and "Both are probably wrong" in both_wrong["cross_check"]["summary"]
    both_right = assess(det, "Canberra is the capital of Australia.", "Canberra is the capital of Australia.", mode="always", fetch=fetch, check_context=True)
    assert both_right["verdict"]["category"] == "cleared" and both_right["cross_check"]["summary"].startswith("Both the context and the answer agree")


def test_assess_without_check_context_or_without_the_outside_check_does_not_touch_the_context():
    fetch = fetcher(wiki_reply(CANBERRA))
    det = StubDetector()
    args = ("The capital of Australia is Sydney.", "Canberra is the capital of Australia.")
    plain = assess(det, *args, mode="auto", fetch=fetch)                                          # old behaviour: check_context is off
    assert plain["world_context"] == {"ran": False, "status": None, "claims": []} and plain["cross_check"] is None
    calls = len(fetch.calls)
    off = assess(det, *args, mode="off", fetch=fetch, check_context=True)
    assert off["world_context"]["ran"] is False and off["cross_check"]["summary"] is None and len(fetch.calls) == calls
    no_nli = assess(StubDetector(nli=None), *args, mode="auto", check_context=True)
    assert no_nli["world"]["status"] == "unavailable" and no_nli["world_context"]["status"] == "unavailable"


def test_answer_only_fact_check_uses_outside_evidence_alone():
    external.RETRY_DELAY = 0
    det = StubDetector()
    right = assess_answer_only(det, "Canberra is the capital of Australia.", fetch=fetcher(wiki_reply(CANBERRA)))
    assert right["verdict"]["category"] == "answer_supported" and right["verdict"]["level"] == "ok" and right["world"]["status"] == "supported"
    wrong = assess_answer_only(det, "Sydney is the capital of Australia.", fetch=fetcher(wiki_reply(CANBERRA)))
    assert wrong["verdict"]["category"] == "answer_contradicted" and wrong["verdict"]["level"] == "bad"
    unknown = assess_answer_only(det, "Bananas are yellow.", fetch=fetcher(wiki_reply()))
    assert unknown["verdict"]["category"] == "answer_unverified" and unknown["verdict"]["level"] == "warn"

    def offline(url):
        raise OSError("offline")
    down = assess_answer_only(det, "Sydney is the capital of Australia.", fetch=offline)
    assert down["verdict"]["category"] == "answer_unavailable" and down["world"]["status"] == "unavailable"
    assert {answer_verdict(k)["category"] for k in ("supported", "contradicted", "no_evidence", "unavailable")} == {
        "answer_supported", "answer_contradicted", "answer_unverified", "answer_unavailable"}


def test_answer_only_fact_check_refuses_instead_of_guessing():
    for bad_call in (lambda: assess_answer_only(StubDetector(nli=None), "Sydney is big."), lambda: assess_answer_only(StubDetector(), "  ")):
        try:
            bad_call()
        except (RuntimeError, ValueError):
            pass
        else:
            raise AssertionError("expected an error and not a made-up verdict")


def test_verification_states_plainly_whether_the_ground_truth_and_the_ai_answer_are_right():
    def v(gt, ai, flagged=True, given=True):
        return verification(given, flagged, gt, ai)
    wrong_gt = v("contradicted", "supported")
    assert wrong_gt["ground_truth"]["label"] == "false" and wrong_gt["ai_answer"]["label"] == "correct"
    assert "Ground truth is FALSE" in wrong_gt["ground_truth"]["text"] and "NOT hallucinating" in wrong_gt["ai_answer"]["text"]
    assert "not hallucinating" in wrong_gt["conclusion"] and "ground truth is wrong" in wrong_gt["conclusion"]
    right_gt = v("supported", "contradicted")
    assert right_gt["ground_truth"]["label"] == "correct" and right_gt["ai_answer"]["label"] == "hallucinating"
    assert "AI is hallucinating" in right_gt["conclusion"]
    assert "repeated" in v("contradicted", "contradicted", flagged=False)["conclusion"] and "repeated" not in v("contradicted", "contradicted")["conclusion"]
    assert v("supported", "supported")["conclusion"].startswith("Both the ground truth and the AI answer are correct")
    assert "could not be verified" in v("no_evidence", "supported")["ground_truth"]["text"] or "could NOT be verified" in v("no_evidence", "supported")["ground_truth"]["text"]
    assert "could NOT be verified: Wikipedia could not be reached" in v("unavailable", "unavailable")["ai_answer"]["text"]
    none = v(None, "contradicted", given=False)
    assert none["ground_truth"]["label"] == "not_given" and none["context_vs_answer"] is None and "No ground truth was given" in none["conclusion"]
    assert verification(True, True, None, None) is None                                              # the outside check did not run
    labels = {(g, a): v(gs, as_)["conclusion"] for g, gs in (("c", "supported"), ("f", "contradicted"), ("u", "no_evidence")) for a, as_ in (("c", "supported"), ("h", "contradicted"), ("u", "no_evidence"))}
    assert len(set(labels.values())) == 9                                                            # every combination has its own sentence


def test_assess_returns_the_plain_verification_for_each_kind_of_error():
    fetch = fetcher(wiki_reply(CANBERRA))
    det = StubDetector()
    wrong_context = assess(det, "The capital of Australia is Sydney.", "Canberra is the capital of Australia.", mode="auto", fetch=fetch, check_context=True)["verification"]
    assert (wrong_context["ground_truth"]["label"], wrong_context["ai_answer"]["label"]) == ("false", "correct")
    wrong_answer = assess(det, "Canberra is the capital of Australia.", "Sydney is the capital of Australia.", mode="auto", fetch=fetch, check_context=True)["verification"]
    assert (wrong_answer["ground_truth"]["label"], wrong_answer["ai_answer"]["label"]) == ("correct", "hallucinating")
    both_wrong = assess(det, "Sydney is the capital of Australia.", "Sydney is the capital of Australia.", mode="always", fetch=fetch, check_context=True)["verification"]
    assert (both_wrong["ground_truth"]["label"], both_wrong["ai_answer"]["label"]) == ("false", "hallucinating") and "repeated" in both_wrong["conclusion"]
    assert assess(det, "x y z", "Canberra is the capital of Australia.", mode="off", fetch=fetch, check_context=True)["verification"] is None
    assert assess(det, "Canberra is the capital of Australia.", "Canberra is the capital of Australia.", mode="always", fetch=fetch)["verification"] is None   # check_context is off
    alone = assess_answer_only(det, "Sydney is the capital of Australia.", fetch=fetch)["verification"]
    assert alone["ground_truth"]["label"] == "not_given" and alone["ai_answer"]["label"] == "hallucinating"
