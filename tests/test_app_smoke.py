"""API and page tests. They need fastapi and httpx (pip install -r requirements-app.txt) and no model downloads."""
import re
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

import app as app_module  # noqa: E402
from halludetect.calibration import LogisticCalibrator  # noqa: E402
from tests.test_external import CANBERRA, fetcher, wiki_reply  # noqa: E402
from tests.test_external import StubDetector as WorldDetector  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class StubDetector:
    tau_source = "stub"
    load_errors = {}
    engines = ["hhem"]

    def __init__(self, score=0.9, fail=False):
        self.score, self.fail = score, fail

    def verify(self, context, answer, primary=None):
        if self.fail:
            raise RuntimeError("boom")
        return {"primary_engine": "hhem", "engines_agree": None, "warnings": ["stub warning"], "latency_ms": 1.0,
                "models": {"hhem": {"engine": "Stub HHEM", "model_name": "stub", "score": self.score, "tau": 0.824,
                                    "flagged": self.score < 0.824}}}


class StubClaims:
    def __init__(self, p_entail=0.2, p_contra=0.1):
        self.p_entail, self.p_contra, self.calls = p_entail, p_contra, 0

    def verify(self, context, answer, task=None):
        self.calls += 1
        claim = {"text": "A claim.", "start": 0, "end": 8, "p_entail": self.p_entail, "p_neutral": 0.5,
                 "p_contra": self.p_contra, "score": self.p_entail, "evidence": "some evidence"}
        return {"claims": [claim], "n_chunks": 1,
                "aggs": {"max_contra": self.p_contra, "min_entail": self.p_entail, "mean_entail": self.p_entail,
                         "share_unsupported": float(self.p_entail < 0.5)}}


def _state(detector=None, claims=None, summary=None, calibrator=None, margin=None):
    st = app_module.app.state
    st.detector, st.claim_verifier, st.claim_summary = detector, claims, summary
    st.calibrator, st.abstain_margin, st.errors = calibrator, margin, []
    return TestClient(app_module.app)


BODY = {"context": "The meeting is on Monday.", "answer": "The meeting is on Tuesday."}


def test_health_reports_unloaded_models_and_verify_returns_503():
    client = _state()
    assert client.get("/health").json()["models_loaded"] is False
    reply = client.post("/api/verify", json=BODY)
    assert reply.status_code == 503 and "not loaded" in reply.json()["detail"]


def test_a_scan_returns_the_hhem_verdict_with_its_real_threshold():
    reply = _state(StubDetector(score=0.3)).post("/api/verify", json=BODY).json()
    verdict = reply["primary_verdict"]
    assert verdict["engine"] == "Stub HHEM" and verdict["threshold_used"] == 0.824 and verdict["is_hallucinated"] is True
    assert reply["warnings"] == ["stub warning"] and reply["latency_ms"] >= 0
    assert _state(StubDetector(score=0.95)).post("/api/verify", json=BODY).json()["primary_verdict"]["is_hallucinated"] is False


def test_claim_level_is_marked_unavailable_without_phase3_results():
    exp = _state(StubDetector()).post("/api/verify", json=BODY).json()["experimental"]
    assert exp["available"] is False and "phase3" in exp["reason"]


def test_claim_level_uses_the_tuned_aggregation_in_the_right_direction():
    summary = {"best_aggregation": "min_entail", "best_threshold": 0.5, "claim_threshold": 0.5}
    weak = _state(StubDetector(), StubClaims(p_entail=0.2), summary).post("/api/verify", json=BODY).json()["experimental"]
    assert weak["available"] and weak["score"] == pytest.approx(0.8) and weak["is_hallucinated"] is True
    assert weak["claims"][0]["flagged"] is True
    strong = _state(StubDetector(), StubClaims(p_entail=0.9), summary).post("/api/verify", json=BODY).json()["experimental"]
    assert strong["is_hallucinated"] is False and strong["claims"][0]["flagged"] is False
    contra = {"best_aggregation": "max_contra", "best_threshold": 0.6}
    exp = _state(StubDetector(), StubClaims(p_entail=0.1, p_contra=0.7), contra).post("/api/verify", json=BODY).json()["experimental"]
    assert exp["is_hallucinated"] is True and exp["claims"][0]["flagged"] is None   # no claim threshold in this summary


def test_calibrated_probability_and_abstention_are_added_when_available():
    cal = LogisticCalibrator(["h_max_contra", "h_min_entail", "h_mean_entail", "h_share_unsupported"], [0, 0, 0, 0], 0.0)
    summary = {"best_aggregation": "min_entail", "best_threshold": 0.5}
    client = _state(StubDetector(), StubClaims(), summary, cal, margin=0.1)
    exp = client.post("/api/verify", json=BODY).json()["experimental"]
    assert exp["probability_hallucinated"] == pytest.approx(0.5) and exp["uncertain"] is True


def test_bad_requests_and_backend_errors():
    assert _state(StubDetector()).post("/api/verify", json={"context": " ", "answer": "x"}).status_code == 400
    reply = _state(StubDetector(fail=True)).post("/api/verify", json=BODY)
    assert reply.status_code == 500 and "boom" in reply.json()["detail"]


def test_the_page_is_served_and_has_no_hard_coded_results():
    html = _state().get("/").text
    assert "Nova" in html
    assert "0.991" not in html and "active_engine" not in html and "Mock" not in html
    assert "not real-world truth" in html


def test_every_element_the_page_script_uses_exists_in_the_page():
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    used = set(re.findall(r"getElementById\(['\"]([\w-]+)['\"]\)", html))
    defined = set(re.findall(r'id="([\w-]+)"', html))
    assert used and used <= defined, f"missing ids: {used - defined}"


def test_the_claim_level_check_can_be_switched_off_for_speed():
    claims = StubClaims()
    summary = {"best_aggregation": "min_entail", "best_threshold": 0.5}
    client = _state(StubDetector(), claims, summary)
    off = client.post("/api/verify", json={**BODY, "experimental": False}).json()
    assert off["experimental"]["available"] is False and "Switched off" in off["experimental"]["reason"] and claims.calls == 0
    on = client.post("/api/verify", json=BODY).json()                      # on by default
    assert on["experimental"]["available"] is True and claims.calls == 1


def test_demo_scenarios_are_well_formed_and_cover_safe_borderline_and_risk_cases():
    import json

    html = (ROOT / "index.html").read_text(encoding="utf-8")
    start = html.index("const scenarios = ") + len("const scenarios = ")
    scenarios = json.loads(html[start:html.index("};", start) + 1])
    keys = [k for k in scenarios if not k.startswith("Custom")]
    assert len(keys) == len(set(keys))
    assert sum(k.startswith("✅") for k in keys) >= 4 and sum(k.startswith("⚠️") for k in keys) >= 2 and sum(k.startswith("🚨") for k in keys) >= 3
    for key in keys:
        assert (scenarios[key]["context"].strip() or key.startswith("🌍")) and scenarios[key]["answer"].strip() and scenarios[key]["note"].strip(), key


def test_the_response_carries_the_combined_verdict_and_the_outside_check():
    clear = _state(StubDetector(score=0.95)).post("/api/verify", json=BODY).json()
    assert clear["verdict"]["category"] == "cleared" and clear["world"]["ran"] is False
    flagged = _state(StubDetector(score=0.3)).post("/api/verify", json=BODY).json()     # this stub has no NLI model
    assert flagged["verdict"]["category"] == "unverified" and flagged["world"]["status"] == "unavailable"
    off = _state(StubDetector(score=0.3)).post("/api/verify", json={**BODY, "world_check": "off"}).json()
    assert off["world"]["status"] is None and off["world"]["ran"] is False and off["verdict"]["category"] == "unverified"


def test_a_wrong_context_is_told_apart_from_a_hallucination():
    client = _state(WorldDetector())
    app_module.app.state.world_fetch = fetcher(wiki_reply(CANBERRA))
    try:
        wrong_context = client.post("/api/verify", json={"context": "The capital of Australia is Sydney.",
                                                         "answer": "Canberra is the capital city of Australia."}).json()
        hallucination = client.post("/api/verify", json={"context": "The capital of Australia is Canberra.",
                                                         "answer": "Sydney is the capital city of Australia."}).json()
        repeats = client.post("/api/verify", json={"context": "The capital of Australia is Sydney.", "answer": "Sydney is the capital city of Australia.",
                                                   "world_check": "always"}).json()
    finally:
        app_module.app.state.world_fetch = None
    assert wrong_context["verdict"]["category"] == "context_conflict" and wrong_context["verdict"]["level"] == "warn"
    assert hallucination["verdict"]["category"] == "hallucination" and hallucination["verdict"]["level"] == "bad"
    assert repeats["verdict"]["category"] == "cleared_context_suspect"
    assert wrong_context["world"]["claims"][0]["source"] == "Canberra"
    assert wrong_context["world_context"]["ran"] is True and wrong_context["world_context"]["status"] == "contradicted"
    assert wrong_context["cross_check"]["answer_vs_outside"] == "supported" and "context is probably wrong" in wrong_context["cross_check"]["summary"]
    assert repeats["cross_check"]["context_vs_outside"] == "contradicted" and "Both are probably wrong" in repeats["cross_check"]["summary"]
    assert wrong_context["verification"]["ground_truth"]["label"] == "false" and wrong_context["verification"]["ai_answer"]["label"] == "correct"
    assert repeats["verification"]["ground_truth"]["label"] == "false" and repeats["verification"]["ai_answer"]["label"] == "hallucinating"


def test_oversized_input_and_bad_modes_are_rejected():
    client = _state(StubDetector())
    too_long = client.post("/api/verify", json={"context": "x " * (app_module.MAX_CONTEXT_CHARS // 2 + 5), "answer": "short"})
    assert too_long.status_code == 413 and "too long" in too_long.json()["detail"]
    assert client.post("/api/verify", json={**BODY, "world_check": "sometimes"}).status_code == 400


def test_lite_mode_runs_only_the_main_check_and_says_so():
    claims = StubClaims()
    client = _state(WorldDetector(), claims, {"best_aggregation": "min_entail", "best_threshold": 0.5})
    app_module.app.state.world_fetch = fetcher(wiki_reply(CANBERRA))
    app_module.app.state.lite = True
    try:
        reply = client.post("/api/verify", json={"context": "The capital of Australia is Sydney.",
                                                 "answer": "Canberra is the capital city of Australia."}).json()
        assert client.get("/health").json()["lite"] is True
    finally:
        app_module.app.state.lite = False
        app_module.app.state.world_fetch = None
    assert reply["world"]["ran"] is False and reply["verdict"]["category"] == "unverified"       # no outside check in lite mode
    assert reply["experimental"]["available"] is False and "Lite mode" in reply["experimental"]["reason"] and claims.calls == 0
    assert any("Lite mode" in w for w in reply["warnings"])
    assert reply["world_context"]["ran"] is False and reply["cross_check"]["summary"] is None            # nothing was checked outside
    assert reply["verification"] is None


def test_an_answer_can_be_fact_checked_without_a_context():
    client = _state(WorldDetector())
    app_module.app.state.world_fetch = fetcher(wiki_reply(CANBERRA))
    try:
        right = client.post("/api/verify", json={"context": "", "answer": "Canberra is the capital city of Australia."}).json()
        wrong = client.post("/api/verify", json={"context": "   ", "answer": "Sydney is the capital city of Australia."}).json()
        off = client.post("/api/verify", json={"context": "", "answer": "Sydney is the capital city of Australia.", "world_check": "off"})
        app_module.app.state.lite = True
        try:
            lite = client.post("/api/verify", json={"context": "", "answer": "Sydney is the capital city of Australia."})
        finally:
            app_module.app.state.lite = False
    finally:
        app_module.app.state.world_fetch = None
    assert right["mode"] == "answer_only" and right["primary_verdict"] is None and right["verdict"]["category"] == "answer_supported"
    assert wrong["verdict"]["category"] == "answer_contradicted" and wrong["verdict"]["level"] == "bad" and wrong["world_context"]["ran"] is False
    assert wrong["verification"]["ground_truth"]["label"] == "not_given" and wrong["verification"]["ai_answer"]["label"] == "hallucinating"
    assert off.status_code == 400 and "outside check" in off.json()["detail"]
    assert lite.status_code == 400 and "lite" in lite.json()["detail"].lower()
    no_nli = _state(StubDetector()).post("/api/verify", json={"context": "", "answer": "Sydney is big."})
    assert no_nli.status_code == 400 and "NLI" in no_nli.json()["detail"]
    assert _state(WorldDetector()).post("/api/verify", json={**BODY, "answer": "  "}).status_code == 400
    assert _state(StubDetector()).post("/api/verify", json=BODY).json()["mode"] == "context"
